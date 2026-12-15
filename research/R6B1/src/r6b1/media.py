"""Canonical frames, registered SVT-AV1 encodes, and same-bitstream B/G decodes."""

from __future__ import annotations

import json
import subprocess

import numpy as np

from r2b.codec import decode_pair, encode
from r2b.color import range_decision, synthetic_patch_report, yuv420p_to_rgb
from r2b.common import command_env, tool
from r2b.geometry import probe_source
from r6b0.media import display_geometry
from r6b0.reference import frame_residual

from .common import (
    ARRAYS,
    BITSTREAMS,
    CRF,
    FPS,
    FRAME_COUNT,
    MATCH_FRAMES,
    PRESET,
    REPRESENTATIVE,
    RESIDUALS,
    RESULTS,
    ROOT,
    SVT_EXPECTED,
    THREADS,
    log,
    profile_for,
    read_json,
    recording_id,
    sha256_bytes,
    sha256_file,
    svt_params,
    write_json,
)


def yuv_frame_bytes(width: int, height: int) -> int:
    if width % 2 or height % 2:
        raise ValueError(f"YUV420 requires even displayed dimensions, got {width}x{height}")
    return width * height * 3 // 2


def _run(command: list[str]) -> None:
    completed = subprocess.run(command, capture_output=True, text=True, check=False, env=command_env())
    if completed.returncode != 0:
        raise RuntimeError((completed.stderr or completed.stdout)[-2000:])


def extract_displayed(source, destination, pix_fmt: str, width: int, height: int, count: int = FRAME_COUNT) -> list[str]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [
        tool("ffmpeg"), "-y", "-hide_banner", "-loglevel", "error", "-nostdin", "-autorotate",
        "-i", str(source),
        "-vf", f"select='between(n\\,0\\,{count - 1})'",
        "-fps_mode", "vfr",
        "-frames:v", str(count),
        "-an",
        "-f", "rawvideo", "-pix_fmt", pix_fmt, str(destination),
    ]
    _run(command)
    channels = 3 if pix_fmt == "rgb24" else 3 / 2
    expected = int(count * width * height * channels)
    if destination.stat().st_size != expected:
        raise RuntimeError(f"{destination.name} size {destination.stat().st_size} != {expected} at {width}x{height}")
    return command


def presentation_table(source) -> list[dict]:
    command = [
        tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_frames",
        "-show_entries", "frame=pict_type,best_effort_timestamp_time,pts_time,width,height",
        "-read_intervals", f"%+#{FRAME_COUNT}", "-of", "json", str(source),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False, env=command_env())
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr[-1500:])
    frames = json.loads(completed.stdout).get("frames", [])
    rows = []
    for index, frame in enumerate(frames[:FRAME_COUNT]):
        rows.append({
            "frame_index": index,
            "pts_time": frame.get("best_effort_timestamp_time") or frame.get("pts_time"),
            "pict_type": frame.get("pict_type"),
            "stored_width": frame.get("width"),
            "stored_height": frame.get("height"),
        })
    if len(rows) < FRAME_COUNT:
        raise RuntimeError(f"{source.name} exposed {len(rows)} presentation frames, expected {FRAME_COUNT}")
    return rows


def _saved_historical_rgb(record: dict, index: int):
    digest = record["sha256"][:16]
    for folder in (
        ROOT / "research" / "R6B0R3" / "fingerprints" / "probes" / digest,
        ROOT / "research" / "R6B0R2" / "fingerprints" / "probes" / digest,
        ROOT / "research" / "R6B0" / "fingerprints" / "probes" / digest,
    ):
        path = folder / f"rgb_{index}.npy"
        if path.exists():
            return np.load(path)
    return None


def _plane_difference(left: bytes, right: bytes) -> dict:
    if len(left) != len(right):
        return {"equal": False, "max_abs": None, "sum_square": None, "reason": "length_mismatch"}
    a = np.frombuffer(left, dtype=np.uint8).astype(np.int16)
    b = np.frombuffer(right, dtype=np.uint8).astype(np.int16)
    diff = a - b
    return {"equal": bool(np.all(diff == 0)), "max_abs": int(np.max(np.abs(diff))), "sum_square": float(np.sum(diff.astype(np.float64) ** 2))}


def smoke_encoder() -> dict:
    folder = ARRAYS / "smoke"
    folder.mkdir(parents=True, exist_ok=True)
    width, height, count = 64, 64, 8
    payload = np.random.default_rng(0).integers(0, 255, size=count * yuv_frame_bytes(width, height), dtype=np.uint8).tobytes()
    source = folder / "smoke.yuv"
    source.write_bytes(payload)
    report = {"svt_version_line": None, "profiles": []}
    for quality in ("Q18", "Q10"):
        for family in ("E0", "E1-D0"):
            profile = profile_for(quality, family)
            destination = folder / f"{profile['id']}.mp4"
            encoded = encode(source, destination, width, height, profile)
            version = encoded.get("svt_version_line") or ""
            if SVT_EXPECTED not in version:
                raise RuntimeError(f"SVT version {version}")
            report["svt_version_line"] = version
            off = folder / f"{profile['id']}_off.yuv"
            on = folder / f"{profile['id']}_on.yuv"
            decoded = decode_pair(destination, off, on, width, height)
            if decoded["frame_count"] != count:
                raise RuntimeError(f"smoke decoded {decoded['frame_count']} frames")
            difference = _plane_difference(off.read_bytes(), on.read_bytes())
            if family == "E0" and not (difference["equal"] and difference["max_abs"] == 0 and difference["sum_square"] == 0):
                raise RuntimeError(f"smoke E0 grain on/off differed: {difference}")
            if family == "E0" and any(int(frame["film_grain_present"]) != 0 for frame in decoded["frames"]):
                raise RuntimeError("smoke E0 reported grain-present pictures")
            report["profiles"].append({"id": profile["id"], "film_grain_line": encoded.get("film_grain_line"), "frames": decoded["frame_count"]})
            off.unlink(missing_ok=True)
            on.unlink(missing_ok=True)
    write_json(RESULTS / "encoder_smoke.json", report)
    log(f"encoder smoke {report['svt_version_line']}")
    return report


def _checkpoint_path(record: dict):
    return RESULTS / "media" / f"{recording_id(record['device_id'], record['role'])}.json"


def process_recording(record: dict, patch_ok: bool) -> dict:
    path = _checkpoint_path(record)
    if path.exists():
        saved = read_json(path)
        if saved.get("complete") and saved.get("source_sha256") == record["sha256"]:
            log(f"reuse media {saved['recording_id']}")
            return saved
    if not patch_ok:
        raise RuntimeError("synthetic color patch failed")
    source = record["path"]
    probed = probe_source(source)
    display_w, display_h = display_geometry(source)
    if display_w % 2 or display_h % 2:
        raise RuntimeError(f"{source.name} displayed {display_w}x{display_h} is not even")
    decision = range_decision(probed.get("pix_fmt"), probed.get("color_range"), probed.get("color_space"), probed.get("color_primaries"), probed.get("color_transfer"))
    identity = recording_id(record["device_id"], record["role"])
    log(f"media {identity} {display_w}x{display_h} range {decision['name']}")
    table = presentation_table(source)
    yuv_path = ARRAYS / "canonical" / f"{identity}.yuv"
    rgb_path = ARRAYS / "historical_rgb" / f"{identity}.rgb"
    yuv_command = extract_displayed(source, yuv_path, "yuv420p", display_w, display_h)
    rgb_command = extract_displayed(source, rgb_path, "rgb24", display_w, display_h)
    frame_bytes = yuv_frame_bytes(display_w, display_h)
    rgb_bytes = display_w * display_h * 3
    yuv_payload = yuv_path.read_bytes()
    rgb_payload = rgb_path.read_bytes()
    equivalence = []
    max_abs = 0
    historical_saved_match = True
    for index in range(FRAME_COUNT):
        yuv_frame = yuv_payload[index * frame_bytes:(index + 1) * frame_bytes]
        historical = np.frombuffer(rgb_payload[index * rgb_bytes:(index + 1) * rgb_bytes], dtype=np.uint8).reshape(display_h, display_w, 3)
        canonical = yuv420p_to_rgb(yuv_frame, display_h, display_w, decision["mode"])
        diff = np.abs(historical.astype(np.int16) - canonical.astype(np.int16))
        frame_max = int(diff.max())
        max_abs = max(max_abs, frame_max)
        saved = _saved_historical_rgb(record, index) if index in MATCH_FRAMES or index == 0 else None
        saved_equal = None if saved is None else bool(np.array_equal(saved, historical))
        if index in MATCH_FRAMES and saved_equal is not True:
            historical_saved_match = False
        equivalence.append({
            "recording_id": identity,
            "frame_index": index,
            "historical_sha256": sha256_bytes(np.ascontiguousarray(historical).tobytes()),
            "canonical_sha256": sha256_bytes(np.ascontiguousarray(canonical).tobytes()),
            "yuv_sha256": sha256_bytes(yuv_frame),
            "max_abs": frame_max,
            "mean_abs": float(diff.mean()),
            "byte_identical": bool(np.array_equal(historical, canonical)),
            "saved_historical_rgb_identical": saved_equal,
            "pts_time": table[index]["pts_time"],
            "pict_type": table[index]["pict_type"],
        })
        if index in MATCH_FRAMES:
            _store_frame(identity, "N_CAN", index, canonical)
    byte_identical = all(row["byte_identical"] for row in equivalence)
    encodes = []
    decodes = []
    grain_rows = []
    for quality in ("Q18", "Q10"):
        for family, representation in (("E0", "E0"), ("E1-D0", "E1")):
            profile = profile_for(quality, family)
            destination = BITSTREAMS / f"{identity}_{profile['id']}.mp4"
            encoded = encode(yuv_path, destination, display_w, display_h, profile)
            version = encoded.get("svt_version_line") or ""
            if SVT_EXPECTED not in version:
                raise RuntimeError(f"{identity} SVT version {version}")
            bitstream_sha = sha256_file(destination)
            encodes.append({
                "recording_id": identity,
                "device_id": record["device_id"],
                "role": record["role"],
                "quality": quality,
                "profile": profile["id"],
                "family": family,
                "crf": profile["crf"],
                "preset": PRESET,
                "fps": FPS,
                "threads": THREADS,
                "svt_params": svt_params(profile["film_grain"], profile["denoise"]),
                "command": encoded["command"],
                "svt_version_line": version,
                "film_grain_line": encoded.get("film_grain_line"),
                "source_sha256": record["sha256"],
                "canonical_yuv_sha256": sha256_file(yuv_path),
                "bitstream_sha256": bitstream_sha,
                "bytes": destination.stat().st_size,
                "playback_rate_is_capture_rate": False,
            })
            off = ARRAYS / "decoded" / f"{identity}_{profile['id']}_off.yuv"
            on = ARRAYS / "decoded" / f"{identity}_{profile['id']}_on.yuv"
            decoded = decode_pair(destination, off, on, display_w, display_h)
            if decoded["frame_count"] != FRAME_COUNT:
                raise RuntimeError(f"{identity} {profile['id']} decoded {decoded['frame_count']} frames")
            if sha256_file(destination) != bitstream_sha:
                raise RuntimeError(f"{identity} bitstream bytes changed during decode")
            difference = _plane_difference(off.read_bytes(), on.read_bytes())
            present = sum(int(frame["film_grain_present"]) != 0 for frame in decoded["frames"])
            off_sha = sha256_file(off)
            on_sha = sha256_file(on)
            label_off = "E0" if family == "E0" else "B"
            _store_decoded_frames(identity, quality, label_off, off.read_bytes(), display_w, display_h, decision["mode"])
            if family == "E1-D0":
                _store_decoded_frames(identity, quality, "G", on.read_bytes(), display_w, display_h, decision["mode"])
            for frame in decoded["frames"]:
                grain_rows.append({
                    "recording_id": identity,
                    "quality": quality,
                    "profile": profile["id"],
                    "bitstream_sha256": bitstream_sha,
                    **frame,
                })
            decodes.append({
                "recording_id": identity,
                "quality": quality,
                "profile": profile["id"],
                "bitstream_sha256": bitstream_sha,
                "decoder": "r2b_dav1d_grain_session",
                "dav1d_version": decoded["dav1d_version"],
                "frame_count": decoded["frame_count"],
                "off_sha256": off_sha,
                "on_sha256": on_sha,
                "grain_off_equals_grain_on": difference["equal"],
                "max_abs": difference["max_abs"],
                "sum_square": difference["sum_square"],
                "grain_present_frames": present,
                "range_mode": decision["mode"],
                "range_name": decision["name"],
            })
            keep = (record["device_id"], record["role"]) in REPRESENTATIVE
            if not keep:
                off.unlink(missing_ok=True)
                on.unlink(missing_ok=True)
    matched = []
    for quality in ("Q18", "Q10"):
        e0 = next(row for row in decodes if row["quality"] == quality and row["profile"].startswith("E0"))
        e1 = next(row for row in decodes if row["quality"] == quality and "E1" in row["profile"])
        matched.append({
            "recording_id": identity,
            "quality": quality,
            "e0_off_sha256": e0["off_sha256"],
            "e1_off_sha256": e1["off_sha256"],
            "base_equal": e0["off_sha256"] == e1["off_sha256"],
            "rgb_processing": decision["name"],
        })
    if (record["device_id"], record["role"]) not in REPRESENTATIVE:
        yuv_path.unlink(missing_ok=True)
        rgb_path.unlink(missing_ok=True)
    checkpoint = {
        "complete": True,
        "recording_id": identity,
        "device_id": record["device_id"],
        "role": record["role"],
        "source_sha256": record["sha256"],
        "source_path": str(source),
        "bytes": record["bytes"],
        "codec_name": probed.get("codec_name"),
        "stored_width": probed.get("width"),
        "stored_height": probed.get("height"),
        "display_width": display_w,
        "display_height": display_h,
        "rotation": probed.get("rotation") if "rotation" in probed else None,
        "pix_fmt": probed.get("pix_fmt"),
        "color_range": probed.get("color_range"),
        "color_space": probed.get("color_space"),
        "color_primaries": probed.get("color_primaries"),
        "color_transfer": probed.get("color_transfer"),
        "avg_frame_rate": probed.get("avg_frame_rate"),
        "range_mode": decision["mode"],
        "range_name": decision["name"],
        "playback_fps": FPS,
        "playback_rate_is_capture_rate": False,
        "frame_count": FRAME_COUNT,
        "match_frames": list(MATCH_FRAMES),
        "skip_frames": 0,
        "byte_identical_rgb": byte_identical,
        "max_abs_rgb": max_abs,
        "historical_saved_rgb_match": historical_saved_match,
        "yuv_command": yuv_command,
        "rgb_command": rgb_command,
        "frames": equivalence,
        "encodes": encodes,
        "decodes": decodes,
        "matched_base": matched,
        "grain": grain_rows,
        "crf_registered": CRF,
    }
    write_json(path, checkpoint)
    log(f"media done {identity} rgb_identical {byte_identical} max_abs {max_abs}")
    return checkpoint


def _store_frame(identity: str, representation: str, index: int, rgb: np.ndarray) -> None:
    folder = RESIDUALS / identity / representation
    folder.mkdir(parents=True, exist_ok=True)
    rgb_path = folder / f"rgb_{index}.npy"
    residual_path = folder / f"residual_{index}.npy"
    if residual_path.exists() and rgb_path.exists():
        return
    array = np.ascontiguousarray(rgb)
    np.save(rgb_path, array)
    np.save(residual_path, frame_residual(array))


def _store_decoded_frames(identity: str, quality: str, label: str, payload: bytes, width: int, height: int, mode: str) -> None:
    frame_bytes = yuv_frame_bytes(width, height)
    representation = f"{quality}_{label}"
    for index in MATCH_FRAMES:
        frame = payload[index * frame_bytes:(index + 1) * frame_bytes]
        rgb = yuv420p_to_rgb(frame, height, width, mode)
        _store_frame(identity, representation, index, rgb)


def process_all(records: list[dict]) -> list[dict]:
    patch = synthetic_patch_report()
    write_json(RESULTS / "color_patch.json", patch)
    if not patch.get("pass"):
        raise RuntimeError(f"synthetic color patch failed: {patch}")
    if not (RESULTS / "encoder_smoke.json").exists():
        smoke_encoder()
    checkpoints = []
    for record in records:
        checkpoints.append(process_recording(record, True))
    return checkpoints
