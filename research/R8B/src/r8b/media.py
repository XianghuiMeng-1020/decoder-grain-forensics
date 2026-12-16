"""Canonicalization, matched RESET slicing, and same-bitstream windows."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import numpy as np

from .common import (
    ARRAYS,
    BITSTREAMS,
    ROOT,
    CROP_H,
    CROP_W,
    FINGERPRINTS,
    FPS,
    FRAME_END,
    LONG_FRAMES,
    PROFILE,
    RESET_FRAMES,
    RESULTS,
    SKIP_FRAMES,
    SUPPORTS,
    SVT_EXPECTED,
    WINDOW_FRAMES,
    budget_ok,
    log,
    read_json,
    repo_path,
    repo_relative,
    sha256_file,
    write_json,
)


def frame_bytes(width: int, height: int) -> int:
    return width * height * 3 // 2


def slice_yuv(source: Path, destination: Path, width: int, height: int, start: int, count: int) -> None:
    size = frame_bytes(width, height)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as incoming, destination.open("wb") as outgoing:
        incoming.seek(start * size)
        remaining = count * size
        while remaining:
            chunk = incoming.read(min(1 << 20, remaining))
            if not chunk:
                raise RuntimeError(f"short slice in {source}")
            outgoing.write(chunk)
            remaining -= len(chunk)


def canonical_and_reset(sources: list[dict]) -> list[dict]:
    from r2b.common import command_env, tool

    rows = []
    for source in sources:
        if not budget_ok():
            raise RuntimeError("resource budget exhausted during canonicalization")
        width = int(source["displayed_width"])
        height = int(source["displayed_height"])
        long_path = ARRAYS / "canonical_long" / f"{source['recording_id']}.yuv"
        reset_path = ARRAYS / "canonical_reset" / f"{source['recording_id']}.yuv"
        expected = LONG_FRAMES * frame_bytes(width, height)
        command = [
            tool("ffmpeg"), "-y", "-hide_banner", "-loglevel", "error", "-nostdin", "-autorotate",
            "-i", source["local_path"], "-fps_mode", "passthrough", "-an",
            "-vf", f"select='between(n,{SKIP_FRAMES},{FRAME_END})'",
            "-frames:v", str(LONG_FRAMES), "-f", "rawvideo", "-pix_fmt", "yuv420p", str(long_path),
        ]
        long_path.parent.mkdir(parents=True, exist_ok=True)
        if not long_path.exists() or long_path.stat().st_size != expected:
            log(f"canonical {source['recording_id']}")
            completed = subprocess.run(command, capture_output=True, text=True, check=False, env=command_env())
            if completed.returncode != 0 or not long_path.exists() or long_path.stat().st_size != expected:
                raise RuntimeError(f"canonical {source['recording_id']} {(completed.stderr or '')[-500:]}")
        slice_yuv(long_path, reset_path, width, height, 128, RESET_FRAMES)
        suffix = _read_range(long_path, width, height, 128, RESET_FRAMES)
        reset = reset_path.read_bytes()
        if suffix != reset:
            raise RuntimeError(f"RESET is not a byte slice of LONG for {source['recording_id']}")
        rows.append({
            **source,
            "canonical_long_path": str(long_path),
            "canonical_reset_path": str(reset_path),
            "canonical_long_sha256": sha256_file(long_path),
            "canonical_reset_sha256": sha256_file(reset_path),
            "canonical_long_bytes": long_path.stat().st_size,
            "canonical_reset_bytes": reset_path.stat().st_size,
            "reset_equals_long_suffix": True,
            "long_frames": LONG_FRAMES,
            "reset_frames": RESET_FRAMES,
            "canonical_command": command,
            "resized_before_encode": False,
            "fps": FPS,
        })
        log(f"canonical identity {source['recording_id']}")
    return rows


def _read_range(path: Path, width: int, height: int, start: int, count: int) -> bytes:
    size = frame_bytes(width, height)
    with path.open("rb") as handle:
        handle.seek(start * size)
        payload = handle.read(count * size)
    if len(payload) != count * size:
        raise RuntimeError("short canonical suffix")
    return payload


def _checkpoint_valid(source: dict, path: Path, seed_path: Path) -> bool:
    if not seed_path.exists():
        return False
    stored = read_json(path)
    for row in stored.get("encoder", []):
        bitstream = BITSTREAMS / f"{source['recording_id']}_{row['session']}_{PROFILE['id']}.mp4"
        if not bitstream.exists() or sha256_file(bitstream) != row.get("bitstream_sha256"):
            return False
    for row in stored.get("fingerprints", []):
        fingerprint = repo_path(row["relative_path"])
        if not fingerprint.exists() or sha256_file(fingerprint) != row.get("sha256"):
            return False
    return True


def require_registered_media(source: dict) -> None:
    required = (
        "range_mode",
        "range_name",
        "crop_x",
        "crop_y",
        "rotation",
        "displayed_width",
        "displayed_height",
        "stored_width",
        "stored_height",
        "pix_fmt",
    )
    recording = source.get("recording_id", "<unknown>")
    missing = [name for name in required if source.get(name) in (None, "")]
    if missing:
        raise ValueError(f"{recording} is missing registered media fields: {', '.join(missing)}")
    if str(source["range_mode"]) not in {"full", "limited"}:
        raise ValueError(f"{recording} has unregistered range_mode {source['range_mode']!r}")


def encode_and_fingerprint(sources: list[dict]) -> dict:
    from r2b.codec import decode_pair, encode
    from r4b.yuv import crop_file, luma_signed_difference

    for source in sources:
        require_registered_media(source)
    checkpoints = []
    for source in sources:
        path = RESULTS / "checkpoints" / f"{source['recording_id']}.json"
        seed_path = RESULTS.parents[0] / "private" / "seeds" / f"{source['recording_id']}.json"
        if path.exists() and _checkpoint_valid(source, path, seed_path):
            stored = read_json(path)
            stored["seeds"] = read_json(seed_path)
            checkpoints.append(stored)
            log(f"reuse {source['recording_id']}")
            continue
        if path.exists():
            log(f"checkpoint identity failed for {source['recording_id']}; recomputing")
        if not budget_ok():
            raise RuntimeError("resource budget exhausted before the remaining encodes")
        payload = _one(source, encode, decode_pair, crop_file, luma_signed_difference)
        seed_path.parent.mkdir(parents=True, exist_ok=True)
        write_json(seed_path, payload["seeds"])
        write_json(path, {key: value for key, value in payload.items() if key != "seeds"})
        for name in ("canonical_long_path", "canonical_reset_path"):
            Path(source[name]).unlink(missing_ok=True)
        checkpoints.append(payload)
        log(f"checkpoint {source['recording_id']}")
    return {"recordings": checkpoints}


def _one(source, encode, decode_pair, crop_file, luma_signed_difference) -> dict:
    width = int(source["displayed_width"])
    height = int(source["displayed_height"])
    recording = source["recording_id"]
    jobs = {
        "LONG": (Path(source["canonical_long_path"]), LONG_FRAMES),
        "RESET": (Path(source["canonical_reset_path"]), RESET_FRAMES),
    }
    encodes = []
    decoded = {}
    timings = {"encoding": 0.0, "decoding": 0.0, "fingerprints": 0.0}
    for label, (yuv, frames) in jobs.items():
        destination = BITSTREAMS / f"{recording}_{label}_{PROFILE['id']}.mp4"
        sidecar = destination.with_suffix(".json")
        reuse_bitstream = destination.exists() and sidecar.exists() and read_json(sidecar).get("bitstream_sha256") == sha256_file(destination)
        started = time.perf_counter()
        if not reuse_bitstream:
            log(f"encode {destination.name}")
            encoded = encode(yuv, destination, width, height, PROFILE)
            encoded["bitstream_sha256"] = sha256_file(destination)
            write_json(sidecar, {key: value for key, value in encoded.items() if key != "log"})
        else:
            encoded = read_json(sidecar)
        timings["encoding"] += time.perf_counter() - started
        version = encoded.get("svt_version_line") or ""
        if SVT_EXPECTED not in version:
            raise RuntimeError(f"SVT version {version}")
        off_path = ARRAYS / "decoded_full" / f"{recording}_{label}_off.yuv"
        on_path = ARRAYS / "decoded_full" / f"{recording}_{label}_on.yuv"
        side = off_path.with_suffix(".json")
        decode_started = time.perf_counter()
        if not (off_path.exists() and on_path.exists() and side.exists()):
            result = decode_pair(destination, off_path, on_path, width, height)
            write_json(side, {key: value for key, value in result.items() if key != "frames"})
            write_json(ARRAYS / "decoded_full" / f"{recording}_{label}_frames.json", {"frames": result["frames"]})
        else:
            result = read_json(side)
            result["frames"] = read_json(ARRAYS / "decoded_full" / f"{recording}_{label}_frames.json")["frames"]
        timings["decoding"] += time.perf_counter() - decode_started
        if int(result["frame_count"]) != frames:
            raise RuntimeError(f"{label} displayed {result['frame_count']} frames, expected {frames}")
        encodes.append({
            "recording_id": recording,
            "session": label,
            "profile": PROFILE["label"],
            "profile_id": PROFILE["id"],
            "frames": frames,
            "bitstream_sha256": sha256_file(destination),
            "bitstream_bytes": destination.stat().st_size,
            "off_sha256": sha256_file(off_path),
            "on_sha256": sha256_file(on_path),
            "svt_version_line": version,
            "command": encoded.get("command"),
            "dav1d_version": result.get("dav1d_version"),
            "same_bitstream": True,
        })
        decoded[label] = {"off": off_path, "on": on_path, "frames": result["frames"]}
    windows = _windows(source, decoded, crop_file, luma_signed_difference)
    fingerprint_started = time.perf_counter()
    fingerprints = _fingerprints(source, windows)
    timings["fingerprints"] += time.perf_counter() - fingerprint_started
    for label in decoded:
        for key in ("off", "on"):
            Path(decoded[label][key]).unlink(missing_ok=True)
        (ARRAYS / "decoded_full" / f"{recording}_{label}_frames.json").unlink(missing_ok=True)
        (ARRAYS / "decoded_full" / f"{recording}_{label}_off.json").unlink(missing_ok=True)
    return {"encoder": encodes, "windows": windows, "fingerprints": fingerprints, "timings": timings, "seeds": {
        "L0": decoded["LONG"]["frames"][0:WINDOW_FRAMES],
        "L128": decoded["LONG"]["frames"][128:224],
        "R0": decoded["RESET"]["frames"][0:WINDOW_FRAMES],
    }}


def _windows(source, decoded, crop_file, luma_signed_difference) -> list[dict]:
    width = int(source["displayed_width"])
    height = int(source["displayed_height"])
    recording = source["recording_id"]
    specs = {
        "L0": {"session": "LONG", "start": 0},
        "L128": {"session": "LONG", "start": 128},
        "R0": {"session": "RESET", "start": 0},
    }
    native_source = {
        "L0": (Path(source["canonical_long_path"]), 0),
        "L128": (Path(source["canonical_long_path"]), 128),
        "R0": (Path(source["canonical_long_path"]), 128),
    }
    rows = []
    for window, spec in specs.items():
        session = decoded[spec["session"]]
        for representation, path in (("B", session["off"]), ("G", session["on"])):
            window_yuv = ARRAYS / "windows" / f"{recording}_{window}_{representation}.yuv"
            _slice_if_needed(path, window_yuv, width, height, spec["start"], WINDOW_FRAMES)
        native_path, native_start = native_source[window]
        native_yuv = ARRAYS / "windows" / f"{recording}_{window}_N.yuv"
        shared = window == "R0"
        if shared:
            native_yuv = ARRAYS / "windows" / f"{recording}_L128_N.yuv"
        else:
            _slice_if_needed(native_path, native_yuv, width, height, native_start, WINDOW_FRAMES)
        for condition, x_pos, y_pos in (
            ("FULL_CENTER", int(source["crop_x"]), int(source["crop_y"])),
            ("FULL_COMMON_ORIGIN", 128, 128),
        ):
            for representation in ("N", "B", "G"):
                incoming = ARRAYS / "windows" / (f"{recording}_L128_N.yuv" if representation == "N" and window == "R0" else f"{recording}_{window}_{representation}.yuv")
                crop = ARRAYS / "crops" / f"{recording}_{window}_{condition}_{representation}.yuv"
                if representation == "N" and window == "R0":
                    crop = ARRAYS / "crops" / f"{recording}_L128_{condition}_N.yuv"
                elif not crop.exists():
                    crop_file(incoming, crop, width, height, x_pos, y_pos, CROP_W, CROP_H, WINDOW_FRAMES)
                rows.append({
                    "recording_id": recording,
                    "window": window,
                    "condition": condition,
                    "representation": representation,
                    "sha256": sha256_file(crop),
                    "shared_native_with_l128": bool(representation == "N" and window in {"L128", "R0"}),
                    "crop_x": x_pos,
                    "crop_y": y_pos,
                })
            base = ARRAYS / "crops" / f"{recording}_{window}_{condition}_B.yuv"
            grain = ARRAYS / "crops" / f"{recording}_{window}_{condition}_G.yuv"
            summary = _grain_summary(base, grain, luma_signed_difference)
            rows.append({"recording_id": recording, "window": window, "condition": condition, "representation": "GRAIN_SUMMARY", **summary})
    return rows


def _slice_if_needed(source, destination, width, height, start, count) -> None:
    expected = count * frame_bytes(width, height)
    if destination.exists() and destination.stat().st_size == expected:
        return
    slice_yuv(source, destination, width, height, start, count)


def _grain_summary(base: Path, grain: Path, luma_signed_difference) -> dict:
    size = frame_bytes(CROP_W, CROP_H)
    max_abs = 0.0
    total = 0.0
    with base.open("rb") as base_handle, grain.open("rb") as grain_handle:
        for _ in range(WINDOW_FRAMES):
            diff = luma_signed_difference(base_handle.read(size), grain_handle.read(size), CROP_W, CROP_H)
            max_abs = max(max_abs, float(np.max(np.abs(diff))))
            total += float(np.sum(np.square(diff)))
    return {"max_abs_luma": max_abs, "sum_square_luma": total, "byte_equal": sha256_file(base) == sha256_file(grain)}


def _fingerprints(source, windows) -> list[dict]:
    require_registered_media(source)
    from r2b.color import yuv420p_to_rgb
    from r2b.prnu_local import process_sequence

    rows = []
    seen = {}
    for window in windows:
        if window["representation"] not in {"N", "B", "G"}:
            continue
        key = (window["window"] if not (window["representation"] == "N" and window["window"] == "R0") else "L128", window["condition"], window["representation"])
        crop = ARRAYS / "crops" / f"{source['recording_id']}_{key[0]}_{key[1]}_{key[2]}.yuv"
        identity = f"{source['recording_id']}|{key[0]}|{key[1]}|{key[2]}"
        if identity in seen:
            row = dict(seen[identity])
            row["window"] = window["window"]
            row["shared_native_identity"] = True
            rows.append(row)
            continue
        destination = FINGERPRINTS / f"{identity.replace('|', '__')}.npy"
        meta = destination.with_suffix(".sha.json")
        if destination.exists() and meta.exists() and read_json(meta).get("sha256") == sha256_file(destination):
            array_sha = read_json(meta)["sha256"]
        elif destination.exists() and not crop.exists():
            array_sha = sha256_file(destination)
        else:
            payload = crop.read_bytes()
            size = CROP_W * CROP_H * 3 // 2
            frames = [yuv420p_to_rgb(payload[index * size:(index + 1) * size], CROP_H, CROP_W, source["range_mode"]) for index in range(WINDOW_FRAMES)]
            fingerprints, _residuals = process_sequence(frames, (WINDOW_FRAMES,))
            array = np.asarray(fingerprints[WINDOW_FRAMES], dtype=np.float32)
            destination.parent.mkdir(parents=True, exist_ok=True)
            np.save(destination, array)
            array_sha = sha256_file(destination)
            write_json(meta, {"sha256": array_sha, "fingerprint_id": identity})
        row = {
            "recording_id": source["recording_id"],
            "device_key": source["device_key"],
            "window": window["window"],
            "condition": window["condition"],
            "representation": window["representation"],
            "fingerprint_id": identity,
            "relative_path": repo_relative(destination),
            "sha256": array_sha,
            "shared_native_identity": bool(window["representation"] == "N" and window["window"] in {"L128", "R0"}),
        }
        seen[identity] = row
        rows.append(row)
        crop.unlink(missing_ok=True)
    for window_name in ("L0", "L128", "R0"):
        for representation in ("N", "B", "G"):
            path = ARRAYS / "windows" / f"{source['recording_id']}_{window_name}_{representation}.yuv"
            path.unlink(missing_ok=True)
    return rows
