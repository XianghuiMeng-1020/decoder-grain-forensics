"""Canonical frames, full-resolution AV1, spatial crops, and H.264 delivery."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from r5.common import ARRAYS, BITSTREAMS, LOGS, MANIFESTS, RESULTS, log, relative_to_root, sha256_file, write_csv, write_json, write_union
from r5.protocol import (
    COMMON_ORIGIN,
    FPS,
    FRAME_END,
    HALF_HEIGHT,
    HALF_WIDTH,
    HEIGHT,
    KEEP_FRAMES,
    PROFILES,
    SKIP_FRAMES,
    SVT_EXPECTED,
    THREADS,
    WIDTH,
)
from r4b.yuv import crop_file, frame_bytes, luma_signed_difference, resample_file


def prepare_canonical(sources: list[dict]) -> list[dict]:
    from r2b.common import command_env, tool

    geometry = []
    frames = []
    for row in sources:
        source = Path(row["local_path"])
        width = int(row["displayed_width"])
        height = int(row["displayed_height"])
        destination = ARRAYS / "canonical_full" / f"{row['recording_id']}.yuv"
        command = [
            tool("ffmpeg"), "-y", "-hide_banner", "-loglevel", "error", "-nostdin", "-autorotate",
            "-i", str(source), "-fps_mode", "passthrough", "-an",
            "-vf", f"select='between(n,{SKIP_FRAMES},{FRAME_END})'",
            "-frames:v", str(KEEP_FRAMES), "-f", "rawvideo", "-pix_fmt", "yuv420p", str(destination),
        ]
        expected = KEEP_FRAMES * frame_bytes(width, height)
        if not destination.exists() or destination.stat().st_size != expected:
            log(f"canonical {row['recording_id']}")
            completed = subprocess.run(command, capture_output=True, text=True, check=False, env=command_env())
            if completed.returncode != 0 or destination.stat().st_size != expected:
                raise RuntimeError(f"canonical size {row['recording_id']} {destination.stat().st_size if destination.exists() else 0} != {expected}\n{(completed.stderr or '')[-800:]}")
        _range_check(source, row, width, height)
        digest = sha256_file(destination)
        size = frame_bytes(width, height)
        payload = destination.read_bytes()
        for index in range(KEEP_FRAMES):
            frames.append({
                "recording_id": row["recording_id"],
                "frame_index": index,
                "presentation_index": SKIP_FRAMES + index,
                "sha256": sha256_file_bytes(payload[index * size:(index + 1) * size]),
            })
        geometry.append({
            **{key: row[key] for key in (
                "recording_id", "device_key", "official", "model_id", "role", "location",
                "displayed_width", "displayed_height", "stored_width", "stored_height", "rotation",
                "crop_x", "crop_y", "common_origin_x", "common_origin_y", "range_mode", "range_name",
            )},
            "canonical_sha256": digest,
            "canonical_bytes": destination.stat().st_size,
            "resized_before_encode": False,
            "frame_count": KEEP_FRAMES,
            "reproduction": " ".join(command),
        })
        log(f"canonical ready {row['recording_id']} {width}x{height}")
    write_csv(RESULTS / "full_resolution_geometry_manifest.csv", geometry)
    write_csv(MANIFESTS / "full_resolution_geometry_manifest.csv", geometry)
    write_csv(RESULTS / "canonical_frame_manifest.csv", frames)
    write_json(RESULTS / "color_range_check.json", {"recordings": len(sources), "synthetic_patch_pass": _synthetic_range_patch()})
    return geometry


def process_media(sources: list[dict]) -> None:
    from r5.common import check_budget

    checkpoints = []
    for row in sources:
        check_budget(row["recording_id"])
        path = MANIFESTS / "checkpoints" / f"{row['recording_id']}.json"
        if path.exists():
            checkpoints.append(json.loads(path.read_text(encoding="utf-8")))
            log(f"reuse media {row['recording_id']}")
            continue
        checkpoints.append(_one(row))
        write_json(path, checkpoints[-1])
    _write_tables(checkpoints)
    _grain_agreement(sources)


def _one(row: dict) -> dict:
    from r2b.codec import decode_pair, encode

    recording = row["recording_id"]
    width = int(row["displayed_width"])
    height = int(row["displayed_height"])
    canonical = ARRAYS / "canonical_full" / f"{recording}.yuv"
    canonical_sha = sha256_file(canonical)
    encoder_rows = []
    decoder_rows = []
    seed_rows = []
    ranges = {}
    decoded_paths = {}
    for profile in PROFILES:
        destination = BITSTREAMS / f"{recording}_{profile['id']}.mp4"
        sidecar = destination.with_suffix(".json")
        if destination.exists() and sidecar.exists():
            encoded = json.loads(sidecar.read_text(encoding="utf-8"))
            log(f"reuse encode {destination.name}")
        else:
            log(f"encode {destination.name}")
            encoded = encode(canonical, destination, width, height, profile)
            encoded["bitstream_sha256"] = sha256_file(destination)
            write_json(sidecar, {key: value for key, value in encoded.items() if key != "log"})
            (LOGS / "encode").mkdir(parents=True, exist_ok=True)
            (LOGS / "encode" / f"{destination.stem}.log").write_text(encoded.get("log") or "", encoding="utf-8")
        version = encoded.get("svt_version_line") or ""
        if SVT_EXPECTED not in version:
            log(f"SVT version differs from R4B string: {version}")
        from r2b.geometry import probe_source
        from r2b.color import range_decision

        probed = probe_source(destination)
        decision = range_decision(probed.get("pix_fmt"), probed.get("color_range"), probed.get("color_space"), probed.get("color_primaries"), probed.get("color_transfer"))
        ranges[profile["id"]] = decision
        off_path = ARRAYS / "decoded_full" / f"{recording}_{profile['id']}_off.yuv"
        on_path = ARRAYS / "decoded_full" / f"{recording}_{profile['id']}_on.yuv"
        decoded_side = off_path.with_suffix(".json")
        if not (off_path.exists() and on_path.exists() and decoded_side.exists()):
            log(f"decode {recording} {profile['id']}")
            decoded = decode_pair(destination, off_path, on_path, width, height)
            decoded["bitstream_sha256"] = sha256_file(destination)
            write_json(decoded_side, decoded)
        else:
            decoded = json.loads(decoded_side.read_text(encoding="utf-8"))
        if int(decoded["frame_count"]) != KEEP_FRAMES:
            raise RuntimeError(f"frame count {recording} {profile['id']}")
        off_sha = sha256_file(off_path)
        on_sha = sha256_file(on_path)
        difference = _difference(off_path, on_path)
        present = sum(int(frame["film_grain_present"]) != 0 for frame in decoded["frames"])
        if profile["id"] == "E0-Q18" and not (difference["byte_equal"] and difference["max_abs"] == 0 and difference["sum_square"] == 0 and present == 0):
            raise RuntimeError(f"E0 control failed {recording}")
        encoder_rows.append({
            "recording_id": recording,
            "profile_id": profile["id"],
            "family": profile["family"],
            "condition": profile["condition"],
            "width": width,
            "height": height,
            "crf": profile["crf"],
            "preset": 6,
            "film_grain": profile["film_grain"],
            "denoise": "" if profile["denoise"] is None else profile["denoise"],
            "threads": THREADS,
            "fps": FPS,
            "svt_version_line": version,
            "film_grain_line": encoded.get("film_grain_line") or "",
            "bitstream_sha256": sha256_file(destination),
            "bitstream_bytes": destination.stat().st_size,
            "source_sha256": canonical_sha,
            "svt_matches_r4b_string": SVT_EXPECTED in version,
            "command": " ".join(encoded.get("command") or []),
        })
        decoder_rows.append({
            "recording_id": recording,
            "profile_id": profile["id"],
            "bitstream_sha256": sha256_file(destination),
            "off_sha256": off_sha,
            "on_sha256": on_sha,
            "frame_count": KEEP_FRAMES,
            "width": width,
            "height": height,
            "pix_fmt": "yuv420p",
            "dav1d_version": decoded.get("dav1d_version"),
            "decoded_range_mode": decision["mode"],
            "decoded_range_name": decision["name"],
            "decoder_on_off_byte_equal": difference["byte_equal"],
            "decoder_grain_max_abs_all_planes": difference["max_abs"],
            "decoder_grain_sum_square_all_planes": difference["sum_square"],
            "grain_present_frames": present,
            "reproduction": f"decode_pair({destination.name}, off, on, {width}, {height})",
        })
        for frame in decoded["frames"]:
            seed_rows.append({"recording_id": recording, "profile_id": profile["id"], **frame})
        decoded_paths[profile["id"]] = {"off": off_path, "on": on_path, "off_sha": off_sha, "on_sha": on_sha}
    matched = _difference(decoded_paths["E0-Q18"]["off"], decoded_paths["E1-Q18-D0"]["off"])
    matched["recording_id"] = recording
    spatial = _spatial(row, decoded_paths, ranges)
    delivery = _delivery(row, decoded_paths["E1-Q18-D0"], width, height, ranges["E1-Q18-D0"])
    for profile_id in decoded_paths:
        for mode in ("off", "on"):
            path = decoded_paths[profile_id][mode]
            if path.exists():
                path.unlink()
    grain = _grain_rows(row)
    return {
        "encoder": encoder_rows,
        "decoder": decoder_rows,
        "seeds": seed_rows,
        "control": next(row for row in decoder_rows if row["profile_id"] == "E0-Q18"),
        "matched_base": matched,
        "spatial": spatial,
        "delivery_encoder": delivery["encoder"],
        "delivery_decoder": delivery["decoder"],
        "grain": grain,
    }


def _spatial(row: dict, decoded_paths: dict, ranges: dict) -> list[dict]:
    recording = row["recording_id"]
    width = int(row["displayed_width"])
    height = int(row["displayed_height"])
    crop_x, crop_y = int(row["crop_x"]), int(row["crop_y"])
    origin_x, origin_y = COMMON_ORIGIN
    outputs = []
    native = ARRAYS / "canonical_full" / f"{recording}.yuv"
    native_jobs = [
        ("FULL_CENTER", "N", crop_x, crop_y, WIDTH, HEIGHT),
        ("FULL_COMMON_ORIGIN", "N", origin_x, origin_y, WIDTH, HEIGHT),
    ]
    for condition, rep, x_pos, y_pos, out_w, out_h in native_jobs:
        destination = ARRAYS / "crops" / f"{recording}_{condition}_{rep}.yuv"
        if not destination.exists():
            crop_file(native, destination, width, height, x_pos, y_pos, out_w, out_h, KEEP_FRAMES)
        _write_range(destination, {"mode": row["range_mode"], "name": row["range_name"]})
        outputs.append(_crop_record(recording, condition, rep, destination, x_pos, y_pos, out_w, out_h, "native_displayed_crop", row["range_mode"]))
    half_native = ARRAYS / "crops" / f"{recording}_FULL_CENTER_HALF_N.yuv"
    if not half_native.exists():
        resample_file(ARRAYS / "crops" / f"{recording}_FULL_CENTER_N.yuv", half_native, WIDTH, HEIGHT, KEEP_FRAMES)
    _write_range(half_native, {"mode": row["range_mode"], "name": row["range_name"]})
    outputs.append(_crop_record(recording, "FULL_CENTER_HALF", "N", half_native, crop_x, crop_y, HALF_WIDTH, HALF_HEIGHT, "2x2_area_mean_rint_half_to_even", row["range_mode"]))
    for profile_id, label in (("E1-Q18-D0", "B"), ("E1-Q18-D0", "G"), ("E0-Q18", "E0")):
        mode = "off" if label in {"B", "E0"} else "on"
        source = decoded_paths[profile_id][mode]
        for condition, x_pos, y_pos in (("FULL_CENTER", crop_x, crop_y), ("FULL_COMMON_ORIGIN", origin_x, origin_y)):
            destination = ARRAYS / "crops" / f"{recording}_{condition}_{label}.yuv"
            if condition == "FULL_COMMON_ORIGIN" and label == "E0":
                destination = ARRAYS / "crops" / f"{recording}_{condition}_{label}.yuv"
            if not destination.exists():
                crop_file(source, destination, width, height, x_pos, y_pos, WIDTH, HEIGHT, KEEP_FRAMES)
            _write_range(destination, ranges[profile_id])
            outputs.append(_crop_record(recording, condition, label, destination, x_pos, y_pos, WIDTH, HEIGHT, "post_decode_crop", ranges[profile_id]["mode"]))
    for label, profile_id in (("B", "E1-Q18-D0"), ("G", "E1-Q18-D0"), ("E0", "E0-Q18")):
        source = ARRAYS / "crops" / f"{recording}_FULL_CENTER_{label}.yuv"
        destination = ARRAYS / "crops" / f"{recording}_FULL_CENTER_HALF_{label}.yuv"
        if not destination.exists():
            resample_file(source, destination, WIDTH, HEIGHT, KEEP_FRAMES)
        _write_range(destination, ranges[profile_id])
        outputs.append(_crop_record(recording, "FULL_CENTER_HALF", label, destination, crop_x, crop_y, HALF_WIDTH, HALF_HEIGHT, "2x2_area_mean_rint_half_to_even", ranges[profile_id]["mode"]))
    return outputs


def _delivery(row: dict, paths: dict, width: int, height: int, decision: dict) -> dict:
    recording = row["recording_id"]
    encoder_rows = []
    decoder_rows = []
    crop_x, crop_y = int(row["crop_x"]), int(row["crop_y"])
    from r2b.common import command_env, tool
    from r2b.geometry import probe_source

    for mode, rep in (("off", "B"), ("on", "G")):
        source = paths[mode]
        destination = BITSTREAMS / f"{recording}_F1_{mode}_x264.mp4"
        command = _h264_command(source, destination, width, height, decision["mode"])
        if not destination.exists():
            log(f"h264 {destination.name}")
            completed = subprocess.run(command, capture_output=True, text=True, check=False, env=command_env())
            if completed.returncode != 0:
                raise RuntimeError((completed.stderr or "")[-1500:])
        probed = probe_source(destination)
        if probed.get("codec_name") != "h264":
            raise RuntimeError(f"delivery codec {probed.get('codec_name')}")
        decoded = ARRAYS / "decoded_full" / f"{recording}_x264_{mode}.yuv"
        decode_command = [tool("ffmpeg"), "-y", "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(destination), "-an", "-f", "rawvideo", "-pix_fmt", "yuv420p", str(decoded)]
        if not decoded.exists() or decoded.stat().st_size != KEEP_FRAMES * frame_bytes(width, height):
            completed = subprocess.run(decode_command, capture_output=True, text=True, check=False, env=command_env())
            if completed.returncode != 0:
                raise RuntimeError((completed.stderr or "")[-1500:])
        crop = ARRAYS / "crops" / f"{recording}_DELIVERY_CENTER_{rep}.yuv"
        crop_file(decoded, crop, width, height, crop_x, crop_y, WIDTH, HEIGHT, KEEP_FRAMES)
        _write_range(crop, decision)
        decoded.unlink()
        encoder_rows.append({
            "recording_id": recording,
            "upstream_profile": "E1-Q18-D0",
            "upstream_mode": mode,
            "representation": rep,
            "codec": "libx264",
            "preset": "fast",
            "crf": 23,
            "threads": 1,
            "fps": 15,
            "width": width,
            "height": height,
            "range_mode": decision["mode"],
            "range_name": decision["name"],
            "color_range_metadata": "pc" if decision["mode"] == "full" else "tv",
            "command": " ".join(command),
            "bitstream_sha256": sha256_file(destination),
            "bitstream_bytes": destination.stat().st_size,
            "probed_codec": probed.get("codec_name"),
            "same_h264_bitstream_as_the_other_branch": False,
            "label": "UPSTREAM_DECODER_ASSOCIATED_DELIVERY_CHANGE",
        })
        decoder_rows.append({
            "recording_id": recording,
            "representation": rep,
            "frame_count": KEEP_FRAMES,
            "width": width,
            "height": height,
            "crop_x": crop_x,
            "crop_y": crop_y,
            "crop_sha256": sha256_file(crop),
            "decode_command": " ".join(decode_command),
        })
    return {"encoder": encoder_rows, "decoder": decoder_rows}


def _grain_rows(row: dict) -> list[dict]:
    recording = row["recording_id"]
    specs = [
        ("FULL_CENTER", WIDTH, HEIGHT, "direct_decoder_grain"),
        ("FULL_COMMON_ORIGIN", WIDTH, HEIGHT, "direct_decoder_grain"),
        ("FULL_CENTER_HALF", HALF_WIDTH, HALF_HEIGHT, "direct_decoder_grain"),
        ("DELIVERY_CENTER", WIDTH, HEIGHT, "UPSTREAM_DECODER_ASSOCIATED_DELIVERY_CHANGE"),
    ]
    rows = []
    for condition, out_w, out_h, kind in specs:
        base = ARRAYS / "crops" / f"{recording}_{condition}_B.yuv"
        rendered = ARRAYS / "crops" / f"{recording}_{condition}_G.yuv"
        summary = _grain_file(base, rendered, out_w, out_h)
        pattern_path = ARRAYS / "grain" / f"{recording}_{condition}.npy"
        np.save(pattern_path, summary["pattern"].astype(np.float32))
        rows.append({
            "recording_id": recording,
            "device_key": row["device_key"],
            "model_id": row["model_id"],
            "cohort": row["cohort"],
            "role": row["role"],
            "condition": condition,
            "definition": kind,
            "displayed_width": int(row["displayed_width"]),
            "displayed_height": int(row["displayed_height"]),
            "width": out_w,
            "height": out_h,
            "pooled_frame_energy": summary["pooled"],
            "mean_pattern_energy": summary["mean_pattern_energy"],
            "max_abs_luma": summary["max_abs"],
            "pattern_path": relative_to_root(pattern_path),
        })
    return rows


def _grain_file(base: Path, rendered: Path, width: int, height: int) -> dict:
    size = frame_bytes(width, height)
    pattern = np.zeros((height, width), dtype=np.float64)
    energies = []
    max_abs = 0.0
    with base.open("rb") as base_handle, rendered.open("rb") as rendered_handle:
        for _ in range(KEEP_FRAMES):
            left = base_handle.read(size)
            right = rendered_handle.read(size)
            if len(left) != size or len(right) != size:
                raise RuntimeError(f"short grain frame {base}")
            diff = luma_signed_difference(left, right, width, height)
            energies.append(float(np.mean(np.square(diff))))
            max_abs = max(max_abs, float(np.max(np.abs(diff))))
            pattern += diff
    pattern /= KEEP_FRAMES
    return {"pattern": pattern, "pooled": float(np.mean(energies)), "mean_pattern_energy": float(np.mean(np.square(pattern))), "max_abs": max_abs}


def _grain_agreement(sources: list[dict]) -> None:
    from pce_scores import zero_lag_ncc
    from r5.common import read_csv

    energy = read_csv(RESULTS / "grain_energy_results.csv")
    geometry = {row["recording_id"]: (int(row["displayed_width"]), int(row["displayed_height"])) for row in sources}
    roles = {row["recording_id"]: row["role"] for row in sources}
    models = {row["recording_id"]: row["model_id"] for row in sources}
    by_key = {(row["recording_id"], row["condition"]): row for row in energy}
    rows = []
    recordings = [row["recording_id"] for row in sources]
    for condition in ("FULL_CENTER", "FULL_COMMON_ORIGIN", "FULL_CENTER_HALF", "DELIVERY_CENTER"):
        group = [recording for recording in recordings if (recording, condition) in by_key]
        for index, left in enumerate(group):
            for right in group[index + 1:]:
                if roles[left] != roles[right]:
                    continue
                left_row = by_key[(left, condition)]
                right_row = by_key[(right, condition)]
                left_pattern = np.load(ARRAYS / "grain" / f"{left}_{condition}.npy")
                right_pattern = np.load(ARRAYS / "grain" / f"{right}_{condition}.npy")
                centered_left = left_pattern.astype(np.float64) - float(left_pattern.mean())
                centered_right = right_pattern.astype(np.float64) - float(right_pattern.mean())
                equal = geometry[left] == geometry[right]
                rows.append({
                    "left_recording": left,
                    "right_recording": right,
                    "role": roles[left],
                    "condition": condition,
                    "same_model": models[left] == models[right],
                    "equal_geometry": equal,
                    "different_geometry": not equal,
                    "geometry_basis": "displayed_orientation",
                    "left_displayed_width": geometry[left][0],
                    "left_displayed_height": geometry[left][1],
                    "right_displayed_width": geometry[right][0],
                    "right_displayed_height": geometry[right][1],
                    "grain_ncc": float(zero_lag_ncc(left_pattern, right_pattern)),
                    "grain_covariance": float(np.mean(centered_left * centered_right)),
                    "definition": left_row["definition"],
                    "width": int(left_row["width"]),
                    "height": int(left_row["height"]),
                    "content_and_coordinate_both_change_between_S1_and_S2": condition == "FULL_COMMON_ORIGIN",
                })
    write_csv(RESULTS / "grain_agreement_results.csv", rows)


def _write_tables(checkpoints: list[dict]) -> None:
    write_union(RESULTS / "encoder_manifest.csv", [row for item in checkpoints for row in item["encoder"]])
    write_union(RESULTS / "decoder_output_manifest.csv", [row for item in checkpoints for row in item["decoder"]])
    write_union(RESULTS / "negative_control_results.csv", [item["control"] for item in checkpoints])
    write_union(RESULTS / "matched_base_reconstruction_results.csv", [item["matched_base"] for item in checkpoints])
    write_union(RESULTS / "spatial_transform_manifest.csv", [row for item in checkpoints for row in item["spatial"]])
    write_union(RESULTS / "delivery_encoder_manifest.csv", [row for item in checkpoints for row in item["delivery_encoder"]])
    write_union(RESULTS / "delivery_decoder_manifest.csv", [row for item in checkpoints for row in item["delivery_decoder"]])
    write_union(RESULTS / "grain_energy_results.csv", [row for item in checkpoints for row in item["grain"]])
    with (RESULTS / "effective_grain_metadata.jsonl").open("w", encoding="utf-8") as handle:
        for item in checkpoints:
            for row in item["seeds"]:
                handle.write(json.dumps(row, sort_keys=True) + "\n")


def _range_check(source: Path, row: dict, width: int, height: int) -> None:
    pix = (row.get("pix_fmt") or "").lower()
    if pix not in {"yuv420p", "yuvj420p"}:
        log(f"{row['recording_id']} pix_fmt {pix} converted with range mode {row['range_mode']}")
        return
    from r2b.common import command_env, tool

    native = ARRAYS / "canonical_full" / f"{row['recording_id']}.range_native.yuv"
    plain = ARRAYS / "canonical_full" / f"{row['recording_id']}.range_plain.yuv"
    for destination, fmt in ((native, pix), (plain, "yuv420p")):
        command = [
            tool("ffmpeg"), "-y", "-hide_banner", "-loglevel", "error", "-nostdin", "-autorotate",
            "-i", str(source), "-fps_mode", "passthrough", "-an",
            "-vf", f"select='between(n,{SKIP_FRAMES},{SKIP_FRAMES})'", "-frames:v", "1",
            "-f", "rawvideo", "-pix_fmt", fmt, str(destination),
        ]
        completed = subprocess.run(command, capture_output=True, text=True, check=False, env=command_env())
        if completed.returncode != 0:
            raise RuntimeError((completed.stderr or "")[-800:])
    equal = native.read_bytes() == plain.read_bytes()
    native.unlink(missing_ok=True)
    plain.unlink(missing_ok=True)
    if not equal:
        raise RuntimeError(f"{row['recording_id']} yuvj/yuv420p sample values differ")


def _synthetic_range_patch() -> bool:
    from r2b.color import range_decision, yuv420p_to_rgb

    limited = range_decision("yuv420p", "tv", None, None, None)
    full = range_decision("yuvj420p", None, None, None, None)
    absent = range_decision("yuv420p", None, None, None, None)
    frame = bytes([16, 235, 128, 128]) + bytes([128]) + bytes([128])
    # 2x2 is the smallest even frame. Build 2x2 limited bars instead of using the short buffer above.
    luma = np.array([[16, 235], [16, 235]], dtype=np.uint8)
    chroma = np.array([[128]], dtype=np.uint8)
    payload = luma.tobytes() + chroma.tobytes() + chroma.tobytes()
    rgb_limited = yuv420p_to_rgb(payload, 2, 2, "limited")
    rgb_full = yuv420p_to_rgb(payload, 2, 2, "full")
    return limited["mode"] == "limited" and full["mode"] == "full" and absent["mode"] == "limited" and not np.array_equal(rgb_limited, rgb_full)


def _h264_command(source: Path, destination: Path, width: int, height: int, range_mode: str) -> list[str]:
    from r2b.common import tool

    color_range = "pc" if range_mode == "full" else "tv"
    fullrange = "1" if range_mode == "full" else "0"
    destination.parent.mkdir(parents=True, exist_ok=True)
    return [
        tool("ffmpeg"), "-y", "-hide_banner", "-loglevel", "error", "-nostdin",
        "-f", "rawvideo", "-pixel_format", "yuv420p", "-video_size", f"{width}x{height}",
        "-framerate", "15", "-i", str(source), "-an",
        "-c:v", "libx264", "-preset", "fast", "-crf", "23", "-threads", "1",
        "-pix_fmt", "yuv420p", "-color_range", color_range,
        "-x264-params", f"fullrange={fullrange}", str(destination),
    ]


def _difference(left: Path, right: Path) -> dict:
    left_sha = sha256_file(left)
    right_sha = sha256_file(right)
    if left_sha == right_sha:
        return {"byte_equal": True, "max_abs": 0, "sum_square": 0, "sum_abs": 0, "unequal_samples": 0}
    max_abs = 0
    sum_square = 0
    sum_abs = 0
    unequal = 0
    with left.open("rb") as left_handle, right.open("rb") as right_handle:
        while True:
            chunk_a = left_handle.read(1 << 20)
            chunk_b = right_handle.read(len(chunk_a))
            if not chunk_a:
                break
            if chunk_a != chunk_b:
                array_a = np.frombuffer(chunk_a, dtype=np.uint8).astype(np.int16)
                array_b = np.frombuffer(chunk_b, dtype=np.uint8).astype(np.int16)
                diff = np.abs(array_a - array_b)
                unequal += int(np.count_nonzero(diff))
                sum_abs += int(diff.sum())
                sum_square += int(np.square(diff, dtype=np.int64).sum())
                max_abs = max(max_abs, int(diff.max()))
    return {"byte_equal": False, "max_abs": max_abs, "sum_square": sum_square, "sum_abs": sum_abs, "unequal_samples": unequal, "left_sha256": left_sha, "right_sha256": right_sha}


def _write_range(path: Path, decision: dict) -> None:
    write_json(path.with_suffix(".range.json"), {"mode": decision["mode"], "name": decision["name"]})


def _crop_record(recording, condition, rep, path: Path, x_pos, y_pos, out_w, out_h, operation: str, range_mode: str) -> dict:
    return {
        "recording_id": recording,
        "condition": condition,
        "representation": rep,
        "crop_x": x_pos,
        "crop_y": y_pos,
        "width": out_w,
        "height": out_h,
        "frames": KEEP_FRAMES,
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
        "operation": operation,
        "range_mode": range_mode,
        "relative_path": relative_to_root(path),
    }


def sha256_file_bytes(payload: bytes) -> str:
    import hashlib
    return hashlib.sha256(payload).hexdigest()
