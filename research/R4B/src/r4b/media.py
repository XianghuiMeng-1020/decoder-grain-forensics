"""Full-resolution AV1, registered crops, and downstream H.264 delivery."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from r4b.common import (
    ARRAYS,
    BITSTREAMS,
    LOGS,
    MANIFESTS,
    R3A,
    RESULTS,
    WITNESSES,
    check_budget,
    log,
    relative_to_root,
    sha256_file,
    write_json,
    write_union,
)
from r4b.protocol import (
    FRAME_POSITIONS,
    HALF_HEIGHT,
    HALF_WIDTH,
    HEIGHT,
    KEEP_FRAMES,
    SVT_EXPECTED,
    WIDTH,
)
from r4b.yuv import crop_file, frame_bytes, luma_signed_difference, resample_file


def smoke(sources: list[dict]) -> dict:
    marker = WITNESSES / "development_smoke.json"
    if marker.exists():
        payload = json.loads(marker.read_text(encoding="utf-8"))
        if payload.get("passed") and SVT_EXPECTED in (payload.get("svt_version_line") or ""):
            log("reuse development smoke")
            return payload
    row = next(item for item in sources if item["recording_id"] == "M02_A_R1")
    folder = ARRAYS / "dev_smoke"
    folder.mkdir(parents=True, exist_ok=True)
    short = folder / "M02_A_R1_8.yuv"
    full = ARRAYS / "canonical_full" / "M02_A_R1.yuv"
    size = frame_bytes(int(row["displayed_width"]), int(row["displayed_height"]))
    short.write_bytes(full.read_bytes()[: 8 * size])
    from r2b.codec import decode_pair, encode
    from r2b.rules import profile_by_id

    version = ""
    grain_present = None
    for profile_id in ("E0-Q18", "E1-Q18-D0"):
        profile = profile_by_id(profile_id)
        destination = folder / f"{profile_id}.mp4"
        encoded = encode(short, destination, int(row["displayed_width"]), int(row["displayed_height"]), profile)
        version = encoded["svt_version_line"] or version
        off = folder / f"{profile_id}_off.yuv"
        on = folder / f"{profile_id}_on.yuv"
        decoded = decode_pair(destination, off, on, int(row["displayed_width"]), int(row["displayed_height"]))
        if decoded["frame_count"] != 8:
            raise RuntimeError(f"smoke frame count {decoded['frame_count']}")
        if profile_id == "E0-Q18" and off.read_bytes() != on.read_bytes():
            raise RuntimeError("smoke E0 grain-on/off bytes differ")
        if profile_id == "E1-Q18-D0":
            grain_present = sum(int(frame["film_grain_present"]) != 0 for frame in decoded["frames"])
            if grain_present <= 0:
                raise RuntimeError("smoke F1 produced no grain-present pictures")
    if SVT_EXPECTED not in version:
        raise RuntimeError(f"SVT version {version}")
    for path in folder.iterdir():
        path.unlink()
    folder.rmdir()
    payload = {
        "passed": True,
        "recording_id": "M02_A_R1",
        "frames": 8,
        "svt_version_line": version,
        "svt_matches_r3a": SVT_EXPECTED in version,
        "f1_grain_present_frames": grain_present,
        "scientific_scores_used": False,
    }
    write_json(marker, payload)
    log(f"development smoke {version}")
    return payload


def process_media(sources: list[dict]) -> None:
    from r2b.codec import decode_pair, encode, encode_command
    from r2b.rules import profile_by_id

    checkpoints = []
    for row in sources:
        check_budget(f"media {row['recording_id']}")
        path = MANIFESTS / "checkpoints" / f"{row['recording_id']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            log(f"reuse media {row['recording_id']}")
            checkpoints.append(json.loads(path.read_text(encoding="utf-8")))
            continue
        checkpoints.append(_one_recording(row, profile_by_id, encode, encode_command, decode_pair))
        write_json(path, checkpoints[-1])
    _write_tables(checkpoints)
    _grain_agreement()


def _one_recording(row, profile_by_id, encode, encode_command, decode_pair) -> dict:
    recording = row["recording_id"]
    width, height = int(row["displayed_width"]), int(row["displayed_height"])
    canonical = ARRAYS / "canonical_full" / f"{recording}.yuv"
    canonical_meta = json.loads(canonical.with_suffix(".json").read_text(encoding="utf-8"))
    encoder_rows = []
    decoder_rows = []
    seed_rows = []
    decoded_paths = {}
    ranges = {}
    for profile_id in ("E0-Q18", "E1-Q18-D0"):
        profile = profile_by_id(profile_id)
        destination = BITSTREAMS / f"{recording}_{profile_id}.mp4"
        sidecar = destination.with_suffix(".json")
        command = encode_command(canonical, destination, width, height, profile)
        if destination.exists() and sidecar.exists():
            encoded = json.loads(sidecar.read_text(encoding="utf-8"))
            if encoded.get("source_sha256") != canonical_meta["sha256"]:
                raise RuntimeError(f"bitstream source changed for {destination.name}")
            log(f"reuse bitstream {destination.name}")
        else:
            log(f"encode {destination.name}")
            temporary = destination.with_suffix(".partial.mp4")
            temporary.unlink(missing_ok=True)
            produced = encode(canonical, temporary, width, height, profile)
            temporary.replace(destination)
            encoded = {
                "source_sha256": canonical_meta["sha256"],
                "profile_id": profile_id,
                "command": produced["command"],
                "svt_version_line": produced["svt_version_line"],
                "film_grain_line": produced["film_grain_line"],
                "bitstream_sha256": sha256_file(destination),
            }
            write_json(sidecar, encoded)
            (LOGS / "encode").mkdir(parents=True, exist_ok=True)
            (LOGS / "encode" / f"{destination.stem}.log").write_text(
                f"{encoded['svt_version_line']}\n{encoded.get('film_grain_line') or ''}\n",
                encoding="utf-8",
            )
        if SVT_EXPECTED not in (encoded.get("svt_version_line") or ""):
            raise RuntimeError(f"unexpected SVT version {encoded.get('svt_version_line')}")
        probed = _probe(destination)
        from r2b.color import range_decision

        decision = range_decision(
            probed.get("pix_fmt"), probed.get("color_range"), probed.get("color_space"),
            probed.get("color_primaries"), probed.get("color_transfer"),
        )
        ranges[profile_id] = decision
        if int(probed["width"]) != width or int(probed["height"]) != height:
            raise RuntimeError(f"bitstream geometry {destination.name} {probed}")
        off_path = ARRAYS / "decoded_full" / f"{recording}_{profile_id}_off.yuv"
        on_path = ARRAYS / "decoded_full" / f"{recording}_{profile_id}_on.yuv"
        decoded_side = off_path.with_suffix(".json")
        if off_path.exists() and on_path.exists() and decoded_side.exists():
            decoded = json.loads(decoded_side.read_text(encoding="utf-8"))
            if decoded.get("bitstream_sha256") != encoded["bitstream_sha256"]:
                raise RuntimeError(f"decode does not match bitstream {destination.name}")
            log(f"reuse decode {recording} {profile_id}")
        else:
            log(f"decode {recording} {profile_id}")
            decoded = decode_pair(destination, off_path, on_path, width, height)
            decoded["bitstream_sha256"] = encoded["bitstream_sha256"]
            write_json(decoded_side, {key: value for key, value in decoded.items() if key != "frames"} | {"frames": decoded["frames"]})
        if int(decoded["frame_count"]) != KEEP_FRAMES:
            raise RuntimeError(f"decoder frames {decoded['frame_count']} for {recording} {profile_id}")
        off_sha = sha256_file(off_path)
        on_sha = sha256_file(on_path)
        difference = _difference(off_path, on_path, off_sha, on_sha)
        present = sum(int(frame["film_grain_present"]) != 0 for frame in decoded["frames"])
        encoder_rows.append({
            "recording_id": recording,
            "profile_id": profile_id,
            "family": profile["family"],
            "condition": "F0" if profile_id == "E0-Q18" else "F1",
            "width": width,
            "height": height,
            "crf": profile["crf"],
            "preset": 6,
            "film_grain": profile["film_grain"],
            "denoise": "" if profile["denoise"] is None else profile["denoise"],
            "threads": 1,
            "fps": 15,
            "command": " ".join(command),
            "svt_version_line": encoded["svt_version_line"],
            "film_grain_line": encoded.get("film_grain_line") or "",
            "bitstream_sha256": encoded["bitstream_sha256"],
            "bitstream_bytes": destination.stat().st_size,
            "source_sha256": canonical_meta["sha256"],
            "svt_matches_historical_r3a": True,
        })
        decoder_rows.append({
            "recording_id": recording,
            "profile_id": profile_id,
            "bitstream_sha256": encoded["bitstream_sha256"],
            "off_sha256": off_sha,
            "on_sha256": on_sha,
            "frame_count": KEEP_FRAMES,
            "width": width,
            "height": height,
            "pix_fmt": "yuv420p",
            "dav1d_version": decoded["dav1d_version"],
            "decoded_range_mode": decision["mode"],
            "decoded_range_name": decision["name"],
            "decoder_on_off_byte_equal": difference["byte_equal"],
            "decoder_grain_max_abs_all_planes": difference["max_abs"],
            "decoder_grain_sum_square_all_planes": difference["sum_square"],
            "grain_present_frames": present,
            "reproduction": f"decode_pair({destination.name}, off, on, {width}, {height})",
        })
        for frame in decoded["frames"]:
            seed_rows.append({"recording_id": recording, "profile_id": profile_id, "bitstream_sha256": encoded["bitstream_sha256"], **frame})
        decoded_paths[profile_id] = {"off": off_path, "on": on_path, "off_sha": off_sha, "on_sha": on_sha}
        if profile_id == "E0-Q18" and not (difference["byte_equal"] and difference["max_abs"] == 0 and difference["sum_square"] == 0 and present == 0):
            raise RuntimeError(f"E0 negative control failed for {recording}: {difference} present={present}")
    matched = _difference(
        decoded_paths["E0-Q18"]["off"],
        decoded_paths["E1-Q18-D0"]["off"],
        decoded_paths["E0-Q18"]["off_sha"],
        decoded_paths["E1-Q18-D0"]["off_sha"],
    )
    spatial = _spatial_outputs(row, decoded_paths, width, height, ranges)
    delivery = _delivery(row, decoded_paths["E1-Q18-D0"], width, height, ranges["E1-Q18-D0"])
    grain = _grain_rows(row, spatial)
    for profile_id in decoded_paths:
        for kind in ("off", "on"):
            path = decoded_paths[profile_id][kind]
            path.unlink(missing_ok=True)
            path.with_suffix(".json").unlink(missing_ok=True)
    return {
        "recording_id": recording,
        "encoder": encoder_rows,
        "decoder": decoder_rows,
        "seeds": seed_rows,
        "control": decoder_rows[0],
        "matched_base": {"recording_id": recording, **matched},
        "spatial": spatial,
        "delivery_encoder": delivery["encoder"],
        "delivery_decoder": delivery["decoder"],
        "grain": grain,
        "full_decode_released_after_hash_and_derived_arrays": True,
    }


def _spatial_outputs(row: dict, decoded_paths: dict, width: int, height: int, ranges: dict) -> list[dict]:
    recording = row["recording_id"]
    crop_x, crop_y = int(row["crop_x"]) if "crop_x" in row else _crop_of(recording)
    outputs = []
    specs = [
        ("FULL_CENTER", "E1-Q18-D0", "off", "B", crop_x, crop_y, WIDTH, HEIGHT),
        ("FULL_CENTER", "E1-Q18-D0", "on", "G", crop_x, crop_y, WIDTH, HEIGHT),
        ("FULL_COMMON_ORIGIN", "E1-Q18-D0", "off", "B", 128, 128, WIDTH, HEIGHT),
        ("FULL_COMMON_ORIGIN", "E1-Q18-D0", "on", "G", 128, 128, WIDTH, HEIGHT),
        ("FULL_CENTER", "E0-Q18", "off", "E0", crop_x, crop_y, WIDTH, HEIGHT),
        ("FULL_COMMON_ORIGIN", "E0-Q18", "off", "E0", 128, 128, WIDTH, HEIGHT),
    ]
    for condition, profile_id, mode, rep, x_pos, y_pos, out_w, out_h in specs:
        source = decoded_paths[profile_id][mode]
        destination = ARRAYS / "crops" / f"{recording}_{condition}_{rep}.yuv"
        crop_file(source, destination, width, height, x_pos, y_pos, out_w, out_h, KEEP_FRAMES)
        profile_range = ranges["E0-Q18"] if rep == "E0" else ranges["E1-Q18-D0"]
        _write_range(destination, profile_range)
        outputs.append(_crop_record(recording, condition, rep, destination, x_pos, y_pos, out_w, out_h, "even_yuv420_crop", profile_range["mode"]))
    center_b = ARRAYS / "crops" / f"{recording}_FULL_CENTER_B.yuv"
    center_e0 = ARRAYS / "crops" / f"{recording}_FULL_CENTER_E0.yuv"
    e0_alias = center_e0.read_bytes() == center_b.read_bytes()
    outputs.append({
        "recording_id": recording,
        "condition": "FULL_CENTER",
        "representation": "E0_versus_B",
        "byte_equal_to_matched_base_crop": e0_alias,
        "operation": "matched_base_crop_comparison",
    })
    for rep in ("B", "G"):
        source = ARRAYS / "crops" / f"{recording}_FULL_CENTER_{rep}.yuv"
        destination = ARRAYS / "crops" / f"{recording}_FULL_CENTER_HALF_{rep}.yuv"
        resample_file(source, destination, WIDTH, HEIGHT, KEEP_FRAMES)
        _write_range(destination, ranges["E1-Q18-D0"])
        outputs.append(_crop_record(
            recording, "FULL_CENTER_HALF", rep, destination, crop_x, crop_y, HALF_WIDTH, HALF_HEIGHT,
            "2x2_area_mean_rint_half_to_even", ranges["E1-Q18-D0"]["mode"],
        ))
    if e0_alias:
        half_b = ARRAYS / "crops" / f"{recording}_FULL_CENTER_HALF_B.yuv"
        half_e0 = ARRAYS / "crops" / f"{recording}_FULL_CENTER_HALF_E0.yuv"
        half_e0.write_bytes(half_b.read_bytes())
    else:
        source = ARRAYS / "crops" / f"{recording}_FULL_CENTER_E0.yuv"
        destination = ARRAYS / "crops" / f"{recording}_FULL_CENTER_HALF_E0.yuv"
        resample_file(source, destination, WIDTH, HEIGHT, KEEP_FRAMES)
    half_e0_path = ARRAYS / "crops" / f"{recording}_FULL_CENTER_HALF_E0.yuv"
    _write_range(half_e0_path, ranges["E0-Q18"])
    outputs.append(_crop_record(
        recording, "FULL_CENTER_HALF", "E0", half_e0_path,
        crop_x, crop_y, HALF_WIDTH, HALF_HEIGHT, "2x2_area_mean_rint_half_to_even", ranges["E0-Q18"]["mode"],
    ))
    return outputs


def _delivery(row: dict, paths: dict, width: int, height: int, range_decision_row: dict) -> dict:
    recording = row["recording_id"]
    encoder_rows = []
    decoder_rows = []
    crop_x, crop_y = _crop_of(recording)
    for mode, rep in (("off", "B"), ("on", "G")):
        source = paths[mode]
        destination = BITSTREAMS / f"{recording}_F1_{mode}_x264.mp4"
        command = _h264_command(source, destination, width, height, range_decision_row["mode"])
        sidecar = destination.with_suffix(".json")
        if not (destination.exists() and sidecar.exists()):
            log(f"h264 {destination.name}")
            _run(command)
            write_json(sidecar, {"command": command, "source_sha256": sha256_file(source), "range_mode": range_decision_row["mode"]})
        probed = _probe(destination)
        if probed.get("codec_name") != "h264":
            raise RuntimeError(f"{destination.name} codec {probed.get('codec_name')}")
        if int(probed["width"]) != width or int(probed["height"]) != height:
            raise RuntimeError(f"{destination.name} geometry {probed}")
        decoded = ARRAYS / "decoded_full" / f"{recording}_x264_{mode}.yuv"
        decode_command = [
            _ffmpeg(), "-y", "-hide_banner", "-loglevel", "error", "-nostdin",
            "-i", str(destination), "-an", "-f", "rawvideo", "-pix_fmt", "yuv420p", str(decoded),
        ]
        if not decoded.exists() or decoded.stat().st_size != KEEP_FRAMES * frame_bytes(width, height):
            _run(decode_command)
        if decoded.stat().st_size != KEEP_FRAMES * frame_bytes(width, height):
            raise RuntimeError(f"h264 decode size {decoded}")
        crop = ARRAYS / "crops" / f"{recording}_DELIVERY_CENTER_{rep}.yuv"
        crop_file(decoded, crop, width, height, crop_x, crop_y, WIDTH, HEIGHT, KEEP_FRAMES)
        _write_range(crop, range_decision_row)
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
            "range_mode": range_decision_row["mode"],
            "range_name": range_decision_row["name"],
            "color_range_metadata": "pc" if range_decision_row["mode"] == "full" else "tv",
            "command": " ".join(command),
            "bitstream_sha256": sha256_file(destination),
            "bitstream_bytes": destination.stat().st_size,
            "probed_codec": probed.get("codec_name"),
            "probed_color_range": probed.get("color_range"),
            "probed_frames": probed.get("nb_frames"),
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


def _grain_rows(row: dict, spatial: list[dict]) -> list[dict]:
    recording = row["recording_id"]
    rows = []
    pairs = [
        ("PRECROP_CENTER", R3A / "arrays" / "decoded" / f"{recording}_E1-Q18-D0_off.yuv", R3A / "arrays" / "decoded" / f"{recording}_E1-Q18-D0_on.yuv", WIDTH, HEIGHT, "direct_decoder_grain"),
        ("FULL_CENTER", ARRAYS / "crops" / f"{recording}_FULL_CENTER_B.yuv", ARRAYS / "crops" / f"{recording}_FULL_CENTER_G.yuv", WIDTH, HEIGHT, "direct_decoder_grain"),
        ("FULL_COMMON_ORIGIN", ARRAYS / "crops" / f"{recording}_FULL_COMMON_ORIGIN_B.yuv", ARRAYS / "crops" / f"{recording}_FULL_COMMON_ORIGIN_G.yuv", WIDTH, HEIGHT, "direct_decoder_grain"),
        ("FULL_CENTER_HALF", ARRAYS / "crops" / f"{recording}_FULL_CENTER_HALF_B.yuv", ARRAYS / "crops" / f"{recording}_FULL_CENTER_HALF_G.yuv", HALF_WIDTH, HALF_HEIGHT, "direct_decoder_grain"),
        ("DELIVERY_CENTER", ARRAYS / "crops" / f"{recording}_DELIVERY_CENTER_B.yuv", ARRAYS / "crops" / f"{recording}_DELIVERY_CENTER_G.yuv", WIDTH, HEIGHT, "UPSTREAM_DECODER_ASSOCIATED_DELIVERY_CHANGE"),
    ]
    for condition, base, rendered, out_w, out_h, kind in pairs:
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
    return {
        "pattern": pattern,
        "pooled": float(np.mean(energies)),
        "mean_pattern_energy": float(np.mean(np.square(pattern))),
        "max_abs": max_abs,
    }


def _grain_agreement() -> None:
    from pce_scores import zero_lag_ncc

    rows = []
    energy = read_energy_rows()
    by_key = {(row["recording_id"], row["condition"]): row for row in energy}
    recordings = sorted({row["recording_id"] for row in energy})
    meta = {row["recording_id"]: row for row in energy}
    for condition in ("PRECROP_CENTER", "FULL_CENTER", "FULL_COMMON_ORIGIN", "FULL_CENTER_HALF", "DELIVERY_CENTER"):
        group = [recording for recording in recordings if (recording, condition) in by_key]
        for index, left in enumerate(group):
            for right in group[index + 1:]:
                if meta[left]["role"] != meta[right]["role"]:
                    continue
                left_pattern = np.load(ROOT_PATTERN(left, condition))
                right_pattern = np.load(ROOT_PATTERN(right, condition))
                centered_left = left_pattern - left_pattern.mean()
                centered_right = right_pattern - right_pattern.mean()
                covariance = float(np.mean(centered_left * centered_right))
                left_geo = (meta[left]["width"], meta[left]["height"])
                same_geometry = left_geo == (meta[right]["width"], meta[right]["height"])
                rows.append({
                    "left_recording": left,
                    "right_recording": right,
                    "role": meta[left]["role"],
                    "condition": condition,
                    "same_model": meta[left]["model_id"] == meta[right]["model_id"],
                    "same_device": meta[left]["device_key"] == meta[right]["device_key"],
                    "equal_geometry": same_geometry,
                    "different_geometry": not same_geometry,
                    "grain_ncc": zero_lag_ncc(left_pattern, right_pattern),
                    "grain_covariance": covariance,
                    "definition": meta[left]["definition"],
                    "width": meta[left]["width"],
                    "height": meta[left]["height"],
                    "content_and_coordinate_both_change_between_S1_and_S2": condition == "FULL_COMMON_ORIGIN",
                })
    write_union(RESULTS / "grain_agreement_results.csv", rows)


def read_energy_rows() -> list[dict]:
    from r4b.common import read_csv

    path = RESULTS / "grain_energy_results.csv"
    if path.exists():
        return read_csv(path)
    return []


def ROOT_PATTERN(recording: str, condition: str) -> Path:
    return ARRAYS / "grain" / f"{recording}_{condition}.npy"


def _write_tables(checkpoints: list[dict]) -> None:
    write_union(RESULTS / "av1_encoder_manifest.csv", [row for item in checkpoints for row in item["encoder"]])
    write_union(RESULTS / "av1_decoder_output_manifest.csv", [row for item in checkpoints for row in item["decoder"]])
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
    versions = sorted({row["svt_version_line"] for item in checkpoints for row in item["encoder"]})
    write_json(RESULTS / "encoder_environment_manifest.json", {
        "svt_version_lines": versions,
        "svt_matches_historical_r3a_string": all(SVT_EXPECTED in line for line in versions),
        "historical_r3a_string": SVT_EXPECTED,
        "preset": 6,
        "crf": 18,
        "h264": {"codec": "libx264", "preset": "fast", "crf": 23, "threads": 1},
        "profiles": ["E0-Q18", "E1-Q18-D0"],
        "new_av1_bitstreams": 32,
        "new_h264_bitstreams": 32,
    })


def _crop_of(recording: str) -> tuple[int, int]:
    from r4b.common import read_csv

    for row in read_csv(RESULTS / "full_resolution_geometry_manifest.csv"):
        if row["recording_id"] == recording:
            return int(row["crop_x"]), int(row["crop_y"])
    raise KeyError(recording)


def _write_range(path: Path, decision: dict) -> None:
    write_json(path.with_suffix(".range.json"), {"mode": decision["mode"], "name": decision["name"]})


def _crop_record(recording, condition, rep, path: Path, x_pos, y_pos, out_w, out_h, operation: str, range_mode: str = "") -> dict:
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


def _difference(left: Path, right: Path, left_sha: str, right_sha: str) -> dict:
    if left_sha == right_sha:
        return {"byte_equal": True, "max_abs": 0, "sum_square": 0, "sum_abs": 0, "unequal_samples": 0, "frame_hash_mismatches": 0}
    max_abs = 0
    sum_square = 0
    sum_abs = 0
    unequal = 0
    frame_mismatch = 0
    size = left.stat().st_size
    if size != right.stat().st_size:
        return {"byte_equal": False, "max_abs": None, "sum_square": None, "sum_abs": None, "unequal_samples": None, "frame_hash_mismatches": None}
    with left.open("rb") as left_handle, right.open("rb") as right_handle:
        while True:
            chunk_a = left_handle.read(1 << 20)
            chunk_b = right_handle.read(len(chunk_a))
            if not chunk_a:
                break
            if chunk_a != chunk_b:
                frame_mismatch += 1
                array_a = np.frombuffer(chunk_a, dtype=np.uint8).astype(np.int16)
                array_b = np.frombuffer(chunk_b, dtype=np.uint8).astype(np.int16)
                diff = np.abs(array_a - array_b)
                unequal += int(np.count_nonzero(diff))
                sum_abs += int(diff.sum())
                sum_square += int(np.square(diff, dtype=np.int64).sum())
                max_abs = max(max_abs, int(diff.max()))
    return {
        "byte_equal": False,
        "max_abs": max_abs,
        "sum_square": sum_square,
        "sum_abs": sum_abs,
        "unequal_samples": unequal,
        "chunk_mismatches": frame_mismatch,
    }


def _h264_command(source: Path, destination: Path, width: int, height: int, range_mode: str) -> list[str]:
    color_range = "pc" if range_mode == "full" else "tv"
    fullrange = "1" if range_mode == "full" else "0"
    destination.parent.mkdir(parents=True, exist_ok=True)
    return [
        _ffmpeg(), "-y", "-hide_banner", "-loglevel", "error", "-nostdin",
        "-f", "rawvideo", "-pixel_format", "yuv420p", "-video_size", f"{width}x{height}",
        "-framerate", "15", "-i", str(source), "-an",
        "-c:v", "libx264", "-preset", "fast", "-crf", "23", "-threads", "1",
        "-pix_fmt", "yuv420p", "-color_range", color_range,
        "-x264-params", f"fullrange={fullrange}",
        str(destination),
    ]


def _ffmpeg() -> str:
    from r2b.common import tool

    return tool("ffmpeg")


def _run(command: list[str]) -> None:
    from r2b.common import command_env

    completed = subprocess.run(command, capture_output=True, text=True, check=False, env=command_env())
    if completed.returncode != 0:
        raise RuntimeError((completed.stderr or completed.stdout)[-2000:])


def _probe(path: Path) -> dict:
    from r2b.geometry import probe_source

    return probe_source(path)
