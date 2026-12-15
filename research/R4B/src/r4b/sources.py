"""Registered R1/P1 sources, full-resolution canonical frames, and historical crop identity."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from r4b.common import ARRAYS, MANIFESTS, R3A, RESULTS, log, read_csv, sha256_bytes, sha256_file, write_csv, write_json
from r4b.protocol import DISPLAYED_GEOMETRY, FRAME_END, HEIGHT, KEEP_FRAMES, SKIP_FRAMES, WIDTH
from r4b.yuv import crop_frame, frame_bytes


def build_sources() -> list[dict]:
    from r2b.color import synthetic_patch_report
    from r2b.common import command_env, tool
    from r2b.geometry import even_center_crop, probe_source

    selection = read_csv(R3A / "results" / "registered_source_selection.csv")
    chosen = [row for row in selection if row["role"] in {"R1", "P1"}]
    if len(chosen) != 16:
        raise RuntimeError(f"expected 16 R1/P1 recordings, found {len(chosen)}")
    historical_geometry = {row["recording_id"]: row for row in read_csv(R3A / "results" / "geometry_manifest.csv")}
    historical_frames = {}
    for row in read_csv(R3A / "results" / "canonical_frame_manifest.csv"):
        if row["role"] in {"R1", "P1"}:
            historical_frames.setdefault(row["recording_id"], {})[int(row["local_index"])] = row["sha256"]
    report = synthetic_patch_report()
    if not report["pass"]:
        raise RuntimeError(f"synthetic color patch failed: {report}")
    source_rows = []
    geometry_rows = []
    frame_rows = []
    equivalence_rows = []
    matched_frames = 0
    for row in chosen:
        source = Path(row["local_path"])
        digest = sha256_file(source)
        if digest != row["sha256"]:
            raise RuntimeError(f"source hash changed for {row['recording_id']}")
        probed = probe_source(source)
        model = row["model_id"]
        expected_w, expected_h = DISPLAYED_GEOMETRY[model]
        display_w, display_h = int(row["displayed_width"]), int(row["displayed_height"])
        if (display_w, display_h) != (expected_w, expected_h):
            raise RuntimeError(f"{row['recording_id']} displayed {display_w}x{display_h}")
        if int(probed["width"]) != int(row["stored_width"]) or int(probed["height"]) != int(row["stored_height"]):
            raise RuntimeError(f"{row['recording_id']} stored geometry changed")
        if int(row["frame_count"]) < FRAME_END + 1:
            raise RuntimeError(f"{row['recording_id']} has too few frames")
        crop_x, crop_y = even_center_crop(display_w, display_h, WIDTH, HEIGHT)
        historical = historical_geometry[row["recording_id"]]
        if int(historical["crop_x"]) != crop_x or int(historical["crop_y"]) != crop_y:
            raise RuntimeError(f"{row['recording_id']} historical crop differs from even_center_crop")
        _range_check(source, probed, row["recording_id"], display_w, display_h)
        canonical = _extract_full(source, row, display_w, display_h, digest)
        equivalence, frame_info = _compare_crop(
            canonical, row, historical_frames[row["recording_id"]], display_w, display_h, crop_x, crop_y,
        )
        matched_frames += equivalence["matching_frames"]
        if equivalence["matching_frames"] != KEEP_FRAMES:
            _diagnose(source, row, display_w, display_h, crop_x, crop_y)
            raise RuntimeError(f"historical crop mismatch for {row['recording_id']}: {equivalence}")
        source_rows.append({
            "recording_id": row["recording_id"],
            "model_id": model,
            "device_id": row["device_id"],
            "device_key": row["device_key"],
            "cohort": row["cohort"],
            "role": row["role"],
            "assignment": row["assignment"],
            "local_path": row["local_path"],
            "source_sha256": digest,
            "filename": row["filename"],
            "range_mode": row["range_mode"],
            "range_name": row["range_name"],
            "pix_fmt": row["pix_fmt"],
            "rotation": row.get("rotation", ""),
            "stored_width": int(row["stored_width"]),
            "stored_height": int(row["stored_height"]),
            "displayed_width": display_w,
            "displayed_height": display_h,
            "frame_count": int(row["frame_count"]),
            "enrollment_independent_of_probe": True,
        })
        geometry_rows.append({
            "recording_id": row["recording_id"],
            "displayed_width": display_w,
            "displayed_height": display_h,
            "stored_width": int(row["stored_width"]),
            "stored_height": int(row["stored_height"]),
            "full_canonical_sha256": canonical["sha256"],
            "full_canonical_bytes": canonical["bytes"],
            "crop_x": crop_x,
            "crop_y": crop_y,
            "crop_width": WIDTH,
            "crop_height": HEIGHT,
            "common_origin_x": 128,
            "common_origin_y": 128,
            "resized_before_encode": False,
            "range_mode": row["range_mode"],
            "range_name": row["range_name"],
        })
        frame_rows.extend(frame_info)
        equivalence_rows.append(equivalence)
        log(f"source {row['recording_id']} crop-match {equivalence['matching_frames']}")
    if matched_frames != 16 * KEEP_FRAMES:
        raise RuntimeError(f"crop-frame matches {matched_frames}")
    roles = {}
    for row in source_rows:
        roles.setdefault(row["device_key"], set()).add(row["role"])
    if any(roles[key] != {"R1", "P1"} for key in roles) or len(roles) != 8:
        raise RuntimeError(f"enrollment/probe pairing is incomplete: {roles}")
    write_csv(RESULTS / "registered_source_manifest.csv", source_rows)
    write_csv(MANIFESTS / "registered_source_manifest.csv", source_rows)
    write_csv(RESULTS / "full_resolution_geometry_manifest.csv", geometry_rows)
    write_csv(RESULTS / "canonical_frame_manifest.csv", frame_rows)
    write_csv(RESULTS / "historical_crop_equivalence.csv", equivalence_rows)
    write_json(RESULTS / "color_range_check.json", {"synthetic_patch_pass": True, "recordings": len(source_rows)})
    return source_rows


def _extract_full(source: Path, row: dict, width: int, height: int, source_sha: str) -> dict:
    destination = ARRAYS / "canonical_full" / f"{row['recording_id']}.yuv"
    sidecar = destination.with_suffix(".json")
    expected = KEEP_FRAMES * frame_bytes(width, height)
    if destination.exists() and sidecar.exists() and destination.stat().st_size == expected:
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
        if meta.get("source_sha256") == source_sha and meta.get("sha256") == sha256_file(destination):
            log(f"reuse full canonical {row['recording_id']}")
            return meta
    from r2b.common import command_env, tool

    vf = f"select='between(n,{SKIP_FRAMES},{FRAME_END})'"
    if "scale" in vf or "crop" in vf:
        raise RuntimeError("full-resolution extraction must not scale or crop")
    command = [
        tool("ffmpeg"), "-y", "-hide_banner", "-loglevel", "error", "-nostdin", "-autorotate",
        "-i", str(source), "-fps_mode", "passthrough", "-an",
        "-vf", vf, "-frames:v", str(KEEP_FRAMES),
        "-f", "rawvideo", "-pix_fmt", "yuv420p", str(destination),
    ]
    log(f"extract full {row['recording_id']}")
    completed = subprocess.run(command, capture_output=True, text=True, check=False, env=command_env())
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr[-1500:])
    if destination.stat().st_size != expected:
        raise RuntimeError(f"{row['recording_id']} full canonical size {destination.stat().st_size} != {expected}")
    meta = {
        "recording_id": row["recording_id"],
        "source_sha256": source_sha,
        "sha256": sha256_file(destination),
        "bytes": destination.stat().st_size,
        "width": width,
        "height": height,
        "frames": KEEP_FRAMES,
        "command": command,
        "resized": False,
        "range_mode": row["range_mode"],
    }
    write_json(sidecar, meta)
    return meta


def _compare_crop(canonical: dict, row: dict, historical: dict, width: int, height: int, crop_x: int, crop_y: int) -> tuple[dict, list[dict]]:
    path = ARRAYS / "canonical_full" / f"{row['recording_id']}.yuv"
    historical_path = R3A / "arrays" / "canonical" / f"{row['recording_id']}.yuv"
    historical_bytes = historical_path.read_bytes()
    size = frame_bytes(width, height)
    out_size = frame_bytes(WIDTH, HEIGHT)
    frames = []
    rebuilt = bytearray()
    payload = path.read_bytes()
    for local in range(KEEP_FRAMES):
        frame = payload[local * size:(local + 1) * size]
        cropped = crop_frame(frame, width, height, crop_x, crop_y, WIDTH, HEIGHT)
        digest = sha256_bytes(cropped)
        historical_digest = historical.get(local)
        frames.append({
            "recording_id": row["recording_id"],
            "local_index": local,
            "native_index": SKIP_FRAMES + local,
            "sha256": digest,
            "historical_sha256": historical_digest,
            "match": digest == historical_digest,
        })
        rebuilt.extend(cropped)
    whole = bytes(rebuilt) == historical_bytes
    return {
        "recording_id": row["recording_id"],
        "matching_frames": sum(item["match"] for item in frames),
        "frame_count": KEEP_FRAMES,
        "whole_file_byte_equal": whole,
        "historical_canonical_sha256": sha256_file(historical_path),
        "crop_x": crop_x,
        "crop_y": crop_y,
        "historical_file_modified": False,
    }, frames


def _range_check(source: Path, probed: dict, recording_id: str, width: int, height: int) -> None:
    pix = (probed.get("pix_fmt") or "").lower()
    if pix not in {"yuv420p", "yuvj420p"}:
        log(f"{recording_id} pix_fmt {pix} stored as yuv420p after the registered conversion")
        return
    from r2b.common import command_env, tool

    native = ARRAYS / "canonical_full" / f"{recording_id}.range_native.yuv"
    plain = ARRAYS / "canonical_full" / f"{recording_id}.range_plain.yuv"
    for destination, fmt in ((native, pix), (plain, "yuv420p")):
        vf = f"select='between(n,{SKIP_FRAMES},{SKIP_FRAMES})'"
        command = [
            tool("ffmpeg"), "-y", "-hide_banner", "-loglevel", "error", "-nostdin", "-autorotate",
            "-i", str(source), "-fps_mode", "passthrough", "-an", "-vf", vf, "-frames:v", "1",
            "-f", "rawvideo", "-pix_fmt", fmt, str(destination),
        ]
        completed = subprocess.run(command, capture_output=True, text=True, check=False, env=command_env())
        if completed.returncode != 0:
            raise RuntimeError(completed.stderr[-800:])
    equal = native.read_bytes() == plain.read_bytes()
    native.unlink(missing_ok=True)
    plain.unlink(missing_ok=True)
    if not equal:
        raise RuntimeError(f"{recording_id} writing {pix} as yuv420p changed sample values")


def _diagnose(source: Path, row: dict, width: int, height: int, crop_x: int, crop_y: int) -> None:
    from r2b.geometry import ffmpeg_raw

    temporary = ARRAYS / "canonical_full" / f"{row['recording_id']}.ffmpeg_crop_check.yuv"
    ffmpeg_raw(source, temporary, WIDTH, HEIGHT, crop_x, crop_y, SKIP_FRAMES, FRAME_END, "yuv420p")
    historical = R3A / "arrays" / "canonical" / f"{row['recording_id']}.yuv"
    same = temporary.read_bytes() == historical.read_bytes()
    temporary.unlink(missing_ok=True)
    log(f"diagnostic ffmpeg crop versus historical {row['recording_id']} byte_equal={same}")
