"""Canonical S640 extraction. No resize, no loop, no score-guided crop."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from .common import ARRAYS, DATA, RESULTS, log, read_csv, sha256_bytes, sha256_file, write_csv, write_json
from .rules import HEIGHT, KEEP_FRAMES, SKIP_FRAMES, WIDTH


def extract_all() -> None:
    from r2b.color import synthetic_patch_report
    from r2b.common import command_env, frame_bytes, tool
    from r2b.geometry import even_center_crop, ffmpeg_raw, probe_source

    rows = read_csv(RESULTS / "registered_source_selection.csv")
    if len(rows) != 32:
        raise RuntimeError(f"canonical extraction expected 32 registered recordings, found {len(rows)}")
    geometry_rows = []
    frame_rows = []
    color_rows = []
    report = synthetic_patch_report()
    if not all(case["pass"] for case in report["cases"]):
        raise RuntimeError(f"synthetic color patch failed: {report}")
    from .common import check_budget

    for row in rows:
        check_budget(f"canonical {row['recording_id']}")
        source = Path(row["local_path"]) if "local_path" in row and row["local_path"] else _selected_file(row)
        if not source.exists():
            source = _selected_file(row)
        probed = probe_source(source)
        display_w = int(row["displayed_width"]) if "displayed_width" in row else None
        display_h = int(row["displayed_height"]) if "displayed_height" in row else None
        if display_w is None or display_h is None:
            raise RuntimeError(f"missing displayed geometry for {row['recording_id']}")
        crop_x, crop_y = even_center_crop(display_w, display_h, WIDTH, HEIGHT)
        destination = ARRAYS / "canonical" / f"{row['recording_id']}.yuv"
        meta_path = destination.with_suffix(".json")
        source_sha = sha256_file(source)
        if source_sha != row["sha256"]:
            raise RuntimeError(f"source hash changed for {row['recording_id']}")
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
        if not (meta and meta.get("complete") and meta.get("source_sha256") == source_sha and destination.exists()):
            log(f"extract {row['recording_id']}")
            _range_byte_check(source, probed, crop_x, crop_y, row["recording_id"])
            command = ffmpeg_raw(source, destination, WIDTH, HEIGHT, crop_x, crop_y, SKIP_FRAMES, SKIP_FRAMES + KEEP_FRAMES - 1, "yuv420p")
            _assert_identity(source, destination, crop_x, crop_y)
            meta = {
                "complete": True,
                "recording_id": row["recording_id"],
                "source_sha256": source_sha,
                "sha256": sha256_file(destination),
                "bytes": destination.stat().st_size,
                "command": command,
                "range_mode": row["range_mode"],
                "range_name": row["range_name"],
                "crop_x": crop_x,
                "crop_y": crop_y,
                "width": WIDTH,
                "height": HEIGHT,
                "skip_frames": SKIP_FRAMES,
                "keep_frames": KEEP_FRAMES,
                "playback_fps": 15,
                "playback_rate_is_capture_rate": False,
            }
            write_json(meta_path, meta)
        else:
            log(f"reuse canonical {row['recording_id']}")
        table = _frame_table(source, tool, command_env)
        size = frame_bytes(WIDTH, HEIGHT)
        payload = destination.read_bytes()
        if len(payload) != KEEP_FRAMES * size:
            raise RuntimeError(f"{row['recording_id']} canonical size {len(payload)}")
        digests = []
        for local in range(KEEP_FRAMES):
            native_index = SKIP_FRAMES + local
            frame = payload[local * size:(local + 1) * size]
            digest = sha256_bytes(frame)
            digests.append(digest)
            info = table[native_index] if native_index < len(table) else {}
            frame_rows.append({
                "recording_id": row["recording_id"],
                "model_id": row["model_id"],
                "device_id": row["device_id"],
                "role": row["role"],
                "local_index": local,
                "native_index": native_index,
                "pts": info.get("pts", ""),
                "pts_time": info.get("pts_time", ""),
                "pict_type": info.get("pict_type", ""),
                "sha256": digest,
                "canonical_sha256": meta["sha256"],
            })
        geometry_rows.append({
            "recording_id": row["recording_id"],
            "model_id": row["model_id"],
            "device_id": row["device_id"],
            "device_key": row["device_key"],
            "role": row["role"],
            "assignment": row["assignment"],
            "source_sha256": source_sha,
            "canonical_sha256": meta["sha256"],
            "displayed_width": display_w,
            "displayed_height": display_h,
            "crop_x": crop_x,
            "crop_y": crop_y,
            "out_width": WIDTH,
            "out_height": HEIGHT,
            "skip_frames": SKIP_FRAMES,
            "keep_frames": KEEP_FRAMES,
            "range_mode": row["range_mode"],
            "range_name": row["range_name"],
            "pix_fmt": row.get("pix_fmt", ""),
            "rotation": row.get("rotation", ""),
            "stabilization_note": row.get("stabilization_note", ""),
            "sensor_alignment": "displayed_geometry_is_not_sensor_alignment",
        })
        color_rows.append({
            "recording_id": row["recording_id"],
            "range_mode": row["range_mode"],
            "range_name": row["range_name"],
            "range_metadata_source": row.get("range_metadata_source", ""),
            "container_range_conflict": row.get("container_range_conflict", ""),
            "pix_fmt": row.get("pix_fmt", ""),
            "color_range": row.get("color_range", ""),
            "color_space": row.get("color_space", ""),
            "decoder_color_range": row.get("decoder_color_range", ""),
            "decoder_color_space": row.get("decoder_color_space", ""),
        })
    hashes = {}
    for row in frame_rows:
        hashes.setdefault(row["canonical_sha256"], []).append(row["recording_id"])
    duplicate_sequences = [value for value in hashes.values() if len(set(value)) > 1]
    write_csv(RESULTS / "geometry_manifest.csv", geometry_rows)
    write_csv(RESULTS / "canonical_frame_manifest.csv", frame_rows)
    write_json(RESULTS / "color_conversion_manifest.json", {
        "synthetic_patch_report": report,
        "recordings": color_rows,
        "duplicate_canonical_sequences": duplicate_sequences,
        "rule": "explicit full range is not scaled as limited; absent metadata uses documented BT.601 limited fallback; a container yuvj-plus-limited conflict uses the decoded picture color range and does not switch the registered BT.601 coefficients",
    })
    if duplicate_sequences:
        log(f"duplicate canonical sequences: {duplicate_sequences}")


def _selected_file(row: dict) -> Path:
    directory = DATA / "selected_native" / row["recording_id"]
    files = [path for path in directory.iterdir() if path.is_file()]
    if len(files) != 1:
        raise RuntimeError(f"expected one selected file for {row['recording_id']}")
    return files[0]


def _range_byte_check(source: Path, probed: dict, crop_x: int, crop_y: int, recording_id: str) -> None:
    from r2b.geometry import ffmpeg_raw

    pix = (probed.get("pix_fmt") or "").lower()
    if pix not in {"yuv420p", "yuvj420p"}:
        log(f"{recording_id} source pix_fmt {pix} will be stored as registered yuv420p")
        return
    native = ARRAYS / "canonical" / f"{recording_id}.range_native.yuv"
    plain = ARRAYS / "canonical" / f"{recording_id}.range_yuv420p.yuv"
    ffmpeg_raw(source, native, WIDTH, HEIGHT, crop_x, crop_y, SKIP_FRAMES, SKIP_FRAMES, pix)
    ffmpeg_raw(source, plain, WIDTH, HEIGHT, crop_x, crop_y, SKIP_FRAMES, SKIP_FRAMES, "yuv420p")
    equal = native.read_bytes() == plain.read_bytes()
    native.unlink(missing_ok=True)
    plain.unlink(missing_ok=True)
    if not equal:
        raise RuntimeError(f"{recording_id} ffmpeg changed {pix} samples while writing yuv420p")


def _assert_identity(source: Path, bank: Path, crop_x: int, crop_y: int) -> None:
    from r2b.common import frame_bytes
    from r2b.geometry import ffmpeg_raw

    alone = bank.with_suffix(".identity.yuv")
    ffmpeg_raw(source, alone, WIDTH, HEIGHT, crop_x, crop_y, SKIP_FRAMES, SKIP_FRAMES, "yuv420p")
    size = frame_bytes(WIDTH, HEIGHT)
    embedded = bank.read_bytes()[:size]
    if embedded != alone.read_bytes():
        alone.unlink(missing_ok=True)
        raise RuntimeError(f"frame identity failed for {bank.name}")
    alone.unlink(missing_ok=True)


def _frame_table(source: Path, tool, command_env) -> list[dict]:
    command = [
        tool("ffprobe"), "-v", "error", "-select_streams", "v:0",
        "-read_intervals", f"%+#{SKIP_FRAMES + KEEP_FRAMES}", "-show_frames",
        "-show_entries", "frame=pict_type,pts_time,pts,best_effort_timestamp_time",
        "-of", "json", str(source),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False, env=command_env())
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr[-1500:])
    frames = json.loads(completed.stdout).get("frames") or []
    rows = []
    for index, frame in enumerate(frames):
        rows.append({
            "pts": frame.get("pts"),
            "pts_time": frame.get("pts_time") or frame.get("best_effort_timestamp_time"),
            "pict_type": frame.get("pict_type"),
        })
    return rows


def load_rgb_frames(path: Path, mode: str, count: int) -> list[np.ndarray]:
    from r2b.color import yuv420p_to_rgb
    from r2b.common import frame_bytes

    size = frame_bytes(WIDTH, HEIGHT)
    payload = path.read_bytes()
    if len(payload) < count * size:
        raise RuntimeError(f"{path} is shorter than {count} frames")
    frames = []
    for index in range(count):
        frames.append(yuv420p_to_rgb(payload[index * size:(index + 1) * size], HEIGHT, WIDTH, mode))
    return frames
