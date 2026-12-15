"""Geometry-preserving extraction. Crop coordinates follow the historical center-crop rule."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from common import FRAME_BYTES, H, W


def probe_video(path: Path, minimum_frames: int) -> dict:
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries",
        "stream=codec_name,width,height,pix_fmt,color_range,color_space,color_transfer,color_primaries,avg_frame_rate,nb_frames,duration:stream_tags=rotate:stream_side_data=rotation",
        "-of", "json", str(path),
    ]
    completed = subprocess.run(command, capture_output=True, timeout=120)
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.decode(errors="replace")[-1500:])
    meta = json.loads(completed.stdout)
    stream = meta["streams"][0]
    rotations = [int(round(float(stream.get("tags", {}).get("rotate", 0))))]
    rotations += [
        int(round(float(item["rotation"])))
        for item in stream.get("side_data_list", [])
        if "rotation" in item
    ]
    rotation = rotations[-1]
    width, height = int(stream["width"]), int(stream["height"])
    shown_w, shown_h = (height, width) if rotation % 180 else (width, height)
    nb = stream.get("nb_frames")
    frame_count = int(nb) if nb not in (None, "N/A") else None
    compatible = shown_w >= W and shown_h >= H and (frame_count is None or frame_count >= minimum_frames)
    crop_x = ((shown_w - W) // 2) // 2 * 2 if shown_w >= W else None
    crop_y = ((shown_h - H) // 2) // 2 * 2 if shown_h >= H else None
    return {
        "path": str(path),
        "codec_name": stream.get("codec_name"),
        "stored_width": width,
        "stored_height": height,
        "rotation_degrees": rotation,
        "display_width": shown_w,
        "display_height": shown_h,
        "pix_fmt": stream.get("pix_fmt"),
        "color_range": stream.get("color_range"),
        "color_space": stream.get("color_space"),
        "color_transfer": stream.get("color_transfer"),
        "color_primaries": stream.get("color_primaries"),
        "avg_frame_rate": stream.get("avg_frame_rate"),
        "nb_frames": frame_count,
        "duration": stream.get("duration"),
        "crop_x": crop_x,
        "crop_y": crop_y,
        "compatible": compatible,
        "sensor_alignment": "unknown",
        "pixel_crop_convention": "historical even center crop of the displayed frame",
        "note": "Matching crop coordinates do not establish sensor-coordinate alignment under stabilization.",
    }


def extract_yuv(path: Path, geometry: dict, start: int, count: int, destination: Path) -> list[str]:
    if not geometry["compatible"]:
        raise RuntimeError(f"incompatible geometry for {path}")
    end = start + count - 1
    filt = (
        f"select='between(n,{start},{end})',"
        f"crop={W}:{H}:{geometry['crop_x']}:{geometry['crop_y']},format=yuv420p"
    )
    command = [
        "ffmpeg", "-y", "-hide_banner", "-v", "error", "-autorotate",
        "-i", str(path), "-map", "0:v:0", "-vf", filt,
        "-fps_mode", "passthrough", "-frames:v", str(count), "-an",
        "-f", "rawvideo", "-pix_fmt", "yuv420p", str(destination),
    ]
    destination.parent.mkdir(parents=True, exist_ok=True)
    completed = subprocess.run(command, capture_output=True, timeout=600)
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.decode(errors="replace")[-2000:])
    raw = destination.read_bytes()
    if len(raw) != count * FRAME_BYTES:
        raise RuntimeError(f"{path} produced {len(raw)} bytes, expected {count * FRAME_BYTES}")
    import hashlib
    return [
        hashlib.sha256(raw[index * FRAME_BYTES:(index + 1) * FRAME_BYTES]).hexdigest()
        for index in range(count)
    ]
