"""Native image orientation and video frame extraction."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def read_image(path: Path) -> tuple[np.ndarray, dict]:
    with Image.open(path) as image:
        orientation = image.getexif().get(274)
        stored = image.size
        displayed = ImageOps.exif_transpose(image)
        array = np.asarray(displayed.convert("RGB"), dtype=np.uint8)
    return array, {
        "stored_width": int(stored[0]),
        "stored_height": int(stored[1]),
        "exif_orientation": None if orientation is None else int(orientation),
        "display_height": int(array.shape[0]),
        "display_width": int(array.shape[1]),
    }


def probe_video(path: Path) -> dict:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-count_frames",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,width,height,nb_read_frames,avg_frame_rate,duration",
        "-show_entries",
        "stream_side_data=rotation",
        "-of",
        "json",
        str(path),
    ]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    payload = json.loads(completed.stdout)
    stream = payload["streams"][0]
    frames = int(stream.get("nb_read_frames") or 0)
    return {
        "codec_name": stream.get("codec_name"),
        "stored_width": int(stream["width"]),
        "stored_height": int(stream["height"]),
        "frame_count": frames,
        "avg_frame_rate": stream.get("avg_frame_rate"),
        "duration": stream.get("duration"),
        "rotation": _rotation(stream),
    }


def _rotation(stream: dict):
    for item in stream.get("side_data_list") or []:
        if "rotation" in item:
            return item["rotation"]
    return None


def frame_table(path: Path) -> list[dict]:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_frames",
        "-show_entries",
        "frame=pict_type,best_effort_timestamp_time,pts_time,width,height",
        "-read_intervals",
        "%+#10",
        "-of",
        "json",
        str(path),
    ]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    frames = json.loads(completed.stdout).get("frames", [])
    rows = []
    for index, frame in enumerate(frames):
        rows.append(
            {
                "frame_index": index,
                "pict_type": frame.get("pict_type"),
                "pts_time": frame.get("best_effort_timestamp_time") or frame.get("pts_time"),
                "width": int(frame["width"]) if frame.get("width") else None,
                "height": int(frame["height"]) if frame.get("height") else None,
            }
        )
    return rows


def display_geometry(path: Path) -> tuple[int, int]:
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-autorotate",
        "-i",
        str(path),
        "-frames:v",
        "1",
        "-f",
        "image2pipe",
        "-vcodec",
        "ppm",
        "pipe:1",
    ]
    completed = subprocess.run(command, check=True, capture_output=True)
    header, _, _rest = completed.stdout.partition(b"\n")
    size, _, _rest = _rest.partition(b"\n")
    if header != b"P6":
        raise RuntimeError(f"{path.name} did not produce a PPM geometry probe")
    width, height = size.split()
    return int(width), int(height)


def extract_rgb_frames(path: Path, indices: list[int]) -> tuple[np.ndarray, dict]:
    if not indices:
        raise ValueError("no frames requested")
    width, height = display_geometry(path)
    select = _select_expression(indices)
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-autorotate",
        "-i",
        str(path),
        "-vf",
        f"select='{select}'",
        "-fps_mode",
        "vfr",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    completed = subprocess.run(command, check=True, capture_output=True)
    frame_bytes = width * height * 3
    expected = frame_bytes * len(indices)
    if len(completed.stdout) != expected:
        raise RuntimeError(f"{path.name} produced {len(completed.stdout)} bytes, expected {expected} at {width}x{height}")
    array = np.frombuffer(completed.stdout, dtype=np.uint8).reshape(len(indices), height, width, 3).copy()
    return array, {"display_width": width, "display_height": height, "autorotate": True}


def _select_expression(indices: list[int]) -> str:
    """Contiguous presentation indices use one between() expression. The selected frames do not change."""
    ordered = list(indices)
    if ordered == list(range(ordered[0], ordered[-1] + 1)):
        return f"between(n\\,{ordered[0]}\\,{ordered[-1]})"
    return "+".join(f"eq(n\\,{index})" for index in ordered)


def _display_size(probe: dict) -> tuple[int, int]:
    width = int(probe["stored_width"])
    height = int(probe["stored_height"])
    rotation = probe.get("rotation")
    if rotation in {90, -90, 270, -270}:
        return height, width
    return width, height
