"""Displayed-coordinate crops. No resize and no score-guided search."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from .common import command_env, frame_bytes, tool
from .rules import BANK_COUNT, BANK_START, EXTRACT_END, FIRST_FIVE, SUPPORTS


def even_center_crop(display_width: int, display_height: int, out_width: int, out_height: int) -> tuple[int, int]:
    if out_width > display_width or out_height > display_height:
        raise ValueError(f"crop {out_width}x{out_height} does not fit {display_width}x{display_height}")
    if out_width % 2 or out_height % 2:
        raise ValueError("output dimensions must be even")
    x = ((display_width - out_width) // 2) // 2 * 2
    y = ((display_height - out_height) // 2) // 2 * 2
    if x < 0 or y < 0 or x % 2 or y % 2:
        raise ValueError("crop origin is not an even non-negative coordinate")
    return x, y


def crop_filter(width: int, height: int, x: int, y: int, start: int, end: int) -> str:
    if "scale" in f"{width}{height}{x}{y}":
        raise RuntimeError("crop arguments must not introduce a scale filter")
    return f"select='between(n,{start},{end})',crop={width}:{height}:{x}:{y}"


def ffmpeg_raw(source: Path, destination: Path, width: int, height: int, x: int, y: int, start: int, end: int, pix_fmt: str) -> list[str]:
    count = end - start + 1
    vf = crop_filter(width, height, x, y, start, end)
    if "scale" in vf or "resample" in vf:
        raise RuntimeError("extraction filter is not limited to select and crop")
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [
        tool("ffmpeg"), "-y", "-hide_banner", "-loglevel", "error", "-autorotate",
        "-i", str(source), "-fps_mode", "passthrough", "-an",
        "-vf", vf, "-frames:v", str(count),
        "-f", "rawvideo", "-pix_fmt", pix_fmt, str(destination),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False, env=command_env())
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr[-1500:])
    expected = count * frame_bytes(width, height)
    if destination.stat().st_size != expected:
        raise RuntimeError(f"extracted size {destination.stat().st_size} != {expected}")
    return command


def probe_source(path: Path) -> dict:
    command = [
        tool("ffprobe"), "-v", "error", "-show_streams", "-show_format", "-select_streams", "v:0",
        "-show_entries",
        "stream=codec_name,width,height,pix_fmt,color_range,color_space,color_primaries,color_transfer,nb_frames,avg_frame_rate,r_frame_rate,side_data_list:stream_tags:format=duration,size,nb_streams:format_tags",
        "-of", "json", str(path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False, env=command_env())
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr[-1500:])
    payload = json.loads(completed.stdout)
    stream = payload["streams"][0]
    rotation = (stream.get("tags") or {}).get("rotate")
    for side in stream.get("side_data_list") or []:
        if "rotation" in side and rotation in (None, "", "0"):
            rotation = side.get("rotation")
    return {
        "codec_name": stream.get("codec_name"),
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "pix_fmt": stream.get("pix_fmt"),
        "color_range": stream.get("color_range"),
        "color_space": stream.get("color_space"),
        "color_primaries": stream.get("color_primaries"),
        "color_transfer": stream.get("color_transfer"),
        "nb_frames": int(stream["nb_frames"]) if stream.get("nb_frames") not in (None, "N/A") else None,
        "avg_frame_rate": stream.get("avg_frame_rate"),
        "r_frame_rate": stream.get("r_frame_rate"),
        "rotation": rotation,
        "side_data_types": [side.get("side_data_type") for side in stream.get("side_data_list") or []],
        "stream_tag_keys": sorted((stream.get("tags") or {}).keys()),
        "format_tag_keys": sorted((payload.get("format", {}).get("tags") or {}).keys()),
        "format_name": payload.get("format", {}).get("format_name"),
        "duration": payload.get("format", {}).get("duration"),
    }


def probe_frame_table(path: Path, count: int = EXTRACT_END + 1) -> list[dict]:
    command = [
        tool("ffprobe"), "-v", "error", "-select_streams", "v:0",
        "-read_intervals", f"%+#{count}", "-show_frames",
        "-show_entries", "frame=pict_type,pts_time,pts,best_effort_timestamp_time",
        "-of", "json", str(path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False, env=command_env())
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr[-1500:])
    frames = json.loads(completed.stdout).get("frames") or []
    if len(frames) < count:
        raise RuntimeError(f"{path.name} returned {len(frames)} frames, need {count}")
    rows = []
    for index, frame in enumerate(frames[:count]):
        rows.append({
            "native_index": index,
            "pict_type": frame.get("pict_type"),
            "pts": frame.get("pts"),
            "pts_time": frame.get("pts_time") or frame.get("best_effort_timestamp_time"),
            "in_first_five": index in FIRST_FIVE,
            "in_bank_192": BANK_START <= index <= EXTRACT_END,
            "bank_offset": index - BANK_START if BANK_START <= index <= EXTRACT_END else None,
        })
    return rows


def slice_yuv(source: Path, destination: Path, width: int, height: int, start: int, count: int) -> None:
    size = frame_bytes(width, height)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as incoming, destination.open("wb") as outgoing:
        incoming.seek(start * size)
        remaining = count * size
        while remaining:
            chunk = incoming.read(min(remaining, 8 * 1024 * 1024))
            if not chunk:
                raise RuntimeError("unexpected end of canonical YUV")
            outgoing.write(chunk)
            remaining -= len(chunk)


def iter_frames(path: Path, width: int, height: int, start: int, count: int):
    size = frame_bytes(width, height)
    with path.open("rb") as handle:
        handle.seek(start * size)
        for _ in range(count):
            payload = handle.read(size)
            if len(payload) != size:
                raise RuntimeError("short YUV frame")
            yield payload


def support_geometry(display_width: int, display_height: int) -> dict:
    rows = {}
    for name, spec in SUPPORTS.items():
        x, y = even_center_crop(display_width, display_height, spec["width"], spec["height"])
        rows[name] = {"width": spec["width"], "height": spec["height"], "crop_x": x, "crop_y": y, "resize": False}
    return rows


def registered_positions() -> list[int]:
    return list(FIRST_FIVE) + list(range(BANK_START, BANK_START + BANK_COUNT))


def yuv_luma(frame: bytes, width: int, height: int) -> np.ndarray:
    return np.frombuffer(frame, dtype=np.uint8)[: width * height].reshape(height, width).copy()
