"""Even YUV420 crops and registered 2x2 area averaging."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def frame_bytes(width: int, height: int) -> int:
    if width % 2 or height % 2:
        raise ValueError("YUV420 dimensions must be even")
    return width * height * 3 // 2


def crop_frame(payload: bytes, source_w: int, source_h: int, x: int, y: int, out_w: int, out_h: int) -> bytes:
    if x % 2 or y % 2 or out_w % 2 or out_h % 2:
        raise ValueError("crop geometry must stay on the even chroma grid")
    if x < 0 or y < 0 or x + out_w > source_w or y + out_h > source_h:
        raise ValueError("crop extends outside the frame")
    y_size = source_w * source_h
    luma = np.frombuffer(payload[:y_size], dtype=np.uint8).reshape(source_h, source_w)
    chroma_u = np.frombuffer(payload[y_size:y_size + y_size // 4], dtype=np.uint8).reshape(source_h // 2, source_w // 2)
    chroma_v = np.frombuffer(payload[y_size + y_size // 4:], dtype=np.uint8).reshape(source_h // 2, source_w // 2)
    luma_c = np.ascontiguousarray(luma[y:y + out_h, x:x + out_w])
    chroma_u_c = np.ascontiguousarray(chroma_u[y // 2:(y + out_h) // 2, x // 2:(x + out_w) // 2])
    chroma_v_c = np.ascontiguousarray(chroma_v[y // 2:(y + out_h) // 2, x // 2:(x + out_w) // 2])
    return luma_c.tobytes() + chroma_u_c.tobytes() + chroma_v_c.tobytes()


def area_average_2x2(payload: bytes, width: int, height: int) -> bytes:
    """Deterministic 2x2 area mean. Rounding is numpy rint, half to even, then clip."""
    if width % 2 or height % 2:
        raise ValueError("area averaging requires even dimensions")
    y_size = width * height
    planes = [
        np.frombuffer(payload[:y_size], dtype=np.uint8).reshape(height, width),
        np.frombuffer(payload[y_size:y_size + y_size // 4], dtype=np.uint8).reshape(height // 2, width // 2),
        np.frombuffer(payload[y_size + y_size // 4:], dtype=np.uint8).reshape(height // 2, width // 2),
    ]
    reduced = [_reduce(plane) for plane in planes]
    return b"".join(plane.tobytes() for plane in reduced)


def _reduce(plane: np.ndarray) -> np.ndarray:
    height, width = plane.shape
    view = plane.reshape(height // 2, 2, width // 2, 2).astype(np.float64)
    averaged = np.rint(view.mean(axis=(1, 3)))
    return np.clip(averaged, 0, 255).astype(np.uint8)


def crop_file(source: Path, destination: Path, source_w: int, source_h: int, x: int, y: int, out_w: int, out_h: int, frames: int) -> None:
    source_size = frame_bytes(source_w, source_h)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as incoming, destination.open("wb") as outgoing:
        for _ in range(frames):
            payload = incoming.read(source_size)
            if len(payload) != source_size:
                raise RuntimeError(f"short frame in {source}")
            outgoing.write(crop_frame(payload, source_w, source_h, x, y, out_w, out_h))


def resample_file(source: Path, destination: Path, width: int, height: int, frames: int) -> None:
    size = frame_bytes(width, height)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as incoming, destination.open("wb") as outgoing:
        for _ in range(frames):
            payload = incoming.read(size)
            if len(payload) != size:
                raise RuntimeError(f"short frame in {source}")
            outgoing.write(area_average_2x2(payload, width, height))


def luma_signed_difference(base: bytes, rendered: bytes, width: int, height: int) -> np.ndarray:
    count = width * height
    left = np.frombuffer(base[:count], dtype=np.uint8).astype(np.float64)
    right = np.frombuffer(rendered[:count], dtype=np.uint8).astype(np.float64)
    return (right - left).reshape(height, width)
