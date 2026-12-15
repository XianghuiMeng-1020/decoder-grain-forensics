"""Decode registered bitstreams and build residual stages."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from color import luma_plane, yuv420p_to_rgb
from common import (
    FRAME_BYTES,
    H,
    R1B,
    R2A,
    W,
    log,
    sha256_bytes,
    write_json,
)
from grainlib import DIRECT, GrainSession, remux_ivf
from prnu_adapter import stages_luma, stages_rgb


def ivf_timebase(path: Path) -> tuple[int, int]:
    blob = path.read_bytes()
    if blob[:4] != b"DKIF":
        raise RuntimeError(f"{path} is not IVF")
    return int.from_bytes(blob[20:24], "little"), int.from_bytes(blob[16:20], "little")


def decode_pair(bitstream: Path, ivf: Path) -> tuple[list[bytes], list[bytes], list[dict]]:
    remux_ivf(bitstream, ivf)
    time_num, time_den = ivf_timebase(ivf)
    off, on, pictures = [], [], []
    with GrainSession(ivf) as session:
        if session.frame_bytes != FRAME_BYTES:
            raise RuntimeError(f"{bitstream} frame bytes {session.frame_bytes}")
        for index in range(session.frame_count):
            base, info = session.base(index)
            direct, dinfo = session.synthesize(index, DIRECT, 0, 0)
            if int(info.film_grain_present) != int(dinfo.film_grain_present) or int(info.seed) != int(dinfo.seed):
                raise RuntimeError(f"{bitstream} frame {index} grain header mismatch")
            if int(info.width) != W or int(info.height) != H:
                raise RuntimeError(f"{bitstream} frame {index} dimensions")
            present = bool(int(info.film_grain_present))
            off.append(base)
            on.append(direct)
            pictures.append({
                "presentation_index": index,
                "timestamp": int(info.timestamp),
                "timebase_num": time_num,
                "timebase_den": time_den,
                "frame_type": int(info.frame_type),
                "film_grain_present": present,
                "effective_seed": int(info.seed) if present else None,
                "base_sha256": sha256_bytes(base),
                "grain_enabled_sha256": sha256_bytes(direct),
                "base_equals_grain_enabled": base == direct,
                "dav1d_version": session.version,
                "apply_grain_off": 0,
                "apply_grain_on": 1,
            })
    timestamps = [item["timestamp"] for item in pictures]
    if not timestamps or timestamps[0] != 0:
        raise RuntimeError(f"{bitstream} timestamps do not start at 0")
    if len(timestamps) > 1:
        step = timestamps[1] - timestamps[0]
        if any(timestamps[i] != i * step for i in range(len(timestamps))):
            raise RuntimeError(f"{bitstream} timestamps are not evenly spaced")
    return off, on, pictures


def verify_archived(pictures: list[dict], metadata_path: Path) -> None:
    lines = metadata_path.read_text(encoding="utf-8").splitlines()
    if len(lines) != len(pictures):
        raise RuntimeError(f"{metadata_path} frame count {len(lines)} != {len(pictures)}")
    for picture, line in zip(pictures, lines):
        previous = json.loads(line)
        if previous["base_sha256"] != picture["base_sha256"]:
            raise RuntimeError(f"base YUV hash mismatch at {previous['stream_id']} {picture['presentation_index']}")
        if previous["grain_enabled_sha256"] != picture["grain_enabled_sha256"]:
            raise RuntimeError(f"grain-on YUV hash mismatch at {previous['stream_id']} {picture['presentation_index']}")
        if previous["effective_seed"] != picture["effective_seed"]:
            raise RuntimeError(f"seed mismatch at {previous['stream_id']} {picture['presentation_index']}")


def stack_stages(frames: list[bytes]) -> dict[str, np.ndarray]:
    rgbs, w0, w1, w2, l0, l1, l2 = [], [], [], [], [], [], []
    for frame in frames:
        rgb = yuv420p_to_rgb(frame)
        stage = stages_rgb(rgb)
        luma = stages_luma(luma_plane(frame))
        rgbs.append(rgb)
        w0.append(stage["W0"])
        w1.append(stage["W1"])
        w2.append(stage["W2"])
        l0.append(luma["L0"])
        l1.append(luma["L1"])
        l2.append(luma["L2"])
    return {
        "rgb": np.stack(rgbs),
        "W0": np.stack(w0),
        "W1": np.stack(w1),
        "W2": np.stack(w2),
        "L0": np.stack(l0),
        "L1": np.stack(l1),
        "L2": np.stack(l2),
    }


def stage_path(stream: str, mode: str) -> Path:
    return R2A / "arrays" / "stages" / f"{stream}_{mode}.npz"


def ensure_archived_stages(device: str, encoder: str, condition: str, bitstream: Path) -> dict:
    stream = f"{device}_{encoder}_{condition}"
    off_path = stage_path(stream, "off")
    on_path = stage_path(stream, "on")
    meta_out = R2A / "results" / "decoded" / f"{stream}.json"
    if off_path.exists() and on_path.exists() and meta_out.exists():
        return json.loads(meta_out.read_text(encoding="utf-8"))
    log(f"DECODE_STAGE {stream}")
    ivf = R2A / "logs" / "ivf" / f"{stream}.ivf"
    off, on, pictures = decode_pair(bitstream, ivf)
    archived = R1B / "results" / "metadata" / f"{stream}.jsonl"
    verify_archived(pictures, archived)
    built_off = stack_stages(off)
    built_on = stack_stages(on)
    off_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(off_path, **built_off)
    np.savez(on_path, **built_on)
    payload = {"stream": stream, "frames": pictures, "off": str(off_path), "on": str(on_path)}
    write_json(meta_out, payload)
    return payload


def load_stage(stream: str, mode: str) -> dict[str, np.ndarray]:
    data = np.load(stage_path(stream, mode))
    return {key: data[key] for key in data.files}
