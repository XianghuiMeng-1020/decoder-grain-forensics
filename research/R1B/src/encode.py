"""Registered SVT-AV1 and libaom encoding sessions."""

from __future__ import annotations

import hashlib
import json
import shlex
import subprocess
from pathlib import Path

from common import (
    CONDITIONS,
    ENCODERS,
    FRAME_BYTES,
    R1B,
    expected_frames,
    log,
    segment_bounds,
    sha256_file,
    stream_id,
)
from extract import load_canonical

BITSTREAM_DIR = R1B / "bitstreams"
LOG_DIR = R1B / "logs"


def svt_params(condition: str) -> str:
    if condition == "E0":
        base = "film-grain=0:keyint=-1:scd=0:lp=1"
    else:
        base = "film-grain=8:film-grain-denoise=1:keyint=-1:scd=0:lp=1"
    if condition == "K":
        return base + ":enable-force-key-frames=1"
    return base


def command_for(device: str, encoder: str, condition: str, source: Path, destination: Path) -> list[str]:
    if encoder == "svt":
        command = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "info",
            "-f", "rawvideo", "-pixel_format", "yuv420p", "-video_size", "320x240",
            "-framerate", "15", "-i", str(source), "-an",
            "-c:v", "libsvtav1", "-preset", "6", "-crf", "28", "-threads", "1",
            "-pix_fmt", "yuv420p",
        ]
        if condition == "K":
            command.extend(["-force_key_frames", "expr:eq(n,24)"])
        command.extend(["-svtav1-params", svt_params(condition), str(destination)])
        return command
    if encoder != "aom":
        raise RuntimeError(encoder)
    if condition == "K":
        kf_min, kf_max = "24", "24"
    else:
        kf_min, kf_max = "0", "9999"
    denoise = "0" if condition == "E0" else "8"
    return [
        "aomenc", "--codec=av1", "--width=320", "--height=240", "--fps=15/1",
        "--bit-depth=8", "--profile=0", "--cpu-used=6", "--passes=1",
        "--end-usage=q", "--cq-level=28", "--target-bitrate=0",
        "--threads=1", "--row-mt=0", "--ivf",
        "--kf-min-dist=" + kf_min, "--kf-max-dist=" + kf_max,
        "--denoise-noise-level=" + denoise,
        "-o", str(destination), str(source),
    ]


def write_inputs(device: str, encoder: str, condition: str) -> Path:
    start, end = segment_bounds(condition)
    raw = load_canonical(device)
    piece = raw[start * FRAME_BYTES:end * FRAME_BYTES]
    count = end - start
    if encoder == "svt":
        path = LOG_DIR / "sources" / f"{device}_{condition}.yuv"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(piece)
        return path
    path = LOG_DIR / "sources" / f"{device}_{condition}.y4m"
    path.parent.mkdir(parents=True, exist_ok=True)
    header = b"YUV4MPEG2 W320 H240 F15:1 Ip A0:0 C420\n"
    with path.open("wb") as handle:
        handle.write(header)
        for index in range(count):
            handle.write(b"FRAME\n")
            handle.write(piece[index * FRAME_BYTES:(index + 1) * FRAME_BYTES])
    return path


def encode_one(device: str, encoder: str, condition: str) -> dict:
    suffix = "mp4" if encoder == "svt" else "ivf"
    destination = BITSTREAM_DIR / f"{stream_id(device, encoder, condition)}.{suffix}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    source = write_inputs(device, encoder, condition)
    command = command_for(device, encoder, condition, source, destination)
    command_text = shlex.join(command)
    command_sha = hashlib.sha256(command_text.encode()).hexdigest()
    log_path = LOG_DIR / f"encode_{stream_id(device, encoder, condition)}.log"
    if destination.exists():
        destination.unlink()
    log(f"ENCODE device={device} encoder={encoder} condition={condition}")
    completed = subprocess.run(command, capture_output=True, text=True, timeout=600)
    log_path.write_text(completed.stdout + "\n" + completed.stderr, encoding="utf-8", errors="replace")
    if completed.returncode != 0 or not destination.exists() or destination.stat().st_size == 0:
        raise RuntimeError(
            f"encode failed {device} {encoder} {condition}: {completed.stderr[-1500:]}"
        )
    digest = sha256_file(destination)
    row = {
        "stream_id": stream_id(device, encoder, condition),
        "device": device,
        "encoder": encoder,
        "condition": condition,
        "source_start": segment_bounds(condition)[0],
        "source_end": segment_bounds(condition)[1] - 1,
        "expected_frames": expected_frames(condition),
        "command": command_text,
        "command_sha256": command_sha,
        "bitstream_path": str(destination.relative_to(R1B)),
        "bitstream_sha256": digest,
        "bitstream_bytes": destination.stat().st_size,
        "separate_invocation": True,
        "returncode": completed.returncode,
    }
    log(f"ENCODED {row['stream_id']} bytes={row['bitstream_bytes']} sha256={digest}")
    return row


def encode_record_path(stream: str) -> Path:
    return LOG_DIR / f"encode_record_{stream}.json"


def encode_or_resume(device: str, encoder: str, condition: str) -> dict:
    stream = stream_id(device, encoder, condition)
    record_path = encode_record_path(stream)
    suffix = "mp4" if encoder == "svt" else "ivf"
    destination = BITSTREAM_DIR / f"{stream}.{suffix}"
    source_suffix = "yuv" if encoder == "svt" else "y4m"
    source = LOG_DIR / "sources" / f"{device}_{condition}.{source_suffix}"
    current = shlex.join(command_for(device, encoder, condition, source, destination))
    if record_path.exists():
        row = json.loads(record_path.read_text())
        bitstream = R1B / row["bitstream_path"]
        if (
            bitstream.exists()
            and sha256_file(bitstream) == row["bitstream_sha256"]
            and row["command"] == current
        ):
            log(f"RESUME_ENCODE {stream} sha256={row['bitstream_sha256']}")
            return row
    row = encode_one(device, encoder, condition)
    record_path.write_text(json.dumps(row, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return row


def encode_device(device: str) -> list[dict]:
    rows = []
    for encoder in ENCODERS:
        for condition in CONDITIONS:
            rows.append(encode_or_resume(device, encoder, condition))
    return rows


def checkpoint_path(stream: str) -> Path:
    return LOG_DIR / f"checkpoint_{stream}.json"


def save_checkpoint(payload: dict) -> None:
    path = checkpoint_path(payload["stream_id"])
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_checkpoint(stream: str) -> dict | None:
    path = checkpoint_path(stream)
    if not path.exists():
        return None
    return json.loads(path.read_text())
