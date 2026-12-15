"""Canonical 48-frame extraction using the frozen historical geometry."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from common import (
    DEVICES,
    FRAME_BYTES,
    R1B,
    ROOT,
    log,
    sha256_bytes,
    sha256_file,
    write_csv,
)

NATIVE_DIR = ROOT / "datasets" / "VISION" / "native"
META_DIR = ROOT / "datasets" / "VISION" / "metadata"
EXPECTED = ROOT / "datasets" / "VISION" / "manifests" / "expected_flat_source_sha256.json"
CANONICAL_DIR = R1B / "arrays" / "canonical"


def source_record(device: str) -> dict:
    return json.loads((META_DIR / f"source_{device}.json").read_text())


def native_path(record: dict) -> Path:
    return NATIVE_DIR / record["filename"]


def extract_device(device: str, expected_hashes: dict) -> tuple[dict, list[dict]]:
    record = source_record(device)
    path = native_path(record)
    if not path.exists():
        raise RuntimeError(f"missing native recording {path}")
    actual = sha256_file(path)
    expected = expected_hashes[device]
    if actual != expected or actual != record["source_sha256"]:
        raise RuntimeError(f"native hash mismatch for {device}")
    frames = int(record["metadata"]["nb_frames"])
    if frames < 64:
        raise RuntimeError(
            f"{device} has {frames} frames, fewer than the 64 required for a 48-frame canonical sequence"
        )
    crop_x = int(record["crop_x"])
    crop_y = int(record["crop_y"])
    filt = f"select='between(n,16,63)',crop=320:240:{crop_x}:{crop_y},format=yuv420p"
    destination = CANONICAL_DIR / f"{device}.yuv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg", "-y", "-hide_banner", "-v", "error", "-autorotate",
        "-i", str(path), "-map", "0:v:0", "-vf", filt,
        "-fps_mode", "passthrough", "-frames:v", "48", "-an",
        "-f", "rawvideo", "-pix_fmt", "yuv420p", str(destination),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=240)
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr[-2000:])
    raw = destination.read_bytes()
    if len(raw) != 48 * FRAME_BYTES:
        raise RuntimeError(f"{device} canonical length {len(raw)}")
    historical = record["canonical_frame_sha256"]
    rows = []
    mismatches = []
    for index in range(48):
        frame = raw[index * FRAME_BYTES:(index + 1) * FRAME_BYTES]
        digest = sha256_bytes(frame)
        historical_digest = historical[index] if index < 16 else ""
        matched = True if index >= 16 else digest == historical_digest
        if not matched:
            mismatches.append(index)
        rows.append({
            "device": device,
            "canonical_index": index,
            "original_presented_index": 16 + index,
            "sha256": digest,
            "historical_sha256": historical_digest,
            "historical_match": matched if index < 16 else "",
        })
    if mismatches:
        raise RuntimeError(f"{device} historical canonical mismatch at {mismatches}")
    source_row = {
        "device": device,
        "filename": record["filename"],
        "native_sha256": actual,
        "expected_sha256": expected,
        "hash_match": True,
        "crop_x": crop_x,
        "crop_y": crop_y,
        "nb_frames": frames,
        "canonical_sha256": sha256_file(destination),
        "canonical_bytes": len(raw),
        "historical_first16_match": True,
        "extraction_command": " ".join(command),
    }
    log(f"CANONICAL device={device} sha256={source_row['canonical_sha256']} first16=match")
    return source_row, rows


def extract_all() -> tuple[list[dict], list[dict]]:
    expected = json.loads(EXPECTED.read_text())
    sources, frames = [], []
    for device in DEVICES:
        source_row, frame_rows = extract_device(device, expected)
        sources.append(source_row)
        frames.extend(frame_rows)
    write_csv(
        R1B / "manifests" / "source_manifest.csv",
        sources,
        ["device", "filename", "native_sha256", "expected_sha256", "hash_match",
         "crop_x", "crop_y", "nb_frames", "canonical_sha256", "canonical_bytes",
         "historical_first16_match", "extraction_command"],
    )
    write_csv(
        R1B / "manifests" / "canonical_frame_manifest.csv",
        frames,
        ["device", "canonical_index", "original_presented_index", "sha256",
         "historical_sha256", "historical_match"],
    )
    return sources, frames


def load_canonical(device: str) -> bytes:
    path = CANONICAL_DIR / f"{device}.yuv"
    raw = path.read_bytes()
    if len(raw) != 48 * FRAME_BYTES:
        raise RuntimeError(f"canonical {device} is not 48 frames")
    return raw
