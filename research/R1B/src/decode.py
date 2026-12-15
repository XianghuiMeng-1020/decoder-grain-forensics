"""Decode each bitstream twice with the frozen R1A dav1d wrapper."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from common import FRAME_BYTES, H, PLANE, R1B, W, log, sha256_bytes, stream_id
from encode import load_checkpoint, save_checkpoint
from grainlib import DIRECT, GrainSession, canonical_nonseed, remux_ivf

ARRAY_DIR = R1B / "arrays" / "decoded"
META_DIR = R1B / "results" / "metadata"
IVF_DIR = R1B / "logs" / "ivf"


def luma_of(frame: bytes) -> np.ndarray:
    if len(frame) != FRAME_BYTES:
        raise RuntimeError(f"frame byte count {len(frame)}")
    return np.frombuffer(frame, dtype=np.uint8)[:PLANE].reshape(H, W).copy()


def ivf_timebase(path: Path) -> tuple[int, int]:
    header = path.read_bytes()[:32]
    if header[:4] != b"DKIF":
        raise RuntimeError("remuxed file is not IVF")
    den = int.from_bytes(header[16:20], "little")
    num = int.from_bytes(header[20:24], "little")
    return num, den


def ffprobe_frames(bitstream: Path) -> list[dict]:
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "frame=key_frame,pict_type,pts,best_effort_timestamp",
        "-of", "json", str(bitstream),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=120)
    if completed.returncode != 0:
        return []
    payload = json.loads(completed.stdout)
    return payload.get("frames", [])


def grain_params_sha(info) -> str:
    payload = json.loads(canonical_nonseed(info))
    encoded = json.dumps(payload["film_grain"], sort_keys=True, separators=(",", ":")).encode()
    return sha256_bytes(encoded)


def decode_one(row: dict) -> dict:
    stream = row["stream_id"]
    bitstream = R1B / row["bitstream_path"]
    ivf = IVF_DIR / f"{stream}.ivf"
    remux_ivf(bitstream, ivf)
    time_num, time_den = ivf_timebase(ivf)
    probe = ffprobe_frames(bitstream)
    base_frames = []
    on_frames = []
    pictures = []
    with GrainSession(ivf) as session:
        version = session.version
        if session.frame_bytes != FRAME_BYTES:
            raise RuntimeError(f"{stream} frame bytes {session.frame_bytes}")
        if session.frame_count != row["expected_frames"]:
            raise RuntimeError(
                f"{stream} displayed {session.frame_count} frames, expected {row['expected_frames']}"
            )
        for index in range(session.frame_count):
            base, info = session.base(index)
            direct, dinfo = session.synthesize(index, DIRECT, 0, 0)
            if int(info.film_grain_present) != int(dinfo.film_grain_present) or int(info.seed) != int(dinfo.seed):
                raise RuntimeError(f"{stream} frame {index} grain header mismatch between modes")
            if int(info.width) != W or int(info.height) != H:
                raise RuntimeError(f"{stream} frame {index} dimensions")
            present = bool(int(info.film_grain_present))
            seed = int(info.seed) if present else None
            nonseed = canonical_nonseed(dinfo)
            base_frames.append(luma_of(base))
            on_frames.append(luma_of(direct))
            pictures.append({
                "stream_id": stream,
                "device": row["device"],
                "encoder": row["encoder"],
                "condition": row["condition"],
                "presentation_index": index,
                "canonical_index": int(row["source_start"]) + index,
                "timestamp": int(info.timestamp),
                "timebase_num": time_num,
                "timebase_den": time_den,
                "frame_type": int(info.frame_type),
                "keyframe": int(info.frame_type) == 0,
                "show_existing_frame": int(info.show_existing_frame),
                "show_frame": int(info.show_frame),
                "showable_frame": int(info.showable_frame),
                "film_grain_present": present,
                "effective_seed": seed,
                "packet_offset": int(info.packet_offset),
                "packet_size": int(info.packet_size),
                "base_sha256": sha256_bytes(base),
                "grain_enabled_sha256": sha256_bytes(direct),
                "base_equals_grain_enabled": base == direct,
                "width": int(info.width),
                "height": int(info.height),
                "layout": int(info.layout),
                "pix_fmt": "yuv420p",
                "dav1d_version": version,
                "nonseed_sha256": sha256_bytes(nonseed.encode()),
                "grain_params_sha256": grain_params_sha(dinfo),
                "film_grain": json.loads(nonseed)["film_grain"],
                "ffprobe_key_frame": probe[index].get("key_frame") if index < len(probe) else None,
                "ffprobe_pict_type": probe[index].get("pict_type") if index < len(probe) else None,
            })
    timestamps = [item["timestamp"] for item in pictures]
    if timestamps[0] != 0 or any(timestamps[i] <= timestamps[i - 1] for i in range(1, len(timestamps))):
        raise RuntimeError(f"{stream} presentation timestamps are not a strictly increasing sequence from 0")
    if len(timestamps) > 1:
        step = timestamps[1] - timestamps[0]
        if any(timestamps[i] != i * step for i in range(len(timestamps))):
            raise RuntimeError(f"{stream} presentation timestamps are not evenly spaced")
    keyframes = [item["presentation_index"] for item in pictures if item["keyframe"]]
    if row["condition"] == "E0":
        if any(item["film_grain_present"] or not item["base_equals_grain_enabled"] for item in pictures):
            raise RuntimeError(f"{stream} grain-disabled decode still changed pixels or signaled grain")
    array_path = ARRAY_DIR / f"{stream}.npz"
    array_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        array_path,
        base_luma=np.stack(base_frames),
        on_luma=np.stack(on_frames),
    )
    meta_path = META_DIR / f"{stream}.jsonl"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    with meta_path.open("w", encoding="utf-8") as handle:
        for item in pictures:
            handle.write(json.dumps(item, sort_keys=True) + "\n")
    coded = sorted(pictures, key=lambda item: (item["packet_offset"], item["presentation_index"]))
    coded_path = META_DIR / f"{stream}_coded_order.jsonl"
    with coded_path.open("w", encoding="utf-8") as handle:
        for item in coded:
            handle.write(json.dumps({
                "stream_id": stream,
                "presentation_index": item["presentation_index"],
                "packet_offset": item["packet_offset"],
                "frame_type": item["frame_type"],
                "keyframe": item["keyframe"],
                "show_existing_frame": item["show_existing_frame"],
                "film_grain_present": item["film_grain_present"],
                "effective_seed": item["effective_seed"],
                "record": "coded_order_packet_offset",
            }, sort_keys=True) + "\n")
    checkpoint = dict(row)
    checkpoint.update({
        "complete": True,
        "frame_count": len(pictures),
        "dav1d_version": version,
        "keyframe_presentation_indices": keyframes,
        "array_path": str(array_path.relative_to(R1B)),
        "array_sha256": sha256_bytes(array_path.read_bytes()),
        "metadata_path": str(meta_path.relative_to(R1B)),
        "metadata_sha256": sha256_bytes(meta_path.read_bytes()),
        "timebase_num": time_num,
        "timebase_den": time_den,
    })
    if row["condition"] == "K":
        checkpoint["keyframe_request_realized"] = KEYFRAME_INDEX in keyframes
    else:
        checkpoint["keyframe_request_realized"] = None
    save_checkpoint(checkpoint)
    log(
        f"DECODED {stream} frames={len(pictures)} keyframes={keyframes} "
        f"grain={sum(item['film_grain_present'] for item in pictures)}"
    )
    return checkpoint


KEYFRAME_INDEX = 24


def decode_rows(rows: list[dict]) -> list[dict]:
    decoded = []
    for row in rows:
        existing = load_checkpoint(row["stream_id"])
        bitstream = R1B / row["bitstream_path"]
        if (
            existing
            and existing.get("complete")
            and existing.get("bitstream_sha256") == row["bitstream_sha256"]
            and existing.get("command_sha256") == row["command_sha256"]
            and (R1B / existing["array_path"]).exists()
        ):
            log(f"RESUME {row['stream_id']} sha256={row['bitstream_sha256']}")
            decoded.append(existing)
            continue
        if bitstream.exists() and sha256_mismatch(bitstream, row["bitstream_sha256"]):
            raise RuntimeError(f"bitstream hash changed {row['stream_id']}")
        decoded.append(decode_one(row))
    return decoded


def sha256_mismatch(path: Path, expected: str) -> bool:
    from common import sha256_file
    return sha256_file(path) != expected
