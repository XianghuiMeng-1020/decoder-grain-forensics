"""Part B acquisition. Scoring lives in part_b_score.py so outcomes start only after the freeze revision."""

from __future__ import annotations

import hashlib
import json
import shlex
import subprocess
from pathlib import Path

import numpy as np

from color import luma_plane, yuv420p_to_rgb
from common import DEVICES, ENCODERS, FRAME_BYTES, OUTDOOR_URLS, R1B, R2A, log, sha256_file, write_json
from geometry import extract_yuv, probe_video
from prnu_adapter import stages_luma, stages_rgb

FLAT_NAMES = {
    "D01": "D01_V_flat_still_0001.mp4",
    "D02": "D02_V_flat_still_0001.mov",
    "D04": "D04_V_flat_still_0001.mp4",
    "D06": "D06_V_flat_still_0001.mov",
    "D07": "D07_V_flat_still_0001.3gp",
    "D08": "D08_V_flat_still_0001.mp4",
}
CANONICAL_SHA = {
    "D01": "639dd81e88f09a3e6f7c32ce33abf30ec204c2a3f0d3accf802223c38e135b52",
    "D02": "0f7d741aa909c4832423a0bbd063fa93b918ea1d9df83ca79ff380b6c56c4c10",
    "D04": "60963e7d131e994e8d62ccc7a7a8d0b37fca1561b89db89319e8bfd8d16db760",
    "D06": "a45f4cc80751e7d45e173e3819acf0dd02c317d2164e0fbd4fcba17560798787",
    "D07": "20ea05526672c115a6818cc6ef116dcf4e785ca08fc7491acbdd79cdb3339029",
    "D08": "eed20471b888cabeaacc1d17932c1aede05f4a479508a6a4c529043fdae4dde4",
}


def outdoor_path(device: str) -> Path:
    return R2A.parents[1] / "datasets" / "VISION" / "native" / Path(OUTDOOR_URLS[device]).name


def flat_path(device: str) -> Path:
    return R2A.parents[1] / "datasets" / "VISION" / "native" / FLAT_NAMES[device]


def yuv_frames(path: Path) -> list[bytes]:
    raw = path.read_bytes()
    if len(raw) % FRAME_BYTES:
        raise RuntimeError(path)
    return [raw[i * FRAME_BYTES:(i + 1) * FRAME_BYTES] for i in range(len(raw) // FRAME_BYTES)]


def stages_from_frames(frames: list[bytes]) -> dict[str, np.ndarray]:
    buckets = {key: [] for key in ("rgb", "W0", "W1", "W2", "L0", "L1", "L2")}
    for frame in frames:
        rgb = yuv420p_to_rgb(frame)
        stage = stages_rgb(rgb)
        luma = stages_luma(luma_plane(frame))
        buckets["rgb"].append(rgb)
        for key in ("W0", "W1", "W2"):
            buckets[key].append(stage[key])
        for key in ("L0", "L1", "L2"):
            buckets[key].append(luma[key])
    return {key: np.stack(value) for key, value in buckets.items()}


def save_stages(name: str, stages: dict) -> None:
    path = R2A / "arrays" / "stages" / f"{name}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        np.savez(path, **stages)


def encode_probe(device: str, encoder: str, condition: str, yuv: Path) -> dict:
    suffix = "mp4" if encoder == "svt" else "ivf"
    destination = R2A / "bitstreams" / f"probe_{device}_{encoder}_{condition}.{suffix}"
    record_path = R2A / "logs" / f"encode_probe_{device}_{encoder}_{condition}.json"
    if record_path.exists() and destination.exists():
        row = json.loads(record_path.read_text())
        if row["bitstream_sha256"] == sha256_file(destination):
            return row
    if encoder == "svt":
        params = "film-grain=0:keyint=-1:scd=0:lp=1" if condition == "E0" else "film-grain=8:film-grain-denoise=1:keyint=-1:scd=0:lp=1"
        command = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "info",
            "-f", "rawvideo", "-pixel_format", "yuv420p", "-video_size", "320x240",
            "-framerate", "15", "-i", str(yuv), "-an",
            "-c:v", "libsvtav1", "-preset", "6", "-crf", "28", "-threads", "1",
            "-pix_fmt", "yuv420p", "-svtav1-params", params, str(destination),
        ]
    else:
        y4m = R2A / "logs" / "sources" / f"{device}_outdoor.y4m"
        y4m.parent.mkdir(parents=True, exist_ok=True)
        raw = yuv.read_bytes()
        with y4m.open("wb") as handle:
            handle.write(b"YUV4MPEG2 W320 H240 F15:1 Ip A0:0 C420\n")
            for index in range(len(raw) // FRAME_BYTES):
                handle.write(b"FRAME\n")
                handle.write(raw[index * FRAME_BYTES:(index + 1) * FRAME_BYTES])
        denoise = "0" if condition == "E0" else "8"
        command = [
            "aomenc", "--codec=av1", "--width=320", "--height=240", "--fps=15/1",
            "--bit-depth=8", "--profile=0", "--cpu-used=6", "--passes=1",
            "--end-usage=q", "--cq-level=28", "--target-bitrate=0",
            "--threads=1", "--row-mt=0", "--ivf", "--kf-min-dist=0", "--kf-max-dist=9999",
            "--denoise-noise-level=" + denoise, "-o", str(destination), str(y4m),
        ]
    destination.parent.mkdir(parents=True, exist_ok=True)
    log("ENCODE_PROBE " + device + " " + encoder + " " + condition)
    completed = subprocess.run(command, capture_output=True, text=True, timeout=900)
    (R2A / "logs" / f"encode_probe_{device}_{encoder}_{condition}.log").write_text(
        completed.stdout + "\n" + completed.stderr, encoding="utf-8", errors="replace"
    )
    if completed.returncode != 0 or not destination.exists():
        raise RuntimeError(completed.stderr[-1500:])
    row = {
        "device": device, "encoder": encoder, "condition": condition,
        "command": shlex.join(command), "bitstream_path": str(destination),
        "bitstream_sha256": sha256_file(destination), "bitstream_bytes": destination.stat().st_size,
    }
    write_json(record_path, row)
    return row


def prepare(revision_writer) -> dict:
    availability = []
    ready = []
    for device in DEVICES:
        path = outdoor_path(device)
        flat = flat_path(device)
        row = {
            "device": device,
            "outdoor_url": OUTDOOR_URLS[device],
            "outdoor_name": path.name,
            "flat_name": flat.name,
            "flat_sha256": sha256_file(flat),
            "available": path.exists() and path.stat().st_size > 0,
        }
        if row["available"]:
            row["outdoor_sha256"] = sha256_file(path)
            row["outdoor_bytes"] = path.stat().st_size
            row["distinct_from_flat"] = row["outdoor_sha256"] != row["flat_sha256"] and path.name != flat.name
            geometry = probe_video(path, 64)
            row["geometry"] = geometry
            row["compatible"] = bool(geometry["compatible"] and row["distinct_from_flat"])
            if row["compatible"]:
                ready.append(device)
        else:
            row["outdoor_sha256"] = None
            row["compatible"] = False
            row["missing_reason"] = "official outdoor-still file was not present after the bounded download"
        availability.append(row)
    revision_writer(availability)
    log("FREEZE_REVISION_WRITTEN before Part B outcomes")
    native_dir = R2A / "arrays" / "canonical"
    native_dir.mkdir(parents=True, exist_ok=True)
    for device in DEVICES:
        canonical = R1B / "arrays" / "canonical" / f"{device}.yuv"
        digest = sha256_file(canonical)
        if digest != CANONICAL_SHA[device]:
            raise RuntimeError(device + " canonical hash " + digest)
        target = native_dir / f"{device}_flat48.yuv"
        if not target.exists():
            target.write_bytes(canonical.read_bytes())
        if not (R2A / "arrays" / "stages" / f"native_{device}_flat48.npz").exists():
            log("NATIVE_STAGE " + device)
            save_stages(f"native_{device}_flat48", stages_from_frames(yuv_frames(target)))
        long_yuv = native_dir / f"{device}_flat192.yuv"
        if not (R2A / "arrays" / "stages" / f"native_{device}_flat192.npz").exists():
            source_json = json.loads((R2A.parents[1] / "datasets" / "VISION" / "metadata" / f"source_{device}.json").read_text())
            geometry = {"compatible": True, "crop_x": source_json["crop_x"], "crop_y": source_json["crop_y"]}
            log("EXTRACT_192 " + device)
            extract_yuv(flat_path(device), geometry, 16, 192, long_yuv)
            prefix = long_yuv.read_bytes()[:48 * FRAME_BYTES]
            if hashlib.sha256(prefix).hexdigest() != CANONICAL_SHA[device]:
                raise RuntimeError(device + " 192-frame prefix does not match the canonical 48")
            save_stages(f"native_{device}_flat192", stages_from_frames(yuv_frames(long_yuv)))
    encodes = []
    for device in ready:
        info = next(item for item in availability if item["device"] == device)
        yuv = native_dir / f"{device}_outdoor48.yuv"
        if not yuv.exists():
            extract_yuv(outdoor_path(device), info["geometry"], 16, 48, yuv)
        if not (R2A / "arrays" / "stages" / f"native_{device}_outdoor48.npz").exists():
            save_stages(f"native_{device}_outdoor48", stages_from_frames(yuv_frames(yuv)))
        for encoder in ENCODERS:
            for condition in ("E1", "E0"):
                encodes.append(encode_probe(device, encoder, condition, yuv))
                stream = f"probe_{device}_{encoder}_{condition}"
                if (R2A / "arrays" / "stages" / f"{stream}_off.npz").exists():
                    continue
                from stages import decode_pair
                log("DECODE_PROBE " + stream)
                off, on, pictures = decode_pair(Path(encodes[-1]["bitstream_path"]), R2A / "logs" / "ivf" / f"{stream}.ivf")
                if condition == "E0" and any(item["film_grain_present"] or not item["base_equals_grain_enabled"] for item in pictures):
                    raise RuntimeError(stream + " E0 control failed")
                save_stages(stream + "_off", stages_from_frames(off))
                save_stages(stream + "_on", stages_from_frames(on))
                write_json(R2A / "results" / "decoded" / f"{stream}.json", {"frames": pictures})
    write_json(R2A / "results" / "encoding_records.json", encodes)
    write_json(R2A / "results" / "probe_availability.json", {"ready": ready, "availability": availability})
    return {"availability": availability, "ready": ready, "encodes": encodes}
