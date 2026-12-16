"""SVT-AV1 encoding and paired grain-off / grain-on decoding."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from .common import R2A_SRC, ROOT, command_env, frame_bytes, tool
from .rules import FPS, PRESET, THREADS, svt_params


def encode_command(source: Path, destination: Path, width: int, height: int, profile: dict) -> list[str]:
    params = svt_params(profile)
    if "film-grain-seed" in params or "seed=" in params:
        raise RuntimeError("encoder seed must not be overridden")
    return [
        tool("ffmpeg"), "-y", "-hide_banner", "-loglevel", "info",
        "-f", "rawvideo", "-pixel_format", "yuv420p", "-video_size", f"{width}x{height}",
        "-framerate", str(FPS), "-i", str(source), "-an",
        "-c:v", "libsvtav1", "-preset", str(PRESET), "-crf", str(profile["crf"]),
        "-threads", str(THREADS), "-pix_fmt", "yuv420p",
        "-svtav1-params", params, str(destination),
    ]


def record_from_log(log: str, command: list[str], profile: dict, reused: bool) -> dict:
    version = _line(log, "SVT [version]")
    grain_line = _line(log, "film grain synth")
    _check_grain_line(profile, grain_line)
    return {
        "command": command,
        "svt_version_line": version,
        "film_grain_line": grain_line,
        "log": log,
        "reused_existing_bitstream": reused,
    }


def encode(source: Path, destination: Path, width: int, height: int, profile: dict) -> dict:
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = encode_command(source, destination, width, height, profile)
    completed = subprocess.run(command, capture_output=True, text=True, check=False, env=command_env())
    log = (completed.stdout or "") + "\n" + (completed.stderr or "")
    if completed.returncode != 0:
        raise RuntimeError(log[-2000:])
    version = _line(log, "SVT [version]")
    grain_line = _line(log, "film grain synth")
    _check_grain_line(profile, grain_line)
    return {
        "command": command,
        "svt_version_line": version,
        "film_grain_line": grain_line,
        "log": log,
    }


def _line(log: str, needle: str) -> str | None:
    for line in log.splitlines():
        if needle in line:
            return line.strip()
    return None


def _check_grain_line(profile: dict, line: str | None) -> None:
    if profile["film_grain"] == 0:
        if line is not None:
            raise RuntimeError(f"E0 encode unexpectedly reported film grain: {line}")
        return
    if line is None:
        raise RuntimeError("E1 encode did not report a film-grain configuration line")
    expected = f"1 / {int(profile['denoise'])} / {int(profile['film_grain'])}"
    compact = " ".join(line.split())
    if expected not in compact:
        raise RuntimeError(f"film-grain line {line} does not contain {expected}")


def grain_library_path() -> Path:
    """Prefer the platform library, then either built name."""
    build = ROOT / "research" / "R2B" / "build"
    preferred = "libpriv12grain_r2b.so" if sys.platform.startswith("linux") else "libpriv12grain_r2b.dylib"
    alternate = "libpriv12grain_r2b.dylib" if preferred.endswith(".so") else "libpriv12grain_r2b.so"
    for name in (preferred, alternate):
        candidate = build / name
        if candidate.is_file():
            return candidate
    return build / preferred


def _grain_session():
    r1a = ROOT / "research" / "R1A" / "src"
    for path in (R2A_SRC, r1a):
        if str(path) not in sys.path:
            sys.path.append(str(path))
    from grainlib import DIRECT, GrainSession, load_library, remux_ivf

    library_path = grain_library_path()
    if not library_path.exists():
        raise RuntimeError(
            "grain decoder library is missing. Build it with scripts/build_grain_library.sh. "
            f"Expected {library_path.name} under research/R2B/build."
        )
    return DIRECT, GrainSession, remux_ivf, load_library(library_path)


def decode_pair(bitstream: Path, destination_off: Path, destination_on: Path, width: int, height: int) -> dict:
    direct, session_cls, remux, library = _grain_session()
    ivf = destination_off.with_suffix(".ivf")
    remux(bitstream, ivf)
    expected = frame_bytes(width, height)
    off_frames = []
    on_frames = []
    seeds = []
    with session_cls(ivf, library) as session:
        if session.frame_bytes != expected:
            raise RuntimeError(f"decoder frame bytes {session.frame_bytes} != {expected}")
        version = session.version
        for index in range(session.frame_count):
            base, info = session.base(index)
            rendered, info_on = session.synthesize(index, direct, 0, 0)
            if len(base) != expected or len(rendered) != expected:
                raise RuntimeError("decoded frame size mismatch")
            if int(info.width) != width or int(info.height) != height:
                raise RuntimeError(f"decoded geometry {info.width}x{info.height}")
            off_frames.append(base)
            on_frames.append(rendered)
            seeds.append(_seed_record(index, info, info_on, base, rendered))
    destination_off.parent.mkdir(parents=True, exist_ok=True)
    destination_off.write_bytes(b"".join(off_frames))
    destination_on.write_bytes(b"".join(on_frames))
    ivf.unlink(missing_ok=True)
    return {"dav1d_version": version, "frame_count": len(seeds), "frames": seeds}


def _seed_record(index: int, info, info_on, base: bytes, rendered: bytes) -> dict:
    return {
        "index": index,
        "seed": int(info.seed),
        "seed_on": int(info_on.seed),
        "film_grain_present": int(info.film_grain_present),
        "film_grain_update": int(info.film_grain_update),
        "num_y_points": int(info.num_y_points),
        "timestamp": int(info.timestamp),
        "duration": int(info.duration),
        "frame_type": int(info.frame_type),
        "base_equals_rendered": base == rendered,
        "width": int(info.width),
        "height": int(info.height),
    }


def yuv_metrics(reference: bytes, decoded: bytes) -> dict:
    if len(reference) != len(decoded) or not reference:
        raise ValueError("YUV metric inputs differ in length")
    left = np.frombuffer(reference, dtype=np.uint8).astype(np.float64)
    right = np.frombuffer(decoded, dtype=np.uint8).astype(np.float64)
    diff = left - right
    mse = float(np.mean(np.square(diff)))
    mae = float(np.mean(np.abs(diff)))
    psnr = None if mse == 0.0 else float(10.0 * np.log10((255.0 * 255.0) / mse))
    return {"mae": mae, "mse": mse, "psnr": psnr, "identical": bool(mse == 0.0), "max_abs": float(np.max(np.abs(diff)))}


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
