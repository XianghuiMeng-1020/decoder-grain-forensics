"""Paths and serialization for the R2B stage."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
R2B = ROOT / "research" / "R2B"
R2A = ROOT / "research" / "R2A"
R2A_SRC = R2A / "src"
NATIVE_DIR = ROOT / "datasets" / "VISION" / "native"
LOG_PATH = R2B / "logs" / "r2b_execution.log"


def ensure_dirs() -> None:
    for name in (
        "configs", "src", "tests", "manifests", "resources", "bitstreams",
        "arrays", "fingerprints", "results", "witnesses", "figures", "logs", "reports",
    ):
        (R2B / name).mkdir(parents=True, exist_ok=True)


def tool(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    candidate = Path("/opt/homebrew/bin") / name
    if candidate.exists():
        return str(candidate)
    raise RuntimeError(f"required executable not found: {name}")


def command_env() -> dict[str, str]:
    env = os.environ.copy()
    prefix = "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin"
    env["PATH"] = prefix + ":" + env.get("PATH", "")
    env["PYTHONUNBUFFERED"] = "1"
    return env


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def log(message: str) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    line = f"{datetime.now().isoformat(timespec='seconds')} {message}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def to_builtin(value):
    if isinstance(value, dict):
        return {str(key): to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.floating):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_builtin(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_value(row.get(key)) for key in fieldnames})


def _csv_value(value):
    if value is None:
        return ""
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if not np.isfinite(number):
            return ""
        return f"{number:.16g}"
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return "true" if bool(value) else "false"
    return value


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def frame_bytes(width: int, height: int) -> int:
    return width * height * 3 // 2


def accepted_freeze_hashes(current: str) -> set[str]:
    """Native artifacts from the original freeze stay valid under correction C1."""
    accepted = {current}
    path = R2B / "manifests" / "r2b_correction_c1.json"
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
        original = payload.get("original_freeze_list_sha256")
        if original:
            accepted.add(original)
    return accepted
