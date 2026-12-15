"""Filesystem helpers for R6B0."""

from __future__ import annotations

import csv
import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
R6B0 = ROOT / "research" / "R6B0"
RESULTS = R6B0 / "results"
MANIFESTS = R6B0 / "manifests"
REPORTS = R6B0 / "reports"
LOGS = R6B0 / "logs"
CONFIGS = R6B0 / "configs"
TESTS = R6B0 / "tests"
RESOURCES = R6B0 / "resources"
FINGERPRINTS = R6B0 / "fingerprints"
SRC = R6B0 / "src" / "r6b0"
LOG_PATH = LOGS / "r6b0_execution.log"
NATIVE_ROOT = ROOT / "datasets" / "VISION" / "native" / "r6b0"
INVENTORY_PATH = ROOT / "datasets" / "VISION" / "manifests" / "VISION_files.txt"


class ResourceBlocked(RuntimeError):
    """Registered cohort resources could not be established."""


class ImplementationBlocked(RuntimeError):
    """The registered method could not be executed correctly."""


class PartialRun(RuntimeError):
    """Computation budget ended before every registered branch finished."""


def ensure_directories() -> None:
    for path in (RESULTS, MANIFESTS, REPORTS, LOGS, CONFIGS, TESTS, RESOURCES, FINGERPRINTS, NATIVE_ROOT):
        path.mkdir(parents=True, exist_ok=True)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def log(message: str) -> None:
    ensure_directories()
    line = f"{utc_now()} {message}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def selection_digest(namespace: str, device_id: str, relative_path: str) -> str:
    return hashlib.sha256(f"{namespace}|{device_id}|{relative_path}".encode()).hexdigest()


def jsonable(value):
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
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
    path.write_text(json.dumps(jsonable(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and not fields:
        path.write_text("", encoding="utf-8")
        return
    names = fields or list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=names, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv(row.get(key)) for key in names})


def _csv(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return ""
    if isinstance(value, float):
        return repr(value) if np.isfinite(value) else ""
    return value


def read_csv(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_stored_zip(destination: Path, members: list[tuple[str, Path]]) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".partial")
    if temporary.exists():
        temporary.unlink()
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED) as archive:
        used = set()
        for arcname, source in members:
            if arcname in used:
                raise RuntimeError(f"duplicate zip member {arcname}")
            used.add(arcname)
            archive.write(source, arcname)
        lines = []
        for arcname, source in members:
            if Path(arcname).name == "SHA256SUMS":
                continue
            lines.append(f"{sha256_file(source)}  {arcname}")
        archive.writestr("SHA256SUMS", "\n".join(lines) + "\n")
    temporary.replace(destination)
    return sha256_file(destination)


def device_by_id(device_id: str) -> dict:
    from .protocol import DEVICES

    for device in DEVICES:
        if device["device_id"] == device_id:
            return device
    raise KeyError(device_id)
