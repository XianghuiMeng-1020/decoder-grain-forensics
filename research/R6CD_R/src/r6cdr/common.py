"""Paths for the isolated R6CD-R stage. Historical R6CD files are read-only."""

from __future__ import annotations

import csv
import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
STAGE = ROOT / "research" / "R6CD_R"
R6CD = ROOT / "research" / "R6CD"
R6A2 = ROOT / "research" / "R6A2"
R5 = ROOT / "research" / "R5"
CONFIGS = STAGE / "configs"
SRC = STAGE / "src" / "r6cdr"
TESTS = STAGE / "tests"
MANIFESTS = STAGE / "manifests"
RESULTS = STAGE / "results"
BITSTREAMS = STAGE / "bitstreams"
FINGERPRINTS = STAGE / "fingerprints"
WITNESSES = STAGE / "witnesses"
REPORTS = STAGE / "reports"
LOGS = STAGE / "logs"
ARRAYS = STAGE / "arrays"
BUILD = STAGE / "build"
LOG_PATH = LOGS / "r6cdr_execution.log"
DESKTOP = Path("outputs/export")
R6CD_ARCHIVE = ROOT / "PRIV12_R6CD_PI_HANDOFF.zip"
R6CD_ARCHIVE_SHA = "0db62ee1bed261e889ebb508427756aa57c5f236ebdd8376decaf5c99ec58da4"
R6CD_ARCHIVE_BYTES = 133169486
R6B1_RECORDS_SHA = "6b5e0af7a7fd903d27c806d25555c8545ddf675aab1ace7caf52da0c62d35993"
R6CD_FREEZE = R6CD / "r6cd_frozen_implementation.zip"
R6CD_FREEZE_SHA = "cd902c5baad32260941204277f76a6e8761a0439e46e4fee7c5aad048f8050e1"
HISTORICAL_AOMENC_SHA = "7be4172894a1845cb4eba7a9ac6d9c6c33fe10c3acc0167e2a4b37936109b692"
LIBAOM_TAG = "v3.12.1"
LIBAOM_COMMIT = "10aece4157eb79315da205f39e19bf6ab3ee30d0"
PACKAGE_LIMIT = 450 * 1024 * 1024
KEEP_FRAMES = 96
FPS = 15
CROP_W = 640
CROP_H = 384
PCE_THRESHOLDS = (30, 60, 100)
DEVICES = ("FV_D04", "FV_D10", "FV_D19", "FV_D23", "FV_D15", "FV_D39")
SUPPORTS = ("FULL_CENTER", "FULL_COMMON_ORIGIN")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def log(message: str) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    line = f"{utc_now()} {message}\n"
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(line)
    print(line, end="", flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _cell(row.get(key)) for key in keys})


def _cell(value):
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    return value


def ensure_dirs() -> None:
    for path in (
        CONFIGS, SRC, TESTS, MANIFESTS, RESULTS, BITSTREAMS, FINGERPRINTS,
        WITNESSES, REPORTS, LOGS, ARRAYS, ARRAYS / "crops", ARRAYS / "grain",
        ARRAYS / "decoded_full", ARRAYS / "y4m", BUILD, MANIFESTS / "checkpoints",
    ):
        path.mkdir(parents=True, exist_ok=True)


def write_stored_zip(destination: Path, members: list[tuple[str, Path]]) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".partial")
    if temporary.exists():
        temporary.unlink()
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        present = []
        used = set()
        for arcname, source in members:
            if arcname in used or not source.is_file() or "__pycache__" in Path(arcname).parts or source.suffix == ".pyc":
                continue
            used.add(arcname)
            archive.write(source, arcname)
            present.append(arcname)
        lines = [f"{hashlib.sha256(archive.read(name)).hexdigest()}  {name}" for name in present]
        archive.writestr("SHA256SUMS", "\n".join(lines) + "\n")
    temporary.replace(destination)
    return sha256_file(destination)
