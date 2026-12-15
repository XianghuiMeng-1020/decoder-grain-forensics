"""Paths and records for R6B2. Mutable logs stay out of the scientific freeze."""

from __future__ import annotations

import csv
import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
STAGE = ROOT / "research" / "R6B2"
CONFIGS = STAGE / "configs"
SRC = STAGE / "src" / "r6b2"
TESTS = STAGE / "tests"
MANIFESTS = STAGE / "manifests"
TEMPLATES = STAGE / "templates"
RESULTS = STAGE / "results"
WITNESSES = STAGE / "witnesses"
LOGS = STAGE / "logs"
REPORTS = STAGE / "reports"
LOG_PATH = LOGS / "r6b2_execution.log"
DESKTOP = Path("outputs/export")
R6B1 = ROOT / "research" / "R6B1"
R6A2 = ROOT / "research" / "R6A2"
BUDGET_SECONDS = 120 * 60
ARCHIVE_LIMIT = 512_000_000

TAU_N = 0.011152018283414113
TAU_B = {"Q18": 0.0115240008891033, "Q10": 0.011373182452769135}
DEVICE_ORDER = ("D02", "D06", "D05", "D14", "D15", "D20")
EXTERNAL = ("D05", "D14", "D15", "D20")
DEVELOPMENT = ("D02", "D06")
DONORS = ("D02", "D06")
DONOR_ASSIGNMENT = "still_calibration"
QUALITIES = ("Q18", "Q10")
EVALUATION_ASSIGNMENTS = ("still_evaluation", "move_evaluation")
WRONG_OFFSETS = (128, 256, 384, 512)
PHASE_SEEDS = (61201, 61202, 61203, 61204)
SEED_START = 7391
SEED_STEP = 3381
SEED_MODULUS = 65536
GEOMETRY = (1920, 1080)
SUPPORT_THRESHOLD = 0.05
HIGH_SCORE_PCE = 100
GATE_E_MEDIAN = 0.0002
CARRIER = ROOT / "research" / "R6A2" / "templates" / "fixtures" / "neutral_1920x1080.ivf"
LIBRARY = ROOT / "research" / "R6A" / "build" / "libpriv12neutral_r6a.dylib"

RECEIVED_ARCHIVES = {
    "01_records": ("PRIV12_R6B1_PI_HANDOFF_01_records.zip", 52822754, "6b5e0af7a7fd903d27c806d25555c8545ddf675aab1ace7caf52da0c62d35993"),
    "02_fingerprints": ("PRIV12_R6B1_PI_HANDOFF_02_fingerprints.zip", None, "1b8ae7047d955b589a61b6fbaeaf23357c012fd3430ea2d4108aec01fb7acdbc"),
    "04_bitstreams": ("PRIV12_R6B1_PI_HANDOFF_04_bitstreams.zip", None, "8ea0e29ed2e810d6b9b3c94066cd9e019a6a2cf41f3d8f288082f2d647f902a0"),
    "05_replay": ("PRIV12_R6B1_PI_HANDOFF_05_replay.zip", None, "9bd088d99f652afe6c19f8780a4fde2991e8eeb68edb8cc5355dc8c29fba39ec"),
}
MISSING_FROM_UPLOAD = {
    "03_bitstreams": ("PRIV12_R6B1_PI_HANDOFF_03_bitstreams.zip", "56c36c555cd5a1c7fe557942ab45f7f402ce33308985214b4fa26101b44f41b7"),
    "06_replay": ("PRIV12_R6B1_PI_HANDOFF_06_replay.zip", "809fd1a739c9a01787890d7abbd3d2f2661050e1366a04c62c73c1e6ecfbe61f"),
}
HISTORICAL = {
    "R6B1_freeze": "441447299fccda214c494ee31ab4189e550168a933df15723feddaebdaa0a7e2",
    "R6B0R3": "0ec337488c8346b54d79b78560a3505e3617fd464d05f8b76f654686ef99d9e0",
    "R6A2": "bbd25256477f63c5f5e471c2b0ca8ef12ab4899f7e2cbb37dee11859b800df0f",
    "R6A": "e90aaa2448e350fae1a1df18b1048ff239088cff135fd232e5ddd596f483b01f",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def log(message: str) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    line = f"{utc_now()} {message}"
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    print(line, flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def canonical_hash(payload) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    return sha256_bytes(encoded)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row)) if rows else ["empty"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _cell(row.get(key)) for key in fields})


def _cell(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return ""
    if isinstance(value, float):
        return repr(value) if np.isfinite(value) else ""
    return value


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
            present.append((arcname, source))
        lines = [f"{sha256_file(source)}  {arcname}" for arcname, source in present]
        archive.writestr("SHA256SUMS", "\n".join(lines) + "\n")
    temporary.replace(destination)
    return sha256_file(destination)
