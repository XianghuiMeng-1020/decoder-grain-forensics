"""Paths and records for R6CD. Mutable logs stay out of the scientific freeze."""

from __future__ import annotations

import csv
import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
STAGE = ROOT / "research" / "R6CD"
CONFIGS = STAGE / "configs"
SRC = STAGE / "src" / "r6cd"
TESTS = STAGE / "tests"
MANIFESTS = STAGE / "manifests"
RESULTS = STAGE / "results"
TEMPLATES = STAGE / "templates"
BITSTREAMS = STAGE / "bitstreams"
FINGERPRINTS = STAGE / "fingerprints"
WITNESSES = STAGE / "witnesses"
REPORTS = STAGE / "reports"
LOGS = STAGE / "logs"
ARRAYS = STAGE / "arrays"
LOG_PATH = LOGS / "r6cd_execution.log"
DESKTOP = Path("outputs/export")
R6B2 = ROOT / "research" / "R6B2"
R6A2 = ROOT / "research" / "R6A2"
R5 = ROOT / "research" / "R5"
BUDGET_SECONDS = 8 * 60 * 60
PACKAGE_LIMIT = 450 * 1024 * 1024
SUPPORT_THRESHOLD = 0.05
HIGH_SCORE_PCE = 100.0
PCE_THRESHOLDS = (30, 60, 100)
CROP_W = 640
CROP_H = 384
KEEP_FRAMES = 96
FPS = 15
PRNU_COMMIT = "91e1585a39287e26f9e770b71cf9124c35d9248d"
SVT_EXPECTED = "SVT-AV1 Encoder Lib v4.3.0"
LIBAOM_EXPECTED = "AOMedia Project AV1 Encoder 3.12.1"
DEVICES = ("FV_D04", "FV_D10", "FV_D19", "FV_D23", "FV_D15", "FV_D39")
SUPPORTS = ("FULL_CENTER", "FULL_COMMON_ORIGIN")
LIBRARY = ROOT / "research" / "R6A" / "build" / "libpriv12neutral_r6a.dylib"

ANCHORS = (
    {"name": "R6B2_handoff", "path": ROOT / "PRIV12_R6B2_PI_HANDOFF.zip", "sha256": "155a94be2f8b8518f8d0a447f70ed8db0bfbbf5c6f8181e8624ab7f7b4966ac6", "bytes": 19634654},
    {"name": "R6B2_freeze", "path": R6B2 / "r6b2_frozen_implementation.zip", "sha256": "2038bd309f04b0f600cd04a7eeaea60465f2d4034fba5a1796c004c762ec1f59"},
    {"name": "R6B1_records", "path": DESKTOP / "PRIV12_R6B1_PI_HANDOFF_01_records.zip", "sha256": "6b5e0af7a7fd903d27c806d25555c8545ddf675aab1ace7caf52da0c62d35993"},
    {"name": "R6A2_handoff", "path": ROOT / "PRIV12_R6A2_PI_HANDOFF.zip", "sha256": "bbd25256477f63c5f5e471c2b0ca8ef12ab4899f7e2cbb37dee11859b800df0f"},
    {"name": "R5_handoff", "path": ROOT / "PRIV12_R5_PI_HANDOFF.zip", "sha256": "dfa7a991999d4e6a66fa0fce1ef7acb516d5ff3e5b4ae23c9b9fbb8389c01a2a"},
    {"name": "R4B_handoff", "path": ROOT / "PRIV12_R4B_PI_HANDOFF.zip", "sha256": "8c54d1cdffba663d4ae1c9a1175dbe2ade6ee99f5c7b1f9f20f2ada27d4452b0"},
    {"name": "R1B_handoff", "path": ROOT / "PRIV12_R1B_PI_HANDOFF.zip", "sha256": "fa74a98b5c6c1085f2fbc7716ef8fcdd403e5c6ff7bbdabec1814dbbe37ff280"},
)

IMMUTABLE_R6B2 = (
    "results/observed_inference_results.csv",
    "results/hard_negative_peak_results.csv",
    "results/hard_negative_fixed_coordinate_results.csv",
    "results/hard_negative_catalog.csv",
    "results/hard_negative_summary.json",
    "results/fixed_location_proxy_errors.csv",
    "results/gate_results.json",
    "results/r6b2_summary.json",
    "results/correctness_test_results.json",
    "results/inference_output_freeze.json",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def log(message: str) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    line = f"{utc_now()} {message}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _cell(value):
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    if value is None:
        return ""
    if isinstance(value, float):
        return repr(value) if np.isfinite(value) else ""
    return value


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row)) if rows else ["empty"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _cell(row.get(key)) for key in fields})


def load_pce_scores():
    """Import the R2A PCE module even if another stage has put a different common.py first."""
    import sys

    r2a = str(ROOT / "research" / "R2A" / "src")
    while r2a in sys.path:
        sys.path.remove(r2a)
    sys.path.insert(0, r2a)
    loaded = sys.modules.get("common")
    if loaded is not None and not hasattr(loaded, "EXCLUSION_RADIUS"):
        del sys.modules["common"]
    if "pce_scores" in sys.modules and not hasattr(sys.modules["pce_scores"], "signed_shift"):
        del sys.modules["pce_scores"]
    import pce_scores

    return pce_scores


def ensure_dirs() -> None:
    for path in (
        CONFIGS, SRC, TESTS, MANIFESTS, RESULTS, TEMPLATES, BITSTREAMS, FINGERPRINTS,
        WITNESSES, REPORTS, LOGS, ARRAYS, ARRAYS / "crops", ARRAYS / "grain", ARRAYS / "decoded_full",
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
        lines = []
        for arcname in present:
            lines.append(f"{hashlib.sha256(archive.read(arcname)).hexdigest()}  {arcname}")
        archive.writestr("SHA256SUMS", "\n".join(lines) + "\n")
    temporary.replace(destination)
    return sha256_file(destination)
