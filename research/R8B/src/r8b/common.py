"""Isolated R8B paths. Historical stages are read-only."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path


def _repository_root() -> Path:
    override = os.environ.get("DGF_ROOT")
    if override:
        return Path(override).resolve()
    return Path(__file__).resolve().parents[4]


ROOT = _repository_root()
STAGE = ROOT / "research" / "R8B"
RESULTS = STAGE / "results"
REPORTS = STAGE / "reports"
MANIFESTS = STAGE / "manifests"
LOGS = STAGE / "logs"
SOURCES = STAGE / "resources" / "sources"
ARRAYS = STAGE / "arrays"
BITSTREAMS = STAGE / "bitstreams"
FINGERPRINTS = STAGE / "fingerprints"
PRIVATE = STAGE / "private"
OBSERVED = STAGE / "observed_inputs"
TEMPLATES = STAGE / "templates"
CONFIGS = STAGE / "configs"
_output = os.environ.get("DGF_OUTPUT")
if _output:
    _out = Path(_output).resolve()
    RESULTS = _out / "results"
    REPORTS = _out / "reports"
    LOGS = _out / "logs"
    ARRAYS = _out / "arrays"
    BITSTREAMS = _out / "bitstreams"
    FINGERPRINTS = _out / "fingerprints"
    PRIVATE = _out / "private"
    OBSERVED = _out / "observed_inputs"
    TEMPLATES = _out / "templates"


def repo_path(value: str | Path) -> Path:
    """Resolve a stored path from the repository root, or keep an absolute path."""
    path = Path(value)
    if path.is_absolute():
        return path
    return ROOT / path


def repo_relative(path: Path) -> str:
    """Store a path relative to the repository when it lives inside the tree."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


LONG_FRAMES = 224
RESET_FRAMES = 96
WINDOW_FRAMES = 96
SKIP_FRAMES = 16
FRAME_END = SKIP_FRAMES + LONG_FRAMES - 1
FPS = 15
CROP_W = 640
CROP_H = 384
GEOMETRY = (1920, 1080)
SUPPORTS = ("FULL_CENTER", "FULL_COMMON_ORIGIN")
PRIMARY_SUPPORT = "FULL_CENTER"
WINDOWS = ("L0", "L128", "R0")
REPRESENTATIONS = ("N", "B", "G")
THRESHOLDS = (30, 60, 100)
PRIMARY_THRESHOLD = 100
SUPPORT_THRESHOLD = 0.05
RANK_SALT = "PRIV12-R8B-20261214"
SOURCE_SALT = "PRIV12-R5-FLOREVIEW-271207"
PROFILE = {"id": "E1-Q18-D0", "crf": 18, "film_grain": 8, "denoise": 0, "family": "E1", "label": "SVT-D0"}
SVT_EXPECTED = "SVT-AV1 Encoder Lib v4.3.0"
PRNU_COMMIT = "91e1585a39287e26f9e770b71cf9124c35d9248d"
PHASE_SEEDS = tuple(range(61201, 61216))
METADATA_MIN_FRAMES = SKIP_FRAMES + LONG_FRAMES
MAX_ATTEMPTS = 8
BUDGET_SECONDS = 8 * 60 * 60
MANDATORY_EXCLUDED = (
    "FV_D04", "FV_D10", "FV_D15", "FV_D19", "FV_D23", "FV_D39",
    "FV_D09", "FV_D26", "FV_D29", "FV_D32", "FV_D34", "FV_D36", "FV_D38", "FV_D41",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def mark_start() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "run_started.json"
    if not path.exists():
        write_json(path, {"utc": utc_now(), "epoch": time.time()})


def budget_ok() -> bool:
    """Continuation work uses a separate clock. The historical run start stays unchanged."""
    continuation = RESULTS / "continuation_budget.json"
    payload = read_json(continuation if continuation.exists() else RESULTS / "run_started.json")
    return time.time() - float(payload["epoch"]) < BUDGET_SECONDS


def ledger_add(stage: str, seconds: float) -> None:
    path = RESULTS / "resource_ledger.json"
    rows = read_json(path) if path.exists() else []
    rows.append({"stage": stage, "seconds": seconds, "utc": utc_now()})
    write_json(path, rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys()) if rows else ["empty"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def log(message: str) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    line = f"{utc_now()} {message}"
    print(line, flush=True)
    with (LOGS / "r8b_execution.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
