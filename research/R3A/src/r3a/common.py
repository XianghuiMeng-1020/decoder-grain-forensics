"""Paths, hashing, and read-only historical imports."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
STAGE = ROOT / "research" / "R3A"
DATA = ROOT / "datasets" / "VideoACID"
RESULTS = STAGE / "results"
MANIFESTS = STAGE / "manifests"
LOGS = STAGE / "logs"
ARRAYS = STAGE / "arrays"
FINGERPRINTS = STAGE / "fingerprints"
BITSTREAMS = STAGE / "bitstreams"
FIGURES = STAGE / "figures"
WITNESSES = STAGE / "witnesses"
REPORTS = STAGE / "reports"
CONFIGS = STAGE / "configs"
TESTS = STAGE / "tests"


def bootstrap() -> None:
    """Make the already installed ffmpeg 8.0.1 loadable after the x265 opt symlink moved.

    Homebrew's ffmpeg 8.0.1 is linked to libx265.215. The x265 4.1 library remains
    installed. This does not change encoder settings or replace ffmpeg.
    """
    needed = "/opt/homebrew/Cellar/x265/4.1/lib"
    current = os.environ.get("DYLD_LIBRARY_PATH", "")
    parts = [part for part in current.split(":") if part]
    if needed not in parts:
        os.environ["DYLD_LIBRARY_PATH"] = ":".join([needed, *parts])
    for relative in (
        "research/R3A/src",
        "research/R2B/src",
        "research/R2A/src",
        "research/R2BR/src",
        "research/R1A/src",
    ):
        entry = str(ROOT / relative)
        if entry not in sys.path:
            sys.path.append(entry)


def ensure_dirs() -> None:
    for path in (
        RESULTS, MANIFESTS, LOGS, ARRAYS, FINGERPRINTS, BITSTREAMS,
        FIGURES, WITNESSES, REPORTS, CONFIGS, TESTS,
        DATA / "archives", DATA / "selected_native", DATA / "metadata",
        DATA / "manifests", DATA / "licenses", DATA / "extracted",
        ARRAYS / "canonical", ARRAYS / "decoded", ARRAYS / "w2", ARRAYS / "grain",
        FINGERPRINTS / "state", FINGERPRINTS / "primary", FINGERPRINTS / "secondary",
    ):
        path.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        if not rows:
            raise ValueError(f"no rows for {path}")
        fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _cell(row.get(key)) for key in fieldnames})


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _cell(value):
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return value


_BUDGET_START = None


class BudgetExceeded(RuntimeError):
    pass


def begin_budget() -> None:
    global _BUDGET_START
    _BUDGET_START = time.monotonic()


def budget_elapsed() -> float:
    if _BUDGET_START is None:
        return 0.0
    return time.monotonic() - _BUDGET_START


def check_budget(where: str) -> None:
    from .rules import BUDGET_SECONDS

    if _BUDGET_START is not None and budget_elapsed() > BUDGET_SECONDS:
        raise BudgetExceeded(where)


def log(message: str) -> None:
    ensure_dirs()
    line = message.rstrip() + "\n"
    with (LOGS / "pipeline.log").open("a", encoding="utf-8") as handle:
        handle.write(line)
    print(line, end="", flush=True)
