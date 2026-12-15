"""Paths, serialization, and the computation budget for the isolated R4B stage."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
STAGE = ROOT / "research" / "R4B"
RESULTS = STAGE / "results"
MANIFESTS = STAGE / "manifests"
LOGS = STAGE / "logs"
WITNESSES = STAGE / "witnesses"
REPORTS = STAGE / "reports"
CONFIGS = STAGE / "configs"
TESTS = STAGE / "tests"
ARRAYS = STAGE / "arrays"
BITSTREAMS = STAGE / "bitstreams"
FINGERPRINTS = STAGE / "fingerprints"
FIGURES = STAGE / "figures"
R3A = ROOT / "research" / "R3A"
R4A = ROOT / "research" / "R4A"
_STARTED = None


def bootstrap() -> None:
    needed = "/opt/homebrew/Cellar/x265/4.1/lib"
    current = os.environ.get("DYLD_LIBRARY_PATH", "")
    parts = [part for part in current.split(":") if part]
    if needed not in parts:
        os.environ["DYLD_LIBRARY_PATH"] = ":".join([needed, *parts])
    for relative in (
        "research/R4B/src",
        "research/R4AR/src",
        "research/R4A/src",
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
        RESULTS, MANIFESTS, LOGS, WITNESSES, REPORTS, CONFIGS, TESTS,
        ARRAYS, BITSTREAMS, FINGERPRINTS, FIGURES,
        ARRAYS / "canonical_full", ARRAYS / "crops", ARRAYS / "grain",
        ARRAYS / "w2_slices", ARRAYS / "decoded_full",
    ):
        path.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def relative_to_root(path: Path) -> str:
    return Path(path).resolve().relative_to(ROOT).as_posix()


def log(message: str) -> None:
    line = str(message)
    print(line, flush=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    with (LOGS / "r4b.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def budget_start() -> None:
    global _STARTED
    path = MANIFESTS / "budget_start.txt"
    if path.exists():
        _STARTED = float(path.read_text(encoding="utf-8").strip())
    else:
        _STARTED = time.time()
        path.write_text(str(_STARTED) + "\n", encoding="utf-8")


def check_budget(action: str) -> None:
    from r4b.protocol import BUDGET_SECONDS

    if _STARTED is None:
        budget_start()
    elapsed = time.time() - _STARTED
    if elapsed > BUDGET_SECONDS:
        raise RuntimeError(f"computation budget exhausted during {action} after {elapsed:.1f}s")


def jsonable(value):
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_csv(path: Path) -> list[dict]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not np.isfinite(number):
            return ""
        return format(number, ".17g")
    if isinstance(value, np.integer):
        return str(int(value))
    return str(value)


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    names = fieldnames or (list(rows[0].keys()) if rows else ["record"])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=names, extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow({name: _cell(row.get(name)) for name in names})


def write_union(path: Path, rows: list[dict]) -> None:
    names = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                names.append(key)
    if not names:
        names = ["record"]
    write_csv(path, [{name: row.get(name) for name in names} for row in rows], names)
