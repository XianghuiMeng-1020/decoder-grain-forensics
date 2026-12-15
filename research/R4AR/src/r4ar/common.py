"""Paths and serialization for the isolated R4AR correction stage."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
STAGE = ROOT / "research" / "R4AR"
RESULTS = STAGE / "results"
MANIFESTS = STAGE / "manifests"
LOGS = STAGE / "logs"
WITNESSES = STAGE / "witnesses"
REPORTS = STAGE / "reports"
CONFIGS = STAGE / "configs"
TESTS = STAGE / "tests"
REPLAY_ARRAYS = STAGE / "replay_arrays"
R4A = ROOT / "research" / "R4A"


def bootstrap() -> None:
    needed = "/opt/homebrew/Cellar/x265/4.1/lib"
    current = os.environ.get("DYLD_LIBRARY_PATH", "")
    parts = [part for part in current.split(":") if part]
    if needed not in parts:
        os.environ["DYLD_LIBRARY_PATH"] = ":".join([needed, *parts])
    for relative in (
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
    for path in (RESULTS, MANIFESTS, LOGS, WITNESSES, REPORTS, CONFIGS, TESTS, REPLAY_ARRAYS):
        path.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_array(array: np.ndarray) -> str:
    payload = np.ascontiguousarray(array)
    return hashlib.sha256(payload.tobytes()).hexdigest()


def log(message: str) -> None:
    line = str(message)
    print(line, flush=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    with (LOGS / "r4ar.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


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


def read_csv(path: Path) -> list[dict]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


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


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    names = fieldnames or (list(rows[0].keys()) if rows else [])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=names, extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow({name: _cell(row.get(name)) for name in names})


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


def parse_float(value: str | None):
    if value is None or value == "":
        return None
    number = float(value)
    if not np.isfinite(number):
        return None
    return number


def parse_bool(value: str | None):
    if value in ("true", "True", "1"):
        return True
    if value in ("false", "False", "0"):
        return False
    return None


def relative_to_root(path: Path) -> str:
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return str(resolved)
