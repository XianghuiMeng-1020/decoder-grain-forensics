"""Shared paths and file helpers. No scoring lives here."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
R6A = ROOT / "research" / "R6A"
R3A_FINGERPRINTS = ROOT / "research" / "R3A" / "fingerprints" / "primary"
R3A_MANIFEST = ROOT / "research" / "R3A" / "results" / "fingerprint_manifest.csv"
R3A_DECODED = ROOT / "research" / "R3A" / "arrays" / "decoded"
SRC = R6A / "src" / "r6a"
BUILD = R6A / "build"
LIBRARY = BUILD / "libpriv12neutral_r6a.dylib"
TEMPLATES = R6A / "templates"
FIXTURES = TEMPLATES / "fixtures"
RESULTS = R6A / "results"
MANIFESTS = R6A / "manifests"
WITNESSES = R6A / "witnesses"
LOGS = R6A / "logs"
REPORTS = R6A / "reports"
CONFIGS = R6A / "configs"
TESTS = R6A / "tests"


def ensure_directories() -> None:
    for path in (BUILD, TEMPLATES, FIXTURES, RESULTS, MANIFESTS, WITNESSES, LOGS, REPORTS, CONFIGS, TESTS):
        path.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def read_csv(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def fmt_float(value) -> str:
    if value is None:
        return ""
    return repr(float(value))


def parse_float(text: str):
    if text is None or text == "":
        return None
    return float(text)
