#!/usr/bin/env python3
"""Verify registered template arrays against their manifest checksums."""

from __future__ import annotations

import csv
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check(relative: str, digest: str, missing: list, mismatched: list) -> None:
    path = ROOT / relative
    if not path.is_file():
        missing.append(relative)
        return
    actual = sha256_file(path)
    if actual != digest:
        mismatched.append((relative, digest, actual))


def main() -> None:
    bank = ROOT / "research" / "R6A2" / "manifests" / "template_bank_manifest.csv"
    spectrum = ROOT / "research" / "R6A2" / "manifests" / "spectrum_control_construction.csv"
    phase = ROOT / "research" / "R8B" / "templates" / "h128_phase_manifest.csv"
    missing: list[str] = []
    mismatched: list[tuple[str, str, str]] = []
    checked = 0
    with bank.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["geometry"] != "1920x1080" or row["sessions"] != "1":
                continue
            if row["support"] not in {"full_center", "full_common_origin"}:
                continue
            check(row["relative_path"], row["sha256"], missing, mismatched)
            checked += 1
    seeds = {str(seed) for seed in range(61201, 61216)}
    with spectrum.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["seed"] not in seeds:
                continue
            check(row["relative_path"], row["sha256"], missing, mismatched)
            checked += 1
    with phase.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            check(row["relative_path"], row["sha256"], missing, mismatched)
            checked += 1
    print(f"checked {checked} template arrays")
    if missing or mismatched:
        for name in missing:
            print(f"missing {name}", file=sys.stderr)
        for name, expected, actual in mismatched:
            print(f"mismatch {name} expected {expected} actual {actual}", file=sys.stderr)
        raise SystemExit(1)
    print("template checksums match the registered manifests")


if __name__ == "__main__":
    main()
