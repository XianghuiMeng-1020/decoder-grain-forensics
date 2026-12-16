#!/usr/bin/env python3
"""Recover VideoACID recordings from the eight official device archives.

Archive URLs and checksums live in data/manifests/registered_sources.csv.
Extracted recording checksums live in data/manifests/videoacid_members.csv.
An archive already on disk is accepted only when its size and SHA-256 match
the registered archive. Otherwise pass --download to fetch the official URL.
The recordings themselves are not stored in this repository.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "data" / "manifests" / "registered_sources.csv"
MEMBERS = ROOT / "data" / "manifests" / "videoacid_members.csv"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def member_digest(archive: tarfile.TarFile, member: tarfile.TarInfo) -> str:
    digest = hashlib.sha256()
    handle = archive.extractfile(member)
    if handle is None:
        raise SystemExit(f"archive member is not readable: {member.name}")
    with handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Check VideoACID archives against registered member checksums.")
    parser.add_argument("--archive-dir", type=Path, required=True)
    parser.add_argument("--download", action="store_true", help="Download any archive that is absent or does not match.")
    args = parser.parse_args()
    archives = [row for row in read_csv(SOURCES) if row["dataset"] == "VideoACID"]
    members = read_csv(MEMBERS)
    if len(archives) != 8:
        raise SystemExit(f"expected 8 VideoACID archives, found {len(archives)}")
    by_archive: dict[str, list[dict]] = {}
    for row in members:
        by_archive.setdefault(row["archive"], []).append(row)
    missing = [row["filename"] for row in archives if row["filename"] not in by_archive]
    if missing:
        raise SystemExit(f"member manifest has no rows for {missing}")
    if args.download:
        subprocess.check_call(
            [
                sys.executable,
                str(ROOT / "scripts" / "download_data.py"),
                "--manifest",
                str(SOURCES),
                "--dataset",
                "VideoACID",
                "--data-root",
                str(args.archive_dir),
            ]
        )
    failures = 0
    for row in archives:
        path = args.archive_dir / row["filename"]
        if not path.is_file():
            print(f"missing {row['filename']}", file=sys.stderr)
            failures += 1
            continue
        size = path.stat().st_size
        digest = sha256_file(path)
        if size != int(row["bytes"]) or digest != row["sha256"]:
            print(f"archive checksum mismatch {row['filename']}", file=sys.stderr)
            failures += 1
            continue
        expected = {item["member"]: item for item in by_archive[row["filename"]]}
        with tarfile.open(path, "r:gz") as archive:
            found = {}
            for member in archive:
                if member.isfile():
                    found[member.name] = member_digest(archive, member)
        for name, item in expected.items():
            if found.get(name) != item["sha256"]:
                print(f"member checksum mismatch {row['filename']} {name}", file=sys.stderr)
                failures += 1
        print(f"verified {row['filename']} members {len(expected)}", flush=True)
    if failures:
        raise SystemExit(f"{failures} VideoACID checks failed")
    print(f"videoacid recordings {len(members)}")


if __name__ == "__main__":
    main()
