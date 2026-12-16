#!/usr/bin/env python3
"""Recover VideoACID recordings from the eight official device archives.

Archive URLs and checksums live in data/manifests/registered_sources.csv.
Extracted recording checksums live in data/manifests/videoacid_members.csv.
An archive already on disk is accepted only when its size and SHA-256 match
the registered archive. Otherwise pass --download to fetch the official URL.

--extract writes each registered member to its registered path under the
requested directory after the archive size, archive SHA-256, member size,
and member SHA-256 all match. Paths that leave that directory are rejected.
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


def unsafe_name(name: str) -> bool:
    if not name or name.startswith(("/", "\\")) or "\x00" in name:
        return True
    path = Path(name)
    return path.is_absolute() or ".." in path.parts


def safe_destination(root: Path, relative: str) -> Path:
    """Return ``root / relative`` or reject a path that escapes ``root``."""
    if unsafe_name(relative):
        raise ValueError(f"refusing path {relative!r}")
    base = root.resolve()
    destination = (base / Path(relative)).resolve()
    if destination != base and base not in destination.parents:
        raise ValueError(f"refusing path outside output directory: {relative}")
    return destination


def member_digest(archive: tarfile.TarFile, member: tarfile.TarInfo) -> str:
    digest = hashlib.sha256()
    handle = archive.extractfile(member)
    if handle is None:
        raise SystemExit(f"archive member is not readable: {member.name}")
    with handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_member(archive: tarfile.TarFile, member: tarfile.TarInfo, destination: Path, expected_size: int, expected_sha: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".partial")
    digest = hashlib.sha256()
    written = 0
    handle = archive.extractfile(member)
    if handle is None:
        raise SystemExit(f"archive member is not readable: {member.name}")
    try:
        with handle, partial.open("wb") as outgoing:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
                outgoing.write(chunk)
                written += len(chunk)
        if written != expected_size or digest.hexdigest() != expected_sha:
            raise SystemExit(f"extracted bytes do not match the registered member {member.name}")
        partial.replace(destination)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def check_archive(path: Path, row: dict, members: list[dict], extract_root: Path | None) -> int:
    """Verify one archive. Return the number of failed member or archive checks."""
    if not path.is_file():
        print(f"missing {row['filename']}", file=sys.stderr)
        return 1
    size = path.stat().st_size
    digest = sha256_file(path)
    if size != int(row["bytes"]) or digest != row["sha256"]:
        print(f"archive checksum mismatch {row['filename']}", file=sys.stderr)
        return 1
    expected = {item["member"]: item for item in members}
    failures = 0
    with tarfile.open(path, "r:gz") as archive:
        found: dict[str, tarfile.TarInfo] = {}
        for member in archive:
            if not member.isfile() or member.issym() or member.islnk():
                continue
            if unsafe_name(member.name):
                print(f"refusing archive member {member.name}", file=sys.stderr)
                failures += 1
                continue
            found[member.name] = member
        for name, item in expected.items():
            if unsafe_name(name):
                print(f"refusing registered member {name}", file=sys.stderr)
                failures += 1
                continue
            member = found.get(name)
            if member is None or member.size != int(item["bytes"]):
                print(f"member size mismatch {row['filename']} {name}", file=sys.stderr)
                failures += 1
                continue
            member_sha = member_digest(archive, member)
            if member_sha != item["sha256"]:
                print(f"member checksum mismatch {row['filename']} {name}", file=sys.stderr)
                failures += 1
                continue
            if extract_root is None:
                continue
            try:
                destination = safe_destination(extract_root, item["registered_path"])
            except ValueError as exc:
                print(exc, file=sys.stderr)
                failures += 1
                continue
            if destination.is_file() and destination.stat().st_size == member.size and sha256_file(destination) == member_sha:
                print(f"present {item['registered_path']}")
                continue
            write_member(archive, member, destination, member.size, member_sha)
            print(f"extracted {item['registered_path']}")
    if failures == 0:
        print(f"verified {row['filename']} members {len(expected)}", flush=True)
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description="Check VideoACID archives against registered member checksums.")
    parser.add_argument("--archive-dir", type=Path, required=True)
    parser.add_argument("--download", action="store_true", help="Download any archive that is absent or does not match.")
    parser.add_argument(
        "--extract",
        type=Path,
        default=None,
        help="Write verified members to their registered paths under this directory.",
    )
    args = parser.parse_args()
    archives = [row for row in read_csv(SOURCES) if row["dataset"] == "VideoACID"]
    members = read_csv(MEMBERS)
    if len(archives) != 8:
        raise SystemExit(f"expected 8 VideoACID archives, found {len(archives)}")
    if len(members) != 232 or len({row["registered_path"] for row in members}) != 232:
        raise SystemExit("the VideoACID member manifest is no longer the registered 232 recordings")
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
        failures += check_archive(args.archive_dir / row["filename"], row, by_archive[row["filename"]], args.extract)
    if failures:
        raise SystemExit(f"{failures} VideoACID checks failed")
    print(f"videoacid recordings {len(members)}")


if __name__ == "__main__":
    main()
