#!/usr/bin/env python3
"""Download registered source files and verify their checksums.

With no ``--dataset`` and no ``--manifest``, this downloads the twelve
temporal-origin FloreView recordings. ``--dataset VideoACID`` selects
``data/manifests/registered_sources.csv`` and keeps the eight official
archives. An explicit ``--manifest`` is never replaced.

Source videos are not stored in this repository. A file that already
matches the registered size and SHA-256 is left unchanged. A partial
file is resumed. A checksum mismatch is reported and is not replaced
with a different recording.
"""

from __future__ import annotations

import argparse
import hashlib
import socket
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FLOREVIEW_MANIFEST = ROOT / "data" / "manifests" / "floreview_sources.csv"
REGISTERED_MANIFEST = ROOT / "data" / "manifests" / "registered_sources.csv"


def select_manifest(dataset: str, manifest: Path | None) -> Path:
    """Choose the source manifest for this invocation.

    ``--dataset`` without ``--manifest`` reads the registered source
    manifest, which contains VideoACID, VISION, and FloreView. The
    twelve-file FloreView manifest remains the default only when neither
    argument is set.
    """
    if manifest is not None:
        return Path(manifest)
    if dataset:
        return REGISTERED_MANIFEST
    return FLOREVIEW_MANIFEST


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(path: Path) -> list[dict]:
    import csv

    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise SystemExit(f"manifest is empty: {path}")
    return rows


def fetch(url: str, destination: Path, expected_bytes: int) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".partial")
    last_error: Exception | None = None
    for attempt in range(1, 7):
        offset = partial.stat().st_size if partial.exists() else 0
        request = urllib.request.Request(url)
        if offset:
            request.add_header("Range", f"bytes={offset}-")
        try:
            response = urllib.request.urlopen(request, timeout=180)
            status = getattr(response, "status", 200)
            if offset and status == 200:
                offset = 0
                partial.unlink(missing_ok=True)
            mode = "ab" if offset else "wb"
            with response, partial.open(mode) as handle:
                while True:
                    chunk = response.read(1 << 20)
                    if not chunk:
                        break
                    handle.write(chunk)
            break
        except urllib.error.HTTPError as exc:
            if exc.code not in {408, 429} and exc.code < 500:
                raise SystemExit(f"download failed {url}: HTTP {exc.code}") from exc
            last_error = exc
        except (TimeoutError, socket.timeout, urllib.error.URLError, ConnectionError, OSError) as exc:
            last_error = exc
        print(f"retry {attempt} {destination.name}: {last_error}", flush=True)
        time.sleep(min(30, 2 * attempt))
    else:
        raise SystemExit(f"download failed {url}: {last_error}")
    size = partial.stat().st_size
    if expected_bytes and size != expected_bytes:
        raise SystemExit(
            f"size mismatch for {destination.name}: expected {expected_bytes}, received {size}. "
            "The partial file was kept and was not replaced with another source."
        )
    digest = sha256_file(partial)
    partial.replace(destination)
    return digest


def main() -> None:
    parser = argparse.ArgumentParser(description="Download registered source recordings.")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=None, help="Alias of --data-root.")
    parser.add_argument("--limit", type=int, default=0, help="Download at most this many files. Zero means all.")
    parser.add_argument("--dataset", default="", help="Keep only rows whose dataset column matches.")
    args = parser.parse_args()
    if args.data_root is not None and args.data_dir is not None and args.data_root != args.data_dir:
        raise SystemExit("data root was given two different paths")
    args.data_dir = args.data_root or args.data_dir or (ROOT / "data" / "sources")
    manifest = select_manifest(args.dataset, args.manifest)
    try:
        shown = manifest.resolve().relative_to(ROOT)
    except ValueError:
        shown = manifest
    print(f"manifest {shown}")
    rows = read_manifest(manifest)
    if args.dataset:
        rows = [row for row in rows if row.get("dataset") == args.dataset]
        if not rows:
            raise SystemExit(f"no manifest rows for dataset {args.dataset}")
    if args.limit:
        rows = rows[: args.limit]
    failures = 0
    for row in rows:
        relative = Path(row["relative_path"])
        if not row.get("url") or not row.get("sha256") or not row.get("bytes"):
            print(f"no direct verified download for {relative}")
            failures += 1
            continue
        destination = args.data_dir / relative
        expected = row["sha256"].strip().lower()
        expected_bytes = int(row["bytes"])
        if destination.exists() and destination.stat().st_size == expected_bytes and sha256_file(destination) == expected:
            print(f"verified {relative}")
            continue
        print(f"download {row['url']}")
        try:
            digest = fetch(row["url"], destination, expected_bytes)
        except SystemExit as exc:
            print(exc, file=sys.stderr)
            failures += 1
            continue
        if digest != expected:
            destination.unlink(missing_ok=True)
            print(
                f"checksum mismatch for {relative}: expected {expected}, computed {digest}. "
                "No substitute file was kept.",
                file=sys.stderr,
            )
            failures += 1
            continue
        print(f"stored {relative}")
    if failures:
        raise SystemExit(f"{failures} source files could not be verified")


if __name__ == "__main__":
    main()
