"""Copy registered files out of their tracked repository paths.

The historical relative path and the tracked path name the same bytes.
The command checks size and SHA-256 before it writes a copy.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "data" / "manifests" / "tracked_copies.csv"


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise SystemExit(f"no rows in {path}")
    seen = set()
    for row in rows:
        key = row["historical_path"]
        if key in seen:
            raise SystemExit(f"duplicate historical path {key}")
        seen.add(key)
        if not row["tracked_path"] or not row["sha256"] or not row["bytes"]:
            raise SystemExit(f"incomplete row for {key}")
    return rows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_file(root: Path, row: dict[str, str]) -> Path:
    path = root / row["tracked_path"]
    if path.is_symlink():
        raise SystemExit(f"refusing symlink {path}")
    if not path.is_file():
        raise SystemExit(f"missing tracked file {path}")
    if path.stat().st_size != int(row["bytes"]):
        raise SystemExit(f"size mismatch for {row['tracked_path']}")
    digest = sha256_file(path)
    if digest != row["sha256"]:
        raise SystemExit(f"checksum mismatch for {row['tracked_path']}")
    return path


def restore(root: Path, manifest: Path, output_root: Path | None) -> int:
    rows = load_rows(manifest)
    for row in rows:
        source = source_file(root, row)
        print(f"verified {row['tracked_path']}")
        if output_root is None:
            continue
        destination = output_root / row["historical_path"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".copying")
        temporary.write_bytes(source.read_bytes())
        if sha256_file(temporary) != row["sha256"]:
            temporary.unlink()
            raise SystemExit(f"copy mismatch for {row['historical_path']}")
        os.replace(temporary, destination)
        print(f"restored {row['historical_path']}")
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    count = restore(ROOT, args.manifest, args.output_root)
    print(f"tracked copies {count}")


if __name__ == "__main__":
    main()
