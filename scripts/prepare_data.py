#!/usr/bin/env python3
"""Check downloaded sources, or build canonical YUV inputs on request.

Canonical frames and encoded bitstreams are written to the output
directory. Reference result tables in the repository are not modified.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from decoder_grain_forensics import configure


def rows(manifest: Path, data_dir: Path) -> tuple[list[dict], list[str]]:
    with manifest.open(newline="", encoding="utf-8") as handle:
        table = list(csv.DictReader(handle))
    prepared = []
    missing = []
    for row in table:
        path = data_dir / row["relative_path"]
        if not path.is_file():
            missing.append(str(path))
            continue
        prepared.append({
            "recording_id": row["recording_id"],
            "device_key": row["device_key"],
            "local_path": str(path),
            "displayed_width": int(row["displayed_width"]),
            "displayed_height": int(row["displayed_height"]),
            "sha256": row["sha256"],
        })
    return prepared, missing


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare canonical video inputs.")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data" / "manifests" / "floreview_sources.csv")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "sources")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "media")
    parser.add_argument("--execute", action="store_true", help="Run canonicalization into the output directory.")
    args = parser.parse_args()
    prepared, missing = rows(args.manifest, args.data_dir)
    print(f"sources present {len(prepared)}")
    print(f"sources missing {len(missing)}")
    for path in missing:
        print(f"missing {path}")
    if not args.execute:
        print("canonicalization was not started. Pass --execute after the source files are present.")
        return
    if missing:
        raise SystemExit("refusing to canonicalize while registered sources are missing")
    configure(ROOT, output=args.output)
    from r2b.geometry import even_center_crop
    from r8b.common import CROP_H, CROP_W, mark_start
    from r8b.media import canonical_and_reset

    for row in prepared:
        origin_x, origin_y = even_center_crop(
            row["displayed_width"], row["displayed_height"], CROP_W, CROP_H
        )
        row["crop_x"] = origin_x
        row["crop_y"] = origin_y
    mark_start()
    built = canonical_and_reset(prepared)
    record = args.output / "results" / "canonical_recordings.json"
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(built, indent=2) + "\n", encoding="utf-8")
    print(f"canonical recordings {len(built)}")
    for row in built:
        print(row["recording_id"], row["canonical_long_sha256"], row["reset_equals_long_suffix"])


if __name__ == "__main__":
    main()
