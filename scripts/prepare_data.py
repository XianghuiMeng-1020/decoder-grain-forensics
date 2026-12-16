#!/usr/bin/env python3
"""Check downloaded sources, or build canonical YUV inputs on request.

Canonical frames and encoded bitstreams are written to the output
directory. Reference result tables in the repository are not modified.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from decoder_grain_forensics import configure
from decoder_grain_forensics.data.media_config import build_source_rows, validate_media_config


def choose_path(primary: Path | None, alias: Path | None, default: Path, label: str) -> Path:
    if primary is not None and alias is not None and primary != alias:
        raise SystemExit(f"{label} was given two different paths")
    return primary or alias or default


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare canonical video inputs.")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data" / "manifests" / "floreview_sources.csv")
    parser.add_argument(
        "--registered-media",
        type=Path,
        default=ROOT / "research" / "R8B" / "results" / "canonical_input_manifest.csv",
        help="Registered color range, crop, rotation, and pixel format for each recording.",
    )
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=None, help="Alias of --data-root.")
    parser.add_argument("--cache-root", type=Path, default=None, help="Directory of checksum-matched source copies.")
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None, help="Alias of --output-root.")
    parser.add_argument("--execute", action="store_true", help="Run canonicalization into the output directory.")
    args = parser.parse_args()
    data_root = choose_path(args.data_root, args.data_dir, ROOT / "data" / "sources", "data root")
    output_root = choose_path(args.output_root, args.output, ROOT / "outputs" / "media", "output root")
    prepared, missing, actions = build_source_rows(
        args.manifest, args.registered_media, data_root, args.cache_root
    )
    for action in actions:
        print(action)
    print(f"sources present {len(prepared)}")
    print(f"sources missing {len(missing)}")
    for path in missing:
        print(f"missing {path}")
    if args.cache_root is not None:
        print("cache copies are checksum-matched local files and are not public download results")
    if not args.execute:
        print("canonicalization was not started. Pass --execute after the source files are present.")
        return
    if missing:
        raise SystemExit("refusing to canonicalize while registered sources are missing")
    for row in prepared:
        validate_media_config(row)
    configure(ROOT, output=output_root)
    from r8b.common import mark_start
    from r8b.media import canonical_and_reset

    mark_start()
    built = canonical_and_reset(prepared)
    record = output_root / "results" / "canonical_recordings.json"
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(built, indent=2) + "\n", encoding="utf-8")
    print(f"canonical recordings {len(built)}")
    for row in built:
        print(row["recording_id"], row["canonical_long_sha256"], row["reset_equals_long_suffix"])


if __name__ == "__main__":
    main()
