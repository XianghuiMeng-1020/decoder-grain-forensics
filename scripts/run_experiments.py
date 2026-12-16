#!/usr/bin/env python3
"""Run a registered experiment family when its inputs are present."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

FAMILIES = (
    "mechanism",
    "spatial_origin",
    "encoder_generalization",
    "independent_devices",
    "temporal_origin",
    "score_projection",
    "template_ablation",
)


def check_config() -> None:
    from decoder_grain_forensics import configure

    configure(ROOT)
    from r8b.common import (
        CROP_H,
        CROP_W,
        FPS,
        FRAME_END,
        GEOMETRY,
        LONG_FRAMES,
        PHASE_SEEDS,
        PRIMARY_THRESHOLD,
        RESET_FRAMES,
        SKIP_FRAMES,
        SUPPORT_THRESHOLD,
        THRESHOLDS,
        WINDOW_FRAMES,
    )

    expected = {
        "long_frames": LONG_FRAMES,
        "reset_frames": RESET_FRAMES,
        "window_frames": WINDOW_FRAMES,
        "skip_frames": SKIP_FRAMES,
        "frame_end": FRAME_END,
        "fps": FPS,
        "geometry": list(GEOMETRY),
        "crop": [CROP_W, CROP_H],
        "support_threshold": SUPPORT_THRESHOLD,
        "pce_thresholds": list(THRESHOLDS),
        "primary_pce_threshold": PRIMARY_THRESHOLD,
        "phase_seed_first": PHASE_SEEDS[0],
        "phase_seed_last": PHASE_SEEDS[-1],
    }
    text = (ROOT / "configs" / "experiments" / "temporal_origin.yaml").read_text(encoding="utf-8")
    for key, value in expected.items():
        rendered = str(value).replace("'", "")
        if f"{key}:" not in text:
            raise SystemExit(f"config is missing {key}")
        if str(value) not in text and rendered not in text:
            raise SystemExit(f"config value for {key} does not match the implementation ({value})")
    print("temporal-origin configuration matches the implementation")


def temporal(output: Path) -> None:
    from decoder_grain_forensics import configure

    configure(ROOT, output=output)
    from r8b.common import mark_start
    from r8b.media import encode_and_fingerprint

    manifest = output / "results" / "canonical_recordings.json"
    if not manifest.exists():
        raise SystemExit(
            "Canonical inputs are not in the output directory. "
            "Run scripts/prepare_data.py --execute --output-root "
            f"{output} first."
        )
    import json

    sources = json.loads(manifest.read_text(encoding="utf-8"))
    mark_start()
    result = encode_and_fingerprint(sources)
    print(f"encoded recordings {len(result['recordings'])}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run registered experiment workflows.")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--check-config", action="store_true")
    parser.add_argument("--family", choices=FAMILIES)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None, help="Alias of --output-root.")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    if args.output_root is not None and args.output is not None and args.output_root != args.output:
        raise SystemExit("output root was given two different paths")
    args.output = args.output_root or args.output or (ROOT / "outputs" / "media")
    if args.list or not any((args.check_config, args.family, args.all)):
        for name in FAMILIES:
            print(name)
    if args.check_config or args.all:
        check_config()
    if args.all and not args.family:
        print("Numerical replay of the included arrays: python scripts/verify_results.py")
        print("Media execution requires downloaded sources and an explicit --family temporal_origin --execute.")
        return
    if args.family == "temporal_origin" and args.execute:
        temporal(args.output)
        return
    if args.family == "score_projection" and args.execute:
        from decoder_grain_forensics.projection import replay

        print(replay(ROOT))
        return
    if args.family == "template_ablation" and args.execute:
        from decoder_grain_forensics.ablation import replay

        print(replay(ROOT, args.output))
        return
    if args.family and args.execute:
        raise SystemExit(
            f"{args.family} is preserved as source and reference tables. "
            "Its end-to-end media runner is the historical module under research/. "
            "The compact numerical replay entrypoint is scripts/verify_results.py. "
            "temporal_origin is the media family wired to --execute."
        )
    if args.family:
        print(f"{args.family}: implementation and reference tables are in the repository")


if __name__ == "__main__":
    main()
