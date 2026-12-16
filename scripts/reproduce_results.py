#!/usr/bin/env python3
"""Run numerical replay, then report which media stages still need sources."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    command = [sys.executable, str(ROOT / "scripts" / "verify_results.py")]
    completed = subprocess.run(command, check=False)
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)
    print("Numerical replay finished.")
    print("Family numerical replays: python scripts/run_experiments.py --all")
    print("That command does not encode video.")
    print("End-to-end temporal-origin media reproduction starts from the official recordings:")
    print("  python scripts/download_data.py --data-root data/sources")
    print("  python scripts/prepare_data.py --execute --data-root data/sources --output-root outputs/media")
    print("  python scripts/run_experiments.py --family temporal_origin --execute --output-root outputs/media")


if __name__ == "__main__":
    main()
