"""Subprocess entry for observed scoring. It receives no private-data arguments."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
ENTRIES = [
    ROOT / "research" / "R1A" / "src",
    ROOT / "research" / "R2A" / "src",
    ROOT / "research" / "R2B" / "src",
    ROOT / "research" / "R4A" / "src",
    ROOT / "research" / "R6A" / "src",
    ROOT / "research" / "R6A2" / "src",
    ROOT / "research" / "R8B" / "src",
]
for path in reversed(ENTRIES):
    text = str(path)
    if text in sys.path:
        sys.path.remove(text)
    sys.path.insert(0, text)

from r8b.hypotheses import bundles
from r8b.observe import run_jobs


def main() -> None:
    jobs = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    allow = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    destination = Path(sys.argv[3])
    canary = Path(sys.argv[4])
    payload = run_jobs(jobs, allow, bundles(), canary)
    destination.write_text(json.dumps(payload), encoding="utf-8")


if __name__ == "__main__":
    main()
