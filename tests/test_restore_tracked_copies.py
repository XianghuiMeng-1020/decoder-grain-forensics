"""The four historical paths are byte copies of tracked repository files."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from restore_tracked_copies import load_rows, restore, sha256_file


MANIFEST = ROOT / "data" / "manifests" / "tracked_copies.csv"


def test_tracked_copies_match_the_manifest() -> None:
    count = restore(ROOT, MANIFEST, None)
    assert count == 4


def test_restore_writes_the_historical_names(tmp_path: Path) -> None:
    rows = load_rows(MANIFEST)
    restore(ROOT, MANIFEST, tmp_path)
    for row in rows:
        destination = tmp_path / row["historical_path"]
        assert destination.is_file()
        assert not destination.is_symlink()
        assert destination.stat().st_size == int(row["bytes"])
        assert sha256_file(destination) == row["sha256"]
        assert sha256_file(ROOT / row["tracked_path"]) == row["sha256"]
