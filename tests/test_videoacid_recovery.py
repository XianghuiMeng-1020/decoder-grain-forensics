"""The VideoACID recovery manifest stays tied to the registered archives."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_videoacid_member_manifest_covers_the_eight_archives():
    with (ROOT / "data/manifests/registered_sources.csv").open(newline="", encoding="utf-8") as handle:
        archives = [row["filename"] for row in csv.DictReader(handle) if row["dataset"] == "VideoACID"]
    with (ROOT / "data/manifests/videoacid_members.csv").open(newline="", encoding="utf-8") as handle:
        members = list(csv.DictReader(handle))
    assert len(archives) == 8
    assert {row["archive"] for row in members} == set(archives)
    assert len({row["registered_path"] for row in members}) == len(members) == 232
    assert all(row["registered_path"].startswith("datasets/VideoACID/") for row in members)
    assert all(len(row["sha256"]) == 64 and row["bytes"].isdigit() for row in members)
