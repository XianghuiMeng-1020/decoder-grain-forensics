"""Public dataset selection, safe extraction, and execution-route checks."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name: str, relative: str):
    path = ROOT / relative
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_videoacid_dataset_selects_the_registered_manifest():
    module = load("dgf_download_data", "scripts/download_data.py")
    selected = module.select_manifest("VideoACID", None)
    assert selected.name == "registered_sources.csv"
    rows = [row for row in module.read_manifest(selected) if row["dataset"] == "VideoACID"]
    assert len(rows) == 8
    assert module.select_manifest("", None).name == "floreview_sources.csv"
    explicit = module.FLOREVIEW_MANIFEST
    assert module.select_manifest("VideoACID", explicit) == explicit


def test_safe_destination_rejects_paths_outside_the_output_directory(tmp_path: Path):
    module = load("dgf_recover_videoacid", "scripts/recover_videoacid.py")
    inside = module.safe_destination(tmp_path, "datasets/VideoACID/extracted/clip.mp4")
    assert tmp_path.resolve() in inside.parents
    for relative in ("../outside.mp4", "/tmp/outside.mp4", "datasets/../../outside.mp4"):
        with pytest.raises(ValueError):
            module.safe_destination(tmp_path, relative)


def test_extract_checks_sizes_and_hashes_and_stays_inside_the_directory(tmp_path: Path):
    module = load("dgf_recover_videoacid_extract", "scripts/recover_videoacid.py")
    payload = b"registered-recording"
    member_name = "device/clip.mp4"
    archive_path = tmp_path / "archive.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        info = tarfile.TarInfo(member_name)
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
        evil = tarfile.TarInfo("../evil.mp4")
        evil.size = 4
        archive.addfile(evil, io.BytesIO(b"evil"))
    archive_sha = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    member_sha = hashlib.sha256(payload).hexdigest()
    row = {"filename": archive_path.name, "bytes": str(archive_path.stat().st_size), "sha256": archive_sha}
    members = [
        {
            "member": member_name,
            "bytes": str(len(payload)),
            "sha256": member_sha,
            "registered_path": "datasets/VideoACID/extracted/clip.mp4",
        }
    ]
    output = tmp_path / "restored"
    failures = module.check_archive(archive_path, row, members, output)
    destination = output / "datasets/VideoACID/extracted/clip.mp4"
    assert failures == 1
    assert destination.read_bytes() == payload
    assert not (tmp_path / "evil.mp4").exists()
    members[0]["registered_path"] = "../escape.mp4"
    refused = module.check_archive(archive_path, row, members, output)
    assert refused >= 1
    assert not (tmp_path / "escape.mp4").exists()


def test_reference_comparison_reads_both_tables_without_editing_them(tmp_path: Path):
    module = load("dgf_run_experiments_compare", "scripts/run_experiments.py")
    generated = tmp_path / "generated"
    reference = tmp_path / "reference"
    generated.mkdir()
    reference.mkdir()
    header = "recording_id,window,condition,representation,hypothesis,status,primary_score\n"
    body = "a,L0,FULL_CENTER,G,H0,CODEC_TEMPLATE_SUPPORTED,0.2\n"
    (generated / "observed_hypothesis_scores.csv").write_text(header + body, encoding="utf-8")
    (reference / "observed_hypothesis_scores.csv").write_text(header + body, encoding="utf-8")
    before = (reference / "observed_hypothesis_scores.csv").read_bytes()
    report = module.compare_registered(generated, reference)
    assert report["reference_directory_modified"] is False
    assert report["tables"]["observed_hypothesis_scores.csv"]["agreement"] is True
    assert report["agreement"] is False
    assert (reference / "observed_hypothesis_scores.csv").read_bytes() == before


def test_temporal_execute_reports_missing_canonical_inputs(tmp_path: Path):
    completed = subprocess.run(
        [
            sys.executable,
            "scripts/run_experiments.py",
            "--family",
            "temporal_origin",
            "--execute",
            "--output-root",
            str(tmp_path),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode != 0
    assert "Canonical inputs" in completed.stderr


def test_spatial_coordinate_replay_and_libaom_identity():
    module = load("dgf_run_experiments_routes", "scripts/run_experiments.py")
    spatial = module.spatial_replay()
    encoder = module.encoder_replay()
    assert spatial["category"] == "A"
    assert spatial["media_category"] == "C"
    assert encoder["version"] == "3.12.1"
    assert encoder["cross_platform_reproduction_established"] is False
