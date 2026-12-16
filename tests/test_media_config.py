"""Registered media fields for every temporal-origin recording."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from decoder_grain_forensics.data.media_config import (
    MEDIA_FIELDS,
    apply_registered_media,
    build_source_rows,
    load_registered_media,
    stage_verified_file,
    validate_media_config,
)

REGISTERED = ROOT / "research" / "R8B" / "results" / "canonical_input_manifest.csv"
DOWNLOAD = ROOT / "data" / "manifests" / "floreview_sources.csv"
LIMITED = {
    "FV_D01_R1",
    "FV_D01_P1",
    "FV_D18_R1",
    "FV_D18_P1",
    "FV_D40_R1",
    "FV_D40_P1",
    "FV_D44_R1",
    "FV_D44_P1",
}
FULL = {"FV_D31_R1", "FV_D31_P1", "FV_D46_R1", "FV_D46_P1"}


def test_every_registered_recording_keeps_its_media_fields() -> None:
    registered = load_registered_media(REGISTERED)
    assert set(registered) == LIMITED | FULL
    limited = set()
    full = set()
    for recording_id, row in registered.items():
        attached = apply_registered_media({"recording_id": recording_id, "device_key": row["device_key"]}, row)
        for field in MEDIA_FIELDS:
            assert str(attached[field]) == str(int(row[field]) if field in {
                "crop_x", "crop_y", "rotation", "displayed_width", "displayed_height", "stored_width", "stored_height",
            } else row[field])
        assert attached["crop_x"] == 640
        assert attached["crop_y"] == 348
        assert attached["pix_fmt"] == row["pix_fmt"]
        assert attached["role"] == row["role"]
        assert row["role"] in {"R1", "P1"}
        if attached["range_mode"] == "limited":
            limited.add(recording_id)
            assert attached["range_name"] == "explicit_limited_range_bt601"
        else:
            full.add(recording_id)
            assert attached["range_name"] == "explicit_full_range_bt601"
    assert limited == LIMITED
    assert full == FULL


def test_registered_crop_is_not_replaced() -> None:
    attached = apply_registered_media(
        {"recording_id": "example"},
        {
            "range_mode": "full",
            "range_name": "explicit_full_range_bt601",
            "crop_x": "7",
            "crop_y": "9",
            "rotation": "0",
            "displayed_width": "16",
            "displayed_height": "16",
            "stored_width": "16",
            "stored_height": "16",
            "pix_fmt": "yuvj420p",
            "role": "R1",
        },
    )
    assert (attached["crop_x"], attached["crop_y"]) == (7, 9)
    assert attached["range_mode"] == "full"


def test_missing_range_mode_is_rejected() -> None:
    row = {
        "recording_id": "example",
        "range_name": "explicit_limited_range_bt601",
        "crop_x": 0,
        "crop_y": 0,
        "rotation": 0,
        "displayed_width": 16,
        "displayed_height": 16,
        "stored_width": 16,
        "stored_height": 16,
        "pix_fmt": "yuv420p",
    }
    with pytest.raises(ValueError, match="range_mode"):
        validate_media_config(row)


def test_limited_and_full_range_conversion_differ() -> None:
    sys.path.insert(0, str(ROOT / "research" / "R2B" / "src"))
    from r2b.color import yuv420p_to_rgb

    width, height = 4, 4
    payload = bytes([40]) * (width * height) + bytes([128]) * (width * height // 2)
    limited = yuv420p_to_rgb(payload, height, width, "limited")
    full = yuv420p_to_rgb(payload, height, width, "full")
    assert limited.shape == (height, width, 3)
    assert full.shape == limited.shape
    assert int(limited[0, 0, 0]) != int(full[0, 0, 0])


def test_stage_verified_file_copies_bytes_and_rejects_a_symlink(tmp_path: Path) -> None:
    payload = b"registered-source"
    cache = tmp_path / "cache" / "clip.mp4"
    cache.parent.mkdir()
    cache.write_bytes(payload)
    digest = __import__("hashlib").sha256(payload).hexdigest()
    destination = tmp_path / "data" / "clip.mp4"
    assert stage_verified_file(cache, destination, digest, len(payload)) == "staged"
    assert destination.read_bytes() == payload
    assert not destination.is_symlink()
    assert stage_verified_file(cache, destination, digest, len(payload)) == "present"
    link = tmp_path / "link.mp4"
    link.symlink_to(cache)
    with pytest.raises(ValueError, match="symlink"):
        stage_verified_file(link, tmp_path / "other.mp4", digest, len(payload))


def test_build_source_rows_reports_cache_separately_from_missing_files(tmp_path: Path) -> None:
    download = tmp_path / "download.csv"
    registered = tmp_path / "registered.csv"
    fields = ["recording_id", "device_key", "file_name", "relative_path", "sha256", "bytes"]
    media_fields = ["recording_id", "device_key", *MEDIA_FIELDS]
    payload = b"abc"
    digest = __import__("hashlib").sha256(payload).hexdigest()
    with download.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow({
            "recording_id": "FV_D31_R1",
            "device_key": "FV_D31",
            "file_name": "clip.mp4",
            "relative_path": "device/clip.mp4",
            "sha256": digest,
            "bytes": str(len(payload)),
        })
    with registered.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=media_fields)
        writer.writeheader()
        writer.writerow({
            "recording_id": "FV_D31_R1",
            "device_key": "FV_D31",
            "range_mode": "full",
            "range_name": "explicit_full_range_bt601",
            "crop_x": "3",
            "crop_y": "1",
            "rotation": "0",
            "displayed_width": "8",
            "displayed_height": "8",
            "stored_width": "8",
            "stored_height": "8",
            "pix_fmt": "yuvj420p",
            "role": "R1",
        })
    cache = tmp_path / "cache"
    (cache / "device").mkdir(parents=True)
    (cache / "device" / "clip.mp4").write_bytes(payload)
    prepared, missing, actions = build_source_rows(download, registered, tmp_path / "data", cache)
    assert missing == []
    assert actions == ["staged device/clip.mp4"]
    assert prepared[0]["range_mode"] == "full"
    assert prepared[0]["crop_x"] == 3
    assert Path(prepared[0]["local_path"]).read_bytes() == payload
