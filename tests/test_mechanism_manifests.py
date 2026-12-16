"""Scientific identities in the portable early-mechanism manifests.

Command strings no longer contain the historical absolute workspace prefix.
Checksums, frame indices, crops, and grain settings are unchanged.
"""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "data" / "manifests" / "mechanism"


def rows(name: str) -> list[dict[str, str]]:
    with (MANIFESTS / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_source_manifest_keeps_six_registered_vision_files() -> None:
    table = rows("source_manifest.csv")
    assert len(table) == 6
    assert {row["device"] for row in table} == {"D01", "D02", "D04", "D06", "D07", "D08"}
    assert all(row["url"].startswith("https://lesc.dinfo.unifi.it/VISION/dataset/") for row in table)
    assert all("/Users/" not in row["url"] for row in table)


def test_encoding_manifest_uses_one_canonical_identity_per_device() -> None:
    table = rows("encoding_manifest.csv")
    assert len(table) == 12
    grouped: dict[tuple[str, str], set[str]] = {}
    for row in table:
        grouped.setdefault((row["device"], row["category"]), set()).add(row["canonical_sha256"])
        assert row["condition"] in {"E0", "E1"}
        assert "/workspace/" not in row["encoding_command"]
        assert "/Users/" not in row["encoding_command"]
    assert all(len(values) == 1 for values in grouped.values())
    assert {row["bitstream_sha256"] for row in table} == {
        "4054b88568c173f0147b316cb356bf95fd59e9ae5c4e7a149dd55e1182ad291a",
        "bb5cd77fd47ca0ceceb438e87c32eb1925d49ae6ccec2b53d63532c3d4127f6f",
        "7143c9f191492330de4cabf6fc6c4888d63111e477fd6b1205497ec93d533e20",
        "47d0bf4920f4257bb5be78d9f58fffa02f32da0786f4f37108642c8060c76216",
        "4b96506258dfbbd5126156769e4d7dbe82145077da659661a5ba0d17ddd23327",
        "ffe0742ab56507cdaa1b7e5795371b010606bde91479e0f597bd6a96eddc5e41",
        "dc999e5a3868eb4f4a9fbdfb2e294c8e183100098aee510ef9d5def4ede354f2",
        "f17e4b4211994384e8e1348dc8da67245be08185feb84682ab003235cc2cfd02",
        "9a7fdc17f72ba9ab6d3a97affac99e9b757971c9522ca84880f24bea13d55ce5",
        "1817008a3cc8ecac2f7414951efe725f8033fc082f158fadbf84682a62284e3a",
        "8feeff642c5705084bca7325cd3f0274ecf8f7107df6af0053953dd004e25ba4",
        "53a7d8d05fb6b1374fc3e43aa18bca05ea964ff05da1018fbcace30a58907f5b",
    }


def test_canonical_frames_keep_even_crops_and_original_indices() -> None:
    table = rows("canonical_frame_manifest.csv")
    assert len(table) == 96
    for row in table:
        assert int(row["crop_x"]) % 2 == 0
        assert int(row["crop_y"]) % 2 == 0
        assert int(row["rotation"]) == 0
        assert len(row["frame_sha256"]) == 64


def test_decoder_manifest_separates_grain_off_and_grain_on() -> None:
    table = rows("decoder_output_manifest.csv")
    assert len(table) == 12
    for row in table:
        assert "'-filmgrain', '0'" in row["off_command"]
        assert "'-filmgrain', '1'" in row["on_command"]
        assert "/workspace/" not in row["off_command"]
        if row["condition"] == "E0":
            assert row["off_raw_yuv_sha256"] == row["on_raw_yuv_sha256"]
            assert row["e0_grain_free_identical"] == "True"
        else:
            assert row["off_raw_yuv_sha256"] != row["on_raw_yuv_sha256"]


def test_r1b_protocol_keeps_registered_prediction_without_local_paths() -> None:
    protocol = (ROOT / "research" / "R1B" / "manifests" / "r1b_frozen_protocol.yaml").read_text(encoding="utf-8")
    assert "7391" in protocol and "3381" in protocol
    assert "sigma: 1.2" in protocol
    assert "retain_frames: 48" in protocol
    assert "PRIV12_P0_PI_HANDOFF.zip" in protocol
    assert "/Users/" not in protocol
    assert "/workspace/" not in protocol
