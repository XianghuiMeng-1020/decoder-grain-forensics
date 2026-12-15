"""Executed R1B controls. A test that does not run is not reported as passed."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from analyze import category_masks, corr_cov, temporal_decomposition
from common import (
    FRAME_BYTES,
    P0_SHA256,
    P0_ZIP,
    R0R1A_BYTES,
    R0R1A_SHA256,
    R0R1A_ZIP,
    R1B,
    ROOT,
    read_csv,
    sha256_file,
)
from metrics import correlation, covariance, frame_quantities, signed_grain, support

RESULTS = R1B / "results"
MANIFESTS = R1B / "manifests"


def test_01_historical_archive_integrity():
    assert P0_ZIP.exists()
    assert sha256_file(P0_ZIP) == P0_SHA256
    assert R0R1A_ZIP.stat().st_size == R0R1A_BYTES
    assert sha256_file(R0R1A_ZIP) == R0R1A_SHA256


def test_02_native_source_hashes():
    expected = json.loads((ROOT / "datasets/VISION/manifests/expected_flat_source_sha256.json").read_text())
    rows = {row["device"]: row for row in read_csv(MANIFESTS / "source_manifest.csv")}
    assert set(rows) == set(expected)
    for device, digest in expected.items():
        record = json.loads((ROOT / "datasets/VISION/metadata" / f"source_{device}.json").read_text())
        native = ROOT / "datasets/VISION/native" / record["filename"]
        assert sha256_file(native) == digest
        assert rows[device]["native_sha256"] == digest
        assert rows[device]["hash_match"] == "true"


def test_03_canonical_source_extraction():
    rows = read_csv(MANIFESTS / "canonical_frame_manifest.csv")
    assert len(rows) == 288
    for device in ("D01", "D02", "D04", "D06", "D07", "D08"):
        path = R1B / "arrays/canonical" / f"{device}.yuv"
        assert path.stat().st_size == 48 * FRAME_BYTES
        selected = [row for row in rows if row["device"] == device]
        assert [int(row["canonical_index"]) for row in selected] == list(range(48))
        assert [int(row["original_presented_index"]) for row in selected] == list(range(16, 64))


def test_04_historical_sixteen_frame_equivalence():
    rows = read_csv(MANIFESTS / "canonical_frame_manifest.csv")
    for device in ("D01", "D02", "D04", "D06", "D07", "D08"):
        historical = json.loads((ROOT / "datasets/VISION/metadata" / f"source_{device}.json").read_text())
        raw = (R1B / "arrays/canonical" / f"{device}.yuv").read_bytes()
        for index in range(16):
            frame = raw[index * FRAME_BYTES:(index + 1) * FRAME_BYTES]
            assert __import__("hashlib").sha256(frame).hexdigest() == historical["canonical_frame_sha256"][index]
            row = next(item for item in rows if item["device"] == device and int(item["canonical_index"]) == index)
            assert row["historical_match"] == "true"


def test_05_registered_encoder_option_validation():
    protocol = (MANIFESTS / "r1b_frozen_protocol.yaml").read_text()
    profiles = json.loads((R1B / "configs/encoder_profiles.json").read_text())
    environment = json.loads((MANIFESTS / "encoder_environment_manifest.json").read_text())
    assert "film-grain=8:film-grain-denoise=1" in " ".join(profiles["svt"]["C"])
    assert "expr:eq(n,24)" in profiles["svt"]["K"]
    assert "enable-force-key-frames=1" in " ".join(profiles["svt"]["K"])
    assert "--denoise-noise-level=8" in profiles["aom"]["C"]
    assert "--denoise-noise-level=0" in profiles["aom"]["E0"]
    assert "--kf-min-dist=24" in profiles["aom"]["K"]
    assert "--cpu-used=6" in profiles["aom"]["C"]
    assert "-preset" in profiles["svt"]["C"] and "6" in profiles["svt"]["C"]
    assert environment["libsvtav1_film_grain_documented"] is True
    assert environment["aomenc_denoise_noise_level_documented"] is True
    assert "7391" in protocol and "3381" in protocol


def test_06_expected_encoded_frame_counts():
    rows = read_csv(RESULTS / "decoded_output_manifest.csv")
    counts = {}
    for row in rows:
        counts.setdefault((row["device"], row["encoder"], row["condition"]), 0)
        counts[(row["device"], row["encoder"], row["condition"])] += 1
    assert len(counts) == 60
    for key, count in counts.items():
        assert count == (24 if key[2] in {"S0", "S1"} else 48)


def test_07_independent_segment_extraction():
    sessions = read_csv(MANIFESTS / "encoding_session_manifest.csv")
    for device in ("D01", "D02", "D04", "D06", "D07", "D08"):
        for encoder in ("svt", "aom"):
            by_condition = {row["condition"]: row for row in sessions if row["device"] == device and row["encoder"] == encoder}
            assert by_condition["S0"]["source_start"] == "0" and by_condition["S0"]["source_end"] == "23"
            assert by_condition["S1"]["source_start"] == "24" and by_condition["S1"]["source_end"] == "47"
            assert by_condition["S0"]["command"] != by_condition["S1"]["command"]
            assert by_condition["S0"]["bitstream_sha256"] != by_condition["S1"]["bitstream_sha256"]
            assert by_condition["S0"]["separate_invocation"] == "true"


def test_08_source_frame_alignment():
    pictures = read_csv(RESULTS / "decoded_output_manifest.csv")
    sessions = {(row["stream_id"]): row for row in read_csv(MANIFESTS / "encoding_session_manifest.csv")}
    for picture in pictures:
        start = int(sessions[picture["stream_id"]]["source_start"])
        assert int(picture["canonical_index"]) == start + int(picture["presentation_index"])


def test_09_actual_keyframe_detection():
    declared = read_csv(RESULTS / "keyframe_comparison_results.csv")
    pictures = read_csv(RESULTS / "decoded_output_manifest.csv")
    assert len(declared) == 12
    for row in declared:
        frame = next(
            picture for picture in pictures
            if picture["device"] == row["device"] and picture["encoder"] == row["encoder"]
            and picture["condition"] == "K" and picture["presentation_index"] == "24"
        )
        assert (frame["keyframe"] == "true") == (row["condition_realized"] == "true")
        if row["condition_realized"] == "true":
            assert "24" in row["forced_keyframe_indices"].split(";")


def test_10_native_effective_seed_extraction():
    from grainlib import DIRECT, GrainSession, remux_ivf
    pictures = read_csv(RESULTS / "decoded_output_manifest.csv")
    target = next(row for row in pictures if row["stream_id"] == "D01_svt_C" and row["presentation_index"] == "0")
    absent = next(row for row in pictures if row["condition"] == "E0" and row["presentation_index"] == "0")
    assert target["film_grain_present"] == "true" and target["effective_seed"] not in {"", "0"}
    assert absent["film_grain_present"] == "false" and absent["effective_seed"] == ""
    bitstream = R1B / "bitstreams/D01_svt_C.mp4"
    ivf = R1B / "logs/pytest_d01_svt_c.ivf"
    remux_ivf(bitstream, ivf)
    with GrainSession(ivf) as session:
        _base, info = session.base(0)
        _direct, dinfo = session.synthesize(0, DIRECT, 0, 0)
    assert int(info.film_grain_present) == 1
    assert str(int(info.seed)) == target["effective_seed"]
    assert int(info.seed) == int(dinfo.seed)


def test_11_grain_disabled_negative_control():
    rows = [row for row in read_csv(RESULTS / "negative_control_results.csv") if row["record"] == "stream"]
    assert len(rows) == 12
    for row in rows:
        assert row["grain_present_count"] == "0"
        assert row["max_abs_grain"] == "0"
        assert row["base_equals_rendered"] == "true"
    pictures = [row for row in read_csv(RESULTS / "decoded_output_manifest.csv") if row["condition"] == "E0"]
    assert pictures
    assert all(row["film_grain_present"] == "false" and row["base_equals_grain_enabled"] == "true" for row in pictures)


def test_12_signed_pixel_subtraction():
    base = np.array([0, 255, 10], dtype=np.uint8)
    rendered = np.array([2, 250, 10], dtype=np.uint8)
    assert signed_grain(base, rendered).tolist() == [2, -5, 0]


def test_13_zero_variance_handling():
    assert correlation(np.zeros(6), np.ones(6)) is None
    assert correlation(np.arange(6, dtype=np.float64), np.arange(6, dtype=np.float64)) == 1


def test_14_seed_equality_category_assignment():
    present = np.array([True, True])
    seeds = np.array([9, 4])
    index = np.array([0, 1])
    values = np.array([[0.8, np.nan], [-0.2, 0.1]])
    masks = category_masks(present, present, seeds, seeds, index, index, values)
    assert int(masks["same_position_equal_seed"].sum()) == 2
    assert int(masks["different_position_unequal_seed"].sum()) == 1
    assert int(masks["same_position_unequal_seed"].sum()) == 0
    assert int(masks["valid"].sum()) == 3


def test_15_matrix_indexing_and_denominator_accounting():
    rows = read_csv(RESULTS / "cross_device_matrix_index.csv")
    categories = read_csv(RESULTS / "seed_equality_category_results.csv")
    matrix_id = "D04_D06_svt_C_vs_svt_C"
    selected = [row for row in rows if row["matrix_id"] == matrix_id]
    payload = np.load(RESULTS / "matrices" / f"{matrix_id}.npz")
    assert payload["raw_grain_correlation"].shape == (48, 48)
    assert len(selected) == 48 * 48
    valid = next(row for row in categories if row["matrix_id"] == matrix_id and row["category"] == "all_cells")
    named = [row for row in categories if row["matrix_id"] == matrix_id and row["category"] != "all_cells" and row["category"] != "unsupported_keyframe_condition"]
    assert sum(int(row["valid_count"]) for row in named) == int(valid["valid_count"])
    assert int(valid["cell_count"]) == 48 * 48


def test_16_spatial_covariance_decomposition():
    arrays = {}
    for device in ("D04", "D06"):
        with np.load(R1B / "arrays/decoded" / f"{device}_svt_C.npz") as payload:
            arrays[device] = (payload["base_luma"][0], payload["on_luma"][0])
    quantities = frame_quantities(arrays["D04"][0], arrays["D04"][1], arrays["D06"][0], arrays["D06"][1])
    row = next(
        item for item in read_csv(RESULTS / "same_position_grain_results.csv")
        if item["matrix_id"] == "D04_D06_svt_C_vs_svt_C" and item["presentation_index"] == "0"
    )
    assert abs(float(row["raw_grain_correlation"]) - quantities["raw_grain_correlation"]) < 1e-8
    assert abs(float(row["direct_grain_covariance"]) - quantities["direct_grain_covariance"]) < 1e-8
    term_sum = sum(float(row[name]) for name in ("term_off_off", "term_off_grain", "term_grain_off", "term_grain_grain"))
    assert abs(term_sum - quantities["on_covariance"]) < 1e-8
    assert float(row["covariance_additivity_error"]) < 1e-8


def test_17_temporal_covariance_decomposition():
    rows = read_csv(RESULTS / "temporal_covariance_decomposition.csv")
    assert rows
    assert max(float(row["identity_error"]) for row in rows) < 1e-6
    generator = np.random.default_rng(4)
    left = generator.normal(size=(4, 32))
    right = generator.normal(size=(4, 32))
    left -= left.mean(axis=1, keepdims=True)
    right -= right.mean(axis=1, keepdims=True)
    result = temporal_decomposition(left, right, np.arange(4), np.arange(4), np.ones(4, dtype=bool), np.ones(4, dtype=bool))
    assert result["identity_error"] < 1e-10
    assert abs((result["matched_position"] + result["off_position"]) - result["pairwise_sum"]) < 1e-10


def test_18_aggregation_prefix_correctness():
    rows = read_csv(RESULTS / "temporal_aggregation_results.csv")
    allowed = {"1", "2", "4", "8", "16", "24", "48"}
    assert {row["prefix"] for row in rows} <= allowed
    segment = [row for row in rows if row["condition_a"] == "S0" and row["condition_b"] == "S1"]
    continuous = [row for row in rows if row["condition_a"] == "C" and row["condition_b"] == "C" and row["encoder_a"] == row["encoder_b"]]
    assert segment and "48" not in {row["prefix"] for row in segment}
    assert "48" in {row["prefix"] for row in continuous}
    assert "1" in {row["prefix"] for row in continuous}


def test_19_vectorized_versus_direct_metric_agreement():
    generator = np.random.default_rng(19)
    left = generator.normal(size=(3, 224 * 304))
    right = generator.normal(size=(2, 224 * 304))
    centered_left = left - left.mean(axis=1, keepdims=True)
    centered_right = right - right.mean(axis=1, keepdims=True)
    matrix, covariances = corr_cov(centered_left, centered_right)
    direct = correlation(left[2], right[1])
    assert abs(matrix[2, 1] - direct) < 1e-10
    assert abs(covariances[2, 1] - covariance(left[2], right[1])) < 1e-10


def test_20_deterministic_representative_replay():
    with np.load(R1B / "arrays/decoded/D04_svt_C.npz") as left, np.load(R1B / "arrays/decoded/D06_svt_C.npz") as right:
        grain_a = support(signed_grain(left["base_luma"][0], left["on_luma"][0])).astype(np.float64)
        grain_b = support(signed_grain(right["base_luma"][0], right["on_luma"][0])).astype(np.float64)
    saved = np.load(RESULTS / "matrices/D04_D06_svt_C_vs_svt_C.npz")["raw_grain_correlation"][0, 0]
    assert abs(correlation(grain_a, grain_b) - float(saved)) < 1e-8


def test_21_freeze_integrity_and_log_order():
    lines = (MANIFESTS / "r1b_freeze_sha256.txt").read_text().splitlines()
    assert len(lines) >= 10
    for line in lines:
        digest, relative = line.split("  ", 1)
        assert sha256_file(R1B / relative) == digest
    log_text = (R1B / "logs/r1b_execution.log").read_text()
    freeze_at = log_text.find("FREEZE_WRITTEN")
    primary_at = log_text.find("ENCODE device=D04")
    analyze_at = log_text.find("ANALYZE_START")
    assert 0 <= freeze_at < primary_at < analyze_at
