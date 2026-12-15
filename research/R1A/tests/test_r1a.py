"""Registered R1A correctness tests. Each test is executed by pytest."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "research" / "R1A" / "src"
sys.path.insert(0, str(SRC))

from grainlib import DIRECT, PRIVATE, GrainSession, canonical_nonseed
from metrics import correlation, frame_quantities, median_defined, signed_grain
from prepare import R1A, device_record, ensure_ivf
from seeds import candidate, register_seeds

DEVICES = ("D01", "D02", "D04", "D06", "D07", "D08")
MANIFESTS = R1A / "manifests"
RESULTS = R1A / "results"


def _csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _presentation() -> list[dict]:
    text = (MANIFESTS / "presentation_order_grain_manifest.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def test_01_historical_input_integrity():
    rows = _csv(MANIFESTS / "input_bitstream_manifest.csv")
    assert len(rows) == 12
    assert all(row["match"] == "True" for row in rows)
    assert len({row["sha256"] for row in rows}) == 12


def test_02_native_decoder_initialization():
    with GrainSession(ensure_ivf("D01", "E1")) as session:
        assert session.version == "1.5.3"
        assert session.frame_count == 16
        _, info = session.base(0)
    assert int(info.apply_grain_setting) == 0
    assert int(info.n_threads) == 1
    assert int(info.width) == 320 and int(info.height) == 240 and int(info.bpc) == 8


def test_03_presentation_frame_alignment():
    for device in DEVICES:
        item = device_record(device)["conditions"]["E1"]
        with np.load(ROOT / item["decoded_path"]) as historical, np.load(R1A / "arrays" / f"{device}_E1_luma.npz") as saved:
            assert np.array_equal(saved["base_luma"], historical["off"])
            assert np.array_equal(saved["native_luma"], historical["on"])


def test_04_metadata_ownership_and_isolation():
    with GrainSession(ensure_ivf("D01", "E1")) as session:
        base, info = session.base(0)
        seed = int(info.seed)
        rendered, used = session.synthesize(0, PRIVATE, 1, seed)
        repeated, repeated_info = session.base(0)
        assert len(rendered) == session.frame_bytes
        assert int(used.seed) == seed
        assert repeated == base
        assert canonical_nonseed(repeated_info) == canonical_nonseed(info)
    with GrainSession(ensure_ivf("D01", "E1")) as fresh:
        fresh_base, fresh_info = fresh.base(0)
    assert fresh_base == base
    assert int(fresh_info.seed) == seed


def test_05_original_seed_reproduction():
    rows = _csv(RESULTS / "native_replay_results.csv")
    assert len(rows) == 6
    assert all(row["native_matches_historical_on"] == "True" for row in rows)
    assert all(row["base_matches_historical_off"] == "True" for row in rows)


def test_06_sham_intervention_equivalence():
    for device in DEVICES:
        with np.load(R1A / "arrays" / f"{device}_E1_luma.npz") as saved:
            assert np.array_equal(saved["sham_luma"], saved["native_luma"])


def test_07_base_picture_invariance():
    rows = _csv(RESULTS / "intervention_invariance_results.csv")
    assert all(row["base_stable_after_intervention"] == "True" for row in rows)
    assert all(row["fresh_session_matches"] == "True" for row in rows)


def test_08_nonseed_parameter_invariance():
    with GrainSession(ensure_ivf("D06", "E1")) as session:
        _, info = session.base(3)
        _, direct = session.synthesize(3, DIRECT, 0, 0)
        _, sham = session.synthesize(3, PRIVATE, 0, 0)
        alt_seed = 2 if int(info.seed) == 1 else 1
        _, alternative = session.synthesize(3, PRIVATE, 1, alt_seed)
    serialized = canonical_nonseed(info)
    assert canonical_nonseed(direct) == canonical_nonseed(sham) == canonical_nonseed(alternative)
    assert '"seed"' not in serialized


def test_09_alternative_seed_validity():
    rows = _csv(MANIFESTS / "registered_alternative_seeds.csv")
    originals = {}
    for row in _presentation():
        if row["condition"] == "E1":
            originals.setdefault(row["source_id"], {})[row["presentation_index"]] = row["effective_seed"]
    partners = {"D01": "D02", "D02": "D01", "D04": "D06", "D06": "D04", "D07": "D08", "D08": "D07"}
    for row in rows:
        seed = int(row["accepted_seed"])
        device = row["device"]
        index = int(row["presentation_index"])
        assert seed != 0
        assert seed != originals[device][index]
        assert seed != originals[partners[device]][index]
        assert seed >= 1
        assert seed <= 65535


def test_10_deterministic_seed_registration():
    originals = {device: [None] * 16 for device in DEVICES}
    for row in _presentation():
        if row["condition"] == "E1":
            originals[row["source_id"]][row["presentation_index"]] = int(row["effective_seed"])
    expected = register_seeds(originals)
    saved = _csv(MANIFESTS / "registered_alternative_seeds.csv")
    assert len(saved) == len(expected) == 6 * 16 * 4
    for left, right in zip(saved, expected):
        assert int(left["accepted_seed"]) == right["accepted_seed"]
        assert left["accepted_preimage"] == right["accepted_preimage"]
        value, text = candidate(right["device"], right["presentation_index"], right["replicate_index"], right["accepted_counter"])
        assert value == right["accepted_seed"] and text == right["accepted_preimage"]


def test_11_no_forbidden_seed_collisions():
    rows = _csv(MANIFESTS / "registered_alternative_seeds.csv")
    banks = {}
    for row in rows:
        key = (row["device_a"], row["device_b"], int(row["presentation_index"]))
        banks.setdefault(key, []).append(int(row["accepted_seed"]))
    for values in banks.values():
        assert len(values) == 8
        assert len(set(values)) == 8


def test_12_e0_negative_control():
    rows = _csv(RESULTS / "negative_control_results.csv")
    assert len(rows) == 6
    assert all(row["applied_equals_base"] == "True" for row in rows)
    assert all(int(row["film_grain_present_frames"]) == 0 for row in rows)
    assert all(row["historical_on_equals_off"] == "True" for row in rows)


def test_13_no_double_grain_application():
    rows = _presentation()
    assert rows
    assert all(int(row["apply_grain_setting"]) == 0 for row in rows)
    replay = _csv(RESULTS / "native_replay_results.csv")
    assert all(row["base_matches_historical_off"] == "True" for row in replay)


def test_14_signed_pixel_subtraction():
    base = np.zeros((4, 4), dtype=np.uint8)
    rendered = np.zeros((4, 4), dtype=np.uint8)
    base[0, 0] = 1
    grain = signed_grain(base, rendered)
    assert int(grain[0, 0]) == -1
    assert grain.dtype == np.int16


def test_15_linear_residual_reconstruction():
    with np.load(R1A / "arrays" / "D04_E1_luma.npz") as left, np.load(R1A / "arrays" / "D06_E1_luma.npz") as right:
        quantities = frame_quantities(left["base_luma"][0], left["native_luma"][0], right["base_luma"][0], right["native_luma"][0])
    assert 1e-9 > quantities["residual_identity_error"]


def test_16_four_term_covariance_decomposition():
    rows = _csv(RESULTS / "covariance_decomposition.csv")
    errors = [float(row["covariance_additivity_error"]) for row in rows]
    assert errors
    assert 1e-8 > max(errors)


def test_17_normalized_covariance_identity():
    rows = _csv(RESULTS / "covariance_decomposition.csv")
    errors = [float(row["normalized_sum_error"]) for row in rows if row["normalized_sum_error"] != ""]
    assert errors
    assert 1e-8 > max(errors)


def test_18_undefined_correlation_handling():
    zeros = np.zeros((32, 32), dtype=np.float64)
    ones = np.ones((32, 32), dtype=np.float64)
    assert correlation(zeros, ones) is None
    median, valid, undefined = median_defined([None, 0.2, None])
    assert median == 0.2 and valid == 1 and undefined == 2


def test_19_deterministic_intervention_replay():
    seeds = _csv(MANIFESTS / "registered_alternative_seeds.csv")
    chosen = {}
    for row in seeds:
        if int(row["presentation_index"]) == 0 and int(row["replicate_index"]) == 0:
            chosen[row["device"]] = int(row["accepted_seed"])
    plane = 320 * 240
    for device, seed in chosen.items():
        with GrainSession(ensure_ivf(device, "E1")) as session:
            rendered, info = session.synthesize(0, PRIVATE, 1, seed)
        with np.load(R1A / "arrays" / f"{device}_E1_luma.npz") as saved:
            expected = saved["alt_luma"][0, 0].tobytes()
        assert rendered[:plane] == expected
        assert int(info.seed) == seed


def test_20_device_pair_and_repeated_measure_denominators():
    effects = _csv(RESULTS / "seed_effect_per_frame.csv")
    summary = _csv(RESULTS / "seed_effect_per_pair.csv")
    reverse = _csv(RESULTS / "reverse_direction_control.csv")
    assert len(effects) == 3 * 2 * 16 * 4
    assert len(summary) == 6
    assert len(reverse) == 3
    assert all(int(row["presentation_positions"]) == 16 for row in summary)
    assert all(int(row["alternative_seeds_per_position"]) == 4 for row in summary)
    assert all(int(row["valid_replicate_comparisons"]) == 64 for row in summary)
    assert all(int(row["undefined_replicate_comparisons"]) == 0 for row in summary)
    assert all(row["population_confidence_interval"] == "not_authorized" for row in summary)
    assert all(row["grouping_unit"] == "acquisition_device_pair" for row in summary)


def test_21_freeze_precedes_primary_outcomes():
    log = (R1A / "logs" / "r1a_execution.log").read_text(encoding="utf-8")
    freeze = log.index("FREEZE_WRITTEN")
    started = log.index("PRIMARY_SYNTHESIS_STARTED")
    correlated = log.index("CORRELATIONS_COMPUTED")
    assert started > freeze
    assert correlated > started

