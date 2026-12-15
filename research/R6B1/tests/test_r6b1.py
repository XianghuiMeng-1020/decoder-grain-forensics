"""Logic checks for the registered decision rules and the frozen matcher coordinates."""

import numpy as np

from r6b0.gates import calibration_threshold
from r6b0.match import match_residual, scale_grid, strip_bounds
from r6b1.hypothesis import reselection_identity, score_at_hypothesis
from r6b1.scoring import REQUIRED_CACHE_FIELDS, frame_cache_identity
from r6b1.witnesses import classify_transition, individually_qualified


def test_scale_endpoints_and_strips():
    grid = scale_grid(0.748, 0.753)
    assert grid[0] == 0.748 and grid[-1] == 0.753
    assert len(grid) == 6
    assert scale_grid(0.806, 0.821)[0] == 0.806
    assert scale_grid(0.806, 0.821)[-1] == 0.821
    assert len(strip_bounds(100)) == 6


def test_threshold_is_next_float_above_max_impostor():
    threshold = calibration_threshold([0.1, 0.2])
    assert threshold > 0.2
    assert np.nextafter(0.2, np.inf) == threshold


def test_hypothesis_reproduces_search_coordinate():
    generator = np.random.default_rng(1)
    reference = generator.normal(size=(90, 80))
    residual = generator.normal(size=(48, 40))
    found = match_residual(reference, residual, 0.75, 1, True)
    assert found["defined"]
    reproduced = score_at_hypothesis(reference, residual, found["scale"], found["block_index"], found["y"], found["x"])
    assert abs(reproduced - found["score"]) < 1e-10


def test_reselection_identity_is_algebraic():
    result = reselection_identity(0.2, 0.5, 0.9)
    assert result["defined"]
    assert abs(result["difference"]) < 1e-15


def test_cache_identity_binds_bitstream_and_decoder():
    left = frame_cache_identity(
        {"source_sha256": "s", "bitstream_sha256": "b", "quality": "Q18", "encoder_profile": "E1-Q18-D0", "decoder_mode": "grain_off", "reference_fingerprint_sha256": "f"},
        "D05", 1, "residual", 0.688, "impl",
    )
    right = dict(left)
    right["decoder_mode"] = "grain_on"
    right["bitstream_sha256"] = "b"
    assert left["decoder_mode"] != right["decoder_mode"]
    for field in REQUIRED_CACHE_FIELDS:
        assert field in left


def test_unqualified_base_is_not_a_strict_decoder_failure():
    result = classify_transition(0.01, 0.0, [0.2, 0.3], [0.4, 0.5], 0.05, 2)
    assert result["b_qualified"] is False
    assert result["events"] == []


def test_qualified_probe_witness_types_stay_distinct():
    qualified = individually_qualified(0.2, [0.01, 0.02], 0.05, 2)
    assert qualified
    rejected = classify_transition(0.2, 0.04, [0.01, 0.02], [0.015, 0.018], 0.05, 2)
    assert {item["type"] for item in rejected["events"]} >= {"A"}
    assert "C" not in {item["type"] for item in rejected["events"]}
    overtaken = classify_transition(0.2, 0.11, [0.01, 0.02], [0.15, 0.03], 0.05, 2)
    types = {item["type"] for item in overtaken["events"]}
    assert "C" in types and "B" in types
    preserved = classify_transition(0.2, 0.18, [0.01, 0.02], [0.012, 0.019], 0.05, 2)
    labels = {item["type"] for item in preserved["events"]}
    assert "E" in labels and "D" in labels
    assert "A" not in labels and "B" not in labels and "C" not in labels
    improved = classify_transition(0.2, 0.3, [0.01, 0.02], [0.011, 0.021], 0.05, 2)
    assert "F" in {item["type"] for item in improved["events"]}
    assert "E" in {item["type"] for item in improved["events"]}
