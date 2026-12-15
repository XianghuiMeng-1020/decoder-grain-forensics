"""Mathematical fixtures for the R8A diagnostic. These are not scientific samples."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(WORKSPACE / "research" / "R8A" / "src"))

from r8a.tsa import (  # noqa: E402
    absolute_ratio,
    center,
    component_surfaces,
    coordinates_for,
    diagnose,
    evaluate_bundle,
    historical_correlation,
    historical_pair_support,
    historical_pce,
    l2_norm,
    project,
    signed_ratio,
)


def test_centering_removes_mean():
    array = np.arange(12, dtype=np.float64).reshape(3, 4) + 7
    centered = center(array)
    assert abs(centered.mean()) < 1e-12
    assert centered.shape == array.shape


def test_unit_template_and_orthogonal_projection():
    rng = np.random.default_rng(8)
    fingerprint = center(rng.normal(size=(16, 18)))
    template = rng.normal(size=(16, 18)) + 3
    projected = project(fingerprint, template)
    assert abs(l2_norm(projected["template"]) - 1.0) < 1e-12
    assert abs(projected["template"].mean()) < 1e-12
    assert abs(projected["orthogonality"]) < 1e-8
    reconstructed = projected["residual"] + projected["aligned"]
    assert np.max(np.abs(reconstructed - fingerprint)) < 1e-10


def test_zero_norm_and_undefined_projection():
    zeros = np.zeros((8, 8))
    template = np.zeros((8, 8))
    assert project(center(np.ones((8, 8))), template) is None
    bundle = component_surfaces(zeros, zeros, np.ones((8, 8)), np.ones((8, 8)))
    assert bundle["defined"] is False
    assert diagnose(None, None, None, None, True, True, 100) == "T6"


def test_correlation_identity_matches_historical_operator():
    rng = np.random.default_rng(12)
    k_r = center(rng.normal(size=(24, 20)))
    k_p = center(rng.normal(size=(24, 20)))
    u_r = rng.normal(size=(24, 20))
    u_p = rng.normal(size=(24, 20))
    bundle = component_surfaces(k_r, k_p, u_r, u_p)
    assert bundle["identity"]["passed"]
    direct = historical_correlation(k_r, k_p)
    assert np.max(np.abs(bundle["surfaces"]["KK"] - direct)) < 1e-8
    left = project(k_r, u_r)
    right = project(k_p, u_p)
    for name, left_array, right_array in (
        ("VV", left["residual"], right["residual"]),
        ("TT", left["aligned"], right["aligned"]),
        ("TV", left["aligned"], right["residual"]),
        ("VT", left["residual"], right["aligned"]),
    ):
        expected = historical_correlation(left_array, right_array)
        assert np.max(np.abs(bundle["surfaces"][name] - expected)) < 1e-8


def test_negative_ratio_is_preserved_and_not_clipped():
    parts = {"VV": -2.0, "TV": 0.5, "VT": -0.25, "TT": -4.0, "KK": 3.0}
    assert signed_ratio(parts["TT"], parts["KK"]) < 0
    assert signed_ratio(1.0, 0.0) is None
    ratio = absolute_ratio(parts)
    assert ratio is not None and 0.0 < ratio < 1.0
    assert signed_ratio(-5.0, 2.0) == -2.5


def test_cancellation_and_component_split():
    from r8a.tsa import cancellation

    assert cancellation({"TV": 1.0, "VT": -1.0, "TT": 0.2})
    assert cancellation({"TV": 1.0, "VT": 1.0, "TT": 1.0}) is False


def test_nonzero_coordinate_wrap_and_peak_convention():
    surface = np.zeros((8, 10))
    surface[0, 0] = 1.0
    surface[1, 2] = 5.0
    surface[7, 9] = 3.0
    y, x = coordinates_for({"KK": surface, "VV": surface, "TV": surface, "VT": surface, "TT": surface, "KV": surface, "VK": surface}, "ordinary_peak_search")["KK"]
    assert (y, x) == (1, 2)
    wrapped = np.zeros((8, 10))
    wrapped[7, 9] = 4.0
    parts = historical_pce(wrapped, 7, 9)
    assert parts["y"] == 7 and parts["x"] == 9
    assert parts["shift_y"] == 1
    assert parts["shift_x"] == 1
    nyquist = historical_pce(np.ones((8, 10)), 4, 5)
    assert nyquist["shift_y"] == -4
    assert nyquist["shift_x"] == -5


def test_background_energy_is_recalculated_per_surface():
    undefined = np.zeros((16, 16))
    undefined[0, 0] = 10.0
    assert historical_pce(undefined, 0, 0)["defined"] is False
    quiet = np.full((16, 16), 0.01)
    busy = np.full((16, 16), 2.0)
    quiet[0, 0] = 10.0
    busy[0, 0] = 10.0
    quiet_score = historical_pce(quiet, 0, 0)["S"]
    busy_score = historical_pce(busy, 0, 0)["S"]
    assert quiet_score > busy_score


def test_categories_are_exclusive_and_missing_template_is_t6():
    assert diagnose(120, 10, 10, 10, True, True, 100) == "T1"
    assert diagnose(120, 10, 100, 10, True, True, 100) == "T2"
    assert diagnose(120, 130, 10, 10, True, True, 100) == "T3"
    assert diagnose(90, 10, 10, 10, True, True, 100) == "T4"
    assert diagnose(120, 10, 10, 10, False, True, 100) == "T5"
    assert diagnose(120, 10, 10, 10, True, False, 100) == "T6"
    codes = [
        diagnose(120, 10, 10, 10, True, True, 100),
        diagnose(120, 10, 140, 10, True, True, 100),
        diagnose(120, 150, 140, 10, True, True, 100),
        diagnose(20, 150, 140, 10, False, True, 100),
        diagnose(120, 10, 10, 10, False, True, 100),
        diagnose(None, 10, 10, 10, True, True, 100),
    ]
    assert codes == ["T1", "T2", "T3", "T4", "T5", "T6"]
    assert len(set(codes)) == 6


def test_historical_pair_support_rule():
    assert historical_pair_support(120, True, 0.2, 100, "fixed_H0") == (True, "HISTORICAL")
    assert historical_pair_support(120, True, 0.0, 100, "fixed_H0") == (False, "HISTORICAL")
    assert historical_pair_support(120, False, 0.2, 100, "ordinary_peak_search") == (False, "HISTORICAL")
    assert historical_pair_support(80, True, 0.2, 100, "fixed_H0") == (False, "HISTORICAL")
    flag, status = historical_pair_support(120, True, 0.2, 100, "common_HGG")
    assert flag is None and status == "UNAVAILABLE"


def test_primary_and_control_use_the_same_projection():
    rng = np.random.default_rng(3)
    k_r = center(rng.normal(size=(12, 14)))
    k_p = center(rng.normal(size=(12, 14)))
    primary = rng.normal(size=(12, 14))
    control = rng.normal(size=(12, 14))
    first = component_surfaces(k_r, k_p, primary, primary)
    second = component_surfaces(k_r, k_p, primary, primary)
    other = component_surfaces(k_r, k_p, control, control)
    assert np.max(np.abs(first["surfaces"]["TT"] - second["surfaces"]["TT"])) == 0.0
    assert np.max(np.abs(first["surfaces"]["TT"] - other["surfaces"]["TT"])) > 0.0


def test_common_location_is_not_an_independent_peak():
    kk = np.zeros((6, 6))
    vv = np.zeros((6, 6))
    kk[2, 3] = 9.0
    vv[5, 1] = 8.0
    surfaces = {name: kk.copy() for name in ("KK", "TV", "VT", "TT", "KV", "VK")}
    surfaces["VV"] = vv
    common = coordinates_for(surfaces, "common_HGG")
    ordinary = coordinates_for(surfaces, "ordinary_peak_search")
    assert common["VV"] == (2, 3)
    assert ordinary["VV"] == (5, 1)
    assert ordinary["KK"] == (2, 3)


def test_seal_hash_changes_when_payload_changes(tmp_path: Path):
    import hashlib

    payload = {"scores": [1, 2, 3]}
    path = tmp_path / "seal.json"
    path.write_text(json.dumps(payload, sort_keys=True))
    first = hashlib.sha256(path.read_bytes()).hexdigest()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == first
    path.write_text(json.dumps({"scores": [1, 2, 4]}, sort_keys=True))
    assert hashlib.sha256(path.read_bytes()).hexdigest() != first


def test_observed_module_does_not_call_private_labels():
    source = (WORKSPACE / "research" / "R8A" / "src" / "r8a" / "tsa.py").read_text()
    assert "assessment_label" not in source
    assert "base-fingerprint arrays" in source
    assert "__B.npy" not in source


def test_evaluate_reports_partition_and_recomputed_background():
    rng = np.random.default_rng(21)
    k_r = center(rng.normal(size=(18, 16)))
    direction = center(rng.normal(size=(18, 16)))
    direction /= l2_norm(direction)
    k_p = center(0.8 * direction + 0.02 * rng.normal(size=(18, 16)))
    k_r = center(0.8 * direction + 0.02 * rng.normal(size=(18, 16)))
    bundle = component_surfaces(k_r, k_p, direction, direction)
    evaluated = evaluate_bundle(bundle)
    fixed = evaluated["fixed_H0"]
    partition_sum = fixed["partition"]["VV"] + fixed["partition"]["TV"] + fixed["partition"]["VT"] + fixed["partition"]["TT"]
    assert abs(partition_sum - fixed["partition"]["KK"]) < 1e-6
    assert fixed["pce"]["KK"] is not None
