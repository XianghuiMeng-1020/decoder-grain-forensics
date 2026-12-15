"""Synthetic checks for the registered projection. They are not empirical evidence."""

from __future__ import annotations

import numpy as np

from r6b2.gates import gate_b
from r6b2.inference import registered_signature
from r6b2.projection import project_scores
from r6b2.templates import session_seed


def test_projection_matches_orthogonal_ncc():
    generator = np.random.default_rng(11)
    reference = generator.normal(size=(24, 18))
    residual = generator.normal(size=(24, 18))
    template = generator.normal(size=(24, 18))
    scored = project_scores(reference, residual, template)
    assert scored["status"] == "DEFINED"
    assert scored["identity_abs"] < 1e-10
    assert abs(scored["orthogonal_norm_factor"] - np.sqrt(1.0 - scored["template_alignment_a"] ** 2)) < 1e-12


def test_signed_values_are_preserved():
    reference = np.array([[1.0, -2.0], [0.5, 0.25]])
    residual = np.array([[-1.0, 0.2], [0.3, -0.4]])
    template = np.array([[0.2, -0.1], [0.4, 0.3]])
    scored = project_scores(reference, residual, template)
    assert scored["template_numerator"] == scored["template_alignment_a"] * scored["reference_alignment_b"]
    assert scored["projected_minus_observed"] == scored["projected_ncc"] - scored["observed_ncc"]


def test_exact_alignment_is_undefined_without_epsilon():
    template = np.array([[1.0, -1.0], [0.5, -0.5]])
    scored = project_scores(np.array([[1.0, 0.0], [0.0, 1.0]]), template, template)
    assert scored["status"] == "UNDEFINED"
    assert scored["projected_ncc"] is None


def test_zero_residual_is_undefined():
    scored = project_scores(np.ones((4, 4)), np.zeros((4, 4)), np.arange(16, dtype=float).reshape(4, 4))
    assert scored["status"] == "UNDEFINED"
    assert scored["observed_ncc"] is None


def test_seed_convention():
    assert session_seed(0, 0) == 7391
    assert session_seed(1, 0) == (7391 + 3381) % 65536
    assert session_seed(0, 128) != session_seed(0, 0)


def test_inference_signature_excludes_hidden_counterparts():
    assert registered_signature() == ["token", "residual", "reference", "hypothesis", "template", "assumptions"]


def test_gate_b_requires_complete_group_and_ten_percent_reduction():
    sample = [
        {"family": "codec", "external": True, "genuine": True, "quality": "Q18", "status": "DEFINED", "absolute_error": 0.09, "noop_absolute_error": 0.1},
        {"family": "codec", "external": True, "genuine": True, "quality": "Q10", "status": "DEFINED", "absolute_error": 0.09, "noop_absolute_error": 0.1},
    ]
    result = gate_b(sample)
    assert result["median_reduction_at_least_10_percent"] is True
    assert result["state"] == "FAIL"
