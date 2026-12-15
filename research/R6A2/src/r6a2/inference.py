"""Observed-only scores. This module accepts arrays and templates, not labels or counterfactuals."""

from __future__ import annotations

import inspect

import numpy as np

from .protocol import SUPPORT_THRESHOLD


def spatial_center(fingerprint: np.ndarray) -> np.ndarray:
    values = np.array(fingerprint, dtype=np.float64, copy=True)
    return values - values.mean()


def projection_score(fingerprint: np.ndarray, template: np.ndarray):
    if fingerprint.shape != template.shape or fingerprint.ndim != 2:
        raise ValueError(f"fingerprint shape {fingerprint.shape} does not match template {template.shape}")
    centered = spatial_center(fingerprint)
    norm = float(np.linalg.norm(centered))
    if norm == 0.0 or not np.isfinite(norm):
        return None
    score = float(np.inner(centered.ravel(), np.asarray(template, dtype=np.float64).ravel()) / norm)
    if not np.isfinite(score):
        return None
    return score


def projection_coefficient(fingerprint: np.ndarray, template: np.ndarray):
    centered = spatial_center(fingerprint)
    norm = float(np.linalg.norm(centered))
    if norm == 0.0 or not np.isfinite(norm):
        return None, norm, centered
    coefficient = float(np.inner(centered.ravel(), np.asarray(template, dtype=np.float64).ravel()))
    if not np.isfinite(coefficient):
        return None, norm, centered
    return coefficient, norm, centered


def score_fingerprint(fingerprint: np.ndarray, templates: dict) -> dict:
    """Score one observed array against one registered template bundle.

    templates keys: primary, wrong, phase, empirical.
    empirical may be None. No counterfactual argument is accepted.
    """
    if not isinstance(templates, dict) or "primary" not in templates or "wrong" not in templates or "phase" not in templates:
        raise ValueError("template bundle is missing the registered primary, wrong-schedule, or phase controls")
    wrong = list(templates["wrong"])
    phase = list(templates["phase"])
    if len(wrong) != 15 or len(phase) != 15:
        raise ValueError(f"expected 15 wrong-schedule and 15 phase controls, received {len(wrong)} and {len(phase)}")
    primary = projection_score(fingerprint, templates["primary"])
    coefficient, norm, _centered = projection_coefficient(fingerprint, templates["primary"])
    wrong_scores = [projection_score(fingerprint, template) for template in wrong]
    phase_scores = [projection_score(fingerprint, template) for template in phase]
    empirical = templates.get("empirical")
    empirical_score = None if empirical is None else projection_score(fingerprint, empirical)
    controls = wrong_scores + phase_scores
    if primary is None or any(score is None for score in controls):
        status = "UNDEFINED_SCORE"
        rank = None
        margin = None
        tie = None
        maximum = None
        rank_only = False
    else:
        maximum = max(controls)
        tie = any(score == primary for score in controls)
        rank = 1 + sum(score > primary for score in controls)
        margin = primary - maximum
        rank_only = primary > 0.0 and all(primary > score for score in wrong_scores)
        if primary >= SUPPORT_THRESHOLD and all(primary > score for score in controls):
            status = "CODEC_TEMPLATE_SUPPORTED"
        else:
            status = "TEMPLATE_SUPPORT_NOT_ESTABLISHED"
    return {
        "status": status,
        "primary_score": primary,
        "coefficient": coefficient,
        "centered_norm": norm,
        "wrong_scores": wrong_scores,
        "phase_scores": phase_scores,
        "empirical_score": empirical_score,
        "max_wrong_score": None if any(score is None for score in wrong_scores) else max(wrong_scores),
        "max_phase_score": None if any(score is None for score in phase_scores) else max(phase_scores),
        "max_control_score": maximum,
        "margin": margin,
        "rank": rank,
        "tie": tie,
        "rank_only_positive_unique": rank_only,
    }


def apply_hypothesis(score: dict, hypothesis_complete: bool) -> dict:
    if not hypothesis_complete:
        score = dict(score)
        score["status"] = "HYPOTHESIS_UNAVAILABLE"
    return score


def registered_signature() -> list[str]:
    return list(inspect.signature(score_fingerprint).parameters)
