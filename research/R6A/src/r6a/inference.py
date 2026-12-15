"""Observed-fingerprint inference. This module accepts no counterfactual inputs."""

from __future__ import annotations

import numpy as np


def spatial_center(fingerprint: np.ndarray) -> np.ndarray:
    values = np.array(fingerprint, dtype=np.float64, copy=True)
    return values - values.mean()


def centered_norm(fingerprint: np.ndarray) -> float:
    return float(np.linalg.norm(spatial_center(fingerprint)))


def projection_score(fingerprint: np.ndarray, template: np.ndarray):
    """Signed cosine of the mean-centered fingerprint against one unit template."""
    if fingerprint.shape != template.shape:
        raise ValueError(f"fingerprint shape {fingerprint.shape} does not match template {template.shape}")
    centered = spatial_center(fingerprint)
    norm = float(np.linalg.norm(centered))
    if norm == 0.0 or not np.isfinite(norm):
        return None
    template_values = np.asarray(template, dtype=np.float64)
    score = float(np.inner(centered.ravel(), template_values.ravel()) / norm)
    if not np.isfinite(score):
        return None
    return score


def template_projection(fingerprint: np.ndarray, template: np.ndarray) -> np.ndarray:
    centered = spatial_center(fingerprint)
    template_values = np.asarray(template, dtype=np.float64)
    coefficient = float(np.inner(centered.ravel(), template_values.ravel()))
    return coefficient * template_values


def joint_template_evidence(reference: np.ndarray, probe: np.ndarray, template: np.ndarray) -> float:
    projected_reference = template_projection(reference, template)
    projected_probe = template_projection(probe, template)
    return float(np.inner(projected_reference.ravel(), projected_probe.ravel()))


def rank_report(scores: list) -> dict:
    """Rank 1 means no other registered template has a strictly higher score."""
    if any(score is None for score in scores):
        return {
            "status": "UNDEFINED",
            "primary_score": None,
            "rank": None,
            "max_alternative_score": None,
            "margin": None,
            "tie": None,
            "positive_unique_rank_one": False,
        }
    primary = float(scores[0])
    alternatives = [float(score) for score in scores[1:]]
    if not alternatives:
        raise ValueError("rank report requires the registered wrong-schedule scores")
    maximum = max(alternatives)
    tie = any(score == primary for score in alternatives)
    return {
        "status": "DEFINED",
        "primary_score": primary,
        "rank": 1 + sum(score > primary for score in alternatives),
        "max_alternative_score": maximum,
        "margin": primary - maximum,
        "tie": tie,
        "positive_unique_rank_one": primary > 0.0 and all(primary > score for score in alternatives),
    }


def score_fingerprint(fingerprint: np.ndarray, templates: list[np.ndarray]) -> dict:
    if len(templates) != 16:
        raise ValueError(f"expected 16 registered templates, received {len(templates)}")
    scores = [projection_score(fingerprint, template) for template in templates]
    report = rank_report(scores)
    report["scores"] = scores
    return report
