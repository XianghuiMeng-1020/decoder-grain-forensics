"""Observed-only inference. Hidden counterparts are not arguments."""

from __future__ import annotations

import inspect

import numpy as np

from .geometry import query_strip, reference_window
from .projection import project_scores


ALLOWED_PARAMETERS = ("token", "residual", "reference", "hypothesis", "template", "assumptions")


def observe(token: str, residual: np.ndarray, reference: np.ndarray, hypothesis: dict, template: np.ndarray, assumptions: dict) -> dict:
    """Score one observed residual at its own hypothesis.

    The corresponding grain-disabled residual, the other hypothesis, labels,
    and target grain metadata are not accepted.
    """
    row = {
        "token": token,
        "status": "HYPOTHESIS_UNAVAILABLE",
        "observed_ncc": None,
        "template_alignment_a": None,
        "reference_alignment_b": None,
        "template_numerator": None,
        "orthogonal_norm_factor": None,
        "projected_ncc": None,
        "projected_minus_observed": None,
        "identity_abs": None,
    }
    if not assumptions.get("geometry_ok") or template is None or residual is None or reference is None:
        return row
    scale = float(hypothesis["scale"])
    block = int(hypothesis["block"])
    y = int(hypothesis["y"])
    x = int(hypothesis["x"])
    query = query_strip(residual, scale, block)
    direction = query_strip(template, scale, block)
    if query is None or direction is None:
        return row
    window = reference_window(reference, query, y, x)
    if window is None or window.shape != query.shape or direction.shape != query.shape:
        return row
    scored = project_scores(window, query, direction)
    scored["token"] = token
    return scored


def observe_prepared(token: str, residual_strip: np.ndarray, reference_window_array: np.ndarray, template_strip: np.ndarray) -> dict:
    """Score strips that already use the registered W2 geometry.

    Phase and empirical directions are built after that transform. This function
    still receives no hidden counterpart, label, or alternate hypothesis.
    """
    if residual_strip is None or reference_window_array is None or template_strip is None:
        return {"token": token, "status": "HYPOTHESIS_UNAVAILABLE"}
    if residual_strip.shape != reference_window_array.shape or residual_strip.shape != template_strip.shape:
        return {"token": token, "status": "HYPOTHESIS_UNAVAILABLE"}
    scored = project_scores(reference_window_array, residual_strip, template_strip)
    scored["token"] = token
    return scored


def registered_signature() -> list[str]:
    return list(inspect.signature(observe).parameters)
