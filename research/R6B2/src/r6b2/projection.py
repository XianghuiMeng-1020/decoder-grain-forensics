"""Observed-only fixed-hypothesis NCC projection. No decision rule is applied."""

from __future__ import annotations

import numpy as np

from r6b0.match import direct_ncc


def _center(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    return array - array.mean()


def project_scores(reference_window: np.ndarray, residual_strip: np.ndarray, template_strip: np.ndarray) -> dict:
    """Project one observed strip. Undefined denominators stay undefined."""
    reference = _center(reference_window)
    residual = _center(residual_strip)
    template = _center(template_strip)
    reference_norm = float(np.linalg.norm(reference))
    residual_norm = float(np.linalg.norm(residual))
    template_norm = float(np.linalg.norm(template))
    base = {
        "status": "UNDEFINED",
        "observed_ncc": None,
        "template_alignment_a": None,
        "reference_alignment_b": None,
        "template_numerator": None,
        "orthogonal_norm_factor": None,
        "projected_ncc": None,
        "projected_minus_observed": None,
        "identity_abs": None,
        "reference_norm": reference_norm,
        "residual_norm": residual_norm,
        "template_norm_before_unit": template_norm,
    }
    if min(reference_norm, residual_norm, template_norm) == 0.0 or not all(np.isfinite(value) for value in (reference_norm, residual_norm, template_norm)):
        return base
    unit = template / template_norm
    reference_hat = reference / reference_norm
    residual_hat = residual / residual_norm
    observed = float(np.sum(reference_hat * residual_hat))
    alignment = float(np.sum(residual_hat * unit))
    reference_alignment = float(np.sum(reference_hat * unit))
    numerator = alignment * reference_alignment
    factor_square = 1.0 - alignment * alignment
    base.update(
        {
            "observed_ncc": observed,
            "template_alignment_a": alignment,
            "reference_alignment_b": reference_alignment,
            "template_numerator": numerator,
        }
    )
    if factor_square <= 0.0 or not np.isfinite(factor_square):
        return base
    factor = float(np.sqrt(factor_square))
    projected = (observed - numerator) / factor
    residual_perp = residual - float(np.sum(residual * unit)) * unit
    reproduced = direct_ncc(reference_window, residual_perp, 0, 0)
    identity = None if reproduced is None else abs(projected - float(reproduced))
    base.update(
        {
            "status": "DEFINED",
            "orthogonal_norm_factor": factor,
            "projected_ncc": float(projected),
            "projected_minus_observed": float(projected - observed),
            "identity_abs": identity,
            "identity_ncc": None if reproduced is None else float(reproduced),
        }
    )
    return base
