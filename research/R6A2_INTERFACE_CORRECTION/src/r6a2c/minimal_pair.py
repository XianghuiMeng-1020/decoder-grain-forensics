"""Minimal observed-pair projection.

The function accepts observed arrays, registered primary templates, frozen support
states, and geometry assumptions. It does not accept counterpart arrays, labels,
or filesystem paths. Information separation here is an interface contract, not an
operating-system sandbox.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np

ALLOWED_PARAMETERS = (
    "reference_token",
    "probe_token",
    "reference_fingerprint",
    "probe_fingerprint",
    "reference_template_bundle",
    "probe_template_bundle",
    "support_reference",
    "support_probe",
    "geometry_assumptions",
)
FORBIDDEN_BUNDLE_KEYS = {
    "native",
    "grain_off",
    "grain_off_path",
    "path",
    "genuine",
    "impostor",
    "label",
    "historical_label",
    "B",
    "N",
    "E0",
    "representations",
}


def _cfea():
    root = Path(__file__).resolve().parents[4]
    for entry in (root / "research" / "R4A" / "src", root / "research" / "R2A" / "src", root / "research" / "R4AR" / "src"):
        text = str(entry)
        if text not in sys.path:
            sys.path.insert(0, text)
    from r4a.metrics import argmax_signed, correlation_from_arrays, discrepancy, pce_parts

    return correlation_from_arrays, pce_parts, argmax_signed, discrepancy


def _primary(bundle: dict, name: str) -> np.ndarray:
    if not isinstance(bundle, dict):
        raise TypeError(f"{name} template bundle must be a mapping")
    for key in FORBIDDEN_BUNDLE_KEYS:
        if key in bundle:
            raise ValueError(f"{name} template bundle exposes forbidden key {key}")
    if "primary" not in bundle:
        raise ValueError(f"{name} template bundle has no primary template")
    primary = np.asarray(bundle["primary"], dtype=np.float64)
    if primary.ndim != 2:
        raise ValueError(f"{name} primary template is not two-dimensional")
    return primary


def _assumption_shape(assumptions: dict, key: str) -> tuple[int, int]:
    value = assumptions[key]
    if len(value) != 2:
        raise ValueError(f"{key} is not a shape")
    return int(value[0]), int(value[1])


def paired_observed_projection(
    reference_token: str,
    probe_token: str,
    reference_fingerprint: np.ndarray,
    probe_fingerprint: np.ndarray,
    reference_template_bundle: dict,
    probe_template_bundle: dict,
    support_reference: str,
    support_probe: str,
    geometry_assumptions: dict,
) -> dict:
    """Reproduce one observed-pair projection from the minimal interface."""
    required = {
        "reference_session",
        "probe_session",
        "reference_geometry",
        "probe_geometry",
        "reference_shape",
        "probe_shape",
    }
    missing = sorted(required.difference(geometry_assumptions))
    if missing:
        raise ValueError(f"geometry assumptions are missing {missing}")
    left = np.asarray(reference_fingerprint, dtype=np.float64)
    right = np.asarray(probe_fingerprint, dtype=np.float64)
    if left.shape != _assumption_shape(geometry_assumptions, "reference_shape"):
        raise ValueError("reference fingerprint does not match the registered geometry assumption")
    if right.shape != _assumption_shape(geometry_assumptions, "probe_shape"):
        raise ValueError("probe fingerprint does not match the registered geometry assumption")
    left_template = _primary(reference_template_bundle, "reference")
    right_template = _primary(probe_template_bundle, "probe")
    if left.shape != left_template.shape or right.shape != right_template.shape:
        raise ValueError("observed fingerprint and registered template geometry differ")
    from r6a2.inference import projection_coefficient

    correlation, pce_parts, argmax_signed, discrepancy = _cfea()
    left_coefficient, left_norm, _left_centered = projection_coefficient(left, left_template)
    right_coefficient, right_norm, _right_centered = projection_coefficient(right, right_template)
    if left_coefficient is None or right_coefficient is None:
        return {
            "reference_token": reference_token,
            "probe_token": probe_token,
            "reference_session": geometry_assumptions["reference_session"],
            "probe_session": geometry_assumptions["probe_session"],
            "reference_geometry": geometry_assumptions["reference_geometry"],
            "probe_geometry": geometry_assumptions["probe_geometry"],
            "status": "UNAVAILABLE",
            "reason": "centered norm is zero",
            "support_reference": support_reference,
            "support_probe": support_probe,
            "high_score_codec_template_support": False,
        }
    left_projected = left_coefficient * left_template
    right_projected = right_coefficient * right_template
    left_remainder = (left - left.mean()) - left_projected
    right_remainder = (right - right.mean()) - right_projected
    observed = correlation(left, right)
    component_pp = correlation(left_projected, right_projected)
    component_pr = correlation(left_projected, right_remainder)
    component_rp = correlation(left_remainder, right_projected)
    component_rr = correlation(left_remainder, right_remainder)
    identity = discrepancy(observed, component_pp + component_pr + component_rp + component_rr)
    template_surface = correlation(left_template, right_template)
    scaled = left_coefficient * right_coefficient * template_surface
    template_identity = discrepancy(component_pp, scaled)
    peak_y, peak_x = argmax_signed(observed)
    pce_fixed = pce_parts(observed, 0, 0)
    pce_peak = pce_parts(observed, peak_y, peak_x)
    joint = float(component_pp[0, 0])
    supported = support_reference == "CODEC_TEMPLATE_SUPPORTED" and support_probe == "CODEC_TEMPLATE_SUPPORTED"
    flag = bool(
        pce_fixed["defined"]
        and pce_fixed["S"] is not None
        and pce_fixed["S"] >= 100
        and supported
        and joint > 0.0
    )
    return {
        "reference_token": reference_token,
        "probe_token": probe_token,
        "reference_session": int(geometry_assumptions["reference_session"]),
        "probe_session": int(geometry_assumptions["probe_session"]),
        "reference_geometry": geometry_assumptions["reference_geometry"],
        "probe_geometry": geometry_assumptions["probe_geometry"],
        "status": "DEFINED",
        "j_template_h0": joint,
        "j_template_hgg": float(component_pp[peak_y, peak_x]),
        "c_observed_h0": float(observed[0, 0]),
        "c_observed_hgg": float(observed[peak_y, peak_x]),
        "pce_h0": pce_fixed["S"],
        "pce_peak": pce_peak["S"],
        "peak_y": peak_y,
        "peak_x": peak_x,
        "peak_shift_y": pce_peak["shift_y"],
        "peak_shift_x": pce_peak["shift_x"],
        "coefficient_reference": left_coefficient,
        "coefficient_probe": right_coefficient,
        "norm_reference": left_norm,
        "norm_probe": right_norm,
        "inner_templates_h0": float(template_surface[0, 0]),
        "template_identity_max_abs": template_identity["max_abs"],
        "template_identity_passed": template_identity["passed"],
        "decomposition_max_abs": identity["max_abs"],
        "decomposition_passed": identity["passed"],
        "support_reference": support_reference,
        "support_probe": support_probe,
        "high_score_codec_template_support": flag,
    }


def registered_signature() -> list[str]:
    return list(inspect.signature(paired_observed_projection).parameters)
