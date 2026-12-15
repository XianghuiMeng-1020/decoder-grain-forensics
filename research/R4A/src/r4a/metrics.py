"""Exact CFEA identities.

Correlation and signed PCE use the historical pce_scores definitions.
Differencing is performed on stored fingerprint arrays in float64.
D is not assumed to equal F(Y - B).
"""

from __future__ import annotations

import numpy as np

from r4a.protocol import ATOL, RTOL, THRESHOLDS


def difference(grain: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Float64 fingerprint difference. Inputs are copied and are not mutated."""
    left = np.array(grain, dtype=np.float64, copy=True)
    right = np.array(base, dtype=np.float64, copy=True)
    if left.shape != right.shape or left.ndim != 2:
        raise ValueError("fingerprint difference requires equal-sized 2D arrays")
    return left - right


def _center(array: np.ndarray) -> np.ndarray:
    out = np.array(array, dtype=np.float64, copy=True)
    out -= out.mean()
    return out


def correlation_from_arrays(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Same definition as pce_scores.correlation_surface, kept local for the identity tests."""
    if left.shape != right.shape or left.ndim != 2:
        raise ValueError("correlation requires equal-sized 2D arrays")
    left_c = _center(left)
    right_c = _center(right)
    return np.real(np.fft.ifft2(np.fft.fft2(left_c) * np.conj(np.fft.fft2(right_c))))


def discrepancy(candidate: np.ndarray, reference: np.ndarray) -> dict:
    """Scale-aware identity check. The tolerance is the registered pair and is not adaptive."""
    err = np.abs(np.asarray(candidate, dtype=np.float64) - np.asarray(reference, dtype=np.float64))
    ref = np.abs(np.asarray(reference, dtype=np.float64))
    scale = float(np.max(ref)) if ref.size else 0.0
    if scale == 0.0:
        scale = 1.0
    limit = ATOL + RTOL * ref
    failing = int(np.count_nonzero(err > limit)) if err.size else 0
    max_abs = float(np.max(err)) if err.size else 0.0
    return {
        "max_abs": max_abs,
        "scale": scale,
        "max_rel_to_scale": max_abs / scale,
        "failing_cells": failing,
        "cell_count": int(err.size),
        "atol": ATOL,
        "rtol": RTOL,
        "passed": failing == 0,
    }


def scalar_discrepancy(candidate: float, reference: float) -> dict:
    return discrepancy(np.asarray([candidate], dtype=np.float64), np.asarray([reference], dtype=np.float64))


def pce_parts(surface: np.ndarray, y: int, x: int) -> dict:
    """Signed PCE at one displacement. Zero background energy stays undefined."""
    from pce_scores import circular_exclusion, signed_shift

    peak = float(surface[int(y), int(x)])
    mask = circular_exclusion(surface.shape, int(y), int(x))
    background = surface[~mask]
    excluded = int(mask.sum())
    height, width = surface.shape
    result = {
        "correlation": peak,
        "y": int(y),
        "x": int(x),
        "shift_y": int(-signed_shift(int(y), height)),
        "shift_x": int(-signed_shift(int(x), width)),
        "excluded": excluded,
        "p": None,
        "Q": None,
        "S": None,
        "defined": False,
    }
    if background.size == 0 or not np.isfinite(peak):
        return result
    energy = float(np.mean(np.square(background)))
    numerator = float(peak * abs(peak))
    result["p"] = numerator
    result["Q"] = energy
    if energy == 0.0 or not np.isfinite(energy):
        return result
    result["S"] = numerator / energy
    result["defined"] = True
    return result


def argmax_signed(surface: np.ndarray) -> tuple[int, int]:
    index = int(np.argmax(surface))
    y, x = np.unravel_index(index, surface.shape)
    return int(y), int(x)


def attribute_pce(p0, q0, p1, q1) -> dict:
    """Symmetric two-factor accounting. Undefined when a background energy is zero."""
    values = (p0, q0, p1, q1)
    if any(value is None or not np.isfinite(value) for value in values) or q0 == 0.0 or q1 == 0.0:
        return {
            "S0": None,
            "S1": None,
            "delta_S": None,
            "A_peak": None,
            "A_background": None,
            "defined": False,
            "identity": None,
        }
    s0 = p0 / q0
    s1 = p1 / q1
    delta = s1 - s0
    a_peak = 0.5 * (p1 - p0) * (1.0 / q0 + 1.0 / q1)
    a_background = 0.5 * (p1 + p0) * (1.0 / q1 - 1.0 / q0)
    identity = scalar_discrepancy(a_peak + a_background, delta)
    return {
        "S0": float(s0),
        "S1": float(s1),
        "delta_S": float(delta),
        "A_peak": float(a_peak),
        "A_background": float(a_background),
        "defined": True,
        "identity": identity,
    }


def peak_reselection(s_gg_hgg, s_bb_hgg, s_bb_hbb) -> dict:
    values = (s_gg_hgg, s_bb_hgg, s_bb_hbb)
    if any(value is None or not np.isfinite(value) for value in values):
        return {
            "delta_peak_search": None,
            "fixed_observed_location_change": None,
            "base_peak_reselection_term": None,
            "defined": False,
            "identity": None,
        }
    delta = s_gg_hgg - s_bb_hbb
    fixed = s_gg_hgg - s_bb_hgg
    base = s_bb_hgg - s_bb_hbb
    identity = scalar_discrepancy(fixed + base, delta)
    return {
        "delta_peak_search": float(delta),
        "fixed_observed_location_change": float(fixed),
        "base_peak_reselection_term": float(base),
        "defined": True,
        "identity": identity,
    }


def joint_ratio(joint: float, observed: float):
    if joint is None or observed is None or not np.isfinite(joint) or not np.isfinite(observed) or observed == 0.0:
        return None
    return float(joint / observed)


def joint_magnitude_ratio(base: float, reference_side: float, probe_side: float, joint: float):
    values = (base, reference_side, probe_side, joint)
    if any(value is None or not np.isfinite(value) for value in values):
        return None
    denominator = abs(base) + abs(reference_side) + abs(probe_side) + abs(joint)
    if denominator == 0.0:
        return None
    return float(abs(joint) / denominator)


def cancellation(reference_side: float, probe_side: float, joint: float) -> bool:
    signs = []
    for value in (reference_side, probe_side, joint):
        if value is None or not np.isfinite(value) or value == 0.0:
            continue
        signs.append(np.sign(value))
    return any(sign > 0 for sign in signs) and any(sign < 0 for sign in signs)


def relation_fields(reference_device: str, probe_device: str, reference_model: str, probe_model: str) -> dict:
    genuine = reference_device == probe_device
    same_model = reference_model == probe_model
    same_model_impostor = same_model and not genuine
    if genuine:
        relation = "genuine"
    elif same_model_impostor:
        relation = "same_model_impostor"
    else:
        relation = "different_model_impostor"
    return {
        "genuine": genuine,
        "same_model": same_model,
        "different_model": not same_model,
        "same_model_impostor": same_model_impostor,
        "relation": relation,
    }


def assessment_label(bb, gg, gb, bg, threshold: float, availability: str) -> dict:
    """Most specific label. Joint is a subclass of decoder-dependent and is stored separately too."""
    if availability == "D":
        label = "INSUFFICIENT_COUNTERFACTUAL_EVIDENCE"
    elif availability in ("B", "C"):
        label = "PARTIAL_COUNTERFACTUAL_EVIDENCE"
    elif availability != "A":
        label = "INSUFFICIENT_COUNTERFACTUAL_EVIDENCE"
    elif bb is None or gg is None:
        label = "UNDEFINED_SCORE"
    else:
        gg_hit = gg >= threshold
        bb_hit = bb >= threshold
        sides_known = gb is not None and bg is not None
        sides_below = sides_known and gb < threshold and bg < threshold
        if gg_hit and bb_hit:
            label = "BASE_PERSISTENT_CROSSING"
        elif gg_hit and not bb_hit and sides_below:
            label = "JOINT_DECODER_DEPENDENT_CROSSING"
        elif gg_hit and not bb_hit:
            label = "DECODER_DEPENDENT_CROSSING"
        elif bb_hit and not gg_hit:
            label = "DECODER_ASSOCIATED_SUPPRESSION"
        else:
            label = "NO_REGISTERED_CROSSING"
    parent = label in ("DECODER_DEPENDENT_CROSSING", "JOINT_DECODER_DEPENDENT_CROSSING")
    return {
        "label": label,
        "decoder_dependent_crossing": parent,
        "joint_decoder_dependent_crossing": label == "JOINT_DECODER_DEPENDENT_CROSSING",
        "base_persistent_crossing": label == "BASE_PERSISTENT_CROSSING",
        "decoder_associated_suppression": label == "DECODER_ASSOCIATED_SUPPRESSION",
        "no_registered_crossing": label == "NO_REGISTERED_CROSSING",
        "partial_counterfactual_evidence": label == "PARTIAL_COUNTERFACTUAL_EVIDENCE",
        "insufficient_counterfactual_evidence": label == "INSUFFICIENT_COUNTERFACTUAL_EVIDENCE",
        "undefined_score": label == "UNDEFINED_SCORE",
        "threshold": threshold,
    }


def pooled_frame_energy(frames: np.ndarray) -> float:
    """mean_t(mean_xy(G_t^2)). frames has shape (n, pixels)."""
    per_frame = np.mean(np.square(frames), axis=1)
    return float(np.mean(per_frame))


def mean_pattern_energy(frames: np.ndarray) -> float:
    """mean_xy((mean_t(G_t))^2)."""
    pattern = np.mean(frames, axis=0)
    return float(np.mean(np.square(pattern)))


def decompose_arrays(reference_base, reference_grain, probe_base, probe_grain) -> dict:
    """Four-component surface decomposition. Surfaces are returned for the caller to discard."""
    reference_delta = difference(reference_grain, reference_base)
    probe_delta = difference(probe_grain, probe_base)
    surfaces = {
        "C_BB": correlation_from_arrays(reference_base, probe_base),
        "C_DB": correlation_from_arrays(reference_delta, probe_base),
        "C_BD": correlation_from_arrays(reference_base, probe_delta),
        "C_DD": correlation_from_arrays(reference_delta, probe_delta),
        "C_GG": correlation_from_arrays(reference_grain, probe_grain),
        "C_GB": correlation_from_arrays(reference_grain, probe_base),
        "C_BG": correlation_from_arrays(reference_base, probe_grain),
    }
    predicted = surfaces["C_BB"] + surfaces["C_DB"] + surfaces["C_BD"] + surfaces["C_DD"]
    identities = {
        "gg_pred_vs_direct": discrepancy(predicted, surfaces["C_GG"]),
        "gb_single_sided": discrepancy(surfaces["C_BB"] + surfaces["C_DB"], surfaces["C_GB"]),
        "bg_single_sided": discrepancy(surfaces["C_BB"] + surfaces["C_BD"], surfaces["C_BG"]),
        "factorial_interaction": discrepancy(
            surfaces["C_GG"] - surfaces["C_GB"] - surfaces["C_BG"] + surfaces["C_BB"],
            surfaces["C_DD"],
        ),
    }
    return {
        "D_r": reference_delta,
        "D_p": probe_delta,
        "surfaces": surfaces,
        "identities": identities,
    }


__all__ = ["THRESHOLDS"]
