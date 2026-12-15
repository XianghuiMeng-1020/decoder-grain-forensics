"""Observed template-subspace ablation.

The correlation operator and signed PCE are the historical implementations.
This module does not accept base-fingerprint arrays, counterfactual labels, or camera identity.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

_PATHS_READY = False


def workspace() -> Path:
    """Historical data root. A copied replay package sets PRIV12_WORKSPACE."""
    override = os.environ.get("PRIV12_WORKSPACE")
    if override:
        return Path(override)
    return Path(__file__).resolve().parents[4]

CATEGORIES = {
    "T1": "JOINT_TEMPLATE_DEPENDENT_OBSERVED_CROSSING",
    "T2": "NONJOINT_TEMPLATE_SENSITIVE_OBSERVED_CROSSING",
    "T3": "TEMPLATE_ABLATION_PERSISTENT_CROSSING",
    "T4": "NO_REGISTERED_OBSERVED_CROSSING",
    "T5": "TEMPLATE_SUPPORT_NOT_ESTABLISHED",
    "T6": "UNAVAILABLE_OR_UNDEFINED",
}
SURFACE_NAMES = ("KK", "VV", "TV", "VT", "TT", "KV", "VK")
DIAGNOSTIC_SURFACES = ("KK", "VV", "KV", "VK")
THRESHOLDS = (30, 60, 100)
PRIMARY_THRESHOLD = 100


def ensure_historical_paths() -> None:
    global _PATHS_READY
    if _PATHS_READY:
        return
    ordered = (
        "research/R6A2/src",
        "research/R7/src",
        "research/R4A/src",
        "research/R2A/src",
        "research/R1A/src",
    )
    for relative in ordered:
        entry = str(workspace() / relative)
        if entry not in sys.path:
            sys.path.insert(0, entry)
    _PATHS_READY = True


def center(array: np.ndarray) -> np.ndarray:
    values = np.array(array, dtype=np.float64, copy=True)
    values -= values.mean()
    return values


def l2_norm(array: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(array, dtype=np.float64)))


def project(k_centered: np.ndarray, template: np.ndarray):
    """Return t, v, coefficient. v is orthogonal to a centered template up to rounding."""
    if k_centered.shape != template.shape or k_centered.ndim != 2:
        raise ValueError("projection requires equal-sized 2D arrays")
    template_centered = center(template)
    template_norm = l2_norm(template_centered)
    if template_norm == 0.0 or not np.isfinite(template_norm):
        return None
    unit = template_centered / template_norm
    coefficient = float(np.inner(k_centered.ravel(), unit.ravel()))
    if not np.isfinite(coefficient):
        return None
    aligned = coefficient * unit
    residual = k_centered - aligned
    return {
        "template": unit,
        "coefficient": coefficient,
        "aligned": aligned,
        "residual": residual,
        "template_norm": l2_norm(template_centered),
        "aligned_norm": l2_norm(aligned),
        "residual_norm": l2_norm(residual),
        "orthogonality": float(np.inner(residual.ravel(), unit.ravel())),
    }


def _fft(array: np.ndarray) -> np.ndarray:
    return np.fft.fft2(array)


def spectrum(array: np.ndarray) -> np.ndarray:
    """FFT of a mean-centered copy. Matches the historical correlation operator input."""
    return _fft(center(array))


def correlation_from_spectra(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.real(np.fft.ifft2(left * np.conj(right)))


def historical_correlation(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    ensure_historical_paths()
    from r4a.metrics import correlation_from_arrays

    return correlation_from_arrays(left, right)


def historical_discrepancy(candidate: np.ndarray, reference: np.ndarray) -> dict:
    ensure_historical_paths()
    from r4a.metrics import discrepancy

    return discrepancy(candidate, reference)


def historical_pce(surface: np.ndarray, y: int, x: int) -> dict:
    ensure_historical_paths()
    from r4a.metrics import pce_parts

    return pce_parts(surface, int(y), int(x))


def argmax_index(surface: np.ndarray) -> tuple[int, int]:
    index = int(np.argmax(surface))
    y, x = np.unravel_index(index, surface.shape)
    return int(y), int(x)


def component_surfaces(k_r: np.ndarray, k_p: np.ndarray, u_r: np.ndarray, u_p: np.ndarray) -> dict:
    """Observed-space decomposition and the seven correlation surfaces.

    k_r and k_p must already be mean-centered. Templates may be the stored arrays.
    """
    left = project(k_r, u_r)
    right = project(k_p, u_p)
    if left is None or right is None:
        return {"defined": False, "reason": "non-finite projection"}
    if l2_norm(k_r) == 0.0 or l2_norm(k_p) == 0.0:
        return {"defined": False, "reason": "zero-norm fingerprint"}
    spectrum_r = _fft(k_r)
    spectrum_p = _fft(k_p)
    spectrum_tr = left["coefficient"] * _fft(left["template"])
    spectrum_tp = right["coefficient"] * _fft(right["template"])
    spectrum_vr = spectrum_r - spectrum_tr
    spectrum_vp = spectrum_p - spectrum_tp
    surfaces = {
        "KK": correlation_from_spectra(spectrum_r, spectrum_p),
        "VV": correlation_from_spectra(spectrum_vr, spectrum_vp),
        "TV": correlation_from_spectra(spectrum_tr, spectrum_vp),
        "VT": correlation_from_spectra(spectrum_vr, spectrum_tp),
        "TT": correlation_from_spectra(spectrum_tr, spectrum_tp),
        "KV": correlation_from_spectra(spectrum_r, spectrum_vp),
        "VK": correlation_from_spectra(spectrum_vr, spectrum_p),
    }
    identity = historical_discrepancy(surfaces["KK"], surfaces["VV"] + surfaces["TV"] + surfaces["VT"] + surfaces["TT"])
    return {
        "defined": True,
        "left": left,
        "right": right,
        "surfaces": surfaces,
        "identity": identity,
        "norm_r": l2_norm(k_r),
        "norm_p": l2_norm(k_p),
        "norm_vr": left["residual_norm"],
        "norm_vp": right["residual_norm"],
        "norm_tr": left["aligned_norm"],
        "norm_tp": right["aligned_norm"],
    }


def ncc_at(correlation: float, left_norm: float, right_norm: float):
    denominator = left_norm * right_norm
    if denominator == 0.0 or not np.isfinite(denominator) or not np.isfinite(correlation):
        return None
    return float(correlation / denominator)


def signed_ratio(part: float, whole: float):
    if part is None or whole is None or not np.isfinite(part) or not np.isfinite(whole) or whole == 0.0:
        return None
    return float(part / whole)


def absolute_ratio(parts: dict) -> float | None:
    values = [parts[name] for name in ("VV", "TV", "VT", "TT")]
    if any(value is None or not np.isfinite(value) for value in values):
        return None
    denominator = sum(abs(value) for value in values)
    if denominator == 0.0:
        return None
    return float(abs(parts["TT"]) / denominator)


def cancellation(parts: dict) -> bool:
    signs = []
    for name in ("TV", "VT", "TT"):
        value = parts[name]
        if value is None or not np.isfinite(value) or value == 0.0:
            continue
        signs.append(np.sign(value))
    return any(sign > 0 for sign in signs) and any(sign < 0 for sign in signs)


def coordinates_for(surfaces: dict, setting: str) -> dict[str, tuple[int, int]]:
    if setting == "fixed_H0":
        origin = (0, 0)
        return {name: origin for name in SURFACE_NAMES}
    kk_peak = argmax_index(surfaces["KK"])
    if setting == "common_HGG":
        return {name: kk_peak for name in SURFACE_NAMES}
    if setting == "ordinary_peak_search":
        return {name: argmax_index(surfaces[name]) for name in SURFACE_NAMES}
    raise ValueError(setting)


def diagnose(s_kk, s_vv, s_kv, s_vk, bilateral: bool, applicable: bool, tau: float) -> str:
    """Mutually exclusive T1-T6 category code."""
    if not applicable:
        return "T6"
    scores = (s_kk, s_vv, s_kv, s_vk)
    if any(score is None or not np.isfinite(score) for score in scores):
        return "T6"
    if s_kk < tau:
        return "T4"
    if not bilateral:
        return "T5"
    if s_vv < tau and s_kv < tau and s_vk < tau:
        return "T1"
    if s_vv < tau and (s_kv >= tau or s_vk >= tau):
        return "T2"
    if s_vv >= tau:
        return "T3"
    return "T6"


def historical_pair_support(s_kk, bilateral: bool, template_correlation, tau: float, setting: str):
    """Historical R6B2 rule. common_HGG was not a historical pair-support coordinate."""
    if setting == "common_HGG":
        return None, "UNAVAILABLE"
    if s_kk is None or template_correlation is None or not np.isfinite(s_kk) or not np.isfinite(template_correlation):
        return None, "UNDEFINED"
    flag = bool(s_kk >= tau and bilateral and template_correlation > 0.0)
    return flag, "HISTORICAL"


def evaluate_bundle(bundle: dict) -> dict:
    """Scores and same-cell partition at the three registered settings."""
    if not bundle.get("defined"):
        empty = {"defined": False, "reason": bundle.get("reason", "undefined")}
        return {setting: empty for setting in ("fixed_H0", "common_HGG", "ordinary_peak_search")} | {"identity": None, "defined": False}
    surfaces = bundle["surfaces"]
    identity = bundle["identity"]
    out = {"defined": True, "identity": identity, "bundle": bundle}
    for setting in ("fixed_H0", "common_HGG", "ordinary_peak_search"):
        coords = coordinates_for(surfaces, setting)
        partition_y, partition_x = coords["KK"]
        pce = {}
        raw = {}
        ncc = {}
        shifts = {}
        for name in DIAGNOSTIC_SURFACES:
            y, x = coords[name]
            parts = historical_pce(surfaces[name], y, x)
            pce[name] = parts["S"]
            raw[name] = parts["correlation"]
            shifts[name] = {
                "y": parts["y"],
                "x": parts["x"],
                "shift_y": parts["shift_y"],
                "shift_x": parts["shift_x"],
            }
        norms = {
            "KK": (bundle["norm_r"], bundle["norm_p"]),
            "VV": (bundle["norm_vr"], bundle["norm_vp"]),
            "KV": (bundle["norm_r"], bundle["norm_vp"]),
            "VK": (bundle["norm_vr"], bundle["norm_p"]),
        }
        for name in DIAGNOSTIC_SURFACES:
            ncc[name] = ncc_at(raw[name], *norms[name])
        partition = {}
        for name in ("KK", "VV", "TV", "VT", "TT", "KV", "VK"):
            partition[name] = float(surfaces[name][partition_y, partition_x])
        out[setting] = {
            "defined": True,
            "pce": pce,
            "correlation_at_pce": raw,
            "ncc": ncc,
            "shifts": shifts,
            "partition": partition,
            "ratio_tt": signed_ratio(partition["TT"], partition["KK"]),
            "ratio_vv": signed_ratio(partition["VV"], partition["KK"]),
            "ratio_tv": signed_ratio(partition["TV"], partition["KK"]),
            "ratio_vt": signed_ratio(partition["VT"], partition["KK"]),
            "ratio_tt_absolute": absolute_ratio(partition),
            "cancellation": cancellation(partition),
            "same_cell": setting != "ordinary_peak_search",
        }
    return out
