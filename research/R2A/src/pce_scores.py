"""Signed PCE and the unchanged upstream PCE baseline.

The two scores are separate registered variants. Upstream crosscorr_2d mean-centers
its inputs in place, so every upstream call receives copies.
"""

from __future__ import annotations

import numpy as np

from common import EXCLUSION_RADIUS

_PRNU = None


def prnu():
    global _PRNU
    if _PRNU is None:
        import prnu_adapter

        _PRNU = prnu_adapter.load_prnu()
    return _PRNU


def circular_exclusion(shape: tuple[int, int], center_y: int, center_x: int, radius: int = EXCLUSION_RADIUS) -> np.ndarray:
    """Boolean mask, True where the cell belongs to the wrapped square neighborhood."""
    height, width = shape
    mask = np.zeros(shape, dtype=bool)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            mask[(center_y + dy) % height, (center_x + dx) % width] = True
    return mask


def exclusion_cardinality(shape: tuple[int, int], center_y: int, center_x: int, radius: int = EXCLUSION_RADIUS) -> int:
    return int(circular_exclusion(shape, center_y, center_x, radius).sum())


def signed_shift(index: int, length: int) -> int:
    if index <= length // 2:
        return int(index)
    return int(index - length)


def _center(array: np.ndarray) -> np.ndarray:
    out = np.array(array, dtype=np.float64, copy=True)
    out -= out.mean()
    return out


def correlation_surface(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """C = real(ifft2(fft2(A) * conj(fft2(B)))) after mean-centering copies."""
    if left.shape != right.shape or left.ndim != 2:
        raise ValueError("signed PCE requires equal-sized 2D arrays")
    left_c = _center(left)
    right_c = _center(right)
    surface = np.fft.ifft2(np.fft.fft2(left_c) * np.conj(np.fft.fft2(right_c)))
    return np.real(surface)


def _ratio(peak: float, background: np.ndarray):
    if background.size == 0:
        return None
    energy = float(np.mean(np.square(background)))
    if energy == 0.0 or not np.isfinite(energy) or not np.isfinite(peak):
        return None
    return float(np.sign(peak) * (peak * peak) / energy)


def signed_pce_from_surface(surface: np.ndarray, y: int, x: int) -> dict:
    peak = float(surface[y, x])
    mask = circular_exclusion(surface.shape, y, x)
    score = _ratio(peak, surface[~mask])
    return {
        "pce": score,
        "correlation": peak,
        "y": int(y),
        "x": int(x),
        # Displacement is the circular roll of the second array relative to the first.
        # The FFT lag at which the peak occurs is the negative of that roll.
        "shift_y": int(-signed_shift(y, surface.shape[0])),
        "shift_x": int(-signed_shift(x, surface.shape[1])),
        "excluded": int(mask.sum()),
        "defined": score is not None,
    }


def fixed_coordinate_pce(left: np.ndarray, right: np.ndarray) -> dict:
    surface = correlation_surface(left, right)
    result = signed_pce_from_surface(surface, 0, 0)
    result["surface"] = surface
    return result


def peak_search_pce(left: np.ndarray, right: np.ndarray) -> dict:
    surface = correlation_surface(left, right)
    index = int(np.argmax(surface))
    y, x = np.unravel_index(index, surface.shape)
    result = signed_pce_from_surface(surface, int(y), int(x))
    result["surface"] = surface
    return result


def zero_lag_ncc(left: np.ndarray, right: np.ndarray):
    a = _center(np.asarray(left)).ravel()
    b = _center(np.asarray(right)).ravel()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0 or not np.isfinite(denom):
        return None
    return float(np.dot(a, b) / denom)


def residual_energy(array: np.ndarray) -> float:
    return float(np.sum(np.square(np.asarray(array, dtype=np.float64))))


def upstream_pce(left: np.ndarray, right: np.ndarray) -> dict:
    """Unchanged polimi crosscorr_2d plus pce, default neighborhood, on copies."""
    module = prnu()
    cc = module.crosscorr_2d(np.array(left, copy=True), np.array(right, copy=True))
    out = module.pce(cc)
    energy = out["pce"]
    defined = bool(np.isfinite(energy))
    return {
        "pce": float(energy) if defined else None,
        "peak_y": int(out["peak"][0]),
        "peak_x": int(out["peak"][1]),
        "cc": float(out["cc"]) if np.isfinite(out["cc"]) else None,
        "defined": defined,
        "neigh_radius": 2,
    }


def upstream_ncc(left: np.ndarray, right: np.ndarray):
    """aligned_cc normalized correlation. This function does not mean-center."""
    module = prnu()
    result = module.aligned_cc(np.asarray(left)[None, ...], np.asarray(right)[None, ...])
    value = float(result["ncc"][0, 0])
    if not np.isfinite(value):
        return None
    return value


def score_pair(left: np.ndarray, right: np.ndarray, with_upstream: bool = True) -> dict:
    fixed = fixed_coordinate_pce(left, right)
    surface = fixed.pop("surface")
    index = int(np.argmax(surface))
    y, x = [int(v) for v in np.unravel_index(index, surface.shape)]
    peak = signed_pce_from_surface(surface, y, x)
    row = {
        "ncc": zero_lag_ncc(left, right),
        "pce_fixed": fixed["pce"],
        "pce_peak": peak["pce"],
        "peak_y": peak["y"],
        "peak_x": peak["x"],
        "shift_y": peak["shift_y"],
        "shift_x": peak["shift_x"],
        "fixed_correlation": fixed["correlation"],
        "peak_correlation": peak["correlation"],
        "energy_left": residual_energy(left),
        "energy_right": residual_energy(right),
    }
    if with_upstream:
        up = upstream_pce(left, right)
        row["pce_upstream"] = up["pce"]
        row["upstream_peak_y"] = up["peak_y"]
        row["upstream_peak_x"] = up["peak_x"]
        row["ncc_upstream_aligned"] = upstream_ncc(left, right)
    else:
        row["pce_upstream"] = None
        row["upstream_peak_y"] = None
        row["upstream_peak_x"] = None
        row["ncc_upstream_aligned"] = None
    return row


def multichannel_surface(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Sum per-channel circular correlation surfaces. Shift is spatial, not per channel."""
    if left.shape != right.shape or left.ndim != 3:
        raise ValueError("expected equal RGB residual arrays")
    surface = np.zeros(left.shape[:2], dtype=np.float64)
    for channel in range(left.shape[2]):
        surface += correlation_surface(left[:, :, channel], right[:, :, channel])
    return surface
