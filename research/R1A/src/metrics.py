"""Frozen P0 residual operator and R1A covariance identities."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

W = 320
H = 240
PLANE = W * H
FRAME_BYTES = PLANE * 3 // 2


def highpass(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image, dtype=np.float64)
    return array - gaussian_filter(array, sigma=1.2, mode="reflect", truncate=4.0)


def support(image: np.ndarray) -> np.ndarray:
    return image[8:-8, 8:-8]


def covariance(left: np.ndarray, right: np.ndarray) -> float:
    xx = np.asarray(left, dtype=np.float64).ravel()
    yy = np.asarray(right, dtype=np.float64).ravel()
    return float(np.mean((xx - xx.mean()) * (yy - yy.mean())))


def correlation(left: np.ndarray, right: np.ndarray) -> float | None:
    xx = np.asarray(left, dtype=np.float64)
    yy = np.asarray(right, dtype=np.float64)
    denominator = float(xx.std() * yy.std())
    if denominator <= 0.0:
        return None
    return covariance(xx, yy) / denominator


def luma_frames(yuv: bytes, count: int = 16) -> np.ndarray:
    if len(yuv) != count * FRAME_BYTES:
        raise ValueError(f"expected {count * FRAME_BYTES} bytes, got {len(yuv)}")
    raw = np.frombuffer(yuv, dtype=np.uint8).reshape(count, FRAME_BYTES)
    return raw[:, :PLANE].reshape(count, H, W).copy()


def signed_grain(base: np.ndarray, rendered: np.ndarray) -> np.ndarray:
    return rendered.astype(np.int16) - base.astype(np.int16)


def frame_quantities(base_a: np.ndarray, rendered_a: np.ndarray,
                     base_b: np.ndarray, rendered_b: np.ndarray) -> dict:
    grain_a = signed_grain(base_a, rendered_a)
    grain_b = signed_grain(base_b, rendered_b)
    off_a = support(highpass(base_a))
    off_b = support(highpass(base_b))
    on_a = support(highpass(rendered_a))
    on_b = support(highpass(rendered_b))
    hp_grain_a = support(highpass(grain_a))
    hp_grain_b = support(highpass(grain_b))
    identity_a = float(np.max(np.abs(on_a - off_a - hp_grain_a)))
    identity_b = float(np.max(np.abs(on_b - off_b - hp_grain_b)))
    terms = {
        "off_off": covariance(off_a, off_b),
        "off_grain": covariance(off_a, hp_grain_b),
        "grain_off": covariance(hp_grain_a, off_b),
        "grain_grain": covariance(hp_grain_a, hp_grain_b),
    }
    on_covariance = covariance(on_a, on_b)
    denominator = float(on_a.std() * on_b.std())
    normalized = {
        key: (None if denominator <= 0.0 else value / denominator)
        for key, value in terms.items()
    }
    normalized_values = [value for value in normalized.values() if value is not None]
    normalized_sum = None if denominator <= 0.0 else float(sum(normalized_values))
    on_correlation = correlation(on_a, on_b)
    return {
        "raw_grain_correlation": correlation(support(grain_a), support(grain_b)),
        "highpass_grain_correlation": correlation(hp_grain_a, hp_grain_b),
        "grain_off_residual_correlation": correlation(off_a, off_b),
        "grain_on_residual_correlation": on_correlation,
        "raw_grain_covariance": covariance(support(grain_a), support(grain_b)),
        "direct_grain_covariance": terms["grain_grain"],
        "grain_associated_covariance": terms["off_grain"] + terms["grain_off"] + terms["grain_grain"],
        "on_covariance": on_covariance,
        "covariance_additivity_error": abs(sum(terms.values()) - on_covariance),
        "normalized_sum_error": None if normalized_sum is None or on_correlation is None else abs(normalized_sum - on_correlation),
        "normalization_denominator": denominator,
        "normalized": normalized,
        "terms": terms,
        "residual_identity_error": max(identity_a, identity_b),
        "grain_a_std": float(support(grain_a).std()),
        "grain_b_std": float(support(grain_b).std()),
        "grain_a_energy": float(np.mean(support(grain_a).astype(np.float64) ** 2)),
        "grain_b_energy": float(np.mean(support(grain_b).astype(np.float64) ** 2)),
        "highpass_grain_a_energy": float(np.mean(hp_grain_a ** 2)),
        "highpass_grain_b_energy": float(np.mean(hp_grain_b ** 2)),
        "clipping_status": "unavailable",
    }


def median_defined(values: list[float | None]) -> tuple[float | None, int, int]:
    usable = [value for value in values if value is not None and np.isfinite(value)]
    undefined = len(values) - len(usable)
    if not usable:
        return None, 0, undefined
    return float(np.median(np.asarray(usable, dtype=np.float64))), len(usable), undefined
