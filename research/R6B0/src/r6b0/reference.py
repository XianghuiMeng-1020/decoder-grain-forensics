"""Conventional intensity-weighted PRNU. The upstream estimator is not replaced."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from .common import ROOT
from .protocol import HISTORICAL_PRNU_COMMIT, PRNU_LEVELS, PRNU_SIGMA


def load_prnu():
    prnu_root = ROOT / "research" / "R2A" / "third_party" / "prnu-python"
    r2a = ROOT / "research" / "R2A" / "src"
    for entry in (str(r2a), str(prnu_root)):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    import prnu

    commit = (prnu_root / "COMMIT").read_text(encoding="utf-8").strip()
    if commit != HISTORICAL_PRNU_COMMIT:
        raise RuntimeError(f"PRNU commit {commit} does not match the historical identifier")
    return prnu


def estimate_reference(images) -> np.ndarray:
    """Single-process extract_multiple_aligned formula. Images stay at native geometry."""
    module = load_prnu()
    residual_sum = None
    weight_sum = None
    shape = None
    count = 0
    for image in images:
        if image.dtype != np.uint8 or image.ndim != 3:
            raise ValueError("reference images must be uint8 RGB")
        if shape is None:
            shape = image.shape
            residual_sum = np.zeros(shape, np.float32)
            weight_sum = np.zeros(shape, np.float32)
        elif image.shape != shape:
            raise ValueError("reference images must share one native geometry")
        residual_sum += module.noise_extract_compact((image, PRNU_LEVELS, PRNU_SIGMA))
        weight_sum += (module.inten_scale(image) * module.saturation(image)) ** 2
        count += 1
    if count < 1:
        raise ValueError("reference estimator received no images")
    estimate = residual_sum / (weight_sum + 1)
    estimate = module.rgb2gray(estimate)
    estimate = module.zero_mean_total(estimate)
    return module.wiener_dft(estimate, estimate.std(ddof=1)).astype(np.float32)


def frame_residual(frame: np.ndarray) -> np.ndarray:
    module = load_prnu()
    if frame.dtype != np.uint8 or frame.ndim != 3:
        raise ValueError("frame residual expects uint8 RGB")
    return module.extract_single(frame, PRNU_LEVELS, PRNU_SIGMA, 0).astype(np.float32)


def historical_pce(reference: np.ndarray, probe: np.ndarray) -> dict:
    module = load_prnu()
    left = np.array(reference, dtype=np.float64, copy=True)
    right = np.array(probe, dtype=np.float64, copy=True)
    surface = module.crosscorr_2d(left, right)
    result = module.pce(np.array(surface, dtype=np.float64, copy=True))
    return {
        "defined": bool(np.isfinite(result["pce"])),
        "score": float(result["pce"]),
        "y": int(result["peak"][0]),
        "x": int(result["peak"][1]),
        "correlation": float(result["cc"]),
    }
