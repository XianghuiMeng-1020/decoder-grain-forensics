"""One wavelet pass that matches the pinned prnu-python single-process formulas."""

from __future__ import annotations

import sys

import numpy as np

from .common import R2A_SRC
from .rules import LEVELS, PRNU_COMMIT, SIGMA

_MODULE = None
_ADAPTER = None


def _paths() -> None:
    if str(R2A_SRC) not in sys.path:
        sys.path.append(str(R2A_SRC))


def adapter():
    global _ADAPTER
    _paths()
    if _ADAPTER is None:
        import prnu_adapter

        _ADAPTER = prnu_adapter
    return _ADAPTER


def module():
    global _MODULE
    if _MODULE is None:
        loaded = adapter().load_prnu()
        commit = (adapter().PRNU_ROOT / "COMMIT").read_text(encoding="utf-8").strip()
        if commit != PRNU_COMMIT:
            raise RuntimeError(f"PRNU commit {commit} != {PRNU_COMMIT}")
        _MODULE = loaded
    return _MODULE


def w2_from_residual(residual: np.ndarray) -> np.ndarray:
    """extract_single tail: rgb2gray, ZeroMeanTotal, Wiener-in-DFT. Does not recompute the wavelet."""
    prnu = module()
    gray = prnu.rgb2gray(residual)
    centered = prnu.zero_mean_total(gray)
    return prnu.wiener_dft(centered, centered.std(ddof=1)).astype(np.float32)


def process_sequence(images: list[np.ndarray], prefixes: tuple[int, ...]) -> tuple[dict[int, np.ndarray], np.ndarray]:
    """Return prefix fingerprints and the per-frame W2 stack.

    The fingerprint formula is finish_fingerprint from the R2A adapter, which uses
    RPsum / (NN + 1), rgb2gray, ZeroMeanTotal, and Wiener-in-DFT.
    """
    prnu = module()
    finish = adapter().finish_fingerprint
    if not images:
        raise ValueError("empty frame sequence")
    height, width, channels = images[0].shape
    sum_residual = np.zeros((height, width, channels), np.float32)
    sum_norm = np.zeros((height, width, channels), np.float32)
    fingerprints = {}
    residuals = []
    wanted = set(prefixes)
    for count, image in enumerate(images, start=1):
        if image.dtype != np.uint8 or image.shape != (height, width, channels):
            raise ValueError("fingerprint frames must be equal uint8 RGB arrays")
        residual = prnu.noise_extract(image, LEVELS, SIGMA)
        sum_residual += (residual * image / 255.0).astype(np.float32)
        sum_norm += (prnu.inten_scale(image) * prnu.saturation(image)) ** 2
        residuals.append(w2_from_residual(residual))
        if count in wanted:
            fingerprints[count] = finish(sum_residual, sum_norm)
    missing = wanted.difference(fingerprints)
    if missing:
        raise RuntimeError(f"sequence length {len(images)} does not cover prefixes {sorted(missing)}")
    return fingerprints, np.stack(residuals).astype(np.float32)


def frame_residuals(images: list[np.ndarray]) -> np.ndarray:
    prnu = module()
    residuals = []
    for image in images:
        if image.dtype != np.uint8 or image.ndim != 3:
            raise ValueError("residual extraction expects uint8 RGB")
        residuals.append(w2_from_residual(prnu.noise_extract(image, LEVELS, SIGMA)))
    return np.stack(residuals).astype(np.float32)


def extract_single_matches(image: np.ndarray) -> bool:
    prnu = module()
    residual = prnu.noise_extract(image, LEVELS, SIGMA)
    return bool(np.array_equal(w2_from_residual(residual), prnu.extract_single(image, LEVELS, SIGMA, 0)))
