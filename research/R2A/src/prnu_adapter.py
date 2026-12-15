"""Adapter around the unchanged polimi-ispl/prnu-python checkout.

Upstream source stays in third_party/prnu-python. This module only copies inputs
and forces the registered single-process fingerprint path.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from common import LEVELS, PRNU_COMMIT, R2A, SIGMA

PRNU_ROOT = R2A / "third_party" / "prnu-python"
EXPECTED = (
    "noise_extract",
    "extract_single",
    "extract_multiple_aligned",
    "zero_mean_total",
    "wiener_dft",
    "aligned_cc",
    "crosscorr_2d",
    "pce",
)


def load_prnu():
    root = str(PRNU_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    import prnu

    commit = (PRNU_ROOT / "COMMIT").read_text(encoding="utf-8").strip()
    if commit != PRNU_COMMIT:
        raise RuntimeError(f"PRNU checkout {commit} != registered {PRNU_COMMIT}")
    missing = [name for name in EXPECTED if not hasattr(prnu, name)]
    if missing:
        raise RuntimeError(f"PRNU checkout is missing {missing}")
    return prnu


def stages_rgb(image: np.ndarray) -> dict[str, np.ndarray]:
    """W0 wavelet residual, W1 zero-mean gray, W2 Wiener-in-DFT.

    W2 is the registered reproduction of extract_single. Delta_W is computed by
    the caller as W(grain-on) - W(grain-off), not as the residual of a difference image.
    """
    module = load_prnu()
    if image.dtype != np.uint8 or image.ndim != 3:
        raise ValueError("RGB residual extraction expects uint8 HxWx3")
    w0 = module.noise_extract(image, LEVELS, SIGMA)
    gray = module.rgb2gray(w0)
    w1 = module.zero_mean_total(gray)
    w2 = module.wiener_dft(w1, w1.std(ddof=1)).astype(np.float32)
    reference = module.extract_single(image, LEVELS, SIGMA, 0)
    if not np.array_equal(w2, reference):
        raise RuntimeError("W2 does not reproduce extract_single")
    return {"W0": w0, "W1": np.array(w1, copy=True), "W2": w2}


def stages_luma(luma: np.ndarray) -> dict[str, np.ndarray]:
    """Separately labeled luma-only diagnostic. It does not replace the RGB fingerprint."""
    module = load_prnu()
    if luma.dtype != np.uint8 or luma.ndim != 2:
        raise ValueError("luma diagnostic expects uint8 HxW")
    l0 = module.noise_extract(luma, LEVELS, SIGMA)
    gray = module.rgb2gray(l0)
    l1 = module.zero_mean_total(gray)
    l2 = module.wiener_dft(l1, l1.std(ddof=1)).astype(np.float32)
    return {"L0": np.array(l0, copy=True), "L1": np.array(l1, copy=True), "L2": l2}


def finish_fingerprint(sum_residual: np.ndarray, sum_norm: np.ndarray) -> np.ndarray:
    module = load_prnu()
    estimate = sum_residual / (sum_norm + 1)
    estimate = module.rgb2gray(estimate)
    estimate = module.zero_mean_total(estimate)
    return module.wiener_dft(estimate, estimate.std(ddof=1)).astype(np.float32)


def fingerprint_prefixes(images: list[np.ndarray], prefixes: tuple[int, ...] = (8, 24, 48)) -> dict[int, np.ndarray]:
    """Single-process prefix fingerprints. The formula matches extract_multiple_aligned(processes=1)."""
    module = load_prnu()
    if not images:
        raise ValueError("empty fingerprint bank")
    height, width, channels = images[0].shape
    sum_residual = np.zeros((height, width, channels), np.float32)
    sum_norm = np.zeros((height, width, channels), np.float32)
    outputs = {}
    for count, image in enumerate(images, start=1):
        sum_residual += module.noise_extract_compact((image, LEVELS, SIGMA))
        sum_norm += (module.inten_scale(image) * module.saturation(image)) ** 2
        if count in prefixes:
            outputs[count] = finish_fingerprint(sum_residual, sum_norm)
    return outputs


def source_manifest() -> dict:
    module = load_prnu()
    import inspect

    signatures = {}
    for name in EXPECTED:
        signatures[name] = str(inspect.signature(getattr(module, name)))
    extra = sorted(name for name in dir(module) if not name.startswith("_"))
    files = {}
    for path in sorted(PRNU_ROOT.rglob("*")):
        if path.is_file() and path.name != "COMMIT":
            files[str(path.relative_to(PRNU_ROOT))] = {
                "bytes": path.stat().st_size,
                "sha256": __import__("hashlib").sha256(path.read_bytes()).hexdigest(),
            }
    return {
        "url": "https://github.com/polimi-ispl/prnu-python",
        "commit": PRNU_COMMIT,
        "license": (PRNU_ROOT / "LICENSE.md").read_text(encoding="utf-8"),
        "requirements": (PRNU_ROOT / "requirements.txt").read_text(encoding="utf-8"),
        "signatures": signatures,
        "public_names": extra,
        "files": files,
        "compatibility_patch": {
            "file": "prnu/functions.py",
            "function": "inten_scale",
            "reason": "NumPy 2 raises on uint8 subtraction below zero. The exp is evaluated in float64. Pixels below 252 are still replaced by im/252, which is the value retained by NumPy 1.23.",
            "upstream_copy": "prnu/functions.py.upstream",
        },
        "numpy_bool_note": (
            "gt and stats refer to numpy.bool, removed in NumPy 2. "
            "The registered extraction and PCE functions do not call them. "
            "Upstream tests that need numpy.bool are executed with a harness alias "
            "numpy.bool = numpy.bool_ and without editing upstream source."
        ),
    }
