"""Registered YUV420p to RGB conversion.

This is the experiment's converted representation. It is not a claim about the
camera sensor signal. Grain-on and grain-off frames use this same function.
"""

from __future__ import annotations

import numpy as np

from common import H, PLANE, W

# Exact literals used by the implementation. Do not replace them after outcomes.
SCALE_Y = 255.0 / 219.0
SCALE_C = 255.0 / 224.0
COEFF_R_CR = 1.402
COEFF_G_CB = 0.344136
COEFF_G_CR = 0.714136
COEFF_B_CB = 1.772

CONVERSION = {
    "name": "priv12_r2a_bt601_limited_nearest",
    "color_matrix": "ITU-R BT.601",
    "input_range": "limited 8-bit YUV420p, Y nominal 16..235, chroma nominal 16..240, neutral chroma 128",
    "output_range": "full-range 8-bit RGB 0..255",
    "chroma_upsampling": "nearest replication, each chroma sample fills a top-left-aligned 2x2 luma block",
    "rounding": "numpy.rint half-to-even, then cast to uint8",
    "clipping": "clip to 0..255 after rounding",
    "coefficients": {
        "scale_y": SCALE_Y,
        "scale_c": SCALE_C,
        "r_from_cr": COEFF_R_CR,
        "g_from_cb": COEFF_G_CB,
        "g_from_cr": COEFF_G_CR,
        "b_from_cb": COEFF_B_CB,
    },
}


def yuv420p_to_rgb(frame: bytes) -> np.ndarray:
    if len(frame) != PLANE + PLANE // 2:
        raise ValueError(f"expected {PLANE + PLANE // 2} bytes, got {len(frame)}")
    raw = np.frombuffer(frame, dtype=np.uint8)
    luma = raw[:PLANE].reshape(H, W).astype(np.float64)
    chroma_u = raw[PLANE:PLANE + PLANE // 4].reshape(H // 2, W // 2).astype(np.float64)
    chroma_v = raw[PLANE + PLANE // 4:].reshape(H // 2, W // 2).astype(np.float64)
    chroma_u = np.repeat(np.repeat(chroma_u, 2, axis=0), 2, axis=1)
    chroma_v = np.repeat(np.repeat(chroma_v, 2, axis=0), 2, axis=1)
    y = (luma - 16.0) * SCALE_Y
    cb = (chroma_u - 128.0) * SCALE_C
    cr = (chroma_v - 128.0) * SCALE_C
    red = y + COEFF_R_CR * cr
    green = y - COEFF_G_CB * cb - COEFF_G_CR * cr
    blue = y + COEFF_B_CB * cb
    rgb = np.stack((red, green, blue), axis=-1)
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def luma_plane(frame: bytes) -> np.ndarray:
    raw = np.frombuffer(frame, dtype=np.uint8)
    return raw[:PLANE].reshape(H, W).copy()
