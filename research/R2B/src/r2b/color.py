"""Range-aware BT.601 YUV420p to RGB conversion.

Explicit full-range inputs are not scaled as limited-range samples.
Absent range and matrix metadata use the documented limited-range BT.601 fallback.
The historical R2A converter and its outputs are left unchanged.
"""

from __future__ import annotations

import numpy as np

SCALE_Y = 255.0 / 219.0
SCALE_C = 255.0 / 224.0
COEFF_R_CR = 1.402
COEFF_G_CB = 0.344136
COEFF_G_CR = 0.714136
COEFF_B_CB = 1.772

ABSENT = {None, "", "unknown", "unspecified", "none"}
FULL_RANGE_TAGS = {"pc", "jpeg", "full"}
LIMITED_RANGE_TAGS = {"tv", "mpeg", "limited"}


def _absent(value) -> bool:
    if value is None:
        return True
    return str(value).strip().lower() in ABSENT


def range_decision(pix_fmt, color_range, color_space, color_primaries, color_transfer) -> dict:
    """Deterministic range rule. Call this from metadata, not from a score."""
    pixel_format = (pix_fmt or "").strip().lower()
    range_tag = None if _absent(color_range) else str(color_range).strip().lower()
    explicit_full = pixel_format.startswith("yuvj") or range_tag in FULL_RANGE_TAGS
    explicit_limited = range_tag in LIMITED_RANGE_TAGS
    matrix_absent = _absent(color_space) and _absent(color_primaries) and _absent(color_transfer)
    if explicit_full and explicit_limited:
        raise RuntimeError("conflicting color-range metadata")
    if explicit_full:
        mode = "full"
        name = "explicit_full_range_bt601"
        fallback = False
    elif explicit_limited:
        mode = "limited"
        name = "explicit_limited_range_bt601"
        fallback = False
    else:
        mode = "limited"
        name = "absent_metadata_fallback_bt601_limited"
        fallback = True
    return {
        "mode": mode,
        "name": name,
        "fallback": fallback,
        "matrix": "ITU-R BT.601",
        "matrix_metadata_absent": matrix_absent,
        "pix_fmt": pixel_format,
        "color_range": range_tag,
        "chroma": "nearest 2x2 replication",
        "rounding": "numpy.rint half-to-even, clip 0..255",
        "full_range_formula": "Y + BT.601 chroma, chroma neutral 128, no 16/235 scale",
        "limited_range_formula": "R2A limited-range scales 255/219 and 255/224",
    }


def yuv420p_to_rgb(frame: bytes, height: int, width: int, mode: str) -> np.ndarray:
    plane = height * width
    expected = plane * 3 // 2
    if len(frame) != expected:
        raise ValueError(f"expected {expected} YUV bytes, got {len(frame)}")
    if mode not in {"full", "limited"}:
        raise ValueError(mode)
    raw = np.frombuffer(frame, dtype=np.uint8)
    luma = raw[:plane].reshape(height, width).astype(np.float64)
    chroma_u = raw[plane:plane + plane // 4].reshape(height // 2, width // 2).astype(np.float64)
    chroma_v = raw[plane + plane // 4:].reshape(height // 2, width // 2).astype(np.float64)
    chroma_u = np.repeat(np.repeat(chroma_u, 2, axis=0), 2, axis=1)
    chroma_v = np.repeat(np.repeat(chroma_v, 2, axis=0), 2, axis=1)
    if mode == "limited":
        y = (luma - 16.0) * SCALE_Y
        cb = (chroma_u - 128.0) * SCALE_C
        cr = (chroma_v - 128.0) * SCALE_C
    else:
        y = luma
        cb = chroma_u - 128.0
        cr = chroma_v - 128.0
    red = y + COEFF_R_CR * cr
    green = y - COEFF_G_CB * cb - COEFF_G_CR * cr
    blue = y + COEFF_B_CB * cb
    rgb = np.stack((red, green, blue), axis=-1)
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def _solid_frame(height: int, width: int, y_value: int, u_value: int, v_value: int) -> bytes:
    y = np.full((height, width), y_value, dtype=np.uint8)
    u = np.full((height // 2, width // 2), u_value, dtype=np.uint8)
    v = np.full((height // 2, width // 2), v_value, dtype=np.uint8)
    return y.tobytes() + u.tobytes() + v.tobytes()


def synthetic_patch_report() -> dict:
    """Neutral and colored patches used to validate the conversion before scores."""
    height, width = 8, 8
    cases = []

    def add(name, mode, y_value, u_value, v_value, expected):
        rgb = yuv420p_to_rgb(_solid_frame(height, width, y_value, u_value, v_value), height, width, mode)
        got = [int(v) for v in rgb[0, 0]]
        cases.append({"name": name, "mode": mode, "expected_rgb": expected, "actual_rgb": got, "pass": got == expected})

    add("limited_black", "limited", 16, 128, 128, [0, 0, 0])
    add("limited_white", "limited", 235, 128, 128, [255, 255, 255])
    add("full_black", "full", 0, 128, 128, [0, 0, 0])
    add("full_white", "full", 255, 128, 128, [255, 255, 255])
    limited_colored = yuv420p_to_rgb(_solid_frame(height, width, 128, 64, 192), height, width, "limited")
    full_colored = yuv420p_to_rgb(_solid_frame(height, width, 128, 64, 192), height, width, "full")
    cases.append({
        "name": "colored_full_differs_from_limited",
        "mode": "both",
        "expected_rgb": "different",
        "actual_rgb": {"limited": [int(v) for v in limited_colored[0, 0]], "full": [int(v) for v in full_colored[0, 0]]},
        "pass": not np.array_equal(limited_colored, full_colored),
    })
    full_mid = yuv420p_to_rgb(_solid_frame(height, width, 128, 128, 128), height, width, "full")
    cases.append({
        "name": "full_neutral_midgray",
        "mode": "full",
        "expected_rgb": [128, 128, 128],
        "actual_rgb": [int(v) for v in full_mid[0, 0]],
        "pass": [int(v) for v in full_mid[0, 0]] == [128, 128, 128],
    })
    return {"cases": cases, "pass": all(case["pass"] for case in cases)}
