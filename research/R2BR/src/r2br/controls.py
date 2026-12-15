"""Corrected E0 negative-control semantics.

reconstruction_* compares the canonical source with the grain-disabled reconstruction.
decoder_grain_* compares grain-enabled and grain-disabled outputs of the same bitstream.
"""

from __future__ import annotations

import numpy as np


def packed_grain_difference(off: bytes, on: bytes) -> dict:
    """Signed grain-on minus grain-off difference over every packed byte."""
    if len(off) != len(on) or not off:
        return {
            "decoder_on_off_byte_equal": False,
            "decoder_grain_max_abs_all_planes": None,
            "decoder_grain_sum_square_all_planes": None,
            "length_equal": len(off) == len(on) and bool(off),
        }
    off_samples = np.frombuffer(off, dtype=np.uint8)
    on_samples = np.frombuffer(on, dtype=np.uint8)
    difference = on_samples.astype(np.int16) - off_samples.astype(np.int16)
    return {
        "decoder_on_off_byte_equal": off == on,
        "decoder_grain_max_abs_all_planes": int(np.max(np.abs(difference))),
        "decoder_grain_sum_square_all_planes": float(np.square(difference.astype(np.float64)).sum()),
        "length_equal": True,
    }


def e0_control_passes(row: dict) -> bool:
    """E0 passes only when the two decoder outputs are identical and grain is absent.

    Nonzero lossy reconstruction error is not a failure.
    Missing or unverified evidence is not a pass.
    """
    if row.get("evidence_status") != "verified":
        return False
    try:
        max_abs = row["decoder_grain_max_abs_all_planes"]
        sum_square = row["decoder_grain_sum_square_all_planes"]
        present = row["grain_present_frames"]
    except KeyError:
        return False
    if max_abs is None or sum_square is None or present is None:
        return False
    return bool(
        row.get("decoder_on_off_byte_equal") is True
        and int(max_abs) == 0
        and float(sum_square) == 0.0
        and int(present) == 0
        and row.get("base_equals_rendered_all_frames") is True
    )
