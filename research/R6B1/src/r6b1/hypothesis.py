"""Fixed-hypothesis NCC using the frozen matcher primitives. This does not search."""

from __future__ import annotations

import numpy as np

from r6b0.match import direct_ncc, prepare_residual, strip_bounds


def score_at_hypothesis(reference: np.ndarray, residual: np.ndarray, scale: float, block_index: int, y: int, x: int):
    transformed = prepare_residual(residual, scale)
    bounds = strip_bounds(transformed.shape[0])
    if block_index < 0 or block_index >= len(bounds):
        return None
    start, stop = bounds[block_index]
    query = transformed[start:stop, :]
    reference = np.asarray(reference, dtype=np.float64)
    if y < 0 or x < 0 or y + query.shape[0] > reference.shape[0] or x + query.shape[1] > reference.shape[1]:
        return None
    return direct_ncc(reference, query, int(y), int(x))


def reselection_identity(score_b_hb, score_g_hb, score_g_hg) -> dict:
    if any(score is None or not np.isfinite(score) for score in (score_b_hb, score_g_hb, score_g_hg)):
        return {"defined": False, "left": None, "right": None, "difference": None}
    left = float(score_g_hg) - float(score_b_hb)
    right = (float(score_g_hb) - float(score_b_hb)) + (float(score_g_hg) - float(score_g_hb))
    return {"defined": True, "left": left, "right": right, "difference": left - right}
