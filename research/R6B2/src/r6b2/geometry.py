"""Frozen W2 strip geometry. This module does not search."""

from __future__ import annotations

import numpy as np

from r6b0.match import prepare_residual, strip_bounds

from .common import GEOMETRY


def query_strip(array: np.ndarray, scale: float, block: int) -> np.ndarray | None:
    transformed = prepare_residual(np.asarray(array, dtype=np.float64), float(scale))
    bounds = strip_bounds(transformed.shape[0])
    if block < 0 or block >= len(bounds):
        return None
    start, stop = bounds[block]
    query = transformed[start:stop, :]
    if query.size == 0:
        return None
    return query


def reference_window(reference: np.ndarray, query: np.ndarray, y: int, x: int) -> np.ndarray | None:
    picture = np.asarray(reference, dtype=np.float64)
    if y < 0 or x < 0 or y + query.shape[0] > picture.shape[0] or x + query.shape[1] > picture.shape[1]:
        return None
    return picture[y : y + query.shape[0], x : x + query.shape[1]]


def geometry_ok(width: int, height: int) -> bool:
    return int(width) == GEOMETRY[0] and int(height) == GEOMETRY[1]
