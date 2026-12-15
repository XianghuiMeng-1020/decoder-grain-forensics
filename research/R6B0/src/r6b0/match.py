"""Paper-based block matching. Conventions are registered, not searched after scores."""

from __future__ import annotations

import numpy as np
from scipy.signal import correlate

from .protocol import SCALE_STEP, STRIP_COUNT, VIDEO_TRANSLATION_RADIUS


def scale_grid(low: float, high: float, step: float = SCALE_STEP) -> list[float]:
    start = int(round(low * 1000))
    stop = int(round(high * 1000))
    stride = int(round(step * 1000))
    if stride <= 0 or stop < start:
        raise ValueError(f"invalid scale interval {low} {high} {step}")
    return [index / 1000 for index in range(start, stop + 1, stride)]


def lower_median(grid: list[float]) -> float:
    if not grid:
        raise ValueError("empty scale grid")
    return grid[(len(grid) - 1) // 2]


def scaled_shape(height: int, width: int, scale: float) -> tuple[int, int]:
    target_h = int(np.rint(height / scale))
    target_w = int(np.rint(width / scale))
    if target_h < 1 or target_w < 1:
        raise ValueError("scaled shape is empty")
    return target_h, target_w


def resize_bilinear(image: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Half-pixel-center bilinear resize. Outside samples are clipped to the border."""
    source = np.asarray(image, dtype=np.float64)
    if source.ndim != 2:
        raise ValueError("resize expects a two-dimensional residual")
    source_h, source_w = source.shape
    if target_h == source_h and target_w == source_w:
        return np.array(source, copy=True)
    y = (np.arange(target_h, dtype=np.float64) + 0.5) * source_h / target_h - 0.5
    x = (np.arange(target_w, dtype=np.float64) + 0.5) * source_w / target_w - 0.5
    y0 = np.floor(y).astype(np.int32)
    x0 = np.floor(x).astype(np.int32)
    wy = (y - y0)[:, None]
    wx = (x - x0)[None, :]
    y0c = np.clip(y0, 0, source_h - 1)
    y1c = np.clip(y0 + 1, 0, source_h - 1)
    x0c = np.clip(x0, 0, source_w - 1)
    x1c = np.clip(x0 + 1, 0, source_w - 1)
    top = source[y0c][:, x0c] * (1.0 - wx) + source[y0c][:, x1c] * wx
    bottom = source[y1c][:, x0c] * (1.0 - wx) + source[y1c][:, x1c] * wx
    return (top * (1.0 - wy) + bottom * wy).astype(np.float64)


def strip_bounds(height: int, count: int = STRIP_COUNT) -> list[tuple[int, int]]:
    if height < count:
        raise ValueError(f"height {height} cannot form {count} nonempty strips")
    base, remainder = divmod(height, count)
    bounds = []
    start = 0
    for index in range(count):
        size = base + (1 if index < remainder else 0)
        bounds.append((start, start + size))
        start += size
    if start != height:
        raise RuntimeError("strip bounds do not cover the frame")
    return bounds


def _window_sum(integral: np.ndarray, height: int, width: int) -> np.ndarray:
    return integral[height:, width:] - integral[:-height, width:] - integral[height:, :-width] + integral[:-height, :-width]


def ncc_valid(image: np.ndarray, query: np.ndarray) -> np.ndarray | None:
    """Valid-placement mean-centered NCC. Zero-norm windows are NaN, not zeros."""
    picture = np.asarray(image, dtype=np.float64)
    pattern = np.asarray(query, dtype=np.float64)
    if picture.ndim != 2 or pattern.ndim != 2:
        raise ValueError("NCC expects two-dimensional arrays")
    height, width = pattern.shape
    if height > picture.shape[0] or width > picture.shape[1] or height == 0 or width == 0:
        return None
    centered = pattern - pattern.mean()
    query_norm = float(np.linalg.norm(centered))
    if query_norm == 0.0 or not np.isfinite(query_norm):
        return None
    numerator = np.real(correlate(picture, centered, mode="valid", method="fft"))
    integral = np.zeros((picture.shape[0] + 1, picture.shape[1] + 1), dtype=np.float64)
    squared = np.zeros_like(integral)
    integral[1:, 1:] = np.cumsum(np.cumsum(picture, axis=0), axis=1)
    squared[1:, 1:] = np.cumsum(np.cumsum(picture * picture, axis=0), axis=1)
    total = _window_sum(integral, height, width)
    energy = _window_sum(squared, height, width)
    variance = energy - (total * total) / float(height * width)
    variance = np.maximum(variance, 0.0)
    denominator = np.sqrt(variance) * query_norm
    scores = np.full(numerator.shape, np.nan, dtype=np.float64)
    valid = denominator > 0.0
    scores[valid] = numerator[valid] / denominator[valid]
    return scores


def direct_ncc(image: np.ndarray, query: np.ndarray, y: int, x: int) -> float | None:
    window = np.asarray(image, dtype=np.float64)[y : y + query.shape[0], x : x + query.shape[1]]
    left = window - window.mean()
    right = np.asarray(query, dtype=np.float64)
    right = right - right.mean()
    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    if left_norm == 0.0 or right_norm == 0.0:
        return None
    return float(np.sum(left * right) / (left_norm * right_norm))


def admissible_origin(strip: tuple[int, int], reference_shape: tuple[int, int], test_shape: tuple[int, int]) -> tuple[int, int, int, int] | None:
    """Return inclusive-exclusive reference rows and columns that can contain the strip."""
    reference_h, reference_w = reference_shape
    test_h, test_w = test_shape
    if reference_h < test_h or reference_w < test_w:
        return None
    start, stop = strip
    row_begin = start
    row_end = stop + (reference_h - test_h)
    column_end = reference_w
    if row_end - row_begin < stop - start or column_end < test_w:
        return None
    return row_begin, row_end, 0, column_end


def best_placement(scores: np.ndarray) -> tuple[float, int, int] | None:
    if scores is None or not np.any(np.isfinite(scores)):
        return None
    finite = np.where(np.isfinite(scores), scores, -np.inf)
    index = int(np.argmax(finite))
    y, x = np.unravel_index(index, scores.shape)
    return float(scores[y, x]), int(y), int(x)


def compare_key(candidate: tuple, incumbent: tuple | None) -> bool:
    """True when candidate should replace incumbent. Tie order is lexicographically smaller."""
    if incumbent is None:
        return True
    score, frame, block, scale_millis, y, x = candidate
    old_score, old_frame, old_block, old_scale, old_y, old_x = incumbent
    if score > old_score:
        return True
    if score < old_score:
        return False
    return (frame, block, scale_millis, y, x) < (old_frame, old_block, old_scale, old_y, old_x)


def prepare_residual(residual: np.ndarray, scale: float) -> np.ndarray:
    residual = np.asarray(residual, dtype=np.float64)
    if abs(scale - 1.0) < 1e-15:
        return np.array(residual, copy=True)
    target_h, target_w = scaled_shape(residual.shape[0], residual.shape[1], scale)
    return resize_bilinear(residual, target_h, target_w)


def match_residual(
    reference: np.ndarray,
    residual: np.ndarray,
    scale: float,
    frame_index: int,
    strips: bool,
    translation_radius: int | None = None,
    transformed: np.ndarray | None = None,
) -> dict:
    """Match one residual. strips=False is W1. A zero translation radius is the matched-geometry video rule."""
    reference = np.asarray(reference, dtype=np.float64)
    if transformed is None:
        transformed = prepare_residual(residual, scale)
    else:
        transformed = np.asarray(transformed, dtype=np.float64)
    if translation_radius is not None and translation_radius != 0 and transformed.shape == reference.shape:
        raise ValueError("a nonzero video translation radius is not registered")
    blocks = strip_bounds(transformed.shape[0]) if strips else [(0, transformed.shape[0])]
    best = None
    evaluated = 0
    undefined_blocks = 0
    for block_index, bounds in enumerate(blocks):
        if translation_radius == 0 and transformed.shape == reference.shape:
            query = transformed[bounds[0] : bounds[1], :]
            picture = reference[bounds[0] : bounds[1], :]
            value = direct_ncc(picture, query, 0, 0)
            evaluated += 1
            if value is None:
                undefined_blocks += 1
                continue
            candidate = (value, frame_index, block_index if strips else -1, int(round(scale * 1000)), bounds[0], 0)
            if compare_key(candidate, best):
                best = candidate
            continue
        region = admissible_origin(bounds, reference.shape, transformed.shape)
        if region is None:
            undefined_blocks += 1
            continue
        row_begin, row_end, _column_begin, column_end = region
        query = transformed[bounds[0] : bounds[1], :]
        picture = reference[row_begin:row_end, :column_end]
        scores = ncc_valid(picture, query)
        if scores is None:
            undefined_blocks += 1
            continue
        evaluated += int(np.isfinite(scores).sum())
        placed = best_placement(scores)
        if placed is None:
            undefined_blocks += 1
            continue
        value, local_y, local_x = placed
        candidate = (
            value,
            frame_index,
            block_index if strips else -1,
            int(round(scale * 1000)),
            row_begin + local_y,
            local_x,
        )
        if compare_key(candidate, best):
            best = candidate
    if best is None:
        return {"defined": False, "score": None, "evaluated_locations": evaluated, "undefined_blocks": undefined_blocks}
    score, frame, block, scale_millis, y, x = best
    return {
        "defined": True,
        "score": score,
        "frame_index": frame,
        "block_index": block,
        "scale": scale_millis / 1000,
        "y": y,
        "x": x,
        "evaluated_locations": evaluated,
        "undefined_blocks": undefined_blocks,
    }


def pool_matches(matches: list[dict]) -> dict:
    best = None
    evaluated = 0
    for item in matches:
        evaluated += int(item.get("evaluated_locations") or 0)
        if not item.get("defined"):
            continue
        candidate = (
            item["score"],
            item["frame_index"],
            item["block_index"],
            int(round(item["scale"] * 1000)),
            item["y"],
            item["x"],
        )
        if compare_key(candidate, best):
            best = candidate
    if best is None:
        return {"defined": False, "score": None, "evaluated_locations": evaluated}
    score, frame, block, scale_millis, y, x = best
    return {
        "defined": True,
        "score": score,
        "frame_index": frame,
        "block_index": block,
        "scale": scale_millis / 1000,
        "y": y,
        "x": x,
        "evaluated_locations": evaluated,
    }
