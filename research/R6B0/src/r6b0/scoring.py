"""Image and video matching records. Scale grids are not changed here."""

from __future__ import annotations

import numpy as np

from .match import lower_median, match_residual, pool_matches, prepare_residual, scale_grid
from .protocol import FRAME_BANKS, VIDEO_SCALE, VIDEO_TRANSLATION_RADIUS
from .reference import estimate_reference, historical_pce


def image_scale_grid(device: dict) -> list[float]:
    return scale_grid(device["scale_low"], device["scale_high"])


def midpoint_scale(device: dict) -> float:
    return lower_median(image_scale_grid(device))


def score_w0_from_frames(reference: np.ndarray, frames_rgb: list[np.ndarray], scale: float, frame_bank: str, reference_kind: str, aggregate: np.ndarray | None = None) -> dict:
    if aggregate is None:
        aggregate = estimate_reference(frames_rgb)
    if reference_kind == "image":
        transformed = prepare_residual(aggregate, scale)
        if transformed.shape[0] > reference.shape[0] or transformed.shape[1] > reference.shape[1]:
            return {"defined": False, "score": None, "workflow": "W0", "frame_bank": frame_bank, "scale": scale, "reference_kind": reference_kind, "evaluated_locations": 0}
        result = historical_pce(reference, transformed)
    else:
        if aggregate.shape != reference.shape:
            return {"defined": False, "score": None, "workflow": "W0", "frame_bank": frame_bank, "scale": VIDEO_SCALE, "reference_kind": reference_kind, "reason": "geometry incompatible", "evaluated_locations": 0}
        result = historical_pce(reference, aggregate)
    result.update({"workflow": "W0", "frame_bank": frame_bank, "scale": scale, "reference_kind": reference_kind, "frame_index": None, "block_index": None, "evaluated_locations": 1})
    return result


def score_probe_residuals(reference: np.ndarray, residuals: dict[int, np.ndarray], device: dict | None, reference_kind: str) -> list[dict]:
    if reference_kind == "image":
        scales = image_scale_grid(device)
        radius = None
    else:
        scales = [VIDEO_SCALE]
        radius = VIDEO_TRANSLATION_RADIUS
        if any(residual.shape != reference.shape for residual in residuals.values()):
            return [
                {"defined": False, "score": None, "workflow": workflow, "frame_bank": bank, "scale": VIDEO_SCALE, "reference_kind": reference_kind, "reason": "geometry incompatible", "evaluated_locations": 0}
                for bank in FRAME_BANKS
                for workflow in ("W1", "W2")
            ]
    prepared = {}
    for scale in scales:
        for index, residual in residuals.items():
            prepared[(index, scale)] = prepare_residual(residual, scale)
    collected = {bank: {"W1": [], "W2": []} for bank in FRAME_BANKS}
    for index in residuals:
        for scale in scales:
            transformed = prepared[(index, scale)]
            for workflow, strips in (("W1", False), ("W2", True)):
                result = match_residual(reference, residuals[index], scale, index, strips, translation_radius=radius, transformed=transformed)
                for bank, indices in FRAME_BANKS.items():
                    if index in indices:
                        collected[bank][workflow].append(result)
    rows = []
    for bank in FRAME_BANKS:
        for workflow in ("W1", "W2"):
            pooled = pool_matches(collected[bank][workflow])
            pooled.update({"workflow": workflow, "frame_bank": bank, "reference_kind": reference_kind, "scale_count": len(scales)})
            rows.append(pooled)
    return rows
