"""Aggregate registered synthetic patterns into unit templates."""

from __future__ import annotations

import numpy as np

from .synthesize import NeutralSession


def center_and_normalize(pattern: np.ndarray) -> np.ndarray:
    values = np.asarray(pattern, dtype=np.float64)
    if not np.isfinite(values).all():
        raise RuntimeError("synthetic pattern is not finite")
    centered = values - values.mean()
    norm = float(np.linalg.norm(centered))
    if norm == 0.0 or not np.isfinite(norm):
        raise RuntimeError("synthetic pattern has zero centered norm")
    return centered / norm


def aggregate_patterns(patterns: list[np.ndarray]) -> np.ndarray:
    if not patterns:
        raise RuntimeError("template aggregation received no patterns")
    average = np.mean(np.stack(patterns, axis=0), axis=0)
    return center_and_normalize(average)


def session_patterns(session: NeutralSession, seeds: list[int]) -> list[np.ndarray]:
    patterns = []
    for seed in seeds:
        raw = session.luma_difference(int(seed))
        patterns.append(center_and_normalize(raw))
    return patterns


def build_template(session: NeutralSession, seeds: list[int], sessions: int) -> np.ndarray:
    if sessions not in (1, 2):
        raise RuntimeError(f"unregistered session count {sessions}")
    patterns = []
    for _ in range(sessions):
        patterns.extend(session_patterns(session, seeds))
    return aggregate_patterns(patterns)
