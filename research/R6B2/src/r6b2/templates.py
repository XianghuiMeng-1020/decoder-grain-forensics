"""Per-frame neutral templates. Target residuals are not inputs."""

from __future__ import annotations

import numpy as np

from r6a.schedule import load_historical_recurrence
from r6a.synthesize import NeutralSession, load_library, registered_params
from r6a2.synthesis import phase_randomized

from .common import CARRIER, DONOR_ASSIGNMENT, DONORS, LIBRARY, PHASE_SEEDS, QUALITIES, SEED_START, WRONG_OFFSETS
from .geometry import query_strip


class TemplateUnavailable(RuntimeError):
    pass


_SEED_CACHE: list[int] | None = None


def seed_sequence(count: int) -> list[int]:
    global _SEED_CACHE
    if _SEED_CACHE is None or len(_SEED_CACHE) < count:
        recurrence = load_historical_recurrence().recurrence
        values = [int(seed) for seed in recurrence(max(count, 1024))]
        if not values or values[0] != SEED_START:
            raise TemplateUnavailable("seed sequence does not start at the registered initialization")
        _SEED_CACHE = values
    return _SEED_CACHE[:count]


def session_seed(frame_index: int, offset: int = 0) -> int:
    position = int(frame_index) + int(offset)
    if position < 0:
        raise TemplateUnavailable(f"negative session position {position}")
    return seed_sequence(position + 1)[position]


class TemplateBank:
    """Cache full-frame neutral differences by seed. No target metadata is read."""

    def __init__(self) -> None:
        self.library = load_library(LIBRARY)
        self.params = registered_params(self.library)
        self.session = NeutralSession(self.library, CARRIER)
        self._patterns: dict[int, np.ndarray] = {}
        self.manifest: list[dict] = []
        if (self.session.width, self.session.height) != (1920, 1080):
            raise TemplateUnavailable(f"carrier geometry {self.session.width}x{self.session.height}")
        if not self.session.carrier_was_constant:
            raise TemplateUnavailable("neutral carrier was not constant")

    def close(self) -> None:
        self.session.close()

    def pattern(self, seed: int) -> np.ndarray:
        key = int(seed)
        if key not in self._patterns:
            self._patterns[key] = np.array(self.session.luma_difference(key), copy=True)
        return self._patterns[key]

    def primary_frame(self, frame_index: int) -> np.ndarray:
        return self.pattern(session_seed(frame_index, 0))

    def wrong_frame(self, frame_index: int, offset: int) -> np.ndarray:
        if int(offset) not in WRONG_OFFSETS:
            raise TemplateUnavailable(f"unregistered wrong-schedule offset {offset}")
        return self.pattern(session_seed(frame_index, offset))


def unit_strip(pattern: np.ndarray, scale: float, block: int) -> np.ndarray | None:
    strip = query_strip(pattern, scale, block)
    if strip is None:
        return None
    centered = strip - strip.mean()
    norm = float(np.linalg.norm(centered))
    if norm == 0.0 or not np.isfinite(norm):
        return None
    return centered / norm


def phase_strip(template_strip: np.ndarray, seed: int) -> np.ndarray:
    if int(seed) not in PHASE_SEEDS:
        raise TemplateUnavailable(f"unregistered phase seed {seed}")
    control, _imaginary, _relative = phase_randomized(template_strip, int(seed))
    return control


def empirical_strip(load_residual, quality: str, frame_index: int, scale: float, block: int) -> np.ndarray | None:
    """Average development calibration changes. External targets are not donors."""
    if quality not in QUALITIES:
        return None
    directions = []
    for device in DONORS:
        grain = load_residual(device, DONOR_ASSIGNMENT, quality, "G", frame_index)
        base = load_residual(device, DONOR_ASSIGNMENT, quality, "B", frame_index)
        if grain is None or base is None or grain.shape != base.shape:
            return None
        change = np.asarray(grain, dtype=np.float64) - np.asarray(base, dtype=np.float64)
        direction = unit_strip(change, scale, block)
        if direction is None:
            return None
        directions.append(direction)
    average = np.mean(np.stack(directions, axis=0), axis=0)
    centered = average - average.mean()
    norm = float(np.linalg.norm(centered))
    if norm == 0.0 or not np.isfinite(norm):
        return None
    return centered / norm
