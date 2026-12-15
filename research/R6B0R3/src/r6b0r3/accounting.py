"""Resource gates, cache identity, and comparison-key accounting.

These functions do not read forensic scores to choose devices or sources.
"""

from __future__ import annotations

FIVE = ("D02", "D06", "D05", "D14", "D15")
SIX = ("D02", "D06", "D05", "D14", "D15", "D20")
EXTERNAL = ("D05", "D14", "D15", "D20")
PRIMARY = "primary_nine"
PRIMARY_FRAMES = (1, 2, 3, 4, 5, 6, 7, 8, 9)


def image_reference_requires_flat_video() -> bool:
    return False


def video_enrollment_requires_flat_video() -> bool:
    return True


def calibration_pairs(devices: tuple[str, ...] = SIX) -> list[tuple[str, str]]:
    return [(reference, probe) for probe in devices for reference in devices]


def historical_five_pairs() -> set[tuple[str, str]]:
    return {(reference, probe) for probe in FIVE for reference in FIVE}


def missing_six_device_pairs() -> list[tuple[str, str]]:
    return [pair for pair in calibration_pairs() if pair not in historical_five_pairs()]


def matrix_is_complete(present: set[tuple[str, str]], devices: tuple[str, ...] = SIX) -> bool:
    expected = set(calibration_pairs(devices))
    return present == expected


def five_device_cache_is_six_device_matrix(reference_ids: set[str]) -> bool:
    """A cache whose references are only the original five devices is not the six-device matrix."""
    return reference_ids == set(SIX)


def external_pairs(probes: tuple[str, ...] = EXTERNAL) -> list[tuple[str, str]]:
    return [(reference, probe) for probe in probes for reference in EXTERNAL]


def evaluation_assignments() -> tuple[str, str]:
    return ("still_evaluation", "move_evaluation")
