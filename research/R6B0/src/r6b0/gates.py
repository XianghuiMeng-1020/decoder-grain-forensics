"""Score separation, thresholds, ranks, and qualification gates."""

from __future__ import annotations

import numpy as np

from .protocol import (
    GATE_C_DENOMINATOR,
    GATE_C_UNIQUE,
    GATE_D_GENUINE,
    GATE_D_GENUINE_DENOMINATOR,
    GATE_D_IMPOSTOR_CROSSINGS_MAX,
    GATE_D_IMPOSTOR_DENOMINATOR,
    GATE_D_UNIQUE,
    GATE_E_DENOMINATOR,
    GATE_E_UNIQUE,
)


def finite(value) -> bool:
    return value is not None and np.isfinite(value)


def calibration_threshold(impostor_scores: list[float]) -> float | None:
    values = [float(score) for score in impostor_scores if finite(score)]
    if not values:
        return None
    largest = np.max(np.asarray(values, dtype=np.float64))
    return float(np.nextafter(largest, np.float64(np.inf)))


def crosses(score, threshold) -> bool:
    return finite(score) and threshold is not None and float(score) >= float(threshold)


def rank_against(genuine, others: list) -> dict:
    if not finite(genuine):
        return {"rank": None, "unique_rank_one": False, "margin": None, "tie": None}
    competing = [float(score) for score in others if finite(score)]
    rank = 1 + sum(score > float(genuine) for score in competing)
    tie = any(score == float(genuine) for score in competing)
    unique = bool(competing) and all(float(genuine) > score for score in competing)
    if not competing:
        unique = False
    margin = None if not competing else float(genuine) - max(competing)
    return {"rank": rank, "unique_rank_one": unique, "margin": margin, "tie": tie}


def descriptive_auc(genuine: list, impostor: list) -> float | None:
    left = [float(score) for score in genuine if finite(score)]
    right = [float(score) for score in impostor if finite(score)]
    if not left or not right:
        return None
    wins = 0.0
    for value in left:
        for other in right:
            if value > other:
                wins += 1.0
            elif value == other:
                wins += 0.5
    return wins / (len(left) * len(right))


def gate_c(unique_flags: list[bool]) -> dict:
    denominator = GATE_C_DENOMINATOR
    if len(unique_flags) != denominator:
        return {"passed": False, "unique": sum(bool(flag) for flag in unique_flags), "denominator": len(unique_flags), "reason": "development probe count is not the registered denominator"}
    unique = sum(bool(flag) for flag in unique_flags)
    return {"passed": unique >= GATE_C_UNIQUE, "unique": unique, "denominator": denominator, "required": GATE_C_UNIQUE}


def gate_d(unique_flags: list[bool], genuine_hits: list[bool], impostor_hits: list[bool]) -> dict:
    counts_ok = (
        len(unique_flags) == GATE_D_GENUINE_DENOMINATOR
        and len(genuine_hits) == GATE_D_GENUINE_DENOMINATOR
        and len(impostor_hits) == GATE_D_IMPOSTOR_DENOMINATOR
    )
    unique = sum(bool(flag) for flag in unique_flags)
    genuine = sum(bool(flag) for flag in genuine_hits)
    impostors = sum(bool(flag) for flag in impostor_hits)
    passed = counts_ok and unique >= GATE_D_UNIQUE and genuine >= GATE_D_GENUINE and impostors <= GATE_D_IMPOSTOR_CROSSINGS_MAX
    return {
        "passed": passed,
        "counts_ok": counts_ok,
        "unique": unique,
        "unique_denominator": len(unique_flags),
        "genuine_above_threshold": genuine,
        "genuine_denominator": len(genuine_hits),
        "impostor_crossings": impostors,
        "impostor_denominator": len(impostor_hits),
    }


def gate_e(unique_flags: list[bool]) -> dict:
    denominator = GATE_E_DENOMINATOR
    unique = sum(bool(flag) for flag in unique_flags)
    return {
        "passed": len(unique_flags) == denominator and unique >= GATE_E_UNIQUE,
        "unique": unique,
        "denominator": len(unique_flags),
        "required": GATE_E_UNIQUE,
    }
