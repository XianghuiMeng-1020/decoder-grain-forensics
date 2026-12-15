"""Technical-gate calculations. The thresholds are the registered constants."""

from __future__ import annotations

import numpy as np

from .protocol import (
    GATE_B_DENOMINATOR,
    GATE_B_MAX_GRAIN_OFF,
    GATE_B_MAX_NATIVE,
    GATE_B_MIN_GRAIN_ON,
    GATE_C_MIN_MEDIAN_ENERGY,
    GATE_C_MIN_POSITIVE,
    GATE_D_MAX_MEDIAN_RELATIVE,
    GATE_D_MIN_FLAG_FRACTION,
    GATE_E_GROUPS,
    GATE_E_MIN_FLAG_FRACTION,
    INSUFFICIENT_COMPETING_HIGH_SCORE_NEGATIVES_BELOW,
)


def median_or_none(values: list[float]):
    valid = [float(value) for value in values if value is not None and np.isfinite(value)]
    if not valid:
        return None
    return float(np.median(np.asarray(valid, dtype=np.float64)))


def gate_b(grain_on: int, native: int, grain_off: int, denominator: int) -> dict:
    passed = (
        denominator == GATE_B_DENOMINATOR
        and grain_on >= GATE_B_MIN_GRAIN_ON
        and native <= GATE_B_MAX_NATIVE
        and grain_off <= GATE_B_MAX_GRAIN_OFF
    )
    return {
        "gate": "B",
        "passed": passed,
        "denominator": denominator,
        "grain_on_supported": grain_on,
        "native_supported": native,
        "grain_off_supported": grain_off,
        "requirement": "at least 15/18 grain-on supported, at most 2/18 native, at most 2/18 grain-off",
    }


def gate_c(positive: int, energies: list[float], denominator: int, undefined: int) -> dict:
    median_energy = median_or_none(energies)
    passed = (
        denominator == GATE_B_DENOMINATOR
        and positive >= GATE_C_MIN_POSITIVE
        and median_energy is not None
        and median_energy >= GATE_C_MIN_MEDIAN_ENERGY
    )
    return {
        "gate": "C",
        "passed": passed,
        "denominator": denominator,
        "positive_alignment": positive,
        "undefined": undefined,
        "median_directional_energy": median_energy,
        "valid_energy_count": len([value for value in energies if value is not None]),
        "requirement": "at least 15/18 positive alignment and median directional energy at least 0.25",
    }


def gate_d(group_count: int, flagged: int, relative_errors: list[float]) -> dict:
    fraction = None if group_count <= 0 else flagged / group_count
    median_relative = median_or_none(relative_errors)
    passed = (
        group_count > 0
        and fraction is not None
        and fraction >= GATE_D_MIN_FLAG_FRACTION
        and median_relative is not None
        and median_relative <= GATE_D_MAX_MEDIAN_RELATIVE
    )
    return {
        "gate": "D",
        "passed": passed,
        "group_count": group_count,
        "flagged": flagged,
        "flag_fraction": fraction,
        "median_absolute_relative_discrepancy": median_relative,
        "nonzero_true_component_count": len([value for value in relative_errors if value is not None]),
        "empty_group_is_not_a_pass": group_count <= 0,
        "requirement": "at least 80 percent of the historical primary evaluation different-device joint crossings are flagged, and median absolute relative discrepancy is at most 0.50",
    }


def gate_e(groups: list[dict]) -> dict:
    by_key = {(group["dataset"], group["condition"]): group for group in groups}
    details = []
    passed = True
    for dataset, condition in GATE_E_GROUPS:
        group = by_key.get((dataset, condition))
        if group is None:
            passed = False
            details.append({"dataset": dataset, "condition": condition, "present": False, "passed": False})
            continue
        count = int(group["count"])
        flagged = int(group["flagged"])
        fraction = None if count <= 0 else flagged / count
        group_pass = count > 0 and fraction is not None and fraction >= GATE_E_MIN_FLAG_FRACTION
        passed = passed and group_pass
        details.append(
            {
                "dataset": dataset,
                "condition": condition,
                "present": True,
                "count": count,
                "flagged": flagged,
                "fraction": fraction,
                "passed": group_pass,
                "empty_group_is_not_a_pass": count <= 0,
            }
        )
    return {
        "gate": "E",
        "passed": passed,
        "groups": details,
        "requirement": "each nonempty FULL_CENTER and FULL_COMMON_ORIGIN different-device joint group reaches at least 70 percent; an empty registered group does not pass",
    }


def discrimination_statement(competing_negative_cases: int) -> dict:
    insufficient = competing_negative_cases < INSUFFICIENT_COMPETING_HIGH_SCORE_NEGATIVES_BELOW
    return {
        "competing_high_score_negative_cases": competing_negative_cases,
        "pre_registered_insufficiency_below": INSUFFICIENT_COMPETING_HIGH_SCORE_NEGATIVES_BELOW,
        "practical_discrimination_evidence": "insufficient" if insufficient else "not_classified_insufficient_by_the_pre_registered_count",
    }
