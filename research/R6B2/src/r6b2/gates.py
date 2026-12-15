"""Prespecified technical gates. Thresholds are not fitted to outcomes."""

from __future__ import annotations

import numpy as np

from .common import GATE_E_MEDIAN, QUALITIES


def _defined(rows: list[dict]) -> list[dict]:
    return [row for row in rows if row.get("status") == "DEFINED" and row.get("absolute_error") is not None]


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    return float(np.median(np.asarray(values, dtype=np.float64)))


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def summarize_errors(rows: list[dict]) -> dict:
    defined = _defined(rows)
    errors = [float(row["absolute_error"]) for row in defined]
    noop = [float(row["noop_absolute_error"]) for row in defined]
    return {
        "count": len(rows),
        "defined": len(defined),
        "median_absolute_error": _median(errors),
        "mean_absolute_error": _mean(errors),
        "median_noop_absolute_error": _median(noop),
        "mean_noop_absolute_error": _mean(noop),
        "correct_direction": sum(bool(row.get("correct_direction")) for row in defined),
    }


def gate_b(errors: list[dict]) -> dict:
    """Median error at least 10 percent below no-op, and mean no worse inside each quality."""
    genuine = [row for row in errors if row.get("family") == "codec" and row.get("external") is True and row.get("genuine") is True and row.get("quality") in QUALITIES]
    defined = _defined(genuine)
    stats = summarize_errors(genuine)
    reduction = False
    if stats["median_absolute_error"] is not None and stats["median_noop_absolute_error"] not in (None, 0.0):
        reduction = stats["median_absolute_error"] <= 0.9 * stats["median_noop_absolute_error"]
    quality = {}
    quality_ok = True
    for name in QUALITIES:
        subset = [row for row in defined if row["quality"] == name]
        item = summarize_errors(subset)
        ok = item["mean_absolute_error"] is not None and item["mean_noop_absolute_error"] is not None and item["mean_absolute_error"] <= item["mean_noop_absolute_error"]
        quality[name] = {**item, "mean_no_worse": ok}
        quality_ok = quality_ok and ok
    different = [row for row in errors if row.get("family") == "codec" and row.get("external") is True and row.get("genuine") is False and row.get("quality") in QUALITIES]
    passed = len(genuine) == 16 and len(defined) == 16 and reduction and quality_ok and len(different) == 48
    return {"state": "PASS" if passed else "FAIL", "genuine": stats, "quality": quality, "different_device": summarize_errors(different), "median_reduction_at_least_10_percent": reduction, "complete": len(genuine) == 16 and len(defined) == 16 and len(different) == 48}


def gate_c(errors: list[dict]) -> dict:
    genuine = [row for row in errors if row.get("external") is True and row.get("genuine") is True and row.get("quality") in QUALITIES and row.get("status") == "DEFINED"]
    families = {}
    for row in genuine:
        families.setdefault((row["family"], str(row["control"])), []).append(float(row["absolute_error"]))
    medians = {f"{family}:{control}": _median(values) for (family, control), values in families.items()}
    codec = medians.get("codec:primary")
    controls = {key: value for key, value in medians.items() if key.startswith("wrong:") or key.startswith("phase:")}
    better = codec is not None and controls and all(value is not None and codec < value for value in controls.values())
    return {"state": "PASS" if better else "FAIL", "medians": medians, "codec_strictly_better_than_each_control": better}


def gate_d(errors: list[dict]) -> dict:
    genuine = [row for row in errors if row.get("external") is True and row.get("genuine") is True and row.get("quality") in QUALITIES]
    codec = _defined([row for row in genuine if row.get("family") == "codec"])
    empirical = _defined([row for row in genuine if row.get("family") == "empirical"])
    codec_median = _median([float(row["absolute_error"]) for row in codec])
    empirical_median = _median([float(row["absolute_error"]) for row in empirical])
    complete = len(codec) == 16 and len(empirical) == 16
    return {
        "state": "PASS" if complete else "FAIL",
        "codec_median_absolute_error": codec_median,
        "empirical_median_absolute_error": empirical_median,
        "empirical_more_accurate": empirical_median is not None and codec_median is not None and empirical_median < codec_median,
        "codec_more_accurate": empirical_median is not None and codec_median is not None and codec_median < empirical_median,
        "complete": complete,
    }


def gate_e(perturbations: list[dict]) -> dict:
    selected = [row for row in perturbations if row.get("external") is True and row.get("status") == "DEFINED" and row.get("representation") in {"B", "N_CAN"}]
    values = [float(row["absolute_perturbation"]) for row in selected]
    median = _median(values)
    changes = sum(bool(row.get("hypothetical_threshold_change")) for row in selected)
    expected = 64 + 32
    passed = len(selected) == expected and median is not None and median <= GATE_E_MEDIAN
    return {"state": "PASS" if passed else "FAIL", "count": len(selected), "expected": expected, "median_absolute_perturbation": median, "hypothetical_threshold_changes": changes, "limit": GATE_E_MEDIAN}
