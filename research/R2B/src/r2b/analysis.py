"""Score matrices, qualification, factorial contrasts, and decision labels.

Ranking uses the other references for the same probe. The full matrix still
contains 4 genuine and 12 different-device cells. An exact numerical tie is not
a unique rank-one. Undefined scores stay undefined and block qualification.
"""

from __future__ import annotations

import numpy as np

from .rules import (
    DEVICES,
    EVALUATION,
    EVAL_DIFFERENT_CELLS,
    EVAL_GENUINE_CELLS,
    EVAL_IMPOSTORS_PER_PROBE,
    FULL_DIFFERENT_CELLS,
    FULL_GENUINE_CELLS,
    FULL_IMPOSTORS_PER_PROBE,
    QUALIFY_PCE,
    QUALIFY_RATIO,
    THRESHOLDS,
)


def _finite(value) -> bool:
    return value is not None and bool(np.isfinite(value))


def complete_rank(genuine, impostors) -> dict:
    usable = [float(value) for value in impostors if _finite(value)]
    complete = len(impostors) > 0 and all(_finite(value) for value in impostors)
    if not _finite(genuine):
        return {
            "genuine_score": None,
            "max_impostor": max(usable) if usable else None,
            "margin": None,
            "rank": None,
            "ranked_first": False,
            "tie": None,
            "defined": False,
            "complete": complete,
        }
    genuine = float(genuine)
    greater = sum(value > genuine for value in usable)
    tie = any(value == genuine for value in usable)
    maximum = max(usable) if usable else None
    margin = None if maximum is None else genuine - maximum
    return {
        "genuine_score": genuine,
        "max_impostor": maximum,
        "margin": margin,
        "rank": greater + 1,
        "ranked_first": bool(complete and greater == 0 and not tie),
        "tie": tie,
        "defined": True,
        "complete": complete,
    }


def qualifies(rank_row: dict) -> bool:
    if not rank_row["defined"] or not rank_row["complete"] or not rank_row["ranked_first"]:
        return False
    largest = rank_row["max_impostor"]
    genuine = rank_row["genuine_score"]
    if largest is None or genuine is None:
        return False
    return bool(genuine >= QUALIFY_PCE and genuine >= QUALIFY_RATIO * max(1.0, float(largest)))


def factorial(bb, gb, bg, gg) -> dict:
    def defined(*values):
        return all(_finite(value) for value in values)

    row = {"BB": bb, "GB": gb, "BG": bg, "GG": gg, "bg_minus_bb": None, "gb_minus_bb": None, "gg_minus_bb": None, "interaction": None, "defined": False}
    if defined(bb, bg):
        row["bg_minus_bb"] = float(bg) - float(bb)
    if defined(bb, gb):
        row["gb_minus_bb"] = float(gb) - float(bb)
    if defined(bb, gg):
        row["gg_minus_bb"] = float(gg) - float(bb)
    if defined(bb, gb, bg, gg):
        row["interaction"] = float(gg) - float(gb) - float(bg) + float(bb)
        row["defined"] = True
    return row


def decision_label(native_qualified: bool, bb_qualified: bool, gg_ranked_first: bool, bb_margin, gg_margin, bb_genuine, gg_genuine, gg_different_crosses_100: bool, impostor_overtakes_or_ties: bool) -> dict:
    """Frozen labels. The primary class does not replace the boolean flags."""
    margin_decreased = _finite(bb_margin) and _finite(gg_margin) and float(gg_margin) < float(bb_margin)
    genuine_decreased = _finite(bb_genuine) and _finite(gg_genuine) and float(gg_genuine) < float(bb_genuine)
    reduces = bool(bb_qualified and ((not gg_ranked_first) or margin_decreased or genuine_decreased or gg_different_crosses_100))
    preserves = bool(bb_qualified and gg_ranked_first and not margin_decreased and not genuine_decreased and not gg_different_crosses_100)
    lost = bool(native_qualified and not bb_qualified)
    high_without = bool((not native_qualified) and (not bb_qualified) and gg_different_crosses_100)
    weak = bool((not native_qualified) and (not bb_qualified) and not gg_different_crosses_100)
    if reduces:
        primary = "bb_available_but_gg_reduces_discrimination"
    elif preserves:
        primary = "bb_available_and_gg_preserves_discrimination"
    elif lost:
        primary = "native_evidence_available_but_lost_during_encoding"
    elif high_without:
        primary = "gg_introduces_high_different_device_scores_without_interpretable_original_decision"
    elif weak:
        primary = "native_evidence_already_weak"
    else:
        primary = "native_and_bb_evidence_available"
    return {
        "primary_class": primary,
        "native_qualified": bool(native_qualified),
        "bb_qualified": bool(bb_qualified),
        "native_and_bb_available": bool(native_qualified and bb_qualified),
        "gg_reduces_discrimination": reduces,
        "gg_preserves_discrimination": preserves,
        "gg_high_different_without_interpretable_original_decision": high_without,
        "strict_decision_degradation_witness": bool(bb_qualified and impostor_overtakes_or_ties),
    }


def threshold_flags(score) -> dict:
    if not _finite(score):
        return {f"cross_{threshold}": None for threshold in THRESHOLDS}
    return {f"cross_{threshold}": bool(float(score) >= threshold) for threshold in THRESHOLDS}


def matrix_denominators(cohort: str) -> dict:
    if cohort == "full":
        return {"genuine_cells": FULL_GENUINE_CELLS, "different_cells": FULL_DIFFERENT_CELLS, "impostors_per_probe": FULL_IMPOSTORS_PER_PROBE}
    if cohort == "eval":
        return {"genuine_cells": EVAL_GENUINE_CELLS, "different_cells": EVAL_DIFFERENT_CELLS, "impostors_per_probe": EVAL_IMPOSTORS_PER_PROBE}
    raise ValueError(cohort)


def _pce():
    from .prnu_local import _paths

    _paths()
    import pce_scores

    return pce_scores


def score_pair(left: np.ndarray, right: np.ndarray, with_upstream: bool) -> dict:
    left_copy = np.array(left, copy=True)
    right_copy = np.array(right, copy=True)
    row = _pce().score_pair(left, right, with_upstream=with_upstream)
    if not np.array_equal(left, left_copy) or not np.array_equal(right, right_copy):
        raise RuntimeError("scoring mutated a fingerprint")
    return row


def score_matrix(fingerprints: dict[str, np.ndarray], devices: tuple[str, ...] = DEVICES, with_upstream: bool = True) -> list[dict]:
    cells = {}
    for ref in devices:
        for probe in devices:
            cells[(ref, probe)] = score_pair(fingerprints[ref], fingerprints[probe], with_upstream)
    rows = []
    cohort = "full" if tuple(devices) == tuple(DEVICES) else "eval"
    denominators = matrix_denominators("full" if cohort == "full" else "eval")
    for probe in devices:
        fixed_rank = complete_rank(cells[(probe, probe)]["pce_fixed"], [cells[(ref, probe)]["pce_fixed"] for ref in devices if ref != probe])
        peak_rank = complete_rank(cells[(probe, probe)]["pce_peak"], [cells[(ref, probe)]["pce_peak"] for ref in devices if ref != probe])
        fixed_ok = qualifies(fixed_rank)
        peak_ok = qualifies(peak_rank)
        for ref in devices:
            cell = cells[(ref, probe)]
            rows.append({
                "ref_device": ref,
                "probe_device": probe,
                "relation": "genuine" if ref == probe else "different",
                "cohort": cohort,
                "ncc": cell["ncc"],
                "pce_fixed": cell["pce_fixed"],
                "pce_peak": cell["pce_peak"],
                "pce_upstream": cell["pce_upstream"],
                "shift_y": cell["shift_y"],
                "shift_x": cell["shift_x"],
                "surface_y": cell["peak_y"],
                "surface_x": cell["peak_x"],
                "norm_ref": float(np.linalg.norm(np.asarray(fingerprints[ref], dtype=np.float64))),
                "norm_probe": float(np.linalg.norm(np.asarray(fingerprints[probe], dtype=np.float64))),
                "fixed_genuine": fixed_rank["genuine_score"],
                "fixed_max_impostor": fixed_rank["max_impostor"],
                "fixed_margin": fixed_rank["margin"],
                "fixed_rank": fixed_rank["rank"],
                "fixed_ranked_first": fixed_rank["ranked_first"],
                "fixed_tie": fixed_rank["tie"],
                "fixed_qualified": fixed_ok,
                "peak_genuine": peak_rank["genuine_score"],
                "peak_max_impostor": peak_rank["max_impostor"],
                "peak_margin": peak_rank["margin"],
                "peak_rank": peak_rank["rank"],
                "peak_ranked_first": peak_rank["ranked_first"],
                "peak_tie": peak_rank["tie"],
                "peak_qualified": peak_ok,
                **{f"denominator_{key}": value for key, value in denominators.items()},
            })
    expected_genuine = sum(1 for row in rows if row["relation"] == "genuine")
    expected_different = sum(1 for row in rows if row["relation"] == "different")
    if expected_genuine != denominators["genuine_cells"] or expected_different != denominators["different_cells"]:
        raise RuntimeError("matrix denominator mismatch")
    return rows


def eval_devices() -> tuple[str, ...]:
    return EVALUATION


def save_surface(left: np.ndarray, right: np.ndarray, path) -> None:
    surface = _pce().correlation_surface(np.asarray(left), np.asarray(right))
    np.save(path, surface.astype(np.float32))


def frame_scores(reference: np.ndarray, probes: np.ndarray) -> list[dict]:
    from .prnu_local import _paths

    _paths()
    import scoring as r2a_scoring

    surfaces = r2a_scoring.surfaces_one_to_many(reference, probes)
    summary = r2a_scoring.summarize_surfaces(surfaces)
    ncc = r2a_scoring.ncc_one_to_many(reference, probes)
    rows = []
    for index in range(probes.shape[0]):
        rows.append({
            "ncc": ncc[index],
            "pce_fixed": float(summary["pce_fixed"][index]) if summary["defined_fixed"][index] else None,
            "pce_peak": float(summary["pce_peak"][index]) if summary["defined_peak"][index] else None,
            "shift_y": int(summary["shift_y"][index]),
            "shift_x": int(summary["shift_x"][index]),
        })
    return rows
