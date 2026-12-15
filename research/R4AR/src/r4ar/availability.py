"""Input-level counterfactual availability.

The observed fingerprints are the grain-enabled arrays K_rG and K_pG.
A missing counterfactual is a grain-disabled base fingerprint.
Partial modes never receive the hidden base array and never compute its scores.
"""

from __future__ import annotations

import numpy as np

from r4a.metrics import (
    argmax_signed,
    assessment_label,
    attribute_pce,
    correlation_from_arrays,
    difference,
    discrepancy,
    pce_parts,
    peak_reselection,
)
from r4ar.protocol import PERMITTED_ARRAYS, THRESHOLDS

PARTIAL_FORBIDDEN = {
    "B": {
        "S_BB",
        "S_GB",
        "C_BB",
        "C_DB",
        "C_BD",
        "C_DD",
        "C_GB",
        "joint_ratio",
        "joint_magnitude_ratio",
        "k_pb",
        "p_component",
    },
    "C": {
        "S_BB",
        "S_BG",
        "C_BB",
        "C_DB",
        "C_BD",
        "C_DD",
        "C_BG",
        "joint_ratio",
        "joint_magnitude_ratio",
        "k_rb",
        "p_component",
    },
    "D": {
        "S_BB",
        "S_GB",
        "S_BG",
        "S_alternative",
        "delta",
        "C_BB",
        "C_DB",
        "C_BD",
        "C_DD",
        "C_GB",
        "C_BG",
        "joint_ratio",
        "joint_magnitude_ratio",
        "k_rb",
        "k_pb",
        "A_peak",
        "A_background",
    },
}


def select_permitted(mode: str, fixture: dict) -> dict:
    """Copy only the arrays registered for this mode. Hidden keys are not read."""
    allowed = PERMITTED_ARRAYS[mode]
    missing = [name for name in allowed if name not in fixture or fixture[name] is None]
    if missing:
        raise ValueError(f"mode {mode} is missing {missing}")
    return {name: np.array(fixture[name], dtype=np.float64, copy=True) for name in allowed}


def available_observation(mode: str, arrays: dict) -> dict:
    """Public availability-aware function. Extra arrays are rejected, not ignored."""
    if mode not in PERMITTED_ARRAYS:
        raise ValueError(mode)
    allowed = set(PERMITTED_ARRAYS[mode])
    extra = set(arrays) - allowed
    if extra:
        raise ValueError(f"inaccessible counterpart supplied to mode {mode}: {sorted(extra)}")
    missing = [name for name in PERMITTED_ARRAYS[mode] if name not in arrays or arrays[name] is None]
    if missing:
        raise ValueError(f"mode {mode} is missing {missing}")
    copied = {name: np.array(arrays[name], dtype=np.float64, copy=True) for name in PERMITTED_ARRAYS[mode]}
    if mode == "A":
        return full_information(copied["k_rg"], copied["k_pg"], copied["k_rb"], copied["k_pb"])
    if mode == "B":
        return _partial_reference(copied["k_rg"], copied["k_pg"], copied["k_rb"])
    if mode == "C":
        return _partial_probe(copied["k_rg"], copied["k_pg"], copied["k_pb"])
    return _observed_only(copied["k_rg"], copied["k_pg"])


def full_information(k_rg, k_pg, k_rb, k_pb) -> dict:
    """Full four-array evaluation. This function is not used by modes B, C, or D."""
    from r4a.metrics import decompose_arrays

    decomposed = decompose_arrays(k_rb, k_rg, k_pb, k_pg)
    surfaces = decomposed["surfaces"]
    hgg_y, hgg_x = argmax_signed(surfaces["C_GG"])
    hbb_y, hbb_x = argmax_signed(surfaces["C_BB"])
    displacements = {
        "fixed_H0": (0, 0),
        "common_HGG": (hgg_y, hgg_x),
        "common_HBB": (hbb_y, hbb_x),
    }
    rows = []
    for setting, (y, x) in displacements.items():
        parts = {name: pce_parts(surface, y, x) for name, surface in surfaces.items()}
        rows.append(_full_row(setting, y, x, parts))
    gg_peak = pce_parts(surfaces["C_GG"], hgg_y, hgg_x)
    bb_peak_y, bb_peak_x = hbb_y, hbb_x
    bb_peak = pce_parts(surfaces["C_BB"], bb_peak_y, bb_peak_x)
    bb_at_gg = pce_parts(surfaces["C_BB"], hgg_y, hgg_x)
    gb_peak_y, gb_peak_x = argmax_signed(surfaces["C_GB"])
    bg_peak_y, bg_peak_x = argmax_signed(surfaces["C_BG"])
    rows.append({
        "score_setting": "ordinary_peak_search",
        "y": hgg_y,
        "x": hgg_x,
        "alternative_y": bb_peak_y,
        "alternative_x": bb_peak_x,
        "S_GG": gg_peak["S"],
        "S_BB": bb_peak["S"],
        "S_GB": pce_parts(surfaces["C_GB"], gb_peak_y, gb_peak_x)["S"],
        "S_BG": pce_parts(surfaces["C_BG"], bg_peak_y, bg_peak_x)["S"],
        "S_alternative": bb_peak["S"],
        "delta": _subtract(gg_peak["S"], bb_peak["S"]),
        "defined": gg_peak["defined"] and bb_peak["defined"],
        "observable_correlation_change": None,
        "shift_y": gg_peak["shift_y"],
        "shift_x": gg_peak["shift_x"],
        "shift_y_BB": bb_peak["shift_y"],
        "shift_x_BB": bb_peak["shift_x"],
        "shift_y_GB": pce_parts(surfaces["C_GB"], gb_peak_y, gb_peak_x)["shift_y"],
        "shift_x_GB": pce_parts(surfaces["C_GB"], gb_peak_y, gb_peak_x)["shift_x"],
        "shift_y_BG": pce_parts(surfaces["C_BG"], bg_peak_y, bg_peak_x)["shift_y"],
        "shift_x_BG": pce_parts(surfaces["C_BG"], bg_peak_y, bg_peak_x)["shift_x"],
    })
    components = {}
    for setting, (y, x) in {
        "H0": (0, 0),
        "HGG": (hgg_y, hgg_x),
        "HBB": (hbb_y, hbb_x),
    }.items():
        values = {
            "b": float(surfaces["C_BB"][y, x]),
            "r": float(surfaces["C_DB"][y, x]),
            "p_component": float(surfaces["C_BD"][y, x]),
            "j": float(surfaces["C_DD"][y, x]),
            "g": float(surfaces["C_GG"][y, x]),
        }
        values["sum"] = values["b"] + values["r"] + values["p_component"] + values["j"]
        values["identity"] = discrepancy(np.asarray([values["sum"]]), np.asarray([values["g"]]))
        components[setting] = values
    identities = {name: item["passed"] for name, item in decomposed["identities"].items()}
    identity_detail = {name: item for name, item in decomposed["identities"].items()}
    attributions = {}
    for setting in ("fixed_H0", "common_HGG"):
        row = next(item for item in rows if item["score_setting"] == setting)
        attributions[setting] = attribute_pce(row["p_BB"], row["Q_BB"], row["p_GG"], row["Q_GG"])
    reselection = peak_reselection(gg_peak["S"], bb_at_gg["S"], bb_peak["S"])
    return {
        "mode": "A",
        "kind": "FULL_INFORMATION",
        "alternative_name": "BB",
        "rows": rows,
        "components": components,
        "surface_identities": identities,
        "surface_identity_detail": identity_detail,
        "attribution": attributions,
        "reselection": reselection,
        "hgg_y": hgg_y,
        "hgg_x": hgg_x,
        "hbb_y": hbb_y,
        "hbb_x": hbb_x,
    }


def partial_assessment(observed, alternative, threshold: float) -> str:
    if observed is None or alternative is None:
        return "UNDEFINED_PARTIAL_SCORE"
    observed_hit = observed >= threshold
    alternative_hit = alternative >= threshold
    if observed_hit and not alternative_hit:
        return "PARTIAL_DECODER_DEPENDENT_CROSSING"
    if alternative_hit and not observed_hit:
        return "PARTIAL_DECODER_ASSOCIATED_SUPPRESSION"
    if observed_hit and alternative_hit:
        return "PARTIAL_CROSSING_PERSISTS"
    return "PARTIAL_NO_REGISTERED_CROSSING"


def labels_for_result(result: dict) -> list[dict]:
    output = []
    for row in result["rows"]:
        for threshold in THRESHOLDS:
            if result["mode"] == "D":
                label = "INSUFFICIENT_COUNTERFACTUAL_EVIDENCE"
            elif result["mode"] == "A":
                label = assessment_label(row.get("S_BB"), row.get("S_GG"), row.get("S_GB"), row.get("S_BG"), threshold, "A")["label"]
            else:
                label = partial_assessment(row.get("S_GG"), row.get("S_alternative"), threshold)
            output.append({
                "score_setting": row["score_setting"],
                "threshold": threshold,
                "label": label,
                "S_GG": row.get("S_GG"),
                "S_alternative": row.get("S_alternative"),
            })
    return output


def assert_public_partial_has_no_hidden_fields(result: dict) -> None:
    if result["mode"] not in PARTIAL_FORBIDDEN:
        return
    found = _keys(result)
    leaked = sorted(found & PARTIAL_FORBIDDEN[result["mode"]])
    if leaked:
        raise AssertionError(f"mode {result['mode']} exposed {leaked}")


def _partial_reference(k_rg, k_pg, k_rb) -> dict:
    observed = correlation_from_arrays(k_rg, k_pg)
    alternative = correlation_from_arrays(k_rb, k_pg)
    change = correlation_from_arrays(difference(k_rg, k_rb), k_pg)
    return _package_partial("B", "BG", observed, alternative, change)


def _partial_probe(k_rg, k_pg, k_pb) -> dict:
    observed = correlation_from_arrays(k_rg, k_pg)
    alternative = correlation_from_arrays(k_rg, k_pb)
    change = correlation_from_arrays(k_rg, difference(k_pg, k_pb))
    return _package_partial("C", "GB", observed, alternative, change)


def _package_partial(mode: str, alternative_name: str, observed, alternative, change) -> dict:
    identity = discrepancy(observed - alternative, change)
    observed_h0, observed_peak, observed_y, observed_x = _score_surface(observed)
    alternative_h0, alternative_peak, alternative_y, alternative_x = _score_surface(alternative)
    alternative_at_observed_peak = pce_parts(alternative, observed_y, observed_x)
    observed_at_peak = pce_parts(observed, observed_y, observed_x)
    rows = [
        _partial_row("fixed_H0", observed_h0, alternative_h0, 0, 0, 0, 0, change[0, 0]),
        _partial_row(
            "common_HGG",
            observed_at_peak,
            alternative_at_observed_peak,
            observed_y,
            observed_x,
            observed_y,
            observed_x,
            change[observed_y, observed_x],
        ),
        _partial_row(
            "ordinary_peak_search",
            observed_peak,
            alternative_peak,
            observed_y,
            observed_x,
            alternative_y,
            alternative_x,
            None,
        ),
    ]
    attribution = {
        "H0": attribute_pce(alternative_h0["p"], alternative_h0["Q"], observed_h0["p"], observed_h0["Q"]),
        "HGG": attribute_pce(
            alternative_at_observed_peak["p"],
            alternative_at_observed_peak["Q"],
            observed_at_peak["p"],
            observed_at_peak["Q"],
        ),
    }
    reselection = peak_reselection(observed_peak["S"], alternative_at_observed_peak["S"], alternative_peak["S"])
    result = {
        "mode": mode,
        "kind": "PARTIAL_DECODER_INTERVENTION",
        "alternative_name": alternative_name,
        "rows": rows,
        "attribution": {
            name: {
                "defined": item["defined"],
                "delta_S": item["delta_S"],
                "A_peak": item["A_peak"],
                "A_background": item["A_background"],
                "identity_passed": None if item["identity"] is None else item["identity"]["passed"],
                "identity_max_abs": None if item["identity"] is None else item["identity"]["max_abs"],
            }
            for name, item in attribution.items()
        },
        "reselection": {
            "defined": reselection["defined"],
            "delta_peak_search": reselection["delta_peak_search"],
            "fixed_observed_location_change": reselection["fixed_observed_location_change"],
            "alternative_peak_reselection_term": reselection["base_peak_reselection_term"],
            "identity_passed": None if reselection["identity"] is None else reselection["identity"]["passed"],
            "identity_max_abs": None if reselection["identity"] is None else reselection["identity"]["max_abs"],
        },
        "partial_surface_identity_passed": identity["passed"],
        "partial_surface_identity_max_abs": identity["max_abs"],
        "partial_surface_identity_failing_cells": identity["failing_cells"],
    }
    assert_public_partial_has_no_hidden_fields(result)
    return result


def _observed_only(k_rg, k_pg) -> dict:
    observed = correlation_from_arrays(k_rg, k_pg)
    observed_h0, observed_peak, observed_y, observed_x = _score_surface(observed)
    observed_at_peak = pce_parts(observed, observed_y, observed_x)
    rows = []
    for setting, part, y, x in (
        ("fixed_H0", observed_h0, 0, 0),
        ("common_HGG", observed_at_peak, observed_y, observed_x),
        ("ordinary_peak_search", observed_peak, observed_y, observed_x),
    ):
        rows.append({
            "score_setting": setting,
            "y": y,
            "x": x,
            "S_GG": part["S"],
            "defined": part["defined"],
        })
    result = {
        "mode": "D",
        "kind": "INSUFFICIENT_COUNTERFACTUAL_EVIDENCE",
        "alternative_name": "",
        "rows": rows,
        "decoder_effect": None,
    }
    assert_public_partial_has_no_hidden_fields(result)
    return result


def _score_surface(surface: np.ndarray):
    origin = pce_parts(surface, 0, 0)
    y, x = argmax_signed(surface)
    peak = pce_parts(surface, y, x)
    return origin, peak, y, x


def _partial_row(setting, observed, alternative, y, x, alternative_y, alternative_x, change) -> dict:
    return {
        "score_setting": setting,
        "y": y,
        "x": x,
        "alternative_y": alternative_y,
        "alternative_x": alternative_x,
        "S_GG": observed["S"],
        "S_alternative": alternative["S"],
        "delta": _subtract(observed["S"], alternative["S"]),
        "defined": bool(observed["defined"] and alternative["defined"]),
        "observable_correlation_change": None if change is None else float(change),
    }


def _full_row(setting: str, y: int, x: int, parts: dict) -> dict:
    scores = {name: parts[name]["S"] for name in parts}
    return {
        "score_setting": setting,
        "y": y,
        "x": x,
        "alternative_y": y,
        "alternative_x": x,
        "S_GG": scores["C_GG"],
        "S_BB": scores["C_BB"],
        "S_GB": scores["C_GB"],
        "S_BG": scores["C_BG"],
        "S_alternative": scores["C_BB"],
        "delta": _subtract(scores["C_GG"], scores["C_BB"]),
        "defined": all(parts[name]["defined"] for name in ("C_GG", "C_BB", "C_GB", "C_BG")),
        "observable_correlation_change": None,
        "p_GG": parts["C_GG"]["p"],
        "Q_GG": parts["C_GG"]["Q"],
        "p_BB": parts["C_BB"]["p"],
        "Q_BB": parts["C_BB"]["Q"],
        "p_GB": parts["C_GB"]["p"],
        "Q_GB": parts["C_GB"]["Q"],
        "p_BG": parts["C_BG"]["p"],
        "Q_BG": parts["C_BG"]["Q"],
    }


def _subtract(left, right):
    if left is None or right is None:
        return None
    return float(left - right)


def _keys(value) -> set[str]:
    found = set()
    if isinstance(value, dict):
        for key, item in value.items():
            found.add(str(key))
            found |= _keys(item)
    elif isinstance(value, list):
        for item in value:
            found |= _keys(item)
    return found
