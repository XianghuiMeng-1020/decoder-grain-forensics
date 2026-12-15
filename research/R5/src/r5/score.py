"""Frozen CFEA scoring for the FloreView confirmation cohort."""

from __future__ import annotations

from collections import Counter

import numpy as np

from r4b.score import persistence_label
from r5.common import ARRAYS, RESULTS, log, read_csv, write_csv, write_json, write_union
from r5.protocol import ATOL, CONDITIONS, DEVICES, THRESHOLDS


def score_all(sources: list[dict]) -> dict:
    manifest = read_csv(RESULTS / "fingerprint_manifest.csv")
    from r5.common import ROOT
    paths = {(row["condition"], row["recording_id"], row["representation"]): ROOT / row["relative_path"] for row in manifest}
    cache = {}

    def load(condition, recording, rep):
        key = (condition, recording, rep)
        if key not in paths:
            return None
        if key not in cache:
            cache[key] = np.load(paths[key])
        return cache[key]

    from r4a.metrics import relation_fields
    from r4ar.availability import available_observation, labels_for_result, select_permitted
    from pce_scores import zero_lag_ncc

    devices = [row["key"] for row in DEVICES]
    models = {row["key"]: row["model"] for row in DEVICES}
    score_rows = []
    component_rows = []
    attribution_rows = []
    reselection_rows = []
    availability_rows = []
    label_rows = []
    matrices = {}
    identity_failures = []
    for condition in CONDITIONS:
        for pair_name in ("BB", "GB", "BG", "GG", "NN", "E0E0"):
            matrices[f"{condition}_{pair_name}"] = np.full((len(devices), len(devices)), np.nan)
        for ref_index, reference in enumerate(devices):
            for probe_index, probe in enumerate(devices):
                relation = relation_fields(reference, probe, models[reference], models[probe])
                base = {
                    "condition": condition,
                    "reference_device": reference,
                    "probe_device": probe,
                    "reference_recording": f"{reference}_R1",
                    "probe_recording": f"{probe}_P1",
                    "matrix_scope": "confirmation_cohort",
                    **relation,
                }
                for pair_name, left_rep, right_rep in (("NN", "N", "N"), ("E0E0", "E0", "E0")):
                    left, right = load(condition, f"{reference}_R1", left_rep), load(condition, f"{probe}_P1", right_rep)
                    if left is None or right is None or left.shape != right.shape:
                        continue
                    from r4a.metrics import argmax_signed, correlation_from_arrays, pce_parts
                    surface = correlation_from_arrays(left, right)
                    origin = pce_parts(surface, 0, 0)
                    y_peak, x_peak = argmax_signed(surface)
                    peak = pce_parts(surface, y_peak, x_peak)
                    matrices[f"{condition}_{pair_name}"][ref_index, probe_index] = origin["S"] if origin["S"] is not None else np.nan
                    score_rows.append({
                        **base, "pair": pair_name, "score_setting": "fixed_H0", "pce": origin["S"],
                        "ncc": float(zero_lag_ncc(left, right)), "defined": origin["defined"],
                        "shift_y": 0, "shift_x": 0,
                    })
                    score_rows.append({
                        **base, "pair": pair_name, "score_setting": "ordinary_peak_search", "pce": peak["S"],
                        "ncc": None, "defined": peak["defined"], "shift_y": peak["shift_y"], "shift_x": peak["shift_x"],
                    })
                arrays = {name: load(condition, recording, rep) for name, recording, rep in (
                    ("k_rb", f"{reference}_R1", "B"), ("k_rg", f"{reference}_R1", "G"),
                    ("k_pb", f"{probe}_P1", "B"), ("k_pg", f"{probe}_P1", "G"),
                )}
                if any(value is None for value in arrays.values()) or len({value.shape for value in arrays.values()}) != 1:
                    continue
                modes = ("A", "D") if condition == "DELIVERY_CENTER" else ("A", "B", "C", "D")
                for mode in modes:
                    result = available_observation(mode, select_permitted(mode, arrays))
                    if mode == "A":
                        for name, item in result["surface_identity_detail"].items():
                            if not item["passed"]:
                                identity_failures.append({"condition": condition, "reference": reference, "probe": probe, "identity": name, "max_abs": item["max_abs"]})
                        _store_full(base, result, component_rows, attribution_rows, reselection_rows, score_rows, matrices, ref_index, probe_index, arrays)
                    scope_name = _scope(condition, mode)
                    for row in result["rows"]:
                        availability_rows.append({
                            **base, "availability_mode": mode, "availability_scope": scope_name, "kind": result["kind"],
                            "score_setting": row["score_setting"], "S_GG": row.get("S_GG"),
                            "S_BB": row.get("S_BB") if mode == "A" else None,
                            "S_GB": row.get("S_GB") if mode == "A" else None,
                            "S_BG": row.get("S_BG") if mode == "A" else None,
                            "S_alternative": row.get("S_alternative") if mode in {"A", "B", "C"} else None,
                            "delta": row.get("delta") if mode in {"A", "B", "C"} else None,
                            "defined": row.get("defined"),
                            "masking_is_not_a_prevalence_measurement": True,
                        })
                    for label in labels_for_result(result):
                        label_rows.append({**base, "availability_mode": mode, "availability_scope": scope_name, **label})
        log(f"scored {condition}")
    write_union(RESULTS / "fingerprint_scores.csv", score_rows)
    write_union(RESULTS / "correlation_component_results.csv", component_rows)
    write_union(RESULTS / "pce_attribution_results.csv", attribution_rows)
    write_union(RESULTS / "peak_reselection_results.csv", reselection_rows)
    write_union(RESULTS / "availability_results.csv", availability_rows)
    write_union(RESULTS / "assessment_labels.csv", label_rows)
    np.savez_compressed(RESULTS / "complete_score_matrices.npz", **matrices)
    _boundaries(availability_rows, component_rows)
    _residual(manifest)
    _summaries(label_rows, availability_rows, component_rows)
    write_json(RESULTS / "surface_identity_failures.json", {"failures": identity_failures})
    return {"identity_failures": identity_failures}


def _scope(condition: str, mode: str) -> str:
    if condition == "DELIVERY_CENTER" and mode == "A":
        return "laboratory_both_upstream_delivery_histories"
    if condition == "DELIVERY_CENTER" and mode == "D":
        return "observed_delivery_files_without_upstream_counterfactual"
    if mode == "A":
        return "both_base_counterfactuals_available"
    return "registered_input_mask_not_prevalence"


def _store_full(base, result, component_rows, attribution_rows, reselection_rows, score_rows, matrices, ref_index, probe_index, arrays) -> None:
    from pce_scores import zero_lag_ncc
    ncc = {
        "BB": float(zero_lag_ncc(arrays["k_rb"], arrays["k_pb"])),
        "GB": float(zero_lag_ncc(arrays["k_rg"], arrays["k_pb"])),
        "BG": float(zero_lag_ncc(arrays["k_rb"], arrays["k_pg"])),
        "GG": float(zero_lag_ncc(arrays["k_rg"], arrays["k_pg"])),
    }
    for row in result["rows"]:
        for pair, key in (("BB", "S_BB"), ("GB", "S_GB"), ("BG", "S_BG"), ("GG", "S_GG")):
            if row["score_setting"] == "fixed_H0" and row.get(key) is not None:
                matrices[f"{base['condition']}_{pair}"][ref_index, probe_index] = row[key]
            if row["score_setting"] == "ordinary_peak_search":
                shift_y = row.get("shift_y") if pair == "GG" else row.get(f"shift_y_{pair}")
                shift_x = row.get("shift_x") if pair == "GG" else row.get(f"shift_x_{pair}")
            else:
                shift_y, shift_x = row.get("y"), row.get("x")
            score_rows.append({
                **base, "pair": pair, "score_setting": row["score_setting"], "pce": row.get(key),
                "ncc": ncc[pair] if row["score_setting"] == "fixed_H0" else None,
                "defined": row.get("defined"), "shift_y": shift_y, "shift_x": shift_x,
            })
    for setting, values in result["components"].items():
        cdd = float(values["j"])
        cgg = float(values["g"])
        magnitude = sum(abs(float(values[name])) for name in ("b", "r", "p_component", "j"))
        component_rows.append({
            **base, "coordinate": setting,
            "C_BB": values["b"], "C_DB": values["r"], "C_BD": values["p_component"], "C_DD": values["j"], "C_GG": values["g"],
            "signed_cdd_over_cgg": None if abs(cgg) <= ATOL else cdd / cgg,
            "bounded_abs_cdd_over_component_sum": None if magnitude <= ATOL else abs(cdd) / magnitude,
            "identity_passed": values["identity"]["passed"], "identity_max_abs": values["identity"]["max_abs"],
        })
    for setting, item in result["attribution"].items():
        attribution_rows.append({
            **base, "score_setting": setting, "defined": item["defined"], "delta_S": item["delta_S"],
            "A_peak": item["A_peak"], "A_background": item["A_background"],
            "identity_passed": None if item["identity"] is None else item["identity"]["passed"],
        })
    reselection_rows.append({
        **base, "defined": result["reselection"]["defined"],
        "delta_peak_search": result["reselection"]["delta_peak_search"],
        "fixed_observed_location_change": result["reselection"]["fixed_observed_location_change"],
        "alternative_peak_reselection_term": result["reselection"]["base_peak_reselection_term"],
        "identity_passed": None if result["reselection"]["identity"] is None else result["reselection"]["identity"]["passed"],
    })


def _boundaries(availability, components) -> None:
    selection = read_csv(RESULTS / "registered_source_selection.csv")
    geometry = {}
    for row in selection:
        geometry[row["device_key"]] = (int(row["displayed_width"]), int(row["displayed_height"]))
    fixed = [row for row in availability if row["availability_mode"] == "A" and row["score_setting"] == "fixed_H0" and row["relation"] != "genuine"]
    keys = sorted({(row["reference_device"], row["probe_device"]) for row in fixed})
    rows = []
    for reference, probe in keys:
        values = {}
        for condition in CONDITIONS:
            match = next((row for row in fixed if row["condition"] == condition and row["reference_device"] == reference and row["probe_device"] == probe), None)
            values[condition] = None if match is None or match.get("delta") in (None, "") else float(match["delta"])
        center = values["FULL_CENTER"]
        left_geo = geometry.get(reference)
        right_geo = geometry.get(probe)
        rows.append({
            "reference_device": reference,
            "probe_device": probe,
            "equal_displayed_geometry": None if left_geo is None or right_geo is None else left_geo == right_geo,
            "reference_displayed_width": None if left_geo is None else left_geo[0],
            "reference_displayed_height": None if left_geo is None else left_geo[1],
            "probe_displayed_width": None if right_geo is None else right_geo[0],
            "probe_displayed_height": None if right_geo is None else right_geo[1],
            "geometry_basis": "displayed_orientation",
            "full_center_delta": center,
            "common_origin_delta": values["FULL_COMMON_ORIGIN"],
            "half_delta": values["FULL_CENTER_HALF"],
            "delivery_delta": values["DELIVERY_CENTER"],
            "half_transition": persistence_label(center, values["FULL_CENTER_HALF"]),
            "delivery_transition": persistence_label(center, values["DELIVERY_CENTER"]),
            "half_absolute_pce_is_not_interchangeable_with_640": True,
            "s1_versus_s2_changes_content_and_coordinates": True,
            "file_only_counterfactual": "INSUFFICIENT_COUNTERFACTUAL_EVIDENCE",
            "cells_are_not_independent_devices": True,
        })
    write_csv(RESULTS / "processing_boundary_results.csv", rows)
    joint_rows = [row for row in components if row["coordinate"] == "H0"]
    write_json(RESULTS / "component_h0_pointer.json", {"rows": len(joint_rows)})


def _residual(manifest) -> None:
    from pce_scores import zero_lag_ncc

    roles = {row["recording_id"]: row["role"] for row in manifest}
    models = {row["recording_id"]: row["model_id"] for row in manifest}
    recordings = sorted(set(roles))
    rows = []
    for condition in CONDITIONS:
        means = {}
        for recording in recordings:
            base = ARRAYS / "residual_means" / f"{condition}__{recording}__B.npy"
            grain = ARRAYS / "residual_means" / f"{condition}__{recording}__G.npy"
            if base.exists() and grain.exists():
                means[recording] = np.load(grain).astype(np.float64) - np.load(base).astype(np.float64)
        names = [name for name in recordings if name in means]
        for index, left in enumerate(names):
            for right in names[index + 1:]:
                if roles[left] != roles[right]:
                    continue
                rows.append({
                    "left_recording": left, "right_recording": right, "role": roles[left], "condition": condition,
                    "same_model": models[left] == models[right],
                    "residual_change_ncc": float(zero_lag_ncc(means[left], means[right])),
                    "definition": "mean over frames of W2_G minus W2_B",
                })
    write_csv(RESULTS / "residual_change_results.csv", rows)


def _summaries(labels, availability, components) -> None:
    fixed = [row for row in availability if row["availability_mode"] == "A" and row["score_setting"] == "fixed_H0"]
    device_rows = []
    negative_rows = []
    same_rows = []
    for condition in CONDITIONS:
        subset = [row for row in fixed if row["condition"] == condition]
        for device in [item["key"] for item in DEVICES]:
            genuine = [row for row in subset if row["reference_device"] == device and row["relation"] == "genuine"]
            as_reference = [row for row in subset if row["reference_device"] == device and row["relation"] != "genuine"]
            as_probe = [row for row in subset if row["probe_device"] == device and row["relation"] != "genuine"]
            device_rows.append({
                "condition": condition,
                "device_key": device,
                "genuine_cells": len(genuine),
                "genuine_delta": _median_of(genuine, "delta"),
                "genuine_GG": _median_of(genuine, "S_GG"),
                "genuine_BB": _median_of(genuine, "S_BB"),
                "different_device_cells_as_reference": len(as_reference),
                "median_delta_as_reference": _median_of(as_reference, "delta"),
                "different_device_cells_as_probe": len(as_probe),
                "median_delta_as_probe": _median_of(as_probe, "delta"),
                "cells_are_not_independent_devices": True,
            })
        for threshold in THRESHOLDS:
            for relation in ("genuine", "same_model_impostor", "different_model_impostor"):
                chosen = [
                    row for row in labels
                    if row["condition"] == condition and row["availability_mode"] == "A" and row["score_setting"] == "fixed_H0"
                    and row["relation"] == relation and str(row["threshold"]) == str(threshold)
                ]
                counts = Counter(row["label"] for row in chosen)
                negative_rows.append({
                    "condition": condition, "relation": relation, "threshold": threshold, "n": len(chosen),
                    **{key: counts.get(key, 0) for key in (
                        "JOINT_DECODER_DEPENDENT_CROSSING", "DECODER_DEPENDENT_CROSSING", "BASE_PERSISTENT_CROSSING",
                        "DECODER_ASSOCIATED_SUPPRESSION", "NO_REGISTERED_CROSSING", "UNDEFINED_SCORE", "INSUFFICIENT_COUNTERFACTUAL_EVIDENCE",
                    )},
                    "diagnostic_threshold_is_not_a_calibrated_fpr": True,
                })
                same_rows.append({
                    "condition": condition, "relation": relation, "threshold": threshold, "n": len(chosen),
                    "joint": counts.get("JOINT_DECODER_DEPENDENT_CROSSING", 0),
                    "no_registered_crossing": counts.get("NO_REGISTERED_CROSSING", 0),
                })
    probe_rows = []
    for condition in CONDITIONS:
        probes = sorted({row["probe_device"] for row in fixed if row["condition"] == condition})
        for probe in probes:
            for threshold in THRESHOLDS:
                chosen = [
                    row for row in labels
                    if row["condition"] == condition and row["probe_device"] == probe and row["relation"] != "genuine"
                    and row["availability_mode"] == "A" and row["score_setting"] == "fixed_H0" and str(row["threshold"]) == str(threshold)
                ]
                counts = Counter(row["label"] for row in chosen)
                probe_rows.append({
                    "condition": condition, "probe_device": probe, "threshold": threshold,
                    "different_device_cells": len(chosen),
                    "joint_crossings": counts.get("JOINT_DECODER_DEPENDENT_CROSSING", 0),
                    "decoder_dependent_crossings": counts.get("DECODER_DEPENDENT_CROSSING", 0),
                })
    write_union(RESULTS / "device_level_summary.csv", device_rows)
    write_csv(RESULTS / "probe_level_summary.csv", probe_rows)
    write_csv(RESULTS / "same_model_different_model_summary.csv", same_rows)
    _hypotheses(fixed, components, negative_rows)


def _hypotheses(fixed, components, negative_rows) -> None:
    def deltas(condition, relation=None):
        rows = [row for row in fixed if row["condition"] == condition and row["relation"] != "genuine"]
        if relation is not None:
            rows = [row for row in rows if row["relation"] == relation]
        return [float(row["delta"]) for row in rows if row.get("delta") not in (None, "")]

    def crossing(condition, relation, threshold=100):
        match = next((row for row in negative_rows if row["condition"] == condition and row["relation"] == relation and int(row["threshold"]) == threshold), None)
        return None if match is None else {"n": match["n"], "joint": match["JOINT_DECODER_DEPENDENT_CROSSING"]}

    high = []
    for row in components:
        if row["coordinate"] != "H0":
            continue
        score = next((item for item in fixed if item["condition"] == row["condition"] and item["reference_device"] == row["reference_device"] and item["probe_device"] == row["probe_device"] and item["relation"] != "genuine"), None)
        if score is None or score.get("S_GG") in (None, "") or float(score["S_GG"]) < 100:
            continue
        parts = [abs(float(row[key])) for key in ("C_BB", "C_DB", "C_BD", "C_DD")]
        denom = sum(parts)
        cdd = float(row["C_DD"])
        cgg = float(row["C_GG"])
        high.append({
            "condition": row["condition"], "reference_device": row["reference_device"], "probe_device": row["probe_device"],
            "signed_cdd_over_cgg": None if abs(cgg) <= ATOL else cdd / cgg,
            "bounded_abs_cdd_over_component_sum": None if denom <= ATOL else abs(cdd) / denom,
        })
    payload = {
        "H1_external_decoder_associated_evidence": {
            condition: {
                "different_device_delta_median": float(np.median(deltas(condition))) if deltas(condition) else None,
                "positive_deltas": sum(value > 0 for value in deltas(condition)),
                "n": len(deltas(condition)),
                "same_model_delta_median": float(np.median(deltas(condition, "same_model_impostor"))) if deltas(condition, "same_model_impostor") else None,
                "same_model_n": len(deltas(condition, "same_model_impostor")),
                "different_model_delta_median": float(np.median(deltas(condition, "different_model_impostor"))) if deltas(condition, "different_model_impostor") else None,
                "different_model_n": len(deltas(condition, "different_model_impostor")),
                "joint_at_100": {relation: crossing(condition, relation) for relation in ("genuine", "same_model_impostor", "different_model_impostor")},
            }
            for condition in ("FULL_CENTER", "FULL_COMMON_ORIGIN")
        },
        "H2_dual_sided_dependence": {
            condition: {
                "median_GG": _median_score(fixed, condition, "S_GG"),
                "median_BB": _median_score(fixed, condition, "S_BB"),
                "median_GB": _median_score(fixed, condition, "S_GB"),
                "median_BG": _median_score(fixed, condition, "S_BG"),
            } for condition in CONDITIONS
        },
        "H3_joint_component_ratios_for_GG_at_least_100": high,
        "H4_processing_boundaries": "see processing_boundary_results.csv",
        "H5_availability": "modes A/B/C/D for direct AV1 and A/D for delivery; input-level masking tested separately",
        "cells_are_not_independent_devices": True,
        "thresholds_are_diagnostic": True,
        "cfea_is_not_claimed_as_a_better_classifier": True,
    }
    write_json(RESULTS / "confirmation_hypothesis_results.json", payload)


def _median_of(rows, key):
    values = [float(row[key]) for row in rows if row.get(key) not in (None, "")]
    return float(np.median(values)) if values else None


def _median_score(fixed, condition, key):
    values = [float(row[key]) for row in fixed if row["condition"] == condition and row["relation"] != "genuine" and row.get(key) not in (None, "")]
    return float(np.median(values)) if values else None
