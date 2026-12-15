"""CFEA scoring for the registered spatial and delivery conditions."""

from __future__ import annotations

from collections import Counter

import numpy as np

from r4b.common import ARRAYS, R3A, RESULTS, ROOT, log, read_csv, write_csv, write_json, write_union
from r4b.protocol import ATOL, CONDITIONS, DEVICES, EVALUATION_DEVICES, THRESHOLDS


def persistence_label(full_delta, delivery_delta) -> str:
    """Pre-registered magnitude comparison. It is not a calibrated decision threshold."""
    if full_delta is None or delivery_delta is None:
        return "UNDEFINED"
    if abs(delivery_delta) <= ATOL:
        return "ZERO_DELIVERY_DELTA"
    if full_delta * delivery_delta < 0:
        return "SIGN_CHANGE"
    if abs(delivery_delta) < abs(full_delta):
        return "ATTENUATED"
    return "PERSISTS_NOT_SMALLER"


def score_all() -> dict:
    manifest = read_csv(RESULTS / "fingerprint_manifest.csv")
    paths = {
        (row["condition"], row["recording_id"], row["representation"]): ROOT / row["relative_path"]
        for row in manifest
    }
    meta = {}
    for row in manifest:
        meta[row["recording_id"]] = row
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

    score_rows = []
    component_rows = []
    attribution_rows = []
    reselection_rows = []
    availability_rows = []
    label_rows = []
    matrices = {}
    identity_failures = []
    for condition in CONDITIONS:
        for pair_name, left_rep, right_rep in (("BB", "B", "B"), ("GB", "G", "B"), ("BG", "B", "G"), ("GG", "G", "G"), ("NN", "N", "N"), ("E0E0", "E0", "E0")):
            grid = np.full((len(DEVICES), len(DEVICES)), np.nan)
            matrices[f"{condition}_{pair_name}"] = grid
        for ref_index, reference in enumerate(DEVICES):
            for probe_index, probe in enumerate(DEVICES):
                ref_id = f"{reference}_R1"
                probe_id = f"{probe}_P1"
                relation = relation_fields(reference, probe, reference[:3], probe[:3])
                scope = "evaluation_only" if reference in EVALUATION_DEVICES and probe in EVALUATION_DEVICES else "includes_development"
                base = {
                    "condition": condition,
                    "reference_device": reference,
                    "probe_device": probe,
                    "reference_recording": ref_id,
                    "probe_recording": probe_id,
                    "matrix_scope": scope,
                    **relation,
                }
                for pair_name, left_rep, right_rep in (("NN", "N", "N"), ("E0E0", "E0", "E0")):
                    left, right = load(condition, ref_id, left_rep), load(condition, probe_id, right_rep)
                    if left is None or right is None or left.shape != right.shape:
                        continue
                    from r4a.metrics import pce_parts, correlation_from_arrays, argmax_signed

                    surface = correlation_from_arrays(left, right)
                    origin = pce_parts(surface, 0, 0)
                    y_peak, x_peak = argmax_signed(surface)
                    peak = pce_parts(surface, y_peak, x_peak)
                    matrices[f"{condition}_{pair_name}"][ref_index, probe_index] = origin["S"] if origin["S"] is not None else np.nan
                    score_rows.append({
                        **base,
                        "pair": pair_name,
                        "score_setting": "fixed_H0",
                        "ncc": zero_lag_ncc(left, right),
                        "pce": origin["S"],
                        "defined": origin["defined"],
                        "shift_y": 0,
                        "shift_x": 0,
                    })
                    score_rows.append({
                        **base,
                        "pair": pair_name,
                        "score_setting": "ordinary_peak_search",
                        "ncc": None,
                        "pce": peak["S"],
                        "defined": peak["defined"],
                        "shift_y": peak["shift_y"],
                        "shift_x": peak["shift_x"],
                    })
                arrays = {
                    "k_rb": load(condition, ref_id, "B"),
                    "k_rg": load(condition, ref_id, "G"),
                    "k_pb": load(condition, probe_id, "B"),
                    "k_pg": load(condition, probe_id, "G"),
                }
                if any(value is None for value in arrays.values()) or len({value.shape for value in arrays.values()}) != 1:
                    continue
                modes = ("A", "D") if condition == "DELIVERY_CENTER" else ("A", "B", "C", "D")
                for mode in modes:
                    result = available_observation(mode, select_permitted(mode, arrays))
                    if mode == "A":
                        for name, item in result["surface_identity_detail"].items():
                            if not item["passed"]:
                                identity_failures.append({"condition": condition, "reference": reference, "probe": probe, "identity": name, "max_abs": item["max_abs"]})
                        _store_full(base, result, component_rows, attribution_rows, reselection_rows, score_rows, matrices, ref_index, probe_index)
                    scope_name = _scope(condition, mode)
                    for row in result["rows"]:
                        availability_rows.append({
                            **base,
                            "availability_mode": mode,
                            "availability_scope": scope_name,
                            "kind": result["kind"],
                            "score_setting": row["score_setting"],
                            "S_GG": row.get("S_GG"),
                            "S_BB": row.get("S_BB") if mode == "A" else None,
                            "S_GB": row.get("S_GB") if mode == "A" else None,
                            "S_BG": row.get("S_BG") if mode == "A" else None,
                            "S_alternative": row.get("S_alternative") if mode in {"A", "B", "C"} else None,
                            "delta": row.get("delta") if mode in {"A", "B", "C"} else None,
                            "defined": row.get("defined"),
                            "masking_is_not_a_prevalence_measurement": condition != "DELIVERY_CENTER" or mode == "D",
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
    contrasts = _contrasts(availability_rows, component_rows)
    for name, rows in contrasts.items():
        write_union(RESULTS / name, rows)
    _residual_agreement(manifest)
    _summaries(label_rows, availability_rows)
    write_json(RESULTS / "surface_identity_failures.json", {"failures": identity_failures})
    return {"identity_failures": identity_failures, "cells": len({(row["condition"], row["reference_device"], row["probe_device"]) for row in availability_rows})}


def _scope(condition: str, mode: str) -> str:
    if condition == "DELIVERY_CENTER" and mode == "A":
        return "laboratory_both_upstream_delivery_histories"
    if condition == "DELIVERY_CENTER" and mode == "D":
        return "observed_delivery_files_without_upstream_counterfactual"
    if mode == "A":
        return "both_base_counterfactuals_available"
    return "registered_input_mask_not_prevalence"


def _store_full(base, result, component_rows, attribution_rows, reselection_rows, score_rows, matrices, ref_index, probe_index) -> None:
    for row in result["rows"]:
        for pair, key in (("BB", "S_BB"), ("GB", "S_GB"), ("BG", "S_BG"), ("GG", "S_GG")):
            if row["score_setting"] == "fixed_H0" and row.get(key) is not None:
                matrices[f"{base['condition']}_{pair}"][ref_index, probe_index] = row[key]
            score_rows.append({
                **base,
                "pair": pair,
                "score_setting": row["score_setting"],
                "pce": row.get(key),
                "defined": row.get("defined"),
                "shift_y": row.get("shift_y") if pair == "GG" else row.get(f"shift_y_{pair}"),
                "shift_x": row.get("shift_x") if pair == "GG" else row.get(f"shift_x_{pair}"),
                "ncc": None,
            })
    for setting, values in result["components"].items():
        component_rows.append({
            **base,
            "coordinate": setting,
            "C_BB": values["b"],
            "C_DB": values["r"],
            "C_BD": values["p_component"],
            "C_DD": values["j"],
            "C_GG": values["g"],
            "identity_passed": values["identity"]["passed"],
            "identity_max_abs": values["identity"]["max_abs"],
        })
    for setting, item in result["attribution"].items():
        attribution_rows.append({
            **base,
            "score_setting": setting,
            "defined": item["defined"],
            "delta_S": item["delta_S"],
            "A_peak": item["A_peak"],
            "A_background": item["A_background"],
            "identity_passed": None if item["identity"] is None else item["identity"]["passed"],
        })
    reselection_rows.append({
        **base,
        "defined": result["reselection"]["defined"],
        "delta_peak_search": result["reselection"]["delta_peak_search"],
        "fixed_observed_location_change": result["reselection"]["fixed_observed_location_change"],
        "alternative_peak_reselection_term": result["reselection"]["base_peak_reselection_term"],
        "identity_passed": None if result["reselection"]["identity"] is None else result["reselection"]["identity"]["passed"],
    })


def _value(rows, **wanted):
    for row in rows:
        if all(row.get(key) == value for key, value in wanted.items()):
            return row
    return None


def _number(row, key):
    if row is None or row.get(key) in (None, ""):
        return None
    return float(row[key])


def _contrasts(availability, components) -> dict:
    full_rows = []
    spatial_rows = []
    delivery_rows = []
    fixed = [
        row for row in availability
        if row["availability_mode"] == "A" and row["score_setting"] == "fixed_H0" and row["matrix_scope"] == "evaluation_only" and row["relation"] != "genuine"
    ]
    keys = {(row["reference_device"], row["probe_device"]) for row in fixed}
    for reference, probe in sorted(keys):
        def row_for(condition, ref=reference, pr=probe):
            return _value(fixed, condition=condition, reference_device=ref, probe_device=pr)

        precrop = row_for("PRECROP_CENTER")
        center = row_for("FULL_CENTER")
        origin = row_for("FULL_COMMON_ORIGIN")
        half = row_for("FULL_CENTER_HALF")
        delivery = row_for("DELIVERY_CENTER")
        precrop_joint = _value(components, condition="PRECROP_CENTER", reference_device=reference, probe_device=probe, coordinate="H0")
        center_joint = _value(components, condition="FULL_CENTER", reference_device=reference, probe_device=probe, coordinate="H0")
        full_rows.append({
            "reference_device": reference,
            "probe_device": probe,
            "precrop_GG": _number(precrop, "S_GG"),
            "precrop_BB": _number(precrop, "S_BB"),
            "precrop_delta": _number(precrop, "delta"),
            "full_GG": _number(center, "S_GG"),
            "full_BB": _number(center, "S_BB"),
            "full_delta": _number(center, "delta"),
            "precrop_C_DD": _number(precrop_joint, "C_DD"),
            "full_C_DD": _number(center_joint, "C_DD"),
            "cells_are_not_independent_devices": True,
        })
        spatial_rows.append({
            "reference_device": reference,
            "probe_device": probe,
            "full_center_delta": _number(center, "delta"),
            "common_origin_delta": _number(origin, "delta"),
            "half_delta": _number(half, "delta"),
            "s1_versus_s2_changes_content_and_coordinates": True,
            "half_absolute_pce_is_not_compared_as_equal_support": True,
        })
        full_delta = _number(center, "delta")
        delivery_delta = _number(delivery, "delta")
        delivery_rows.append({
            "reference_device": reference,
            "probe_device": probe,
            "full_center_delta": full_delta,
            "delivery_delta": delivery_delta,
            "ratio_delivery_over_full": None if full_delta in (None, 0.0) else delivery_delta / full_delta,
            "persistence": persistence_label(full_delta, delivery_delta),
            "label": "UPSTREAM_DECODER_ASSOCIATED_DELIVERY_CHANGE",
            "file_only_counterfactual": "INSUFFICIENT_COUNTERFACTUAL_EVIDENCE",
        })
    return {
        "full_resolution_paired_contrasts.csv": full_rows,
        "spatial_support_paired_contrasts.csv": spatial_rows,
        "delivery_persistence_results.csv": delivery_rows,
    }


def _residual_agreement(manifest) -> None:
    from pce_scores import zero_lag_ncc

    recordings = sorted({row["recording_id"] for row in manifest})
    meta = {row["recording_id"]: row for row in manifest}
    rows = []
    for condition in CONDITIONS:
        means = {}
        for recording in recordings:
            base = ARRAYS / "w2" / f"{condition}__{recording}__B.npy"
            grain = ARRAYS / "w2" / f"{condition}__{recording}__G.npy"
            if condition == "PRECROP_CENTER":
                rep_b = "B" if meta[recording]["role"] == "P1" else "B"
                base = R3A / "arrays" / "w2" / f"{recording}_B.npy"
                grain = R3A / "arrays" / "w2" / f"{recording}_G.npy"
                rep_b = rep_b
            if not base.exists() or not grain.exists():
                continue
            difference = np.load(grain, mmap_mode="r").astype(np.float64) - np.load(base, mmap_mode="r").astype(np.float64)
            means[recording] = difference.mean(axis=0)
        names = [name for name in recordings if name in means and meta[name]["role"] == meta.get(name, {}).get("role")]
        for index, left in enumerate(names):
            for right in names[index + 1:]:
                if meta[left]["role"] != meta[right]["role"]:
                    continue
                rows.append({
                    "left_recording": left,
                    "right_recording": right,
                    "role": meta[left]["role"],
                    "condition": condition,
                    "same_model": meta[left]["model_id"] == meta[right]["model_id"],
                    "residual_change_ncc": zero_lag_ncc(means[left], means[right]),
                    "definition": "mean over frames of W2_G minus W2_B",
                })
    write_union(RESULTS / "residual_change_results.csv", rows)


def _summaries(labels, availability) -> None:
    device_rows = []
    probe_rows = []
    negative_rows = []
    fixed = [row for row in availability if row["availability_mode"] == "A" and row["score_setting"] == "fixed_H0"]
    for condition in CONDITIONS:
        for scope in ("evaluation_only", "includes_development"):
            subset = [row for row in fixed if row["condition"] == condition and row["matrix_scope"] == scope]
            for relation in ("genuine", "same_model_impostor", "different_model_impostor"):
                chosen = [row for row in subset if row["relation"] == relation]
                if scope == "includes_development" and relation != "genuine":
                    chosen = [row for row in subset if row["relation"] != "genuine"] if relation == "different_model_impostor" else chosen
                deltas = [float(row["delta"]) for row in chosen if row.get("delta") not in (None, "")]
                device_rows.append({
                    "condition": condition,
                    "matrix_scope": scope,
                    "relation": relation if not (scope == "includes_development" and relation == "different_model_impostor") else "different_device",
                    "n": len(chosen),
                    "median_GG_minus_BB": float(np.median(deltas)) if deltas else None,
                    "cells_are_not_independent_devices": True,
                })
        for threshold in THRESHOLDS:
            for relation in ("genuine", "same_model_impostor", "different_model_impostor"):
                chosen = [
                    row for row in labels
                    if row["condition"] == condition and row["matrix_scope"] == "evaluation_only"
                    and row["availability_mode"] == "A" and row["score_setting"] == "fixed_H0"
                    and row["relation"] == relation and str(row["threshold"]) == str(threshold)
                ]
                counts = Counter(row["label"] for row in chosen)
                negative_rows.append({
                    "condition": condition,
                    "relation": relation,
                    "threshold": threshold,
                    "n": len(chosen),
                    **{key: counts.get(key, 0) for key in (
                        "JOINT_DECODER_DEPENDENT_CROSSING",
                        "DECODER_DEPENDENT_CROSSING",
                        "BASE_PERSISTENT_CROSSING",
                        "DECODER_ASSOCIATED_SUPPRESSION",
                        "NO_REGISTERED_CROSSING",
                        "UNDEFINED_SCORE",
                    )},
                    "diagnostic_threshold_is_not_a_calibrated_fpr": True,
                })
        for probe in EVALUATION_DEVICES:
            for threshold in THRESHOLDS:
                chosen = [
                    row for row in labels
                    if row["condition"] == condition and row["probe_device"] == probe
                    and row["matrix_scope"] == "evaluation_only" and row["relation"] != "genuine"
                    and row["availability_mode"] == "A" and row["score_setting"] == "fixed_H0"
                    and str(row["threshold"]) == str(threshold)
                ]
                probe_rows.append({
                    "condition": condition,
                    "probe_device": probe,
                    "threshold": threshold,
                    "different_device_cells": len(chosen),
                    "joint_crossings": sum(row["label"] == "JOINT_DECODER_DEPENDENT_CROSSING" for row in chosen),
                    "decoder_dependent_crossings": sum(row["label"] in {"DECODER_DEPENDENT_CROSSING", "JOINT_DECODER_DEPENDENT_CROSSING"} for row in chosen),
                })
    write_csv(RESULTS / "device_level_summary.csv", device_rows)
    write_csv(RESULTS / "probe_level_summary.csv", probe_rows)
    write_union(RESULTS / "negative_evidence_results.csv", negative_rows)
