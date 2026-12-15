"""Frozen PRNU, CFEA, and observed-only CCEV for SVT-D1."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np

from .common import (
    ARRAYS,
    CROP_H,
    CROP_W,
    DEVICES,
    FINGERPRINTS,
    HIGH_SCORE_PCE,
    KEEP_FRAMES,
    PCE_THRESHOLDS,
    PRNU_COMMIT,
    R5,
    R6A2,
    RESULTS,
    SUPPORTS,
    log,
    read_csv,
    sha256_file,
    write_csv,
    write_json,
)


def extract_fingerprints(sources: list[dict]) -> list[dict]:
    from r2b.color import yuv420p_to_rgb
    from r2b.prnu_local import process_sequence

    rows = []
    for source in sources:
        for condition in SUPPORTS:
            for rep, origin in (("B", "SVT-D1"), ("G", "SVT-D1"), ("N", "R5"), ("E0", "R5")):
                rows.append(_one_fingerprint(source, condition, rep, origin, yuv420p_to_rgb, process_sequence))
        log(f"fingerprints {source['recording_id']}")
    write_csv(RESULTS / "fingerprint_manifest.csv", rows)
    write_json(
        RESULTS / "prnu_identity.json",
        {"commit": PRNU_COMMIT, "wavelet": "db4", "levels": 4, "sigma": 5.0, "frames": KEEP_FRAMES, "weighting": "intensity", "post": "ZeroMean and Wiener-in-DFT"},
    )
    return rows


def _one_fingerprint(source: dict, condition: str, rep: str, origin: str, yuv420p_to_rgb, process_sequence) -> dict:
    recording = source["recording_id"]
    if origin == "R5":
        source_path = R5 / "arrays" / "crops" / f"{recording}_{condition}_{rep}.yuv"
        historical = next(
            row
            for row in read_csv(R5 / "results" / "fingerprint_manifest.csv")
            if row["recording_id"] == recording and row["condition"] == condition and row["representation"] == rep
        )
        return {
            "recording_id": recording,
            "device_key": source["device_key"],
            "model_id": source["model_id"],
            "role": source["role"],
            "condition": condition,
            "representation": rep,
            "profile": "historical_R5",
            "relative_path": historical["relative_path"],
            "sha256": historical["sha256"],
            "source_sha256": historical["source_sha256"],
            "basis": historical["basis"],
            "capture_class": "native_displayed_crop" if rep == "N" else historical["basis"],
            "independent_extraction": historical["independent_extraction"],
            "reused_historical_fingerprint": True,
        }
    source_path = ARRAYS / "crops" / f"{recording}_{condition}_{rep}.yuv"
    destination = FINGERPRINTS / f"SVT-D1__{condition}__{recording}__{rep}.npy"
    sidecar = destination.with_suffix(".json")
    source_sha = sha256_file(source_path)
    if destination.exists() and sidecar.exists():
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
        if meta.get("source_sha256") == source_sha:
            return meta["manifest_row"]
    range_mode = json.loads(source_path.with_suffix(".range.json").read_text(encoding="utf-8"))["mode"]
    size = CROP_W * CROP_H * 3 // 2
    payload = source_path.read_bytes()
    frames = [yuv420p_to_rgb(payload[index * size:(index + 1) * size], CROP_H, CROP_W, range_mode) for index in range(KEEP_FRAMES)]
    fingerprints, _residuals = process_sequence(frames, (KEEP_FRAMES,))
    array = np.array(fingerprints[KEEP_FRAMES], dtype=np.float32, copy=True)
    np.save(destination, array)
    from .common import ROOT

    manifest_row = {
        "recording_id": recording,
        "device_key": source["device_key"],
        "model_id": source["model_id"],
        "role": source["role"],
        "condition": condition,
        "representation": rep,
        "profile": "SVT-D1",
        "relative_path": destination.resolve().relative_to(ROOT).as_posix(),
        "sha256": sha256_file(destination),
        "source_sha256": source_sha,
        "basis": "extracted",
        "capture_class": "same_bitstream_decoder_grain_disabled" if rep == "B" else "same_bitstream_decoder_grain_enabled",
        "independent_extraction": True,
        "reused_historical_fingerprint": False,
        "shape": "x".join(str(value) for value in array.shape),
    }
    write_json(sidecar, {"source_sha256": source_sha, "manifest_row": manifest_row})
    return manifest_row


def score_profile(sources: list[dict], manifest: list[dict]) -> dict:
    from .common import load_pce_scores

    pce_module = load_pce_scores()
    zero_lag_ncc = pce_module.zero_lag_ncc
    from r4a.metrics import argmax_signed, correlation_from_arrays, pce_parts, relation_fields
    from r4ar.availability import available_observation, labels_for_result, select_permitted

    from .common import ROOT

    paths = {}
    for row in manifest:
        paths[(row["condition"], row["recording_id"], row["representation"])] = ROOT / row["relative_path"]
    cache = {}

    def load(condition, recording, rep):
        key = (condition, recording, rep)
        if key not in cache:
            cache[key] = np.load(paths[key])
        return cache[key]

    models = {row["device_key"]: row["model_id"] for row in sources}
    score_rows = []
    component_rows = []
    attribution_rows = []
    label_rows = []
    failures = []
    for condition in SUPPORTS:
        for reference in DEVICES:
            for probe in DEVICES:
                relation = relation_fields(reference, probe, models[reference], models[probe])
                base = {
                    "profile": "SVT-D1",
                    "condition": condition,
                    "reference_device": reference,
                    "probe_device": probe,
                    "reference_recording": f"{reference}_R1",
                    "probe_recording": f"{probe}_P1",
                    **relation,
                }
                arrays = {
                    "k_rb": load(condition, f"{reference}_R1", "B"),
                    "k_rg": load(condition, f"{reference}_R1", "G"),
                    "k_pb": load(condition, f"{probe}_P1", "B"),
                    "k_pg": load(condition, f"{probe}_P1", "G"),
                }
                result = available_observation("A", select_permitted("A", arrays))
                for name, item in result["surface_identity_detail"].items():
                    if not item["passed"]:
                        failures.append({"condition": condition, "reference": reference, "probe": probe, "identity": name, "max_abs": item["max_abs"]})
                _store(base, result, arrays, score_rows, component_rows, attribution_rows, zero_lag_ncc)
                for label in labels_for_result(result):
                    if int(label["threshold"]) in PCE_THRESHOLDS:
                        label_rows.append({**base, "availability_mode": "A", **label})
                for pair_name, left_rep, right_rep in (("NN", "N", "N"), ("E0E0", "E0", "E0")):
                    left = load(condition, f"{reference}_R1", left_rep)
                    right = load(condition, f"{probe}_P1", right_rep)
                    surface = correlation_from_arrays(left, right)
                    origin = pce_parts(surface, 0, 0)
                    y_peak, x_peak = argmax_signed(surface)
                    peak = pce_parts(surface, y_peak, x_peak)
                    score_rows.append({**base, "pair": pair_name, "score_setting": "fixed_H0", "pce": origin["S"], "shift_y": 0, "shift_x": 0, "ncc": float(zero_lag_ncc(left, right)), "quantity": "fixed_H0"})
                    score_rows.append({**base, "pair": pair_name, "score_setting": "ordinary_peak_search", "pce": peak["S"], "shift_y": peak["shift_y"], "shift_x": peak["shift_x"], "ncc": None, "quantity": "independent_peak_search"})
        log(f"scored SVT-D1 {condition}")
    write_csv(RESULTS / "forensic_score_matrices.csv", score_rows)
    write_csv(RESULTS / "correlation_component_results.csv", component_rows)
    write_csv(RESULTS / "pce_attribution_results.csv", attribution_rows)
    write_csv(RESULTS / "assessment_labels.csv", label_rows)
    write_json(RESULTS / "surface_identity_failures.json", {"failures": failures})
    return {"failures": failures, "scores": score_rows, "components": component_rows, "labels": label_rows}


def _store(base, result, arrays, score_rows, component_rows, attribution_rows, zero_lag_ncc) -> None:
    ncc = {
        "BB": float(zero_lag_ncc(arrays["k_rb"], arrays["k_pb"])),
        "GB": float(zero_lag_ncc(arrays["k_rg"], arrays["k_pb"])),
        "BG": float(zero_lag_ncc(arrays["k_rb"], arrays["k_pg"])),
        "GG": float(zero_lag_ncc(arrays["k_rg"], arrays["k_pg"])),
    }
    for row in result["rows"]:
        for pair, key in (("BB", "S_BB"), ("GB", "S_GB"), ("BG", "S_BG"), ("GG", "S_GG")):
            if row["score_setting"] == "ordinary_peak_search":
                shift_y = row.get("shift_y") if pair == "GG" else row.get(f"shift_y_{pair}")
                shift_x = row.get("shift_x") if pair == "GG" else row.get(f"shift_x_{pair}")
            else:
                shift_y, shift_x = row.get("y"), row.get("x")
            score_rows.append(
                {
                    **base,
                    "pair": pair,
                    "score_setting": row["score_setting"],
                    "pce": row.get(key),
                    "ncc": ncc[pair] if row["score_setting"] == "fixed_H0" else None,
                    "shift_y": shift_y,
                    "shift_x": shift_x,
                    "quantity": "common_HGG" if row["score_setting"] == "common_HGG" else ("independent_peak_search" if row["score_setting"] == "ordinary_peak_search" else "fixed_H0"),
                }
            )
    for setting, values in result["components"].items():
        component_rows.append(
            {
                **base,
                "coordinate": setting,
                "C_BB": values["b"],
                "C_DB": values["r"],
                "C_BD": values["p_component"],
                "C_DD": values["j"],
                "C_GG": values["g"],
                "identity_passed": values["identity"]["passed"],
                "identity_max_abs": values["identity"]["max_abs"],
            }
        )
    for setting, item in result["attribution"].items():
        attribution_rows.append(
            {
                **base,
                "score_setting": setting,
                "defined": item["defined"],
                "delta_S": item["delta_S"],
                "A_peak": item["A_peak"],
                "A_background": item["A_background"],
                "identity_passed": None if item["identity"] is None else item["identity"]["passed"],
            }
        )
    attribution_rows.append(
        {
            **base,
            "score_setting": "peak_reselection",
            "defined": result["reselection"]["defined"],
            "delta_S": result["reselection"]["delta_peak_search"],
            "A_peak": result["reselection"]["fixed_observed_location_change"],
            "A_background": result["reselection"]["base_peak_reselection_term"],
            "identity_passed": None if result["reselection"]["identity"] is None else result["reselection"]["identity"]["passed"],
        }
    )


def ccev_interface() -> list[str]:
    from r6a2.inference import score_fingerprint

    return list(inspect.signature(score_fingerprint).parameters)


def observe_ccev(manifest: list[dict]) -> list[dict]:
    from r6a2.inference import apply_hypothesis, score_fingerprint
    from r6a2.pipeline import TemplateIndex

    from .common import ROOT

    if ccev_interface() != ["fingerprint", "templates"]:
        raise RuntimeError("CCEV inference signature changed")
    template_rows = read_csv(R6A2 / "manifests" / "template_bank_manifest.csv")
    for row in template_rows:
        row["sessions"] = int(float(row["sessions"]))
        row["schedule_offset"] = int(float(row["schedule_offset"]))
    spectrum = read_csv(R6A2 / "manifests" / "spectrum_control_construction.csv")
    for row in spectrum:
        row["seed"] = int(float(row["seed"]))
        row["sessions"] = int(float(row["sessions"]))
    index = TemplateIndex(template_rows, spectrum, R6A2 / "templates" / "empirical" / "U_m02_precrop.npy")
    rows = []
    for item in manifest:
        if item["representation"] not in ("N", "B", "G", "E0"):
            continue
        geometry = "1280x720" if item["device_key"] == "FV_D15" else "1920x1080"
        support = "full_center" if item["condition"] == "FULL_CENTER" else "full_common_origin"
        bundle = index.bundle(f"{geometry}|{support}|s1")
        array = np.load(ROOT / item["relative_path"])
        result = apply_hypothesis(score_fingerprint(array, bundle), True)
        rows.append(
            {
                "recording_id": item["recording_id"],
                "condition": item["condition"],
                "representation": item["representation"],
                "profile": item["profile"],
                "template_key": f"{geometry}|{support}|s1",
                "status": result["status"],
                "primary_score": result["primary_score"],
                "empirical_score": result["empirical_score"],
                "empirical_availability": "UNAVAILABLE" if result["empirical_score"] is None else "AVAILABLE",
                "max_control_score": result["max_control_score"],
                "capture_class": item["capture_class"],
                "target_seeds_read": False,
                "aom_applicability": "BLOCKED_UNVERIFIED_SCHEDULE",
            }
        )
    write_csv(RESULTS / "observed_ccev_inference_results.csv", rows)
    digest = sha256_file(RESULTS / "observed_ccev_inference_results.csv")
    write_json(
        RESULTS / "inference_output_freeze.json",
        {"sha256": digest, "records": len(rows), "private_seed_validation_written": False, "target_seed_list_used": False},
    )
    return rows


def private_seed_validation(seeds: list[dict], observed: list[dict], components: list[dict]) -> tuple[list[dict], list[dict]]:
    from r6a.schedule import load_historical_recurrence
    from r6a2.inference import projection_score

    from .common import ROOT

    predicted = [int(seed) for seed in load_historical_recurrence().recurrence(KEEP_FRAMES)]
    rows = []
    grouped = {}
    for seed in seeds:
        grouped.setdefault(seed["recording_id"], []).append(seed)
    for recording, frames in grouped.items():
        ordered = [int(frame["seed"]) for frame in frames]
        rows.append(
            {
                "recording_id": recording,
                "profile": "SVT-D1",
                "order_agreement": ordered == predicted,
                "multiset_agreement": sorted(ordered) == sorted(predicted),
                "unique_seeds": len(set(ordered)),
                "repeated_seed_states": len(ordered) - len(set(ordered)),
                "missing_from_recurrence": len(set(predicted) - set(ordered)),
                "grain_present_frames": sum(int(frame["film_grain_present"]) != 0 for frame in frames),
                "validated_after_inference_seal": True,
            }
        )
    alignment_rows = []
    manifest = read_csv(RESULTS / "fingerprint_manifest.csv")
    by_key = {(row["condition"], row["recording_id"], row["representation"]): row for row in manifest}
    template_rows = read_csv(R6A2 / "manifests" / "template_bank_manifest.csv")
    primaries = {
        (row["geometry"], row["support"]): ROOT / row["relative_path"]
        for row in template_rows
        if row["role"] == "primary" and row["support"] in ("full_center", "full_common_origin") and row["sessions"] in ("1", 1)
    }
    for condition in SUPPORTS:
        for device in DEVICES:
            recording = f"{device}_R1"
            grain = np.load(ROOT / by_key[(condition, recording, "G")]["relative_path"])
            base = np.load(ROOT / by_key[(condition, recording, "B")]["relative_path"])
            geometry = "1280x720" if device == "FV_D15" else "1920x1080"
            support = "full_center" if condition == "FULL_CENTER" else "full_common_origin"
            template = np.load(primaries[(geometry, support)])
            change = grain.astype(np.float64) - base.astype(np.float64)
            alignment_rows.append(
                {
                    "recording_id": recording,
                    "condition": condition,
                    "true_change_alignment": projection_score(change, template),
                    "quantity": "private_fingerprint_change_alignment",
                }
            )
    joint_rows = [
        {
            "condition": row["condition"],
            "reference_device": row["reference_device"],
            "probe_device": row["probe_device"],
            "coordinate": row["coordinate"],
            "true_joint": row["C_DD"],
            "relation": row["relation"],
        }
        for row in components
        if row["coordinate"] in ("fixed_H0", "common_HGG")
    ]
    write_csv(RESULTS / "private_seed_hypothesis_validation.csv", rows)
    write_csv(RESULTS / "private_ccev_validation.csv", alignment_rows + joint_rows)
    return rows, alignment_rows


def generalization_summary(labels: list[dict], observed: list[dict], grain: list[dict], seeds: list[dict]) -> list[dict]:
    rows = []
    for condition in SUPPORTS:
        selected = [row for row in labels if row["condition"] == condition and row["score_setting"] == "fixed_H0" and str(row["threshold"]) == "100" and row.get("availability_mode") == "A"]
        # assessment_label rows from labels_for_result plus the explicit ones may duplicate. Keep explicit threshold rows that have a label key.
        selected = [row for row in selected if "label" in row]
        # The second writer also emits these. Deduplicate by devices if both writers ran.
        unique = {}
        for row in selected:
            unique[(row["reference_device"], row["probe_device"])] = row
        chosen = list(unique.values())
        joint = sum(row["label"] == "JOINT_DECODER_DEPENDENT_CROSSING" for row in chosen)
        persistent = sum(row["label"] == "BASE_PERSISTENT_CROSSING" for row in chosen)
        supported = [
            row
            for row in observed
            if row["condition"] == condition and row["representation"] == "G" and row["status"] == "CODEC_TEMPLATE_SUPPORTED"
        ]
        support = {(row["recording_id"], row["condition"]): row["status"] for row in observed if row["representation"] == "G"}
        covered = 0
        for row in chosen:
            if row["label"] != "JOINT_DECODER_DEPENDENT_CROSSING":
                continue
            left = support.get((f"{row['reference_device']}_R1", condition))
            right = support.get((f"{row['probe_device']}_P1", condition))
            if left == "CODEC_TEMPLATE_SUPPORTED" and right == "CODEC_TEMPLATE_SUPPORTED":
                covered += 1
        rows.append(
            {
                "profile": "SVT-D1",
                "condition": condition,
                "comparison_groups": len(chosen),
                "genuine_groups": sum(row["genuine"] in (True, "true") for row in chosen),
                "joint_decoder_dependent_crossings_threshold_100": joint,
                "base_persistent_crossings_threshold_100": persistent,
                "g_template_supported_recordings": len(supported),
                "ccev_support_on_joint_crossings": covered,
                "ccev_joint_denominator": joint,
                "empirical_available_recordings": sum(row["condition"] == condition and row["empirical_availability"] == "AVAILABLE" for row in observed),
                "mean_pooled_grain_energy": float(np.mean([float(row["pooled_frame_energy"]) for row in grain if row["condition"] == condition])),
                "mean_pattern_energy": float(np.mean([float(row["mean_pattern_energy"]) for row in grain if row["condition"] == condition])),
                "recordings_with_seed_order_agreement": None,
                "aom_e1_status": "BLOCKED",
                "aom_e0_status": "BLOCKED",
                "historical_d0_reused": True,
                "not_an_independent_confirmation": True,
            }
        )
    order_ok = 0
    from r6a.schedule import load_historical_recurrence

    predicted = [int(seed) for seed in load_historical_recurrence().recurrence(96)]
    grouped = {}
    for seed in seeds:
        grouped.setdefault(seed["recording_id"], []).append(int(seed["seed"]))
    for values in grouped.values():
        if values == predicted:
            order_ok += 1
    for row in rows:
        row["recordings_with_seed_order_agreement"] = order_ok
    write_csv(RESULTS / "codec_generalization_summary.csv", rows)
    return rows
