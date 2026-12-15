"""Private seed checks and pair-level temporal contrasts. Called only after the observed seal."""

from __future__ import annotations

from collections import Counter

import numpy as np

from .common import PRIMARY_SUPPORT, PRIMARY_THRESHOLD, SUPPORT_THRESHOLD, THRESHOLDS


def recurrence_blocks() -> dict[str, list[int]]:
    from r6a.schedule import load_historical_recurrence

    values = [int(seed) for seed in load_historical_recurrence().recurrence(224)]
    return {"H0": values[0:96], "H128": values[128:224]}


def _agreement(actual: list[int], expected: list[int]) -> dict:
    missing = sorted(set(expected) - set(actual))
    repeated = sorted(seed for seed, count in Counter(actual).items() if count > 1)
    return {
        "set_agreement": set(actual) == set(expected),
        "multiset_agreement": sorted(actual) == sorted(expected),
        "presentation_order_agreement": actual == expected,
        "effective_seed_count": len(actual),
        "missing_seed_count": len(missing),
        "repeated_seed_count": len(repeated),
    }


def seed_validation(checkpoints: list[dict]) -> list[dict]:
    blocks = recurrence_blocks()
    rows = []
    by_recording = {}
    for checkpoint in checkpoints:
        recording = checkpoint["encoder"][0]["recording_id"]
        by_recording[recording] = checkpoint["seeds"]
        for window, frames in checkpoint["seeds"].items():
            seeds = [int(frame["seed"]) for frame in frames]
            expected_name = {"L0": "H0", "L128": "H128", "R0": "H0"}[window]
            agreement = _agreement(seeds, blocks[expected_name])
            other_name = "H0" if expected_name == "H128" else "H128"
            other = _agreement(seeds, blocks[other_name])
            present = all(int(frame["film_grain_present"]) != 0 for frame in frames)
            rows.append({
                "recording_id": recording,
                "window": window,
                "expected_hypothesis": expected_name,
                "effective_grain_present": present,
                "applicable": agreement["set_agreement"] and present,
                **{f"expected_{key}": value for key, value in agreement.items()},
                "alternate_set_agreement": other["set_agreement"],
                "alternate_order_agreement": other["presentation_order_agreement"],
            })
    for recording, seeds in by_recording.items():
        left = [int(frame["seed"]) for frame in seeds["L128"]]
        right = [int(frame["seed"]) for frame in seeds["R0"]]
        rows.append({
            "recording_id": recording,
            "window": "L128_VERSUS_R0",
            "expected_hypothesis": "CONTENT_MATCHED_SESSION_CONTRAST",
            "effective_grain_present": True,
            "applicable": set(left) != set(right),
            "expected_set_agreement": set(left) == set(right),
            "expected_multiset_agreement": sorted(left) == sorted(right),
            "expected_presentation_order_agreement": left == right,
            "expected_effective_seed_count": len(left),
            "expected_missing_seed_count": len(set(right) - set(left)),
            "expected_repeated_seed_count": 0,
            "alternate_set_agreement": False,
            "alternate_order_agreement": False,
            "same_seed_set": set(left) == set(right),
            "same_seed_sequence": left == right,
        })
    return rows


def supported(row: dict) -> bool:
    return row.get("status") == "CODEC_TEMPLATE_SUPPORTED"


def reversal_rows(scores: list[dict], recordings: list[dict]) -> list[dict]:
    index = {(row["recording_id"], row["window"], row["condition"], row["representation"], row["hypothesis"]): row for row in scores}
    output = []
    for source in recordings:
        for condition in ("FULL_CENTER", "FULL_COMMON_ORIGIN"):
            cells = {}
            for window in ("L0", "L128", "R0"):
                for hypothesis in ("H0", "H128"):
                    for representation in ("N", "B", "G"):
                        cells[(window, representation, hypothesis)] = index[(source["recording_id"], window, condition, representation, hypothesis)]
            grain_reversal = (
                supported(cells[("L128", "G", "H128")])
                and not supported(cells[("L128", "G", "H0")])
                and supported(cells[("R0", "G", "H0")])
                and not supported(cells[("R0", "G", "H128")])
            )
            adverse = []
            for window in ("L0", "L128", "R0"):
                for representation in ("N", "B"):
                    for hypothesis in ("H0", "H128"):
                        if supported(cells[(window, representation, hypothesis)]):
                            adverse.append(f"{window}:{representation}:{hypothesis}")
            output.append({
                "recording_id": source["recording_id"],
                "device_key": source["device_key"],
                "condition": condition,
                "matched_content_hypothesis_reversal": grain_reversal,
                "l0_h0_supported": supported(cells[("L0", "G", "H0")]),
                "l0_h128_supported": supported(cells[("L0", "G", "H128")]),
                "l128_h128_score": cells[("L128", "G", "H128")]["primary_score"],
                "l128_h0_score": cells[("L128", "G", "H0")]["primary_score"],
                "r0_h0_score": cells[("R0", "G", "H0")]["primary_score"],
                "r0_h128_score": cells[("R0", "G", "H128")]["primary_score"],
                "l128_h128_supported": supported(cells[("L128", "G", "H128")]),
                "l128_h0_supported": supported(cells[("L128", "G", "H0")]),
                "r0_h0_supported": supported(cells[("R0", "G", "H0")]),
                "r0_h128_supported": supported(cells[("R0", "G", "H128")]),
                "adverse_native_or_base_support": ";".join(adverse),
                "primary_support": condition == PRIMARY_SUPPORT,
                "support_threshold": SUPPORT_THRESHOLD,
            })
    return output


def _zero(surface: np.ndarray) -> float:
    return float(surface[0, 0])


def pair_tables(fingerprints: list[dict], recordings: list[dict]) -> tuple[list[dict], list[dict]]:
    from r4a.metrics import argmax_signed, assessment_label, correlation_from_arrays, pce_parts

    arrays = {}
    for row in fingerprints:
        if row["representation"] not in {"B", "G"}:
            continue
        key = (row["recording_id"], row["window"], row["condition"], row["representation"])
        if key not in arrays:
            arrays[key] = np.load(row["absolute_path"])
    references = [row for row in recordings if row["role"] == "R1"]
    probes = [row for row in recordings if row["role"] == "P1"]
    conditions = {
        "A": ("L0", "L0"),
        "B": ("L128", "L128"),
        "C": ("R0", "R0"),
        "D": ("L128", "R0"),
        "E": ("R0", "L128"),
    }
    rows = []
    for reference in references:
        for probe in probes:
            for support in ("FULL_CENTER", "FULL_COMMON_ORIGIN"):
                for code, (left_window, right_window) in conditions.items():
                    base_l = arrays[(reference["recording_id"], left_window, support, "B")]
                    grain_l = arrays[(reference["recording_id"], left_window, support, "G")]
                    base_r = arrays[(probe["recording_id"], right_window, support, "B")]
                    grain_r = arrays[(probe["recording_id"], right_window, support, "G")]
                    surfaces = {
                        "BB": correlation_from_arrays(base_l, base_r),
                        "BG": correlation_from_arrays(base_l, grain_r),
                        "GB": correlation_from_arrays(grain_l, base_r),
                        "GG": correlation_from_arrays(grain_l, grain_r),
                    }
                    delta_l = grain_l.astype(np.float64) - base_l.astype(np.float64)
                    delta_r = grain_r.astype(np.float64) - base_r.astype(np.float64)
                    joint_surface = correlation_from_arrays(delta_l, delta_r)
                    joint = _zero(joint_surface)
                    from r4a.protocol import ATOL, RTOL

                    identity_surface = surfaces["GG"] - (
                        surfaces["BB"]
                        + correlation_from_arrays(base_l, delta_r)
                        + correlation_from_arrays(delta_l, base_r)
                        + joint_surface
                    )
                    identity = float(identity_surface[0, 0])
                    identity_limit = ATOL + RTOL * np.abs(surfaces["GG"])
                    identity_failing_cells = int(np.count_nonzero(np.abs(identity_surface) > identity_limit))
                    identity_max_abs = float(np.max(np.abs(identity_surface)))
                    gg_peak = argmax_signed(surfaces["GG"])
                    modes = {
                        "fixed_H0": {name: (0, 0) for name in surfaces},
                        "common_HGG": {name: gg_peak for name in surfaces},
                        "ordinary_peak_search": {name: argmax_signed(surface) for name, surface in surfaces.items()},
                    }
                    hbb = correlation_from_arrays(base_l, base_r)
                    modes["common_HBB"] = {name: argmax_signed(hbb) for name in surfaces}
                    for mode, coordinates in modes.items():
                        parts = {name: pce_parts(surfaces[name], *coordinates[name]) for name in surfaces}
                        for threshold in THRESHOLDS:
                            label = assessment_label(parts["BB"]["S"], parts["GG"]["S"], parts["GB"]["S"], parts["BG"]["S"], threshold, "A")
                            rows.append({
                                "reference_id": reference["recording_id"],
                                "probe_id": probe["recording_id"],
                                "reference_device": reference["device_key"],
                                "probe_device": probe["device_key"],
                                "relation": "genuine" if reference["device_key"] == probe["device_key"] else "different_device",
                                "condition_code": code,
                                "support": support,
                                "score_setting": mode,
                                "threshold": threshold,
                                "label": label["label"],
                                "gg_pce": parts["GG"]["S"],
                                "bb_pce": parts["BB"]["S"],
                                "gb_pce": parts["GB"]["S"],
                                "bg_pce": parts["BG"]["S"],
                                "gg_correlation": parts["GG"]["correlation"],
                                "bb_correlation": parts["BB"]["correlation"],
                                "true_joint_component_fixed_zero": joint,
                                "true_joint_abs": abs(joint),
                                "component_identity_residual": identity,
                                "component_identity_max_abs": identity_max_abs,
                                "component_identity_failing_cells": identity_failing_cells,
                                "bb_index_y": parts["BB"]["y"],
                                "bb_index_x": parts["BB"]["x"],
                                "bb_shift_y": parts["BB"]["shift_y"],
                                "bb_shift_x": parts["BB"]["shift_x"],
                                "gg_index_y": parts["GG"]["y"],
                                "gg_index_x": parts["GG"]["x"],
                                "gg_shift_y": parts["GG"]["shift_y"],
                                "gg_shift_x": parts["GG"]["shift_x"],
                                "coordinate_convention": "raw_fft_index_and_signed_shift_negation_from_r7c",
                                "primary_endpoint": mode == "fixed_H0" and threshold == PRIMARY_THRESHOLD,
                            })
    contrasts = _contrasts(rows)
    return rows, contrasts


def _contrasts(rows: list[dict]) -> list[dict]:
    selected = [row for row in rows if row["support"] == PRIMARY_SUPPORT and row["score_setting"] == "fixed_H0" and int(row["threshold"]) == PRIMARY_THRESHOLD and row["relation"] == "different_device"]
    index = {(row["reference_id"], row["probe_id"], row["condition_code"]): row for row in selected}
    output = []
    pairs = sorted({(row["reference_id"], row["probe_id"], row["reference_device"], row["probe_device"]) for row in selected})
    for reference, probe, reference_device, probe_device in pairs:
        for name, matched, mismatched in (("L128_MATCHED_VERSUS_L128_R0", "B", "D"), ("R0_MATCHED_VERSUS_R0_L128", "C", "E")):
            left = index[(reference, probe, matched)]
            right = index[(reference, probe, mismatched)]
            output.append({
                "reference_id": reference,
                "probe_id": probe,
                "reference_device": reference_device,
                "probe_device": probe_device,
                "contrast": name,
                "support": PRIMARY_SUPPORT,
                "matched_joint": left["true_joint_component_fixed_zero"],
                "mismatched_joint": right["true_joint_component_fixed_zero"],
                "paired_difference": left["true_joint_component_fixed_zero"] - right["true_joint_component_fixed_zero"],
                "matched_exceeds_mismatched": left["true_joint_component_fixed_zero"] > right["true_joint_component_fixed_zero"],
                "matched_bb_correlation": left["bb_correlation"],
                "mismatched_bb_correlation": right["bb_correlation"],
                "bb_difference": left["bb_correlation"] - right["bb_correlation"],
                "matched_label": left["label"],
                "mismatched_label": right["label"],
            })
    return output


def leave_one_device_out(contrasts: list[dict]) -> list[dict]:
    devices = sorted({row["reference_device"] for row in contrasts} | {row["probe_device"] for row in contrasts})
    rows = []
    for contrast in ("L128_MATCHED_VERSUS_L128_R0", "R0_MATCHED_VERSUS_R0_L128"):
        full = [row for row in contrasts if row["contrast"] == contrast]
        for device in devices:
            kept = [row for row in full if row["reference_device"] != device and row["probe_device"] != device]
            hits = sum(bool(row["matched_exceeds_mismatched"]) for row in kept)
            rows.append({
                "contrast": contrast,
                "left_out_device": device,
                "different_device_comparisons": len(kept),
                "matched_exceeds": hits,
                "fraction": hits / len(kept) if kept else None,
            })
    return rows
