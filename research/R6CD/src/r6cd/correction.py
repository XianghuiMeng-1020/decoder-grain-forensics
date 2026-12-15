"""Isolated correction of the R6B2 hard-negative report. Original R6B2 files are read only."""

from __future__ import annotations

from collections import Counter

import numpy as np

from r6a2.cohort import manifest_banks, primary_banks, token_for
from r6b2.hardneg import _later_scores, _lookup_pair, _r3a_scores

from .common import (
    HIGH_SCORE_PCE,
    IMMUTABLE_R6B2,
    R6A2,
    R6B2,
    RESULTS,
    SUPPORT_THRESHOLD,
    read_csv,
    sha256_file,
    write_csv,
    write_json,
)


def snapshot_r6b2() -> list[dict]:
    rows = []
    for relative in IMMUTABLE_R6B2:
        path = R6B2 / relative
        item = {
            "path": str(path),
            "relative": relative,
            "exists": path.is_file(),
            "bytes": path.stat().st_size if path.is_file() else None,
            "sha256_before": sha256_file(path) if path.is_file() else None,
            "record_count": None,
        }
        if relative == "results/observed_inference_results.csv" and path.is_file():
            with path.open(encoding="utf-8") as handle:
                item["record_count"] = max(0, sum(1 for _ in handle) - 1)
        rows.append(item)
    return rows


def finish_immutability(before: list[dict]) -> list[dict]:
    finished = []
    for row in before:
        path = R6B2 / row["relative"]
        after = sha256_file(path) if path.is_file() else None
        finished.append({**row, "sha256_after": after, "unchanged": after == row["sha256_before"] and after is not None})
    return finished


def index_from_shift(shift: int, length: int) -> int:
    """Invert pce_scores shift = -signed_shift(index, length)."""
    from .common import load_pce_scores

    signed_shift = load_pce_scores().signed_shift
    shift = int(shift)
    index = -shift if shift <= 0 else length - shift
    if index < 0 or index >= length or -signed_shift(index, length) != shift:
        raise ValueError(f"shift {shift} is not a displacement on length {length}")
    return index


def _num(value):
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _support_table() -> dict[tuple[str, str], dict]:
    table = {}
    for row in read_csv(R6A2 / "results" / "observed_template_support_results.csv"):
        table[row["token"]] = row
    return table


def _banks() -> dict[str, dict]:
    banks = primary_banks() + manifest_banks("R4B") + manifest_banks("R5")
    return {bank["bank_id"]: bank for bank in banks}


def _availability(value) -> str:
    number = _num(value)
    if number is None:
        return "UNAVAILABLE"
    if not np.isfinite(number):
        return "UNDEFINED"
    return "AVAILABLE"


def _positive_estimate(value, pce) -> bool:
    number = _num(value)
    return bool(pce is not None and pce >= HIGH_SCORE_PCE and number is not None and number > 0.0)


def coordinate_rows() -> tuple[list[dict], dict]:
    validation = read_csv(R6A2 / "results" / "private_joint_component_validation.csv")
    original = read_csv(R6B2 / "results" / "hard_negative_peak_results.csv")
    original_by = {(row["reference_bank_id"], row["probe_bank_id"], row["condition"]): row for row in original}
    r3a = _r3a_scores()
    later = _later_scores()
    rows = []
    pce_mismatch = 0
    coordinate_mismatch = 0
    missing = 0
    for item in validation:
        key = (item["reference_bank_id"], item["probe_bank_id"], item["condition"])
        stored = original_by.get(key)
        gg_pce, gg_y, gg_x = _lookup_pair(item, "GG", "ordinary_peak_search", r3a, later)
        bb_pce, bb_y, bb_x = _lookup_pair(item, "BB", "ordinary_peak_search", r3a, later)
        gb_pce, gb_y, gb_x = _lookup_pair(item, "GB", "ordinary_peak_search", r3a, later)
        bg_pce, bg_y, bg_x = _lookup_pair(item, "BG", "ordinary_peak_search", r3a, later)
        if stored is None or gg_y is None or gg_x is None:
            missing += 1
        original_y = _num(stored["peak_y"]) if stored else None
        original_x = _num(stored["peak_x"]) if stored else None
        same = original_y is not None and gg_y is not None and int(original_y) == int(gg_y) and int(original_x) == int(gg_x)
        if stored is not None and not same:
            coordinate_mismatch += 1
        stored_pce = _num(stored["pce"]) if stored else None
        if stored_pce is None or gg_pce is None or abs(stored_pce - gg_pce) > 1e-8:
            pce_mismatch += 1
        rows.append(
            {
                "dataset": {"A": "R3A", "B": "R4B", "C": "R5"}[item["cohort"]],
                "cohort": item["cohort"],
                "condition": item["condition"],
                "reference_bank_id": item["reference_bank_id"],
                "probe_bank_id": item["probe_bank_id"],
                "relation": item["relation"],
                "original_peak_y": original_y,
                "original_peak_x": original_x,
                "original_coordinate_source": "BB_ordinary_peak_search_shift",
                "corrected_gg_shift_y": gg_y,
                "corrected_gg_shift_x": gg_x,
                "corrected_coordinate_source": "GG_ordinary_peak_search_shift",
                "coordinates_agree": same,
                "bb_independent_shift_y": bb_y,
                "bb_independent_shift_x": bb_x,
                "gb_independent_shift_y": gb_y,
                "gb_independent_shift_x": gb_x,
                "bg_independent_shift_y": bg_y,
                "bg_independent_shift_x": bg_x,
                "gg_independent_peak_pce": gg_pce,
                "bb_independent_peak_pce": bb_pce,
                "gb_independent_peak_pce": gb_pce,
                "bg_independent_peak_pce": bg_pce,
                "stored_gg_peak_pce": stored_pce,
                "stored_j_template_hgg": _num(item["j_template_hgg"]),
                "fixed_h0_pce": _num(item["pce_h0"]),
                "displacement_convention": "historical shift equals the negated FFT lag; it is not the raw array index",
                "common_observed_gg_peak_quantity": "j_template_hgg is the template component at the GG argmax",
                "independent_peak_quantity": "BB/GB/BG/GG ordinary_peak_search scores are separately maximized",
                "stored_peak_label": stored["label"] if stored else None,
                "stored_flag_CCEV": stored["flag_CCEV"] if stored else None,
            }
        )
    summary = {
        "records": len(rows),
        "coordinate_disagreements": coordinate_mismatch,
        "gg_peak_pce_mismatches": pce_mismatch,
        "missing_lookup": missing,
        "part_a_is_post_observation_correction": True,
    }
    return rows, summary


def baseline_tables(coordinates: list[dict]) -> tuple[list[dict], list[dict], dict]:
    validation = read_csv(R6A2 / "results" / "private_joint_component_validation.csv")
    fixed = read_csv(R6B2 / "results" / "hard_negative_fixed_coordinate_results.csv")
    fixed_by = {(row["reference_bank_id"], row["probe_bank_id"], row["condition"]): row for row in fixed}
    support = _support_table()
    availability_rows = []
    matched_rows = []
    joint = 0
    empirical_available_joint = 0
    ccev_on_available = 0
    empirical_sign_on_available = 0
    symmetric_ccev = 0
    symmetric_empirical = 0
    symmetric_empirical_defined = 0
    for item, coord in zip(validation, coordinates, strict=True):
        key = (item["reference_bank_id"], item["probe_bank_id"], item["condition"])
        stored = fixed_by[key]
        pce = _num(item["pce_h0"])
        is_joint = stored["label"] == "JOINT_DECODER_DEPENDENT_CROSSING"
        if is_joint:
            joint += 1
        methods = {
            "CCEV": ("AVAILABLE", stored["flag_CCEV"] == "true"),
            "B0_high_score": ("AVAILABLE" if pce is not None else "UNAVAILABLE", stored["flag_B0"] == "true"),
            "empirical_estimate_B3": (_availability(item.get("estimate_B3")), _positive_estimate(item.get("estimate_B3"), pce)),
            "wrong_128_estimate_B1": (_availability(item.get("estimate_B1")), _positive_estimate(item.get("estimate_B1"), pce)),
            "phase_61201_estimate_B2": (_availability(item.get("estimate_B2")), _positive_estimate(item.get("estimate_B2"), pce)),
        }
        left = support.get(token_for(item["reference_bank_id"], "G"), {})
        right = support.get(token_for(item["probe_bank_id"], "G"), {})
        empirical_left = _num(left.get("empirical_score"))
        empirical_right = _num(right.get("empirical_score"))
        primary_left = _num(left.get("primary_score"))
        primary_right = _num(right.get("primary_score"))
        empirical_state = methods["empirical_estimate_B3"][0]
        if is_joint and empirical_state == "AVAILABLE":
            empirical_available_joint += 1
            if stored["flag_CCEV"] == "true":
                ccev_on_available += 1
            if methods["empirical_estimate_B3"][1]:
                empirical_sign_on_available += 1
            both_empirical = empirical_left is not None and empirical_right is not None
            if both_empirical:
                symmetric_empirical_defined += 1
            symmetric = bool(
                pce is not None
                and pce >= HIGH_SCORE_PCE
                and _num(item.get("estimate_B3")) is not None
                and _num(item.get("estimate_B3")) > 0.0
                and both_empirical
                and empirical_left >= SUPPORT_THRESHOLD
                and empirical_right >= SUPPORT_THRESHOLD
            )
            if symmetric:
                symmetric_empirical += 1
            if (
                pce is not None
                and pce >= HIGH_SCORE_PCE
                and _num(item.get("j_template_h0")) is not None
                and _num(item.get("j_template_h0")) > 0.0
                and primary_left is not None
                and primary_right is not None
                and primary_left >= SUPPORT_THRESHOLD
                and primary_right >= SUPPORT_THRESHOLD
            ):
                symmetric_ccev += 1
        for name, (state, flag) in methods.items():
            availability_rows.append(
                {
                    **{field: coord[field] for field in ("dataset", "condition", "reference_bank_id", "probe_bank_id")},
                    "label": stored["label"],
                    "method": name,
                    "availability": state,
                    "sign_only_positive_flag": flag,
                    "sign_only_rule": "PCE>=100 and estimate>0; unavailable estimates are not negative detections",
                    "detection_accuracy_claimed": False,
                }
            )
        matched_rows.append(
            {
                **{field: coord[field] for field in ("dataset", "condition", "reference_bank_id", "probe_bank_id", "relation")},
                "label": stored["label"],
                "pce_h0": pce,
                "ccev_flag": stored["flag_CCEV"] == "true",
                "empirical_availability": empirical_state,
                "empirical_sign_only_flag": methods["empirical_estimate_B3"][1],
                "empirical_alignment_reference": empirical_left,
                "empirical_alignment_probe": empirical_right,
                "ccev_alignment_reference": primary_left,
                "ccev_alignment_probe": primary_right,
                "in_empirical_available_joint_subset": is_joint and empirical_state == "AVAILABLE",
                "post_observation_rule": "POST_OBSERVATION_SYMMETRIC_SUPPORT_0_05",
                "post_observation_rule_note": "0.05 is applied to both observed alignments together with a positive joint estimate and PCE>=100. This diagnostic was not the registered R6A2 flag.",
            }
        )
    summary = {
        "joint_decoder_dependent_crossings": joint,
        "ccev_flags_on_all_joint": sum(row["ccev_flag"] and row["label"] == "JOINT_DECODER_DEPENDENT_CROSSING" for row in matched_rows),
        "empirical_available_on_joint": empirical_available_joint,
        "ccev_flags_on_empirical_available_subset": ccev_on_available,
        "empirical_sign_only_flags_on_available_subset": empirical_sign_on_available,
        "symmetric_ccev_on_available_subset": symmetric_ccev,
        "symmetric_empirical_on_available_subset": symmetric_empirical,
        "symmetric_empirical_alignments_defined": symmetric_empirical_defined,
        "empirical_160_of_283_is_not_detection_accuracy": True,
        "support_conditions_differ": "CCEV requires both-side codec support above 0.05 and above its controls. The sign-only empirical flag requires only a positive joint estimate.",
    }
    return availability_rows, matched_rows, summary


def _template_index():
    from r6a2.pipeline import TemplateIndex

    rows = read_csv(R6A2 / "manifests" / "template_bank_manifest.csv")
    for row in rows:
        row["sessions"] = int(float(row["sessions"]))
        row["schedule_offset"] = int(float(row["schedule_offset"]))
    spectrum = read_csv(R6A2 / "manifests" / "spectrum_control_construction.csv")
    for row in spectrum:
        row["seed"] = int(float(row["seed"]))
        row["sessions"] = int(float(row["sessions"]))
    empirical = R6A2 / "templates" / "empirical" / "U_m02_precrop.npy"
    return TemplateIndex(rows, spectrum, empirical)


def peak_baselines(coordinates: list[dict]) -> list[dict]:
    from .common import load_pce_scores

    load_pce_scores()
    from r4a.metrics import correlation_from_arrays
    from r6a2.private_eval import _project

    validation = read_csv(R6A2 / "results" / "private_joint_component_validation.csv")
    banks = _banks()
    index = _template_index()
    cache = {}

    def load(path):
        key = str(path)
        if key not in cache:
            cache[key] = np.load(path)
        return cache[key]

    rows = []
    identity_errors = []
    for item, coord in zip(validation, coordinates, strict=True):
        reference = banks.get(item["reference_bank_id"])
        probe = banks.get(item["probe_bank_id"])
        row = {
            "reference_bank_id": item["reference_bank_id"],
            "probe_bank_id": item["probe_bank_id"],
            "condition": item["condition"],
            "dataset": coord["dataset"],
            "peak_baseline_status": "NOT_EXECUTED",
        }
        if reference is None or probe is None or "G" not in reference["representations"] or "G" not in probe["representations"]:
            row["peak_baseline_status"] = "UNAVAILABLE"
            rows.append(row)
            continue
        if not reference["representations"]["G"]["path"].is_file() or not probe["representations"]["G"]["path"].is_file():
            row["peak_baseline_status"] = "UNAVAILABLE"
            rows.append(row)
            continue
        left = load(reference["representations"]["G"]["path"])
        right = load(probe["representations"]["G"]["path"])
        try:
            y = index_from_shift(int(coord["corrected_gg_shift_y"]), left.shape[0])
            x = index_from_shift(int(coord["corrected_gg_shift_x"]), left.shape[1])
        except (TypeError, ValueError):
            row["peak_baseline_status"] = "UNDEFINED"
            rows.append(row)
            continue
        try:
            bundle_left = index.bundle(reference["template_key"])
            bundle_right = index.bundle(probe["template_key"])
        except Exception as exc:
            row["peak_baseline_status"] = "UNAVAILABLE"
            row["reason"] = str(exc)
            rows.append(row)
            continue
        samples = {}
        for name, left_template, right_template in (
            ("primary", bundle_left["primary"], bundle_right["primary"]),
            ("wrong_128", _control(bundle_left, "wrong", 128), _control(bundle_right, "wrong", 128)),
            ("phase_61201", _control(bundle_left, "phase", 61201), _control(bundle_right, "phase", 61201)),
        ):
            samples[name] = _sample(left, right, left_template, right_template, y, x, correlation_from_arrays, _project)
        empirical_left = bundle_left["empirical"]
        empirical_right = bundle_right["empirical"]
        if empirical_left is None or empirical_right is None:
            samples["empirical"] = None
            empirical_state = "UNAVAILABLE"
        else:
            samples["empirical"] = _sample(left, right, empirical_left, empirical_right, y, x, correlation_from_arrays, _project)
            empirical_state = "DEFINED" if samples["empirical"] is not None else "UNDEFINED"
        stored = coord["stored_j_template_hgg"]
        reproduced = samples["primary"]
        if stored is not None and reproduced is not None:
            identity_errors.append(abs(reproduced - stored))
        row.update(
            {
                "gg_array_index_y": y,
                "gg_array_index_x": x,
                "sampling": "common_observed_gg_peak_not_independent_control_maximization",
                "joint_primary": reproduced,
                "joint_wrong_128": samples["wrong_128"],
                "joint_phase_61201": samples["phase_61201"],
                "joint_empirical": samples["empirical"],
                "empirical_availability": empirical_state,
                "stored_j_template_hgg": stored,
                "primary_abs_difference_from_stored": None if stored is None or reproduced is None else abs(reproduced - stored),
                "peak_baseline_status": "DEFINED",
            }
        )
        rows.append(row)
    max_error = max(identity_errors) if identity_errors else None
    for row in rows:
        row["primary_reproduction_max_abs"] = max_error
    return rows


def _control(bundle: dict, family: str, identifier: int) -> np.ndarray:
    pairs = bundle["wrong_pairs"] if family == "wrong" else bundle["phase_pairs"]
    for key, template in pairs:
        if int(key) == int(identifier):
            return template
    raise KeyError(identifier)


def _sample(left, right, left_template, right_template, y, x, correlation, project):
    projected_left = project(left, left_template)
    projected_right = project(right, right_template)
    if projected_left is None or projected_right is None:
        return None
    return float(correlation(projected_left["projected"], projected_right["projected"])[y, x])


def complete_rows(coordinates: list[dict], peaks: list[dict]) -> tuple[list[dict], dict]:
    validation = read_csv(R6A2 / "results" / "private_joint_component_validation.csv")
    catalog = read_csv(R6B2 / "results" / "hard_negative_catalog.csv")
    catalog_by = {(row["reference_bank_id"], row["probe_bank_id"], row["condition"]): row for row in catalog}
    support = _support_table()
    peak_by = {(row["reference_bank_id"], row["probe_bank_id"], row["condition"]): row for row in peaks}
    rows = []
    for item, coord in zip(validation, coordinates, strict=True):
        key = (item["reference_bank_id"], item["probe_bank_id"], item["condition"])
        source = catalog_by[key]
        identities = {}
        for representation in ("N", "B", "G", "E0"):
            for side, bank_id in (("reference", item["reference_bank_id"]), ("probe", item["probe_bank_id"])):
                found = support.get(token_for(bank_id, representation))
                identities[f"{side}_{representation}_support"] = None if found is None else found["status"]
                identities[f"{side}_{representation}_availability"] = "UNAVAILABLE" if found is None else "AVAILABLE"
        alias_reference = source["e0_alias_reference"] == "true"
        alias_probe = source["e0_alias_probe"] == "true"
        if alias_reference or alias_probe:
            e0_class = "equality_verified_alias_of_grain_disabled_encode"
        elif identities["reference_E0_availability"] == "AVAILABLE" and identities["probe_E0_availability"] == "AVAILABLE":
            e0_class = "independently_encoded_grain_absent_not_native_capture"
        else:
            e0_class = "UNAVAILABLE"
        peak = peak_by[key]
        rows.append(
            {
                **coord,
                "matrix_scope": source["matrix_scope"],
                "genuine": source["genuine"],
                "same_model": source["same_model"],
                "fixed_label": source["recomputed_label"],
                "NN_fixed": source["NN_fixed"],
                "E0_fixed": source["E0_fixed"],
                "e0_capture_class": e0_class,
                "e0_alias_reference": alias_reference,
                "e0_alias_probe": alias_probe,
                "source_reference": _recording(item["reference_bank_id"]),
                "source_probe": _recording(item["probe_bank_id"]),
                **identities,
                "joint_primary_at_gg_peak": peak.get("joint_primary"),
                "joint_wrong_128_at_gg_peak": peak.get("joint_wrong_128"),
                "joint_phase_61201_at_gg_peak": peak.get("joint_phase_61201"),
                "joint_empirical_at_gg_peak": peak.get("joint_empirical"),
                "empirical_peak_availability": peak.get("empirical_availability"),
                "peak_baseline_status": peak.get("peak_baseline_status"),
                "ccev_peak_flag_uses_template_support_not_camera_identity": True,
                "base_persistent_ccev_support_is_not_automatically_false_av1_detection": True,
            }
        )
    native = [row for row in rows if _num(row["NN_fixed"]) is not None and _num(row["NN_fixed"]) >= HIGH_SCORE_PCE]
    persistent = [row for row in rows if row["stored_peak_label"] == "BASE_PERSISTENT_CROSSING"]
    native_pairs = {(row["source_reference"], row["source_probe"]) for row in native}
    persistent_pairs = {(row["source_reference"], row["source_probe"]) for row in persistent}
    native_devices = {row["source_reference"].split("_")[0] for row in native} | {row["source_probe"].split("_")[0] for row in native}
    both_unsupported = all(
        row["reference_N_support"] == "TEMPLATE_SUPPORT_NOT_ESTABLISHED" and row["probe_N_support"] == "TEMPLATE_SUPPORT_NOT_ESTABLISHED"
        for row in native
    )
    summary = {
        "rows": len(rows),
        "native_fixed_high_score_records": len(native),
        "native_fixed_high_score_source_pairs": len(native_pairs),
        "native_fixed_high_score_device_tokens": sorted(native_devices),
        "native_records_are_not_independent_cameras": True,
        "both_native_fingerprints_lack_codec_template_support": both_unsupported,
        "base_persistent_peak_records": len(persistent),
        "base_persistent_source_pairs": len(persistent_pairs),
        "base_persistent_pairs": sorted("|".join(pair) for pair in persistent_pairs),
        "base_persistent_ccev_marked_records": sum(row["stored_flag_CCEV"] == "true" for row in persistent),
        "fixed_labels": dict(Counter(row["fixed_label"] for row in rows)),
        "e0_capture_classes": dict(Counter(row["e0_capture_class"] for row in rows)),
        "peak_baseline_status": dict(Counter(row["peak_baseline_status"] for row in rows)),
    }
    return rows, summary


def _recording(bank_id: str) -> str:
    return bank_id.split("|", 1)[0]


def run_correction(before: list[dict]) -> dict:
    from .common import log

    log("R6B2 reporting correction")
    coordinates, coordinate_summary = coordinate_rows()
    write_csv(RESULTS / "r6b2_peak_coordinate_reconciliation.csv", coordinates)
    availability, matched, baseline_summary = baseline_tables(coordinates)
    write_csv(RESULTS / "r6b2_baseline_availability_reconciliation.csv", availability)
    log("reproducing peak baselines at the GG displacement")
    peaks = peak_baselines(coordinates)
    complete, complete_summary = complete_rows(coordinates, peaks)
    for row in matched:
        peak = next(
            item
            for item in peaks
            if item["reference_bank_id"] == row["reference_bank_id"] and item["probe_bank_id"] == row["probe_bank_id"] and item["condition"] == row["condition"]
        )
        row["joint_primary_at_gg_peak"] = peak.get("joint_primary")
        row["joint_wrong_128_at_gg_peak"] = peak.get("joint_wrong_128")
        row["joint_phase_61201_at_gg_peak"] = peak.get("joint_phase_61201")
        row["joint_empirical_at_gg_peak"] = peak.get("joint_empirical")
        row["empirical_peak_availability"] = peak.get("empirical_availability")
    write_csv(RESULTS / "r6b2_matched_subset_baseline_results.csv", matched)
    write_csv(RESULTS / "r6b2_complete_hard_negative_results.csv", complete)
    immutability = finish_immutability(before)
    write_csv(RESULTS / "r6b2_original_output_immutability.csv", immutability)
    identity_values = [row.get("primary_abs_difference_from_stored") for row in peaks if row.get("primary_abs_difference_from_stored") not in (None, "")]
    tests = {
        "coordinate_records": coordinate_summary["records"],
        "coordinate_disagreements": coordinate_summary["coordinate_disagreements"],
        "gg_peak_pce_mismatches": coordinate_summary["gg_peak_pce_mismatches"],
        "empirical_available_joint": baseline_summary["empirical_available_on_joint"],
        "ccev_on_matched_empirical_subset": baseline_summary["ccev_flags_on_empirical_available_subset"],
        "empirical_sign_only_on_matched_subset": baseline_summary["empirical_sign_only_flags_on_available_subset"],
        "native_both_unsupported": complete_summary["both_native_fingerprints_lack_codec_template_support"],
        "base_persistent_source_pairs": complete_summary["base_persistent_source_pairs"],
        "inference_records": next(row["record_count"] for row in immutability if row["relative"] == "results/observed_inference_results.csv"),
        "immutable": all(row["unchanged"] for row in immutability),
        "peak_primary_max_abs": None if not identity_values else max(identity_values),
        "peak_defined": sum(row.get("peak_baseline_status") == "DEFINED" for row in peaks),
    }
    checks = [
        {"name": "gg_coordinates_resolved", "status": "PASS" if tests["coordinate_records"] == 592 and tests["gg_peak_pce_mismatches"] == 0 else "FAIL"},
        {"name": "matched_denominator_excludes_unavailable", "status": "PASS" if tests["empirical_available_joint"] == 160 else "FAIL"},
        {"name": "native_support_and_capture_class", "status": "PASS" if tests["native_both_unsupported"] and tests["base_persistent_source_pairs"] == 3 else "FAIL"},
        {"name": "original_outputs_unchanged", "status": "PASS" if tests["immutable"] and tests["inference_records"] == 3600 else "FAIL"},
        {"name": "peak_baseline_reproduction", "status": "PASS" if tests["peak_defined"] == 592 and tests["peak_primary_max_abs"] is not None and tests["peak_primary_max_abs"] < 1e-6 else "FAIL"},
    ]
    payload = {
        "coordinate": coordinate_summary,
        "baseline": baseline_summary,
        "complete": complete_summary,
        "tests": tests,
        "checks": checks,
        "post_observation_correction": True,
        "independent_confirmation": False,
    }
    write_json(RESULTS / "r6b2_reporting_correction_tests.json", payload)
    write_json(RESULTS / "r6b2_correction_summary.json", payload)
    log(f"correction disagreements {tests['coordinate_disagreements']} peak identity {tests['peak_primary_max_abs']}")
    return payload
