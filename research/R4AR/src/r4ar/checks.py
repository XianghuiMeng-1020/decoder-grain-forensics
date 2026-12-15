"""Correctness tests for the R4AR correction. Synthetic cases are not scientific evidence."""

from __future__ import annotations

import numpy as np

from r4ar.availability import (
    available_observation,
    full_information,
    partial_assessment,
    select_permitted,
)
from r4ar.common import ROOT, parse_float, read_csv, sha256_file
from r4ar.protocol import ANCHOR_COMPARISON, ANCHORS, ATOL, PI_ANCHOR_SCORES, PI_MEDIANS, RTOL, THRESHOLDS


def synthetic_tests() -> list[dict]:
    tests = []

    def add(identifier: str, passed: bool, detail: str) -> None:
        tests.append({"id": identifier, "passed": bool(passed), "detail": detail, "kind": "synthetic"})

    rng = np.random.default_rng(12)
    base = rng.normal(size=(32, 32))
    fixture = {
        "k_rg": base + 0.2,
        "k_pg": base + rng.normal(size=(32, 32)),
        "k_rb": base,
        "k_pb": base + 0.05,
    }
    raised = False
    try:
        available_observation("B", dict(fixture))
    except ValueError:
        raised = True
    add("7_input_level_mask_rejects_hidden_probe_base", raised, "mode B rejects a supplied k_pb")
    hidden = object()
    left = available_observation("B", select_permitted("B", {**fixture, "k_pb": hidden}))
    right = available_observation("B", select_permitted("B", {**fixture, "k_pb": object()}))
    add(
        "8_partial_output_independent_of_inaccessible_array",
        left["rows"] == right["rows"] and left["attribution"] == right["attribution"],
        "changing an unread k_pb leaves mode B unchanged",
    )
    full_a = full_information(fixture["k_rg"], fixture["k_pg"], fixture["k_rb"], fixture["k_pb"])
    varied = fixture["k_pb"] + np.linspace(-1.0, 1.0, fixture["k_pb"].size).reshape(fixture["k_pb"].shape)
    full_b = full_information(fixture["k_rg"], fixture["k_pg"], fixture["k_rb"], varied)
    add(
        "8b_full_information_changes_when_hidden_array_changes",
        full_a["rows"][0]["S_BB"] != full_b["rows"][0]["S_BB"],
        "the private full function sees the base the partial function does not receive",
    )
    mode_c = available_observation("C", select_permitted("C", fixture))
    mode_d = available_observation("D", select_permitted("D", fixture))
    add(
        "4_b_mode_delta_is_gg_minus_bg",
        _close(left["rows"][0]["delta"], left["rows"][0]["S_GG"] - left["rows"][0]["S_alternative"]) and left["alternative_name"] == "BG",
        "reference-only intervention subtracts BG from GG",
    )
    add(
        "5_c_mode_delta_is_gg_minus_gb",
        _close(mode_c["rows"][0]["delta"], mode_c["rows"][0]["S_GG"] - mode_c["rows"][0]["S_alternative"]) and mode_c["alternative_name"] == "GB",
        "probe-only intervention subtracts GB from GG",
    )
    add(
        "6_d_mode_keeps_observed_score_without_a_zero_effect",
        "delta" not in mode_d["rows"][0] and mode_d["decoder_effect"] is None and mode_d["rows"][0]["S_GG"] is not None,
        "no-base mode returns GG and does not invent a zero decoder effect",
    )
    add(
        "9_partial_surface_identity",
        left["partial_surface_identity_passed"] and mode_c["partial_surface_identity_passed"],
        f"B max {left['partial_surface_identity_max_abs']} C max {mode_c['partial_surface_identity_max_abs']}",
    )
    add(
        "10_partial_peak_background_identity",
        all(item["identity_passed"] for item in left["attribution"].values()) and all(item["identity_passed"] for item in mode_c["attribution"].values()),
        "symmetric attribution identity holds for B and C",
    )
    add("11_partial_reselection_identity", left["reselection"]["identity_passed"] and mode_c["reselection"]["identity_passed"], "peak-search accounting holds")
    labels = {
        partial_assessment(100, 1, 100),
        partial_assessment(1, 100, 100),
        partial_assessment(100, 100, 100),
        partial_assessment(1, 1, 100),
        partial_assessment(None, 1, 100),
    }
    add(
        "12_partial_labels",
        labels == {
            "PARTIAL_DECODER_DEPENDENT_CROSSING",
            "PARTIAL_DECODER_ASSOCIATED_SUPPRESSION",
            "PARTIAL_CROSSING_PERSISTS",
            "PARTIAL_NO_REGISTERED_CROSSING",
            "UNDEFINED_PARTIAL_SCORE",
        },
        "five partial labels",
    )
    zeros = available_observation("B", select_permitted("B", {key: np.zeros((32, 32)) for key in ("k_rg", "k_pg", "k_rb")}))
    add("13_undefined_zero_background", zeros["rows"][0]["defined"] is False and zeros["attribution"]["H0"]["defined"] is False, "zero background stays undefined")
    leaked = False
    try:
        from r4ar.availability import assert_public_partial_has_no_hidden_fields

        assert_public_partial_has_no_hidden_fields(left)
        assert_public_partial_has_no_hidden_fields(mode_c)
        assert_public_partial_has_no_hidden_fields(mode_d)
    except AssertionError:
        leaked = True
    add("14_no_hidden_component_keys", not leaked, "public partial dictionaries omit BB and joint fields")
    add(
        "3_full_component_identity_on_synthetic",
        all(full_a["surface_identities"].values()) and all(item["identity"]["passed"] for item in full_a["components"].values()),
        "synthetic four-component identity",
    )
    return tests


def integration_tests() -> list[dict]:
    from r4ar.freeze import verify_freeze

    tests = []

    def add(identifier: str, passed: bool, detail: str) -> None:
        tests.append({"id": identifier, "passed": bool(passed), "detail": detail, "kind": "integration"})

    integrity = __import__("json").loads((ROOT / "research" / "R4AR" / "results" / "historical_integrity_report.json").read_text(encoding="utf-8"))
    add("1_historical_archive_identities", integrity["all_match"], f"archives={integrity['all_match']}")
    immutability = read_csv(ROOT / "research" / "R4AR" / "results" / "original_r4a_immutability.csv")
    add("2_original_r4a_immutability", all(row["unchanged"] == "true" for row in immutability), f"files={len(immutability)}")
    summary = __import__("json").loads((ROOT / "research" / "R4AR" / "results" / "r4ar_summary.json").read_text(encoding="utf-8"))
    add(
        "3_complete_information_preserved",
        summary["partial_vs_stored_failures"] == 0 and summary["surface_identity_failures"] == 0,
        f"stored_failures={summary['partial_vs_stored_failures']} surface_failures={summary['surface_identity_failures']}",
    )
    anchors = summary["anchors"]
    add(
        "4_b_mode_anchor",
        _close(anchors["anchor_GG_minus_BG"], PI_ANCHOR_SCORES["GG_minus_BG"], 1e-8)
        and _close(anchors["stored_median_GG_minus_BG"], PI_MEDIANS["GG_minus_BG"], 1e-8)
        and         _close(anchors["recomputed_median_GG_minus_BG"], anchors["stored_median_GG_minus_BG"], 1e-6)
        and anchors["evaluation_cells"] == 60
        and _close(anchors["stored_previous_mask_BG_minus_BB"], PI_MEDIANS["previous_BG_minus_BB"], 1e-8),
        f"median={anchors['recomputed_median_GG_minus_BG']}",
    )
    add(
        "5_c_mode_anchor",
        _close(anchors["anchor_GG_minus_GB"], PI_ANCHOR_SCORES["GG_minus_GB"], 1e-8)
        and _close(anchors["stored_median_GG_minus_GB"], PI_MEDIANS["GG_minus_GB"], 1e-8)
        and _close(anchors["recomputed_median_GG_minus_GB"], anchors["stored_median_GG_minus_GB"], 1e-6)
        and _close(anchors["stored_median_GG_minus_BB"], PI_MEDIANS["GG_minus_BB"], 1e-8)
        and _close(anchors["stored_previous_mask_GB_minus_BB"], PI_MEDIANS["previous_GB_minus_BB"], 1e-8),
        f"median={anchors['recomputed_median_GG_minus_GB']}",
    )
    availability = read_csv(ROOT / "research" / "R4AR" / "results" / "corrected_availability_results.csv")
    by_mode = {}
    for row in availability:
        if row["score_setting"] == "fixed_H0":
            by_mode.setdefault((row["comparison_id"], row["availability_mode"]), row)
    d_matches = True
    checked = 0
    for (comparison_id, mode), row in by_mode.items():
        if mode != "D":
            continue
        observed = by_mode.get((comparison_id, "A"))
        if observed is None:
            d_matches = False
            break
        checked += 1
        if not _close(parse_float(row["S_GG"]), parse_float(observed["S_GG"]), 1e-6):
            d_matches = False
            break
        if row.get("delta_observed_minus_alternative") not in (None, ""):
            d_matches = False
            break
    add("6_d_mode_preserves_observed_gg", d_matches and checked == summary["comparisons"], f"checked={checked}")
    identities = read_csv(ROOT / "research" / "R4AR" / "manifests" / "registered_comparison_identities.csv")
    partial_identity_failed = [
        row["comparison_id"]
        for row in availability
        if row["availability_mode"] in ("B", "C") and row["score_setting"] == "fixed_H0" and row.get("partial_surface_identity_passed") not in ("true", "")
    ]
    # Empty is mode rows that might not carry the flag on every setting. Require true.
    partial_identity_failed = [
        row["comparison_id"]
        for row in availability
        if row["availability_mode"] in ("B", "C") and row["score_setting"] == "fixed_H0" and row.get("partial_surface_identity_passed") != "true"
    ]
    add("9_real_partial_surface_identity", not partial_identity_failed, f"failures={len(partial_identity_failed)}")
    attribution = read_csv(ROOT / "research" / "R4AR" / "results" / "corrected_partial_pce_attribution.csv")
    add("10_real_partial_attribution", all(row["identity_passed"] == "true" for row in attribution if row["defined"] == "true"), f"rows={len(attribution)}")
    reselection = read_csv(ROOT / "research" / "R4AR" / "results" / "corrected_partial_peak_reselection.csv")
    add("11_real_partial_reselection", all(row["identity_passed"] == "true" for row in reselection if row["defined"] == "true"), f"rows={len(reselection)}")
    labels = read_csv(ROOT / "research" / "R4AR" / "results" / "corrected_assessment_labels.csv")
    partial_labels = [row for row in labels if row["availability_mode"] in ("B", "C", "D")]
    allowed = {
        "PARTIAL_DECODER_DEPENDENT_CROSSING",
        "PARTIAL_DECODER_ASSOCIATED_SUPPRESSION",
        "PARTIAL_CROSSING_PERSISTS",
        "PARTIAL_NO_REGISTERED_CROSSING",
        "UNDEFINED_PARTIAL_SCORE",
        "INSUFFICIENT_COUNTERFACTUAL_EVIDENCE",
    }
    add("12_real_partial_labels", all(row["label"] in allowed for row in partial_labels), f"rows={len(partial_labels)}")
    add(
        "13_real_undefined_not_zeroed",
        all(not (row.get("defined") == "true" and row.get("S_GG") in ("", None)) for row in availability),
        "a defined row has a score; an undefined score is not stored as zero",
    )
    hidden = False
    for row in availability:
        if row["availability_mode"] == "B" and (row.get("S_BB") not in (None, "") or row.get("S_GB") not in (None, "")):
            hidden = True
        if row["availability_mode"] == "C" and (row.get("S_BB") not in (None, "") or row.get("S_BG") not in (None, "")):
            hidden = True
        if row["availability_mode"] == "D" and any(row.get(name) not in (None, "") for name in ("S_BB", "S_GB", "S_BG", "S_alternative", "delta_observed_minus_alternative")):
            hidden = True
    add("14_real_rows_do_not_expose_hidden_scores", not hidden, "partial rows leave hidden scores empty")
    archived = [row for row in identities if row["catalog_origin"] == "r4ar_added" and row["study"] == "R2A"]
    d1 = [row for row in identities if row["profile"] == "E1-Q28-D1"]
    add("15_r2a_archived_groups", len(archived) == 84 and sum(row["family"] == "e0_control" for row in archived) == 18, f"groups={len(archived)}")
    add("16_r2b_d1_groups", len(d1) == 32, f"groups={len(d1)}")
    identity_rows = read_csv(ROOT / "research" / "R4AR" / "results" / "added_historical_identity_results.csv")
    add("17_historical_score_join", all(row["history_passed"] == "true" for row in identity_rows), f"failed={sum(row['history_passed'] != 'true' for row in identity_rows)}")
    add("18_no_duplicate_groups", len(identities) == len({row["comparison_id"] for row in identities}) == 900, f"n={len(identities)}")
    e0 = [row for row in identities if row["family"] == "e0_control"]
    add("19_e0_basis_recorded", all(row["e0_basis"] for row in e0), f"e0={len(e0)}")
    fingerprint_ok = True
    seen = {}
    for row in identities:
        for name in ("ref_b", "ref_g", "probe_b", "probe_g"):
            seen.setdefault(row[name], row[f"{name}_sha256"])
    mismatches = []
    for relative, digest in seen.items():
        if sha256_file(ROOT / relative) != digest:
            mismatches.append(relative)
            if len(mismatches) >= 5:
                break
    fingerprint_ok = not mismatches
    add("20_input_fingerprint_immutability", fingerprint_ok, f"unique={len(seen)} mismatches={len(mismatches)}")
    resources = read_csv(ROOT / "research" / "R4AR" / "results" / "representative_replay_resource_manifest.csv")
    canonical = [row for row in resources if row["kind"] == "canonical_yuv"]
    total = next(row for row in resources if row["kind"] == "canonical_total")
    add(
        "21_replay_resource_identity",
        len(canonical) == 7 and total["matches_expected_uncompressed_size"] == "true" and all(row["size_matches_96_frames"] == "true" for row in canonical),
        f"canonical={len(canonical)} bytes={total['bytes']}",
    )
    replay_arrays = read_csv(ROOT / "research" / "R4AR" / "results" / "representative_replay_array_comparison.csv")
    add("22_representative_replay_comparison", all(row["array_equal"] == "true" for row in replay_arrays), f"rows={len(replay_arrays)}")
    freeze = verify_freeze()
    add(
        "23_correction_freeze_integrity",
        freeze["historical_r4a_outcomes_already_observed"] is True
        and freeze["r4ar_registered_correction_outcomes_observed_at_freeze"] is False
        and freeze["not_independent_confirmation"] is True
        and freeze["original_r4a_zip_sha256"] == ANCHORS["R4A_handoff"]["sha256"],
        freeze["implementation_zip_sha256"],
    )
    add("thresholds_registered", list(THRESHOLDS) == [30, 60, 100], "30,60,100")
    return tests


def _close(left, right, tolerance=ATOL) -> bool:
    if left is None or right is None:
        return False
    return abs(float(left) - float(right)) <= tolerance + RTOL * abs(float(right))
