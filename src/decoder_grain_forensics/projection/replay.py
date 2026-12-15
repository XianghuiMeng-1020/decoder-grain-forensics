"""Replay registered projection scores from fingerprints and templates.

The projection function, phase-control seeds, and baseline summary are the
historical implementation. This module does not change a threshold or a weight.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

PHASE_SEEDS = (61201, 61202, 61203, 61204)
SUPPORTS = ("FULL_CENTER", "FULL_COMMON_ORIGIN")


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _close(left: float, right: float, tolerance: float = 1e-12) -> bool:
    return abs(left - right) <= tolerance


def replay(root: Path) -> dict:
    """Recompute projection scores and compare them with the registered tables."""
    from decoder_grain_forensics import configure

    root = Path(root)
    configure(root)
    from r6a2.synthesis import phase_randomized
    from r6b0.match import direct_ncc
    from r6b2.projection import project_scores
    from r6e.common import TAU_B_Q18, TAU_N
    from r7.consolidate import DEVICES, median

    manifest = _read_csv(root / "research/R6E/results/fingerprint_manifest.csv")
    stored = _read_csv(root / "research/R6E/results/observed_w2_projection.csv")
    stored_negative = _read_csv(root / "research/R6E/results/negative_control_perturbations.csv")
    summary_reference = _read_csv(root / "research/R7C/results/w2_baseline_summary.csv")
    lodo_reference = _read_csv(root / "research/R7C/results/w2_leave_one_device_out.csv")
    by_key = {
        (row["condition"], row["recording_id"], row["representation"]): root / row["relative_path"]
        for row in manifest
    }
    stored_index = {
        (row["condition"], row["reference_device"], row["probe_device"], row["family"], row["control"]): row
        for row in stored
    }
    negative_index = {
        (row["condition"], row["reference_device"], row["probe_device"], row["representation"]): row
        for row in stored_negative
    }
    table = _read_csv(root / "research/R6A2/manifests/template_bank_manifest.csv")
    bank = {}
    for support in ("full_center", "full_common_origin"):
        primary = next(
            row for row in table
            if row["geometry"] == "1920x1080" and row["support"] == support and row["role"] == "primary" and str(row["sessions"]) in {"1", "1.0"}
        )
        primary_array = np.load(root / primary["relative_path"])
        items = [("codec", "primary", primary_array)]
        wrong = [
            row for row in table
            if row["geometry"] == "1920x1080" and row["support"] == support and row["role"] == "wrong" and str(row["sessions"]) in {"1", "1.0"}
        ]
        for row in sorted(wrong, key=lambda item: int(float(item["schedule_offset"]))):
            items.append(("wrong_schedule", f"offset_{int(float(row['schedule_offset']))}", np.load(root / row["relative_path"])))
        for seed in PHASE_SEEDS:
            control, _imaginary, _relative = phase_randomized(primary_array, seed)
            items.append(("phase", f"seed_{seed}", control))
        items.append(("empirical", "historical_donor", None))
        bank[support] = items

    defined = 0
    unavailable = 0
    mismatches = 0
    max_error = 0.0
    scored = []
    for condition in SUPPORTS:
        support = "full_center" if condition == "FULL_CENTER" else "full_common_origin"
        for reference in DEVICES:
            for probe in DEVICES:
                reference_native = np.load(by_key[(condition, f"{reference}_R1", "N")])
                probe_grain = np.load(by_key[(condition, f"{probe}_P1", "G")])
                for family, control, template in bank[support]:
                    previous = stored_index[(condition, reference, probe, family, control)]
                    if template is None:
                        unavailable += 1
                        if previous["status"] != "UNAVAILABLE":
                            mismatches += 1
                        continue
                    projected = project_scores(reference_native, probe_grain, template)
                    defined += projected["status"] == "DEFINED"
                    error = abs(float(projected["projected_ncc"]) - float(previous["projected_ncc"]))
                    max_error = max(max_error, error)
                    if error > 1e-12 or projected["status"] != previous["status"]:
                        mismatches += 1
                    scored.append({
                        "condition": condition,
                        "reference_device": reference,
                        "probe_device": probe,
                        "genuine": reference == probe,
                        "family": family,
                        "control": control,
                        "status": projected["status"],
                        "observed_ncc": projected["observed_ncc"],
                        "projected_ncc": projected["projected_ncc"],
                    })

    negatives = 0
    negative_mismatches = 0
    negative_error = 0.0
    for reference in DEVICES:
        for probe in DEVICES:
            for condition in SUPPORTS:
                support = "full_center" if condition == "FULL_CENTER" else "full_common_origin"
                template = next(item[2] for item in bank[support] if item[0] == "codec")
                reference_native = np.load(by_key[(condition, f"{reference}_R1", "N")])
                for representation in ("N", "B"):
                    array = np.load(by_key[(condition, f"{probe}_P1", representation)])
                    control = project_scores(reference_native, array, template)
                    delta = abs(float(control["projected_ncc"]) - float(control["observed_ncc"]))
                    previous = negative_index[(condition, reference, probe, representation)]
                    error = abs(delta - float(previous["absolute_perturbation"]))
                    negative_error = max(negative_error, error)
                    negatives += 1
                    if error > 1e-12:
                        negative_mismatches += 1
                    threshold = TAU_N if representation == "N" else TAU_B_Q18
                    changed = (float(control["observed_ncc"]) >= threshold) != (float(control["projected_ncc"]) >= threshold)
                    if changed != (str(previous["hypothetical_threshold_change"]).lower() == "true"):
                        negative_mismatches += 1

    truth = {}
    for condition in SUPPORTS:
        for reference in DEVICES:
            for probe in DEVICES:
                reference_native = np.load(by_key[(condition, f"{reference}_R1", "N")])
                base = np.load(by_key[(condition, f"{probe}_P1", "B")])
                value = direct_ncc(reference_native, base, 0, 0)
                if value is None:
                    raise RuntimeError(f"grain-off score is undefined for {reference} {probe} {condition}")
                truth[(condition, reference, probe)] = float(value)

    enriched = []
    for row in scored:
        if row["status"] != "DEFINED":
            continue
        target = truth[(row["condition"], row["reference_device"], row["probe_device"])]
        projected = float(row["projected_ncc"])
        observed = float(row["observed_ncc"])
        error = abs(projected - target)
        noop = abs(observed - target)
        enriched.append({
            **row,
            "absolute_error": error,
            "noop_absolute_error": noop,
            "improves_noop": error < noop,
        })

    summary_mismatches = 0
    findings = {}
    for reference_row in summary_reference:
        condition = reference_row["condition"]
        stratum = reference_row["stratum"]
        family = reference_row["family"]
        control = reference_row["control"]
        if reference_row["availability"] != "AVAILABLE":
            if reference_row["availability"] != "UNAVAILABLE":
                summary_mismatches += 1
            continue
        subset = [
            row for row in enriched
            if row["condition"] == condition
            and row["family"] == family
            and row["control"] == control
            and ((stratum == "genuine") == row["genuine"])
        ]
        if len(subset) != int(reference_row["n"]):
            summary_mismatches += 1
            continue
        method = median([row["absolute_error"] for row in subset])
        noop = median([row["noop_absolute_error"] for row in subset])
        improved = sum(row["improves_noop"] for row in subset)
        if not _close(method, float(reference_row["median_absolute_error"])) or not _close(noop, float(reference_row["noop_median_absolute_error"])):
            summary_mismatches += 1
        if improved != int(reference_row["improved"]):
            summary_mismatches += 1
        if family == "codec" and control == "primary":
            findings[f"{condition}:{stratum}"] = {
                "n": len(subset),
                "improved": improved,
                "median_absolute_error": method,
                "noop_median_absolute_error": noop,
                "relative_median_change": (noop - method) / noop,
            }

    lodo_mismatches = 0
    primary = [row for row in enriched if row["family"] == "codec" and row["control"] == "primary"]
    for reference_row in lodo_reference:
        condition = reference_row["condition"]
        device = reference_row["left_out"]
        stratum = reference_row["stratum"]
        if stratum == "genuine":
            kept = [row for row in primary if row["condition"] == condition and row["genuine"] and row["reference_device"] != device]
        else:
            kept = [
                row for row in primary
                if row["condition"] == condition and not row["genuine"] and row["reference_device"] != device and row["probe_device"] != device
            ]
        method = median([row["absolute_error"] for row in kept])
        noop = median([row["noop_absolute_error"] for row in kept])
        reduction = (noop - method) / noop
        if len(kept) != int(reference_row["n"]) or not _close(reduction, float(reference_row["relative_median_reduction"])):
            lodo_mismatches += 1

    passed = (
        defined == 2560
        and unavailable == 128
        and negatives == 256
        and mismatches == 0
        and negative_mismatches == 0
        and summary_mismatches == 0
        and lodo_mismatches == 0
    )
    return {
        "passed": passed,
        "defined_projections": defined,
        "unavailable_empirical": unavailable,
        "projection_mismatches": mismatches,
        "max_abs_error": max_error,
        "negative_rows": negatives,
        "negative_mismatches": negative_mismatches,
        "negative_max_abs_error": negative_error,
        "summary_mismatches": summary_mismatches,
        "leave_one_device_out_mismatches": lodo_mismatches,
        "findings": findings,
    }
