"""R4AR pipeline. The registered correction starts only after the implementation freeze."""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

import numpy as np

from r4ar.analyze import run
from r4ar.availability import available_observation, select_permitted
from r4ar.checks import integration_tests, synthetic_tests
from r4ar.common import (
    MANIFESTS,
    REPORTS,
    RESULTS,
    ROOT,
    STAGE,
    ensure_dirs,
    log,
    parse_float,
    read_csv,
    sha256_file,
    write_csv,
    write_json,
    write_union,
)
from r4ar.coverage import IDENTITY_FIELDS, build_identities
from r4ar.freeze import ensure_freeze
from r4ar.protocol import ANCHOR_COMPARISON, ANCHORS, ATOL, PI_ANCHOR_SCORES, RTOL, SEND_LIMIT
from r4ar.replay import run_replay

DESKTOP = Path("outputs/export")
HANDOFF = ROOT / "PRIV12_R4AR_PI_HANDOFF.zip"
CANONICAL = ROOT / "PRIV12_R3A_REPLAY_CANONICAL.zip"
SLICES = ROOT / "PRIV12_R3A_REPLAY_W2_SLICES.zip"


def main() -> None:
    ensure_dirs()
    if HANDOFF.exists() and (RESULTS / "r4ar_summary.json").exists() and (STAGE / "r4ar_freeze_event.json").exists():
        log("r4ar outputs already exist")
        return
    integrity = _integrity()
    write_json(RESULTS / "historical_integrity_report.json", integrity)
    if not integrity["all_match"]:
        raise RuntimeError("historical archive identity failed")
    specs, notes = build_identities()
    write_csv(MANIFESTS / "registered_comparison_identities.csv", specs, IDENTITY_FIELDS)
    write_union(RESULTS / "historical_coverage_reconciliation.csv", _reconciliation(specs, notes))
    _hash_r4a_outputs(MANIFESTS / "r4a_output_hashes.txt")
    synthetic = synthetic_tests()
    if any(not item["passed"] for item in synthetic):
        write_json(RESULTS / "correctness_test_results.json", {"tests": synthetic, "all_passed": False})
        raise RuntimeError("synthetic tests failed before the freeze")
    _anchor_gate(specs)
    freeze = ensure_freeze()
    loaded = read_csv(MANIFESTS / "registered_comparison_identities.csv")
    log(f"registered correction {len(loaded)}")
    analysis = run(loaded)
    replay = run_replay()
    immutability = _immutability()
    write_csv(RESULTS / "original_r4a_immutability.csv", immutability)
    summary = _summary(analysis, replay, freeze, immutability, loaded)
    write_json(RESULTS / "r4ar_summary.json", summary)
    _write_report(summary)
    tests = synthetic + integration_tests()
    failed = [item for item in tests if not item["passed"]]
    write_json(RESULTS / "correctness_test_results.json", {
        "tests": tests,
        "passed_count": sum(1 for item in tests if item["passed"]),
        "failed_count": len(failed),
        "all_passed": not failed,
    })
    status = "R4AR_COMPLETE_PENDING_PI_AUDIT" if not failed and all(row["unchanged"] == "true" for row in immutability) else "R4AR_PARTIAL_PENDING_PI_DECISION"
    summary["status"] = status
    summary["correctness_failed"] = failed
    write_json(RESULTS / "r4ar_summary.json", summary)
    _write_report(summary)
    packages = _package()
    summary["packages"] = packages
    write_json(RESULTS / "r4ar_summary.json", summary)
    write_json(MANIFESTS / "packaging_manifest.json", packages)
    log(f"status {status}")


def _integrity() -> dict:
    rows = []
    for name, item in ANCHORS.items():
        path = ROOT / item["relative"]
        exists = path.exists()
        digest = sha256_file(path) if exists else ""
        size = path.stat().st_size if exists else None
        rows.append({
            "name": name,
            "relative": item["relative"],
            "exists": exists,
            "bytes": size,
            "expected_bytes": item["bytes"],
            "sha256": digest,
            "expected_sha256": item["sha256"],
            "match": exists and digest == item["sha256"] and (item["bytes"] is None or size == item["bytes"]),
        })
    return {"archives": rows, "all_match": all(row["match"] for row in rows), "r4a_directory_overwritten": False}


def _reconciliation(specs: list[dict], notes: list[dict]) -> list[dict]:
    rows = []
    for note in notes:
        rows.append({"record": "note", **note})
    rows.append({
        "record": "denominator",
        "comparisons": len(specs),
        "factorial": sum(row["family"] == "factorial" for row in specs),
        "e0_control": sum(row["family"] == "e0_control" for row in specs),
        "original": sum(row["catalog_origin"] == "r4a_original" for row in specs),
        "added": sum(row["catalog_origin"] == "r4ar_added" for row in specs),
        "cells_are_not_independent_devices": True,
    })
    return rows


def _hash_r4a_outputs(path: Path) -> None:
    files = []
    for folder in (ROOT / "research" / "R4A" / "results", ROOT / "research" / "R4A" / "figures", ROOT / "research" / "R4A" / "witnesses"):
        for item in folder.rglob("*"):
            if item.is_file() and "__pycache__" not in item.parts:
                files.append(item)
    for relative in (
        "PRIV12_R4A_PI_HANDOFF.zip",
        "PRIV12_R3A_REPRESENTATIVE_REPLAY.zip",
        "research/R4A/r4a_frozen_implementation.zip",
        "research/R4A/r4a_c1_frozen_implementation.zip",
        "research/R4A/r4a_freeze_event.json",
        "research/R4A/r4a_c1_freeze_event.json",
    ):
        files.append(ROOT / relative)
    lines = [f"{sha256_file(item)}  {item.relative_to(ROOT).as_posix()}" for item in sorted(set(files)) if item.exists()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"r4a immutability baseline {len(lines)}")


def _immutability() -> list[dict]:
    rows = []
    for line in (MANIFESTS / "r4a_output_hashes.txt").read_text(encoding="utf-8").splitlines():
        digest, relative = line.split("  ", 1)
        current = sha256_file(ROOT / relative)
        rows.append({"relative_path": relative, "frozen_sha256": digest, "current_sha256": current, "unchanged": current == digest})
    return rows


def _anchor_gate(specs: list[dict]) -> None:
    spec = next(row for row in specs if row["comparison_id"] == ANCHOR_COMPARISON)
    fixture = {name: np.load(ROOT / spec[key]) for name, key in (("k_rg", "ref_g"), ("k_pg", "probe_g"), ("k_rb", "ref_b"), ("k_pb", "probe_b"))}
    for array in fixture.values():
        array.setflags(write=False)
    reference = available_observation("B", select_permitted("B", fixture))
    probe = available_observation("C", select_permitted("C", fixture))
    bg = reference["rows"][0]["delta"]
    gb = probe["rows"][0]["delta"]
    if abs(bg - PI_ANCHOR_SCORES["GG_minus_BG"]) > 1e-6:
        raise RuntimeError(f"anchor GG-BG {bg}")
    if abs(gb - PI_ANCHOR_SCORES["GG_minus_GB"]) > 1e-6:
        raise RuntimeError(f"anchor GG-GB {gb}")
    log(f"anchor gate BG {bg} GB {gb}")


def _summary(analysis: dict, replay: dict, freeze: dict, immutability: list[dict], specs: list[dict]) -> dict:
    labels = read_csv(RESULTS / "corrected_assessment_labels.csv")
    evaluation = [
        row for row in labels
        if row["study"] == "R3A" and row["aggregation"] == "primary" and row["profile"] == "E1-Q18-D0"
        and row["family"] == "factorial" and row["matrix_scope"] == "evaluation_only" and row["relation"] != "genuine"
        and row["score_setting"] == "fixed_H0" and row["threshold"] == "100"
    ]
    from collections import Counter

    counts = {
        mode: dict(Counter(row["label"] for row in evaluation if row["availability_mode"] == mode))
        for mode in ("A", "B", "C", "D")
    }
    replay_equal = all(row["array_equal"] == "true" for row in read_csv(RESULTS / "representative_replay_array_comparison.csv"))
    return {
        "stage": "R4AR",
        "status": "pending_tests",
        "not_the_original_prospective_r4a_protocol": True,
        "historical_r4a_outcomes_already_observed": True,
        "not_independent_confirmation": True,
        "original_outputs_overwritten": any(row["unchanged"] != "true" for row in immutability),
        "comparisons": len(specs),
        "freeze": {
            "sha256": freeze["implementation_zip_sha256"],
            "bytes": freeze["implementation_zip_bytes"],
            "outcomes_observed_at_freeze": freeze["r4ar_registered_correction_outcomes_observed_at_freeze"],
        },
        "partial_vs_stored_failures": len(analysis["partial_vs_stored_failures"]),
        "surface_identity_failures": len(analysis["surface_identity_failures"]),
        "historical_identity_failures": analysis["historical_identity_failures"],
        "label_mismatches": len(analysis["label_mismatches"]),
        "anchors": analysis["anchors"],
        "evaluation_primary_fixed_h0_threshold_100": counts,
        "replay_arrays_equal": replay_equal,
        "replay_scores": replay["scores"],
        "environment": replay["environment"],
        "interpretation": _interpretation(counts, analysis, replay_equal),
        "limitations": [
            "Diagnostic thresholds are not calibrated forensic operating points.",
            "A single-sided removal does not identify the joint decoder component.",
            "BB evidence does not prove a common acquisition device.",
            "The inspected R3A cohort is not an untouched confirmation of CFEA.",
            "Four-component correlation algebra is not claimed as a new theorem.",
            "CFEA is not established here as a better source classifier.",
            "Pairwise cells are nested in a small number of devices and recordings.",
            "The previous R4A masking results remain a different information scenario.",
        ],
    }


def _interpretation(counts: dict, analysis: dict, replay_equal: bool) -> dict:
    b_labels = counts.get("B", {})
    c_labels = counts.get("C", {})
    a_labels = counts.get("A", {})
    return {
        "A_exact_decomposition_numerically_valid": analysis["surface_identity_failures"] == [] and analysis["partial_vs_stored_failures"] == [],
        "B_single_sided_reveals_observed_score_dependence": {
            "evaluation_different_device_threshold_100_mode_B": b_labels,
            "evaluation_different_device_threshold_100_mode_C": c_labels,
        },
        "C_full_information_adds_component_attribution": "Mode A retains the four correlation components. Modes B and C report only the observable one-sided intervention and do not identify the joint component.",
        "D_full_cfea_beyond_reporting_bb": "Reporting BB shows the grain-off score. Full CFEA additionally separates the joint term and the peak versus background contributions. A one-sided intervention can remove a crossing without providing that separation.",
        "E_improved_forensic_decision_supported": False,
        "mode_A_labels_at_100": a_labels,
        "replay_reproduced_historical_arrays": replay_equal,
    }


def _write_report(summary: dict) -> None:
    anchors = summary["anchors"]
    lines = [
        "# R4AR correction report",
        "",
        f"Status: {summary['status']}",
        "",
        "This stage corrects counterfactual semantics, completes omitted historical groups, and supplies representative replay arrays. It is not the original prospective R4A protocol, and it is not an independent confirmation.",
        "",
        "## Anchors",
        "",
        f"- Evaluation cells: {anchors['evaluation_cells']}",
        f"- Stored median GG-BG: {anchors['stored_median_GG_minus_BG']}",
        f"- Recomputed median GG-BG: {anchors['recomputed_median_GG_minus_BG']}",
        f"- Stored median GG-GB: {anchors['stored_median_GG_minus_GB']}",
        f"- Recomputed median GG-GB: {anchors['recomputed_median_GG_minus_GB']}",
        f"- Stored median GG-BB: {anchors['stored_median_GG_minus_BB']}",
        f"- Previous masking median GB-BB: {anchors['stored_previous_mask_GB_minus_BB']}",
        f"- Previous masking median BG-BB: {anchors['stored_previous_mask_BG_minus_BB']}",
        f"- Anchor GG-BG: {anchors['anchor_GG_minus_BG']}",
        f"- Anchor GG-GB: {anchors['anchor_GG_minus_GB']}",
        "",
        "The previous masking quantities are GB-BB and BG-BB. They are a different intervention from GG-BG and GG-GB.",
        "",
        "## Interpretation",
        "",
        f"- Exact decomposition valid: {summary['interpretation']['A_exact_decomposition_numerically_valid']}",
        f"- Single-sided labels at 100: B {summary['interpretation']['B_single_sided_reveals_observed_score_dependence']['evaluation_different_device_threshold_100_mode_B']}",
        f"- Single-sided labels at 100: C {summary['interpretation']['B_single_sided_reveals_observed_score_dependence']['evaluation_different_device_threshold_100_mode_C']}",
        f"- {summary['interpretation']['C_full_information_adds_component_attribution']}",
        f"- {summary['interpretation']['D_full_cfea_beyond_reporting_bb']}",
        "- No improved source-classification decision is supported.",
        f"- Replay arrays equal historical arrays: {summary['replay_arrays_equal']}",
        "",
        "Original R4A outputs were not rewritten.",
        "",
    ]
    (REPORTS / "R4AR_CORRECTION_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def _package() -> dict:
    excluded_parts = {"__pycache__", "replay_arrays"}
    members = []
    for path in STAGE.rglob("*"):
        if not path.is_file():
            continue
        if any(part in excluded_parts for part in path.parts) or path.name == "packaging_manifest.json" or path.suffix == ".pyc":
            continue
        if "slices" in path.parts:
            continue
        members.append(path)
    # Regenerated fingerprints are small audit outputs and belong in the handoff.
    regenerated = STAGE / "replay_arrays" / "regenerated"
    if regenerated.exists():
        members.extend(path for path in regenerated.glob("*.npy") if path.is_file())
    handoff = _zip(HANDOFF, members)
    canonical_members = [ROOT / "research" / "R3A" / "arrays" / "canonical" / f"{name}.yuv" for name in (
        "M02_A_R1", "M02_A_R2", "M02_B_P1", "M03_A_R1", "M03_A_R2", "M03_B_P1", "M07_A_P2"
    )]
    canonical_members.append(RESULTS / "representative_replay_resource_manifest.csv")
    canonical = _zip(CANONICAL, canonical_members)
    slice_members = list((STAGE / "replay_arrays" / "slices").glob("*.npy"))
    slice_members.append(RESULTS / "representative_replay_resource_manifest.csv")
    slices = _zip(SLICES, slice_members)
    complete = []
    for recording in ("M03_A_R1", "M03_A_R2", "M03_B_P1"):
        files = [ROOT / "research" / "R3A" / "arrays" / "w2" / f"{recording}_{rep}.npy" for rep in ("N", "B", "G")]
        files.append(RESULTS / "representative_replay_resource_manifest.csv")
        complete.append(_zip(ROOT / f"PRIV12_R3A_REPLAY_W2_{recording}.zip", files))
    copied = []
    for archive in (HANDOFF, CANONICAL, SLICES, *(ROOT / f"PRIV12_R3A_REPLAY_W2_{recording}.zip" for recording in ("M03_A_R1", "M03_A_R2", "M03_B_P1"))):
        if archive.exists() and archive.stat().st_size <= SEND_LIMIT:
            destination = DESKTOP / archive.name
            destination.write_bytes(archive.read_bytes())
            destination.with_suffix(destination.suffix + ".sha256").write_text(
                f"{sha256_file(destination)}  {destination.name}\n",
                encoding="utf-8",
            )
            copied.append(str(destination))
    return {"handoff": handoff, "canonical": canonical, "slices": slices, "complete_w2": complete, "desktop": copied}


def _zip(destination: Path, files: list[Path]) -> dict:
    if destination.exists():
        destination.unlink()
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        lines = []
        for path in files:
            if not path.exists():
                continue
            name = path.relative_to(ROOT).as_posix()
            archive.write(path, name)
            lines.append(f"{sha256_file(path)}  {name}")
        archive.writestr("SHA256SUMS.txt", ("\n".join(lines) + "\n").encode("utf-8"))
    verified = _verify_zip(destination)
    digest = sha256_file(destination)
    destination.with_suffix(destination.suffix + ".sha256").write_text(f"{digest}  {destination.name}\n", encoding="utf-8")
    log(f"zip {destination.name} bytes={destination.stat().st_size} sha={digest} verified={verified['ok']}")
    return {"path": str(destination), "bytes": destination.stat().st_size, "sha256": digest, "members": verified["members"], "verified": verified["ok"]}


def _verify_zip(path: Path) -> dict:
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            return {"ok": False, "members": 0}
        listing = {}
        for line in archive.read("SHA256SUMS.txt").decode("utf-8").splitlines():
            digest, name = line.split("  ", 1)
            listing[name] = digest
        for info in archive.infolist():
            if info.filename == "SHA256SUMS.txt":
                continue
            digest = hashlib.sha256()
            with archive.open(info) as handle:
                for chunk in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(chunk)
            if digest.hexdigest() != listing.get(info.filename):
                return {"ok": False, "members": len(archive.infolist())}
        return {"ok": True, "members": len(archive.infolist())}


if __name__ == "__main__":
    main()
