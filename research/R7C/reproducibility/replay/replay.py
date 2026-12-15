"""Standalone numerical replay. Paths come from arguments, not from the original workspace."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

PACKAGE = Path(__file__).resolve().parents[1]
HISTORICAL = PACKAGE / "historical" / "research"
FREEZE_SHA = "f7b6d02e58e1f431a1147d641c20fff476149c45b0e9948bc273825e670636cc"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys or ["empty"])
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if row.get(key) is None else row.get(key) for key in keys})


def extract(archive: Path, destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as handle:
        handle.extractall(destination)
    return destination


def prepare_imports() -> None:
    entries = [
        HISTORICAL / "R6A2" / "src",
        HISTORICAL / "R6B2" / "src",
        HISTORICAL / "R6B0" / "src",
        HISTORICAL / "R6E" / "src",
        HISTORICAL / "R6CD" / "src",
        HISTORICAL / "R4A" / "src",
        HISTORICAL / "R4AR" / "src",
        HISTORICAL / "R2A" / "src",
        HISTORICAL / "R7" / "src",
    ]
    for entry in reversed(entries):
        text = str(entry)
        if text not in sys.path:
            sys.path.insert(0, text)


def load_bundle(templates: Path, support: str) -> dict:
    bank = read_csv(templates / "template_bank_manifest.csv")
    spectrum = read_csv(PACKAGE / "manifests" / "spectrum_control_construction.csv")
    primary = next(row for row in bank if row["geometry"] == "1920x1080" and row["support"] == support and row["role"] == "primary" and str(row["sessions"]) in {"1", "1.0"})
    wrong = [np.load(templates / row["relative_path"]) for row in bank if row["geometry"] == "1920x1080" and row["support"] == support and row["role"] == "wrong" and str(row["sessions"]) in {"1", "1.0"}]
    phase = [np.load(PACKAGE / "phase_controls" / Path(row["relative_path"]).name) for row in spectrum if row["parent_template_id"] == primary["template_id"]]
    return {"primary": np.load(templates / primary["relative_path"]), "wrong": wrong, "phase": phase, "empirical": None, "primary_row": primary}


def replay_ccev(templates: Path, fingerprints: Path, handoff: Path, output: Path) -> dict:
    from r6a2.inference import score_fingerprint
    from r6a2.protocol import SUPPORT_THRESHOLD

    manifest = read_csv(handoff / "results" / "fingerprint_manifest.csv")
    stored = read_csv(handoff / "results" / "observed_ccev_inference_results.csv")
    bundles = {}
    rows = []
    controls = []
    max_primary = 0.0
    max_control = 0.0
    mismatches = 0
    for item in manifest:
        support = "full_center" if item["condition"] == "FULL_CENTER" else "full_common_origin"
        if support not in bundles:
            bundles[support] = load_bundle(templates, support)
        bundle = bundles[support]
        array = np.load(fingerprints / "fingerprints" / Path(item["relative_path"]).name)
        result = score_fingerprint(array, bundle)
        previous = next(row for row in stored if row["recording_id"] == item["recording_id"] and row["condition"] == item["condition"] and row["representation"] == item["representation"])
        primary_error = abs(float(result["primary_score"]) - float(previous["primary_score"]))
        control_error = abs(float(result["max_control_score"]) - float(previous["max_control_score"]))
        max_primary = max(max_primary, primary_error)
        max_control = max(max_control, control_error)
        matched = primary_error <= 1e-12 and control_error <= 1e-12 and result["status"] == previous["status"]
        mismatches += not matched
        margin = None if result["max_control_score"] is None else float(result["primary_score"]) - float(result["max_control_score"])
        rows.append({
            "recording_id": item["recording_id"],
            "condition": item["condition"],
            "representation": item["representation"],
            "primary_score": result["primary_score"],
            "max_control_score": result["max_control_score"],
            "primary_minus_maximum_control": margin,
            "frozen_threshold": SUPPORT_THRESHOLD,
            "support_classification": result["status"],
            "applicability_status": "REGISTERED_GEOMETRY_AND_SYNTHESIS_HYPOTHESIS",
            "stored_status": previous["status"],
            "match": matched,
        })
        for index, score in enumerate(result["wrong_scores"], start=1):
            controls.append({"recording_id": item["recording_id"], "condition": item["condition"], "representation": item["representation"], "family": "wrong_schedule", "control_index": index, "score": score})
        for index, score in enumerate(result["phase_scores"], start=1):
            controls.append({"recording_id": item["recording_id"], "condition": item["condition"], "representation": item["representation"], "family": "phase", "control_index": index, "score": score})
    write_csv(output / "ccev_fingerprint_specificity.csv", rows)
    write_csv(output / "ccev_individual_control_scores.csv", controls)
    return {"fingerprints": len(rows), "mismatches": mismatches, "wrong_scores": sum(row["family"] == "wrong_schedule" for row in controls), "phase_scores": sum(row["family"] == "phase" for row in controls), "max_primary_error": max_primary, "max_control_error": max_control}


def replay_w2(templates: Path, fingerprints: Path, handoff: Path, output: Path) -> dict:
    from r6a2.synthesis import phase_randomized
    from r6b0.match import direct_ncc
    from r6b2.projection import project_scores
    from r6e.common import TAU_B_Q18, TAU_N

    manifest = read_csv(handoff / "results" / "fingerprint_manifest.csv")
    stored = read_csv(handoff / "results" / "observed_w2_projection.csv")
    stored_negative = read_csv(handoff / "results" / "negative_control_perturbations.csv")
    by_key = {}
    devices = []
    models = {}
    for row in manifest:
        by_key[(row["condition"], row["recording_id"], row["representation"])] = fingerprints / "fingerprints" / Path(row["relative_path"]).name
        if row["device_key"] not in devices:
            devices.append(row["device_key"])
        models[row["device_key"]] = row["model_id"]
    bank = {}
    table = read_csv(templates / "template_bank_manifest.csv")
    for support in ("full_center", "full_common_origin"):
        primary = next(row for row in table if row["geometry"] == "1920x1080" and row["support"] == support and row["role"] == "primary" and str(row["sessions"]) in {"1", "1.0"})
        primary_array = np.load(templates / primary["relative_path"])
        items = [("codec", "primary", primary_array)]
        for row in table:
            if row["geometry"] == "1920x1080" and row["support"] == support and row["role"] == "wrong" and str(row["sessions"]) in {"1", "1.0"}:
                items.append(("wrong_schedule", f"offset_{int(float(row['schedule_offset']))}", np.load(templates / row["relative_path"])))
        for seed in (61201, 61202, 61203, 61204):
            control, _imaginary, _relative = phase_randomized(primary_array, seed)
            items.append(("phase", f"seed_{seed}", control))
        items.append(("empirical", "historical_donor", None))
        bank[support] = items
    rows = []
    mismatches = 0
    defined = 0
    unavailable = 0
    for condition in ("FULL_CENTER", "FULL_COMMON_ORIGIN"):
        support = "full_center" if condition == "FULL_CENTER" else "full_common_origin"
        for reference in devices:
            for probe in devices:
                reference_native = np.load(by_key[(condition, f"{reference}_R1", "N")])
                probe_grain = np.load(by_key[(condition, f"{probe}_P1", "G")])
                for family, control, template in bank[support]:
                    if template is None:
                        unavailable += 1
                        rows.append({"condition": condition, "reference_device": reference, "probe_device": probe, "family": family, "control": control, "status": "UNAVAILABLE", "match": True})
                        continue
                    projected = project_scores(reference_native, probe_grain, template)
                    previous = next(item for item in stored if item["condition"] == condition and item["reference_device"] == reference and item["probe_device"] == probe and item["family"] == family and item["control"] == control)
                    defined += projected["status"] == "DEFINED"
                    error = abs(float(projected["projected_ncc"]) - float(previous["projected_ncc"]))
                    matched = error <= 1e-12 and projected["status"] == previous["status"]
                    mismatches += not matched
                    rows.append({"condition": condition, "reference_device": reference, "probe_device": probe, "family": family, "control": control, "status": projected["status"], "projected_ncc": projected["projected_ncc"], "observed_ncc": projected["observed_ncc"], "stored_projected_ncc": previous["projected_ncc"], "absolute_difference": error, "match": matched})
    negatives = []
    negative_mismatches = 0
    for reference in devices:
        for probe in devices:
            for condition in ("FULL_CENTER", "FULL_COMMON_ORIGIN"):
                support = "full_center" if condition == "FULL_CENTER" else "full_common_origin"
                template = next(item[2] for item in bank[support] if item[0] == "codec")
                reference_native = np.load(by_key[(condition, f"{reference}_R1", "N")])
                for representation in ("N", "B"):
                    array = np.load(by_key[(condition, f"{probe}_P1", representation)])
                    control = project_scores(reference_native, array, template)
                    delta = float(control["projected_ncc"]) - float(control["observed_ncc"])
                    previous = next(item for item in stored_negative if item["condition"] == condition and item["reference_device"] == reference and item["probe_device"] == probe and item["representation"] == representation)
                    error = abs(abs(delta) - float(previous["absolute_perturbation"]))
                    matched = error <= 1e-12
                    negative_mismatches += not matched
                    threshold = TAU_N if representation == "N" else TAU_B_Q18
                    negatives.append({"condition": condition, "reference_device": reference, "probe_device": probe, "representation": representation, "absolute_perturbation": abs(delta), "stored_absolute_perturbation": previous["absolute_perturbation"], "threshold": threshold, "hypothetical_threshold_change": (float(control["observed_ncc"]) >= threshold) != (float(control["projected_ncc"]) >= threshold), "match": matched})
    write_csv(output / "w2_replayed_projections.csv", rows)
    write_csv(output / "negative_control_replay.csv", negatives)
    return {"defined_projections": defined, "unavailable_empirical": unavailable, "projection_mismatches": mismatches, "negative_rows": len(negatives), "negative_mismatches": negative_mismatches, "negative_threshold_changes": sum(row["hypothetical_threshold_change"] for row in negatives)}


def replay_phase(templates: Path, output: Path) -> dict:
    from r6a2.synthesis import phase_randomized

    spectrum = read_csv(PACKAGE / "manifests" / "spectrum_control_construction.csv")
    bank = read_csv(templates / "template_bank_manifest.csv")
    parents = {}
    hash_matches = numerical = byte_equal = 0
    max_abs = 0.0
    rows = []
    for row in spectrum:
        if row["geometry"] != "1920x1080" or row["support"] not in {"full_center", "full_common_origin"} or str(row["sessions"]) not in {"1", "1.0"}:
            continue
        stored_path = PACKAGE / "phase_controls" / Path(row["relative_path"]).name
        digest = sha256_file(stored_path)
        hash_matches += digest == row["sha256"]
        if row["parent_template_id"] not in parents:
            parent = next(item for item in bank if item["template_id"] == row["parent_template_id"])
            parents[row["parent_template_id"]] = np.load(templates / parent["relative_path"])
        regenerated, _imaginary, _relative = phase_randomized(parents[row["parent_template_id"]], int(float(row["seed"])))
        stored = np.load(stored_path)
        difference = float(np.max(np.abs(regenerated - stored)))
        max_abs = max(max_abs, difference)
        numerical += difference == 0.0
        buffer = io.BytesIO()
        np.save(buffer, regenerated)
        regenerated_bytes = buffer.getvalue()
        same_bytes = regenerated_bytes == stored_path.read_bytes()
        byte_equal += same_bytes
        rows.append({"relative_path": row["relative_path"], "sha256": digest, "historical_hash_match": digest == row["sha256"], "numerical_equal": difference == 0.0, "byte_equal": same_bytes, "max_abs": difference, "w2_member": int(float(row["seed"])) in {61201, 61202, 61203, 61204}})
    write_csv(output / "phase_regeneration_audit.csv", rows)
    return {"files": len(rows), "historical_hash_matches": hash_matches, "numerical_equalities": numerical, "byte_equalities": byte_equal, "max_abs": max_abs, "numpy": np.__version__}


def replay_coordinates() -> dict:
    import unittest

    from pce_scores import signed_shift
    from r6cd.correction import index_from_shift

    failures = []
    for length in (384, 640, 1080):
        for index in (0, 1, length // 2, length // 2 + 1, length - 1):
            shift = -signed_shift(index, length)
            if index_from_shift(shift, length) != index:
                failures.append(f"{index},{length}")
    suite = unittest.defaultTestLoader.discover(str(PACKAGE / "tests"), pattern="test_coordinates.py")
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    return {"historical_shift_roundtrip_failures": failures, "r7_coordinate_tests_run": result.testsRun, "r7_coordinate_failures": len(result.failures) + len(result.errors)}


def replay_integrity(handoff: Path) -> dict:
    freeze = handoff / "r6e_prospective_freeze.zip"
    seal = handoff / "results" / "inference_output_freeze.json"
    before = sha256_file(freeze)
    seal_before = sha256_file(seal)
    payload = json.loads(seal.read_text(encoding="utf-8"))
    after = sha256_file(freeze)
    seal_after = sha256_file(seal)
    return {"freeze_sha256": before, "freeze_matches_preserved_hash": before == FREEZE_SHA, "freeze_unchanged": before == after, "seal_unchanged": seal_before == seal_after, "seal_records_private_validation_absent": payload.get("private_seed_validation_written") is False}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--handoff", required=True, type=Path)
    parser.add_argument("--fingerprints", required=True, type=Path)
    parser.add_argument("--templates", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    prepare_imports()
    work = args.output
    data = work / "extracted"
    handoff = extract(args.handoff, data / "handoff")
    fingerprints = extract(args.fingerprints, data / "fingerprints")
    templates = extract(args.templates, data / "templates")
    output = work / "results"
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "ccev": replay_ccev(templates, fingerprints, handoff, output),
        "w2": replay_w2(templates, fingerprints, handoff, output),
        "phase": replay_phase(templates, output),
        "coordinates": replay_coordinates(),
        "integrity": replay_integrity(handoff),
    }
    (output / "standalone_replay_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
