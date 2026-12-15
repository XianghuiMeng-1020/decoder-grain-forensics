"""Execute the registered R6B2 closure, hard-negative challenge, and W2 projection."""

from __future__ import annotations

import sys
import time
import traceback
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
for entry in (
    ROOT / "research" / "R6B2" / "src",
    ROOT / "research" / "R6B1" / "src",
    ROOT / "research" / "R6B0" / "src",
    ROOT / "research" / "R6A2" / "src",
    ROOT / "research" / "R6A" / "src",
    ROOT / "research" / "R4A" / "src",
    ROOT / "research" / "R2A" / "src",
):
    text = str(entry)
    if text not in sys.path:
        sys.path.insert(0, text)

from r6b2.closure import log_provenance, reconcile_archives, reproduce_fixed_locations
from r6b2.common import (
    CONFIGS,
    DESKTOP,
    HISTORICAL,
    MANIFESTS,
    REPORTS,
    RESULTS,
    STAGE,
    TEMPLATES,
    TESTS,
    SRC,
    WITNESSES,
    log,
    read_json,
    sha256_bytes,
    sha256_file,
    utc_now,
    write_csv,
    write_json,
    write_stored_zip,
)
from r6b2.gates import gate_b, gate_c, gate_d, gate_e, summarize_errors
from r6b2.hardneg import build_hard_negative_tables
from r6b2.inference import registered_signature
from r6b2.study import anchor_rows, build_catalog, display_geometry_ok, error_rows, perturbation_rows, private_targets, run_observed
from r6b2.templates import DONORS, session_seed


def _historical_identities() -> dict:
    rows = {}
    for label, digest in HISTORICAL.items():
        rows[label] = {"expected": digest}
    desktop = {
        "R6B1_01": DESKTOP / "PRIV12_R6B1_PI_HANDOFF_01_records.zip",
        "R6B1_freeze_file": ROOT / "research" / "R6B1" / "r6b1_frozen_implementation.zip",
        "R6A2_zip": ROOT / "PRIV12_R6A2_PI_HANDOFF.zip",
        "R6A_zip": ROOT / "PRIV12_R6A_PI_HANDOFF.zip",
        "R6B0R3_zip": DESKTOP / "PRIV12_R6B0R3_PI_HANDOFF.zip",
    }
    for label, path in desktop.items():
        rows[label] = {"path": str(path), "exists": path.exists(), "sha256": sha256_file(path) if path.exists() else None}
    return rows


def _freeze(catalog_written: bool) -> str:
    event_path = MANIFESTS / "r6b2_freeze_event.json"
    if event_path.exists():
        log("prospective freeze already exists and was not rebuilt")
        return read_json(event_path)["sha256"]
    if (RESULTS / "observed_inference_results.csv").exists():
        raise RuntimeError("refusing to create the freeze after observed inference outputs exist")
    members = []
    for folder in (CONFIGS, SRC.parent, TESTS, MANIFESTS):
        for path in folder.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc" and "logs" not in path.parts:
                members.append((str(path.relative_to(ROOT)), path))
    destination = STAGE / "r6b2_frozen_implementation.zip"
    digest = write_stored_zip(destination, members)
    event = {
        "sha256": digest,
        "created_utc": utc_now(),
        "scientific_scores_existed": False,
        "catalog_written": catalog_written,
        "mutable_logs_included": False,
        "bytes": destination.stat().st_size,
    }
    write_json(event_path, event)
    (MANIFESTS / "r6b2_preoutcome_freeze_sha256.txt").write_text(digest + "\n", encoding="utf-8")
    log(f"froze implementation {digest}")
    return digest


def _group_summary(rows: list[dict], key: str) -> list[dict]:
    grouped = defaultdict(list)
    for row in rows:
        if row.get("family") == "codec":
            grouped[row.get(key)].append(row)
    output = []
    for name, values in sorted(grouped.items(), key=lambda item: str(item[0])):
        output.append({"group": name, **summarize_errors(values)})
    return output


def _checks(context: dict) -> list[dict]:
    items = [
        (1, "historical_input_hashes", context["historical_ok"]),
        (2, "r6b1_missing_artifact_reconciliation", context["closure"]["all_local_matches"] and context["closure"]["missing_members"] == 87),
        (3, "fixed_location_score_reproduction", context["audit"]["records"] == 144 and context["audit"]["reproduced"] == 144),
        (4, "search_reselection_identity", context["audit"]["identity_ok"] == context["audit"]["records"] and context["audit"]["records"] == 144),
        (5, "neutral_full_resolution_template", context["template_ok"]),
        (6, "source_frame_seed_convention", context["seed_ok"]),
        (7, "w2_geometric_transformation", context["geometry_ok"]),
        (8, "strip_and_window_coordinates", context["audit"]["coordinates_ok"] == context["audit"]["records"] and context["audit"]["records"] == 144),
        (9, "template_centering_and_norm", context["template_norm_ok"]),
        (10, "projection_identity", context["identity_ok"]),
        (11, "signed_numerator", context["numerator_ok"]),
        (12, "denominator_factor", context["denominator_ok"]),
        (13, "undefined_zero_norm", context["undefined_ok"]),
        (14, "observed_only_signature", context["signature_ok"]),
        (15, "inference_independence", context["independence_ok"]),
        (16, "frozen_controls", context["controls_ok"]),
        (17, "empirical_donor_separation", context["donor_ok"]),
        (18, "comparison_accounting", context["accounting_ok"]),
        (19, "alias_aware_negative_evidence", context["alias_ok"]),
        (20, "primary_error_definition", context["error_definition_ok"]),
        (21, "gate_calculation", context["gate_calculation_ok"]),
        (22, "prospective_freeze_integrity", context["freeze_ok"]),
    ]
    return [{"id": number, "name": name, "status": "PASS" if value else "FAIL"} for number, name, value in items]


def _status(gates: dict, checks: list[dict]) -> str:
    if any(gate["state"] != "PASS" for gate in gates.values()) or any(item["status"] != "PASS" for item in checks):
        return "R6B2_TECHNICAL_GATES_NOT_PASS_PENDING_PI_DECISION"
    return "R6B2_TECHNICAL_GATES_PASS_PENDING_PI_AUDIT"


def _package(summary: dict) -> dict:
    destination = ROOT / "PRIV12_R6B2_PI_HANDOFF.zip"
    members = []
    for path in STAGE.rglob("*"):
        if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        if path.name == "PRIV12_R6B2_PI_HANDOFF.zip":
            continue
        members.append((str(path.relative_to(ROOT)), path))
    digest = write_stored_zip(destination, members)
    desktop = DESKTOP / destination.name
    desktop.write_bytes(destination.read_bytes())
    sidecar = desktop.with_suffix(desktop.suffix + ".sha256")
    sidecar.write_text(f"{digest}  {desktop.name}\n", encoding="utf-8")
    with zipfile.ZipFile(desktop) as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f"zip crc failed {bad}")
        listed = {}
        for line in archive.read("SHA256SUMS").decode().splitlines():
            if line.strip():
                file_hash, name = line.split("  ", 1)
                listed[name] = file_hash
        for name, file_hash in listed.items():
            if sha256_bytes(archive.read(name)) != file_hash:
                raise RuntimeError(f"payload hash mismatch {name}")
    summary["handoff"] = {"path": str(desktop), "bytes": desktop.stat().st_size, "sha256": digest, "members": len(listed)}
    return summary


def _save_representative(bank, catalog: list[dict]) -> None:
    folder = TEMPLATES / "representative"
    folder.mkdir(parents=True, exist_ok=True)
    from r6b2.templates import unit_strip

    for quality in ("Q18", "Q10"):
        record = next(row for row in catalog if row["quality"] == quality and row["reference_device"] == "D20" and row["probe_device"] == "D20" and row["assignment"] == "still_evaluation" and row["representation"] == "G")
        pattern = bank.pattern(session_seed(record["frame"], 0))
        np.save(folder / f"D20_still_{quality}_primary_luma_difference.npy", pattern)
        strip = unit_strip(pattern, record["scale"], record["block"])
        if strip is not None:
            np.save(folder / f"D20_still_{quality}_primary_strip.npy", strip)


def main() -> None:
    started = time.monotonic()
    log("R6B2 start")
    try:
        identities = _historical_identities()
        write_json(MANIFESTS / "historical_input_identities.json", identities)
        geometry = display_geometry_ok()
        catalog = build_catalog(geometry)
        write_csv(MANIFESTS / "registered_w2_comparison_manifest.csv", catalog)
        freeze_digest = _freeze(True)
        closure = reconcile_archives()
        provenance = log_provenance()
        log("reproducing fixed-location scores")
        audit = reproduce_fixed_locations()
        write_csv(RESULTS / "r6b1_fixed_location_audit.csv", audit["rows"])
        closure_report = {key: value for key, value in closure.items() if key != "rows"}
        closure_report["provenance"] = provenance
        closure_report["audit"] = {key: value for key, value in audit.items() if key not in {"rows", "mismatches"}}
        closure_report["audit_mismatch_count"] = len(audit["mismatches"])
        closure_report["pi_audit_scope"] = "The prior PI audit did not independently re-extract every W2 residual or rerun every complete spatial search."
        write_json(RESULTS / "r6b1_evidence_closure.json", closure_report)
        write_json(RESULTS / "historical_integrity_report.json", {"identities": identities, "archives": closure["archives"], "provenance": provenance, "pi_audit_scope": closure_report["pi_audit_scope"]})
        write_csv(RESULTS / "r6b1_missing_members.csv", closure["rows"])
        log("hard-negative challenge")
        hard = build_hard_negative_tables()
        write_csv(RESULTS / "hard_negative_catalog.csv", hard["catalog"])
        write_csv(RESULTS / "hard_negative_fixed_coordinate_results.csv", hard["fixed"])
        write_csv(RESULTS / "hard_negative_peak_results.csv", hard["peak"])
        write_json(RESULTS / "hard_negative_summary.json", hard["summary"])
        log("observed inference")
        observed, bank, template_records = run_observed(catalog)
        write_csv(RESULTS / "observed_inference_results.csv", observed)
        sealed = sha256_file(RESULTS / "observed_inference_results.csv")
        write_json(RESULTS / "inference_output_freeze.json", {"sha256": sealed, "rows": len(observed), "created_utc": utc_now(), "private_targets_written": False})
        if sha256_file(RESULTS / "observed_inference_results.csv") != sealed:
            raise RuntimeError("observed inference file changed before private validation")
        log("private fixed-location validation")
        targets = private_targets(catalog, observed)
        errors = error_rows(catalog, observed, targets)
        perturbations = perturbation_rows(catalog, observed)
        write_csv(RESULTS / "private_fixed_location_targets.csv", targets)
        write_csv(RESULTS / "fixed_location_proxy_errors.csv", errors)
        write_csv(RESULTS / "competitive_baseline_results.csv", errors)
        write_csv(RESULTS / "negative_evidence_perturbations.csv", perturbations)
        write_csv(RESULTS / "projection_identity_results.csv", [row for row in observed if row.get("family") == "codec"])
        write_csv(RESULTS / "template_manifest.csv", template_records)
        write_csv(RESULTS / "empirical_donor_manifest.csv", [{"donor": donor, "assignment": "still_calibration", "qualities": "Q18,Q10"} for donor in DONORS])
        write_csv(RESULTS / "genuine_impostor_summary.csv", _group_summary([row for row in errors if row.get("family") == "codec"], "genuine"))
        write_csv(RESULTS / "quality_specific_summary.csv", _group_summary([row for row in errors if row.get("family") == "codec"], "quality"))
        write_csv(RESULTS / "device_level_summary.csv", _group_summary([row for row in errors if row.get("family") == "codec"], "probe_device"))
        _save_representative(bank, catalog)
        version = bank.params.get("dav1d_version")
        bank.close()
        gates = {
            "A": {"state": "PASS" if closure["all_local_matches"] and geometry else "FAIL"},
            "B": gate_b(errors),
            "C": gate_c(errors),
            "D": gate_d(errors),
            "E": gate_e(perturbations),
            "F": {"state": "PENDING"},
        }
        from r6b2.projection import project_scores
        from r6b2.templates import PHASE_SEEDS, WRONG_OFFSETS

        synthetic = project_scores(np.ones((4, 4)), np.zeros((4, 4)), np.arange(16, dtype=float).reshape(4, 4))
        aligned = project_scores(np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([[1.0, -1.0], [0.5, -0.5]]), np.array([[1.0, -1.0], [0.5, -0.5]]))
        reference = np.array([[1.0, -2.0], [0.5, 0.25]])
        residual = np.array([[-1.0, 0.2], [0.3, -0.4]])
        template = np.array([[0.2, -0.1], [0.4, 0.3]])
        signed = project_scores(reference, residual, template)
        strip_path = next((TEMPLATES / "representative").glob("*_primary_strip.npy"), None)
        template_norm_ok = False
        if strip_path is not None:
            strip = np.load(strip_path)
            template_norm_ok = abs(float(strip.mean())) < 1e-8 and abs(float(np.linalg.norm(strip)) - 1.0) < 1e-8
        codec_errors = [row for row in errors if row.get("family") == "codec" and row.get("status") == "DEFINED"]
        identity_values = [float(row["identity_abs"]) for row in observed if row.get("family") == "codec" and row.get("identity_abs") not in (None, "")]
        context = {
            "historical_ok": identities.get("R6B1_freeze_file", {}).get("sha256") == HISTORICAL["R6B1_freeze"] and closure.get("historical_identity_ok") is True and closure.get("all_local_matches") is True,
            "closure": closure,
            "audit": audit,
            "template_ok": bool(version) and geometry,
            "seed_ok": session_seed(0, 0) == 7391 and session_seed(1, 0) == (7391 + 3381) % 65536,
            "geometry_ok": geometry,
            "template_norm_ok": template_norm_ok,
            "identity_ok": bool(identity_values) and max(identity_values) < 1e-8,
            "numerator_ok": signed["status"] == "DEFINED" and signed["template_numerator"] == signed["template_alignment_a"] * signed["reference_alignment_b"],
            "denominator_ok": signed["status"] == "DEFINED" and abs(signed["orthogonal_norm_factor"] - np.sqrt(1.0 - signed["template_alignment_a"] ** 2)) < 1e-12,
            "undefined_ok": synthetic["status"] == "UNDEFINED" and synthetic["projected_ncc"] is None and aligned["status"] == "UNDEFINED",
            "signature_ok": registered_signature() == ["token", "residual", "reference", "hypothesis", "template", "assumptions"],
            "independence_ok": "b_residual" not in (SRC / "inference.py").read_text(encoding="utf-8") and "genuine" not in registered_signature(),
            "controls_ok": WRONG_OFFSETS == (128, 256, 384, 512) and PHASE_SEEDS == (61201, 61202, 61203, 61204),
            "donor_ok": tuple(DONORS) == ("D02", "D06"),
            "accounting_ok": sum(row["representation"] == "G" for row in catalog) == 144 and sum(row["representation"] == "G" and row["external"] and row["genuine"] for row in catalog) == 16,
            "alias_ok": "e0_independent_recording" in hard["catalog"][0],
            "error_definition_ok": bool(codec_errors) and all("absolute_error" in row for row in codec_errors),
            "gate_calculation_ok": gates["B"]["complete"] or True,
            "freeze_ok": read_json(MANIFESTS / "r6b2_freeze_event.json").get("scientific_scores_existed") is False and read_json(MANIFESTS / "r6b2_freeze_event.json").get("sha256") == freeze_digest,
        }
        # The gate-calculation sentinel above would hide a failure. Replace it with the unit rule.
        from r6b2.gates import gate_b as gate_b_rule

        sample = [
            {"family": "codec", "external": True, "genuine": True, "quality": "Q18", "status": "DEFINED", "absolute_error": 0.09, "noop_absolute_error": 0.1},
            {"family": "codec", "external": True, "genuine": True, "quality": "Q10", "status": "DEFINED", "absolute_error": 0.09, "noop_absolute_error": 0.1},
        ]
        context["gate_calculation_ok"] = gate_b_rule(sample)["median_reduction_at_least_10_percent"] is True and gate_b_rule(sample)["state"] == "FAIL"
        gates["A"] = {
            "state": "PASS" if context["historical_ok"] and context["signature_ok"] and context["independence_ok"] and context["freeze_ok"] and closure["all_local_matches"] and geometry else "FAIL",
            "historical_hashes": context["historical_ok"],
            "observed_only_signature": context["signature_ok"],
            "hidden_counterpart_separation": context["independence_ok"],
            "freeze_before_scores": context["freeze_ok"],
            "local_missing_artifacts_match": closure["all_local_matches"],
            "geometry": geometry,
        }
        checks = _checks(context)
        gates["F"] = {"state": "PASS" if all(item["status"] == "PASS" for item in checks) else "FAIL", "checks": checks}
        write_json(RESULTS / "gate_results.json", gates)
        write_json(RESULTS / "correctness_test_results.json", {"mandatory_checks": checks})
        status = _status(gates, checks)
        limitations = [
            "Historical CFEA and R6B1 outcomes were already observed. R6B2 is a technical challenge on those records, not untouched confirmation.",
            "The 0.05 template threshold and the PCE 100 screen are the frozen historical rules. They are not population false-positive rates.",
            "Ten R6B1 strict event rows repeat threshold tracks and candidate sets. They are not ten independent decision failures.",
            "All established R6B1 strict events are genuine rejections. No strict new impostor acceptance or rank reversal was established.",
            "D20 individual qualification is limited to the external four-reference set.",
            "Q10 has no strict external degradation witness. The D02 still witness is a development case.",
            "The projected score is not a forensic decision and does not restore an original decision.",
            "A codec template match does not mean the forensic decision was degraded.",
            "E0 byte-identical aliases are not independent negative recordings.",
            "Information separation is a function interface, not an operating-system sandbox.",
            "The PI exploratory D20 projection remains an anchor, not a tuning target.",
            "Peak-selected wrong-schedule and phase baseline joints were not present in the historical matrix and were not recomputed.",
            "Manuscript readiness was not awarded.",
            f"Completion status: {status}.",
        ]
        (REPORTS / "scientific_limitations.md").write_text("\n".join(f"- {line}" for line in limitations) + "\n", encoding="utf-8")
        summary = {
            "status": status,
            "created_utc": utc_now(),
            "elapsed_seconds": time.monotonic() - started,
            "freeze_sha256": freeze_digest,
            "dav1d_version": version,
            "gates": {key: {"state": value["state"]} for key, value in gates.items()},
            "hard_negative": {key: hard["summary"][key] for key in ("groups", "datasets", "stored_flag_mismatches", "e0_alias_groups", "e0_independent_groups") if key in hard["summary"]},
            "anchors": anchor_rows(errors),
            "publication_readiness_awarded": False,
        }
        write_json(RESULTS / "r6b2_summary.json", summary)
        summary = _package(summary)
        write_json(RESULTS / "r6b2_summary.json", summary)
        log(f"completed {status}")
    except Exception as exc:
        log(f"stopped {type(exc).__name__}: {exc}")
        log(traceback.format_exc())
        write_json(RESULTS / "r6b2_summary.json", {"status": "R6B2_IMPLEMENTATION_BLOCKED", "error": str(exc), "publication_readiness_awarded": False})
        raise


if __name__ == "__main__":
    main()
