"""Assemble the R7C evidence package. Historical files are copied, not edited."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import subprocess
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
R7C = ROOT / "research" / "R7C"
PKG = R7C / "reproducibility"
RESULTS = R7C / "results"
REPORTS = R7C / "reports"
IMMUTABLE = R7C / "immutable"
R7_LEDGER = ROOT / "research" / "R7" / "results" / "cross_stage_mechanism_ledger.csv"
R7_IDENTITY = ROOT / "research" / "R7" / "results" / "implementation_identity_ledger.csv"
FREEZE = ROOT / "research" / "R6E" / "r6e_prospective_freeze.zip"

MODULES = [
    "research/R1A/src/metrics.py",
    "research/R2A/src/pce_scores.py",
    "research/R2A/src/common.py",
    "research/R2A/third_party/prnu-python/prnu/__init__.py",
    "research/R2A/third_party/prnu-python/prnu/functions.py",
    "research/R2A/third_party/prnu-python/requirements.txt",
    "research/R2B/src/r2b/__init__.py",
    "research/R2B/src/r2b/codec.py",
    "research/R2B/src/r2b/geometry.py",
    "research/R2B/src/r2b/prnu_local.py",
    "research/R2B/src/r2b/common.py",
    "research/R2B/src/r2b/rules.py",
    "research/R3A/src/r3a/__init__.py",
    "research/R3A/src/r3a/inventory.py",
    "research/R3A/src/r3a/common.py",
    "research/R3A/src/r3a/rules.py",
    "research/R4A/src/r4a/__init__.py",
    "research/R4A/src/r4a/metrics.py",
    "research/R4A/src/r4a/protocol.py",
    "research/R4AR/src/r4ar/__init__.py",
    "research/R4AR/src/r4ar/availability.py",
    "research/R4AR/src/r4ar/protocol.py",
    "research/R4B/src/r4b/__init__.py",
    "research/R4B/src/r4b/yuv.py",
    "research/R5/src/r5/__init__.py",
    "research/R5/src/r5/protocol.py",
    "research/R5/src/r5/acquire.py",
    "research/R5/src/r5/common.py",
    "research/R6A/src/r6a/__init__.py",
    "research/R6A/src/r6a/schedule.py",
    "research/R6A/src/r6a/common.py",
    "research/R6A/src/r6a/protocol.py",
    "research/R6A2/src/r6a2/__init__.py",
    "research/R6A2/src/r6a2/inference.py",
    "research/R6A2/src/r6a2/synthesis.py",
    "research/R6A2/src/r6a2/pipeline.py",
    "research/R6A2/src/r6a2/protocol.py",
    "research/R6A2/src/r6a2/common.py",
    "research/R6A2/src/r6a2/cohort.py",
    "research/R6B0/src/r6b0/__init__.py",
    "research/R6B0/src/r6b0/match.py",
    "research/R6B0/src/r6b0/protocol.py",
    "research/R6B0/src/r6b0/common.py",
    "research/R6B2/src/r6b2/__init__.py",
    "research/R6B2/src/r6b2/projection.py",
    "research/R6B2/src/r6b2/hardneg.py",
    "research/R6B2/src/r6b2/common.py",
    "research/R6CD/src/r6cd/__init__.py",
    "research/R6CD/src/r6cd/forensics.py",
    "research/R6CD/src/r6cd/correction.py",
    "research/R6CD/src/r6cd/common.py",
    "research/R6CD/tests/test_r6cd.py",
    "research/R6CD_R/src/r6cdr/__init__.py",
    "research/R6CD_R/src/r6cdr/pipeline.py",
    "research/R6CD_R/src/r6cdr/provenance.py",
    "research/R6CD_R/src/r6cdr/common.py",
    "research/R6E/src/r6e/__init__.py",
    "research/R6E/src/r6e/evaluate.py",
    "research/R6E/src/r6e/common.py",
    "research/R6E/src/r6e/cohort.py",
    "research/R6E/src/r6e/pipeline.py",
    "research/R6E/src/r6e/closure.py",
    "research/R7/src/r7/__init__.py",
    "research/R7/src/r7/coordinates.py",
    "research/R7/tests/test_coordinates.py",
    "environment/requirements.txt",
    "environment/requirements-historical.txt",
]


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


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def copy_payloads() -> list[dict]:
    if PKG.exists():
        shutil.rmtree(PKG)
    frozen = {}
    with zipfile.ZipFile(FREEZE) as archive:
        for info in archive.infolist():
            if info.filename != "SHA256SUMS":
                frozen["research/R6E/" + info.filename] = hashlib.sha256(archive.read(info.filename)).hexdigest()
    previous = {row["relative_path"]: row["working_tree_sha256"] for row in read_csv(R7_IDENTITY)}
    rows = []
    for relative in MODULES:
        source = ROOT / relative
        destination = PKG / "historical" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        digest = sha256_file(destination)
        if relative in frozen and digest == frozen[relative]:
            kind = "exact_historically_frozen_implementation"
        elif relative.startswith("research/R7C/"):
            kind = "current_replay_wrapper"
        else:
            kind = "historical_working_tree_implementation"
        rows.append({
            "relative_path": relative,
            "sha256": digest,
            "r7_ledger_sha256": previous.get(relative, ""),
            "matches_r7_ledger": previous.get(relative, digest) == digest if relative in previous else "",
            "implementation_class": kind,
            "prnu_commit": "91e1585a39287e26f9e770b71cf9124c35d9248d" if "prnu" in relative or relative.endswith("r6b0/protocol.py") else "",
        })
    replay = R7C / "replay" / "replay.py"
    replay_copy = PKG / "replay" / "replay.py"
    replay_copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(replay, replay_copy)
    rows.append({"relative_path": "replay/replay.py", "sha256": sha256_file(replay_copy), "r7_ledger_sha256": "", "matches_r7_ledger": "", "implementation_class": "current_replay_wrapper", "prnu_commit": ""})
    (PKG / "tests").mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "research" / "R7" / "tests" / "test_coordinates.py", PKG / "tests" / "test_coordinates.py")
    (PKG / "environment").mkdir(parents=True, exist_ok=True)
    (PKG / "manifests").mkdir(parents=True, exist_ok=True)
    for name in ("requirements.txt", "requirements-historical.txt"):
        shutil.copy2(ROOT / "environment" / name, PKG / "environment" / name)
    spectrum = ROOT / "research" / "R6A2" / "manifests" / "spectrum_control_construction.csv"
    shutil.copy2(spectrum, PKG / "manifests" / "spectrum_control_construction.csv")
    phase_rows = []
    for row in read_csv(spectrum):
        if row["geometry"] == "1920x1080" and row["support"] in {"full_center", "full_common_origin"} and str(row["sessions"]) in {"1", "1.0"}:
            source = ROOT / row["relative_path"]
            target = PKG / "phase_controls" / Path(row["relative_path"]).name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            phase_rows.append({"name": target.name, "sha256": sha256_file(target), "recorded_sha256": row["sha256"], "match": sha256_file(target) == row["sha256"]})
    bank = read_csv(ROOT / "research" / "R6A2" / "manifests" / "template_bank_manifest.csv")
    for row in bank:
        if row["geometry"] == "1920x1080" and row["support"] in {"full_center", "full_common_origin"} and row["role"] == "primary" and str(row["sessions"]) in {"1", "1.0"}:
            target = PKG / "phase_controls" / "parents" / Path(row["relative_path"]).name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / row["relative_path"], target)
    write_csv(RESULTS / "implementation_identity_ledger.csv", rows)
    write_csv(RESULTS / "phase_array_copy_audit.csv", phase_rows)
    return rows


def correct_coordinates() -> dict:
    stages = [
        ("R6E", ROOT / "research" / "R6E" / "results" / "forensic_score_matrices.csv", ROOT / "research" / "R7" / "results" / "r6e_forensic_score_matrices_coordinate_reconciled.csv"),
        ("R6CD-R", ROOT / "research" / "R6CD_R" / "results" / "forensic_score_matrices.csv", ROOT / "research" / "R7" / "results" / "r6cdr_forensic_score_matrices_coordinate_reconciled.csv"),
    ]
    checked = changed = score_changes = 0
    for _label, original_path, reconciled_path in stages:
        original = read_csv(original_path)
        reconciled = read_csv(reconciled_path)
        if len(original) != len(reconciled):
            raise RuntimeError(f"row count changed for {_label}")
        for left, right in zip(original, reconciled):
            checked += 1
            if left.get("pce") != right.get("pce") or left.get("ncc") != right.get("ncc"):
                score_changes += 1
    source = read_csv(ROOT / "research" / "R7" / "results" / "r6cdr_forensic_score_matrices_coordinate_reconciled.csv")
    corrected = []
    for row in source:
        item = dict(row)
        if item["score_setting"] == "common_HBB" and item["quantity"] == "fixed_H0":
            item["quantity"] = "common_HBB"
            changed += 1
        corrected.append(item)
    for left, right in zip(source, corrected):
        for key, value in left.items():
            if key != "quantity" and value != right[key]:
                score_changes += 1
    write_csv(RESULTS / "r6cdr_forensic_score_matrices_quantity_corrected.csv", corrected)
    return {"historical_score_rows": checked, "quantity_rows_corrected": changed, "score_or_coordinate_changes": score_changes}


def count_profile(path: Path, profile: str, encoder: str, cohort: str, identity_basis: str, availability_mode: str = "A") -> list[dict]:
    rows = read_csv(path)
    digest = sha256_file(path)
    output = []
    present = [row for row in rows if row.get("profile", profile) == profile or "profile" not in row]
    if "profile" in rows[0]:
        present = [row for row in rows if row["profile"] == profile]
    for condition in sorted({row["condition"] for row in present}):
        for setting in sorted({row["score_setting"] for row in present if row["condition"] == condition}):
            for threshold in ("30", "60", "100"):
                chosen = [row for row in present if row["condition"] == condition and row["score_setting"] == setting and str(row["threshold"]) == threshold and row.get("availability_mode", availability_mode) == availability_mode]
                if not chosen:
                    continue
                groups = {(row["reference_device"], row["probe_device"]) for row in chosen}
                genuine = [row for row in chosen if row["relation"] == "genuine"]
                different = [row for row in chosen if row["relation"] != "genuine"]
                output.append({
                    "profile": profile,
                    "encoder_configuration": encoder,
                    "source_cohort": cohort,
                    "spatial_support": condition,
                    "score_setting": setting,
                    "diagnostic_threshold": threshold,
                    "availability_mode": availability_mode,
                    "genuine_denominator": len(genuine),
                    "different_device_denominator": len(different),
                    "comparison_groups": len(groups),
                    "joint_crossings": sum(row["label"] == "JOINT_DECODER_DEPENDENT_CROSSING" for row in chosen),
                    "genuine_joint_crossings": sum(row["label"] == "JOINT_DECODER_DEPENDENT_CROSSING" and row["relation"] == "genuine" for row in chosen),
                    "different_device_joint_crossings": sum(row["label"] == "JOINT_DECODER_DEPENDENT_CROSSING" and row["relation"] != "genuine" for row in chosen),
                    "base_persistent_crossings": sum(row["label"] == "BASE_PERSISTENT_CROSSING" for row in chosen),
                    "artifact_path": path.resolve().relative_to(ROOT).as_posix(),
                    "artifact_sha256": digest,
                    "profile_identity_basis": identity_basis,
                    "availability": "RECOVERED_FROM_ORIGINAL_ASSESSMENT",
                })
    return output


def profiles() -> list[dict]:
    d0_encoder = "SVT-AV1 Encoder Lib v4.3.0; preset 6; CRF 18; film-grain=8:film-grain-denoise=0:keyint=-1:scd=0:lp=1"
    d1_encoder = "SVT-AV1 Encoder Lib v4.3.0; preset 6; CRF 18; film-grain=8:film-grain-denoise=1:keyint=-1:scd=0:lp=1"
    aom_encoder = "AOMedia Project AV1 Encoder 3.12.1; cpu-used 6; CQ 28; denoise-noise-level=8; passes=1; end-usage=q"
    r5_cohort = "R5 FloreView confirmation cohort FV_D04,FV_D10,FV_D15,FV_D19,FV_D23,FV_D39"
    r6e_cohort = "R6E new FloreView devices FV_D09,FV_D26,FV_D29,FV_D32,FV_D34,FV_D36,FV_D38,FV_D41"
    rows = []
    rows.extend(count_profile(ROOT / "research" / "R5" / "results" / "assessment_labels.csv", "SVT-D0", d0_encoder, r5_cohort, "The assessment file has no profile column. The R5 encoder manifest records E1-Q18-D0 with film-grain-denoise=0, and the scorer loads the B and G fingerprints of that encode."))
    rows.extend(count_profile(ROOT / "research" / "R6CD" / "results" / "assessment_labels.csv", "SVT-D1", d1_encoder, r5_cohort, "The assessment profile column is SVT-D1."))
    rows.extend(count_profile(ROOT / "research" / "R6CD_R" / "results" / "assessment_labels.csv", "AOM-E1", aom_encoder, r5_cohort, "The assessment profile column is AOM-E1."))
    rows.extend(count_profile(ROOT / "research" / "R6E" / "results" / "assessment_labels.csv", "SVT-D0", d0_encoder, r6e_cohort, "The assessment profile column is SVT-D0."))
    if not rows:
        rows.append({"profile": "SVT-D0", "availability": "UNAVAILABLE", "artifact_path": "", "artifact_sha256": ""})
    write_csv(RESULTS / "cross_stage_profile_ledger.csv", rows)
    return rows


def preserve_r7_ledger() -> str:
    IMMUTABLE.mkdir(parents=True, exist_ok=True)
    target = IMMUTABLE / "R7_cross_stage_mechanism_ledger.csv"
    shutil.copy2(R7_LEDGER, target)
    return sha256_file(target)


def claims(profile_rows: list[dict], replay: dict) -> None:
    def pick(profile, cohort_fragment, condition, setting="fixed_H0", threshold="100"):
        return next(row for row in profile_rows if row["profile"] == profile and cohort_fragment in row["source_cohort"] and row["spatial_support"] == condition and row["score_setting"] == setting and row["diagnostic_threshold"] == threshold)

    d0_center = pick("SVT-D0", "R5", "FULL_CENTER")
    d0_origin = pick("SVT-D0", "R5", "FULL_COMMON_ORIGIN")
    d1_center = pick("SVT-D1", "R5", "FULL_CENTER")
    d1_origin = pick("SVT-D1", "R5", "FULL_COMMON_ORIGIN")
    aom_center = pick("AOM-E1", "R5", "FULL_CENTER")
    aom_origin = pick("AOM-E1", "R5", "FULL_COMMON_ORIGIN")
    e_center = pick("SVT-D0", "R6E", "FULL_CENTER")
    e_origin = pick("SVT-D0", "R6E", "FULL_COMMON_ORIGIN")
    seeds = read_csv(ROOT / "research" / "R6CD_R" / "results" / "private_seed_hypothesis_validation.csv")
    order = sum(row["order_agreement"] == "true" for row in seeds)
    multiset = sum(row["multiset_agreement"] == "true" for row in seeds)
    rows = [
        claim("CIFE-DECODER", "Decoder grain on one bitstream can create shared fixed-location evidence between recordings.", "R6E", e_center["artifact_path"], f"FULL_CENTER different-device joint {e_center['different_device_joint_crossings']}/{e_center['different_device_denominator']}; FULL_COMMON_ORIGIN {e_origin['different_device_joint_crossings']}/{e_origin['different_device_denominator']}", "CONDITIONALLY_SUPPORTED", "Diagnostic counts are not population false-positive rates."),
        claim("CFEA-COUNTERFACTUAL", "The grain-disabled decode of the same bitstream is the counterfactual used by the joint label.", "R6E", "research/R6E/results/assessment_labels.csv", f"genuine joint {e_center['genuine_joint_crossings']}/{e_center['genuine_denominator']} at FULL_CENTER fixed H0 PCE 100", "CONDITIONALLY_SUPPORTED", "FV_D34 genuine comparison has no registered crossing."),
        claim("CFEA-DECOMPOSITION", "Stored component records separate BB, DB, BD, DD and GG contributions at the registered coordinates.", "R6E", "research/R6E/results/correlation_component_results.csv", "384 stored rows contain C_BB, C_DB, C_BD, C_DD and C_GG, which is 1920 component values", "CONDITIONALLY_SUPPORTED", "The decomposition is the registered CFEA partition, not a new attribution method."),
        claim("CFEA-JOINT", "Joint crossings require the grain-enabled score to cross while the grain-disabled score does not.", "R6E", e_center["artifact_path"], f"joint {e_center['joint_crossings']}/{e_center['comparison_groups']} at FULL_CENTER", "CONDITIONALLY_SUPPORTED", "Mixed component rows remain separate from the joint label."),
        claim("SPATIAL", "A constant-carrier fixture isolates spatial support.", "R6CD", "research/R6CD/results/synthetic_fixture_note.json", "spatial_support recorded PASS", "CONDITIONALLY_SUPPORTED", "The fixture does not establish every content-dependent grain model."),
        claim("SVT-D1", "SVT-D1, with film-grain-denoise=1, has its own fixed-H0 PCE-100 counts on the historical six-device cohort.", "R6CD", d1_center["artifact_path"], f"FULL_CENTER {d1_center['joint_crossings']}/{d1_center['comparison_groups']}; FULL_COMMON_ORIGIN {d1_origin['joint_crossings']}/{d1_origin['comparison_groups']}", "CONDITIONALLY_SUPPORTED", "These counts are SVT-D1. They are not an SVT-D0 result."),
        claim("SVT-D0", "The R5 assessment artifact supplies the historical SVT-D0 fixed-H0 PCE-100 counts.", "R5", d0_center["artifact_path"], f"FULL_CENTER joint {d0_center['joint_crossings']}/{d0_center['comparison_groups']}, genuine {d0_center['genuine_joint_crossings']}/{d0_center['genuine_denominator']}, different-device {d0_center['different_device_joint_crossings']}/{d0_center['different_device_denominator']}; FULL_COMMON_ORIGIN joint {d0_origin['joint_crossings']}/{d0_origin['comparison_groups']}, genuine {d0_origin['genuine_joint_crossings']}/{d0_origin['genuine_denominator']}, different-device {d0_origin['different_device_joint_crossings']}/{d0_origin['different_device_denominator']}", "CONDITIONALLY_SUPPORTED", "Recovered from the R5 assessment and the D0 encoder manifest. Not inferred from D1."),
        claim("AOM", "AOM-E1 produces diagnostic joint crossings on the same six-device cohort.", "R6CD-R", aom_center["artifact_path"], f"FULL_CENTER {aom_center['joint_crossings']}/{aom_center['comparison_groups']}; FULL_COMMON_ORIGIN {aom_origin['joint_crossings']}/{aom_origin['comparison_groups']}", "CONDITIONALLY_SUPPORTED", "AOM CQ 28 was not quality-matched to SVT CRF 18."),
        claim("AOM-SEED", "AOM grain seeds match the registered multiset and not the registered order.", "R6CD-R", "research/R6CD_R/results/private_seed_hypothesis_validation.csv", f"order {order}/{len(seeds)}; multiset {multiset}/{len(seeds)}", "CONDITIONALLY_SUPPORTED", "Multiset agreement is not order agreement."),
        claim("R6E-DEVICE", "Eight previously unexposed FloreView devices show fixed-H0 PCE-100 joint crossings.", "R6E", e_center["artifact_path"], f"different-device {e_center['different_device_joint_crossings']}/{e_center['different_device_denominator']}", "CONDITIONALLY_SUPPORTED", "Strict Gate A remains NOT_ESTABLISHED."),
        claim("CCEV", "Conditional template support holds for the R6E grain-enabled fingerprints at FULL_CENTER and for 15 of 16 at FULL_COMMON_ORIGIN.", "R6E", "research/R6E/results/observed_ccev_inference_results.csv", f"replay mismatches {replay['ccev']['mismatches']}; max primary error {replay['ccev']['max_primary_error']}", "CONDITIONALLY_SUPPORTED", "FV_D34_R1 FULL_COMMON_ORIGIN remains unsupported. Absence of support is not proof that codec contamination is absent."),
        claim("W2", "CCEV-W2 lowers the FULL_CENTER genuine median error for 5 of 8 devices.", "R6E", "research/R6E/results/private_w2_error.csv", "5/8 improved; median reduction 24.146 percent; Gate D NOT_ESTABLISHED", "NOT_ESTABLISHED", "The 75 percent criterion fails. FULL_COMMON_ORIGIN genuine median error increases by 20.456 percent."),
        claim("W2-COUNTEREXAMPLE", "FULL_COMMON_ORIGIN genuine median error increases, and three FULL_CENTER devices do not improve.", "R6E", "research/R7/results/w2_baseline_summary.csv", "FULL_CENTER unimproved FV_D32, FV_D34, FV_D38; FULL_COMMON_ORIGIN unimproved FV_D36, FV_D32, FV_D26", "CONTRADICTED", "Gate D remains NOT_ESTABLISHED. Conditions were not combined."),
        claim("NEGATIVE", "R6E negative-control perturbations do not change the historical NCC threshold.", "R6E", "research/R6E/results/negative_control_perturbations.csv", f"replay threshold changes {replay['w2']['negative_threshold_changes']}/256", "CONDITIONALLY_SUPPORTED", "This is an NCC threshold result, not a PCE result, and it does not establish universal preservation of source evidence."),
        claim("EMPIRICAL", "An empirical donor comparison is available for the R6E private targets.", "R6E", "research/R6E/results/observed_w2_projection.csv", f"unavailable rows {replay['w2']['unavailable_empirical']}", "NOT_ESTABLISHED", "No superiority over an empirical donor is claimed."),
        claim("GATE-A", "The R6E prospective freeze contains the complete pre-outcome manifest set.", "R6E", "research/R6E/r6e_prospective_freeze.zip", "strict Gate A NOT_ESTABLISHED", "NOT_ESTABLISHED", "R7C does not award Gate A."),
        claim("W2-AOM", "CCEV-W2 generalizes to the AOM branch.", "R6CD-R", "research/R6CD_R/results/r6cdr_summary.json", "ccev_w2_extended false", "OUT_OF_SCOPE", "W2 was not extended to AOM."),
        claim("UNIVERSAL", "The results identify camera sources universally, restore fingerprints universally, or estimate natural AV1 prevalence.", "R6E", e_center["artifact_path"], "eight distinct models; diagnostic thresholds only", "OUT_OF_SCOPE", "Repeated device pairs are not independent physical devices."),
    ]
    write_csv(RESULTS / "R7C_AUTHORITATIVE_CLAIM_EVIDENCE_LEDGER.csv", rows)


def claim(claim_id, text, stage, artifact, result, status, limitation) -> dict:
    return {
        "claim_id": claim_id,
        "claim_family": claim_id.split("-")[0],
        "proposed_scientific_claim": text,
        "supporting_stage": stage,
        "supporting_artifact": artifact,
        "exact_result": result,
        "denominator": "",
        "estimand": "stored historical assessment or stored replay comparison",
        "control_condition": "registered historical control",
        "independent_verification_status": "R7C_REPLAY_OR_ORIGINAL_ARTIFACT",
        "applicability_assumptions": "The recorded cohort, encoder profile, geometry and threshold.",
        "known_counterexamples": "",
        "claim_limitations": limitation,
        "evidence_status": status,
        "authorization_status": "MANUSCRIPT_WRITING_NOT_AUTHORIZED",
    }


def applicability() -> None:
    rows = [
        {"method": "CFEA", "information_class": "A_ORIGINAL_AV1_BITSTREAM_AVAILABLE", "available_operation": "Same-bitstream grain-off decode is a direct diagnostic comparison.", "prohibited_reading": "A joint crossing is not a calibrated population false-positive rate."},
        {"method": "CCEV", "information_class": "B_DECODED_VISUAL_EVIDENCE_ONLY", "available_operation": "Conditional support when the registered synthesis and geometry hypothesis applies.", "prohibited_reading": "Absence of template support is not proof that codec contamination is absent."},
        {"method": "CCEV", "information_class": "C_UNSUPPORTED_OR_UNKNOWN_HYPOTHESIS", "available_operation": "The fingerprint remains unclassified under the frozen hypothesis.", "prohibited_reading": "No unknown-schedule solver is introduced."},
        {"method": "CCEV-W2", "information_class": "D_FIXED_LOCATION_COUNTERFACTUAL_ESTIMATION", "available_operation": "A fixed-location projection from an observed grain-enabled fingerprint.", "prohibited_reading": "W2 does not reconstruct raw sensor evidence or restore a universally valid source decision."},
    ]
    write_csv(RESULTS / "method_applicability_ledger.csv", rows)


def reports(profile_rows, coordinate, replay, ledger_hash, identity_rows) -> str:
    phase = replay["phase"]
    ccev = replay["ccev"]
    w2 = replay["w2"]
    coordinates = replay["coordinates"]
    integrity = replay["integrity"]
    d0_recovered = any(row["profile"] == "SVT-D0" and "R5" in row["source_cohort"] and row["availability"] == "RECOVERED_FROM_ORIGINAL_ASSESSMENT" for row in profile_rows)
    d0_not_duplicated = not any(row.get("profile") == "SVT-D0" and row.get("artifact_path", "").endswith("r6cdr_summary.json") for row in profile_rows)
    complete = (
        coordinate["historical_score_rows"] == 3744
        and coordinate["quantity_rows_corrected"] == 288
        and coordinate["score_or_coordinate_changes"] == 0
        and ccev["mismatches"] == 0
        and ccev["wrong_scores"] == 1440
        and ccev["phase_scores"] == 1440
        and w2["projection_mismatches"] == 0
        and w2["defined_projections"] == 2560
        and w2["unavailable_empirical"] == 128
        and w2["negative_rows"] == 256
        and w2["negative_mismatches"] == 0
        and phase["historical_hash_matches"] == 30
        and phase["numerical_equalities"] == 30
        and coordinates["r7_coordinate_failures"] == 0
        and coordinates["historical_shift_roundtrip_failures"] == []
        and integrity["freeze_matches_preserved_hash"]
        and integrity["freeze_unchanged"]
        and d0_recovered
        and d0_not_duplicated
        and all(row["matches_r7_ledger"] in {True, "", "True"} for row in identity_rows)
    )
    status = "R7C_COMPLETE_PENDING_PI_AUDIT" if complete else "R7C_REPRODUCIBILITY_BLOCKED"
    if complete and phase["byte_equalities"] != 30:
        status = "R7C_COMPLETE_PENDING_PI_AUDIT"
    text = "\n".join([
        f"# {status}",
        "",
        "A. Historical evidence preserved. Previous archives and the R7 ledger were not overwritten. The R7 ledger copy hash is " + ledger_hash + ".",
        "",
        "B. Actual dependency payloads are in the reproducibility archive. Each file is labeled frozen, historical working tree, or current replay wrapper.",
        "",
        "C. Thirty registered phase-control arrays are included. Historical file hashes match " + f"{phase['historical_hash_matches']}/30. Numerical equality is {phase['numerical_equalities']}/30. Byte equality of a fresh np.save is {phase['byte_equalities']}/30. Maximum absolute difference is {phase['max_abs']}.",
        "",
        "D. The standalone replay ran outside the original workspace. CCEV mismatches are " + f"{ccev['mismatches']}. Maximum primary-score error is {ccev['max_primary_error']}. Maximum control-score error is {ccev['max_control_error']}.",
        "",
        "E. Coordinate correction set 288 common_HBB quantity fields. Score and coordinate changes are " + f"{coordinate['score_or_coordinate_changes']} across {coordinate['historical_score_rows']} rows.",
        "",
        "F. The authoritative profile ledger removes the duplicate SVT-D0 attribution of the SVT-D1 counts. SVT-D0 counts come from the R5 assessment artifact.",
        "",
        "G. Gate A remains NOT_ESTABLISHED. Gate D remains NOT_ESTABLISHED. FULL_COMMON_ORIGIN genuine median error remains higher than no-op. The unsupported fingerprint remains FV_D34_R1 at FULL_COMMON_ORIGIN. The empirical donor remains unavailable.",
        "",
        "Manuscript writing is not authorized. Publication readiness was not awarded. R8 was not started.",
        "",
    ])
    (REPORTS / "COMPLETION_STATUS.md").write_text(text, encoding="utf-8")
    (REPORTS / "LIMITATIONS.md").write_text("\n".join([
        "# Historical evidence limitations",
        "",
        "Strict R6E Gate A remains NOT_ESTABLISHED.",
        "",
        "Gate D remains NOT_ESTABLISHED because FULL_CENTER genuine improvement is 5/8.",
        "",
        "FULL_COMMON_ORIGIN genuine median error increases by 20.456 percent.",
        "",
        "Leave-one-device-out median improvement is 8/8 for FULL_CENTER genuine and 1/8 for FULL_COMMON_ORIGIN genuine.",
        "",
        "The R6B1 records archive remains ABSENT.",
        "",
        f"Phase regeneration under numpy {phase['numpy']}: historical hashes {phase['historical_hash_matches']}/30, numerical equality {phase['numerical_equalities']}/30, fresh np.save byte equality {phase['byte_equalities']}/30, maximum absolute difference {phase['max_abs']}. CCEV uses the stored historical arrays.",
        "",
        "FloreView N is decoded dataset video, not raw sensor data. License: CC BY-SA 4.0. Source media are not redistributed.",
        "",
        "The four R6E archives and the R7 archive are referenced by hash and are not copied into these packages.",
        "",
    ]), encoding="utf-8")
    (REPORTS / "REPRODUCTION.md").write_text("\n".join([
        "# Reproduction",
        "",
        "Extract PRIV12_R7C_REPRODUCIBILITY.zip. Extract the already delivered R6E handoff, fingerprint and template archives beside it.",
        "",
        "Use the historical environment: numpy 2.3.5 and scipy 1.17.0, recorded in environment/requirements-historical.txt. No lock file with per-file hashes was present in the historical workspace.",
        "",
        "From the extracted reproducibility directory:",
        "",
        "python replay/replay.py --handoff /path/PRIV12_R6E_PI_HANDOFF.zip --fingerprints /path/PRIV12_R6E_FINGERPRINTS.zip --templates /path/PRIV12_R6E_TEMPLATES.zip --output /path/replay-output",
        "",
        "The command reads those archives and the bundled phase arrays. It does not encode media and it does not use an undocumented workspace path.",
        "",
        "R6E handoff SHA-256 9b6cb5f41bc47447ee8fc545f9c623c4fd9c0cb44a36a2935d27dc717c35c89c",
        "",
        "R6E fingerprints SHA-256 f7d4686b46d6883f9376f6cdb16b79f1375f26e42ed32a6fb9aff5450b82d36d",
        "",
        "R6E templates SHA-256 644e2e08c77ce57a5a5bfb342b854f770e4579cb5db8b483334923f9691bcc4f",
        "",
        "R7 archive SHA-256 6422ad221a5e595ca576114df15965e942164f9f3a1c2d3aa54e316ad38a2b39",
        "",
        "PRNU commit 91e1585a39287e26f9e770b71cf9124c35d9248d. The local tree has no git directory, so this is the registered identity recorded in the historical protocol.",
        "",
    ]), encoding="utf-8")
    write_json(RESULTS / "r7c_summary.json", {"status": status, "gate_a": "NOT_ESTABLISHED", "gate_d": "NOT_ESTABLISHED", "manuscript_writing_authorized": False, "publication_readiness_awarded": False, "replay": replay, "coordinates": coordinate})
    return status


def package(status: str) -> None:
    for folder in (REPORTS, RESULTS, IMMUTABLE):
        for path in folder.rglob("*"):
            if path.is_file():
                target = PKG / path.relative_to(R7C)
                target.parent.mkdir(parents=True, exist_ok=True)
                if path.resolve() != target.resolve():
                    shutil.copy2(path, target)
    handoff_members = []
    for folder, prefix in ((REPORTS, "reports"), (RESULTS, "results"), (IMMUTABLE, "immutable"), (R7C / "configs", "configs")):
        if not folder.exists():
            continue
        for path in folder.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts:
                handoff_members.append((f"{prefix}/{path.relative_to(folder).as_posix()}", path))
    write_zip(ROOT / "PRIV12_R7C_PI_HANDOFF.zip", handoff_members)
    repro_members = [(path.relative_to(PKG).as_posix(), path) for path in PKG.rglob("*") if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"]
    write_zip(ROOT / "PRIV12_R7C_REPRODUCIBILITY.zip", repro_members)
    desktop = Path("outputs/export")
    for name in ("PRIV12_R7C_PI_HANDOFF.zip", "PRIV12_R7C_REPRODUCIBILITY.zip"):
        source = ROOT / name
        sidecar = source.with_name(name + ".sha256")
        digest = sha256_file(source)
        sidecar.write_text(f"{digest}  {name}\n", encoding="utf-8")
        if desktop.is_dir():
            shutil.copy2(source, desktop / name)
            shutil.copy2(sidecar, desktop / sidecar.name)
    print(status)


def write_zip(destination: Path, members: list[tuple[str, Path]]) -> None:
    temporary = destination.with_suffix(destination.suffix + ".partial")
    if temporary.exists():
        temporary.unlink()
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        names = []
        for arcname, source in members:
            archive.write(source, arcname)
            names.append(arcname)
        lines = [f"{hashlib.sha256(archive.read(name)).hexdigest()}  {name}" for name in names]
        archive.writestr("SHA256SUMS", "\n".join(lines) + "\n")
    temporary.replace(destination)
    with zipfile.ZipFile(destination) as archive:
        if archive.testzip():
            raise RuntimeError(destination.name)


def run_replay() -> dict:
    workspace = Path("/tmp/priv12_r7c_package")
    data = Path("/tmp/priv12_r7c_data")
    output = Path("/tmp/priv12_r7c_output")
    if workspace.exists():
        shutil.rmtree(workspace)
    shutil.copytree(PKG, workspace)
    data.mkdir(parents=True, exist_ok=True)
    if output.exists():
        shutil.rmtree(output)
    command = [
        str(ROOT / ".venv" / "bin" / "python"),
        str(workspace / "replay" / "replay.py"),
        "--handoff", str(ROOT / "PRIV12_R6E_PI_HANDOFF.zip"),
        "--fingerprints", str(ROOT / "PRIV12_R6E_FINGERPRINTS.zip"),
        "--templates", str(ROOT / "PRIV12_R6E_TEMPLATES.zip"),
        "--output", str(output),
    ]
    completed = subprocess.run(command, cwd=workspace, check=False, text=True, capture_output=True)
    (RESULTS / "standalone_replay_stdout.txt").write_text(completed.stdout + "\n" + completed.stderr, encoding="utf-8")
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr[-4000:])
    report = json.loads((output / "results" / "standalone_replay_report.json").read_text(encoding="utf-8"))
    for name in ("ccev_fingerprint_specificity.csv", "ccev_individual_control_scores.csv", "w2_replayed_projections.csv", "negative_control_replay.csv", "phase_regeneration_audit.csv", "standalone_replay_report.json"):
        shutil.copy2(output / "results" / name, RESULTS / name)
    return report


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    (R7C / "configs").mkdir(parents=True, exist_ok=True)
    (R7C / "configs" / "PI_AUTHORIZED_PROTOCOL.md").write_text("R7C is reproducibility closure. Gate A and Gate D stay NOT_ESTABLISHED. Manuscript writing is not authorized.\n", encoding="utf-8")
    identity = copy_payloads()
    coordinate = correct_coordinates()
    ledger_hash = preserve_r7_ledger()
    profile_rows = profiles()
    applicability()
    replay = run_replay()
    claims(profile_rows, replay)
    shutil.copy2(ROOT / "research" / "R7" / "results" / "w2_baseline_summary.csv", RESULTS / "w2_baseline_summary.csv")
    shutil.copy2(ROOT / "research" / "R7" / "results" / "w2_leave_one_device_out.csv", RESULTS / "w2_leave_one_device_out.csv")
    status = reports(profile_rows, coordinate, replay, ledger_hash, identity)
    package(status)


if __name__ == "__main__":
    main()
