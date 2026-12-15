"""R2B execution entry point."""

from __future__ import annotations

import csv
import shutil
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

from .common import R2B, ROOT, command_env, ensure_dirs, log, sha256_file, write_json
from .encoded_work import Budget, analyze_encoded, missing_profile_pairs, run_encodes
from .figures import render
from .freeze import FREEZE_EVENT, resolve_active_freeze, write_freeze
from .handoff import build as build_handoff
from .handoff import write_stage_index
from .native_work import estimate_native, extract_canonical, prepare_sources, score_native
from .replay import replay
from .rules import ARCHIVES, BUDGET_SECONDS, R2A_PROTOCOL_RELATIVE, R2A_PROTOCOL_SHA256

REQUIRED = [
    "historical_integrity_report.json", "r2a_stage_artifact_verification.csv", "source_manifest.csv",
    "geometry_manifest.csv", "canonical_frame_manifest.csv", "color_conversion_manifest.json",
    "native_fingerprint_scores.csv", "native_frame_scores.csv", "native_baseline_qualification.csv",
    "encoder_manifest.csv", "decoder_output_manifest.csv", "effective_seed_manifest.jsonl",
    "encoder_side_evidence_results.csv", "encoded_fingerprint_manifest.csv", "encoded_fingerprint_scores.csv",
    "encoded_frame_scores.csv", "decoder_factorial_contrasts.csv", "encoded_baseline_qualification.csv",
    "decision_transition_results.csv", "diagnostic_threshold_crossings.csv",
    "grain_and_residual_change_results.csv", "negative_control_results.csv", "correctness_test_results.json",
    "r2b_summary.json",
]


def main() -> None:
    ensure_dirs()
    status = "R2B_IMPLEMENTATION_BLOCKED"
    error = None
    missing = []
    qualification = []
    test_report = {}
    replay_report = {}
    handoff = {}
    try:
        if not FREEZE_EVENT.exists():
            test_report = run_unittests("unittest_pre_freeze.txt")
            if not test_report["pass"]:
                raise RuntimeError("pre-freeze tests failed")
            prepare_sources()
            event = write_freeze()
            log(f"freeze written {event['timestamp_utc']} files {event['file_count']}")
        freeze_check = resolve_active_freeze()
        if not freeze_check["pass"]:
            raise RuntimeError(f"freeze verification failed: {freeze_check}")
        freeze_sha = freeze_check["sha256"]
        log(freeze_check["message"])
        budget = Budget(BUDGET_SECONDS)
        write_json(R2B / "results" / "budget.json", {"started_utc": datetime.now(timezone.utc).isoformat(), "seconds": BUDGET_SECONDS})
        extract_canonical(freeze_sha)

        def before_evaluation() -> None:
            check = resolve_active_freeze()
            if not check["pass"] or check["sha256"] != freeze_sha:
                raise RuntimeError("freeze changed before evaluation-device fingerprints")
            marker = R2B / "results" / "evaluation_outcomes_started.json"
            if not marker.exists():
                write_json(marker, {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "freeze_sha256": freeze_sha,
                    "d01_may_already_have_fingerprints": True,
                    "evaluation_scores_written": False,
                })

        estimate_native(freeze_sha, before_evaluation)
        qualification = score_native()
        missing = run_encodes(budget, freeze_sha)
        analyze_encoded(qualification)
        render()
        replay_report = replay()
        if any(item["status"] == "fail" for item in replay_report["checks"]):
            raise RuntimeError("representative replay failed")
        post_tests = run_unittests("unittest_post_outcomes.txt")
        test_report = {"pre_freeze": test_report or {"pass": True, "note": "freeze already existed; pre-freeze log retained if present"}, "post_outcomes": post_tests, "freeze": freeze_check, "replay": replay_report}
        if not post_tests["pass"]:
            raise RuntimeError("post-outcome tests failed")
        status = "R2B_PARTIAL_PENDING_PI_DECISION" if missing else "R2B_COMPLETE_PENDING_PI_AUDIT"
        log(f"scientific status {status} elapsed {budget.elapsed():.0f}s missing {len(missing)}")
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        log(error)
        log(traceback.format_exc())
        status = "R2B_IMPLEMENTATION_BLOCKED"
    finally:
        _copy_frozen_manifests()
        historical = _historical_report()
        _ensure_required()
        summary = _summary(status, error, missing, qualification, test_report, replay_report, historical)
        write_json(R2B / "results" / "r2b_summary.json", summary)
        write_json(R2B / "results" / "correctness_test_results.json", test_report or {"pass": False, "reason": error})
        _limitations(summary)
        _reproduction()
        try:
            stage = write_stage_index()
            handoff = build_handoff()
            summary["handoff"] = handoff
            summary["stage_index"] = str(stage)
            write_json(R2B / "results" / "r2b_summary.json", summary)
            _desktop_copies()
        except Exception as exc:
            log(f"handoff failed {type(exc).__name__}: {exc}")
            summary["handoff_error"] = f"{type(exc).__name__}: {exc}"
            write_json(R2B / "results" / "r2b_summary.json", summary)
        log(f"final {summary['status']}")


def run_unittests(log_name: str) -> dict:
    env = command_env()
    env["PYTHONPATH"] = str(R2B / "src") + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    completed = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", str(R2B / "tests"), "-v"],
        cwd=str(R2B), capture_output=True, text=True, env=env, check=False,
    )
    output = (completed.stdout or "") + "\n" + (completed.stderr or "")
    (R2B / "logs" / log_name).write_text(output, encoding="utf-8")
    return {"pass": completed.returncode == 0, "returncode": completed.returncode, "log": f"logs/{log_name}"}


def _copy_frozen_manifests() -> None:
    for name in ("source_manifest.csv", "geometry_manifest.csv", "color_conversion_manifest.json"):
        source = R2B / "manifests" / name
        if source.exists():
            shutil.copy2(source, R2B / "results" / name)


def _historical_report() -> dict:
    archives = {}
    for name, item in ARCHIVES.items():
        path = ROOT / item["relative"]
        digest = sha256_file(path) if path.exists() else None
        archives[name] = {
            "path": item["relative"],
            "expected_sha256": item["sha256"],
            "actual_sha256": digest,
            "expected_bytes": item["bytes"],
            "actual_bytes": path.stat().st_size if path.exists() else None,
            "match": digest == item["sha256"] and path.exists() and path.stat().st_size == item["bytes"],
        }
    protocol = ROOT / R2A_PROTOCOL_RELATIVE
    protocol_sha = sha256_file(protocol) if protocol.exists() else None
    stage_rows = []
    stage_path = R2B / "results" / "r2a_stage_artifact_verification.csv"
    if stage_path.exists():
        with stage_path.open(newline="", encoding="utf-8") as handle:
            stage_rows = list(csv.DictReader(handle))
    counts = {}
    for row in stage_rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    report = {
        "archives": archives,
        "r2a_protocol_sha256_expected": R2A_PROTOCOL_SHA256,
        "r2a_protocol_sha256_actual": protocol_sha,
        "r2a_protocol_match": protocol_sha == R2A_PROTOCOL_SHA256,
        "r2a_preoutcome_freeze_limitation": "The R2A pre-outcome freeze covered the protocol YAML only. It did not freeze the complete implementation before the historical R2A results. R2B does not retrospectively create that implementation freeze.",
        "r2a_wavelet_independent_reproduction": "The PI audit could not replay the full wavelet extraction because PyWavelets was unavailable. This stage does not describe that historical pipeline as fully independently reproduced.",
        "stage_manifest_entries": len(stage_rows),
        "stage_status_counts": counts,
        "omitted_intermediate_npz": sum(1 for row in stage_rows if row["kind"] == "omitted_intermediate_npz"),
        "omitted_intermediate_npz_matched": sum(1 for row in stage_rows if row["kind"] == "omitted_intermediate_npz" and row["status"] == "match"),
        "regenerated_historical_artifacts": 0,
        "missing_or_mismatched": [row["relative_path"] for row in stage_rows if row["status"] != "match"],
    }
    write_json(R2B / "results" / "historical_integrity_report.json", report)
    return report


def _ensure_required() -> None:
    results = R2B / "results"
    for name in REQUIRED:
        path = results / name
        if path.exists():
            continue
        if name.endswith(".json"):
            write_json(path, {"status": "not_computed"})
        elif name.endswith(".jsonl"):
            path.write_text("", encoding="utf-8")
        else:
            path.write_text("status\nnot_computed\n", encoding="utf-8")


def _summary(status, error, missing, qualification, test_report, replay_report, historical) -> dict:
    def load(name):
        path = R2B / "results" / name
        if not path.exists() or path.stat().st_size == 0:
            return []
        with path.open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    primary = [row for row in load("native_baseline_qualification.csv") if row.get("primary_baseline") == "true"]
    decisions = [row for row in load("decision_transition_results.csv") if row.get("prefix") == "96" and row.get("score_variant") == "fixed"]
    controls = load("negative_control_results.csv")
    crossings = [row for row in load("diagnostic_threshold_crossings.csv") if row.get("prefix") == "96" and row.get("score_variant") == "fixed" and row.get("relation") == "different"]
    crossing_counts = {}
    for row in crossings:
        key = f"{row.get('profile')}|{row.get('mode_pair')}|{row.get('matrix_kind')}"
        bucket = crossing_counts.setdefault(key, {"cells": 0, "cross_30": 0, "cross_60": 0, "cross_100": 0})
        bucket["cells"] += 1
        for threshold in ("cross_30", "cross_60", "cross_100"):
            if row.get(threshold) == "true":
                bucket[threshold] += 1
    witnesses = [row for row in decisions if row.get("strict_primary_decision_degradation_witness") == "true"]
    return {
        "status": status,
        "error": error,
        "missing_recordings": missing_profile_pairs(missing),
        "historical": historical,
        "native_primary_qualification": primary,
        "decision_rows_primary_fixed": decisions,
        "strict_witnesses": witnesses,
        "threshold_crossing_counts_prefix96_fixed_different_device": crossing_counts,
        "negative_controls_failed": [row for row in controls if row.get("pass") == "false"],
        "tests": test_report,
        "replay": replay_report,
        "publication_readiness": "not_awarded",
        "generalization": "The four devices are the available historical cohort, not a device population and not an independent confirmation set.",
    }


def _limitations(summary: dict) -> None:
    lines = [
        "R2B separates native evidence availability, encoder-associated loss, and decoder-generated common evidence.",
        "A weak native or encoded baseline is a scientific outcome, not by itself an implementation failure.",
        "Diagnostic PCE crossings at 30, 60, and 100 are not population false-positive rates and were not calibrated on this cohort.",
        "The four devices were selected because both native recordings existed. D04 was not excluded.",
        "D02 and D06 outdoor downloads were not resumed.",
        "Displayed-coordinate crops do not establish sensor alignment.",
        "D01 uses its explicit full-range metadata. D04, D07, and D08 had no range or matrix metadata; the pre-registered fallback is limited-range BT.601.",
        "Denoise-disabled encoding is an official mode, not a demonstration that sensor noise is preserved.",
        "Contrasts between separately encoded streams are total configuration changes, not isolated mathematical components.",
        "The factorial interaction is a score contrast, not an additive decomposition of noise energy.",
        "F1 frame scores and F2 fingerprint scores are separate workflows.",
        "Delta_W is not assumed to equal W(G).",
        "The historical R2A freeze covered the protocol YAML only. No retrospective implementation freeze was created.",
        "The PI audit did not fully independently reproduce the historical wavelet pipeline because PyWavelets was unavailable.",
        "This stage does not award publication readiness and does not begin a mitigation method or R3.",
        f"Stage status: {summary['status']}",
    ]
    if summary.get("error"):
        lines.append(f"Execution error: {summary['error']}")
    if summary.get("missing_recordings"):
        lines.append("Missing recordings: " + ", ".join(summary["missing_recordings"]))
    (R2B / "reports" / "scientific_limitations.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _reproduction() -> None:
    text = """R2B reproduction

Environment: the workspace virtualenv Python, NumPy, SciPy, PyWavelets, matplotlib, ffmpeg 8.0.1 with SVT-AV1 Encoder Lib v4.0.1, and the R1A dav1d grain wrapper.
PRNU: polimi-ispl/prnu-python commit 91e1585a39287e26f9e770b71cf9124c35d9248d, including the documented NumPy 2 inten_scale float64 patch.
Do not change the frozen files listed in manifests/r2b_preoutcome_freeze_sha256.txt.
Command from the workspace:
  PYTHONPATH=research/R2B/src .venv/bin/python -m r2b.pipeline

Re-running reuses an output only when its input hash and freeze hash match. It does not overwrite a completed conflicting output.
Representative replay is executed by r2b.replay after the registered arrays exist.
"""
    (R2B / "reports" / "reproduction.txt").write_text(text, encoding="utf-8")


def _desktop_copies() -> None:
    desktop = Path("outputs/export")
    for name in ("PRIV12_R2B_PI_HANDOFF.zip", "PRIV12_R2B_PI_HANDOFF.zip.sha256", "PRIV12_R2B_STAGE_SHA256.txt", "PRIV12_R2B_SUPPLEMENTAL_RAW.zip.sha256"):
        source = ROOT / name
        if source.exists():
            shutil.copy2(source, desktop / name)
            log(f"copied {name} to Desktop")


if __name__ == "__main__":
    main()
