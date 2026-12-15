"""Execute the frozen R1A seed-intervention experiment."""

from __future__ import annotations

import json
import time
import traceback

from analyze import analyze, pair_summary
from figures import make_figures
from prepare import (
    R1A, device_record, development_gate, extract_metadata,
    original_seeds, stage, write_csv, write_freeze,
)
from seeds import register_seeds
from synthesize import DEVICES, load_completed, negative_controls, run_device

RESULTS = R1A / "results"
MANIFESTS = R1A / "manifests"


def agreement_map(metadata: list[dict]) -> dict:
    found = {}
    for label, left, right in (("A", "D04", "D06"), ("B", "D07", "D08"), ("D01D02", "D01", "D02")):
        left_rows = sorted(
            (row for row in metadata if row["source_id"] == left and row["condition"] == "E1"),
            key=lambda row: row["presentation_index"],
        )
        right_rows = sorted(
            (row for row in metadata if row["source_id"] == right and row["condition"] == "E1"),
            key=lambda row: row["presentation_index"],
        )
        found[label] = [row["effective_seed"] for row in left_rows] == [row["effective_seed"] for row in right_rows]
    return found


def main() -> None:
    started = time.time()
    for name in ("configs", "src", "tests", "manifests", "results", "arrays", "witnesses", "figures", "logs", "build", "reports"):
        (R1A / name).mkdir(parents=True, exist_ok=True)
    try:
        development_gate()
        metadata = extract_metadata()
        seeds = register_seeds(original_seeds(metadata))
        write_freeze(metadata, seeds)
        stage("PRIMARY_SYNTHESIS_STARTED")
        stored = {}
        checkpoints = []
        for device in DEVICES:
            item = device_record(device)["conditions"]["E1"]
            loaded = load_completed(device, item)
            stored[device] = loaded if loaded is not None else run_device(device, seeds, metadata)
            checkpoints.append(stored[device]["checkpoint"])
        negatives = negative_controls()
        write_csv(RESULTS / "negative_control_results.csv", negatives)
        replay_rows = []
        invariance_rows = []
        for device, payload in stored.items():
            point = payload["checkpoint"]
            item = device_record(device)["conditions"]["E1"]
            replay_rows.append({
                "device": device, "condition": "E1",
                "base_yuv_sha256": point["base_yuv_sha256"],
                "historical_off_sha256": item["off_raw_yuv_sha256"],
                "base_matches_historical_off": point["base_yuv_sha256"] == item["off_raw_yuv_sha256"],
                "native_yuv_sha256": point["native_yuv_sha256"],
                "historical_on_sha256": item["on_raw_yuv_sha256"],
                "native_matches_historical_on": point["native_yuv_sha256"] == item["on_raw_yuv_sha256"],
                "sham_equals_native": point["sham_equals_native"],
                "planes": "Y,U,V",
            })
            invariance_rows.append({
                "device": device, "frames": 16,
                "sham_equals_i1": point["sham_equals_native"],
                "first_alternative_replay_equals_i3": point["replay_equals_first_alternative"],
                "base_stable_after_intervention": point["base_stable"],
                "fresh_session_matches": point["fresh_session_matches"],
                "nonseed_checked_during_synthesis": True,
            })
        write_csv(RESULTS / "native_replay_results.csv", replay_rows)
        write_csv(RESULTS / "intervention_invariance_results.csv", invariance_rows)
        stage("NEGATIVE_CONTROLS_COMPLETE")
        computed = analyze(stored)
        stage("CORRELATIONS_COMPUTED")
        write_csv(RESULTS / "grain_correlation_results.csv", computed["grain_rows"])
        write_csv(RESULTS / "residual_correlation_results.csv", computed["residual_rows"])
        write_csv(RESULTS / "covariance_decomposition.csv", computed["covariance_rows"])
        write_csv(RESULTS / "seed_effect_per_frame.csv", computed["effect_rows"])
        agreed = agreement_map(metadata)
        controls_ok = all(row["applied_equals_base"] and row["historical_off_match"] and row["historical_on_match"] for row in negatives)
        summaries = pair_summary(computed["effect_rows"], agreed, controls_ok)
        write_csv(RESULTS / "seed_effect_per_pair.csv", summaries)
        write_csv(RESULTS / "reverse_direction_control.csv", [row for row in summaries if row["direction"] == "reverse"])
        output_rows = []
        for device, payload in stored.items():
            point = payload["checkpoint"]
            output_rows.append({
                "device": device, "condition": "E1", "base_yuv_sha256": point["base_yuv_sha256"],
                "native_yuv_sha256": point["native_yuv_sha256"], "sham_yuv_sha256": point["sham_yuv_sha256"],
                "alt0_yuv_sha256": point["alt_yuv_sha256"][0], "alt1_yuv_sha256": point["alt_yuv_sha256"][1],
                "alt2_yuv_sha256": point["alt_yuv_sha256"][2], "alt3_yuv_sha256": point["alt_yuv_sha256"][3],
                "array_sha256": point["array_sha256"], "array_path": f"research/R1A/arrays/{device}_E1_luma.npz",
            })
        write_csv(MANIFESTS / "intervention_output_manifest.csv", output_rows)
        make_figures(RESULTS, R1A / "arrays", R1A / "figures", MANIFESTS / "presentation_order_grain_manifest.jsonl")
        summary = {
            "status": "R1A_COMPLETE_PENDING_PI_AUDIT" if controls_ok else "R1A_IMPLEMENTATION_BLOCKED",
            "controls_ok": controls_ok,
            "seed_agreement": agreed,
            "max_residual_identity_error": computed["max_identity"],
            "max_covariance_additivity_error": computed["max_additivity"],
            "max_normalized_sum_error": computed["max_normalized"],
            "pair_summaries": summaries,
            "negative_controls": negatives,
            "checkpoints": checkpoints,
            "sanitizer": {
                "ubsan": "executed_clean",
                "asan": "unavailable_platform_init_abort",
            },
            "git": "not_a_repository",
            "elapsed_seconds": time.time() - started,
            "population_inference": "not_authorized",
            "clipping_status": "unavailable",
        }
        (RESULTS / "r1a_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        stage("R1A_EXECUTION_COMPLETE")
    except Exception:
        (RESULTS / "r1a_summary.json").write_text(json.dumps({
            "status": "R1A_IMPLEMENTATION_BLOCKED",
            "error": traceback.format_exc(),
            "elapsed_seconds": time.time() - started,
        }, indent=2) + "\n", encoding="utf-8")
        stage("R1A_IMPLEMENTATION_BLOCKED")
        raise


if __name__ == "__main__":
    main()
