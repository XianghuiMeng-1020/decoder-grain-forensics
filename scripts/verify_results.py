#!/usr/bin/env python3
"""Replay accepted scores from the registered arrays and templates.

This is numerical replay. It does not encode video. Media reproduction
is scripts/prepare_data.py followed by scripts/run_experiments.py.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def link(source: Path, directory: Path) -> None:
    destination = directory / source.name
    if destination.is_symlink() or destination.exists():
        if destination.resolve() == source.resolve():
            return
        raise SystemExit(f"replay filename collision: {source.name}")
    destination.symlink_to(source)


def stage_temporal(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    names = [
        ROOT / "research" / "R6A2" / "manifests" / "template_bank_manifest.csv",
        ROOT / "research" / "R6A2" / "manifests" / "spectrum_control_construction.csv",
        ROOT / "research" / "R8B" / "templates" / "h128_phase_manifest.csv",
        ROOT / "research" / "R8B" / "results" / "observed_hypothesis_scores.csv",
        ROOT / "research" / "R8B" / "results" / "matched_content_reversal.csv",
        ROOT / "research" / "R8B" / "results" / "pair_cfea_scores.csv",
        ROOT / "research" / "R8B" / "results" / "temporal_origin_contrasts.csv",
        ROOT / "research" / "R8B" / "results" / "leave_one_device_out.csv",
    ]
    for path in names:
        link(path, directory)
    for folder in (
        ROOT / "research" / "R8B" / "fingerprints",
        ROOT / "research" / "R8B" / "templates",
        ROOT / "research" / "R6A2" / "templates",
    ):
        for path in folder.rglob("*.npy"):
            link(path, directory)


def load_replay():
    path = ROOT / "research" / "R8B" / "replay" / "replay.py"
    spec = importlib.util.spec_from_file_location("dgf_temporal_replay", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def temporal_replay() -> dict:
    directory = ROOT / "outputs" / "numerical_replay"
    stage_temporal(directory)
    replay = load_replay()
    errors: list[float] = []
    ccev = replay.replay_ccev(directory, errors)
    cfea = replay.replay_cfea(directory, errors)
    return {
        "passed": True,
        "max_abs_error": max(errors) if errors else 0.0,
        "full_center_reversals": ccev["full_center_reversals"],
        "ccev_rows": ccev["ccev_rows"],
        "identity_failing_cells": cfea["identity_failing_cells"],
        "contrast_hits": cfea["contrast_hits"],
        "contrast_rows": cfea["contrast_rows"],
        "pair_rows": cfea["pair_rows"],
    }


def independent_ccev() -> dict:
    from decoder_grain_forensics import configure

    configure(ROOT)
    replay = load_replay()
    directory = ROOT / "outputs" / "numerical_replay"
    bundles = replay.bundles(directory)
    rows = read_csv(ROOT / "research" / "R6E" / "results" / "observed_ccev_inference_results.csv")
    supported = {"N": 0, "B": 0, "G": 0}
    totals = {"N": 0, "B": 0, "G": 0}
    max_error = 0.0
    unsupported = []
    for row in rows:
        path = ROOT / "research" / "R6E" / "fingerprints" / (
            f"{row['profile']}__{row['condition']}__{row['recording_id']}__{row['representation']}.npy"
        )
        if not path.is_file():
            raise SystemExit(f"missing fingerprint {path.name}")
        array = np.load(path)
        bundle = bundles[("H0", row["condition"])]
        primary = replay.projection(array, bundle["primary"])
        controls = [replay.projection(array, template) for template in bundle["wrong"] + bundle["phase"]]
        status = replay.support_status(primary, controls)
        if status != row["status"]:
            raise SystemExit(f"CCEV status mismatch {row['recording_id']} {row['condition']} {row['representation']}")
        error = abs(primary - float(row["primary_score"]))
        max_error = max(max_error, error)
        if error > 1e-8:
            raise SystemExit(f"CCEV score mismatch {row['recording_id']} error {error}")
        totals[row["representation"]] += 1
        supported[row["representation"]] += int(status == "CODEC_TEMPLATE_SUPPORTED")
        if row["representation"] == "G" and status != "CODEC_TEMPLATE_SUPPORTED":
            unsupported.append(f"{row['recording_id']} {row['condition']}")
    if supported["G"] != 31 or totals["G"] != 32 or supported["B"] or supported["N"]:
        raise SystemExit(f"unexpected support counts {supported} / {totals}")
    return {
        "passed": True,
        "rows": len(rows),
        "grain_on_supported": f"{supported['G']}/{totals['G']}",
        "grain_off_supported": f"{supported['B']}/{totals['B']}",
        "native_supported": f"{supported['N']}/{totals['N']}",
        "unsupported_grain_on": unsupported,
        "max_abs_error": max_error,
    }


def score_projection() -> dict:
    from decoder_grain_forensics.projection import replay

    report = replay(ROOT)
    if not report["passed"]:
        raise SystemExit(f"projection replay failed: {json.dumps(report, sort_keys=True)}")
    return report


def template_subspace(output: Path) -> dict:
    from decoder_grain_forensics.ablation import replay

    report = replay(ROOT, output)
    if not report["passed"]:
        raise SystemExit(f"template-subspace replay failed: {json.dumps(report, sort_keys=True)}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay registered numerical results.")
    parser.add_argument("--skip-temporal", action="store_true")
    parser.add_argument("--skip-ccev", action="store_true")
    parser.add_argument("--skip-projection", action="store_true")
    parser.add_argument("--skip-ablation", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "verify_results.json")
    args = parser.parse_args()
    report = {}
    if not args.skip_temporal:
        print("temporal-origin replay")
        report["temporal_origin"] = temporal_replay()
        print(json.dumps(report["temporal_origin"], sort_keys=True))
    if not args.skip_ccev:
        print("independent-device conditional verification")
        report["independent_ccev"] = independent_ccev()
        print(json.dumps(report["independent_ccev"], sort_keys=True))
    if not args.skip_projection:
        print("fixed-location projection replay")
        report["score_projection"] = score_projection()
        print(json.dumps(report["score_projection"], sort_keys=True))
    if not args.skip_ablation:
        print("template-subspace replay")
        report["template_subspace"] = template_subspace(ROOT / "outputs" / "replay")
        print(json.dumps(report["template_subspace"], sort_keys=True))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
