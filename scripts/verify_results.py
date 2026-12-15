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


def template_subspace(limit: int) -> dict:
    from decoder_grain_forensics import configure

    configure(ROOT)
    from r8a.tsa import center, component_surfaces, diagnose, evaluate_bundle

    replay = load_replay()
    bundles = replay.bundles(ROOT / "outputs" / "numerical_replay")
    rows = [
        row for row in read_csv(ROOT / "research" / "R8A" / "results" / "primary_tsa_observed.csv")
        if row["template_family"] == "primary" and row["setting"] == "fixed_H0"
    ]
    if limit:
        rows = rows[:limit]

    def fingerprint(recording: str, condition: str, profile: str) -> Path | None:
        base = recording.split("|", 1)[0]
        named = {
            "SVT-D0": [
                ROOT / "research" / "R6E" / "fingerprints" / f"SVT-D0__{condition}__{base}__G.npy",
                ROOT / "research" / "R5" / "fingerprints" / f"{condition}__{base}__G.npy",
            ],
            "SVT-D1": [ROOT / "research" / "R6CD" / "fingerprints" / f"SVT-D1__{condition}__{base}__G.npy"],
            "AOM-E1": [ROOT / "research" / "R6CD_R" / "fingerprints" / f"AOM-E1__{condition}__{base}__G.npy"],
            "R5": [ROOT / "research" / "R5" / "fingerprints" / f"{condition}__{base}__G.npy"],
            "R4B": [
                ROOT / "research" / "R4B" / "fingerprints" / f"{condition}__{base}__G.npy",
                ROOT / "research" / "R5" / "fingerprints" / f"{condition}__{base}__G.npy",
            ],
        }
        for path in named.get(profile, []):
            if path.is_file():
                return path
        return None

    template_paths = {}
    for manifest in (
        ROOT / "research" / "R6A2" / "manifests" / "template_bank_manifest.csv",
        ROOT / "research" / "R6A" / "results" / "template_bank_manifest.csv",
    ):
        if not manifest.is_file():
            continue
        for entry in read_csv(manifest):
            template_paths.setdefault(entry["template_id"], ROOT / entry["relative_path"])
    template_cache: dict[str, np.ndarray] = {}

    def template_array(identity: str):
        if identity not in template_cache:
            path = template_paths.get(identity)
            if path is None or not path.is_file():
                return None
            template_cache[identity] = np.load(path)
        return template_cache[identity]

    cache: dict[Path, np.ndarray] = {}
    mismatches = 0
    counts = {}
    missing_rows = 0
    for row in rows:
        condition = row["condition"]
        if ("H0", condition) not in bundles:
            missing_rows += 1
            continue
        paths = [
            fingerprint(row["reference_id"], condition, row["profile"]),
            fingerprint(row["probe_id"], condition, row["profile"]),
        ]
        identities = row["template_identity"].split("|")
        if len(identities) != 2 or any(path is None for path in paths):
            missing_rows += 1
            continue
        templates = [template_array(identity) for identity in identities]
        if any(template is None for template in templates):
            missing_rows += 1
            continue
        pair = []
        for path in paths:
            if path not in cache:
                cache[path] = np.load(path)
            pair.append(cache[path])
        if pair[0].shape != templates[0].shape or pair[1].shape != templates[1].shape:
            missing_rows += 1
            continue
        bundle = component_surfaces(center(pair[0]), center(pair[1]), templates[0], templates[1])
        evaluated = evaluate_bundle(bundle)
        item = evaluated["fixed_H0"]
        pce = item["pce"]
        bilateral = row["bilateral_support"] == "true"
        category = diagnose(pce["KK"], pce["VV"], pce["KV"], pce["VK"], bilateral, True, 100)
        counts[category] = counts.get(category, 0) + 1
        if category != row["category_100"]:
            mismatches += 1
    replayed = len(rows) - missing_rows
    if mismatches:
        raise SystemExit(f"template-subspace category mismatches {mismatches} of {replayed}")
    return {
        "passed": replayed > 0 and mismatches == 0,
        "rows_in_reference_table": len(rows),
        "rows_replayed": replayed,
        "rows_without_loaded_arrays": missing_rows,
        "categories": counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay registered numerical results.")
    parser.add_argument("--skip-temporal", action="store_true")
    parser.add_argument("--skip-ccev", action="store_true")
    parser.add_argument("--tsa-limit", type=int, default=0, help="Replay only the first N template-subspace rows. Zero means all primary fixed-location rows.")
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
    print("template-subspace replay")
    report["template_subspace"] = template_subspace(args.tsa_limit)
    print(json.dumps(report["template_subspace"], sort_keys=True))
    report["score_projection"] = {
        "passed": False,
        "reason": "The historical projection strips are not in the compact replay arrays. The implementation and the reference table are in the repository. This is not a numerical replay of those scores.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
