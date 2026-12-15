"""Replay the registered template-subspace diagnostic from stored arrays."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

SCORE_FIELDS = ("s_kk", "s_vv", "s_kv", "s_vk")
REFERENCE_FILES = {
    "primary": "primary_tsa_observed.csv",
    "wrong_schedule": "wrong_schedule_tsa.csv",
    "phase": "phase_control_tsa.csv",
    "empirical": "empirical_availability.csv",
}


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _key(row: dict) -> tuple:
    return (
        row["cohort"],
        row["profile"],
        row["condition"],
        row["reference_id"],
        row["probe_id"],
        row["template_family"],
        row["template_identity"],
        row["template_index"],
        row["setting"],
    )


def _index(rows: list[dict]) -> dict[tuple, dict]:
    indexed = {}
    for row in rows:
        indexed[_key(row)] = row
    return indexed


def _joint_counts(rows: list[dict], labels: dict[tuple, str], condition: str) -> dict:
    selected = []
    for row in rows:
        if row["template_family"] != "primary" or row["setting"] != "fixed_H0" or row["condition"] != condition:
            continue
        if row["cohort"] != "R6E":
            continue
        label = labels.get((row["cohort"], row["condition"], row["reference_id"], row["probe_id"], row["setting"], "100"), "")
        if label == "JOINT_DECODER_DEPENDENT_CROSSING":
            selected.append(row["category_100"])
    counts = Counter(selected)
    return {"rows": len(selected), "categories": dict(counts)}


def replay(root: Path, output: Path) -> dict:
    """Score every registered pair and compare categories with the reference tables."""
    from decoder_grain_forensics import configure

    root = Path(root)
    output = Path(output)
    configure(root, output)
    from r8a.observe import build_context, results_dir, score_observed
    from r8a.run import split_observed

    context = build_context()
    observed = score_observed(context)
    split_observed(observed)
    produced = results_dir()
    reference_dir = root / "research" / "R8A" / "results"
    labels = {
        (row["cohort"], row["condition"], row["reference_id"], row["probe_id"], row["setting"], str(row["threshold"])): row["label"]
        for row in json.loads((reference_dir / "historical_label_index.json").read_text(encoding="utf-8"))
    }

    missing = 0
    extra = 0
    category_mismatches = 0
    max_abs_error = 0.0
    compared = 0
    per_family = {}
    primary_rows = []
    for family, name in REFERENCE_FILES.items():
        reference_rows = _read_csv(reference_dir / name)
        generated_rows = _index(_read_csv(produced / name))
        reference_index = _index(reference_rows)
        family_missing = 0
        family_mismatch = 0
        for key, reference in reference_index.items():
            generated = generated_rows.get(key)
            if generated is None:
                family_missing += 1
                missing += 1
                continue
            compared += 1
            if generated["category_100"] != reference["category_100"]:
                family_mismatch += 1
                category_mismatches += 1
            for field in SCORE_FIELDS:
                if reference[field] == "" or generated[field] == "":
                    if reference[field] != generated[field]:
                        family_mismatch += 1
                        category_mismatches += 1
                    continue
                error = abs(float(generated[field]) - float(reference[field]))
                max_abs_error = max(max_abs_error, error)
                if error > 1e-8:
                    family_mismatch += 1
                    category_mismatches += 1
            if family == "primary":
                primary_rows.append(generated)
        family_extra = len(generated_rows) - len(reference_index)
        extra += max(family_extra, 0)
        per_family[family] = {
            "reference_rows": len(reference_rows),
            "generated_rows": len(generated_rows),
            "missing": family_missing,
            "category_or_score_mismatches": family_mismatch,
        }
    fixed_primary = [row for row in primary_rows if row["setting"] == "fixed_H0"]
    passed = missing == 0 and extra == 0 and category_mismatches == 0 and len(fixed_primary) == 864
    return {
        "passed": passed,
        "rows_compared": compared,
        "missing_rows": missing,
        "extra_rows": extra,
        "category_or_score_mismatches": category_mismatches,
        "max_abs_error": max_abs_error,
        "primary_fixed_rows": len(fixed_primary),
        "families": per_family,
        "full_center_joint": _joint_counts(primary_rows, labels, "FULL_CENTER"),
        "full_common_origin_joint": _joint_counts(primary_rows, labels, "FULL_COMMON_ORIGIN"),
    }
