"""Private stage. Import this only after the observed inference seal exists."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from r8a.observe import SETTINGS, device_of, read_csv, results_dir, sha256_file
from r8a.tsa import (
    argmax_index,
    center,
    component_surfaces,
    diagnose,
    ensure_historical_paths,
    historical_correlation,
    historical_pce,
    l2_norm,
    project,
)


def _float(value):
    if value is None or value == "":
        return None
    return float(value)


def _flag(value) -> bool:
    return str(value).lower() == "true"


def load_historical_labels() -> dict[tuple, str]:
    payload = json.loads((results_dir() / "historical_label_index.json").read_text())
    return {
        (row["cohort"], row["condition"], row["reference_id"], row["probe_id"], row["setting"], str(row["threshold"])): row["label"]
        for row in payload
    }


def _index_observed(path: Path) -> tuple[dict, dict]:
    primary = {}
    controls = defaultdict(list)
    identity_failures = 0
    defined = 0
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["template_family"] != "primary":
                if row["template_family"] in ("wrong_schedule", "phase") and not row["reason"]:
                    key = (row["cohort"], row["condition"], row["reference_id"], row["probe_id"], row["setting"])
                    controls[key].append(row)
                continue
            key = (row["cohort"], row["condition"], row["reference_id"], row["probe_id"], row["setting"])
            primary[key] = row
            if row["identity_passed"]:
                defined += 1
                if row["identity_passed"] != "true":
                    identity_failures += 1
            elif row["eligibility"] == "FULLY_REPLAYABLE" and row["reason"] == "":
                defined += 1
                identity_failures += 1
    return primary, {"controls": controls, "identity_failures": identity_failures, "checked_rows": defined}


_ARRAYS: dict[str, np.ndarray] = {}


def _verified(item: dict) -> np.ndarray:
    path = Path(item["path"])
    key = str(path)
    if key not in _ARRAYS:
        if item.get("sha256"):
            digest = sha256_file(path)
            if digest != item["sha256"]:
                raise RuntimeError(f"hash mismatch for {path.name}")
        _ARRAYS[key] = np.load(path)
    return _ARRAYS[key]


def _four_surfaces(reference_g, probe_g, reference_b, probe_b):
    return {
        "GG": historical_correlation(reference_g, probe_g),
        "BB": historical_correlation(reference_b, probe_b),
        "GB": historical_correlation(reference_g, probe_b),
        "BG": historical_correlation(reference_b, probe_g),
    }


def _setting_scores(surfaces: dict) -> dict[str, dict]:
    peak = argmax_index(surfaces["GG"])
    scored = {}
    for setting in SETTINGS:
        if setting == "fixed_H0":
            coords = {name: (0, 0) for name in surfaces}
        elif setting == "common_HGG":
            coords = {name: peak for name in surfaces}
        else:
            coords = {name: argmax_index(surfaces[name]) for name in surfaces}
        values = {}
        points = {}
        for name, (y, x) in coords.items():
            parts = historical_pce(surfaces[name], y, x)
            values[name] = parts["S"]
            points[name] = {"y": parts["y"], "x": parts["x"]}
        scored[setting] = {"scores": values, "points": points}
    return scored


def _cosine(left: np.ndarray, right: np.ndarray):
    denominator = l2_norm(left) * l2_norm(right)
    if denominator == 0.0 or not np.isfinite(denominator):
        return None
    return float(np.inner(np.asarray(left, dtype=np.float64).ravel(), np.asarray(right, dtype=np.float64).ravel()) / denominator)


def run_private(context: dict, observed_path: Path) -> dict:
    ensure_historical_paths()
    from r4a.metrics import assessment_label, difference

    labels = load_historical_labels()
    primary, observed_audit = _index_observed(observed_path)
    templates = context["templates"]
    label_rows = []
    alignment_rows = []
    gg_errors = []
    negative_rows = []
    for index, pair in enumerate(context["pairs"], start=1):
        if pair["eligibility"] != "FULLY_REPLAYABLE":
            for setting in SETTINGS:
                for tau in (30, 60, 100):
                    historical = labels.get((pair["cohort"], pair["condition"], pair["reference_id"], pair["probe_id"], setting, str(tau)), "")
                    label_rows.append(_label_row(pair, setting, tau, historical, "", None, None, None, None, pair["eligibility"]))
            continue
        reference_g = _verified(pair["reference_g"])
        probe_g = _verified(pair["probe_g"])
        negative_rows.extend(_negative_pair(pair, templates))
        if not pair["counterfactual_available"]:
            for setting in SETTINGS:
                for tau in (30, 60, 100):
                    historical = labels.get((pair["cohort"], pair["condition"], pair["reference_id"], pair["probe_id"], setting, str(tau)), "")
                    label_rows.append(_label_row(pair, setting, tau, historical, "", None, None, None, None, "COUNTERFACTUAL_ARRAY_UNAVAILABLE"))
            continue
        reference_b = _verified(pair["reference_b"])
        probe_b = _verified(pair["probe_b"])
        surfaces = _four_surfaces(reference_g, probe_g, reference_b, probe_b)
        scored = _setting_scores(surfaces)
        change_r = difference(reference_g, reference_b)
        change_p = difference(probe_g, probe_b)
        true_surfaces = {
            "DD": historical_correlation(change_r, change_p),
            "DB": historical_correlation(change_r, probe_b),
            "BD": historical_correlation(reference_b, change_p),
            "BB": historical_correlation(reference_b, probe_b),
        }
        left_template = templates[pair["reference_key"]]["primary"]
        right_template = templates[pair["probe_key"]]["primary"]
        projected_r = project(center(reference_g), left_template)
        projected_p = project(center(probe_g), right_template)
        for setting in SETTINGS:
            values = scored[setting]["scores"]
            observed = primary.get((pair["cohort"], pair["condition"], pair["reference_id"], pair["probe_id"], setting))
            if observed and observed["s_kk"] != "" and values["GG"] is not None:
                gg_errors.append(abs(float(observed["s_kk"]) - values["GG"]))
            point = scored[setting]["points"]["GG"]
            y, x = point["y"], point["x"]
            for tau in (30, 60, 100):
                historical = labels.get((pair["cohort"], pair["condition"], pair["reference_id"], pair["probe_id"], setting, str(tau)), "")
                if any(values[name] is None for name in ("BB", "GG", "GB", "BG")):
                    recomputed = "UNDEFINED_SCORE"
                    availability = "D"
                else:
                    availability = "A"
                    recomputed = assessment_label(values["BB"], values["GG"], values["GB"], values["BG"], tau, availability)["label"]
                label_rows.append(_label_row(pair, setting, tau, historical, recomputed, values["GG"], values["BB"], values["GB"], values["BG"], availability))
            alignment_rows.append({
                "cohort": pair["cohort"],
                "profile": pair["profile"],
                "condition": pair["condition"],
                "reference_id": pair["reference_id"],
                "probe_id": pair["probe_id"],
                "setting": setting,
                "signed_alignment_reference": _cosine(projected_r["aligned"], center(change_r)),
                "signed_alignment_probe": _cosine(projected_p["aligned"], center(change_p)),
                "template_norm_reference": l2_norm(projected_r["aligned"]),
                "template_norm_probe": l2_norm(projected_p["aligned"]),
                "change_norm_reference": l2_norm(change_r),
                "change_norm_probe": l2_norm(change_p),
                "magnitude_ratio_reference": _ratio(l2_norm(projected_r["aligned"]), l2_norm(change_r)),
                "magnitude_ratio_probe": _ratio(l2_norm(projected_p["aligned"]), l2_norm(change_p)),
                "base_template_overlap_reference": _cosine(center(reference_b), projected_r["template"]),
                "base_template_overlap_probe": _cosine(center(probe_b), projected_p["template"]),
                "true_joint": float(true_surfaces["DD"][y, x]),
                "true_mixed_db": float(true_surfaces["DB"][y, x]),
                "true_mixed_bd": float(true_surfaces["BD"][y, x]),
                "observed_joint": _float(observed["c_tt"]) if observed else None,
                "observed_mixed_tv": _float(observed["c_tv"]) if observed else None,
                "observed_mixed_vt": _float(observed["c_vt"]) if observed else None,
                "limitation": "t is not d, and v is not the grain-off fingerprint",
            })
        if index % 50 == 0:
            print(f"private pairs {index}/{len(context['pairs'])}", flush=True)
    out = results_dir()
    _write(out / "private_counterfactual_labels.csv", label_rows)
    _write(out / "private_attribution.csv", alignment_rows)
    _write(out / "negative_controls.csv", negative_rows)
    summary = {
        "gg_max_abs_error": max(gg_errors) if gg_errors else None,
        "gg_compared": len(gg_errors),
        "identity_failures": observed_audit["identity_failures"],
        "label_rows": len(label_rows),
        "alignment_rows": len(alignment_rows),
        "negative_rows": len(negative_rows),
    }
    (out / "private_stage_summary.json").write_text(json.dumps(summary, indent=2))
    return {"labels": label_rows, "alignment": alignment_rows, "negative": negative_rows, "primary": primary, "controls": observed_audit["controls"], "summary": summary, "historical": labels}


def _ratio(numerator: float, denominator: float):
    if denominator == 0.0 or not np.isfinite(denominator):
        return None
    return float(numerator / denominator)


def _label_row(pair, setting, tau, historical, recomputed, gg, bb, gb, bg, availability):
    return {
        "cohort": pair["cohort"],
        "profile": pair["profile"],
        "condition": pair["condition"],
        "reference_id": pair["reference_id"],
        "probe_id": pair["probe_id"],
        "reference_device": pair["reference_device"],
        "probe_device": pair["probe_device"],
        "relation": pair["relation"],
        "setting": setting,
        "threshold": tau,
        "historical_label": historical,
        "recomputed_label": recomputed,
        "label_agreement": historical == recomputed if historical and recomputed else "",
        "S_GG": gg,
        "S_BB": bb,
        "S_GB": gb,
        "S_BG": bg,
        "availability": availability,
    }


def _negative_pair(pair, templates) -> list[dict]:
    rows = []
    specs = []
    if pair.get("counterfactual_available"):
        specs.append(("B", _verified(pair["reference_b"]), _verified(pair["probe_b"])))
    if pair.get("reference_n") and pair.get("probe_n") and pair["reference_n"]["path"].exists() and pair["probe_n"]["path"].exists():
        specs.append(("N", _verified(pair["reference_n"]), _verified(pair["probe_n"])))
    if pair.get("reference_e0") and pair.get("probe_e0") and not pair["e0_alias"] and pair["reference_e0"]["path"].exists() and pair["probe_e0"]["path"].exists():
        specs.append(("E0", _verified(pair["reference_e0"]), _verified(pair["probe_e0"])))
    elif pair.get("e0_alias"):
        rows.append(_negative_row(pair, "E0", "fixed_H0", None, None, None, None, "", "", "ALIAS_NOT_AN_INDEPENDENT_CONTROL"))
    left = templates[pair["reference_key"]]
    right = templates[pair["probe_key"]]
    from r6a2.inference import score_fingerprint

    for representation, left_array, right_array in specs:
        if left_array.shape != right_array.shape or left_array.shape != left["primary"].shape:
            rows.append(_negative_row(pair, representation, "fixed_H0", None, None, None, None, "", "", "SHAPE_MISMATCH"))
            continue
        support_left = score_fingerprint(left_array, left)
        support_right = score_fingerprint(right_array, right)
        bilateral = support_left["status"] == "CODEC_TEMPLATE_SUPPORTED" and support_right["status"] == "CODEC_TEMPLATE_SUPPORTED"
        bundle = component_surfaces(center(left_array), center(right_array), left["primary"], right["primary"])
        if not bundle["defined"]:
            rows.append(_negative_row(pair, representation, "fixed_H0", None, None, None, None, "", "", bundle.get("reason", "undefined")))
            continue
        from r8a.tsa import evaluate_bundle

        evaluated = evaluate_bundle(bundle)
        for setting in SETTINGS:
            item = evaluated[setting]
            pce = item["pce"]
            operational = diagnose(pce["KK"], pce["VV"], pce["KV"], pce["VK"], bilateral, True, 100)
            ungated = diagnose(pce["KK"], pce["VV"], pce["KV"], pce["VK"], True, True, 100)
            rows.append(_negative_row(pair, representation, setting, pce["KK"], pce["VV"], pce["KV"], pce["VK"], operational, ungated, ""))
    return rows


def _negative_row(pair, representation, setting, s_kk, s_vv, s_kv, s_vk, operational, ungated, reason):
    removed = s_kk is not None and s_vv is not None and s_kk >= 100 and s_vv < 100
    return {
        "cohort": pair["cohort"],
        "profile": pair["profile"],
        "condition": pair["condition"],
        "reference_id": pair["reference_id"],
        "probe_id": pair["probe_id"],
        "representation": representation,
        "setting": setting,
        "s_kk": s_kk,
        "s_vv": s_vv,
        "s_kv": s_kv,
        "s_vk": s_vk,
        "operational_category_100": operational,
        "ungated_category_100": ungated,
        "high_score_removed_at_100": removed,
        "reason": reason,
    }


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys()) if rows else ["empty"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if value is None else value for key, value in row.items()})


def _coverage(rows: list[dict], category: str) -> dict:
    applicable = [row for row in rows if row["category_100"] != "T6"]
    unavailable = [row for row in rows if row["category_100"] == "T6"]
    numerator = sum(row["category_100"] == category for row in applicable)
    either = sum(row["category_100"] in ("T1", "T2") for row in applicable)
    return {
        "full_denominator": len(rows),
        "applicable": len(applicable),
        "unavailable": len(unavailable),
        "numerator": numerator,
        "coverage": None if not applicable else numerator / len(applicable),
        "t1_or_t2": either,
        "t1_or_t2_coverage": None if not applicable else either / len(applicable),
    }


def build_reports(context: dict, private: dict, audit: dict) -> dict:
    primary = private["primary"]
    historical = private["historical"]
    labels = {(row["cohort"], row["condition"], row["reference_id"], row["probe_id"], row["setting"], str(row["threshold"])): row for row in private["labels"]}
    matched = []
    contingency = Counter()
    failures = []
    counterexamples = []
    for key, observed in primary.items():
        cohort, condition, reference, probe, setting = key
        if observed["template_family"] != "primary":
            continue
        for tau in ("30", "60", "100"):
            label_row = labels.get((cohort, condition, reference, probe, setting, tau))
            historical_label = historical.get((cohort, condition, reference, probe, setting, tau), "")
            if label_row and label_row["historical_label"]:
                historical_label = label_row["historical_label"]
            category = observed[f"category_{tau}"]
            if historical_label:
                contingency[(cohort, condition, setting, tau, historical_label, category)] += 1
            matched.append({
                "cohort": cohort,
                "profile": observed["profile"],
                "condition": condition,
                "setting": setting,
                "threshold": tau,
                "relation": observed["relation"],
                "reference_device": observed["reference_device"],
                "probe_device": observed["probe_device"],
                "reference_id": reference,
                "probe_id": probe,
                "historical_label": historical_label,
                "category": category,
                "b0": observed[f"b0_{tau}"],
                "b1": observed[f"b1_{tau}"],
                "b2": observed[f"b2_{tau}"],
                "b2_status": observed["b2_status"],
                "s_kk": observed["s_kk"],
                "s_vv": observed["s_vv"],
                "s_kv": observed["s_kv"],
                "s_vk": observed["s_vk"],
            })
            if tau == "100" and historical_label == "JOINT_DECODER_DEPENDENT_CROSSING" and category != "T1":
                failures.append(matched[-1])
            if tau == "100" and historical_label == "BASE_PERSISTENT_CROSSING":
                control_rows = private["controls"].get(key, [])
                counterexamples.append({
                    **matched[-1],
                    "s_bb": "" if label_row is None else label_row["S_BB"],
                    "s_gb": "" if label_row is None else label_row["S_GB"],
                    "s_bg": "" if label_row is None else label_row["S_BG"],
                    "support_reference": observed["support_reference"],
                    "support_probe": observed["support_probe"],
                    "historical_pair_support": observed["b2_100"],
                    "control_t1": sum(row["category_100"] == "T1" for row in control_rows),
                    "control_count": len(control_rows),
                    "wrong_t1": sum(row["category_100"] == "T1" and row["template_family"] == "wrong_schedule" for row in control_rows),
                    "phase_t1": sum(row["category_100"] == "T1" and row["template_family"] == "phase" for row in control_rows),
                })
    out = results_dir()
    _write(out / "matched_baseline_comparison.csv", matched)
    _write(out / "joint_crossing_failures.csv", failures)
    _write(out / "base_persistent_counterexamples.csv", counterexamples)
    contingency_rows = [
        {"cohort": key[0], "condition": key[1], "setting": key[2], "threshold": key[3], "historical_label": key[4], "tsa_category": key[5], "count": count}
        for key, count in sorted(contingency.items())
    ]
    _write(out / "contingency.csv", contingency_rows)
    gate_b_rows = [
        row for row in matched
        if row["cohort"] == "R6E" and row["condition"] == "FULL_CENTER" and row["setting"] == "fixed_H0" and row["threshold"] == "100" and row["historical_label"] == "JOINT_DECODER_DEPENDENT_CROSSING"
    ]
    gate_b = _coverage_from_matched(gate_b_rows)
    control_coverages = _control_coverages(private["controls"], gate_b_rows)
    device = _device_sensitivity(gate_b_rows)
    negative_harm = [row for row in private["negative"] if str(row.get("high_score_removed_at_100")).lower() == "true"]
    gates = _gates(gate_b, control_coverages, context, private, audit, negative_harm, device)
    (out / "gate_ledger.json").write_text(json.dumps(gates, indent=2))
    (out / "device_sensitivity.json").write_text(json.dumps(device, indent=2))
    _write_text(gates, gate_b, control_coverages, negative_harm, context)
    return gates


def _coverage_from_matched(rows: list[dict]) -> dict:
    applicable = [row for row in rows if row["category"] != "T6"]
    numerator = sum(row["category"] == "T1" for row in applicable)

    def flags(name):
        return sum(str(row[name]).lower() == "true" for row in applicable)

    return {
        "full_denominator": len(rows),
        "applicable": len(applicable),
        "unavailable": len(rows) - len(applicable),
        "t1": numerator,
        "t1_coverage": None if not applicable else numerator / len(applicable),
        "t1_or_t2": sum(row["category"] in ("T1", "T2") for row in applicable),
        "b0": flags("b0"),
        "b1": flags("b1"),
        "b2": flags("b2"),
        "b2_unavailable": sum(row["b2"] == "" for row in applicable),
    }


def _control_coverages(controls: dict, joint_rows: list[dict]) -> dict:
    by_identity = defaultdict(list)
    joint_keys = {(row["cohort"], row["condition"], row["reference_id"], row["probe_id"], row["setting"]) for row in joint_rows}
    for key, rows in controls.items():
        if key not in joint_keys:
            continue
        for row in rows:
            by_identity[row["template_identity"]].append(row["category_100"] == "T1")
    coverages = []
    for identity, flags in sorted(by_identity.items()):
        coverages.append({"template_identity": identity, "pairs": len(flags), "t1": sum(flags), "coverage": sum(flags) / len(flags) if flags else None})
    values = [item["coverage"] for item in coverages if item["coverage"] is not None]
    median = None if not values else float(np.median(values))
    return {"controls": coverages, "median": median, "minimum": min(values) if values else None, "maximum": max(values) if values else None}


def _device_sensitivity(joint_rows: list[dict]) -> dict:
    devices = sorted({row["reference_device"] for row in joint_rows} | {row["probe_device"] for row in joint_rows})
    folds = []
    for device in devices:
        kept = [row for row in joint_rows if row["reference_device"] != device and row["probe_device"] != device]
        folds.append({"left_out_device": device, **_coverage_from_matched(kept)})
    return {"folds": folds, "devices": devices}


def _gates(gate_b, control_coverages, context, private, audit, negative_harm, device) -> dict:
    from r8a.observe import hard_negative_audit

    support = hard_negative_audit(private["historical"])
    support["support"] = "INSUFFICIENT" if support["distinct_source_recording_pairs"] < 5 or support["physical_device_count"] < 3 else "SUFFICIENT"
    identity_ok = private["summary"]["identity_failures"] == 0
    gg_error = private["summary"]["gg_max_abs_error"]
    gg_ok = gg_error is None or gg_error < 1e-4
    gate_a = "PASS" if audit.get("observed_only") and identity_ok and gg_ok and audit.get("tests_passed") and audit.get("archives_ok") and audit.get("seal_before_private") else "NOT_ESTABLISHED"
    coverage = gate_b["t1_coverage"]
    gate_b_status = "PASS" if coverage is not None and coverage >= 0.80 else "NOT_ESTABLISHED"
    if support["support"] != "SUFFICIENT":
        gate_c = "GATE_C_INSUFFICIENT_SUPPORT"
        incremental = "NOT_ESTABLISHED"
    else:
        gate_c = "NOT_ESTABLISHED"
        incremental = "NOT_ESTABLISHED"
    correct = gate_b["t1_coverage"]
    median = control_coverages["median"]
    gate_d = "PASS" if correct is not None and median is not None and correct > median else "NOT_ESTABLISHED"
    superiority = "NOT_ESTABLISHED" if support["support"] != "SUFFICIENT" else gate_d
    gate_e = "PI_REVIEW_REQUIRED" if negative_harm else "REPORTED_NO_HIGH_SCORE_REMOVAL"
    if support["support"] != "SUFFICIENT":
        outcome = 4
    elif gate_b_status == "PASS" and gate_d == "PASS" and not negative_harm:
        outcome = 1
    elif gate_b_status == "PASS":
        outcome = 2
    elif correct is not None and correct >= 0.80:
        outcome = 3
    else:
        outcome = 5
    return {
        "gate_a": gate_a,
        "gate_b": gate_b_status,
        "gate_b_detail": gate_b,
        "gate_c": gate_c,
        "gate_c_incremental_claim": incremental,
        "hard_negative_support": support,
        "gate_d": gate_d,
        "gate_d_detail": {"correct_t1_coverage": correct, "control_median": median, "control_minimum": control_coverages["minimum"], "control_maximum": control_coverages["maximum"], "control_count": len(control_coverages["controls"])},
        "gate_d_discrimination_superiority": superiority,
        "gate_e": gate_e,
        "negative_high_score_removals": len(negative_harm),
        "scientific_outcome": outcome,
        "device_folds": len(device["folds"]),
        "gg_max_abs_error": gg_error,
        "identity_failures": private["summary"]["identity_failures"],
        "manuscript_writing": "ON_HOLD",
        "r8b": "NOT_AUTHORIZED",
    }


def _write_text(gates, gate_b, control_coverages, negative_harm, context) -> None:
    reports = results_dir().parent / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    outcome = gates["scientific_outcome"]
    meanings = {
        1: "TSA adds reliable pair-level discrimination beyond the historical CCEV support rule.",
        2: "TSA provides conditional evidence-dependence information and has identifiable counterexamples.",
        3: "TSA detects dependence on a template direction without reliably identifying decoder-counterfactual dependence.",
        4: "Available historical hard-negative support is insufficient to establish incremental discrimination value.",
        5: "TSA does not provide meaningful additional information beyond the existing CCEV rule.",
    }
    support = gates["hard_negative_support"]
    lines = [
        "# R8A scientific outcome",
        "",
        f"Primary outcome: Outcome {outcome}.",
        "",
        meanings[outcome],
        "",
        "This is a retrospective replay of previously observed cohorts. It is not a newly blinded experiment and it does not authorize manuscript writing.",
        "",
        f"Gate A: {gates['gate_a']}",
        f"Gate B: {gates['gate_b']} T1 {gate_b['t1']}/{gate_b['applicable']} applicable, full denominator {gate_b['full_denominator']}, unavailable {gate_b['unavailable']}.",
        f"Gate B baselines on that same joint set: B0 {gate_b['b0']}, B1 {gate_b['b1']}, B2 {gate_b['b2']}.",
        f"Gate C: {gates['gate_c']}. Distinct base-persistent source pairs {support['distinct_source_recording_pairs']}, devices {support['physical_device_count']}.",
        f"Gate D: {gates['gate_d']}. Correct T1 coverage {control_coverages and gates['gate_d_detail']['correct_t1_coverage']}, control median {gates['gate_d_detail']['control_median']}, range {gates['gate_d_detail']['control_minimum']} to {gates['gate_d_detail']['control_maximum']}.",
        f"Discrimination-specific superiority: {gates['gate_d_discrimination_superiority']}.",
        f"Gate E: {gates['gate_e']}. High-score removals on native or grain-off pairs: {len(negative_harm)}.",
        "",
        "T1 means the observed agreement depends on the registered template directions. It does not by itself establish decoder-counterfactual dependence.",
        "T3 means the crossing remains after template ablation. It does not prove a camera-sensor origin.",
        "v is not the grain-off fingerprint. t is not necessarily the decoder-induced difference.",
    ]
    (reports / "scientific_outcome.md").write_text("\n".join(lines) + "\n")
    limitations = [
        "# Limitations and claim scope",
        "",
        "The observed ablation removes every component in the registered template direction, including acquisition energy aligned with that direction.",
        "Fingerprint-level CCEV support is not pair-level evidence that a PCE score was created by decoder synthesis.",
        "Empirical full-frame templates are unavailable and were not resized.",
        "The historical pair-support baseline is unavailable at common_HGG.",
        "R6E strict Gate A remains NOT_ESTABLISHED. CCEV-W2 was not reopened and its failed confirmation stays failed.",
        "Repeated conditions, thresholds, and encoder profiles were not counted as new source pairs.",
        "No population camera-identification error rate is claimed.",
        "No reviewer score and no Strong-GO reassessment is assigned by this stage.",
        f"Template-key load errors: {json.dumps(context.get('template_errors', {}), sort_keys=True)}",
    ]
    (reports / "limitations.md").write_text("\n".join(limitations) + "\n")
