"""Aggregate registered CFEA records without treating cells as independent devices."""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from r4a.common import RESULTS, parse_bool, parse_float, read_csv, write_csv, write_json
from r4a.protocol import PI_MEAN_PATTERN_MEDIANS

GROUPS = (
    ("R3A", "primary", "factorial", "evaluation_only", "genuine"),
    ("R3A", "primary", "factorial", "evaluation_only", "same_model_impostor"),
    ("R3A", "primary", "factorial", "evaluation_only", "different_model_impostor"),
    ("R3A", "primary", "factorial", "evaluation_only", "different_device"),
    ("R3A", "secondary", "factorial", "evaluation_only", "different_device"),
    ("R3A", "primary", "factorial", "includes_development", "different_device"),
    ("R2B", "n96", "factorial", "historical_registered", "different_device"),
    ("R2A", "n48", "factorial", "historical_registered", "different_device"),
)


def summarize() -> dict:
    components = read_csv(RESULTS / "correlation_component_results.csv")
    pce = read_csv(RESULTS / "pce_attribution_results.csv")
    labels = read_csv(RESULTS / "evidence_assessment_labels.csv")
    availability = read_csv(RESULTS / "evidence_availability_results.csv")
    reselection = read_csv(RESULTS / "peak_reselection_results.csv")
    identities = read_csv(RESULTS / "correlation_surface_identity_results.csv")
    pce_index = {(row["comparison_id"], row["displacement"]): row for row in pce}
    joined = []
    for row in components:
        item = dict(row)
        item.update({f"pce_{key}": value for key, value in pce_index[(row["comparison_id"], row["displacement"])].items() if key not in item})
        joined.append(item)
    _write_group_tables(joined, labels, reselection, availability)
    exploratory = _exploratory(joined)
    hypotheses = _hypotheses(joined, labels, reselection, availability, identities)
    identity_summary = _identity_summary(identities)
    energy = {}
    energy_path = RESULTS.parent / "manifests" / "temporal_energy_medians.json"
    if energy_path.exists():
        energy = __import__("json").loads(energy_path.read_text(encoding="utf-8"))
    summary = {
        "stage": "R4A",
        "method": "Counterfactual Forensic Evidence Attribution",
        "held_out_confirmation": False,
        "historical_r3a_scores_previously_observed": True,
        "diagnostic_thresholds_are_not_operating_points": True,
        "cells_are_not_independent_devices": True,
        "exploratory_precheck": exploratory,
        "hypotheses": hypotheses,
        "identity": identity_summary,
        "temporal_energy": energy,
        "pi_mean_pattern_medians": PI_MEAN_PATTERN_MEDIANS,
        "beyond_b3": _beyond_b3(exploratory, hypotheses),
        "limitations": _limitations(),
    }
    write_json(RESULTS / "r4a_summary.json", summary)
    _write_report(summary)
    return summary


def _write_group_tables(joined, labels, reselection, availability) -> None:
    genuine_rows = []
    model_rows = []
    device_rows = []
    probe_rows = []
    ablation_rows = []
    for study, aggregation, family, scope, relation, profile in _iter_groups(joined):
        cells = _select(joined, study, aggregation, family, scope, relation, "H0", profile)
        if not cells:
            continue
        genuine_rows.append(_distribution_row(study, aggregation, family, scope, relation, cells, "H0", profile))
        if study == "R3A" and relation in ("same_model_impostor", "different_model_impostor", "genuine"):
            model_rows.append(_distribution_row(study, aggregation, family, scope, relation, cells, "H0", profile))
        ablation_rows.extend(_ablation(study, aggregation, family, scope, relation, cells, labels, reselection, profile))
    for key, bucket in _bucket(joined, ("study", "aggregation", "family", "profile", "reference_id")).items():
        h0 = [row for row in bucket if row["displacement"] == "H0" and row["family"] == "factorial"]
        if h0:
            device_rows.append(_entity_row("reference_device", key, h0))
    for key, bucket in _bucket(joined, ("study", "aggregation", "family", "profile", "probe_id")).items():
        h0 = [row for row in bucket if row["displacement"] == "H0" and row["family"] == "factorial"]
        if h0:
            probe_rows.append(_entity_row("probe", key, h0))
    write_csv(RESULTS / "genuine_impostor_summary.csv", genuine_rows)
    write_csv(RESULTS / "same_model_different_model_summary.csv", model_rows)
    write_csv(RESULTS / "device_level_summary.csv", device_rows)
    write_csv(RESULTS / "probe_level_summary.csv", probe_rows)
    write_csv(RESULTS / "baseline_ablation_results.csv", ablation_rows)
    label_counts = []
    for row in labels:
        if row["availability_mode"] != "historical" or row["score_setting"] != "fixed_H0":
            continue
    # The detailed labels remain in evidence_assessment_labels.csv. Group counts are inside the distribution rows.
    _ = label_counts, availability


def _iter_groups(joined):
    seen = set()
    groups = []
    for row in joined:
        if row["displacement"] != "H0" or row["family"] != "factorial":
            continue
        relations = ("genuine", "different_device")
        if row["study"] == "R3A":
            relations = ("genuine", "same_model_impostor", "different_model_impostor", "different_device")
        profile = "" if row["study"] == "R3A" else row["profile"]
        for relation in relations:
            key = (row["study"], row["aggregation"], row["family"], row["matrix_scope"], relation, profile)
            if key not in seen:
                seen.add(key)
                groups.append(key)
    return groups


def _select(rows, study, aggregation, family, scope, relation, displacement, profile=""):
    found = []
    for row in rows:
        if row["study"] != study or row["aggregation"] != aggregation or row["family"] != family:
            continue
        if row["matrix_scope"] != scope or row["displacement"] != displacement:
            continue
        if profile and row["profile"] != profile:
            continue
        if relation == "different_device" and _flag(row, "genuine"):
            continue
        if relation != "different_device" and row["relation"] != relation:
            continue
        found.append(row)
    return found


def _distribution_row(study, aggregation, family, scope, relation, cells, displacement, profile="") -> dict:
    def values(key):
        return [_num(row, key) for row in cells]

    stats_s = _stats(values("pce_S1"))
    stats_bb = _stats(values("pce_S0"))
    stats_j = _stats(values("j"))
    stats_ratio = _stats(values("joint_ratio"))
    stats_mag = _stats(values("joint_magnitude_ratio"))
    stats_peak = _stats(values("pce_A_peak"))
    stats_background = _stats(values("pce_A_background"))
    return {
        "study": study,
        "aggregation": aggregation,
        "profile": profile,
        "family": family,
        "matrix_scope": scope,
        "relation": relation,
        "displacement": displacement,
        "n_cells": len(cells),
        "n_reference_devices": len({row["reference_id"] for row in cells}),
        "n_probe_recordings": len({row["probe_id"] for row in cells}),
        "cells_are_not_independent_devices": True,
        "gg_median": stats_s[0],
        "gg_iqr": stats_s[1],
        "gg_min": stats_s[2],
        "gg_max": stats_s[3],
        "bb_median": stats_bb[0],
        "joint_median": stats_j[0],
        "joint_ratio_median": stats_ratio[0],
        "joint_magnitude_ratio_median": stats_mag[0],
        "a_peak_median": stats_peak[0],
        "a_background_median": stats_background[0],
        "negative_delta_count": sum(1 for row in cells if _num(row, "pce_delta_S") is not None and _num(row, "pce_delta_S") < 0),
        "negative_joint_ratio_count": sum(1 for row in cells if _num(row, "joint_ratio") is not None and _num(row, "joint_ratio") < 0),
        "cancellation_count": sum(1 for row in cells if _flag(row, "cancellation")),
        "undefined_pce_count": sum(1 for row in cells if _num(row, "pce_S1") is None or _num(row, "pce_S0") is None),
    }


def _entity_row(kind, key, cells) -> dict:
    study, aggregation, family, profile, entity = key
    return {
        "grouping": kind,
        "study": study,
        "aggregation": aggregation,
        "profile": profile,
        "family": family,
        "entity_id": entity,
        "n_cells": len(cells),
        "n_devices_represented_by_this_row": 1 if kind == "reference_device" else len({row["reference_id"] for row in cells}),
        "gg_median": _stats([_num(row, "pce_S1") for row in cells])[0],
        "bb_median": _stats([_num(row, "pce_S0") for row in cells])[0],
        "joint_ratio_median": _stats([_num(row, "joint_ratio") for row in cells])[0],
        "negative_delta_count": sum(1 for row in cells if _num(row, "pce_delta_S") is not None and _num(row, "pce_delta_S") < 0),
        "interpretation_unit": "cells nested in devices and recordings; not a population error rate",
    }


def _ablation(study, aggregation, family, scope, relation, cells, labels, reselection, profile="") -> list[dict]:
    if not cells:
        return []
    ids = {row["comparison_id"] for row in cells}
    re_rows = [row for row in reselection if row["comparison_id"] in ids]
    label_rows = [
        row for row in labels
        if row["comparison_id"] in ids and row["score_setting"] == "fixed_H0" and row["availability_code"] == "A" and row["availability_mode"] == "historical" and row["threshold"] == "100"
    ]
    counts = Counter(row["label"] for row in label_rows)
    shared = {
        "study": study,
        "aggregation": aggregation,
        "profile": profile,
        "family": family,
        "matrix_scope": scope,
        "relation": relation,
        "n_cells": len(cells),
        "classifier_ranking": False,
    }
    gg = [_num(row, "pce_S1") for row in cells]
    bb = [_num(row, "pce_S0") for row in cells]
    gb = [_num(row, "pce_S_GB") for row in cells]
    bg = [_num(row, "pce_S_BG") for row in cells]
    delta = [_num(row, "pce_delta_S") for row in cells]
    rows = [
        {**shared, "method": "B0", "quantity": "observed_GG_fixed_PCE", "median": _stats(gg)[0], "count_at_least_100": _count_ge(gg, 100), "extra": ""},
        {**shared, "method": "B1", "quantity": "probe_grain_off_GB_fixed_PCE", "median": _stats(gb)[0], "count_at_least_100": _count_ge(gb, 100), "extra": ""},
        {**shared, "method": "B2", "quantity": "reference_grain_off_BG_fixed_PCE", "median": _stats(bg)[0], "count_at_least_100": _count_ge(bg, 100), "extra": ""},
        {**shared, "method": "B3", "quantity": "both_grain_off_BB_fixed_PCE", "median": _stats(bb)[0], "count_at_least_100": _count_ge(bb, 100), "extra": "mandatory strong baseline"},
        {**shared, "method": "B4", "quantity": "GG_minus_BB", "median": _stats(delta)[0], "count_at_least_100": "", "extra": "scalar difference only"},
        {**shared, "method": "M1", "quantity": "median_signed_joint_component", "median": _stats([_num(row, "j") for row in cells])[0], "count_at_least_100": "", "extra": f"median_joint_ratio={_stats([_num(row, 'joint_ratio') for row in cells])[0]}"},
        {**shared, "method": "M2", "quantity": "median_A_peak_and_A_background", "median": _stats([_num(row, "pce_A_peak") for row in cells])[0], "count_at_least_100": "", "extra": f"median_A_background={_stats([_num(row, 'pce_A_background') for row in cells])[0]}"},
        {**shared, "method": "M3", "quantity": "peak_reselection_and_availability", "median": _stats([_num(row, "base_peak_reselection_term") for row in re_rows])[0], "count_at_least_100": sum(1 for row in re_rows if _flag(row, "displacement_changed")), "extra": f"label_counts_100={dict(counts)}"},
    ]
    return rows


def _exploratory(joined) -> dict:
    cells = _select(joined, "R3A", "primary", "factorial", "evaluation_only", "different_device", "H0")
    crossings = [row for row in cells if _num(row, "pce_S1") is not None and _num(row, "pce_S1") >= 100]
    ratios = [_num(row, "joint_ratio") for row in crossings]
    ratio_median = _stats(ratios)[0]
    pi = 0.9970817384
    return {
        "n_evaluation_different_device": len(cells),
        "c_dd_positive": sum(1 for row in cells if _num(row, "j") is not None and _num(row, "j") > 0),
        "gg_fixed_exceeds_bb": sum(1 for row in cells if _num(row, "pce_delta_S") is not None and _num(row, "pce_delta_S") > 0),
        "a_peak_positive": sum(1 for row in cells if _num(row, "pce_A_peak") is not None and _num(row, "pce_A_peak") > 0),
        "gg_fixed_at_least_100": len(crossings),
        "median_signed_joint_ratio_among_crossings": ratio_median,
        "pi_approximate_median": pi,
        "median_minus_pi_approximation": None if ratio_median is None else ratio_median - pi,
        "status": "post_observation_method_development_evidence",
        "not_a_preregistered_confirmation": True,
    }


def _hypotheses(joined, labels, reselection, availability, identities) -> dict:
    cells = _select(joined, "R3A", "primary", "factorial", "evaluation_only", "different_device", "H0")
    crossings = [row for row in cells if _num(row, "pce_S1") is not None and _num(row, "pce_S1") >= 100 and (_num(row, "pce_S0") is None or _num(row, "pce_S0") < 100)]
    largest = 0
    for row in crossings:
        magnitudes = [abs(_num(row, key) or 0) for key in ("b", "r", "p_component", "j")]
        if magnitudes[3] == max(magnitudes):
            largest += 1
    re_index = {row["comparison_id"]: row for row in reselection}
    changed = 0
    sign_diff = 0
    positive_reselection = 0
    for row in cells:
        item = re_index.get(row["comparison_id"])
        if item is None:
            continue
        if _flag(item, "displacement_changed"):
            changed += 1
        fixed = _num(row, "pce_delta_S")
        searched = _num(item, "delta_peak_search")
        if fixed is not None and searched is not None and np.sign(fixed) != np.sign(searched):
            sign_diff += 1
        term = _num(item, "base_peak_reselection_term")
        if term is not None and term > 0:
            positive_reselection += 1
    one_sided = [_num(row, "pce_S_GB") for row in cells]
    full_delta = [_num(row, "pce_delta_S") for row in cells]
    negative_delta = sum(1 for row in joined if row["displacement"] == "H0" and row["family"] == "factorial" and _num(row, "pce_delta_S") is not None and _num(row, "pce_delta_S") < 0)
    negative_ratio = sum(1 for row in joined if row["displacement"] == "H0" and row["family"] == "factorial" and _num(row, "joint_ratio") is not None and _num(row, "joint_ratio") < 0)
    suppression = sum(
        1 for row in labels
        if row["label"] == "DECODER_ASSOCIATED_SUPPRESSION" and row["availability_code"] == "A" and row["score_setting"] == "fixed_H0"
    )
    by_study = {}
    for row in identities:
        bucket = by_study.setdefault(row["study"], {"n": 0, "passed": 0})
        bucket["n"] += 1
        bucket["passed"] += int(_flag(row, "passed_all") is True)
    return {
        "H1_joint_component_on_decoder_dependent_crossings": {
            "n_crossings_gg100_bb_below": len(crossings),
            "median_joint_ratio": _stats([_num(row, "joint_ratio") for row in crossings])[0],
            "median_joint_magnitude_ratio": _stats([_num(row, "joint_magnitude_ratio") for row in crossings])[0],
            "joint_is_largest_absolute_component": largest,
        },
        "H2_peak_and_background": {
            "median_A_peak": _stats([_num(row, "pce_A_peak") for row in crossings])[0],
            "median_A_background": _stats([_num(row, "pce_A_background") for row in crossings])[0],
            "negative_A_peak": sum(1 for row in crossings if _num(row, "pce_A_peak") is not None and _num(row, "pce_A_peak") < 0),
            "negative_A_background": sum(1 for row in crossings if _num(row, "pce_A_background") is not None and _num(row, "pce_A_background") < 0),
        },
        "H3_reselection_not_identical_to_fixed": {
            "n": len(cells),
            "displacement_changed": changed,
            "sign_disagreement": sign_diff,
            "positive_reselection_term": positive_reselection,
        },
        "H4_single_sided_less_complete": {
            "median_GB": _stats(one_sided)[0],
            "median_GG_minus_BB": _stats(full_delta)[0],
            "masked_rows_without_joint_component": sum(1 for row in availability if row["availability_mode"] == "controlled_mask" and row["reports_joint_component"] == "false"),
        },
        "H5_negative_and_mixed_retained": {
            "negative_fixed_delta": negative_delta,
            "negative_joint_ratio": negative_ratio,
            "suppression_labels": suppression,
        },
        "H6_identity_by_study": by_study,
    }


def _identity_summary(identities) -> dict:
    failing = [row["comparison_id"] for row in identities if _flag(row, "passed_all") is not True]
    history = [row["comparison_id"] for row in identities if _flag(row, "history_passed") is not True]
    max_abs = max((_num(row, "gg_pred_vs_direct_max_abs") or 0) for row in identities) if identities else None
    return {
        "comparisons": len(identities),
        "identity_failures": failing,
        "historical_pce_failures": history,
        "max_gg_surface_abs_discrepancy": max_abs,
        "atol": 1e-8,
        "rtol": 1e-10,
    }


def _beyond_b3(exploratory, hypotheses) -> str:
    h1 = hypotheses["H1_joint_component_on_decoder_dependent_crossings"]
    return (
        "B3 reports only the grain-off score. "
        f"On the {exploratory['n_evaluation_different_device']} primary evaluation different-device cells, "
        f"GG fixed PCE exceeds BB in {exploratory['gg_fixed_exceeds_bb']} and "
        f"{exploratory['gg_fixed_at_least_100']} reach the diagnostic value 100. "
        f"Among the {h1['n_crossings_gg100_bb_below']} cells where GG reaches 100 and BB does not, "
        f"the median signed joint ratio is {h1['median_joint_ratio']} and the joint term is the largest absolute component in {h1['joint_is_largest_absolute_component']} cells. "
        "That identifies the correlation term B3 does not report. "
        "It is not a claim that M3 is a better camera classifier, and this inspected cohort is not an untouched confirmation."
    )


def _limitations() -> list[str]:
    return [
        "High PCE is not by itself decoder contamination.",
        "A grain-off score does not prove a common acquisition device.",
        "The decomposition does not recover sensor information lost during compression.",
        "Diagnostic crossings are not calibrated false-positive rates or population error rates.",
        "The six-device R3A evaluation cohort was already inspected and is not independent confirmation of CFEA.",
        "Correlation bilinearity is not the claimed contribution.",
        "Disabling AV1 grain is the counterfactual intervention, not the attribution method.",
        "Pairwise cells are nested in a small number of devices and recordings.",
        "Other non-unique artifacts can remain in the base reconstruction.",
        "A missing counterfactual is insufficient evidence, not evidence that codec contamination is absent.",
    ]


def _write_report(summary: dict) -> None:
    exploratory = summary["exploratory_precheck"]
    lines = [
        "# R4A execution report",
        "",
        "Status is recorded in `r4a_summary.json` after the correctness tests are attached.",
        "",
        "CFEA attributes an observed forensic correlation surface to decoder-independent and decoder-dependent fingerprint components. It does not reconstruct a sensor fingerprint that encoding has removed.",
        "",
        "## Exploratory precheck, recomputed",
        "",
        f"- Evaluation different-device cells: {exploratory['n_evaluation_different_device']}",
        f"- Positive C_DD at zero displacement: {exploratory['c_dd_positive']}",
        f"- GG fixed PCE greater than BB: {exploratory['gg_fixed_exceeds_bb']}",
        f"- Positive peak-numerator contribution: {exploratory['a_peak_positive']}",
        f"- GG fixed PCE at least 100: {exploratory['gg_fixed_at_least_100']}",
        f"- Median signed C_DD/C_GG among those crossings: {exploratory['median_signed_joint_ratio_among_crossings']}",
        f"- Difference from the PI approximation 0.9970817384: {exploratory['median_minus_pi_approximation']}",
        "",
        "These figures are post-observation method-development evidence.",
        "",
        "## What is added beyond B3",
        "",
        summary["beyond_b3"],
        "",
        "## Limitations",
        "",
    ]
    lines.extend(f"- {item}" for item in summary["limitations"])
    lines.append("")
    (RESULTS.parent / "reports" / "R4A_EXECUTION_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def _bucket(rows, keys):
    found = defaultdict(list)
    for row in rows:
        found[tuple(row[key] for key in keys)].append(row)
    return found


def _stats(values):
    clean = [value for value in values if value is not None and np.isfinite(value)]
    if not clean:
        return (None, None, None, None, 0)
    array = np.asarray(clean, dtype=np.float64)
    return (
        float(np.median(array)),
        float(np.percentile(array, 75) - np.percentile(array, 25)),
        float(np.min(array)),
        float(np.max(array)),
        int(array.size),
    )


def _count_ge(values, threshold: float) -> int:
    return sum(1 for value in values if value is not None and value >= threshold)


def _num(row, key):
    value = row.get(key)
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return parse_float(str(value))


def _flag(row, key):
    value = row.get(key)
    if isinstance(value, bool):
        return value
    return parse_bool(str(value)) if value not in (None, "") else False
