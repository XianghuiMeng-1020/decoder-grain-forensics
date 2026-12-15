"""Historical hard-negative challenge using existing matching matrices."""

from __future__ import annotations

from collections import Counter, defaultdict

from r4a.metrics import assessment_label
from r6a2.cohort import token_for
from r6a2.protocol import HIGH_SCORE_PCE, SUPPORT_THRESHOLD

from .common import R6A2, ROOT, read_csv

DATASETS = {"A": "R3A", "B": "R4B", "C": "R5"}


def _float(value):
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _flag(value) -> bool:
    return str(value).lower() == "true"


def _support_index() -> dict[str, str]:
    rows = read_csv(R6A2 / "results" / "observed_template_support_results.csv")
    return {row["token"]: row["status"] for row in rows}


def _alias_banks() -> set[str]:
    grouped = defaultdict(dict)
    for row in read_csv(R6A2 / "results" / "registered_input_manifest.csv"):
        grouped[row["bank_id"]][row["representation"]] = row["sha256"]
    return {bank for bank, reps in grouped.items() if reps.get("E0") and reps.get("E0") == reps.get("B")}


def _recording(bank_id: str) -> str:
    return bank_id.split("|", 1)[0]


def _r3a_scores() -> dict[tuple, dict]:
    table = {}
    path = ROOT / "research" / "R3A" / "results" / "primary_fingerprint_scores.csv"
    for row in read_csv(path):
        if row["aggregation"] != "primary":
            continue
        table[(row["reference_device"], row["probe_recording"], row["condition"])] = row
    return table


def _later_scores() -> dict[tuple, dict]:
    table = {}
    for dataset in ("R4B", "R5"):
        path = ROOT / "research" / dataset / "results" / "fingerprint_scores.csv"
        for row in read_csv(path):
            key = (row["condition"], row["reference_recording"], row["probe_recording"], row["pair"], row["score_setting"])
            table[key] = row
    return table


def _lookup_pair(row: dict, pair: str, setting: str, r3a: dict, later: dict):
    cohort = row["cohort"]
    if cohort == "A":
        reference = _recording(row["reference_bank_id"])
        device = reference[: -len("_REF")] if reference.endswith("_REF") else reference
        probe = _recording(row["probe_bank_id"])
        found = r3a.get((device, probe, pair))
        if found is None:
            return None, None, None
        pce = _float(found["pce_fixed"] if setting == "fixed_H0" else found["pce_peak"])
        shift_y = _float(found["shift_y"]) if setting != "fixed_H0" else 0.0
        shift_x = _float(found["shift_x"]) if setting != "fixed_H0" else 0.0
        return pce, shift_y, shift_x
    condition = row["condition"]
    reference = _recording(row["reference_bank_id"])
    probe = _recording(row["probe_bank_id"])
    found = later.get((condition, reference, probe, pair, setting))
    if found is None:
        return None, None, None
    return _float(found["pce"]), _float(found["shift_y"]), _float(found["shift_x"])


def build_hard_negative_tables() -> dict:
    validation = read_csv(R6A2 / "results" / "private_joint_component_validation.csv")
    supports = _support_index()
    aliases = _alias_banks()
    r3a = _r3a_scores()
    later = _later_scores()
    catalog = []
    fixed_rows = []
    peak_rows = []
    flag_mismatches = 0
    for row in validation:
        left = supports.get(token_for(row["reference_bank_id"], "G"))
        right = supports.get(token_for(row["probe_bank_id"], "G"))
        pce_fixed = _float(row["pce_h0"])
        pce_peak = _float(row["pce_peak"])
        joint_fixed = _float(row["j_template_h0"])
        joint_peak = _float(row["j_template_hgg"])
        recomputed = bool(
            pce_fixed is not None
            and pce_fixed >= HIGH_SCORE_PCE
            and left == "CODEC_TEMPLATE_SUPPORTED"
            and right == "CODEC_TEMPLATE_SUPPORTED"
            and joint_fixed is not None
            and joint_fixed > 0.0
        )
        if recomputed != _flag(row["high_score_codec_template_support"]):
            flag_mismatches += 1
        label = assessment_label(_float(row["S_BB"]), _float(row["S_GG"]), _float(row["S_GB"]), _float(row["S_BG"]), HIGH_SCORE_PCE, "A")
        nn_fixed, _, _ = _lookup_pair(row, "NN", "fixed_H0", r3a, later)
        nn_peak, nn_y, nn_x = _lookup_pair(row, "NN", "ordinary_peak_search", r3a, later)
        e0_fixed, _, _ = _lookup_pair(row, "E0E0", "fixed_H0", r3a, later)
        e0_peak, _, _ = _lookup_pair(row, "E0E0", "ordinary_peak_search", r3a, later)
        bb_peak, peak_y, peak_x = _lookup_pair(row, "BB", "ordinary_peak_search", r3a, later)
        gb_peak, _, _ = _lookup_pair(row, "GB", "ordinary_peak_search", r3a, later)
        bg_peak, _, _ = _lookup_pair(row, "BG", "ordinary_peak_search", r3a, later)
        gg_peak, _, _ = _lookup_pair(row, "GG", "ordinary_peak_search", r3a, later)
        reference_alias = row["reference_bank_id"] in aliases
        probe_alias = row["probe_bank_id"] in aliases
        e0_independent = not reference_alias and not probe_alias
        peak_label = assessment_label(bb_peak, gg_peak, gb_peak, bg_peak, HIGH_SCORE_PCE, "A" if None not in (bb_peak, gg_peak, gb_peak, bg_peak) else "D")
        identity = {
            "dataset": DATASETS[row["cohort"]],
            "cohort": row["cohort"],
            "condition": row["condition"],
            "matrix_scope": row["matrix_scope"],
            "reference_bank_id": row["reference_bank_id"],
            "probe_bank_id": row["probe_bank_id"],
            "relation": row["relation"],
            "genuine": row["genuine"],
            "same_model": row["same_model"],
        }
        catalog.append(
            {
                **identity,
                "stored_label": row["label"],
                "recomputed_label": label["label"],
                "S_BB": _float(row["S_BB"]),
                "S_GB": _float(row["S_GB"]),
                "S_BG": _float(row["S_BG"]),
                "S_GG": _float(row["S_GG"]),
                "NN_fixed": nn_fixed,
                "NN_peak": nn_peak,
                "E0_fixed": e0_fixed,
                "E0_peak": e0_peak,
                "e0_alias_reference": reference_alias,
                "e0_alias_probe": probe_alias,
                "e0_independent_recording": e0_independent,
                "support_reference": left,
                "support_probe": right,
                "support_threshold": SUPPORT_THRESHOLD,
            }
        )
        fixed_methods = {
            "CCEV": recomputed,
            "B0": pce_fixed is not None and pce_fixed >= HIGH_SCORE_PCE,
            "B1_empirical": _positive(row.get("estimate_B3"), pce_fixed),
            "B2_wrong_128": _positive(row.get("estimate_B1"), pce_fixed),
            "B3_phase_61201": _positive(row.get("estimate_B2"), pce_fixed),
        }
        fixed_rows.append({**identity, "coordinate": "fixed_H0", "label": label["label"], "pce": pce_fixed, "joint": joint_fixed, **{f"flag_{name}": value for name, value in fixed_methods.items()}})
        peak_flag = bool(
            pce_peak is not None
            and pce_peak >= HIGH_SCORE_PCE
            and left == "CODEC_TEMPLATE_SUPPORTED"
            and right == "CODEC_TEMPLATE_SUPPORTED"
            and joint_peak is not None
            and joint_peak > 0.0
        )
        peak_rows.append(
            {
                **identity,
                "coordinate": "observed_peak",
                "label": peak_label["label"],
                "pce": pce_peak if gg_peak is None else gg_peak,
                "stored_pce_peak": pce_peak,
                "joint": joint_peak,
                "peak_y": peak_y if peak_y is not None else nn_y,
                "peak_x": peak_x if peak_x is not None else nn_x,
                "flag_CCEV": peak_flag,
                "flag_B0": (gg_peak if gg_peak is not None else pce_peak) is not None and (gg_peak if gg_peak is not None else pce_peak) >= HIGH_SCORE_PCE,
                "flag_B1_empirical": "",
                "flag_B2_wrong_128": "",
                "flag_B3_phase_61201": "",
                "baseline_peak_status": "NOT_IN_HISTORICAL_MATRIX",
            }
        )
    summary = _coverage(fixed_rows, "fixed_H0")
    summary["peak"] = _coverage(peak_rows, "observed_peak")
    summary["groups"] = len(validation)
    summary["datasets"] = dict(Counter(row["dataset"] for row in catalog))
    summary["stored_flag_mismatches"] = flag_mismatches
    summary["e0_alias_groups"] = sum(not row["e0_independent_recording"] for row in catalog)
    summary["e0_independent_groups"] = sum(row["e0_independent_recording"] for row in catalog)
    summary["delivery_witness"] = _delivery(catalog, fixed_rows, peak_rows)
    summary["categories"] = _categories(catalog, peak_rows)
    return {"catalog": catalog, "fixed": fixed_rows, "peak": peak_rows, "summary": summary}


def _categories(catalog: list[dict], peak_rows: list[dict]) -> dict:
    def high(value) -> bool:
        return value is not None and value >= HIGH_SCORE_PCE

    fixed = Counter(row["recomputed_label"] for row in catalog)
    peak = Counter(row["label"] for row in peak_rows)
    return {
        "fixed_labels": dict(fixed),
        "peak_labels": dict(peak),
        "high_score_native_fixed": sum(high(row["NN_fixed"]) for row in catalog),
        "high_score_grain_disabled_fixed": sum(high(row["S_BB"]) for row in catalog),
        "high_score_independent_e0_fixed": sum(high(row["E0_fixed"]) and row["e0_independent_recording"] for row in catalog),
        "alias_e0_not_counted_as_independent": sum(not row["e0_independent_recording"] for row in catalog),
        "insufficient_note": "A category with fewer than five independent cases is reported as a limitation and is not enlarged by duplication.",
    }


def _positive(estimate, pce) -> bool:
    value = _float(estimate)
    return bool(pce is not None and pce >= HIGH_SCORE_PCE and value is not None and value > 0.0)


def _coverage(rows: list[dict], coordinate: str) -> dict:
    methods = [key[len("flag_") :] for key in rows[0] if key.startswith("flag_") and rows[0][key] != ""]
    report = {"coordinate": coordinate}
    for method in methods:
        flagged = [row for row in rows if row.get(f"flag_{method}") is True]
        positives = [row for row in rows if row["label"] == "JOINT_DECODER_DEPENDENT_CROSSING"]
        persistent = [row for row in rows if row["label"] == "BASE_PERSISTENT_CROSSING"]
        mixed = [row for row in rows if row["label"] == "DECODER_DEPENDENT_CROSSING"]
        report[method] = {
            "positive_coverage": _rate(flagged, positives),
            "false_support_base_persistent": _rate(flagged, persistent),
            "false_support_mixed": _rate(flagged, mixed),
            "base_persistent_count": len(persistent),
            "mixed_count": len(mixed),
            "positive_count": len(positives),
            "insufficient_base_persistent": len(persistent) < 5,
            "insufficient_mixed": len(mixed) < 5,
        }
    return report


def _rate(flagged: list[dict], selected: list[dict]) -> dict:
    if not selected:
        return {"hits": 0, "denominator": 0, "fraction": None}
    chosen = {id(row) for row in selected}
    hits = sum(id(row) in chosen for row in flagged)
    return {"hits": hits, "denominator": len(selected), "fraction": hits / len(selected)}


def _delivery(catalog, fixed_rows, peak_rows) -> dict:
    def match(rows):
        return [
            row
            for row in rows
            if row["condition"] == "DELIVERY_CENTER" and "FV_D10_R1" in row["reference_bank_id"] and "FV_D39_P1" in row["probe_bank_id"]
        ]
    return {"catalog": match(catalog), "fixed": match(fixed_rows), "peak": match(peak_rows)}
