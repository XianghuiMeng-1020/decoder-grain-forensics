"""Observed projection and private counterfactual comparison.

Correlation and labels are the frozen CFEA functions. They are imported here and not reimplemented.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from .common import ROOT, read_csv
from .inference import projection_coefficient, projection_score
from .protocol import B1_WRONG_OFFSET, B2_PHASE_SEED, HIGH_SCORE_PCE, JOIN_MAX_ABS_PCE


def _cfea():
    for entry in (ROOT / "research" / "R4A" / "src", ROOT / "research" / "R2A" / "src", ROOT / "research" / "R4AR" / "src"):
        text = str(entry)
        if text not in sys.path:
            sys.path.insert(0, text)
    from r4a.metrics import (
        argmax_signed,
        assessment_label,
        correlation_from_arrays,
        difference,
        discrepancy,
        pce_parts,
    )

    return {
        "argmax_signed": argmax_signed,
        "assessment_label": assessment_label,
        "correlation_from_arrays": correlation_from_arrays,
        "difference": difference,
        "discrepancy": discrepancy,
        "pce_parts": pce_parts,
    }


def _project(fingerprint: np.ndarray, template: np.ndarray):
    coefficient, norm, centered = projection_coefficient(fingerprint, template)
    if coefficient is None:
        return None
    projected = coefficient * np.asarray(template, dtype=np.float64)
    return {
        "coefficient": coefficient,
        "norm": norm,
        "centered": centered,
        "projected": projected,
        "remainder": centered - projected,
    }


def observed_projection(pairs: list[dict], load_array, template_bundle) -> list[dict]:
    """Pair observed grain-on fingerprints only. Grain-off arrays are not accepted."""
    cfea = _cfea()
    correlation = cfea["correlation_from_arrays"]
    pce_parts = cfea["pce_parts"]
    argmax_signed = cfea["argmax_signed"]
    discrepancy = cfea["discrepancy"]
    rows = []
    for index, pair in enumerate(pairs, start=1):
        reference = pair["reference"]
        probe = pair["probe"]
        if "G" not in reference["representations"] or "G" not in probe["representations"]:
            rows.append(_unavailable(pair, "observed grain-on fingerprint is absent"))
            continue
        left = load_array(reference["representations"]["G"]["path"])
        right = load_array(probe["representations"]["G"]["path"])
        left_bundle = template_bundle(reference["template_key"])
        right_bundle = template_bundle(probe["template_key"])
        projected_left = _project(left, left_bundle["primary"])
        projected_right = _project(right, right_bundle["primary"])
        if projected_left is None or projected_right is None:
            rows.append(_unavailable(pair, "centered norm is zero"))
            continue
        observed = correlation(left, right)
        component_pp = correlation(projected_left["projected"], projected_right["projected"])
        component_pr = correlation(projected_left["projected"], projected_right["remainder"])
        component_rp = correlation(projected_left["remainder"], projected_right["projected"])
        component_rr = correlation(projected_left["remainder"], projected_right["remainder"])
        identity = discrepancy(observed, component_pp + component_pr + component_rp + component_rr)
        template_surface = correlation(left_bundle["primary"], right_bundle["primary"])
        scaled = projected_left["coefficient"] * projected_right["coefficient"] * template_surface
        template_identity = discrepancy(component_pp, scaled)
        peak_y, peak_x = argmax_signed(observed)
        pce_fixed = pce_parts(observed, 0, 0)
        pce_peak = pce_parts(observed, peak_y, peak_x)
        support_left = pair["support_reference"] == "CODEC_TEMPLATE_SUPPORTED"
        support_right = pair["support_probe"] == "CODEC_TEMPLATE_SUPPORTED"
        joint = float(component_pp[0, 0])
        flag = bool(
            pce_fixed["defined"]
            and pce_fixed["S"] is not None
            and pce_fixed["S"] >= HIGH_SCORE_PCE
            and support_left
            and support_right
            and joint > 0.0
        )
        rows.append(
            {
                "reference_token": pair["reference_token"],
                "probe_token": pair["probe_token"],
                "reference_bank_id": reference["bank_id"],
                "probe_bank_id": probe["bank_id"],
                "cohort": pair["cohort"],
                "condition": pair["condition"],
                "matrix_scope": pair["matrix_scope"],
                "relation": pair["relation"],
                "genuine": pair["genuine"],
                "same_model": pair["same_model"],
                "j_template_h0": joint,
                "j_template_hgg": float(component_pp[peak_y, peak_x]),
                "c_observed_h0": float(observed[0, 0]),
                "c_observed_hgg": float(observed[peak_y, peak_x]),
                "pce_h0": pce_fixed["S"],
                "pce_peak": pce_peak["S"],
                "peak_y": peak_y,
                "peak_x": peak_x,
                "peak_shift_y": pce_peak["shift_y"],
                "peak_shift_x": pce_peak["shift_x"],
                "coefficient_reference": projected_left["coefficient"],
                "coefficient_probe": projected_right["coefficient"],
                "norm_reference": projected_left["norm"],
                "norm_probe": projected_right["norm"],
                "inner_templates_h0": float(template_surface[0, 0]),
                "template_identity_max_abs": template_identity["max_abs"],
                "template_identity_passed": template_identity["passed"],
                "decomposition_max_abs": identity["max_abs"],
                "decomposition_passed": identity["passed"],
                "support_reference": pair["support_reference"],
                "support_probe": pair["support_probe"],
                "high_score_codec_template_support": flag,
                "status": "DEFINED",
            }
        )
        if index % 100 == 0:
            from .common import log

            log(f"observed projection {index}/{len(pairs)}")
    return rows


def _unavailable(pair: dict, reason: str) -> dict:
    return {
        "reference_token": pair["reference_token"],
        "probe_token": pair["probe_token"],
        "reference_bank_id": pair["reference"]["bank_id"],
        "probe_bank_id": pair["probe"]["bank_id"],
        "cohort": pair["cohort"],
        "condition": pair["condition"],
        "matrix_scope": pair["matrix_scope"],
        "relation": pair["relation"],
        "genuine": pair["genuine"],
        "same_model": pair["same_model"],
        "j_template_h0": None,
        "j_template_hgg": None,
        "c_observed_h0": None,
        "c_observed_hgg": None,
        "pce_h0": None,
        "pce_peak": None,
        "peak_y": None,
        "peak_x": None,
        "peak_shift_y": None,
        "peak_shift_x": None,
        "coefficient_reference": None,
        "coefficient_probe": None,
        "norm_reference": None,
        "norm_probe": None,
        "inner_templates_h0": None,
        "template_identity_max_abs": None,
        "template_identity_passed": False,
        "decomposition_max_abs": None,
        "decomposition_passed": False,
        "support_reference": pair.get("support_reference"),
        "support_probe": pair.get("support_probe"),
        "high_score_codec_template_support": False,
        "status": "UNAVAILABLE",
        "reason": reason,
    }


def counterfactual_validation(observed_rows: list[dict], banks_by_id: dict, load_array, template_bundle) -> list[dict]:
    cfea = _cfea()
    correlation = cfea["correlation_from_arrays"]
    difference = cfea["difference"]
    pce_parts = cfea["pce_parts"]
    assessment_label = cfea["assessment_label"]
    rows = []
    for index, observed in enumerate(observed_rows, start=1):
        reference = banks_by_id[observed["reference_bank_id"]]
        probe = banks_by_id[observed["probe_bank_id"]]
        row = {
            "reference_token": observed["reference_token"],
            "probe_token": observed["probe_token"],
            "reference_bank_id": reference["bank_id"],
            "probe_bank_id": probe["bank_id"],
            "cohort": observed["cohort"],
            "condition": observed["condition"],
            "matrix_scope": observed["matrix_scope"],
            "relation": observed["relation"],
            "genuine": observed["genuine"],
            "same_model": observed["same_model"],
            "j_template_h0": observed["j_template_h0"],
            "j_template_hgg": observed["j_template_hgg"],
            "c_observed_h0": observed["c_observed_h0"],
            "pce_h0": observed["pce_h0"],
            "pce_peak": observed["pce_peak"],
            "high_score_codec_template_support": observed["high_score_codec_template_support"],
            "status": observed["status"],
        }
        needed = ("G", "B")
        if observed["status"] != "DEFINED" or any(rep not in reference["representations"] or rep not in probe["representations"] for rep in needed):
            row.update({"j_true_h0": None, "label": "INSUFFICIENT_COUNTERFACTUAL_EVIDENCE", "availability": "D"})
            rows.append(row)
            continue
        grain_left = load_array(reference["representations"]["G"]["path"])
        grain_right = load_array(probe["representations"]["G"]["path"])
        base_left = load_array(reference["representations"]["B"]["path"])
        base_right = load_array(probe["representations"]["B"]["path"])
        true_left = difference(grain_left, base_left)
        true_right = difference(grain_right, base_right)
        true_surface = correlation(true_left, true_right)
        j_true = float(true_surface[0, 0])
        j_template = observed["j_template_h0"]
        absolute = abs(j_template - j_true)
        relative = None if j_true == 0.0 else absolute / abs(j_true)
        norms = observed["norm_reference"] * observed["norm_probe"]
        normalized = None if norms == 0.0 else absolute / norms
        c_bb = correlation(base_left, base_right)
        c_gb = correlation(grain_left, base_right)
        c_bg = correlation(base_left, grain_right)
        c_gg = correlation(grain_left, grain_right)
        bb = pce_parts(c_bb, 0, 0)["S"]
        gg = pce_parts(c_gg, 0, 0)["S"]
        gb = pce_parts(c_gb, 0, 0)["S"]
        bg = pce_parts(c_bg, 0, 0)["S"]
        label = assessment_label(bb, gg, gb, bg, HIGH_SCORE_PCE, "A")
        baseline = _baselines(observed, reference, probe, grain_left, grain_right, true_left, true_right, j_true, template_bundle, correlation)
        row.update(
            {
                "j_true_h0": j_true,
                "j_true_hgg": float(true_surface[observed["peak_y"], observed["peak_x"]]),
                "absolute_error": absolute,
                "relative_error": relative,
                "normalized_error": normalized,
                "sign_agreement": int(np.sign(j_template)) == int(np.sign(j_true)),
                "S_GG": gg,
                "S_BB": bb,
                "S_GB": gb,
                "S_BG": bg,
                "availability": "A",
                "label": label["label"],
                **baseline,
            }
        )
        rows.append(row)
        if index % 100 == 0:
            from .common import log

            log(f"counterfactual validation {index}/{len(observed_rows)}")
    return rows


def _baselines(observed, reference, probe, grain_left, grain_right, true_left, true_right, j_true, template_bundle, correlation) -> dict:
    errors = {}
    estimates = {}
    for name, left_template, right_template in (
        ("B1", _control(template_bundle(reference["template_key"]), "wrong", B1_WRONG_OFFSET), _control(template_bundle(probe["template_key"]), "wrong", B1_WRONG_OFFSET)),
        ("B2", _control(template_bundle(reference["template_key"]), "phase", B2_PHASE_SEED), _control(template_bundle(probe["template_key"]), "phase", B2_PHASE_SEED)),
    ):
        projected_left = _project(grain_left, left_template)
        projected_right = _project(grain_right, right_template)
        if projected_left is None or projected_right is None:
            estimates[name] = None
            errors[name] = None
            continue
        estimate = float(correlation(projected_left["projected"], projected_right["projected"])[0, 0])
        estimates[name] = estimate
        errors[name] = abs(estimate - j_true)
    empirical_left = template_bundle(reference["template_key"])["empirical"]
    empirical_right = template_bundle(probe["template_key"])["empirical"]
    if empirical_left is None or empirical_right is None:
        estimates["B3"] = None
        errors["B3"] = None
    else:
        projected_left = _project(grain_left, empirical_left)
        projected_right = _project(grain_right, empirical_right)
        estimate = float(correlation(projected_left["projected"], projected_right["projected"])[0, 0])
        estimates["B3"] = estimate
        errors["B3"] = abs(estimate - j_true)
    estimates["B4"] = 0.0
    errors["B4"] = abs(j_true)
    estimates["B5"] = observed["c_observed_h0"]
    errors["B5"] = abs(observed["c_observed_h0"] - j_true)
    estimates["template"] = observed["j_template_h0"]
    errors["template"] = abs(observed["j_template_h0"] - j_true)
    alignment_left = _alignment(true_left, template_bundle(reference["template_key"])["primary"])
    alignment_right = _alignment(true_right, template_bundle(probe["template_key"])["primary"])
    return {
        "estimate_template": estimates["template"],
        "estimate_B1": estimates["B1"],
        "estimate_B2": estimates["B2"],
        "estimate_B3": estimates["B3"],
        "estimate_B4": estimates["B4"],
        "estimate_B5": estimates["B5"],
        "abs_error_template": errors["template"],
        "abs_error_B1": errors["B1"],
        "abs_error_B2": errors["B2"],
        "abs_error_B3": errors["B3"],
        "abs_error_B4": errors["B4"],
        "abs_error_B5": errors["B5"],
        "alignment_reference": alignment_left["alignment"],
        "alignment_probe": alignment_right["alignment"],
        "energy_reference": alignment_left["energy"],
        "energy_probe": alignment_right["energy"],
    }


def _control(bundle: dict, family: str, identifier: int) -> np.ndarray:
    pairs = bundle["wrong_pairs"] if family == "wrong" else bundle["phase_pairs"]
    for key, template in pairs:
        if int(key) == int(identifier):
            return template
    raise KeyError(f"missing {family} control {identifier}")


def _alignment(difference_array: np.ndarray, template: np.ndarray) -> dict:
    score = projection_score(difference_array, template)
    if score is None:
        return {"alignment": None, "energy": None, "positive": False}
    return {"alignment": score, "energy": score * score, "positive": score > 0.0}


def bank_alignment(banks: list[dict], load_array, template_bundle) -> list[dict]:
    rows = []
    for bank in banks:
        if "G" not in bank["representations"] or "B" not in bank["representations"]:
            rows.append({"bank_id": bank["bank_id"], "status": "UNAVAILABLE", "alignment": None, "directional_energy": None, "positive": False})
            continue
        grain = load_array(bank["representations"]["G"]["path"])
        base = load_array(bank["representations"]["B"]["path"])
        change = grain.astype(np.float64) - base.astype(np.float64)
        measured = _alignment(change, template_bundle(bank["template_key"])["primary"])
        rows.append(
            {
                "bank_id": bank["bank_id"],
                "cohort": bank["cohort"],
                "condition": bank["condition"],
                "device_key": bank["device_key"],
                "cohort_name": bank["cohort_name"],
                "role": bank["role"],
                "status": "DEFINED" if measured["alignment"] is not None else "UNDEFINED_SCORE",
                "alignment": measured["alignment"],
                "directional_energy": measured["energy"],
                "positive": measured["positive"],
            }
        )
    return rows


def load_historical_tables() -> dict:
    r4a_labels = {}
    for row in read_csv(ROOT / "research" / "R4A" / "results" / "evidence_assessment_labels.csv"):
        if row["aggregation"] != "primary" or row["profile"] != "E1-Q18-D0":
            continue
        if row["score_setting"] != "fixed_H0" or row["threshold"] != "100":
            continue
        if row["availability_mode"] != "historical" or row["availability_code"] != "A":
            continue
        r4a_labels[(row["reference_id"], row["probe_id"])] = row
    r4a_joint = {}
    for row in read_csv(ROOT / "research" / "R4A" / "results" / "correlation_component_results.csv"):
        if row["aggregation"] != "primary" or row["profile"] != "E1-Q18-D0" or row["displacement"] != "H0":
            continue
        r4a_joint[(row["reference_id"], row["probe_id"])] = float(row["j"])
    acid = _label_index(ROOT / "research" / "R4B" / "results" / "assessment_labels.csv")
    floreview = _label_index(ROOT / "research" / "R5" / "results" / "assessment_labels.csv")
    delivery = {}
    for row in read_csv(ROOT / "research" / "R5" / "results" / "fingerprint_scores.csv"):
        if row["condition"] != "DELIVERY_CENTER":
            continue
        if row["reference_recording"] != "FV_D10_R1" or row["probe_recording"] != "FV_D39_P1":
            continue
        if row["score_setting"] not in ("ordinary_peak_search", "fixed_H0", "common_HGG"):
            continue
        delivery[(row["pair"], row["score_setting"])] = row
    return {"r4a_labels": r4a_labels, "r4a_joint": r4a_joint, "r4b_labels": acid, "r5_labels": floreview, "delivery_scores": delivery}


def _label_index(path: Path) -> dict:
    index = {}
    for row in read_csv(path):
        if row["score_setting"] != "fixed_H0" or row["threshold"] != "100" or row["availability_mode"] != "A":
            continue
        index[(row["condition"], row["reference_recording"], row["probe_recording"])] = row
    return index


def index_from_shift(shift: int, length: int) -> int:
    signed = -int(shift)
    if 0 <= signed <= length // 2:
        return int(signed)
    return int(signed + length)
