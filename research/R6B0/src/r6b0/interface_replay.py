"""Replay the 592 R6A2 observed-pair records through the minimal interface."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from .common import ROOT, log, read_csv, write_csv, write_json


def _import_r6a2():
    for entry in (
        ROOT / "research" / "R6A2" / "src",
        ROOT / "research" / "R6A2_INTERFACE_CORRECTION" / "src",
        ROOT / "research" / "R4A" / "src",
        ROOT / "research" / "R2A" / "src",
    ):
        text = str(entry)
        if text not in sys.path:
            sys.path.insert(0, text)
    from r6a2.cohort import manifest_banks, pairs_for, primary_banks, token_for
    from r6a2.protocol import COHORT_SLOTS, CONDITION_SLOTS
    from r6a2c.minimal_pair import paired_observed_projection, registered_signature

    return {
        "manifest_banks": manifest_banks,
        "pairs_for": pairs_for,
        "primary_banks": primary_banks,
        "token_for": token_for,
        "COHORT_SLOTS": COHORT_SLOTS,
        "CONDITION_SLOTS": CONDITION_SLOTS,
        "paired_observed_projection": paired_observed_projection,
        "registered_signature": registered_signature,
    }


def _prefer_r2a_common() -> None:
    """r6a2.pipeline puts R1B ahead of R2A. PCE must use the R2A common module."""
    r2a = str(ROOT / "research" / "R2A" / "src")
    r1b = str(ROOT / "research" / "R1B" / "src")
    sys.path = [entry for entry in sys.path if entry not in {r2a, r1b}]
    sys.path.insert(0, r2a)
    loaded = sys.modules.get("common")
    loaded_file = getattr(loaded, "__file__", "") or ""
    if loaded is not None and "R2A" not in Path(loaded_file).parts:
        del sys.modules["common"]
    partial = sys.modules.get("pce_scores")
    if partial is not None and not hasattr(partial, "circular_exclusion"):
        del sys.modules["pce_scores"]


def _primaries() -> dict[str, np.ndarray]:
    from r6a2.pipeline import TemplateIndex

    rows = read_csv(ROOT / "research" / "R6A2" / "manifests" / "template_bank_manifest.csv")
    spectrum = read_csv(ROOT / "research" / "R6A2" / "manifests" / "spectrum_control_construction.csv")
    for row in rows:
        row["sessions"] = int(row["sessions"])
        row["schedule_offset"] = int(row["schedule_offset"])
    for row in spectrum:
        row["sessions"] = int(row["sessions"])
        row["seed"] = int(row["seed"])
    empirical = ROOT / "research" / "R6A2" / "templates" / "empirical" / "U_m02_precrop.npy"
    index = TemplateIndex(rows, spectrum, empirical)
    keys = set()
    cache = {}

    def bundle(key: str) -> dict:
        if key not in cache:
            loaded = index.bundle(key)
            cache[key] = {"primary": np.asarray(loaded["primary"], dtype=np.float64)}
            keys.add(key)
        return cache[key]

    return bundle


def replay() -> dict:
    modules = _import_r6a2()
    banks = modules["primary_banks"]() + modules["manifest_banks"]("R4B") + modules["manifest_banks"]("R5")
    by_id = {bank["bank_id"]: bank for bank in banks}
    support = {}
    for row in read_csv(ROOT / "research" / "R6A2" / "results" / "private_score_identity.csv"):
        if row["representation"] == "G":
            support[row["bank_id"]] = row["status"]
    historical = read_csv(ROOT / "research" / "R6A2" / "results" / "observed_pairwise_projection_results.csv")
    historical_by_key = {
        (row["reference_token"], row["probe_token"], row["cohort_slot"], row["condition_slot"]): row for row in historical
    }
    bundle_for = _primaries()
    _prefer_r2a_common()
    arrays = {}

    def load_observed(path: Path) -> np.ndarray:
        key = str(path)
        if key not in arrays:
            arrays[key] = np.load(path)
        return arrays[key]

    produced = []
    numeric_fields = (
        "j_template_h0",
        "j_template_hgg",
        "c_observed_h0",
        "pce_h0",
        "pce_peak",
        "inner_templates_h0",
        "decomposition_max_abs",
    )
    worst = 0.0
    mismatches = []
    for pair in modules["pairs_for"](banks):
        reference = pair["reference"]
        probe = pair["probe"]
        reference_token = modules["token_for"](reference["bank_id"], "G")
        probe_token = modules["token_for"](probe["bank_id"], "G")
        if "G" not in reference["representations"] or "G" not in probe["representations"]:
            row = {
                "reference_token": reference_token,
                "probe_token": probe_token,
                "status": "UNAVAILABLE",
                "support_reference": support.get(reference["bank_id"], "UNAVAILABLE"),
                "support_probe": support.get(probe["bank_id"], "UNAVAILABLE"),
                "high_score_codec_template_support": False,
            }
        else:
            assumptions = {
                "reference_session": reference["sessions"],
                "probe_session": probe["sessions"],
                "reference_geometry": reference["geometry"],
                "probe_geometry": probe["geometry"],
                "reference_shape": load_observed(reference["representations"]["G"]["path"]).shape,
                "probe_shape": load_observed(probe["representations"]["G"]["path"]).shape,
            }
            row = modules["paired_observed_projection"](
                reference_token,
                probe_token,
                load_observed(reference["representations"]["G"]["path"]),
                load_observed(probe["representations"]["G"]["path"]),
                bundle_for(reference["template_key"]),
                bundle_for(probe["template_key"]),
                support.get(reference["bank_id"], "UNAVAILABLE"),
                support.get(probe["bank_id"], "UNAVAILABLE"),
                assumptions,
            )
        row["cohort_slot"] = modules["COHORT_SLOTS"][pair["cohort"]]
        row["condition_slot"] = modules["CONDITION_SLOTS"][pair["condition"]]
        row["reference_bank_id"] = reference["bank_id"]
        row["probe_bank_id"] = probe["bank_id"]
        produced.append(row)
        key = (reference_token, probe_token, row["cohort_slot"], row["condition_slot"])
        previous = historical_by_key.get(key)
        if previous is None:
            mismatches.append({"key": "|".join(key), "reason": "missing historical row"})
            continue
        for field in numeric_fields:
            observed = row.get(field)
            expected = _float(previous.get(field))
            if observed is None or expected is None:
                if observed != expected and not (observed is None and expected is None):
                    mismatches.append({"key": "|".join(key), "field": field, "reason": "null mismatch"})
                continue
            delta = abs(float(observed) - expected)
            worst = max(worst, delta)
            if delta > 1e-6:
                mismatches.append({"key": "|".join(key), "field": field, "delta": delta})
        for field in ("peak_shift_y", "peak_shift_x", "status"):
            if str(row.get(field)) != str(_number_or_text(previous.get(field))):
                mismatches.append({"key": "|".join(key), "field": field, "replay": row.get(field), "historical": previous.get(field)})
        if str(row.get("high_score_codec_template_support")).lower() != previous.get("high_score_codec_template_support", "").lower():
            mismatches.append({"key": "|".join(key), "field": "high_score_codec_template_support"})
        if len(produced) % 100 == 0:
            log(f"minimal interface replay {len(produced)}")
    delivery = _delivery(produced)
    report = {
        "replayed_rows": len(produced),
        "historical_rows": len(historical),
        "max_abs_difference": worst,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches[:20],
        "signature": modules["registered_signature"](),
        "operating_system_sandbox": False,
        "isolation": "API and argument contract only",
        "delivery_pair": delivery,
        "passed": len(produced) == len(historical) == 592 and not mismatches and worst <= 1e-6,
    }
    return {"rows": produced, "report": report}


def _delivery(rows: list[dict]) -> dict:
    selected = [
        row
        for row in rows
        if row.get("reference_bank_id") == "FV_D10_R1|DELIVERY_CENTER" and row.get("probe_bank_id") == "FV_D39_P1|DELIVERY_CENTER"
    ]
    if len(selected) != 1:
        return {"found": len(selected)}
    row = selected[0]
    historical_label = _historical_delivery_label()
    return {
        "found": 1,
        "reference_bank_id": row["reference_bank_id"],
        "probe_bank_id": row["probe_bank_id"],
        "reference_token": row["reference_token"],
        "probe_token": row["probe_token"],
        "peak_shift_y": row.get("peak_shift_y"),
        "peak_shift_x": row.get("peak_shift_x"),
        "pce_h0": row.get("pce_h0"),
        "pce_peak": row.get("pce_peak"),
        "support_reference": row.get("support_reference"),
        "support_probe": row.get("support_probe"),
        "j_template_h0": row.get("j_template_h0"),
        "j_template_hgg": row.get("j_template_hgg"),
        "high_score_codec_template_support": row.get("high_score_codec_template_support"),
        "historical_fixed_h0_label": historical_label.get("fixed_H0"),
        "historical_ordinary_peak_label": historical_label.get("ordinary_peak_search"),
        "preserved_interpretation": "BASE_PERSISTENT_CROSSING at the ordinary peak; fixed H0 remains NO_REGISTERED_CROSSING. This correction does not reclassify the pair.",
    }


def _historical_delivery_label() -> dict:
    labels = {}
    path = ROOT / "research" / "R5" / "results" / "assessment_labels.csv"
    if not path.exists():
        return labels
    for row in read_csv(path):
        if row.get("condition") != "DELIVERY_CENTER":
            continue
        if "FV_D10_R1" not in row.get("reference_recording", "") or "FV_D39_P1" not in row.get("probe_recording", ""):
            continue
        if row.get("score_setting") not in {"fixed_H0", "ordinary_peak_search"}:
            continue
        if row.get("availability_mode") not in {None, "", "A", "historical"}:
            continue
        labels[row["score_setting"]] = row.get("label")
    return labels


def _float(value):
    if value is None or value == "":
        return None
    return float(value)


def _number_or_text(value):
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except ValueError:
        return value
    if number.is_integer():
        return int(number)
    return value


def write_replay(destination_rows: Path, destination_report: Path) -> dict:
    payload = replay()
    fields = [
        "reference_token",
        "probe_token",
        "cohort_slot",
        "condition_slot",
        "reference_bank_id",
        "probe_bank_id",
        "status",
        "j_template_h0",
        "j_template_hgg",
        "c_observed_h0",
        "pce_h0",
        "pce_peak",
        "peak_shift_y",
        "peak_shift_x",
        "inner_templates_h0",
        "decomposition_max_abs",
        "support_reference",
        "support_probe",
        "j_template_hgg",
        "high_score_codec_template_support",
    ]
    # The list above repeated j_template_hgg. Keep one stable column order.
    fields = list(dict.fromkeys(fields))
    write_csv(destination_rows, payload["rows"], fields)
    write_json(destination_report, payload["report"])
    log(f"interface replay passed={payload['report']['passed']} max_abs={payload['report']['max_abs_difference']}")
    return payload["report"]
