"""Corrected availability analysis and newly included historical groups.

Original R4A complete-information tables are read and are not rewritten.
"""

from __future__ import annotations

import numpy as np

from r4ar.availability import available_observation, labels_for_result, select_permitted
from r4ar.common import ROOT, log, parse_float, read_csv, write_csv
from r4ar.protocol import ANCHOR_COMPARISON, ATOL, PI_MEDIANS, RTOL, THRESHOLDS

META = (
    "comparison_id",
    "catalog_origin",
    "study",
    "aggregation",
    "profile",
    "encoder",
    "family",
    "matrix_scope",
    "relation",
    "genuine",
    "reference_id",
    "probe_id",
    "condition_a",
    "condition_b",
    "e0_basis",
)


class ArrayCache:
    def __init__(self):
        self._arrays = {}
        self._tokens = {}

    def get(self, relative: str) -> np.ndarray:
        if relative not in self._arrays:
            array = np.load(ROOT / relative)
            array.setflags(write=False)
            self._arrays[relative] = array
            self._tokens[relative] = (array.shape, float(np.sum(array[:1])))
        return self._arrays[relative]

    def unchanged(self) -> bool:
        for relative, array in self._arrays.items():
            shape, token = self._tokens[relative]
            if array.shape != shape or float(np.sum(array[:1])) != token or array.flags.writeable:
                return False
        return True


def run(specs: list[dict]) -> dict:
    cache = ArrayCache()
    stored = _stored_r4a()
    r2a_history = _history_index(
        ROOT / "research" / "R2A" / "results" / "archived_fingerprint_scores.csv",
        ("device_a", "device_b", "encoder", "condition_a", "condition_b", "frames", "mode_a", "mode_b"),
    )
    r2b_history = _history_index(
        ROOT / "research" / "R2B" / "results" / "encoded_fingerprint_scores.csv",
        ("profile", "prefix", "ref_device", "probe_device", "ref_mode", "probe_mode", "matrix_kind"),
        require={"matrix_kind": "same", "profile": "E1-Q28-D1"},
    )
    availability_rows = []
    attribution_rows = []
    reselection_rows = []
    label_rows = []
    audit_rows = []
    component_rows = []
    pce_rows = []
    added_reselection_rows = []
    identity_rows = []
    partial_vs_stored = []
    for index, spec in enumerate(specs, start=1):
        fixture = {
            "k_rg": cache.get(spec["ref_g"]),
            "k_pg": cache.get(spec["probe_g"]),
            "k_rb": cache.get(spec["ref_b"]),
            "k_pb": cache.get(spec["probe_b"]),
        }
        if spec["catalog_origin"] == "r4ar_added":
            full = available_observation("A", select_permitted("A", fixture))
            _record_added(spec, full, component_rows, pce_rows, added_reselection_rows, identity_rows, r2a_history, r2b_history)
            reference_scores = _scores_from_full(full)
        else:
            reference_scores = stored["scores"][spec["comparison_id"]]
            full = None
        availability_rows.extend(_mode_a_rows(spec, reference_scores, full))
        label_rows.extend(_mode_a_labels(spec, reference_scores, stored["labels"].get(spec["comparison_id"], {})))
        for mode in ("B", "C", "D"):
            partial = available_observation(mode, select_permitted(mode, fixture))
            availability_rows.extend(_partial_rows(spec, partial))
            label_rows.extend(_partial_labels(spec, partial))
            if mode in ("B", "C"):
                attribution_rows.extend(_attribution_rows(spec, partial))
                reselection_rows.append(_reselection_row(spec, partial))
                audit_rows.extend(_audit_rows(spec, mode, partial, reference_scores))
                partial_vs_stored.extend(_stored_match_rows(spec, mode, partial, reference_scores))
        if index % 50 == 0 or index == len(specs):
            log(f"availability {index}/{len(specs)}")
    if not cache.unchanged():
        raise RuntimeError("a cached fingerprint became writable or changed")
    _emit(ROOT / "research" / "R4AR" / "results" / "corrected_availability_results.csv", availability_rows)
    _emit(ROOT / "research" / "R4AR" / "results" / "corrected_partial_pce_attribution.csv", attribution_rows)
    _emit(ROOT / "research" / "R4AR" / "results" / "corrected_partial_peak_reselection.csv", reselection_rows)
    _emit(ROOT / "research" / "R4AR" / "results" / "corrected_assessment_labels.csv", label_rows)
    _emit(ROOT / "research" / "R4AR" / "results" / "full_vs_partial_information_comparison.csv", audit_rows)
    _emit(ROOT / "research" / "R4AR" / "results" / "added_historical_component_results.csv", component_rows)
    _emit(ROOT / "research" / "R4AR" / "results" / "added_historical_pce_attribution.csv", pce_rows)
    _emit(ROOT / "research" / "R4AR" / "results" / "added_historical_reselection_results.csv", added_reselection_rows)
    _emit(ROOT / "research" / "R4AR" / "results" / "added_historical_identity_results.csv", identity_rows)
    crossing_rows = _crossing_summary(label_rows, audit_rows)
    _emit(ROOT / "research" / "R4AR" / "results" / "single_sided_crossing_results.csv", crossing_rows)
    anchors = _anchors(specs, availability_rows, stored["scores"])
    return {
        "cache_unchanged": True,
        "availability_rows": len(availability_rows),
        "partial_vs_stored_failures": [row for row in partial_vs_stored if not row["passed"]],
        "historical_identity_failures": [row["comparison_id"] for row in identity_rows if row["history_passed"] == "false" or row["history_passed"] is False],
        "surface_identity_failures": [row["comparison_id"] for row in identity_rows if row["surface_passed"] == "false" or row["surface_passed"] is False],
        "label_mismatches": [row["comparison_id"] for row in label_rows if row.get("matches_r4a_label") == "false"],
        "anchors": anchors,
        "crossings": crossing_rows,
    }


def _stored_r4a() -> dict:
    scores = {}
    for row in read_csv(ROOT / "research" / "R4A" / "results" / "pce_attribution_results.csv"):
        scores.setdefault(row["comparison_id"], {})[row["displacement"]] = {
            "S_GG": parse_float(row["S_GG"]),
            "S_BB": parse_float(row["S_BB"]),
            "S_GB": parse_float(row["S_GB"]),
            "S_BG": parse_float(row["S_BG"]),
            "y": int(float(row["y"])),
            "x": int(float(row["x"])),
        }
    for row in read_csv(ROOT / "research" / "R4A" / "results" / "peak_reselection_results.csv"):
        scores[row["comparison_id"]]["peak"] = {
            "S_GG": parse_float(row["S_GG_hGG"]),
            "S_BB": parse_float(row["S_BB_hBB"]),
            "S_GB": parse_float(row["S_GB_own_peak"]),
            "S_BG": parse_float(row["S_BG_own_peak"]),
            "y": int(float(row["hgg_y"])),
            "x": int(float(row["hgg_x"])),
            "alternative_y": int(float(row["hbb_y"])),
            "alternative_x": int(float(row["hbb_x"])),
        }
    labels = {}
    for row in read_csv(ROOT / "research" / "R4A" / "results" / "evidence_assessment_labels.csv"):
        if row["availability_code"] != "A":
            continue
        labels.setdefault(row["comparison_id"], {})[(row["score_setting"], row["threshold"])] = row["label"]
    return {"scores": scores, "labels": labels}


def _mode_a_rows(spec: dict, scores: dict, full) -> list[dict]:
    rows = []
    if full is None:
        mapping = {
            "fixed_H0": scores["H0"],
            "common_HGG": scores["HGG"],
            "common_HBB": scores["HBB"],
            "ordinary_peak_search": scores["peak"],
        }
        for setting, item in mapping.items():
            rows.append({
                **_meta(spec),
                "availability_mode": "A",
                "kind": "FULL_INFORMATION",
                "information_source": "preserved_r4a_complete_information",
                "score_setting": setting,
                "alternative_name": "BB",
                "S_GG": item["S_GG"],
                "S_BB": item["S_BB"],
                "S_GB": item["S_GB"],
                "S_BG": item["S_BG"],
                "S_alternative": item["S_BB"],
                "delta_GG_minus_BB": _subtract(item["S_GG"], item["S_BB"]),
                "defined": item["S_GG"] is not None and item["S_BB"] is not None,
                "y": item["y"],
                "x": item["x"],
            })
        return rows
    for item in full["rows"]:
        rows.append({
            **_meta(spec),
            "availability_mode": "A",
            "kind": "FULL_INFORMATION",
            "information_source": "recomputed_for_added_group",
            "score_setting": item["score_setting"],
            "alternative_name": "BB",
            "S_GG": item["S_GG"],
            "S_BB": item["S_BB"],
            "S_GB": item["S_GB"],
            "S_BG": item["S_BG"],
            "S_alternative": item["S_BB"],
            "delta_GG_minus_BB": item["delta"],
            "defined": item["defined"],
            "y": item["y"],
            "x": item["x"],
        })
    return rows


def _mode_a_labels(spec: dict, scores: dict, historical: dict) -> list[dict]:
    from r4a.metrics import assessment_label

    settings = {
        "fixed_H0": scores["H0"] if "H0" in scores else _full_setting(scores, "fixed_H0"),
        "common_HGG": scores["HGG"] if "HGG" in scores else _full_setting(scores, "common_HGG"),
        "ordinary_peak_search": scores["peak"] if "peak" in scores else _full_setting(scores, "ordinary_peak_search"),
    }
    rows = []
    for setting, item in settings.items():
        for threshold in THRESHOLDS:
            label = assessment_label(item["S_BB"], item["S_GG"], item["S_GB"], item["S_BG"], threshold, "A")["label"]
            archived = historical.get((setting, str(threshold)))
            rows.append({
                **_meta(spec),
                "availability_mode": "A",
                "score_setting": setting,
                "threshold": threshold,
                "label": label,
                "matches_r4a_label": "" if archived is None else str(archived == label).lower(),
                "r4a_label": archived or "",
            })
    return rows


def _full_setting(scores: dict, setting: str) -> dict:
    return scores[setting]


def _scores_from_full(full: dict) -> dict:
    output = {}
    for item in full["rows"]:
        output[item["score_setting"]] = item
    output["H0"] = output["fixed_H0"]
    output["HGG"] = output["common_HGG"]
    output["HBB"] = output["common_HBB"]
    output["peak"] = output["ordinary_peak_search"]
    return output


def _partial_rows(spec: dict, partial: dict) -> list[dict]:
    rows = []
    for item in partial["rows"]:
        row = {
            **_meta(spec),
            "availability_mode": partial["mode"],
            "kind": partial["kind"],
            "information_source": "input_level_mask",
            "score_setting": item["score_setting"],
            "alternative_name": partial.get("alternative_name", ""),
            "S_GG": item.get("S_GG"),
            "S_alternative": item.get("S_alternative"),
            "delta_observed_minus_alternative": item.get("delta"),
            "defined": item.get("defined"),
            "y": item.get("y"),
            "x": item.get("x"),
            "observable_correlation_change": item.get("observable_correlation_change"),
            "partial_surface_identity_passed": partial.get("partial_surface_identity_passed", ""),
            "partial_surface_identity_max_abs": partial.get("partial_surface_identity_max_abs", ""),
        }
        rows.append(row)
    return rows


def _partial_labels(spec: dict, partial: dict) -> list[dict]:
    rows = []
    for item in labels_for_result(partial):
        rows.append({
            **_meta(spec),
            "availability_mode": partial["mode"],
            "score_setting": item["score_setting"],
            "threshold": item["threshold"],
            "label": item["label"],
            "matches_r4a_label": "",
            "r4a_label": "",
        })
    return rows


def _attribution_rows(spec: dict, partial: dict) -> list[dict]:
    rows = []
    for displacement, item in partial["attribution"].items():
        rows.append({
            **_meta(spec),
            "availability_mode": partial["mode"],
            "kind": "PARTIAL_DECODER_INTERVENTION",
            "displacement": displacement,
            "alternative_name": partial["alternative_name"],
            "defined": item["defined"],
            "delta_S": item["delta_S"],
            "A_peak": item["A_peak"],
            "A_background": item["A_background"],
            "identity_passed": item["identity_passed"],
            "identity_max_abs": item["identity_max_abs"],
        })
    return rows


def _reselection_row(spec: dict, partial: dict) -> dict:
    item = partial["reselection"]
    return {
        **_meta(spec),
        "availability_mode": partial["mode"],
        "kind": "PARTIAL_DECODER_INTERVENTION",
        "alternative_name": partial["alternative_name"],
        "defined": item["defined"],
        "delta_peak_search": item["delta_peak_search"],
        "fixed_observed_location_change": item["fixed_observed_location_change"],
        "alternative_peak_reselection_term": item["alternative_peak_reselection_term"],
        "identity_passed": item["identity_passed"],
        "identity_max_abs": item["identity_max_abs"],
    }


def _audit_rows(spec: dict, mode: str, partial: dict, reference: dict) -> list[dict]:
    alternative_key = "S_BG" if mode == "B" else "S_GB"
    rows = []
    for item in partial["rows"]:
        setting = item["score_setting"]
        full = reference["H0"] if setting == "fixed_H0" else reference["HGG"] if setting == "common_HGG" else reference["peak"]
        for threshold in THRESHOLDS:
            observed = item.get("S_GG")
            alternative = item.get("S_alternative")
            base = full["S_BB"]
            removal = _hit(observed, threshold) and not _hit(alternative, threshold)
            full_removal = _hit(observed, threshold) and not _hit(base, threshold)
            defined = observed is not None and alternative is not None and base is not None
            rows.append({
                **_meta(spec),
                "availability_mode": mode,
                "score_setting": setting,
                "threshold": threshold,
                "private_audit": True,
                "one_sided_removal": removal if defined else None,
                "full_bb_removal": full_removal if defined else None,
                "agreement": (removal == full_removal) if defined else None,
                "full_joint_crossing": _joint(reference, setting, threshold) if defined else None,
            })
    return rows


def _joint(reference: dict, setting: str, threshold: float) -> bool:
    full = reference["H0"] if setting == "fixed_H0" else reference["HGG"] if setting == "common_HGG" else reference["peak"]
    return _hit(full["S_GG"], threshold) and not _hit(full["S_BB"], threshold) and not _hit(full["S_GB"], threshold) and not _hit(full["S_BG"], threshold)


def _stored_match_rows(spec, mode, partial, reference) -> list[dict]:
    if spec["catalog_origin"] != "r4a_original":
        return []
    alternative_key = "S_BG" if mode == "B" else "S_GB"
    rows = []
    for item in partial["rows"]:
        if item["score_setting"] != "fixed_H0":
            continue
        full = reference["H0"]
        for name, candidate, archived in (
            ("S_GG", item.get("S_GG"), full["S_GG"]),
            (alternative_key, item.get("S_alternative"), full[alternative_key]),
        ):
            if candidate is None or archived is None:
                passed = False
                error = None
            else:
                error = abs(candidate - archived)
                passed = error <= ATOL + RTOL * abs(archived)
            rows.append({"comparison_id": spec["comparison_id"], "mode": mode, "name": name, "passed": passed, "abs_error": error})
    return rows


def _record_added(spec, full, component_rows, pce_rows, reselection_rows, identity_rows, r2a_history, r2b_history) -> None:
    for displacement, values in full["components"].items():
        component_rows.append({
            **_meta(spec),
            "displacement": displacement,
            "b": values["b"],
            "r": values["r"],
            "p_component": values["p_component"],
            "j": values["j"],
            "g": values["g"],
            "component_identity_passed": values["identity"]["passed"],
            "component_identity_max_abs": values["identity"]["max_abs"],
        })
    for item in full["rows"]:
        if item["score_setting"] not in ("fixed_H0", "common_HGG", "common_HBB"):
            continue
        attributed = None
        if item["score_setting"] == "fixed_H0":
            attributed = full["attribution"]["fixed_H0"]
        elif item["score_setting"] == "common_HGG":
            attributed = full["attribution"]["common_HGG"]
        else:
            from r4a.metrics import attribute_pce

            attributed = attribute_pce(item["p_BB"], item["Q_BB"], item["p_GG"], item["Q_GG"])
        pce_rows.append({
            **_meta(spec),
            "displacement": item["score_setting"],
            "S_BB": item["S_BB"],
            "S_GG": item["S_GG"],
            "S_GB": item["S_GB"],
            "S_BG": item["S_BG"],
            "delta_S": None if attributed["delta_S"] is None else attributed["delta_S"],
            "A_peak": attributed["A_peak"],
            "A_background": attributed["A_background"],
            "defined": attributed["defined"],
            "identity_passed": None if attributed["identity"] is None else attributed["identity"]["passed"],
            "identity_max_abs": None if attributed["identity"] is None else attributed["identity"]["max_abs"],
        })
    reselection_rows.append({
        **_meta(spec),
        "delta_peak_search": full["reselection"]["delta_peak_search"],
        "fixed_observed_location_change": full["reselection"]["fixed_observed_location_change"],
        "base_peak_reselection_term": full["reselection"]["base_peak_reselection_term"],
        "defined": full["reselection"]["defined"],
        "identity_passed": None if full["reselection"]["identity"] is None else full["reselection"]["identity"]["passed"],
        "identity_max_abs": None if full["reselection"]["identity"] is None else full["reselection"]["identity"]["max_abs"],
    })
    history = _history_check(spec, full, r2a_history, r2b_history)
    identity_rows.append({
        **_meta(spec),
        "surface_passed": all(full["surface_identities"].values()),
        "gg_identity_max_abs": full["surface_identity_detail"]["gg_pred_vs_direct"]["max_abs"],
        "history_compared": history["compared"],
        "history_failed": history["failed"],
        "history_max_abs": history["max_abs"],
        "history_shift_mismatches": history["shifts"],
        "history_passed": history["compared"] > 0 and history["failed"] == 0 and history["shifts"] == 0,
    })


def _history_check(spec, full, r2a_history, r2b_history) -> dict:
    peak = next(item for item in full["rows"] if item["score_setting"] == "ordinary_peak_search")
    fixed = next(item for item in full["rows"] if item["score_setting"] == "fixed_H0")
    compared = failed = shifts = 0
    errors = []
    pairs = {
        "GG": ("on", "on", fixed["S_GG"], peak["S_GG"], peak["shift_y"], peak["shift_x"]),
        "BB": ("off", "off", fixed["S_BB"], peak["S_BB"], peak["shift_y_BB"], peak["shift_x_BB"]),
        "GB": ("on", "off", fixed["S_GB"], peak["S_GB"], peak["shift_y_GB"], peak["shift_x_GB"]),
        "BG": ("off", "on", fixed["S_BG"], peak["S_BG"], peak["shift_y_BG"], peak["shift_x_BG"]),
    }
    for _name, (reference_mode, probe_mode, fixed_score, peak_score, shift_y, shift_x) in pairs.items():
        archived = _archived_row(spec, reference_mode, probe_mode, r2a_history, r2b_history)
        if archived is None:
            continue
        for kind, current in (("pce_fixed", fixed_score), ("pce_peak", peak_score)):
            reference = parse_float(archived.get(kind))
            if reference is None or current is None:
                continue
            compared += 1
            error = abs(current - reference)
            errors.append(error)
            if error > ATOL + RTOL * abs(reference):
                failed += 1
        if int(shift_y) != int(float(archived["shift_y"])):
            shifts += 1
        if int(shift_x) != int(float(archived["shift_x"])):
            shifts += 1
    return {"compared": compared, "failed": failed, "shifts": shifts, "max_abs": max(errors) if errors else None}


def _archived_row(spec, reference_mode, probe_mode, r2a_history, r2b_history):
    if spec["study"] == "R2A":
        device_a = spec["reference_id"][: -(len(spec["condition_a"]) + 1)]
        device_b = spec["probe_id"][: -(len(spec["condition_b"]) + 1)]
        return r2a_history.get((
            device_a,
            device_b,
            spec["encoder"],
            spec["condition_a"],
            spec["condition_b"],
            str(spec["frames_reference"]),
            reference_mode,
            probe_mode,
        ))
    if spec["study"] == "R2B" and spec["profile"] == "E1-Q28-D1":
        return r2b_history.get((
            "E1-Q28-D1",
            str(spec["frames_reference"]),
            spec["reference_id"],
            spec["probe_id"],
            reference_mode,
            probe_mode,
            "same",
        ))
    return None


def _history_index(path, key_fields, require=None) -> dict:
    index = {}
    for row in read_csv(path):
        if require and any(row.get(name) != value for name, value in require.items()):
            continue
        index[tuple(row[name] for name in key_fields)] = row
    return index


def _crossing_summary(label_rows, audit_rows) -> list[dict]:
    grouped = {}
    for row in label_rows:
        if row["family"] != "factorial":
            continue
        key = (
            row["study"],
            row["aggregation"],
            row["profile"],
            row["matrix_scope"],
            row["relation"],
            row["availability_mode"],
            row["score_setting"],
            str(row["threshold"]),
        )
        bucket = grouped.setdefault(key, {"n": 0, "gg_observed_crossings": 0, "removals": 0, "persistences": 0, "suppressions": 0, "no_crossing": 0, "undefined": 0, "insufficient": 0})
        bucket["n"] += 1
        label = row["label"]
        if label == "PARTIAL_DECODER_DEPENDENT_CROSSING":
            bucket["gg_observed_crossings"] += 1
            bucket["removals"] += 1
        elif label == "PARTIAL_CROSSING_PERSISTS":
            bucket["gg_observed_crossings"] += 1
            bucket["persistences"] += 1
        elif label == "PARTIAL_DECODER_ASSOCIATED_SUPPRESSION":
            bucket["suppressions"] += 1
        elif label == "PARTIAL_NO_REGISTERED_CROSSING":
            bucket["no_crossing"] += 1
        elif label == "UNDEFINED_PARTIAL_SCORE":
            bucket["undefined"] += 1
        elif label == "INSUFFICIENT_COUNTERFACTUAL_EVIDENCE":
            bucket["insufficient"] += 1
        elif label in ("DECODER_DEPENDENT_CROSSING", "JOINT_DECODER_DEPENDENT_CROSSING", "BASE_PERSISTENT_CROSSING"):
            bucket["gg_observed_crossings"] += 1
    joint = {}
    for row in audit_rows:
        if row["family"] != "factorial" or row["score_setting"] != "fixed_H0":
            continue
        key = (row["study"], row["aggregation"], row["profile"], row["matrix_scope"], row["relation"], row["availability_mode"], "fixed_H0", str(row["threshold"]))
        bucket = joint.setdefault(key, {"joint": 0, "agreements": 0, "defined": 0})
        if row["agreement"] is True:
            bucket["agreements"] += 1
            bucket["defined"] += 1
        elif row["agreement"] is False:
            bucket["defined"] += 1
        if row["full_joint_crossing"] is True:
            bucket["joint"] += 1
    rows = []
    for key, bucket in sorted(grouped.items()):
        extra = joint.get(key, {"joint": "", "agreements": "", "defined": ""})
        rows.append({
            "study": key[0],
            "aggregation": key[1],
            "profile": key[2],
            "matrix_scope": key[3],
            "relation": key[4],
            "availability_mode": key[5],
            "score_setting": key[6],
            "threshold": key[7],
            **bucket,
            "full_joint_crossings": extra["joint"],
            "private_agreements_with_bb_removal": extra["agreements"],
            "private_agreement_defined": extra["defined"],
        })
    return rows


def _anchors(specs, availability_rows, stored_scores) -> dict:
    evaluation = {
        spec["comparison_id"]
        for spec in specs
        if spec["comparison_id"].startswith("R3A__primary__E1-Q18-D0__factorial__")
        and spec["matrix_scope"] == "evaluation_only"
        and spec["genuine"] in (False, "false")
        and spec["family"] == "factorial"
    }
    def median(mode, field):
        values = [
            row[field]
            for row in availability_rows
            if row["comparison_id"] in evaluation
            and row["availability_mode"] == mode
            and row["score_setting"] == "fixed_H0"
            and row.get(field) is not None
        ]
        return None if not values else float(np.median(np.asarray(values, dtype=np.float64)))

    stored_bg = []
    stored_gb = []
    stored_bb = []
    masking_gb = []
    masking_bg = []
    anchor = stored_scores[ANCHOR_COMPARISON]["H0"]
    for comparison_id in evaluation:
        item = stored_scores[comparison_id]["H0"]
        stored_bg.append(item["S_GG"] - item["S_BG"])
        stored_gb.append(item["S_GG"] - item["S_GB"])
        stored_bb.append(item["S_GG"] - item["S_BB"])
        masking_gb.append(item["S_GB"] - item["S_BB"])
        masking_bg.append(item["S_BG"] - item["S_BB"])
    return {
        "evaluation_cells": len(evaluation),
        "recomputed_median_GG_minus_BG": median("B", "delta_observed_minus_alternative"),
        "recomputed_median_GG_minus_GB": median("C", "delta_observed_minus_alternative"),
        "stored_median_GG_minus_BG": float(np.median(stored_bg)),
        "stored_median_GG_minus_GB": float(np.median(stored_gb)),
        "stored_median_GG_minus_BB": float(np.median(stored_bb)),
        "stored_previous_mask_GB_minus_BB": float(np.median(masking_gb)),
        "stored_previous_mask_BG_minus_BB": float(np.median(masking_bg)),
        "pi_medians": PI_MEDIANS,
        "anchor_stored": anchor,
        "anchor_GG_minus_BG": anchor["S_GG"] - anchor["S_BG"],
        "anchor_GG_minus_GB": anchor["S_GG"] - anchor["S_GB"],
    }


def _emit(path, rows: list[dict]) -> None:
    names = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                names.append(key)
    if not names:
        names = ["comparison_id"]
    write_csv(path, [{name: row.get(name) for name in names} for row in rows], names)


def _meta(spec: dict) -> dict:
    return {name: spec.get(name, "") for name in META}


def _subtract(left, right):
    if left is None or right is None:
        return None
    return float(left - right)


def _hit(score, threshold) -> bool:
    return score is not None and score >= threshold
