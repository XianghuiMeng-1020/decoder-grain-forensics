"""Execute the frozen CFEA decomposition on registered fingerprint comparisons."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from r4a.common import RESULTS, ROOT, WITNESSES, log, parse_float, read_csv, sha256_array, write_csv, write_json
from r4a.metrics import (
    argmax_signed,
    assessment_label,
    attribute_pce,
    cancellation,
    decompose_arrays,
    joint_magnitude_ratio,
    joint_ratio,
    pce_parts,
    peak_reselection,
    scalar_discrepancy,
)
from r4a.protocol import ATOL, RTOL, THRESHOLDS

META_KEYS = (
    "comparison_id", "study", "aggregation", "profile", "encoder", "family",
    "frames_reference", "frames_probe", "reference_id", "probe_id",
    "reference_model", "probe_model", "reference_cohort", "probe_cohort",
    "matrix_scope", "genuine", "same_model", "different_model", "same_model_impostor",
    "relation", "model_contrast_available", "reference_role", "probe_role",
    "e1_reference_bitstream_sha256", "e1_probe_bitstream_sha256", "e0_probe_bitstream_sha256",
    "e0_basis", "witness_ids",
)

SCORE_SETTINGS = ("fixed_H0", "common_HGG", "common_HBB", "ordinary_peak_search")


def analyze(specs: list[dict], budget_seconds: float = 90 * 60) -> dict:
    historical = _historical_indexes()
    groups = _groups(specs)
    started = time.monotonic()
    state = {
        "identity": [],
        "components": [],
        "pce": [],
        "reselection": [],
        "availability": [],
        "labels": [],
        "negative": [],
        "undefined": [],
        "mutation_failures": [],
        "shape_failures": [],
        "elapsed_by_group": {},
        "skipped_groups": [],
        "witnesses": [],
    }
    for name, group in groups:
        elapsed = time.monotonic() - started
        if elapsed > budget_seconds:
            state["skipped_groups"].append({"group": name, "count": len(group), "elapsed": elapsed})
            log(f"budget reached before {name}")
            continue
        log(f"analyze {name} n={len(group)}")
        group_started = time.monotonic()
        _run_group(group, historical, state)
        state["elapsed_by_group"][name] = time.monotonic() - group_started
        _write_outputs(state)
        log(f"checkpoint {name} seconds={state['elapsed_by_group'][name]:.1f}")
    state["elapsed_seconds"] = time.monotonic() - started
    write_json(RESULTS / "analysis_checkpoint.json", {
        "elapsed_seconds": state["elapsed_seconds"],
        "elapsed_by_group": state["elapsed_by_group"],
        "skipped_groups": state["skipped_groups"],
        "mutation_failures": state["mutation_failures"],
        "shape_failures": state["shape_failures"],
        "witness_count": len(state["witnesses"]),
    })
    return state


def _groups(specs: list[dict]) -> list[tuple[str, list[dict]]]:
    order = []
    for study, family in (
        ("R3A", "factorial"),
        ("R3A", "e0_control"),
        ("R2B", "factorial"),
        ("R2B", "e0_control"),
        ("R2A", "factorial"),
    ):
        aggregations = []
        for spec in specs:
            if spec["study"] == study and spec["family"] == family and spec["aggregation"] not in aggregations:
                aggregations.append(spec["aggregation"])
        for aggregation in aggregations:
            name = f"{study}_{aggregation}_{family}"
            group = [spec for spec in specs if spec["study"] == study and spec["family"] == family and spec["aggregation"] == aggregation]
            order.append((name, group))
    return order


def _run_group(group: list[dict], historical: dict, state: dict) -> None:
    cache = {}
    tokens = {}
    for spec in group:
        paths = [Path(spec[key]) for key in ("ref_b", "ref_g", "probe_b", "probe_g")]
        arrays = [_cached(path, cache, tokens) for path in paths]
        shapes = [array.shape for array in arrays]
        if any(shape != shapes[0] or array.ndim != 2 for array, shape in zip(arrays, shapes)):
            state["shape_failures"].append({"comparison_id": spec["comparison_id"], "shapes": [list(shape) for shape in shapes]})
            state["undefined"].append({**_meta(spec), "reason": "incompatible_shape", "displacement": "", "availability_code": "D"})
            continue
        decomposed = decompose_arrays(*arrays)
        record = _extract(spec, decomposed, historical)
        _store(spec, record, state)
        if _keep_surface(spec, record):
            _save_surface(spec, record, decomposed)
            state["witnesses"].append(record["witness_label"])
        del decomposed
    for path_text, digest in tokens.items():
        again = sha256_array(cache[path_text])
        if again != digest:
            state["mutation_failures"].append(path_text)


def _cached(path: Path, cache: dict, tokens: dict) -> np.ndarray:
    key = str(path)
    if key not in cache:
        cache[key] = np.load(path)
        tokens[key] = sha256_array(cache[key])
    return cache[key]


def _extract(spec: dict, decomposed: dict, historical: dict) -> dict:
    surfaces = decomposed["surfaces"]
    identities = decomposed["identities"]
    passed = all(item["passed"] for item in identities.values())
    peaks = {
        "H0": (0, 0),
        "HGG": argmax_signed(surfaces["C_GG"]),
        "HBB": argmax_signed(surfaces["C_BB"]),
        "HGB": argmax_signed(surfaces["C_GB"]),
        "HBG": argmax_signed(surfaces["C_BG"]),
    }
    displacements = {}
    for name in ("H0", "HGG", "HBB"):
        displacements[name] = _at_displacement(surfaces, peaks[name])
    ordinary = {
        "GG": _mode_pce(surfaces["C_GG"], peaks["HGG"]),
        "BB": _mode_pce(surfaces["C_BB"], peaks["HBB"]),
        "GB": _mode_pce(surfaces["C_GB"], peaks["HGB"]),
        "BG": _mode_pce(surfaces["C_BG"], peaks["HBG"]),
        "BB_at_HGG": _mode_pce(surfaces["C_BB"], peaks["HGG"]),
    }
    reselection = peak_reselection(ordinary["GG"]["S"], ordinary["BB_at_HGG"]["S"], ordinary["BB"]["S"])
    history = _history_errors(spec, historical, displacements, ordinary, peaks)
    return {
        "identities": identities,
        "passed": passed,
        "peaks": peaks,
        "displacements": displacements,
        "ordinary": ordinary,
        "reselection": reselection,
        "history": history,
        "max_abs_Dr": float(np.max(np.abs(decomposed["D_r"]))),
        "max_abs_Dp": float(np.max(np.abs(decomposed["D_p"]))),
        "witness_label": "",
    }


def _at_displacement(surfaces: dict, point: tuple[int, int]) -> dict:
    y, x = point
    b = float(surfaces["C_BB"][y, x])
    r = float(surfaces["C_DB"][y, x])
    p = float(surfaces["C_BD"][y, x])
    j = float(surfaces["C_DD"][y, x])
    g = float(surfaces["C_GG"][y, x])
    identity = scalar_discrepancy(b + r + p + j, g)
    modes = {
        "BB": pce_parts(surfaces["C_BB"], y, x),
        "GG": pce_parts(surfaces["C_GG"], y, x),
        "GB": pce_parts(surfaces["C_GB"], y, x),
        "BG": pce_parts(surfaces["C_BG"], y, x),
    }
    attribution = attribute_pce(modes["BB"]["p"], modes["BB"]["Q"], modes["GG"]["p"], modes["GG"]["Q"])
    return {
        "y": y,
        "x": x,
        "shift_y": modes["GG"]["shift_y"],
        "shift_x": modes["GG"]["shift_x"],
        "b": b,
        "r": r,
        "p": p,
        "j": j,
        "g": g,
        "identity": identity,
        "modes": modes,
        "attribution": attribution,
        "joint_ratio": joint_ratio(j, g),
        "joint_magnitude_ratio": joint_magnitude_ratio(b, r, p, j),
        "cancellation": cancellation(r, p, j),
        "decoder_associated_change": r + p + j,
        "excluded": modes["GG"]["excluded"],
    }


def _mode_pce(surface: np.ndarray, point: tuple[int, int]) -> dict:
    return pce_parts(surface, point[0], point[1])


def _history_errors(spec, historical, displacements, ordinary, peaks) -> dict:
    errors = []
    failed = 0
    shift_mismatches = 0
    compared = 0
    for condition, our_fixed, our_peak, point in (
        ("GG", displacements["H0"]["modes"]["GG"], ordinary["GG"], peaks["HGG"]),
        ("BB", displacements["H0"]["modes"]["BB"], ordinary["BB"], peaks["HBB"]),
        ("GB", displacements["H0"]["modes"]["GB"], ordinary["GB"], peaks["HGB"]),
        ("BG", displacements["H0"]["modes"]["BG"], ordinary["BG"], peaks["HBG"]),
    ):
        row = _historical_row(historical, spec, condition)
        if row is None:
            continue
        for kind, ours in (("pce_fixed", our_fixed), ("pce_peak", our_peak)):
            archived = parse_float(row.get(kind))
            if archived is None or ours["S"] is None:
                continue
            compared += 1
            error = abs(ours["S"] - archived)
            errors.append(error)
            if error > ATOL + RTOL * abs(archived):
                failed += 1
        if condition in ("GG", "BB"):
            archived_y = parse_float(row.get("shift_y"))
            archived_x = parse_float(row.get("shift_x"))
            if archived_y is not None and int(archived_y) != our_peak["shift_y"]:
                shift_mismatches += 1
            if archived_x is not None and int(archived_x) != our_peak["shift_x"]:
                shift_mismatches += 1
    return {
        "compared": compared,
        "max_abs": max(errors) if errors else None,
        "failed": failed,
        "passed": compared > 0 and failed == 0 and shift_mismatches == 0,
        "shift_mismatches": shift_mismatches,
    }


def _historical_row(historical: dict, spec: dict, condition: str):
    if spec["family"] == "e0_control" and spec["study"] == "R3A":
        condition = "E0E0"
    if spec["study"] == "R3A":
        return historical["R3A"].get((spec["aggregation"], condition, spec["reference_id"], spec["probe_id"]))
    if spec["study"] == "R2B":
        modes = {"BB": ("off", "off"), "GG": ("on", "on"), "GB": ("on", "off"), "BG": ("off", "on"), "E0E0": ("off", "off")}
        if condition == "E0E0":
            return None
        return historical["R2B"].get((spec["profile"], str(spec["frames_reference"]), spec["reference_id"], spec["probe_id"], *modes[condition]))
    if spec["study"] == "R2A":
        kinds = {"BB": ("B", "B"), "GG": ("G", "G"), "GB": ("G", "B"), "BG": ("B", "G")}
        return historical["R2A"].get((spec["encoder"], str(spec["frames_reference"]), spec["reference_id"], spec["probe_id"], *kinds[condition]))
    return None


def _historical_indexes() -> dict:
    r3a = {}
    for name in ("primary_fingerprint_scores.csv", "secondary_aggregation_scores.csv"):
        for row in read_csv(ROOT / "research" / "R3A" / "results" / name):
            r3a[(row["aggregation"], row["condition"], row["reference_device"], row["probe_recording"])] = row
    r2b = {}
    for row in read_csv(ROOT / "research" / "R2B" / "results" / "encoded_fingerprint_scores.csv"):
        if row.get("matrix_kind") != "same":
            continue
        r2b[(row["profile"], row["prefix"], row["ref_device"], row["probe_device"], row["ref_mode"], row["probe_mode"])] = row
    r2a = {}
    for row in read_csv(ROOT / "research" / "R2A" / "results" / "independent_capture_fingerprint_scores.csv"):
        if row["workflow"] != "F2":
            continue
        r2a[(row["encoder"], row["frames"], row["reference_device"], row["probe_device"], row["reference_kind"], row["probe_kind"])] = row
    return {"R3A": r3a, "R2B": r2b, "R2A": r2a}


def _store(spec: dict, record: dict, state: dict) -> None:
    meta = _meta(spec)
    identity_row = {
        **meta,
        "shape_h": "",
        "passed_all": record["passed"],
        "history_compared": record["history"]["compared"],
        "history_max_abs": record["history"]["max_abs"],
        "history_failed": record["history"]["failed"],
        "history_passed": record["history"]["passed"],
        "history_shift_mismatches": record["history"]["shift_mismatches"],
        "max_abs_Dr": record["max_abs_Dr"],
        "max_abs_Dp": record["max_abs_Dp"],
    }
    for name, item in record["identities"].items():
        identity_row[f"{name}_max_abs"] = item["max_abs"]
        identity_row[f"{name}_scale"] = item["scale"]
        identity_row[f"{name}_max_rel"] = item["max_rel_to_scale"]
        identity_row[f"{name}_failing_cells"] = item["failing_cells"]
        identity_row[f"{name}_passed"] = item["passed"]
    state["identity"].append(identity_row)
    for name, point in record["displacements"].items():
        state["components"].append(_component_row(meta, name, point))
        state["pce"].append(_pce_row(meta, name, point))
        if not point["modes"]["BB"]["defined"] or not point["modes"]["GG"]["defined"]:
            state["undefined"].append({**meta, "reason": "zero_or_nonfinite_background_energy", "displacement": name, "availability_code": "A"})
    state["reselection"].append(_reselection_row(meta, record))
    if not record["reselection"]["defined"]:
        state["undefined"].append({**meta, "reason": "undefined_peak_reselection", "displacement": "ordinary_peak_search", "availability_code": "A"})
    _labels_for(meta, record, state)
    _availability_for(meta, record, state)
    if spec["family"] == "e0_control":
        point = record["displacements"]["H0"]
        state["negative"].append({
            **meta,
            "max_abs_Dr": record["max_abs_Dr"],
            "max_abs_Dp": record["max_abs_Dp"],
            "b": point["b"],
            "r": point["r"],
            "p": point["p"],
            "j": point["j"],
            "g": point["g"],
            "S_BB": point["modes"]["BB"]["S"],
            "S_GG": point["modes"]["GG"]["S"],
            "delta_S": point["attribution"]["delta_S"],
            "identity_passed": record["passed"] and point["identity"]["passed"],
        })


def _labels_for(meta: dict, record: dict, state: dict) -> None:
    settings = {
        "fixed_H0": record["displacements"]["H0"]["modes"],
        "common_HGG": record["displacements"]["HGG"]["modes"],
        "common_HBB": record["displacements"]["HBB"]["modes"],
        "ordinary_peak_search": {
            "BB": record["ordinary"]["BB"],
            "GG": record["ordinary"]["GG"],
            "GB": record["ordinary"]["GB"],
            "BG": record["ordinary"]["BG"],
        },
    }
    for setting, modes in settings.items():
        for threshold in THRESHOLDS:
            label = assessment_label(modes["BB"]["S"], modes["GG"]["S"], modes["GB"]["S"], modes["BG"]["S"], threshold, "A")
            state["labels"].append({
                **meta,
                "threshold": threshold,
                "score_setting": setting,
                "availability_mode": "historical",
                "availability_code": "A",
                "bb": modes["BB"]["S"],
                "gg": modes["GG"]["S"],
                "gb": modes["GB"]["S"],
                "bg": modes["BG"]["S"],
                "observable_change": None if modes["GG"]["S"] is None or modes["BB"]["S"] is None else modes["GG"]["S"] - modes["BB"]["S"],
                **label,
            })


def _availability_for(meta: dict, record: dict, state: dict) -> None:
    if meta["family"] != "factorial":
        return
    h0 = record["displacements"]["H0"]["modes"]
    views = {
        "A": {"bb": h0["BB"]["S"], "gg": h0["GG"]["S"], "gb": h0["GB"]["S"], "bg": h0["BG"]["S"], "observable_change": _minus(h0["GG"]["S"], h0["BB"]["S"]), "reports_joint_component": True},
        "B": {"bb": h0["BB"]["S"], "gg": None, "gb": h0["GB"]["S"], "bg": None, "observable_change": _minus(h0["GB"]["S"], h0["BB"]["S"]), "reports_joint_component": False},
        "C": {"bb": h0["BB"]["S"], "gg": None, "gb": None, "bg": h0["BG"]["S"], "observable_change": _minus(h0["BG"]["S"], h0["BB"]["S"]), "reports_joint_component": False},
        "D": {"bb": h0["BB"]["S"], "gg": None, "gb": None, "bg": None, "observable_change": None, "reports_joint_component": False},
    }
    for code, view in views.items():
        mode = "historical" if code == "A" else "controlled_mask"
        state["availability"].append({
            **meta,
            "availability_mode": mode,
            "availability_code": code,
            "displacement": "H0",
            **view,
            "hidden_note": {
                "A": "full dual-sided factorial",
                "B": "probe grain counterpart masked; probe-side and joint components are not identified",
                "C": "reference grain counterpart masked; reference-side and joint components are not identified",
                "D": "both grain counterparts masked; decoder-induced contribution is not identified",
            }[code],
        })
        if code == "A":
            continue
        for threshold in THRESHOLDS:
            label = assessment_label(view["bb"], view["gg"], view["gb"], view["bg"], threshold, code)
            state["labels"].append({
                **meta,
                "threshold": threshold,
                "score_setting": "fixed_H0",
                "availability_mode": mode,
                "availability_code": code,
                "bb": view["bb"],
                "gg": view["gg"],
                "gb": view["gb"],
                "bg": view["bg"],
                "observable_change": view["observable_change"],
                **label,
            })
    if "genuine" in meta["witness_ids"].split("|"):
        masked = views["B"]
        write_json(WITNESSES / "availability_mask_probe_grain.json", {
            "witness_id": "availability_mask_probe_grain",
            "comparison_id": meta["comparison_id"],
            "availability_code": "B",
            "availability_mode": "controlled_mask",
            "scores": masked,
            "joint_component": None,
            "probe_side_component": None,
            "label": "PARTIAL_COUNTERFACTUAL_EVIDENCE",
            "reproduction": "Mask K_pG on the registered genuine pair. Report S(K_rG, K_pB) - S(K_rB, K_pB) at (0,0). Do not infer j or the probe-side component.",
        })


def _keep_surface(spec: dict, record: dict) -> bool:
    if spec["witness_ids"]:
        record["witness_label"] = spec["witness_ids"]
        return True
    score = record["displacements"]["H0"]["modes"]["GG"]["S"]
    crossing = (
        spec["study"] == "R3A"
        and spec["aggregation"] == "primary"
        and spec["family"] == "factorial"
        and spec["matrix_scope"] == "evaluation_only"
        and not spec["genuine"]
        and score is not None
        and score >= 100
    )
    if crossing:
        record["witness_label"] = "eval_different_device_gg100"
        return True
    return False


def _save_surface(spec: dict, record: dict, decomposed: dict) -> None:
    label = record["witness_label"].split("|")[0]
    folder = WITNESSES / "surfaces" / ("registered" if spec["witness_ids"] else "eval_gg100")
    folder.mkdir(parents=True, exist_ok=True)
    stem = spec["comparison_id"] + ("" if spec["witness_ids"] else "__eval_gg100")
    path = folder / f"{stem}.npz"
    surfaces = decomposed["surfaces"]
    np.savez_compressed(
        path,
        C_BB=surfaces["C_BB"],
        C_DB=surfaces["C_DB"],
        C_BD=surfaces["C_BD"],
        C_DD=surfaces["C_DD"],
        C_GG=surfaces["C_GG"],
        D_r=decomposed["D_r"],
        D_p=decomposed["D_p"],
    )
    h0 = record["displacements"]["H0"]
    write_json(folder / f"{stem}.json", {
        "witness_label": record["witness_label"],
        "comparison_id": spec["comparison_id"],
        "surface_file": str(path.relative_to(WITNESSES)),
        "fixed_displacement": [0, 0],
        "hgg": list(record["peaks"]["HGG"]),
        "hbb": list(record["peaks"]["HBB"]),
        "H0_components": {key: h0[key] for key in ("b", "r", "p", "j", "g", "joint_ratio", "joint_magnitude_ratio")},
        "H0_pce": {mode: h0["modes"][mode]["S"] for mode in ("BB", "GB", "BG", "GG")},
        "H0_numerator_background": {
            "p0": h0["modes"]["BB"]["p"],
            "p1": h0["modes"]["GG"]["p"],
            "Q0": h0["modes"]["BB"]["Q"],
            "Q1": h0["modes"]["GG"]["Q"],
        },
        "labels_fixed_100": assessment_label(h0["modes"]["BB"]["S"], h0["modes"]["GG"]["S"], h0["modes"]["GB"]["S"], h0["modes"]["BG"]["S"], 100, "A"),
        "reproduction": (
            "Use the archived fingerprint paths in registered_comparison_manifest.csv. "
            "D = float64(K_G) - float64(K_B). "
            "Correlation is r4a.metrics.correlation_from_arrays, identical to the historical mean-centered FFT correlation. "
            "Do not re-extract PRNU and do not replace these arrays with regenerated fingerprints."
        ),
    })


def _component_row(meta, name, point) -> dict:
    return {
        **meta,
        "displacement": name,
        "y": point["y"],
        "x": point["x"],
        "shift_y": point["shift_y"],
        "shift_x": point["shift_x"],
        "b": point["b"],
        "r": point["r"],
        "p_component": point["p"],
        "j": point["j"],
        "g": point["g"],
        "sum_components": point["b"] + point["r"] + point["p"] + point["j"],
        "component_max_abs": point["identity"]["max_abs"],
        "component_passed": point["identity"]["passed"],
        "abs_b": abs(point["b"]),
        "abs_r": abs(point["r"]),
        "abs_p": abs(point["p"]),
        "abs_j": abs(point["j"]),
        "decoder_associated_change": point["decoder_associated_change"],
        "joint_ratio": point["joint_ratio"],
        "joint_magnitude_ratio": point["joint_magnitude_ratio"],
        "cancellation": point["cancellation"],
    }


def _pce_row(meta, name, point) -> dict:
    attr = point["attribution"]
    identity = attr["identity"] or {}
    return {
        **meta,
        "displacement": name,
        "y": point["y"],
        "x": point["x"],
        "p0": point["modes"]["BB"]["p"],
        "p1": point["modes"]["GG"]["p"],
        "Q0": point["modes"]["BB"]["Q"],
        "Q1": point["modes"]["GG"]["Q"],
        "S0": attr["S0"],
        "S1": attr["S1"],
        "S_BB": point["modes"]["BB"]["S"],
        "S_GG": point["modes"]["GG"]["S"],
        "S_GB": point["modes"]["GB"]["S"],
        "S_BG": point["modes"]["BG"]["S"],
        "delta_S": attr["delta_S"],
        "A_peak": attr["A_peak"],
        "A_background": attr["A_background"],
        "attribution_defined": attr["defined"],
        "attribution_max_abs": identity.get("max_abs"),
        "attribution_passed": identity.get("passed"),
        "excluded": point["excluded"],
    }


def _reselection_row(meta, record) -> dict:
    item = record["reselection"]
    identity = item["identity"] or {}
    peaks = record["peaks"]
    ordinary = record["ordinary"]
    return {
        **meta,
        "hgg_y": peaks["HGG"][0],
        "hgg_x": peaks["HGG"][1],
        "hbb_y": peaks["HBB"][0],
        "hbb_x": peaks["HBB"][1],
        "hgb_y": peaks["HGB"][0],
        "hgb_x": peaks["HGB"][1],
        "hbg_y": peaks["HBG"][0],
        "hbg_x": peaks["HBG"][1],
        "shift_gg_y": ordinary["GG"]["shift_y"],
        "shift_gg_x": ordinary["GG"]["shift_x"],
        "shift_bb_y": ordinary["BB"]["shift_y"],
        "shift_bb_x": ordinary["BB"]["shift_x"],
        "displacement_changed": peaks["HGG"] != peaks["HBB"],
        "S_GG_hGG": ordinary["GG"]["S"],
        "S_BB_hBB": ordinary["BB"]["S"],
        "S_BB_hGG": ordinary["BB_at_HGG"]["S"],
        "S_GB_own_peak": ordinary["GB"]["S"],
        "S_BG_own_peak": ordinary["BG"]["S"],
        "delta_peak_search": item["delta_peak_search"],
        "fixed_observed_location_change": item["fixed_observed_location_change"],
        "base_peak_reselection_term": item["base_peak_reselection_term"],
        "reselection_defined": item["defined"],
        "reselection_max_abs": identity.get("max_abs"),
        "reselection_passed": identity.get("passed"),
    }


def _meta(spec: dict) -> dict:
    return {key: spec[key] for key in META_KEYS}


def _minus(left, right):
    if left is None or right is None:
        return None
    return left - right


def _write_outputs(state: dict) -> None:
    write_csv(RESULTS / "correlation_surface_identity_results.csv", state["identity"])
    write_csv(RESULTS / "correlation_component_results.csv", state["components"])
    write_csv(RESULTS / "pce_attribution_results.csv", state["pce"])
    write_csv(RESULTS / "peak_reselection_results.csv", state["reselection"])
    write_csv(RESULTS / "evidence_availability_results.csv", state["availability"])
    write_csv(RESULTS / "evidence_assessment_labels.csv", state["labels"])
    write_csv(RESULTS / "negative_control_results.csv", state["negative"])
    write_csv(RESULTS / "undefined_evidence_results.csv", state["undefined"], [
        *META_KEYS, "reason", "displacement", "availability_code",
    ])


def loader_checksum(specs: list[dict]) -> dict:
    """Compare direct historical PCE, not CFEA components, for one cell of each study."""
    from pce_scores import fixed_coordinate_pce, peak_search_pce

    historical = _historical_indexes()
    checks = []
    selected = [
        next((item for item in specs if item["study"] == "R3A" and item["aggregation"] == "primary" and item["family"] == "factorial" and item["reference_id"] == "M02_A" and item["probe_id"] == "M02_A_P1"), None),
        next((item for item in specs if item["study"] == "R2B" and item["aggregation"] == "n96" and item["family"] == "factorial" and item["profile"] == "E1-Q18-D0" and item["genuine"]), None),
        next((item for item in specs if item["study"] == "R2A" and item["aggregation"] == "n48" and item["profile"] == "svt" and item["family"] == "factorial" and item["genuine"]), None),
    ]
    for spec in selected:
        study = None if spec is None else spec["study"]
        if spec is None:
            checks.append({"study": study, "passed": False, "detail": "spec missing"})
            continue
        left = np.load(spec["ref_g"])
        right = np.load(spec["probe_g"])
        fixed = fixed_coordinate_pce(left, right)
        peak = peak_search_pce(left, right)
        row = _historical_row(historical, spec, "GG")
        if row is None:
            checks.append({"study": study, "comparison_id": spec["comparison_id"], "passed": False, "detail": "historical row missing"})
            continue
        archived_fixed = parse_float(row["pce_fixed"])
        archived_peak = parse_float(row["pce_peak"])
        fixed_error = abs(fixed["pce"] - archived_fixed)
        peak_error = abs(peak["pce"] - archived_peak)
        shift_ok = int(float(row["shift_y"])) == peak["shift_y"] and int(float(row["shift_x"])) == peak["shift_x"]
        passed = fixed_error <= ATOL + RTOL * abs(archived_fixed) and peak_error <= ATOL + RTOL * abs(archived_peak) and shift_ok
        checks.append({
            "study": study,
            "comparison_id": spec["comparison_id"],
            "fixed_abs_error": fixed_error,
            "peak_abs_error": peak_error,
            "shift_ok": shift_ok,
            "passed": passed,
        })
    return {"passed": all(item["passed"] for item in checks), "checks": checks}
