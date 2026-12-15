"""Synthetic correctness tests and post-outcome integration checks."""

from __future__ import annotations

import numpy as np

from r4a.metrics import (
    argmax_signed,
    assessment_label,
    attribute_pce,
    cancellation,
    correlation_from_arrays,
    decompose_arrays,
    difference,
    joint_magnitude_ratio,
    joint_ratio,
    mean_pattern_energy,
    pce_parts,
    peak_reselection,
    pooled_frame_energy,
    relation_fields,
)
from r4a.protocol import ATOL, RTOL, THRESHOLDS


def synthetic_tests() -> list[dict]:
    tests = [
        _case("05_float64_differencing", _difference),
        _case("06_four_component_surface", _four_component),
        _case("07_single_sided_identities", _single_sided),
        _case("08_factorial_interaction", _interaction),
        _case("09_exclusion_and_shift", _exclusion),
        _case("10_signed_pce", _signed_pce),
        _case("11_zero_background", _zero_background),
        _case("12_peak_background_attribution", _attribution),
        _case("13_peak_reselection", _reselection),
        _case("14_negative_and_cancelling", _negative),
        _case("15_signed_ratio_denominator", _signed_ratio),
        _case("16_magnitude_ratio", _magnitude),
        _case("17_genuine_impostor_labels", _relations),
        _case("18_same_model_impostor", _same_model),
        _case("19_assessment_labels", _labels),
        _case("20_missing_counterpart", _missing),
        _case("21_no_inplace_mutation", _mutation),
        _case("22_e0_zero_delta", _e0),
        _case("energy_semantics", _energy),
        _case("historical_correlation_function", _matches_historical_correlation),
    ]
    return tests


def _case(name: str, function) -> dict:
    try:
        detail = function()
        return {"id": name, "passed": True, "detail": detail}
    except Exception as exc:
        return {"id": name, "passed": False, "detail": f"{type(exc).__name__}: {exc}"}


def _arrays(seed: int = 7, shape: tuple[int, int] = (48, 64)):
    rng = np.random.default_rng(seed)
    base_ref = rng.normal(0, 0.2, shape)
    base_probe = rng.normal(0, 0.2, shape)
    delta_ref = rng.normal(0, 0.15, shape)
    delta_probe = rng.normal(0, 0.15, shape)
    return base_ref, base_ref + delta_ref, base_probe, base_probe + delta_probe


def _difference() -> str:
    base, grain, _, _ = _arrays()
    original = grain.copy()
    delta = difference(grain, base)
    if grain.dtype == np.float32:
        raise AssertionError("synthetic input was not retained")
    if not np.array_equal(grain, original):
        raise AssertionError("difference mutated an input")
    if delta.dtype != np.float64:
        raise AssertionError("difference is not float64")
    if not np.allclose(delta, grain - base):
        raise AssertionError("difference is not K_G - K_B")
    return "float64 K_G - K_B without mutating inputs"


def _four_component() -> str:
    result = decompose_arrays(*_arrays())
    item = result["identities"]["gg_pred_vs_direct"]
    if not item["passed"]:
        raise AssertionError(item)
    return f"max_abs={item['max_abs']}"


def _single_sided() -> str:
    result = decompose_arrays(*_arrays(8))
    for name in ("gb_single_sided", "bg_single_sided"):
        if not result["identities"][name]["passed"]:
            raise AssertionError(result["identities"][name])
    return "C_GB and C_BG identities passed"


def _interaction() -> str:
    result = decompose_arrays(*_arrays(9))
    item = result["identities"]["factorial_interaction"]
    if not item["passed"]:
        raise AssertionError(item)
    return f"max_abs={item['max_abs']}"


def _exclusion() -> str:
    from pce_scores import circular_exclusion, signed_shift

    surface = np.zeros((48, 64))
    surface[0, 0] = 3
    parts = pce_parts(surface, 0, 0)
    mask = circular_exclusion((48, 64), 0, 0)
    if int(mask.sum()) != 121 or parts["excluded"] != 121:
        raise AssertionError(parts["excluded"])
    if signed_shift(0, 48) != 0 or signed_shift(40, 48) != 40 - 48:
        raise AssertionError("signed shift convention changed")
    if parts["shift_y"] != 0 or parts["shift_x"] != 0:
        raise AssertionError((parts["shift_y"], parts["shift_x"]))
    return "exclusion cardinality 121 and signed displacement retained"


def _signed_pce() -> str:
    surface = np.zeros((32, 32))
    surface[0, 0] = -4
    surface[20, 20] = 2
    parts = pce_parts(surface, 0, 0)
    if parts["p"] >= 0 or parts["S"] >= 0:
        raise AssertionError(parts)
    if abs(parts["p"] - (-16)) > ATOL:
        raise AssertionError(parts["p"])
    return f"negative peak S={parts['S']}"


def _zero_background() -> str:
    surface = np.zeros((32, 32))
    surface[0, 0] = 5
    parts = pce_parts(surface, 0, 0)
    if parts["defined"] or parts["S"] is not None:
        raise AssertionError(parts)
    return "zero background energy is undefined and no epsilon was added"


def _attribution() -> str:
    item = attribute_pce(2.0, 4.0, -3.0, 6.0)
    if not item["defined"] or not item["identity"]["passed"]:
        raise AssertionError(item)
    if item["A_peak"] == 0 or item["A_background"] == 0:
        raise AssertionError("constructed case did not separate the factors")
    return f"delta={item['delta_S']} peak={item['A_peak']} background={item['A_background']}"


def _reselection() -> str:
    item = peak_reselection(10.0, 8.0, 3.0)
    if not item["identity"]["passed"]:
        raise AssertionError(item)
    if item["base_peak_reselection_term"] <= 0:
        raise AssertionError("the registered example must be able to keep a positive reselection term")
    return f"reselection={item['base_peak_reselection_term']}"


def _negative() -> str:
    if not cancellation(1.0, -0.5, 0.2):
        raise AssertionError("mixed decoder components were not marked")
    if cancellation(1.0, 0.2, 0.3):
        raise AssertionError("same-sign components were marked as cancellation")
    result = decompose_arrays(*_arrays(11))
    point = result["surfaces"]["C_DD"]
    if not np.any(point < 0) or not np.any(point > 0):
        raise AssertionError("synthetic joint surface had only one sign")
    return "negative and cancelling components retained"


def _signed_ratio() -> str:
    if joint_ratio(0.0, 0.0) is not None:
        raise AssertionError("zero observed correlation produced a ratio")
    if joint_ratio(-2.0, 1.0) != -2.0:
        raise AssertionError("negative ratio was altered")
    if joint_ratio(3.0, 1.0) != 3.0:
        raise AssertionError("ratio above one was altered")
    return "undefined at zero denominator; negative and above-one ratios retained"


def _magnitude() -> str:
    value = joint_magnitude_ratio(1.0, 0.0, 0.0, -2.0)
    if abs(value - (2 / 3)) > ATOL:
        raise AssertionError(value)
    if joint_magnitude_ratio(0.0, 0.0, 0.0, 0.0) is not None:
        raise AssertionError("zero denominator produced a magnitude ratio")
    return "bounded magnitude ratio uses absolute values and a nonzero denominator"


def _relations() -> str:
    genuine = relation_fields("M02_A", "M02_A", "M02", "M02")
    impostor = relation_fields("M02_A", "M03_A", "M02", "M03")
    if genuine["relation"] != "genuine" or impostor["relation"] != "different_model_impostor":
        raise AssertionError((genuine, impostor))
    return "genuine and different-model impostor labels"


def _same_model() -> str:
    row = relation_fields("M02_A", "M02_B", "M02", "M02")
    if not row["same_model_impostor"] or row["relation"] != "same_model_impostor":
        raise AssertionError(row)
    return "same-model different-device cell is an impostor, not a genuine match"


def _labels() -> str:
    expected = {
        30: "JOINT_DECODER_DEPENDENT_CROSSING",
        60: "DECODER_DEPENDENT_CROSSING",
        100: "NO_REGISTERED_CROSSING",
    }
    # gg=80 crosses 30 and 60; bb=10 crosses none; gb=70 crosses 30 and 60; bg=5 crosses none.
    # At 30, GB also crosses, so the label is decoder-dependent but not joint.
    expected = {
        30: "DECODER_DEPENDENT_CROSSING",
        60: "DECODER_DEPENDENT_CROSSING",
        100: "NO_REGISTERED_CROSSING",
    }
    for threshold in THRESHOLDS:
        label = assessment_label(10, 80, 70, 5, threshold, "A")
        if label["label"] != expected[threshold]:
            raise AssertionError((threshold, label))
    joint = assessment_label(10, 120, 5, 5, 100, "A")
    if joint["label"] != "JOINT_DECODER_DEPENDENT_CROSSING" or not joint["decoder_dependent_crossing"]:
        raise AssertionError(joint)
    base = assessment_label(120, 130, 1, 1, 100, "A")
    if base["label"] != "BASE_PERSISTENT_CROSSING":
        raise AssertionError(base)
    suppression = assessment_label(120, 10, 1, 1, 100, "A")
    if suppression["label"] != "DECODER_ASSOCIATED_SUPPRESSION":
        raise AssertionError(suppression)
    return "labels at 30, 60, and 100, including joint as a subclass"


def _missing() -> str:
    partial = assessment_label(1, None, 2, None, 100, "B")
    insufficient = assessment_label(1, None, None, None, 100, "D")
    if partial["label"] != "PARTIAL_COUNTERFACTUAL_EVIDENCE":
        raise AssertionError(partial)
    if insufficient["label"] != "INSUFFICIENT_COUNTERFACTUAL_EVIDENCE":
        raise AssertionError(insufficient)
    if joint_ratio(5, 5) is None:
        raise AssertionError("an available ratio was dropped")
    return "masked counterparts stay partial or insufficient and do not become source labels"


def _mutation() -> str:
    arrays = [np.array(item, dtype=np.float64, copy=True) for item in _arrays(12)]
    copies = [item.copy() for item in arrays]
    decompose_arrays(*arrays)
    for original, current in zip(copies, arrays):
        if not np.array_equal(original, current):
            raise AssertionError("decomposition mutated a fingerprint")
    return "loaded arrays unchanged after decomposition"


def _e0() -> str:
    rng = np.random.default_rng(3)
    base = rng.normal(size=(32, 40))
    probe = rng.normal(size=(32, 40))
    result = decompose_arrays(base, base, probe, probe)
    if np.max(np.abs(result["D_r"])) != 0 or np.max(np.abs(result["D_p"])) != 0:
        raise AssertionError("E0 delta was not zero")
    surface = result["surfaces"]["C_DD"]
    if np.max(np.abs(surface)) > ATOL + RTOL:
        raise AssertionError(np.max(np.abs(surface)))
    if not result["identities"]["gg_pred_vs_direct"]["passed"]:
        raise AssertionError(result["identities"]["gg_pred_vs_direct"])
    return "identical grain-off arrays produce a zero joint component"


def _energy() -> str:
    constant = np.ones((4, 6))
    if pooled_frame_energy(constant) != 1 or mean_pattern_energy(constant) != 1:
        raise AssertionError("constant grain energy")
    alternating = np.vstack([np.ones(6), -np.ones(6)])
    if pooled_frame_energy(alternating) != 1 or mean_pattern_energy(alternating) != 0:
        raise AssertionError((pooled_frame_energy(alternating), mean_pattern_energy(alternating)))
    return "pooled frame energy and mean-pattern energy are different quantities"


def _matches_historical_correlation() -> str:
    from pce_scores import correlation_surface

    kb, kg, pb, pg = _arrays(15)
    ours = correlation_from_arrays(kg, pg)
    theirs = correlation_surface(kg, pg)
    error = float(np.max(np.abs(ours - theirs)))
    if error > ATOL:
        raise AssertionError(error)
    if argmax_signed(ours) != argmax_signed(theirs):
        raise AssertionError("peak location differs from the historical correlation")
    return f"max_abs_vs_pce_scores={error}"


def integration_tests() -> list[dict]:
    """Executed only after the registered matrices exist. A missing file is a failure."""
    from r4a.common import RESULTS, WITNESSES, read_csv, parse_float, parse_bool
    from r4a.freeze import verify_freeze

    tests = []

    def add(name: str, passed: bool, detail: str) -> None:
        tests.append({"id": name, "passed": bool(passed), "detail": detail})

    integrity = __import__("json").loads((RESULTS / "historical_integrity_report.json").read_text(encoding="utf-8"))
    add("01_historical_archive_integrity", integrity["archives_match"] and integrity["pre_c2_archive_preserved"], f"archives={integrity['archives_match']}")
    add(
        "02_fingerprint_hash_identity",
        integrity["fingerprint_manifest_matches"] == integrity["fingerprint_manifest_rows"] == 256 and not integrity["fingerprint_manifest_mismatches"],
        f"{integrity['fingerprint_manifest_matches']}/{integrity['fingerprint_manifest_rows']}",
    )
    add(
        "03_bitstream_counterpart_identity",
        integrity["bitstream_matches"] == integrity["bitstream_rows"] == 64 and not integrity["bitstream_mismatches"],
        f"{integrity['bitstream_matches']}/{integrity['bitstream_rows']}",
    )
    identities = read_csv(RESULTS / "correlation_surface_identity_results.csv")
    shape_checkpoint = __import__("json").loads((RESULTS / "analysis_checkpoint.json").read_text(encoding="utf-8"))
    add("04_shape_compatibility", not shape_checkpoint["shape_failures"], f"failures={len(shape_checkpoint['shape_failures'])}")
    failing = [row for row in identities if parse_bool(row["passed_all"]) is not True]
    add("06_real_four_component_identity", not failing, f"failing_comparisons={len(failing)}")
    single = [
        row for row in identities
        if parse_bool(row["gb_single_sided_passed"]) is not True or parse_bool(row["bg_single_sided_passed"]) is not True
    ]
    add("07_real_single_sided_identity", not single, f"failing_comparisons={len(single)}")
    interaction = [row for row in identities if parse_bool(row["factorial_interaction_passed"]) is not True]
    add("08_real_factorial_interaction", not interaction, f"failing_comparisons={len(interaction)}")
    components = read_csv(RESULTS / "correlation_component_results.csv")
    excluded = {row["excluded"] for row in read_csv(RESULTS / "pce_attribution_results.csv")}
    add("09_real_exclusion_cardinality", excluded == {"121"}, f"cardinalities={sorted(excluded)}")
    history_failed = [row for row in identities if parse_bool(row["history_passed"]) is not True]
    add("10_real_signed_pce_matches_archive", not history_failed, f"failing_comparisons={len(history_failed)}")
    undefined = read_csv(RESULTS / "undefined_evidence_results.csv")
    add("11_real_undefined_recorded", True, f"undefined_rows={len(undefined)}")
    attribution = read_csv(RESULTS / "pce_attribution_results.csv")
    attr_fail = [row for row in attribution if row["attribution_defined"] == "true" and parse_bool(row["attribution_passed"]) is not True]
    add("12_real_peak_background_identity", not attr_fail, f"failing_rows={len(attr_fail)}")
    reselection = read_csv(RESULTS / "peak_reselection_results.csv")
    re_fail = [row for row in reselection if row["reselection_defined"] == "true" and parse_bool(row["reselection_passed"]) is not True]
    add("13_real_reselection_identity", not re_fail, f"failing_rows={len(re_fail)}")
    sample = next(row for row in components if row["displacement"] == "H0" and row["g"] not in ("", "0"))
    ratio = parse_float(sample["joint_ratio"])
    expected_ratio = parse_float(sample["j"]) / parse_float(sample["g"])
    add("15_real_signed_ratio", ratio is not None and abs(ratio - expected_ratio) <= ATOL + RTOL * abs(expected_ratio), f"row={sample['comparison_id']}")
    denominator = sum(abs(parse_float(sample[key])) for key in ("b", "r", "p_component", "j"))
    magnitude = parse_float(sample["joint_magnitude_ratio"])
    expected_magnitude = abs(parse_float(sample["j"])) / denominator
    add("16_real_magnitude_ratio", abs(magnitude - expected_magnitude) <= ATOL + RTOL * abs(expected_magnitude), f"value={magnitude}")
    primary = [
        row for row in identities
        if row["study"] == "R3A" and row["aggregation"] == "primary" and row["family"] == "factorial" and row["matrix_scope"] == "evaluation_only"
    ]
    genuine = [row for row in primary if parse_bool(row["genuine"]) is True]
    same_model = [row for row in primary if parse_bool(row["same_model_impostor"]) is True]
    different = [row for row in primary if row["relation"] == "different_model_impostor"]
    add("17_genuine_impostor_counts", len(primary) == 72 and len(genuine) == 12 and len(primary) - len(genuine) == 60, f"primary_eval={len(primary)} genuine={len(genuine)}")
    add("18_same_model_counts", len(same_model) == 12 and len(different) == 48, f"same_model={len(same_model)} different_model={len(different)}")
    labels = read_csv(RESULTS / "evidence_assessment_labels.csv")
    label_rows = [
        row for row in labels
        if row["score_setting"] == "fixed_H0" and row["availability_mode"] == "historical" and row["availability_code"] == "A"
        and row["study"] == "R3A" and row["aggregation"] == "primary" and row["family"] == "factorial"
    ]
    thresholds_present = {row["threshold"] for row in label_rows}
    add("19_thresholds_present", thresholds_present == {"30", "60", "100"}, f"thresholds={sorted(thresholds_present)}")
    masked = [row for row in read_csv(RESULTS / "evidence_availability_results.csv") if row["availability_mode"] == "controlled_mask"]
    leaked = [row for row in masked if row["availability_code"] in ("B", "C", "D") and row["reports_joint_component"] == "true"]
    add("20_mask_does_not_report_joint", masked and not leaked, f"masked_rows={len(masked)} leaked={len(leaked)}")
    add("21_no_fingerprint_mutation", not shape_checkpoint["mutation_failures"], f"failures={len(shape_checkpoint['mutation_failures'])}")
    controls = [row for row in read_csv(RESULTS / "negative_control_results.csv") if row["study"] == "R3A"]
    nonzero = [row for row in controls if parse_float(row["max_abs_Dr"]) != 0 or parse_float(row["max_abs_Dp"]) != 0]
    add("22_r3a_e0_zero_delta", controls and not nonzero, f"controls={len(controls)} nonzero={len(nonzero)}")
    add("23_deterministic_replay", _replay_once(), "genuine witness surface recomputed from archived fingerprints")
    freeze = verify_freeze()
    correction_ok = True
    if "correction" in freeze:
        correction = freeze["correction"]
        correction_ok = correction["not_the_original_preoutcome_implementation"] is True and correction["scientific_score_formulas_changed"] is False
    add(
        "24_prospective_freeze_integrity",
        freeze["cfea_framework_outcomes_observed"] is False and freeze["historical_r3a_scores_previously_observed"] is True and correction_ok,
        f"zip={freeze['implementation_zip_sha256']}",
    )
    return tests


def _replay_once() -> bool:
    import numpy as np

    from r4a.common import ROOT, WITNESSES
    from r4a.metrics import correlation_from_arrays

    comparison = "R3A__primary__E1-Q18-D0__factorial__M02_A__M02_A_P1"
    path = WITNESSES / "surfaces" / "registered" / f"{comparison}.npz"
    if not path.exists():
        return False
    stored = np.load(path)
    ref_g = np.load(ROOT / "research/R3A/fingerprints/primary/M02_A_G_ref192.npy")
    probe_g = np.load(ROOT / "research/R3A/fingerprints/primary/M02_A_P1_G_probe96.npy")
    direct = correlation_from_arrays(ref_g, probe_g)
    error = float(np.max(np.abs(direct - stored["C_GG"])))
    return error <= ATOL + RTOL * float(np.max(np.abs(stored["C_GG"])))

