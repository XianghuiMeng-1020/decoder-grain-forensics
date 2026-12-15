"""The 27 registered checks. A check that does not run is not a pass."""

from __future__ import annotations

import zipfile

import numpy as np

from .common import ROOT, read_csv, sha256_file
from .gates import gate_b, gate_c, gate_d, gate_e
from .inference import apply_hypothesis, projection_score, registered_signature, score_fingerprint
from .protocol import (
    EVALUATION_DEVICES,
    HISTORICAL_ARCHIVES,
    JOIN_MAX_ABS_PCE,
    MANDATORY_DELIVERY_ORDINARY,
    PHASE_SEEDS,
    R6A_CONTINUITY,
    R6A_FREEZE_SHA,
    R6A_PRIMARY_S1,
    R6A_PRIMARY_S2,
)
from .synthesis import area_mean_signed_difference, averaged_signed_difference, center_and_normalize


def execute(context: dict) -> list[dict]:
    results = []
    for name, function in CHECKS:
        try:
            detail = function(context)
            results.append({"name": name, "passed": True, "executed": True, "detail": detail})
        except Exception as exc:
            results.append({"name": name, "passed": False, "executed": True, "detail": f"{type(exc).__name__}: {exc}"})
    if len(results) != 27:
        results.append({"name": "check_count", "passed": False, "executed": True, "detail": f"executed {len(results)}"})
    return results


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def historical_archive_identities(context: dict) -> str:
    for name, filename, digest, size in HISTORICAL_ARCHIVES:
        path = ROOT / filename
        _check(path.is_file(), f"missing {filename}")
        _check(path.stat().st_size == size, f"{filename} size {path.stat().st_size}")
        _check(sha256_file(path) == digest, f"{filename} hash changed")
    freeze = ROOT / "research" / "R6A" / "r6a_frozen_implementation.zip"
    _check(sha256_file(freeze) == R6A_FREEZE_SHA, "R6A freeze hash changed")
    _check(len(context["archives"]) == 6, "archive report is incomplete")
    return "historical archives and the R6A freeze match the registered hashes"


def input_fingerprint_hashes(context: dict) -> str:
    _check(context["fingerprint_mismatches"] == [], f"hash mismatches {context['fingerprint_mismatches'][:5]}")
    _check(context["fingerprint_count"] > 0, "no fingerprints were hashed")
    return f"rehashed {context['fingerprint_count']} fingerprint files"


def original_r6a_template_identity(context: dict) -> str:
    manifest = {row["relative_path"]: row["sha256"] for row in read_csv(ROOT / "research" / "R6A" / "results" / "template_bank_manifest.csv")}
    copied = [row for row in context["template_rows"] if row["copied_from_r6a"]]
    _check(len(copied) == 32, f"copied {len(copied)}")
    _check(len(manifest) == 32, "R6A template manifest is not 32 rows")
    for row in copied:
        source = f"research/R6A/templates/{row['template_id']}.npy"
        _check(manifest[source] == row["sha256"], f"template hash drift {source}")
    primaries = {row["sessions"]: row["sha256"] for row in copied if row["role"] == "primary"}
    _check(primaries[1] == R6A_PRIMARY_S1 and primaries[2] == R6A_PRIMARY_S2, "primary template hashes are not the registered R6A values")
    return "32 R6A templates were copied byte-for-byte"


def synthetic_fixture_independence(context: dict) -> str:
    fingerprint_hashes = set(context["fingerprint_hashes"])
    for row in context["raw_rows"]:
        _check(row["sha256"] not in fingerprint_hashes, "synthetic fixture hash collides with a target fingerprint")
        _check("M0" not in PathName(row["relative_path"]), "fixture path depends on a target")
    _check(len(context["raw_rows"]) == 3, "expected one raw frame for each full-resolution geometry")
    return "representative fixtures are not target fingerprints"


def full_resolution_template_dimensions(context: dict) -> str:
    expected = {"1920x1080": "1080x1920", "1080x1920": "1920x1080", "1280x720": "720x1280"}
    for row in context["raw_rows"]:
        _check(row["shape"] == expected[row["geometry"]], f"{row['geometry']} raw shape {row['shape']}")
    return "raw synthetic frames use codec height and width"


def post_synthesis_coordinate_support(context: dict) -> str:
    from .cohort import even_center_crop

    centers = [row for row in context["template_rows"] if row["support"] == "full_center" and row["role"] == "primary"]
    _check(len(centers) == 3, f"expected 3 center templates, found {len(centers)}")
    for row in centers:
        width, height = (int(part) for part in row["geometry"].split("x"))
        x, y = even_center_crop(width, height)
        _check(int(row["crop_x"]) == x and int(row["crop_y"]) == y, f"crop mismatch {row['geometry']}")
        _check(row["shape"] == "384x640", row["shape"])
    return "center and origin supports use the registered coordinates"


def spatial_resampling(context: dict) -> str:
    rendered = np.array([[2, 2], [2, 0]], dtype=np.uint8)
    base = np.array([[1, 0], [0, 1]], dtype=np.uint8)
    separate = area_mean_signed_difference(rendered, base)
    combined = averaged_signed_difference(rendered, base)
    _check(not np.array_equal(separate, combined), "area averaging matched the linearized difference")
    halves = [row for row in context["template_rows"] if row["support"] == "full_center_half" and row["role"] == "primary"]
    _check(len(halves) == 3 and all(row["shape"] == "192x320" for row in halves), "half template shape is not 192x320")
    return "2x2 averaging is applied separately to rendered and base frames"


def session_organization(context: dict) -> str:
    for bank in context["banks"]:
        if bank["cohort"] != "A":
            _check(bank["sessions"] == 1, bank["bank_id"])
        elif bank["role"] == "REF":
            _check(bank["template_key"] == "precrop|s2", bank["bank_id"])
        else:
            _check(bank["template_key"] == "precrop|s1", bank["bank_id"])
    copied = [row for row in context["template_rows"] if row["copied_from_r6a"] and row["role"] == "primary"]
    _check(len({row["sha256"] for row in copied}) == 2, "one-session and two-session templates were collapsed")
    return "reference banks use two sessions and single recordings use one"


def wrong_schedule_disjointness(context: dict) -> str:
    blocks = context["blocks"]
    _check(len(blocks) == 16, f"expected 16 blocks, found {len(blocks)}")
    _check(int(blocks[0]["seeds"][0]) == 7391, "primary schedule does not start at 7391")
    seen = []
    for block in blocks:
        _check(len(block["seeds"]) == 96, "block length is not 96")
        seen.append(set(block["seeds"]))
    for index, seeds in enumerate(seen):
        for other in seen[index + 1 :]:
            _check(seeds.isdisjoint(other), "schedule blocks overlap")
    return "sixteen 96-seed blocks are pairwise disjoint"


def spectrum_matched_control_construction(context: dict) -> str:
    rows = context["spectrum_rows"]
    parents = {row["parent_template_id"] for row in rows}
    _check(len(rows) == len(parents) * 15, "phase controls are not 15 per primary template")
    for row in rows:
        _check(row["seed"] in PHASE_SEEDS, "unexpected phase seed")
        _check(abs(row["l2_norm"] - 1.0) < 1e-8, "phase control is not unit norm")
        _check(row["imaginary_max"] <= 1e-8, "phase control imaginary residual is too large")
        _check(row["non_dc_amplitude_max_relative"] <= 1e-5, "phase amplitude does not match")
        _check(row["max_abs_difference_from_parent"] > 1e-3, "phase control equals its template")
    return f"{len(rows)} phase-randomized controls match the registered construction"


def template_normalization(context: dict) -> str:
    seen = set()
    for row in context["template_rows"]:
        if row["relative_path"] in seen or row["support"] == "delivery_center":
            continue
        seen.add(row["relative_path"])
        _check(abs(float(row["l2_norm"]) - 1.0) < 1e-8, f"norm {row['template_id']}")
        _check(abs(float(row["spatial_mean"])) < 1e-8, f"mean {row['template_id']}")
    empirical = context["empirical"]
    _check(abs(float(empirical["l2_norm"]) - 1.0) < 1e-8 and empirical["resized"] is False, "empirical baseline normalization")
    return "templates are mean-centered and unit-norm"


def signed_projection_calculations(context: dict) -> str:
    vector = center_and_normalize(np.array([[1.0, -1.0], [0.5, -0.5]], dtype=np.float64))
    score = projection_score(vector, vector)
    _check(score is not None and abs(score - 1.0) < 1e-12, score)
    for (bank_id, representation), expected in R6A_CONTINUITY.items():
        observed = context["scores"][(bank_id, representation)]["primary_score"]
        _check(abs(observed - expected) <= 1e-9, f"{bank_id} {representation} {observed} != {expected}")
    return "projection reproduces the published M02 scores and a unit self-score"


def different_template_joint_correlation_identity(context: dict) -> str:
    from .private_eval import _cfea

    correlation = _cfea()["correlation_from_arrays"]
    discrepancy = _cfea()["discrepancy"]
    left = center_and_normalize(np.arange(16, dtype=np.float64).reshape(4, 4))
    right = center_and_normalize(np.arange(16, dtype=np.float64).reshape(4, 4)[::-1])
    coefficient_left = 1.5
    coefficient_right = -0.25
    direct = correlation(coefficient_left * left, coefficient_right * right)
    scaled = coefficient_left * coefficient_right * correlation(left, right)
    result = discrepancy(direct, scaled)
    _check(result["passed"], result)
    _check(float(correlation(left, right)[0, 0]) != 1.0, "different templates were treated as identical")
    worst_template = max(row["template_identity_max_abs"] for row in context["defined_pairs"])
    _check(all(row["template_identity_passed"] for row in context["defined_pairs"]), f"template identity worst {worst_template}")
    return "joint template correlation scales for different templates"


def complete_observed_projection_decomposition(context: dict) -> str:
    from .private_eval import _cfea, _project

    correlation = _cfea()["correlation_from_arrays"]
    discrepancy = _cfea()["discrepancy"]
    template = center_and_normalize(np.array([[1.0, 0.0], [-1.0, 2.0]]))
    reference = np.array([[3.0, 1.0], [0.0, 4.0]])
    probe = np.array([[2.0, -1.0], [1.0, 0.5]])
    left = _project(reference, template)
    right = _project(probe, template)
    observed = correlation(reference, probe)
    total = (
        correlation(left["projected"], right["projected"])
        + correlation(left["projected"], right["remainder"])
        + correlation(left["remainder"], right["projected"])
        + correlation(left["remainder"], right["remainder"])
    )
    result = discrepancy(observed, total)
    _check(result["passed"], result)
    worst = max(row["decomposition_max_abs"] for row in context["defined_pairs"])
    _check(all(row["decomposition_passed"] for row in context["defined_pairs"]), f"decomposition worst {worst}")
    return "observed correlation equals the four projected components"


def zero_norm_and_undefined_score(context: dict) -> str:
    constant = np.ones((4, 4), dtype=np.float64)
    template = center_and_normalize(np.arange(16, dtype=np.float64).reshape(4, 4))
    wrong = [center_and_normalize(np.roll(template, index, axis=0)) for index in range(1, 16)]
    phase = [center_and_normalize(np.roll(template, index, axis=1)) for index in range(1, 16)]
    result = score_fingerprint(constant, {"primary": template, "wrong": wrong, "phase": phase, "empirical": None})
    _check(result["status"] == "UNDEFINED_SCORE", result["status"])
    _check(result["rank_only_positive_unique"] is False, "undefined score was treated as positive")
    return "a constant fingerprint is undefined and is not dropped"


def rank_and_tie_handling(context: dict) -> str:
    fingerprint = np.array([[1.0, -1.0], [0.2, -0.2]], dtype=np.float64)
    primary = center_and_normalize(fingerprint)
    other = center_and_normalize(np.array([[0.0, 0.0], [1.0, -1.0]], dtype=np.float64))
    tied = score_fingerprint(
        fingerprint,
        {"primary": primary, "wrong": [primary] + [other] * 14, "phase": [other] * 15, "empirical": None},
    )
    _check(tied["tie"] is True and tied["status"] == "TEMPLATE_SUPPORT_NOT_ESTABLISHED", tied["status"])
    unique = score_fingerprint(
        fingerprint,
        {"primary": primary, "wrong": [other] * 15, "phase": [other] * 15, "empirical": None},
    )
    _check(unique["rank"] == 1 and unique["tie"] is False and unique["status"] == "CODEC_TEMPLATE_SUPPORTED", unique)
    return "ties block support and a strict maximum receives rank one"


def inference_input_separation(context: dict) -> str:
    _check(registered_signature() == ["fingerprint", "templates"], registered_signature())
    blocked = [event for event in context["access_events"] if event["phase"] == "inference" and event["allowed"] is False]
    _check(blocked == [], blocked[:3])
    inference_paths = [event["path"] for event in context["access_events"] if event["phase"] == "inference" and event["allowed"]]
    _check(inference_paths, "inference did not record any reads")
    _check(all(path.endswith(".npy") for path in inference_paths), "inference read a non-array file")
    _check(not any(path.endswith(".json") or "decoded" in path for path in inference_paths), "inference read metadata")
    return "the scoring function has no counterfactual parameter and inference reads were arrays"


def invariance_to_inaccessible_counterfactual(context: dict) -> str:
    bank = next(item for item in context["banks"] if item["bank_id"] == "M02_A_P1")
    grain = np.load(bank["representations"]["G"]["path"])
    base = np.load(bank["representations"]["B"]["path"]).copy()
    bundle = context["bundle"]("precrop|s1")
    before = score_fingerprint(grain, bundle)
    base += 25
    after = score_fingerprint(grain, bundle)
    _check(before["primary_score"] == after["primary_score"], "changing an unread grain-off array changed the grain-on score")
    try:
        score_fingerprint(grain, bundle, base)  # type: ignore[call-arg]
    except TypeError:
        return "grain-on score is invariant to an unread grain-off mutation"
    raise AssertionError("score_fingerprint accepted a counterfactual argument")


def pseudonymous_inference_records(context: dict) -> str:
    forbidden = ("M02_", "M03_", "M05_", "M07_", "FV_D", "FloreView", "genuine", "impostor")
    for path in context["sealed_files"]:
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            _check(token not in text, f"{path.name} contains {token}")
    return "sealed inference tables do not contain device or genuine labels"


def inference_output_freeze_before_private(context: dict) -> str:
    _check(context["seal_before_private"] is True, "private validation started before the inference seal")
    for path, digest in context["sealed_hashes"].items():
        _check(sha256_file(path) == digest, f"sealed file changed after private validation: {path.name}")
    return "inference hashes were sealed before private validation and did not change"


def historical_cfea_score_joins(context: dict) -> str:
    from .private_eval import _cfea

    label = _cfea()["assessment_label"](1.0, 150.0, 2.0, 3.0, 100, "A")["label"]
    _check(label == "JOINT_DECODER_DEPENDENT_CROSSING", label)
    _check(context["join_missing"] == [], f"missing historical rows {context['join_missing'][:5]}")
    _check(context["join_label_disagreements"] == [], f"label disagreements {context['join_label_disagreements'][:5]}")
    _check(context["join_max_abs"] <= JOIN_MAX_ABS_PCE, f"PCE join error {context['join_max_abs']}")
    for pair, expected in MANDATORY_DELIVERY_ORDINARY.items():
        observed = float(context["delivery_ordinary"][pair]["pce"])
        _check(abs(observed - expected) <= 1e-9, f"{pair} historical PCE {observed}")
    return "historical labels and PCE values join within the registered tolerance"


def complete_genuine_impostor_denominators(context: dict) -> str:
    def count(cohort: str, condition: str, scope: str, relation: str) -> int:
        return sum(
            1
            for pair in context["pairs"]
            if pair["cohort"] == cohort
            and pair["condition"] == condition
            and pair["matrix_scope"] == scope
            and pair["relation"] == relation
        )

    _check(count("A", "PRIMARY_PRECROP", "evaluation_only", "genuine") == 12, "primary genuine denominator")
    _check(count("A", "PRIMARY_PRECROP", "evaluation_only", "same_model_impostor") == 12, "primary same-model denominator")
    _check(count("A", "PRIMARY_PRECROP", "evaluation_only", "different_model_impostor") == 48, "primary different-model denominator")
    for condition in ("PRECROP_CENTER", "FULL_CENTER", "FULL_COMMON_ORIGIN", "FULL_CENTER_HALF", "DELIVERY_CENTER"):
        _check(count("B", condition, "evaluation_only", "genuine") == 6, condition)
        _check(count("B", condition, "evaluation_only", "same_model_impostor") == 6, condition)
        _check(count("B", condition, "evaluation_only", "different_model_impostor") == 24, condition)
    for condition in ("FULL_CENTER", "FULL_COMMON_ORIGIN", "FULL_CENTER_HALF", "DELIVERY_CENTER"):
        _check(count("C", condition, "confirmation_cohort", "genuine") == 6, condition)
        _check(count("C", condition, "confirmation_cohort", "same_model_impostor") == 6, condition)
        _check(count("C", condition, "confirmation_cohort", "different_model_impostor") == 24, condition)
    _check(all(device in {bank["device_key"] for bank in context["banks"]} for device in EVALUATION_DEVICES), "missing evaluation device")
    return "registered genuine and impostor denominators are complete"


def alias_aware_negative_controls(context: dict) -> str:
    _check(context["m02_reference_e0_is_b_alias"] is True, "M02 reference E0 was not recognized as a B alias")
    _check(context["independent_negative_recordings"] == context["grain_off_bank_count"], "E0 aliases were added as independent negatives")
    _check(context["alias_count"] >= 1, "no aliases were recorded")
    return f"{context['alias_count']} E0 aliases are excluded from the independent negative count"


def missing_hypothesis_output(context: dict) -> str:
    template = center_and_normalize(np.arange(16, dtype=np.float64).reshape(4, 4))
    other = center_and_normalize(np.roll(template, 1))
    score = score_fingerprint(
        template,
        {"primary": template, "wrong": [other] * 15, "phase": [other] * 15, "empirical": None},
    )
    hidden = apply_hypothesis(score, False)
    _check(hidden["status"] == "HYPOTHESIS_UNAVAILABLE", hidden["status"])
    _check(score["status"] == "CODEC_TEMPLATE_SUPPORTED", "the complete-hypothesis control did not support")
    return "a missing hypothesis returns HYPOTHESIS_UNAVAILABLE"


def frozen_gate_calculation(context: dict) -> str:
    _check(gate_b(15, 2, 2, 18)["passed"] is True, "gate B positive control")
    _check(gate_b(14, 0, 0, 18)["passed"] is False, "gate B negative control")
    _check(gate_c(15, [0.25, 0.25], 18, 0)["passed"] is True, "gate C positive control")
    _check(gate_c(15, [0.24, 0.24], 18, 0)["passed"] is False, "gate C energy control")
    _check(gate_d(0, 0, [])["passed"] is False, "empty gate D passed")
    _check(gate_d(10, 8, [0.5, 0.5])["passed"] is True, "gate D positive control")
    _check(gate_d(10, 7, [0.1])["passed"] is False, "gate D fraction control")
    groups = [
        {"dataset": "R4B", "condition": "FULL_CENTER", "count": 10, "flagged": 7},
        {"dataset": "R4B", "condition": "FULL_COMMON_ORIGIN", "count": 10, "flagged": 7},
        {"dataset": "R5", "condition": "FULL_CENTER", "count": 0, "flagged": 0},
        {"dataset": "R5", "condition": "FULL_COMMON_ORIGIN", "count": 10, "flagged": 10},
    ]
    _check(gate_e(groups)["passed"] is False, "an empty gate E group passed")
    return "gate functions reject empty groups and threshold misses"


def prospective_implementation_freeze_integrity(context: dict) -> str:
    path = context["freeze_zip"]
    _check(sha256_file(path) == context["freeze_sha"], "freeze zip hash does not match the pre-outcome record")
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        _check(archive.testzip() is None, "freeze zip CRC failed")
    _check(all(not name.startswith("results/") for name in names), "freeze zip contains results")
    _check(all(not name.endswith("observed_inference_scores.csv") for name in names), "freeze zip contains inference scores")
    _check(context["freeze_event"]["evaluation_outcomes_observed"] is False, "freeze says outcomes were observed")
    _check(context["freeze_event"]["historical_cfea_outcomes_already_observed"] is True, "historical observation was not disclosed")
    _check("r6a2/protocol.py" in {name.split("src/")[-1] if "src/" in name else name for name in names} or any(name.endswith("protocol.py") for name in names), "protocol source is absent")
    return "the prospective freeze predates evaluation scores and discloses prior CFEA observation"


def deterministic_representative_template_replay(context: dict) -> str:
    from r6a.synthesize import load_library, open_session

    from .synthesis import LIBRARY

    raw = next(row for row in context["raw_rows"] if row["geometry"] == "1920x1080")
    expected = np.load(ROOT / raw["relative_path"])
    width, height = 1920, 1080
    library = load_library(LIBRARY)
    with open_session(library, ROOT / "research" / "R6A2" / "templates" / "fixtures" / f"neutral_{width}x{height}.ivf") as session:
        _check(session.carrier_was_constant, "replay carrier was not constant")
        replayed = session.luma_difference(7391)
    _check(np.array_equal(expected, replayed), "representative 1920x1080 frame did not replay")
    return "the representative full-resolution frame replayed exactly"


class PathName(str):
    pass


CHECKS = (
    ("historical_archive_identities", historical_archive_identities),
    ("input_fingerprint_hashes", input_fingerprint_hashes),
    ("original_r6a_template_identity", original_r6a_template_identity),
    ("synthetic_fixture_independence", synthetic_fixture_independence),
    ("full_resolution_template_dimensions", full_resolution_template_dimensions),
    ("post_synthesis_coordinate_support", post_synthesis_coordinate_support),
    ("spatial_resampling", spatial_resampling),
    ("session_organization", session_organization),
    ("wrong_schedule_disjointness", wrong_schedule_disjointness),
    ("spectrum_matched_control_construction", spectrum_matched_control_construction),
    ("template_normalization", template_normalization),
    ("signed_projection_calculations", signed_projection_calculations),
    ("different_template_joint_correlation_identity", different_template_joint_correlation_identity),
    ("complete_observed_projection_decomposition", complete_observed_projection_decomposition),
    ("zero_norm_and_undefined_score", zero_norm_and_undefined_score),
    ("rank_and_tie_handling", rank_and_tie_handling),
    ("inference_input_separation", inference_input_separation),
    ("invariance_to_inaccessible_counterfactual", invariance_to_inaccessible_counterfactual),
    ("pseudonymous_inference_records", pseudonymous_inference_records),
    ("inference_output_freeze_before_private", inference_output_freeze_before_private),
    ("historical_cfea_score_joins", historical_cfea_score_joins),
    ("complete_genuine_impostor_denominators", complete_genuine_impostor_denominators),
    ("alias_aware_negative_controls", alias_aware_negative_controls),
    ("missing_hypothesis_output", missing_hypothesis_output),
    ("frozen_gate_calculation", frozen_gate_calculation),
    ("prospective_implementation_freeze_integrity", prospective_implementation_freeze_integrity),
    ("deterministic_representative_template_replay", deterministic_representative_template_replay),
)
