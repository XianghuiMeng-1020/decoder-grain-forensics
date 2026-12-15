"""Mandatory R6A controls. A control is passed only after this module executes it."""

from __future__ import annotations

import ast
import zipfile
from pathlib import Path

import numpy as np

from .common import (
    LIBRARY,
    MANIFESTS,
    R3A_MANIFEST,
    R6A,
    ROOT,
    SRC,
    read_csv,
    sha256_file,
)
from .freeze import implementation_members
from .gates import completion_status, evaluate_gates
from .inference import projection_score, rank_report, score_fingerprint
from .protocol import HISTORICAL_ARCHIVES, HEIGHT, SESSION_FRAMES, WIDTH, WRONG_SCHEDULE_OFFSETS
from .schedule import linear_prefix, load_historical_recurrence, schedule_blocks
from .template import aggregate_patterns, center_and_normalize


def _result(name: str, passed: bool, **evidence) -> dict:
    return {"name": name, "passed": bool(passed), "evidence": evidence}


def locate_archive(filename: str) -> Path | None:
    candidates = [ROOT / filename, Path("outputs/export") / filename]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def test_historical_archives() -> dict:
    rows = []
    passed = True
    for label, filename, expected in HISTORICAL_ARCHIVES:
        path = locate_archive(filename)
        if path is None:
            passed = False
            rows.append({"label": label, "filename": filename, "found": False, "expected_sha256": expected})
            continue
        digest = sha256_file(path)
        match = digest == expected
        passed = passed and match
        rows.append(
            {
                "label": label,
                "filename": filename,
                "found": True,
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": digest,
                "expected_sha256": expected,
                "match": match,
            }
        )
    return _result("historical_archive_integrity", passed, archives=rows)


def test_fingerprint_identity(rows: list[dict]) -> dict:
    manifest = {}
    with R3A_MANIFEST.open(encoding="utf-8", newline="") as handle:
        import csv

        for record in csv.DictReader(handle):
            if record["device_key"] not in {"M02_A", "M02_B"}:
                continue
            if "fingerprints/primary/" not in record["relative_path"]:
                continue
            manifest[record["relative_path"]] = record["sha256"]
    mismatches = []
    for row in rows:
        expected = manifest.get(row["relative_path"])
        if expected != row["sha256"] or row["shape"] != "384x640" or row["dtype"] != "float32":
            mismatches.append(row["relative_path"])
    expected_names = {Path(path).name for path in manifest}
    observed_names = {Path(row["relative_path"]).name for row in rows}
    passed = not mismatches and expected_names == observed_names and len(rows) == 40
    return _result(
        "historical_fingerprint_identity",
        passed,
        compared=len(rows),
        historical_primary_m02_rows=len(manifest),
        mismatches=mismatches,
    )


def test_fixture_independence(yuv_path: Path, gate) -> dict:
    payload = yuv_path.read_bytes()
    constant = bool(payload) and set(payload) == {128}
    refused = False
    try:
        gate.load_fingerprint(yuv_path, "observed")
    except Exception:
        refused = True
    source = (SRC / "template.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    calls_load = any(isinstance(node, ast.Call) and "load" in ast.unparse(node.func) for node in ast.walk(tree))
    passed = constant and refused and not calls_load
    return _result(
        "synthetic_fixture_independence",
        passed,
        constant_128=constant,
        bytes=len(payload),
        fingerprint_load_refused_during_synthetic_phase=refused,
        template_builder_calls_load=calls_load,
    )


def test_registered_parameters(params: dict) -> dict:
    effective = params["effective_parameters"]
    passed = (
        params["dav1d_version"] == "1.5.5"
        and effective["scaling_shift"] == 8
        and effective["ar_coeff_shift"] == 6
        and effective["ar_coeff_lag"] == 0
        and effective["grain_scale_shift"] == 0
        and effective["overlap_flag"] == 1
        and effective["clip_to_restricted_range"] == 0
        and effective["y_scaling0"] == 64
        and effective["y_scaling1"] == 64
        and effective["neutral_luma"] == 128
    )
    return _result("valid_registered_decoder_parameters", passed, parameters=params)


def test_deterministic_generation(session, saved_primary: np.ndarray, saved_other: np.ndarray) -> dict:
    first = session.luma_difference(7391)
    replay = session.luma_difference(7391)
    other = session.luma_difference(10772)
    variance = float(saved_primary.astype(np.float64).var())
    passed = (
        np.array_equal(first, replay)
        and not np.array_equal(first, other)
        and np.array_equal(first, saved_primary)
        and np.array_equal(other, saved_other)
        and np.isfinite(variance)
        and variance > 0.0
    )
    return _result(
        "deterministic_template_generation",
        passed,
        replay_equal=bool(np.array_equal(first, replay)),
        different_seed_unequal=bool(not np.array_equal(first, other)),
        matches_saved_fixture=bool(np.array_equal(first, saved_primary)),
        variance=variance,
    )


def test_recurrence() -> dict:
    module = load_historical_recurrence()
    seed_count = 2016
    values = [int(seed) for seed in module.recurrence(seed_count)]
    prefix = values[:SESSION_FRAMES]
    linear = linear_prefix(SESSION_FRAMES, int(module.SEED_START), int(module.SEED_STEP))
    blocks = schedule_blocks(module.recurrence)
    offsets = [block["offset"] for block in blocks]
    expected_offsets = [0, *WRONG_SCHEDULE_OFFSETS]
    zero_inside = 0 in values
    passed = prefix == linear and offsets == expected_offsets and not zero_inside and len(blocks) == 16
    return _result(
        "correct_recurrence_implementation",
        passed,
        start=int(module.SEED_START),
        step=int(module.SEED_STEP),
        prefix_matches_linear_rule=prefix == linear,
        zero_state_inside_registered_span=zero_inside,
        block_count=len(blocks),
        seed_count=seed_count,
    )


def test_disjointness(blocks: list[dict]) -> dict:
    shared = []
    for index, left in enumerate(blocks):
        if len(set(left["seeds"])) != SESSION_FRAMES:
            shared.append({"offsets": [left["offset"]], "defect": "internal_repeat"})
        for right in blocks[index + 1 :]:
            overlap = sorted(set(left["seeds"]).intersection(right["seeds"]))
            if overlap:
                shared.append({"offsets": [left["offset"], right["offset"]], "shared_seeds": overlap})
    passed = not shared and len(blocks) == 16
    return _result("wrong_schedule_disjointness", passed, pair_defects=shared, blocks=len(blocks))


def test_fixed_coordinates(primary_shape, alternate_shape) -> dict:
    template = center_and_normalize(np.arange(12, dtype=np.float64).reshape(3, 4))
    aligned = projection_score(template, template)
    rolled = projection_score(np.roll(template, 1, axis=1), template)
    source = (SRC / "inference.py").read_text(encoding="utf-8")
    passed = (
        primary_shape == (HEIGHT, WIDTH)
        and alternate_shape != primary_shape
        and aligned is not None
        and rolled is not None
        and aligned > rolled
        and "np.roll" not in source
        and "argmax" not in source
    )
    return _result(
        "fixed_coordinate_support",
        passed,
        primary_shape=list(primary_shape),
        alternate_shape=list(alternate_shape),
        unshifted_score=aligned,
        shifted_score=rolled,
    )


def test_normalization(templates: list[np.ndarray]) -> dict:
    defects = []
    for index, template in enumerate(templates):
        norm = float(np.linalg.norm(template))
        mean = float(template.mean())
        if not np.isfinite(template).all() or abs(norm - 1.0) > 1e-8 or abs(mean) > 1e-8:
            defects.append({"index": index, "norm": norm, "mean": mean})
    return _result("template_normalization", not defects, templates=len(templates), defects=defects)


def test_signed_projection() -> dict:
    template = center_and_normalize(np.array([[1.0, -1.0], [0.5, -0.5]], dtype=np.float64))
    fingerprint = np.array([[4.0, 0.0], [1.0, 1.0]], dtype=np.float64)
    centered = fingerprint - fingerprint.mean()
    expected = float(np.inner(centered.ravel(), template.ravel()) / np.linalg.norm(centered))
    observed = projection_score(fingerprint, template)
    negative = projection_score(-fingerprint, template)
    passed = observed == expected and negative == -expected and observed is not None and observed != 0.0
    return _result("signed_projection_correctness", passed, expected=expected, observed=observed, negative=negative)


def test_zero_norm() -> dict:
    template = center_and_normalize(np.array([[1.0, -1.0], [0.0, 0.0]], dtype=np.float64))
    constant = np.ones((2, 2), dtype=np.float64)
    score = projection_score(constant, template)
    report = rank_report([score, score])
    passed = score is None and report["status"] == "UNDEFINED" and report["positive_unique_rank_one"] is False
    return _result("zero_norm_and_undefined_handling", passed, score=score, report_status=report["status"])


def test_input_isolation(gate, observed_paths: list[str], private_path: Path) -> dict:
    inference_events = [event for event in gate.events if event["phase"] == "inference"]
    inference_paths = {event["path"] for event in inference_events}
    private_during_inference = [event for event in inference_events if event["purpose"] != "observed"]
    unexpected = sorted(inference_paths.difference(observed_paths))
    missing = sorted(set(observed_paths).difference(inference_paths))
    refused_private = False
    previous = gate.phase
    gate.phase = "inference"
    try:
        gate.load_fingerprint(private_path, "private")
    except Exception:
        refused_private = True
    finally:
        gate.phase = previous
    source = (SRC / "inference.py").read_text(encoding="utf-8")
    imports_private = "private_eval" in source or "metadata_path" in source
    passed = refused_private and not private_during_inference and not unexpected and not missing and not imports_private
    return _result(
        "true_inference_input_isolation",
        passed,
        inference_loads=len(inference_events),
        unexpected_inference_paths=unexpected,
        missing_observed_paths=missing,
        private_load_refused=refused_private,
        inference_module_imports_private_evaluation=imports_private,
    )


def test_hidden_fixture_invariance(fingerprint: np.ndarray, templates: list[np.ndarray]) -> dict:
    hidden = np.array(fingerprint, dtype=np.float64, copy=True)
    baseline = score_fingerprint(fingerprint, templates)
    hidden += 17.0
    repeated = score_fingerprint(fingerprint, templates)
    rejected = False
    try:
        score_fingerprint(fingerprint, templates, hidden_counterfactual=hidden)  # type: ignore[call-arg]
    except TypeError:
        rejected = True
    passed = rejected and baseline["scores"] == repeated["scores"] and not np.array_equal(hidden, fingerprint)
    return _result(
        "inference_invariance_to_hidden_fixtures",
        passed,
        extra_argument_rejected=rejected,
        scores_unchanged=baseline["scores"] == repeated["scores"],
    )


def test_reference_probe_accounting(pairs: list[dict]) -> dict:
    genuine = sum(1 for pair in pairs if pair["same_physical_device"])
    different = len(pairs) - genuine
    references = {pair["reference_bank"] for pair in pairs}
    probes = {pair["probe_bank"] for pair in pairs}
    passed = len(pairs) == 8 and genuine == 4 and different == 4 and len(references) == 2 and len(probes) == 4
    return _result(
        "reference_probe_accounting",
        passed,
        comparisons=len(pairs),
        genuine=genuine,
        different_physical_device=different,
        references=sorted(references),
        probes=sorted(probes),
    )


def test_rank_and_ties() -> dict:
    unique = rank_report([0.2, -0.1, 0.0])
    tied = rank_report([0.5, 0.5, 0.1])
    second = rank_report([0.2, 0.3, 0.2])
    passed = (
        unique["positive_unique_rank_one"] is True
        and unique["rank"] == 1
        and unique["tie"] is False
        and tied["positive_unique_rank_one"] is False
        and tied["rank"] == 1
        and tied["tie"] is True
        and tied["margin"] == 0.0
        and second["rank"] == 2
        and second["positive_unique_rank_one"] is False
    )
    return _result("rank_and_tie_handling", passed, unique=unique, tied=tied, second=second)


def test_historical_immutability(rows: list[dict]) -> dict:
    changed = []
    for row in rows:
        path = ROOT / row["relative_path"]
        digest = sha256_file(path)
        if digest != row["sha256"]:
            changed.append(row["relative_path"])
    return _result("historical_array_immutability", not changed, rehashed=len(rows), changed=changed)


def test_gate_calculation() -> dict:
    def record(g=True, n=False, b=False, e0=False, q_g=0.2, q_b=0.0, alignment=0.4, defined=True):
        return {
            "g_witness": g,
            "n_witness": n,
            "b_witness": b,
            "e0_witness": e0,
            "q_g": q_g,
            "q_b": q_b,
            "alignment_defined": defined,
            "alignment_d": alignment,
            "directional_energy_fraction": None if alignment is None else alignment ** 2,
        }

    passing = evaluate_gates([record() for _ in range(6)], True, True)
    too_few_witnesses = evaluate_gates([record(g=index < 4) for index in range(6)], True, True)
    undefined_not_dropped = evaluate_gates(
        [record(q_g=None, q_b=0.0, alignment=None, defined=False, g=False) for _ in range(6)],
        True,
        True,
    )
    energy_records = [record(alignment=0.5) for _ in range(6)]
    median_gate = evaluate_gates(energy_records, True, True)
    expected_median = float(np.median([row["directional_energy_fraction"] for row in energy_records]))
    low_median = evaluate_gates([record(alignment=0.1) for _ in range(6)], True, True)
    status_pass = completion_status(passing)
    status_fail = completion_status({**passing, "B": {**passing["B"], "pass": False}})
    status_blocked = completion_status({**passing, "F": {**passing["F"], "pass": False}})
    passed = (
        passing["B"]["pass"]
        and passing["C"]["pass"]
        and passing["D"]["pass"]
        and passing["E"]["pass"]
        and not too_few_witnesses["B"]["pass"]
        and undefined_not_dropped["B"]["denominator"] == 6
        and not undefined_not_dropped["B"]["pass"]
        and not undefined_not_dropped["E"]["pass"]
        and median_gate["E"]["pass"]
        and median_gate["E"]["median_directional_energy_fraction"] == expected_median
        and not low_median["E"]["pass"]
        and status_pass == "R6A_FEASIBILITY_PASS_PENDING_PI_AUDIT"
        and status_fail == "R6A_FEASIBILITY_FAIL_PENDING_PI_DECISION"
        and status_blocked == "R6A_IMPLEMENTATION_BLOCKED"
    )
    return _result(
        "gate_calculation",
        passed,
        toy_median=median_gate["E"]["median_directional_energy_fraction"],
        expected_median=expected_median,
        undefined_denominator=undefined_not_dropped["B"]["denominator"],
    )


def test_freeze_integrity(event: dict, template_hashes: dict[str, str]) -> dict:
    zip_path = R6A / event["implementation_zip"]
    digest = sha256_file(zip_path)
    recorded = (MANIFESTS / "r6a_preoutcome_freeze_sha256.txt").read_text(encoding="utf-8").split()[0]
    with zipfile.ZipFile(zip_path) as archive:
        bad_member = archive.testzip()
        names = set(archive.namelist())
    leaked = [name for name in names if name.endswith("inference_score_results.csv") or name.endswith("gate_results.json")]
    current_members = {path.relative_to(ROOT).as_posix(): sha256_file(path) for path in implementation_members()}
    member_mismatch = sorted(key for key, value in current_members.items() if event["member_sha256"].get(key) != value)
    template_mismatch = sorted(key for key, value in template_hashes.items() if event["bound_preoutcome_artifacts"].get(key) != value)
    passed = (
        digest == event["implementation_zip_sha256"] == recorded
        and bad_member is None
        and event["evaluation_outcomes_observed_at_freeze"] is False
        and event["target_template_scores_computed_at_freeze"] is False
        and not leaked
        and not member_mismatch
        and not template_mismatch
        and LIBRARY.is_file()
    )
    return _result(
        "prospective_pilot_freeze_integrity",
        passed,
        zip_sha256=digest,
        crc_error_member=bad_member,
        leaked_outcome_members=leaked,
        member_mismatch=member_mismatch,
        template_mismatch=template_mismatch,
    )


MANDATORY_TEST_ORDER = (
    "historical_archive_integrity",
    "historical_fingerprint_identity",
    "synthetic_fixture_independence",
    "valid_registered_decoder_parameters",
    "deterministic_template_generation",
    "correct_recurrence_implementation",
    "wrong_schedule_disjointness",
    "fixed_coordinate_support",
    "template_normalization",
    "signed_projection_correctness",
    "zero_norm_and_undefined_handling",
    "true_inference_input_isolation",
    "inference_invariance_to_hidden_fixtures",
    "reference_probe_accounting",
    "rank_and_tie_handling",
    "historical_array_immutability",
    "gate_calculation",
    "prospective_pilot_freeze_integrity",
)
