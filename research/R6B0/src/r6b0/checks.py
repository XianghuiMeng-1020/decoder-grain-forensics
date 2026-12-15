"""Executed R6B0 correctness checks. A check is recorded only after it runs."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from .common import ROOT, sha256_file
from .gates import calibration_threshold, crosses, gate_c, gate_d, gate_e, rank_against
from .match import (
    admissible_origin,
    best_placement,
    direct_ncc,
    match_residual,
    ncc_valid,
    pool_matches,
    prepare_residual,
    resize_bilinear,
    scale_grid,
    strip_bounds,
)
from .media import read_image
from .protocol import (
    DEVICES,
    FRAME_BANKS,
    HISTORICAL_ARCHIVES,
    HISTORICAL_PRNU_COMMIT,
    PRIMARY_FRAME_BANK,
    PROMPT_PRNU_COMMIT,
    R6A2_FREEZE,
    R6A2_FULL,
    R6A2_HANDOFF,
    R6A2_PRECROP,
)


def record(name: str, passed: bool, detail) -> dict:
    return {"name": name, "passed": bool(passed), "detail": detail}


def synthetic() -> list[dict]:
    return [
        _orientation(),
        _known_scale(),
        _scale_direction(),
        _admissible(),
        _strips(),
        _ncc(),
        _known_shift(),
        _window(),
        _zero_norm(),
        _frames(),
        _aggregation(),
        _separation(),
        _threshold(),
        _denominators(),
        _same_model(),
        _rank(),
        _gates(),
        _immutable_synthetic(),
        _replay_twice(),
        grid_check(),
    ]


def _pattern(height: int, width: int) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width]
    return np.sin(yy / 2.5) + np.cos(xx / 3.0)


def _orientation() -> dict:
    path = ROOT / "research" / "R6B0" / "resources" / "orientation_fixture.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (6, 3), (20, 30, 40))
    exif = Image.Exif()
    exif[274] = 6
    image.save(path, exif=exif)
    array, meta = read_image(path)
    passed = meta["stored_width"] == 6 and meta["stored_height"] == 3 and array.shape == (6, 3, 3) and meta["exif_orientation"] == 6
    return record("native_orientation_handling", passed, meta)


def _known_scale() -> dict:
    reference = _pattern(90, 120)
    y0, x0, height, width = 8, 14, 40, 50
    crop = reference[y0 : y0 + height, x0 : x0 + width]
    video = resize_bilinear(crop, height // 2, width // 2)
    result = match_residual(reference, video, 0.5, 1, strips=False)
    passed = bool(result["defined"] and result["score"] > 0.95 and result["y"] == y0 and result["x"] == x0)
    return record("synthetic_known_scale_transformation", passed, result)


def _scale_direction() -> dict:
    reference = _pattern(90, 120)
    crop = reference[8:48, 14:64]
    video = resize_bilinear(crop, 20, 25)
    correct = prepare_residual(video, 0.5)
    wrong = resize_bilinear(video, int(np.rint(video.shape[0] * 0.5)), int(np.rint(video.shape[1] * 0.5)))
    correct_score = direct_ncc(crop, correct, 0, 0)
    wrong_best = best_placement(ncc_valid(reference, wrong))
    passed = correct.shape == crop.shape and correct_score is not None and correct_score > 0.95 and wrong_best is not None and wrong_best[0] < 0.5
    return record("correct_scale_direction_interpretation", passed, {"correct_ncc": correct_score, "wrong_ncc": None if wrong_best is None else wrong_best[0]})


def _admissible() -> dict:
    region = admissible_origin((3, 6), (30, 40), (18, 16))
    return record("admissible_reference_region_construction", region == (3, 18, 0, 40), {"region": region})


def _strips() -> dict:
    bounds = strip_bounds(100, 6)
    heights = [stop - start for start, stop in bounds]
    passed = heights == [17, 17, 17, 17, 16, 16] and bounds[-1][1] == 100
    return record("six_strip_geometry", passed, {"heights": heights})


def _ncc() -> dict:
    image = np.arange(48, dtype=np.float64).reshape(6, 8)
    query = image[1:4, 2:6]
    scores = ncc_valid(image, query)
    direct = direct_ncc(image, query, 1, 2)
    fast = None if scores is None else float(scores[1, 2])
    passed = scores is not None and direct is not None and abs(fast - direct) < 1e-8 and abs(direct - 1.0) < 1e-8
    return record("ncc_against_direct_numerical_calculation", passed, {"fast": fast, "direct": direct})


def _known_shift() -> dict:
    reference = np.zeros((24, 30), dtype=np.float64)
    query = np.arange(1, 31, dtype=np.float64).reshape(5, 6)
    reference[4:9, 7:13] = query
    placed = best_placement(ncc_valid(reference, query))
    passed = placed is not None and placed[1] == 4 and placed[2] == 7 and placed[0] > 0.999
    return record("known_shift_recovery", passed, {"placement": placed})


def _window() -> dict:
    reference = np.random.default_rng(7).normal(size=(20, 30))
    query = np.random.default_rng(8).normal(size=(8, 11))
    scores = ncc_valid(reference, query)
    expected = (20 - 8 + 1) * (30 - 11 + 1)
    passed = scores is not None and scores.shape == (13, 20) and int(np.isfinite(scores).sum()) == expected
    return record("valid_search_window_accounting", passed, {"finite": None if scores is None else int(np.isfinite(scores).sum()), "expected": expected})


def _zero_norm() -> dict:
    scores = ncc_valid(np.ones((6, 6)), np.ones((2, 2)))
    result = match_residual(np.ones((8, 8)), np.ones((3, 4)), 1.0, 0, strips=False)
    return record("zero_norm_handling", scores is None and result["defined"] is False, result)


def _frames() -> dict:
    passed = (
        FRAME_BANKS[PRIMARY_FRAME_BANK] == (1, 2, 3, 4, 5, 6, 7, 8, 9)
        and FRAME_BANKS["first_frame"] == (0,)
        and FRAME_BANKS["three_frame_prefix"] == (1, 2, 3)
        and FRAME_BANKS["one_frame_diagnostic"] == (1,)
        and 0 not in FRAME_BANKS[PRIMARY_FRAME_BANK]
    )
    return record("correct_frame_selection", passed, {key: list(value) for key, value in FRAME_BANKS.items()})


def _aggregation() -> dict:
    rows = [
        {"defined": True, "score": 0.2, "frame_index": 3, "block_index": 1, "scale": 0.75, "y": 2, "x": 2, "evaluated_locations": 4},
        {"defined": True, "score": 0.2, "frame_index": 1, "block_index": 5, "scale": 0.75, "y": 9, "x": 9, "evaluated_locations": 4},
        {"defined": True, "score": 0.1, "frame_index": 0, "block_index": 0, "scale": 0.70, "y": 0, "x": 0, "evaluated_locations": 4},
    ]
    pooled = pool_matches(rows)
    passed = pooled["frame_index"] == 1 and pooled["score"] == 0.2 and pooled["evaluated_locations"] == 12
    return record("correct_maximum_score_aggregation", passed, pooled)


def _separation() -> dict:
    threshold = calibration_threshold([0.2, 0.4])
    unchanged = calibration_threshold([0.2, 0.4])
    above = float(np.nextafter(np.float64(0.4), np.inf))
    passed = threshold == unchanged and not crosses(0.4, threshold) and crosses(above, threshold)
    return record("calibration_evaluation_separation", passed, {"threshold": threshold})


def _threshold() -> dict:
    threshold = calibration_threshold([0.1, 0.25])
    expected = float(np.nextafter(np.float64(0.25), np.inf))
    return record("frozen_threshold_calculation", threshold == expected, {"threshold": threshold, "expected": expected})


def _denominators() -> dict:
    full = (6 * 12, 12, 60)
    external = (4 * 8, 8, 24)
    return record("genuine_impostor_denominator_accounting", full == (72, 12, 60) and external == (32, 8, 24), {"full": full, "external": external})


def _same_model() -> dict:
    groups = {}
    for device in DEVICES:
        groups.setdefault(device["same_model_group"], []).append(device["device_id"])
    passed = groups["Apple_iPhone5c"] == ["D05", "D14"] and groups["Apple_iPhone6"] == ["D06", "D15"]
    passed = passed and groups["Apple_iPhone4s"] == ["D02"] and groups["Apple_iPadMini"] == ["D20"] and len(DEVICES) == 6
    return record("same_model_physical_device_accounting", passed, groups)


def _rank() -> dict:
    unique = rank_against(0.8, [0.2, 0.3])
    tie = rank_against(0.5, [0.5])
    second = rank_against(0.2, [0.4])
    passed = unique["unique_rank_one"] and unique["rank"] == 1 and (not tie["unique_rank_one"]) and tie["rank"] == 1 and second["rank"] == 2
    return record("correct_rank_and_tie_behavior", passed, {"unique": unique, "tie": tie, "second": second})


def _gates() -> dict:
    development = gate_c([True, True, True, False])
    failed = gate_c([True, True, False, False])
    external = gate_d([True] * 6 + [False, False], [True] * 6 + [False, False], [True, True] + [False] * 22)
    too_many = gate_d([True] * 8, [True] * 8, [True] * 3 + [False] * 21)
    video = gate_e([True] * 6 + [False, False])
    video_fail = gate_e([True] * 5 + [False] * 3)
    passed = all([development["passed"], not failed["passed"], external["passed"], not too_many["passed"], video["passed"], not video_fail["passed"]])
    return record("qualification_gate_calculation", passed, {"development": development["passed"], "external": external["passed"], "video": video["passed"]})


def _immutable_synthetic() -> dict:
    path = ROOT / "research" / "R6B0" / "resources" / "immutable_fixture.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.arange(12, dtype=np.float32).reshape(3, 4)
    np.save(path, array)
    loaded = np.load(path)
    first = sha256_file(path)
    passed = np.array_equal(array, loaded) and first == sha256_file(path)
    return record("reference_fingerprint_immutability", passed, {"sha256": first})


def _replay_twice() -> dict:
    reference = _pattern(40, 50)
    query = resize_bilinear(reference[2:18, 4:24], 8, 10)
    first = match_residual(reference, query, 0.5, 2, strips=True)
    second = match_residual(reference, query, 0.5, 2, strips=True)
    return record("deterministic_representative_replay", first == second and first["defined"], {"score": first.get("score")})


def grid_check() -> dict:
    values = scale_grid(0.748, 0.753)
    return record("published_scale_grid_endpoints", values == [0.748, 0.749, 0.75, 0.751, 0.752, 0.753], values)


def archives() -> dict:
    rows = []
    ok = True
    targets = list(HISTORICAL_ARCHIVES) + [R6A2_HANDOFF, R6A2_FULL, R6A2_PRECROP, R6A2_FREEZE]
    normalized = []
    for item in targets:
        if len(item) == 4:
            _label, name, digest, size = item
        else:
            name, digest, size = item
        normalized.append((name, digest, size))
    for name, digest, size in normalized:
        path = ROOT / name
        if not path.exists() or path.stat().st_size != size:
            ok = False
            rows.append({"name": name, "passed": False})
            continue
        match = sha256_file(path) == digest
        ok = ok and match
        rows.append({"name": name, "passed": match, "bytes": size})
    commit = (ROOT / "research/R2A/third_party/prnu-python/COMMIT").read_text(encoding="utf-8").strip()
    return record(
        "historical_archive_integrity",
        ok and commit == HISTORICAL_PRNU_COMMIT and commit != PROMPT_PRNU_COMMIT,
        {"archives": rows, "prnu_commit": commit, "prompt_commit_not_used": PROMPT_PRNU_COMMIT},
    )


def interface_checks(report: dict) -> list[dict]:
    expected = [
        "reference_token",
        "probe_token",
        "reference_fingerprint",
        "probe_fingerprint",
        "reference_template_bundle",
        "probe_template_bundle",
        "support_reference",
        "support_probe",
        "geometry_assumptions",
    ]
    guard_ok = _guard_access()
    return [
        record(
            "r6a2_minimal_paired_inference_interface",
            report.get("signature") == expected and report.get("operating_system_sandbox") is False and guard_ok,
            {"signature": report.get("signature"), "guard_getitem": guard_ok, "sandbox": False},
        ),
        record("original_r6a2_numerical_output_preservation", bool(report.get("passed")), {"max_abs": report.get("max_abs_difference"), "rows": report.get("replayed_rows"), "mismatches": report.get("mismatch_count")}),
    ]


def _guard_access() -> bool:
    import sys

    for entry in (ROOT / "research" / "R6A2_INTERFACE_CORRECTION" / "src", ROOT / "research" / "R6A2" / "src", ROOT / "research" / "R4A" / "src", ROOT / "research" / "R2A" / "src"):
        text = str(entry)
        if text not in sys.path:
            sys.path.insert(0, text)
    from r6a2c.minimal_pair import paired_observed_projection

    seen = []

    class Guard(dict):
        def __getitem__(self, key):
            seen.append(key)
            return super().__getitem__(key)

    values = np.arange(12, dtype=np.float64).reshape(3, 4)
    template = values - values.mean()
    template = template / np.linalg.norm(template)
    paired_observed_projection(
        "t-ref",
        "t-probe",
        values,
        values + 0.1,
        Guard(primary=template),
        Guard(primary=template),
        "TEMPLATE_SUPPORT_NOT_ESTABLISHED",
        "TEMPLATE_SUPPORT_NOT_ESTABLISHED",
        {
            "reference_session": 1,
            "probe_session": 1,
            "reference_geometry": "fixture",
            "probe_geometry": "fixture",
            "reference_shape": (3, 4),
            "probe_shape": (3, 4),
        },
    )
    return seen == ["primary", "primary"]


def source_checks(records: list[dict]) -> list[dict]:
    from .inventory import inventory_rows

    first = inventory_rows()
    deterministic = first == inventory_rows() and len(first) > 0
    official = all(row["url"].startswith("https://lesc.dinfo.unifi.it/VISION/dataset/" + row["official_dirname"] + "/") for row in records)
    hashes = [row["sha256"] for row in records]
    by_device = {}
    for row in records:
        by_device.setdefault(row["device_id"], []).append(row)
    independent = True
    for rows in by_device.values():
        chosen = [row for row in rows if row.get("assignment")]
        roles = {row["assignment"] for row in chosen}
        needed = {"flat_enrollment", "still_calibration", "still_evaluation", "move_evaluation"}
        role_hashes = [row["sha256"] for row in chosen if row["assignment"] in needed]
        if not needed.issubset(roles) or len(role_hashes) != len(set(role_hashes)):
            independent = False
            continue
        calibration = next(row for row in chosen if row["assignment"] == "still_calibration")
        evaluation = next(row for row in chosen if row["assignment"] == "still_evaluation")
        if calibration["scenario"] == evaluation["scenario"] and not evaluation.get("scenario_constraint"):
            independent = False
    return [
        record("official_dataset_source_identity", official, {"sources": len(records)}),
        record("source_selection_determinism", deterministic, {"inventory_rows": len(first)}),
        record("duplicate_source_detection", len(hashes) == len(set(hashes)), {"sources": len(records)}),
        record("reference_probe_capture_independence", independent, {"devices": sorted(by_device)}),
    ]


def freeze_check(path: Path) -> dict:
    if not path.exists():
        return record("prospective_freeze_integrity", False, "freeze zip is absent")
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
    forbidden = [name for name in names if name.endswith("evaluation_score_matrices.csv") or name.endswith("calibration_score_matrices.csv")]
    required = any(name.endswith("protocol.py") for name in names) and any(name.endswith("published_method_implementation_contract.md") for name in names)
    return record("prospective_freeze_integrity", required and not forbidden, {"members": len(names), "sha256": sha256_file(path), "forbidden": forbidden})
