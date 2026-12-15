"""Synthetic and integration checks. A test is recorded only after it runs."""

from __future__ import annotations

import numpy as np

from r4b.common import RESULTS, ROOT, read_csv
from r4b.protocol import ATOL, EVALUATION_DEVICES, KEEP_FRAMES, SVT_EXPECTED, THRESHOLDS
from r4b.yuv import area_average_2x2


def synthetic_tests() -> list[dict]:
    tests = []

    def add(identifier: str, passed: bool, detail) -> None:
        tests.append({"id": identifier, "passed": bool(passed), "detail": detail, "kind": "synthetic"})

    from r4b.admin import historical_boolean_comparison_is_defective, unchanged_flag

    add("3_boolean_status", historical_boolean_comparison_is_defective() and unchanged_flag(True) and unchanged_flag("true") and not unchanged_flag(False) and not unchanged_flag("false"), "True and the string true are unchanged")
    payload = bytes([1, 2, 3, 4]) + bytes([0]) + bytes([8])
    # 2x2 luma, 1x1 chroma planes. Construct a valid 2x2 frame instead.
    luma = np.arange(16, dtype=np.uint8).reshape(4, 4)
    chroma = np.arange(4, dtype=np.uint8).reshape(2, 2)
    frame = luma.tobytes() + chroma.tobytes() + (chroma + 1).tobytes()
    reduced = area_average_2x2(frame, 4, 4)
    expected_luma = np.clip(np.rint(luma.reshape(2, 2, 2, 2).astype(np.float64).mean(axis=(1, 3))), 0, 255).astype(np.uint8)
    add("17_deterministic_resampling", reduced[:4] == expected_luma.tobytes() and area_average_2x2(frame, 4, 4) == reduced, "rint half-to-even 2x2 mean")
    from r4ar.availability import available_observation, select_permitted

    rng = np.random.default_rng(12)
    base = rng.normal(size=(32, 32))
    fixture = {
        "k_rg": base + 0.2,
        "k_pg": base[::-1] + 0.1,
        "k_rb": base,
        "k_pb": base[::-1] + np.linspace(0, 1, 32),
    }
    hidden = dict(fixture)
    hidden["k_pb"] = hidden["k_pb"] + np.linspace(0, 3, 32)
    mode_b = available_observation("B", select_permitted("B", fixture))
    mode_b_changed = available_observation("B", select_permitted("B", hidden))
    rejected = False
    try:
        available_observation("B", fixture)
    except ValueError:
        rejected = True
    add("25_input_level_masking", rejected and mode_b["rows"][0]["delta"] == mode_b_changed["rows"][0]["delta"], "mode B rejects and ignores an unread probe base")
    from r4ar.availability import assert_public_partial_has_no_hidden_fields

    leaked = False
    try:
        assert_public_partial_has_no_hidden_fields(mode_b)
    except AssertionError:
        leaked = True
    add("26_no_hidden_leakage", not leaked and "S_BB" not in mode_b["rows"][0], "public partial row omits BB")
    from r4a.metrics import pce_parts

    flat = np.zeros((16, 16))
    undefined = pce_parts(flat, 0, 0)
    add("28_undefined_score", undefined["defined"] is False and undefined["S"] is None, "zero background stays undefined")
    from r4b.score import persistence_label

    add("persistence_rule", persistence_label(10, 1) == "ATTENUATED" and persistence_label(10, -1) == "SIGN_CHANGE" and persistence_label(10, 0.0) == "ZERO_DELIVERY_DELTA" and persistence_label(None, 1) == "UNDEFINED", "pre-registered delivery labels")
    return tests


def integration_tests() -> list[dict]:
    tests = []

    def add(identifier: str, passed: bool, detail) -> None:
        tests.append({"id": identifier, "passed": bool(passed), "detail": str(detail), "kind": "integration"})

    integrity = _json("historical_integrity_report.json")
    admin = _json("administrative_reconciliation.json")
    add("1_historical_archive_identity", bool(integrity.get("all_match")), integrity.get("all_match"))
    add(
        "2_administrative_provenance",
        admin.get("continue_to_r4b") is True and admin.get("r4a_summary", {}).get("shared_value_differences") == 0 and not admin.get("scientific_tables", {}).get("mismatches"),
        admin.get("r4a_summary", {}).get("only_in_workspace"),
    )
    sources = read_csv(RESULTS / "registered_source_manifest.csv")
    add("4_native_source_identity", len(sources) == 16 and all(_hash_ok(row) for row in sources), len(sources))
    roles = {}
    for row in sources:
        roles.setdefault(row["device_key"], set()).add(row["role"])
    add("5_enrollment_probe_independence", len(roles) == 8 and all(value == {"R1", "P1"} for value in roles.values()), sorted(roles))
    frames = read_csv(RESULTS / "canonical_frame_manifest.csv")
    add("6_frame_identities", sum(row["match"] == "true" for row in frames) == 16 * KEEP_FRAMES, len(frames))
    geometry = read_csv(RESULTS / "full_resolution_geometry_manifest.csv")
    expected = {row["recording_id"]: (row["displayed_width"], row["displayed_height"]) for row in geometry}
    add("7_full_resolution_geometry", all(expected[row["recording_id"]] == ("1080", "1920") if row["model_id"] == "M05" else expected[row["recording_id"]] == ("1920", "1080") for row in sources), "displayed sizes")
    equivalence = read_csv(RESULTS / "historical_crop_equivalence.csv")
    add("8_historical_crop_byte_equivalence", all(row["whole_file_byte_equal"] == "true" and row["matching_frames"] == "96" for row in equivalence), len(equivalence))
    color = _json("color_range_check.json")
    add("9_color_range", color.get("synthetic_patch_pass") is True and all(row["range_mode"] in {"full", "limited"} for row in sources), "range modes")
    add("10_no_resize_before_encode", all(row["resized_before_encode"] == "false" for row in geometry), "resized false")
    encoder = read_csv(RESULTS / "av1_encoder_manifest.csv")
    add("11_encoder_profile", len(encoder) == 32 and all(row["crf"] == "18" and row["preset"] == "6" and SVT_EXPECTED in row["svt_version_line"] for row in encoder), len(encoder))
    decoded = read_csv(RESULTS / "av1_decoder_output_manifest.csv")
    add("12_decoder_output_identity", len(decoded) == 32 and all(row["frame_count"] == "96" for row in decoded), len(decoded))
    controls = read_csv(RESULTS / "negative_control_results.csv")
    add("13_e0_negative_controls", all(row["decoder_on_off_byte_equal"] == "true" and row["grain_present_frames"] == "0" and row["profile_id"] == "E0-Q18" for row in controls), len(controls))
    matched = read_csv(RESULTS / "matched_base_reconstruction_results.csv")
    add("14_matched_base_recorded", len(matched) == 16 and all("byte_equal" in row for row in matched), len(matched))
    grain = np.load(ROOT / "research" / "R4B" / "arrays" / "grain" / "M02_A_R1_FULL_CENTER.npy")
    add("15_signed_decoder_difference", float(np.min(grain)) < 0 and float(np.max(grain)) > 0, {"min": float(np.min(grain)), "max": float(np.max(grain))})
    spatial = read_csv(RESULTS / "spatial_transform_manifest.csv")
    center = [row for row in spatial if row.get("condition") == "FULL_CENTER" and row.get("representation") == "B"]
    add("16_crop_coordinates", len(center) == 16 and all(_crop_matches(row, geometry) for row in center), len(center))
    delivery = read_csv(RESULTS / "delivery_encoder_manifest.csv")
    add("18_h264_valid", len(delivery) == 32 and all(row["probed_codec"] == "h264" for row in delivery), len(delivery))
    add("19_matched_delivery_configuration", all(row["preset"] == "fast" and row["crf"] == "23" and row["threads"] == "1" for row in delivery), "shared settings")
    delivered = read_csv(RESULTS / "delivery_decoder_manifest.csv")
    add("20_delivery_frame_identity", len(delivered) == 32 and all(row["frame_count"] == "96" for row in delivered), len(delivered))
    prnu = _json("prnu_identity.json")
    add("21_prnu_fidelity", prnu.get("commit") == "91e1585a39287e26f9e770b71cf9124c35d9248d" and prnu.get("wavelet") == "db4", prnu.get("commit"))
    failures = _json("surface_identity_failures.json").get("failures", [])
    add("22_cfea_surface_identity", failures == [], len(failures))
    attribution = read_csv(RESULTS / "pce_attribution_results.csv")
    add("23_peak_background_identity", all(row["identity_passed"] in {"true", ""} for row in attribution), len(attribution))
    reselection = read_csv(RESULTS / "peak_reselection_results.csv")
    add("24_peak_reselection", all(row["identity_passed"] in {"true", ""} for row in reselection), len(reselection))
    availability = read_csv(RESULTS / "availability_results.csv")
    factorial = [row for row in availability if row["condition"] == "FULL_CENTER" and row["availability_mode"] == "A" and row["score_setting"] == "fixed_H0"]
    genuine = [row for row in factorial if row["genuine"] == "true"]
    different = [row for row in factorial if row["genuine"] == "false"]
    evaluation = [row for row in factorial if row["matrix_scope"] == "evaluation_only"]
    add("27_denominators", len(factorial) == 64 and len(genuine) == 8 and len(different) == 56 and len(evaluation) == 36 and sum(row["genuine"] == "true" for row in evaluation) == 6 and sum(row["same_model_impostor"] == "true" for row in evaluation) == 6, {"full": len(factorial), "eval": len(evaluation)})
    from r4b.freeze import verify_freeze

    event = verify_freeze()
    add("29_freeze_integrity", event["evaluation_outcomes_observed_at_freeze"] is False, event["implementation_zip_sha256"])
    add("30_representative_replay", _replay_one(), "M02_A_R1 FULL_CENTER B")
    add("thresholds_registered", THRESHOLDS == (30, 60, 100), THRESHOLDS)
    return tests


def _json(name: str) -> dict:
    import json

    path = RESULTS / name
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _hash_ok(row: dict) -> bool:
    from r4b.common import sha256_file
    from pathlib import Path

    return sha256_file(Path(row["local_path"])) == row["source_sha256"]


def _crop_matches(row: dict, geometry: list[dict]) -> bool:
    match = next(item for item in geometry if item["recording_id"] == row["recording_id"])
    return row["crop_x"] == match["crop_x"] and row["crop_y"] == match["crop_y"] and row["width"] == "640"


def _replay_one() -> bool:
    from r2b.color import yuv420p_to_rgb
    from r2b.prnu_local import process_sequence

    source = ROOT / "research" / "R4B" / "arrays" / "crops" / "M02_A_R1_FULL_CENTER_B.yuv"
    expected = ROOT / "research" / "R4B" / "fingerprints" / "FULL_CENTER__M02_A_R1__B.npy"
    if not source.exists() or not expected.exists():
        return False
    size = 640 * 384 * 3 // 2
    payload = source.read_bytes()
    frames = [yuv420p_to_rgb(payload[index * size:(index + 1) * size], 384, 640, "limited") for index in range(KEEP_FRAMES)]
    fingerprints, _residuals = process_sequence(frames, (KEEP_FRAMES,))
    actual = np.array(fingerprints[KEEP_FRAMES], dtype=np.float32)
    stored = np.load(expected)
    return bool(np.array_equal(actual, stored))
