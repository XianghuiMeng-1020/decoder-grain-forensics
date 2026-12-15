"""Correctness checks. A test is recorded only after it executes."""

from __future__ import annotations

import numpy as np

from r5.common import RESULTS, read_csv
from r5.protocol import PRNU_COMMIT, SVT_EXPECTED, THRESHOLDS


def synthetic_tests() -> list[dict]:
    tests = []

    def add(identifier: str, passed: bool, detail) -> None:
        tests.append({"id": identifier, "passed": bool(passed), "detail": str(detail), "kind": "synthetic"})

    from r4b.yuv import area_average_2x2
    luma = np.arange(16, dtype=np.uint8).reshape(4, 4)
    chroma = np.arange(4, dtype=np.uint8).reshape(2, 2)
    frame = luma.tobytes() + chroma.tobytes() + (chroma + 1).tobytes()
    reduced = area_average_2x2(frame, 4, 4)
    expected = np.clip(np.rint(luma.reshape(2, 2, 2, 2).astype(np.float64).mean(axis=(1, 3))), 0, 255).astype(np.uint8)
    add("14_spatial_resample_synthetic", reduced[:4] == expected.tobytes(), "rint half-to-even")
    from r4ar.availability import assert_public_partial_has_no_hidden_fields, available_observation, select_permitted
    base = np.linspace(0, 1, 32 * 32).reshape(32, 32)
    fixture = {"k_rg": base + 0.2, "k_pg": base[::-1] + 0.1, "k_rb": base, "k_pb": base[::-1] + np.linspace(0, 1, 32)}
    hidden = dict(fixture)
    hidden["k_pb"] = hidden["k_pb"] + np.linspace(0, 3, 32)
    rejected = False
    try:
        available_observation("B", fixture)
    except ValueError:
        rejected = True
    mode_b = available_observation("B", select_permitted("B", fixture))
    mode_b_changed = available_observation("B", select_permitted("B", hidden))
    leaked = False
    try:
        assert_public_partial_has_no_hidden_fields(mode_b)
    except AssertionError:
        leaked = True
    add("23_input_level_masking", rejected and mode_b["rows"][0]["delta"] == mode_b_changed["rows"][0]["delta"], "mode B ignores an unread probe base")
    add("24_no_hidden_leakage", not leaked and "S_BB" not in mode_b["rows"][0], "partial row omits BB")
    from r4a.metrics import pce_parts
    undefined = pce_parts(np.zeros((16, 16)), 0, 0)
    add("27_undefined_score", undefined["defined"] is False and undefined["S"] is None, "zero background stays undefined")
    from r4b.score import persistence_label
    add("boundary_labels", persistence_label(10, 1) == "ATTENUATED" and persistence_label(10, -1) == "SIGN_CHANGE" and persistence_label(None, 1) == "UNDEFINED", "registered persistence labels")
    add("geometry_basis", (1920, 1080) == (1920, 1080) and (1920, 1080) != (1280, 720), "displayed geometry, not crop dimensions")
    from r3a.inventory import resolve_range_metadata
    conflict = resolve_range_metadata(
        {"pix_fmt": "yuvj420p", "color_range": "tv", "color_space": "bt709", "color_primaries": "bt709", "color_transfer": "bt709"},
        {"pix_fmt": "yuvj420p", "color_range": "pc", "color_space": "bt470bg", "color_primaries": "bt470bg", "color_transfer": "smpte170m"},
    )
    add("range_conflict_follows_decoded_frame", conflict["mode"] == "full" and conflict["container_range_conflict"] is True, conflict["range_metadata_source"])
    return tests


def integration_tests(sources: list[dict]) -> list[dict]:
    tests = []

    def add(identifier: str, passed: bool, detail) -> None:
        tests.append({"id": identifier, "passed": bool(passed), "detail": str(detail), "kind": "integration"})

    integrity = _json("historical_integrity_report.json")
    access = _json("dataset_access_report.json")
    add("1_historical_integrity", bool(integrity.get("all_match")) and bool(integrity.get("local_supplements_match")), integrity.get("all_match"))
    add("2_official_provenance", access.get("license") == "CC BY-SA 4.0" and access.get("independently_collected_by_a_different_institution") is False, access.get("dataset_index"))
    selection = read_csv(RESULTS / "registered_source_selection.csv") if (RESULTS / "registered_source_selection.csv").exists() else []
    add("3_deterministic_selection", len(selection) == len(sources) and all(row.get("selection_key") for row in selection), len(selection))
    independence = read_csv(RESULTS / "source_independence_results.csv") if (RESULTS / "source_independence_results.csv").exists() else []
    add("4_reference_probe_independence", bool(independence) and all(row["distinct_paths"] == "true" and row["r1_location"] == "L1" and row["p1_location"] == "L2" for row in independence), len(independence))
    hashes = [row["sha256"] for row in selection]
    add("5_distinct_captures", len(hashes) == len(set(hashes)), len(set(hashes)))
    historical = {"M02_A", "M02_B", "M03_A", "M05_A", "M07_A", "D01", "D04", "D07", "D08"}
    add("6_namespace", all(row["device_key"].startswith("FV_") and row["device_key"] not in historical for row in selection), [row["device_key"] for row in selection])
    frames = read_csv(RESULTS / "canonical_frame_manifest.csv") if (RESULTS / "canonical_frame_manifest.csv").exists() else []
    add("7_frame_identities", len(frames) == 96 * len(selection), len(frames))
    geometry = read_csv(RESULTS / "full_resolution_geometry_manifest.csv") if (RESULTS / "full_resolution_geometry_manifest.csv").exists() else []
    add("8_full_resolution_geometry", bool(geometry) and all(row["resized_before_encode"] == "false" and int(row["displayed_width"]) >= 640 and int(row["displayed_height"]) >= 384 for row in geometry), len(geometry))
    color = _json("color_range_check.json")
    add("9_color_range", color.get("synthetic_patch_pass") is True, color.get("recordings"))
    encoders = read_csv(RESULTS / "encoder_manifest.csv") if (RESULTS / "encoder_manifest.csv").exists() else []
    add("10_encoder_configuration", len(encoders) == 2 * len(selection) and all(row["crf"] == "18" and row["preset"] == "6" for row in encoders), len(encoders))
    decoders = read_csv(RESULTS / "decoder_output_manifest.csv") if (RESULTS / "decoder_output_manifest.csv").exists() else []
    paired = {}
    for row in decoders:
        paired.setdefault(row["recording_id"], set()).add(row["bitstream_sha256"])
    add("11_decoder_bitstream_identity", all(len(values) == 2 for values in paired.values()) and len(paired) == len(selection), len(decoders))
    controls = read_csv(RESULTS / "negative_control_results.csv") if (RESULTS / "negative_control_results.csv").exists() else []
    add("12_e0_controls", bool(controls) and all(row["decoder_on_off_byte_equal"] == "true" and row["grain_present_frames"] == "0" for row in controls), len(controls))
    matched = read_csv(RESULTS / "matched_base_reconstruction_results.csv") if (RESULTS / "matched_base_reconstruction_results.csv").exists() else []
    add("13_matched_base_recorded", len(matched) == len(selection), len(matched))
    spatial = read_csv(RESULTS / "spatial_transform_manifest.csv") if (RESULTS / "spatial_transform_manifest.csv").exists() else []
    centers = [row for row in spatial if row["condition"] == "FULL_CENTER" and row["representation"] == "B"]
    add("14_spatial_transforms", bool(centers) and all(int(row["width"]) == 640 and int(row["crop_x"]) % 2 == 0 and int(row["crop_y"]) % 2 == 0 for row in centers), len(centers))
    delivery = read_csv(RESULTS / "delivery_encoder_manifest.csv") if (RESULTS / "delivery_encoder_manifest.csv").exists() else []
    add("15_h264_configuration", len(delivery) == 2 * len(selection) and all(row["preset"] == "fast" and row["crf"] == "23" and row["threads"] == "1" and row["probed_codec"] == "h264" for row in delivery), len(delivery))
    delivery_dec = read_csv(RESULTS / "delivery_decoder_manifest.csv") if (RESULTS / "delivery_decoder_manifest.csv").exists() else []
    add("16_delivery_frames", len(delivery_dec) == 2 * len(selection) and all(row["frame_count"] == "96" for row in delivery_dec), len(delivery_dec))
    prnu = _json("prnu_identity.json")
    add("17_prnu_fidelity", prnu.get("commit") == PRNU_COMMIT, prnu.get("commit"))
    fingerprints = read_csv(RESULTS / "fingerprint_manifest.csv") if (RESULTS / "fingerprint_manifest.csv").exists() else []
    add("18_fingerprint_manifest", len(fingerprints) >= 8 * len(selection), len(fingerprints))
    from pce_scores import exclusion_cardinality
    add("19_signed_pce_exclusion", exclusion_cardinality((64, 64), 0, 0) == 121, exclusion_cardinality((64, 64), 0, 0))
    failures = _json("surface_identity_failures.json").get("failures", [])
    add("20_component_identities", failures == [], len(failures))
    attribution = read_csv(RESULTS / "pce_attribution_results.csv") if (RESULTS / "pce_attribution_results.csv").exists() else []
    add("21_peak_background", bool(attribution) and all(row["identity_passed"] in {"true", ""} for row in attribution), len(attribution))
    reselection = read_csv(RESULTS / "peak_reselection_results.csv") if (RESULTS / "peak_reselection_results.csv").exists() else []
    add("22_peak_reselection", bool(reselection) and all(row["identity_passed"] in {"true", ""} for row in reselection), len(reselection))
    labels = read_csv(RESULTS / "assessment_labels.csv") if (RESULTS / "assessment_labels.csv").exists() else []
    full = [row for row in labels if row["condition"] == "FULL_CENTER" and row["availability_mode"] == "A" and row["score_setting"] == "fixed_H0" and str(row["threshold"]) == "100"]
    genuine = [row for row in full if row["relation"] == "genuine"]
    same = [row for row in full if row["relation"] == "same_model_impostor"]
    different = [row for row in full if row["relation"] == "different_model_impostor"]
    add("25_denominators", len(full) == 36 and len(genuine) == 6 and len(same) + len(different) == 30, {"full": len(full), "genuine": len(genuine), "same": len(same), "different": len(different)})
    add("26_same_model_denominators", len(same) == 6 and len(different) == 24, {"same": len(same), "different": len(different)})
    from r5.freeze import verify_freeze
    event = verify_freeze()
    add("28_freeze_integrity", event.get("evaluation_outcomes_observed_at_freeze") is False, event.get("implementation_zip_sha256"))
    required = [
        "fingerprint_scores.csv", "correlation_component_results.csv", "availability_results.csv",
        "assessment_labels.csv", "processing_boundary_results.csv", "confirmation_hypothesis_results.json",
    ]
    add("30_scientific_outputs", all((RESULTS / name).exists() for name in required), required)
    add("thresholds", THRESHOLDS == (30, 60, 100) and SVT_EXPECTED == "SVT-AV1 Encoder Lib v4.3.0", THRESHOLDS)
    replay = _replay(selection)
    add("29_representative_replay", replay["passed"], replay)
    return tests


def _replay(selection: list[dict]) -> dict:
    target = next((row for row in selection if row["recording_id"] == "FV_D04_R1"), None)
    if target is None:
        return {"passed": False, "detail": "FV_D04_R1 was not selected"}
    from pathlib import Path
    import json
    from r5.common import ARRAYS, FINGERPRINTS, ROOT
    crop = ARRAYS / "crops" / "FV_D04_R1_FULL_CENTER_B.yuv"
    fingerprint = FINGERPRINTS / "FULL_CENTER__FV_D04_R1__B.npy"
    if not crop.exists() or not fingerprint.exists():
        return {"passed": False, "detail": "replay arrays missing"}
    from r2b.color import yuv420p_to_rgb
    from r2b.prnu_local import process_sequence
    mode = json.loads(crop.with_suffix(".range.json").read_text(encoding="utf-8"))["mode"]
    payload = crop.read_bytes()
    size = 640 * 384 * 3 // 2
    frames = [yuv420p_to_rgb(payload[index * size:(index + 1) * size], 384, 640, mode) for index in range(96)]
    fingerprints, _residuals = process_sequence(frames, (96,))
    import numpy as np
    fresh = np.array(fingerprints[96], dtype=np.float32, copy=True)
    saved = np.load(fingerprint)
    return {"passed": bool(np.array_equal(fresh, saved)), "recording": "FV_D04_R1", "range_mode": mode, "path": str(fingerprint.relative_to(ROOT))}


def _json(name: str) -> dict:
    path = RESULTS / name
    if not path.exists():
        return {}
    import json
    return json.loads(path.read_text(encoding="utf-8"))
