"""Assemble the registered tables from checkpointed cells. This does not rescore."""

from __future__ import annotations

from collections import defaultdict

from r6b0.gates import crosses, descriptive_auc, rank_against
from r6b0.protocol import DEVICES

from .common import (
    DEVICE_ORDER,
    EXTERNAL,
    MANIFESTS,
    RESULTS,
    TAU_N,
    read_csv,
    write_csv,
    write_json,
)
from .witnesses import classify_transition, individually_qualified

MODELS = {device["device_id"]: device["model"] for device in DEVICES}
FULL = set(DEVICE_ORDER)
EXTERNAL_SET = set(EXTERNAL)


def _float(value):
    if value in (None, ""):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:
        return None
    return number


def _groups(rows: list[dict]) -> dict:
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["probe_device"], row["assignment"])].append(row)
    return grouped


def _subset(rows: list[dict], probes: set, references: set) -> list[dict]:
    return [row for row in rows if row["probe_device"] in probes and row["reference_device"] in references]


def _metrics(rows: list[dict], threshold) -> dict:
    grouped = _groups(rows)
    unique = genuine_hits = impostor_hits = 0
    genuine_scores = []
    impostor_scores = []
    defined_genuine = defined_impostor = 0
    for items in grouped.values():
        genuine = next(row for row in items if row["reference_device"] == row["probe_device"])
        impostors = [row for row in items if row["reference_device"] != row["probe_device"]]
        score = _float(genuine.get("score"))
        others = [_float(row.get("score")) for row in impostors]
        if genuine.get("defined") in (True, "true") and score is not None:
            defined_genuine += 1
            genuine_scores.append(score)
            finite_others = [value for value in others if value is not None]
            ranked = rank_against(score, finite_others)
            unique += int(ranked["unique_rank_one"])
            genuine_hits += int(crosses(score, threshold))
        for row, value in zip(impostors, others):
            if row.get("defined") in (True, "true") and value is not None:
                defined_impostor += 1
                impostor_scores.append(value)
                impostor_hits += int(crosses(value, threshold))
    return {
        "probes": len(grouped),
        "unique": unique,
        "genuine_hits": genuine_hits,
        "impostor_hits": impostor_hits,
        "defined_genuine": defined_genuine,
        "defined_impostor": defined_impostor,
        "impostor_denominator": len(impostor_scores),
        "auc": descriptive_auc(genuine_scores, impostor_scores),
    }


def write_media_tables(checkpoints: list[dict]) -> None:
    equivalence = []
    frames = []
    encodes = []
    decodes = []
    matched = []
    controls = []
    grain = []
    for checkpoint in checkpoints:
        for frame in checkpoint["frames"]:
            equivalence.append({
                "recording_id": checkpoint["recording_id"],
                "device_id": checkpoint["device_id"],
                "role": checkpoint["role"],
                "frame_index": frame["frame_index"],
                "byte_identical": frame["byte_identical"],
                "max_abs": frame["max_abs"],
                "mean_abs": frame["mean_abs"],
                "historical_sha256": frame["historical_sha256"],
                "canonical_sha256": frame["canonical_sha256"],
                "saved_historical_rgb_identical": frame["saved_historical_rgb_identical"],
            })
            frames.append({
                "recording_id": checkpoint["recording_id"],
                "frame_index": frame["frame_index"],
                "pts_time": frame["pts_time"],
                "pict_type": frame["pict_type"],
                "yuv_sha256": frame["yuv_sha256"],
                "display_width": checkpoint["display_width"],
                "display_height": checkpoint["display_height"],
                "range_name": checkpoint["range_name"],
                "playback_fps": checkpoint["playback_fps"],
                "playback_rate_is_capture_rate": False,
                "source_frame_index": frame["frame_index"],
            })
        encodes.extend(checkpoint["encodes"])
        decodes.extend(checkpoint["decodes"])
        matched.extend(checkpoint["matched_base"])
        grain.extend(checkpoint["grain"])
        for decoded in checkpoint["decodes"]:
            if not str(decoded["profile"]).startswith("E0"):
                continue
            controls.append({
                "recording_id": decoded["recording_id"],
                "quality": decoded["quality"],
                "profile": decoded["profile"],
                "byte_equal": decoded["grain_off_equals_grain_on"],
                "max_abs": decoded["max_abs"],
                "sum_square": decoded["sum_square"],
                "grain_present_frames": decoded["grain_present_frames"],
                "pass": decoded["grain_off_equals_grain_on"] and decoded["max_abs"] == 0 and decoded["sum_square"] == 0 and decoded["grain_present_frames"] == 0,
            })
    write_csv(RESULTS / "native_canonical_equivalence.csv", equivalence)
    write_csv(RESULTS / "canonical_frame_manifest.csv", frames)
    write_csv(RESULTS / "encoder_manifest.csv", encodes)
    write_csv(RESULTS / "decoder_output_manifest.csv", decodes)
    write_csv(RESULTS / "matched_base_reconstruction_results.csv", matched)
    write_csv(RESULTS / "negative_control_results.csv", controls)
    with (RESULTS / "effective_grain_metadata.jsonl").open("w", encoding="utf-8") as handle:
        import json
        for row in grain:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def _candidate_rows(items: list[dict], allowed: set) -> tuple[dict | None, list[dict]]:
    chosen = [row for row in items if row["reference_device"] in allowed]
    genuine = next((row for row in chosen if row["reference_device"] == row["probe_device"]), None)
    impostors = [row for row in chosen if row["reference_device"] != row["probe_device"]]
    return genuine, impostors


def write_score_tables(cells: list[dict], native_rows: list[dict], hypotheses: list[dict], thresholds: dict) -> dict:
    evaluation = [row for row in cells if row["phase"] == "evaluation"]
    calibration = [row for row in cells if row["phase"] == "calibration"]
    write_csv(RESULTS / "evaluation_score_matrices.csv", native_rows + evaluation)
    write_csv(RESULTS / "calibration_score_matrices.csv", calibration)
    write_csv(RESULTS / "cache_identity_manifest.csv", [
        {
            "quality": row["quality"],
            "representation": row["representation"],
            "phase": row["phase"],
            "reference_device": row["reference_device"],
            "probe_device": row["probe_device"],
            "assignment": row["assignment"],
            "bitstream_sha256": row.get("bitstream_sha256"),
            "decoder_mode": row.get("decoder_mode"),
            "cache_identity": row.get("cache_identity"),
            "origin": row.get("origin"),
        }
        for row in cells
    ])
    qualification = []
    individual = []
    transitions = []
    strict = []
    effects = []
    same_model = []
    device_rows = []
    native_to_base = []
    for quality in ("Q18", "Q10"):
        selected_b = [row for row in evaluation if row["quality"] == quality and row["representation"] == "B"]
        for track, threshold in (("N", TAU_N), ("B", thresholds.get(quality, {}).get("tau_B"))):
            counted = _metrics(_subset(selected_b, EXTERNAL_SET, EXTERNAL_SET), threshold)
            qualification.append({
                "quality": quality,
                "candidate_set": "external",
                "track": track,
                "threshold": threshold,
                "unique": counted["unique"],
                "unique_denominator": counted["defined_genuine"],
                "genuine_hits": counted["genuine_hits"],
                "genuine_denominator": counted["defined_genuine"],
                "impostor_hits": counted["impostor_hits"],
                "impostor_denominator": counted["impostor_denominator"],
                "auc": counted["auc"],
                "required_unique": 6,
                "required_genuine": 6,
                "maximum_impostor_crossings": 2,
                "state": _gate_state(counted),
            })
        base_rows = selected_b
        grain_rows = [row for row in evaluation if row["quality"] == quality and row["representation"] == "G"]
        grain_lookup = {(row["reference_device"], row["probe_device"], row["assignment"]): row for row in grain_rows}
        for row in base_rows:
            other = grain_lookup.get((row["reference_device"], row["probe_device"], row["assignment"]))
            effects.append({
                "quality": quality,
                "reference_device": row["reference_device"],
                "probe_device": row["probe_device"],
                "assignment": row["assignment"],
                "relation": row["relation"],
                "score_b": row.get("score"),
                "score_g": None if other is None else other.get("score"),
                "delta_g_minus_b": None if other is None or _float(row.get("score")) is None or _float(other.get("score")) is None else _float(other.get("score")) - _float(row.get("score")),
                "same_bitstream": True,
            })
            if row["relation"] == "same_model_impostor":
                same_model.append(effects[-1])
        for track, threshold in (("N", TAU_N), ("B", thresholds.get(quality, {}).get("tau_B"))):
            if threshold is None:
                continue
            for candidate_name, probes, references, expected_impostors in (
                ("external", EXTERNAL_SET, EXTERNAL_SET, 3),
                ("full", FULL, FULL, 5),
            ):
                grouped_b = _groups(_subset(base_rows, probes, references))
                grouped_g = _groups(_subset(grain_rows, probes, references))
                gate_failed = _gate_state(_metrics(_subset(base_rows, EXTERNAL_SET, EXTERNAL_SET), threshold)) == "FAIL"
                for key, items in grouped_b.items():
                    genuine_b, impostors_b = _candidate_rows(items, references)
                    genuine_g, impostors_g = _candidate_rows(grouped_g.get(key, []), references)
                    if genuine_b is None or genuine_g is None or len(impostors_b) != expected_impostors or len(impostors_g) != expected_impostors:
                        individual.append({"quality": quality, "track": track, "candidate_set": candidate_name, "probe_device": key[0], "assignment": key[1], "qualified": False, "reason": "incomplete"})
                        continue
                    order = [row["reference_device"] for row in impostors_b]
                    impostor_g_aligned = []
                    for reference_id in order:
                        match = next(row for row in impostors_g if row["reference_device"] == reference_id)
                        impostor_g_aligned.append(match)
                    classified = classify_transition(
                        _float(genuine_b.get("score")),
                        _float(genuine_g.get("score")),
                        [_float(row.get("score")) for row in impostors_b],
                        [_float(row.get("score")) for row in impostor_g_aligned],
                        threshold,
                        expected_impostors,
                    )
                    individual.append({
                        "quality": quality,
                        "track": track,
                        "candidate_set": candidate_name,
                        "probe_device": key[0],
                        "probe_model": MODELS.get(key[0]),
                        "assignment": key[1],
                        "qualified": classified["b_qualified"],
                        "g_qualified": classified["g_qualified"],
                        "b_rank": classified["b_rank"],
                        "g_rank": classified["g_rank"],
                        "b_margin": classified["b_margin"],
                        "g_margin": classified["g_margin"],
                        "threshold": threshold,
                    })
                    types = [event["type"] for event in classified["events"]]
                    transitions.append({**individual[-1], "event_types": "".join(types), "case_level": gate_failed and any(event["type"] in {"A", "B", "C"} for event in classified["events"])})
                    for event in classified["events"]:
                        if event["type"] in {"A", "B", "C"}:
                            strict.append({
                                "quality": quality,
                                "track": track,
                                "candidate_set": candidate_name,
                                "probe_device": key[0],
                                "assignment": key[1],
                                "type": event["type"],
                                "name": event["name"],
                                "impostor_index": event.get("impostor_index", ""),
                                "case_level": gate_failed,
                                "workflow_qualified": not gate_failed,
                            })
                    device_rows.append({
                        "quality": quality,
                        "track": track,
                        "candidate_set": candidate_name,
                        "device_id": key[0],
                        "model": MODELS.get(key[0]),
                        "assignment": key[1],
                        "genuine_b": genuine_b.get("score"),
                        "genuine_g": genuine_g.get("score"),
                        "qualified_b": classified["b_qualified"],
                        "event_types": "".join(types),
                    })
        native_lookup = {(row["probe_device"], row["assignment"]): row for row in native_rows if row.get("genuine") in (True, "true")}
        for key, genuine_b in {(row["probe_device"], row["assignment"]): row for row in base_rows if row["reference_device"] == row["probe_device"]}.items():
            native = native_lookup.get(key)
            native_to_base.append({
                "quality": quality,
                "probe_device": key[0],
                "assignment": key[1],
                "native_score": None if native is None else native.get("score"),
                "base_score": genuine_b.get("score"),
                "delta_base_minus_native": None if native is None or _float(native.get("score")) is None or _float(genuine_b.get("score")) is None else _float(genuine_b.get("score")) - _float(native.get("score")),
                "native_best_frame": None if native is None else native.get("frame_index") or native.get("best_frame"),
                "base_best_frame": genuine_b.get("frame_index"),
            })
    write_csv(RESULTS / "encoded_workflow_qualification.csv", qualification)
    write_csv(RESULTS / "individual_baseline_qualification.csv", individual)
    write_csv(RESULTS / "decision_transition_results.csv", transitions)
    write_csv(RESULTS / "strict_decision_witnesses.csv", strict)
    write_csv(RESULTS / "same_bitstream_decoder_effects.csv", effects)
    write_csv(RESULTS / "same_model_impostor_results.csv", same_model)
    write_csv(RESULTS / "device_level_summary.csv", device_rows)
    write_csv(RESULTS / "native_to_base_evidence_results.csv", native_to_base)
    write_csv(RESULTS / "fixed_hypothesis_score_results.csv", hypotheses)
    write_csv(RESULTS / "search_reselection_results.csv", hypotheses)
    write_json(MANIFESTS / "calibration_threshold_manifest.json", {"tau_N": TAU_N, "tau_B": thresholds, "population_error_rate": False})
    return {"qualification": qualification, "strict": strict, "hypotheses": hypotheses}


def _gate_state(counted: dict) -> str:
    if counted["defined_genuine"] != 8 or counted["impostor_denominator"] != 24:
        return "NOT_ESTABLISHED"
    passed = counted["unique"] >= 6 and counted["genuine_hits"] >= 6 and counted["impostor_hits"] <= 2
    return "PASS" if passed else "FAIL"


def load_native_w2(root) -> list[dict]:
    evaluation = read_csv(root / "research/R6B0R3/results/evaluation_score_matrices.csv")
    rows = []
    for row in evaluation:
        if row["workflow"] != "W2" or row["frame_bank"] != "primary_nine" or row["candidate_set"] != "":
            continue
        rows.append({
            "quality": "native",
            "representation": "N",
            "phase": "evaluation",
            "assignment": row["assignment"],
            "reference_device": row["reference_device"],
            "probe_device": row["probe_device"],
            "relation": row["relation"],
            "genuine": row["genuine"] == "true",
            "score": _float(row["score"]),
            "defined": row["defined"] == "true",
            "frame_index": row["best_frame"],
            "block_index": row["best_block"],
            "scale": row["best_scale"],
            "y": row["best_y"],
            "x": row["best_x"],
            "evaluated_locations": row["search_space"],
            "origin": "historical_r6b0r3",
            "threshold": TAU_N,
        })
    return rows
