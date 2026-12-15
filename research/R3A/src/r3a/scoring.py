"""Fingerprint matching, factorial contrasts, qualification, and mechanism measurements."""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

from .common import ARRAYS, FINGERPRINTS, RESULTS, log, read_csv, write_csv
from .rules import (
    CONDITION_REPRESENTATION,
    CONDITIONS,
    FACTORIAL,
    FRAME_POSITIONS,
    HEIGHT,
    KEEP_FRAMES,
    QUALIFY_PCE,
    THRESHOLDS,
    WIDTH,
    ordered_devices,
    ordered_probes,
)


def score_all() -> None:
    from r2b.analysis import complete_rank, factorial, qualifies
    from r2b.common import frame_bytes

    selection = read_csv(RESULTS / "registered_source_selection.csv")
    by_recording = {row["recording_id"]: row for row in selection}
    by_device = {}
    for row in selection:
        by_device.setdefault(row["device_key"], {})[row["role"]] = row
    encoded = read_csv(RESULTS / "encoder_manifest.csv")
    bitstream = {(row["recording_id"], row["profile_id"]): row["bitstream_sha256"] for row in encoded}
    devices = ordered_devices()
    probes = ordered_probes()
    eval_devices = set(ordered_devices("evaluation"))
    eval_probes = set(ordered_probes("evaluation"))
    banks = {
        "primary": _load_bank("primary", "ref192", "probe96", devices, probes),
        "secondary": _load_bank("secondary", "ref96", "probe48", devices, probes),
    }
    primary_rows = []
    secondary_rows = []
    stored = {}
    for aggregation, target in (("primary", primary_rows), ("secondary", secondary_rows)):
        log(f"score {aggregation}")
        for condition in CONDITIONS:
            ref_rep, probe_rep = CONDITION_REPRESENTATION[condition]
            for ref in devices:
                for probe in probes:
                    scored = _score(banks[aggregation]["ref"][(ref, ref_rep)], banks[aggregation]["probe"][(probe, probe_rep)])
                    identity = _identity(by_device[ref], by_recording[probe], condition, aggregation, bitstream)
                    row = {**identity, **scored}
                    target.append(row)
                    stored[(aggregation, condition, ref, probe)] = scored
    _save_matrices(devices, probes, stored)
    write_csv(RESULTS / "primary_fingerprint_scores.csv", primary_rows)
    write_csv(RESULTS / "secondary_aggregation_scores.csv", secondary_rows)
    contrasts = _contrasts(stored, by_device, by_recording, bitstream, factorial)
    write_csv(RESULTS / "decoder_factorial_contrasts.csv", contrasts)
    same_model_rows = [row for row in primary_rows if row["same_model_impostor"] is True]
    write_csv(RESULTS / "same_model_impostor_results.csv", same_model_rows)
    qualification, transitions = _decisions(stored, devices, probes, eval_devices, eval_probes, by_recording, by_device, bitstream, complete_rank, qualifies)
    write_csv(RESULTS / "baseline_qualification.csv", qualification)
    write_csv(RESULTS / "decision_transition_results.csv", transitions)
    write_csv(RESULTS / "diagnostic_threshold_crossings.csv", _crossings(stored, devices, probes, eval_devices, eval_probes))
    write_csv(RESULTS / "device_level_summary.csv", _device_summary(contrasts, qualification))
    write_csv(RESULTS / "probe_level_summary.csv", _probe_summary(qualification, transitions))
    write_csv(RESULTS / "secondary_frame_scores.csv", _frame_scores(by_device, by_recording, devices, probes, bitstream))
    _mechanism(by_recording, frame_bytes)
    log("scores written")


def _load_bank(folder: str, ref_suffix: str, probe_suffix: str, devices: list[str], probes: list[str]) -> dict:
    from .rules import REPRESENTATIONS

    loaded = {"ref": {}, "probe": {}}
    root = FINGERPRINTS / folder
    for device in devices:
        for rep in REPRESENTATIONS:
            loaded["ref"][(device, rep)] = np.load(root / f"{device}_{rep}_{ref_suffix}.npy")
    for probe in probes:
        for rep in REPRESENTATIONS:
            loaded["probe"][(probe, rep)] = np.load(root / f"{probe}_{rep}_{probe_suffix}.npy")
    return loaded


def _score(left: np.ndarray, right: np.ndarray) -> dict:
    from r2b.analysis import score_pair

    row = score_pair(left, right, with_upstream=True)
    return {
        "ncc": row["ncc"],
        "pce_fixed": row["pce_fixed"],
        "pce_peak": row["pce_peak"],
        "pce_upstream": row["pce_upstream"],
        "shift_y": row["shift_y"],
        "shift_x": row["shift_x"],
        "norm_reference": row["energy_left"],
        "norm_probe": row["energy_right"],
    }


def _identity(ref_row_map, probe, condition, aggregation, bitstream) -> dict:
    ref_device = ref_row_map["R1"]["device_key"]
    genuine = ref_device == probe["device_key"]
    same_model = ref_row_map["R1"]["model_id"] == probe["model_id"]
    return {
        "aggregation": aggregation,
        "condition": condition,
        "reference_device": ref_device,
        "reference_model": ref_row_map["R1"]["model_id"],
        "reference_cohort": ref_row_map["R1"]["cohort"],
        "enrollment_r1": ref_row_map["R1"]["recording_id"],
        "enrollment_r2": ref_row_map["R2"]["recording_id"],
        "probe_recording": probe["recording_id"],
        "probe_device": probe["device_key"],
        "probe_model": probe["model_id"],
        "probe_cohort": probe["cohort"],
        "probe_role": probe["role"],
        "genuine": genuine,
        "same_model": same_model,
        "different_model": not same_model,
        "same_model_impostor": same_model and not genuine,
        "relation": "genuine" if genuine else ("same_model_impostor" if same_model else "different_model_impostor"),
        "e1_reference_bitstream_sha256": bitstream[(ref_row_map["R1"]["recording_id"], "E1-Q18-D0")] + "+" + bitstream[(ref_row_map["R2"]["recording_id"], "E1-Q18-D0")],
        "e1_probe_bitstream_sha256": bitstream[(probe["recording_id"], "E1-Q18-D0")],
        "e0_probe_bitstream_sha256": bitstream[(probe["recording_id"], "E0-Q18")],
    }


def _save_matrices(devices, probes, stored) -> None:
    metrics = ("ncc", "pce_fixed", "pce_peak", "pce_upstream")
    payload = {
        "devices": np.array(devices),
        "probes": np.array(probes),
        "conditions": np.array(CONDITIONS),
    }
    for aggregation in ("primary", "secondary"):
        for condition in CONDITIONS:
            for metric in metrics:
                array = np.full((len(devices), len(probes)), np.nan, dtype=np.float64)
                for i, ref in enumerate(devices):
                    for j, probe in enumerate(probes):
                        value = stored[(aggregation, condition, ref, probe)][metric]
                        if value is not None:
                            array[i, j] = float(value)
                payload[f"{aggregation}_{condition}_{metric}"] = array
    np.savez_compressed(RESULTS / "complete_score_matrices.npz", **payload)


def _contrasts(stored, by_device, by_recording, bitstream, factorial) -> list[dict]:
    rows = []
    devices = ordered_devices()
    probes = ordered_probes()
    metrics = ("ncc", "pce_fixed", "pce_peak", "pce_upstream")
    for aggregation in ("primary", "secondary"):
        for ref in devices:
            for probe in probes:
                identity = _identity(by_device[ref], by_recording[probe], "factorial", aggregation, bitstream)
                row = identity
                defined = True
                for metric in metrics:
                    values = {name: stored[(aggregation, name, ref, probe)][metric] for name in FACTORIAL}
                    result = factorial(values["BB"], values["GB"], values["BG"], values["GG"])
                    row[f"{metric}_BB"] = values["BB"]
                    row[f"{metric}_GB"] = values["GB"]
                    row[f"{metric}_BG"] = values["BG"]
                    row[f"{metric}_GG"] = values["GG"]
                    row[f"{metric}_bg_minus_bb"] = result["bg_minus_bb"]
                    row[f"{metric}_gb_minus_bb"] = result["gb_minus_bb"]
                    row[f"{metric}_gg_minus_bb"] = result["gg_minus_bb"]
                    row[f"{metric}_interaction"] = result["interaction"]
                    defined = defined and result["defined"]
                row["contrast_defined"] = defined
                rows.append(row)
    return rows


def _decisions(stored, devices, probes, eval_devices, eval_probes, by_recording, by_device, bitstream, complete_rank, qualifies):
    qualification = []
    transitions = []
    specs = (
        ("full_including_development", devices, probes),
        ("evaluation_only", [device for device in devices if device in eval_devices], [probe for probe in probes if probe in eval_probes]),
    )
    for matrix_name, refs, probe_ids in specs:
        for aggregation in ("primary", "secondary"):
            for metric in ("pce_fixed", "pce_peak"):
                for probe in probe_ids:
                    probe_row = by_recording[probe]
                    for condition in ("NN", "BB", "GG"):
                        genuine_ref = probe_row["device_key"]
                        genuine = stored[(aggregation, condition, genuine_ref, probe)][metric]
                        impostor_refs = [ref for ref in refs if ref != genuine_ref]
                        impostors = [stored[(aggregation, condition, ref, probe)][metric] for ref in impostor_refs]
                        rank = complete_rank(genuine, impostors)
                        qualified = qualifies(rank)
                        top_ref, top_value, top_same = _top_competitor(stored, aggregation, condition, metric, probe, impostor_refs, by_recording)
                        qualification.append({
                            "matrix": matrix_name,
                            "aggregation": aggregation,
                            "metric": metric,
                            "condition": condition,
                            "probe_recording": probe,
                            "probe_device": genuine_ref,
                            "probe_model": probe_row["model_id"],
                            "probe_cohort": probe_row["cohort"],
                            "genuine_score": rank["genuine_score"],
                            "max_impostor": rank["max_impostor"],
                            "margin": rank["margin"],
                            "rank": rank["rank"],
                            "ranked_first": rank["ranked_first"],
                            "tie": rank["tie"],
                            "defined": rank["defined"],
                            "complete": rank["complete"],
                            "qualified": qualified,
                            "reference_count": len(refs),
                            "impostor_count": len(impostor_refs),
                            "top_impostor_device": top_ref,
                            "top_impostor_score": top_value,
                            "top_impostor_same_model": top_same,
                            "held_out_evaluation": matrix_name == "evaluation_only",
                        })
                    transitions.extend(_transition_rows(
                        stored, aggregation, metric, probe, refs, by_recording, by_device, bitstream,
                        complete_rank, qualifies, matrix_name,
                    ))
    return qualification, transitions


def _transition_rows(stored, aggregation, metric, probe, refs, by_recording, by_device, bitstream, complete_rank, qualifies, matrix_name):
    rows = []
    probe_row = by_recording[probe]
    genuine_ref = probe_row["device_key"]
    impostor_refs = [ref for ref in refs if ref != genuine_ref]
    out = []
    for label in ("BB", "GG"):
        genuine = stored[(aggregation, label, genuine_ref, probe)][metric]
        impostors = [stored[(aggregation, label, ref, probe)][metric] for ref in impostor_refs]
        rank = complete_rank(genuine, impostors)
        out.append((label, rank, qualifies(rank)))
    bb_label, bb_rank, bb_ok = out[0]
    gg_label, gg_rank, gg_ok = out[1]
    competitor, competitor_score, competitor_same = _competitor_overtake(
        stored, aggregation, "GG", metric, probe, genuine_ref, impostor_refs, by_recording, gg_rank["genuine_score"],
    )
    overtakes = competitor is not None
    witness = bool(bb_ok and bb_rank["ranked_first"] and overtakes)
    rows.append({
        "matrix": matrix_name,
        "aggregation": aggregation,
        "metric": metric,
        "probe_recording": probe,
        "probe_device": genuine_ref,
        "probe_model": probe_row["model_id"],
        "probe_cohort": probe_row["cohort"],
        "bb_qualified": bb_ok,
        "gg_qualified": gg_ok,
        "bb_ranked_first": bb_rank["ranked_first"],
        "gg_ranked_first": gg_rank["ranked_first"],
        "bb_tie": bb_rank["tie"],
        "gg_tie": gg_rank["tie"],
        "bb_rank": bb_rank["rank"],
        "gg_rank": gg_rank["rank"],
        "bb_genuine": bb_rank["genuine_score"],
        "gg_genuine": gg_rank["genuine_score"],
        "bb_margin": bb_rank["margin"],
        "gg_margin": gg_rank["margin"],
        "margin_change": None if bb_rank["margin"] is None or gg_rank["margin"] is None else gg_rank["margin"] - bb_rank["margin"],
        "rank_change": None if bb_rank["rank"] is None or gg_rank["rank"] is None else gg_rank["rank"] - bb_rank["rank"],
        "strict_degradation_witness": witness,
        "gg_preserves_qualified_decision": bool(bb_ok and gg_ok and gg_rank["ranked_first"]),
        "competitor_device": competitor or "",
        "competitor_score": competitor_score,
        "competitor_same_model": competitor_same,
        "same_e1_bitstream_identities": True,
        "e1_probe_bitstream_sha256": bitstream[(probe, "E1-Q18-D0")],
        "e1_reference_bitstream_sha256": bitstream[(by_device[genuine_ref]["R1"]["recording_id"], "E1-Q18-D0")] + "+" + bitstream[(by_device[genuine_ref]["R2"]["recording_id"], "E1-Q18-D0")],
        "held_out_evaluation": matrix_name == "evaluation_only",
        "condition_pair": f"{bb_label}_vs_{gg_label}",
    })
    return rows


def _top_competitor(stored, aggregation, condition, metric, probe, impostor_refs, by_recording):
    best_ref = None
    best_value = None
    for ref in impostor_refs:
        value = stored[(aggregation, condition, ref, probe)][metric]
        if value is None:
            continue
        if best_value is None or value > best_value:
            best_value = value
            best_ref = ref
    if best_ref is None:
        return "", None, ""
    return best_ref, best_value, by_recording[probe]["model_id"] == ref_model(best_ref)


def _competitor_overtake(stored, aggregation, condition, metric, probe, genuine_ref, impostor_refs, by_recording, genuine):
    if genuine is None:
        return None, None, ""
    best_ref = None
    best_value = None
    for ref in impostor_refs:
        value = stored[(aggregation, condition, ref, probe)][metric]
        if value is None:
            continue
        if value >= genuine and (best_value is None or value > best_value):
            best_value = value
            best_ref = ref
    if best_ref is None:
        return None, None, ""
    return best_ref, best_value, by_recording[probe]["model_id"] == ref_model(best_ref)


def ref_model(device: str) -> str:
    return device.split("_")[0]


def _crossings(stored, devices, probes, eval_devices, eval_probes) -> list[dict]:
    rows = []
    groups = {
        "full_including_development": (devices, probes),
        "evaluation_only": ([device for device in devices if device in eval_devices], [probe for probe in probes if probe in eval_probes]),
    }
    for matrix_name, (refs, probe_ids) in groups.items():
        for aggregation in ("primary", "secondary"):
            for condition in CONDITIONS:
                for metric in ("pce_fixed", "pce_peak", "pce_upstream"):
                    values = []
                    for ref in refs:
                        for probe in probe_ids:
                            if _device_of_probe(probe) == ref:
                                continue
                            values.append(stored[(aggregation, condition, ref, probe)][metric])
                    finite = [float(value) for value in values if value is not None]
                    row = {
                        "matrix": matrix_name,
                        "aggregation": aggregation,
                        "condition": condition,
                        "metric": metric,
                        "different_device_cells": len(values),
                        "defined_cells": len(finite),
                        "diagnostic_only": True,
                        "not_calibrated_false_positive_rate": True,
                    }
                    for threshold in THRESHOLDS:
                        row[f"count_ge_{threshold}"] = sum(value >= threshold for value in finite)
                    rows.append(row)
    return rows


def _device_of_probe(probe: str) -> str:
    model, device, _role = probe.split("_")
    return f"{model}_{device}"


def _device_summary(contrasts, qualification) -> list[dict]:
    rows = []
    grouped = defaultdict(list)
    for row in contrasts:
        if row["aggregation"] != "primary":
            continue
        grouped[(row["reference_device"], row["relation"], row["probe_cohort"])].append(row)
    for (device, relation, cohort), items in sorted(grouped.items()):
        values = [item["pce_fixed_gg_minus_bb"] for item in items]
        median, iqr, count = _median_iqr(values)
        rows.append({
            "reference_device": device,
            "reference_model": ref_model(device),
            "relation": relation,
            "probe_cohort": cohort,
            "cells": count,
            "primary_fixed_pce_gg_minus_bb_median": median,
            "primary_fixed_pce_gg_minus_bb_iqr": iqr,
            "primary_fixed_pce_bg_minus_bb_median": _median_iqr([item["pce_fixed_bg_minus_bb"] for item in items])[0],
            "primary_fixed_pce_gb_minus_bb_median": _median_iqr([item["pce_fixed_gb_minus_bb"] for item in items])[0],
            "primary_ncc_gg_minus_bb_median": _median_iqr([item["ncc_gg_minus_bb"] for item in items])[0],
        })
    return rows


def _probe_summary(qualification, transitions) -> list[dict]:
    rows = []
    wanted = [row for row in qualification if row["aggregation"] == "primary" and row["metric"] == "pce_fixed"]
    trans = {(row["matrix"], row["probe_recording"]): row for row in transitions if row["aggregation"] == "primary" and row["metric"] == "pce_fixed"}
    probes = sorted({row["probe_recording"] for row in wanted})
    for probe in probes:
        for matrix in ("evaluation_only", "full_including_development"):
            subset = [row for row in wanted if row["probe_recording"] == probe and row["matrix"] == matrix]
            if not subset:
                continue
            by_condition = {row["condition"]: row for row in subset}
            transition = trans.get((matrix, probe), {})
            base = subset[0]
            rows.append({
                "probe_recording": probe,
                "probe_device": base["probe_device"],
                "probe_model": base["probe_model"],
                "probe_cohort": base["probe_cohort"],
                "matrix": matrix,
                "nn_qualified": by_condition["NN"]["qualified"],
                "bb_qualified": by_condition["BB"]["qualified"],
                "gg_qualified": by_condition["GG"]["qualified"],
                "nn_genuine_fixed_pce": by_condition["NN"]["genuine_score"],
                "bb_genuine_fixed_pce": by_condition["BB"]["genuine_score"],
                "gg_genuine_fixed_pce": by_condition["GG"]["genuine_score"],
                "nn_margin": by_condition["NN"]["margin"],
                "bb_margin": by_condition["BB"]["margin"],
                "gg_margin": by_condition["GG"]["margin"],
                "strict_degradation_witness": transition.get("strict_degradation_witness", ""),
                "gg_preserves_qualified_decision": transition.get("gg_preserves_qualified_decision", ""),
            })
    return rows


def _frame_scores(by_device, by_recording, devices, probes, bitstream) -> list[dict]:
    rows = []
    fingerprints = {}
    for probe in probes:
        arrays = {rep: np.load(ARRAYS / "w2" / f"{probe}_{rep}.npy", mmap_mode="r") for rep in ("N", "B", "G", "E0")}
        for condition in CONDITIONS:
            ref_rep, probe_rep = CONDITION_REPRESENTATION[condition]
            for ref in devices:
                key = (ref, ref_rep)
                if key not in fingerprints:
                    fingerprints[key] = np.load(FINGERPRINTS / "primary" / f"{ref}_{ref_rep}_ref192.npy")
                fingerprint = fingerprints[key]
                for position in FRAME_POSITIONS:
                    scored = _score(fingerprint, np.array(arrays[probe_rep][position], copy=True))
                    rows.append({
                        **_identity(by_device[ref], by_recording[probe], condition, "frame", bitstream),
                        "local_frame": position,
                        "native_frame": 16 + position,
                        **scored,
                    })
    return rows


def _mechanism(by_recording, frame_bytes) -> None:
    seeds = defaultdict(list)
    with (RESULTS / "effective_seed_manifest.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["profile_id"] == "E1-Q18-D0":
                seeds[row["recording_id"]].append(row)
    for key in seeds:
        seeds[key].sort(key=lambda item: item["index"])
    sequence_rows = []
    recordings = list(by_recording)
    size = frame_bytes(WIDTH, HEIGHT)
    y_size = WIDTH * HEIGHT
    for recording in recordings:
        off = ARRAYS / "decoded" / f"{recording}_E1-Q18-D0_off.yuv"
        on = ARRAYS / "decoded" / f"{recording}_E1-Q18-D0_on.yuv"
        w_off = np.load(ARRAYS / "w2" / f"{recording}_B.npy", mmap_mode="r")
        w_on = np.load(ARRAYS / "w2" / f"{recording}_G.npy", mmap_mode="r")
        grain_energy = []
        delta_energy = []
        with off.open("rb") as off_handle, on.open("rb") as on_handle:
            for index in range(KEEP_FRAMES):
                off_handle.seek(index * size)
                on_handle.seek(index * size)
                grain = np.frombuffer(on_handle.read(y_size), dtype=np.uint8).astype(np.float64) - np.frombuffer(off_handle.read(y_size), dtype=np.uint8).astype(np.float64)
                grain_energy.append(float(np.mean(np.square(grain))))
                delta = np.array(w_on[index], dtype=np.float64) - np.array(w_off[index], dtype=np.float64)
                delta_energy.append(float(np.mean(np.square(delta))))
        seed_rows = seeds[recording]
        seed_values = [row["seed"] for row in seed_rows]
        changes = sum(seed_values[index] != seed_values[index - 1] for index in range(1, len(seed_values)))
        sequence_rows.append({
            "recording_id": recording,
            "model_id": by_recording[recording]["model_id"],
            "device_id": by_recording[recording]["device_id"],
            "device_key": by_recording[recording]["device_key"],
            "cohort": by_recording[recording]["cohort"],
            "role": by_recording[recording]["role"],
            "grain_mean_square_luma": float(np.mean(grain_energy)),
            "residual_change_mean_square": float(np.mean(delta_energy)),
            "grain_present_frames": sum(int(row["film_grain_present"]) != 0 for row in seed_rows),
            "seed_changes": changes,
            "first_seed": seed_values[0] if seed_values else "",
            "seed_sequence_sha256": __import__("hashlib").sha256(",".join(map(str, seed_values)).encode()).hexdigest(),
            "temporal_grain_ms_16": float(np.mean(grain_energy[:16])),
            "temporal_grain_ms_32": float(np.mean(grain_energy[:32])),
            "temporal_grain_ms_64": float(np.mean(grain_energy[:64])),
            "temporal_grain_ms_96": float(np.mean(grain_energy)),
            "frames": KEEP_FRAMES,
        })
    write_csv(RESULTS / "grain_mechanism_results.csv", sequence_rows)
    pair_rows = []
    eval_ids = [row["recording_id"] for row in sequence_rows if row["cohort"] == "evaluation"]
    for left_index, left in enumerate(eval_ids):
        for right in eval_ids[left_index + 1:]:
            if by_recording[left]["role"] != by_recording[right]["role"]:
                continue
            pair_rows.extend(_pair_mechanism(left, right, by_recording, seeds, size, y_size, ncc))
    write_csv(RESULTS / "residual_change_results.csv", pair_rows)


def _pair_mechanism(left, right, by_recording, seeds, size, y_size, ncc) -> list[dict]:
    rows = []
    left_seeds = [row["seed"] for row in seeds[left]]
    right_seeds = [row["seed"] for row in seeds[right]]
    same_model = by_recording[left]["model_id"] == by_recording[right]["model_id"]
    sequence_equal = left_seeds == right_seeds
    grain_sum = [None, None]
    delta_sum = [None, None]
    w_left_b = np.load(ARRAYS / "w2" / f"{left}_B.npy", mmap_mode="r")
    w_left_g = np.load(ARRAYS / "w2" / f"{left}_G.npy", mmap_mode="r")
    w_right_b = np.load(ARRAYS / "w2" / f"{right}_B.npy", mmap_mode="r")
    w_right_g = np.load(ARRAYS / "w2" / f"{right}_G.npy", mmap_mode="r")
    off_l = (ARRAYS / "decoded" / f"{left}_E1-Q18-D0_off.yuv").open("rb")
    on_l = (ARRAYS / "decoded" / f"{left}_E1-Q18-D0_on.yuv").open("rb")
    off_r = (ARRAYS / "decoded" / f"{right}_E1-Q18-D0_off.yuv").open("rb")
    on_r = (ARRAYS / "decoded" / f"{right}_E1-Q18-D0_on.yuv").open("rb")
    try:
        for index in range(KEEP_FRAMES):
            grains = []
            deltas = []
            for side, off_handle, on_handle, w_b, w_g in (
                (0, off_l, on_l, w_left_b, w_left_g),
                (1, off_r, on_r, w_right_b, w_right_g),
            ):
                off_handle.seek(index * size)
                on_handle.seek(index * size)
                grain = np.frombuffer(on_handle.read(y_size), dtype=np.uint8).astype(np.float64) - np.frombuffer(off_handle.read(y_size), dtype=np.uint8).astype(np.float64)
                delta = np.array(w_g[index], dtype=np.float64) - np.array(w_b[index], dtype=np.float64)
                if grain_sum[side] is None:
                    grain_sum[side] = grain.copy()
                    delta_sum[side] = delta.copy()
                else:
                    grain_sum[side] += grain
                    delta_sum[side] += delta
                grains.append(grain)
                deltas.append(delta)
            if index in FRAME_POSITIONS:
                rows.append(_pair_row(left, right, by_recording, same_model, sequence_equal, index, left_seeds[index] == right_seeds[index], ncc(grains[0], grains[1]), ncc(deltas[0], deltas[1])))
        rows.append(_pair_row(
            left, right, by_recording, same_model, sequence_equal, "aggregate", sequence_equal,
            ncc(grain_sum[0] / KEEP_FRAMES, grain_sum[1] / KEEP_FRAMES),
            ncc(delta_sum[0] / KEEP_FRAMES, delta_sum[1] / KEEP_FRAMES),
        ))
    finally:
        for handle in (off_l, on_l, off_r, on_r):
            handle.close()
    return rows


def _pair_row(left, right, by_recording, same_model, sequence_equal, position, seed_equal, grain_ncc, delta_ncc) -> dict:
    return {
        "left_recording": left,
        "right_recording": right,
        "role": by_recording[left]["role"],
        "left_model": by_recording[left]["model_id"],
        "right_model": by_recording[right]["model_id"],
        "left_device": by_recording[left]["device_key"],
        "right_device": by_recording[right]["device_key"],
        "same_model": same_model,
        "different_model": not same_model,
        "position": position,
        "seed_equal": seed_equal,
        "seed_sequence_equal": sequence_equal,
        "grain_ncc": grain_ncc,
        "residual_change_ncc": delta_ncc,
        "cohort": "evaluation",
        "zero_variance_reported_as_zero": False,
    }


def ncc(left, right):
    from pce_scores import zero_lag_ncc

    return zero_lag_ncc(left, right)


def _median_iqr(values):
    usable = []
    for value in values:
        if value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(number):
            usable.append(number)
    if not usable:
        return None, None, 0
    array = np.array(usable, dtype=np.float64)
    return float(np.median(array)), float(np.percentile(array, 75) - np.percentile(array, 25)), int(array.size)
