"""Seed schedules, cross-device matrices, and temporal aggregation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from common import (
    CATEGORIES,
    CONDITIONS,
    DEVICES,
    ENCODERS,
    PAIRS,
    PREFIXES,
    R1B,
    historical_linear,
    log,
    recurrence,
    stream_id,
    write_csv,
    write_json,
)
from metrics import correlation, covariance, highpass, signed_grain, support

RESULTS = R1B / "results"
MATRIX_DIR = RESULTS / "matrices"
SUPPORT_H = 224
SUPPORT_W = 304
PIXELS = SUPPORT_H * SUPPORT_W


def self_check() -> None:
    values = recurrence(16)
    expected = [7391 + 3381 * index for index in range(16)]
    if values != expected:
        raise RuntimeError("recurrence diverges from the historical 16-frame formula")
    if any(seed == 0 for seed in recurrence(64)):
        raise RuntimeError("unexpected zero seed inside the first 64 recurrence values")
    base = np.array([0, 255], dtype=np.uint8)
    rendered = np.array([1, 254], dtype=np.uint8)
    if signed_grain(base, rendered).tolist() != [1, -1]:
        raise RuntimeError("signed subtraction failed")
    if correlation(np.zeros(8), np.arange(8, dtype=np.float64)) is not None:
        raise RuntimeError("zero-variance correlation was not undefined")
    generator = np.random.default_rng(12)
    left = generator.integers(0, 256, size=(240, 320), dtype=np.uint8)
    right = generator.integers(0, 256, size=(240, 320), dtype=np.uint8)
    grain = right.astype(np.int16) - left.astype(np.int16)
    identity = np.max(np.abs(highpass(right) - highpass(left) - highpass(grain)))
    if identity > 1e-8:
        raise RuntimeError(f"high-pass identity error {identity}")
    samples = generator.normal(size=(4, PIXELS))
    other = generator.normal(size=(3, PIXELS))
    centered_a = samples - samples.mean(axis=1, keepdims=True)
    centered_b = other - other.mean(axis=1, keepdims=True)
    corr, cov = corr_cov(centered_a, centered_b)
    direct_corr = correlation(samples[1].reshape(SUPPORT_H, SUPPORT_W), other[2].reshape(SUPPORT_H, SUPPORT_W))
    direct_cov = covariance(samples[1], other[2])
    if abs(corr[1, 2] - direct_corr) > 1e-10 or abs(cov[1, 2] - direct_cov) > 1e-10:
        raise RuntimeError("vectorized metric disagrees with the direct metric")
    count = 5
    series_a = generator.normal(size=(count, 128))
    series_b = generator.normal(size=(count, 128))
    series_a = series_a - series_a.mean(axis=1, keepdims=True)
    series_b = series_b - series_b.mean(axis=1, keepdims=True)
    decomposition = temporal_decomposition(series_a, series_b, np.arange(count), np.arange(count) + 1, np.ones(count, dtype=bool), np.ones(count, dtype=bool))
    if decomposition["identity_error"] > 1e-10:
        raise RuntimeError("temporal covariance identity failed")
    present = np.array([True, True, False])
    seeds = np.array([7, 8, -1])
    fake = np.array([[1.0, np.nan], [0.2, -0.4], [np.nan, np.nan]])
    # The category helper is checked on a square synthetic case below.
    square_present = np.array([True, True])
    square_seeds = np.array([4, 5])
    square_index = np.array([0, 1])
    square = np.array([[0.5, 0.1], [np.nan, -0.2]])
    masks = category_masks(square_present, square_present, square_seeds, square_seeds, square_index, square_index, square)
    if int(masks["same_position_equal_seed"].sum()) != 2 or int(masks["different_position_equal_seed"].sum()) != 0:
        raise RuntimeError("category assignment failed")
    if int(masks["same_position_unequal_seed"].sum()) != 0 or int(masks["different_position_unequal_seed"].sum()) != 1:
        raise RuntimeError("unequal-seed category assignment failed")
    del present, seeds, fake
    log("SELF_CHECK passed")


def corr_cov(left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pixels = left.shape[1]
    covariance_matrix = (left @ right.T) / pixels
    left_scale = np.sqrt(np.mean(left * left, axis=1))
    right_scale = np.sqrt(np.mean(right * right, axis=1))
    denominator = left_scale[:, None] * right_scale[None, :]
    correlation_matrix = np.full(covariance_matrix.shape, np.nan, dtype=np.float64)
    np.divide(covariance_matrix, denominator, out=correlation_matrix, where=denominator > 0)
    return correlation_matrix, covariance_matrix


def category_masks(present_a, present_b, seed_a, seed_b, index_a, index_b, correlation_matrix):
    both = present_a[:, None] & present_b[None, :]
    valid = both & np.isfinite(correlation_matrix)
    same = index_a[:, None] == index_b[None, :]
    equal = (seed_a[:, None] == seed_b[None, :]) & both
    return {
        "same_position_equal_seed": valid & same & equal,
        "same_position_unequal_seed": valid & same & ~equal,
        "different_position_equal_seed": valid & ~same & equal,
        "different_position_unequal_seed": valid & ~same & ~equal,
        "both_grain": both,
        "valid": valid,
    }


def temporal_decomposition(left, right, seed_a, seed_b, present_a, present_b) -> dict:
    count = left.shape[0]
    if right.shape[0] != count:
        raise RuntimeError("temporal decomposition requires equal prefix lengths")
    covariance_matrix, _ = corr_cov(left, right) if False else ((left @ right.T) / left.shape[1], None)
    total = float(covariance_matrix.sum() / count ** 2)
    matched = float(np.trace(covariance_matrix) / count ** 2)
    mean_left = left.mean(axis=0)
    mean_right = right.mean(axis=0)
    direct = float(np.mean(mean_left * mean_right))
    equal = (seed_a[:, None] == seed_b[None, :]) & present_a[:, None] & present_b[None, :]
    equal_contribution = float(covariance_matrix[equal].sum() / count ** 2) if equal.any() else 0.0
    return {
        "covariance_of_means": direct,
        "pairwise_sum": total,
        "identity_error": abs(direct - total),
        "matched_position": matched,
        "off_position": total - matched,
        "equal_seed_contribution": equal_contribution,
        "equal_seed_pair_count": int(equal.sum()),
        "pair_count": int(count * count),
    }


def load_pictures(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def prepare_stream(checkpoint: dict) -> dict:
    array_path = R1B / checkpoint["array_path"]
    meta_path = R1B / checkpoint["metadata_path"]
    with np.load(array_path) as payload:
        base = payload["base_luma"]
        rendered = payload["on_luma"]
    pictures = load_pictures(meta_path)
    if len(pictures) != base.shape[0] or rendered.shape != base.shape:
        raise RuntimeError(f"array and metadata length mismatch for {checkpoint['stream_id']}")
    grain = rendered.astype(np.int16) - base.astype(np.int16)
    identity = 0.0
    hp_base, hp_on, hp_grain = [], [], []
    for index in range(base.shape[0]):
        base_hp = highpass(base[index])
        on_hp = highpass(rendered[index])
        grain_hp = highpass(grain[index])
        identity = max(identity, float(np.max(np.abs(on_hp - base_hp - grain_hp))))
        hp_base.append(support(base_hp).ravel())
        hp_on.append(support(on_hp).ravel())
        hp_grain.append(support(grain_hp).ravel())
    raw = grain[:, 8:-8, 8:-8].reshape(grain.shape[0], -1).astype(np.float64)
    stacks = {
        "raw_grain": raw,
        "hp_grain": np.vstack(hp_grain),
        "hp_base": np.vstack(hp_base),
        "hp_on": np.vstack(hp_on),
    }
    centered = {name: value - value.mean(axis=1, keepdims=True) for name, value in stacks.items()}
    seeds = np.array([
        -1 if picture["effective_seed"] is None else int(picture["effective_seed"])
        for picture in pictures
    ], dtype=np.int32)
    return {
        "pictures": pictures,
        "grain": grain,
        "base": base,
        "rendered": rendered,
        "uncentered": stacks,
        "centered": centered,
        "seeds": seeds,
        "present": np.array([bool(picture["film_grain_present"]) for picture in pictures]),
        "presentation": np.array([int(picture["presentation_index"]) for picture in pictures]),
        "source": np.array([int(picture["canonical_index"]) for picture in pictures]),
        "params": [picture["grain_params_sha256"] for picture in pictures],
        "identity_error": identity,
        "max_abs_grain": int(np.max(np.abs(grain))) if grain.size else 0,
    }


def finite(values: np.ndarray) -> np.ndarray:
    data = np.asarray(values, dtype=np.float64).ravel()
    return data[np.isfinite(data)]


def median_or_none(values: np.ndarray):
    usable = finite(values)
    if usable.size == 0:
        return None
    return float(np.median(usable))


def sequence_rows(checkpoints: list[dict], prepared: dict) -> tuple[list[dict], list[dict]]:
    schedules, predictions = [], []
    for checkpoint in checkpoints:
        stream = checkpoint["stream_id"]
        item = prepared[stream]
        pictures = item["pictures"]
        seeds = [picture["effective_seed"] for picture in pictures]
        present = [picture for picture in pictures if picture["film_grain_present"]]
        distinct = {picture["effective_seed"] for picture in present}
        differences = []
        gap = False
        for previous, current in zip(pictures, pictures[1:]):
            if previous["effective_seed"] is None or current["effective_seed"] is None:
                gap = True
                continue
            differences.append((int(current["effective_seed"]) - int(previous["effective_seed"])) % 65536)
        consuming = [
            picture for picture in pictures
            if picture["film_grain_present"] and not picture["show_existing_frame"]
        ]
        offsets = [picture["packet_offset"] for picture in consuming]
        ambiguous = len(offsets) != len(set(offsets))
        ordered = sorted(consuming, key=lambda picture: (picture["packet_offset"], picture["presentation_index"]))
        predicted = recurrence(len(ordered))
        presentation_matches = 0
        presentation_mismatches = 0
        for picture in pictures:
            index = int(picture["presentation_index"])
            observed = picture["effective_seed"]
            linear = historical_linear(index)
            match = None
            if observed is not None:
                match = int(observed) == linear
                presentation_matches += int(match)
                presentation_mismatches += int(not match)
            predictions.append({
                "stream_id": stream,
                "device": checkpoint["device"],
                "encoder": checkpoint["encoder"],
                "condition": checkpoint["condition"],
                "presentation_index": index,
                "canonical_index": picture["canonical_index"],
                "film_grain_present": picture["film_grain_present"],
                "show_existing_frame": picture["show_existing_frame"],
                "effective_seed": observed,
                "historical_linear_seed": linear,
                "presentation_match": match,
                "packet_offset": picture["packet_offset"],
                "frame_type": picture["frame_type"],
                "consuming_rank": "",
                "predicted_consuming_seed": "",
                "consuming_match": "",
            })
        consuming_matches = 0
        consuming_mismatches = 0
        rank_by_presentation = {}
        if not ambiguous:
            for rank, picture in enumerate(ordered):
                rank_by_presentation[picture["presentation_index"]] = rank
                observed = int(picture["effective_seed"])
                matched = observed == predicted[rank]
                consuming_matches += int(matched)
                consuming_mismatches += int(not matched)
        for row in predictions:
            if row["stream_id"] != stream:
                continue
            rank = rank_by_presentation.get(row["presentation_index"])
            if rank is None or ambiguous:
                continue
            row["consuming_rank"] = rank
            row["predicted_consuming_seed"] = predicted[rank]
            row["consuming_match"] = int(row["effective_seed"]) == predicted[rank]
        schedules.append({
            "stream_id": stream,
            "device": checkpoint["device"],
            "encoder": checkpoint["encoder"],
            "condition": checkpoint["condition"],
            "displayed_pictures": len(pictures),
            "grain_present_count": len(present),
            "grain_present_fraction": len(present) / len(pictures),
            "distinct_effective_seeds": len(distinct),
            "repeated_effective_seeds": len(present) - len(distinct),
            "initial_effective_seed": seeds[0],
            "effective_seed_sequence": ";".join("NA" if seed is None else str(seed) for seed in seeds),
            "consecutive_differences_mod65536": ";".join(str(value) for value in differences),
            "difference_sequence_has_gap": gap,
            "keyframe_presentation_indices": ";".join(str(value) for value in checkpoint.get("keyframe_presentation_indices", [])),
            "source_start": checkpoint["source_start"],
            "source_end": checkpoint["source_end"],
            "show_existing_count": sum(picture["show_existing_frame"] for picture in pictures),
            "presentation_formula_matches": presentation_matches,
            "presentation_formula_mismatches": presentation_mismatches,
            "consuming_order_matches": consuming_matches,
            "consuming_order_mismatches": consuming_mismatches,
            "consuming_order_ambiguous": ambiguous,
        })
    return schedules, [row for row in predictions]


def session_rows(checkpoints: list[dict], prepared: dict) -> tuple[list[dict], list[dict]]:
    by_stream = {item["stream_id"]: item for item in checkpoints}
    detail, keyframes = [], []
    for device in DEVICES:
        for encoder in ENCODERS:
            streams = {condition: prepared[stream_id(device, encoder, condition)] for condition in CONDITIONS}
            contrasts = [
                ("C_vs_S0_same_source", streams["C"], streams["S0"], range(0, 24), "source"),
                ("C_vs_S1_same_source", streams["C"], streams["S1"], range(24, 48), "source"),
                ("S0_vs_S1_same_local_presentation", streams["S0"], streams["S1"], range(0, 24), "presentation"),
                ("C_vs_K_before_keyframe", streams["C"], streams["K"], range(0, 24), "source"),
                ("C_vs_K_at_and_after_keyframe", streams["C"], streams["K"], range(24, 48), "source"),
            ]
            for name, left, right, positions, mode in contrasts:
                for position in positions:
                    if mode == "source":
                        left_index = int(np.where(left["source"] == position)[0][0])
                        right_index = int(np.where(right["source"] == position)[0][0])
                    else:
                        left_index = int(np.where(left["presentation"] == position)[0][0])
                        right_index = int(np.where(right["presentation"] == position)[0][0])
                    left_picture = left["pictures"][left_index]
                    right_picture = right["pictures"][right_index]
                    both = bool(left_picture["film_grain_present"] and right_picture["film_grain_present"])
                    equal = both and left_picture["effective_seed"] == right_picture["effective_seed"]
                    detail.append({
                        "device": device,
                        "encoder": encoder,
                        "contrast": name,
                        "alignment": mode,
                        "position": position,
                        "source_index_left": left_picture["canonical_index"],
                        "source_index_right": right_picture["canonical_index"],
                        "presentation_index_left": left_picture["presentation_index"],
                        "presentation_index_right": right_picture["presentation_index"],
                        "seed_left": left_picture["effective_seed"],
                        "seed_right": right_picture["effective_seed"],
                        "both_grain": both,
                        "seeds_equal": equal,
                        "keyframe_condition_realized": by_stream[stream_id(device, encoder, "K")].get("keyframe_request_realized"),
                    })
            key_checkpoint = by_stream[stream_id(device, encoder, "K")]
            continuous_keys = by_stream[stream_id(device, encoder, "C")].get("keyframe_presentation_indices", [])
            forced_keys = key_checkpoint.get("keyframe_presentation_indices", [])
            before = [row for row in detail if row["device"] == device and row["encoder"] == encoder and row["contrast"] == "C_vs_K_before_keyframe"]
            after = [row for row in detail if row["device"] == device and row["encoder"] == encoder and row["contrast"] == "C_vs_K_at_and_after_keyframe"]
            keyframes.append({
                "device": device,
                "encoder": encoder,
                "requested_presentation_index": 24,
                "condition_realized": key_checkpoint.get("keyframe_request_realized"),
                "continuous_keyframe_indices": ";".join(str(value) for value in continuous_keys),
                "forced_keyframe_indices": ";".join(str(value) for value in forced_keys),
                "before_compared": len(before),
                "before_seed_equal": sum(bool(row["seeds_equal"]) for row in before),
                "at_and_after_compared": len(after),
                "at_and_after_seed_equal": sum(bool(row["seeds_equal"]) for row in after),
            })
    return detail, keyframes


def build_matrix(left: dict, right: dict) -> dict:
    raw_corr, raw_cov = corr_cov(left["centered"]["raw_grain"], right["centered"]["raw_grain"])
    hp_corr, hp_cov = corr_cov(left["centered"]["hp_grain"], right["centered"]["hp_grain"])
    off_corr, off_cov = corr_cov(left["centered"]["hp_base"], right["centered"]["hp_base"])
    on_corr, on_cov = corr_cov(left["centered"]["hp_on"], right["centered"]["hp_on"])
    grain_off_cov = (left["centered"]["hp_grain"] @ right["centered"]["hp_base"].T) / PIXELS
    off_grain_cov = (left["centered"]["hp_base"] @ right["centered"]["hp_grain"].T) / PIXELS
    terms_sum = off_cov + off_grain_cov + grain_off_cov + hp_cov
    additivity = float(np.max(np.abs(terms_sum - on_cov)))
    masks = category_masks(
        left["present"], right["present"], left["seeds"], right["seeds"],
        left["presentation"], right["presentation"], raw_corr,
    )
    return {
        "raw_grain_correlation": raw_corr,
        "raw_grain_covariance": raw_cov,
        "highpass_grain_correlation": hp_corr,
        "direct_grain_covariance": hp_cov,
        "grain_off_residual_correlation": off_corr,
        "grain_on_residual_correlation": on_corr,
        "term_off_off": off_cov,
        "term_off_grain": off_grain_cov,
        "term_grain_off": grain_off_cov,
        "term_grain_grain": hp_cov,
        "additivity_error": additivity,
        "masks": masks,
    }


def matrix_records(checkpoints: list[dict], prepared: dict) -> tuple[list[dict], list[dict], list[dict], list[str], float]:
    available = {item["stream_id"]: item for item in checkpoints}
    index_rows, category_rows, same_rows = [], [], []
    unsupported = []
    max_additivity = 0.0
    specs = []
    for device_a, device_b in PAIRS:
        for encoder in ENCODERS:
            specs.extend([
                (device_a, device_b, encoder, "C", encoder, "C"),
                (device_a, device_b, encoder, "S0", encoder, "S1"),
                (device_a, device_b, encoder, "S1", encoder, "S0"),
                (device_a, device_b, encoder, "K", encoder, "K"),
            ])
        specs.append((device_a, device_b, "svt", "C", "aom", "C"))
        specs.append((device_a, device_b, "aom", "C", "svt", "C"))
    for device_a, device_b, encoder_a, condition_a, encoder_b, condition_b in specs:
        left_id = stream_id(device_a, encoder_a, condition_a)
        right_id = stream_id(device_b, encoder_b, condition_b)
        matrix_id = f"{device_a}_{device_b}_{encoder_a}_{condition_a}_vs_{encoder_b}_{condition_b}"
        if condition_a == "K" or condition_b == "K":
            realized = available[left_id].get("keyframe_request_realized") and available[right_id].get("keyframe_request_realized")
            if not realized:
                unsupported.append(matrix_id)
                category_rows.append({
                    "matrix_id": matrix_id,
                    "category": "unsupported_keyframe_condition",
                    "cell_count": 0,
                    "both_grain_count": 0,
                    "valid_count": 0,
                    "undefined_zero_variance_count": 0,
                    "median_raw_grain_correlation": None,
                    "minimum_raw_grain_correlation": None,
                    "maximum_raw_grain_correlation": None,
                    "negative_raw_grain_correlation_count": 0,
                    "median_grain_covariance": None,
                    "median_grain_off_residual_correlation": None,
                    "median_grain_on_residual_correlation": None,
                    "median_paired_residual_difference": None,
                    "source_index_agreement_count": 0,
                    "grain_params_agreement_count": 0,
                })
                continue
        left = prepared[left_id]
        right = prepared[right_id]
        built = build_matrix(left, right)
        max_additivity = max(max_additivity, built["additivity_error"])
        MATRIX_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            MATRIX_DIR / f"{matrix_id}.npz",
            raw_grain_correlation=built["raw_grain_correlation"],
            raw_grain_covariance=built["raw_grain_covariance"],
            highpass_grain_correlation=built["highpass_grain_correlation"],
            direct_grain_covariance=built["direct_grain_covariance"],
            grain_off_residual_correlation=built["grain_off_residual_correlation"],
            grain_on_residual_correlation=built["grain_on_residual_correlation"],
            term_off_off=built["term_off_off"],
            term_off_grain=built["term_off_grain"],
            term_grain_off=built["term_grain_off"],
            term_grain_grain=built["term_grain_grain"],
            row_source_index=left["source"],
            column_source_index=right["source"],
            row_presentation_index=left["presentation"],
            column_presentation_index=right["presentation"],
            row_seed=left["seeds"],
            column_seed=right["seeds"],
            row_grain_present=left["present"],
            column_grain_present=right["present"],
        )
        labels = np.full(built["raw_grain_correlation"].shape, "", dtype=object)
        for name in CATEGORIES:
            labels[built["masks"][name]] = name
        source_agree = left["source"][:, None] == right["source"][None, :]
        presentation_agree = left["presentation"][:, None] == right["presentation"][None, :]
        params_agree = np.array(left["params"], dtype=object)[:, None] == np.array(right["params"], dtype=object)[None, :]
        seed_agree = (left["seeds"][:, None] == right["seeds"][None, :]) & built["masks"]["both_grain"]
        for row in range(labels.shape[0]):
            for column in range(labels.shape[1]):
                raw_value = built["raw_grain_correlation"][row, column]
                off_value = built["grain_off_residual_correlation"][row, column]
                on_value = built["grain_on_residual_correlation"][row, column]
                index_rows.append({
                    "matrix_id": matrix_id,
                    "row": row,
                    "column": column,
                    "device_a": device_a,
                    "device_b": device_b,
                    "encoder_a": encoder_a,
                    "encoder_b": encoder_b,
                    "condition_a": condition_a,
                    "condition_b": condition_b,
                    "source_index_a": int(left["source"][row]),
                    "source_index_b": int(right["source"][column]),
                    "presentation_index_a": int(left["presentation"][row]),
                    "presentation_index_b": int(right["presentation"][column]),
                    "effective_seed_a": None if int(left["seeds"][row]) < 0 else int(left["seeds"][row]),
                    "effective_seed_b": None if int(right["seeds"][column]) < 0 else int(right["seeds"][column]),
                    "both_grain": bool(built["masks"]["both_grain"][row, column]),
                    "seeds_agree": bool(seed_agree[row, column]),
                    "presentation_indices_agree": bool(presentation_agree[row, column]),
                    "source_indices_agree": bool(source_agree[row, column]),
                    "raw_grain_correlation": None if not np.isfinite(raw_value) else float(raw_value),
                    "grain_covariance": float(built["raw_grain_covariance"][row, column]),
                    "grain_off_residual_correlation": None if not np.isfinite(off_value) else float(off_value),
                    "grain_on_residual_correlation": None if not np.isfinite(on_value) else float(on_value),
                    "category": labels[row, column],
                })
                if presentation_agree[row, column]:
                    paired = None
                    if np.isfinite(on_value) and np.isfinite(off_value):
                        paired = float(on_value - off_value)
                    same_rows.append({
                        "matrix_id": matrix_id,
                        "presentation_index": int(left["presentation"][row]),
                        "source_index_a": int(left["source"][row]),
                        "source_index_b": int(right["source"][column]),
                        "effective_seed_a": None if int(left["seeds"][row]) < 0 else int(left["seeds"][row]),
                        "effective_seed_b": None if int(right["seeds"][column]) < 0 else int(right["seeds"][column]),
                        "seeds_agree": bool(seed_agree[row, column]),
                        "grain_params_agree": bool(params_agree[row, column]),
                        "raw_grain_correlation": None if not np.isfinite(raw_value) else float(raw_value),
                        "highpass_grain_correlation": none_if_nan(built["highpass_grain_correlation"][row, column]),
                        "grain_covariance": float(built["raw_grain_covariance"][row, column]),
                        "grain_energy_a": float(np.mean(left["uncentered"]["raw_grain"][row] ** 2)),
                        "grain_energy_b": float(np.mean(right["uncentered"]["raw_grain"][column] ** 2)),
                        "grain_off_residual_correlation": none_if_nan(off_value),
                        "grain_on_residual_correlation": none_if_nan(on_value),
                        "paired_residual_difference": paired,
                        "direct_grain_covariance": float(built["direct_grain_covariance"][row, column]),
                        "term_off_off": float(built["term_off_off"][row, column]),
                        "term_off_grain": float(built["term_off_grain"][row, column]),
                        "term_grain_off": float(built["term_grain_off"][row, column]),
                        "term_grain_grain": float(built["term_grain_grain"][row, column]),
                        "covariance_additivity_error": float(abs(
                            built["term_off_off"][row, column]
                            + built["term_off_grain"][row, column]
                            + built["term_grain_off"][row, column]
                            + built["term_grain_grain"][row, column]
                            - (left["centered"]["hp_on"][row] @ right["centered"]["hp_on"][column]) / PIXELS
                        )),
                    })
        for name in ("all_cells",) + CATEGORIES:
            if name == "all_cells":
                mask = np.ones(labels.shape, dtype=bool)
                valid = built["masks"]["valid"]
            else:
                mask = built["masks"][name]
                valid = mask
            selected_raw = np.where(valid, built["raw_grain_correlation"], np.nan)
            selected_cov = np.where(valid, built["raw_grain_covariance"], np.nan)
            selected_off = np.where(valid, built["grain_off_residual_correlation"], np.nan)
            selected_on = np.where(valid, built["grain_on_residual_correlation"], np.nan)
            paired_values = selected_on - selected_off
            category_rows.append({
                "matrix_id": matrix_id,
                "category": name,
                "cell_count": int(mask.sum()) if name != "all_cells" else int(mask.size),
                "both_grain_count": int(np.sum(built["masks"]["both_grain"] & (mask if name != "all_cells" else True))),
                "valid_count": int(np.sum(valid)),
                "undefined_zero_variance_count": int(np.sum(built["masks"]["both_grain"] & ~np.isfinite(built["raw_grain_correlation"]) & (mask if name != "all_cells" else True))),
                "median_raw_grain_correlation": median_or_none(selected_raw),
                "minimum_raw_grain_correlation": None if finite(selected_raw).size == 0 else float(np.min(finite(selected_raw))),
                "maximum_raw_grain_correlation": None if finite(selected_raw).size == 0 else float(np.max(finite(selected_raw))),
                "negative_raw_grain_correlation_count": int(np.sum(finite(selected_raw) < 0)),
                "median_grain_covariance": median_or_none(selected_cov),
                "median_grain_off_residual_correlation": median_or_none(selected_off),
                "median_grain_on_residual_correlation": median_or_none(selected_on),
                "median_paired_residual_difference": median_or_none(paired_values),
                "source_index_agreement_count": int(np.sum(source_agree & valid)),
                "grain_params_agreement_count": int(np.sum(params_agree & valid)),
            })
    return index_rows, category_rows, same_rows, unsupported, max_additivity


def none_if_nan(value: float):
    if not np.isfinite(value):
        return None
    return float(value)


def mean_vector(uncentered: np.ndarray, count: int) -> np.ndarray:
    return uncentered[:count].mean(axis=0)


def centered_mean(uncentered: np.ndarray, count: int) -> np.ndarray:
    values = mean_vector(uncentered, count)
    return values - values.mean()


def vector_correlation(left: np.ndarray, right: np.ndarray):
    denominator = float(np.sqrt(np.mean(left * left) * np.mean(right * right)))
    if denominator <= 0:
        return None
    return float(np.mean(left * right) / denominator)


def aggregate_pair(left: dict, right: dict, comparison_id: str, meta: dict) -> tuple[list[dict], list[dict], float]:
    limit = min(len(left["pictures"]), len(right["pictures"]))
    rows, decompositions = [], []
    max_error = 0.0
    for prefix in PREFIXES:
        if prefix > limit:
            continue
        grain_a = mean_vector(left["uncentered"]["raw_grain"], prefix)
        grain_b = mean_vector(right["uncentered"]["raw_grain"], prefix)
        centered_a = grain_a - grain_a.mean()
        centered_b = grain_b - grain_b.mean()
        off_a = mean_vector(left["uncentered"]["hp_base"], prefix)
        off_b = mean_vector(right["uncentered"]["hp_base"], prefix)
        on_a = mean_vector(left["uncentered"]["hp_on"], prefix)
        on_b = mean_vector(right["uncentered"]["hp_on"], prefix)
        direct_a = centered_mean(left["uncentered"]["hp_grain"], prefix)
        direct_b = centered_mean(right["uncentered"]["hp_grain"], prefix)
        off_centered_a = off_a - off_a.mean()
        off_centered_b = off_b - off_b.mean()
        on_centered_a = on_a - on_a.mean()
        on_centered_b = on_b - on_b.mean()
        direct_cov = float(np.mean(direct_a * direct_b))
        associated = float(
            np.mean(off_centered_a * direct_b)
            + np.mean(direct_a * off_centered_b)
            + direct_cov
        )
        rows.append({
            "comparison_id": comparison_id,
            **meta,
            "prefix": prefix,
            "aggregated_grain_energy_a": float(np.mean(grain_a ** 2)),
            "aggregated_grain_energy_b": float(np.mean(grain_b ** 2)),
            "aggregated_grain_covariance": float(np.mean(centered_a * centered_b)),
            "aggregated_grain_correlation": vector_correlation(centered_a, centered_b),
            "aggregated_grain_off_residual_energy_a": float(np.mean(off_a ** 2)),
            "aggregated_grain_off_residual_energy_b": float(np.mean(off_b ** 2)),
            "aggregated_grain_on_residual_energy_a": float(np.mean(on_a ** 2)),
            "aggregated_grain_on_residual_energy_b": float(np.mean(on_b ** 2)),
            "aggregated_grain_off_residual_correlation": vector_correlation(off_centered_a, off_centered_b),
            "aggregated_grain_on_residual_correlation": vector_correlation(on_centered_a, on_centered_b),
            "direct_grain_covariance": direct_cov,
            "grain_associated_covariance": associated,
            "mean_frame_grain_energy_a": float(np.mean(np.mean(left["uncentered"]["raw_grain"][:prefix] ** 2, axis=1))),
            "mean_frame_grain_energy_b": float(np.mean(np.mean(right["uncentered"]["raw_grain"][:prefix] ** 2, axis=1))),
        })
        for domain, key in (("raw_grain", "raw_grain"), ("highpass_grain", "hp_grain")):
            decomposition = temporal_decomposition(
                left["centered"][key][:prefix],
                right["centered"][key][:prefix],
                left["seeds"][:prefix],
                right["seeds"][:prefix],
                left["present"][:prefix],
                right["present"][:prefix],
            )
            max_error = max(max_error, decomposition["identity_error"])
            decompositions.append({"comparison_id": comparison_id, "prefix": prefix, "domain": domain, **decomposition})
    return rows, decompositions, max_error


def aggregation_records(prepared: dict) -> tuple[list[dict], list[dict], float]:
    rows, decompositions = [], []
    max_error = 0.0
    specs = []
    for device_a, device_b in PAIRS:
        for encoder in ENCODERS:
            specs.extend([
                (device_a, device_b, encoder, "C", encoder, "C"),
                (device_a, device_b, encoder, "S0", encoder, "S1"),
                (device_a, device_b, encoder, "S1", encoder, "S0"),
                (device_a, device_b, encoder, "E0", encoder, "E0"),
            ])
        specs.append((device_a, device_b, "svt", "C", "aom", "C"))
        specs.append((device_a, device_b, "aom", "C", "svt", "C"))
    for spec in specs:
        device_a, device_b, encoder_a, condition_a, encoder_b, condition_b = spec
        comparison_id = f"{device_a}_{device_b}_{encoder_a}_{condition_a}_vs_{encoder_b}_{condition_b}"
        meta = {
            "device_a": device_a,
            "device_b": device_b,
            "encoder_a": encoder_a,
            "encoder_b": encoder_b,
            "condition_a": condition_a,
            "condition_b": condition_b,
        }
        pair_rows, pair_decompositions, error = aggregate_pair(
            prepared[stream_id(device_a, encoder_a, condition_a)],
            prepared[stream_id(device_b, encoder_b, condition_b)],
            comparison_id,
            meta,
        )
        rows.extend(pair_rows)
        decompositions.extend(pair_decompositions)
        max_error = max(max_error, error)
    return rows, decompositions, max_error


def grain_presence_rows(prepared: dict, checkpoints: list[dict]) -> list[dict]:
    rows = []
    for checkpoint in checkpoints:
        item = prepared[checkpoint["stream_id"]]
        rows.append({
            "stream_id": checkpoint["stream_id"],
            "device": checkpoint["device"],
            "encoder": checkpoint["encoder"],
            "condition": checkpoint["condition"],
            "displayed_pictures": len(item["pictures"]),
            "grain_present_count": int(item["present"].sum()),
            "grain_absent_count": int((~item["present"]).sum()),
            "max_abs_grain": item["max_abs_grain"],
            "base_equals_rendered": bool(np.array_equal(item["base"], item["rendered"])),
        })
    return rows


def negative_rows(prepared: dict, aggregation: list[dict]) -> list[dict]:
    rows = []
    for device in DEVICES:
        for encoder in ENCODERS:
            item = prepared[stream_id(device, encoder, "E0")]
            rows.append({
                "record": "stream",
                "device": device,
                "encoder": encoder,
                "comparison_id": stream_id(device, encoder, "E0"),
                "grain_present_count": int(item["present"].sum()),
                "max_abs_grain": item["max_abs_grain"],
                "base_equals_rendered": bool(np.array_equal(item["base"], item["rendered"])),
                "prefix": "",
                "aggregated_grain_correlation": None,
                "aggregated_grain_energy_a": None,
            })
    for row in aggregation:
        if row["condition_a"] == "E0":
            rows.append({
                "record": "cross_device_aggregate",
                "device": row["device_a"],
                "encoder": row["encoder_a"],
                "comparison_id": row["comparison_id"],
                "grain_present_count": "",
                "max_abs_grain": "",
                "base_equals_rendered": "",
                "prefix": row["prefix"],
                "aggregated_grain_correlation": row["aggregated_grain_correlation"],
                "aggregated_grain_energy_a": row["aggregated_grain_energy_a"],
            })
    return rows


def replay_cell(prepared: dict) -> dict:
    left = prepared[stream_id("D04", "svt", "C")]
    right = prepared[stream_id("D06", "svt", "C")]
    grain_a = signed_grain(left["base"][0], left["rendered"][0])
    grain_b = signed_grain(right["base"][0], right["rendered"][0])
    direct = correlation(support(grain_a), support(grain_b))
    vector = corr_cov(left["centered"]["raw_grain"][0:1], right["centered"]["raw_grain"][0:1])[0][0, 0]
    saved = np.load(MATRIX_DIR / "D04_D06_svt_C_vs_svt_C.npz")["raw_grain_correlation"][0, 0]
    return {
        "matrix_id": "D04_D06_svt_C_vs_svt_C",
        "cell": [0, 0],
        "direct_correlation": direct,
        "vector_correlation": float(vector),
        "saved_correlation": float(saved),
        "max_abs_error": max(abs(direct - vector), abs(direct - saved)),
    }


def analyze(checkpoints: list[dict]) -> dict:
    log("ANALYZE_START")
    prepared = {}
    max_identity = 0.0
    for checkpoint in checkpoints:
        log(f"PREPARE {checkpoint['stream_id']}")
        prepared[checkpoint["stream_id"]] = prepare_stream(checkpoint)
        max_identity = max(max_identity, prepared[checkpoint["stream_id"]]["identity_error"])
        for picture, source, presentation in zip(
            prepared[checkpoint["stream_id"]]["pictures"],
            prepared[checkpoint["stream_id"]]["source"],
            prepared[checkpoint["stream_id"]]["presentation"],
        ):
            if int(picture["canonical_index"]) != int(checkpoint["source_start"]) + int(picture["presentation_index"]):
                raise RuntimeError(f"source mapping failed for {checkpoint['stream_id']}")
    schedules, predictions = sequence_rows(checkpoints, prepared)
    sessions, keyframes = session_rows(checkpoints, prepared)
    log("MATRICES_START")
    index_rows, category_rows, same_rows, unsupported, max_additivity = matrix_records(checkpoints, prepared)
    log("AGGREGATION_START")
    aggregates, decompositions, max_temporal = aggregation_records(prepared)
    presence = grain_presence_rows(prepared, checkpoints)
    negatives = negative_rows(prepared, aggregates)
    write_outputs(schedules, predictions, sessions, keyframes, index_rows, category_rows, same_rows, aggregates, decompositions, presence, negatives)
    replay = replay_cell(prepared)
    summary = {
        "max_residual_identity_error": max_identity,
        "max_spatial_additivity_error": max_additivity,
        "max_temporal_identity_error": max_temporal,
        "unsupported_matrices": unsupported,
        "replay": replay,
        "correctness_ok": max_identity < 1e-6 and max_additivity < 1e-6 and max_temporal < 1e-6 and replay["max_abs_error"] < 1e-8,
    }
    log(
        "ANALYZE_DONE "
        f"identity={max_identity:.3e} spatial={max_additivity:.3e} temporal={max_temporal:.3e}"
    )
    return summary


def write_outputs(schedules, predictions, sessions, keyframes, index_rows, category_rows, same_rows, aggregates, decompositions, presence, negatives) -> None:
    write_csv(RESULTS / "seed_schedule_results.csv", schedules, list(schedules[0]))
    write_csv(RESULTS / "seed_schedule_prediction_comparison.csv", predictions, list(predictions[0]))
    write_csv(RESULTS / "session_reinitialization_results.csv", sessions, list(sessions[0]))
    write_csv(RESULTS / "keyframe_comparison_results.csv", keyframes, list(keyframes[0]))
    write_csv(RESULTS / "cross_device_matrix_index.csv", index_rows, list(index_rows[0]))
    write_csv(RESULTS / "seed_equality_category_results.csv", category_rows, list(category_rows[0]))
    write_csv(RESULTS / "same_position_grain_results.csv", same_rows, list(same_rows[0]))
    write_csv(RESULTS / "temporal_aggregation_results.csv", aggregates, list(aggregates[0]))
    write_csv(RESULTS / "temporal_covariance_decomposition.csv", decompositions, list(decompositions[0]))
    write_csv(RESULTS / "grain_presence_results.csv", presence, list(presence[0]))
    write_csv(RESULTS / "negative_control_results.csv", negatives, list(negatives[0]))
    metadata_path = RESULTS / "effective_grain_metadata.jsonl"
    coded_path = RESULTS / "coded_order_header_records.jsonl"
    manifest_rows = []
    with metadata_path.open("w", encoding="utf-8") as metadata, coded_path.open("w", encoding="utf-8") as coded:
        for device in DEVICES:
            for encoder in ENCODERS:
                for condition in CONDITIONS:
                    stream = stream_id(device, encoder, condition)
                    picture_path = RESULTS / "metadata" / f"{stream}.jsonl"
                    for line in picture_path.read_text().splitlines():
                        if line.strip():
                            metadata.write(line + "\n")
                            picture = json.loads(line)
                            manifest_rows.append({key: picture.get(key) for key in MANIFEST_FIELDS})
                    coded_file = RESULTS / "metadata" / f"{stream}_coded_order.jsonl"
                    for line in coded_file.read_text().splitlines():
                        if line.strip():
                            coded.write(line + "\n")
    write_csv(RESULTS / "decoded_output_manifest.csv", manifest_rows, MANIFEST_FIELDS)


MANIFEST_FIELDS = [
    "stream_id", "device", "encoder", "condition", "presentation_index", "canonical_index",
    "timestamp", "timebase_num", "timebase_den", "frame_type", "keyframe", "show_existing_frame",
    "film_grain_present", "effective_seed", "packet_offset", "base_sha256", "grain_enabled_sha256",
    "base_equals_grain_enabled", "width", "height", "layout", "pix_fmt", "dav1d_version",
    "nonseed_sha256", "grain_params_sha256", "ffprobe_key_frame", "ffprobe_pict_type",
]
