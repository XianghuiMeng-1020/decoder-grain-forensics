"""Part A archived-media forensic mechanism study."""

from __future__ import annotations

import numpy as np

from common import (
    ARCHIVED_CONDITIONS,
    CONTRASTS,
    DEVICES,
    ENCODERS,
    MODE_PAIRS,
    PAIRS,
    PREFIXES,
    R2A,
    bitstream_path,
    condition_frames,
    log,
    write_csv,
    write_json,
)
from prnu_adapter import fingerprint_prefixes
from scoring import (
    compare_reference_to_stack,
    median_defined,
    paired_change_correlation,
    residual_energy,
    seed_category,
    zero_lag_ncc,
)
from stages import ensure_archived_stages, load_stage

SOURCE_START = {"C": 0, "E0": 0, "S0": 0, "S1": 24}
STAGES = ("W0", "W1", "W2")


def _blank_score() -> dict:
    return {
        "ncc": None,
        "pce_fixed": None,
        "pce_peak": None,
        "shift_y": None,
        "shift_x": None,
        "pce_upstream": None,
        "upstream_peak_y": None,
        "upstream_peak_x": None,
        "ncc_upstream_aligned": None,
    }


def _cell(summary, index: int, upstream: dict | None) -> dict:
    defined_fixed = bool(summary["defined_fixed"][index])
    defined_peak = bool(summary["defined_peak"][index])
    row = {
        "ncc": summary["ncc"][index],
        "pce_fixed": float(summary["pce_fixed"][index]) if defined_fixed else None,
        "pce_peak": float(summary["pce_peak"][index]) if defined_peak else None,
        "shift_y": int(summary["shift_y"][index]) if defined_peak else None,
        "shift_x": int(summary["shift_x"][index]) if defined_peak else None,
    }
    if upstream is None:
        row.update({"pce_upstream": None, "upstream_peak_y": None, "upstream_peak_x": None, "ncc_upstream_aligned": None})
    else:
        row.update({
            "pce_upstream": upstream["pce"],
            "upstream_peak_y": upstream["peak_y"],
            "upstream_peak_x": upstream["peak_x"],
            "ncc_upstream_aligned": upstream.get("ncc_upstream_aligned"),
        })
    return row


def run_part_a() -> dict:
    metas = {}
    for device in DEVICES:
        for encoder in ENCODERS:
            for condition in ARCHIVED_CONDITIONS:
                metas[(device, encoder, condition)] = ensure_archived_stages(
                    device, encoder, condition, bitstream_path(device, encoder, condition)
                )
                log(f"STAGED {device} {encoder} {condition}")

    from pce_scores import correlation_surface, upstream_ncc, upstream_pce

    cell_rows = []
    delta_rows = []
    matrix_store = {}
    representative = {}

    for device_a, device_b in PAIRS:
        for encoder in ENCODERS:
            for condition_a, condition_b in CONTRASTS:
                meta_a = metas[(device_a, encoder, condition_a)]
                meta_b = metas[(device_b, encoder, condition_b)]
                seeds_a = [item["effective_seed"] for item in meta_a["frames"]]
                seeds_b = [item["effective_seed"] for item in meta_b["frames"]]
                for stage in STAGES:
                    loaded = {}
                    for mode in ("off", "on"):
                        loaded[(device_a, mode)] = load_stage(f"{device_a}_{encoder}_{condition_a}", mode)[stage]
                        loaded[(device_b, mode)] = load_stage(f"{device_b}_{encoder}_{condition_b}", mode)[stage]
                    for mode_a, mode_b in MODE_PAIRS:
                        left = loaded[(device_a, mode_a)]
                        right = loaded[(device_b, mode_b)]
                        ncc_matrix = np.empty((left.shape[0], right.shape[0]), dtype=object)
                        fixed = np.empty((left.shape[0], right.shape[0]), dtype=object)
                        peak = np.empty((left.shape[0], right.shape[0]), dtype=object)
                        for index_a in range(left.shape[0]):
                            summary = compare_reference_to_stack(left[index_a], right)
                            for index_b in range(right.shape[0]):
                                same = index_a == index_b
                                predefined_offset = index_b == index_a + 1
                                continuous = condition_a == "C" and condition_b == "C" and stage == "W2"
                                want_upstream = continuous or same or predefined_offset
                                upstream = None
                                if want_upstream:
                                    sample_l = left[index_a] if left.ndim == 3 else left[index_a]
                                    sample_r = right[index_b]
                                    if sample_l.ndim == 3:
                                        # Upstream PCE is defined on a 2D array. Use the registered
                                        # luminance projection of the wavelet residual only for that
                                        # baseline call, and keep the signed scores on the summed surface.
                                        from prnu_adapter import load_prnu
                                        sample_l = load_prnu().rgb2gray(sample_l)
                                        sample_r = load_prnu().rgb2gray(sample_r)
                                    up = upstream_pce(sample_l, sample_r)
                                    up["ncc_upstream_aligned"] = upstream_ncc(sample_l, sample_r)
                                    upstream = up
                                scored = _cell(summary, index_b, upstream)
                                ncc_matrix[index_a, index_b] = scored["ncc"]
                                fixed[index_a, index_b] = scored["pce_fixed"]
                                peak[index_a, index_b] = scored["pce_peak"]
                                keep = stage == "W2" or same or predefined_offset
                                if keep:
                                    cell_rows.append({
                                        "row_kind": "cell",
                                        "device_a": device_a,
                                        "device_b": device_b,
                                        "encoder": encoder,
                                        "condition_a": condition_a,
                                        "condition_b": condition_b,
                                        "stage": stage,
                                        "mode_a": mode_a,
                                        "mode_b": mode_b,
                                        "index_a": index_a,
                                        "index_b": index_b,
                                        "source_index_a": SOURCE_START[condition_a] + index_a,
                                        "source_index_b": SOURCE_START[condition_b] + index_b,
                                        "seed_a": seeds_a[index_a],
                                        "seed_b": seeds_b[index_b],
                                        "category": seed_category(index_a, index_b, seeds_a[index_a], seeds_b[index_b]),
                                        "energy_a": float(summary["energy_reference"]),
                                        "energy_b": float(summary["energy_probe"][index_b]),
                                        **scored,
                                    })
                                if (
                                    device_a == "D01" and device_b == "D02" and encoder == "svt"
                                    and condition_a == "C" and condition_b == "C" and stage == "W2"
                                    and index_a == 0 and index_b == 0 and mode_a == mode_b
                                ):
                                    representative[f"{mode_a}_{mode_b}"] = correlation_surface(left[0], right[0])
                        key = f"{device_a}_{device_b}_{encoder}_{condition_a}_{condition_b}_{stage}_{mode_a}_{mode_b}"
                        matrix_store[key + "_ncc"] = ncc_matrix
                        matrix_store[key + "_pce_fixed"] = fixed
                        matrix_store[key + "_pce_peak"] = peak
                    for stage_mode in ("off",):
                        pass
                    delta_a = loaded[(device_a, "on")].astype(np.float64) - loaded[(device_a, "off")].astype(np.float64)
                    delta_b = loaded[(device_b, "on")].astype(np.float64) - loaded[(device_b, "off")].astype(np.float64)
                    count = min(delta_a.shape[0], delta_b.shape[0])
                    for index in range(count):
                        delta_rows.append({
                            "row_kind": "paired_residual_change",
                            "device_a": device_a,
                            "device_b": device_b,
                            "encoder": encoder,
                            "condition_a": condition_a,
                            "condition_b": condition_b,
                            "stage": stage,
                            "index": index,
                            "source_index_a": SOURCE_START[condition_a] + index,
                            "source_index_b": SOURCE_START[condition_b] + index,
                            "seed_a": seeds_a[index],
                            "seed_b": seeds_b[index] if index < len(seeds_b) else None,
                            "category": seed_category(index, index, seeds_a[index], seeds_b[index] if index < len(seeds_b) else None),
                            "delta_ncc": paired_change_correlation(delta_a[index], delta_b[index]),
                            "delta_energy_a": residual_energy(delta_a[index]),
                            "delta_energy_b": residual_energy(delta_b[index]),
                            "delta_mean_abs_a": float(np.mean(np.abs(delta_a[index]))),
                            "delta_mean_abs_b": float(np.mean(np.abs(delta_b[index]))),
                        })

    fingerprint_rows = []
    fingerprint_dir = R2A / "fingerprints" / "archived"
    fingerprint_dir.mkdir(parents=True, exist_ok=True)
    cache = {}
    for device in DEVICES:
        for encoder in ENCODERS:
            for condition in ARCHIVED_CONDITIONS:
                for mode in ("off", "on"):
                    rgb = load_stage(f"{device}_{encoder}_{condition}", mode)["rgb"]
                    images = [rgb[index] for index in range(rgb.shape[0])]
                    prefixes = fingerprint_prefixes(images, PREFIXES)
                    for count, estimate in prefixes.items():
                        path = fingerprint_dir / f"{device}_{encoder}_{condition}_{mode}_n{count}.npy"
                        np.save(path, estimate)
                        cache[(device, encoder, condition, mode, count)] = estimate
                        log(f"FINGERPRINT {path.name}")

    for device_a, device_b in PAIRS:
        for encoder in ENCODERS:
            for condition_a, condition_b in CONTRASTS:
                for count in PREFIXES:
                    if count > condition_frames(condition_a) or count > condition_frames(condition_b):
                        continue
                    seeds_a = [item["effective_seed"] for item in metas[(device_a, encoder, condition_a)]["frames"][:count]]
                    seeds_b = [item["effective_seed"] for item in metas[(device_b, encoder, condition_b)]["frames"][:count]]
                    equal = 0
                    known = 0
                    for seed_a, seed_b in zip(seeds_a, seeds_b):
                        if seed_a is not None and seed_b is not None:
                            known += 1
                            equal += int(seed_a == seed_b)
                    for mode_a, mode_b in MODE_PAIRS:
                        left = cache[(device_a, encoder, condition_a, mode_a, count)]
                        right = cache[(device_b, encoder, condition_b, mode_b, count)]
                        before_l = left.copy()
                        before_r = right.copy()
                        from pce_scores import score_pair
                        scored = score_pair(left, right, with_upstream=True)
                        if not np.array_equal(before_l, left) or not np.array_equal(before_r, right):
                            raise RuntimeError("scoring modified a stored fingerprint")
                        fingerprint_rows.append({
                            "device_a": device_a,
                            "device_b": device_b,
                            "encoder": encoder,
                            "condition_a": condition_a,
                            "condition_b": condition_b,
                            "mode_a": mode_a,
                            "mode_b": mode_b,
                            "frames": count,
                            "equal_seed_count": equal,
                            "seed_known_pairs": known,
                            "norm_a": float(np.linalg.norm(left)),
                            "norm_b": float(np.linalg.norm(right)),
                            **scored,
                        })

    # Category medians are derived from the stored cells. They are not a second experiment.
    groups = {}
    for row in cell_rows:
        if row["index_a"] != row["index_b"]:
            continue
        key = (
            row["device_a"], row["device_b"], row["encoder"], row["condition_a"], row["condition_b"],
            row["stage"], row["mode_a"], row["mode_b"], row["category"],
        )
        groups.setdefault(key, []).append(row["ncc"])
    summary_rows = []
    for key, values in groups.items():
        summary_rows.append({
            "row_kind": "same_position_median_ncc",
            "device_a": key[0], "device_b": key[1], "encoder": key[2],
            "condition_a": key[3], "condition_b": key[4], "stage": key[5],
            "mode_a": key[6], "mode_b": key[7], "category": key[8],
            "n": len(values), "ncc": median_defined(values),
        })

    from scoring import factorial_contrast

    factorial_rows = []
    index = {}
    for row in fingerprint_rows:
        index[(
            row["device_a"], row["device_b"], row["encoder"], row["condition_a"], row["condition_b"],
            row["frames"], row["mode_a"], row["mode_b"],
        )] = row
    for device_a, device_b in PAIRS:
        for encoder in ENCODERS:
            for condition_a, condition_b in CONTRASTS:
                for count in PREFIXES:
                    for field in ("ncc", "pce_fixed", "pce_peak", "pce_upstream"):
                        def value(mode_a, mode_b, field=field, count=count):
                            found = index.get((
                                device_a, device_b, encoder, condition_a, condition_b,
                                count, mode_a, mode_b,
                            ))
                            return None if found is None else found[field]

                        contrast = factorial_contrast(
                            value("off", "off"), value("on", "off"), value("off", "on"), value("on", "on")
                        )
                        factorial_rows.append({
                            "study": "archived_fingerprint",
                            "device_a": device_a,
                            "device_b": device_b,
                            "genuine": False,
                            "encoder": encoder,
                            "condition_a": condition_a,
                            "condition_b": condition_b,
                            "frames": count,
                            "score": field,
                            **contrast,
                        })

    out_dir = R2A / "results"
    write_csv(out_dir / "archived_cross_device_scores.csv", cell_rows + delta_rows + summary_rows)
    write_csv(out_dir / "archived_fingerprint_scores.csv", fingerprint_rows)
    numeric = {}
    for key, value in matrix_store.items():
        out = np.full(value.shape, np.nan, dtype=np.float64)
        for i in range(value.shape[0]):
            for j in range(value.shape[1]):
                if value[i, j] is not None:
                    out[i, j] = value[i, j]
        numeric[key] = out
    np.savez_compressed(out_dir / "archived_score_matrices.npz", **numeric)
    surface_dir = R2A / "witnesses" / "surfaces"
    surface_dir.mkdir(parents=True, exist_ok=True)
    for name, surface in representative.items():
        np.save(surface_dir / f"D01_D02_svt_C_W2_{name}_index0.npy", surface)
    write_csv(out_dir / "archived_factorial_contrasts.csv", factorial_rows)
    write_json(out_dir / "part_a_counts.json", {
        "cell_rows": len(cell_rows),
        "delta_rows": len(delta_rows),
        "fingerprint_rows": len(fingerprint_rows),
        "factorial_rows": len(factorial_rows),
        "streams": len(metas),
    })
    log(f"PART_A cells={len(cell_rows)} fingerprints={len(fingerprint_rows)}")
    return {"cells": len(cell_rows), "fingerprints": len(fingerprint_rows), "factorial": factorial_rows}
