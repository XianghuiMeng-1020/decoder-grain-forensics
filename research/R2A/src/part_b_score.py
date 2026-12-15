"""Part B scoring. Outcomes are computed only after the freeze revision."""

from __future__ import annotations

import hashlib

import numpy as np

from common import DEVICES, ENCODERS, EVALUATION, PREFIXES, R2A, THRESHOLDS, log, write_csv
from prnu_adapter import fingerprint_prefixes
from scoring import factorial_contrast, median_defined, rank_genuine

FIELDS = ("ncc", "pce_fixed", "pce_peak", "pce_upstream")


def _load_array(name: str, key: str) -> np.ndarray:
    with np.load(R2A / "arrays" / "stages" / f"{name}.npz") as data:
        return np.array(data[key])


def _fingerprints(name: str) -> dict[int, np.ndarray]:
    folder = R2A / "fingerprints" / "independent"
    folder.mkdir(parents=True, exist_ok=True)
    rgb = _load_array(name, "rgb")
    counts = [count for count in PREFIXES if count <= rgb.shape[0]]
    if rgb.shape[0] >= 192:
        counts.append(192)
    built = {}
    complete = True
    for count in counts:
        path = folder / f"{name}_n{count}.npy"
        if path.exists():
            built[count] = np.load(path)
        else:
            complete = False
    if complete:
        return built
    fresh = fingerprint_prefixes([rgb[index] for index in range(rgb.shape[0])], tuple(counts))
    for count, estimate in fresh.items():
        np.save(folder / f"{name}_n{count}.npy", estimate)
        built[count] = estimate
    log("FINGERPRINT " + name)
    return built


def score(ready: list[str]) -> dict:
    from pce_scores import score_pair

    ref = {}
    probe = {}
    for device in DEVICES:
        ref[(device, "N")] = f"native_{device}_flat48"
        ref[(device, "N192")] = f"native_{device}_flat192"
        for encoder in ENCODERS:
            ref[(device, encoder, "B")] = f"{device}_{encoder}_C_off"
            ref[(device, encoder, "G")] = f"{device}_{encoder}_C_on"
            ref[(device, encoder, "E0")] = f"{device}_{encoder}_E0_off"
    for device in ready:
        probe[(device, "N")] = f"native_{device}_outdoor48"
        for encoder in ENCODERS:
            probe[(device, encoder, "B")] = f"probe_{device}_{encoder}_E1_off"
            probe[(device, encoder, "G")] = f"probe_{device}_{encoder}_E1_on"
            probe[(device, encoder, "E0")] = f"probe_{device}_{encoder}_E0_off"
    cache = {}
    manifest = []
    for name in sorted(set(ref.values()) | set(probe.values())):
        cache[name] = _fingerprints(name)
        for count, estimate in cache[name].items():
            manifest.append({
                "name": name,
                "frames": count,
                "norm": float(np.linalg.norm(estimate)),
                "sha256": hashlib.sha256(estimate.tobytes()).hexdigest(),
            })
    write_csv(R2A / "results" / "fingerprint_manifest.csv", manifest)
    configs = [("native", "N", "N")]
    for encoder in ENCODERS:
        for pair in (("N", "B"), ("N", "G"), ("E0", "E0"), ("B", "B"), ("G", "B"), ("B", "G"), ("G", "G")):
            configs.append((encoder, pair[0], pair[1]))
    frame_rows = []
    fp_rows = []
    residual_cache = {}

    def ref_name(device, encoder, kind):
        if kind in ("N", "N192"):
            return ref[(device, kind)]
        return ref[(device, encoder, kind)]

    def probe_name(device, encoder, kind):
        return probe[(device, kind)] if kind == "N" else probe[(device, encoder, kind)]

    for encoder, ref_kind, probe_kind in configs:
        for ref_device in DEVICES:
            for probe_device in ready:
                left_name = ref_name(ref_device, encoder, ref_kind)
                right_name = probe_name(probe_device, encoder, probe_kind)
                genuine = ref_device == probe_device
                for count in list(PREFIXES):
                    if count not in cache[left_name] or count not in cache[right_name]:
                        continue
                    left = cache[left_name][count]
                    right = cache[right_name][count]
                    copy_l, copy_r = left.copy(), right.copy()
                    scored = score_pair(left, right, True)
                    if not np.array_equal(copy_l, left) or not np.array_equal(copy_r, right):
                        raise RuntimeError("fingerprint mutated")
                    fp_rows.append({
                        "workflow": "F2", "encoder": encoder, "reference_kind": ref_kind, "probe_kind": probe_kind,
                        "reference_device": ref_device, "probe_device": probe_device, "genuine": genuine,
                        "split_reference": "development" if ref_device in ("D01", "D02") else "historical_evaluation",
                        "frames": count, "reference_norm": float(np.linalg.norm(left)),
                        "probe_norm": float(np.linalg.norm(right)), **scored,
                    })
                reference = cache[left_name].get(48)
                if reference is not None:
                    if right_name not in residual_cache:
                        residual_cache[right_name] = _load_array(right_name, "W2")
                    residual = residual_cache[right_name]
                    for index in range(residual.shape[0]):
                        scored = score_pair(reference, residual[index], True)
                        frame_rows.append({
                            "workflow": "F1", "encoder": encoder, "reference_kind": ref_kind, "probe_kind": probe_kind,
                            "reference_device": ref_device, "probe_device": probe_device, "genuine": genuine,
                            "frame_index": index, "reference_frames": 48, **scored,
                        })
    for ref_device in DEVICES:
        for probe_device in ready:
            left = cache[ref_name(ref_device, "native", "N192")][192]
            right = cache[probe_name(probe_device, "native", "N")][48]
            scored = score_pair(left, right, True)
            fp_rows.append({
                "workflow": "F2", "encoder": "native", "reference_kind": "N192", "probe_kind": "N",
                "reference_device": ref_device, "probe_device": probe_device, "genuine": ref_device == probe_device,
                "split_reference": "development" if ref_device in ("D01", "D02") else "historical_evaluation",
                "frames": 192, "reference_norm": float(np.linalg.norm(left)),
                "probe_norm": float(np.linalg.norm(right)), **scored,
            })
    write_csv(R2A / "results" / "independent_capture_frame_scores.csv", frame_rows)
    write_csv(R2A / "results" / "independent_capture_fingerprint_scores.csv", fp_rows)
    _finish(frame_rows, fp_rows, ready)
    return {"frames": len(frame_rows), "fingerprints": len(fp_rows)}


def _finish(frame_rows, fp_rows, ready) -> None:
    matrices = {}
    for row in fp_rows:
        key = f"{row['encoder']}_{row['reference_kind']}_{row['probe_kind']}_f{row['frames']}_{row['workflow']}"
        for field in FIELDS:
            matrix = matrices.setdefault(key + "_" + field, np.full((len(DEVICES), len(DEVICES)), np.nan))
            value = row[field]
            if value is not None:
                matrix[DEVICES.index(row["reference_device"]), DEVICES.index(row["probe_device"])] = value
    np.savez(R2A / "results" / "genuine_impostor_score_matrices.npz", **matrices)
    ranking_rows, crossing_rows, quality_rows, contrast_rows, aggregation = [], [], [], [], []
    grouped = {}
    for row in fp_rows:
        grouped.setdefault((row["encoder"], row["reference_kind"], row["probe_kind"], row["frames"], row["probe_device"]), []).append(row)
    for key, rows in grouped.items():
        encoder, ref_kind, probe_kind, frames, probe_device = key
        for field in FIELDS:
            genuine_row = next(item for item in rows if item["genuine"])
            impostors = [item[field] for item in rows if not item["genuine"]]
            ranked = rank_genuine(genuine_row[field], impostors)
            record = {
                "workflow": "F2", "encoder": encoder, "reference_kind": ref_kind, "probe_kind": probe_kind,
                "frames": frames, "probe_device": probe_device, "score": field,
                "evaluation_subset": probe_device in EVALUATION,
                "available_references": sum(not item["genuine"] for item in rows) + 1,
                "available_probes": len(ready), **ranked,
            }
            ranking_rows.append(record)
            if ref_kind in ("N", "N192") and probe_kind == "N":
                quality_rows.append(record)
            if field.startswith("pce"):
                for threshold in THRESHOLDS:
                    crossing_rows.append({
                        "workflow": "F2", "encoder": encoder, "reference_kind": ref_kind, "probe_kind": probe_kind,
                        "frames": frames, "probe_device": probe_device, "score": field, "threshold": threshold,
                        "impostor_crossings": sum(value is not None and value >= threshold for value in impostors),
                        "impostor_denominator": len(impostors),
                        "genuine_crosses": ranked["genuine_score"] is not None and ranked["genuine_score"] >= threshold,
                        "label": "diagnostic_threshold_crossing_not_a_calibrated_false_positive",
                    })
    lookup = {}
    for row in fp_rows:
        lookup[(row["encoder"], row["reference_kind"], row["probe_kind"], row["frames"], row["reference_device"], row["probe_device"])] = row
    for encoder in ENCODERS:
        for frames in PREFIXES:
            for ref_device in DEVICES:
                for probe_device in ready:
                    for field in FIELDS:
                        def pick(ref_kind, probe_kind, field=field, frames=frames, ref_device=ref_device, probe_device=probe_device, encoder=encoder):
                            found = lookup.get((encoder, ref_kind, probe_kind, frames, ref_device, probe_device))
                            return None if found is None else found[field]
                        contrast = factorial_contrast(pick("B", "B"), pick("G", "B"), pick("B", "G"), pick("G", "G"))
                        contrast_rows.append({
                            "study": "independent_capture", "workflow": "F2", "encoder": encoder, "frames": frames,
                            "reference_device": ref_device, "probe_device": probe_device,
                            "genuine": ref_device == probe_device, "score": field, **contrast,
                        })
    groups = {}
    for row in frame_rows:
        groups.setdefault((row["encoder"], row["reference_kind"], row["probe_kind"], row["reference_device"], row["probe_device"]), []).append(row)
    for key, rows in groups.items():
        aggregation.append({
            "workflow": "F1_median", "encoder": key[0], "reference_kind": key[1], "probe_kind": key[2],
            "reference_device": key[3], "probe_device": key[4], "frames": 48,
            "ncc": median_defined(row["ncc"] for row in rows),
            "pce_fixed": median_defined(row["pce_fixed"] for row in rows),
            "pce_peak": median_defined(row["pce_peak"] for row in rows),
            "pce_upstream": median_defined(row["pce_upstream"] for row in rows),
        })
    for row in fp_rows:
        aggregation.append({
            "workflow": "F2", "encoder": row["encoder"], "reference_kind": row["reference_kind"], "probe_kind": row["probe_kind"],
            "reference_device": row["reference_device"], "probe_device": row["probe_device"], "frames": row["frames"],
            "ncc": row["ncc"], "pce_fixed": row["pce_fixed"], "pce_peak": row["pce_peak"], "pce_upstream": row["pce_upstream"],
        })
    write_csv(R2A / "results" / "genuine_device_rankings.csv", ranking_rows)
    write_csv(R2A / "results" / "diagnostic_threshold_crossings.csv", crossing_rows)
    write_csv(R2A / "results" / "native_reference_quality_results.csv", quality_rows)
    write_csv(R2A / "results" / "aggregation_results.csv", aggregation)
    write_csv(R2A / "results" / "independent_factorial_contrasts.csv", contrast_rows)
