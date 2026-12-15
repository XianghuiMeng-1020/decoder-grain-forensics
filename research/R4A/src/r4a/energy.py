"""Clarify pooled frame energy and mean-pattern energy without editing R3A tables."""

from __future__ import annotations

import numpy as np

from r4a.common import ROOT, log, read_csv, write_csv, write_json
from r4a.protocol import PI_MEAN_PATTERN_MEDIANS, PREFIXES

RESULTS = ROOT / "research" / "R4A" / "results"
MANIFESTS = ROOT / "research" / "R4A" / "manifests"
ARRAYS = ROOT / "research" / "R3A" / "arrays"
R3A_RESULTS = ROOT / "research" / "R3A" / "results"


def clarify_temporal_energy() -> dict:
    from r3a.rules import HEIGHT, KEEP_FRAMES, WIDTH

    frame_bytes = WIDTH * HEIGHT * 3 // 2
    y_size = WIDTH * HEIGHT
    historical = {row["recording_id"]: row for row in read_csv(R3A_RESULTS / "grain_mechanism_results.csv")}
    rows = []
    for recording, archived in historical.items():
        off = ARRAYS / "decoded" / f"{recording}_E1-Q18-D0_off.yuv"
        on = ARRAYS / "decoded" / f"{recording}_E1-Q18-D0_on.yuv"
        frames = _grain_frames(off, on, KEEP_FRAMES, frame_bytes, y_size)
        item = {
            "recording_id": recording,
            "model_id": archived["model_id"],
            "device_id": archived["device_id"],
            "device_key": archived["device_key"],
            "cohort": archived["cohort"],
            "role": archived["role"],
            "definition_pooled_frame_energy": "mean_t(mean_xy(G_t^2))",
            "definition_mean_pattern_energy": "mean_xy((mean_t(G_t))^2)",
            "historical_field_meaning": "temporal_grain_ms_n is pooled_frame_energy over the prefix, not mean_pattern_energy",
        }
        for count in PREFIXES:
            pooled = float(np.mean(np.mean(np.square(frames[:count]), axis=1)))
            pattern = np.mean(frames[:count], axis=0)
            pattern_energy = float(np.mean(np.square(pattern)))
            historical_value = float(archived[f"temporal_grain_ms_{count}"])
            item[f"pooled_frame_energy_{count}"] = pooled
            item[f"mean_pattern_energy_{count}"] = pattern_energy
            item[f"historical_temporal_grain_ms_{count}"] = historical_value
            item[f"pooled_minus_historical_{count}"] = pooled - historical_value
        rows.append(item)
        log(f"energy {recording}")
    write_csv(RESULTS / "r3a_temporal_energy_clarification.csv", rows)
    medians = {}
    for cohort_name, subset in (
        ("all_recordings", rows),
        ("evaluation", [row for row in rows if row["cohort"] == "evaluation"]),
        ("development", [row for row in rows if row["cohort"] == "development"]),
    ):
        medians[cohort_name] = {"n": len(subset)}
        for count in PREFIXES:
            medians[cohort_name][f"pooled_frame_energy_{count}"] = _median([row[f"pooled_frame_energy_{count}"] for row in subset])
            medians[cohort_name][f"mean_pattern_energy_{count}"] = _median([row[f"mean_pattern_energy_{count}"] for row in subset])
            medians[cohort_name][f"max_abs_pooled_minus_historical_{count}"] = float(np.max(np.abs([row[f"pooled_minus_historical_{count}"] for row in subset])))
    comparison = {}
    for count, approximate in PI_MEAN_PATTERN_MEDIANS.items():
        actual = medians["all_recordings"][f"mean_pattern_energy_{count}"]
        evaluation = medians["evaluation"][f"mean_pattern_energy_{count}"]
        comparison[str(count)] = {
            "pi_approximate_median": approximate,
            "actual_all_recordings_median": actual,
            "actual_evaluation_median": evaluation,
            "all_minus_pi": None if actual is None else actual - approximate,
            "evaluation_minus_pi": None if evaluation is None else evaluation - approximate,
        }
    payload = {
        "historical_table_modified": False,
        "historical_source": "research/R3A/results/grain_mechanism_results.csv",
        "medians": medians,
        "pi_approximate_comparison": comparison,
        "authoritative": "computed arrays",
    }
    write_json(MANIFESTS / "temporal_energy_medians.json", payload)
    return payload


def _grain_frames(off, on, count: int, frame_bytes: int, y_size: int) -> np.ndarray:
    frames = np.empty((count, y_size), dtype=np.float64)
    with off.open("rb") as off_handle, on.open("rb") as on_handle:
        for index in range(count):
            off_handle.seek(index * frame_bytes)
            on_handle.seek(index * frame_bytes)
            off_values = np.frombuffer(off_handle.read(y_size), dtype=np.uint8).astype(np.float64)
            on_values = np.frombuffer(on_handle.read(y_size), dtype=np.uint8).astype(np.float64)
            frames[index] = on_values - off_values
    return frames


def _median(values) -> float | None:
    if not values:
        return None
    return float(np.median(np.asarray(values, dtype=np.float64)))
