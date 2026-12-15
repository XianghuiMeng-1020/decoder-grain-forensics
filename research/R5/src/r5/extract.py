"""96-frame fingerprints for the four registered FloreView conditions."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from r5.common import ARRAYS, FINGERPRINTS, RESULTS, log, relative_to_root, sha256_file, write_csv, write_json
from r5.protocol import FRAME_POSITIONS, HALF_HEIGHT, HALF_WIDTH, HEIGHT, KEEP_FRAMES, PRNU_COMMIT, WIDTH


def extract_all(sources: list[dict]) -> list[dict]:
    from r2b.prnu_local import process_sequence

    rows = []
    for row in sources:
        rows.extend(_recording(row, process_sequence))
        log(f"fingerprints {row['recording_id']}")
    write_csv(RESULTS / "fingerprint_manifest.csv", rows)
    write_json(RESULTS / "prnu_identity.json", {
        "commit": PRNU_COMMIT,
        "wavelet": "db4",
        "levels": 4,
        "sigma": 5.0,
        "frames": KEEP_FRAMES,
        "positions": list(FRAME_POSITIONS),
    })
    return rows


def _recording(row: dict, process_sequence) -> list[dict]:
    recording = row["recording_id"]
    jobs = []
    for condition in ("FULL_CENTER", "FULL_COMMON_ORIGIN", "FULL_CENTER_HALF"):
        for rep in ("N", "B", "G", "E0"):
            source = ARRAYS / "crops" / f"{recording}_{condition}_{rep}.yuv"
            if source.exists():
                jobs.append((condition, rep, source))
    for rep in ("B", "G"):
        source = ARRAYS / "crops" / f"{recording}_DELIVERY_CENTER_{rep}.yuv"
        jobs.append(("DELIVERY_CENTER", rep, source))
    rows = []
    produced = {}
    for condition, rep, source in jobs:
        if rep == "E0":
            base = produced.get((condition, "B"))
            base_crop = ARRAYS / "crops" / f"{recording}_{condition}_B.yuv"
            if base is not None and base_crop.exists() and sha256_file(source) == sha256_file(base_crop):
                alias = dict(base)
                alias["representation"] = "E0"
                alias["basis"] = "equality_verified_alias_same_crop_sha256"
                alias["independent_extraction"] = False
                alias["source_sha256"] = sha256_file(source)
                rows.append(alias)
                produced[(condition, rep)] = alias
                continue
        item = _compute(row, condition, rep, source, process_sequence)
        rows.append(item)
        produced[(condition, rep)] = item
    return rows


def _compute(row: dict, condition: str, rep: str, source: Path, process_sequence) -> dict:
    width, height = (HALF_WIDTH, HALF_HEIGHT) if condition == "FULL_CENTER_HALF" else (WIDTH, HEIGHT)
    destination = FINGERPRINTS / f"{condition}__{row['recording_id']}__{rep}.npy"
    sidecar = destination.with_suffix(".json")
    source_sha = sha256_file(source)
    if destination.exists() and sidecar.exists():
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
        if meta.get("source_sha256") == source_sha:
            return meta["manifest_row"]
    from r2b.color import yuv420p_to_rgb

    range_mode = json.loads(source.with_suffix(".range.json").read_text(encoding="utf-8"))["mode"]
    size = width * height * 3 // 2
    payload = source.read_bytes()
    frames = [yuv420p_to_rgb(payload[index * size:(index + 1) * size], height, width, range_mode) for index in range(KEEP_FRAMES)]
    fingerprints, residuals = process_sequence(frames, (KEEP_FRAMES,))
    array = np.array(fingerprints[KEEP_FRAMES], dtype=np.float32, copy=True)
    np.save(destination, array)
    mean_path = ARRAYS / "residual_means" / f"{condition}__{row['recording_id']}__{rep}.npy"
    mean_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(mean_path, residuals.mean(axis=0).astype(np.float32))
    for position in FRAME_POSITIONS:
        np.save(ARRAYS / "w2_slices" / f"{condition}__{row['recording_id']}__{rep}__f{position}.npy", residuals[position].astype(np.float32))
    manifest_row = {
        "recording_id": row["recording_id"],
        "device_key": row["device_key"],
        "model_id": row["model_id"],
        "cohort": row["cohort"],
        "role": row["role"],
        "condition": condition,
        "representation": rep,
        "relative_path": relative_to_root(destination),
        "sha256": sha256_file(destination),
        "source_sha256": source_sha,
        "basis": "extracted",
        "independent_extraction": True,
        "shape": "x".join(str(value) for value in array.shape),
        "range_mode": range_mode,
    }
    write_json(sidecar, {"source_sha256": source_sha, "manifest_row": manifest_row})
    return manifest_row
