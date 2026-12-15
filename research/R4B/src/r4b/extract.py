"""96-frame fingerprints. Historical pre-crop arrays are reused, not recomputed."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from r4b.common import ARRAYS, FINGERPRINTS, R3A, RESULTS, ROOT, log, relative_to_root, sha256_file, write_csv, write_json
from r4b.protocol import FRAME_POSITIONS, HALF_HEIGHT, HALF_WIDTH, HEIGHT, KEEP_FRAMES, WIDTH
from r4b.yuv import crop_file, resample_file


def extract_all(sources: list[dict]) -> list[dict]:
    from r2b.prnu_local import module, process_sequence
    from r2b.rules import PRNU_COMMIT

    prnu = module()
    commit = prnu.__file__
    rows = []
    for row in sources:
        rows.extend(_recording(row, process_sequence))
        log(f"fingerprints {row['recording_id']}")
    write_csv(RESULTS / "fingerprint_manifest.csv", rows)
    write_json(RESULTS / "prnu_identity.json", {
        "commit": PRNU_COMMIT,
        "module_file": commit,
        "wavelet": "db4",
        "levels": 4,
        "sigma": 5.0,
        "frames": KEEP_FRAMES,
        "positions": list(FRAME_POSITIONS),
    })
    return rows


def _recording(row: dict, process_sequence) -> list[dict]:
    recording = row["recording_id"]
    role = row["role"]
    bank = "recording96" if role == "R1" else "probe96"
    rows = []
    for rep in ("N", "B", "G", "E0"):
        historical = R3A / "fingerprints" / "primary" / f"{recording}_{rep}_{bank}.npy"
        if not historical.exists():
            raise RuntimeError(f"missing historical fingerprint {historical.name}")
        rows.append(_existing(row, "PRECROP_CENTER", rep, historical, "historical_r3a_single_recording_fingerprint", False))
    geometry = _geometry(recording)
    native_full = ARRAYS / "canonical_full" / f"{recording}.yuv"
    origin = ARRAYS / "crops" / f"{recording}_FULL_COMMON_ORIGIN_N.yuv"
    if not origin.exists():
        crop_file(native_full, origin, int(geometry["displayed_width"]), int(geometry["displayed_height"]), 128, 128, WIDTH, HEIGHT, KEEP_FRAMES)
    half_native = ARRAYS / "crops" / f"{recording}_FULL_CENTER_HALF_N.yuv"
    if not half_native.exists():
        resample_file(R3A / "arrays" / "canonical" / f"{recording}.yuv", half_native, WIDTH, HEIGHT, KEEP_FRAMES)
    jobs = [
        ("FULL_CENTER", "N", R3A / "fingerprints" / "primary" / f"{recording}_N_{bank}.npy", "historical_crop_byte_equal_alias", False),
        ("FULL_CENTER", "B", ARRAYS / "crops" / f"{recording}_FULL_CENTER_B.yuv", "extracted", True),
        ("FULL_CENTER", "G", ARRAYS / "crops" / f"{recording}_FULL_CENTER_G.yuv", "extracted", True),
        ("FULL_COMMON_ORIGIN", "N", origin, "extracted", True),
        ("FULL_COMMON_ORIGIN", "B", ARRAYS / "crops" / f"{recording}_FULL_COMMON_ORIGIN_B.yuv", "extracted", True),
        ("FULL_COMMON_ORIGIN", "G", ARRAYS / "crops" / f"{recording}_FULL_COMMON_ORIGIN_G.yuv", "extracted", True),
        ("FULL_CENTER_HALF", "N", half_native, "extracted", True),
        ("FULL_CENTER_HALF", "B", ARRAYS / "crops" / f"{recording}_FULL_CENTER_HALF_B.yuv", "extracted", True),
        ("FULL_CENTER_HALF", "G", ARRAYS / "crops" / f"{recording}_FULL_CENTER_HALF_G.yuv", "extracted", True),
        ("DELIVERY_CENTER", "B", ARRAYS / "crops" / f"{recording}_DELIVERY_CENTER_B.yuv", "extracted", True),
        ("DELIVERY_CENTER", "G", ARRAYS / "crops" / f"{recording}_DELIVERY_CENTER_G.yuv", "extracted", True),
    ]
    for condition, rep, source, basis, compute in jobs:
        if compute:
            rows.append(_compute(row, condition, rep, source, process_sequence, basis))
        else:
            rows.append(_existing(row, condition, rep, source, basis, False))
    rows.extend(_aliases(row, rows))
    return rows


def _aliases(row: dict, rows: list[dict]) -> list[dict]:
    produced = {(item["condition"], item["representation"]): item for item in rows}
    extra = []
    for condition in ("FULL_CENTER", "FULL_COMMON_ORIGIN", "FULL_CENTER_HALF"):
        base = produced.get((condition, "B"))
        e0_crop = ARRAYS / "crops" / f"{row['recording_id']}_{condition}_E0.yuv"
        if base is None or not e0_crop.exists():
            continue
        base_crop = ARRAYS / "crops" / f"{row['recording_id']}_{condition}_B.yuv"
        if sha256_file(e0_crop) == sha256_file(base_crop):
            extra.append(_existing(row, condition, "E0", Path_from(base["relative_path"]), "equality_verified_alias_same_crop_sha256", False))
        else:
            extra.append(_compute(row, condition, "E0", e0_crop, _sequence(), "distinct_stored_e0_crop"))
    precrop_e0 = produced[("PRECROP_CENTER", "E0")]
    precrop_b = produced[("PRECROP_CENTER", "B")]
    precrop_e0["alias_of_b"] = precrop_e0["sha256"] == precrop_b["sha256"]
    return extra


def _sequence():
    from r2b.prnu_local import process_sequence

    return process_sequence


def _compute(row, condition, rep, source, process_sequence, basis) -> dict:
    width, height = (HALF_WIDTH, HALF_HEIGHT) if condition == "FULL_CENTER_HALF" else (WIDTH, HEIGHT)
    (ARRAYS / "w2").mkdir(parents=True, exist_ok=True)
    (ARRAYS / "w2_slices").mkdir(parents=True, exist_ok=True)
    destination = FINGERPRINTS / f"{condition}__{row['recording_id']}__{rep}.npy"
    range_mode = _range_for(source, row)
    w2_path = ARRAYS / "w2" / f"{condition}__{row['recording_id']}__{rep}.npy"
    sidecar = destination.with_suffix(".json")
    source_sha = sha256_file(source)
    if destination.exists() and sidecar.exists() and w2_path.exists():
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
        if meta.get("source_sha256") == source_sha:
            return meta["manifest_row"]
    from r2b.color import yuv420p_to_rgb

    size = width * height * 3 // 2
    payload = source.read_bytes()
    frames = [
        yuv420p_to_rgb(payload[index * size:(index + 1) * size], height, width, range_mode)
        for index in range(KEEP_FRAMES)
    ]
    fingerprints, residuals = process_sequence(frames, (KEEP_FRAMES,))
    array = np.array(fingerprints[KEEP_FRAMES], dtype=np.float32, copy=True)
    np.save(destination, array)
    np.save(w2_path, residuals.astype(np.float32))
    for position in FRAME_POSITIONS:
        np.save(ARRAYS / "w2_slices" / f"{condition}__{row['recording_id']}__{rep}__f{position}.npy", residuals[position].astype(np.float32))
    manifest_row = _existing(row, condition, rep, destination, basis, True)
    manifest_row["source_sha256"] = source_sha
    manifest_row["w2_sha256"] = sha256_file(w2_path)
    manifest_row["shape"] = "x".join(str(value) for value in array.shape)
    write_json(sidecar, {"source_sha256": source_sha, "manifest_row": manifest_row})
    return manifest_row


def _existing(row, condition, rep, path, basis: str, extracted: bool) -> dict:
    array = np.load(path, mmap_mode="r")
    return {
        "recording_id": row["recording_id"],
        "device_key": row["device_key"],
        "model_id": row["model_id"],
        "device_id": row["device_id"],
        "cohort": row["cohort"],
        "role": row["role"],
        "condition": condition,
        "representation": rep,
        "relative_path": relative_to_root(path),
        "sha256": sha256_file(path),
        "basis": basis,
        "independent_extraction": extracted,
        "shape": "x".join(str(value) for value in array.shape),
        "range_mode": row["range_mode"],
    }


def _geometry(recording: str) -> dict:
    from r4b.common import read_csv

    for row in read_csv(RESULTS / "full_resolution_geometry_manifest.csv"):
        if row["recording_id"] == recording:
            return row
    raise KeyError(recording)


def _range_for(source, row: dict) -> str:
    sidecar = Path(source).with_suffix(".range.json")
    if sidecar.exists():
        return json.loads(sidecar.read_text(encoding="utf-8"))["mode"]
    return row["range_mode"]


def Path_from(relative: str):
    return ROOT / relative
