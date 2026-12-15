"""Multi-recording enrollment and independent probe fingerprints.

The reference is one upstream running sum over R1 and then R2.
It is not the average of two normalized fingerprints.
The secondary reference repeats that construction on R1[:48] then R2[:48].
That secondary bank is not a prefix of the 192-frame sum.
"""

from __future__ import annotations

import json

import numpy as np

from .canonical import load_rgb_frames
from .common import ARRAYS, FINGERPRINTS, RESULTS, log, read_csv, sha256_file, write_csv, write_json
from .rules import (
    DEVICE_LABELS,
    ENROLLMENT_ROLES,
    HEIGHT,
    KEEP_FRAMES,
    MODELS,
    PROBE_ROLES,
    REPRESENTATIONS,
    SECONDARY_FRAMES,
    WIDTH,
    device_key,
    recording_id,
)


def build_all() -> None:
    from r2b.prnu_local import adapter, module, w2_from_residual
    from r2b.rules import LEVELS, SIGMA

    selection = {row["recording_id"]: row for row in read_csv(RESULTS / "registered_source_selection.csv")}
    ranges = {(row["recording_id"], row["profile_id"]): row["decoded_range_mode"] for row in read_csv(RESULTS / "encoder_manifest.csv")}
    prnu = module()
    finish = adapter().finish_fingerprint
    manifest = []
    for model in MODELS:
        for device_id in DEVICE_LABELS:
            key = device_key(model["model_id"], device_id)
            log(f"fingerprints {key}")
            from .common import check_budget
            check_budget(f"fingerprints {key}")
            for rep in REPRESENTATIONS:
                _device_representation(selection, ranges, key, model["model_id"], device_id, rep, prnu, w2_from_residual, LEVELS, SIGMA, finish, manifest)
    write_csv(RESULTS / "fingerprint_manifest.csv", manifest)
    _fingerprint_equality()


def _device_representation(selection, ranges, device, model_id, device_id, rep, prnu, w2_from_residual, levels, sigma, finish, manifest) -> None:
    r1 = selection[recording_id(model_id, device_id, "R1")]
    r2 = selection[recording_id(model_id, device_id, "R2")]
    r1_frames = _frames(r1, rep, ranges)
    r1_sum, r1_sum48, _ = _consume(r1, rep, r1_frames, None, None, prnu, w2_from_residual, levels, sigma, finish, manifest)
    _consume(r2, rep, _frames(r2, rep, ranges), r1_sum, r1_sum48, prnu, w2_from_residual, levels, sigma, finish, manifest)
    for role in PROBE_ROLES:
        row = selection[recording_id(model_id, device_id, role)]
        _consume(row, rep, _frames(row, rep, ranges), None, None, prnu, w2_from_residual, levels, sigma, finish, manifest)


def _frames(row: dict, rep: str, ranges: dict):
    path, mode = _source(row, rep, ranges)
    digest = sha256_file(path)
    sidecar = ARRAYS / "w2" / f"{row['recording_id']}_{rep}.json"
    if sidecar.exists() and _complete(row, rep):
        previous = json.loads(sidecar.read_text(encoding="utf-8"))
        if previous.get("source_sha256") == digest and previous.get("range_mode") == mode:
            return ("reuse", previous, path, mode, digest)
    return ("compute", None, path, mode, digest)


def _source(row: dict, rep: str, ranges: dict):
    if rep == "N":
        return ARRAYS / "canonical" / f"{row['recording_id']}.yuv", row["range_mode"]
    profile = "E0-Q18" if rep == "E0" else "E1-Q18-D0"
    mode_name = "on" if rep == "G" else "off"
    path = ARRAYS / "decoded" / f"{row['recording_id']}_{profile}_{mode_name}.yuv"
    return path, ranges[(row["recording_id"], profile)]


def _complete(row: dict, rep: str) -> bool:
    role = row["role"]
    expected = []
    if role == "R1":
        expected = [(FINGERPRINTS / "primary" / f"{row['recording_id']}_{rep}_recording96.npy",)]
    elif role == "R2":
        expected = [
            (FINGERPRINTS / "primary" / f"{row['device_key']}_{rep}_ref192.npy",),
            (FINGERPRINTS / "secondary" / f"{row['device_key']}_{rep}_ref96.npy",),
            (FINGERPRINTS / "primary" / f"{row['recording_id']}_{rep}_recording96.npy",),
        ]
    else:
        expected = [
            (FINGERPRINTS / "primary" / f"{row['recording_id']}_{rep}_probe96.npy",),
            (FINGERPRINTS / "secondary" / f"{row['recording_id']}_{rep}_probe48.npy",),
        ]
    w2 = ARRAYS / "w2" / f"{row['recording_id']}_{rep}.npy"
    return w2.exists() and all(path.exists() for group in expected for path in group)


def _consume(row, rep, loaded, continued, continued48, prnu, w2_from_residual, levels, sigma, finish, manifest):
    kind, previous, path, mode, digest = loaded
    if kind == "reuse" and row["role"] == "R1":
        state_ready = (FINGERPRINTS / "state" / f"{row['device_key']}_{rep}_96.npz").exists() and (
            FINGERPRINTS / "state" / f"{row['device_key']}_{rep}_48.npz"
        ).exists()
        if not state_ready:
            kind = "compute"
            previous = None
    if kind == "reuse":
        log(f"reuse fingerprint {row['recording_id']} {rep}")
        manifest.extend(previous["manifest_rows"])
        if row["role"] == "R1":
            return _load_state(row["device_key"], rep, 96), _load_state(row["device_key"], rep, 48), None
        return None, None, None
    log(f"extract {row['recording_id']} {rep}")
    frames = load_rgb_frames(path, mode, KEEP_FRAMES)
    if continued is None:
        sum_residual = np.zeros((HEIGHT, WIDTH, 3), np.float32)
        sum_norm = np.zeros((HEIGHT, WIDTH, 3), np.float32)
    else:
        sum_residual = continued[0].copy()
        sum_norm = continued[1].copy()
    if row["role"] == "R2":
        secondary_residual = continued48[0].copy()
        secondary_norm = continued48[1].copy()
        own_residual = np.zeros((HEIGHT, WIDTH, 3), np.float32)
        own_norm = np.zeros((HEIGHT, WIDTH, 3), np.float32)
    else:
        secondary_residual = secondary_norm = own_residual = own_norm = None
    snapshot48 = None
    w2s = []
    for index, image in enumerate(frames):
        if image.dtype != np.uint8 or image.shape != (HEIGHT, WIDTH, 3):
            raise RuntimeError(f"bad frame {row['recording_id']} {rep}")
        residual = prnu.noise_extract(image, levels, sigma)
        contribution = (residual * image / 255.0).astype(np.float32)
        norm = (prnu.inten_scale(image) * prnu.saturation(image)) ** 2
        sum_residual += contribution
        sum_norm += norm
        if row["role"] == "R2":
            own_residual += contribution
            own_norm += norm
            if index < SECONDARY_FRAMES:
                secondary_residual += contribution
                secondary_norm += norm
        elif index + 1 == SECONDARY_FRAMES:
            snapshot48 = (sum_residual.copy(), sum_norm.copy())
        w2s.append(w2_from_residual(residual))
    np.save(ARRAYS / "w2" / f"{row['recording_id']}_{rep}.npy", np.stack(w2s).astype(np.float32))
    rows = []
    if row["role"] == "R1":
        rows.append(_save(finish(sum_residual, sum_norm), f"{row['recording_id']}_{rep}_recording96", "recording96", row, rep, digest))
        _save_state(row["device_key"], rep, 48, snapshot48[0], snapshot48[1])
        _save_state(row["device_key"], rep, 96, sum_residual, sum_norm)
    elif row["role"] == "R2":
        rows.append(_save(finish(sum_residual, sum_norm), f"{row['device_key']}_{rep}_ref192", "ref192", row, rep, digest))
        rows.append(_save(finish(secondary_residual, secondary_norm), f"{row['device_key']}_{rep}_ref96", "ref96", row, rep, digest))
        rows.append(_save(finish(own_residual, own_norm), f"{row['recording_id']}_{rep}_recording96", "recording96", row, rep, digest))
    else:
        rows.append(_save(finish(sum_residual, sum_norm), f"{row['recording_id']}_{rep}_probe96", "probe96", row, rep, digest))
        rows.append(_save(finish(*snapshot48), f"{row['recording_id']}_{rep}_probe48", "probe48", row, rep, digest))
    write_json(ARRAYS / "w2" / f"{row['recording_id']}_{rep}.json", {
        "source_sha256": digest,
        "range_mode": mode,
        "manifest_rows": rows,
        "role": row["role"],
    })
    manifest.extend(rows)
    if row["role"] == "R1":
        return (sum_residual, sum_norm), snapshot48, None
    return None, None, None


def _save(array, name: str, bank: str, row: dict, rep: str, source_sha: str) -> dict:
    folder = FINGERPRINTS / ("secondary" if bank in {"probe48", "ref96"} else "primary")
    path = folder / f"{name}.npy"
    array = np.array(array, dtype=np.float32, copy=True)
    np.save(path, array)
    return {
        "name": name,
        "bank": bank,
        "representation": rep,
        "recording_id": row["recording_id"],
        "device_key": row["device_key"],
        "model_id": row["model_id"],
        "device_id": row["device_id"],
        "role": row["role"],
        "relative_path": str(path.relative_to(path.parents[4])),
        "sha256": sha256_file(path),
        "norm": float(np.linalg.norm(array.astype(np.float64))),
        "source_sha256": source_sha,
        "shape": "x".join(str(value) for value in array.shape),
    }


def _save_state(device: str, rep: str, count: int, residual, norm) -> None:
    np.savez(FINGERPRINTS / "state" / f"{device}_{rep}_{count}.npz", residual=residual, norm=norm)


def _load_state(device: str, rep: str, count: int):
    payload = np.load(FINGERPRINTS / "state" / f"{device}_{rep}_{count}.npz")
    return payload["residual"], payload["norm"]


def _fingerprint_equality() -> None:
    rows = []
    for row in read_csv(RESULTS / "registered_source_selection.csv"):
        kind = "recording96" if row["role"] in ENROLLMENT_ROLES else "probe96"
        e0 = np.load(FINGERPRINTS / "primary" / f"{row['recording_id']}_E0_{kind}.npy")
        base = np.load(FINGERPRINTS / "primary" / f"{row['recording_id']}_B_{kind}.npy")
        diff = e0.astype(np.float64) - base.astype(np.float64)
        rows.append({
            "recording_id": row["recording_id"],
            "e0_vs_e1_off_fingerprint_equal": bool(np.array_equal(e0, base)),
            "fingerprint_max_abs": float(np.max(np.abs(diff))),
        })
    by_id = {row["recording_id"]: row for row in rows}
    matched_path = RESULTS / "matched_base_reconstruction_results.csv"
    matched = read_csv(matched_path)
    for row in matched:
        extra = by_id[row["recording_id"]]
        row["e0_vs_e1_off_fingerprint_equal"] = extra["e0_vs_e1_off_fingerprint_equal"]
        row["fingerprint_max_abs"] = extra["fingerprint_max_abs"]
    write_csv(matched_path, matched)
    write_csv(RESULTS / "fingerprint_base_equality.csv", rows)
