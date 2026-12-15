"""Post-freeze synthesis of the registered seed intervention."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from grainlib import DIRECT, PRIVATE, GrainSession, canonical_nonseed
from prepare import R1A, device_record, ensure_ivf, luma_of, sha_bytes, sha_file, stage

DEVICES = ("D01", "D02", "D04", "D06", "D07", "D08")


def run_device(device: str, seed_rows: list[dict], metadata: list[dict]) -> dict:
    item = device_record(device)["conditions"]["E1"]
    ivf = ensure_ivf(device, "E1")
    expected = {
        (int(row["presentation_index"]), int(row["replicate_index"])): int(row["accepted_seed"])
        for row in seed_rows if row["device"] == device
    }
    meta = {
        row["presentation_index"]: row
        for row in metadata if row["source_id"] == device and row["condition"] == "E1"
    }
    bases, natives, shams = [], [], []
    alternatives = {replicate: [] for replicate in range(4)}
    with GrainSession(ivf) as session:
        for index in range(16):
            base, info = session.base(index)
            direct, dinfo = session.synthesize(index, DIRECT, 0, 0)
            sham, sinfo = session.synthesize(index, PRIVATE, 0, 0)
            if sha_bytes(base) != meta[index]["base_sha256"]:
                raise RuntimeError(f"base hash drifted {device} {index}")
            frozen_nonseed = json.dumps(meta[index]["nonseed"], sort_keys=True, separators=(",", ":"))
            if canonical_nonseed(info) != frozen_nonseed or sham != direct:
                raise RuntimeError(f"frozen metadata mismatch {device} {index}")
            if canonical_nonseed(dinfo) != canonical_nonseed(sinfo):
                raise RuntimeError(f"I1 I2 nonseed mismatch {device} {index}")
            for replicate in range(4):
                seed = expected[(index, replicate)]
                rendered, ainfo = session.synthesize(index, PRIVATE, 1, seed)
                if canonical_nonseed(ainfo) != canonical_nonseed(dinfo) or int(ainfo.seed) != seed:
                    raise RuntimeError(f"I3 parameter mismatch {device} {index} {replicate}")
                alternatives[replicate].append(rendered)
            replay, _ = session.synthesize(index, PRIVATE, 1, expected[(index, 0)])
            if replay != alternatives[0][-1]:
                raise RuntimeError(f"alternative replay mismatch {device} {index}")
            repeated, repeated_info = session.base(index)
            if repeated != base or canonical_nonseed(repeated_info) != canonical_nonseed(info):
                raise RuntimeError(f"post-intervention base changed {device} {index}")
            bases.append(base)
            natives.append(direct)
            shams.append(sham)
    with GrainSession(ivf) as fresh:
        for index, base in enumerate(bases):
            fresh_base, fresh_info = fresh.base(index)
            if fresh_base != base or int(fresh_info.seed) != meta[index]["effective_seed"]:
                raise RuntimeError(f"isolated redecode changed {device} {index}")
    base_blob = b"".join(bases)
    native_blob = b"".join(natives)
    if sha_bytes(base_blob) != item["off_raw_yuv_sha256"] or sha_bytes(native_blob) != item["on_raw_yuv_sha256"]:
        raise RuntimeError(f"saved replay hash mismatch {device}")
    base_luma = np.stack([luma_of(frame) for frame in bases])
    native_luma = np.stack([luma_of(frame) for frame in natives])
    sham_luma = np.stack([luma_of(frame) for frame in shams])
    alt_luma = np.stack([
        np.stack([luma_of(frame) for frame in alternatives[replicate]]) for replicate in range(4)
    ])
    historical_path = R1A.parents[1] / item["decoded_path"]
    with np.load(historical_path) as historical:
        historical_off = historical["off"].copy()
        historical_on = historical["on"].copy()
    if not np.array_equal(base_luma, historical_off) or not np.array_equal(native_luma, historical_on):
        raise RuntimeError(f"luma arrays differ from historical npz {device}")
    array_path = R1A / "arrays" / f"{device}_E1_luma.npz"
    array_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        array_path, base_luma=base_luma, native_luma=native_luma,
        sham_luma=sham_luma, alt_luma=alt_luma,
    )
    checkpoint = {
        "device": device, "status": "complete", "bitstream_sha256": item["bitstream_sha256"],
        "base_yuv_sha256": sha_bytes(base_blob), "native_yuv_sha256": sha_bytes(native_blob),
        "sham_yuv_sha256": sha_bytes(b"".join(shams)),
        "alt_yuv_sha256": [sha_bytes(b"".join(alternatives[replicate])) for replicate in range(4)],
        "array_sha256": sha_file(array_path),
        "sham_equals_native": True, "replay_equals_first_alternative": True,
        "base_stable": True, "fresh_session_matches": True,
    }
    (R1A / "logs" / f"checkpoint_{device}.json").write_text(json.dumps(checkpoint, indent=2) + "\n", encoding="utf-8")
    stage("DEVICE_CHECKPOINT", device)
    return {
        "base_luma": base_luma, "native_luma": native_luma, "sham_luma": sham_luma,
        "alt_luma": alt_luma, "checkpoint": checkpoint,
    }


def load_completed(device: str, item: dict):
    checkpoint_path = R1A / "logs" / f"checkpoint_{device}.json"
    array_path = R1A / "arrays" / f"{device}_E1_luma.npz"
    if not checkpoint_path.is_file() or not array_path.is_file():
        return None
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    if checkpoint.get("status") != "complete" or checkpoint.get("bitstream_sha256") != item["bitstream_sha256"]:
        return None
    if checkpoint.get("base_yuv_sha256") != item["off_raw_yuv_sha256"] or checkpoint.get("native_yuv_sha256") != item["on_raw_yuv_sha256"]:
        return None
    if sha_file(array_path) != checkpoint.get("array_sha256"):
        return None
    with np.load(array_path) as data:
        loaded = {key: data[key].copy() for key in ("base_luma", "native_luma", "sham_luma", "alt_luma")}
    loaded["checkpoint"] = checkpoint
    stage("DEVICE_CHECKPOINT_REUSED", device)
    return loaded


def negative_controls() -> list[dict]:
    rows = []
    for device in DEVICES:
        item = device_record(device)["conditions"]["E0"]
        ivf = ensure_ivf(device, "E0")
        differing = 0
        max_abs = 0
        with GrainSession(ivf) as session:
            bases, applied = [], []
            present = 0
            for index in range(16):
                base, info = session.base(index)
                direct, _ = session.synthesize(index, DIRECT, 0, 0)
                private, _ = session.synthesize(index, PRIVATE, 1, 1)
                present += int(info.film_grain_present)
                for rendered in (direct, private):
                    if rendered != base:
                        difference = np.abs(luma_of(rendered).astype(np.int16) - luma_of(base).astype(np.int16))
                        differing += int(np.count_nonzero(difference))
                        max_abs = max(max_abs, int(difference.max()))
                bases.append(base)
                applied.append(direct)
        rows.append({
            "device": device,
            "film_grain_present_frames": present,
            "applied_equals_base": differing == 0 and max_abs == 0,
            "differing_luma_pixels": differing,
            "max_abs_luma_difference": max_abs,
            "historical_off_match": sha_bytes(b"".join(bases)) == item["off_raw_yuv_sha256"],
            "historical_on_match": sha_bytes(b"".join(applied)) == item["on_raw_yuv_sha256"],
            "historical_on_equals_off": item["off_raw_yuv_sha256"] == item["on_raw_yuv_sha256"],
            "clipping_status": "unavailable",
        })
    return rows
