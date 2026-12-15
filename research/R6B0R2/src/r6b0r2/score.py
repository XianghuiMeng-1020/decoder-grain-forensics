"""Matching records. Scientific settings come from the unchanged R6B0 implementation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from r6b0.gates import calibration_threshold, crosses, rank_against
from r6b0.media import extract_rgb_frames, frame_table
from r6b0.protocol import FRAME_BANKS, PRIMARY_FRAME_BANK, VIDEO_SCALE
from r6b0.reference import estimate_reference, frame_residual
from r6b0.scoring import midpoint_scale, score_probe_residuals, score_w0_from_frames

from .common import FINGERPRINTS, ROOT, log, read_json, write_json


def build_image_reference(device_id: str, images: list[np.ndarray], count: int) -> np.ndarray:
    destination = FINGERPRINTS / "references" / f"{device_id}_image_{count}.npy"
    if destination.exists():
        log(f"reuse image reference {destination.name}")
        return np.load(destination)
    log(f"estimate image reference {device_id} n={len(images)}")
    array = estimate_reference(images)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.save(destination, array)
    return array


def load_or_extract_probe(record: dict) -> tuple[dict, dict, list[dict]]:
    digest = record["sha256"][:16]
    local = FINGERPRINTS / "probes" / digest
    historical = ROOT / "research" / "R6B0" / "fingerprints" / "probes" / digest
    for folder in (local, historical):
        meta_path = folder / "meta.json"
        if meta_path.exists():
            meta = read_json(meta_path)
            frames = {int(index): np.load(folder / f"rgb_{index}.npy") for index in meta["indices"]}
            residuals = {int(index): np.load(folder / f"residual_{index}.npy") for index in meta["indices"]}
            return frames, residuals, meta["frames"]
    local.mkdir(parents=True, exist_ok=True)
    log(f"extract probe {record['device_id']} {record['relative_path']}")
    rgb, geometry = extract_rgb_frames(Path(record["path"]), list(range(10)))
    table = frame_table(Path(record["path"]))
    frames, residuals, selected = {}, {}, []
    for index in range(10):
        frames[index] = rgb[index]
        residuals[index] = frame_residual(rgb[index])
        np.save(local / f"rgb_{index}.npy", frames[index])
        np.save(local / f"residual_{index}.npy", residuals[index])
        info = table[index] if index < len(table) else {}
        selected.append(
            {
                "frame_index": index,
                "pts_time": info.get("pts_time"),
                "pict_type": info.get("pict_type"),
                "display_width": geometry["display_width"],
                "display_height": geometry["display_height"],
            }
        )
    write_json(local / "meta.json", {"indices": list(range(10)), "frames": selected, "sha256": record["sha256"]})
    return frames, residuals, selected


def score_probe(reference_devices, probe_device, probe, residuals, aggregates, assignment, phase, count: int) -> list[dict]:
    rows = []
    for reference_device in reference_devices:
        relation = _relation(reference_device, probe_device)
        reference = np.load(FINGERPRINTS / "references" / f"{reference_device['device_id']}_image_{count}.npy")
        for item in score_probe_residuals(reference, residuals, reference_device, "image"):
            rows.append(_row(reference_device, probe_device, probe, "image", item["workflow"], item["frame_bank"], phase, assignment, relation, item, count))
        for bank, _indices in FRAME_BANKS.items():
            scale = midpoint_scale(reference_device)
            w0 = score_w0_from_frames(reference, [], scale, bank, "image", aggregate=aggregates[bank])
            rows.append(_row(reference_device, probe_device, probe, "image", "W0", bank, phase, assignment, relation, w0, count))
    return rows


def probe_aggregates(frames: dict) -> dict:
    return {bank: estimate_reference(frames[index] for index in indices) for bank, indices in FRAME_BANKS.items()}


def _relation(reference_device, probe_device) -> str:
    if reference_device["device_id"] == probe_device["device_id"]:
        return "genuine"
    if reference_device["same_model_group"] == probe_device["same_model_group"]:
        return "same_model_impostor"
    return "different_model_impostor"


def _row(reference_device, probe_device, probe, kind, workflow, bank, phase, assignment, relation, item, count) -> dict:
    return {
        "reference_device": reference_device["device_id"],
        "probe_device": probe_device["device_id"],
        "reference_model": reference_device["model"],
        "probe_model": probe_device["model"],
        "reference_type": kind,
        "reference_source": f"{count}_flat_images",
        "probe_source": probe["relative_path"],
        "probe_sha256": probe["sha256"],
        "capture_mode": probe.get("capture_mode") or ("still" if "still" in assignment else "move"),
        "workflow": workflow,
        "frame_bank": bank,
        "phase": phase,
        "assignment": assignment,
        "search_space": item.get("evaluated_locations"),
        "score": item.get("score"),
        "defined": bool(item.get("defined")),
        "best_frame": item.get("frame_index"),
        "best_block": item.get("block_index"),
        "best_scale": item.get("scale"),
        "best_y": item.get("y"),
        "best_x": item.get("x"),
        "reason": item.get("reason", ""),
        "genuine": relation == "genuine",
        "same_model": relation != "different_model_impostor",
        "relation": relation,
        "resource_branch_count": count,
    }


def thresholds_for(rows: list[dict], device_ids: list[str]) -> dict:
    allowed = set(device_ids)
    output = {}
    for workflow in ("W0", "W1", "W2"):
        selected = [
            row["score"]
            for row in rows
            if row["phase"] == "calibration"
            and row["reference_type"] == "image"
            and row["workflow"] == workflow
            and row["frame_bank"] == PRIMARY_FRAME_BANK
            and row["relation"] != "genuine"
            and row["reference_device"] in allowed
            and row["probe_device"] in allowed
            and row.get("defined")
        ]
        output[f"image_{workflow}"] = calibration_threshold(selected)
    return output


def annotate(rows: list[dict], thresholds: dict, device_ids: list[str]) -> list[dict]:
    allowed = set(device_ids)
    annotated = []
    for row in rows:
        item = dict(row)
        threshold = thresholds.get(f"{row['reference_type']}_{row['workflow']}")
        item["threshold"] = threshold
        item["match"] = bool(crosses(row.get("score"), threshold)) if row["frame_bank"] == PRIMARY_FRAME_BANK else False
        item["rank"] = None
        item["unique_rank_one"] = False
        item["margin"] = None
        item["tie"] = None
        annotated.append(item)
    grouped = {}
    for row in annotated:
        grouped.setdefault((row["reference_type"], row["workflow"], row["frame_bank"], row["probe_device"], row["assignment"]), []).append(row)
    for group in grouped.values():
        visible = [row for row in group if row["reference_device"] in allowed]
        genuine_row = next((row for row in visible if row["reference_device"] == row["probe_device"]), None)
        if genuine_row is None:
            continue
        others = [row.get("score") for row in visible if row["reference_device"] != genuine_row["probe_device"]]
        genuine_row.update(rank_against(genuine_row.get("score"), others))
    return annotated
