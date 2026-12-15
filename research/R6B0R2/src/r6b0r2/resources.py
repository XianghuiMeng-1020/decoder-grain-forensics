"""Objective resource audit. Matching scores are not an input."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from r6b0.inventory import classify, load_official_urls
from r6b0.media import display_geometry, probe_video, read_image
from r6b0.protocol import DEVICES, ENROLLMENT_COUNT, ENROLLMENT_START

from .acquire import acquire, destination_for
from .common import NATIVE_ROOT, log, sha256_file

MODAL = {
    "D02": (2448, 3264),
    "D06": (2448, 3264),
    "D05": (2448, 3264),
    "D14": (2448, 3264),
    "D15": (2448, 3264),
    "D20": (1936, 2592),
}


def device_map() -> dict:
    return {device["device_id"]: device for device in DEVICES}


def inventory_records() -> list[dict]:
    urls = load_official_urls()
    rows = []
    for device in DEVICES:
        classes = classify(device, urls[device["device_id"]])
        for bucket, items in classes.items():
            for index, item in enumerate(items):
                path = destination_for(device["device_id"], item["relative_path"])
                partial = path.with_suffix(path.suffix + ".part")
                status = "absent"
                digest = ""
                size = 0
                if path.exists() and path.stat().st_size > 0:
                    status = "complete_local"
                    size = path.stat().st_size
                    digest = sha256_file(path)
                elif partial.exists():
                    status = "partial"
                    size = partial.stat().st_size
                rows.append(
                    {
                        "device_id": device["device_id"],
                        "official_dirname": device["official_dirname"],
                        "relative_path": item["relative_path"],
                        "url": item["url"],
                        "resource_class": item["resource_class"],
                        "capture_mode": item.get("capture_mode", "still_image"),
                        "scenario": item.get("scenario", "flat_image"),
                        "order_index": index,
                        "selection_key": item["selection_key"],
                        "download_status": status,
                        "bytes": size,
                        "sha256": digest,
                        "inventory_label": "reconstructed_from_official_VISION_files_txt_during_R6B0R2",
                    }
                )
    return rows


def audit_d20_images() -> list[dict]:
    device = device_map()["D20"]
    candidates = classify(device, load_official_urls()["D20"])["flat_images"]
    local = {path.name: path for path in (NATIVE_ROOT / "D20" / "images" / "flat").glob("*.jpg")}
    rows = []
    for index, candidate in enumerate(candidates):
        path = local.get(Path(candidate["relative_path"]).name)
        if path is None:
            continue
        array, geometry = read_image(path)
        shape = (geometry["display_height"], geometry["display_width"])
        swapped = geometry["exif_orientation"] in {5, 6, 7, 8}
        reason = ""
        eligible = shape == MODAL["D20"]
        if not eligible:
            reason = f"displayed geometry {shape} differs from the modal displayed geometry {MODAL['D20']}; EXIF orientation {geometry['exif_orientation']} {'swaps' if swapped else 'does not swap'} stored axes"
        rows.append(
            {
                "inventory_order": index,
                "relative_path": candidate["relative_path"],
                "selection_key": candidate["selection_key"],
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
                "readable": True,
                "stored_width": geometry["stored_width"],
                "stored_height": geometry["stored_height"],
                "exif_orientation": geometry["exif_orientation"],
                "display_width": geometry["display_width"],
                "display_height": geometry["display_height"],
                "array_shape": "x".join(str(value) for value in array.shape),
                "historical_rejection_correct": (not eligible),
                "eligible": eligible,
                "rejection_reason": reason,
                "cause": "legitimate_capture_orientation" if not eligible else "",
            }
        )
    return rows


def image_bank(device_id: str, limit: int) -> list[dict]:
    device = device_map()[device_id]
    selected = []
    for candidate in classify(device, load_official_urls()[device_id])["flat_images"]:
        path = destination_for(device_id, candidate["relative_path"])
        if not path.exists():
            continue
        _array, geometry = read_image(path)
        shape = (geometry["display_height"], geometry["display_width"])
        if shape != MODAL[device_id]:
            continue
        selected.append({**candidate, **geometry, "path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path), "eligible": True})
        if len(selected) == limit:
            break
    return selected


def _ffprobe_side(path: Path) -> dict:
    completed = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams", "-of", "json", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    stream = json.loads(completed.stdout)["streams"][0]
    side = (stream.get("side_data_list") or [{}])[0]
    return {
        "stored_width": int(stream["width"]),
        "stored_height": int(stream["height"]),
        "rotation": side.get("rotation"),
        "displaymatrix": side.get("displaymatrix"),
    }


def video_geometry(path: Path) -> dict:
    probed = probe_video(path)
    side = _ffprobe_side(path)
    width, height = display_geometry(path)
    return {
        **probed,
        "ffprobe_rotation": side.get("rotation"),
        "displaymatrix": side.get("displaymatrix"),
        "autorotated_display_width": width,
        "autorotated_display_height": height,
        "canonical_array_shape": f"{height}x{width}",
    }


def register_local_videos(device_id: str) -> tuple[dict, list[dict]]:
    device = device_map()[device_id]
    classes = classify(device, load_official_urls()[device_id])
    rejected = []
    flat = _first_local(device_id, classes["flat_videos"], rejected, ENROLLMENT_START + ENROLLMENT_COUNT, "flat_enrollment")
    calibration, evaluation = _stills(device_id, classes["still_videos"], rejected)
    move = _first_local(device_id, classes["move_videos"], rejected, 10, "move_evaluation")
    assigned = {"flat_enrollment": flat, "still_calibration": calibration, "still_evaluation": evaluation, "move_evaluation": move}
    for role, row in assigned.items():
        if row is not None:
            row["assignment"] = role
            log(f"{device_id} {role} {row['relative_path']} frames {row.get('frame_count')}")
        else:
            log(f"{device_id} missing {role}")
    return assigned, rejected


def _first_local(device_id, candidates, rejected, minimum_frames, role):
    for candidate in candidates:
        path = destination_for(device_id, candidate["relative_path"])
        if not path.exists():
            rejected.append({**candidate, "assignment_attempt": role, "eligible": False, "reason": "not downloaded; later hash-ordered candidates were not substituted"})
            return None
        try:
            geometry = video_geometry(path)
        except Exception as error:
            rejected.append({**candidate, "assignment_attempt": role, "eligible": False, "reason": f"undecodable video: {error}"})
            continue
        if geometry["frame_count"] < minimum_frames:
            rejected.append({**candidate, **geometry, "assignment_attempt": role, "eligible": False, "reason": "insufficient frame count"})
            continue
        return {**candidate, **geometry, "path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path), "eligible": True}
    return None


def _stills(device_id, candidates, rejected):
    accepted = []
    for candidate in candidates:
        path = destination_for(device_id, candidate["relative_path"])
        if not path.exists():
            rejected.append({**candidate, "reason": "not downloaded; later hash-ordered still videos were not substituted", "eligible": False})
            break
        try:
            geometry = video_geometry(path)
        except Exception as error:
            rejected.append({**candidate, "reason": f"undecodable video: {error}", "eligible": False})
            continue
        if geometry["frame_count"] < 10:
            rejected.append({**candidate, **geometry, "reason": "insufficient frame count", "eligible": False})
            continue
        accepted.append({**candidate, **geometry, "path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path), "eligible": True})
        if len(accepted) >= 2 and any(row["scenario"] != accepted[0]["scenario"] for row in accepted[1:]):
            break
    if not accepted:
        return None, None
    calibration = accepted[0]
    others = [row for row in accepted[1:] if row["scenario"] != calibration["scenario"]]
    if others:
        return calibration, others[0]
    if len(accepted) > 1:
        evaluation = accepted[1]
        evaluation["scenario_constraint"] = "only one natural scenario was present among eligible native still videos"
        return calibration, evaluation
    rejected.append({"device_id": device_id, "reason": "no independent still-mode evaluation video", "eligible": False})
    return calibration, None


def download_named(device_id: str, relative_paths: list[str], requests: list[dict]) -> list[dict]:
    device = device_map()[device_id]
    by_path = {item["relative_path"]: item for items in classify(device, load_official_urls()[device_id]).values() for item in items}
    outcomes = []
    for relative_path in relative_paths:
        item = by_path[relative_path]
        outcomes.append(acquire(device_id, relative_path, item["url"], requests))
    return outcomes


def load_rgb_images(rows: list[dict]) -> list[np.ndarray]:
    arrays = []
    for row in rows:
        array, _geometry = read_image(Path(row["path"]))
        arrays.append(array)
    return arrays
