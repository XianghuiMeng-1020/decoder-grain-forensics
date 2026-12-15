"""Register native sources in hash order. Matching scores are not an input."""

from __future__ import annotations

from collections import Counter

from .acquire import acquire_file
from .common import PartialRun, log
from .inventory import classify, load_official_urls
from .media import probe_video, read_image
from .protocol import DEVICES, ENROLLMENT_COUNT, ENROLLMENT_START, FLAT_IMAGE_COUNT


def _device(device_id: str) -> dict:
    return next(device for device in DEVICES if device["device_id"] == device_id)


def _stop_on_transport(outcome: dict, relative_path: str) -> None:
    if outcome.get("transport"):
        raise PartialRun(f"transport interrupted at {relative_path}; partial kept")


def register_images(device_id: str, requests: list[dict], limit: int = FLAT_IMAGE_COUNT) -> tuple[list[dict], list[dict]]:
    device = _device(device_id)
    candidates = classify(device, load_official_urls()[device_id])["flat_images"]
    accepted = []
    rejected = []
    seen = set()
    geometries = Counter()
    for candidate in candidates:
        if len(accepted) >= limit and geometries:
            mode = _mode(geometries)
            if sum(1 for row in accepted if (row["display_height"], row["display_width"]) == mode) >= limit:
                break
        outcome = acquire_file(device_id, candidate["relative_path"], candidate["url"], requests)
        if not outcome["ok"]:
            _stop_on_transport(outcome, candidate["relative_path"])
            rejected.append({**candidate, "reason": outcome["reason"], "eligible": False})
            continue
        if outcome["sha256"] in seen:
            rejected.append({**candidate, "sha256": outcome["sha256"], "reason": "duplicate original bytes", "eligible": False})
            continue
        seen.add(outcome["sha256"])
        try:
            _array, geometry = read_image(outcome["path"])
        except Exception as error:
            rejected.append({**candidate, "sha256": outcome["sha256"], "reason": f"undecodable image: {error}", "eligible": False})
            continue
        row = {
            **candidate,
            **geometry,
            "path": outcome["path"],
            "bytes": outcome["bytes"],
            "sha256": outcome["sha256"],
            "acquisition": outcome["method"],
            "eligible": True,
        }
        accepted.append(row)
        geometries[(geometry["display_height"], geometry["display_width"])] += 1
        if len(accepted) > limit + 20:
            break
    mode = _mode(geometries) if geometries else None
    selected = []
    for row in accepted:
        shape = (row["display_height"], row["display_width"])
        if mode is not None and shape != mode:
            rejected.append({**row, "eligible": False, "reason": f"geometry {shape} is outside the modal native geometry {mode}"})
            continue
        selected.append(row)
        if len(selected) == limit:
            break
    log(f"{device_id} flat images selected {len(selected)} mode {mode}")
    return selected, rejected


def _mode(geometries: Counter) -> tuple[int, int]:
    ranked = sorted(geometries.items(), key=lambda item: (-item[1], item[0]))
    return ranked[0][0]


def register_videos(device_id: str, requests: list[dict]) -> tuple[dict, list[dict]]:
    device = _device(device_id)
    classes = classify(device, load_official_urls()[device_id])
    rejected = []
    flat = _first_video(device_id, classes["flat_videos"], requests, rejected, ENROLLMENT_START + ENROLLMENT_COUNT, "flat_enrollment")
    calibration, evaluation = _calibration_and_evaluation(device_id, classes["still_videos"], requests, rejected)
    move = _first_video(device_id, classes["move_videos"], requests, rejected, 10, "natural_move")
    assigned = {
        "flat_enrollment": flat,
        "still_calibration": calibration,
        "still_evaluation": evaluation,
        "move_evaluation": move,
    }
    for role, row in assigned.items():
        if row is None:
            log(f"{device_id} missing video role {role}")
        else:
            row["assignment"] = role
            log(f"{device_id} {role} {row['relative_path']}")
    return assigned, rejected


def _first_video(device_id, candidates, requests, rejected, minimum_frames, role):
    found = _eligible_videos(device_id, candidates, requests, rejected, minimum_frames, role, stop_at=1)
    return found[0] if found else None


def _eligible_videos(device_id, candidates, requests, rejected, minimum_frames, role, stop_at=None):
    accepted = []
    seen = set()
    for candidate in candidates:
        outcome = acquire_file(device_id, candidate["relative_path"], candidate["url"], requests)
        if not outcome["ok"]:
            _stop_on_transport(outcome, candidate["relative_path"])
            rejected.append({**candidate, "assignment_attempt": role, "reason": outcome["reason"], "eligible": False})
            continue
        if outcome["sha256"] in seen:
            rejected.append({**candidate, "sha256": outcome["sha256"], "reason": "duplicate original bytes", "eligible": False})
            continue
        seen.add(outcome["sha256"])
        try:
            probed = probe_video(outcome["path"])
        except Exception as error:
            rejected.append({**candidate, "sha256": outcome["sha256"], "reason": f"undecodable video: {error}", "eligible": False})
            continue
        if probed["frame_count"] < minimum_frames:
            rejected.append({**candidate, "sha256": outcome["sha256"], "frame_count": probed["frame_count"], "reason": "insufficient frame count", "eligible": False})
            continue
        accepted.append({**candidate, **probed, "path": outcome["path"], "bytes": outcome["bytes"], "sha256": outcome["sha256"], "acquisition": outcome["method"], "eligible": True})
        if stop_at is not None and len(accepted) >= stop_at:
            break
    return accepted


def _calibration_and_evaluation(device_id, candidates, requests, rejected):
    accepted = []
    seen = set()
    for candidate in candidates:
        outcome = acquire_file(device_id, candidate["relative_path"], candidate["url"], requests)
        if not outcome["ok"]:
            _stop_on_transport(outcome, candidate["relative_path"])
            rejected.append({**candidate, "assignment_attempt": "natural_still", "reason": outcome["reason"], "eligible": False})
            continue
        if outcome["sha256"] in seen:
            rejected.append({**candidate, "sha256": outcome["sha256"], "reason": "duplicate original bytes", "eligible": False})
            continue
        seen.add(outcome["sha256"])
        try:
            probed = probe_video(outcome["path"])
        except Exception as error:
            rejected.append({**candidate, "sha256": outcome["sha256"], "reason": f"undecodable video: {error}", "eligible": False})
            continue
        if probed["frame_count"] < 10:
            rejected.append({**candidate, "sha256": outcome["sha256"], "frame_count": probed["frame_count"], "reason": "insufficient frame count", "eligible": False})
            continue
        accepted.append({**candidate, **probed, "path": outcome["path"], "bytes": outcome["bytes"], "sha256": outcome["sha256"], "acquisition": outcome["method"], "eligible": True})
        if len(accepted) >= 2 and any(row["scenario"] != accepted[0]["scenario"] for row in accepted[1:]):
            break
    return _split_downloaded_stills(accepted, rejected)


def _split_downloaded_stills(stills: list[dict], rejected: list[dict]):
    if not stills:
        return None, None
    calibration = stills[0]
    other_scenarios = [row for row in stills[1:] if row["scenario"] != calibration["scenario"]]
    if other_scenarios:
        return calibration, other_scenarios[0]
    if len({row["scenario"] for row in stills}) < 2 and len(stills) > 1:
        evaluation = stills[1]
        evaluation["scenario_constraint"] = "only one natural scenario was present among eligible native still videos"
        return calibration, evaluation
    rejected.append({"reason": "no independent still-mode evaluation video satisfied the scenario rule", "eligible": False})
    return calibration, None
