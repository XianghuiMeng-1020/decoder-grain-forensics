"""Checkpointed W2 calls into the unchanged R6B0 matcher."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from r6b0.gates import calibration_threshold
from r6b0.match import match_residual, pool_matches, scale_grid
from r6b0.protocol import DEVICES

from .common import (
    CELLS,
    DEVICE_ORDER,
    EXTERNAL,
    FRAME_CACHE,
    MATCH_FRAMES,
    RESIDUALS,
    SAME_MODEL,
    TAU_N,
    canonical_hash,
    log,
    read_json,
    recording_id,
    sha256_bytes,
    write_json,
)


def implementation_sha() -> str:
    import hashlib

    folder = Path(__file__).resolve().parents[4] / "research" / "R6B0" / "src" / "r6b0"
    digest = hashlib.sha256()
    for name in ("match.py", "scoring.py", "reference.py", "protocol.py", "gates.py", "media.py"):
        path = folder / name
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def device_by_id(device_id: str) -> dict:
    for device in DEVICES:
        if device["device_id"] == device_id:
            return device
    raise KeyError(device_id)


def residual_sha256(array: np.ndarray) -> str:
    return sha256_bytes(np.ascontiguousarray(array).tobytes())


def residual_folder(quality: str, representation: str) -> str:
    if representation == "N_CAN":
        return "N_CAN"
    return f"{quality}_{representation}"


def load_residuals(identity: str, quality: str, representation: str) -> dict[int, np.ndarray]:
    folder = RESIDUALS / identity / residual_folder(quality, representation)
    return {index: np.load(folder / f"residual_{index}.npy") for index in MATCH_FRAMES}


def _frame_cache(key: str) -> Path:
    return FRAME_CACHE / key[:2] / f"{key}.json"


REQUIRED_CACHE_FIELDS = (
    "source_sha256",
    "bitstream_sha256",
    "quality",
    "encoder_profile",
    "decoder_mode",
    "residual_sha256",
    "frame_index",
    "reference_device",
    "reference_fingerprint_sha256",
    "scale",
    "strips",
    "implementation_sha256",
)


def frame_cache_identity(base: dict, reference_device: str, frame_index: int, residual_digest: str, scale: float, implementation: str) -> dict:
    identity = {
        **base,
        "reference_device": reference_device,
        "frame_index": frame_index,
        "residual_sha256": residual_digest,
        "scale": scale,
        "strips": True,
        "workflow": "W2",
        "implementation_sha256": implementation,
        "reference_image_count": 50,
        "scale_step": 0.001,
        "frame_bank": "primary_nine",
    }
    missing = [field for field in REQUIRED_CACHE_FIELDS if field not in identity]
    if missing:
        raise RuntimeError(f"cache identity missing {missing}")
    return identity


def match_frame(reference: np.ndarray, residual: np.ndarray, scale: float, frame_index: int, identity: dict) -> dict:
    key = canonical_hash(identity)
    path = _frame_cache(key)
    if path.exists():
        return read_json(path)
    result = match_residual(reference, residual, scale, frame_index, True)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, result)
    return result


def score_w2(reference: np.ndarray, residuals: dict[int, np.ndarray], reference_device: str, identity_base: dict, implementation: str) -> dict:
    device = device_by_id(reference_device)
    scales = scale_grid(device["scale_low"], device["scale_high"])
    matches = []
    for frame_index in MATCH_FRAMES:
        residual = residuals[frame_index]
        digest = residual_sha256(residual)
        for scale in scales:
            identity = frame_cache_identity(identity_base, reference_device, frame_index, digest, scale, implementation)
            matches.append(match_frame(reference, residual, scale, frame_index, identity))
    pooled = pool_matches(matches)
    pooled["scale_count"] = len(scales)
    pooled["cache_identity"] = canonical_hash({**identity_base, "reference_device": reference_device, "implementation_sha256": implementation})
    return pooled


def cell_path(quality: str, representation: str, phase: str, reference_id: str, probe_id: str, assignment: str) -> Path:
    return CELLS / f"{quality}_{representation}_{phase}_{reference_id}_{probe_id}_{assignment}.json"


def relation(reference_id: str, probe_id: str) -> str:
    if reference_id == probe_id:
        return "genuine"
    if SAME_MODEL.get(reference_id) == probe_id:
        return "same_model_impostor"
    return "different_model_impostor"


def write_cell(row: dict) -> None:
    path = cell_path(row["quality"], row["representation"], row["phase"], row["reference_device"], row["probe_device"], row["assignment"])
    if path.exists():
        return
    write_json(path, row)


def read_cells() -> list[dict]:
    if not CELLS.exists():
        return []
    return [read_json(path) for path in sorted(CELLS.glob("*.json"))]


def pairs(phase: str) -> list[tuple[str, str, str]]:
    assignments = ("still_calibration",) if phase == "calibration" else ("still_evaluation", "move_evaluation")
    return [
        (reference_id, probe_id, assignment)
        for assignment in assignments
        for probe_id in DEVICE_ORDER
        for reference_id in DEVICE_ORDER
    ]


def score_missing(quality: str, representation: str, phase: str, fingerprints: dict, records: dict, implementation: str, started: float, budget, only_probes: set | None = None) -> int:
    produced = 0
    for reference_id, probe_id, assignment in pairs(phase):
        if only_probes is not None and (probe_id, assignment) not in only_probes:
            continue
        if budget(started):
            log(f"budget reached during {quality} {representation} {phase}")
            return produced
        path = cell_path(quality, representation, phase, reference_id, probe_id, assignment)
        if path.exists():
            continue
        probe = records[(probe_id, assignment)]
        identity_name = recording_id(probe_id, assignment)
        residuals = load_residuals(identity_name, quality, representation)
        residual_hashes = {str(index): residual_sha256(residuals[index]) for index in MATCH_FRAMES}
        reference = np.load(fingerprints[reference_id]["path"])
        base = {
            "source_sha256": probe["sha256"],
            "bitstream_sha256": probe["bitstreams"][representation],
            "quality": quality,
            "encoder_profile": probe["profiles"][representation],
            "decoder_mode": probe["decoder_modes"][representation],
            "probe_recording": identity_name,
            "reference_fingerprint_sha256": fingerprints[reference_id]["sha256"],
        }
        log(f"score {quality} {representation} {reference_id} vs {probe_id} {assignment}")
        result = score_w2(reference, residuals, reference_id, base, implementation)
        row = {
            "quality": quality,
            "representation": representation,
            "phase": phase,
            "assignment": assignment,
            "reference_device": reference_id,
            "probe_device": probe_id,
            "relation": relation(reference_id, probe_id),
            "same_model": relation(reference_id, probe_id) == "same_model_impostor",
            "genuine": reference_id == probe_id,
            "score": result.get("score"),
            "defined": bool(result.get("defined")),
            "frame_index": result.get("frame_index"),
            "block_index": result.get("block_index"),
            "scale": result.get("scale"),
            "y": result.get("y"),
            "x": result.get("x"),
            "evaluated_locations": result.get("evaluated_locations"),
            "origin": "computed_r6b1",
            "alias_of": "",
            "tau_n": TAU_N,
            "implementation_sha256": implementation,
            "reference_fingerprint_sha256": fingerprints[reference_id]["sha256"],
            "probe_sha256": probe["sha256"],
            "bitstream_sha256": probe["bitstreams"][representation],
            "decoder_mode": probe["decoder_modes"][representation],
            "encoder_profile": probe["profiles"][representation],
            "cache_identity": result.get("cache_identity"),
            "residual_sha256": residual_hashes,
            "external_probe": probe_id in EXTERNAL,
            "external_reference": reference_id in EXTERNAL,
        }
        write_cell(row)
        produced += 1
    return produced


def fixed_hypothesis_rows(cells: list[dict], fingerprints: dict) -> list[dict]:
    from .hypothesis import reselection_identity, score_at_hypothesis

    lookup = {
        (row["quality"], row["representation"], row["phase"], row["reference_device"], row["probe_device"], row["assignment"]): row
        for row in cells
    }
    produced = []
    for quality in ("Q18", "Q10"):
        for reference_id, probe_id, assignment in pairs("evaluation"):
            destination = CELLS.parent / "hypotheses" / f"{quality}_{reference_id}_{probe_id}_{assignment}.json"
            if destination.exists():
                produced.append(read_json(destination))
                continue
            base = lookup.get((quality, "B", "evaluation", reference_id, probe_id, assignment))
            grain = lookup.get((quality, "G", "evaluation", reference_id, probe_id, assignment))
            if base is None or grain is None or not base.get("defined") or not grain.get("defined"):
                continue
            identity = recording_id(probe_id, assignment)
            residuals_b = load_residuals(identity, quality, "B")
            residuals_g = load_residuals(identity, quality, "G")
            reference = np.load(fingerprints[reference_id]["path"])
            scores = {
                "S_B_hB": score_at_hypothesis(reference, residuals_b[int(base["frame_index"])], float(base["scale"]), int(base["block_index"]), int(base["y"]), int(base["x"])),
                "S_G_hB": score_at_hypothesis(reference, residuals_g[int(base["frame_index"])], float(base["scale"]), int(base["block_index"]), int(base["y"]), int(base["x"])),
                "S_B_hG": score_at_hypothesis(reference, residuals_b[int(grain["frame_index"])], float(grain["scale"]), int(grain["block_index"]), int(grain["y"]), int(grain["x"])),
                "S_G_hG": score_at_hypothesis(reference, residuals_g[int(grain["frame_index"])], float(grain["scale"]), int(grain["block_index"]), int(grain["y"]), int(grain["x"])),
            }
            identity_check = reselection_identity(scores["S_B_hB"], scores["S_G_hB"], scores["S_G_hG"])
            reproduced = scores["S_B_hB"] is not None and abs(float(scores["S_B_hB"]) - float(base["score"])) <= 1e-10
            row = {
                "quality": quality,
                "reference_device": reference_id,
                "probe_device": probe_id,
                "assignment": assignment,
                "h_b_frame": base["frame_index"],
                "h_b_scale": base["scale"],
                "h_b_block": base["block_index"],
                "h_b_y": base["y"],
                "h_b_x": base["x"],
                "h_g_frame": grain["frame_index"],
                "h_g_scale": grain["scale"],
                "h_g_block": grain["block_index"],
                "h_g_y": grain["y"],
                "h_g_x": grain["x"],
                **scores,
                "pooled_b": base["score"],
                "pooled_g": grain["score"],
                "fixed_location_reproduces_b": reproduced,
                "identity_defined": identity_check["defined"],
                "identity_difference": identity_check["difference"],
                "same_hypothesis": base["frame_index"] == grain["frame_index"] and base["scale"] == grain["scale"] and base["block_index"] == grain["block_index"] and base["y"] == grain["y"] and base["x"] == grain["x"],
            }
            destination.parent.mkdir(parents=True, exist_ok=True)
            write_json(destination, row)
            produced.append(row)
    return produced


def seal_threshold(quality: str, rows: list[dict]) -> float | None:
    selected = [
        row["score"]
        for row in rows
        if row["quality"] == quality and row["representation"] == "B" and row["phase"] == "calibration" and row["relation"] != "genuine" and row["defined"]
    ]
    if len(selected) != 30:
        log(f"{quality} B impostors {len(selected)} expected 30")
        return None
    threshold = calibration_threshold(selected)
    return float(threshold) if threshold is not None else None
