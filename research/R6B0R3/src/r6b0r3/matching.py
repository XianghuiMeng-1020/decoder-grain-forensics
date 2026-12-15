"""Checkpointed calls into the unchanged R6B0 matcher."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from r6b0.match import match_residual, pool_matches, scale_grid
from r6b0.media import extract_rgb_frames, frame_table
from r6b0.protocol import FRAME_BANKS
from r6b0.reference import estimate_reference, frame_residual
from r6b0.scoring import midpoint_scale, score_w0_from_frames

from .common import FRAME_CACHE, ROOT, canonical_hash, log, read_json, write_json

PROBE_ROOTS = (
    ROOT / "research" / "R6B0R3" / "fingerprints" / "probes",
    ROOT / "research" / "R6B0R2" / "fingerprints" / "probes",
    ROOT / "research" / "R6B0" / "fingerprints" / "probes",
)


def implementation_files() -> list[Path]:
    folder = ROOT / "research" / "R6B0" / "src" / "r6b0"
    return [folder / name for name in ("match.py", "scoring.py", "reference.py", "protocol.py", "gates.py", "media.py")]


def load_saved_probe(digest: str) -> tuple[dict, dict, list[dict], Path] | None:
    for folder in PROBE_ROOTS:
        meta_path = folder / digest / "meta.json"
        if not meta_path.exists():
            continue
        meta = read_json(meta_path)
        frames = {int(index): np.load(folder / digest / f"rgb_{index}.npy") for index in meta["indices"]}
        residuals = {int(index): np.load(folder / digest / f"residual_{index}.npy") for index in meta["indices"]}
        return frames, residuals, meta["frames"], folder / digest
    return None


def ensure_probe(record: dict) -> tuple[dict, dict, list[dict]]:
    digest = record["sha256"][:16]
    saved = load_saved_probe(digest)
    if saved is not None:
        frames, residuals, table, _folder = saved
        return frames, residuals, table
    destination = PROBE_ROOTS[0] / digest
    destination.mkdir(parents=True, exist_ok=True)
    log(f"extract probe {record['device_id']} {record['relative_path']}")
    rgb, geometry = extract_rgb_frames(Path(record["path"]), list(range(10)))
    table = frame_table(Path(record["path"]))
    frames, residuals, selected = {}, {}, []
    for index in range(10):
        frames[index] = rgb[index]
        residuals[index] = frame_residual(rgb[index])
        np.save(destination / f"rgb_{index}.npy", frames[index])
        np.save(destination / f"residual_{index}.npy", residuals[index])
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
    write_json(destination / "meta.json", {"indices": list(range(10)), "frames": selected, "sha256": record["sha256"]})
    return frames, residuals, selected


def residual_sha256(array: np.ndarray) -> str:
    payload = np.ascontiguousarray(array).tobytes()
    import hashlib

    return hashlib.sha256(payload).hexdigest()


def _frame_path(key: str) -> Path:
    return FRAME_CACHE / key[:2] / f"{key}.json"


def match_frame(reference: np.ndarray, residual: np.ndarray, scale: float, frame_index: int, strips: bool, identity: dict) -> dict:
    key = canonical_hash(identity)
    path = _frame_path(key)
    if path.exists():
        return read_json(path)
    result = match_residual(reference, residual, scale, frame_index, strips)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, result)
    return result


def score_bank(reference: np.ndarray, residuals: dict[int, np.ndarray], device: dict, workflow: str, frame_indices: tuple[int, ...], implementation: str, probe_sha: str) -> dict:
    strips = workflow == "W2"
    scales = scale_grid(device["scale_low"], device["scale_high"])
    matches = []
    for frame_index in frame_indices:
        residual = residuals[frame_index]
        digest = residual_sha256(residual)
        for scale in scales:
            identity = {
                "reference_device": device["device_id"],
                "reference_fingerprint_sha256": device["fingerprint_sha256"],
                "probe_sha256": probe_sha,
                "frame_index": frame_index,
                "residual_sha256": digest,
                "workflow": workflow,
                "scale": scale,
                "strips": strips,
                "implementation_sha256": implementation,
                "reference_image_count": 50,
                "scale_step": 0.001,
            }
            matches.append(match_frame(reference, residual, scale, frame_index, strips, identity))
    pooled = pool_matches(matches)
    pooled["scale_count"] = len(scales)
    return pooled


def score_w0(reference: np.ndarray, frames: dict[int, np.ndarray], device: dict, frame_indices: tuple[int, ...], bank: str) -> dict:
    aggregate = estimate_reference(frames[index] for index in frame_indices)
    return score_w0_from_frames(reference, [], midpoint_scale(device), bank, "image", aggregate=aggregate)


def banks_from_frames(frame_matches: dict[tuple[str, int, float], dict], device: dict) -> dict[str, dict]:
    """Repool already computed frame matches into every registered bank."""
    output = {}
    for bank, indices in FRAME_BANKS.items():
        selected = []
        for index in indices:
            for scale in scale_grid(device["scale_low"], device["scale_high"]):
                selected.append(frame_matches[(index, scale)])
        output[bank] = pool_matches(selected)
    return output
