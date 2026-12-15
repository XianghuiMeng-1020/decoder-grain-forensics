"""Administrative closure of the R6B1 archives and fixed-location records."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np

from r6b1.hypothesis import reselection_identity, score_at_hypothesis
from r6b1.scoring import load_residuals

from .common import (
    DESKTOP,
    HISTORICAL,
    MISSING_FROM_UPLOAD,
    R6B1,
    RECEIVED_ARCHIVES,
    ROOT,
    log,
    read_json,
    sha256_bytes,
    sha256_file,
)


def _sums(path: Path) -> dict[str, str]:
    with zipfile.ZipFile(path) as archive:
        text = archive.read("SHA256SUMS").decode()
    listed = {}
    for line in text.splitlines():
        if line.strip():
            digest, name = line.split("  ", 1)
            listed[name] = digest
    return listed


def _members(path: Path) -> set[str]:
    with zipfile.ZipFile(path) as archive:
        return {name for name in archive.namelist() if name != "SHA256SUMS"}


def reconcile_archives() -> dict:
    """Map the 87 files absent from the PI upload without recreating archives."""
    full = ROOT / "PRIV12_R6B1_PI_HANDOFF.zip"
    expected_full = "f49b0874b170da0b540f9fb89ae4e05b9a51369f8d4b02d087f3869ea5ba774a"
    full_hash = sha256_file(full) if full.exists() else None
    archive_hashes = {}
    for key, (name, _size, digest) in RECEIVED_ARCHIVES.items():
        path = DESKTOP / name
        archive_hashes[key] = _archive_record(path, digest, uploaded_to_pi=True)
    for key, (name, digest) in MISSING_FROM_UPLOAD.items():
        path = DESKTOP / name
        archive_hashes[key] = _archive_record(path, digest, uploaded_to_pi=False)
    if not full.exists():
        return {"manifest_entries": None, "missing_members": None, "rows": [], "all_local_matches": False, "full_archive": None, "historical_identity_ok": False, "archives": archive_hashes, "limitation": "The unsplit R6B1 handoff archive is not present, and the split review archives are not on the Desktop."}
    with zipfile.ZipFile(full) as archive:
        infos = archive.infolist()
        listed = _sums_text(archive.read("SHA256SUMS").decode())
    plan = _split_plan(infos)
    expected_counts = [52702, 6, 38, 34, 59, 49]
    plan_counts = [len(part["names"]) for part in plan]
    plan_matches = plan_counts == expected_counts
    missing_parts = []
    if plan_matches:
        missing_parts = [plan[2], plan[5]]
    missing_names = [name for part in missing_parts for name in part["names"] if name != "SHA256SUMS"]
    rows = []
    for part_index, part in enumerate(plan, start=1):
        archive_name = f"PRIV12_R6B1_PI_HANDOFF_{part_index:02d}_{part['role']}.zip"
        for name in part["names"]:
            if name not in set(missing_names):
                continue
            path = ROOT / name
            local_hash = sha256_file(path) if path.is_file() else None
            rows.append(
                {
                    "name": name,
                    "manifest_sha256": listed.get(name),
                    "archive": archive_name,
                    "archive_file_present": (DESKTOP / archive_name).exists(),
                    "containing_existing_archive": str(full),
                    "local_exists": path.is_file(),
                    "local_sha256": local_hash,
                    "local_matches_manifest": local_hash is not None and local_hash == listed.get(name),
                }
            )
    bitstreams = sum(row["name"].startswith("research/R6B1/bitstreams/") for row in rows)
    replays = sum("replay" in row["name"] for row in rows)
    local_ok = bool(rows) and all(row["local_matches_manifest"] for row in rows) and len(rows) == 87 and bitstreams == 38 and replays == 49
    return {
        "manifest_entries": len(listed),
        "received_members": 52800,
        "missing_members": len(rows),
        "missing_bitstreams": bitstreams,
        "missing_replay_arrays": replays,
        "plan_counts": plan_counts,
        "plan_matches_recorded_split": plan_matches,
        "split_archives_present": any(item["exists"] for item in archive_hashes.values()),
        "archives": archive_hashes,
        "full_archive": {"path": str(full), "bytes": full.stat().st_size, "sha256": full_hash, "expected": expected_full, "matches": full_hash == expected_full},
        "rows": rows,
        "all_local_matches": local_ok and plan_matches and full_hash == expected_full,
        "historical_identity_ok": full_hash == expected_full and plan_matches,
        "limitation": "The six split review zips are not on the Desktop. Their membership was recovered from the original size-ordered packing rule and the unsplit archive central directory. Payloads were not rewritten.",
    }


def _archive_record(path: Path, digest: str, uploaded_to_pi: bool) -> dict:
    return {"path": str(path), "exists": path.exists(), "bytes": path.stat().st_size if path.exists() else None, "sha256": sha256_file(path) if path.exists() else None, "expected": digest, "uploaded_to_pi": uploaded_to_pi}


def _sums_text(text: str) -> dict[str, str]:
    listed = {}
    for line in text.splitlines():
        if line.strip():
            digest, name = line.split("  ", 1)
            listed[name] = digest
    return listed


def _split_plan(infos) -> list[dict]:
    budget = 490_000_000

    def role_of(name: str) -> str:
        if name.startswith("research/R6B1/replay/"):
            return "replay"
        if name.startswith("research/R6B1/bitstreams/"):
            return "bitstreams"
        if name.startswith("research/R6B1/fingerprints/"):
            return "fingerprints"
        return "records"

    groups = {"records": [], "fingerprints": [], "bitstreams": [], "replay": []}
    for info in infos:
        extra = 76 + 2 * len(info.filename.encode())
        groups[role_of(info.filename)].append((info.file_size + extra, info.file_size, info.filename))
    plan = []
    for role in ("records", "fingerprints", "bitstreams", "replay"):
        bins = []
        for estimate, size, name in sorted(groups[role], key=lambda item: -item[1]):
            placed = False
            for bucket in bins:
                if bucket["est"] + estimate <= budget:
                    bucket["names"].append(name)
                    bucket["est"] += estimate
                    placed = True
                    break
            if not placed:
                bins.append({"names": [name], "est": estimate, "role": role})
        plan.extend(bins)
    return plan


def _fingerprint(device: str) -> np.ndarray:
    path = R6B1 / "fingerprints" / "references" / f"{device}_image_50.npy"
    return np.load(path)


def reproduce_fixed_locations() -> dict:
    folder = R6B1 / "results" / "hypotheses"
    paths = sorted(folder.glob("*.json"))
    fingerprints = {}
    residuals = {}
    rows = []
    mismatches = []
    for path in paths:
        stored = read_json(path)
        quality = stored["quality"]
        reference_id = stored["reference_device"]
        probe_id = stored["probe_device"]
        assignment = stored["assignment"]
        if reference_id not in fingerprints:
            fingerprints[reference_id] = _fingerprint(reference_id)
        reference = fingerprints[reference_id]
        identity = f"{probe_id}_{assignment}"
        for representation in ("B", "G"):
            key = (identity, quality, representation)
            if key not in residuals:
                residuals[key] = load_residuals(identity, quality, representation)
        scores = {
            "S_B_hB": score_at_hypothesis(reference, residuals[(identity, quality, "B")][int(stored["h_b_frame"])], float(stored["h_b_scale"]), int(stored["h_b_block"]), int(stored["h_b_y"]), int(stored["h_b_x"])),
            "S_G_hB": score_at_hypothesis(reference, residuals[(identity, quality, "G")][int(stored["h_b_frame"])], float(stored["h_b_scale"]), int(stored["h_b_block"]), int(stored["h_b_y"]), int(stored["h_b_x"])),
            "S_B_hG": score_at_hypothesis(reference, residuals[(identity, quality, "B")][int(stored["h_g_frame"])], float(stored["h_g_scale"]), int(stored["h_g_block"]), int(stored["h_g_y"]), int(stored["h_g_x"])),
            "S_G_hG": score_at_hypothesis(reference, residuals[(identity, quality, "G")][int(stored["h_g_frame"])], float(stored["h_g_scale"]), int(stored["h_g_block"]), int(stored["h_g_y"]), int(stored["h_g_x"])),
        }
        identity_row = reselection_identity(scores["S_B_hB"], scores["S_G_hB"], scores["S_G_hG"])
        reproduced_b = scores["S_B_hB"] is not None and abs(float(scores["S_B_hB"]) - float(stored["pooled_b"])) <= 1e-10
        reproduced_g = scores["S_G_hG"] is not None and abs(float(scores["S_G_hG"]) - float(stored["pooled_g"])) <= 1e-10
        difference = identity_row["difference"]
        identity_ok = bool(identity_row["defined"] and difference is not None and abs(float(difference)) < 1e-9)
        cells_ok = _cells_match(stored)
        row = {
            "quality": quality,
            "reference_device": reference_id,
            "probe_device": probe_id,
            "assignment": assignment,
            "reproduced_b": reproduced_b,
            "reproduced_g": reproduced_g,
            "identity_ok": identity_ok,
            "identity_difference": difference,
            "coordinates_match_cells": cells_ok,
            **scores,
        }
        rows.append(row)
        if not (reproduced_b and reproduced_g and identity_ok and cells_ok):
            mismatches.append(row)
        if len(rows) % 24 == 0:
            log(f"fixed-location audit {len(rows)}/{len(paths)}")
    max_difference = max((abs(float(row["identity_difference"])) for row in rows if row["identity_difference"] is not None), default=None)
    return {
        "records": len(rows),
        "reproduced": sum(row["reproduced_b"] and row["reproduced_g"] for row in rows),
        "identity_ok": sum(row["identity_ok"] for row in rows),
        "coordinates_ok": sum(row["coordinates_match_cells"] for row in rows),
        "max_identity_abs": max_difference,
        "mismatches": mismatches,
        "rows": rows,
    }


def _cells_match(stored: dict) -> bool:
    quality = stored["quality"]
    for representation, prefix in (("B", "h_b"), ("G", "h_g")):
        path = R6B1 / "results" / "cells" / f"{quality}_{representation}_evaluation_{stored['reference_device']}_{stored['probe_device']}_{stored['assignment']}.json"
        if not path.exists():
            return False
        cell = read_json(path)
        for field, cell_field in (("frame", "frame_index"), ("scale", "scale"), ("block", "block_index"), ("y", "y"), ("x", "x")):
            left = cell.get(cell_field)
            right = stored.get(f"{prefix}_{field}")
            if left is None or right is None:
                return False
            if field == "scale":
                if abs(float(left) - float(right)) > 1e-12:
                    return False
            elif int(left) != int(right):
                return False
    return True


def log_provenance() -> dict:
    freeze = R6B1 / "r6b1_frozen_implementation.zip"
    current = R6B1 / "logs" / "r6b1_execution.log"
    frozen_hashes = {}
    if freeze.exists():
        with zipfile.ZipFile(freeze) as archive:
            for name in archive.namelist():
                if name.endswith("r6b1_execution.log"):
                    frozen_hashes[name] = sha256_bytes(archive.read(name))
    current_hash = sha256_file(current) if current.exists() else None
    return {
        "freeze_sha256": HISTORICAL["R6B1_freeze"],
        "freeze_file_sha256": sha256_file(freeze) if freeze.exists() else None,
        "frozen_log_members": frozen_hashes,
        "current_log_sha256": current_hash,
        "current_log_differs_from_frozen_copy": bool(frozen_hashes) and any(value != current_hash for value in frozen_hashes.values()),
        "scientific_identity": "The freeze digest identifies the implementation archived before R6B1 scores. The execution log is mutable provenance and is not that identity.",
    }
