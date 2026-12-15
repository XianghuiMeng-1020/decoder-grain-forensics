"""Metadata eligibility and acquisition. No scientific scores are read here."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from .common import (
    GEOMETRY,
    MANDATORY_EXCLUDED,
    MAX_ATTEMPTS,
    METADATA_MIN_FRAMES,
    RANK_SALT,
    ROOT,
    SOURCE_SALT,
    SOURCES,
    log,
    sha256_file,
    write_csv,
    write_json,
)

KEY_RE = re.compile(r"FV_D\d{2}")
CATALOG_NAMES = {
    "eligible_source_manifest.csv",
    "cohort_rank.json",
    "historical_device_exposure_ledger.csv",
    "metadata_eligibility.json",
}


def _used_keys() -> dict[str, list[str]]:
    found: dict[str, set[str]] = {}

    def add(key: str, evidence: str) -> None:
        if KEY_RE.fullmatch(key):
            found.setdefault(key, set()).add(evidence)

    research = ROOT / "research"
    for path in research.rglob("*"):
        if not path.is_file() or "R8B" in path.parts or path.name in CATALOG_NAMES:
            continue
        if "resources" in path.parts and path.suffix.lower() in {".mp4", ".mov", ".jpg", ".jpeg"}:
            match = KEY_RE.search(path.as_posix())
            if match and path.stat().st_size > 0:
                add(match.group(0), path.relative_to(ROOT).as_posix())
            continue
        if path.suffix.lower() not in {".csv", ".json", ".npy"}:
            continue
        name = path.name.lower()
        used_artifact = (
            "fingerprint" in name
            or "registered_source" in name
            or "source_manifest" in name
            or path.suffix == ".npy" and "fingerprint" in path.as_posix().lower()
        )
        if not used_artifact:
            continue
        if path.suffix == ".npy":
            match = KEY_RE.search(path.name)
            if match:
                add(match.group(0), path.relative_to(ROOT).as_posix())
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for key in set(KEY_RE.findall(text)):
            add(key, path.relative_to(ROOT).as_posix())
    return {key: sorted(values) for key, values in sorted(found.items())}


def exposure_ledger() -> list[dict]:
    used = _used_keys()
    keys = sorted(set(MANDATORY_EXCLUDED) | set(used))
    rows = []
    for key in keys:
        rows.append({
            "device_key": key,
            "mandatory_exclusion": key in MANDATORY_EXCLUDED,
            "artifact_evidence_count": len(used.get(key, [])),
            "evidence_examples": ";".join(used.get(key, [])[:6]),
            "excluded": True,
            "reason": "historical_media_or_fingerprint_use" if used.get(key) else "pi_mandatory_list",
        })
    return rows


def _catalog() -> list[dict]:
    path = ROOT / "research" / "R6E" / "results" / "eligible_source_manifest.csv"
    import csv
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def rank_devices(catalog: list[dict] | None = None) -> dict:
    catalog = catalog if catalog is not None else _catalog()
    excluded = {row["device_key"] for row in exposure_ledger()}
    grouped: dict[str, list[dict]] = {}
    for row in catalog:
        if row["key"] in excluded:
            continue
        if (int(row["displayed_width"]), int(row["displayed_height"])) != GEOMETRY:
            continue
        if int(float(row["estimated_frames"])) < METADATA_MIN_FRAMES:
            continue
        if row["location"] not in {"L1", "L2"}:
            continue
        grouped.setdefault(row["official"], []).append(row)
    devices = []
    for official, pool in grouped.items():
        locations = {row["location"] for row in pool}
        if locations != {"L1", "L2"} and not {"L1", "L2"} <= locations:
            continue
        if "L1" not in locations or "L2" not in locations:
            continue
        digest = hashlib.sha256(f"{RANK_SALT}:{official}".encode("utf-8")).hexdigest()
        sample = pool[0]
        devices.append({
            "official": official,
            "key": sample["key"],
            "model": sample["model"],
            "short": sample["short"],
            "rank_digest": digest,
            "l1_candidates": sum(row["location"] == "L1" for row in pool),
            "l2_candidates": sum(row["location"] == "L2" for row in pool),
            "metadata_only": True,
        })
    devices.sort(key=lambda row: row["rank_digest"])
    return {
        "rank_salt": RANK_SALT,
        "geometry": "1920x1080",
        "metadata_minimum_frames": METADATA_MIN_FRAMES,
        "eligible_device_count": len(devices),
        "intended_first_six": [row["key"] for row in devices[:6]],
        "devices": devices,
        "note": "Metadata ranking is not the registered scientific cohort until acquisition and canonicalization succeed.",
    }


def _selection_key(official: str, relative: str) -> str:
    return hashlib.sha256(f"{SOURCE_SALT}:{official}:{relative}".encode("utf-8")).hexdigest()


def acquire(ranking: dict, skip: set[str] | None = None, needed: int = 6) -> tuple[list[dict], list[dict]]:
    from r2b.geometry import even_center_crop
    from r5.acquire import _count_frames, _http_to, _probe, _probe_displayed, _resolve_range

    from .common import CROP_H, CROP_W, budget_ok

    catalog = _catalog()
    excluded = {row["device_key"] for row in exposure_ledger()}
    chosen = []
    attempts = []
    seen = {}
    skip = set(skip or ())
    for device in ranking["devices"]:
        if not budget_ok():
            raise RuntimeError("resource budget exhausted during acquisition")
        if len({row["device_key"] for row in chosen}) >= needed:
            break
        if device["key"] in excluded or device["key"] in skip:
            continue
        device_rows = []
        failed = False
        for location, role in (("L1", "R1"), ("L2", "P1")):
            ordered = []
            for row in catalog:
                if row["official"] != device["official"] or row["location"] != location:
                    continue
                if (int(row["displayed_width"]), int(row["displayed_height"])) != GEOMETRY:
                    continue
                if int(float(row["estimated_frames"])) < METADATA_MIN_FRAMES:
                    continue
                relative = row["relative_path"]
                ordered.append({**row, "selection_key": _selection_key(device["official"], relative)})
            ordered.sort(key=lambda row: row["selection_key"])
            accepted = None
            for index, row in enumerate(ordered[:MAX_ATTEMPTS]):
                destination = SOURCES / row["official"] / row["relative_path"]
                destination.parent.mkdir(parents=True, exist_ok=True)
                outcome = {"url": row["url"], "attempt_index": index, "role": role, "device_key": device["key"]}
                try:
                    if not destination.exists() or destination.stat().st_size == 0:
                        partial = destination.with_suffix(destination.suffix + ".partial")
                        _http_to(row["url"], partial, resume=True)
                        partial.replace(destination)
                    digest = sha256_file(destination)
                    if digest in seen:
                        outcome.update({"accepted": False, "reason": "duplicate_source_bytes", "sha256": digest})
                    else:
                        probed = _probe(destination)
                        displayed = _probe_displayed(probed)
                        frames = probed.get("nb_frames")
                        if frames is None or not str(frames).isdigit():
                            frames = _count_frames(destination)
                        reason = ""
                        decision = None
                        if probed.get("codec_name") not in {"h264", "avc1", "hevc", "hvc1"}:
                            reason = f"codec:{probed.get('codec_name')}"
                        elif displayed != GEOMETRY:
                            reason = f"probe_geometry_{displayed[0]}x{displayed[1]}"
                        elif frames is None or int(frames) < METADATA_MIN_FRAMES:
                            reason = f"native_frame_count_{frames}_does_not_establish_canonical_224"
                        else:
                            decision = _resolve_range(destination, probed)
                        outcome.update({
                            "accepted": reason == "",
                            "reason": reason,
                            "sha256": digest,
                            "bytes": destination.stat().st_size,
                            "frames": frames,
                            "probe": probed,
                            "range": decision,
                            "path": str(destination),
                        })
                except Exception as exc:
                    outcome.update({"accepted": False, "reason": f"download_or_probe_failed:{type(exc).__name__}", "detail": str(exc)[:400]})
                attempts.append(outcome)
                if outcome.get("accepted"):
                    crop_x, crop_y = even_center_crop(1920, 1080, CROP_W, CROP_H)
                    probed = outcome["probe"]
                    decision = outcome["range"]
                    accepted = {
                        "recording_id": f"{device['key']}_{role}",
                        "device_key": device["key"],
                        "official": device["official"],
                        "model_id": device["model"],
                        "role": role,
                        "location": location,
                        "relative_path": row["relative_path"],
                        "source_url": row["url"],
                        "local_path": outcome["path"],
                        "sha256": outcome["sha256"],
                        "bytes": outcome["bytes"],
                        "selection_key": row["selection_key"],
                        "displayed_width": 1920,
                        "displayed_height": 1080,
                        "stored_width": probed["width"],
                        "stored_height": probed["height"],
                        "rotation": probed.get("rotation") or row["rotation"],
                        "native_frame_count": outcome["frames"],
                        "crop_x": crop_x,
                        "crop_y": crop_y,
                        "range_mode": decision["mode"],
                        "range_name": decision["name"],
                        "pix_fmt": probed.get("pix_fmt"),
                        "codec_name": probed.get("codec_name"),
                        "license": "CC BY-SA 4.0",
                        "redistributed_in_handoff": False,
                        "native_count_is_not_canonical_proof": True,
                    }
                    seen[outcome["sha256"]] = accepted["recording_id"]
                    break
            if accepted is None:
                failed = True
                break
            device_rows.append(accepted)
        if failed:
            log(f"device {device['key']} did not yield two intact recordings before canonicalization")
            continue
        chosen.extend(device_rows)
        log(f"acquired {device['key']}")
    return chosen, attempts
