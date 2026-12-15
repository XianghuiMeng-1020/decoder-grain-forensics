"""Metadata-only FloreView cohort. Previously observed physical devices stay out."""

from __future__ import annotations

import csv
import hashlib
import re
from pathlib import Path

from r5.acquire import (
    _count_frames,
    _displayed,
    _download_text,
    _http_to,
    _inventory_reason,
    _probe,
    _probe_displayed,
    _resolve_range,
)
from r5.protocol import MAX_ATTEMPTS_PER_LOCATION, MIN_FRAMES, SELECTION_SALT

from .common import (
    CROP_H,
    CROP_W,
    R5,
    R6A2,
    RESOURCES,
    RESULTS,
    ROOT,
    SELECTION_SEED,
    SOURCES,
    log,
    sha256_file,
    write_csv,
    write_json,
)

EXPOSED_KEYS = ("FV_D04", "FV_D10", "FV_D15", "FV_D19", "FV_D23", "FV_D39")
STATISTICS = "https://lesc.dinfo.unifi.it/FloreView/Statistics/videos/{short}_videos.csv"


def exposure_ledger() -> dict:
    inventory = [line.strip() for line in (R5 / "resources" / "FloreView_Dataset.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    devices = []
    seen = set()
    for url in inventory:
        if "/FloreView/Dataset/" not in url:
            continue
        official = url.split("/Dataset/")[1].split("/")[0]
        if official in seen or not re.fullmatch(r"D\d{2}_.+", official):
            continue
        seen.add(official)
        short = official.split("_", 1)[0]
        model = official.split("_", 1)[1]
        devices.append({"official": official, "short": short, "model": model, "key": f"FV_{short}"})
    mentioned = _mentioned_officials(seen)
    rows = []
    for device in devices:
        exposed = device["key"] in EXPOSED_KEYS or device["official"] in mentioned
        rows.append({
            **device,
            "dataset": "FloreView",
            "exposed": exposed,
            "reason": "used_in_P0_through_R6CD_R" if exposed else "",
        })
    write_csv(RESULTS / "historical_device_exposure_ledger.csv", rows)
    write_json(RESULTS / "historical_device_exposure_summary.json", {
        "floreview_devices": len(rows),
        "exposed_floreview_devices": sum(row["exposed"] for row in rows),
        "exposed_keys": [row["key"] for row in rows if row["exposed"]],
        "other_datasets_recorded_separately": [
            "VideoACID physical devices are a different collection and do not make a FloreView device ineligible.",
            "VISION flat-image devices D02, D05, D06, D14, D15 and D20 are a different collection and do not make a FloreView device ineligible.",
        ],
        "r6b1_records_archive": "ABSENT",
    })
    log(f"exposure ledger {sum(row['exposed'] for row in rows)} exposed of {len(rows)}")
    return {"devices": rows}


def _mentioned_officials(known: set[str]) -> set[str]:
    """Record FloreView devices that appear as used sources. Official catalogs are not exposure."""
    found = set()
    pattern = re.compile(r"FV_D\d{2}")
    for path in (ROOT / "research").rglob("*"):
        if not path.is_file() or "R6E" in path.parts or "resources" in path.parts:
            continue
        if path.suffix.lower() not in {".py", ".json", ".csv", ".md"} or path.stat().st_size > 20_000_000:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for token in pattern.findall(text):
            official = next((name for name in known if name.startswith(token.removeprefix("FV_") + "_")), "")
            if official and token not in EXPOSED_KEYS:
                found.add(official)
    return found


def supported_geometries() -> set[tuple[int, int]]:
    rows = []
    with (R6A2 / "manifests" / "template_bank_manifest.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    by_geometry: dict[str, set[str]] = {}
    for row in rows:
        if row["role"] == "primary" and str(row["sessions"]) in {"1", "1.0"} and row["support"] in {"full_center", "full_common_origin"}:
            by_geometry.setdefault(row["geometry"], set()).add(row["support"])
    ready = set()
    for geometry, supports in by_geometry.items():
        if supports == {"full_center", "full_common_origin"}:
            width, height = (int(part) for part in geometry.split("x"))
            ready.add((width, height))
    return ready


def select_cohort(ledger: dict) -> dict:
    geometries = supported_geometries()
    exposed = {row["official"] for row in ledger["devices"] if row["exposed"]}
    candidates = []
    exclusions = []
    for device in ledger["devices"]:
        if device["official"] in exposed:
            exclusions.append({**device, "exclusion_reason": "physical_device_already_observed"})
            continue
        try:
            meta = _statistics(device)
        except Exception as exc:
            exclusions.append({**device, "exclusion_reason": f"statistics_unavailable:{type(exc).__name__}"})
            log(f"statistics unavailable {device['key']} {exc}")
            continue
        kept, dropped = _device_candidates(device, meta, geometries)
        candidates.extend(kept)
        exclusions.extend(dropped)
    eligible = _eligible_devices(candidates)
    ranked = sorted(eligible, key=lambda item: hashlib.sha256(f"{SELECTION_SEED}:{item['official']}".encode()).hexdigest())
    selected_meta = ranked[:8]
    write_csv(RESULTS / "eligible_source_manifest.csv", candidates)
    write_csv(RESULTS / "cohort_exclusions.csv", exclusions)
    write_json(RESULTS / "cohort_rank.json", {
        "seed": SELECTION_SEED,
        "eligible_devices": len(ranked),
        "ranked_official": [item["official"] for item in ranked],
        "selected_before_download": [item["official"] for item in selected_meta],
        "supported_geometries": [f"{w}x{h}" for w, h in sorted(geometries)],
        "rule": "Metadata eligibility uses the R5 Nat/jpeg-h264 L1/L2 rules, the 112-frame metadata minimum, and a full-frame template geometry. More than eight eligible devices are reduced by SHA-256 rank of 20261214 and the official name.",
    })
    if len(ranked) < 6:
        log(f"eligible devices {len(ranked)} below 6")
        return {"status": "R6E_COHORT_BLOCKED", "chosen": [], "eligible": len(ranked)}
    chosen, attempts = _acquire(selected_meta, candidates, ranked)
    write_csv(RESULTS / "source_acquisition_attempts.csv", attempts)
    write_csv(RESULTS / "registered_source_manifest.csv", chosen)
    devices_ok = len({row["device_key"] for row in chosen})
    log(f"acquired {len(chosen)} recordings from {devices_ok} devices")
    if devices_ok < 6 or len(chosen) != devices_ok * 2:
        return {"status": "R6E_COHORT_BLOCKED", "chosen": chosen, "eligible": len(ranked)}
    return {"status": "READY", "chosen": chosen, "eligible": len(ranked)}


def _statistics(device: dict) -> dict[str, dict]:
    destination = RESOURCES / f"{device['short']}_videos.csv"
    if not destination.exists() or destination.stat().st_size == 0:
        _download_text(STATISTICS.format(short=device["short"]), destination)
    rows = {}
    with destination.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows[row["File Name"]] = row
    return rows


def _device_candidates(device: dict, metadata: dict[str, dict], geometries: set[tuple[int, int]]) -> tuple[list[dict], list[dict]]:
    inventory = (R5 / "resources" / "FloreView_Dataset.txt").read_text(encoding="utf-8").splitlines()
    prefix = f"https://lesc.dinfo.unifi.it/FloreView/Dataset/{device['official']}/"
    kept, dropped = [], []
    for raw in inventory:
        url = raw.strip()
        if not url.startswith(prefix):
            continue
        relative = url[len(prefix):]
        parts = relative.split("/")
        reason = _inventory_reason(relative, parts)
        name = parts[-1]
        record = {**device, "url": url, "relative_path": relative, "file_name": name, "location": parts[2] if len(parts) > 2 else ""}
        if reason:
            dropped.append({**record, "exclusion_reason": reason})
            continue
        meta = metadata.get(name)
        if meta is None:
            dropped.append({**record, "exclusion_reason": "official_video_statistics_missing"})
            continue
        width, height, rotation = _displayed(meta)
        estimate = float(meta["Media Duration"]) * float(meta["Video Frame Rate"])
        record.update({"displayed_width": width, "displayed_height": height, "rotation": rotation, "estimated_frames": estimate, "create_date": meta.get("Create Date", ""), "original_name": meta.get("Original Name", "")})
        if estimate < MIN_FRAMES:
            dropped.append({**record, "exclusion_reason": "metadata_duration_below_112_frames"})
            continue
        if (width, height) not in geometries:
            dropped.append({**record, "exclusion_reason": f"geometry_{width}x{height}_has_no_full_frame_template"})
            continue
        record["selection_key"] = hashlib.sha256(f"{SELECTION_SALT}:{device['official']}:{relative}".encode()).hexdigest()
        kept.append(record)
    return kept, dropped


def _eligible_devices(candidates: list[dict]) -> list[dict]:
    grouped: dict[str, list[dict]] = {}
    for row in candidates:
        grouped.setdefault(row["official"], []).append(row)
    ready = []
    for official, pool in grouped.items():
        counts: dict[tuple[int, int], dict[str, int]] = {}
        for row in pool:
            key = (int(row["displayed_width"]), int(row["displayed_height"]))
            counts.setdefault(key, {"L1": 0, "L2": 0})
            counts[key][row["location"]] += 1
        compatible = [key for key, item in counts.items() if item["L1"] and item["L2"]]
        if not compatible:
            continue
        compatible.sort(key=lambda key: (-(counts[key]["L1"] + counts[key]["L2"]), f"{key[0]}x{key[1]}"))
        sample = pool[0]
        ready.append({"official": official, "key": sample["key"], "model": sample["model"], "short": sample["short"], "geometry": compatible[0]})
    return ready


def _acquire(primary: list[dict], candidates: list[dict], ranked: list[dict]) -> tuple[list[dict], list[dict]]:
    from r2b.geometry import even_center_crop

    from .common import budget_ok

    chosen = []
    attempts = []
    seen = {}
    order = primary + [item for item in ranked if item["official"] not in {row["official"] for row in primary}]
    for device in order:
        if not budget_ok():
            raise RuntimeError("resource budget exhausted before cohort acquisition finished")
        if len({row["device_key"] for row in chosen}) >= 8:
            break
        geometry = device["geometry"]
        device_rows = []
        failed = False
        for location, role in (("L1", "R1"), ("L2", "P1")):
            ordered = sorted(
                [row for row in candidates if row["official"] == device["official"] and row["location"] == location and (int(row["displayed_width"]), int(row["displayed_height"])) == geometry],
                key=lambda row: row["selection_key"],
            )
            accepted = None
            for index, row in enumerate(ordered[:MAX_ATTEMPTS_PER_LOCATION]):
                destination = SOURCES / row["official"] / row["relative_path"]
                outcome = _download_candidate(row, destination, seen)
                outcome.update({"attempt_index": index, "role": role, "device_key": device["key"]})
                attempts.append(outcome)
                if outcome["accepted"]:
                    accepted = _row(device, row, role, geometry, outcome, even_center_crop)
                    seen[outcome["sha256"]] = accepted["recording_id"]
                    break
            if accepted is None:
                failed = True
                break
            device_rows.append(accepted)
        if failed:
            log(f"device {device['key']} did not yield two intact recordings")
            continue
        chosen.extend(device_rows)
        log(f"selected {device['key']} {geometry[0]}x{geometry[1]}")
    return chosen, attempts


def _download_candidate(row: dict, destination: Path, seen: dict) -> dict:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists() or destination.stat().st_size == 0:
        try:
            _http_to(row["url"], destination, resume=True)
        except Exception as exc:
            return {"accepted": False, "reason": f"download_failed:{type(exc).__name__}", "url": row["url"], "detail": str(exc)[:500]}
    digest = sha256_file(destination)
    if digest in seen:
        return {"accepted": False, "reason": "duplicate_source_bytes", "sha256": digest, "url": row["url"]}
    try:
        probed = _probe(destination)
    except Exception as exc:
        return {"accepted": False, "reason": "corrupt_or_unreadable", "sha256": digest, "url": row["url"], "detail": str(exc)[:500]}
    displayed = _probe_displayed(probed)
    frames = probed.get("nb_frames")
    if frames is None or not str(frames).isdigit():
        frames = _count_frames(destination)
    reason = ""
    if probed.get("codec_name") not in {"h264", "avc1", "hevc", "hvc1"}:
        reason = f"undecodable_or_unregistered_codec:{probed.get('codec_name')}"
    elif displayed != (int(row["displayed_width"]), int(row["displayed_height"])):
        reason = f"probe_geometry_{displayed[0]}x{displayed[1]}_differs_from_metadata"
    elif frames is None or int(frames) < MIN_FRAMES:
        reason = f"frame_count_{frames}"
    decision = None
    if reason == "":
        try:
            decision = _resolve_range(destination, probed)
        except RuntimeError as exc:
            reason = "unresolved_color_range" if "conflicting" in str(exc) else str(exc)[:200]
    return {
        "accepted": reason == "",
        "reason": reason,
        "sha256": digest,
        "bytes": destination.stat().st_size,
        "frames": frames,
        "probe": probed,
        "range": decision,
        "url": row["url"],
        "path": str(destination),
    }


def _row(device, row, role, geometry, outcome, even_center_crop) -> dict:
    probed = outcome["probe"]
    decision = outcome["range"]
    crop_x, crop_y = even_center_crop(geometry[0], geometry[1], CROP_W, CROP_H)
    return {
        "recording_id": f"{device['key']}_{role}",
        "device_key": device["key"],
        "official": device["official"],
        "model_id": device["model"],
        "role": role,
        "location": row["location"],
        "relative_path": row["relative_path"],
        "source_url": row["url"],
        "local_path": outcome["path"],
        "sha256": outcome["sha256"],
        "bytes": outcome["bytes"],
        "selection_key": row["selection_key"],
        "displayed_width": geometry[0],
        "displayed_height": geometry[1],
        "stored_width": probed["width"],
        "stored_height": probed["height"],
        "rotation": probed.get("rotation") or row["rotation"],
        "frame_count": outcome["frames"],
        "crop_x": crop_x,
        "crop_y": crop_y,
        "common_origin_x": 128,
        "common_origin_y": 128,
        "range_mode": decision["mode"],
        "range_name": decision["name"],
        "pix_fmt": probed.get("pix_fmt"),
        "codec_name": probed.get("codec_name"),
        "create_date": row.get("create_date", ""),
        "original_name": row.get("original_name", ""),
        "license": "CC BY-SA 4.0",
        "redistributed_in_handoff": False,
    }
