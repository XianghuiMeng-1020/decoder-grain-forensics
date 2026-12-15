"""Official FloreView inventory, deterministic source selection, and resumable download."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from r5.common import MANIFESTS, RESOURCES, RESULTS, ROOT, SOURCES, log, sha256_file, write_csv, write_json
from r5.protocol import (
    ANCHORS,
    DATASET_INDEX,
    DEVICES,
    DOI,
    LICENSE,
    LICENSE_URL,
    LOCAL_SUPPLEMENTS,
    MAX_ATTEMPTS_PER_LOCATION,
    MIN_FRAMES,
    PAPER_PAGE,
    README_URL,
    SELECTION_SALT,
    STATISTICS_URL,
    WIDTH,
    HEIGHT,
)


def verify_historical() -> dict:
    rows = []
    for name, spec in ANCHORS.items():
        path = ROOT / spec["relative"]
        exists = path.exists()
        digest = sha256_file(path) if exists else None
        size = path.stat().st_size if exists else None
        rows.append({
            "name": name,
            "relative": spec["relative"],
            "exists": exists,
            "bytes": size,
            "sha256": digest,
            "expected_bytes": spec["bytes"],
            "expected_sha256": spec["sha256"],
            "match": exists and size == spec["bytes"] and digest == spec["sha256"],
        })
    supplements = []
    for name, spec in LOCAL_SUPPLEMENTS.items():
        path = ROOT / name
        exists = path.exists()
        digest = sha256_file(path) if exists else None
        size = path.stat().st_size if exists else None
        supplements.append({
            "name": name,
            "exists": exists,
            "bytes": size,
            "sha256": digest,
            "expected_bytes": spec["bytes"],
            "expected_sha256": spec["sha256"],
            "match": exists and size == spec["bytes"] and digest == spec["sha256"],
            "uploaded_to_pi_in_previous_turn": False,
            "local_absence_would_be_required_to_call_this_data_loss": False,
        })
    usage = shutil.disk_usage(ROOT)
    report = {
        "archives": rows,
        "all_match": all(row["match"] for row in rows),
        "local_supplements": supplements,
        "local_supplements_match": all(row["match"] for row in supplements),
        "disk_total_bytes": usage.total,
        "disk_free_bytes": usage.free,
        "destructive_cleanup": False,
    }
    write_json(RESULTS / "historical_integrity_report.json", report)
    return report


def select_sources() -> list[dict]:
    _fetch_official_lists()
    inventory = _inventory()
    metadata = _metadata()
    candidates, exclusions = _candidates(inventory, metadata)
    chosen, attempts = _choose(candidates, exclusions)
    write_csv(RESULTS / "native_recording_inventory.csv", candidates + exclusions)
    write_csv(MANIFESTS / "native_recording_inventory.csv", candidates + exclusions)
    write_csv(RESULTS / "registered_source_selection.csv", chosen)
    write_csv(MANIFESTS / "registered_source_selection.csv", chosen)
    write_csv(RESULTS / "source_independence_results.csv", _independence(chosen))
    access = {
        "doi": DOI,
        "paper_page": PAPER_PAGE,
        "license": LICENSE,
        "license_url": LICENSE_URL,
        "dataset_index": DATASET_INDEX,
        "readme": README_URL,
        "statistics_index": STATISTICS_URL,
        "same_research_group_as_vision": True,
        "independently_collected_by_a_different_institution": False,
        "devices_requested": [row["official"] for row in DEVICES],
        "selected_recordings": len(chosen),
        "complete_six_device_cohort": len(chosen) == 12 and len({row["device_key"] for row in chosen}) == 6,
        "attempts": attempts,
        "d39_inventory_urls": sum(1 for row in candidates + exclusions if row["official"] == "D39_Motorola_MotoG5"),
    }
    write_json(RESULTS / "dataset_access_report.json", access)
    if len(chosen) != 12:
        log(f"source selection incomplete selected={len(chosen)}")
    return chosen


def _fetch_official_lists() -> None:
    RESOURCES.mkdir(parents=True, exist_ok=True)
    _download_text(DATASET_INDEX, RESOURCES / "FloreView_Dataset.txt")
    _download_text(README_URL, RESOURCES / "readme.md")
    _download_text(STATISTICS_URL, RESOURCES / "FloreView_Statistics.txt")
    for device in DEVICES:
        url = f"https://lesc.dinfo.unifi.it/FloreView/Statistics/videos/{device['short']}_videos.csv"
        _download_text(url, RESOURCES / f"{device['short']}_videos.csv")


def _download_text(url: str, destination: Path) -> None:
    if destination.exists() and destination.stat().st_size > 0:
        return
    _http_to(url, destination)


def _inventory() -> list[str]:
    return [line.strip() for line in (RESOURCES / "FloreView_Dataset.txt").read_text(encoding="utf-8").splitlines() if line.strip()]


def _metadata() -> dict[str, dict]:
    rows = {}
    for device in DEVICES:
        with (RESOURCES / f"{device['short']}_videos.csv").open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                rows[row["File Name"]] = row
    return rows


def _candidates(inventory: list[str], metadata: dict[str, dict]) -> tuple[list[dict], list[dict]]:
    kept = []
    excluded = []
    for device in DEVICES:
        prefix = f"https://lesc.dinfo.unifi.it/FloreView/Dataset/{device['official']}/"
        for url in inventory:
            if not url.startswith(prefix):
                continue
            relative = url[len(prefix):]
            parts = relative.split("/")
            reason = _inventory_reason(relative, parts)
            name = parts[-1]
            meta = metadata.get(name)
            record = {
                "device_key": device["key"],
                "official": device["official"],
                "model": device["model"],
                "group": device["group"],
                "url": url,
                "relative_path": relative,
                "file_name": name,
                "location": parts[2] if len(parts) > 2 else "",
                "eligible_metadata": False,
                "exclusion_reason": reason or "",
                "displayed_width": "",
                "displayed_height": "",
                "rotation": "",
                "estimated_frames": "",
                "selection_key": "",
            }
            if reason:
                excluded.append(record)
                continue
            if meta is None:
                record["exclusion_reason"] = "official_video_statistics_missing"
                excluded.append(record)
                continue
            width, height, rotation = _displayed(meta)
            estimate = float(meta["Media Duration"]) * float(meta["Video Frame Rate"])
            record.update({
                "displayed_width": width,
                "displayed_height": height,
                "rotation": rotation,
                "estimated_frames": estimate,
                "image_size": meta.get("Image Size", ""),
                "create_date": meta.get("Create Date", ""),
                "original_name": meta.get("Original Name", ""),
                "codec_metadata": meta.get("Compressor ID", ""),
            })
            if estimate < MIN_FRAMES:
                record["exclusion_reason"] = "metadata_duration_below_112_frames"
                excluded.append(record)
                continue
            if width < WIDTH or height < HEIGHT:
                record["exclusion_reason"] = "metadata_geometry_smaller_than_640x384"
                excluded.append(record)
                continue
            record["eligible_metadata"] = True
            record["selection_key"] = hashlib.sha256(
                f"{SELECTION_SALT}:{device['official']}:{relative}".encode("utf-8")
            ).hexdigest()
            kept.append(record)
    return kept, excluded


def _inventory_reason(relative: str, parts: list[str]) -> str:
    lowered = relative.lower()
    if relative.startswith("Extra-Data/") or "/Extra-Data/" in relative:
        return "extra_data"
    if not relative.startswith("Nat/jpeg-h264/"):
        return "outside_registered_nat_jpeg_h264"
    if len(parts) < 4 or parts[2] not in {"L1", "L2"}:
        return "outside_registered_L1_L2"
    if not lowered.endswith(".mp4"):
        return "non_video"
    return ""


def _displayed(meta: dict) -> tuple[int, int, str]:
    width, height = (int(part) for part in meta["Image Size"].split())
    rotation = str(meta.get("Rotation", "0")).strip()
    try:
        angle = abs(float(rotation))
    except ValueError:
        angle = 0.0
    if abs(angle - 90) < 1 or abs(angle - 270) < 1:
        return height, width, rotation
    return width, height, rotation


def _choose(candidates: list[dict], exclusions: list[dict]) -> tuple[list[dict], list[dict]]:
    chosen = []
    attempts = []
    seen_hashes = {}
    for device in DEVICES:
        pool = [row for row in candidates if row["device_key"] == device["key"]]
        geometry = _geometry_choice(pool)
        if geometry is None:
            attempts.append({"device_key": device["key"], "result": "no_compatible_geometry"})
            continue
        for location, role in (("L1", "R1"), ("L2", "P1")):
            ordered = sorted(
                [row for row in pool if row["location"] == location and (int(row["displayed_width"]), int(row["displayed_height"])) == geometry],
                key=lambda row: row["selection_key"],
            )
            accepted = None
            for index, row in enumerate(ordered[:MAX_ATTEMPTS_PER_LOCATION]):
                outcome = _inspect_download(row, seen_hashes)
                outcome["attempt_index"] = index
                outcome["role"] = role
                attempts.append(outcome)
                if outcome["accepted"]:
                    accepted = _selected_row(device, row, role, geometry, outcome)
                    seen_hashes[outcome["sha256"]] = accepted["recording_id"]
                    break
                row_copy = dict(row)
                row_copy["eligible_metadata"] = False
                row_copy["exclusion_reason"] = outcome["reason"]
                exclusions.append(row_copy)
            if accepted is None:
                attempts.append({"device_key": device["key"], "location": location, "result": "no_eligible_file"})
            else:
                chosen.append(accepted)
                log(f"selected {accepted['recording_id']} {accepted['relative_path']}")
    return chosen, attempts


def _geometry_choice(pool: list[dict]) -> tuple[int, int] | None:
    counts: dict[tuple[int, int], dict[str, int]] = {}
    for row in pool:
        key = (int(row["displayed_width"]), int(row["displayed_height"]))
        counts.setdefault(key, {"L1": 0, "L2": 0})
        counts[key][row["location"]] += 1
    compatible = [key for key, item in counts.items() if item["L1"] > 0 and item["L2"] > 0]
    if not compatible:
        return None
    compatible.sort(key=lambda key: (-(counts[key]["L1"] + counts[key]["L2"]), f"{key[0]}x{key[1]}"))
    return compatible[0]


def _inspect_download(row: dict, seen_hashes: dict[str, str]) -> dict:
    destination = SOURCES / row["official"] / row["relative_path"]
    try:
        _download_file(row["url"], destination)
    except Exception as exc:
        return {"accepted": False, "reason": f"download_failed:{type(exc).__name__}", "url": row["url"], "detail": str(exc)[:500]}
    digest = sha256_file(destination)
    if digest in seen_hashes:
        return {"accepted": False, "reason": "duplicate_source_bytes", "sha256": digest, "duplicate_of": seen_hashes[digest], "url": row["url"]}
    try:
        probed = _probe(destination)
    except Exception as exc:
        return {"accepted": False, "reason": "corrupt_or_unreadable", "sha256": digest, "url": row["url"], "detail": str(exc)[:500]}
    displayed = _probe_displayed(probed)
    frames = probed.get("nb_frames")
    if frames is None:
        frames = _count_frames(destination)
    reason = ""
    # The registered Nat/jpeg-h264 directory is the official original location.
    # D23's official compressor id is hvc1. That is still the original in this directory,
    # and the canonical stage decodes it to displayed YUV before the controlled AV1 encode.
    if probed.get("codec_name") not in {"h264", "avc1", "hevc", "hvc1"}:
        reason = f"undecodable_or_unregistered_codec:{probed.get('codec_name')}"
    elif displayed != (int(row["displayed_width"]), int(row["displayed_height"])):
        reason = f"probe_geometry_{displayed[0]}x{displayed[1]}_differs_from_metadata"
    elif frames is None or int(frames) < MIN_FRAMES:
        reason = f"frame_count_{frames}"
    elif displayed[0] < WIDTH or displayed[1] < HEIGHT:
        reason = "probe_geometry_smaller_than_640x384"
    range_decision_record = None
    if reason == "":
        try:
            range_decision_record = _resolve_range(destination, probed)
        except RuntimeError as exc:
            if "conflicting color-range metadata" not in str(exc):
                raise
            reason = "unresolved_container_and_decoder_color_range_conflict"
    return {
        "accepted": reason == "",
        "reason": reason,
        "sha256": digest,
        "bytes": destination.stat().st_size,
        "frames": frames,
        "probe": probed,
        "range": range_decision_record,
        "url": row["url"],
        "path": str(destination),
    }


def _resolve_range(path: Path, probed: dict) -> dict:
    """Use the audited R3A rule. A yuvj container with a limited tag follows the decoded frame."""
    from r3a.inventory import _decoded_frame_color, resolve_range_metadata

    try:
        return resolve_range_metadata(probed, None)
    except RuntimeError as exc:
        if "conflicting color-range metadata" not in str(exc):
            raise
        return resolve_range_metadata(probed, _decoded_frame_color(path))


def _probe_displayed(probed: dict) -> tuple[int, int]:
    rotation = probed.get("rotation")
    try:
        angle = abs(float(rotation))
    except (TypeError, ValueError):
        angle = 0.0
    if abs(angle - 90) < 1 or abs(angle - 270) < 1:
        return int(probed["height"]), int(probed["width"])
    return int(probed["width"]), int(probed["height"])


def _selected_row(device: dict, row: dict, role: str, geometry: tuple[int, int], outcome: dict) -> dict:
    from r2b.geometry import even_center_crop

    probed = outcome["probe"]
    decision = outcome["range"]
    crop_x, crop_y = even_center_crop(geometry[0], geometry[1], WIDTH, HEIGHT)
    return {
        "recording_id": f"{device['key']}_{role}",
        "device_key": device["key"],
        "official": device["official"],
        "model_id": device["model"],
        "group": device["group"],
        "cohort": "confirmation",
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
        "range_metadata_source": decision.get("range_metadata_source", ""),
        "container_range_conflict": bool(decision.get("container_range_conflict")),
        "container_color_range": decision.get("container_color_range") or "",
        "decoder_color_range": decision.get("decoder_color_range") or "",
        "pix_fmt": probed.get("pix_fmt"),
        "codec_name": probed.get("codec_name"),
        "create_date": row.get("create_date", ""),
        "original_name": row.get("original_name", ""),
        "duration": probed.get("duration"),
        "license": LICENSE,
    }


def _independence(chosen: list[dict]) -> list[dict]:
    rows = []
    by_device = {}
    for row in chosen:
        by_device.setdefault(row["device_key"], []).append(row)
    for device, items in by_device.items():
        roles = {item["role"]: item for item in items}
        if "R1" in roles and "P1" in roles:
            left, right = roles["R1"], roles["P1"]
            rows.append({
                "device_key": device,
                "r1_path": left["relative_path"],
                "p1_path": right["relative_path"],
                "distinct_paths": left["relative_path"] != right["relative_path"],
                "distinct_sha256": left["sha256"] != right["sha256"],
                "r1_location": left["location"],
                "p1_location": right["location"],
                "same_displayed_geometry": (left["displayed_width"], left["displayed_height"]) == (right["displayed_width"], right["displayed_height"]),
            })
    return rows


def _download_file(url: str, destination: Path) -> None:
    if destination.exists() and destination.stat().st_size > 0:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".partial")
    _http_to(url, partial, resume=True)
    partial.replace(destination)


def _http_to(url: str, destination: Path, resume: bool = False) -> None:
    """One writer. Each attempt recomputes Range from the bytes already on disk."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(5):
        try:
            existing = destination.stat().st_size if destination.exists() else 0
            headers = {"User-Agent": "PRIV12-R5 research"}
            if resume and existing:
                headers["Range"] = f"bytes={existing}-"
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=180) as response:
                retry_after = response.headers.get("Retry-After")
                if response.status == 429:
                    time.sleep(float(retry_after or 5))
                    continue
                if response.status == 206:
                    start, total = _content_range(response.headers.get("Content-Range"))
                    if start != existing:
                        raise RuntimeError(f"range start {start} does not match local {existing}")
                    mode = "ab"
                    expected = total
                else:
                    if destination.exists():
                        destination.unlink()
                    mode = "wb"
                    length = response.headers.get("Content-Length")
                    expected = int(length) if length and str(length).isdigit() else None
                    existing = 0
                written = existing
                next_mark = written + (8 << 20)
                with destination.open(mode) as handle:
                    while True:
                        chunk = response.read(1 << 20)
                        if not chunk:
                            break
                        handle.write(chunk)
                        written += len(chunk)
                        if written >= next_mark:
                            log(f"download {destination.name} {written}")
                            next_mark += 8 << 20
                size = destination.stat().st_size
                if expected is not None and size != expected:
                    raise RuntimeError(f"incomplete download {size} != {expected}")
                log(f"download complete {destination.name} {size}")
                return
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                time.sleep(float(exc.headers.get("Retry-After") or 5))
                continue
            if attempt == 4:
                raise
            time.sleep(2 * (attempt + 1))
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"download failed {url}")


def _content_range(value: str | None) -> tuple[int, int]:
    if not value or not value.startswith("bytes "):
        raise RuntimeError(f"missing content range {value}")
    span, total = value[6:].split("/")
    start = int(span.split("-")[0])
    if total == "*":
        raise RuntimeError(f"unknown content length {value}")
    return start, int(total)


def _probe(path: Path) -> dict:
    from r2b.geometry import probe_source

    return probe_source(path)


def _count_frames(path: Path) -> int | None:
    from r2b.common import command_env, tool

    command = [
        tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False, env=command_env())
    text = (completed.stdout or "").strip()
    if completed.returncode != 0 or not text.isdigit():
        return None
    return int(text)
