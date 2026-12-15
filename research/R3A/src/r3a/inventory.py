"""Official archive inventory and hash-ordered source registration."""

from __future__ import annotations

import hashlib
import os
import tarfile
from pathlib import Path

from .common import DATA, MANIFESTS, RESULTS, log, sha256_file, write_csv, write_json
from .rules import (
    DEVICE_LABELS,
    ENROLLMENT_ROLES,
    MIN_FRAMES,
    MODEL_BY_ID,
    MODELS,
    PROBE_ROLES,
    ROLES,
    SELECTION_SALT,
    VIDEO_SUFFIXES,
    WIDTH,
    HEIGHT,
    device_key,
    recording_id,
)


def selection_digest(model_id: str, device_id: str, member_path: str) -> str:
    text = f"{SELECTION_SALT}:{model_id}:{device_id}:{member_path}"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def resolve_range_metadata(container: dict, decoder_frame: dict | None = None) -> dict:
    """Apply the audited range rule without scaling full-range samples as limited.

    A container that simultaneously carries a yuvj pixel format and a limited-range
    tag is rejected by the registered decision. The decoded picture metadata is then
    used. Decoder full-range tags stay on the full-range formula.
    """
    from r2b.color import range_decision

    def call(source: dict) -> dict:
        return range_decision(
            source.get("pix_fmt"), source.get("color_range"), source.get("color_space"),
            source.get("color_primaries"), source.get("color_transfer"),
        )

    try:
        decision = call(container)
    except RuntimeError as exc:
        if "conflicting color-range metadata" not in str(exc):
            raise
        if decoder_frame is None:
            raise
        decision = call(decoder_frame)
        decision["range_metadata_source"] = "decoder_frame"
        decision["container_range_conflict"] = True
        decision["container_color_range"] = container.get("color_range")
        decision["container_color_space"] = container.get("color_space")
        decision["decoder_color_range"] = decoder_frame.get("color_range")
        decision["decoder_color_space"] = decoder_frame.get("color_space")
        return decision
    decision["range_metadata_source"] = "container_stream"
    decision["container_range_conflict"] = False
    decision["container_color_range"] = container.get("color_range")
    decision["container_color_space"] = container.get("color_space")
    decision["decoder_color_range"] = ""
    decision["decoder_color_space"] = ""
    return decision


def displayed_dimensions(width: int, height: int, rotation) -> tuple[int, int, float]:
    angle = 0.0
    if rotation not in (None, "", "0", 0, 0.0):
        angle = abs(float(rotation)) % 360.0
    if angle in (90.0, 270.0):
        return int(height), int(width), angle
    return int(width), int(height), angle


def geometry_key(width: int, height: int) -> str:
    return f"{int(width)}x{int(height)}"


def choose_geometry(keys: list[str]) -> str:
    counts: dict[str, int] = {}
    for key in keys:
        counts[key] = counts.get(key, 0) + 1
    return sorted(counts, key=lambda item: (-counts[item], item))[0]


def _safe_members(archive: Path):
    with tarfile.open(archive, "r:gz") as handle:
        for member in handle.getmembers():
            parts = Path(member.name).parts
            if member.name.startswith("/") or ".." in parts:
                raise RuntimeError(f"path traversal rejected: {member.name}")
            if member.issym() or member.islnk():
                raise RuntimeError(f"link entry rejected: {member.name}")
            yield member


def extract_archive(archive: Path, destination: Path) -> list[Path]:
    destination.mkdir(parents=True, exist_ok=True)
    written = []
    with tarfile.open(archive, "r:gz") as handle:
        for member in handle.getmembers():
            parts = Path(member.name).parts
            if member.name.startswith("/") or ".." in parts:
                raise RuntimeError(f"path traversal rejected: {member.name}")
            if member.issym() or member.islnk():
                raise RuntimeError(f"link entry rejected: {member.name}")
            if not member.isfile():
                continue
            suffix = Path(member.name).suffix.lower()
            keep = suffix in VIDEO_SUFFIXES or suffix in {".txt", ".csv", ".md", ".json", ".html"}
            if not keep:
                continue
            target = destination / member.name
            if target.exists() and target.is_file() and target.stat().st_size == member.size:
                written.append(target)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            source = handle.extractfile(member)
            if source is None:
                raise RuntimeError(f"missing member payload: {member.name}")
            temporary = target.with_name(target.name + ".part")
            with temporary.open("wb") as output:
                while True:
                    chunk = source.read(8 << 20)
                    if not chunk:
                        break
                    output.write(chunk)
            os.replace(temporary, target)
            written.append(target)
    return written


def _decoded_frame_color(path: Path) -> dict:
    import json
    import subprocess

    from r2b.common import command_env, tool

    command = [
        tool("ffprobe"), "-v", "error", "-select_streams", "v:0",
        "-read_intervals", "%+#1", "-show_frames",
        "-show_entries", "frame=pix_fmt,color_range,color_space,color_primaries,color_transfer",
        "-of", "json", str(path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False, env=command_env())
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr[-1500:])
    frames = json.loads(completed.stdout).get("frames") or []
    if not frames:
        raise RuntimeError(f"no decoded frame color metadata for {path.name}")
    frame = frames[0]
    return {
        "pix_fmt": frame.get("pix_fmt"),
        "color_range": frame.get("color_range"),
        "color_space": frame.get("color_space"),
        "color_primaries": frame.get("color_primaries"),
        "color_transfer": frame.get("color_transfer"),
    }


def _probe(path: Path) -> dict | None:
    from r2b.geometry import probe_source

    try:
        return probe_source(path)
    except Exception as exc:
        return {"error": str(exc)}


def _count_frames(path: Path) -> int | None:
    import json
    import subprocess

    from r2b.common import command_env, tool

    command = [
        tool("ffprobe"), "-v", "error", "-count_frames", "-select_streams", "v:0",
        "-show_entries", "stream=nb_read_frames", "-of", "json", str(path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False, env=command_env())
    if completed.returncode != 0:
        return None
    try:
        stream = json.loads(completed.stdout)["streams"][0]
        value = stream.get("nb_read_frames")
        return int(value) if value not in (None, "N/A") else None
    except (KeyError, ValueError, IndexError, json.JSONDecodeError):
        return None


def inventory_and_select() -> dict:
    archive_rows = []
    recordings = []
    for model in MODELS:
        for device_id, split in (("A", "eval-A"), ("B", "eval-B")):
            filename = f"{device_id}_{model['archive']}"
            archive = DATA / "archives" / filename
            if not archive.exists():
                raise RuntimeError(f"missing official archive {archive}")
            digest = sha256_file(archive)
            members = list(_safe_members(archive))
            archive_rows.append({
                "model_id": model["model_id"],
                "model_name": model["model_name"],
                "cohort": model["cohort"],
                "device_id": device_id,
                "physical_device_convention": f"DuplicateDevices/{split} is physical device {device_id}",
                "official_directory": split,
                "archive_filename": filename,
                "archive_bytes": archive.stat().st_size,
                "archive_sha256": digest,
                "url": f"https://research.coe.drexel.edu/shared/ece/misl/VideoACID/DuplicateDevices/{split}/{model['archive']}",
                "member_count": len(members),
                "tar_readable": True,
            })
            extracted = extract_archive(archive, DATA / "extracted" / f"{model['model_id']}_{device_id}")
            for path in extracted:
                if path.suffix.lower() not in VIDEO_SUFFIXES:
                    continue
                member = str(path.relative_to(DATA / "extracted" / f"{model['model_id']}_{device_id}"))
                probed = _probe(path)
                file_sha = sha256_file(path)
                row = {
                    "model_id": model["model_id"],
                    "model_name": model["model_name"],
                    "cohort": model["cohort"],
                    "device_id": device_id,
                    "device_key": device_key(model["model_id"], device_id),
                    "archive_filename": filename,
                    "archive_sha256": digest,
                    "member_path": member,
                    "filename": path.name,
                    "bytes": path.stat().st_size,
                    "sha256": file_sha,
                    "local_path": str(path),
                }
                if probed is None or "error" in probed:
                    row.update({
                        "decodable": False,
                        "eligibility": "undecodable",
                        "reason": (probed or {}).get("error", "probe failed"),
                    })
                    recordings.append(row)
                    continue
                frames = probed.get("nb_frames")
                if frames is None:
                    frames = _count_frames(path)
                display_w, display_h, angle = displayed_dimensions(probed["width"], probed["height"], probed.get("rotation"))
                try:
                    decision = resolve_range_metadata(probed, None)
                except RuntimeError as exc:
                    if "conflicting color-range metadata" not in str(exc):
                        raise
                    decision = resolve_range_metadata(probed, _decoded_frame_color(path))
                row.update({
                    "decodable": True,
                    "codec": probed.get("codec_name"),
                    "pix_fmt": probed.get("pix_fmt"),
                    "stored_width": probed.get("width"),
                    "stored_height": probed.get("height"),
                    "displayed_width": display_w,
                    "displayed_height": display_h,
                    "geometry": geometry_key(display_w, display_h),
                    "rotation": probed.get("rotation"),
                    "rotation_degrees_used": angle,
                    "frame_count": frames,
                    "color_range": probed.get("color_range"),
                    "color_space": probed.get("color_space"),
                    "color_primaries": probed.get("color_primaries"),
                    "color_transfer": probed.get("color_transfer"),
                    "range_mode": decision["mode"],
                    "range_name": decision["name"],
                    "range_metadata_source": decision["range_metadata_source"],
                    "container_range_conflict": decision["container_range_conflict"],
                    "decoder_color_range": decision.get("decoder_color_range", ""),
                    "decoder_color_space": decision.get("decoder_color_space", ""),
                    "duration": probed.get("duration"),
                    "avg_frame_rate": probed.get("avg_frame_rate"),
                    "side_data_types": "|".join(probed.get("side_data_types") or []),
                    "stabilization_note": "side_data_present" if probed.get("side_data_types") else "no_stabilization_metadata_observed",
                    "sensor_alignment": "displayed_geometry_is_not_sensor_alignment",
                })
                recordings.append(row)
            log(f"inventoried {model['model_id']} device {device_id}: {sum(1 for row in recordings if row['device_key'] == device_key(model['model_id'], device_id))} videos")

    by_hash: dict[str, list[dict]] = {}
    for row in recordings:
        if row.get("sha256"):
            by_hash.setdefault(row["sha256"], []).append(row)
    duplicate_hashes = set()
    for digest, group in by_hash.items():
        if len(group) < 2:
            continue
        duplicate_hashes.add(digest)
        ordered = sorted(group, key=lambda item: (item["model_id"], item["device_id"], item["member_path"]))
        for item in ordered[1:]:
            item["duplicate_of"] = ordered[0]["member_path"]
            item["duplicate_device"] = ordered[0]["device_key"]

    for row in recordings:
        reasons = []
        if not row.get("decodable"):
            reasons.append("undecodable")
        else:
            frames = row.get("frame_count")
            if frames is None or int(frames) < MIN_FRAMES:
                reasons.append("insufficient_consecutive_frames")
            if int(row["displayed_width"]) < WIDTH or int(row["displayed_height"]) < HEIGHT:
                reasons.append("insufficient_displayed_dimensions")
            if row.get("sha256") in duplicate_hashes and row.get("duplicate_of"):
                reasons.append("duplicate_original_bytes")
        row["pre_geometry_reasons"] = "|".join(reasons)
        row["geometry_candidate"] = not reasons

    selected_rows = []
    eligibility_rows = []
    for model in MODELS:
        for device_id in DEVICE_LABELS:
            key = device_key(model["model_id"], device_id)
            group = [row for row in recordings if row.get("device_key") == key]
            candidates = [row for row in group if row.get("geometry_candidate")]
            if not candidates:
                chosen = ""
                eligible = []
            else:
                chosen = choose_geometry([row["geometry"] for row in candidates])
                eligible = [row for row in candidates if row["geometry"] == chosen]
            for row in group:
                reasons = [part for part in str(row.get("pre_geometry_reasons") or "").split("|") if part]
                if row.get("geometry_candidate") and chosen and row.get("geometry") != chosen:
                    reasons.append("incompatible_within_device_geometry")
                status = "eligible" if row.get("geometry_candidate") and row.get("geometry") == chosen and chosen else "ineligible"
                if not chosen and row.get("geometry_candidate"):
                    status = "ineligible"
                    reasons.append("no_common_geometry")
                row["eligibility"] = status
                row["reason"] = "|".join(reasons)
                row["selected_geometry"] = chosen
                row["selection_digest"] = selection_digest(row["model_id"], row["device_id"], row["member_path"]) if status == "eligible" else ""
            eligible.sort(key=lambda item: (item["selection_digest"], item["member_path"]))
            for index, row in enumerate(eligible):
                if index < 4:
                    role = ROLES[index]
                    row["assigned_role"] = role
                    row["role"] = role
                    row["assignment"] = "enrollment" if role in ENROLLMENT_ROLES else "probe"
                    row["recording_id"] = recording_id(row["model_id"], row["device_id"], role)
                    selected_rows.append(row)
                else:
                    row["assigned_role"] = ""
                    row["assignment"] = ""
                    row["recording_id"] = ""
            for row in group:
                eligibility_rows.append(row)
            if len(eligible) < 4:
                log(f"SHORTFALL {key}: eligible {len(eligible)} in geometry {chosen or 'none'}")

    inventory_fields = _fields(recordings)
    eligibility_fields = _fields(eligibility_rows)
    write_csv(RESULTS / "dataset_archive_manifest.csv", archive_rows)
    write_csv(MANIFESTS / "dataset_archive_manifest.csv", archive_rows)
    write_csv(RESULTS / "native_recording_inventory.csv", recordings, inventory_fields)
    write_csv(MANIFESTS / "native_recording_inventory.csv", recordings, inventory_fields)
    write_csv(RESULTS / "native_recording_eligibility.csv", eligibility_rows, eligibility_fields)
    write_csv(MANIFESTS / "native_recording_eligibility.csv", eligibility_rows, eligibility_fields)
    selection_fields = _fields(selected_rows) if selected_rows else ["recording_id"]
    write_csv(RESULTS / "registered_source_selection.csv", selected_rows, selection_fields)
    write_csv(MANIFESTS / "registered_source_selection.csv", selected_rows, selection_fields)
    assignments = []
    for row in selected_rows:
        assignments.append({
            "recording_id": row["recording_id"],
            "model_id": row["model_id"],
            "model_name": row["model_name"],
            "cohort": row["cohort"],
            "device_id": row["device_id"],
            "device_key": row["device_key"],
            "role": row["assigned_role"],
            "assignment": row["assignment"],
            "member_path": row["member_path"],
            "sha256": row["sha256"],
            "bytes": row["bytes"],
            "geometry": row["geometry"],
            "range_mode": row["range_mode"],
            "range_name": row["range_name"],
            "range_metadata_source": row.get("range_metadata_source", ""),
            "container_range_conflict": row.get("container_range_conflict", False),
            "decoder_color_range": row.get("decoder_color_range", ""),
            "decoder_color_space": row.get("decoder_color_space", ""),
            "selection_digest": row["selection_digest"],
            "archive_sha256": row["archive_sha256"],
        })
    write_csv(RESULTS / "reference_probe_assignment.csv", assignments)
    write_csv(MANIFESTS / "reference_probe_assignment.csv", assignments)
    hashes = [row["sha256"] for row in selected_rows]
    summary = {
        "archives": len(archive_rows),
        "videos": len(recordings),
        "selected": len(selected_rows),
        "expected_selected": 32,
        "duplicate_hash_groups": len(duplicate_hashes),
        "selected_hashes_unique": len(hashes) == len(set(hashes)),
        "devices_short": [
            device_key(model["model_id"], device_id)
            for model in MODELS
            for device_id in DEVICE_LABELS
            if sum(1 for row in selected_rows if row["device_key"] == device_key(model["model_id"], device_id)) < 4
        ],
        "complete": len(selected_rows) == 32 and len(hashes) == len(set(hashes)),
    }
    write_json(MANIFESTS / "selection_summary.json", summary)
    for row in selected_rows:
        source = Path(row["local_path"])
        destination = DATA / "selected_native" / row["recording_id"] / source.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            continue
        try:
            os.link(source, destination)
        except OSError:
            destination.write_bytes(source.read_bytes())
    return summary


def _fields(rows: list[dict]) -> list[str]:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    return fields
