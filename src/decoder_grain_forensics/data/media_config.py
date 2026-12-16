"""Attach registered media fields and stage checksum-matched sources.

Values come from the registered canonical manifest. Missing fields stay
missing so a later step cannot invent a color range or crop.
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

MEDIA_FIELDS = (
    "range_mode",
    "range_name",
    "crop_x",
    "crop_y",
    "rotation",
    "displayed_width",
    "displayed_height",
    "stored_width",
    "stored_height",
    "pix_fmt",
    "role",
)
INTEGER_FIELDS = {
    "crop_x",
    "crop_y",
    "rotation",
    "displayed_width",
    "displayed_height",
    "stored_width",
    "stored_height",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"manifest is empty: {path}")
    return rows


def load_registered_media(path: Path) -> dict[str, dict[str, str]]:
    records = {}
    for row in _read_csv(path):
        recording_id = row.get("recording_id", "").strip()
        if not recording_id:
            raise ValueError(f"registered media row has no recording_id in {path}")
        if recording_id in records:
            raise ValueError(f"duplicate registered media row {recording_id}")
        records[recording_id] = row
    return records


def validate_media_config(row: dict) -> None:
    recording_id = str(row.get("recording_id", "<unknown>"))
    missing = [field for field in MEDIA_FIELDS if row.get(field) in (None, "")]
    if missing:
        raise ValueError(
            f"{recording_id} is missing registered media fields: {', '.join(missing)}"
        )
    if str(row["range_mode"]) not in {"full", "limited"}:
        raise ValueError(
            f"{recording_id} has unregistered range_mode {row['range_mode']!r}"
        )
    for field in INTEGER_FIELDS:
        value = int(row[field])
        if field != "rotation" and value < 0:
            raise ValueError(f"{recording_id} has negative {field}")
    if int(row["displayed_width"]) <= 0 or int(row["displayed_height"]) <= 0:
        raise ValueError(f"{recording_id} has an empty displayed frame")
    if int(row["stored_width"]) <= 0 or int(row["stored_height"]) <= 0:
        raise ValueError(f"{recording_id} has an empty stored frame")


def apply_registered_media(row: dict, registered: dict[str, str]) -> dict:
    """Copy registered fields onto a source row without recomputing them."""
    recording_id = row.get("recording_id", "")
    if not registered:
        raise ValueError(f"no registered media configuration for {recording_id}")
    attached = dict(row)
    for field in MEDIA_FIELDS:
        raw = registered.get(field, "")
        if raw is None or str(raw).strip() == "":
            attached[field] = ""
            continue
        attached[field] = int(str(raw).strip()) if field in INTEGER_FIELDS else str(raw).strip()
    validate_media_config(attached)
    return attached


def _reject_symlink(path: Path) -> None:
    if path.is_symlink():
        raise ValueError(f"refusing symlink {path}")


def stage_verified_file(source: Path, destination: Path, expected_sha256: str, expected_bytes: int) -> str:
    """Copy one registered file when the cache matches its checksum.

    A destination that already matches is left in place. A symlink is
    never followed or created. A cache file with a different checksum
    is not written over the destination.
    """
    expected_sha256 = expected_sha256.strip().lower()
    _reject_symlink(destination)
    if destination.is_file() and destination.stat().st_size == expected_bytes and sha256_file(destination) == expected_sha256:
        return "present"
    _reject_symlink(source)
    if not source.is_file():
        return "absent"
    if source.stat().st_size != expected_bytes or sha256_file(source) != expected_sha256:
        raise ValueError(f"cache file does not match the registered identity: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".copying")
    if temporary.exists() or temporary.is_symlink():
        temporary.unlink()
    with source.open("rb") as incoming, temporary.open("wb") as outgoing:
        for chunk in iter(lambda: incoming.read(1 << 20), b""):
            outgoing.write(chunk)
    if temporary.stat().st_size != expected_bytes or sha256_file(temporary) != expected_sha256:
        temporary.unlink(missing_ok=True)
        raise ValueError(f"staged copy failed checksum verification: {destination.name}")
    temporary.replace(destination)
    return "staged"


def build_source_rows(
    download_manifest: Path,
    registered_manifest: Path,
    data_root: Path,
    cache_root: Path | None = None,
) -> tuple[list[dict], list[str], list[str]]:
    registered = load_registered_media(registered_manifest)
    prepared = []
    missing = []
    actions = []
    for row in _read_csv(download_manifest):
        relative = Path(row["relative_path"])
        destination = data_root / relative
        expected = row["sha256"].strip().lower()
        expected_bytes = int(row["bytes"])
        if cache_root is not None:
            action = stage_verified_file(cache_root / relative, destination, expected, expected_bytes)
            actions.append(f"{action} {relative.as_posix()}")
            if action == "absent" and not destination.is_file():
                missing.append(str(destination))
                continue
        elif not destination.is_file():
            missing.append(str(destination))
            continue
        _reject_symlink(destination)
        if destination.stat().st_size != expected_bytes or sha256_file(destination) != expected:
            raise ValueError(
                f"source does not match the registered identity and was not replaced: {destination}"
            )
        media = registered.get(row["recording_id"])
        if media is None:
            raise ValueError(f"no registered media configuration for {row['recording_id']}")
        prepared.append(apply_registered_media({
            "recording_id": row["recording_id"],
            "device_key": row["device_key"],
            "local_path": str(destination),
            "sha256": expected,
            "bytes": expected_bytes,
            "file_name": row.get("file_name", relative.name),
        }, media))
    return prepared, missing, actions
