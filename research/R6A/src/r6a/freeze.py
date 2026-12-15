"""Prospective implementation freeze. The archive is sealed before target scores exist."""

from __future__ import annotations

import zipfile
from datetime import datetime, timezone
from pathlib import Path

from .common import (
    BUILD,
    CONFIGS,
    FIXTURES,
    LIBRARY,
    MANIFESTS,
    R6A,
    SRC,
    TESTS,
    sha256_file,
    write_json,
)
from .protocol import LIMITATIONS


def _yaml_scalar(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, (int, float)):
        return repr(value)
    text = str(value)
    if text == "" or any(character in text for character in ":#{}[]&*!|>'\"%@`"):
        return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return text


def _yaml_lines(value, indent: int = 0) -> list[str]:
    prefix = " " * indent
    if isinstance(value, dict):
        lines = []
        for key in value:
            child = value[key]
            if isinstance(child, (dict, list)):
                lines.append(f"{prefix}{key}:")
                lines.extend(_yaml_lines(child, indent + 2))
            else:
                lines.append(f"{prefix}{key}: {_yaml_scalar(child)}")
        return lines
    if isinstance(value, (list, tuple)):
        lines = []
        for item in value:
            if isinstance(item, (dict, list, tuple)):
                lines.append(f"{prefix}-")
                lines.extend(_yaml_lines(item, indent + 2))
            else:
                lines.append(f"{prefix}- {_yaml_scalar(item)}")
        return lines
    return [f"{prefix}{_yaml_scalar(value)}"]


def write_protocol_yaml(payload: dict) -> Path:
    path = CONFIGS / "r6a_frozen_protocol.yaml"
    path.write_text("\n".join(_yaml_lines(payload)) + "\n", encoding="utf-8")
    return path


def implementation_members() -> list[Path]:
    members = []
    for root in (SRC, TESTS, FIXTURES):
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            if "__pycache__" in path.parts or path.suffix == ".pyc":
                continue
            members.append(path)
    members.append(CONFIGS / "r6a_frozen_protocol.yaml")
    members.append(LIBRARY)
    return sorted(set(members))


def seal_implementation(extra_hashes: dict) -> dict:
    destination = R6A / "r6a_frozen_implementation.zip"
    if destination.exists():
        destination.unlink()
    members = implementation_members()
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_STORED) as archive:
        for path in members:
            archive.write(path, path.relative_to(R6A.parent.parent).as_posix())
    digest = sha256_file(destination)
    created = datetime.now(timezone.utc).isoformat()
    event = {
        "created_utc": created,
        "evaluation_outcomes_observed_at_freeze": False,
        "target_template_scores_computed_at_freeze": False,
        "implementation_zip": destination.name,
        "implementation_zip_sha256": digest,
        "implementation_zip_bytes": destination.stat().st_size,
        "member_count": len(members),
        "member_sha256": {path.relative_to(R6A.parent.parent).as_posix(): sha256_file(path) for path in members},
        "bound_preoutcome_artifacts": extra_hashes,
        "scientific_limitations": list(LIMITATIONS),
        "independent_confirmation": False,
    }
    write_json(MANIFESTS / "r6a_freeze_event.json", event)
    (MANIFESTS / "r6a_preoutcome_freeze_sha256.txt").write_text(
        f"{digest}  {destination.name}\n",
        encoding="utf-8",
    )
    return event
