"""Prospective freeze. Mutable logs and future outputs are excluded."""

from __future__ import annotations

import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from .common import CONFIGS, MANIFESTS, RESULTS, ROOT, STAGE, log, sha256_file, write_json

FREEZE_NAMES = (
    "r3a_frozen_protocol.yaml",
    "r3a_preoutcome_freeze_sha256.txt",
    "r3a_freeze_event.json",
    "r3a_frozen_implementation.zip",
)


def freeze_paths() -> dict[str, Path]:
    return {
        "protocol": CONFIGS / "r3a_frozen_protocol.yaml",
        "hashes": STAGE / "r3a_preoutcome_freeze_sha256.txt",
        "event": STAGE / "r3a_freeze_event.json",
        "zip": STAGE / "r3a_frozen_implementation.zip",
    }


def correction_paths() -> dict[str, Path]:
    return {
        "hashes": STAGE / "r3a_c1_preoutcome_freeze_sha256.txt",
        "event": STAGE / "r3a_c1_freeze_event.json",
        "zip": STAGE / "r3a_c1_frozen_implementation.zip",
        "defect": STAGE / "r3a_c1_defect.json",
    }


def ensure_freeze() -> dict:
    paths = freeze_paths()
    corrected = correction_paths()
    if corrected["event"].exists():
        _require_original_intact(paths)
        if not _hashes_match(corrected["hashes"]):
            raise RuntimeError("C1 correction freeze files changed")
        log("correction freeze C1 verified; original pre-outcome snapshot unchanged")
        return json.loads(corrected["event"].read_text(encoding="utf-8"))
    if paths["event"].exists():
        event = json.loads(paths["event"].read_text(encoding="utf-8"))
        if not _hashes_match(paths["hashes"]):
            raise RuntimeError("frozen files changed after the pre-outcome freeze")
        log("freeze verified")
        return event
    protocol = _protocol_text()
    paths["protocol"].write_text(protocol, encoding="utf-8")
    files = _freeze_files(paths["protocol"])
    lines = []
    for path in files:
        lines.append(f"{sha256_file(path)}  {path.relative_to(ROOT).as_posix()}")
    listing = "\n".join(lines) + "\n"
    paths["hashes"].write_text(listing, encoding="utf-8")
    list_sha = hashlib.sha256(listing.encode("utf-8")).hexdigest()
    _write_zip(paths["zip"], files)
    zip_sha = sha256_file(paths["zip"])
    event = {
        "stage": "R3A",
        "event": "preoutcome_freeze",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_outcomes_observed": False,
        "development_scientific_scores_observed": False,
        "file_count": len(files),
        "list_sha256": list_sha,
        "implementation_zip_sha256": zip_sha,
        "implementation_zip_bytes": paths["zip"].stat().st_size,
        "protocol_sha256": sha256_file(paths["protocol"]),
        "excluded": [
            "logs",
            "packaging metadata",
            "future output manifests",
            "archive cross-reference files",
            "this event file",
            "the hash list itself",
        ],
    }
    write_json(paths["event"], event)
    log(f"freeze written {zip_sha}")
    return event


def write_correction_freeze(defect: dict) -> dict:
    """Seal a separately identified correction. The original pre-outcome snapshot stays byte-for-byte."""
    paths = freeze_paths()
    if not paths["event"].exists():
        raise RuntimeError("original pre-outcome freeze is missing")
    original = json.loads(paths["event"].read_text(encoding="utf-8"))
    _require_original_intact(paths)
    if original.get("evaluation_outcomes_observed") is not False or original.get("development_scientific_scores_observed") is not False:
        raise RuntimeError("refusing a correction freeze after scientific scores were observed")
    corrected = correction_paths()
    if corrected["event"].exists():
        raise RuntimeError("C1 correction freeze already exists")
    files = _freeze_files(paths["protocol"])
    corrected["defect"].write_text(json.dumps(defect, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    files.append(corrected["defect"])
    lines = [f"{sha256_file(path)}  {path.relative_to(ROOT).as_posix()}" for path in files]
    listing = "\n".join(lines) + "\n"
    corrected["hashes"].write_text(listing, encoding="utf-8")
    list_sha = hashlib.sha256(listing.encode("utf-8")).hexdigest()
    _write_zip(corrected["zip"], files)
    zip_sha = sha256_file(corrected["zip"])
    event = {
        "stage": "R3A",
        "event": "correction_freeze_C1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "original_event": "preoutcome_freeze",
        "original_implementation_zip_sha256": original["implementation_zip_sha256"],
        "original_list_sha256": original["list_sha256"],
        "evaluation_outcomes_observed": False,
        "development_scientific_scores_observed": False,
        "scientific_outcomes_observed_before_correction": False,
        "observed_before_correction": defect.get("observed_before_correction"),
        "defect": defect.get("defect"),
        "file_count": len(files),
        "list_sha256": list_sha,
        "implementation_zip_sha256": zip_sha,
        "implementation_zip_bytes": corrected["zip"].stat().st_size,
        "not_the_original_preoutcome_implementation": True,
    }
    write_json(corrected["event"], event)
    log(f"correction freeze C1 written {zip_sha}")
    return event


def _require_original_intact(paths: dict[str, Path]) -> None:
    original = json.loads(paths["event"].read_text(encoding="utf-8"))
    if sha256_file(paths["zip"]) != original["implementation_zip_sha256"]:
        raise RuntimeError("original pre-outcome implementation zip changed")
    listing = paths["hashes"].read_text(encoding="utf-8")
    if hashlib.sha256(listing.encode("utf-8")).hexdigest() != original["list_sha256"]:
        raise RuntimeError("original pre-outcome hash list changed")


def _hashes_match(path: Path) -> bool:
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, relative = line.split("  ", 1)
        file_path = ROOT / relative
        if not file_path.exists() or sha256_file(file_path) != digest:
            return False
    return True


def _freeze_files(protocol: Path) -> list[Path]:
    files = []
    for folder in (STAGE / "src", STAGE / "tests"):
        for path in sorted(folder.rglob("*")):
            if path.is_file() and path.suffix in {".py", ".md", ".txt"} and "__pycache__" not in path.parts:
                files.append(path)
    files.append(protocol)
    for name in (
        "dataset_archive_manifest.csv",
        "native_recording_inventory.csv",
        "native_recording_eligibility.csv",
        "registered_source_selection.csv",
        "reference_probe_assignment.csv",
        "selection_summary.json",
    ):
        files.append(MANIFESTS / name)
    files.append(RESULTS / "historical_integrity_report.json")
    for relative in (
        "research/R2B/src/r2b/prnu_local.py",
        "research/R2B/src/r2b/color.py",
        "research/R2B/src/r2b/codec.py",
        "research/R2B/src/r2b/geometry.py",
        "research/R2B/src/r2b/analysis.py",
        "research/R2B/src/r2b/rules.py",
        "research/R2BR/src/r2br/controls.py",
        "research/R2A/src/pce_scores.py",
        "research/R2A/src/prnu_adapter.py",
        "research/R2B/build/libpriv12grain_r2b.dylib",
        "datasets/VideoACID/licenses/LICENSE_RECORD.txt",
    ):
        files.append(ROOT / relative)
    missing = [path for path in files if not path.exists()]
    if missing:
        raise RuntimeError(f"freeze inputs missing: {missing}")
    return files


def _write_zip(destination: Path, files: list[Path]) -> None:
    if destination.exists():
        destination.unlink()
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT).as_posix())


def _protocol_text() -> str:
    return """stage: R3A
title: Independent Video-ACID validation
dataset: Video-ACID DuplicateDevices eval-A and eval-B
models:
  development: [M02]
  evaluation: [M03, M05, M07]
devices_per_model: [A, B]
device_convention: DuplicateDevices/eval-A is physical device A; eval-B is physical device B
selection_salt: PRIV12-R3A-271203
selection_order: SHA256 of salt:model_id:device_id:member_path, first four eligible recordings
roles: [R1, R2, P1, P2]
enrollment: [R1, R2]
probes: [P1, P2]
minimum_frames: 112
skip_frames: 16
keep_frames: 96
secondary_frames_per_recording: 48
spatial_support: 640x384
crop: even center crop, no resize
playback_fps: 15
playback_rate_meaning: experimental convention, not the capture rate
color: audited R2B BT.601 convention
full_range: no 16/235 scale, chroma neutral 128
limited_range: scales 255/219 and 255/224
absent_metadata: documented limited-range fallback
container_range_conflict: yuvj plus a limited container tag is not scaled as limited; the decoded picture color range is used. Decoder pc selects explicit full-range BT.601. Source matrix tags are recorded and do not change the registered coefficients.
prnu_commit: 91e1585a39287e26f9e770b71cf9124c35d9248d
wavelet: db4
levels: 4
sigma: 5
fingerprint: running sum RPsum/(NN+1), not an average of normalized fingerprints
secondary_reference: R1 first 48 plus R2 first 48, not a prefix of the 192-frame bank
pce: signed circular, exclusion radius 5, cardinality 121
upstream_pce: separate diagnostic, radius 2
encoder: SVT-AV1 preset 6, CRF 18, 640x384, yuv420p, 15 fps, threads 1
profiles: [E0-Q18, E1-Q18-D0]
e1_grain: strength 8, denoise 0, no manual seed
e0_control: same-bitstream grain on/off byte identity; reconstruction error is not the pass rule
qualification_pce: 100
qualification_ratio: 2
thresholds_diagnostic_only: [30, 60, 100]
frame_positions: [0, 31, 63, 95]
replay_cases:
  - M02 A R1
  - M02 B P1
  - M03 A R1
  - M03 B P1
  - M07 A P2
budget_seconds: 14400
no_parameter_tuning: true
evaluation_outcomes_not_yet_observed: true
"""
