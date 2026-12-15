"""Prospective freeze before FloreView scientific outcomes."""

from __future__ import annotations

import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from r5.common import CONFIGS, MANIFESTS, RESULTS, ROOT, STAGE, TESTS, log, sha256_file, write_json
from r5.protocol import ATOL, RTOL, SVT_EXPECTED, THRESHOLDS


def freeze_paths() -> dict[str, Path]:
    return {
        "protocol": CONFIGS / "r5_frozen_protocol.yaml",
        "hashes": STAGE / "r5_preoutcome_freeze_sha256.txt",
        "event": STAGE / "r5_freeze_event.json",
        "zip": STAGE / "r5_frozen_implementation.zip",
    }


def ensure_freeze() -> dict:
    paths = freeze_paths()
    if paths["event"].exists():
        return verify_freeze()
    _write_protocol(paths["protocol"])
    files = _files(paths["protocol"])
    listing = "".join(f"{sha256_file(path)}  {path.relative_to(ROOT).as_posix()}\n" for path in files)
    paths["hashes"].write_text(listing, encoding="utf-8")
    if paths["zip"].exists():
        paths["zip"].unlink()
    with zipfile.ZipFile(paths["zip"], "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT).as_posix())
        archive.write(paths["hashes"], paths["hashes"].relative_to(ROOT).as_posix())
    event = {
        "stage": "R5",
        "event": "prospective_freeze_before_floreview_outcomes",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_outcomes_observed_at_freeze": False,
        "cfea_definitions_changed": False,
        "historical_scientific_output_overwritten": False,
        "svt_expected": SVT_EXPECTED,
        "file_count": len(files),
        "list_sha256": hashlib.sha256(listing.encode("utf-8")).hexdigest(),
        "implementation_zip_sha256": sha256_file(paths["zip"]),
        "implementation_zip_bytes": paths["zip"].stat().st_size,
    }
    write_json(paths["event"], event)
    log(f"freeze {event['implementation_zip_sha256']}")
    return verify_freeze()


def verify_freeze() -> dict:
    paths = freeze_paths()
    event = json.loads(paths["event"].read_text(encoding="utf-8"))
    listing = paths["hashes"].read_text(encoding="utf-8")
    if hashlib.sha256(listing.encode("utf-8")).hexdigest() != event["list_sha256"]:
        raise RuntimeError("R5 freeze hash list changed")
    for line in listing.splitlines():
        digest, relative = line.split("  ", 1)
        if sha256_file(ROOT / relative) != digest:
            raise RuntimeError(f"frozen R5 file changed: {relative}")
    if sha256_file(paths["zip"]) != event["implementation_zip_sha256"]:
        raise RuntimeError("R5 freeze zip changed")
    if event["evaluation_outcomes_observed_at_freeze"] is not False:
        raise RuntimeError("freeze records outcomes as already observed")
    return event


def _files(protocol: Path) -> list[Path]:
    files = [
        protocol,
        RESULTS / "historical_integrity_report.json",
        RESULTS / "dataset_access_report.json",
        RESULTS / "native_recording_inventory.csv",
        RESULTS / "registered_source_selection.csv",
        RESULTS / "source_independence_results.csv",
        RESULTS / "canonical_frame_manifest.csv",
        RESULTS / "full_resolution_geometry_manifest.csv",
        RESULTS / "color_range_check.json",
        MANIFESTS / "registered_source_selection.csv",
        MANIFESTS / "native_recording_inventory.csv",
        MANIFESTS / "full_resolution_geometry_manifest.csv",
    ]
    for folder in (STAGE / "src", TESTS):
        for path in folder.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts and not path.name.endswith(".pyc"):
                files.append(path)
    return sorted(set(files))


def _write_protocol(path: Path) -> None:
    lines = [
        "stage: R5",
        "dataset: FloreView",
        "doi: 10.1109/ACCESS.2023.3321991",
        "license: CC BY-SA 4.0",
        "same_research_group_as_VISION: true",
        "evaluation_outcomes_observed_at_freeze: false",
        "cfea_definitions_changed: false",
        "devices: FV_D04 FV_D10 FV_D19 FV_D23 FV_D15 FV_D39",
        "roles: R1 from L1, P1 from L2",
        "selection_salt: PRIV12-R5-FLOREVIEW-271207",
        "device_id_in_selection_hash: official directory name",
        "frames: 16 through 111 inclusive",
        "profiles: E0-Q18 and E1-Q18-D0",
        "preset: 6",
        "crf: 18",
        "film_grain: 0 and 8",
        "denoise: 0 when grain is enabled",
        "h264: libx264 preset fast crf 23 threads 1",
        "center_crop: even historical center 640x384",
        "common_origin: 128,128",
        "half_support: 320x192 rint half-to-even",
        "conditions: FULL_CENTER FULL_COMMON_ORIGIN FULL_CENTER_HALF DELIVERY_CENTER",
        "thresholds: 30 60 100",
        "atol: " + str(ATOL),
        "rtol: " + str(RTOL),
        "svt_expected: " + SVT_EXPECTED,
        "prnu_commit: 91e1585a39287e26f9e770b71cf9124c35d9248d",
        "geometry_label_basis: displayed orientation joined with recording id and condition",
        "container_yuvj_tv_conflict: R3A resolver uses decoded-frame color metadata",
        "source_codec: h264/avc1 or hevc/hvc1 when that is the official file in Nat/jpeg-h264",
        "d23_official_compressor: hvc1 in the registered jpeg-h264 directory",
        "delivery_file_only: INSUFFICIENT_COUNTERFACTUAL_EVIDENCE",
        "simulated_masking_is_not_prevalence: true",
        "no_development_cohort: true",
        "thresholds_not_fit_on_confirmation: true",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
