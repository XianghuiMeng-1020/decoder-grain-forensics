"""Prospective freeze before evaluation-device outcomes."""

from __future__ import annotations

import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from r4b.common import CONFIGS, MANIFESTS, RESULTS, ROOT, STAGE, TESTS, WITNESSES, log, sha256_file, write_json
from r4b.protocol import ATOL, RTOL, SVT_EXPECTED, THRESHOLDS


def freeze_paths() -> dict[str, Path]:
    return {
        "protocol": CONFIGS / "r4b_frozen_protocol.yaml",
        "hashes": STAGE / "r4b_preoutcome_freeze_sha256.txt",
        "event": STAGE / "r4b_freeze_event.json",
        "zip": STAGE / "r4b_frozen_implementation.zip",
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
        "stage": "R4B",
        "event": "prospective_freeze_before_evaluation_outcomes",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_outcomes_observed_at_freeze": False,
        "development_smoke_used_for_settings": False,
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
        raise RuntimeError("R4B freeze hash list changed")
    for line in listing.splitlines():
        digest, relative = line.split("  ", 1)
        if sha256_file(ROOT / relative) != digest:
            raise RuntimeError(f"frozen R4B file changed: {relative}")
    if sha256_file(paths["zip"]) != event["implementation_zip_sha256"]:
        raise RuntimeError("R4B freeze zip changed")
    if event["evaluation_outcomes_observed_at_freeze"] is not False:
        raise RuntimeError("freeze records evaluation outcomes as already observed")
    return event


def _files(protocol: Path) -> list[Path]:
    files = [
        protocol,
        MANIFESTS / "registered_source_manifest.csv",
        RESULTS / "registered_source_manifest.csv",
        RESULTS / "full_resolution_geometry_manifest.csv",
        RESULTS / "canonical_frame_manifest.csv",
        RESULTS / "historical_crop_equivalence.csv",
        RESULTS / "historical_integrity_report.json",
        RESULTS / "administrative_reconciliation.json",
        RESULTS / "color_range_check.json",
        WITNESSES / "development_smoke.json",
        WITNESSES / "r4a_summary_from_sealed_handoff.json",
    ]
    for folder in (STAGE / "src", TESTS):
        for path in folder.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts and not path.name.endswith(".pyc"):
                files.append(path)
    return sorted(set(files))


def _write_protocol(path: Path) -> None:
    lines = [
        "stage: R4B",
        "description: Full-resolution AV1, registered spatial supports, and downstream H.264 delivery.",
        "evaluation_outcomes_observed_at_freeze: false",
        "cfea_definitions_changed: false",
        f"atol: {ATOL}",
        f"rtol: {RTOL}",
        "thresholds: [30, 60, 100]",
        "profiles: [E0-Q18, E1-Q18-D0]",
        "svt_preset: 6",
        "svt_crf: 18",
        "film_grain: [0, 8]",
        "film_grain_denoise: 0",
        "h264: libx264 preset fast crf 23 threads 1",
        "crop_center: historical R3A even center",
        "crop_common_origin: [128, 128]",
        "half_support: 2x2 area mean, numpy rint half-to-even",
        "conditions: [PRECROP_CENTER, FULL_CENTER, FULL_COMMON_ORIGIN, FULL_CENTER_HALF, DELIVERY_CENTER]",
        "delivery_label: UPSTREAM_DECODER_ASSOCIATED_DELIVERY_CHANGE",
        "delivery_persistence: attenuated when the absolute fixed-H0 GG-BB delta is smaller and the sign is unchanged; zero at atol; sign change recorded separately",
        "simulated_masking_is_not_prevalence: true",
        "s1_versus_s2_is_not_a_pure_coordinate_contrast: true",
        f"svt_expected: {SVT_EXPECTED}",
        "recordings: R1 and P1 only",
        "reference_bank: one 96-frame enrollment recording",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
