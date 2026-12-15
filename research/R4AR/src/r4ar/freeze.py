"""Freeze the correction implementation before the registered full run."""

from __future__ import annotations

import hashlib
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from r4ar.common import CONFIGS, MANIFESTS, ROOT, STAGE, TESTS, log, sha256_file, write_json
from r4ar.protocol import ANCHORS


def freeze_paths() -> dict[str, Path]:
    return {
        "protocol": CONFIGS / "r4ar_frozen_protocol.yaml",
        "hashes": STAGE / "r4ar_precorrection_freeze_sha256.txt",
        "event": STAGE / "r4ar_freeze_event.json",
        "zip": STAGE / "r4ar_frozen_implementation.zip",
    }


def ensure_freeze() -> dict:
    paths = freeze_paths()
    if paths["event"].exists():
        return verify_freeze()
    _write_protocol(paths["protocol"])
    files = _files(paths["protocol"])
    lines = [f"{sha256_file(path)}  {path.relative_to(ROOT).as_posix()}" for path in files]
    listing = "\n".join(lines) + "\n"
    paths["hashes"].write_text(listing, encoding="utf-8")
    if paths["zip"].exists():
        paths["zip"].unlink()
    with zipfile.ZipFile(paths["zip"], "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT).as_posix())
    event = {
        "stage": "R4AR",
        "event": "correction_freeze_before_registered_run",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "historical_r4a_outcomes_already_observed": True,
        "r4ar_registered_correction_outcomes_observed_at_freeze": False,
        "pi_authorized_correction": True,
        "not_independent_confirmation": True,
        "not_the_original_prospective_r4a_protocol": True,
        "original_scientific_output_overwritten": False,
        "original_r4a_zip_sha256": ANCHORS["R4A_handoff"]["sha256"],
        "original_r4a_freeze_sha256": ANCHORS["R4A_original_freeze"]["sha256"],
        "original_r4a_c1_freeze_sha256": ANCHORS["R4A_c1_freeze"]["sha256"],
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
    event = __import__("json").loads(paths["event"].read_text(encoding="utf-8"))
    listing = paths["hashes"].read_text(encoding="utf-8")
    if hashlib.sha256(listing.encode("utf-8")).hexdigest() != event["list_sha256"]:
        raise RuntimeError("correction freeze hash list changed")
    for line in listing.splitlines():
        digest, relative = line.split("  ", 1)
        if sha256_file(ROOT / relative) != digest:
            raise RuntimeError(f"frozen correction file changed: {relative}")
    if sha256_file(paths["zip"]) != event["implementation_zip_sha256"]:
        raise RuntimeError("correction freeze zip changed")
    if event["r4ar_registered_correction_outcomes_observed_at_freeze"] is not False:
        raise RuntimeError("freeze records the registered correction as already observed")
    if event["original_scientific_output_overwritten"] is not False:
        raise RuntimeError("freeze records overwritten scientific output")
    return event


def _files(protocol: Path) -> list[Path]:
    files = [protocol, MANIFESTS / "registered_comparison_identities.csv", MANIFESTS / "r4a_output_hashes.txt"]
    environment = STAGE / "reports" / "REPLAY_ENVIRONMENT.md"
    if environment.exists():
        files.append(environment)
    for folder in (STAGE / "src", TESTS):
        for path in folder.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts and not path.name.endswith(".pyc"):
                files.append(path)
    return sorted(set(files))


def _write_protocol(path: Path) -> None:
    from r4ar import protocol as constants

    lines = [
        "stage: R4AR",
        "description: PI-authorized correction after R4A outcomes were observed.",
        "not_the_original_prospective_r4a_protocol: true",
        "historical_r4a_outcomes_already_observed: true",
        "not_independent_confirmation: true",
        f"atol: {constants.ATOL}",
        f"rtol: {constants.RTOL}",
        "thresholds: [30, 60, 100]",
        "observed_representations: [K_rG, K_pG]",
        "missing_counterfactual: grain-disabled base fingerprint K_B",
        "modes:",
        "  A: both base counterfactuals, full CFEA",
        "  B: reference base only, GG minus BG, no split into DB and DD",
        "  C: probe base only, GG minus GB, no split into BD and DD",
        "  D: observed GG only, insufficient counterfactual evidence",
        "partial_term: PARTIAL_DECODER_INTERVENTION",
        "input_level_masking: true",
        "original_r4a_outputs_are_not_rewritten: true",
        f"expected_comparisons: {constants.EXPECTED_TOTAL}",
        f"anchor_comparison: {constants.ANCHOR_COMPARISON}",
        "replay_recordings: [M02_A_R1, M02_A_R2, M02_B_P1, M03_A_R1, M03_A_R2, M03_B_P1, M07_A_P2]",
        f"prnu_commit: {constants.PRNU_COMMIT}",
        "wavelet: db4",
        "levels: 4",
        "sigma: 5",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
