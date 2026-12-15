"""Prospective freeze. Logs and CFEA outcome tables are excluded."""

from __future__ import annotations

import hashlib
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from r4a.common import CONFIGS, MANIFESTS, RESULTS, ROOT, STAGE, log, sha256_file, write_json
from r4a.protocol import ATOL, RTOL, REPLAY_RECORDINGS, THRESHOLDS, WITNESS_SPECS

PREOUTCOME_RESULTS = (
    "historical_integrity_report.json",
    "r3a_replay_resource_manifest.csv",
    "r3a_temporal_energy_clarification.csv",
    "input_fingerprint_manifest.csv",
    "registered_comparison_manifest.csv",
)


def freeze_paths() -> dict[str, Path]:
    return {
        "protocol": CONFIGS / "r4a_frozen_protocol.yaml",
        "hashes": STAGE / "r4a_preoutcome_freeze_sha256.txt",
        "event": STAGE / "r4a_freeze_event.json",
        "zip": STAGE / "r4a_frozen_implementation.zip",
    }


def ensure_freeze() -> dict:
    paths = freeze_paths()
    if paths["event"].exists():
        return verify_freeze()
    paths["protocol"].write_text(_protocol_text(), encoding="utf-8")
    files = _freeze_files(paths["protocol"])
    lines = [f"{sha256_file(path)}  {path.relative_to(ROOT).as_posix()}" for path in files]
    listing = "\n".join(lines) + "\n"
    paths["hashes"].write_text(listing, encoding="utf-8")
    list_sha = hashlib.sha256(listing.encode("utf-8")).hexdigest()
    _write_zip(paths["zip"], files)
    event = {
        "stage": "R4A",
        "event": "preoutcome_freeze",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "cfea_framework_outcomes_observed": False,
        "historical_r3a_scores_previously_observed": True,
        "not_an_untouched_held_out_confirmation": True,
        "file_count": len(files),
        "list_sha256": list_sha,
        "implementation_zip_sha256": sha256_file(paths["zip"]),
        "implementation_zip_bytes": paths["zip"].stat().st_size,
        "protocol_sha256": sha256_file(paths["protocol"]),
        "atol": ATOL,
        "rtol": RTOL,
        "excluded": [
            "logs",
            "CFEA score tables",
            "figures",
            "witness surfaces",
            "packaging metadata",
            "this event file",
            "the hash list itself",
        ],
    }
    write_json(paths["event"], event)
    log(f"freeze {event['implementation_zip_sha256']}")
    return event


def verify_freeze() -> dict:
    """Verify the original pre-outcome zip. A later correction has its own snapshot."""
    paths = freeze_paths()
    event = __import__("json").loads(paths["event"].read_text(encoding="utf-8"))
    if sha256_file(paths["zip"]) != event["implementation_zip_sha256"]:
        raise RuntimeError("original frozen implementation zip changed")
    if event["cfea_framework_outcomes_observed"] is not False:
        raise RuntimeError("the original freeze records CFEA outcomes as already observed")
    corrected = correction_paths()
    if corrected["event"].exists():
        correction = __import__("json").loads(corrected["event"].read_text(encoding="utf-8"))
        if correction.get("not_the_original_preoutcome_implementation") is not True:
            raise RuntimeError("correction freeze is not identified as a correction")
        if sha256_file(corrected["zip"]) != correction["implementation_zip_sha256"]:
            raise RuntimeError("correction freeze zip changed")
        listing = corrected["hashes"].read_text(encoding="utf-8")
        if hashlib.sha256(listing.encode("utf-8")).hexdigest() != correction["list_sha256"]:
            raise RuntimeError("correction hash list changed")
        for line in listing.splitlines():
            digest, relative = line.split("  ", 1)
            if sha256_file(ROOT / relative) != digest:
                raise RuntimeError(f"corrected file changed after the correction freeze: {relative}")
        event = dict(event)
        event["correction"] = correction
        return event
    listing = paths["hashes"].read_text(encoding="utf-8")
    if hashlib.sha256(listing.encode("utf-8")).hexdigest() != event["list_sha256"]:
        raise RuntimeError("freeze hash list changed")
    for line in listing.splitlines():
        digest, relative = line.split("  ", 1)
        if sha256_file(ROOT / relative) != digest:
            raise RuntimeError(f"frozen file changed: {relative}")
    return event


def correction_paths() -> dict[str, Path]:
    return {
        "hashes": STAGE / "r4a_c1_correction_sha256.txt",
        "event": STAGE / "r4a_c1_freeze_event.json",
        "zip": STAGE / "r4a_c1_frozen_implementation.zip",
        "defect": STAGE / "r4a_c1_defect.json",
    }


def write_correction_freeze(defect: dict) -> dict:
    """Seal the corrected implementation. The original pre-outcome zip stays byte-for-byte."""
    original = verify_original_zip_only()
    corrected = correction_paths()
    write_json(corrected["defect"], defect)
    files = _freeze_files(freeze_paths()["protocol"])
    files.append(corrected["defect"])
    files = sorted(set(files))
    lines = [f"{sha256_file(path)}  {path.relative_to(ROOT).as_posix()}" for path in files]
    listing = "\n".join(lines) + "\n"
    corrected["hashes"].write_text(listing, encoding="utf-8")
    _write_zip(corrected["zip"], files)
    event = {
        "stage": "R4A",
        "event": "c1_correction_freeze",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "not_the_original_preoutcome_implementation": True,
        "cfea_framework_outcomes_observed_before_this_correction": True,
        "original_freeze_sha256": original["implementation_zip_sha256"],
        "original_freeze_unchanged": True,
        "scientific_score_formulas_changed": False,
        "file_count": len(files),
        "list_sha256": hashlib.sha256(listing.encode("utf-8")).hexdigest(),
        "implementation_zip_sha256": sha256_file(corrected["zip"]),
        "implementation_zip_bytes": corrected["zip"].stat().st_size,
        "defect": defect["summary"],
    }
    write_json(corrected["event"], event)
    log(f"correction freeze {event['implementation_zip_sha256']}")
    return event


def verify_original_zip_only() -> dict:
    paths = freeze_paths()
    event = __import__("json").loads(paths["event"].read_text(encoding="utf-8"))
    if sha256_file(paths["zip"]) != event["implementation_zip_sha256"]:
        raise RuntimeError("original frozen implementation zip changed")
    if event["cfea_framework_outcomes_observed"] is not False:
        raise RuntimeError("original freeze flag changed")
    return event


def _freeze_files(protocol: Path) -> list[Path]:
    files = [protocol]
    for folder in (STAGE / "src", STAGE / "tests"):
        files.extend(path for path in folder.rglob("*") if path.is_file() and path.suffix != ".pyc" and "__pycache__" not in path.parts)
    for name in PREOUTCOME_RESULTS:
        path = RESULTS / name
        if path.exists():
            files.append(path)
    for name in ("temporal_energy_medians.json", "catalog_notes.json"):
        path = MANIFESTS / name
        if path.exists():
            files.append(path)
    return sorted(set(files))


def _write_zip(destination: Path, files: list[Path]) -> None:
    if destination.exists():
        destination.unlink()
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT).as_posix())


def _protocol_text() -> str:
    witnesses = "\n".join(
        f"  - {item['witness_id']}: {item['study']} {item['aggregation']} {item['reference_id']} vs {item['probe_id']} {item['family']}"
        + (f" mask {item['availability_code']}" if item.get("availability_code") else "")
        for item in WITNESS_SPECS
    )
    recordings = ", ".join(REPLAY_RECORDINGS)
    return f"""stage: R4A
method: Counterfactual Forensic Evidence Attribution
atol: {ATOL}
rtol: {RTOL}
thresholds: [{", ".join(str(item) for item in THRESHOLDS)}]
exclusion: wrapped square radius 5, cardinality 121 on the registered 384x640 and 240x320 fingerprints
displacement: FFT lag index; reported shift is the negative of the historical signed_shift
pce: sign(C) * C^2 / mean(background^2); zero background energy is UNDEFINED
difference: float64(K_G) - float64(K_B) on stored fingerprints
not_assumed: D = F(Y - B)
surfaces:
  C_BB: C(K_rB, K_pB)
  C_DB: C(D_r, K_pB)
  C_BD: C(K_rB, D_p)
  C_DD: C(D_r, D_p)
  C_GG: C(K_rG, K_pG)
common_displacements: [H0=(0,0), HGG=argmax signed C_GG, HBB=argmax signed C_BB]
peak_reselection: S(C_GG,hGG) - S(C_BB,hBB) = [S(C_GG,hGG) - S(C_BB,hGG)] + [S(C_BB,hGG) - S(C_BB,hBB)]
availability:
  A: both counterparts
  B: probe grain masked; report GB minus BB only
  C: reference grain masked; report BG minus BB only
  D: both masked; decoder contribution is not identified
labels:
  DECODER_DEPENDENT_CROSSING: GG reaches T and BB does not
  JOINT_DECODER_DEPENDENT_CROSSING: GG reaches T and BB, GB, BG do not; subclass of the previous label
  BASE_PERSISTENT_CROSSING: GG and BB both reach T; not evidence of device identity
  DECODER_ASSOCIATED_SUPPRESSION: BB reaches T and GG does not
  NO_REGISTERED_CROSSING: neither reaches T
  PARTIAL_COUNTERFACTUAL_EVIDENCE: one side masked
  INSUFFICIENT_COUNTERFACTUAL_EVIDENCE: both sides masked
witnesses_selected_before_cfea_scores:
{witnesses}
additional_surfaces: every R3A primary evaluation different-device comparison with fixed GG PCE >= 100
replay_recordings: [{recordings}]
boundaries:
  - High PCE is not itself proof of decoder contamination.
  - Grain-off evidence is not proof of common acquisition origin.
  - The method does not recover sensor detail removed by compression.
  - Diagnostic thresholds are not calibrated operating points.
  - The inspected R3A cohort is not untouched confirmation.
  - Bilinearity of correlation is not the contribution.
  - Turning grain synthesis off is the intervention, not the attribution method.
"""
