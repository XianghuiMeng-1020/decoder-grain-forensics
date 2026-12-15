"""R5 confirmation pipeline. Stops after the evidence package."""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

from r5.common import (
    RESULTS, ROOT, STAGE, ensure_dirs, log, read_csv, relative_to_root, sha256_file, write_json,
)
from r5.protocol import HARD_ZIP_LIMIT, REPLAY_RECORDINGS, SEND_LIMIT


HANDOFF = ROOT / "PRIV12_R5_PI_HANDOFF.zip"
DESKTOP = Path("outputs/export")


def main() -> None:
    from r5.common import bootstrap
    bootstrap()
    ensure_dirs()
    summary_path = RESULTS / "r5_summary.json"
    event = STAGE / "r5_freeze_event.json"
    if HANDOFF.exists() and summary_path.exists() and event.exists():
        status = json.loads(summary_path.read_text(encoding="utf-8")).get("status")
        if status == "R5_COMPLETE_PENDING_PI_AUDIT":
            log(f"status {status}")
            return
    from r5.acquire import select_sources, verify_historical
    from r5.checks import synthetic_tests
    from r5.freeze import ensure_freeze

    historical = verify_historical()
    if not historical["all_match"] or not historical["local_supplements_match"]:
        _finish("R5_IMPLEMENTATION_BLOCKED", "historical archive mismatch", historical)
        return
    if historical["disk_free_bytes"] < 12 * 1024 * 1024 * 1024:
        _finish("R5_RESOURCE_BLOCKED", "less than 12 GiB free before execution", historical)
        return
    synthetic = synthetic_tests()
    if any(not row["passed"] for row in synthetic):
        _finish("R5_IMPLEMENTATION_BLOCKED", "synthetic test failed", {"tests": synthetic})
        return
    sources = _sources()
    if len(sources) != 12 or len({row["device_key"] for row in sources}) != 6:
        if not sources:
            sources = select_sources()
        if len(sources) != 12:
            _finish("R5_RESOURCE_BLOCKED", "complete six-device cohort was not established", {"selected": len(sources)})
            return
    from r5.media import prepare_canonical
    if not (RESULTS / "canonical_frame_manifest.csv").exists():
        prepare_canonical(sources)
    freeze = ensure_freeze()
    from r5.common import budget_start
    budget_start()
    from r5.media import process_media
    from r5.extract import extract_all
    from r5.score import score_all
    from r5.figures import make_figures
    from r5.checks import integration_tests
    process_media(sources)
    extract_all(sources)
    scored = score_all(sources)
    make_figures()
    tests = synthetic_tests() + integration_tests(sources)
    failed = [row["id"] for row in tests if not row["passed"]]
    write_json(RESULTS / "correctness_test_results.json", {
        "passed_count": sum(row["passed"] for row in tests),
        "failed_count": len(failed),
        "all_passed": not failed,
        "tests": tests,
    })
    status = "R5_COMPLETE_PENDING_PI_AUDIT" if not failed else "R5_PARTIAL_PENDING_PI_DECISION"
    summary = _summary(status, freeze, historical, scored, failed)
    write_json(summary_path, summary)
    _report(summary)
    packaged = _package()
    summary["packages"] = {
        "final_hashes_recorded_outside_this_archive": True,
        "pipeline_note": "archive hashes are in the sibling .sha256 files and research/R5/manifests/packaging_manifest.json",
    }
    write_json(summary_path, summary)
    write_json(STAGE / "manifests" / "packaging_manifest.json", packaged)
    summary["packages"] = packaged
    write_json(summary_path, summary)
    log(f"status {status}")


def _sources() -> list[dict]:
    path = RESULTS / "registered_source_selection.csv"
    if not path.exists():
        return []
    return read_csv(path)


def _summary(status: str, freeze: dict, historical: dict, scored: dict, failed: list[str]) -> dict:
    import sys
    import numpy
    import scipy
    import pywt
    return {
        "stage": "R5",
        "status": status,
        "publication_readiness_awarded": False,
        "cfea_definitions_changed": False,
        "historical_outputs_overwritten": False,
        "historical_archives_match": historical["all_match"],
        "disk_free_bytes_at_start": historical["disk_free_bytes"],
        "freeze": {
            "sha256": freeze.get("implementation_zip_sha256"),
            "bytes": freeze.get("implementation_zip_bytes"),
            "evaluation_outcomes_observed_at_freeze": freeze.get("evaluation_outcomes_observed_at_freeze"),
        },
        "surface_identity_failures": len(scored.get("identity_failures") or []),
        "correctness_failed": failed,
        "environment": {
            "python": sys.version.split()[0],
            "numpy": numpy.__version__,
            "scipy": scipy.__version__,
            "pywavelets": pywt.__version__,
            "independent_pi_execution": False,
        },
        "cross_platform_extraction_is_not_hash_equality": True,
        "simulated_masking_is_not_prevalence": True,
        "vision_and_floreview_share_a_research_group": True,
        "limitations": [
            "Diagnostic thresholds are not calibrated forensic operating points.",
            "Thirty different-device cells are nested in six devices.",
            "S1 and S2 change both codec coordinates and pictured content.",
            "Absolute PCE values from 640x384 and 320x192 supports are not interchangeable.",
            "The H.264 branches are two delivery histories.",
            "A delivered file without the upstream bitstream and processing history has insufficient counterfactual evidence.",
            "CFEA is not established here as a better source classifier.",
            "FloreView and VISION come from the same research group.",
            "This confirmation cohort was not used to tune the method.",
        ],
    }


def _report(summary: dict) -> None:
    from r5.common import REPORTS
    lines = [
        "# R5 execution report",
        "",
        f"Status: {summary['status']}",
        "",
        "This stage applies the frozen CFEA definitions to an independent FloreView cohort.",
        "It does not award publication readiness.",
        "",
        f"Freeze: {summary['freeze']['sha256']}",
        f"Surface identity failures: {summary['surface_identity_failures']}",
        "",
        "FloreView and VISION come from the same research group.",
        "Pairwise cells are nested in six confirmation devices.",
        "A delivered H.264 file alone leaves the upstream counterfactual unavailable.",
        "",
    ]
    (REPORTS / "R5_EXECUTION_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def _finish(status: str, reason: str, detail) -> None:
    payload = {"stage": "R5", "status": status, "reason": reason, "detail": detail, "publication_readiness_awarded": False}
    write_json(RESULTS / "r5_summary.json", payload)
    log(f"status {status} {reason}")


def _package() -> dict:
    excluded = {"__pycache__", "canonical_full", "decoded_full", "crops", "w2_slices", "bitstreams", "sources"}
    members = []
    for path in STAGE.rglob("*"):
        if not path.is_file() or path.suffix == ".pyc":
            continue
        if any(part in excluded for part in path.parts) or path.name == "packaging_manifest.json":
            continue
        members.append(path)
    primary = _zip(HANDOFF, members, None)
    supplements = [_zip(ROOT / "PRIV12_R5_REPLAY_D04_R1.zip", _replay_files("FV_D04_R1"), "FV_D04_R1"),
                   _zip(ROOT / "PRIV12_R5_REPLAY_D10_P1.zip", _replay_files("FV_D10_P1"), "FV_D10_P1")]
    copied = []
    for archive in [HANDOFF, ROOT / "PRIV12_R5_REPLAY_D04_R1.zip", ROOT / "PRIV12_R5_REPLAY_D10_P1.zip"]:
        if archive.exists() and archive.stat().st_size <= min(SEND_LIMIT, HARD_ZIP_LIMIT):
            destination = DESKTOP / archive.name
            shutil.copy2(archive, destination)
            digest = sha256_file(destination)
            destination.with_suffix(destination.suffix + ".sha256").write_text(f"{digest}  {destination.name}\n", encoding="utf-8")
            copied.append(str(destination))
    return {"primary": primary, "supplements": supplements, "desktop": copied}


def _replay_files(recording: str) -> list[Path]:
    files = []
    folder = STAGE / "bitstreams"
    files.extend(folder.glob(f"{recording}_E*.mp4"))
    files.extend(folder.glob(f"{recording}_F1_*.mp4"))
    crops = STAGE / "arrays" / "crops"
    for condition in ("FULL_CENTER", "DELIVERY_CENTER"):
        files.extend(crops.glob(f"{recording}_{condition}_*.yuv"))
        files.extend((STAGE / "arrays" / "w2_slices").glob(f"{condition}__{recording}__*.npy"))
    files.append(RESULTS / "fingerprint_manifest.csv")
    return [path for path in files if path.exists()]


def _zip(destination: Path, files: list[Path], recording: str | None) -> dict:
    if destination.exists():
        destination.unlink()
    lines = []
    used = set()
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for path in files:
            name = path.relative_to(ROOT).as_posix()
            if name in used or not path.exists():
                continue
            used.add(name)
            archive.write(path, name)
            lines.append(f"{sha256_file(path)}  {name}")
        if recording:
            archive.writestr("INDEX.txt", (
                "Supplementary replay archive for PRIV-12 R5.\n"
                f"Recording: {recording}\n"
                "Primary review archive: PRIV12_R5_PI_HANDOFF.zip\n"
                "License of source media: CC BY-SA 4.0, FloreView, University of Florence.\n"
            ).encode())
        archive.writestr("SHA256SUMS.txt", ("\n".join(lines) + "\n").encode())
    with zipfile.ZipFile(destination) as archive:
        if archive.testzip() is not None:
            raise RuntimeError(f"crc failed {destination.name}")
        listing = {}
        for line in archive.read("SHA256SUMS.txt").decode().splitlines():
            digest, name = line.split("  ", 1)
            listing[name] = digest
        for info in archive.infolist():
            if info.filename in {"SHA256SUMS.txt", "INDEX.txt"}:
                continue
            digest = hashlib.sha256()
            with archive.open(info) as handle:
                for chunk in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(chunk)
            if digest.hexdigest() != listing.get(info.filename):
                raise RuntimeError(f"hash mismatch {info.filename}")
        members = len(archive.infolist())
    digest = sha256_file(destination)
    destination.with_suffix(destination.suffix + ".sha256").write_text(f"{digest}  {destination.name}\n", encoding="utf-8")
    if destination.stat().st_size > min(SEND_LIMIT, HARD_ZIP_LIMIT):
        log(f"archive exceeds review limit {destination.name} {destination.stat().st_size}")
    log(f"zip {destination.name} bytes={destination.stat().st_size} sha={digest}")
    return {"path": str(destination), "bytes": destination.stat().st_size, "sha256": digest, "members": members, "verified": True}


if __name__ == "__main__":
    main()
