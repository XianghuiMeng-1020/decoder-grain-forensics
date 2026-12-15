"""Reports, freeze snapshots, and the handoff archive."""

from __future__ import annotations

import shutil
import time
from pathlib import Path

from .common import (
    FINGERPRINTS,
    MANIFESTS,
    REPORTS,
    RESULTS,
    ROOT,
    ImplementationBlocked,
    log,
    sha256_file,
    utc_now,
    write_csv,
    write_json,
    write_stored_zip,
)
from .protocol import (
    AUTHOR_CODE_AVAILABLE,
    HISTORICAL_PRNU_COMMIT,
    PAPER_DOI,
    PAPER_URL,
    PRESENTATION_URL,
    PROMPT_PRNU_COMMIT,
    REIMPLEMENTATION,
)


def write_documents() -> None:
    (REPORTS / "published_method_implementation_contract.md").write_text(_contract(), encoding="utf-8")
    (REPORTS / "scientific_limitations.md").write_text(_limitations(), encoding="utf-8")


def _contract() -> str:
    return "\n".join(
        [
            "# Published method implementation contract",
            "",
            f"Paper-based reimplementation of Li, Wang, Ma, Wang, and Wu, DOI {PAPER_DOI}.",
            f"Official paper: {PAPER_URL}",
            f"Official presentation: {PRESENTATION_URL}",
            "The presentation page provides the paper and slides. No author code archive was available.",
            f"Reimplementation label: {REIMPLEMENTATION}. Author code available: {AUTHOR_CODE_AVAILABLE}.",
            "",
            "Published scale values are the linear video-size over reference-image-size ratio.",
            "The test residual is enlarged by the reciprocal of that scale using half-pixel-center bilinear interpolation.",
            "The grid includes both endpoints with step 0.001.",
            "The opposite scale direction is rejected by the synthetic fixture before empirical scores exist.",
            "",
            "W0 uses the lower median of that grid and historical crosscorr_2d signed PCE.",
            "W0 PCE is not compared with W1 or W2 NCC thresholds.",
            "W1 uses the same scale grid and admissible translation region as W2, without strips and without rotation search.",
            "W2 uses six horizontal strips. Extra rows from a non-divisible height go to the first strips.",
            "Each strip matches only the reference region that excludes the same upper and lower pixel heights.",
            "Ties keep the smallest frame, block, scale, y, and x.",
            "A zero centered norm, or a test larger than the reference, is undefined.",
            "",
            "Video enrollment uses 192 flat-video frames from presentation index 16.",
            "Its probe comparison uses scale 1 and the single aligned placement, with a separate threshold.",
            "",
            "Each workflow threshold is the next representable score above the largest different-device calibration score.",
            "Evaluation recordings do not enter that rule. The threshold is not a population false-positive rate.",
            "",
            f"PRNU estimator commit: {HISTORICAL_PRNU_COMMIT}.",
            f"The prompt identifier {PROMPT_PRNU_COMMIT} differed by one character and was not used.",
            "",
        ]
    )


def _limitations() -> str:
    return "\n".join(
        [
            "# Scientific limitations registered before R6B0 scores",
            "",
            "The study qualifies one published image-reference workflow and a separate video-enrollment route.",
            "It does not estimate a population false-positive rate.",
            "W1 is not a full rotation-search registration method.",
            "W0 PCE and W1/W2 NCC are different statistics.",
            "Interpolation, strip remainder rows, admissible regions, tie order, and the zero video translation radius were fixed before scores.",
            "CCEV and CFEA are not modified or applied to these native scores.",
            "A weak native matrix is preserved. The scale grid, frames, crops, and devices are not changed after scores.",
            "External devices are acquired only after Phase 1 shows development discrimination.",
            "Gate E does not qualify or disqualify the image-reference workflow.",
            "",
        ]
    )


def freeze(label: str) -> Path:
    destination = ROOT / "research" / "R6B0" / f"r6b0_frozen_implementation_{label}.zip"
    members = []
    for folder in (ROOT / "research" / "R6B0" / "src", ROOT / "research" / "R6B0" / "tests", REPORTS):
        if not folder.exists():
            continue
        for path in sorted(folder.rglob("*")):
            if path.is_file() and path.suffix in {".py", ".md"}:
                members.append((path.relative_to(ROOT).as_posix(), path))
    for name in ("registered_native_source_manifest.csv", "development_calibration_thresholds.json", "calibration_threshold_manifest.json"):
        path = MANIFESTS / name
        if path.exists():
            members.append((path.relative_to(ROOT).as_posix(), path))
    digest = write_stored_zip(destination, members)
    write_json(MANIFESTS / f"freeze_{label}.json", {"sha256": digest, "bytes": destination.stat().st_size, "created_utc": utc_now(), "members": len(members)})
    log(f"froze {destination.name} {digest}")
    return destination


def write_matrices(rows: list[dict]) -> None:
    if not rows:
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    calibration = [row for row in rows if row["phase"] == "calibration"]
    evaluation = [row for row in rows if row["phase"] == "evaluation"]
    primary = [row for row in rows if row["frame_bank"] == "primary_nine"]
    write_csv(RESULTS / "calibration_score_matrices.csv", calibration, fields)
    write_csv(RESULTS / "evaluation_score_matrices.csv", evaluation, fields)
    write_csv(RESULTS / "block_scale_location_results.csv", primary, fields)
    write_csv(RESULTS / "same_model_different_device_results.csv", [row for row in primary if row["relation"] == "same_model_impostor"], fields)
    qualification = [row for row in primary if row["workflow"] == "W2" and row["phase"] == "evaluation"]
    write_csv(RESULTS / "native_workflow_qualification.csv", [row for row in qualification if row["reference_type"] == "image"], fields)
    write_csv(RESULTS / "video_enrollment_qualification.csv", [row for row in qualification if row["reference_type"] == "video"], fields)


def handoff(first_freeze: Path | None, second_freeze: Path | None) -> dict:
    included = []
    for path in (
        REPORTS / "published_method_implementation_contract.md",
        REPORTS / "scientific_limitations.md",
        first_freeze,
        second_freeze,
        RESULTS / "r6a2_interface_reconciliation.csv",
        RESULTS / "r6a2_interface_regression_results.json",
        RESULTS / "correctness_test_results.json",
        RESULTS / "gate_results.json",
        RESULTS / "difficult_negative_evidence_inventory.csv",
        RESULTS / "calibration_score_matrices.csv",
        RESULTS / "evaluation_score_matrices.csv",
        RESULTS / "native_workflow_qualification.csv",
        RESULTS / "video_enrollment_qualification.csv",
        RESULTS / "block_scale_location_results.csv",
        RESULTS / "reference_fingerprint_manifest.csv",
        RESULTS / "frame_selection_manifest.csv",
        RESULTS / "source_geometry_manifest.csv",
        RESULTS / "source_independence_results.csv",
        RESULTS / "official_resource_inventory.csv",
        RESULTS / "resource_access_report.json",
        MANIFESTS / "registered_native_source_manifest.csv",
        MANIFESTS / "device_manifest.csv",
        MANIFESTS / "calibration_threshold_manifest.json",
        MANIFESTS / "development_calibration_thresholds.json",
    ):
        if path is not None and path.exists():
            included.append((f"research/R6B0/{path.relative_to(ROOT / 'research' / 'R6B0').as_posix()}", path))
    reference_dir = FINGERPRINTS / "references"
    if reference_dir.exists():
        for path in sorted(reference_dir.glob("*.npy")):
            included.append((f"research/R6B0/fingerprints/references/{path.name}", path))
    destination = ROOT / "PRIV12_R6B0_PI_HANDOFF.zip"
    digest = write_stored_zip(destination, included)
    text = f"{digest}  {destination.name}\n"
    destination.with_suffix(destination.suffix + ".sha256").write_text(text, encoding="utf-8")
    desktop = Path("outputs/export") / destination.name
    shutil.copy2(destination, desktop)
    desktop.with_suffix(desktop.suffix + ".sha256").write_text(text, encoding="utf-8")
    if sha256_file(desktop) != digest:
        raise ImplementationBlocked("desktop handoff hash does not match")
    return {"path": str(destination), "desktop": str(desktop), "bytes": destination.stat().st_size, "sha256": digest}


def finish(status, executed, rows, thresholds, gates, negatives, report, first_freeze, second_freeze, started, download_seconds, note) -> None:
    write_matrices(rows)
    write_json(RESULTS / "correctness_test_results.json", {"tests": executed, "passed": sum(bool(row["passed"]) for row in executed), "failed": [row["name"] for row in executed if not row["passed"]]})
    write_json(RESULTS / "gate_results.json", gates)
    archive = handoff(first_freeze, second_freeze)
    summary = {
        "status": status,
        "publication_readiness_awarded": False,
        "image_reference_qualified": gates.get("image_reference_qualified"),
        "video_enrollment_qualified": gates.get("video_enrollment_qualified"),
        "gates": gates,
        "thresholds": thresholds,
        "negatives": negatives,
        "interface_replay": {"passed": report.get("passed"), "max_abs_difference": report.get("max_abs_difference"), "replayed_rows": report.get("replayed_rows"), "delivery_pair": report.get("delivery_pair")},
        "author_code_available": AUTHOR_CODE_AVAILABLE,
        "reimplementation": REIMPLEMENTATION,
        "prnu_commit": HISTORICAL_PRNU_COMMIT,
        "prompt_prnu_commit_discrepancy": PROMPT_PRNU_COMMIT,
        "freeze_pre_development": None if first_freeze is None else str(first_freeze),
        "freeze_pre_external": None if second_freeze is None else str(second_freeze),
        "handoff": archive,
        "elapsed_compute_seconds": time.monotonic() - started - download_seconds,
        "download_wall_seconds": download_seconds,
        "note": note,
        "created_utc": utc_now(),
    }
    write_json(RESULTS / "r6b0_summary.json", summary)
    log(f"completed {status}")


def package_failure(status, executed, message, started, download_seconds) -> None:
    cached = _cached_score_rows()
    if cached:
        write_matrices(cached)
    write_json(RESULTS / "correctness_test_results.json", {"tests": executed, "failed": [row["name"] for row in executed if not row["passed"]]})
    archive = None
    try:
        archive = handoff(None, None)
    except Exception as error:
        archive = {"error": str(error)}
    write_json(
        RESULTS / "r6b0_summary.json",
        {
            "status": status,
            "publication_readiness_awarded": False,
            "error": message,
            "preserved_score_rows": len(cached),
            "handoff": archive,
            "elapsed_compute_seconds": time.monotonic() - started - download_seconds,
            "download_wall_seconds": download_seconds,
            "created_utc": utc_now(),
        },
    )
    log(status)


def _cached_score_rows() -> list[dict]:
    from .common import read_json

    rows = []
    folder = RESULTS / "cache"
    if not folder.exists():
        return rows
    for path in sorted(folder.glob("*.json")):
        payload = read_json(path)
        if isinstance(payload, list):
            rows.extend(payload)
    return rows
