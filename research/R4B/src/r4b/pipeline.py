"""R4B pipeline. Evaluation outcomes start only after the prospective freeze."""

from __future__ import annotations

import hashlib
import json
import traceback
import zipfile
from pathlib import Path

from r4b.admin import reconcile
from r4b.checks import integration_tests, synthetic_tests
from r4b.common import (
    FIGURES,
    LOGS,
    MANIFESTS,
    REPORTS,
    RESULTS,
    ROOT,
    STAGE,
    WITNESSES,
    budget_start,
    bootstrap,
    ensure_dirs,
    log,
    read_csv,
    sha256_file,
    write_json,
)
from r4b.extract import extract_all
from r4b.figures import make_figures
from r4b.freeze import ensure_freeze, freeze_paths
from r4b.media import process_media, smoke
from r4b.protocol import REPLAY_RECORDINGS, SEND_LIMIT
from r4b.score import score_all
from r4b.sources import build_sources

DESKTOP = Path("outputs/export")
HANDOFF = ROOT / "PRIV12_R4B_PI_HANDOFF.zip"


def main() -> None:
    bootstrap()
    ensure_dirs()
    budget_start()
    if HANDOFF.exists() and (RESULTS / "r4b_summary.json").exists() and freeze_paths()["event"].exists():
        summary = json.loads((RESULTS / "r4b_summary.json").read_text(encoding="utf-8"))
        if summary.get("status") == "R4B_COMPLETE_PENDING_PI_AUDIT":
            log("r4b outputs already exist")
            return
    try:
        _run()
    except Exception as exc:
        log(traceback.format_exc())
        write_json(RESULTS / "r4b_summary.json", {
            "stage": "R4B",
            "status": "R4B_PARTIAL_PENDING_PI_DECISION",
            "error": str(exc),
            "historical_outputs_overwritten": False,
        })
        raise


def _run() -> None:
    event_path = freeze_paths()["event"]
    if not event_path.exists():
        admin = reconcile()
        if not admin["continue_to_r4b"]:
            write_json(RESULTS / "r4b_summary.json", {
                "stage": "R4B",
                "status": "R4B_IMPLEMENTATION_BLOCKED",
                "reason": admin.get("stop_reason", "administrative reconciliation failed"),
                "historical_outputs_overwritten": False,
            })
            log("blocked before R4B")
            return
        early = synthetic_tests()
        if any(not item["passed"] for item in early):
            write_json(RESULTS / "correctness_test_results.json", {"tests": early, "all_passed": False})
            raise RuntimeError("synthetic tests failed before the freeze")
        sources = build_sources()
        smoke(sources)
        freeze = ensure_freeze()
    else:
        freeze = ensure_freeze()
        sources = read_csv(MANIFESTS / "registered_source_manifest.csv")
        admin = json.loads((RESULTS / "administrative_reconciliation.json").read_text(encoding="utf-8"))
    process_media(sources)
    extract_all(sources)
    scored = score_all()
    make_figures()
    tests = synthetic_tests() + integration_tests()
    failed = [item for item in tests if not item["passed"]]
    write_json(RESULTS / "correctness_test_results.json", {
        "tests": tests,
        "passed_count": sum(item["passed"] for item in tests),
        "failed_count": len(failed),
        "all_passed": not failed,
    })
    status = "R4B_COMPLETE_PENDING_PI_AUDIT" if not failed and not scored["identity_failures"] else "R4B_PARTIAL_PENDING_PI_DECISION"
    summary = _summary(status, freeze, admin, scored, failed)
    write_json(RESULTS / "r4b_summary.json", summary)
    _write_report(summary)
    summary["packages"] = _package()
    write_json(RESULTS / "r4b_summary.json", summary)
    write_json(MANIFESTS / "packaging_manifest.json", summary["packages"])
    log(f"status {status}")


def _summary(status, freeze, admin, scored, failed) -> dict:
    from r4b.protocol import SVT_EXPECTED

    environment = _environment()
    return {
        "stage": "R4B",
        "status": status,
        "publication_readiness_awarded": False,
        "historical_outputs_overwritten": False,
        "cfea_definitions_changed": False,
        "simulated_masking_is_not_prevalence": True,
        "cross_platform_extraction_is_not_hash_equality": True,
        "freeze": {
            "sha256": freeze["implementation_zip_sha256"],
            "bytes": freeze["implementation_zip_bytes"],
            "evaluation_outcomes_observed_at_freeze": freeze["evaluation_outcomes_observed_at_freeze"],
        },
        "administrative_continue": admin.get("continue_to_r4b"),
        "summary_shared_value_differences": admin.get("r4a_summary", {}).get("shared_value_differences"),
        "surface_identity_failures": len(scored["identity_failures"]),
        "correctness_failed": failed,
        "svt_expected": SVT_EXPECTED,
        "environment": environment,
        "limitations": [
            "Diagnostic thresholds are not calibrated forensic operating points.",
            "Pairwise cells are nested in eight already observed devices.",
            "FULL_COMMON_ORIGIN changes both codec coordinates and the pictured content.",
            "Absolute PCE values from 640x384 and 320x192 supports are not interchangeable.",
            "The H.264 branches are two delivery histories, not two modes of one H.264 bitstream.",
            "A delivered file without the upstream bitstream and processing history has insufficient counterfactual evidence.",
            "CFEA is not established here as a better source classifier.",
            "The one-recording reference bank is not the historical 192-frame enrollment bank.",
        ],
    }


def _environment() -> dict:
    import platform

    import numpy
    import pywt
    import scipy

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "pywavelets": pywt.__version__,
        "independent_pi_execution": False,
    }


def _write_report(summary: dict) -> None:
    contrasts = read_csv(RESULTS / "full_resolution_paired_contrasts.csv")
    delivery = read_csv(RESULTS / "delivery_persistence_results.csv")
    from collections import Counter

    persistence = Counter(row["persistence"] for row in delivery)
    lines = [
        "# R4B execution report",
        "",
        f"Status: {summary['status']}",
        "",
        "This stage applies the frozen CFEA definitions to full-resolution AV1 and a registered H.264 delivery branch. It does not award publication readiness.",
        "",
        f"Freeze: {summary['freeze']['sha256']}",
        f"SVT expected string: {summary['svt_expected']}",
        f"Surface identity failures: {summary['surface_identity_failures']}",
        f"Evaluation different-device paired contrasts: {len(contrasts)}",
        f"Delivery persistence counts: {dict(persistence)}",
        "",
        "PRECROP_CENTER uses one historical 96-frame recording fingerprint. It is a different reference bank from the historical 192-frame enrollment fingerprint.",
        "",
        "S1 and S2 differ in both crop origin and pictured content. Their contrast is not a pure coordinate experiment.",
        "",
        "DELIVERY_CENTER compares two ordinary H.264 histories of the upstream grain-off and grain-on pictures. An H.264 file alone does not supply the missing upstream counterfactual.",
        "",
        "Simulated availability masks are not a measurement of how often those counterparts exist outside the laboratory.",
        "",
    ]
    (REPORTS / "R4B_EXECUTION_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def _package() -> dict:
    excluded = {"__pycache__", "canonical_full", "decoded_full", "w2", "crops", "dev_smoke"}
    members = []
    for path in STAGE.rglob("*"):
        if not path.is_file() or path.suffix == ".pyc":
            continue
        if any(part in excluded for part in path.parts) or path.name == "packaging_manifest.json":
            continue
        if "bitstreams" in path.parts:
            continue
        members.append(path)
    handoff = _zip(HANDOFF, members)
    supplements = []
    supplements.append(_zip(ROOT / "PRIV12_R4B_REPLAY_CROPS_CENTER.zip", _replay_crops(("FULL_CENTER", "FULL_CENTER_HALF"))))
    supplements.append(_zip(ROOT / "PRIV12_R4B_REPLAY_CROPS_ORIGIN.zip", _replay_crops(("FULL_COMMON_ORIGIN",))))
    supplements.append(_zip(ROOT / "PRIV12_R4B_REPLAY_CROPS_DELIVERY.zip", _replay_crops(("DELIVERY_CENTER",))))
    supplements.append(_zip(ROOT / "PRIV12_R4B_REPRESENTATIVE_BITSTREAMS.zip", _replay_bitstreams()))
    copied = []
    for archive in [HANDOFF, *[ROOT / name for name in (
        "PRIV12_R4B_REPLAY_CROPS_CENTER.zip",
        "PRIV12_R4B_REPLAY_CROPS_ORIGIN.zip",
        "PRIV12_R4B_REPLAY_CROPS_DELIVERY.zip",
        "PRIV12_R4B_REPRESENTATIVE_BITSTREAMS.zip",
    )]]:
        if archive.exists() and archive.stat().st_size <= SEND_LIMIT:
            destination = DESKTOP / archive.name
            destination.write_bytes(archive.read_bytes())
            destination.with_suffix(destination.suffix + ".sha256").write_text(
                f"{sha256_file(destination)}  {destination.name}\n", encoding="utf-8",
            )
            copied.append(str(destination))
    return {"handoff": handoff, "supplements": supplements, "desktop": copied}


def _replay_crops(conditions: tuple[str, ...]) -> list[Path]:
    files = []
    for recording in REPLAY_RECORDINGS:
        for condition in conditions:
            files.extend((STAGE / "arrays" / "crops").glob(f"{recording}_{condition}_*.yuv"))
            files.extend((STAGE / "arrays" / "w2_slices").glob(f"{condition}__{recording}__*.npy"))
    files.append(RESULTS / "fingerprint_manifest.csv")
    return [path for path in files if path.exists()]


def _replay_bitstreams() -> list[Path]:
    files = []
    folder = STAGE / "bitstreams"
    for recording in REPLAY_RECORDINGS:
        files.extend(folder.glob(f"{recording}_E*.mp4"))
        files.extend(folder.glob(f"{recording}_F1_*.mp4"))
    files.append(RESULTS / "av1_encoder_manifest.csv")
    files.append(RESULTS / "delivery_encoder_manifest.csv")
    return [path for path in files if path.exists()]


def _zip(destination: Path, files: list[Path]) -> dict:
    if destination.exists():
        destination.unlink()
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        lines = []
        used = set()
        for path in files:
            name = path.relative_to(ROOT).as_posix()
            if name in used or not path.exists():
                continue
            used.add(name)
            archive.write(path, name)
            lines.append(f"{sha256_file(path)}  {name}")
        archive.writestr("SHA256SUMS.txt", ("\n".join(lines) + "\n").encode("utf-8"))
    verified = _verify_zip(destination)
    digest = sha256_file(destination)
    destination.with_suffix(destination.suffix + ".sha256").write_text(f"{digest}  {destination.name}\n", encoding="utf-8")
    log(f"zip {destination.name} bytes={destination.stat().st_size} sha={digest} verified={verified['ok']}")
    return {"path": str(destination), "bytes": destination.stat().st_size, "sha256": digest, "members": verified["members"], "verified": verified["ok"]}


def _verify_zip(path: Path) -> dict:
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            return {"ok": False, "members": 0}
        listing = {}
        for line in archive.read("SHA256SUMS.txt").decode("utf-8").splitlines():
            digest, name = line.split("  ", 1)
            listing[name] = digest
        for info in archive.infolist():
            if info.filename == "SHA256SUMS.txt":
                continue
            digest = hashlib.sha256()
            with archive.open(info) as handle:
                for chunk in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(chunk)
            if digest.hexdigest() != listing.get(info.filename):
                return {"ok": False, "members": len(archive.infolist())}
        return {"ok": True, "members": len(archive.infolist())}


if __name__ == "__main__":
    main()
