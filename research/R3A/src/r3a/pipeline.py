"""R3A execution entry point."""

from __future__ import annotations

import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from .canonical import extract_all
from .checks import run_evidence, run_logic
from .common import (
    ARRAYS,
    BITSTREAMS,
    BudgetExceeded,
    CONFIGS,
    DATA,
    FINGERPRINTS,
    FIGURES,
    LOGS,
    MANIFESTS,
    REPORTS,
    RESULTS,
    ROOT,
    STAGE,
    WITNESSES,
    begin_budget,
    budget_elapsed,
    ensure_dirs,
    log,
    read_csv,
    read_json,
    sha256_file,
    write_csv,
    write_json,
)
from .figures import make_all
from .fingerprints import build_all
from .freeze import ensure_freeze
from .inventory import inventory_and_select
from .media import encode_decode_all
from .rules import HISTORICAL_SHA256, R2BR_BYTES, REPLAY_CASES
from .scoring import score_all


def main() -> None:
    from .common import bootstrap

    bootstrap()
    ensure_dirs()
    _historical()
    summary = inventory_and_select()
    if not summary["complete"]:
        _finish("R3A_PARTIAL_PENDING_PI_DECISION", {"selection": summary, "limitation": "a registered device has fewer than four objectively eligible recordings"}, freeze=False)
        return
    ensure_freeze()
    begin_budget()
    try:
        extract_all()
        encode_decode_all()
        build_all()
        score_all()
        make_all()
    except BudgetExceeded as exc:
        _finish("R3A_PARTIAL_PENDING_PI_DECISION", {"limitation": f"computation budget reached at {exc}", "elapsed_seconds": budget_elapsed()}, freeze=True)
        return
    except RuntimeError as exc:
        if "E0 negative control failed" in str(exc):
            _finish("R3A_IMPLEMENTATION_BLOCKED", {"limitation": str(exc), "elapsed_seconds": budget_elapsed()}, freeze=True)
            return
        raise
    tests = run_logic() + run_evidence()
    write_json(RESULTS / "correctness_test_results.json", {"tests": tests, "failed": [row["name"] for row in tests if not row["passed"]]})
    if any(not row["passed"] for row in tests):
        _finish("R3A_IMPLEMENTATION_BLOCKED", {"elapsed_seconds": budget_elapsed(), "tests": tests}, freeze=True)
        return
    _finish("R3A_COMPLETE_PENDING_PI_AUDIT", {"elapsed_seconds": budget_elapsed(), "tests": tests}, freeze=True)


def _historical() -> None:
    destination = RESULTS / "historical_integrity_report.json"
    if destination.exists():
        report = read_json(destination)
        if report.get("all_match") is True:
            log("historical integrity already verified")
            return
    paths = {
        "P0": ROOT / "historical/PI_audited_archives/PRIV12_P0_PI_HANDOFF.zip",
        "R0_R1A": ROOT / "PRIV12_R0_R1A_PI_HANDOFF.zip",
        "R1B": ROOT / "PRIV12_R1B_PI_HANDOFF.zip",
        "R2A": ROOT / "PRIV12_R2A_PI_HANDOFF.zip",
        "R2B_full": ROOT / "PRIV12_R2B_PI_HANDOFF.zip",
        "R2B_review": ROOT / "PRIV12_R2B_PI_REVIEW.zip",
        "R2BR": ROOT / "PRIV12_R2BR_PI_HANDOFF.zip",
    }
    rows = []
    for key, path in paths.items():
        digest = sha256_file(path)
        rows.append({
            "archive": key,
            "path": str(path.relative_to(ROOT)),
            "bytes": path.stat().st_size,
            "sha256": digest,
            "expected_sha256": HISTORICAL_SHA256[key],
            "match": digest == HISTORICAL_SHA256[key],
        })
    r2br = next(row for row in rows if row["archive"] == "R2BR")
    report = {"archives": rows, "all_match": all(row["match"] for row in rows), "r2br_bytes": r2br["bytes"], "r2br_bytes_match": r2br["bytes"] == R2BR_BYTES}
    if not report["all_match"] or not report["r2br_bytes_match"]:
        write_json(destination, report)
        raise RuntimeError(f"historical archive mismatch: {report}")
    write_json(destination, report)
    log("historical integrity verified")


def _finish(status: str, extra: dict, freeze: bool) -> None:
    payload = _summary(status, extra)
    write_json(RESULTS / "r3a_summary.json", payload)
    _write_report(payload)
    _package(payload)
    log(status)


def _summary(status: str, extra: dict) -> dict:
    def maybe(name):
        path = RESULTS / name
        return read_csv(path) if path.exists() else []

    scores = [row for row in maybe("primary_fingerprint_scores.csv") if row.get("aggregation") == "primary"]
    eval_scores = [row for row in scores if row.get("reference_cohort") == "evaluation" and row.get("probe_cohort") == "evaluation"]
    qualification = [row for row in maybe("baseline_qualification.csv") if row.get("matrix") == "evaluation_only" and row.get("aggregation") == "primary" and row.get("metric") == "pce_fixed"]
    transitions = [row for row in maybe("decision_transition_results.csv") if row.get("matrix") == "evaluation_only" and row.get("aggregation") == "primary" and row.get("metric") == "pce_fixed"]
    matched = maybe("matched_base_reconstruction_results.csv")
    controls = maybe("negative_control_results.csv")
    grain_pairs = [row for row in maybe("residual_change_results.csv") if row.get("position") != "aggregate"]
    assignments = maybe("reference_probe_assignment.csv")
    return {
        "status": status,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "devices": 8 if len(assignments) == 32 else len({row.get("device_key") for row in assignments}),
        "models": 4,
        "enrollment_recordings": sum(row.get("assignment") == "enrollment" for row in assignments),
        "probe_recordings": sum(row.get("assignment") == "probe" for row in assignments),
        "evaluation_cells": len(eval_scores) // 8 if eval_scores else 0,
        "evaluation_genuine_cells_per_condition": sum(row.get("condition") == "NN" and row.get("genuine") == "true" for row in eval_scores),
        "evaluation_impostor_cells_per_condition": sum(row.get("condition") == "NN" and row.get("genuine") == "false" for row in eval_scores),
        "evaluation_same_model_impostor_cells_per_condition": sum(row.get("condition") == "NN" and row.get("same_model_impostor") == "true" for row in eval_scores),
        "nn_qualified_evaluation": sum(row.get("condition") == "NN" and row.get("qualified") == "true" for row in qualification),
        "bb_qualified_evaluation": sum(row.get("condition") == "BB" and row.get("qualified") == "true" for row in qualification),
        "gg_qualified_evaluation": sum(row.get("condition") == "GG" and row.get("qualified") == "true" for row in qualification),
        "evaluation_probe_denominator": 12,
        "strict_degradation_witnesses_evaluation_fixed": sum(row.get("strict_degradation_witness") == "true" for row in transitions),
        "gg_preserves_qualified_evaluation_fixed": sum(row.get("gg_preserves_qualified_decision") == "true" for row in transitions),
        "matched_byte_identical": sum(row.get("packed_byte_equal") == "true" for row in matched),
        "matched_recordings": len(matched),
        "e0_controls_passed": sum(row.get("family") == "E0" and row.get("e0_control_pass") == "true" for row in controls),
        "e0_controls": sum(row.get("family") == "E0" for row in controls),
        "grain_ncc_equal_seed_median": _median(row.get("grain_ncc") for row in grain_pairs if row.get("seed_equal") == "true"),
        "grain_ncc_unequal_seed_median": _median(row.get("grain_ncc") for row in grain_pairs if row.get("seed_equal") == "false"),
        "residual_ncc_equal_seed_median": _median(row.get("residual_change_ncc") for row in grain_pairs if row.get("seed_equal") == "true"),
        "different_model_gg_minus_bb_median": _contrast_median(eval_scores, "different_model_impostor"),
        "same_model_gg_minus_bb_median": _contrast_median(eval_scores, "same_model_impostor"),
        "elapsed_seconds": extra.get("elapsed_seconds"),
        "extra": {key: value for key, value in extra.items() if key != "tests"},
        "failed_tests": [row["name"] for row in extra.get("tests", []) if not row["passed"]],
    }


def _contrast_median(scores, relation: str):
    by_key = {}
    for row in scores:
        if row.get("relation") != relation:
            continue
        by_key.setdefault((row["reference_device"], row["probe_recording"]), {})[row["condition"]] = row.get("pce_fixed")
    values = []
    for item in by_key.values():
        if item.get("GG") not in ("", None) and item.get("BB") not in ("", None):
            values.append(float(item["GG"]) - float(item["BB"]))
    return _median(values)


def _median(values) -> float | None:
    import numpy as np

    usable = []
    for value in values:
        if value in ("", None):
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if number == number:
            usable.append(number)
    if not usable:
        return None
    return float(np.median(np.array(usable)))


def _write_report(payload: dict) -> None:
    lines = [
        "# R3A execution report",
        "",
        f"Status: {payload['status']}",
        "",
        "This file records the executed numerical evidence. It is not a manuscript.",
        "",
        f"- Devices / models: {payload['devices']} / {payload['models']}",
        f"- Enrollment / probe recordings: {payload['enrollment_recordings']} / {payload['probe_recordings']}",
        f"- Evaluation NN genuine / impostor / same-model impostor cells: {payload['evaluation_genuine_cells_per_condition']} / {payload['evaluation_impostor_cells_per_condition']} / {payload['evaluation_same_model_impostor_cells_per_condition']}",
        f"- Evaluation fixed-PCE qualification NN / BB / GG: {payload['nn_qualified_evaluation']} / {payload['bb_qualified_evaluation']} / {payload['gg_qualified_evaluation']} out of {payload['evaluation_probe_denominator']}",
        f"- Strict degradation witnesses: {payload['strict_degradation_witnesses_evaluation_fixed']}",
        f"- Qualified decisions preserved under GG: {payload['gg_preserves_qualified_evaluation_fixed']}",
        f"- Matched E0/E1 grain-off byte identity: {payload['matched_byte_identical']} / {payload['matched_recordings']}",
        f"- E0 controls passed: {payload['e0_controls_passed']} / {payload['e0_controls']}",
        f"- Equal-seed grain NCC median: {payload['grain_ncc_equal_seed_median']}",
        f"- Unequal-seed grain NCC median: {payload['grain_ncc_unequal_seed_median']}",
        f"- Equal-seed residual-change NCC median: {payload['residual_ncc_equal_seed_median']}",
        f"- Different-model GG-BB fixed PCE median: {payload['different_model_gg_minus_bb_median']}",
        f"- Same-model GG-BB fixed PCE median: {payload['same_model_gg_minus_bb_median']}",
        f"- Elapsed scientific seconds: {payload['elapsed_seconds']}",
        "",
        "Diagnostic PCE crossings are not calibrated false-positive rates.",
        "The eight-device matrix includes the development devices and is not a held-out evaluation.",
        "",
    ]
    (REPORTS / "R3A_EXECUTION_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def _package(payload: dict) -> None:
    primary = ROOT / "PRIV12_R3A_PI_HANDOFF.zip"
    supplemental = ROOT / "PRIV12_R3A_RAW_EVIDENCE.zip"
    included = []
    for folder in (STAGE / "src", STAGE / "tests", CONFIGS, MANIFESTS, RESULTS, FIGURES, WITNESSES, REPORTS):
        if folder.exists():
            for path in folder.rglob("*"):
                if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".part":
                    included.append(path)
    for name in ("r3a_frozen_protocol.yaml",):
        pass
    for path in (
        STAGE / "r3a_preoutcome_freeze_sha256.txt",
        STAGE / "r3a_freeze_event.json",
        STAGE / "r3a_frozen_implementation.zip",
        DATA / "licenses" / "LICENSE_RECORD.txt",
    ):
        if path.exists():
            included.append(path)
    included.extend(path for path in FINGERPRINTS.rglob("*.npy") if path.is_file())
    included.extend(path for path in BITSTREAMS.glob("*.mp4") if path.is_file())
    included.extend(path for path in BITSTREAMS.glob("*.json") if path.is_file())
    included = _unique(included)
    replay = []
    for model, device, role in ((item["model_id"], item["device_id"], item["role"]) for item in REPLAY_CASES):
        canonical = ARRAYS / "canonical" / f"{model}_{device}_{role}.yuv"
        if canonical.exists():
            replay.append(canonical)
    limit = 450 * 1024 * 1024
    replay_bytes = sum(path.stat().st_size for path in replay)
    if included and sum(path.stat().st_size for path in included) + replay_bytes <= limit:
        included.extend(replay)
    elif replay:
        log("representative canonical arrays remain in the raw archive so fingerprints and scores stay in the primary archive")
    _write_hashed_zip(primary, included)
    raw = []
    for folder in (ARRAYS / "decoded", ARRAYS / "w2", ARRAYS / "canonical", DATA / "selected_native"):
        if folder.exists():
            raw.extend(path for path in folder.rglob("*") if path.is_file() and path not in set(included))
    if raw:
        _write_hashed_zip(supplemental, _unique(raw))
    cross = []
    for path in included:
        cross.append({"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size, "sha256": sha256_file(path), "location": "primary", "redistribution": "included"})
    for path in raw:
        cross.append({"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size, "sha256": sha256_file(path), "location": "supplementary", "redistribution": "included"})
    for path in sorted((DATA / "archives").glob("*.tar.gz")):
        cross.append({"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size, "sha256": sha256_file(path), "location": "workspace_only", "redistribution": "cc-by-attribution-local-retention"})
    write_csv(MANIFESTS / "post_execution_cross_reference.csv", cross)
    stage_lines = [f"{row['sha256']}  {row['path']}" for row in cross]
    (ROOT / "PRIV12_R3A_STAGE_SHA256.txt").write_text("\n".join(stage_lines) + "\n", encoding="utf-8")
    for archive in (primary, supplemental):
        if archive.exists():
            digest = sha256_file(archive)
            archive.with_suffix(archive.suffix + ".sha256").write_text(f"{digest}  {archive.name}\n", encoding="utf-8")
            log(f"package {archive.name} {archive.stat().st_size} {digest}")
    note = {
        "sealed_scientific_status": payload["status"],
        "primary": str(primary) if primary.exists() else None,
        "primary_bytes": primary.stat().st_size if primary.exists() else None,
        "primary_sha256": sha256_file(primary) if primary.exists() else None,
        "supplemental": str(supplemental) if supplemental.exists() else None,
        "supplemental_bytes": supplemental.stat().st_size if supplemental.exists() else None,
        "supplemental_sha256": sha256_file(supplemental) if supplemental.exists() else None,
        "scientific_summary_inside_primary_zip": "research/R3A/results/r3a_summary.json",
        "note": "This packaging manifest is not part of the prospective scientific freeze.",
    }
    write_json(MANIFESTS / "packaging_manifest.json", note)
    desktop = Path("outputs/export")
    if primary.exists() and primary.stat().st_size <= 500 * 1024 * 1024:
        import shutil
        for path in (primary, primary.with_suffix(primary.suffix + ".sha256")):
            if path.exists():
                shutil.copy2(path, desktop / path.name)


def _unique(paths: list[Path]) -> list[Path]:
    seen = set()
    output = []
    for path in paths:
        if path in seen or not path.exists():
            continue
        seen.add(path)
        output.append(path)
    return output


def _write_hashed_zip(destination: Path, files: list[Path]) -> None:
    import hashlib

    if destination.exists():
        destination.unlink()
    manifest_lines = []
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for path in files:
            relative = path.relative_to(ROOT).as_posix()
            archive.write(path, relative)
            manifest_lines.append(f"{sha256_file(path)}  {relative}")
        archive.writestr("SHA256SUMS.txt", "\n".join(manifest_lines) + "\n")
    with zipfile.ZipFile(destination) as archive:
        bad = archive.testzip()
        if bad is not None:
            raise RuntimeError(f"zip crc failed: {bad}")
        listed = {}
        for line in archive.read("SHA256SUMS.txt").decode("utf-8").splitlines():
            digest, relative = line.split("  ", 1)
            listed[relative] = digest
        for relative, digest in listed.items():
            hasher = hashlib.sha256()
            with archive.open(relative) as handle:
                for chunk in iter(lambda: handle.read(8 << 20), b""):
                    hasher.update(chunk)
            if hasher.hexdigest() != digest:
                raise RuntimeError(f"internal hash mismatch {relative}")
    log(f"verified {destination.name}")


if __name__ == "__main__":
    main()
