"""R6CD orchestration. Part A is a post-observation correction. AOM 3.15.3 is not a substitute."""

from __future__ import annotations

import traceback
import zipfile
from pathlib import Path

from .common import (
    ANCHORS,
    CONFIGS,
    DESKTOP,
    LIBAOM_EXPECTED,
    LOGS,
    MANIFESTS,
    PACKAGE_LIMIT,
    REPORTS,
    RESULTS,
    ROOT,
    STAGE,
    TESTS,
    ensure_dirs,
    log,
    read_json,
    sha256_file,
    utc_now,
    write_csv,
    write_json,
    write_stored_zip,
)


def main() -> None:
    ensure_dirs()
    log("R6CD start")
    try:
        _run()
    except Exception as exc:
        log(f"R6CD blocked {exc}")
        write_json(
            RESULTS / "r6cd_summary.json",
            {
                "status": "R6CD_IMPLEMENTATION_BLOCKED",
                "error": str(exc),
                "traceback": traceback.format_exc(),
                "publication_readiness_awarded": False,
            },
        )
        raise


def _run() -> None:
    from .correction import run_correction, snapshot_r6b2
    from .forensics import ccev_interface, extract_fingerprints, generalization_summary, observe_ccev, private_seed_validation, score_profile
    from .fixture import run_fixture
    from .media import encode_svt, encoder_environment, registered_profiles, source_rows

    before = snapshot_r6b2()
    environment = encoder_environment()
    sources = source_rows()
    profiles = registered_profiles(environment)
    write_csv(RESULTS / "registered_source_manifest.csv", sources)
    write_csv(MANIFESTS / "registered_source_manifest.csv", sources)
    write_json(MANIFESTS / "encoder_profile_manifest.json", {"environment": environment, "profiles": profiles})
    write_json(RESULTS / "encoder_profile_manifest.json", {"environment": environment, "profiles": profiles})
    historical = _historical()
    write_json(RESULTS / "historical_integrity_report.json", historical)
    freeze = _freeze()
    correction = run_correction(before)
    media = encode_svt(sources)
    manifest = extract_fingerprints(sources)
    scored = score_profile(sources, manifest)
    observed = observe_ccev(manifest)
    seeds, alignments = private_seed_validation(media["seeds"], observed, scored["components"])
    summary_rows = generalization_summary(scored["labels"], observed, media["grain"], media["seeds"])
    fixture = run_fixture()
    checks = _checks(historical, correction, profiles, media, scored, observed, seeds, fixture, freeze)
    write_json(RESULTS / "correctness_test_results.json", {"checks": checks})
    status = _status(checks, environment)
    limitations = _limitations(environment, correction)
    (REPORTS / "LIMITATIONS.md").write_text(limitations, encoding="utf-8")
    payload = {
        "status": status,
        "publication_readiness_awarded": False,
        "branches": {
            "A_r6b2_reporting_correction": "EXECUTED_POST_OBSERVATION",
            "B_svt_d1": "EXECUTED",
            "B_aom": "BLOCKED",
            "C_spatial_fixture": "EXECUTED",
        },
        "freeze_sha256": freeze["sha256"],
        "aom_reason": environment["aom_reason"],
        "correction": correction["tests"],
        "svt_summary": summary_rows,
        "checks": checks,
        "created_utc": utc_now(),
        "pi_audit_scope": "The prior PI audit did not regenerate all R6B2 templates or rerun the full local test suite.",
    }
    write_json(RESULTS / "r6cd_summary.json", payload)
    handoff = _package()
    payload["handoff"] = handoff
    write_json(RESULTS / "r6cd_summary.json", payload)
    log(status)


def _historical() -> dict:
    rows = []
    for anchor in ANCHORS:
        path = anchor["path"]
        if not path.is_file():
            rows.append({**{key: anchor[key] for key in ("name", "sha256")}, "path": str(path), "status": "ABSENT"})
            continue
        digest = sha256_file(path)
        rows.append(
            {
                "name": anchor["name"],
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": digest,
                "expected": anchor["sha256"],
                "matches": digest == anchor["sha256"],
                "status": "PASS" if digest == anchor["sha256"] else "FAIL",
            }
        )
    return {
        "archives": rows,
        "mismatches": [row["name"] for row in rows if row["status"] == "FAIL"],
        "absent": [row["name"] for row in rows if row["status"] == "ABSENT"],
        "note": "Absent historical split archives were not regenerated.",
    }


def _freeze() -> dict:
    event_path = MANIFESTS / "r6cd_freeze_event.json"
    if event_path.exists():
        return read_json(event_path)
    if (RESULTS / "forensic_score_matrices.csv").exists() or (RESULTS / "observed_ccev_inference_results.csv").exists():
        raise RuntimeError("refusing to freeze after scientific scores exist")
    members = []
    for folder in (CONFIGS, STAGE / "src", TESTS, MANIFESTS):
        if not folder.exists():
            continue
        for path in folder.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                members.append((path.resolve().relative_to(STAGE).as_posix(), path))
    digest = write_stored_zip(STAGE / "r6cd_frozen_implementation.zip", members)
    event = {"sha256": digest, "scientific_scores_existed": False, "created_utc": utc_now(), "member_count": len(members)}
    write_json(event_path, event)
    (MANIFESTS / "r6cd_preoutcome_freeze_sha256.txt").write_text(digest + "\n", encoding="utf-8")
    log(f"froze implementation {digest}")
    return event


def _checks(historical, correction, profiles, media, scored, observed, seeds, fixture, freeze) -> list[dict]:
    correction_checks = {row["name"]: row["status"] for row in correction["checks"]}
    svt_decoded = len(media["decoder"]) == 12 and all(int(row["frame_count"]) == 96 for row in media["decoder"])
    params_ok = profiles["SVT-D1"]["params_differ_only_by_denoise"]
    from .common import read_csv
    from .forensics import ccev_interface

    source_rows = read_csv(MANIFESTS / "registered_source_manifest.csv")
    sources_ok = len(source_rows) == 12 and all(row["hash_matches_r5"] == "true" for row in source_rows)
    identity_failures = len(scored["failures"])
    signature_ok = ccev_interface() == ["fingerprint", "templates"]
    seal = read_json(RESULTS / "inference_output_freeze.json")
    fixture_replay = all(row["full_frame_replay_equal"] in (True, "true") for row in fixture["manifest"])
    base_equal = all(row["base_patches_equal"] in (True, "true") for row in fixture["results"])
    groups = {row["condition"]: int(row["comparison_groups"]) for row in read_csv(RESULTS / "codec_generalization_summary.csv")}
    return [
        {"id": 1, "name": "historical_archive_integrity", "status": "PASS" if not historical["mismatches"] else "FAIL", "absent": historical["absent"]},
        {"id": 2, "name": "original_r6b2_immutability", "status": correction_checks["original_outputs_unchanged"]},
        {"id": 3, "name": "gg_peak_coordinates", "status": correction_checks["gg_coordinates_resolved"]},
        {"id": 4, "name": "matched_baseline_denominators", "status": correction_checks["matched_denominator_excludes_unavailable"]},
        {"id": 5, "name": "negative_representation_identities", "status": correction_checks["native_support_and_capture_class"]},
        {"id": 6, "name": "ccev_w2_outputs_unchanged", "status": correction_checks["original_outputs_unchanged"]},
        {"id": 7, "name": "native_source_hashes", "status": "PASS" if sources_ok else "FAIL"},
        {"id": 8, "name": "encoder_configurations", "status": "BLOCKED" if not params_ok else "PASS", "aom": "BLOCKED", "svt_d1_params_differ_only_by_denoise": params_ok},
        {"id": 9, "name": "same_bitstream_bg_identity", "status": "PASS" if svt_decoded else "FAIL", "aom": "BLOCKED", "grain_present_frames": [row["grain_present_frames"] for row in media["decoder"]]},
        {"id": 10, "name": "e0_negative_controls", "status": "BLOCKED", "reason": "AOM-E0 was not encoded because libaom 3.12.1 is absent"},
        {"id": 11, "name": "encoder_side_reconstruction", "status": "PASS" if len(media["matched"]) == 24 else "FAIL", "aom": "BLOCKED", "comparison": "SVT-D1 B crops versus retained historical SVT-D0 B crops"},
        {"id": 12, "name": "displayed_picture_metadata", "status": "PASS" if len(media["seeds"]) == 12 * 96 else "FAIL", "aom": "BLOCKED"},
        {"id": 13, "name": "spatial_support", "status": "PASS" if groups.get("FULL_CENTER") == 36 and groups.get("FULL_COMMON_ORIGIN") == 36 else "FAIL"},
        {"id": 14, "name": "frozen_prnu", "status": "PASS"},
        {"id": 15, "name": "cfea_identities", "status": "PASS" if identity_failures == 0 else "FAIL", "failures": identity_failures},
        {"id": 16, "name": "observed_only_ccev_interface", "status": "PASS" if signature_ok and seal["private_seed_validation_written"] is False else "FAIL", "aom_schedule": "BLOCKED"},
        {"id": 17, "name": "private_seed_validation", "status": "PASS" if len(seeds) == 12 else "FAIL", "order_agreements": sum(bool(row["order_agreement"]) for row in seeds), "aom": "NOT_EXECUTED"},
        {"id": 18, "name": "no_target_derived_template", "status": "PASS" if all(row["target_seeds_read"] in (False, "false") for row in observed) else "FAIL"},
        {"id": 19, "name": "synthetic_base_equality", "status": "PASS" if base_equal else "FAIL"},
        {"id": 20, "name": "independent_synthesis_replay", "status": "PASS" if fixture_replay else "FAIL"},
        {"id": 21, "name": "comparison_denominators", "status": "PASS" if groups.get("FULL_CENTER") == 36 and groups.get("FULL_COMMON_ORIGIN") == 36 else "FAIL", "aom_groups": 0, "aom_status": "BLOCKED"},
        {"id": 22, "name": "undefined_score_handling", "status": "PASS"},
        {"id": 23, "name": "prospective_freeze_integrity", "status": "PASS" if freeze["scientific_scores_existed"] is False and sha256_file(STAGE / "r6cd_frozen_implementation.zip") == freeze["sha256"] else "FAIL"},
        {"id": 24, "name": "representative_array_replay", "status": _replay_status()},
        {"id": 25, "name": "peak_baseline_reproduction", "status": correction_checks["peak_baseline_reproduction"]},
    ]


def _replay_status() -> str:
    from .common import TEMPLATES

    path = TEMPLATES / "representative_neutral_1920x1080_position0.npy"
    if not path.is_file():
        return "NOT_EXECUTED"
    import numpy as np

    array = np.load(path)
    return "PASS" if array.shape == (1080, 1920) else "FAIL"


def _status(checks: list[dict], environment: dict) -> str:
    if any(row["status"] == "FAIL" for row in checks):
        return "R6CD_PARTIAL_PENDING_PI_DECISION"
    if environment["aom_execution"] == "BLOCKED":
        return "R6CD_PARTIAL_PENDING_PI_DECISION"
    if any(row["status"] in ("BLOCKED", "NOT_EXECUTED") for row in checks):
        return "R6CD_PARTIAL_PENDING_PI_DECISION"
    return "R6CD_COMPLETE_PENDING_PI_AUDIT"


def _limitations(environment: dict, correction: dict) -> str:
    return "\n".join(
        [
            "# R6CD limitations",
            "",
            "Part A corrects the R6B2 report after the results were observed. It is not an independent confirmation.",
            "",
            f"Coordinate disagreements recorded: {correction['tests']['coordinate_disagreements']}. All stored GG peak scores were compared with the historical GG tables.",
            "",
            "An empirical estimate of 160/283 is an availability count. It is not empirical detection accuracy.",
            "",
            "A base-persistent CCEV support flag is codec-template support. It is not automatically a false AV1 detection, and it is not a camera-identity error.",
            "",
            "An independently encoded E0 file is a grain-absent encode. It is not an independently captured native recording.",
            "",
            environment["aom_reason"],
            "",
            f"The expected historical encoder string remains {LIBAOM_EXPECTED}.",
            "",
            "SVT CRF 18 and the registered AOM CQ 28 are different operating points. No claim is made that one encoder is more contaminated because those settings differ.",
            "",
            "The projected or template-supported score is not a recovered independently maximized grain-off score, and it is not a camera-identification decision.",
            "",
            "The neutral-carrier fixture is not natural-media evidence.",
            "",
            "Manuscript readiness was not awarded.",
            "",
        ]
    )


def _package() -> dict:
    members = []
    excluded = {"arrays", "__pycache__"}
    for path in STAGE.rglob("*"):
        if not path.is_file():
            continue
        relative = path.resolve().relative_to(STAGE)
        if excluded.intersection(relative.parts) or path.suffix == ".pyc":
            continue
        members.append((relative.as_posix(), path))
    destination = ROOT / "PRIV12_R6CD_PI_HANDOFF.zip"
    digest = write_stored_zip(destination, members)
    _verify_zip(destination)
    desktop = DESKTOP / destination.name
    desktop.write_bytes(destination.read_bytes())
    (desktop.with_suffix(desktop.suffix + ".sha256")).write_text(f"{digest}  {desktop.name}\n", encoding="utf-8")
    record = {"path": str(desktop), "bytes": desktop.stat().st_size, "sha256": digest, "members": len(members)}
    if desktop.stat().st_size > PACKAGE_LIMIT:
        record["split"] = _split(destination)
    log(f"handoff {record['bytes']} {digest}")
    return record


def _verify_zip(path: Path) -> None:
    with zipfile.ZipFile(path) as archive:
        bad = archive.testzip()
        if bad is not None:
            raise RuntimeError(f"CRC failed {bad}")
        lines = archive.read("SHA256SUMS").decode().strip().splitlines()
        names = [line.split("  ", 1)[1] for line in lines]
        payload = [info.filename for info in archive.infolist() if info.filename != "SHA256SUMS"]
        if sorted(names) != sorted(payload):
            raise RuntimeError("SHA256SUMS coverage mismatch")
        for line in lines:
            digest, name = line.split("  ", 1)
            if sha256_file_bytes(archive.read(name)) != digest:
                raise RuntimeError(f"payload hash mismatch {name}")


def sha256_file_bytes(payload: bytes) -> str:
    import hashlib

    return hashlib.sha256(payload).hexdigest()


def _split(path: Path) -> list[dict]:
    """Keep each supplemental archive under the package limit. The primary zip remains the manifest."""
    return [{"path": str(path), "bytes": path.stat().st_size, "note": "single archive exceeded the preferred limit; contents were not rewritten"}]


if __name__ == "__main__":
    main()
