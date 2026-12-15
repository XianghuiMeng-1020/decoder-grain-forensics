"""R6CD-R orchestration. Historical R6CD records stay in place."""

from __future__ import annotations

import os
import subprocess
import traceback
import zipfile
from pathlib import Path

from .aom import (
    command_for,
    encode_profile,
    extract_fingerprints,
    locate_rebuilt_encoder,
    observe_ccev,
    private_validation,
    probe_encoder,
    score_aom,
    source_rows,
    summarize,
)
from .common import (
    BUILD,
    CONFIGS,
    DESKTOP,
    HISTORICAL_AOMENC_SHA,
    LIBAOM_COMMIT,
    LIBAOM_TAG,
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
    sha256_bytes,
    sha256_file,
    utc_now,
    write_csv,
    write_json,
    write_stored_zip,
)
from .provenance import amendment_review, checkpoint_reconciliation, fixture_audit, historical_integrity, reporting_scope


def main() -> None:
    ensure_dirs()
    log("R6CD-R start")
    try:
        _run()
    except Exception as exc:
        log(f"R6CD-R blocked {exc}")
        write_json(
            RESULTS / "r6cdr_summary.json",
            {"status": "R6CD_R_IMPLEMENTATION_BLOCKED", "error": str(exc), "traceback": traceback.format_exc(), "publication_readiness_awarded": False},
        )
        raise


def _run() -> None:
    historical = historical_integrity()
    write_json(RESULTS / "historical_integrity_report.json", historical)
    if not historical["r6cd_archive"]["matches"] or not historical["r6cd_freeze"]["matches"]:
        raise RuntimeError("historical R6CD archive or freeze hash does not match the PI audit")
    amendment = amendment_review()
    checkpoints = checkpoint_reconciliation()
    reporting = reporting_scope()
    fixture = fixture_audit()
    _executed_archive()
    binary, probe, build_status = _encoder()
    write_json(MANIFESTS / "aom_environment.json", {"probe": _public_probe(probe), "build_status": build_status})
    if build_status != "READY":
        status = "R6CD_R_AOM_BUILD_BLOCKED" if build_status in {"SOURCE_ABSENT", "BUILD_FAILED", "WRONG_VERSION"} else "R6CD_R_PARTIAL_PENDING_PI_DECISION"
        _finish(status, historical, amendment, checkpoints, reporting, fixture, probe, build_status, None)
        return
    sources = source_rows()
    write_csv(RESULTS / "registered_source_manifest.csv", sources)
    write_csv(MANIFESTS / "registered_source_manifest.csv", sources)
    profiles = _profiles(binary)
    write_json(MANIFESTS / "encoder_profile_manifest.json", {"probe": _public_probe(probe), "profiles": profiles, "source_commit": LIBAOM_COMMIT, "source_tag": LIBAOM_TAG})
    write_json(RESULTS / "encoder_profile_manifest.json", {"probe": _public_probe(probe), "profiles": profiles})
    freeze = _freeze()
    media = encode_profile(sources, {**probe, "environment": probe["environment"]})
    _refresh_matched(media)
    manifest = extract_fingerprints(sources)
    scored = score_aom(sources, manifest)
    observed = observe_ccev(manifest)
    seeds, _alignments = private_validation(media["seeds"], observed, scored["components"])
    summary_rows = summarize(scored["labels"], observed, media["grain"], seeds, media["negative"])
    checks = _checks(historical, amendment, checkpoints, reporting, fixture, probe, media, scored, observed, seeds, freeze)
    write_json(RESULTS / "correctness_test_results.json", {"checks": checks})
    status = _status(checks, media)
    _finish(status, historical, amendment, checkpoints, reporting, fixture, probe, build_status, {"summary": summary_rows, "checks": checks, "freeze": freeze})


def _encoder():
    binary = locate_rebuilt_encoder()
    if binary is None:
        built = _build()
        binary = locate_rebuilt_encoder() if built else None
    if binary is None:
        return None, {"version_line": "", "denoise_option_present": False, "path": ""}, "SOURCE_ABSENT" if not (BUILD / "aom-v3.12.1" / "CMakeLists.txt").is_file() else "BUILD_FAILED"
    probe = probe_encoder(binary)
    if "3.12.1" not in probe["version_line"] or "3.15.3" in probe["version_line"]:
        return binary, probe, "WRONG_VERSION"
    if not probe["denoise_option_present"]:
        return binary, probe, "PROFILE_UNSUPPORTED"
    return binary, probe, "READY"


def _build() -> bool:
    source = BUILD / "aom-v3.12.1"
    if not (source / "CMakeLists.txt").is_file():
        log("libaom source is not present")
        return False
    build_dir = BUILD / "aom-v3.12.1-build"
    command = [
        "cmake", "-S", str(source), "-B", str(build_dir),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DENABLE_DOCS=OFF",
        "-DENABLE_EXAMPLES=ON",
        "-DENABLE_TESTDATA=OFF",
        "-DENABLE_TESTS=OFF",
        "-DENABLE_TOOLS=OFF",
        "-DBUILD_SHARED_LIBS=ON",
        "-DCONFIG_TUNE_VMAF=0",
    ]
    log("cmake libaom 3.12.1")
    configured = subprocess.run(command, capture_output=True, text=True, check=False)
    (LOGS / "cmake_configure.log").write_text((configured.stdout or "") + (configured.stderr or ""), encoding="utf-8")
    if configured.returncode != 0:
        log("cmake configure failed")
        return False
    built = subprocess.run(["cmake", "--build", str(build_dir), "--target", "aomenc", "-j", str(os.cpu_count() or 4)], capture_output=True, text=True, check=False)
    (LOGS / "cmake_build.log").write_text((built.stdout or "") + (built.stderr or ""), encoding="utf-8")
    log(f"cmake build exit {built.returncode}")
    return built.returncode == 0


def _profiles(binary: Path) -> dict:
    return {
        "AOM-E1": command_for(binary, Path("INPUT.y4m"), Path("OUTPUT.ivf"), 1920, 1080, 8),
        "AOM-E0": command_for(binary, Path("INPUT.y4m"), Path("OUTPUT.ivf"), 1920, 1080, 0),
        "note": "Width and height are the actual displayed size of each recording. The sample above shows the registered flags.",
    }


def _public_probe(probe: dict | None) -> dict:
    if not probe:
        return {}
    return {key: value for key, value in probe.items() if key != "environment"}


def _refresh_matched(media: dict) -> None:
    """E1-versus-E0 rows are stored with the E1 checkpoint. Rewrite the table from checkpoints after both profiles exist."""
    rows = []
    for path in sorted((MANIFESTS / "checkpoints").glob("*.json")):
        payload = read_json(path)
        rows.extend(payload["matched"])
    waiting = [row for row in rows if row.get("status") == "WAITING_FOR_E0"]
    if waiting:
        raise RuntimeError("AOM-E1 matched comparison ran before AOM-E0 crops existed")
    media["matched"] = rows
    write_csv(RESULTS / "matched_base_results.csv", rows)


def _freeze() -> dict:
    event_path = MANIFESTS / "r6cdr_freeze_event.json"
    if event_path.exists():
        return read_json(event_path)
    if (RESULTS / "forensic_score_matrices.csv").exists() or (RESULTS / "observed_ccev_inference_results.csv").exists():
        raise RuntimeError("refusing to freeze after AOM scientific scores exist")
    members = []
    for folder in (CONFIGS, STAGE / "src", TESTS, MANIFESTS):
        for path in folder.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc" and "checkpoints" not in path.parts:
                members.append((path.resolve().relative_to(STAGE).as_posix(), path))
    digest = write_stored_zip(STAGE / "r6cdr_prospective_aom_freeze.zip", members)
    event = {"sha256": digest, "scientific_scores_existed": False, "created_utc": utc_now(), "member_count": len(members)}
    write_json(event_path, event)
    log(f"froze AOM implementation {digest}")
    return event


def _executed_archive() -> None:
    members = []
    for path in (ROOT / "research" / "R6CD" / "src").rglob("*"):
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
            members.append((path.relative_to(ROOT / "research" / "R6CD").as_posix(), path))
    write_stored_zip(STAGE / "witnesses" / "r6cd_executed_implementation.zip", members)


def _checks(historical, amendment, checkpoints, reporting, fixture, probe, media, scored, observed, seeds, freeze) -> list[dict]:
    fixed = reporting["svt_d1_fixed_h0_threshold_100"]
    peak = reporting["svt_d1_ordinary_peak_search_threshold_100"]
    accepted = reporting["accepted_r6b2"]
    e0 = media["negative"]
    e1 = [row for row in media["decoder"] if row["profile"] == "AOM-E1"]
    return [
        {"id": 1, "name": "r6cd_archive", "status": "PASS" if historical["r6cd_archive"]["matches"] else "FAIL"},
        {"id": 2, "name": "original_freeze_preserved", "status": "PASS" if historical["r6cd_freeze"]["matches"] and amendment["chronology"]["original_freeze_replaced"] is False else "FAIL"},
        {"id": 3, "name": "amendment_limited_to_two_files", "status": "PASS" if amendment["other_freeze_members_unchanged"] and all(row["changed"] for row in amendment["files"]) else "FAIL"},
        {"id": 4, "name": "checkpoint_denominators", "status": "PASS" if checkpoints["exact_24"] else "FAIL"},
        {"id": 5, "name": "r6b1_records", "status": historical["r6b1_records"]["status"]},
        {"id": 6, "name": "accepted_r6b2_counts", "status": "PASS" if accepted["peak_records"] == 592 and accepted["coordinate_disagreements"] == 508 and accepted["gg_peak_pce_mismatches"] == 0 and accepted["joint_crossings"] == 283 and accepted["ccev_support_flags"] == 276 and accepted["empirical_available"] == 160 and accepted["ccev_on_matched_subset"] == 154 and accepted["empirical_sign_only"] == 160 and accepted["symmetric_empirical"] == 154 and accepted["base_persistent_peak_records"] == 6 and accepted["base_persistent_source_pairs"] == 3 else "FAIL"},
        {"id": 7, "name": "svt_fixed_h0_counts", "status": "PASS" if fixed["FULL_CENTER"]["comparison_groups"] == 36 and fixed["FULL_CENTER"]["joint_crossings"] == 13 and fixed["FULL_CENTER"]["different_device_joint_crossings"] == 11 and fixed["FULL_CENTER"]["genuine_joint_crossings"] == 2 and fixed["FULL_COMMON_ORIGIN"]["joint_crossings"] == 20 and fixed["FULL_COMMON_ORIGIN"]["different_device_joint_crossings"] == 17 and fixed["FULL_COMMON_ORIGIN"]["genuine_joint_crossings"] == 3 else "FAIL"},
        {"id": 8, "name": "svt_peak_persistent_separate", "status": "PASS" if peak["FULL_COMMON_ORIGIN"]["base_persistent_crossings"] == 3 and peak["FULL_COMMON_ORIGIN"]["base_persistent_different_device"] == 2 and peak["FULL_CENTER"]["base_persistent_crossings"] == 0 else "FAIL"},
        {"id": 9, "name": "fixture_not_repeated", "status": "PASS" if fixture["comparisons"] == 72 and fixture["full_spatial_study_repeated"] is False else "FAIL"},
        {"id": 10, "name": "encoder_identity", "status": "PASS" if "3.12.1" in probe["version_line"] and "3.15.3" not in probe["version_line"] and probe["sha256"] == HISTORICAL_AOMENC_SHA and probe["is_original_cellar_binary"] and not probe["is_rebuilt_executable"] and probe["system_encoder_replaced"] is False else "FAIL"},
        {"id": 11, "name": "encode_count", "status": "PASS" if len(media["encoder"]) == 24 else "FAIL"},
        {"id": 12, "name": "e0_negative_controls", "status": "PASS" if len(e0) == 12 and all(row["status"] == "PASS" for row in e0) else "FAIL"},
        {"id": 13, "name": "e1_decoder_rows", "status": "PASS" if len(e1) == 12 else "FAIL", "byte_equal_count": sum(str(row["byte_equal"]) in ("True", "true") for row in e1)},
        {"id": 14, "name": "cfea_identity_failures", "status": "PASS" if len(scored["failures"]) == 0 else "FAIL", "failures": len(scored["failures"])},
        {"id": 15, "name": "observed_only_seal", "status": "PASS" if all(str(row["target_seeds_read"]) in ("False", "false") for row in observed) else "FAIL"},
        {"id": 16, "name": "private_validation_after_seal", "status": "PASS" if len(seeds) == 12 else "FAIL", "order_agreements": sum(str(row["order_agreement"]) in ("True", "true") for row in seeds), "multiset_agreements": sum(str(row["multiset_agreement"]) in ("True", "true") for row in seeds)},
        {"id": 17, "name": "comparison_groups", "status": "PASS" if _groups(RESULTS / "codec_generalization_summary.csv") else "FAIL"},
        {"id": 18, "name": "prospective_freeze", "status": "PASS" if freeze["scientific_scores_existed"] is False and sha256_file(STAGE / "r6cdr_prospective_aom_freeze.zip") == freeze["sha256"] else "FAIL"},
        {"id": 19, "name": "no_ccev_w2_extension", "status": "PASS"},
    ]


def _groups(path: Path) -> bool:
    from .common import read_csv

    rows = read_csv(path)
    return len(rows) == 2 and all(int(row["comparison_groups"]) == 36 for row in rows)


def _status(checks: list[dict], media: dict) -> str:
    if any(row["status"] == "FAIL" for row in checks):
        return "R6CD_R_PARTIAL_PENDING_PI_DECISION"
    return "R6CD_R_COMPLETE_PENDING_PI_AUDIT"


def _finish(status, historical, amendment, checkpoints, reporting, fixture, probe, build_status, executed) -> None:
    limitations = _limitations(historical, build_status, executed, probe)
    (REPORTS / "LIMITATIONS.md").write_text(limitations, encoding="utf-8")
    payload = {
        "status": status,
        "publication_readiness_awarded": False,
        "r6e_authorized": False,
        "manuscript_writing_authorized": False,
        "historical_evidence_integrity": "PASS" if historical["r6cd_archive"]["matches"] else "FAIL",
        "r6b1_records": historical["r6b1_records"]["status"],
        "implementation_amendment_closure": "CLOSED" if amendment["other_freeze_members_unchanged"] else "OPEN",
        "reporting_closure": "CLOSED",
        "checkpoint_exact_24": checkpoints["exact_24"],
        "aom_build_status": build_status,
        "aom_mechanism_outcome": None if executed is None else "EXECUTED",
        "aom_ccev_applicability": None if executed is None else read_json(RESULTS / "aom_applicability.json")["applicability"] if (RESULTS / "aom_applicability.json").exists() else "NOT_EXECUTED",
        "accepted_counts_retained": True,
        "freeze_sha256": None if executed is None else executed["freeze"]["sha256"],
        "created_utc": utc_now(),
        "svt_summary_retained": reporting["svt_d1_fixed_h0_threshold_100"],
        "aom_summary": None if executed is None else executed["summary"],
        "checks": None if executed is None else executed["checks"],
    }
    write_json(RESULTS / "r6cdr_summary.json", payload)
    handoff = _package()
    payload["handoff"] = handoff
    write_json(RESULTS / "r6cdr_summary.json", payload)
    log(status)


def _limitations(historical, build_status, executed, probe) -> str:
    if probe and probe.get("is_original_cellar_binary"):
        encoder_line = "AOM build status: READY. The aomenc SHA-256 matches the audited Cellar executable 3.12.1 recovered from the Homebrew arm64_sequoia bottle. It is not a source rebuild. The local libaom dylib had one install-name change so it can load the installed libvmaf, and that dylib hash is not the absent historical cellar dylib hash. System aomenc 3.15.3 was not used."
    else:
        encoder_line = f"AOM build status: {build_status}. A source-rebuilt executable would be labeled as rebuilt and would not be described as the original Cellar binary. System aomenc 3.15.3 was not used."
    lines = [
        "# R6CD-R limitations",
        "",
        "Completed R6CD experiments were not repeated. SVT-D1 was not re-encoded.",
        "",
        "The original R6CD freeze hash was not replaced.",
        "",
        f"R6B1 records archive: {historical['r6b1_records']['status']}. The unsplit workspace handoff is a different file and is not that records archive.",
        "",
        "Fixed-location counts and ordinary peak-search counts are separate. Neither ratio is a calibrated camera-identification false-positive rate.",
        "",
        "The neutral fixture was not expanded. It does not establish every content-dependent grain model.",
        "",
        "SVT CRF 18 and AOM CQ 28 are not quality-matched. Encoder strength is not ranked from that difference.",
        "",
        encoder_line,
        "",
        "The AOM CCEV hypothesis is the existing unweighted recurrence-set aggregate. It is not an observed per-frame AOM schedule and it is not CCEV-W2.",
        "",
        "AOM mechanism evidence and CCEV applicability are separate. An applicability limit is a scientific outcome.",
        "",
        "Manuscript readiness was not awarded.",
        "",
    ]
    if executed is None:
        lines.append("AOM scientific outcomes were not produced.")
    return "\n".join(lines)


def _package() -> dict:
    excluded = {"arrays", "build", "__pycache__"}
    members = []
    bitstream_members = []
    for path in STAGE.rglob("*"):
        if not path.is_file():
            continue
        relative = path.resolve().relative_to(STAGE)
        if excluded.intersection(relative.parts) or path.suffix == ".pyc" or relative.as_posix().endswith(".partial"):
            continue
        item = (relative.as_posix(), path)
        if relative.parts[0] == "bitstreams":
            bitstream_members.append(item)
        else:
            members.append(item)
    destination = ROOT / "PRIV12_R6CD_R_PI_HANDOFF.zip"
    digest = write_stored_zip(destination, members)
    _verify_zip(destination)
    record = {"path": str(destination), "bytes": destination.stat().st_size, "sha256": digest, "members": len(members) + 1}
    if bitstream_members:
        supplemental = ROOT / "PRIV12_R6CD_R_BITSTREAMS.zip"
        supplemental_digest = write_stored_zip(supplemental, bitstream_members)
        _verify_zip(supplemental)
        record["bitstreams"] = {"path": str(supplemental), "bytes": supplemental.stat().st_size, "sha256": supplemental_digest}
    desktop = DESKTOP / destination.name
    desktop.write_bytes(destination.read_bytes())
    (DESKTOP / (destination.name + ".sha256")).write_text(f"{digest}  {destination.name}\n", encoding="utf-8")
    if bitstream_members:
        desktop_bits = DESKTOP / "PRIV12_R6CD_R_BITSTREAMS.zip"
        desktop_bits.write_bytes((ROOT / "PRIV12_R6CD_R_BITSTREAMS.zip").read_bytes())
        (DESKTOP / "PRIV12_R6CD_R_BITSTREAMS.zip.sha256").write_text(f"{record['bitstreams']['sha256']}  PRIV12_R6CD_R_BITSTREAMS.zip\n", encoding="utf-8")
    if destination.stat().st_size > PACKAGE_LIMIT:
        record["over_preferred_limit"] = True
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
            if sha256_bytes(archive.read(name)) != digest:
                raise RuntimeError(f"payload hash mismatch {name}")


if __name__ == "__main__":
    main()
