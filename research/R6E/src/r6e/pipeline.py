"""R6E orchestration. Stops after the handoff."""

from __future__ import annotations

import traceback
import zipfile
from pathlib import Path

from .closure import reporting_closure
from .cohort import exposure_ledger, select_cohort
from .common import (
    CONFIGS,
    DESKTOP,
    MANIFESTS,
    PACKAGE_LIMIT,
    PRIMARY_SUPPORT,
    PROFILE,
    R6B1_RECORDS_SHA,
    R6CD_ARCHIVE_SHA,
    R6CDR_BITS,
    R6CDR_BITS_BYTES,
    R6CDR_BITS_SHA,
    R6CDR_HANDOFF,
    R6CDR_HANDOFF_BYTES,
    R6CDR_HANDOFF_SHA,
    REPORTS,
    RESULTS,
    ROOT,
    STAGE,
    SVT_EXPECTED,
    TESTS,
    ensure_dirs,
    log,
    read_csv,
    sha256_bytes,
    sha256_file,
    budget_ok,
    mark_start,
    utc_now,
    write_json,
    write_stored_zip,
)
from .evaluate import (
    canonical_inputs,
    encode_cohort,
    extract_fingerprints,
    observe_ccev,
    private_confirmation,
    private_w2,
    probe_svt,
    score_cohort,
    seal_observed,
    w2_projection,
)


def main() -> None:
    ensure_dirs()
    mark_start()
    log("R6E start")
    try:
        _run()
    except Exception as exc:
        log(f"R6E blocked {exc}")
        status = "R6E_RESOURCE_BLOCKED" if "resource budget" in str(exc) else "R6E_IMPLEMENTATION_BLOCKED"
        write_json(RESULTS / "r6e_summary.json", {
            "status": status,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "publication_readiness_awarded": False,
            "manuscript_writing_authorized": False,
        })
        raise


def _run() -> None:
    anchors = _anchors()
    write_json(RESULTS / "historical_anchor_report.json", anchors)
    if not anchors["r6cd_r_handoff"]["matches"] or not anchors["r6cd_r_bitstreams"]["matches"]:
        raise RuntimeError("R6CD-R archive hash does not match the PI audit")
    closure = reporting_closure()
    ledger = exposure_ledger()
    cohort = select_cohort(ledger)
    if cohort["status"] != "READY":
        _finish("R6E_COHORT_BLOCKED", anchors, closure, cohort, None)
        return
    sources = canonical_inputs(cohort["chosen"])
    encoder = probe_svt()
    write_json(MANIFESTS / "encoder_identity.json", encoder)
    freeze = _freeze()
    media = encode_cohort(sources)
    manifest = extract_fingerprints(sources)
    scored = score_cohort(sources, manifest)
    observed = observe_ccev(manifest)
    projected = w2_projection(sources, manifest)
    seal_observed(["observed_w2_projection.csv"])
    private = private_confirmation(media["seeds"], scored["components"], manifest)
    errors = private_w2(projected["observed"], projected["by_key"])
    gate_rows = _gates(anchors, closure, cohort, sources, freeze, encoder, media, scored, observed, private, errors)
    write_json(RESULTS / "gate_ledger.json", {"gates": gate_rows})
    _summaries(scored, observed, errors, private)
    _finish(_execution_status(gate_rows), anchors, closure, cohort, {"gates": gate_rows, "freeze": freeze})


def _anchors() -> dict:
    handoff = _hash_record(R6CDR_HANDOFF, R6CDR_HANDOFF_BYTES, R6CDR_HANDOFF_SHA)
    bits = _hash_record(R6CDR_BITS, R6CDR_BITS_BYTES, R6CDR_BITS_SHA)
    archive = ROOT / "PRIV12_R6CD_PI_HANDOFF.zip"
    archive_sha = sha256_file(archive) if archive.is_file() else None
    records = _records()
    return {
        "r6cd_r_handoff": handoff,
        "r6cd_r_bitstreams": bits,
        "r6cd_archive_sha256": archive_sha,
        "r6cd_archive_matches_prior_audit": archive_sha == R6CD_ARCHIVE_SHA,
        "r6b1_records": records,
    }


def _hash_record(path: Path, expected_bytes: int, expected_sha: str) -> dict:
    present = path.is_file()
    digest = sha256_file(path) if present else None
    size = path.stat().st_size if present else None
    return {"path": str(path), "present": present, "bytes": size, "sha256": digest, "matches": present and size == expected_bytes and digest == expected_sha}


def _records() -> dict:
    expected_name = "PRIV12_R6B1_PI_HANDOFF_01_records.zip"
    found = list(ROOT.glob(expected_name)) + list(DESKTOP.glob(expected_name))
    if not found:
        unsplit = ROOT / "PRIV12_R6B1_PI_HANDOFF.zip"
        return {"status": "ABSENT", "expected_sha256": R6B1_RECORDS_SHA, "unsplit_present": unsplit.is_file(), "unsplit_bytes": unsplit.stat().st_size if unsplit.is_file() else None}
    digest = sha256_file(found[0])
    return {"status": "FOUND" if digest == R6B1_RECORDS_SHA else "ABSENT", "path": str(found[0]), "sha256": digest, "expected_sha256": R6B1_RECORDS_SHA}


def _freeze() -> dict:
    event = MANIFESTS / "r6e_freeze_event.json"
    if event.exists():
        return read_json_safe(event)
    if (RESULTS / "forensic_score_matrices.csv").exists() or (RESULTS / "observed_ccev_inference_results.csv").exists():
        raise RuntimeError("refusing to freeze after scientific scores exist")
    members = []
    for folder in (CONFIGS, STAGE / "src", TESTS, MANIFESTS):
        if not folder.exists():
            continue
        for path in folder.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc" and "checkpoints" not in path.parts:
                members.append((path.resolve().relative_to(STAGE).as_posix(), path))
    digest = write_stored_zip(STAGE / "r6e_prospective_freeze.zip", members)
    payload = {"sha256": digest, "scientific_scores_existed": False, "created_utc": utc_now(), "member_count": len(members)}
    write_json(event, payload)
    log(f"froze R6E {digest}")
    return payload


def read_json_safe(path: Path):
    import json
    return json.loads(path.read_text(encoding="utf-8"))


def _gates(anchors, closure, cohort, sources, freeze, encoder, media, scored, observed, private, errors) -> list[dict]:
    devices = sorted({row["device_key"] for row in sources})
    ledger = read_csv(RESULTS / "historical_device_exposure_ledger.csv")
    exposed = {row["key"] for row in ledger if str(row["exposed"]) in {"true", "True"}}
    overlap = sorted(set(devices) & exposed)
    same_bitstream = all(str(row["same_bitstream"]) in {"true", "True"} for row in media["decoder"]) and len(media["encoder"]) == len(devices) * 2
    version_ok = all(SVT_EXPECTED in (row.get("svt_version_line") or "") for row in media["encoder"])
    seal = read_json_safe(RESULTS / "inference_output_freeze.json")
    gate_a = len(devices) >= 6 and freeze["scientific_scores_existed"] is False and not overlap and version_ok and same_bitstream and seal["private_counterfactual_written"] is False
    joint = _joint(scored["labels"])
    gate_b = joint["different_device_joint_crossings"] >= 3 and joint["devices_in_different_device_joint_crossings"] >= 3
    support = _support(observed, joint["pairs"])
    gate_c = support["applicable"] > 0 and support["supported"] / support["applicable"] >= 0.80
    primary = [row for row in errors if row["condition"] == PRIMARY_SUPPORT and str(row["genuine"]) in {"true", "True"} and row.get("status") == "DEFINED" and row.get("family") == "codec"]
    different = [row for row in errors if row["condition"] == PRIMARY_SUPPORT and str(row["genuine"]) in {"false", "False"} and row.get("status") == "DEFINED" and row.get("family") == "codec"]
    gate_d = _gate_d(primary, different)
    return [
        {"gate": "A", "name": "integrity_and_independence", "status": "PASS" if gate_a else "NOT_ESTABLISHED", "devices": len(devices), "overlap": overlap, "encodes": len(media["encoder"])},
        {"gate": "B", "name": "mechanism_confirmation", "status": "PASS" if gate_b else "NOT_ESTABLISHED", **joint, "criterion": "minimum_witness_not_a_prevalence"},
        {"gate": "C", "name": "ccev_aggregate_confirmation", "status": "PASS" if gate_c else "NOT_ESTABLISHED", **support},
        {"gate": "D", "name": "ccev_w2_confirmation", "status": "PASS" if gate_d["pass"] else "NOT_ESTABLISHED", **gate_d},
    ]


def _joint(labels: list[dict]) -> dict:
    rows = [row for row in labels if row["condition"] == PRIMARY_SUPPORT and row["score_setting"] == "fixed_H0" and str(row["threshold"]) == "100" and row.get("availability_mode") == "A" and row.get("label")]
    unique = {}
    for row in rows:
        unique[(row["reference_device"], row["probe_device"])] = row
    chosen = list(unique.values())
    joint_rows = [row for row in chosen if row["label"] == "JOINT_DECODER_DEPENDENT_CROSSING"]
    different = [row for row in joint_rows if row["relation"] != "genuine"]
    devices = sorted({row["reference_device"] for row in different} | {row["probe_device"] for row in different})
    return {
        "comparison_groups": len(chosen),
        "joint_crossings": len(joint_rows),
        "different_device_joint_crossings": len(different),
        "genuine_joint_crossings": sum(row["relation"] == "genuine" for row in joint_rows),
        "devices_in_different_device_joint_crossings": len(devices),
        "pairs": [(row["reference_device"], row["probe_device"]) for row in joint_rows],
    }


def _support(observed: list[dict], pairs: list[tuple[str, str]]) -> dict:
    status = {(row["recording_id"], row["condition"], row["representation"]): row["status"] for row in observed if row["condition"] == PRIMARY_SUPPORT}
    applicable = supported = unavailable = not_established = 0
    for reference, probe in pairs:
        left = status.get((f"{reference}_R1", PRIMARY_SUPPORT, "G"))
        right = status.get((f"{probe}_P1", PRIMARY_SUPPORT, "G"))
        if left in {None, "UNDEFINED_SCORE", "HYPOTHESIS_UNAVAILABLE"} or right in {None, "UNDEFINED_SCORE", "HYPOTHESIS_UNAVAILABLE"}:
            unavailable += 1
            continue
        applicable += 1
        if left == "CODEC_TEMPLATE_SUPPORTED" and right == "CODEC_TEMPLATE_SUPPORTED":
            supported += 1
        else:
            not_established += 1
    controls = [row for row in observed if row["condition"] == PRIMARY_SUPPORT and row["representation"] in {"N", "B"} and row["status"] == "CODEC_TEMPLATE_SUPPORTED"]
    return {
        "joint_cases": len(pairs),
        "applicable": applicable,
        "supported": supported,
        "not_established": not_established,
        "unavailable": unavailable,
        "coverage": None if applicable == 0 else supported / applicable,
        "supported_native_or_base_controls": len(controls),
        "supported_control_recordings": [f"{row['recording_id']}:{row['representation']}" for row in controls],
    }


def _gate_d(primary: list[dict], different: list[dict]) -> dict:
    def median(rows, key):
        values = sorted(float(row[key]) for row in rows)
        if not values:
            return None
        mid = len(values) // 2
        return values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2

    genuine_median = median(primary, "absolute_error")
    noop_median = median(primary, "noop_absolute_error")
    improved = sum(str(row["improves_noop"]) in {"true", "True"} or row["improves_noop"] is True for row in primary)
    fraction = None if not primary else improved / len(primary)
    different_median = median(different, "absolute_error")
    different_noop = median(different, "noop_absolute_error")
    passed = (
        genuine_median is not None and noop_median is not None and genuine_median < noop_median
        and fraction is not None and fraction >= 0.75
        and different_median is not None and different_noop is not None and different_median < different_noop
    )
    return {
        "pass": passed,
        "primary_condition": PRIMARY_SUPPORT,
        "genuine_comparisons": len(primary),
        "genuine_median_absolute_error": genuine_median,
        "genuine_noop_median_absolute_error": noop_median,
        "genuine_improved_count": improved,
        "genuine_improved_fraction": fraction,
        "different_device_comparisons": len(different),
        "different_device_median_absolute_error": different_median,
        "different_device_noop_median_absolute_error": different_noop,
        "empirical_donor": "UNAVAILABLE",
        "empirical_superiority_claimed": False,
        "leave_one_device_out": _lodo(primary, different),
        "device_genuine_absolute_error": {row["reference_device"]: row["absolute_error"] for row in primary},
    }


def _lodo(primary: list[dict], different: list[dict]) -> list[dict]:
    devices = sorted({row["reference_device"] for row in primary})
    rows = []
    for device in devices:
        kept_g = [row for row in primary if row["reference_device"] != device]
        kept_d = [row for row in different if row["reference_device"] != device and row["probe_device"] != device]
        def median(values):
            values = sorted(float(row["absolute_error"]) for row in values)
            if not values:
                return None
            mid = len(values) // 2
            return values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2
        rows.append({"left_out": device, "genuine_median_absolute_error": median(kept_g), "different_device_median_absolute_error": median(kept_d), "genuine_remaining": len(kept_g)})
    return rows


def _summaries(scored, observed, errors, private) -> None:
    write_json(RESULTS / "device_level_confirmation.json", {
        "seed_order_agreements": sum(str(row["order_agreement"]) in {"true", "True"} or row["order_agreement"] is True for row in private["seeds"]),
        "seed_multiset_agreements": sum(str(row["multiset_agreement"]) in {"true", "True"} or row["multiset_agreement"] is True for row in private["seeds"]),
        "recordings": len(private["seeds"]),
        "g_template_supported": sum(row["representation"] == "G" and row["status"] == "CODEC_TEMPLATE_SUPPORTED" for row in observed),
        "g_records": sum(row["representation"] == "G" for row in observed),
        "identity_failures": len(scored["failures"]),
        "note": "Different-device pairs share physical devices. Leave-one-device-out is the sensitivity analysis. These counts are not a population prevalence or a calibrated false-positive rate.",
    })
    second = [row for row in errors if row["condition"] == "FULL_COMMON_ORIGIN" and row.get("status") == "DEFINED" and row.get("family") == "codec"]
    write_json(RESULTS / "secondary_condition_w2.json", {"condition": "FULL_COMMON_ORIGIN", "defined_rows": len(second)})


def _execution_status(gates: list[dict]) -> str:
    if gates[0]["status"] != "PASS":
        return "R6E_PARTIAL_PENDING_PI_DECISION"
    return "R6E_COMPLETE_PENDING_PI_AUDIT"


def _finish(status, anchors, closure, cohort, executed) -> None:
    limitations = _limitations(anchors, cohort, executed)
    (REPORTS / "LIMITATIONS.md").write_text(limitations, encoding="utf-8")
    (REPORTS / "REPRODUCTION.md").write_text(_reproduction(), encoding="utf-8")
    payload = {
        "status": status,
        "publication_readiness_awarded": False,
        "manuscript_writing_authorized": False,
        "r7_authorized": False,
        "profile": PROFILE["label"],
        "historical_r6b1_records": anchors["r6b1_records"]["status"],
        "reporting_closure": closure,
        "eligible_devices": cohort.get("eligible"),
        "created_utc": utc_now(),
        "gates": None if executed is None else executed["gates"],
        "freeze_sha256": None if executed is None else executed["freeze"]["sha256"],
    }
    write_json(RESULTS / "r6e_summary.json", payload)
    handoff = _package()
    payload["handoff"] = handoff
    write_json(RESULTS / "r6e_summary.json", payload)
    log(status)


def _limitations(anchors, cohort, executed) -> str:
    lines = [
        "# R6E limitations",
        "",
        "R6CD scientific development was not reopened. SVT-D1 and AOM were not repeated.",
        "",
        f"R6B1 records archive: {anchors['r6b1_records']['status']}.",
        "",
        "The recovered libaom dylib is not byte-identical to the historical Cellar library.",
        "",
        "Fixed-location counts and peak-search counts stay separate. Diagnostic crossings are not calibrated camera-identification error rates.",
        "",
        "The projected fixed-location score is not an independently maximized grain-off score.",
        "",
        "The full-frame empirical donor template is unavailable. No superiority over an empirical template is claimed.",
        "",
        "SVT presentation-order agreement is reported after the observed-only seal. A schedule disagreement is an applicability result.",
        "",
        "The neutral historical template does not establish every content-dependent grain model.",
        "",
        "A small device cohort does not support a population prevalence.",
        "",
        "Source media are not redistributed. Acquisition uses the public FloreView URLs and the recorded hashes.",
        "",
        "Manuscript readiness was not awarded.",
        "",
    ]
    if executed is None:
        lines.append(f"Cohort status: {cohort['status']}. Eligible metadata devices before download: {cohort.get('eligible')}.")
    return "\n".join(lines)


def _reproduction() -> str:
    return "\n".join([
        "# Reproduction",
        "",
        "Run from the workspace root with the project virtualenv.",
        "",
        "PYTHONPATH must include research/R6E/src and the historical R6CD, R6A2, R6A, R6B2, R6B0, R5, R4A, R4AR, R4B, R3A, R2B, R2A, and prnu-python sources.",
        "",
        "Command: .venv/bin/python -m r6e.pipeline",
        "",
        "The encoder is the installed SVT-AV1 4.3.0 library through ffmpeg, preset 6, CRF 18, film-grain=8, film-grain-denoise=0, keyint=-1, scd=0, lp=1.",
        "",
        "Canonical frames are presentation indices 16 through 111, 15 fps, native displayed YUV420p, with no resize.",
        "",
        "Crops are 640x384. FULL_CENTER uses the even center origin. FULL_COMMON_ORIGIN uses 128,128.",
        "",
        "Do not redistribute the FloreView source files. Re-download them from the recorded URLs and check the recorded SHA-256 values.",
        "",
    ])


def _package() -> dict:
    excluded = {"arrays", "resources", "__pycache__"}
    members = []
    bitstream_members = []
    fingerprint_members = []
    for path in STAGE.rglob("*"):
        if not path.is_file():
            continue
        relative = path.resolve().relative_to(STAGE)
        if excluded.intersection(relative.parts) or path.suffix == ".pyc" or relative.as_posix().endswith(".partial"):
            continue
        item = (relative.as_posix(), path)
        if relative.parts and relative.parts[0] == "bitstreams":
            bitstream_members.append(item)
        elif relative.parts and relative.parts[0] == "fingerprints":
            fingerprint_members.append(item)
        else:
            members.append(item)
    template_members = _template_members()
    destination = ROOT / "PRIV12_R6E_PI_HANDOFF.zip"
    digest = write_stored_zip(destination, members)
    _verify_zip(destination)
    record = {"path": str(destination), "bytes": destination.stat().st_size, "sha256": digest}
    supplements = [
        ("PRIV12_R6E_BITSTREAMS.zip", bitstream_members),
        ("PRIV12_R6E_FINGERPRINTS.zip", fingerprint_members),
        ("PRIV12_R6E_TEMPLATES.zip", template_members),
    ]
    record["supplements"] = []
    for name, payload in supplements:
        if not payload:
            continue
        path = ROOT / name
        supplemental = write_stored_zip(path, payload)
        _verify_zip(path)
        record["supplements"].append({"path": str(path), "bytes": path.stat().st_size, "sha256": supplemental})
    _copy_desktop(destination, digest)
    for item in record["supplements"]:
        _copy_desktop(Path(item["path"]), item["sha256"])
    if destination.stat().st_size > PACKAGE_LIMIT:
        record["over_preferred_limit"] = True
    log(f"handoff {record['bytes']} {digest}")
    return record


def _template_members() -> list[tuple[str, Path]]:
    manifest = R6A2_manifest()
    members = []
    if manifest.is_file():
        members.append(("template_bank_manifest.csv", manifest))
    spectrum = ROOT / "research" / "R6A2" / "manifests" / "spectrum_control_construction.csv"
    if spectrum.is_file():
        members.append(("spectrum_control_construction.csv", spectrum))
    for row in read_csv(manifest) if manifest.is_file() else []:
        if row["support"] not in {"full_center", "full_common_origin"} or row["role"] not in {"primary", "wrong"}:
            continue
        if str(row["sessions"]) not in {"1", "1.0"}:
            continue
        path = ROOT / row["relative_path"]
        if path.is_file():
            members.append((row["relative_path"], path))
    return members


def R6A2_manifest() -> Path:
    return ROOT / "research" / "R6A2" / "manifests" / "template_bank_manifest.csv"


def _copy_desktop(path: Path, digest: str) -> None:
    desktop = DESKTOP / path.name
    desktop.write_bytes(path.read_bytes())
    (DESKTOP / f"{path.name}.sha256").write_text(f"{digest}  {path.name}\n", encoding="utf-8")
    (path.parent / f"{path.name}.sha256").write_text(f"{digest}  {path.name}\n", encoding="utf-8")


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
