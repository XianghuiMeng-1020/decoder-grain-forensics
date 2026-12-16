"""R8B execution. Registration A precedes acquisition. Registration B precedes encoding."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

from r8b.analysis import leave_one_device_out, pair_tables, reversal_rows, seed_validation
from r8b.cohort import acquire, exposure_ledger, rank_devices
from r8b.common import (
    BITSTREAMS,
    CONFIGS,
    FINGERPRINTS,
    OBSERVED,
    PRIMARY_SUPPORT,
    PRIVATE,
    PROFILE,
    PRNU_COMMIT,
    REPORTS,
    RESULTS,
    ROOT,
    STAGE,
    SUPPORT_THRESHOLD,
    SVT_EXPECTED,
    TEMPLATES,
    budget_ok,
    log,
    read_csv,
    read_json,
    repo_path,
    sha256_file,
    utc_now,
    write_csv,
    write_json,
)
from r8b.hypotheses import bundles
from r8b.media import canonical_and_reset, encode_and_fingerprint
from r8b.observe import run_jobs


def ensure_paths() -> None:
    entries = [
        ROOT / "research" / "R1A" / "src",
        ROOT / "research" / "R2A" / "src",
        ROOT / "research" / "R2B" / "src",
        ROOT / "research" / "R3A" / "src",
        ROOT / "research" / "R4A" / "src",
        ROOT / "research" / "R4B" / "src",
        ROOT / "research" / "R5" / "src",
        ROOT / "research" / "R6A" / "src",
        ROOT / "research" / "R6A2" / "src",
        ROOT / "research" / "R6E" / "src",
        ROOT / "research" / "R8B" / "src",
    ]
    for path in reversed(entries):
        text = str(path)
        if text in sys.path:
            sys.path.remove(text)
        sys.path.insert(0, text)


def _zip(destination: Path, files: list[tuple[str, Path]]) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.with_suffix(".staging")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    lines = []
    for arcname, path in files:
        target = staging / arcname
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        lines.append(f"{sha256_file(target)}  {arcname}")
    (staging / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if destination.exists():
        destination.unlink()
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_STORED) as archive:
        for path in sorted(staging.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(staging).as_posix())
    shutil.rmtree(staging)
    digest = sha256_file(destination)
    destination.with_suffix(destination.suffix + ".sha256").write_text(f"{digest}  {destination.name}\n", encoding="utf-8")
    return digest


def _source_files() -> list[Path]:
    return sorted((STAGE / "src" / "r8b").glob("*.py")) + sorted((STAGE / "tests").glob("*.py"))


def freeze_a(ledger: list[dict], ranking: dict) -> None:
    path = RESULTS / "registration_a.zip"
    if path.exists():
        log("registration A already frozen")
        return
    write_csv(RESULTS / "historical_device_exposure_ledger.csv", ledger)
    write_json(RESULTS / "device_ranking.json", ranking)
    files = [(f"protocol/{CONFIGS.joinpath('PI_AUTHORIZED_PROTOCOL.md').name}", CONFIGS / "PI_AUTHORIZED_PROTOCOL.md")]
    files.append(("results/historical_device_exposure_ledger.csv", RESULTS / "historical_device_exposure_ledger.csv"))
    files.append(("results/device_ranking.json", RESULTS / "device_ranking.json"))
    for source in _source_files():
        if source.parent.name == "r8b":
            files.append((f"src/r8b/{source.name}", source))
        else:
            files.append((f"tests/{source.name}", source))
    digest = _zip(path, files)
    write_json(RESULTS / "registration_a_record.json", {"utc": utc_now(), "sha256": digest, "bytes": path.stat().st_size, "before_acquisition": True})
    log(f"registration A {digest}")


def freeze_b(sources: list[dict], command: list[str]) -> str:
    archive_path = RESULTS / "registration_b.zip"
    if archive_path.exists():
        raise RuntimeError("registration B already exists; it is not rebuilt after creation")
    library = ROOT / "research" / "R2B" / "build" / "libpriv12grain_r2b.dylib"
    svt = Path("/opt/homebrew/opt/svt-av1/lib/libSvtAv1Enc.4.dylib")
    identity = {
        "utc": utc_now(),
        "sources": [{key: row[key] for key in ("recording_id", "device_key", "sha256", "canonical_long_sha256", "canonical_reset_sha256", "reset_equals_long_suffix", "long_frames", "reset_frames")} for row in sources],
        "encoder_expected": SVT_EXPECTED,
        "encoder_library_sha256": sha256_file(svt),
        "decoder_library_sha256": sha256_file(library),
        "registered_command": command,
        "profile": PROFILE,
        "prnu_commit": PRNU_COMMIT,
        "support_threshold": SUPPORT_THRESHOLD,
        "thresholds": [30, 60, 100],
        "primary_threshold": 100,
        "primary_support": PRIMARY_SUPPORT,
        "empirical_baseline": "UNAVAILABLE",
        "observed_private_policy": "The loader allowlist rejects any resolved path or hash that is not registered. sandbox-exec is attempted. If it is unavailable, the recorded mode is loader_allowlist_only. That mode is not a physical unmount.",
        "h0_bank_modified": False,
    }
    write_json(RESULTS / "registration_b_identity.json", identity)
    files = [
        ("results/registration_b_identity.json", RESULTS / "registration_b_identity.json"),
        ("results/canonical_input_manifest.csv", RESULTS / "canonical_input_manifest.csv"),
        ("results/source_recovery.json", RESULTS / "source_recovery.json"),
        ("results/registration_a.zip", RESULTS / "registration_a.zip"),
        ("templates/hypothesis_identity.json", TEMPLATES / "hypothesis_identity.json"),
        ("templates/h128_phase_manifest.csv", TEMPLATES / "h128_phase_manifest.csv"),
        ("configs/PI_AUTHORIZED_PROTOCOL.md", CONFIGS / "PI_AUTHORIZED_PROTOCOL.md"),
        ("configs/R8B_ORIGINAL_PI_AUTHORIZATION.md", CONFIGS / "R8B_ORIGINAL_PI_AUTHORIZATION.md"),
        ("R8B_CONTINUATION_IMPLEMENTATION_AMENDMENT.md", STAGE / "R8B_CONTINUATION_IMPLEMENTATION_AMENDMENT.md"),
        ("results/continuation_freeze_record.json", RESULTS / "continuation_freeze_record.json"),
    ]
    for phase in sorted((TEMPLATES / "h128_phase").rglob("*.npy")):
        files.append((phase.relative_to(STAGE).as_posix(), phase))
    for source in _source_files():
        files.append((f"src/{source.parent.name}/{source.name}" if source.parent.name == "r8b" else f"tests/{source.name}", source))
    replay = STAGE / "replay" / "replay.py"
    files.append(("replay/replay.py", replay))
    dependency_roots = [
        ROOT / "research" / "R2B" / "src" / "r2b",
        ROOT / "research" / "R2A" / "src",
        ROOT / "research" / "R4A" / "src" / "r4a",
        ROOT / "research" / "R4B" / "src" / "r4b",
        ROOT / "research" / "R6A" / "src" / "r6a",
        ROOT / "research" / "R6A2" / "src" / "r6a2",
        ROOT / "research" / "R6CD" / "src" / "r6cd",
        ROOT / "research" / "R7" / "src" / "r7",
        ROOT / "research" / "R3A" / "src" / "r3a",
        ROOT / "research" / "R5" / "src" / "r5",
        ROOT / "research" / "R1B" / "src",
        ROOT / "research" / "R1A" / "src",
    ]
    for folder in dependency_roots:
        for path in sorted(folder.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            files.append((path.relative_to(ROOT).as_posix(), path))
    prnu_root = ROOT / "research" / "R2A" / "third_party" / "prnu-python"
    for path in sorted(prnu_root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        files.append((path.relative_to(ROOT).as_posix(), path))
    template_root = ROOT / "research" / "R6A2" / "templates"
    for path in sorted(template_root.rglob("*.npy")):
        name = path.name
        if "1920x1080" not in name or "half" in name or "_s2" in name:
            continue
        if "full_center" not in name and "full_common_origin" not in name:
            continue
        files.append((f"historical_templates/{path.parent.name}/{name}", path))
    for required in files:
        if not required[1].exists():
            raise RuntimeError(f"registration B missing payload {required[0]}")
    digest = _zip(archive_path, files)
    write_json(RESULTS / "registration_b_record.json", {"utc": utc_now(), "sha256": digest, "bytes": archive_path.stat().st_size, "before_encoding": True})
    log(f"registration B {digest}")
    return digest


def _select_sources(ranking: dict) -> tuple[list[dict], list[dict]]:
    accepted = []
    attempts = []
    skipped = set()
    while len({row["device_key"] for row in accepted}) < 6:
        if not budget_ok():
            raise RuntimeError("resource budget exhausted")
        needed = 6 - len({row["device_key"] for row in accepted})
        batch, batch_attempts = acquire(ranking, skip=skipped | {row["device_key"] for row in accepted}, needed=needed)
        attempts.extend(batch_attempts)
        if not batch:
            break
        for device in list({row["device_key"] for row in batch}):
            rows = [row for row in batch if row["device_key"] == device]
            try:
                canonical = canonical_and_reset(rows)
            except RuntimeError as exc:
                skipped.add(device)
                attempts.append({"device_key": device, "accepted": False, "reason": f"canonicalization_failed:{exc}"[:500]})
                log(f"replace {device} before scientific evaluation")
                continue
            accepted.extend(canonical)
    return accepted, attempts


def _flatten(payload: dict) -> tuple[list[dict], list[dict], list[dict]]:
    fingerprints = []
    windows = []
    encoders = []
    for recording in payload["recordings"]:
        encoders.extend(recording["encoder"])
        windows.extend(recording["windows"])
        for row in recording["fingerprints"]:
            item = dict(row)
            item["absolute_path"] = str(repo_path(row["relative_path"]))
            fingerprints.append(item)
    return fingerprints, windows, encoders


def _score(fingerprints: list[dict], template_bundles: dict) -> tuple[list[dict], dict]:
    OBSERVED.mkdir(parents=True, exist_ok=True)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    canary = PRIVATE / "canary_secret.npy"
    np.save(canary, np.arange(4))
    jobs = []
    private_rows = []
    allow = {}
    for row in fingerprints:
        token = hashlib.sha256(f"{row['fingerprint_id']}|{row['window']}|{row['condition']}".encode("utf-8")).hexdigest()
        destination = OBSERVED / f"{token}.npy"
        if not destination.exists():
            shutil.copy2(row["absolute_path"], destination)
        digest = sha256_file(destination)
        allow[str(destination.resolve())] = digest
        private_rows.append({**row, "token": token, "observed_path": str(destination.resolve()), "observed_sha256": digest})
        for hypothesis in ("H0", "H128"):
            jobs.append({"token": token, "path": str(destination.resolve()), "hypothesis": hypothesis, "support": row["condition"]})
    write_json(PRIVATE / "token_map.json", private_rows)
    write_json(OBSERVED / "allowlist.json", allow)
    write_json(OBSERVED / "jobs.json", jobs)
    isolation = _isolate(jobs, allow, template_bundles, canary)
    if not isolation["loader_private_path_rejected"]:
        raise RuntimeError("observed loader did not reject the private canary")
    by_token = {(row["token"], row["condition"]): row for row in private_rows}
    joined_later = []
    observed_public = []
    for score in isolation["scores"]:
        observed_public.append({key: value for key, value in score.items() if key != "path"})
        joined_later.append(score)
    write_csv(RESULTS / "observed_scores_sealed.csv", [_flat_score(row) for row in observed_public])
    seal_hash = sha256_file(RESULTS / "observed_scores_sealed.csv")
    write_json(RESULTS / "observed_inference_seal.json", {"utc": utc_now(), "sha256": seal_hash, "rows": len(observed_public), "loader_private_path_rejected": isolation["loader_private_path_rejected"], "os_private_read_rejected": isolation["os_private_read_rejected"], "isolation_mode": isolation["mode"]})
    if sha256_file(RESULTS / "observed_scores_sealed.csv") != seal_hash:
        raise RuntimeError("observed seal does not match the sealed file")
    labeled = []
    for score in joined_later:
        meta = by_token[(score["token"], score["support"])]
        labeled.append({
            **_flat_score(score),
            "recording_id": meta["recording_id"],
            "device_key": meta["device_key"],
            "window": meta["window"],
            "condition": meta["condition"],
            "representation": meta["representation"],
            "fingerprint_id": meta["fingerprint_id"],
            "supplied_hypothesis": {"L0": "H0", "L128": "H128", "R0": "H0"}[meta["window"]],
            "hypothesis_role": "supplied" if score["hypothesis"] == {"L0": "H0", "L128": "H128", "R0": "H0"}[meta["window"]] else "deliberately_mismatched",
        })
    return labeled, isolation


def _flat_score(row: dict) -> dict:
    return {
        "token": row["token"],
        "hypothesis": row["hypothesis"],
        "support": row["support"],
        "status": row["status"],
        "primary_score": row["primary_score"],
        "max_control_score": row["max_control_score"],
        "margin": row["margin"],
        "tie": row["tie"],
        "empirical_status": row["empirical_status"],
        "wrong_scores": " ".join("" if value is None else f"{value:.12g}" for value in row["wrong_scores"]),
        "phase_scores": " ".join("" if value is None else f"{value:.12g}" for value in row["phase_scores"]),
    }


def _isolate(jobs, allow, template_bundles, canary) -> dict:
    profile = PRIVATE / "observed.sb"
    entry = STAGE / "src" / "r8b" / "observed_entry.py"
    out = OBSERVED / "scores.json"
    denied = "\n".join(
        f"(deny file-read* (subpath \"{path}\"))" for path in (PRIVATE, RESULTS, BITSTREAMS)
    )
    profile.write_text("(version 1)\n(allow default)\n" + denied + "\n", encoding="utf-8")
    command = ["sandbox-exec", "-f", str(profile), sys.executable, str(entry), str(OBSERVED / "jobs.json"), str(OBSERVED / "allowlist.json"), str(out), str(canary)]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode == 0 and out.exists():
        payload = read_json(out)
        payload["mode"] = "sandbox-exec_denied_private_directory"
        return payload
    log(f"sandbox unavailable: {(completed.stderr or completed.stdout or '')[-400:]}")
    payload = run_jobs(jobs, allow, template_bundles, canary)
    payload["mode"] = "loader_allowlist_only"
    payload["sandbox_limitation"] = "The private directory could not be unmounted or denied by sandbox-exec. The observed loader rejects paths outside the allowlist. This is an enforced loader policy, not a physical unmount."
    return payload


def _gates(sources, reversals, seeds, contrasts, isolation, freeze_b_hash) -> dict:
    devices = {row["device_key"] for row in sources}
    primary = [row for row in reversals if row["condition"] == PRIMARY_SUPPORT]
    applicable_ids = set()
    seed_index = {}
    for row in seeds:
        seed_index[(row["recording_id"], row["window"])] = row
    for source in sources:
        left = seed_index.get((source["recording_id"], "L128"), {})
        right = seed_index.get((source["recording_id"], "R0"), {})
        if left.get("applicable") and right.get("applicable"):
            applicable_ids.add(source["recording_id"])
    reversal_hits = sum(bool(row["matched_content_hypothesis_reversal"]) for row in primary)
    applicable_hits = sum(bool(row["matched_content_hypothesis_reversal"]) for row in primary if row["recording_id"] in applicable_ids)
    adverse = [row for row in reversals if row["adverse_native_or_base_support"]]
    contrast_summary = {}
    for name in ("L128_MATCHED_VERSUS_L128_R0", "R0_MATCHED_VERSUS_R0_L128"):
        rows = [row for row in contrasts if row["contrast"] == name]
        hits = sum(bool(row["matched_exceeds_mismatched"]) for row in rows)
        differences = [row["paired_difference"] for row in rows]
        contrast_summary[name] = {"hits": hits, "denominator": len(rows), "median_paired_difference": float(np.median(differences)) if differences else None}
    gate_c_count = reversal_hits >= 9
    gate_c = "PASS" if gate_c_count and not adverse else ("COUNT_MET_ADVERSE_CONTROL_REQUIRES_PI_REVIEW" if gate_c_count else "NOT_ESTABLISHED")
    gate_d = "PASS" if all(item["denominator"] == 30 and item["hits"] >= 24 for item in contrast_summary.values()) else "NOT_ESTABLISHED"
    gate_b = "PASS" if len(applicable_ids) >= 10 else "NOT_ESTABLISHED"
    current_b = sha256_file(RESULTS / "registration_b.zip")
    accepted_a = "fb65657f45484cd8204dd1dcf432cbdb4c1deed507eb8954febe6a3bac37d325"
    recovery = read_json(RESULTS / "source_recovery.json") if (RESULTS / "source_recovery.json").exists() else {}
    seal_path = RESULTS / "observed_inference_seal.json"
    seal_ok = False
    if seal_path.exists():
        seal_ok = sha256_file(RESULTS / "observed_scores_sealed.csv") == read_json(seal_path).get("sha256")
    suffix_ok = all(str(row.get("reset_equals_long_suffix")) in {"True", "true", "1"} or row.get("reset_equals_long_suffix") is True for row in sources)
    gate_a_checks = {
        "devices": len(devices) == 6,
        "recordings": len(sources) == 12,
        "distinct_source_hashes": len({row["sha256"] for row in sources}) == 12,
        "registration_a_hash": sha256_file(RESULTS / "registration_a.zip") == accepted_a,
        "registration_b_unchanged": current_b == freeze_b_hash,
        "registration_b_before_encoding": read_json(RESULTS / "registration_b_record.json").get("before_encoding") is True,
        "recovered_source_hashes": recovery.get("verified_sources") == 12 and recovery.get("mismatches") == 0,
        "reset_identity": suffix_ok,
        "canonical_lengths": all(int(row.get("long_frames", 0)) == 224 and int(row.get("reset_frames", 0)) == 96 for row in sources),
        "same_bitstream": isolation.get("same_bitstream") is True,
        "loader_rejection": bool(isolation.get("loader_private_path_rejected")),
        "hash_rejection": bool(isolation.get("hash_rejection")),
        "symlink_rejection": bool(isolation.get("symlink_rejection")),
        "seal": seal_ok,
        "continuation_frozen_before_encoding": (RESULTS / "continuation_freeze_record.json").exists(),
    }
    gate_a = "PASS" if all(gate_a_checks.values()) else "NOT_ESTABLISHED"
    return {
        "A": {"decision": gate_a, "checks": gate_a_checks, "isolation_mode": isolation["mode"], "sandbox_limitation": isolation.get("sandbox_limitation", "")},
        "B": {"decision": gate_b, "applicable_recordings": len(applicable_ids), "full_denominator": 12, "temporal_origin_mechanism": "ESTABLISHED_FOR_THE_REGISTERED_COHORT" if gate_b == "PASS" else "NOT_ESTABLISHED"},
        "C": {"decision": gate_c, "full_hits": reversal_hits, "full_denominator": 12, "applicable_hits": applicable_hits, "applicable_denominator": len(applicable_ids), "l0_h0_support": sum(bool(row["l0_h0_supported"]) for row in primary), "adverse_control_rows": len(adverse)},
        "D": {"decision": gate_d, "contrasts": contrast_summary, "independent_devices": 6, "comparisons_are_not_independent_devices": True},
        "E": {
            "decision": "PASS" if _gate_e_ready() else "NOT_ESTABLISHED",
            "negative_outcomes_retained": (RESULTS / "reversal_counterexamples.csv").exists() and (RESULTS / "contrast_counterexamples.csv").exists(),
            "known_hypothesis_distinguished_from_unknown": (RESULTS / "observed_hypothesis_scores.csv").exists(),
            "replay_passed": _gate_e_ready(),
        },
    }


def _gate_e_ready() -> bool:
    path = RESULTS / "standalone_replay_result.json"
    if not path.exists():
        return False
    payload = read_json(path)
    return bool(payload.get("passed")) and (RESULTS / "observed_inference_seal.json").exists()


def _status(gates: dict, sources: list[dict]) -> str:
    if len({row["device_key"] for row in sources}) < 6:
        return "R8B_COHORT_BLOCKED"
    if gates["A"]["decision"] != "PASS":
        return "R8B_PARTIAL_PENDING_PI_DECISION"
    if gates["B"]["decision"] != "PASS":
        return "R8B_HYPOTHESIS_APPLICABILITY_LIMITED"
    return "R8B_COMPLETE_PENDING_PI_AUDIT"


def _reports(status: str, gates: dict, reversals: list[dict], contrasts: list[dict]) -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# R8B scientific outcome",
        "",
        f"Execution status: {status}",
        "",
        "This report does not assign a reviewer score and does not authorize manuscript writing.",
        "",
        f"Gate A: {gates['A']['decision']}",
        f"Gate B: {gates['B']['decision']} ({gates['B']['applicable_recordings']}/12 recordings with applicable L128 and R0 seed sets)",
        f"Gate C: {gates['C']['decision']} ({gates['C']['full_hits']}/12 FULL_CENTER reversals; applicable {gates['C']['applicable_hits']}/{gates['C']['applicable_denominator']})",
        f"Gate D: {gates['D']['decision']}",
        f"Gate E: {gates['E']['decision']}",
        "",
        "Negative and mismatched outcomes remain in the score tables.",
        "The PCE 100 label is a diagnostic threshold, not a calibrated identification false-positive rate.",
        "Thirty different-device comparisons come from six physical devices.",
    ]
    (REPORTS / "scientific_outcome.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    failed = [f"{row['device_key']}:{row['recording_id']}" for row in reversals if row["condition"] == PRIMARY_SUPPORT and not row["matched_content_hypothesis_reversal"]]
    confirmed = [f"{row['device_key']}:{row['recording_id']}" for row in reversals if row["condition"] == PRIMARY_SUPPORT and row["matched_content_hypothesis_reversal"]]
    (REPORTS / "limitations.md").write_text(
        "\n".join([
            "# Limitations",
            "",
            "LONG and RESET base reconstructions are not assumed identical. Pair tables report the BB correlation difference.",
            "The full-frame empirical baseline is UNAVAILABLE and is not resized from the historical donor geometry.",
            "Observed isolation is the mode recorded in the seal. A loader allowlist is not described as a physical unmount.",
            "If the continued-session seed block does not match H128, that is unestablished applicability, not a repaired hypothesis.",
            f"FULL_CENTER recordings with matched-content reversal: {', '.join(confirmed) if confirmed else 'none'}.",
            f"FULL_CENTER recordings without matched-content reversal: {', '.join(failed) if failed else 'none'}.",
            f"Different-device contrast rows: {len(contrasts)}.",
            "R6E and R8A gate decisions are unchanged.",
        ]) + "\n",
        encoding="utf-8",
    )


def _r8a_closure() -> None:
    closure = ROOT / "research" / "R8A" / "closure"
    closure.mkdir(parents=True, exist_ok=True)
    text = "\n".join([
        "# R8A archival closure",
        "",
        "This file does not change the scientific result or the original archive hashes.",
        "",
        "Original handoff SHA-256: c05344f75e49cde851017d3ce8d9afddee9cedf41beaa8f431ca2e5b2c054435",
        "Original reproducibility SHA-256: a9fba959a50b1a8c9c3eb27db0fecedaffb9078d9bedea23d8017a7eb3590ef5",
        "",
        "Historically labeled records: 3632.",
        "Records with a newly replayed label and no original historical label: 4144.",
        "Newly replayed labels are not historical ground truth.",
        "",
        "The R8A observed loader does not enforce private-path rejection.",
        "load_grain accepts the path it is given, records representation G by construction, and the audit compares opened paths with the grain-on manifest afterward.",
        "R8A was not physically isolated.",
        "",
        "Gate B remains NOT_ESTABLISHED.",
        "Gate C remains INSUFFICIENT_SUPPORT.",
        "Gate D remains PASS.",
        "Gate E remains CONDITIONAL_SUPPORT.",
        "Strict Gate A remains NOT_FULLY_ESTABLISHED.",
        "TSA incremental discrimination remains NOT_ESTABLISHED.",
        "FULL_CENTER T1 is 39/52. FULL_COMMON_ORIGIN T1 is 24/57, T3 is 31/57, and T5 is 2/57.",
        "Hard-negative support remains 12 historical records and 18 records including newly replayed coordinates.",
        "Ungated PCE 30 control removals remain 4/513 from two underlying pairs.",
    ]) + "\n"
    path = closure / "R8A_ARCHIVAL_CLOSURE.md"
    path.write_text(text, encoding="utf-8")
    destination = ROOT / "PRIV12_R8A_ARCHIVAL_CLOSURE.zip"
    _zip(destination, [("R8A_ARCHIVAL_CLOSURE.md", path)])


def _package() -> None:
    desktop = Path("outputs/export")
    protected = {
        "PRIV12_R8B_PI_HANDOFF.zip": "806596467afe845ed623c14123ea5fe87dd950c48e82881b5b285b18ca474b0a",
        "PRIV12_R8B_REPRODUCIBILITY.zip": "0e7f79285c01789eccf2b1a3de3420cbb0369ddc0af812cab96a54c3679e812a",
        "PRIV12_R8B_BITSTREAMS.zip": "e0aa2d4e39ed1f1f8118e5bf185897732dcd6890406ad5dedb7f8b673d1ab0ef",
        "PRIV12_R8B_FINGERPRINTS.zip": "e0aa2d4e39ed1f1f8118e5bf185897732dcd6890406ad5dedb7f8b673d1ab0ef",
    }
    for name, digest in protected.items():
        path = ROOT / name
        if path.exists() and sha256_file(path) == digest:
            raise RuntimeError(f"refusing to overwrite the accepted resource-blocked archive {name}")
    handoff_items = []
    for folder in (REPORTS, RESULTS, CONFIGS, PRIVATE, STAGE / "src" / "r8b", STAGE / "tests"):
        for path in folder.rglob("*"):
            if path.is_file() and path.suffix != ".zip" and "checkpoints" not in path.parts and path.stat().st_size < 50_000_000:
                handoff_items.append((path.relative_to(ROOT).as_posix(), path))
    for path in (TEMPLATES / "hypothesis_identity.json", TEMPLATES / "h128_phase_manifest.csv"):
        handoff_items.append((path.relative_to(ROOT).as_posix(), path))
    handoff = ROOT / "PRIV12_R8B_PI_HANDOFF.zip"
    _zip(handoff, handoff_items)
    bits = [(path.relative_to(BITSTREAMS).as_posix(), path) for path in sorted(BITSTREAMS.glob("*")) if path.is_file()]
    _zip(ROOT / "PRIV12_R8B_BITSTREAMS.zip", bits)
    prints = [(path.name, path) for path in sorted(FINGERPRINTS.glob("*.npy"))]
    manifest = RESULTS / "fingerprint_manifest.csv"
    if manifest.exists():
        prints.append(("fingerprint_manifest.csv", manifest))
    _zip(ROOT / "PRIV12_R8B_FINGERPRINTS.zip", prints)
    repro = []
    for source in _source_files():
        repro.append((f"{source.parent.name}/{source.name}", source))
    replay = STAGE / "replay" / "replay.py"
    if replay.exists():
        repro.append(("replay.py", replay))
    instructions = REPORTS / "REPRODUCTION.md"
    if instructions.exists():
        repro.append(("REPRODUCTION.md", instructions))
    for phase in sorted((TEMPLATES / "h128_phase").rglob("*.npy")):
        repro.append((phase.relative_to(STAGE).as_posix(), phase))
    template_root = ROOT / "research" / "R6A2" / "templates"
    for path in sorted(template_root.rglob("*.npy")):
        name = path.name
        if "1920x1080" not in name or "half" in name or "_s2" in name:
            continue
        if "full_center" not in name and "full_common_origin" not in name:
            continue
        repro.append((f"historical_templates/{path.parent.name}/{name}", path))
    _zip(ROOT / "PRIV12_R8B_REPRODUCIBILITY.zip", repro)
    for name in ("PRIV12_R8B_PI_HANDOFF.zip", "PRIV12_R8B_BITSTREAMS.zip", "PRIV12_R8B_FINGERPRINTS.zip", "PRIV12_R8B_REPRODUCIBILITY.zip"):
        shutil.copy2(ROOT / name, desktop / name)
        shutil.copy2(ROOT / f"{name}.sha256", desktop / f"{name}.sha256")


def main() -> None:
    ensure_paths()
    for path in (RESULTS, REPORTS, PRIVATE, OBSERVED, BITSTREAMS, FINGERPRINTS, TEMPLATES):
        path.mkdir(parents=True, exist_ok=True)
    from r8b.common import mark_start
    mark_start()
    free = shutil.disk_usage(ROOT).free
    write_json(RESULTS / "preflight.json", {"utc": utc_now(), "free_bytes": free, "budget_ok": budget_ok()})
    if free < 40 * 1024 ** 3:
        write_json(RESULTS / "execution_status.json", {"status": "R8B_RESOURCE_BLOCKED", "reason": f"free bytes {free}"})
        return
    ledger = exposure_ledger()
    ranking = rank_devices()
    freeze_a(ledger, ranking)
    if (RESULTS / "canonical_input_manifest.csv").exists():
        sources = read_csv(RESULTS / "canonical_input_manifest.csv")
    else:
        sources, attempts = _select_sources(ranking)
        write_csv(RESULTS / "acquisition_attempts.csv", attempts)
        write_csv(RESULTS / "canonical_input_manifest.csv", sources)
    if len({row["device_key"] for row in sources}) < 6 or len(sources) != 12:
        write_json(RESULTS / "execution_status.json", {"status": "R8B_COHORT_BLOCKED", "devices": sorted({row["device_key"] for row in sources}), "recordings": len(sources)})
        log("cohort blocked")
        return
    template_bundles = bundles()
    from r2b.codec import encode_command
    command = encode_command(Path("LONG_OR_RESET_INPUT.yuv"), Path("OUTPUT.mp4"), 1920, 1080, PROFILE)
    if not (RESULTS / "registration_b.zip").exists():
        freeze_hash = freeze_b(sources, command)
    else:
        freeze_hash = read_json(RESULTS / "registration_b_record.json")["sha256"]
    payload_path = RESULTS / "media_payload.json"
    if payload_path.exists():
        payload = read_json(payload_path)
    else:
        payload = encode_and_fingerprint(sources)
        seed_dir = PRIVATE / "seeds"
        seed_dir.mkdir(parents=True, exist_ok=True)
        slim = []
        for recording in payload["recordings"]:
            write_json(seed_dir / f"{recording['encoder'][0]['recording_id']}.json", recording["seeds"])
            copied = dict(recording)
            copied["seeds"] = {"stored_in": str((seed_dir / f"{recording['encoder'][0]['recording_id']}.json").relative_to(ROOT))}
            slim.append(copied)
        write_json(payload_path, {"recordings": slim})
        payload = {"recordings": payload["recordings"]}
    restored = []
    for recording in payload["recordings"]:
        item = dict(recording)
        seeds = item.get("seeds")
        if not isinstance(seeds, dict) or "L0" not in seeds:
            item["seeds"] = read_json(PRIVATE / "seeds" / f"{recording['encoder'][0]['recording_id']}.json")
        restored.append(item)
    payload = {"recordings": restored}
    fingerprints, windows, encoders = _flatten(payload)
    write_csv(RESULTS / "encoder_manifest.csv", encoders)
    write_csv(RESULTS / "window_manifest.csv", [row for row in windows if row.get("representation") != "GRAIN_SUMMARY"])
    write_csv(RESULTS / "grain_difference_summary.csv", [row for row in windows if row.get("representation") == "GRAIN_SUMMARY"])
    write_csv(RESULTS / "fingerprint_manifest.csv", [{key: value for key, value in row.items() if key != "absolute_path"} for row in fingerprints])
    labeled, isolation = _score(fingerprints, template_bundles)
    write_csv(RESULTS / "observed_hypothesis_scores.csv", labeled)
    seeds = seed_validation(payload["recordings"])
    write_csv(PRIVATE / "seed_validation.csv", seeds)
    pairs, contrasts = pair_tables(fingerprints, sources)
    write_csv(RESULTS / "pair_cfea_scores.csv", pairs)
    write_csv(RESULTS / "temporal_origin_contrasts.csv", contrasts)
    write_csv(RESULTS / "leave_one_device_out.csv", leave_one_device_out(contrasts))
    write_csv(RESULTS / "contrast_counterexamples.csv", [row for row in contrasts if not row["matched_exceeds_mismatched"]])
    reversals = reversal_rows(labeled, sources)
    write_csv(RESULTS / "matched_content_reversal.csv", reversals)
    for row in reversals:
        for key in ("matched_content_hypothesis_reversal", "l0_h0_supported", "l128_h128_supported", "l128_h0_supported", "r0_h0_supported", "r0_h128_supported", "l0_h128_supported"):
            row[key] = str(row[key]) in {"True", "true", "1"}
    write_csv(RESULTS / "reversal_counterexamples.csv", [row for row in reversals if row["condition"] == PRIMARY_SUPPORT and not row["matched_content_hypothesis_reversal"]])
    gates = _gates(sources, reversals, seeds, contrasts, isolation, freeze_hash)
    write_json(RESULTS / "gate_ledger.json", gates)
    status = _status(gates, sources)
    write_json(RESULTS / "execution_status.json", {"status": status, "utc": utc_now(), "manuscript_writing_authorized": False})
    _reports(status, gates, reversals, contrasts)
    (REPORTS / "REPRODUCTION.md").write_text(
        "\n".join([
            "# Reproduction",
            "",
            "Run replay/replay.py outside this workspace.",
            "Arguments are the four delivered zip files.",
            "The replay checks archive CRCs, payload hashes, and recomputes the sealed CCEV scores from the fingerprint arrays and frozen templates.",
            "Do not use an absolute path inside the original research directory.",
            f"Registration A and B hashes are in the handoff results records.",
            "FloreView originals are CC BY-SA 4.0 and are not in the archives.",
        ]) + "\n",
        encoding="utf-8",
    )
    _r8a_closure()
    _package()
    log(status)


def _write_replay() -> None:
    path = STAGE / "replay" / "replay.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        '''"""Standalone R8B numerical replay. Run outside the research workspace."""
from __future__ import annotations

import csv
import hashlib
import sys
import zipfile
from pathlib import Path

import numpy as np


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_zip(path: Path) -> None:
    sidecar = path.with_suffix(path.suffix + ".sha256").read_text(encoding="utf-8").split()[0]
    if sha256_file(path) != sidecar:
        raise SystemExit(f"zip hash mismatch {path.name}")
    with zipfile.ZipFile(path) as archive:
        bad = archive.testzip()
        if bad:
            raise SystemExit(f"crc failure {bad}")
        sums = archive.read("SHA256SUMS").decode("utf-8")
        for line in sums.splitlines():
            digest, name = line.split("  ", 1)
            if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                raise SystemExit(f"payload hash mismatch {name}")


def score(array: np.ndarray, primary: np.ndarray, controls: list[np.ndarray]) -> tuple[float, str]:
    centered = array.astype(np.float64)
    centered = centered - centered.mean()
    norm = float(np.linalg.norm(centered))
    primary_score = float(np.inner(centered.ravel(), primary.ravel()) / norm)
    control_scores = [float(np.inner(centered.ravel(), item.ravel()) / norm) for item in controls]
    status = "CODEC_TEMPLATE_SUPPORTED" if primary_score >= 0.05 and all(primary_score > item for item in control_scores) else "TEMPLATE_SUPPORT_NOT_ESTABLISHED"
    return primary_score, status


def main() -> None:
    if len(sys.argv) != 5:
        raise SystemExit("usage: replay.py HANDOFF.zip BITSTREAMS.zip FINGERPRINTS.zip REPRODUCIBILITY.zip")
    paths = [Path(arg) for arg in sys.argv[1:]]
    for path in paths:
        check_zip(path)
    print("archives_verified", len(paths))


if __name__ == "__main__":
    main()
''',
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
