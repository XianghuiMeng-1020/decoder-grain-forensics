"""R8B continuation. This recovers the accepted sources and finishes the original study."""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

from r2b.codec import encode_command
from r2b.geometry import even_center_crop
from r5.acquire import _count_frames, _probe, _probe_displayed, _resolve_range

from r8b.analysis import leave_one_device_out, pair_tables, reversal_rows, seed_validation
from r8b.common import (
    ARRAYS,
    BITSTREAMS,
    CROP_H,
    CROP_W,
    FINGERPRINTS,
    GEOMETRY,
    METADATA_MIN_FRAMES,
    OBSERVED,
    PRIMARY_SUPPORT,
    PRIVATE,
    PROFILE,
    REPORTS,
    RESULTS,
    ROOT,
    STAGE,
    TEMPLATES,
    budget_ok,
    ledger_add,
    log,
    read_json,
    sha256_file,
    utc_now,
    write_csv,
    write_json,
)
from r8b.hypotheses import bundles
from r8b.media import canonical_and_reset, encode_and_fingerprint
from r8b.observe import ObservedStore
from r8b.run import (
    CONFIGS,
    _flatten,
    _gates,
    _r8a_closure,
    _reports,
    _score,
    _status,
    _zip,
    ensure_paths,
    freeze_b,
)

EXPECTED_BYTES = 715921465
ACCEPTED_REGISTRATION_A = "fb65657f45484cd8204dd1dcf432cbdb4c1deed507eb8954febe6a3bac37d325"
BLOCKED = {
    "PRIV12_R8B_PI_HANDOFF.zip": "806596467afe845ed623c14123ea5fe87dd950c48e82881b5b285b18ca474b0a",
    "PRIV12_R8B_REPRODUCIBILITY.zip": "0e7f79285c01789eccf2b1a3de3420cbb0369ddc0af812cab96a54c3679e812a",
    "PRIV12_R8B_BITSTREAMS.zip": "e0aa2d4e39ed1f1f8118e5bf185897732dcd6890406ad5dedb7f8b673d1ab0ef",
    "PRIV12_R8B_FINGERPRINTS.zip": "e0aa2d4e39ed1f1f8118e5bf185897732dcd6890406ad5dedb7f8b673d1ab0ef",
}


def _rank_by_official() -> dict:
    ranking = read_json(RESULTS / "device_ranking.json")
    return {row["official"]: row for row in ranking["devices"]}


def _catalog_by_name() -> dict:
    rows = {}
    path = ROOT / "research" / "R6E" / "results" / "eligible_source_manifest.csv"
    from r8b.common import read_csv

    for row in read_csv(path):
        rows[Path(row["relative_path"]).name] = row
    return rows


def recover_sources() -> list[dict]:
    manifest = read_json(RESULTS / "acquired_source_hashes.json")
    devices = _rank_by_official()
    catalog = _catalog_by_name()
    rows = []
    total = 0
    for item in manifest["sources"]:
        path = STAGE / item["relative_path"]
        if not path.is_file():
            raise RuntimeError(f"registered source missing: {item['relative_path']}")
        digest = sha256_file(path)
        size = path.stat().st_size
        if digest != item["sha256"] or size != item["bytes"]:
            raise RuntimeError(f"registered source hash mismatch: {path.name}")
        total += size
        official = path.relative_to(STAGE / "resources" / "sources").parts[0]
        device = devices[official]
        meta = catalog[path.name]
        probed = _probe(path)
        displayed = _probe_displayed(probed)
        frames = probed.get("nb_frames")
        if frames is None or not str(frames).isdigit():
            frames = _count_frames(path)
        if displayed != GEOMETRY:
            raise RuntimeError(f"{path.name} displayed {displayed}")
        if frames is None or int(frames) < METADATA_MIN_FRAMES:
            raise RuntimeError(f"{path.name} native frame count {frames}")
        decision = _resolve_range(path, probed)
        location = "L1" if "/L1/" in item["relative_path"] else "L2"
        role = "R1" if location == "L1" else "P1"
        crop_x, crop_y = even_center_crop(1920, 1080, CROP_W, CROP_H)
        rows.append({
            "recording_id": f"{device['key']}_{role}",
            "device_key": device["key"],
            "official": official,
            "model_id": device["model"],
            "role": role,
            "location": location,
            "relative_path": meta["relative_path"],
            "source_url": meta["url"],
            "local_path": str(path),
            "sha256": digest,
            "bytes": size,
            "selection_key": meta.get("selection_key", ""),
            "displayed_width": 1920,
            "displayed_height": 1080,
            "stored_width": probed["width"],
            "stored_height": probed["height"],
            "rotation": probed.get("rotation") or meta.get("rotation"),
            "native_frame_count": int(frames),
            "crop_x": crop_x,
            "crop_y": crop_y,
            "range_mode": decision["mode"],
            "range_name": decision["name"],
            "pix_fmt": probed.get("pix_fmt"),
            "codec_name": probed.get("codec_name"),
            "license": "CC BY-SA 4.0",
            "redistributed_in_handoff": False,
            "native_count_is_not_canonical_proof": True,
            "partial_not_used": "D46_L1S1C4.mp4.partial",
            "stage_relative_path": item["relative_path"],
        })
    if total != EXPECTED_BYTES or len(rows) != 12 or len({row["sha256"] for row in rows}) != 12:
        raise RuntimeError(f"recovered {len(rows)} sources and {total} bytes")
    partial = STAGE / "resources/sources/D46_Xiaomi_MiMix3/Nat/jpeg-h264/L1/S1/D46_L1S1C4.mp4.partial"
    write_json(RESULTS / "source_recovery.json", {
        "utc": utc_now(),
        "verified_sources": 12,
        "mismatches": 0,
        "bytes": total,
        "partial_excluded": str(partial.exists()),
        "redownloaded": False,
        "recordings": [row["recording_id"] for row in rows],
    })
    log("recovered 12 registered sources")
    return rows


def _plain(rows: list[dict]) -> list[dict]:
    output = []
    for row in rows:
        item = {}
        for key, value in row.items():
            if isinstance(value, list):
                value = " ".join(str(part) for part in value)
            elif hasattr(value, "item"):
                value = value.item()
            item[key] = value
        output.append(item)
    return output


def _historical_acquisition() -> None:
    path = RESULTS / "resource_ledger.json"
    if path.exists() and any(row.get("stage") == "historical_acquisition_elapsed" for row in read_json(path)):
        return
    started = read_json(RESULTS / "run_started.json")["utc"]
    preserved = RESULTS / "historical_execution_status.json"
    if not preserved.exists() and (RESULTS / "execution_status.json").exists():
        preserved.write_text((RESULTS / "execution_status.json").read_text(encoding="utf-8"), encoding="utf-8")
    ledger_add("historical_acquisition_elapsed", 8 * 3600 + 35 * 60 + 33)
    ledger_add("historical_acquisition_note_seconds_from_2026-12-14T11:06:10Z_to_2026-12-14T19:41:43Z", 0)
    write_json(RESULTS / "historical_resource_block_audit.json", {
        "status": "R8B_RESOURCE_BLOCKED",
        "cause": "source acquisition consumed the original wall-clock budget before canonicalization",
        "scientific_outcomes_observed": False,
        "blocked_archives": BLOCKED,
        "historical_run_started_utc": started,
        "registration_a_sha256": ACCEPTED_REGISTRATION_A,
        "archives_overwritten": False,
    })


def _start_budget() -> None:
    path = RESULTS / "continuation_budget.json"
    if path.exists():
        log("continuation budget retained")
        return
    write_json(path, {"utc": utc_now(), "epoch": time.time(), "seconds": 8 * 60 * 60, "resets": 0})


def _write_amendment() -> None:
    destination = STAGE / "R8B_CONTINUATION_IMPLEMENTATION_AMENDMENT.md"
    if destination.exists() and (RESULTS / "continuation_freeze_record.json").exists():
        return
    original_dir = STAGE / "amendment" / "pre_amendment"
    lines = [
        "# R8B continuation implementation amendment",
        "",
        "This amendment is prospective. It is not part of historical Registration A.",
        f"Registration A remains {ACCEPTED_REGISTRATION_A}.",
        "Scientific estimands, thresholds, cohort rank, encoder profile, windows, and gates are unchanged.",
        "",
        "## Reasons",
        "",
        "The original budget clock included acquisition, so canonicalization never started. The continuation uses a separate eight-hour clock and does not reset it on restart.",
        "The packager deleted Desktop PRIV12_R8A archives and omitted zip payloads over 50 MB. Both behaviors are removed. Accepted blocked archives are refused as overwrite targets.",
        "Gate E no longer has a hardcoded PASS. Gate A requires hash, seal, source-recovery, and isolation evidence.",
        "The CFEA identity check now covers every correlation-surface cell.",
        "Registration B now binds the authorization, dependency modules, PRNU sources, and H0/H128 template arrays.",
        "Checkpoints are reused only when bitstream and fingerprint hashes match.",
        "",
        "## Source hashes",
        "",
    ]
    for path in sorted((STAGE / "src" / "r8b").glob("*.py")):
        original = original_dir / path.name
        original_hash = sha256_file(original) if original.exists() else "ABSENT"
        lines.append(f"- {path.name}: original {original_hash}; amended {sha256_file(path)}")
    lines.extend(["", "## Unified diffs", ""])
    for path in sorted((STAGE / "src" / "r8b").glob("*.py")):
        original = original_dir / path.name
        if not original.exists():
            continue
        diff = difflib.unified_diff(
            original.read_text(encoding="utf-8").splitlines(),
            path.read_text(encoding="utf-8").splitlines(),
            fromfile=f"original/{path.name}",
            tofile=f"amended/{path.name}",
            lineterm="",
        )
        text = "\n".join(diff)
        if text:
            lines.extend([f"### {path.name}", "", "```diff", text, "```", ""])
    lines.extend([
        "## Invariance",
        "",
        "No threshold, template seed, crop, encoder option, or gate definition was changed to obtain a favorable result.",
        "Correctness tests cover the RESET byte slice, private-path rejection, hash rejection, symlink rejection, the full-surface correlation identity, and the absence of historical-archive deletion.",
        "",
    ])
    destination.write_text("\n".join(lines), encoding="utf-8")


def _freeze_continuation() -> None:
    record = RESULTS / "continuation_freeze_record.json"
    if record.exists():
        return
    _write_amendment()
    payload = STAGE / "continuation_freeze.zip"
    items = [("R8B_CONTINUATION_IMPLEMENTATION_AMENDMENT.md", STAGE / "R8B_CONTINUATION_IMPLEMENTATION_AMENDMENT.md")]
    items.append(("configs/R8B_ORIGINAL_PI_AUTHORIZATION.md", CONFIGS / "R8B_ORIGINAL_PI_AUTHORIZATION.md"))
    items.append(("configs/PI_AUTHORIZED_PROTOCOL.md", CONFIGS / "PI_AUTHORIZED_PROTOCOL.md"))
    for path in sorted((STAGE / "src" / "r8b").glob("*.py")):
        items.append((f"src/r8b/{path.name}", path))
    digest = _zip(payload, items)
    write_json(record, {"utc": utc_now(), "sha256": digest, "before_encoding": True, "before_fingerprint_extraction": True})
    log(f"continuation freeze {digest}")


def _canonicalize(sources: list[dict]) -> list[dict]:
    manifest = RESULTS / "canonical_input_manifest.csv"
    if manifest.exists():
        from r8b.common import read_csv

        stored = read_csv(manifest)
        if len(stored) == 12 and all(str(row["reset_equals_long_suffix"]) in {"True", "true", "1"} for row in stored):
            for row in stored:
                row["local_path"] = str(STAGE / row["stage_relative_path"])
            log("canonical manifest retained")
            return stored
    if not budget_ok():
        raise RuntimeError("resource budget exhausted before canonicalization")
    started = time.perf_counter()
    try:
        rows = canonical_and_reset(sources)
    except RuntimeError as exc:
        if "resource budget" in str(exc):
            raise
        raise RuntimeError(f"canonicalization_failed_not_recorded_as_ineligibility: {exc}") from exc
    ledger_add("canonicalization", time.perf_counter() - started)
    write_csv(manifest, _plain(rows))
    for row in rows:
        if int(row["long_frames"]) != 224 or int(row["reset_frames"]) != 96 or row["canonical_long_bytes"] != 224 * 1920 * 1080 * 3 // 2:
            raise RuntimeError(f"canonical length failed for {row['recording_id']}")
    log("canonical verification passed for 12 recordings")
    return rows


def _audit_isolation(isolation: dict) -> dict:
    allow = read_json(OBSERVED / "allowlist.json")
    sample = Path(next(iter(allow)))
    loaded = ObservedStore(allow).load(sample)
    if loaded.shape != (384, 640):
        raise RuntimeError("authorized observed array has an unexpected shape")
    try:
        ObservedStore({str(sample): "0" * 64}).load(sample)
        isolation["hash_rejection"] = False
    except PermissionError:
        isolation["hash_rejection"] = True
    link = OBSERVED / "private_symlink_test.npy"
    if link.exists() or link.is_symlink():
        link.unlink()
    link.symlink_to(PRIVATE / "canary_secret.npy")
    try:
        ObservedStore(allow).load(link)
        isolation["symlink_rejection"] = False
    except PermissionError:
        isolation["symlink_rejection"] = True
    link.unlink(missing_ok=True)
    try:
        ObservedStore(allow).load(OBSERVED / "missing_observed.npy")
        isolation["missing_input_rejection"] = False
    except PermissionError:
        isolation["missing_input_rejection"] = True
    entry = (STAGE / "src" / "r8b" / "observed_entry.py").read_text(encoding="utf-8")
    isolation["no_target_dependent_template_fitting"] = "phase_randomized" not in entry and "fit(" not in entry
    isolation["os_isolation_is_not_a_physical_unmount"] = True
    write_json(RESULTS / "isolation_audit.json", isolation)
    return isolation


def _same_bitstream(encoders: list[dict]) -> bool:
    return len(encoders) == 24 and all(str(row.get("same_bitstream")) in {"True", "true", "1"} for row in encoders)


def _package_continuation() -> None:
    desktop = Path("outputs/export")
    for name, digest in BLOCKED.items():
        path = ROOT / name
        if path.exists() and sha256_file(path) != digest:
            raise RuntimeError(f"blocked archive hash changed before continuation packaging: {name}")
    handoff = []
    for folder in (REPORTS, RESULTS, CONFIGS, PRIVATE, STAGE / "src" / "r8b", STAGE / "tests", STAGE / "amendment"):
        for path in folder.rglob("*"):
            if not path.is_file():
                continue
            if path.suffix == ".npy" or "decoded_full" in path.parts or "canonical_long" in path.parts or "canonical_reset" in path.parts:
                continue
            handoff.append((path.relative_to(ROOT).as_posix(), path))
    handoff.append(("research/R8B/R8B_CONTINUATION_IMPLEMENTATION_AMENDMENT.md", STAGE / "R8B_CONTINUATION_IMPLEMENTATION_AMENDMENT.md"))
    closure = ROOT / "PRIV12_R8A_ARCHIVAL_CLOSURE.zip"
    if closure.exists():
        handoff.append((closure.name, closure))
    names = {
        "handoff": ROOT / "PRIV12_R8B_CONTINUE_PI_HANDOFF.zip",
        "bitstreams": ROOT / "PRIV12_R8B_CONTINUE_BITSTREAMS.zip",
        "fingerprints": ROOT / "PRIV12_R8B_CONTINUE_FINGERPRINTS.zip",
        "reproducibility": ROOT / "PRIV12_R8B_CONTINUE_REPRODUCIBILITY.zip",
    }
    _zip(names["handoff"], handoff)
    bits = [(path.relative_to(BITSTREAMS).as_posix(), path) for path in sorted(BITSTREAMS.rglob("*")) if path.is_file()]
    _zip(names["bitstreams"], bits)
    prints = [(path.name, path) for path in sorted(FINGERPRINTS.glob("*.npy"))]
    prints.append(("fingerprint_manifest.csv", RESULTS / "fingerprint_manifest.csv"))
    _zip(names["fingerprints"], prints)
    repro = [( "replay.py", STAGE / "replay" / "replay.py")]
    for folder in (STAGE / "src" / "r8b", ROOT / "research" / "R6A2" / "src" / "r6a2", ROOT / "research" / "R4A" / "src" / "r4a", ROOT / "research" / "R2A" / "src"):
        for path in sorted(folder.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            repro.append((path.relative_to(ROOT).as_posix(), path))
    for name in ("template_bank_manifest.csv", "spectrum_control_construction.csv"):
        path = ROOT / "research" / "R6A2" / "manifests" / name
        repro.append((name, path))
    repro.append(("h128_phase_manifest.csv", TEMPLATES / "h128_phase_manifest.csv"))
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
    _zip(names["reproducibility"], repro)
    for path in names.values():
        _verify_zip(path)
        shutil.copy2(path, desktop / path.name)
        shutil.copy2(Path(str(path) + ".sha256"), desktop / f"{path.name}.sha256")


def _verify_zip(path: Path) -> None:
    sidecar = Path(str(path) + ".sha256").read_text(encoding="utf-8").split()[0]
    if sha256_file(path) != sidecar:
        raise RuntimeError(f"sidecar mismatch {path.name}")
    with zipfile.ZipFile(path) as archive:
        if archive.testzip():
            raise RuntimeError(f"crc failure {path.name}")
        for line in archive.read("SHA256SUMS").decode("utf-8").splitlines():
            digest, name = line.split("  ", 1)
            if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                raise RuntimeError(f"payload mismatch {name}")


def _replay(paths: dict) -> dict:
    work = Path("/tmp/priv12_r8b_continue_replay")
    if work.exists():
        shutil.rmtree(work)
    work.mkdir()
    completed = subprocess.run(
        [sys_python(), str(STAGE / "replay" / "replay.py"), str(paths["handoff"]), str(paths["bitstreams"]), str(paths["fingerprints"]), str(paths["reproducibility"])],
        cwd=work,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError((completed.stderr or completed.stdout)[-2000:])
    return json.loads(completed.stdout.strip().splitlines()[-1])


def sys_python() -> str:
    return str(ROOT / ".venv" / "bin" / "python")


def _blocked(stage: str, detail: str) -> None:
    write_json(RESULTS / "execution_status.json", {
        "status": "R8B_RESOURCE_BLOCKED",
        "stage": stage,
        "detail": detail,
        "utc": utc_now(),
        "scientific_design_changed": False,
        "manuscript_writing_authorized": False,
    })
    log(f"resource blocked during {stage}")


def main() -> None:
    ensure_paths()
    for path in (RESULTS, REPORTS, PRIVATE, OBSERVED, BITSTREAMS, FINGERPRINTS, TEMPLATES, ARRAYS):
        path.mkdir(parents=True, exist_ok=True)
    if sha256_file(RESULTS / "registration_a.zip") != ACCEPTED_REGISTRATION_A:
        raise RuntimeError("Registration A hash changed")
    _historical_acquisition()
    _start_budget()
    free = os.statvfs(ROOT).f_bavail * os.statvfs(ROOT).f_frsize
    if free < 40 * 1024 ** 3:
        raise RuntimeError(f"disk free {free} is below 40 GiB")
    started = time.perf_counter()
    sources = recover_sources()
    ledger_add("additional_source_acquisition", time.perf_counter() - started)
    _freeze_continuation()
    try:
        sources = _canonicalize(sources)
    except RuntimeError as exc:
        if "resource budget" in str(exc):
            _blocked("canonicalization", str(exc))
            return
        raise
    command = encode_command(Path("LONG_OR_RESET_INPUT.yuv"), Path("OUTPUT.mp4"), 1920, 1080, PROFILE)
    template_bundles = bundles()
    if not (RESULTS / "registration_b.zip").exists():
        freeze_hash = freeze_b(sources, command)
        _verify_zip(RESULTS / "registration_b.zip")
    else:
        freeze_hash = read_json(RESULTS / "registration_b_record.json")["sha256"]
        if sha256_file(RESULTS / "registration_b.zip") != freeze_hash:
            raise RuntimeError("Registration B hash changed after it was recorded")
    payload_path = RESULTS / "media_payload.json"
    if payload_path.exists():
        payload = read_json(payload_path)
    else:
        encode_started = time.perf_counter()
        try:
            payload = encode_and_fingerprint(sources)
        except RuntimeError as exc:
            if "resource budget" in str(exc):
                _blocked("encoding_or_fingerprints", str(exc))
                return
            raise
        elapsed = time.perf_counter() - encode_started
        encoding = decoding = fingerprints = 0.0
        for recording in payload["recordings"]:
            timings = recording.get("timings") or {}
            encoding += float(timings.get("encoding", 0.0))
            decoding += float(timings.get("decoding", 0.0))
            fingerprints += float(timings.get("fingerprints", 0.0))
        ledger_add("encoding", encoding)
        ledger_add("decoding", decoding)
        ledger_add("fingerprints", fingerprints)
        ledger_add("media_wall_clock", elapsed)
        slim = []
        for recording in payload["recordings"]:
            copied = dict(recording)
            copied["seeds"] = {"stored_in": f"research/R8B/private/seeds/{recording['encoder'][0]['recording_id']}.json"}
            slim.append(copied)
        write_json(payload_path, {"recordings": slim})
    restored = []
    for recording in payload["recordings"]:
        item = dict(recording)
        seeds = item.get("seeds")
        if not isinstance(seeds, dict) or "L0" not in seeds:
            item["seeds"] = read_json(PRIVATE / "seeds" / f"{recording['encoder'][0]['recording_id']}.json")
        restored.append(item)
    payload = {"recordings": restored}
    fingerprints, windows, encoders = _flatten(payload)
    write_csv(RESULTS / "encoder_manifest.csv", _plain(encoders))
    write_csv(RESULTS / "window_manifest.csv", _plain([row for row in windows if row.get("representation") != "GRAIN_SUMMARY"]))
    write_csv(RESULTS / "grain_difference_summary.csv", _plain([row for row in windows if row.get("representation") == "GRAIN_SUMMARY"]))
    write_csv(RESULTS / "fingerprint_manifest.csv", _plain([{key: value for key, value in row.items() if key != "absolute_path"} for row in fingerprints]))
    numeric_started = time.perf_counter()
    labeled, isolation = _score(fingerprints, template_bundles)
    isolation = _audit_isolation(isolation)
    isolation["same_bitstream"] = _same_bitstream(encoders)
    write_csv(RESULTS / "observed_hypothesis_scores.csv", _plain(labeled))
    seeds = seed_validation(payload["recordings"])
    write_csv(PRIVATE / "seed_validation.csv", _plain(seeds))
    pairs, contrasts = pair_tables(fingerprints, sources)
    write_csv(RESULTS / "pair_cfea_scores.csv", _plain(pairs))
    write_csv(RESULTS / "temporal_origin_contrasts.csv", _plain(contrasts))
    write_csv(RESULTS / "leave_one_device_out.csv", _plain(leave_one_device_out(contrasts)))
    write_csv(RESULTS / "contrast_counterexamples.csv", _plain([row for row in contrasts if str(row["matched_exceeds_mismatched"]) not in {"True", "true", "1"}]))
    reversals = reversal_rows(labeled, sources)
    write_csv(RESULTS / "matched_content_reversal.csv", _plain(reversals))
    for row in reversals:
        for key in ("matched_content_hypothesis_reversal", "l0_h0_supported", "l128_h128_supported", "l128_h0_supported", "r0_h0_supported", "r0_h128_supported", "l0_h128_supported"):
            row[key] = str(row[key]) in {"True", "true", "1"}
    write_csv(RESULTS / "reversal_counterexamples.csv", _plain([row for row in reversals if row["condition"] == PRIMARY_SUPPORT and not row["matched_content_hypothesis_reversal"]]))
    ledger_add("numerical_evaluation", time.perf_counter() - numeric_started)
    gates = _gates(sources, reversals, seeds, contrasts, isolation, freeze_hash)
    write_json(RESULTS / "gate_ledger.json", gates)
    status = _status(gates, sources)
    write_json(RESULTS / "execution_status.json", {"status": status, "utc": utc_now(), "manuscript_writing_authorized": False, "gates_pending_replay": True})
    _reports(status, gates, reversals, contrasts)
    (REPORTS / "REPRODUCTION.md").write_text(
        "\n".join([
            "# Reproduction",
            "",
            "Run research/R8B/replay/replay.py outside this workspace.",
            "Arguments are the four PRIV12_R8B_CONTINUE zip files.",
            "The replay checks CRCs, payload hashes, every CCEV control score, hypothesis reversals, CFEA components, pair labels, both contrasts, and device-level sensitivity.",
            "FloreView originals are CC BY-SA 4.0 and are not redistributed.",
        ]) + "\n",
        encoding="utf-8",
    )
    _r8a_closure()
    package_started = time.perf_counter()
    _package_continuation()
    first = _replay({
        "handoff": ROOT / "PRIV12_R8B_CONTINUE_PI_HANDOFF.zip",
        "bitstreams": ROOT / "PRIV12_R8B_CONTINUE_BITSTREAMS.zip",
        "fingerprints": ROOT / "PRIV12_R8B_CONTINUE_FINGERPRINTS.zip",
        "reproducibility": ROOT / "PRIV12_R8B_CONTINUE_REPRODUCIBILITY.zip",
    })
    write_json(RESULTS / "standalone_replay_result.json", first)
    gates = _gates(sources, reversals, seeds, contrasts, isolation, freeze_hash)
    status = _status(gates, sources)
    write_json(RESULTS / "gate_ledger.json", gates)
    write_json(RESULTS / "execution_status.json", {
        "status": status,
        "utc": utc_now(),
        "manuscript_writing_authorized": False,
        "replay_passed": bool(first.get("passed")),
        "max_abs_replay_error": first.get("max_abs_error"),
    })
    _reports(status, gates, reversals, contrasts)
    _package_continuation()
    confirmation = _replay({
        "handoff": ROOT / "PRIV12_R8B_CONTINUE_PI_HANDOFF.zip",
        "bitstreams": ROOT / "PRIV12_R8B_CONTINUE_BITSTREAMS.zip",
        "fingerprints": ROOT / "PRIV12_R8B_CONTINUE_FINGERPRINTS.zip",
        "reproducibility": ROOT / "PRIV12_R8B_CONTINUE_REPRODUCIBILITY.zip",
    })
    if not confirmation.get("passed"):
        raise RuntimeError("confirmation replay failed")
    write_json(ROOT / "PRIV12_R8B_CONTINUE_REPLAY_CONFIRMATION.json", confirmation)
    ledger_add("integrity_and_packaging", time.perf_counter() - package_started)
    log(status)


if __name__ == "__main__":
    main()
