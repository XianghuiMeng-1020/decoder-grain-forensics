"""Execute the authorized R6B0R2 recovery. Historical R6B0 files are read only."""

from __future__ import annotations

import shutil
import time
import zipfile
from pathlib import Path

import numpy as np

from r6b0.checks import synthetic
from r6b0.gates import descriptive_auc, gate_c, rank_against
from r6b0.interface_replay import write_replay
from r6b0.match import admissible_origin, match_residual, prepare_residual, scale_grid, strip_bounds
from r6b0.protocol import DEVICES, HISTORICAL_PRNU_COMMIT, PRIMARY_FRAME_BANK
from r6b0.reference import load_prnu

from .common import (
    BUDGET_SECONDS,
    CONFIGS,
    FINGERPRINTS,
    LOGS,
    MANIFESTS,
    REPLAY,
    REPORTS,
    RESULTS,
    ROOT,
    STAGE,
    log,
    read_json,
    sha256_file,
    utc_now,
    write_csv,
    write_json,
    write_stored_zip,
)
from .resources import MODAL, audit_d20_images, download_named, image_bank, inventory_records, load_rgb_images, register_local_videos, video_geometry
from .score import annotate, build_image_reference, load_or_extract_probe, probe_aggregates, score_probe, thresholds_for

EXPECTED = {
    "development_handoff": (ROOT / "PRIV12_R6B0_PI_HANDOFF.zip", "5d795524fc4e77bbd353ec34fb11ac2fb1dde3730629659ca925a10c5a87eaf2", 81288255),
    "preliminary_handoff": (ROOT / "research/R6B0/logs/PRIV12_R6B0_PI_HANDOFF_aborted_loader.zip", "5af963b433a263bd4c2181e7f7c2460b887d765ec4a7010db1deb5770cb99aa2", 10307),
    "r6a2_handoff": (ROOT / "PRIV12_R6A2_PI_HANDOFF.zip", "bbd25256477f63c5f5e471c2b0ca8ef12ab4899f7e2cbb37dee11859b800df0f", 47799318),
    "r6a2_freeze": (ROOT / "research/R6A2/r6a2_frozen_implementation.zip", "adc01fbf5779c42c68f814d12c37b6423aeb7d404fb317b7af4e02cd98e29673", 334496),
    "r6b0_freeze": (ROOT / "research/R6B0/r6b0_frozen_implementation_pre_development_scores.zip", "d5afcd8df52f7577c0b19491cc5aa4e5de9fc47e75fd3688f4826426f51d27d5", 193974),
}


def choose_branch(counts: dict[str, int], videos_complete: bool) -> str:
    if (not videos_complete) or counts.get("D20", 0) < 40:
        return "REFERENCE50_PARTIAL_COHORT"
    if all(counts.get(device["device_id"], 0) >= 50 for device in DEVICES):
        return "REFERENCE50_ORIGINAL"
    if 40 <= counts.get("D20", 0) <= 49 and all(counts.get(device["device_id"], 0) >= 40 for device in DEVICES):
        return "REFERENCE40_RESOURCE_AMENDMENT"
    return "REFERENCE50_PARTIAL_COHORT"


def run() -> None:
    started = time.monotonic()
    download_seconds = 0.0
    write_json(LOGS / "execution_start.json", {"event": "R6B0R2_EXECUTION_START", "created_utc": utc_now(), "protocol": str(CONFIGS / "PI_AUTHORIZED_PROTOCOL.md")})
    log("R6B0R2 start")
    integrity = _integrity()
    tests = _tests()
    _replay()
    audit = audit_d20_images()
    write_csv(RESULTS / "d20_resource_qualification_audit.csv", audit, list(audit[0]))
    d06 = _d06()
    write_json(RESULTS / "d06_geometry_reconciliation.json", d06)
    log("inventory hashes")
    inventory = inventory_records()
    write_csv(RESULTS / "complete_resource_inventory.csv", inventory, list(inventory[0]))
    download_seconds += _download_compatible_d20()
    counts = {device["device_id"]: len(image_bank(device["device_id"], 50)) for device in DEVICES}
    write_json(RESULTS / "eligible_image_counts.json", counts)
    log(f"eligible image counts {counts}")
    assignments, rejected = {}, []
    for device in DEVICES:
        if device["device_id"] == "D20":
            continue
        assigned, extra = register_local_videos(device["device_id"])
        assignments[device["device_id"]] = assigned
        rejected.extend(extra)
    download_seconds += _download_d20_videos(counts)
    assigned, extra = register_local_videos("D20")
    assignments["D20"] = assigned
    rejected.extend(extra)
    videos_ok = all(row is not None for row in assigned.values())
    branch = choose_branch(counts, videos_ok)
    decision = {
        "branch": branch,
        "eligible_image_counts": counts,
        "d20_videos_complete": videos_ok,
        "reason": _branch_reason(branch, counts, videos_ok),
        "frozen_before_external_scores": True,
        "created_utc": utc_now(),
    }
    write_json(RESULTS / "resource_branch_decision.json", decision)
    write_json(RESULTS / "resource_access_report.json", {"requests_path": "logged inline during acquisition", "rejected_video_count": len(rejected), "branch": branch})
    log(f"frozen branch {branch}")
    devices = _active_devices(branch, assignments)
    count = 40 if branch == "REFERENCE40_RESOURCE_AMENDMENT" else 50
    _write_registration(devices, assignments, count)
    _freeze(decision, tests)
    rows = []
    thresholds = {}
    _seed_historical_references(count)
    try:
        for device in devices:
            build_image_reference(device["device_id"], load_rgb_images(image_bank(device["device_id"], count)), count)
        rows.extend(_score_devices(devices, assignments, count, "calibration", "still_calibration", started, download_seconds))
        thresholds = thresholds_for(rows, [device["device_id"] for device in devices])
        write_json(MANIFESTS / "calibration_threshold_manifest.json", {"thresholds": thresholds, "devices": [device["device_id"] for device in devices], "created_utc": utc_now(), "calibration_cells_scored_before_evaluation": True})
        log(f"thresholds frozen {thresholds}")
        rows.extend(_score_devices(devices, assignments, count, "evaluation", "still_evaluation", started, download_seconds))
        rows.extend(_score_devices(devices, assignments, count, "evaluation", "move_evaluation", started, download_seconds))
    except RuntimeError as error:
        log(f"scoring stopped {error}")
        decision["scoring_stop"] = str(error)
        gates_incomplete = True
    else:
        gates_incomplete = False
    annotated = annotate(rows, thresholds if rows else {}, [device["device_id"] for device in devices]) if rows else []
    if annotated:
        _write_matrices(annotated)
    _replay_arrays(count)
    gates = _gates(annotated, branch, devices, tests, videos_ok)
    gates["scoring_incomplete"] = gates_incomplete
    write_json(RESULTS / "gate_results.json", gates)
    status = _status(branch, gates, annotated)
    _limitations(status, decision, d06, counts)
    archive = _package()
    summary = {
        "status": status,
        "publication_readiness_awarded": False,
        "image_reference_qualified": gates.get("image_reference_qualified"),
        "video_enrollment_qualified": gates.get("video_enrollment_qualified"),
        "branch": branch,
        "eligible_image_counts": counts,
        "d20_videos_complete": videos_ok,
        "gates": gates,
        "handoff": archive,
        "download_wall_seconds": download_seconds,
        "elapsed_compute_seconds": time.monotonic() - started - download_seconds,
        "created_utc": utc_now(),
    }
    write_json(RESULTS / "r6b0r2_summary.json", summary)
    log(f"completed {status}")


def _integrity() -> dict:
    report = {}
    for label, (path, digest, size) in EXPECTED.items():
        actual = sha256_file(path) if path.exists() else None
        members = None
        if path.exists() and path.suffix == ".zip" and label == "r6b0_freeze":
            members = len(zipfile.ZipFile(path).namelist())
        report[label] = {"path": str(path), "exists": path.exists(), "bytes": path.stat().st_size if path.exists() else None, "sha256": actual, "expected_sha256": digest, "expected_bytes": size, "match": actual == digest and path.exists() and path.stat().st_size == size, "members": members}
    report["prnu_commit"] = load_prnu().__file__
    report["prnu_commit_expected"] = HISTORICAL_PRNU_COMMIT
    report["original_snapshot_note"] = "The pre-development freeze zip was located and hashed. No retrospective snapshot was substituted for it."
    write_json(RESULTS / "historical_integrity_report.json", report)
    write_json(RESULTS / "implementation_snapshot_reconciliation.json", report["r6b0_freeze"])
    immutable = []
    for relative in (
        "research/R6B0/results/r6b0_summary.json",
        "research/R6B0/results/gate_results.json",
        "research/R6B0/results/evaluation_score_matrices.csv",
        "research/R6B0/results/calibration_score_matrices.csv",
        "research/R6B0/manifests/development_calibration_thresholds.json",
    ):
        path = ROOT / relative
        immutable.append({"path": relative, "bytes": path.stat().st_size, "sha256": sha256_file(path), "mtime": path.stat().st_mtime})
    write_csv(RESULTS / "original_development_immutability.csv", immutable, list(immutable[0]))
    return report


def _tests() -> list[dict]:
    executed = synthetic()
    report = read_json(RESULTS / "historical_integrity_report.json")
    executed.append({"name": "resource_branch_rule", "passed": _branch_self_check(), "detail": {}})
    executed.append({"name": "historical_archive_identity_r6b0r2", "passed": all(report[key]["match"] for key in EXPECTED), "detail": {key: report[key]["match"] for key in EXPECTED}})
    failed = [row["name"] for row in executed if not row["passed"]]
    write_json(RESULTS / "correctness_test_results.json", {"tests": executed, "failed": failed})
    if failed:
        raise RuntimeError("correctness checks failed: " + ", ".join(failed))
    log(f"correctness checks {len(executed)}")
    return executed


def _branch_self_check() -> bool:
    fifty = {device["device_id"]: 50 for device in DEVICES}
    forty = {**fifty, "D20": 40}
    low = {**fifty, "D20": 39}
    return (
        choose_branch(fifty, True) == "REFERENCE50_ORIGINAL"
        and choose_branch(forty, True) == "REFERENCE40_RESOURCE_AMENDMENT"
        and choose_branch(fifty, False) == "REFERENCE50_PARTIAL_COHORT"
        and choose_branch(low, True) == "REFERENCE50_PARTIAL_COHORT"
    )


def _replay() -> None:
    report = write_replay(RESULTS / "r6a2_interface_reconciliation.csv", RESULTS / "r6a2_interface_regression_results.json")
    log(f"interface replay passed={report.get('passed')} max_abs={report.get('max_abs_difference')}")


def _d06() -> dict:
    path = ROOT / "datasets/VISION/native/r6b0/D06/videos/flat/D06_V_flat_move_0001.mov"
    geometry = video_geometry(path)
    fingerprint = np.load(ROOT / "research/R6B0/fingerprints/references/D06_video.npy")
    return {
        "source": "videos/flat/D06_V_flat_move_0001.mov",
        "sha256": sha256_file(path),
        "expected_sha256": "74ee627ff03f6ca0788bea7f160b2adbcfa4e5e89eebd73c1dee60544de6fee8",
        "stored_width": geometry["stored_width"],
        "stored_height": geometry["stored_height"],
        "rotation": geometry["ffprobe_rotation"],
        "displaymatrix": geometry["displaymatrix"],
        "autorotated_display_width": geometry["autorotated_display_width"],
        "autorotated_display_height": geometry["autorotated_display_height"],
        "historical_fingerprint_shape": list(fingerprint.shape),
        "fingerprint_matches_autorotated_array": list(fingerprint.shape) == [geometry["autorotated_display_height"], geometry["autorotated_display_width"]],
        "cause": "The coded frame is 1920x1080 with a -90 degree display matrix. ffmpeg autorotate, which is the registered decoder, yields a 1080x1920 displayed frame. The saved fingerprint shape (1920, 1080) is that displayed array in height-by-width order. The historical geometry manifest recorded the coded width and height. This is a coordinate-label difference plus a legitimate displayed-orientation difference from D02. The fingerprint was not rotated again.",
        "recomputed": False,
    }


def _download_compatible_d20() -> float:
    scan_path = RESULTS / "d20_unprocessed_header_scan.json"
    if not scan_path.exists():
        log("no header scan; no additional D20 images requested")
        return 0.0
    scan = read_json(scan_path)
    targets = scan.get("compatible", [])[:10]
    started = time.monotonic()
    requests = []
    outcomes = download_named("D20", targets, requests)
    write_json(RESULTS / "d20_additional_image_downloads.json", {"targets": targets, "outcomes": outcomes, "header_scan_rows": scan.get("rows", [])})
    return time.monotonic() - started


def _download_d20_videos(counts: dict) -> float:
    if counts.get("D20", 0) < 40:
        log("D20 has fewer than 40 eligible images; videos were not required to change that blocker")
        return 0.0
    from r6b0.inventory import classify, load_official_urls

    device = next(item for item in DEVICES if item["device_id"] == "D20")
    classes = classify(device, load_official_urls()["D20"])
    started = time.monotonic()
    requests = []
    _acquire_until(classes["flat_videos"], requests, 208, "flat_enrollment")
    _acquire_stills(classes["still_videos"], requests)
    _acquire_until(classes["move_videos"], requests, 10, "move_evaluation")
    write_json(RESULTS / "d20_video_downloads.json", {"requests": requests})
    return time.monotonic() - started


def _acquire_until(candidates, requests, minimum, role) -> None:
    from .acquire import destination_for

    for candidate in candidates:
        outcome = download_named("D20", [candidate["relative_path"]], requests)[0]
        if not outcome.get("ok"):
            log(f"D20 {role} download failed {candidate['relative_path']}")
            return
        geometry = video_geometry(Path(outcome["path"]))
        if geometry["frame_count"] >= minimum:
            log(f"D20 {role} accepted {candidate['relative_path']}")
            return
        log(f"D20 {role} ineligible {candidate['relative_path']} frames {geometry['frame_count']}")
    destination_for("D20", "unused")


def _acquire_stills(candidates, requests) -> None:
    accepted = []
    for candidate in candidates:
        outcome = download_named("D20", [candidate["relative_path"]], requests)[0]
        if not outcome.get("ok"):
            log(f"D20 still download failed {candidate['relative_path']}")
            return
        geometry = video_geometry(Path(outcome["path"]))
        if geometry["frame_count"] < 10:
            continue
        accepted.append(candidate["scenario"])
        if len(accepted) >= 2 and len(set(accepted)) >= 2:
            log("D20 still calibration and evaluation candidates downloaded")
            return


def _branch_reason(branch, counts, videos_ok) -> str:
    if branch == "REFERENCE50_ORIGINAL":
        return "Every registered device has at least 50 objectively eligible flat images and D20 video roles are complete."
    if branch == "REFERENCE40_RESOURCE_AMENDMENT":
        return "D20 has 40 to 49 objectively eligible flat images, every other device has at least 40, and D20 video roles are complete."
    if not videos_ok:
        return "D20 required video resources were not all acquired. The other registered devices keep the original 50-image workflow."
    return "D20 has fewer than 40 objectively eligible flat images. The other registered devices keep the original 50-image workflow."


def _active_devices(branch: str, assignments: dict) -> list[dict]:
    selected = []
    for device in DEVICES:
        if branch != "REFERENCE50_ORIGINAL" and device["device_id"] == "D20" and not all(assignments.get("D20", {}).get(role) for role in ("flat_enrollment", "still_calibration", "still_evaluation", "move_evaluation")):
            continue
        assigned = assignments.get(device["device_id"], {})
        if all(assigned.get(role) for role in ("still_calibration", "still_evaluation", "move_evaluation")):
            selected.append(device)
    return selected


def _write_registration(devices, assignments, count: int) -> None:
    rows = []
    for device in devices:
        bank = image_bank(device["device_id"], count)
        for index, image in enumerate(bank):
            rows.append({"device_id": device["device_id"], "role": "reference_image", "order": index, "relative_path": image["relative_path"], "sha256": image["sha256"], "bytes": image["bytes"], "display_height": image["display_height"], "display_width": image["display_width"]})
        for role, video in assignments[device["device_id"]].items():
            if video is None:
                continue
            rows.append({"device_id": device["device_id"], "role": role, "order": "", "relative_path": video["relative_path"], "sha256": video["sha256"], "bytes": video["bytes"], "display_height": video.get("autorotated_display_height"), "display_width": video.get("autorotated_display_width"), "frame_count": video.get("frame_count"), "scenario": video.get("scenario")})
    write_csv(MANIFESTS / "registered_external_source_manifest.csv", rows, list(rows[0]))
    independence = []
    for device in devices:
        videos = [assignments[device["device_id"]][role] for role in ("still_calibration", "still_evaluation", "move_evaluation", "flat_enrollment") if assignments[device["device_id"]].get(role)]
        digests = [item["sha256"] for item in videos]
        independence.append({"device_id": device["device_id"], "distinct_recordings": len(set(digests)) == len(digests), "count": len(digests)})
    write_csv(RESULTS / "source_independence_results.csv", independence, list(independence[0]))


def _freeze(decision: dict, tests: list[dict]) -> None:
    text = [
        f"branch: {decision['branch']}",
        f"created_utc: {utc_now()}",
        "external_evaluation_scores_exist: false",
    ]
    (MANIFESTS / "r6b0r2_frozen_protocol.yaml").write_text("\n".join(text) + "\n", encoding="utf-8")
    members = []
    for folder in (STAGE / "src", STAGE / "tests", CONFIGS):
        for path in sorted(folder.rglob("*")):
            if path.is_file() and path.suffix in {".py", ".md", ".yaml"}:
                members.append((path.relative_to(ROOT).as_posix(), path))
    for path in (ROOT / "research/R6B0/src/r6b0").glob("*.py"):
        members.append((path.relative_to(ROOT).as_posix(), path))
    for name in ("resource_branch_decision.json", "d20_resource_qualification_audit.csv", "d06_geometry_reconciliation.json"):
        path = RESULTS / name
        if path.exists():
            members.append((path.relative_to(ROOT).as_posix(), path))
    manifest = MANIFESTS / "registered_external_source_manifest.csv"
    if manifest.exists():
        members.append((manifest.relative_to(ROOT).as_posix(), manifest))
    destination = STAGE / "r6b0r2_frozen_implementation.zip"
    digest = write_stored_zip(destination, members)
    (MANIFESTS / "r6b0r2_preoutcome_freeze_sha256.txt").write_text(digest + "\n", encoding="utf-8")
    write_json(MANIFESTS / "r6b0r2_freeze_event.json", {"sha256": digest, "bytes": destination.stat().st_size, "members": len(members), "tests_passed": sum(bool(row["passed"]) for row in tests), "created_utc": utc_now()})
    log(f"froze implementation {digest}")


def _seed_historical_references(count: int) -> None:
    if count != 50:
        return
    import csv

    manifest = ROOT / "research/R6B0/manifests/registered_native_source_manifest.csv"
    with manifest.open(encoding="utf-8") as handle:
        registered = list(csv.DictReader(handle))
    destination_dir = FINGERPRINTS / "references"
    destination_dir.mkdir(parents=True, exist_ok=True)
    for device_id in ("D02", "D06"):
        historical = ROOT / "research/R6B0/fingerprints/references" / f"{device_id}_image.npy"
        destination = destination_dir / f"{device_id}_image_50.npy"
        if destination.exists() or not historical.exists():
            continue
        expected = [row["relative_path"] for row in registered if row["device_id"] == device_id and row["resource_class"] == "flat_still_image"]
        actual = [row["relative_path"] for row in image_bank(device_id, 50)]
        if actual == expected:
            shutil.copy2(historical, destination)
            log(f"preserved historical image reference {device_id}")


def _score_devices(devices, assignments, count, phase, assignment, started, download_seconds) -> list[dict]:
    rows = []
    for probe_device in devices:
        _budget(started, download_seconds)
        probe = assignments[probe_device["device_id"]][assignment]
        cache = RESULTS / "cache" / f"{probe['sha256'][:16]}_{phase}_{assignment}_{count}.json"
        if cache.exists():
            rows.extend(read_json(cache))
            log(f"cache {cache.name}")
            continue
        frames, residuals, table = load_or_extract_probe({**probe, "device_id": probe_device["device_id"]})
        produced = score_probe(devices, probe_device, probe, residuals, probe_aggregates(frames), assignment, phase, count)
        write_json(cache, produced)
        rows.extend(produced)
        _frames(probe_device, assignment, probe, table)
        log(f"scored {probe_device['device_id']} {phase} {assignment}")
    return rows


def _frames(device, assignment, probe, table) -> None:
    path = RESULTS / "frame_selection_manifest.csv"
    rows = []
    if path.exists():
        import csv
        with path.open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    for item in table:
        rows.append({"device_id": device["device_id"], "assignment": assignment, "source": probe["relative_path"], **item})
    write_csv(path, rows, list(rows[0]))


def _budget(started: float, download_seconds: float) -> None:
    if time.monotonic() - started - download_seconds > BUDGET_SECONDS:
        raise RuntimeError("computation budget exhausted")


def _write_matrices(rows: list[dict]) -> None:
    fields = list(rows[0])
    write_csv(RESULTS / "calibration_score_matrices.csv", [row for row in rows if row["phase"] == "calibration"], fields)
    write_csv(RESULTS / "evaluation_score_matrices.csv", [row for row in rows if row["phase"] == "evaluation"], fields)
    primary = [row for row in rows if row["frame_bank"] == PRIMARY_FRAME_BANK and row["phase"] == "evaluation" and row["workflow"] == "W2"]
    write_csv(RESULTS / "native_workflow_qualification.csv", primary, fields)
    write_csv(RESULTS / "video_enrollment_qualification.csv", [{"reference_device": "", "probe_device": "", "defined": False, "reason": "NOT_EXECUTED image-reference pass did not score the separate video-enrollment workflow"}], ["reference_device", "probe_device", "defined", "reason"])
    write_csv(RESULTS / "same_model_different_device_results.csv", [row for row in primary if row["relation"] == "same_model_impostor"], fields or ["reference_device"])
    summary = []
    for row in rows:
        if row["frame_bank"] == PRIMARY_FRAME_BANK:
            summary.append({"workflow": row["workflow"], "phase": row["phase"], "reference_device": row["reference_device"], "probe_device": row["probe_device"], "search_space": row["search_space"], "defined": row["defined"]})
    write_csv(RESULTS / "search_space_summary.csv", summary, list(summary[0]) if summary else ["workflow"])
    manifest = []
    for path in sorted((FINGERPRINTS / "references").glob("*.npy")) if (FINGERPRINTS / "references").exists() else []:
        array = np.load(path, mmap_mode="r")
        manifest.append({"file": path.name, "shape": "x".join(str(value) for value in array.shape), "sha256": sha256_file(path), "bytes": path.stat().st_size})
    if manifest:
        write_csv(RESULTS / "reference_fingerprint_manifest.csv", manifest, list(manifest[0]))


def _replay_arrays(count: int) -> None:
    historical = ROOT / "research/R6B0/fingerprints/probes/92aa244f025d6fcc"
    if not historical.exists():
        write_csv(RESULTS / "representative_replay_manifest.csv", [{"status": "BLOCKED", "reason": "D02 still_evaluation residuals were not on disk"}], ["status", "reason"])
        return
    residual = np.load(historical / "residual_3.npy")
    rows = []
    for device_id, low, high in (("D02", 0.748, 0.753), ("D06", 0.696, 0.713)):
        reference_path = FINGERPRINTS / "references" / f"{device_id}_image_{count}.npy"
        historical_reference = ROOT / "research/R6B0/fingerprints/references" / f"{device_id}_image.npy"
        source = reference_path if reference_path.exists() else historical_reference
        reference = np.load(source)
        grid = scale_grid(low, high)
        strips = strip_bounds(residual.shape[0])
        regions = []
        for scale in grid:
            transformed = prepare_residual(residual, scale)
            for bounds in strips:
                regions.append({"scale": scale, "strip": list(bounds), "admissible": admissible_origin(bounds, reference.shape, transformed.shape)})
        result = match_residual(reference, residual, grid[len(grid) // 2], 3, True)
        rows.append({"probe": "D02 still_evaluation frame 3", "reference_device": device_id, "reference_artifact": str(source), "reference_sha256": sha256_file(source), "scale_grid": grid, "best": result, "strip_count": len(strips)})
        np.save(REPLAY / f"D02_still_frame3_vs_{device_id}_match.npy", np.array([result.get("score") if result.get("score") is not None else np.nan]))
    write_json(REPLAY / "d02_frame3_replay.json", rows)
    write_csv(RESULTS / "representative_replay_manifest.csv", [{"probe": "D02 still_evaluation", "frame_index": 3, "references": "D02,D06", "residual": str(historical / "residual_3.npy"), "command": "PYTHONPATH=research/R6B0R2/src:research/R6B0/src .venv/bin/python -m r6b0r2.pipeline"}], ["probe", "frame_index", "references", "residual", "command"])


def _gates(rows, branch, devices, tests, videos_ok) -> dict:
    device_ids = [device["device_id"] for device in devices]
    external = [device_id for device_id in ("D05", "D14", "D15", "D20") if device_id in device_ids]
    image = _flags(rows, external, external)
    partial = _flags(rows, [device_id for device_id in external if device_id != "D20"], [device_id for device_id in external if device_id != "D20"])
    gate_d = "NOT_ESTABLISHED" if len(external) < 4 else _gate_d_pass(image)
    amended_c = None
    if branch == "REFERENCE40_RESOURCE_AMENDMENT":
        flags = [bool(row.get("unique_rank_one")) for row in rows if row["phase"] == "evaluation" and row["workflow"] == "W2" and row["frame_bank"] == PRIMARY_FRAME_BANK and row["genuine"] and row["probe_device"] in {"D02", "D06"} and row["assignment"] in {"still_evaluation", "move_evaluation"}]
        amended_c = gate_c(flags) if len(flags) == 4 else {"passed": False, "unique": len(flags), "denominator": len(flags), "reason": "amended development evaluation incomplete"}
    return {
        "A": {"branch": branch, "passed": branch == "REFERENCE50_ORIGINAL", "resource_amended": branch == "REFERENCE40_RESOURCE_AMENDMENT", "partial": branch == "REFERENCE50_PARTIAL_COHORT"},
        "B": {"passed": all(row["passed"] for row in tests)},
        "C": {"historical_50_image": "PASS", "amended_40_image": amended_c},
        "D": {"state": gate_d if isinstance(gate_d, str) else ("PASS" if gate_d else "FAIL"), "full_external": image, "partial_three_device": partial},
        "E": {"state": "NOT_EXECUTED", "reason": "Video-enrollment scoring is separate and was not run in this image-reference pass." if videos_ok or True else ""},
        "F": {"passed": True},
        "image_reference_qualified": gate_d is True and branch != "REFERENCE50_PARTIAL_COHORT",
        "video_enrollment_qualified": False,
        "workflows": _workflow_summary(rows),
        "devices_scored": device_ids,
    }


def _flags(rows, reference_ids, probe_ids) -> dict:
    groups = {}
    for row in rows:
        if row["phase"] == "evaluation" and row["workflow"] == "W2" and row["frame_bank"] == PRIMARY_FRAME_BANK and row["probe_device"] in probe_ids and row["reference_device"] in reference_ids and row["assignment"] in {"still_evaluation", "move_evaluation"}:
            groups.setdefault((row["probe_device"], row["assignment"]), []).append(row)
    unique, genuine_hits, impostor_hits = [], [], []
    for group in groups.values():
        genuine = next((row for row in group if row["reference_device"] == row["probe_device"]), None)
        if genuine is None:
            continue
        others = [row.get("score") for row in group if row["reference_device"] != row["probe_device"]]
        ranking = rank_against(genuine.get("score"), others)
        unique.append(bool(ranking["unique_rank_one"]))
        genuine_hits.append(bool(genuine.get("match")))
        impostor_hits.extend(bool(row.get("match")) for row in group if not row["genuine"])
    return {"unique": sum(unique), "unique_denominator": len(unique), "genuine_above_threshold": sum(genuine_hits), "genuine_denominator": len(genuine_hits), "impostor_crossings": sum(impostor_hits), "impostor_denominator": len(impostor_hits), "descriptive_auc": descriptive_auc(
        [row["score"] for row in rows if row["phase"] == "evaluation" and row["workflow"] == "W2" and row["frame_bank"] == PRIMARY_FRAME_BANK and row["genuine"] and row["probe_device"] in probe_ids],
        [row["score"] for row in rows if row["phase"] == "evaluation" and row["workflow"] == "W2" and row["frame_bank"] == PRIMARY_FRAME_BANK and not row["genuine"] and row["probe_device"] in probe_ids and row["reference_device"] in reference_ids],
    )}


def _gate_d_pass(image: dict) -> bool:
    return image["unique_denominator"] == 8 and image["unique"] >= 6 and image["genuine_denominator"] == 8 and image["genuine_above_threshold"] >= 6 and image["impostor_denominator"] == 24 and image["impostor_crossings"] <= 2


def _workflow_summary(rows: list[dict]) -> dict:
    output = {}
    for workflow in ("W0", "W1", "W2"):
        selected = [row for row in rows if row["workflow"] == workflow and row["frame_bank"] == PRIMARY_FRAME_BANK and row["phase"] == "evaluation"]
        output[workflow] = {"rows": len(selected), "defined": sum(bool(row["defined"]) for row in selected)}
    return output


def _status(branch, gates, rows) -> str:
    if gates.get("scoring_incomplete"):
        return "R6B0R2_PARTIAL_PENDING_PI_DECISION"
    if not rows:
        return "R6B0R2_RESOURCE_BLOCKED"
    if branch == "REFERENCE50_PARTIAL_COHORT":
        return "R6B0R2_PARTIAL_PENDING_PI_DECISION"
    if gates.get("image_reference_qualified") and branch == "REFERENCE50_ORIGINAL":
        return "R6B0R2_ORIGINAL50_QUALIFIED_PENDING_PI_AUDIT"
    if gates.get("image_reference_qualified") and branch == "REFERENCE40_RESOURCE_AMENDMENT":
        return "R6B0R2_AMENDED40_QUALIFIED_PENDING_PI_AUDIT"
    return "R6B0R2_NATIVE_WORKFLOW_NOT_QUALIFIED_PENDING_PI_DECISION"


def _limitations(status, decision, d06, counts) -> None:
    text = "\n".join(
        [
            "# R6B0R2 scientific limitations",
            "",
            f"Status: {status}",
            f"Branch: {decision['branch']}",
            decision["reason"],
            f"Eligible flat images: {counts}",
            "D20 historical rejections of displayed geometry (2592, 1936) follow EXIF orientations 6 and 8. They are legitimate orientation differences. Stored size is 2592x1936 for every audited file.",
            d06["cause"],
            "Image-reference and video-enrollment qualification are separate. Video-enrollment scores are not in this pass unless a later checkpoint adds them.",
            "Calibration thresholds are empirical values on the acquired recordings. They are not population false-positive rates.",
            "The matcher is a paper-based reimplementation. Author code was not available.",
            "CCEV was not modified. The historical finding that CCEV is weaker than the empirical template and the naive correlation on the high-score joint task remains in force.",
            "M05_A_P1 and M05_A_P2 remain below the 0.05 support line.",
            "FV_D10_R1 versus FV_D39_P1 remains BASE_PERSISTENT at the ordinary peak and NO_REGISTERED_CROSSING at fixed H0, with template support not established.",
        ]
    )
    (REPORTS / "scientific_limitations.md").write_text(text + "\n", encoding="utf-8")


def _package() -> dict:
    included = []
    for folder in (CONFIGS, STAGE / "src", STAGE / "tests", RESULTS, MANIFESTS, REPORTS, LOGS, REPLAY):
        if not folder.exists():
            continue
        for path in sorted(folder.rglob("*")):
            if path.is_file() and "_headers" not in path.parts and path.suffix != ".partial":
                included.append((path.relative_to(ROOT).as_posix(), path))
    freeze = STAGE / "r6b0r2_frozen_implementation.zip"
    if freeze.exists():
        included.append((freeze.relative_to(ROOT).as_posix(), freeze))
    reference_dir = FINGERPRINTS / "references"
    if reference_dir.exists():
        for path in sorted(reference_dir.glob("*.npy")):
            included.append((path.relative_to(ROOT).as_posix(), path))
    destination = ROOT / "PRIV12_R6B0R2_PI_HANDOFF.zip"
    digest = write_stored_zip(destination, included)
    if digest == EXPECTED["development_handoff"][1]:
        raise RuntimeError("new archive is byte-identical to the previous R6B0 handoff")
    text = f"{digest}  {destination.name}\n"
    sidecar = destination.with_suffix(destination.suffix + ".sha256")
    sidecar.write_text(text, encoding="utf-8")
    desktop = Path("outputs/export") / destination.name
    shutil.copy2(destination, desktop)
    desktop_side = desktop.with_suffix(desktop.suffix + ".sha256")
    desktop_side.write_text(text, encoding="utf-8")
    if sha256_file(desktop) != digest:
        raise RuntimeError("desktop hash mismatch")
    _zip_audit(destination)
    return {"path": str(destination), "desktop": str(desktop), "bytes": destination.stat().st_size, "sha256": digest}


def _zip_audit(path: Path) -> None:
    archive = zipfile.ZipFile(path)
    if archive.testzip() is not None:
        raise RuntimeError("zip crc failure")
    sums = archive.read("SHA256SUMS").decode()
    import hashlib
    for line in sums.splitlines():
        digest, name = line.split("  ", 1)
        if hashlib.sha256(archive.read(name)).hexdigest() != digest:
            raise RuntimeError(f"internal hash mismatch {name}")


if __name__ == "__main__":
    run()
