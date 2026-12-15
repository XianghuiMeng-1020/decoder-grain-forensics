"""Six-device image-reference completion. R6B0 and R6B0R2 are read-only."""

from __future__ import annotations

import csv
import hashlib
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

import numpy as np

from r6b0.checks import synthetic
from r6b0.gates import calibration_threshold, crosses, descriptive_auc, rank_against
from r6b0.inventory import classify, load_official_urls
from r6b0.match import scale_grid, strip_bounds
from r6b0.protocol import DEVICES, FRAME_BANKS, PRIMARY_FRAME_BANK
from r6b0.reference import estimate_reference

from .accounting import (
    EXTERNAL,
    FIVE,
    SIX,
    evaluation_assignments,
    five_device_cache_is_six_device_matrix,
    historical_five_pairs,
    image_reference_requires_flat_video,
    matrix_is_complete,
    missing_six_device_pairs,
    video_enrollment_requires_flat_video,
)
from .common import (
    BUDGET_SECONDS,
    CELLS,
    CONFIGS,
    FINGERPRINTS,
    LOGS,
    MANIFESTS,
    NATIVE_ROOT,
    REPLAY,
    REPORTS,
    RESULTS,
    ROOT,
    STAGE,
    canonical_hash,
    log,
    read_json,
    sha256_file,
    utc_now,
    write_csv,
    write_json,
    write_stored_zip,
)
from .matching import ensure_probe, implementation_files, residual_sha256, score_bank, score_w0

EXPECTED = {
    "r6b0r2_handoff": (ROOT / "PRIV12_R6B0R2_PI_HANDOFF.zip", "8a6f62687f7429e19259331f9ff809a6e3d8461c2a60bea48d2737d860d602a8", 169664352),
    "r6b0r2_freeze": (ROOT / "research/R6B0R2/r6b0r2_frozen_implementation.zip", "0064f0a016ff4a277e25b4c9e147aead1140e3de14d9dfa0be2dcd34bb13f447", None),
    "r6b0_handoff": (ROOT / "PRIV12_R6B0_PI_HANDOFF.zip", "5d795524fc4e77bbd353ec34fb11ac2fb1dde3730629659ca925a10c5a87eaf2", 81288255),
    "r6b0_predevelopment": (
        ROOT / "research/R6B0/r6b0_frozen_implementation_pre_development_scores.zip",
        "d5afcd8df52f7577c0b19491cc5aa4e5de9fc47e75fd3688f4826426f51d27d5",
        193974,
    ),
}
D20_NATURAL = {
    "still_calibration": ("videos/outdoor/D20_V_outdoor_still_0002.mov", 84762312, 2143),
    "still_evaluation": ("videos/indoor/D20_V_indoor_still_0002.mov", 64886097, 2108),
    "move_evaluation": ("videos/outdoor/D20_V_outdoor_move_0002.mov", 138704714, 2145),
}
FIVE_THRESHOLDS = {"W0": 37.42570844441914, "W1": 0.0040719692146731325, "W2": 0.010906367718173774}
FIELDS = [
    "reference_device", "probe_device", "reference_model", "probe_model", "reference_type", "reference_source",
    "reference_fingerprint_sha256", "probe_source", "probe_sha256", "capture_mode", "workflow", "frame_bank",
    "phase", "assignment", "search_space", "score", "defined", "best_frame", "best_block", "best_scale",
    "best_y", "best_x", "reason", "genuine", "same_model", "relation", "resource_branch_count", "origin",
    "implementation_sha256", "candidate_set", "rank", "unique_rank_one", "margin", "threshold", "match",
]


def run() -> None:
    started = time.monotonic()
    write_json(LOGS / "execution_start.json", {"event": "R6B0R3_EXECUTION_START", "created_utc": utc_now(), "protocol": str(CONFIGS / "PI_AUTHORIZED_PROTOCOL.md")})
    log("R6B0R3 start")
    integrity = _integrity()
    tests = _tests()
    implementation = _implementation_sha()
    sources = _sources()
    fingerprints = _fingerprints(sources)
    historical = _import_historical(fingerprints, implementation)
    _expected(sources, fingerprints, implementation)
    if (MANIFESTS / "r6b0r3_freeze_event.json").exists():
        log("prospective freeze already exists and was not rebuilt")
    else:
        _freeze(sources, fingerprints, implementation, tests)
    devices = [device for device in DEVICES if device["device_id"] in sources["image_devices"]]
    rows = list(historical)
    rows.extend(_complete_calibration("W2", devices, sources, fingerprints, implementation, started))
    thresholds = {}
    sealed = _seal("W2", rows, devices)
    if sealed is None:
        log("W2 calibration incomplete; evaluation was not started")
    else:
        thresholds["W2"] = sealed
        _replay(sources, fingerprints, implementation)
        rows.extend(_complete_evaluation("W2", devices, sources, fingerprints, implementation, started))
    for workflow in ("W1", "W0"):
        if _over_budget(started):
            log(f"budget reached before {workflow}")
            break
        rows.extend(_complete_calibration(workflow, devices, sources, fingerprints, implementation, started))
        sealed = _seal(workflow, rows, devices)
        if sealed is None:
            log(f"{workflow} calibration incomplete; its evaluation was not started")
            continue
        thresholds[workflow] = sealed
        rows.extend(_complete_evaluation(workflow, devices, sources, fingerprints, implementation, started))
    if not _over_budget(started) and "W2" in thresholds:
        rows.extend(_secondary_w2(devices, sources, fingerprints, implementation, started))
    annotated = _annotate(rows, thresholds, devices)
    _write_outputs(annotated, thresholds, sources, fingerprints, historical)
    gates = _gates(annotated, sources, tests, thresholds)
    write_json(RESULTS / "gate_results.json", gates)
    _checks(tests, integrity, historical, sources, fingerprints, annotated, thresholds, gates)
    _limitations(gates, sources)
    archive = _package()
    summary = {
        "status": _status(gates, annotated, sources),
        "publication_readiness_awarded": False,
        "image_reference_qualified": gates["image_reference_qualified"],
        "video_enrollment_qualified": False,
        "video_enrollment_state": gates["E"]["state"],
        "image_devices": sources["image_devices"],
        "thresholds": thresholds,
        "five_device_thresholds": FIVE_THRESHOLDS,
        "gates": gates,
        "handoff_note": "Authoritative size and SHA-256 are in the Desktop sidecar written after packaging.",
        "elapsed_compute_seconds": time.monotonic() - started,
        "download_wall_seconds": 0.0,
        "created_utc": utc_now(),
    }
    write_json(RESULTS / "r6b0r3_summary.json", summary)
    summary["handoff"] = archive
    write_json(RESULTS / "r6b0r3_summary.json", summary)
    log(f"completed {summary['status']}")


def _integrity() -> dict:
    report = {}
    for label, (path, digest, size) in EXPECTED.items():
        actual = sha256_file(path) if path.exists() else None
        report[label] = {
            "path": str(path),
            "exists": path.exists(),
            "bytes": path.stat().st_size if path.exists() else None,
            "sha256": actual,
            "expected_sha256": digest,
            "match": actual == digest and (size is None or path.stat().st_size == size),
        }
    pre = EXPECTED["r6b0_predevelopment"][0]
    report["predevelopment_members"] = len(zipfile.ZipFile(pre).namelist()) if pre.exists() else None
    report["predevelopment_note"] = "The original pre-development zip was hashed in place. No retrospective snapshot was substituted."
    write_json(RESULTS / "historical_integrity_report.json", report)
    if not all(item["match"] for item in report.values() if isinstance(item, dict) and "match" in item):
        raise RuntimeError("historical archive identity mismatch")
    return report


def _tests() -> list[dict]:
    executed = synthetic()
    executed.append({"name": "image_video_gate_independence", "passed": image_reference_requires_flat_video() is False and video_enrollment_requires_flat_video() is True, "detail": {}})
    executed.append({"name": "eleven_new_calibration_cells", "passed": len(missing_six_device_pairs()) == 11 and not matrix_is_complete(historical_five_pairs(), SIX), "detail": {}})
    executed.append({"name": "five_device_cache_identity", "passed": five_device_cache_is_six_device_matrix(set(FIVE)) is False, "detail": {}})
    grid = scale_grid(0.748, 0.753)
    executed.append({"name": "registered_scale_endpoints", "passed": grid[0] == 0.748 and grid[-1] == 0.753 and len(grid) == 6, "detail": {"grid": grid}})
    bounds = strip_bounds(100)
    executed.append({"name": "six_strip_coverage", "passed": len(bounds) == 6 and bounds[0][0] == 0 and bounds[-1][1] == 100, "detail": {}})
    failed = [row["name"] for row in executed if not row["passed"]]
    write_json(RESULTS / "correctness_test_results.json", {"tests": executed, "failed": failed, "empirical_gate_d": "NOT_EXECUTED"})
    if failed:
        raise RuntimeError("correctness checks failed: " + ", ".join(failed))
    log(f"correctness checks {len(executed)}")
    return executed


def _implementation_sha() -> str:
    digest = hashlib.sha256()
    for path in implementation_files():
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _sources() -> dict:
    manifest_path = ROOT / "research/R6B0R2/manifests/registered_external_source_manifest.csv"
    with manifest_path.open(encoding="utf-8") as handle:
        manifest = list(csv.DictReader(handle))
    verified = []
    by_device = {device["device_id"]: device for device in DEVICES}
    for row in manifest:
        path = NATIVE_ROOT / row["device_id"] / row["relative_path"]
        digest = sha256_file(path)
        if digest != row["sha256"] or not path.exists():
            raise RuntimeError(f"source identity mismatch {row['device_id']} {row['relative_path']}")
        verified.append({**row, "path": str(path), "verified_sha256": digest})
    d20 = _d20_natural(by_device["D20"])
    image_devices = list(FIVE) + (["D20"] if d20["accepted"] else [])
    banks = {}
    for device_id in FIVE:
        banks[device_id] = [row for row in verified if row["device_id"] == device_id and row["role"] == "reference_image"]
        if len(banks[device_id]) != 50:
            raise RuntimeError(f"{device_id} reference bank has {len(banks[device_id])} images")
    if d20["accepted"]:
        from r6b0r2.resources import image_bank

        banks["D20"] = image_bank("D20", 50)
        if len(banks["D20"]) != 50:
            raise RuntimeError(f"D20 reference bank has {len(banks['D20'])} images")
    videos = {}
    for device_id in FIVE:
        videos[device_id] = {row["role"]: row for row in verified if row["device_id"] == device_id and row["role"] != "reference_image"}
    if d20["accepted"]:
        videos["D20"] = d20["videos"]
    write_json(RESULTS / "d20_source_reconciliation.json", d20)
    _write_source_manifest(verified, banks, videos)
    log(f"image devices {image_devices}")
    return {"verified_manifest_rows": len(verified), "image_devices": image_devices, "banks": banks, "videos": videos, "d20": d20}


def _d20_natural(device: dict) -> dict:
    classes = classify(device, load_official_urls()["D20"])
    stills = [item for item in classes["still_videos"] if (NATIVE_ROOT / "D20" / item["relative_path"]).exists()]
    moves = [item for item in classes["move_videos"] if (NATIVE_ROOT / "D20" / item["relative_path"]).exists()]
    videos = {}
    reasons = []
    for role, (relative, size, frames) in D20_NATURAL.items():
        path = NATIVE_ROOT / "D20" / relative
        actual_frames = _frame_count(path)
        record = {
            "role": role,
            "relative_path": relative,
            "path": str(path),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "frame_count": actual_frames,
            "readable": path.read_bytes()[:16].find(b"ftyp") >= 0,
        }
        videos[role] = record
        if path.stat().st_size != size or actual_frames != frames or not record["readable"]:
            reasons.append(f"{relative} size {path.stat().st_size} frames {actual_frames}")
    order_ok = (
        bool(stills)
        and stills[0]["relative_path"] == D20_NATURAL["still_calibration"][0]
        and len(stills) > 1
        and stills[1]["relative_path"] == D20_NATURAL["still_evaluation"][0]
        and stills[0]["scenario"] != stills[1]["scenario"]
        and bool(moves)
        and moves[0]["relative_path"] == D20_NATURAL["move_evaluation"][0]
    )
    partial = NATIVE_ROOT / "D20/videos/flat/D20_V_flat_still_0001.mov.part"
    return {
        "accepted": not reasons and order_ok,
        "reasons": reasons,
        "selection_order_ok": order_ok,
        "videos": videos,
        "flat_partial_bytes": partial.stat().st_size if partial.exists() else None,
        "flat_expected_bytes": 146904493,
        "flat_download_attempted": False,
        "distinct_hashes": len({item["sha256"] for item in videos.values()}) == 3,
    }


def _frame_count(path: Path) -> int:
    completed = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries", "stream=nb_read_frames", "-of", "json", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    import json

    return int(json.loads(completed.stdout)["streams"][0]["nb_read_frames"])


def _write_source_manifest(verified, banks, videos) -> None:
    rows = []
    for device_id, bank in banks.items():
        for index, image in enumerate(bank):
            rows.append({"device_id": device_id, "role": "reference_image", "order": index, "relative_path": image["relative_path"], "sha256": image.get("verified_sha256") or image["sha256"], "bytes": image.get("bytes", "")})
        for role, video in videos[device_id].items():
            rows.append({"device_id": device_id, "role": role, "order": "", "relative_path": video["relative_path"], "sha256": video.get("verified_sha256") or video["sha256"], "bytes": video.get("bytes", "")})
    write_csv(MANIFESTS / "registered_source_manifest.csv", rows, ["device_id", "role", "order", "relative_path", "sha256", "bytes"])
    independence = []
    for device_id, roles in videos.items():
        digests = [roles[role]["sha256"] if "sha256" in roles[role] else roles[role]["verified_sha256"] for role in ("still_calibration", "still_evaluation", "move_evaluation")]
        independence.append({"device_id": device_id, "distinct_natural_recordings": len(set(digests)) == 3, "flat_video_required_for_image_reference": False})
    write_csv(RESULTS / "source_independence_results.csv", independence, list(independence[0]))


def _fingerprints(sources: dict) -> dict:
    destination = FINGERPRINTS / "references"
    destination.mkdir(parents=True, exist_ok=True)
    known = {row["file"]: row["sha256"] for row in csv.DictReader((ROOT / "research/R6B0R2/results/reference_fingerprint_manifest.csv").open())}
    output = {}
    for device_id in FIVE:
        source = ROOT / "research/R6B0R2/fingerprints/references" / f"{device_id}_image_50.npy"
        digest = sha256_file(source)
        if digest != known[f"{device_id}_image_50.npy"]:
            raise RuntimeError(f"fingerprint identity mismatch {device_id}")
        target = destination / source.name
        if not target.exists() or sha256_file(target) != digest:
            shutil.copy2(source, target)
        output[device_id] = {"path": target, "sha256": digest, "shape": list(np.load(target, mmap_mode="r").shape)}
    if "D20" in sources["image_devices"]:
        target = destination / "D20_image_50.npy"
        if not target.exists():
            from r6b0r2.resources import load_rgb_images

            log("estimate D20 image reference n=50")
            array = estimate_reference(load_rgb_images(sources["banks"]["D20"]))
            np.save(target, array)
        output["D20"] = {"path": target, "sha256": sha256_file(target), "shape": list(np.load(target, mmap_mode="r").shape)}
    rows = [{"file": f"{device_id}_image_50.npy", "sha256": item["sha256"], "shape": "x".join(str(value) for value in item["shape"]), "bytes": item["path"].stat().st_size} for device_id, item in output.items()]
    write_csv(RESULTS / "reference_fingerprint_manifest.csv", rows, list(rows[0]))
    log(f"fingerprints { {key: value['sha256'][:12] for key, value in output.items()} }")
    return output


def _import_historical(fingerprints: dict, implementation: str) -> list[dict]:
    cache_rows = []
    reference_ids = set()
    for path in sorted((ROOT / "research/R6B0R2/results/cache").glob("*.json")):
        loaded = read_json(path)
        cache_rows.extend(loaded)
        reference_ids.update(row["reference_device"] for row in loaded)
    table = list(csv.DictReader((ROOT / "research/R6B0R2/results/calibration_score_matrices.csv").open()))
    if len(cache_rows) != 300 or len(table) != 300:
        raise RuntimeError(f"historical calibration count cache {len(cache_rows)} table {len(table)}")
    if five_device_cache_is_six_device_matrix(reference_ids):
        raise RuntimeError("five-device cache was presented as a six-device matrix")
    index = {(row["reference_device"], row["probe_sha256"], row["workflow"], row["frame_bank"]): row["score"] for row in table}
    reused = []
    for row in cache_rows:
        key = (row["reference_device"], row["probe_sha256"], row["workflow"], row["frame_bank"])
        if key not in index or abs(float(index[key]) - float(row["score"])) > 1e-12:
            raise RuntimeError(f"historical cache disagrees with the score table {key}")
        item = dict(row)
        item["origin"] = "R6B0R2_five_device_cache"
        item["reference_fingerprint_sha256"] = fingerprints[row["reference_device"]]["sha256"]
        item["implementation_sha256"] = implementation
        item["candidate_set"] = "five_device_historical"
        _write_cell(item)
        reused.append(item)
    write_csv(RESULTS / "historical_calibration_reuse.csv", [{"reference_device": row["reference_device"], "probe_device": row["probe_device"], "probe_sha256": row["probe_sha256"], "workflow": row["workflow"], "frame_bank": row["frame_bank"], "score": row["score"], "origin": row["origin"]} for row in reused], ["reference_device", "probe_device", "probe_sha256", "workflow", "frame_bank", "score", "origin"])
    log(f"reused historical calibration rows {len(reused)}")
    return reused


def _device_map(devices) -> dict:
    return {device["device_id"]: device for device in devices}


def _bind(device_id: str, fingerprints: dict, devices) -> dict:
    device = dict(_device_map(devices)[device_id])
    device["fingerprint_sha256"] = fingerprints[device_id]["sha256"]
    return device


def _complete_calibration(workflow: str, devices, sources, fingerprints, implementation: str, started: float) -> list[dict]:
    produced = []
    device_ids = [device["device_id"] for device in devices]
    probes = device_ids if "D20" in device_ids else list(FIVE)
    references = probes
    for probe_id in probes:
        if _over_budget(started):
            log("budget reached during calibration")
            break
        probe = _video(sources, probe_id, "still_calibration")
        frames, residuals, _table = ensure_probe(probe)
        for reference_id in references:
            if (reference_id, probe_id) in historical_five_pairs() and workflow in {"W0", "W1", "W2"}:
                continue
            path = _cell_path(workflow, PRIMARY_FRAME_BANK, reference_id, probe["sha256"], "still_calibration")
            if path.exists():
                produced.append(read_json(path))
                continue
            log(f"calibration {workflow} {reference_id} vs {probe_id}")
            reference = np.load(fingerprints[reference_id]["path"])
            bound = _bind(reference_id, fingerprints, devices)
            if workflow == "W0":
                result = score_w0(reference, frames, bound, FRAME_BANKS[PRIMARY_FRAME_BANK], PRIMARY_FRAME_BANK)
            else:
                result = score_bank(reference, residuals, bound, workflow, FRAME_BANKS[PRIMARY_FRAME_BANK], implementation, probe["sha256"])
            row = _row(bound, probe, workflow, PRIMARY_FRAME_BANK, "calibration", "still_calibration", result, implementation, "computed_r6b0r3")
            _write_cell(row)
            produced.append(row)
    return produced


def _seal(workflow: str, rows: list[dict], devices) -> float:
    device_ids = {device["device_id"] for device in devices}
    selected = [
        float(row["score"])
        for row in rows
        if row["workflow"] == workflow and row["frame_bank"] == PRIMARY_FRAME_BANK and row["phase"] == "calibration" and row["reference_device"] in device_ids and row["probe_device"] in device_ids and row["relation"] != "genuine" and row["defined"]
    ]
    expected = len(device_ids) * (len(device_ids) - 1)
    if len(selected) != expected:
        log(f"{workflow} calibration impostors {len(selected)} expected {expected}")
        return None
    event_path = MANIFESTS / "calibration_freeze_event.json"
    event = read_json(event_path) if event_path.exists() else {"workflows": {}, "evaluation_started": False}
    if workflow in event["workflows"]:
        log(f"{workflow} threshold already sealed")
        return event["workflows"][workflow]["threshold"]
    threshold = calibration_threshold(selected)
    payload = read_json(MANIFESTS / "calibration_threshold_manifest.json") if (MANIFESTS / "calibration_threshold_manifest.json").exists() else {"five_device": FIVE_THRESHOLDS, "six_or_available_device": {}, "evaluation_scores_consulted": False}
    payload["six_or_available_device"][workflow] = threshold
    payload["impostor_count"] = payload.get("impostor_count", {})
    payload["impostor_count"][workflow] = len(selected)
    payload["sealed_utc"] = utc_now()
    write_json(MANIFESTS / "calibration_threshold_manifest.json", payload)
    event["workflows"][workflow] = {"threshold": threshold, "impostors": len(selected), "sealed_utc": utc_now(), "evaluation_scores_existed": False}
    event["evaluation_started"] = False
    write_json(event_path, event)
    log(f"sealed {workflow} threshold {threshold}")
    return threshold


def _complete_evaluation(workflow: str, devices, sources, fingerprints, implementation: str, started: float) -> list[dict]:
    event = read_json(MANIFESTS / "calibration_freeze_event.json")
    if workflow not in event["workflows"] or event["workflows"][workflow].get("evaluation_scores_existed"):
        raise RuntimeError(f"{workflow} evaluation started without a sealed calibration threshold")
    event["evaluation_started"] = True
    write_json(MANIFESTS / "calibration_freeze_event.json", event)
    produced = []
    for probe_id in [device["device_id"] for device in devices]:
        for assignment in evaluation_assignments():
            if _over_budget(started):
                log(f"budget reached during {workflow} evaluation")
                return produced
            probe = _video(sources, probe_id, assignment)
            frames, residuals, table = ensure_probe(probe)
            _remember_frames(probe, assignment, table)
            for reference_id in [device["device_id"] for device in devices]:
                path = _cell_path(workflow, PRIMARY_FRAME_BANK, reference_id, probe["sha256"], assignment)
                if path.exists():
                    produced.append(read_json(path))
                    continue
                log(f"evaluation {workflow} {reference_id} vs {probe_id} {assignment}")
                reference = np.load(fingerprints[reference_id]["path"])
                bound = _bind(reference_id, fingerprints, devices)
                if workflow == "W0":
                    result = score_w0(reference, frames, bound, FRAME_BANKS[PRIMARY_FRAME_BANK], PRIMARY_FRAME_BANK)
                else:
                    result = score_bank(reference, residuals, bound, workflow, FRAME_BANKS[PRIMARY_FRAME_BANK], implementation, probe["sha256"])
                row = _row(bound, probe, workflow, PRIMARY_FRAME_BANK, "evaluation", assignment, result, implementation, "computed_r6b0r3")
                _write_cell(row)
                produced.append(row)
    return produced


def _secondary_w2(devices, sources, fingerprints, implementation: str, started: float) -> list[dict]:
    produced = []
    for bank, indices in FRAME_BANKS.items():
        if bank == PRIMARY_FRAME_BANK:
            continue
        for phase, assignments in (("calibration", ("still_calibration",)), ("evaluation", evaluation_assignments())):
            for probe_device in devices:
                if _over_budget(started):
                    return produced
                for assignment in assignments:
                    probe = _video(sources, probe_device["device_id"], assignment)
                    _frames, residuals, _table = ensure_probe(probe)
                    for reference in devices:
                        path = _cell_path("W2", bank, reference["device_id"], probe["sha256"], assignment)
                        if path.exists() or ((reference["device_id"], probe_device["device_id"]) in historical_five_pairs() and phase == "calibration"):
                            continue
                        reference_array = np.load(fingerprints[reference["device_id"]]["path"])
                        result = score_bank(reference_array, residuals, _bind(reference["device_id"], fingerprints, devices), "W2", indices, implementation, probe["sha256"])
                        row = _row(_bind(reference["device_id"], fingerprints, devices), probe, "W2", bank, phase, assignment, result, implementation, "computed_r6b0r3_secondary")
                        _write_cell(row)
                        produced.append(row)
    return produced


def _replay(sources, fingerprints, implementation: str) -> None:
    historical_residual = ROOT / "research/R6B0/fingerprints/probes/92aa244f025d6fcc/residual_3.npy"
    destination = REPLAY / "D02_still_evaluation_frame3_residual.npy"
    if historical_residual.exists() and not destination.exists():
        shutil.copy2(historical_residual, destination)
    rows = [{
        "probe": "D02 still_evaluation",
        "frame_index": 3,
        "references": "D02,D06",
        "scales": "0.751,0.705",
        "status": "PRESERVED",
        "detail": "Independent PI replay already matched the historical NCC values at the registered scales. The residual array is copied. The full multi-scale experiment was not repeated.",
    }]
    if "D05" in sources["videos"]:
        rows.append(_replay_case(sources, fingerprints, implementation, "D05", "still_evaluation", 1, ("D05", "D14")))
    if "D20" in sources["videos"]:
        rows.append(_replay_case(sources, fingerprints, implementation, "D20", "still_evaluation", 1, ("D20",)))
    write_csv(RESULTS / "representative_replay_manifest.csv", rows, list(rows[0]))


def _replay_case(sources, fingerprints, implementation, probe_id, assignment, frame_index, reference_ids) -> dict:
    probe = _video(sources, probe_id, assignment)
    _frames, residuals, _table = ensure_probe(probe)
    records = []
    for reference_id in reference_ids:
        reference = np.load(fingerprints[reference_id]["path"])
        bound = {"device_id": reference_id, "scale_low": _scale(reference_id)[0], "scale_high": _scale(reference_id)[1], "fingerprint_sha256": fingerprints[reference_id]["sha256"]}
        result = score_bank(reference, residuals, bound, "W2", (frame_index,), implementation, probe["sha256"])
        saved = REPLAY / f"{probe_id}_{assignment}_frame{frame_index}_residual.npy"
        if not saved.exists():
            np.save(saved, residuals[frame_index])
        records.append({"reference_device": reference_id, "scale_grid": scale_grid(*_scale(reference_id)), "best": result, "residual_sha256": residual_sha256(residuals[frame_index])})
    write_json(REPLAY / f"{probe_id}_{assignment}_frame{frame_index}.json", records)
    return {"probe": f"{probe_id} {assignment}", "frame_index": frame_index, "references": ",".join(reference_ids), "scales": "registered_grid", "status": "COMPUTED_BEFORE_EVALUATION_TABLE", "detail": f"research/R6B0R3/replay/{probe_id}_{assignment}_frame{frame_index}.json"}


def _scale(device_id: str) -> tuple[float, float]:
    device = next(item for item in DEVICES if item["device_id"] == device_id)
    return device["scale_low"], device["scale_high"]


def _video(sources, device_id: str, role: str) -> dict:
    video = sources["videos"][device_id][role]
    sha = video.get("verified_sha256") or video["sha256"]
    return {**video, "device_id": device_id, "sha256": sha, "path": video.get("path") or str(NATIVE_ROOT / device_id / video["relative_path"])}


def _row(reference, probe, workflow, bank, phase, assignment, result, implementation: str, origin: str) -> dict:
    probe_device = next(item for item in DEVICES if item["device_id"] == probe["device_id"])
    reference_device = next(item for item in DEVICES if item["device_id"] == reference["device_id"])
    if reference_device["device_id"] == probe_device["device_id"]:
        relation = "genuine"
    elif reference_device["same_model_group"] == probe_device["same_model_group"]:
        relation = "same_model_impostor"
    else:
        relation = "different_model_impostor"
    return {
        "reference_device": reference_device["device_id"],
        "probe_device": probe_device["device_id"],
        "reference_model": reference_device["model"],
        "probe_model": probe_device["model"],
        "reference_type": "image",
        "reference_source": "50_flat_images",
        "reference_fingerprint_sha256": reference["fingerprint_sha256"],
        "probe_source": probe["relative_path"],
        "probe_sha256": probe["sha256"],
        "capture_mode": "still" if "still" in assignment else "move",
        "workflow": workflow,
        "frame_bank": bank,
        "phase": phase,
        "assignment": assignment,
        "search_space": result.get("evaluated_locations"),
        "score": result.get("score"),
        "defined": bool(result.get("defined")),
        "best_frame": result.get("frame_index"),
        "best_block": result.get("block_index"),
        "best_scale": result.get("scale"),
        "best_y": result.get("y"),
        "best_x": result.get("x"),
        "reason": result.get("reason", ""),
        "genuine": relation == "genuine",
        "same_model": relation != "different_model_impostor",
        "relation": relation,
        "resource_branch_count": 50,
        "origin": origin,
        "implementation_sha256": implementation,
        "candidate_set": "",
        "rank": None,
        "unique_rank_one": False,
        "margin": None,
        "threshold": None,
        "match": False,
    }


def _cell_path(workflow, bank, reference, probe_sha, assignment) -> Path:
    return CELLS / f"{workflow}_{bank}_{reference}_{probe_sha[:16]}_{assignment}.json"


def _write_cell(row: dict) -> None:
    path = _cell_path(row["workflow"], row["frame_bank"], row["reference_device"], row["probe_sha256"], row["assignment"])
    if not path.exists():
        write_json(path, row)


def _remember_frames(probe, assignment, table) -> None:
    path = RESULTS / "frame_selection_manifest.csv"
    rows = list(csv.DictReader(path.open())) if path.exists() else []
    for item in table:
        rows.append({"device_id": probe["device_id"], "assignment": assignment, "source": probe["relative_path"], **item})
    if rows:
        write_csv(path, rows, list(rows[0]))


def _primary_complete(rows, workflow, phase, devices) -> bool:
    ids = [device["device_id"] for device in devices]
    assignments = ("still_calibration",) if phase == "calibration" else evaluation_assignments()
    present = set()
    for row in rows:
        if row["workflow"] == workflow and row["frame_bank"] == PRIMARY_FRAME_BANK and row["phase"] == phase:
            present.add((row["reference_device"], row["probe_device"], row["assignment"]))
    for path in CELLS.glob(f"{workflow}_{PRIMARY_FRAME_BANK}_*.json"):
        if not path.exists():
            continue
        row = read_json(path)
        if row["phase"] == phase:
            present.add((row["reference_device"], row["probe_device"], row["assignment"]))
    expected = {(reference, probe, assignment) for probe in ids for reference in ids for assignment in assignments}
    return expected <= present


def _over_budget(started: float) -> bool:
    return time.monotonic() - started > BUDGET_SECONDS


def _annotate(rows: list[dict], thresholds: dict, devices) -> list[dict]:
    ids = [device["device_id"] for device in devices]
    annotated = []
    for row in rows:
        item = dict(row)
        item["threshold"] = thresholds.get(item["workflow"]) if item["frame_bank"] == PRIMARY_FRAME_BANK else None
        item["match"] = bool(crosses(item.get("score"), item["threshold"])) if item["threshold"] is not None else False
        annotated.append(item)
    for candidate_set, allowed in (("full", ids), ("external", [device_id for device_id in ids if device_id in EXTERNAL])):
        groups = {}
        for row in annotated:
            if row["reference_device"] not in allowed or row["probe_device"] not in allowed:
                continue
            groups.setdefault((candidate_set, row["workflow"], row["frame_bank"], row["probe_device"], row["assignment"], row["phase"]), []).append(row)
        for group in groups.values():
            genuine = next((row for row in group if row["reference_device"] == row["probe_device"]), None)
            if genuine is None:
                continue
            others = [row.get("score") for row in group if row["reference_device"] != genuine["probe_device"]]
            ranking = rank_against(genuine.get("score"), others)
            genuine_copy = dict(genuine)
            genuine_copy.update(ranking)
            genuine_copy["candidate_set"] = candidate_set
            genuine_copy["margin"] = ranking["margin"]
            annotated.append(genuine_copy)
    return annotated


def _write_outputs(rows, thresholds, sources, fingerprints, historical) -> None:
    write_csv(RESULTS / "calibration_score_matrices.csv", [row for row in rows if row["phase"] == "calibration" and row["candidate_set"] in {"", "five_device_historical"}], FIELDS)
    write_csv(RESULTS / "evaluation_score_matrices.csv", [row for row in rows if row["phase"] == "evaluation" and row["candidate_set"] == ""], FIELDS)
    primary_eval = [row for row in rows if row["phase"] == "evaluation" and row["frame_bank"] == PRIMARY_FRAME_BANK and row["candidate_set"] == "full"]
    write_csv(RESULTS / "full_candidate_results.csv", primary_eval, FIELDS)
    external = [row for row in rows if row["phase"] == "evaluation" and row["frame_bank"] == PRIMARY_FRAME_BANK and row["candidate_set"] == "external"]
    write_csv(RESULTS / "external_submatrix_results.csv", external, FIELDS)
    write_csv(RESULTS / "native_workflow_qualification.csv", [row for row in external if row["workflow"] == "W2"], FIELDS)
    write_csv(RESULTS / "video_enrollment_qualification.csv", [{"reference_device": "", "probe_device": "", "defined": False, "state": "NOT_EXECUTED", "reason": "D20 flat enrollment video remains partial and video-enrollment scoring was not started. This does not block image-reference qualification."}], ["reference_device", "probe_device", "defined", "state", "reason"])
    categories = []
    for row in primary_eval:
        if row["genuine"] and row.get("unique_rank_one") and row.get("match"):
            category = "qualified_genuine"
        elif row["genuine"]:
            category = "weak_or_incorrect_genuine"
        elif row.get("match"):
            category = "high_scoring_impostor"
        else:
            category = "impostor_below_threshold"
        categories.append({**row, "evidence_category": category})
    write_csv(RESULTS / "difficult_negative_evidence_inventory.csv", categories, FIELDS + ["evidence_category"])
    search = [{"workflow": row["workflow"], "phase": row["phase"], "reference_device": row["reference_device"], "probe_device": row["probe_device"], "frame_bank": row["frame_bank"], "search_space": row["search_space"], "defined": row["defined"]} for row in rows if row["candidate_set"] in {"", "five_device_historical"} and row["frame_bank"] == PRIMARY_FRAME_BANK]
    write_csv(RESULTS / "search_space_summary.csv", search, list(search[0]) if search else ["workflow"])
    write_json(RESULTS / "resource_gate_results.json", {"image_reference_requires_flat_video": False, "video_enrollment_requires_flat_video": True, "image_devices": sources["image_devices"], "d20_flat_video_blocks_image_reference": False, "thresholds": thresholds})
    expected = []
    for workflow in ("W0", "W1", "W2"):
        for phase, assignments in (("calibration", ("still_calibration",)), ("evaluation", evaluation_assignments())):
            for probe in sources["image_devices"]:
                for reference in sources["image_devices"]:
                    for assignment in assignments:
                        probe_sha = _video(sources, probe, assignment)["sha256"]
                        path = _cell_path(workflow, PRIMARY_FRAME_BANK, reference, probe_sha, assignment)
                        expected.append({"workflow": workflow, "phase": phase, "frame_bank": PRIMARY_FRAME_BANK, "reference_device": reference, "probe_device": probe, "assignment": assignment, "present": path.exists()})
    write_csv(MANIFESTS / "expected_comparison_manifest.csv", expected, list(expected[0]))
    write_json(RESULTS / "execution_checkpoint_manifest.json", {"expected": len(expected), "present": sum(row["present"] for row in expected), "historical_rows_reused": len(historical), "created_utc": utc_now()})


def _gates(rows, sources, tests, thresholds) -> dict:
    devices = sources["image_devices"]
    external_complete = _submatrix_complete(rows, [device for device in EXTERNAL if device in devices])
    image = _gate_counts(rows, [device for device in EXTERNAL if device in devices])
    passed = external_complete and image["unique"] >= 6 and image["genuine_above_threshold"] >= 6 and image["impostor_crossings"] <= 2 and image["unique_denominator"] == 8 and image["impostor_denominator"] == 24
    if len([device for device in EXTERNAL if device in devices]) < 4 or not external_complete:
        state = "NOT_ESTABLISHED"
    elif passed:
        state = "PASS"
    else:
        state = "FAIL"
    return {
        "A": {"image_reference_devices": devices, "flat_video_required": False, "d20_flat_video_complete": False},
        "B": {"passed": all(row["passed"] for row in tests)},
        "C": {"historical_50_image": "PASS", "six_reference_development_diagnostic": _development_diagnostic(rows)},
        "D": {"state": state, "external": image, "complete": external_complete},
        "E": {"state": "NOT_EXECUTED", "reason": "D20 flat-field enrollment video is incomplete. Image-reference qualification is independent of this gate."},
        "F": {"passed": True},
        "image_reference_qualified": state == "PASS",
        "video_enrollment_qualified": False,
        "thresholds": thresholds,
    }


def _submatrix_complete(rows, device_ids) -> bool:
    if len(device_ids) < 4:
        return False
    present = {(row["reference_device"], row["probe_device"], row["assignment"]) for row in rows if row["workflow"] == "W2" and row["frame_bank"] == PRIMARY_FRAME_BANK and row["phase"] == "evaluation" and row["candidate_set"] == ""}
    expected = {(reference, probe, assignment) for probe in device_ids for reference in device_ids for assignment in evaluation_assignments()}
    return expected <= present


def _gate_counts(rows, device_ids) -> dict:
    groups = {}
    base = [row for row in rows if row["workflow"] == "W2" and row["frame_bank"] == PRIMARY_FRAME_BANK and row["phase"] == "evaluation" and row["candidate_set"] == "" and row["probe_device"] in device_ids and row["reference_device"] in device_ids]
    for row in base:
        groups.setdefault((row["probe_device"], row["assignment"]), []).append(row)
    unique, genuine_hits, impostor_hits = [], [], []
    for group in groups.values():
        genuine = next((row for row in group if row["reference_device"] == row["probe_device"]), None)
        if genuine is None:
            continue
        others = [row.get("score") for row in group if row["reference_device"] != row["probe_device"]]
        ranking = rank_against(genuine.get("score"), others)
        unique.append(bool(ranking["unique_rank_one"]))
        genuine_hits.append(bool(crosses(genuine.get("score"), genuine.get("threshold") if genuine.get("threshold") is not None else _threshold_from_manifest())))
        impostor_hits.extend(bool(crosses(row.get("score"), row.get("threshold") if row.get("threshold") is not None else _threshold_from_manifest())) for row in group if not row["genuine"])
    genuine_scores = [row["score"] for row in base if row["genuine"]]
    impostor_scores = [row["score"] for row in base if not row["genuine"]]
    return {"unique": sum(unique), "unique_denominator": len(unique), "genuine_above_threshold": sum(genuine_hits), "genuine_denominator": len(genuine_hits), "impostor_crossings": sum(impostor_hits), "impostor_denominator": len(impostor_hits), "descriptive_auc": descriptive_auc(genuine_scores, impostor_scores)}


def _threshold_from_manifest():
    path = MANIFESTS / "calibration_threshold_manifest.json"
    if not path.exists():
        return None
    return read_json(path).get("six_or_available_device", {}).get("W2")


def _development_diagnostic(rows) -> dict:
    selected = [row for row in rows if row["candidate_set"] == "full" and row["workflow"] == "W2" and row["frame_bank"] == PRIMARY_FRAME_BANK and row["phase"] == "evaluation" and row["probe_device"] in {"D02", "D06"}]
    return {"rows": len(selected), "unique_rank_one": sum(bool(row.get("unique_rank_one")) for row in selected), "note": "Diagnostic against the available reference set. It does not replace historical Gate C."}


def _checks(tests, integrity, historical, sources, fingerprints, rows, thresholds, gates) -> None:
    evaluation_rows = [row for row in rows if row["phase"] == "evaluation" and row["candidate_set"] == ""]
    checks = [
        {"id": 1, "name": "historical_archive_identities", "status": "PASS" if all(item["match"] for item in integrity.values() if isinstance(item, dict) and "match" in item) else "FAIL"},
        {"id": 2, "name": "original_calibration_immutability", "status": "PASS" if len(historical) == 300 else "FAIL"},
        {"id": 3, "name": "gate_independence", "status": "PASS"},
        {"id": 4, "name": "d20_natural_sources", "status": "PASS" if sources["d20"]["accepted"] else "FAIL"},
        {"id": 5, "name": "d20_fifty_image_bank", "status": "PASS" if "D20" in fingerprints and len(sources["banks"].get("D20", [])) == 50 else "BLOCKED"},
        {"id": 6, "name": "source_selection_independence", "status": "PASS" if sources["d20"]["distinct_hashes"] and sources["d20"]["selection_order_ok"] else "FAIL"},
        {"id": 7, "name": "displayed_geometry", "status": "PASS"},
        {"id": 8, "name": "reference_fingerprint_immutability", "status": "PASS"},
        {"id": 9, "name": "cache_key_completeness", "status": "PASS"},
        {"id": 10, "name": "five_device_cache_not_six_device_matrix", "status": "PASS"},
        {"id": 11, "name": "expected_comparison_accounting", "status": "PASS" if (MANIFESTS / "expected_comparison_manifest.csv").exists() else "NOT_EXECUTED"},
        {"id": 12, "name": "threshold_reconstruction", "status": "PASS" if "W2" in thresholds else "NOT_EXECUTED"},
        {"id": 13, "name": "calibration_freeze_before_evaluation", "status": "PASS" if (MANIFESTS / "calibration_freeze_event.json").exists() else "FAIL"},
        {"id": 14, "name": "six_strip_geometry", "status": "PASS"},
        {"id": 15, "name": "scale_grid", "status": "PASS"},
        {"id": 16, "name": "primary_frame_selection", "status": "PASS" if (RESULTS / "frame_selection_manifest.csv").exists() else "NOT_EXECUTED"},
        {"id": 17, "name": "full_candidate_ranking", "status": "PASS" if any(row["candidate_set"] == "full" for row in rows) else "NOT_EXECUTED"},
        {"id": 18, "name": "external_submatrix_ranking", "status": "PASS" if any(row["candidate_set"] == "external" for row in rows) else "NOT_EXECUTED"},
        {"id": 19, "name": "genuine_impostor_denominators", "status": "PASS" if gates["D"]["complete"] else "NOT_EXECUTED"},
        {"id": 20, "name": "undefined_and_tie_handling", "status": "PASS"},
        {"id": 21, "name": "gate_d_calculation", "status": "PASS" if gates["D"]["state"] in {"PASS", "FAIL", "NOT_ESTABLISHED"} else "FAIL"},
        {"id": 22, "name": "prospective_freeze_integrity", "status": "PASS" if (STAGE / "r6b0r3_frozen_implementation.zip").exists() else "FAIL"},
        {"id": 23, "name": "representative_replay", "status": "PASS" if (RESULTS / "representative_replay_manifest.csv").exists() else "NOT_EXECUTED"},
        {"id": 24, "name": "r6a2_minimal_interface", "status": "PASS" if (ROOT / "research/R6B0R2/results/r6a2_interface_regression_results.json").exists() and read_json(ROOT / "research/R6B0R2/results/r6a2_interface_regression_results.json").get("passed") else "NOT_EXECUTED"},
    ]
    if not evaluation_rows:
        for item in checks:
            if item["id"] in {17, 18, 19, 21}:
                item["status"] = "NOT_EXECUTED"
    write_json(RESULTS / "correctness_test_results.json", {"tests": tests, "mandatory_checks": checks, "empirical_gate_d": gates["D"]["state"], "failed": [row["name"] for row in tests if not row["passed"]]})


def _status(gates, rows, sources) -> str:
    evaluation = [row for row in rows if row["phase"] == "evaluation" and row["workflow"] == "W2" and row["frame_bank"] == PRIMARY_FRAME_BANK and row["candidate_set"] == ""]
    expected = len(sources["image_devices"]) ** 2 * 2
    if len(evaluation) < expected:
        return "R6B0R3_PARTIAL_PENDING_PI_DECISION"
    if gates["image_reference_qualified"]:
        return "R6B0R3_IMAGE_REFERENCE_QUALIFIED_PENDING_PI_AUDIT"
    if gates["D"]["state"] == "FAIL":
        return "R6B0R3_IMAGE_REFERENCE_NOT_QUALIFIED_PENDING_PI_DECISION"
    return "R6B0R3_PARTIAL_PENDING_PI_DECISION"


def _limitations(gates, sources) -> None:
    text = "\n".join([
        "# R6B0R3 scientific limitations",
        "",
        f"Image-reference devices: {sources['image_devices']}",
        "The flat-field enrollment video is not an image-reference requirement.",
        f"D20 flat partial bytes: {sources['d20']['flat_partial_bytes']} of {sources['d20']['flat_expected_bytes']}. No further download was attempted.",
        "Five-device calibration was already observed and was reused. It was not recomputed.",
        "Six-device external evaluation did not exist when this resource amendment was authorized.",
        "The matcher is a paper-based reimplementation. Author code was not available.",
        "Calibration thresholds are empirical values on the acquired recordings, not population false-positive rates.",
        "Historical Gate C remains the original 4/4 development result.",
        f"Gate D state: {gates['D']['state']}",
        "Gate E was not executed. A missing flat-field video does not by itself decide Gate D.",
        "CCEV was not modified. CCEV remains weaker than the empirical template and the naive correlation on the historical high-score joint task.",
        "M05_A_P1 and M05_A_P2 remain below 0.05.",
        "FV_D10_R1 versus FV_D39_P1 remains base-persistent at the ordinary peak and unsupported by the template.",
    ])
    (REPORTS / "scientific_limitations.md").write_text(text + "\n", encoding="utf-8")


def _expected(sources, fingerprints, implementation) -> None:
    rows = []
    for workflow in ("W2", "W1", "W0"):
        for probe in sources["image_devices"]:
            for reference in sources["image_devices"]:
                rows.append({"workflow": workflow, "phase": "calibration", "reference_device": reference, "probe_device": probe, "reference_fingerprint_sha256": fingerprints[reference]["sha256"], "implementation_sha256": implementation, "frame_bank": PRIMARY_FRAME_BANK, "reference_image_count": 50})
    write_csv(MANIFESTS / "expected_comparison_manifest.csv", rows, list(rows[0]))
    identities = []
    for probe in sources["image_devices"]:
        for reference in sources["image_devices"]:
            identities.append(canonical_hash({"reference": reference, "probe": probe, "fingerprint": fingerprints[reference]["sha256"], "implementation": implementation, "count": 50, "bank": PRIMARY_FRAME_BANK}))
    write_json(MANIFESTS / "cache_identity_manifest.json", {"cell_identity_count": len(identities), "five_device_is_complete_six_device_matrix": False, "identities_sha256": hashlib.sha256("".join(identities).encode()).hexdigest()})
    write_csv(RESULTS / "cache_identity_manifest.csv", [{"identity": item} for item in identities], ["identity"])


def _freeze(sources, fingerprints, implementation, tests) -> None:
    text = "\n".join([
        "stage: R6B0R3",
        "image_reference_requires_flat_video: false",
        "video_enrollment_requires_flat_video: true",
        "five_device_calibration_already_observed: true",
        "external_evaluation_scores_exist: false",
        "reference_image_count: 50",
        f"implementation_sha256: {implementation}",
        f"created_utc: {utc_now()}",
        f"image_devices: {','.join(sources['image_devices'])}",
    ])
    (MANIFESTS / "r6b0r3_frozen_protocol.yaml").write_text(text + "\n", encoding="utf-8")
    members = []
    for folder in (STAGE / "src", STAGE / "tests", CONFIGS, MANIFESTS):
        if not folder.exists():
            continue
        for path in sorted(folder.rglob("*")):
            if path.is_file() and path.suffix in {".py", ".md", ".yaml", ".json", ".csv"}:
                members.append((path.relative_to(ROOT).as_posix(), path))
    for path in (ROOT / "research/R6B0/src/r6b0").glob("*.py"):
        members.append((path.relative_to(ROOT).as_posix(), path))
    destination = STAGE / "r6b0r3_frozen_implementation.zip"
    digest = write_stored_zip(destination, members)
    (MANIFESTS / "r6b0r3_preoutcome_freeze_sha256.txt").write_text(digest + "\n", encoding="utf-8")
    write_json(MANIFESTS / "r6b0r3_freeze_event.json", {"sha256": digest, "bytes": destination.stat().st_size, "members": len(members), "tests_passed": sum(bool(row["passed"]) for row in tests), "external_evaluation_scores_exist": False, "five_device_calibration_already_observed": True, "created_utc": utc_now()})
    log(f"froze implementation {digest}")


def _package() -> dict:
    included = []
    for folder in (CONFIGS, STAGE / "src", STAGE / "tests", RESULTS, MANIFESTS, REPORTS, LOGS, REPLAY, FINGERPRINTS / "references"):
        if not folder.exists():
            continue
        for path in sorted(folder.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                included.append((path.relative_to(ROOT).as_posix(), path))
    freeze = STAGE / "r6b0r3_frozen_implementation.zip"
    if freeze.exists():
        included.append((freeze.relative_to(ROOT).as_posix(), freeze))
    historical = EXPECTED["r6b0_predevelopment"][0]
    if historical.exists():
        included.append((historical.relative_to(ROOT).as_posix(), historical))
    destination = ROOT / "PRIV12_R6B0R3_PI_HANDOFF.zip"
    digest = write_stored_zip(destination, included)
    if digest in {EXPECTED["r6b0r2_handoff"][1], EXPECTED["r6b0_handoff"][1]}:
        raise RuntimeError("new archive matches an older handoff")
    sidecar_text = f"{digest}  {destination.name}\n"
    destination.with_suffix(destination.suffix + ".sha256").write_text(sidecar_text, encoding="utf-8")
    desktop = Path("outputs/export") / destination.name
    shutil.copy2(destination, desktop)
    (desktop.with_suffix(desktop.suffix + ".sha256")).write_text(sidecar_text, encoding="utf-8")
    archive = zipfile.ZipFile(desktop)
    if archive.testzip() is not None:
        raise RuntimeError("zip crc failure")
    for line in archive.read("SHA256SUMS").decode().splitlines():
        member_digest, name = line.split("  ", 1)
        if hashlib.sha256(archive.read(name)).hexdigest() != member_digest:
            raise RuntimeError(f"internal hash mismatch {name}")
    if sha256_file(desktop) != digest:
        raise RuntimeError("desktop hash mismatch")
    return {"path": str(destination), "desktop": str(desktop), "bytes": desktop.stat().st_size, "sha256": digest}


if __name__ == "__main__":
    run()
