"""R6B0 execution. Development matching scores are computed only after the prospective freeze."""

from __future__ import annotations

import time
import traceback
from pathlib import Path

import numpy as np

from . import checks
from .common import (
    FINGERPRINTS,
    MANIFESTS,
    REPORTS,
    RESULTS,
    ROOT,
    ImplementationBlocked,
    PartialRun,
    ResourceBlocked,
    ensure_directories,
    log,
    read_json,
    sha256_file,
    utc_now,
    write_csv,
    write_json,
)
from .gates import calibration_threshold, crosses, gate_c, gate_d, gate_e, rank_against
from .interface_replay import write_replay
from .media import extract_rgb_frames, frame_table, read_image
from .negatives import build as build_negatives
from .protocol import (
    BUDGET_SECONDS,
    DEVICES,
    ENROLLMENT_COUNT,
    ENROLLMENT_START,
    FRAME_BANKS,
    PRIMARY_FRAME_BANK,
    STATUS_IMPLEMENTATION,
    STATUS_NOT_QUALIFIED,
    STATUS_PARTIAL,
    STATUS_QUALIFIED,
    STATUS_RESOURCE,
    VIDEO_SCALE,
)
from .qualify import register_images, register_videos
from .reference import estimate_reference, frame_residual
from .reporting import finish, package_failure
from .scoring import midpoint_scale, score_probe_residuals, score_w0_from_frames

TERMINAL = {STATUS_QUALIFIED, STATUS_NOT_QUALIFIED, STATUS_PARTIAL, STATUS_RESOURCE, STATUS_IMPLEMENTATION}


def run() -> None:
    ensure_directories()
    summary_path = RESULTS / "r6b0_summary.json"
    if summary_path.exists() and not _loader_failure_can_resume(summary_path):
        raise ImplementationBlocked("R6B0 summary already exists; refusing to overwrite a completed run")
    started = time.monotonic()
    download_seconds = 0.0
    executed = []
    try:
        from .reporting import finish, freeze, package_failure, write_documents

        write_documents()
        executed.extend(checks.synthetic())
        _require(executed)
        executed.append(checks.archives())
        write_json(RESULTS / "historical_integrity_report.json", executed[-1])
        _require(executed)
        report = write_replay(RESULTS / "r6a2_interface_reconciliation.csv", RESULTS / "r6a2_interface_regression_results.json")
        executed.extend(checks.interface_checks(report))
        _require(executed)
        negative_rows, negative_summary = build_negatives()
        write_csv(RESULTS / "difficult_negative_evidence_inventory.csv", negative_rows, list(negative_rows[0]))
        write_json(RESULTS / "difficult_negative_summary.json", negative_summary)
        if not negative_summary["reproduced_registered_denominators"]:
            raise ImplementationBlocked(f"historical negative denominators changed: {negative_summary}")
        mark = time.monotonic()
        try:
            development, requests = _register([device for device in DEVICES if device["role"] == "development"])
        finally:
            download_seconds += time.monotonic() - mark
        _write_sources(development, requests)
        executed.extend(checks.source_checks(_flat_records(development)))
        _require(executed)
        first_freeze = freeze("pre_development_scores")
        executed.append(checks.freeze_check(first_freeze))
        _require(executed)
        _budget(started, download_seconds)
        references = _references(development)
        calibration = _score_group(development, development, "calibration", "still_calibration", started, download_seconds)
        development_thresholds = _thresholds(calibration, [device["device_id"] for device in development])
        write_json(MANIFESTS / "development_calibration_thresholds.json", development_thresholds)
        _write_threshold_csv(MANIFESTS / "development_calibration_thresholds.csv", development_thresholds)
        evaluation = []
        for assignment in ("still_evaluation", "move_evaluation"):
            evaluation.extend(_score_group(development, development, "evaluation", assignment, started, download_seconds))
        development_rows = _annotate(calibration + evaluation, development_thresholds, [device["device_id"] for device in development])
        gate_c_result = _gate_c(development_rows)
        if not gate_c_result["passed"]:
            finish(STATUS_NOT_QUALIFIED, executed, development_rows, development_thresholds, {"C": gate_c_result, "image_reference_qualified": False, "video_enrollment_qualified": False, "A": {"passed": True}, "B": {"passed": True}, "F": {"passed": True}}, negative_summary, report, first_freeze, None, started, download_seconds, "Phase 1 did not establish native W2 discrimination. External acquisition was not started.")
            return
        mark = time.monotonic()
        try:
            external, more_requests = _register([device for device in DEVICES if device["role"] == "external"])
        finally:
            download_seconds += time.monotonic() - mark
        requests.extend(more_requests)
        cohort = development + external
        _write_sources(cohort, requests)
        _references(external)
        external_calibration = _score_group(cohort, external, "calibration", "still_calibration", started, download_seconds)
        added_calibration = _score_group(external, development, "calibration", "still_calibration", started, download_seconds)
        full_thresholds = _thresholds(calibration + external_calibration + added_calibration, [device["device_id"] for device in cohort])
        write_json(MANIFESTS / "calibration_threshold_manifest.json", full_thresholds)
        _write_threshold_csv(MANIFESTS / "calibration_threshold_manifest.csv", full_thresholds)
        second_freeze = freeze("pre_external_evaluation")
        external_evaluation = []
        added_evaluation = []
        for assignment in ("still_evaluation", "move_evaluation"):
            external_evaluation.extend(_score_group(cohort, external, "evaluation", assignment, started, download_seconds))
            added_evaluation.extend(_score_group(external, development, "evaluation", assignment, started, download_seconds))
        all_rows = _annotate(
            calibration + external_calibration + added_calibration + evaluation + external_evaluation + added_evaluation,
            full_thresholds,
            [device["device_id"] for device in cohort],
            development_thresholds,
        )
        gates = _gates(all_rows, gate_c_result)
        status = STATUS_QUALIFIED if gates["image_reference_qualified"] else STATUS_NOT_QUALIFIED
        finish(status, executed, all_rows, full_thresholds, gates, negative_summary, report, first_freeze, second_freeze, started, download_seconds, "")
    except ResourceBlocked as error:
        from .reporting import package_failure

        _preserve_development_gate()
        package_failure(STATUS_RESOURCE, executed, str(error), started, download_seconds)
    except ImplementationBlocked as error:
        from .reporting import package_failure

        package_failure(STATUS_IMPLEMENTATION, executed, str(error), started, download_seconds)
    except PartialRun as error:
        from .reporting import package_failure

        package_failure(STATUS_PARTIAL, executed, str(error), started, download_seconds)
    except Exception:
        from .reporting import package_failure

        package_failure(STATUS_IMPLEMENTATION, executed, traceback.format_exc(), started, download_seconds)
        raise


def _loader_failure_can_resume(summary_path: Path) -> bool:
    """An unfinished run with no scores can resume. A scored qualification cannot."""
    payload = read_json(summary_path)
    if payload.get("preserved_score_rows") not in (0, None):
        return False
    if (RESULTS / "evaluation_score_matrices.csv").exists() or (RESULTS / "calibration_score_matrices.csv").exists():
        return False
    error = payload.get("error") or ""
    status = payload.get("status")
    report = RESULTS / "resource_access_report.json"
    dns_block = status == STATUS_RESOURCE and "does not have the registered" in error and report.exists() and "Could not resolve host" in report.read_text(encoding="utf-8")
    transport_partial = status == STATUS_PARTIAL and "transport interrupted" in error
    loader_block = status == STATUS_IMPLEMENTATION and ("EXCLUSION_RADIUS" in error or "expected one template" in error or "exit status 244" in error)
    if not (dns_block or transport_partial or loader_block):
        return False
    witness = ROOT / "research" / "R6B0" / "logs" / f"r6b0_summary_before_resume_{status}.json"
    if witness.exists():
        witness = ROOT / "research" / "R6B0" / "logs" / f"r6b0_summary_before_resume_{status}_later.json"
    if not witness.exists():
        witness.write_text(summary_path.read_text(encoding="utf-8"), encoding="utf-8")
    return True


def _register(devices: list[dict]) -> tuple[list[dict], list[dict]]:
    requests = []
    registered = []
    for device in devices:
        images, rejected_images = register_images(device["device_id"], requests)
        if len(images) != 50:
            from collections import Counter

            counts = Counter((row.get("display_height"), row.get("display_width")) for row in images)
            write_json(
                RESULTS / "resource_access_report.json",
                {
                    "requests": requests,
                    "device": device["device_id"],
                    "images": len(images),
                    "modal_display_geometry_counts": {f"{height}x{width}": count for (height, width), count in counts.items()},
                    "rejected": len(rejected_images),
                    "videos_started": False,
                },
            )
            raise ResourceBlocked(
                f"{device['device_id']} selected {len(images)} flat images in the modal display geometry; 50 are required. Remaining videos for this device were not requested."
            )
        videos, rejected_videos = register_videos(device["device_id"], requests)
        if len(images) != 50 or any(videos[role] is None for role in ("flat_enrollment", "still_calibration", "still_evaluation", "move_evaluation")):
            write_json(RESULTS / "resource_access_report.json", {"requests": requests, "device": device["device_id"], "images": len(images), "videos": {role: video is not None for role, video in videos.items()}})
            raise ResourceBlocked(f"{device['device_id']} does not have the registered image and video resources")
        registered.append({**device, "images": images, "videos": videos, "rejected_images": rejected_images, "rejected_videos": rejected_videos})
    return registered, requests


def _preserve_development_gate() -> None:
    threshold_path = MANIFESTS / "development_calibration_thresholds.json"
    cache = RESULTS / "cache"
    if not threshold_path.exists() or not cache.exists():
        return
    rows = []
    for path in sorted(cache.glob("*_D02-D06.json")):
        payload = read_json(path)
        if isinstance(payload, list):
            rows.extend(payload)
    if not rows:
        return
    annotated = _annotate(rows, read_json(threshold_path), ["D02", "D06"])
    result = _gate_c(annotated)
    write_json(
        RESULTS / "gate_results.json",
        {
            "C": result,
            "image_reference_qualified": False,
            "video_enrollment_qualified": False,
            "external_cohort": "not_established",
            "detail": "Gate C uses only the development reference set. External gates were not run.",
        },
    )


def _flat_records(devices: list[dict]) -> list[dict]:
    rows = []
    for device in devices:
        for image in device["images"]:
            rows.append({**image, "device_id": device["device_id"], "official_dirname": device["official_dirname"], "assignment": "flat_reference_image"})
        for role, video in device["videos"].items():
            rows.append({**video, "device_id": device["device_id"], "official_dirname": device["official_dirname"], "assignment": role})
    return rows


def _write_sources(devices: list[dict], requests: list[dict]) -> None:
    records = _flat_records(devices)
    device_rows = [{key: device[key] for key in ("device_id", "official_dirname", "model", "role", "scale_low", "scale_high", "same_model_group", "previously_used_in_priv12")} for device in devices]
    write_csv(MANIFESTS / "device_manifest.csv", device_rows, list(device_rows[0]))
    write_csv(RESULTS / "official_resource_inventory.csv", records, list(records[0]))
    write_csv(MANIFESTS / "registered_native_source_manifest.csv", records, list(records[0]))
    independence = []
    for device in devices:
        roles = {role: video["sha256"] for role, video in device["videos"].items()}
        independence.append({"device_id": device["device_id"], "distinct_video_hashes": len(set(roles.values())) == len(roles), "image_count": len(device["images"]), **{f"{role}_scenario": device["videos"][role]["scenario"] for role in roles}})
    write_csv(RESULTS / "source_independence_results.csv", independence, list(independence[0]))
    geometry = []
    for record in records:
        geometry.append({"device_id": record["device_id"], "assignment": record.get("assignment"), "relative_path": record["relative_path"], "sha256": record["sha256"], "display_width": record.get("display_width") or record.get("stored_width"), "display_height": record.get("display_height") or record.get("stored_height")})
    write_csv(RESULTS / "source_geometry_manifest.csv", geometry, list(geometry[0]))
    write_json(RESULTS / "resource_access_report.json", {"request_count": len(requests), "requests": requests})


def _references(devices: list[dict]) -> None:
    manifest = []
    for device in devices:
        image_path = FINGERPRINTS / "references" / f"{device['device_id']}_image.npy"
        image_path.parent.mkdir(parents=True, exist_ok=True)
        if not image_path.exists():
            log(f"extract image reference {device['device_id']}")
            image = estimate_reference(read_image(Path(row["path"]))[0] for row in device["images"])
            np.save(image_path, image)
        video_path = FINGERPRINTS / "references" / f"{device['device_id']}_video.npy"
        if not video_path.exists():
            log(f"extract video reference {device['device_id']}")
            frames, _geometry = extract_rgb_frames(Path(device["videos"]["flat_enrollment"]["path"]), list(range(ENROLLMENT_START, ENROLLMENT_START + ENROLLMENT_COUNT)))
            np.save(video_path, estimate_reference(frames))
        for kind, path in (("image", image_path), ("video", video_path)):
            array = np.load(path, mmap_mode="r")
            manifest.append({"device_id": device["device_id"], "kind": kind, "sha256": sha256_file(path), "shape": "x".join(str(value) for value in array.shape)})
            log(f"reference {device['device_id']} {kind} {array.shape}")
    write_csv(RESULTS / "reference_fingerprint_manifest.csv", manifest, list(manifest[0]))


def _probe(record: dict):
    folder = FINGERPRINTS / "probes" / record["sha256"][:16]
    meta_path = folder / "meta.json"
    if meta_path.exists():
        meta = read_json(meta_path)
        frames = {int(index): np.load(folder / f"rgb_{index}.npy") for index in meta["indices"]}
        residuals = {int(index): np.load(folder / f"residual_{index}.npy") for index in meta["indices"]}
        return frames, residuals, meta["frames"]
    folder.mkdir(parents=True, exist_ok=True)
    log(f"extract probe {record['device_id']} {record['assignment']}")
    rgb, geometry = extract_rgb_frames(Path(record["path"]), list(range(10)))
    table = frame_table(Path(record["path"]))
    frames, residuals, selected = {}, {}, []
    for index in range(10):
        frames[index] = rgb[index]
        residuals[index] = frame_residual(rgb[index])
        np.save(folder / f"rgb_{index}.npy", frames[index])
        np.save(folder / f"residual_{index}.npy", residuals[index])
        info = table[index] if index < len(table) else {}
        selected.append({"frame_index": index, "pts_time": info.get("pts_time"), "pict_type": info.get("pict_type"), "display_width": geometry["display_width"], "display_height": geometry["display_height"]})
    write_json(meta_path, {"indices": list(range(10)), "frames": selected})
    return frames, residuals, selected


def _score_group(reference_devices, probe_devices, phase, assignment, started, download_seconds) -> list[dict]:
    rows = []
    for probe_device in probe_devices:
        probe = probe_device["videos"][assignment]
        ref_key = "-".join(device["device_id"] for device in reference_devices)
        cache = RESULTS / "cache" / f"{probe['sha256'][:16]}_{phase}_{assignment}_{ref_key}.json"
        if cache.exists():
            rows.extend(read_json(cache))
            continue
        _budget(started, download_seconds)
        frames, residuals, table = _probe({**probe, "device_id": probe_device["device_id"], "assignment": assignment})
        aggregates = {bank: estimate_reference(frames[index] for index in indices) for bank, indices in FRAME_BANKS.items()}
        produced = []
        for reference_device in reference_devices:
            produced.extend(_pair(reference_device, probe_device, probe, residuals, aggregates, assignment, phase))
        cache.parent.mkdir(parents=True, exist_ok=True)
        write_json(cache, produced)
        rows.extend(produced)
        _append_frames(probe_device, assignment, probe, table)
    return rows


def _pair(reference_device, probe_device, probe, residuals, aggregates, assignment, phase) -> list[dict]:
    rows = []
    relation = _relation(reference_device, probe_device)
    for kind in ("image", "video"):
        reference = np.load(FINGERPRINTS / "references" / f"{reference_device['device_id']}_{kind}.npy")
        incompatible = kind == "video" and any(residual.shape != reference.shape for residual in residuals.values())
        if incompatible:
            for workflow in ("W0", "W1", "W2"):
                for bank in FRAME_BANKS:
                    rows.append(_base_row(reference_device, probe_device, probe, kind, workflow, bank, phase, assignment, relation, {"defined": False, "score": None, "evaluated_locations": 0, "reason": "geometry incompatible"}))
            continue
        for item in score_probe_residuals(reference, residuals, reference_device if kind == "image" else None, kind):
            rows.append(_base_row(reference_device, probe_device, probe, kind, item["workflow"], item["frame_bank"], phase, assignment, relation, item))
        for bank, indices in FRAME_BANKS.items():
            scale = midpoint_scale(reference_device) if kind == "image" else VIDEO_SCALE
            w0 = score_w0_from_frames(reference, [], scale, bank, kind, aggregate=aggregates[bank])
            rows.append(_base_row(reference_device, probe_device, probe, kind, "W0", bank, phase, assignment, relation, w0))
    return rows


def _base_row(reference_device, probe_device, probe, kind, workflow, bank, phase, assignment, relation, item) -> dict:
    return {
        "reference_device": reference_device["device_id"],
        "probe_device": probe_device["device_id"],
        "reference_model": reference_device["model"],
        "probe_model": probe_device["model"],
        "reference_type": kind,
        "reference_source": "fifty_flat_images" if kind == "image" else reference_device["videos"]["flat_enrollment"]["relative_path"],
        "probe_source": probe["relative_path"],
        "probe_sha256": probe["sha256"],
        "capture_mode": probe.get("capture_mode") or ("still" if "still" in assignment else "move"),
        "workflow": workflow,
        "frame_bank": bank,
        "phase": phase,
        "assignment": assignment,
        "search_space": item.get("evaluated_locations"),
        "score": item.get("score"),
        "defined": bool(item.get("defined")),
        "best_frame": item.get("frame_index"),
        "best_block": item.get("block_index"),
        "best_scale": item.get("scale"),
        "best_y": item.get("y"),
        "best_x": item.get("x"),
        "reason": item.get("reason", ""),
        "genuine": relation == "genuine",
        "same_model": relation != "different_model_impostor",
        "relation": relation,
    }


def _relation(reference_device, probe_device) -> str:
    if reference_device["device_id"] == probe_device["device_id"]:
        return "genuine"
    if reference_device["same_model_group"] == probe_device["same_model_group"]:
        return "same_model_impostor"
    return "different_model_impostor"


def _thresholds(rows: list[dict], reference_ids: list[str]) -> dict:
    output = {}
    allowed = set(reference_ids)
    for kind in ("image", "video"):
        for workflow in ("W0", "W1", "W2"):
            selected = [
                row["score"]
                for row in rows
                if row["phase"] == "calibration"
                and row["reference_type"] == kind
                and row["workflow"] == workflow
                and row["frame_bank"] == PRIMARY_FRAME_BANK
                and row["relation"] != "genuine"
                and row["reference_device"] in allowed
                and row["probe_device"] in allowed
            ]
            output[f"{kind}_{workflow}"] = calibration_threshold(selected)
    return output


def _annotate(rows: list[dict], thresholds: dict, reference_ids: list[str], development_thresholds: dict | None = None) -> list[dict]:
    development = {"D02", "D06"}
    allowed = set(reference_ids)
    annotated = []
    for row in rows:
        item = dict(row)
        chosen = development_thresholds if development_thresholds and row["probe_device"] in development else thresholds
        threshold = chosen.get(f"{row['reference_type']}_{row['workflow']}")
        item["threshold"] = threshold
        item["match"] = crosses(row.get("score"), threshold) if row["frame_bank"] == PRIMARY_FRAME_BANK else False
        item["rank"] = None
        item["unique_rank_one"] = False
        item["margin"] = None
        item["tie"] = None
        annotated.append(item)
    grouped = {}
    for row in annotated:
        grouped.setdefault((row["reference_type"], row["workflow"], row["frame_bank"], row["probe_device"], row["assignment"]), []).append(row)
    for group in grouped.values():
        visible = [row for row in group if row["reference_device"] in allowed]
        genuine_row = next((row for row in visible if row["reference_device"] == row["probe_device"]), None)
        if genuine_row is None:
            continue
        others = [row.get("score") for row in visible if row["reference_device"] != genuine_row["probe_device"]]
        ranking = rank_against(genuine_row.get("score"), others)
        genuine_row.update(ranking)
    return annotated


def _gate_c(rows: list[dict]) -> dict:
    flags = [
        bool(row.get("unique_rank_one"))
        for row in rows
        if row["phase"] == "evaluation" and row["reference_type"] == "image" and row["workflow"] == "W2" and row["frame_bank"] == PRIMARY_FRAME_BANK and row["genuine"] and row["probe_device"] in {"D02", "D06"}
    ]
    return gate_c(flags)


def _gates(rows: list[dict], gate_c_result: dict) -> dict:
    external = {"D05", "D14", "D15", "D20"}
    everyone = {device["device_id"] for device in DEVICES}
    image_flags = _flags(rows, "image", external, external)
    video_flags = _flags(rows, "video", external, external)
    diagnostic = _flags(rows, "image", everyone, external)
    gate_d_result = gate_d(image_flags["unique"], image_flags["genuine_hits"], image_flags["impostor_hits"])
    gate_e_result = gate_e(video_flags["unique"])
    return {
        "A": {"passed": True},
        "B": {"passed": True},
        "C": gate_c_result,
        "D": gate_d_result,
        "E": gate_e_result,
        "F": {"passed": True, "detail": "Scale, frame, threshold, and cohort rules stayed at the pre-score registration."},
        "image_reference_qualified": bool(gate_c_result["passed"] and gate_d_result["passed"]),
        "video_enrollment_qualified": bool(gate_e_result["passed"]),
        "external_image": image_flags,
        "external_video": video_flags,
        "six_reference_diagnostic_image": diagnostic,
    }


def _flags(rows, kind, reference_ids, probe_ids) -> dict:
    groups = {}
    for row in rows:
        if row["phase"] == "evaluation" and row["reference_type"] == kind and row["workflow"] == "W2" and row["frame_bank"] == PRIMARY_FRAME_BANK and row["probe_device"] in probe_ids and row["reference_device"] in reference_ids:
            groups.setdefault((row["probe_device"], row["assignment"]), []).append(row)
    unique, genuine_hits, impostor_hits = [], [], []
    for group in groups.values():
        genuine = next(row for row in group if row["reference_device"] == row["probe_device"])
        others = [row.get("score") for row in group if row["reference_device"] != row["probe_device"]]
        ranking = rank_against(genuine.get("score"), others)
        unique.append(bool(ranking["unique_rank_one"]))
        genuine_hits.append(bool(genuine.get("match")))
        impostor_hits.extend(bool(row.get("match")) for row in group if row["reference_device"] != row["probe_device"])
    return {"unique": unique, "genuine_hits": genuine_hits, "impostor_hits": impostor_hits}


def _append_frames(device, assignment, probe, table) -> None:
    from .common import read_csv

    path = RESULTS / "frame_selection_manifest.csv"
    rows = read_csv(path) if path.exists() else []
    for item in table:
        rows.append({"device_id": device["device_id"], "assignment": assignment, "source": probe["relative_path"], **item})
    write_csv(path, rows, list(rows[0]))


def _write_threshold_csv(path, thresholds: dict) -> None:
    rows = [{"workflow": key, "threshold": value} for key, value in thresholds.items()]
    write_csv(path, rows, ["workflow", "threshold"])


def _budget(started: float, download_seconds: float) -> None:
    if time.monotonic() - started - download_seconds > BUDGET_SECONDS:
        raise PartialRun("computation budget exhausted")


def _require(executed: list[dict]) -> None:
    failed = [row["name"] for row in executed if not row["passed"]]
    if failed:
        write_json(RESULTS / "correctness_test_results.json", {"tests": executed, "failed": failed})
        raise ImplementationBlocked("correctness checks failed: " + ", ".join(failed))


if __name__ == "__main__":
    run()
