"""Native source preparation, extraction, fingerprints, and baseline scores."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .analysis import frame_scores, save_surface, score_matrix
from .color import range_decision, synthetic_patch_report, yuv420p_to_rgb
from .common import (
    NATIVE_DIR,
    R2B,
    ROOT,
    frame_bytes,
    log,
    sha256_bytes,
    sha256_file,
    write_csv,
    write_json,
    accepted_freeze_hashes,
)
from .geometry import ffmpeg_raw, probe_frame_table, probe_source, support_geometry
from .prnu_local import extract_single_matches, frame_residuals, process_sequence
from .rules import (
    BANK_COUNT,
    BANK_START,
    DEVICES,
    EVALUATION,
    FIRST_FIVE,
    NATIVE_NAMES,
    NATIVE_PREFIXES,
    PRIMARY_PREFIX,
    PRIMARY_SUPPORT,
    REFERENCE_ROLE,
    REPRESENTATIVE_SURFACES,
    ROLES,
    SUPPORTS,
)

MANIFESTS = R2B / "manifests"
RESULTS = R2B / "results"


def _meta(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def prepare_sources() -> dict:
    """Record source identity, geometry, and color decisions. This writes no fingerprint scores."""
    source_rows = []
    geometry_rows = []
    color_files = []
    range_checks = []
    for device in DEVICES:
        probes = {}
        for role in ROLES:
            path = NATIVE_DIR / NATIVE_NAMES[(device, role)]
            if not path.exists():
                raise RuntimeError(f"missing native source {path}")
            probed = probe_source(path)
            if probed["rotation"] not in (None, 0, "0", 0.0):
                raise RuntimeError(f"{path.name} has rotation {probed['rotation']}; no alternative crop is authorized")
            digest = sha256_file(path)
            decision = range_decision(
                probed["pix_fmt"], probed["color_range"], probed["color_space"],
                probed["color_primaries"], probed["color_transfer"],
            )
            metadata_keys = [key.lower() for key in probed["stream_tag_keys"] + probed["format_tag_keys"]]
            if any(token in key for key in metadata_keys for token in ("stab", "eis", "gyro")) or probed["side_data_types"]:
                stabilization = "see_listed_metadata"
            else:
                stabilization = "no_stabilization_metadata_observed"
            frames = probe_frame_table(path, BANK_START + BANK_COUNT)
            table_path = MANIFESTS / "frame_tables" / f"{device}_{role}.json"
            write_json(table_path, frames)
            source_rows.append({
                "device": device,
                "role": role,
                "assignment": "reference" if role == REFERENCE_ROLE else "probe",
                "relative_path": str(path.relative_to(ROOT)),
                "sha256": digest,
                "bytes": path.stat().st_size,
                "codec": probed["codec_name"],
                "stored_width": probed["width"],
                "stored_height": probed["height"],
                "display_width": probed["width"],
                "display_height": probed["height"],
                "pix_fmt": probed["pix_fmt"],
                "color_range": probed["color_range"] or "",
                "color_space": probed["color_space"] or "",
                "color_primaries": probed["color_primaries"] or "",
                "color_transfer": probed["color_transfer"] or "",
                "nb_frames": probed["nb_frames"],
                "avg_frame_rate": probed["avg_frame_rate"],
                "rotation": "" if probed["rotation"] is None else probed["rotation"],
                "stabilization_metadata": stabilization,
                "side_data_types": "|".join(str(item) for item in probed["side_data_types"] if item),
                "stream_tag_keys": "|".join(probed["stream_tag_keys"]),
                "range_mode": decision["mode"],
                "range_rule": decision["name"],
                "range_fallback": decision["fallback"],
            })
            probes[role] = (probed, decision, digest)
            range_checks.append(_range_byte_check(path, device, role, probed))
        if probes["flat"][0]["width"] != probes["outdoor"][0]["width"] or probes["flat"][0]["height"] != probes["outdoor"][0]["height"]:
            raise RuntimeError(f"{device} reference and probe displayed sizes differ")
        width = probes["flat"][0]["width"]
        height = probes["flat"][0]["height"]
        crops = support_geometry(width, height)
        for role in ROLES:
            for support, crop in crops.items():
                geometry_rows.append({
                    "device": device,
                    "role": role,
                    "support": support,
                    "display_width": width,
                    "display_height": height,
                    "crop_x": crop["crop_x"],
                    "crop_y": crop["crop_y"],
                    "out_width": crop["width"],
                    "out_height": crop["height"],
                    "origin_even": True,
                    "resize": False,
                    "same_displayed_coordinates_as_other_role": True,
                    "sensor_alignment": "not_established",
                })
        color_files.append({
            "device": device,
            "flat_rule": probes["flat"][1],
            "outdoor_rule": probes["outdoor"][1],
            "same_rule_for_both_roles": probes["flat"][1]["name"] == probes["outdoor"][1]["name"] and probes["flat"][1]["mode"] == probes["outdoor"][1]["mode"],
        })
    source_fields = list(source_rows[0].keys())
    geometry_fields = list(geometry_rows[0].keys())
    write_csv(MANIFESTS / "source_manifest.csv", source_rows, source_fields)
    write_csv(MANIFESTS / "geometry_manifest.csv", geometry_rows, geometry_fields)
    color_payload = {
        "documented_before_evaluation_scores": True,
        "synthetic_patches": synthetic_patch_report(),
        "files": color_files,
        "range_byte_checks": range_checks,
        "fallback_statement": (
            "Explicit yuvj / pc / jpeg / full metadata uses full-range BT.601 without 16-235 scaling. "
            "Explicit tv / mpeg / limited metadata uses limited-range BT.601. "
            "When range, matrix, primaries, and transfer are absent and the pixel format is yuv420p, "
            "the deterministic fallback is limited-range BT.601. That fallback records a metadata gap."
        ),
    }
    if not color_payload["synthetic_patches"]["pass"] or not all(item["equal"] for item in range_checks):
        write_json(MANIFESTS / "color_conversion_manifest.json", color_payload)
        raise RuntimeError("color conversion or range byte check failed")
    write_json(MANIFESTS / "color_conversion_manifest.json", color_payload)
    return {"sources": len(source_rows), "geometry": len(geometry_rows), "range_checks": range_checks}


def _range_byte_check(path: Path, device: str, role: str, probed: dict) -> dict:
    width, height = SUPPORTS["S320"]["width"], SUPPORTS["S320"]["height"]
    x, y = support_geometry(probed["width"], probed["height"])["S320"]["crop_x"], support_geometry(probed["width"], probed["height"])["S320"]["crop_y"]
    destination_a = R2B / "logs" / "range_checks" / f"{device}_{role}_source.yuv"
    destination_b = R2B / "logs" / "range_checks" / f"{device}_{role}_yuv420p.yuv"
    ffmpeg_raw(path, destination_a, width, height, x, y, 16, 16, probed["pix_fmt"])
    ffmpeg_raw(path, destination_b, width, height, x, y, 16, 16, "yuv420p")
    equal = destination_a.read_bytes() == destination_b.read_bytes()
    result = {"device": device, "role": role, "source_pix_fmt": probed["pix_fmt"], "equal": equal, "bytes": destination_a.stat().st_size}
    destination_a.unlink(missing_ok=True)
    destination_b.unlink(missing_ok=True)
    return result


def canonical_path(device: str, role: str, support: str) -> Path:
    return R2B / "arrays" / "canonical" / f"{device}_{role}_{support}_0_207.yuv"


def extract_canonical(freeze_sha: str) -> None:
    source_rows = { (row["device"], row["role"]): row for row in _read_manifest("source_manifest.csv") }
    geometry_rows = _read_manifest("geometry_manifest.csv")
    frame_rows = []
    for geometry in geometry_rows:
        device, role, support = geometry["device"], geometry["role"], geometry["support"]
        source = source_rows[(device, role)]
        destination = canonical_path(device, role, support)
        meta_path = destination.with_suffix(".json")
        meta = _meta(meta_path)
        source_path = NATIVE_DIR / NATIVE_NAMES[(device, role)]
        if meta and meta.get("complete") and meta.get("freeze_sha256") in accepted_freeze_hashes(freeze_sha) and meta.get("source_sha256") == source["sha256"] and destination.exists():
            log(f"reuse canonical {destination.name}")
        else:
            if destination.exists() and meta and meta.get("complete"):
                raise RuntimeError(f"refusing to overwrite completed canonical {destination.name}")
            log(f"extract {destination.name}")
            command = ffmpeg_raw(
                source_path, destination, int(geometry["out_width"]), int(geometry["out_height"]),
                int(geometry["crop_x"]), int(geometry["crop_y"]), 0, BANK_START + BANK_COUNT - 1, "yuv420p",
            )
            _assert_frame_identity(source_path, destination, geometry)
            meta = {
                "complete": True,
                "freeze_sha256": freeze_sha,
                "source_sha256": source["sha256"],
                "sha256": sha256_file(destination),
                "bytes": destination.stat().st_size,
                "command": command,
                "range_mode": source["range_mode"],
                "crop_x": int(geometry["crop_x"]),
                "crop_y": int(geometry["crop_y"]),
                "width": int(geometry["out_width"]),
                "height": int(geometry["out_height"]),
            }
            write_json(meta_path, meta)
        table = json.loads((MANIFESTS / "frame_tables" / f"{device}_{role}.json").read_text(encoding="utf-8"))
        size = frame_bytes(int(geometry["out_width"]), int(geometry["out_height"]))
        with destination.open("rb") as handle:
            for frame in table:
                payload = handle.read(size)
                frame_rows.append({
                    "device": device,
                    "role": role,
                    "support": support,
                    "native_index": frame["native_index"],
                    "pict_type": frame["pict_type"],
                    "pts": frame["pts"],
                    "pts_time": frame["pts_time"],
                    "in_first_five": frame["in_first_five"],
                    "in_bank_192": frame["in_bank_192"],
                    "bank_offset": frame["bank_offset"] if frame["bank_offset"] is not None else "",
                    "sha256": sha256_bytes(payload),
                })
    write_csv(RESULTS / "canonical_frame_manifest.csv", frame_rows, list(frame_rows[0].keys()))


def _assert_frame_identity(source: Path, bank: Path, geometry: dict) -> None:
    width, height = int(geometry["out_width"]), int(geometry["out_height"])
    alone = bank.with_suffix(".identity.yuv")
    ffmpeg_raw(source, alone, width, height, int(geometry["crop_x"]), int(geometry["crop_y"]), BANK_START, BANK_START, "yuv420p")
    size = frame_bytes(width, height)
    with bank.open("rb") as handle:
        handle.seek(BANK_START * size)
        embedded = handle.read(size)
    if embedded != alone.read_bytes():
        alone.unlink(missing_ok=True)
        raise RuntimeError(f"frame {BANK_START} identity failed for {bank.name}")
    alone.unlink(missing_ok=True)


def _read_manifest(name: str) -> list[dict]:
    import csv
    with (MANIFESTS / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def fingerprint_path(device: str, role: str, support: str, prefix: int) -> Path:
    return R2B / "fingerprints" / "native" / f"{device}_{role}_{support}_n{prefix}.npy"


def residual_path(device: str, role: str, support: str) -> Path:
    return R2B / "arrays" / "residuals" / "native" / f"{device}_{role}_{support}_w2.npy"


def estimate_native(freeze_sha: str, before_evaluation) -> None:
    """Estimate native fingerprints. before_evaluation is called immediately before the first evaluation device."""
    called = False
    for device in DEVICES:
        if device in EVALUATION and not called:
            before_evaluation()
            called = True
        for role in ROLES:
            for support, spec in SUPPORTS.items():
                _estimate_one(device, role, support, spec["width"], spec["height"], freeze_sha)


def _estimate_one(device: str, role: str, support: str, width: int, height: int, freeze_sha: str) -> None:
    destination = residual_path(device, role, support)
    meta_path = destination.with_suffix(".json")
    canonical = canonical_path(device, role, support)
    source_sha = sha256_file(canonical)
    meta = _meta(meta_path)
    if meta and meta.get("complete") and meta.get("freeze_sha256") in accepted_freeze_hashes(freeze_sha) and meta.get("canonical_sha256") == source_sha and destination.exists():
        log(f"reuse native fingerprint {device} {role} {support}")
        return
    if meta and meta.get("complete"):
        raise RuntimeError(f"refusing to overwrite {destination.name}")
    mode = json.loads(canonical.with_suffix(".json").read_text(encoding="utf-8"))["range_mode"]
    log(f"native PRNU {device} {role} {support}")
    bank_index = list(range(BANK_START, BANK_START + BANK_COUNT))
    first = _rgb(canonical, width, height, list(FIRST_FIVE), mode)
    bank = _rgb(canonical, width, height, bank_index, mode)
    if device == "D01" and support == "S640" and role == "flat":
        if not extract_single_matches(bank[0]):
            raise RuntimeError("D01 W2 does not reproduce extract_single")
        log("D01 S640 W2 matches extract_single")
    fingerprints, bank_w2 = process_sequence(bank, NATIVE_PREFIXES)
    first_w2 = frame_residuals(first)
    positions = list(FIRST_FIVE) + bank_index
    stack = np.concatenate([first_w2, bank_w2], axis=0)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.save(destination, stack)
    for prefix, array in fingerprints.items():
        path = fingerprint_path(device, role, support, prefix)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, array)
    write_json(meta_path, {
        "complete": True,
        "freeze_sha256": freeze_sha,
        "canonical_sha256": source_sha,
        "positions": positions,
        "range_mode": mode,
        "width": width,
        "height": height,
        "fingerprint_sha256": {str(prefix): sha256_file(fingerprint_path(device, role, support, prefix)) for prefix in NATIVE_PREFIXES},
        "residual_sha256": sha256_file(destination),
    })


def _rgb(path: Path, width: int, height: int, indices: list[int], mode: str) -> list[np.ndarray]:
    size = frame_bytes(width, height)
    images = []
    with path.open("rb") as handle:
        for index in indices:
            handle.seek(index * size)
            payload = handle.read(size)
            images.append(yuv420p_to_rgb(payload, height, width, mode))
    return images


def score_native() -> None:
    matrix_rows = []
    qualification = []
    for support in SUPPORTS:
        for prefix in NATIVE_PREFIXES:
            full = _matrix_for(support, prefix, DEVICES)
            evaluation = _matrix_for(support, prefix, EVALUATION)
            for row in full + evaluation:
                row["support"] = support
                row["prefix"] = prefix
                matrix_rows.append(row)
            qualification.extend(_qualification_from(full, support, prefix, "full"))
            qualification.extend(_qualification_from(evaluation, support, prefix, "eval"))
            for item in REPRESENTATIVE_SURFACES:
                if item["kind"] == "native" and item["support"] == support and item["prefix"] == prefix:
                    left = np.load(fingerprint_path(item["ref"], REFERENCE_ROLE, support, prefix))
                    right = np.load(fingerprint_path(item["probe"], "outdoor", support, prefix))
                    surface = R2B / "witnesses" / f"{item['id']}_surface.npy"
                    save_surface(left, right, surface)
    fields = list(matrix_rows[0].keys())
    write_csv(RESULTS / "native_fingerprint_scores.csv", matrix_rows, fields)
    write_csv(RESULTS / "native_baseline_qualification.csv", qualification, list(qualification[0].keys()))
    write_csv(RESULTS / "native_frame_scores.csv", _frame_table(), [
        "support", "ref_device", "probe_device", "relation", "ref_prefix", "probe_native_index",
        "bank", "pict_type", "pts_time", "ncc", "pce_fixed", "pce_peak", "shift_y", "shift_x",
    ])
    log(f"native scores {len(matrix_rows)} matrix rows")
    return qualification


def _matrix_for(support: str, prefix: int, devices) -> list[dict]:
    fingerprints = {}
    for device in devices:
        fingerprints[device] = np.load(fingerprint_path(device, "outdoor", support, prefix))
    references = {device: np.load(fingerprint_path(device, REFERENCE_ROLE, support, prefix)) for device in devices}
    # Reference and probe fingerprints differ by role. score_matrix uses one dict per device.
    # Build the matrix by role-specific arrays through a local pairing.
    return _role_matrix(references, fingerprints, tuple(devices))


def _role_matrix(references: dict[str, np.ndarray], probes: dict[str, np.ndarray], devices: tuple[str, ...]) -> list[dict]:
    from .analysis import complete_rank, matrix_denominators, qualifies, score_pair

    cells = {(ref, probe): score_pair(references[ref], probes[probe], True) for ref in devices for probe in devices}
    denominators = matrix_denominators("full" if devices == DEVICES else "eval")
    rows = []
    for probe in devices:
        fixed_rank = complete_rank(cells[(probe, probe)]["pce_fixed"], [cells[(ref, probe)]["pce_fixed"] for ref in devices if ref != probe])
        peak_rank = complete_rank(cells[(probe, probe)]["pce_peak"], [cells[(ref, probe)]["pce_peak"] for ref in devices if ref != probe])
        for ref in devices:
            cell = cells[(ref, probe)]
            rows.append({
                "ref_device": ref,
                "probe_device": probe,
                "relation": "genuine" if ref == probe else "different",
                "cohort": "full" if devices == DEVICES else "eval",
                "ncc": cell["ncc"],
                "pce_fixed": cell["pce_fixed"],
                "pce_peak": cell["pce_peak"],
                "pce_upstream": cell["pce_upstream"],
                "shift_y": cell["shift_y"],
                "shift_x": cell["shift_x"],
                "surface_y": cell["peak_y"],
                "surface_x": cell["peak_x"],
                "norm_ref": float(np.linalg.norm(references[ref].astype(np.float64))),
                "norm_probe": float(np.linalg.norm(probes[probe].astype(np.float64))),
                "fixed_genuine": fixed_rank["genuine_score"],
                "fixed_max_impostor": fixed_rank["max_impostor"],
                "fixed_margin": fixed_rank["margin"],
                "fixed_rank": fixed_rank["rank"],
                "fixed_ranked_first": fixed_rank["ranked_first"],
                "fixed_tie": fixed_rank["tie"],
                "fixed_qualified": qualifies(fixed_rank),
                "peak_genuine": peak_rank["genuine_score"],
                "peak_max_impostor": peak_rank["max_impostor"],
                "peak_margin": peak_rank["margin"],
                "peak_rank": peak_rank["rank"],
                "peak_ranked_first": peak_rank["ranked_first"],
                "peak_tie": peak_rank["tie"],
                "peak_qualified": qualifies(peak_rank),
                "denominator_genuine_cells": denominators["genuine_cells"],
                "denominator_different_cells": denominators["different_cells"],
                "denominator_impostors_per_probe": denominators["impostors_per_probe"],
            })
    return rows


def _qualification_from(rows: list[dict], support: str, prefix: int, cohort: str) -> list[dict]:
    output = []
    seen = set()
    for row in rows:
        if row["relation"] != "genuine" or row["probe_device"] in seen:
            continue
        seen.add(row["probe_device"])
        for variant in ("fixed", "peak"):
            output.append({
                "device": row["probe_device"],
                "support": support,
                "prefix": prefix,
                "cohort": cohort,
                "score_variant": variant,
                "genuine_score": row[f"{variant}_genuine"],
                "max_impostor": row[f"{variant}_max_impostor"],
                "margin": row[f"{variant}_margin"],
                "rank": row[f"{variant}_rank"],
                "ranked_first": row[f"{variant}_ranked_first"],
                "tie": row[f"{variant}_tie"],
                "qualified": row[f"{variant}_qualified"],
                "primary_baseline": support == PRIMARY_SUPPORT and prefix == PRIMARY_PREFIX and cohort == "full",
            })
    return output


def _frame_table() -> list[dict]:
    rows = []
    for support, spec in SUPPORTS.items():
        tables = {
            device: json.loads((MANIFESTS / "frame_tables" / f"{device}_outdoor.json").read_text(encoding="utf-8"))
            for device in DEVICES
        }
        lookups = {device: {int(frame["native_index"]): frame for frame in table} for device, table in tables.items()}
        stacks = {}
        positions = {}
        for device in DEVICES:
            meta = json.loads(residual_path(device, "outdoor", support).with_suffix(".json").read_text(encoding="utf-8"))
            positions[device] = [int(v) for v in meta["positions"]]
            stacks[device] = np.load(residual_path(device, "outdoor", support), mmap_mode="r")
        references = {device: np.load(fingerprint_path(device, REFERENCE_ROLE, support, 192)) for device in DEVICES}
        wanted = list(FIRST_FIVE) + list(range(BANK_START, BANK_START + BANK_COUNT))
        for probe in DEVICES:
            row_of = {position: index for index, position in enumerate(positions[probe])}
            selected = np.stack([stacks[probe][row_of[position]] for position in wanted])
            for ref in DEVICES:
                scored = frame_scores(references[ref], selected)
                for position, score in zip(wanted, scored):
                    info = lookups[probe][position]
                    rows.append({
                        "support": support,
                        "ref_device": ref,
                        "probe_device": probe,
                        "relation": "genuine" if ref == probe else "different",
                        "ref_prefix": 192,
                        "probe_native_index": position,
                        "bank": "first_five" if position in FIRST_FIVE else "bank_192",
                        "pict_type": info["pict_type"],
                        "pts_time": info["pts_time"],
                        "ncc": score["ncc"],
                        "pce_fixed": score["pce_fixed"],
                        "pce_peak": score["pce_peak"],
                        "shift_y": score["shift_y"],
                        "shift_x": score["shift_x"],
                    })
    return rows


def load_native_fingerprint(device: str, role: str, support: str, prefix: int) -> np.ndarray:
    return np.load(fingerprint_path(device, role, support, prefix))
