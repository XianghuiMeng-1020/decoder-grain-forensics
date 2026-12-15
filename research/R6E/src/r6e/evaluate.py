"""Frozen SVT-D0 confirmation. Definitions are imported, not rewritten."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from .common import (
    ARRAYS,
    BITSTREAMS,
    CROP_H,
    CROP_W,
    FINGERPRINTS,
    FPS,
    FRAME_END,
    KEEP_FRAMES,
    LOGS,
    MANIFESTS,
    PCE_THRESHOLDS,
    PRIMARY_SUPPORT,
    PROFILE,
    R6A2,
    RESULTS,
    ROOT,
    SKIP_FRAMES,
    SUPPORT_THRESHOLD,
    SUPPORTS,
    SVT_EXPECTED,
    TAU_B_Q18,
    TAU_N,
    budget_ok,
    log,
    read_csv,
    sha256_file,
    write_csv,
    write_json,
)


def canonical_inputs(sources: list[dict]) -> list[dict]:
    from r2b.common import command_env, frame_bytes, tool

    rows = []
    for source in sources:
        width = int(source["displayed_width"])
        height = int(source["displayed_height"])
        destination = ARRAYS / "canonical_full" / f"{source['recording_id']}.yuv"
        expected = KEEP_FRAMES * frame_bytes(width, height)
        command = [
            tool("ffmpeg"), "-y", "-hide_banner", "-loglevel", "error", "-nostdin", "-autorotate",
            "-i", source["local_path"], "-fps_mode", "passthrough", "-an",
            "-vf", f"select='between(n,{SKIP_FRAMES},{FRAME_END})'",
            "-frames:v", str(KEEP_FRAMES), "-f", "rawvideo", "-pix_fmt", "yuv420p", str(destination),
        ]
        if not destination.exists() or destination.stat().st_size != expected:
            log(f"canonical {source['recording_id']}")
            completed = subprocess.run(command, capture_output=True, text=True, check=False, env=command_env())
            if completed.returncode != 0 or destination.stat().st_size != expected:
                raise RuntimeError(f"canonical {source['recording_id']} {(completed.stderr or '')[-600:]}")
        rows.append({**source, "canonical_path": str(destination), "canonical_sha256": sha256_file(destination), "canonical_bytes": destination.stat().st_size, "resized_before_encode": False})
    write_csv(RESULTS / "canonical_input_manifest.csv", rows)
    return rows


def probe_svt() -> dict:
    from r2b.codec import encode_command
    from r2b.common import tool

    binary = tool("ffmpeg")
    sample = encode_command(Path("INPUT.yuv"), Path("OUTPUT.mp4"), 1920, 1080, PROFILE)
    completed = subprocess.run([binary, "-hide_banner", "-h", "encoder=libsvtav1"], capture_output=True, text=True, check=False)
    text = (completed.stdout or "") + (completed.stderr or "")
    library = "/opt/homebrew/opt/svt-av1/lib/libSvtAv1Enc.4.dylib"
    return {
        "ffmpeg": binary,
        "library": library,
        "library_sha256": sha256_file(Path(library)) if Path(library).is_file() else None,
        "expected_version": SVT_EXPECTED,
        "help_mentions_svt": "SVT-AV1" in text,
        "registered_command": sample,
        "params": "film-grain=8:film-grain-denoise=0:keyint=-1:scd=0:lp=1",
        "preset": 6,
        "crf": 18,
        "threads": 1,
        "system_encoder_replaced": False,
    }


def encode_cohort(sources: list[dict]) -> dict:
    from r2b.codec import decode_pair, encode
    from r4b.yuv import crop_file, frame_bytes, luma_signed_difference

    checkpoints = []
    for source in sources:
        if not budget_ok():
            raise RuntimeError("resource budget exhausted before the remaining recordings")
        path = MANIFESTS / "checkpoints" / f"{source['recording_id']}.json"
        if path.exists():
            checkpoints.append(json.loads(path.read_text(encoding="utf-8")))
            log(f"reuse {source['recording_id']}")
            continue
        payload = _one(source, encode, decode_pair, crop_file, frame_bytes, luma_signed_difference)
        write_json(path, payload)
        checkpoints.append(payload)
        log(f"checkpoint {source['recording_id']}")
    media = {
        "encoder": [row for item in checkpoints for row in item["encoder"]],
        "decoder": [row for item in checkpoints for row in item["decoder"]],
        "seeds": [row for item in checkpoints for row in item["seeds"]],
        "grain": [row for item in checkpoints for row in item["grain"]],
        "crops": [row for item in checkpoints for row in item["crops"]],
    }
    write_csv(RESULTS / "encoder_manifest.csv", media["encoder"])
    write_csv(RESULTS / "decoder_output_manifest.csv", media["decoder"])
    write_csv(RESULTS / "grain_mechanism_results.csv", media["grain"])
    (RESULTS / "effective_seed_manifest.jsonl").write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in media["seeds"]), encoding="utf-8")
    return media


def _one(source, encode, decode_pair, crop_file, frame_bytes, luma_signed_difference) -> dict:
    recording = source["recording_id"]
    width = int(source["displayed_width"])
    height = int(source["displayed_height"])
    canonical = Path(source["canonical_path"])
    destination = BITSTREAMS / f"{recording}_{PROFILE['id']}.mp4"
    if not destination.exists():
        log(f"encode {destination.name}")
        encoded = encode(canonical, destination, width, height, PROFILE)
        encoded["bitstream_sha256"] = sha256_file(destination)
        write_json(destination.with_suffix(".json"), {key: value for key, value in encoded.items() if key != "log"})
        (LOGS / f"encode_{recording}.log").write_text(encoded.get("log") or "", encoding="utf-8")
    else:
        encoded = json.loads(destination.with_suffix(".json").read_text(encoding="utf-8"))
        log(f"reuse bitstream {destination.name}")
    version = encoded.get("svt_version_line") or ""
    if SVT_EXPECTED not in version:
        raise RuntimeError(f"SVT version {version}")
    off_path = ARRAYS / "decoded_full" / f"{recording}_off.yuv"
    on_path = ARRAYS / "decoded_full" / f"{recording}_on.yuv"
    side = off_path.with_suffix(".json")
    if not (off_path.exists() and on_path.exists() and side.exists()):
        decoded = decode_pair(destination, off_path, on_path, width, height)
        write_json(side, {key: value for key, value in decoded.items() if key != "frames"})
        write_json(ARRAYS / "decoded_full" / f"{recording}_frames.json", {"frames": decoded["frames"]})
    else:
        decoded = json.loads(side.read_text(encoding="utf-8"))
        decoded["frames"] = json.loads((ARRAYS / "decoded_full" / f"{recording}_frames.json").read_text(encoding="utf-8"))["frames"]
    if int(decoded["frame_count"]) != KEEP_FRAMES:
        raise RuntimeError(f"frame count {recording}")
    difference = _difference(off_path, on_path)
    crops = _crops(source, off_path, on_path, canonical, crop_file)
    present = sum(int(frame["film_grain_present"]) != 0 for frame in decoded["frames"])
    encoder = [{
        "recording_id": recording,
        "profile": PROFILE["label"],
        "profile_id": PROFILE["id"],
        "crf": 18,
        "preset": 6,
        "film_grain": 8,
        "film_grain_denoise": 0,
        "bitstream_sha256": sha256_file(destination),
        "bitstream_bytes": destination.stat().st_size,
        "bitrate_bps": destination.stat().st_size * 8 * FPS / KEEP_FRAMES,
        "svt_version_line": version,
        "command": encoded.get("command"),
        "quality_note": "This is the historical SVT-D0 Q18 profile. It is not quality-matched to the earlier AOM CQ 28 branch.",
    }]
    decoder = [{
        "recording_id": recording,
        "bitstream_sha256": sha256_file(destination),
        "off_sha256": sha256_file(off_path),
        "on_sha256": sha256_file(on_path),
        "byte_equal": difference["byte_equal"],
        "grain_max_abs": difference["max_abs"],
        "grain_sum_square": difference["sum_square"],
        "grain_present_frames": present,
        "dav1d_version": decoded.get("dav1d_version"),
        "frame_count": KEEP_FRAMES,
        "same_bitstream": True,
    }]
    seeds = [{"recording_id": recording, "profile": PROFILE["label"], **frame} for frame in decoded["frames"]]
    grain = _grain(source, crops, frame_bytes, luma_signed_difference)
    for path in (off_path, on_path):
        path.unlink(missing_ok=True)
    return {"encoder": encoder, "decoder": decoder, "seeds": seeds, "grain": grain, "crops": crops}


def _difference(left: Path, right: Path) -> dict:
    if sha256_file(left) == sha256_file(right):
        return {"byte_equal": True, "max_abs": 0, "sum_square": 0}
    max_abs = 0
    total = 0
    with left.open("rb") as left_handle, right.open("rb") as right_handle:
        while True:
            chunk_a = left_handle.read(1 << 20)
            chunk_b = right_handle.read(len(chunk_a))
            if not chunk_a:
                break
            diff = np.frombuffer(chunk_a, dtype=np.uint8).astype(np.int16) - np.frombuffer(chunk_b, dtype=np.uint8).astype(np.int16)
            max_abs = max(max_abs, int(np.max(np.abs(diff))))
            total += int(np.square(diff).sum())
    return {"byte_equal": False, "max_abs": max_abs, "sum_square": total}


def _crops(source, off_path, on_path, canonical, crop_file) -> list[dict]:
    recording = source["recording_id"]
    width = int(source["displayed_width"])
    height = int(source["displayed_height"])
    jobs = (
        ("FULL_CENTER", "N", canonical, int(source["crop_x"]), int(source["crop_y"])),
        ("FULL_CENTER", "B", off_path, int(source["crop_x"]), int(source["crop_y"])),
        ("FULL_CENTER", "G", on_path, int(source["crop_x"]), int(source["crop_y"])),
        ("FULL_COMMON_ORIGIN", "N", canonical, 128, 128),
        ("FULL_COMMON_ORIGIN", "B", off_path, 128, 128),
        ("FULL_COMMON_ORIGIN", "G", on_path, 128, 128),
    )
    rows = []
    for condition, rep, path, x_pos, y_pos in jobs:
        destination = ARRAYS / "crops" / f"{recording}_{condition}_{rep}.yuv"
        if not destination.exists():
            crop_file(path, destination, width, height, x_pos, y_pos, CROP_W, CROP_H, KEEP_FRAMES)
        rows.append({"recording_id": recording, "condition": condition, "representation": rep, "sha256": sha256_file(destination)})
    return rows


def _grain(source, crops, frame_bytes, luma_signed_difference) -> list[dict]:
    by_key = {(row["condition"], row["representation"]): row for row in crops}
    size = frame_bytes(CROP_W, CROP_H)
    rows = []
    for condition in SUPPORTS:
        pattern = np.zeros((CROP_H, CROP_W), dtype=np.float64)
        energies = []
        max_abs = 0.0
        base_path = ARRAYS / "crops" / f"{source['recording_id']}_{condition}_B.yuv"
        grain_path = ARRAYS / "crops" / f"{source['recording_id']}_{condition}_G.yuv"
        with base_path.open("rb") as base_handle, grain_path.open("rb") as grain_handle:
            for _ in range(KEEP_FRAMES):
                diff = luma_signed_difference(base_handle.read(size), grain_handle.read(size), CROP_W, CROP_H)
                energies.append(float(np.mean(np.square(diff))))
                max_abs = max(max_abs, float(np.max(np.abs(diff))))
                pattern += diff
        pattern /= KEEP_FRAMES
        path = ARRAYS / "grain" / f"{source['recording_id']}_{condition}.npy"
        np.save(path, pattern.astype(np.float32))
        rows.append({
            "recording_id": source["recording_id"],
            "device_key": source["device_key"],
            "condition": condition,
            "pooled_frame_energy": float(np.mean(energies)),
            "mean_pattern_energy": float(np.mean(np.square(pattern))),
            "max_abs_luma": max_abs,
            "native_equals_base": by_key[(condition, "N")]["sha256"] == by_key[(condition, "B")]["sha256"],
        })
    return rows


def extract_fingerprints(sources: list[dict]) -> list[dict]:
    from r2b.color import yuv420p_to_rgb
    from r2b.prnu_local import process_sequence

    rows = []
    for source in sources:
        for condition in SUPPORTS:
            for rep in ("N", "B", "G"):
                rows.append(_extract_one(source, condition, rep, yuv420p_to_rgb, process_sequence))
        log(f"fingerprints {source['recording_id']}")
    write_csv(RESULTS / "fingerprint_manifest.csv", rows)
    write_json(RESULTS / "prnu_identity.json", {"commit": "91e1585a39287e26f9e770b71cf9124c35d9248d", "wavelet": "db4", "levels": 4, "sigma": 5.0, "frames": KEEP_FRAMES})
    return rows


def _extract_one(source, condition, rep, yuv420p_to_rgb, process_sequence) -> dict:
    recording = source["recording_id"]
    source_path = ARRAYS / "crops" / f"{recording}_{condition}_{rep}.yuv"
    destination = FINGERPRINTS / f"{PROFILE['label']}__{condition}__{recording}__{rep}.npy"
    sidecar = destination.with_suffix(".json")
    source_sha = sha256_file(source_path)
    if destination.exists() and sidecar.exists() and json.loads(sidecar.read_text(encoding="utf-8")).get("source_sha256") == source_sha:
        return json.loads(sidecar.read_text(encoding="utf-8"))["manifest_row"]
    size = CROP_W * CROP_H * 3 // 2
    payload = source_path.read_bytes()
    frames = [yuv420p_to_rgb(payload[index * size:(index + 1) * size], CROP_H, CROP_W, source["range_mode"]) for index in range(KEEP_FRAMES)]
    fingerprints, _residuals = process_sequence(frames, (KEEP_FRAMES,))
    array = np.array(fingerprints[KEEP_FRAMES], dtype=np.float32, copy=True)
    np.save(destination, array)
    manifest_row = {
        "recording_id": recording,
        "device_key": source["device_key"],
        "model_id": source["model_id"],
        "condition": condition,
        "representation": rep,
        "profile": PROFILE["label"],
        "relative_path": destination.resolve().relative_to(ROOT).as_posix(),
        "sha256": sha256_file(destination),
        "source_sha256": source_sha,
        "capture_class": {"N": "native_displayed_crop", "B": "same_bitstream_decoder_grain_disabled", "G": "same_bitstream_decoder_grain_enabled"}[rep],
    }
    write_json(sidecar, {"source_sha256": source_sha, "manifest_row": manifest_row})
    return manifest_row


def score_cohort(sources: list[dict], manifest: list[dict]) -> dict:
    from r6cd.common import load_pce_scores
    from r6cd.forensics import _store
    from r4a.metrics import argmax_signed, correlation_from_arrays, pce_parts, relation_fields
    from r4ar.availability import available_observation, labels_for_result, select_permitted

    zero_lag_ncc = load_pce_scores().zero_lag_ncc
    paths = {(row["condition"], row["recording_id"], row["representation"]): ROOT / row["relative_path"] for row in manifest}
    cache = {}

    def load(condition, recording, rep):
        key = (condition, recording, rep)
        if key not in cache:
            cache[key] = np.load(paths[key])
        return cache[key]

    devices = []
    for source in sources:
        if source["device_key"] not in devices:
            devices.append(source["device_key"])
    models = {row["device_key"]: row["model_id"] for row in sources}
    score_rows, component_rows, attribution_rows, label_rows, failures = [], [], [], [], []
    for condition in SUPPORTS:
        for reference in devices:
            for probe in devices:
                relation = relation_fields(reference, probe, models[reference], models[probe])
                base = {
                    "profile": PROFILE["label"],
                    "condition": condition,
                    "reference_device": reference,
                    "probe_device": probe,
                    "reference_recording": f"{reference}_R1",
                    "probe_recording": f"{probe}_P1",
                    **relation,
                }
                arrays = {
                    "k_rb": load(condition, f"{reference}_R1", "B"),
                    "k_rg": load(condition, f"{reference}_R1", "G"),
                    "k_pb": load(condition, f"{probe}_P1", "B"),
                    "k_pg": load(condition, f"{probe}_P1", "G"),
                }
                result = available_observation("A", select_permitted("A", arrays))
                for name, item in result["surface_identity_detail"].items():
                    if not item["passed"]:
                        failures.append({"condition": condition, "reference": reference, "probe": probe, "identity": name, "max_abs": item["max_abs"]})
                _store(base, result, arrays, score_rows, component_rows, attribution_rows, zero_lag_ncc)
                for label in labels_for_result(result):
                    if int(label["threshold"]) in PCE_THRESHOLDS:
                        label_rows.append({**base, "availability_mode": "A", **label})
                left = load(condition, f"{reference}_R1", "N")
                right = load(condition, f"{probe}_P1", "N")
                surface = correlation_from_arrays(left, right)
                origin = pce_parts(surface, 0, 0)
                y_peak, x_peak = argmax_signed(surface)
                peak = pce_parts(surface, y_peak, x_peak)
                score_rows.append({**base, "pair": "NN", "score_setting": "fixed_H0", "pce": origin["S"], "shift_y": 0, "shift_x": 0, "ncc": float(zero_lag_ncc(left, right)), "quantity": "fixed_H0"})
                score_rows.append({**base, "pair": "NN", "score_setting": "ordinary_peak_search", "pce": peak["S"], "shift_y": peak["shift_y"], "shift_x": peak["shift_x"], "ncc": None, "quantity": "independent_peak_search"})
        log(f"scored {condition}")
    for row in score_rows:
        setting = row["score_setting"]
        row["quantity"] = {"fixed_H0": "fixed_H0", "common_HGG": "common_HGG", "common_HBB": "common_HBB", "ordinary_peak_search": "independent_peak_search"}.get(setting, row.get("quantity"))
        row["coordinate_representation"] = {
            "fixed_H0": "signed_displacement_fixed_at_0_0",
            "common_HGG": "signed_displacement_of_GG_argmax_applied_to_every_component",
            "common_HBB": "signed_displacement_of_BB_argmax_applied_to_every_component",
            "ordinary_peak_search": "each_surface_uses_its_own_signed_argmax_displacement",
        }.get(setting, "")
    write_csv(RESULTS / "forensic_score_matrices.csv", score_rows)
    write_csv(RESULTS / "correlation_component_results.csv", component_rows)
    write_csv(RESULTS / "pce_attribution_results.csv", attribution_rows)
    write_csv(RESULTS / "assessment_labels.csv", label_rows)
    write_json(RESULTS / "surface_identity_failures.json", {"failures": failures})
    return {"failures": failures, "scores": score_rows, "components": component_rows, "labels": label_rows, "devices": devices}


def observe_ccev(manifest: list[dict]) -> list[dict]:
    from r6a2.inference import apply_hypothesis, score_fingerprint
    from r6a2.pipeline import TemplateIndex
    from r6cd.forensics import ccev_interface

    if ccev_interface() != ["fingerprint", "templates"]:
        raise RuntimeError("CCEV inference signature changed")
    template_rows = read_csv(R6A2 / "manifests" / "template_bank_manifest.csv")
    for row in template_rows:
        row["sessions"] = int(float(row["sessions"]))
        row["schedule_offset"] = int(float(row["schedule_offset"]))
    spectrum = read_csv(R6A2 / "manifests" / "spectrum_control_construction.csv")
    for row in spectrum:
        row["seed"] = int(float(row["seed"]))
        row["sessions"] = int(float(row["sessions"]))
    index = TemplateIndex(template_rows, spectrum, R6A2 / "templates" / "empirical" / "U_m02_precrop.npy")
    rows = []
    for item in manifest:
        geometry = _device_geometry(item["device_key"])
        support = "full_center" if item["condition"] == "FULL_CENTER" else "full_common_origin"
        bundle = index.bundle(f"{geometry}|{support}|s1")
        array = np.load(ROOT / item["relative_path"])
        result = apply_hypothesis(score_fingerprint(array, bundle), True)
        rows.append({
            "recording_id": item["recording_id"],
            "device_key": item["device_key"],
            "condition": item["condition"],
            "representation": item["representation"],
            "profile": PROFILE["label"],
            "template_key": f"{geometry}|{support}|s1",
            "hypothesis": "existing_unweighted_recurrence_aggregate",
            "target_seeds_read": False,
            "metadata_reordered": False,
            "ccev_w2_extended": False,
            "status": result["status"],
            "primary_score": result["primary_score"],
            "empirical_score": result["empirical_score"],
            "empirical_availability": "UNAVAILABLE" if result["empirical_score"] is None else "AVAILABLE",
            "max_control_score": result["max_control_score"],
            "capture_class": item["capture_class"],
        })
    write_csv(RESULTS / "observed_ccev_inference_results.csv", rows)
    return rows


def seal_observed(extra_names: list[str]) -> dict:
    names = ["observed_ccev_inference_results.csv", *extra_names]
    payload = {
        "files": {name: sha256_file(RESULTS / name) for name in names},
        "private_seed_validation_written": False,
        "private_counterfactual_written": False,
        "target_seed_list_used": False,
        "hypothesis": "existing_unweighted_recurrence_aggregate",
        "ccev_w2_extended_to_a_new_variant": False,
    }
    write_json(RESULTS / "inference_output_freeze.json", payload)
    return payload


def private_confirmation(seeds: list[dict], components: list[dict], manifest: list[dict]) -> dict:
    from r6a.schedule import load_historical_recurrence
    from r6a2.inference import projection_score

    seal = json.loads((RESULTS / "inference_output_freeze.json").read_text(encoding="utf-8"))
    if seal.get("private_seed_validation_written") is not False or seal.get("private_counterfactual_written") is not False:
        raise RuntimeError("private confirmation started before the observed seal")
    predicted = [int(seed) for seed in load_historical_recurrence().recurrence(KEEP_FRAMES)]
    grouped = {}
    for seed in seeds:
        grouped.setdefault(seed["recording_id"], []).append(seed)
    seed_rows = []
    for recording, frames in grouped.items():
        ordered = [int(frame["seed"]) for frame in frames]
        seed_rows.append({
            "recording_id": recording,
            "order_agreement": ordered == predicted,
            "multiset_agreement": sorted(ordered) == sorted(predicted),
            "unique_seeds": len(set(ordered)),
            "repeated_seed_states": len(ordered) - len(set(ordered)),
            "missing_from_recurrence": len(set(predicted) - set(ordered)),
            "extra_seeds": len(set(ordered) - set(predicted)),
            "grain_present_frames": sum(int(frame["film_grain_present"]) != 0 for frame in frames),
            "schedule_was_not_fit_to_target": True,
        })
    by_key = {(row["condition"], row["recording_id"], row["representation"]): row for row in manifest}
    template_rows = read_csv(R6A2 / "manifests" / "template_bank_manifest.csv")
    primaries = {
        (row["geometry"], row["support"]): ROOT / row["relative_path"]
        for row in template_rows
        if row["role"] == "primary" and row["support"] in {"full_center", "full_common_origin"} and str(row["sessions"]) in {"1", "1.0"}
    }
    alignments = []
    devices = sorted({row["device_key"] for row in manifest})
    geometry_of = {row["device_key"]: _device_geometry(row["device_key"]) for row in manifest}
    for condition in SUPPORTS:
        support = "full_center" if condition == "FULL_CENTER" else "full_common_origin"
        for device in devices:
            geometry = geometry_of[device]
            template = np.load(primaries[(geometry, support)])
            for suffix in ("R1", "P1"):
                recording = f"{device}_{suffix}"
                grain = np.load(ROOT / by_key[(condition, recording, "G")]["relative_path"])
                base = np.load(ROOT / by_key[(condition, recording, "B")]["relative_path"])
                alignments.append({
                    "recording_id": recording,
                    "condition": condition,
                    "true_change_alignment": projection_score(grain.astype(np.float64) - base.astype(np.float64), template),
                    "quantity": "private_alignment_to_unweighted_aggregate",
                })
    names = {"H0": "fixed_H0", "HGG": "common_HGG", "HBB": "common_HBB"}
    joints = [{
        "condition": row["condition"],
        "reference_device": row["reference_device"],
        "probe_device": row["probe_device"],
        "coordinate": names.get(row["coordinate"], row["coordinate"]),
        "true_joint": row["C_DD"],
        "relation": row["relation"],
    } for row in components]
    write_csv(RESULTS / "private_seed_validation.csv", seed_rows)
    write_csv(RESULTS / "private_alignment_validation.csv", alignments)
    write_csv(RESULTS / "private_joint_contribution.csv", joints)
    return {"seeds": seed_rows, "alignments": alignments}


def _device_geometry(device: str) -> str:
    sources = read_csv(RESULTS / "registered_source_manifest.csv")
    row = next(item for item in sources if item["device_key"] == device)
    return f"{row['displayed_width']}x{row['displayed_height']}"


def w2_projection(sources: list[dict], manifest: list[dict]) -> dict:
    """Fixed-location NCC projection. The truth is the grain-off score at the same origin."""
    from r6b0.match import direct_ncc
    from r6b2.projection import project_scores

    by_key = {(row["condition"], row["recording_id"], row["representation"]): ROOT / row["relative_path"] for row in manifest}
    templates = _template_bank()
    devices = []
    models = {}
    for source in sources:
        if source["device_key"] not in devices:
            devices.append(source["device_key"])
        models[source["device_key"]] = source["model_id"]
    observed_rows = []
    for condition in SUPPORTS:
        support = "full_center" if condition == "FULL_CENTER" else "full_common_origin"
        for reference in devices:
            for probe in devices:
                geometry = f"{_width_height(reference)}"
                bundle = templates[(geometry, support)]
                reference_native = np.load(by_key[(condition, f"{reference}_R1", "N")])
                probe_grain = np.load(by_key[(condition, f"{probe}_P1", "G")])
                for family, control, template in bundle:
                    if template is None:
                        observed_rows.append(_empty_projection(condition, reference, probe, models, family, control, "UNAVAILABLE"))
                        continue
                    projected = project_scores(reference_native, probe_grain, template)
                    observed_rows.append({
                        "condition": condition,
                        "reference_device": reference,
                        "probe_device": probe,
                        "genuine": reference == probe,
                        "same_model": models[reference] == models[probe],
                        "relation": "genuine" if reference == probe else ("same_model_impostor" if models[reference] == models[probe] else "different_model_impostor"),
                        "family": family,
                        "control": control,
                        "status": projected["status"],
                        "observed_ncc": projected["observed_ncc"],
                        "projected_ncc": projected["projected_ncc"],
                        "location": "fixed_H0",
                        "target_b_used": False,
                    })
    write_csv(RESULTS / "observed_w2_projection.csv", observed_rows)
    return {"observed": observed_rows, "by_key": by_key, "devices": devices, "models": models}


def private_w2(observed_rows: list[dict], by_key: dict) -> list[dict]:
    from r6b0.match import direct_ncc

    rows = []
    perturbations = []
    for row in observed_rows:
        if row["family"] != "codec" or row["control"] != "primary":
            continue
        condition = row["condition"]
        reference = np.load(by_key[(condition, f"{row['reference_device']}_R1", "N")])
        base = np.load(by_key[(condition, f"{row['probe_device']}_P1", "B")])
        native = np.load(by_key[(condition, f"{row['probe_device']}_P1", "N")])
        truth = direct_ncc(reference, base, 0, 0)
        native_score = direct_ncc(reference, native, 0, 0)
        if row.get("projected_ncc") in ("", None) or truth is None or row.get("observed_ncc") in ("", None):
            rows.append({**row, "status": "UNDEFINED", "absolute_error": None, "noop_absolute_error": None})
            continue
        projected = float(row["projected_ncc"])
        observed = float(row["observed_ncc"])
        error = abs(projected - float(truth))
        noop = abs(observed - float(truth))
        rows.append({
            **row,
            "status": "DEFINED",
            "S_B_fixed_H0": float(truth),
            "S_N_fixed_H0": None if native_score is None else float(native_score),
            "absolute_error": error,
            "noop_absolute_error": noop,
            "error_reduction": noop - error,
            "improves_noop": error < noop,
            "correct_direction": int(np.sign(projected - observed)) == int(np.sign(float(truth) - observed)),
            "quantity": "fixed_location_projection_not_an_independently_maximized_grain_off_score",
        })
        for representation, array in (("B", base), ("N", native)):
            from r6b2.projection import project_scores
            template = _primary_template(row)
            if template is None:
                continue
            control = project_scores(reference, array, template)
            if control["status"] != "DEFINED":
                perturbations.append({"condition": condition, "reference_device": row["reference_device"], "probe_device": row["probe_device"], "representation": representation, "status": control["status"]})
                continue
            delta = float(control["projected_ncc"]) - float(control["observed_ncc"])
            threshold = TAU_N if representation == "N" else TAU_B_Q18
            perturbations.append({
                "condition": condition,
                "reference_device": row["reference_device"],
                "probe_device": row["probe_device"],
                "relation": row["relation"],
                "representation": representation,
                "status": "DEFINED",
                "absolute_perturbation": abs(delta),
                "signed_perturbation": delta,
                "threshold": threshold,
                "observed_crosses": float(control["observed_ncc"]) >= threshold,
                "projected_crosses": float(control["projected_ncc"]) >= threshold,
                "hypothetical_threshold_change": (float(control["observed_ncc"]) >= threshold) != (float(control["projected_ncc"]) >= threshold),
            })
    write_csv(RESULTS / "private_w2_error.csv", rows)
    write_csv(RESULTS / "negative_control_perturbations.csv", perturbations)
    return rows


def _primary_template(row: dict):
    bank = _template_bank()
    geometry = _width_height(row["reference_device"])
    support = "full_center" if row["condition"] == "FULL_CENTER" else "full_common_origin"
    for family, control, template in bank[(f"{geometry}", support)]:
        if family == "codec" and control == "primary":
            return template
    return None


def _width_height(device: str) -> str:
    return _device_geometry(device)


_BANK = None


def _template_bank() -> dict:
    global _BANK
    if _BANK is None:
        _BANK = _build_template_bank()
    return _BANK


def _build_template_bank() -> dict:
    from r6a2.synthesis import phase_randomized

    rows = read_csv(R6A2 / "manifests" / "template_bank_manifest.csv")
    bank = {}
    primaries = [row for row in rows if row["role"] == "primary" and row["support"] in {"full_center", "full_common_origin"} and str(row["sessions"]) in {"1", "1.0"}]
    wrongs = [row for row in rows if row["role"] == "wrong" and row["support"] in {"full_center", "full_common_origin"} and str(row["sessions"]) in {"1", "1.0"}]
    for primary in primaries:
        key = (primary["geometry"], primary["support"])
        items = [("codec", "primary", np.load(ROOT / primary["relative_path"]))]
        for wrong in wrongs:
            if (wrong["geometry"], wrong["support"]) == key:
                items.append(("wrong_schedule", f"offset_{int(float(wrong['schedule_offset']))}", np.load(ROOT / wrong["relative_path"])))
        for seed in (61201, 61202, 61203, 61204):
            control, _imaginary, _relative = phase_randomized(items[0][2], seed)
            items.append(("phase", f"seed_{seed}", control))
        items.append(("empirical", "historical_donor", None))
        bank[key] = items
    return bank


def _empty_projection(condition, reference, probe, models, family, control, status) -> dict:
    return {
        "condition": condition,
        "reference_device": reference,
        "probe_device": probe,
        "genuine": reference == probe,
        "same_model": models[reference] == models[probe],
        "relation": "genuine" if reference == probe else ("same_model_impostor" if models[reference] == models[probe] else "different_model_impostor"),
        "family": family,
        "control": control,
        "status": status,
        "observed_ncc": None,
        "projected_ncc": None,
        "location": "fixed_H0",
        "target_b_used": False,
    }
