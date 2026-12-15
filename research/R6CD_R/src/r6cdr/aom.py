"""AOM-E1/E0 encodes with a rebuilt libaom 3.12.1. The system aomenc is not used."""

from __future__ import annotations

import json
import os
import platform
import subprocess
from pathlib import Path

import numpy as np

from .common import (
    ARRAYS,
    BITSTREAMS,
    BUILD,
    CROP_H,
    CROP_W,
    DEVICES,
    FINGERPRINTS,
    FPS,
    HISTORICAL_AOMENC_SHA,
    KEEP_FRAMES,
    LIBAOM_COMMIT,
    LIBAOM_TAG,
    LOGS,
    MANIFESTS,
    PCE_THRESHOLDS,
    R5,
    R6A2,
    RESULTS,
    ROOT,
    STAGE,
    SUPPORTS,
    log,
    read_csv,
    sha256_file,
    write_csv,
    write_json,
)

PROFILES = (("AOM-E0", 0), ("AOM-E1", 8))


def locate_rebuilt_encoder() -> Path | None:
    preferred = STAGE / "toolchain" / "recovered-3.12.1" / "bin" / "aomenc"
    if preferred.is_file() and os.access(preferred, os.X_OK) and "3.15.3" not in str(preferred):
        return preferred
    if not BUILD.is_dir():
        return None
    found = [path for path in BUILD.rglob("aomenc") if path.is_file() and os.access(path, os.X_OK) and "3.15.3" not in str(path) and "bottle-sequoia" not in path.parts]
    found = [path for path in found if "/opt/homebrew/" not in str(path)]
    return sorted(found, key=lambda path: path.stat().st_mtime)[-1] if found else None


def probe_encoder(binary: Path) -> dict:
    env = os.environ.copy()
    lib_dir = _library_dir(binary)
    if lib_dir is not None:
        env["DYLD_LIBRARY_PATH"] = str(lib_dir) + os.pathsep + env.get("DYLD_LIBRARY_PATH", "")
    completed = subprocess.run([str(binary), "--help"], capture_output=True, text=True, check=False, env=env)
    text = (completed.stdout or "") + "\n" + (completed.stderr or "")
    version = next((line.strip() for line in text.splitlines() if "AV1 Encoder" in line or "AOMedia" in line), "")
    denoise_lines = [line.strip() for line in text.splitlines() if "denoise" in line.lower()]
    digest = sha256_file(binary)
    original = digest == HISTORICAL_AOMENC_SHA
    dylib = next(lib_dir.glob("libaom.3.12.1.dylib"), None) if lib_dir is not None else None
    return {
        "path": str(binary),
        "sha256": digest,
        "bytes": binary.stat().st_size,
        "version_line": version,
        "help_returncode": completed.returncode,
        "denoise_help_lines": denoise_lines,
        "denoise_option_present": any("denoise-noise-level" in line for line in denoise_lines),
        "enable_dnl_denoising_default": "1 (true) when denoise-noise-level is enabled. The registered command does not override it.",
        "is_rebuilt_executable": not original,
        "is_original_cellar_binary": original,
        "identity": "recovered_historical_executable" if original else "rebuilt_executable",
        "system_encoder_replaced": False,
        "system_aomenc_3_15_3_used": False,
        "source_origin": "https://aomedia.googlesource.com/aom",
        "release_tag": LIBAOM_TAG,
        "commit": LIBAOM_COMMIT,
        "official_source_retrieved": False,
        "recovery": {
            "bottle_platform": "arm64_sequoia",
            "bottle_sha256": "7187a5accf9da7614d96b6fb07df1c0b144cfb096d920e9936fa78b6fba18c4a",
            "formula_source": "Homebrew/homebrew-core aom 3.12.1, tag v3.12.1, revision 10aece4157eb79315da205f39e19bf6ab3ee30d0",
            "unmodified_bottle_libaom_sha256": "817244a23574aee8bf438e0876003215def31e31e5f26be274bdede5f067267b",
            "working_libaom_sha256": sha256_file(dylib) if dylib is not None else None,
            "working_libaom_bytes": dylib.stat().st_size if dylib is not None else None,
            "historical_cellar_libaom_sha256_recorded": "e02a56bc3c8f8acced36d6e1f6d2ac2a4c50f08c9528bb10c510c0295e4c8559",
            "historical_cellar_libaom_present": False,
            "libvmaf": "/opt/homebrew/opt/libvmaf/lib/libvmaf.3.dylib",
            "note": "aomenc bytes match the audited Cellar executable. The bottle libaom still contained the @@HOMEBREW_PREFIX@@ placeholder, so only that local dylib install name was pointed at the already installed libvmaf 3.2.1 and re-signed. The working dylib hash is therefore neither the unmodified bottle payload nor the absent historical cellar dylib. Official googlesource was unreachable, so this is not a source rebuild. System aomenc 3.15.3 was not used.",
        },
        "platform": platform.platform(),
        "dyld_library_path": str(lib_dir) if lib_dir else "",
        "environment": env,
    }


def _library_dir(binary: Path) -> Path | None:
    for candidate in (binary.parent, binary.parent / "lib", binary.parent.parent / "lib"):
        if list(candidate.glob("libaom*.dylib")):
            return candidate
    return None


def command_for(binary: Path, source: Path, destination: Path, width: int, height: int, denoise: int) -> list[str]:
    if "3.15.3" in str(binary) or str(binary).startswith("/opt/homebrew/"):
        raise RuntimeError(f"refusing system or 3.15.3 encoder {binary}")
    return [
        str(binary),
        "--codec=av1",
        f"--width={width}",
        f"--height={height}",
        "--fps=15/1",
        "--bit-depth=8",
        "--profile=0",
        "--cpu-used=6",
        "--passes=1",
        "--end-usage=q",
        "--cq-level=28",
        "--target-bitrate=0",
        "--threads=1",
        "--row-mt=0",
        "--ivf",
        "--kf-min-dist=0",
        "--kf-max-dist=9999",
        f"--denoise-noise-level={denoise}",
        "-o",
        str(destination),
        str(source),
    ]


def source_rows() -> list[dict]:
    rows = read_csv(ROOT / "research" / "R6CD" / "results" / "registered_source_manifest.csv")
    verified = []
    for row in rows:
        path = Path(row["canonical_path"])
        digest = sha256_file(path)
        verified.append({**row, "reverified_sha256": digest, "hash_matches_r5": digest == row["canonical_sha256"] and digest == row["manifest_sha256"]})
        if digest != row["canonical_sha256"]:
            raise RuntimeError(f"canonical hash mismatch {row['recording_id']}")
    return verified


def encode_profile(sources: list[dict], probe: dict) -> dict:
    from r2b.codec import decode_pair, yuv_metrics
    from r4b.yuv import crop_file, frame_bytes, luma_signed_difference

    binary = Path(probe["path"])
    env = probe["environment"]
    encoder_rows = []
    decoder_rows = []
    seed_rows = []
    matched_rows = []
    grain_rows = []
    negative_rows = []
    for source in sources:
        for profile, denoise in PROFILES:
            checkpoint = MANIFESTS / "checkpoints" / f"{source['recording_id']}_{profile}.json"
            if checkpoint.exists():
                payload = json.loads(checkpoint.read_text(encoding="utf-8"))
                encoder_rows.extend(payload["encoder"])
                decoder_rows.extend(payload["decoder"])
                seed_rows.extend(payload["seeds"])
                matched_rows.extend(payload["matched"])
                grain_rows.extend(payload["grain"])
                negative_rows.extend(payload["negative"])
                log(f"reuse {source['recording_id']} {profile}")
                continue
            added = _one_encode(source, profile, denoise, binary, env, decode_pair, yuv_metrics, crop_file, frame_bytes, luma_signed_difference)
            encoder_rows.extend(added["encoder"])
            decoder_rows.extend(added["decoder"])
            seed_rows.extend(added["seeds"])
            matched_rows.extend(added["matched"])
            grain_rows.extend(added["grain"])
            negative_rows.extend(added["negative"])
            write_json(checkpoint, added)
            log(f"checkpoint {source['recording_id']} {profile}")
    write_csv(RESULTS / "encoder_manifest.csv", encoder_rows)
    write_csv(RESULTS / "decoder_output_manifest.csv", decoder_rows)
    _write_jsonl(RESULTS / "effective_seed_manifest.jsonl", seed_rows)
    write_csv(RESULTS / "matched_base_results.csv", matched_rows)
    write_csv(RESULTS / "grain_mechanism_results.csv", grain_rows)
    write_csv(RESULTS / "negative_control_results.csv", negative_rows)
    return {"encoder": encoder_rows, "decoder": decoder_rows, "seeds": seed_rows, "matched": matched_rows, "grain": grain_rows, "negative": negative_rows}


def _one_encode(source, profile, denoise, binary, env, decode_pair, yuv_metrics, crop_file, frame_bytes, luma_signed_difference) -> dict:
    recording = source["recording_id"]
    width = int(source["displayed_width"])
    height = int(source["displayed_height"])
    canonical = Path(source["canonical_path"])
    y4m = ARRAYS / "y4m" / f"{recording}.y4m"
    destination = BITSTREAMS / f"{recording}_{profile}.ivf"
    if not (destination.exists() and destination.with_suffix(".json").exists()):
        _write_y4m(canonical, y4m, width, height)
        command = command_for(binary, y4m, destination, width, height, denoise)
        log(f"encode {destination.name}")
        completed = subprocess.run(command, capture_output=True, text=True, check=False, env=env)
        log_text = (completed.stdout or "") + "\n" + (completed.stderr or "")
        (LOGS / f"encode_{recording}_{profile}.log").write_text(log_text, encoding="utf-8")
        if completed.returncode != 0:
            raise RuntimeError(f"{profile} encode failed for {recording}: {log_text[-1500:]}")
        write_json(destination.with_suffix(".json"), {"command": command, "returncode": completed.returncode})
        y4m.unlink(missing_ok=True)
    else:
        command = json.loads(destination.with_suffix(".json").read_text(encoding="utf-8"))["command"]
        log(f"reuse bitstream {destination.name}")
    off_path = ARRAYS / "decoded_full" / f"{recording}_{profile}_off.yuv"
    on_path = ARRAYS / "decoded_full" / f"{recording}_{profile}_on.yuv"
    side = off_path.with_suffix(".json")
    if not (off_path.exists() and on_path.exists() and side.exists()):
        decoded = decode_pair(destination, off_path, on_path, width, height)
        write_json(side, {key: value for key, value in decoded.items() if key != "frames"})
        write_json(ARRAYS / "decoded_full" / f"{recording}_{profile}_frames.json", {"frames": decoded["frames"]})
    else:
        decoded = json.loads(side.read_text(encoding="utf-8"))
        decoded["frames"] = json.loads((ARRAYS / "decoded_full" / f"{recording}_{profile}_frames.json").read_text(encoding="utf-8"))["frames"]
    if int(decoded["frame_count"]) != KEEP_FRAMES:
        raise RuntimeError(f"frame count {recording} {profile}")
    difference = _packed_difference(off_path, on_path)
    metrics = _reconstruction(canonical, off_path, yuv_metrics)
    present = sum(int(frame["film_grain_present"]) != 0 for frame in decoded["frames"])
    crops = _crops(source, profile, off_path, on_path, crop_file)
    encoder = [
        {
            "recording_id": recording,
            "profile": profile,
            "denoise_noise_level": denoise,
            "width": width,
            "height": height,
            "cq_level": 28,
            "cpu_used": 6,
            "bitstream_sha256": sha256_file(destination),
            "bitstream_bytes": destination.stat().st_size,
            "bitrate_bps": destination.stat().st_size * 8 * FPS / KEEP_FRAMES,
            "reconstruction_psnr": metrics["psnr"],
            "reconstruction_mse": metrics["mse"],
            "reconstruction_mae": metrics["mae"],
            "encoder_sha256": sha256_file(binary),
            "version_line": probe_version_from_help_cache(),
            "command": command,
            "quality_note": "SVT CRF 18 and AOM CQ 28 are not quality-matched settings.",
        }
    ]
    decoder = [
        {
            "recording_id": recording,
            "profile": profile,
            "bitstream_sha256": sha256_file(destination),
            "off_sha256": sha256_file(off_path),
            "on_sha256": sha256_file(on_path),
            "byte_equal": difference["byte_equal"],
            "grain_max_abs": difference["max_abs"],
            "grain_sum_square": difference["sum_square"],
            "grain_present_frames": present,
            "dav1d_version": decoded.get("dav1d_version"),
            "frame_count": KEEP_FRAMES,
        }
    ]
    seeds = [{"recording_id": recording, "profile": profile, **frame} for frame in decoded["frames"]]
    matched = _matched(source, profile, crops) if profile == "AOM-E1" else []
    grain = _grain(source, profile, crops, frame_bytes, luma_signed_difference)
    negative = []
    if profile == "AOM-E0":
        negative.append(
            {
                "recording_id": recording,
                "profile": profile,
                "byte_equal": difference["byte_equal"],
                "grain_max_abs": difference["max_abs"],
                "grain_sum_square": difference["sum_square"],
                "grain_present_frames": present,
                "capture_class": "independently_encoded_grain_absent_not_native_capture",
                "status": "PASS" if difference["byte_equal"] and difference["max_abs"] == 0 and present == 0 else "FAIL",
            }
        )
    for path in (off_path, on_path):
        path.unlink(missing_ok=True)
    return {"encoder": encoder, "decoder": decoder, "seeds": seeds, "matched": matched, "grain": grain, "negative": negative}


def probe_version_from_help_cache() -> str:
    path = MANIFESTS / "encoder_profile_manifest.json"
    if not path.is_file():
        return ""
    return json.loads(path.read_text(encoding="utf-8")).get("probe", {}).get("version_line", "")


def _write_y4m(source: Path, destination: Path, width: int, height: int) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame_size = width * height * 3 // 2
    header = f"YUV4MPEG2 W{width} H{height} F15:1 Ip A0:0 C420\n".encode()
    with source.open("rb") as incoming, destination.open("wb") as outgoing:
        outgoing.write(header)
        for _ in range(KEEP_FRAMES):
            frame = incoming.read(frame_size)
            if len(frame) != frame_size:
                raise RuntimeError(f"canonical frame short read {source}")
            outgoing.write(b"FRAME\n")
            outgoing.write(frame)


def _reconstruction(canonical: Path, decoded: Path, yuv_metrics) -> dict:
    with canonical.open("rb") as left_handle, decoded.open("rb") as right_handle:
        left = left_handle.read()
        right = right_handle.read()
    return yuv_metrics(left, right)


def _packed_difference(left: Path, right: Path) -> dict:
    if sha256_file(left) == sha256_file(right):
        return {"byte_equal": True, "max_abs": 0, "sum_square": 0}
    max_abs = 0
    sum_square = 0
    with left.open("rb") as left_handle, right.open("rb") as right_handle:
        while True:
            a = left_handle.read(1 << 20)
            b = right_handle.read(len(a))
            if not a:
                break
            diff = np.frombuffer(a, dtype=np.uint8).astype(np.int16) - np.frombuffer(b, dtype=np.uint8).astype(np.int16)
            max_abs = max(max_abs, int(np.max(np.abs(diff))))
            sum_square += int(np.square(diff).sum())
    return {"byte_equal": False, "max_abs": max_abs, "sum_square": sum_square}


def _crops(source: dict, profile: str, off_path: Path, on_path: Path, crop_file) -> list[dict]:
    recording = source["recording_id"]
    width = int(source["displayed_width"])
    height = int(source["displayed_height"])
    jobs = (
        ("FULL_CENTER", "B", off_path, int(source["crop_x"]), int(source["crop_y"])),
        ("FULL_CENTER", "G", on_path, int(source["crop_x"]), int(source["crop_y"])),
        ("FULL_COMMON_ORIGIN", "B", off_path, int(source["common_origin_x"]), int(source["common_origin_y"])),
        ("FULL_COMMON_ORIGIN", "G", on_path, int(source["common_origin_x"]), int(source["common_origin_y"])),
    )
    rows = []
    for condition, rep, path, x_pos, y_pos in jobs:
        destination = ARRAYS / "crops" / f"{recording}_{profile}_{condition}_{rep}.yuv"
        if not destination.exists():
            crop_file(path, destination, width, height, x_pos, y_pos, CROP_W, CROP_H, KEEP_FRAMES)
        rows.append({"recording_id": recording, "profile": profile, "condition": condition, "representation": rep, "path": destination, "sha256": sha256_file(destination)})
    return rows


def _matched(source: dict, profile: str, crops: list[dict]) -> list[dict]:
    rows = []
    for crop in crops:
        if crop["representation"] != "B":
            continue
        other = ARRAYS / "crops" / f"{source['recording_id']}_AOM-E0_{crop['condition']}_B.yuv"
        if not other.exists():
            difference = {"byte_equal": None, "max_abs": None, "sum_square": None}
            status = "WAITING_FOR_E0"
        else:
            difference = _packed_difference(crop["path"], other)
            status = "COMPARED"
        rows.append(
            {
                "recording_id": source["recording_id"],
                "profile": profile,
                "condition": crop["condition"],
                "comparison": "AOM-E1_B_versus_AOM-E0_B",
                "status": status,
                "byte_equal": difference["byte_equal"],
                "max_abs": difference["max_abs"],
                "sum_square": difference["sum_square"],
                "equality_required": False,
                "note": "Encoder-side denoising can change reconstructed pixels. E0 is an independently encoded grain-absent representation, not a native capture.",
            }
        )
    return rows


def _grain(source, profile, crops, frame_bytes, luma_signed_difference) -> list[dict]:
    rows = []
    by_key = {(row["condition"], row["representation"]): row for row in crops}
    size = frame_bytes(CROP_W, CROP_H)
    for condition in SUPPORTS:
        pattern = np.zeros((CROP_H, CROP_W), dtype=np.float64)
        energies = []
        max_abs = 0.0
        with by_key[(condition, "B")]["path"].open("rb") as base_handle, by_key[(condition, "G")]["path"].open("rb") as rendered_handle:
            for _ in range(KEEP_FRAMES):
                diff = luma_signed_difference(base_handle.read(size), rendered_handle.read(size), CROP_W, CROP_H)
                energies.append(float(np.mean(np.square(diff))))
                max_abs = max(max_abs, float(np.max(np.abs(diff))))
                pattern += diff
        pattern /= KEEP_FRAMES
        path = ARRAYS / "grain" / f"{source['recording_id']}_{profile}_{condition}.npy"
        np.save(path, pattern.astype(np.float32))
        rows.append(
            {
                "recording_id": source["recording_id"],
                "device_key": source["device_key"],
                "condition": condition,
                "profile": profile,
                "pooled_frame_energy": float(np.mean(energies)),
                "mean_pattern_energy": float(np.mean(np.square(pattern))),
                "max_abs_luma": max_abs,
                "pattern_sha256": sha256_file(path),
            }
        )
    return rows


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def extract_fingerprints(sources: list[dict]) -> list[dict]:
    from r2b.color import yuv420p_to_rgb
    from r2b.prnu_local import process_sequence

    rows = []
    historical = read_csv(R5 / "results" / "fingerprint_manifest.csv")
    for source in sources:
        for condition in SUPPORTS:
            for row in historical:
                if row["recording_id"] == source["recording_id"] and row["condition"] == condition and row["representation"] == "N":
                    rows.append({**_historical_row(source, row), "profile": "historical_R5"})
            for profile, rep in (("AOM-E1", "B"), ("AOM-E1", "G"), ("AOM-E0", "E0")):
                rows.append(_extract_one(source, condition, profile, rep, yuv420p_to_rgb, process_sequence))
        log(f"fingerprints {source['recording_id']}")
    write_csv(RESULTS / "fingerprint_manifest.csv", rows)
    write_json(RESULTS / "prnu_identity.json", {"commit": "91e1585a39287e26f9e770b71cf9124c35d9248d", "wavelet": "db4", "levels": 4, "sigma": 5.0, "frames": KEEP_FRAMES, "weighting": "intensity", "post": "ZeroMean and Wiener-in-DFT"})
    return rows


def _historical_row(source: dict, row: dict) -> dict:
    return {
        "recording_id": source["recording_id"],
        "device_key": source["device_key"],
        "model_id": source["model_id"],
        "condition": row["condition"],
        "representation": "N",
        "relative_path": row["relative_path"],
        "sha256": row["sha256"],
        "capture_class": "native_displayed_crop",
        "reused_historical_fingerprint": True,
    }


def _extract_one(source, condition, profile, rep, yuv420p_to_rgb, process_sequence) -> dict:
    recording = source["recording_id"]
    disk_rep = "B" if rep == "E0" else rep
    disk_profile = "AOM-E0" if rep == "E0" else profile
    source_path = ARRAYS / "crops" / f"{recording}_{disk_profile}_{condition}_{disk_rep}.yuv"
    destination = FINGERPRINTS / f"{profile}__{condition}__{recording}__{rep}.npy"
    sidecar = destination.with_suffix(".json")
    source_sha = sha256_file(source_path)
    if destination.exists() and sidecar.exists():
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
        if meta.get("source_sha256") == source_sha:
            return meta["manifest_row"]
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
        "profile": profile,
        "relative_path": destination.resolve().relative_to(ROOT).as_posix(),
        "sha256": sha256_file(destination),
        "source_sha256": source_sha,
        "capture_class": "same_bitstream_decoder_grain_disabled" if rep == "B" else ("same_bitstream_decoder_grain_enabled" if rep == "G" else "independently_encoded_grain_absent_not_native_capture"),
        "reused_historical_fingerprint": False,
    }
    write_json(sidecar, {"source_sha256": source_sha, "manifest_row": manifest_row})
    return manifest_row


def score_aom(sources: list[dict], manifest: list[dict]) -> dict:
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

    models = {row["device_key"]: row["model_id"] for row in sources}
    score_rows, component_rows, attribution_rows, label_rows, failures = [], [], [], [], []
    for condition in SUPPORTS:
        for reference in DEVICES:
            for probe in DEVICES:
                relation = relation_fields(reference, probe, models[reference], models[probe])
                base = {
                    "profile": "AOM-E1",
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
                for pair_name, left_rep, right_rep in (("NN", "N", "N"), ("E0E0", "E0", "E0")):
                    left = load(condition, f"{reference}_R1", left_rep)
                    right = load(condition, f"{probe}_P1", right_rep)
                    surface = correlation_from_arrays(left, right)
                    origin = pce_parts(surface, 0, 0)
                    y_peak, x_peak = argmax_signed(surface)
                    peak = pce_parts(surface, y_peak, x_peak)
                    score_rows.append({**base, "pair": pair_name, "score_setting": "fixed_H0", "pce": origin["S"], "shift_y": 0, "shift_x": 0, "ncc": float(zero_lag_ncc(left, right)), "quantity": "fixed_H0"})
                    score_rows.append({**base, "pair": pair_name, "score_setting": "ordinary_peak_search", "pce": peak["S"], "shift_y": peak["shift_y"], "shift_x": peak["shift_x"], "ncc": None, "quantity": "independent_peak_search"})
        log(f"scored AOM-E1 {condition}")
    write_csv(RESULTS / "forensic_score_matrices.csv", score_rows)
    write_csv(RESULTS / "correlation_component_results.csv", component_rows)
    write_csv(RESULTS / "pce_attribution_results.csv", attribution_rows)
    write_csv(RESULTS / "assessment_labels.csv", label_rows)
    write_json(RESULTS / "surface_identity_failures.json", {"failures": failures})
    return {"failures": failures, "scores": score_rows, "components": component_rows, "labels": label_rows}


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
        if item["representation"] not in ("B", "G", "E0"):
            continue
        if item["profile"] not in ("AOM-E1", "AOM-E0"):
            continue
        geometry = "1280x720" if item["device_key"] == "FV_D15" else "1920x1080"
        support = "full_center" if item["condition"] == "FULL_CENTER" else "full_common_origin"
        bundle = index.bundle(f"{geometry}|{support}|s1")
        array = np.load(ROOT / item["relative_path"])
        result = apply_hypothesis(score_fingerprint(array, bundle), True)
        rows.append(
            {
                "recording_id": item["recording_id"],
                "condition": item["condition"],
                "representation": item["representation"],
                "profile": item["profile"],
                "template_key": f"{geometry}|{support}|s1",
                "hypothesis": "existing_unweighted_recurrence_aggregate",
                "per_frame_schedule_assumed": False,
                "target_seeds_read": False,
                "metadata_reordered": False,
                "status": result["status"],
                "primary_score": result["primary_score"],
                "empirical_score": result["empirical_score"],
                "empirical_availability": "UNAVAILABLE" if result["empirical_score"] is None else "AVAILABLE",
                "max_control_score": result["max_control_score"],
                "capture_class": item["capture_class"],
            }
        )
    write_csv(RESULTS / "observed_ccev_inference_results.csv", rows)
    write_json(
        RESULTS / "inference_output_freeze.json",
        {
            "sha256": sha256_file(RESULTS / "observed_ccev_inference_results.csv"),
            "records": len(rows),
            "private_seed_validation_written": False,
            "target_seed_list_used": False,
            "hypothesis": "existing_unweighted_recurrence_aggregate",
            "ccev_w2_extended_to_aom": False,
        },
    )
    return rows


def private_validation(seeds: list[dict], observed: list[dict], components: list[dict]) -> tuple[list[dict], list[dict]]:
    from r6a.schedule import load_historical_recurrence
    from r6a2.inference import projection_score

    seal = json.loads((RESULTS / "inference_output_freeze.json").read_text(encoding="utf-8"))
    if seal.get("private_seed_validation_written") is not False:
        raise RuntimeError("private validation ran before the inference seal")
    predicted = [int(seed) for seed in load_historical_recurrence().recurrence(KEEP_FRAMES)]
    grouped = {}
    for seed in seeds:
        if seed["profile"] != "AOM-E1":
            continue
        grouped.setdefault(seed["recording_id"], []).append(seed)
    rows = []
    for recording, frames in grouped.items():
        ordered = [int(frame["seed"]) for frame in frames]
        rows.append(
            {
                "recording_id": recording,
                "profile": "AOM-E1",
                "order_agreement": ordered == predicted,
                "multiset_agreement": sorted(ordered) == sorted(predicted),
                "unique_seeds": len(set(ordered)),
                "repeated_seed_states": len(ordered) - len(set(ordered)),
                "missing_from_recurrence": len(set(predicted) - set(ordered)),
                "extra_seeds": len(set(ordered) - set(predicted)),
                "grain_present_frames": sum(int(frame["film_grain_present"]) != 0 for frame in frames),
                "validated_after_inference_seal": True,
                "schedule_was_not_fit_to_target": True,
            }
        )
    manifest = read_csv(RESULTS / "fingerprint_manifest.csv")
    by_key = {(row["condition"], row["recording_id"], row["representation"]): row for row in manifest if row["profile"] == "AOM-E1"}
    template_rows = read_csv(R6A2 / "manifests" / "template_bank_manifest.csv")
    primaries = {
        (row["geometry"], row["support"]): ROOT / row["relative_path"]
        for row in template_rows
        if row["role"] == "primary" and row["support"] in ("full_center", "full_common_origin") and str(row["sessions"]) in ("1", "1.0")
    }
    alignments = []
    for condition in SUPPORTS:
        for device in DEVICES:
            recording = f"{device}_R1"
            grain = np.load(ROOT / by_key[(condition, recording, "G")]["relative_path"])
            base = np.load(ROOT / by_key[(condition, recording, "B")]["relative_path"])
            geometry = "1280x720" if device == "FV_D15" else "1920x1080"
            support = "full_center" if condition == "FULL_CENTER" else "full_common_origin"
            template = np.load(primaries[(geometry, support)])
            alignments.append(
                {
                    "recording_id": recording,
                    "condition": condition,
                    "true_change_alignment": projection_score(grain.astype(np.float64) - base.astype(np.float64), template),
                    "quantity": "private_alignment_to_unweighted_aggregate",
                }
            )
    joints = [
        {
            "condition": row["condition"],
            "reference_device": row["reference_device"],
            "probe_device": row["probe_device"],
            "coordinate": row["coordinate"],
            "true_joint": row["C_DD"],
            "relation": row["relation"],
        }
        for row in components
        if row["coordinate"] in ("fixed_H0", "common_HGG")
    ]
    write_csv(RESULTS / "private_seed_hypothesis_validation.csv", rows)
    write_csv(RESULTS / "private_ccev_validation.csv", alignments + joints)
    return rows, alignments


def summarize(labels: list[dict], observed: list[dict], grain: list[dict], seeds: list[dict], negative: list[dict]) -> list[dict]:
    rows = []
    e1_grain = [row for row in grain if row["profile"] == "AOM-E1"]
    for condition in SUPPORTS:
        selected = [row for row in labels if row["condition"] == condition and row["score_setting"] == "fixed_H0" and str(row["threshold"]) == "100" and row.get("availability_mode") == "A" and row.get("label")]
        unique = {}
        for row in selected:
            unique[(row["reference_device"], row["probe_device"])] = row
        chosen = list(unique.values())
        joint_rows = [row for row in chosen if row["label"] == "JOINT_DECODER_DEPENDENT_CROSSING"]
        support = {(row["recording_id"], row["condition"]): row["status"] for row in observed if row["representation"] == "G" and row["profile"] == "AOM-E1"}
        covered = 0
        for row in joint_rows:
            left = support.get((f"{row['reference_device']}_R1", condition))
            right = support.get((f"{row['probe_device']}_P1", condition))
            if left == "CODEC_TEMPLATE_SUPPORTED" and right == "CODEC_TEMPLATE_SUPPORTED":
                covered += 1
        energies = [float(row["pooled_frame_energy"]) for row in e1_grain if row["condition"] == condition]
        patterns = [float(row["mean_pattern_energy"]) for row in e1_grain if row["condition"] == condition]
        rows.append(
            {
                "profile": "AOM-E1",
                "condition": condition,
                "comparison_groups": len(chosen),
                "genuine_groups": sum(row["relation"] == "genuine" for row in chosen),
                "joint_decoder_dependent_crossings_threshold_100": len(joint_rows),
                "different_device_joint_crossings": sum(row["relation"] != "genuine" for row in joint_rows),
                "genuine_joint_crossings": sum(row["relation"] == "genuine" for row in joint_rows),
                "base_persistent_crossings_threshold_100": sum(row["label"] == "BASE_PERSISTENT_CROSSING" for row in chosen),
                "g_template_supported_recordings": sum(row["condition"] == condition and row["representation"] == "G" and row["profile"] == "AOM-E1" and row["status"] == "CODEC_TEMPLATE_SUPPORTED" for row in observed),
                "ccev_support_on_joint_crossings": covered,
                "ccev_joint_denominator": len(joint_rows),
                "mean_pooled_grain_energy": float(np.mean(energies)) if energies else None,
                "mean_pattern_energy": float(np.mean(patterns)) if patterns else None,
                "hypothesis": "existing_unweighted_recurrence_aggregate",
                "ccev_w2_extended": False,
                "quality_matched_to_svt": False,
            }
        )
    order_ok = sum(str(row["order_agreement"]) in ("True", "true") for row in seeds)
    multi_ok = sum(str(row["multiset_agreement"]) in ("True", "true") for row in seeds)
    e0_pass = sum(row["status"] == "PASS" for row in negative)
    write_csv(RESULTS / "codec_generalization_summary.csv", rows)
    write_json(
        RESULTS / "aom_applicability.json",
        {
            "recordings": len(seeds),
            "order_agreements": order_ok,
            "multiset_agreements": multi_ok,
            "e0_negative_controls_pass": e0_pass,
            "e0_negative_controls": len(negative),
            "applicability": "SUPPORTED" if order_ok == 12 and multi_ok == 12 else "LIMITED",
            "limitation": "The registered aggregate is the existing unweighted recurrence-set mean. It is not an AOM per-frame schedule and it is not CCEV-W2.",
        },
    )
    return rows
