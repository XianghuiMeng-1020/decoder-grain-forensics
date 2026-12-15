"""SVT-D1 encodes and the blocked historical libaom branch."""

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
    DEVICES,
    FPS,
    KEEP_FRAMES,
    LIBAOM_EXPECTED,
    MANIFESTS,
    R5,
    RESULTS,
    SVT_EXPECTED,
    log,
    read_csv,
    sha256_bytes,
    sha256_file,
    write_csv,
    write_json,
)


def encoder_environment() -> dict:
    aom = "/opt/homebrew/bin/aomenc"
    completed = subprocess.run([aom, "--help"], capture_output=True, text=True, check=False)
    text = (completed.stdout or "") + "\n" + (completed.stderr or "")
    version = next((line.strip() for line in text.splitlines() if "AOMedia Project AV1 Encoder" in line), "")
    denoise = [line.strip() for line in text.splitlines() if "denoise-noise-level" in line or "denoising" in line.lower()]
    historical = Path("/opt/homebrew/Cellar/aom/3.12.1/bin/aomenc")
    return {
        "svt_expected": SVT_EXPECTED,
        "libaom_expected": LIBAOM_EXPECTED,
        "historical_aomenc_path": str(historical),
        "historical_aomenc_present": historical.is_file(),
        "installed_aomenc": aom,
        "installed_aom_version": version,
        "installed_aom_denoise_help": denoise,
        "aom_execution": "BLOCKED",
        "aom_reason": "The audited libaom 3.12.1 binary is absent. aomenc 3.15.3 was not used as a substitute.",
        "svt_execution": "AUTHORIZED",
        "quality_note": "SVT CRF 18 and AOM CQ 28 are historical operating points, not quality-matched settings.",
    }


def source_rows() -> list[dict]:
    geometry = read_csv(R5 / "results" / "full_resolution_geometry_manifest.csv")
    wanted = {f"{device}_{role}" for device in DEVICES for role in ("R1", "P1")}
    rows = []
    for row in geometry:
        if row["recording_id"] not in wanted:
            continue
        path = R5 / "arrays" / "canonical_full" / f"{row['recording_id']}.yuv"
        digest = sha256_file(path)
        rows.append(
            {
                "recording_id": row["recording_id"],
                "device_key": row["device_key"],
                "model_id": row["model_id"],
                "role": row["role"],
                "displayed_width": int(row["displayed_width"]),
                "displayed_height": int(row["displayed_height"]),
                "crop_x": int(row["crop_x"]),
                "crop_y": int(row["crop_y"]),
                "common_origin_x": int(row["common_origin_x"]),
                "common_origin_y": int(row["common_origin_y"]),
                "range_mode": row["range_mode"],
                "range_name": row["range_name"],
                "canonical_path": str(path),
                "canonical_sha256": digest,
                "manifest_sha256": row["canonical_sha256"],
                "hash_matches_r5": digest == row["canonical_sha256"],
                "resized_before_encode": False,
                "frame_count": KEEP_FRAMES,
            }
        )
    if len(rows) != 12 or not all(row["hash_matches_r5"] for row in rows):
        raise RuntimeError("the 12 R5 canonical recordings are incomplete or their hashes differ")
    return rows


def registered_profiles(environment: dict) -> dict:
    from r2b.codec import encode_command

    sample = source_rows()[0]
    profile = {"id": "SVT-D1", "crf": 18, "film_grain": 8, "denoise": 1}
    command = encode_command(Path(sample["canonical_path"]), BITSTREAMS / "example.mp4", sample["displayed_width"], sample["displayed_height"], profile)
    params = next(command[index + 1] for index, token in enumerate(command) if token == "-svtav1-params")
    historical = json.loads((R5 / "bitstreams" / f"{sample['recording_id']}_E1-Q18-D0.json").read_text(encoding="utf-8"))
    command_text = historical["command"] if isinstance(historical["command"], str) else " ".join(historical["command"])
    historical_params = next(part for part in command_text.split() if part.startswith("film-grain="))
    return {
        "historical_comparator": {
            "encoder": "SVT-AV1",
            "version": SVT_EXPECTED,
            "preset": 6,
            "crf": 18,
            "film_grain": 8,
            "film_grain_denoise": 0,
            "params": historical_params,
            "reencoded": False,
        },
        "SVT-D1": {
            "changed_parameter": "film-grain-denoise",
            "film_grain_denoise": 1,
            "unchanged": "preset 6, CRF 18, film grain 8, keyint=-1, scd=0, lp=1",
            "params": params,
            "params_differ_only_by_denoise": params.replace("film-grain-denoise=1", "film-grain-denoise=0") == historical_params,
        },
        "AOM-E1": {"status": "BLOCKED", "reason": environment["aom_reason"], "denoise_noise_level": 8, "cq_level": 28},
        "AOM-E0": {"status": "BLOCKED", "reason": environment["aom_reason"], "denoise_noise_level": 0, "cq_level": 28},
    }


def encode_svt(sources: list[dict]) -> dict:
    from r2b.codec import decode_pair, encode, yuv_metrics
    from r2b.color import range_decision
    from r2b.geometry import probe_source
    from r4b.yuv import crop_file, frame_bytes, luma_signed_difference

    encoder_rows = []
    decoder_rows = []
    seed_rows = []
    matched_rows = []
    grain_rows = []
    negative_rows = []
    for source in sources:
        recording = source["recording_id"]
        checkpoint = MANIFESTS / "checkpoints" / f"{recording}.json"
        if checkpoint.exists():
            payload = json.loads(checkpoint.read_text(encoding="utf-8"))
            encoder_rows.extend(payload["encoder"])
            decoder_rows.extend(payload["decoder"])
            seed_rows.extend(payload["seeds"])
            matched_rows.extend(payload["matched"])
            grain_rows.extend(payload["grain"])
            negative_rows.extend(payload["negative"])
            log(f"reuse SVT-D1 {recording}")
            continue
        width = source["displayed_width"]
        height = source["displayed_height"]
        canonical = Path(source["canonical_path"])
        destination = BITSTREAMS / f"{recording}_SVT-D1.mp4"
        profile = {"id": "SVT-D1", "crf": 18, "film_grain": 8, "denoise": 1}
        if destination.exists() and destination.with_suffix(".json").exists():
            encoded = json.loads(destination.with_suffix(".json").read_text(encoding="utf-8"))
            log(f"reuse bitstream {destination.name}")
        else:
            log(f"encode {destination.name}")
            encoded = encode(canonical, destination, width, height, profile)
            encoded["bitstream_sha256"] = sha256_file(destination)
            write_json(destination.with_suffix(".json"), {key: value for key, value in encoded.items() if key != "log"})
        version = encoded.get("svt_version_line") or ""
        if SVT_EXPECTED not in version:
            raise RuntimeError(f"SVT version {version} is not {SVT_EXPECTED}")
        off_path = ARRAYS / "decoded_full" / f"{recording}_SVT-D1_off.yuv"
        on_path = ARRAYS / "decoded_full" / f"{recording}_SVT-D1_on.yuv"
        side = off_path.with_suffix(".json")
        if not (off_path.exists() and on_path.exists() and side.exists()):
            log(f"decode {recording}")
            decoded = decode_pair(destination, off_path, on_path, width, height)
            decoded["bitstream_sha256"] = sha256_file(destination)
            write_json(side, {key: value for key, value in decoded.items() if key != "frames"})
            write_json(ARRAYS / "decoded_full" / f"{recording}_SVT-D1_frames.json", {"frames": decoded["frames"]})
        else:
            decoded = json.loads(side.read_text(encoding="utf-8"))
            decoded["frames"] = json.loads((ARRAYS / "decoded_full" / f"{recording}_SVT-D1_frames.json").read_text(encoding="utf-8"))["frames"]
        if int(decoded["frame_count"]) != KEEP_FRAMES:
            raise RuntimeError(f"frame count {recording}")
        off_sha = sha256_file(off_path)
        on_sha = sha256_file(on_path)
        difference = _packed_difference(off_path, on_path)
        probed = probe_source(destination)
        decision = range_decision(probed.get("pix_fmt"), probed.get("color_range"), probed.get("color_space"), probed.get("color_primaries"), probed.get("color_transfer"))
        metrics = _reconstruction(canonical, off_path, yuv_metrics)
        present = sum(int(frame["film_grain_present"]) != 0 for frame in decoded["frames"])
        encoder_rows.append(
            {
                "recording_id": recording,
                "profile": "SVT-D1",
                "width": width,
                "height": height,
                "crf": 18,
                "preset": 6,
                "film_grain": 8,
                "film_grain_denoise": 1,
                "svt_version_line": version,
                "film_grain_line": encoded.get("film_grain_line"),
                "bitstream_sha256": sha256_file(destination),
                "bitstream_bytes": destination.stat().st_size,
                "bitrate_bps": destination.stat().st_size * 8 * FPS / KEEP_FRAMES,
                "historical_d0_bytes": (R5 / "bitstreams" / f"{recording}_E1-Q18-D0.mp4").stat().st_size,
                "reconstruction_psnr": metrics["psnr"],
                "reconstruction_mse": metrics["mse"],
                "source_sha256": source["canonical_sha256"],
                "command_params": "film-grain=8:film-grain-denoise=1:keyint=-1:scd=0:lp=1",
            }
        )
        decoder_rows.append(
            {
                "recording_id": recording,
                "profile": "SVT-D1",
                "bitstream_sha256": sha256_file(destination),
                "off_sha256": off_sha,
                "on_sha256": on_sha,
                "byte_equal": difference["byte_equal"],
                "grain_max_abs": difference["max_abs"],
                "grain_sum_square": difference["sum_square"],
                "grain_present_frames": present,
                "dav1d_version": decoded.get("dav1d_version"),
                "range_mode": decision["mode"],
                "frame_count": KEEP_FRAMES,
            }
        )
        for frame in decoded["frames"]:
            seed_rows.append({"recording_id": recording, "profile": "SVT-D1", **frame})
        crops = _crops(source, off_path, on_path, decision, crop_file)
        added_matched = _matched(source, crops)
        matched_rows.extend(added_matched)
        added_grain = _grain(source, crops, frame_bytes, luma_signed_difference)
        grain_rows.extend(added_grain)
        negative_rows.append(
            {
                "recording_id": recording,
                "profile": "AOM-E0",
                "status": "BLOCKED",
                "reason": "libaom 3.12.1 is unavailable, so the AOM-E0 grain-off control was not encoded",
            }
        )
        for path in (off_path, on_path):
            path.unlink(missing_ok=True)
        payload = {
            "encoder": encoder_rows[-1:],
            "decoder": decoder_rows[-1:],
            "seeds": seed_rows[-KEEP_FRAMES:],
            "matched": added_matched,
            "grain": added_grain,
            "negative": negative_rows[-1:],
        }
        write_json(checkpoint, payload)
        log(f"checkpoint {recording}")
    write_csv(RESULTS / "encoder_manifest.csv", encoder_rows)
    write_csv(RESULTS / "decoder_output_manifest.csv", decoder_rows)
    _write_jsonl(RESULTS / "effective_seed_manifest.jsonl", seed_rows)
    write_csv(RESULTS / "matched_base_results.csv", matched_rows)
    write_csv(RESULTS / "grain_mechanism_results.csv", grain_rows)
    write_csv(RESULTS / "negative_control_results.csv", negative_rows)
    return {"encoder": encoder_rows, "decoder": decoder_rows, "seeds": seed_rows, "matched": matched_rows, "grain": grain_rows}


def _crops(source: dict, off_path: Path, on_path: Path, decision: dict, crop_file) -> list[dict]:
    recording = source["recording_id"]
    width = source["displayed_width"]
    height = source["displayed_height"]
    jobs = (
        ("FULL_CENTER", "B", off_path, source["crop_x"], source["crop_y"]),
        ("FULL_CENTER", "G", on_path, source["crop_x"], source["crop_y"]),
        ("FULL_COMMON_ORIGIN", "B", off_path, source["common_origin_x"], source["common_origin_y"]),
        ("FULL_COMMON_ORIGIN", "G", on_path, source["common_origin_x"], source["common_origin_y"]),
    )
    rows = []
    for condition, rep, path, x_pos, y_pos in jobs:
        destination = ARRAYS / "crops" / f"{recording}_{condition}_{rep}.yuv"
        if not destination.exists():
            crop_file(path, destination, width, height, x_pos, y_pos, CROP_W, CROP_H, KEEP_FRAMES)
        write_json(destination.with_suffix(".range.json"), {"mode": decision["mode"], "name": decision["name"]})
        rows.append(
            {
                "recording_id": recording,
                "condition": condition,
                "representation": rep,
                "path": destination,
                "crop_x": x_pos,
                "crop_y": y_pos,
                "width": CROP_W,
                "height": CROP_H,
                "sha256": sha256_file(destination),
                "range_mode": decision["mode"],
            }
        )
    return rows


def _matched(source: dict, crops: list[dict]) -> list[dict]:
    rows = []
    for crop in crops:
        if crop["representation"] != "B":
            continue
        historical = R5 / "arrays" / "crops" / f"{source['recording_id']}_{crop['condition']}_B.yuv"
        difference = _packed_difference(crop["path"], historical)
        rows.append(
            {
                "recording_id": source["recording_id"],
                "condition": crop["condition"],
                "comparison": "SVT-D1_B_versus_historical_SVT-D0_B",
                "support": "registered_640x384_crop",
                "full_historical_reconstruction_retained": False,
                "byte_equal": difference["byte_equal"],
                "max_abs": difference["max_abs"],
                "sum_square": difference["sum_square"],
                "equality_required": False,
                "note": "Encoder-side denoising can change reconstructed pixels. This is not the same-bitstream B/G comparison.",
            }
        )
    return rows


def _grain(source: dict, crops: list[dict], frame_bytes, luma_signed_difference) -> list[dict]:
    rows = []
    by_key = {(row["condition"], row["representation"]): row for row in crops}
    size = frame_bytes(CROP_W, CROP_H)
    for condition in ("FULL_CENTER", "FULL_COMMON_ORIGIN"):
        pattern = np.zeros((CROP_H, CROP_W), dtype=np.float64)
        energies = []
        max_abs = 0.0
        with by_key[(condition, "B")]["path"].open("rb") as base_handle, by_key[(condition, "G")]["path"].open("rb") as rendered_handle:
            for _ in range(KEEP_FRAMES):
                left = base_handle.read(size)
                right = rendered_handle.read(size)
                diff = luma_signed_difference(left, right, CROP_W, CROP_H)
                energies.append(float(np.mean(np.square(diff))))
                max_abs = max(max_abs, float(np.max(np.abs(diff))))
                pattern += diff
        pattern /= KEEP_FRAMES
        path = ARRAYS / "grain" / f"{source['recording_id']}_{condition}.npy"
        np.save(path, pattern.astype(np.float32))
        rows.append(
            {
                "recording_id": source["recording_id"],
                "device_key": source["device_key"],
                "model_id": source["model_id"],
                "role": source["role"],
                "condition": condition,
                "profile": "SVT-D1",
                "pooled_frame_energy": float(np.mean(energies)),
                "mean_pattern_energy": float(np.mean(np.square(pattern))),
                "max_abs_luma": max_abs,
                "pattern_sha256": sha256_file(path),
            }
        )
    return rows


def _reconstruction(canonical: Path, decoded: Path, yuv_metrics) -> dict:
    metrics = []
    with canonical.open("rb") as left_handle, decoded.open("rb") as right_handle:
        while True:
            left = left_handle.read(1 << 20)
            right = right_handle.read(len(left))
            if not left:
                break
            metrics.append((left, right))
    whole_left = b"".join(item[0] for item in metrics)
    whole_right = b"".join(item[1] for item in metrics)
    return yuv_metrics(whole_left, whole_right)


def _packed_difference(left: Path, right: Path) -> dict:
    if sha256_file(left) == sha256_file(right):
        return {"byte_equal": True, "max_abs": 0, "sum_square": 0}
    max_abs = 0
    sum_square = 0
    with left.open("rb") as left_handle, right.open("rb") as right_handle:
        while True:
            chunk_a = left_handle.read(1 << 20)
            chunk_b = right_handle.read(len(chunk_a))
            if not chunk_a:
                break
            if chunk_a != chunk_b:
                array_a = np.frombuffer(chunk_a, dtype=np.uint8).astype(np.int16)
                array_b = np.frombuffer(chunk_b, dtype=np.uint8).astype(np.int16)
                diff = np.abs(array_a - array_b)
                max_abs = max(max_abs, int(diff.max()))
                sum_square += int(np.square(diff, dtype=np.int64).sum())
    return {"byte_equal": False, "max_abs": max_abs, "sum_square": sum_square}


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, default=str) + "\n")


def frame_sha(payload: bytes) -> str:
    return sha256_bytes(payload)
