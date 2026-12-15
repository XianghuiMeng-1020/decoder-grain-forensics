"""SVT-AV1 encode and same-bitstream grain-off / grain-on decode."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .common import ARRAYS, BITSTREAMS, LOGS, RESULTS, log, read_csv, sha256_file, write_csv, write_json
from .rules import HEIGHT, KEEP_FRAMES, PROFILES, WIDTH


def encode_decode_all() -> dict:
    from r2b.codec import decode_pair, encode, encode_command
    from r2b.color import range_decision
    from r2br.controls import e0_control_passes, packed_grain_difference

    rows = read_csv(RESULTS / "registered_source_selection.csv")
    encoder_rows = []
    decoder_rows = []
    seed_lines = []
    control_rows = []
    e0_failures = []
    from .common import check_budget

    for row in rows:
        check_budget(f"encode {row['recording_id']}")
        canonical = ARRAYS / "canonical" / f"{row['recording_id']}.yuv"
        meta = json.loads(canonical.with_suffix(".json").read_text(encoding="utf-8"))
        for profile in PROFILES:
            destination = BITSTREAMS / f"{row['recording_id']}_{profile['id']}.mp4"
            sidecar = destination.with_suffix(".json")
            command = encode_command(canonical, destination, WIDTH, HEIGHT, profile)
            reused = False
            if destination.exists() and sidecar.exists():
                previous = json.loads(sidecar.read_text(encoding="utf-8"))
                reused = previous.get("source_sha256") == meta["sha256"] and previous.get("profile_id") == profile["id"]
            if reused:
                encoded = previous
                log(f"reuse bitstream {destination.name}")
            else:
                temporary = destination.with_name(destination.stem + ".partial.mp4")
                if temporary.exists():
                    temporary.unlink()
                encoded = encode(canonical, temporary, WIDTH, HEIGHT, profile)
                temporary.replace(destination)
                encoded = {
                    "source_sha256": meta["sha256"],
                    "profile_id": profile["id"],
                    "command": encoded["command"],
                    "svt_version_line": encoded["svt_version_line"],
                    "film_grain_line": encoded["film_grain_line"],
                    "bitstream_sha256": sha256_file(destination),
                    "reused": False,
                }
                write_json(sidecar, encoded)
                (LOGS / "encode" ).mkdir(parents=True, exist_ok=True)
                (LOGS / "encode" / f"{destination.stem}.log").write_text(
                    f"{encoded['svt_version_line']}\n{encoded['film_grain_line']}\n", encoding="utf-8"
                )
            if "bitstream_sha256" not in encoded:
                encoded["bitstream_sha256"] = sha256_file(destination)
            probed = _probe_bitstream(destination)
            decision = range_decision(
                probed.get("pix_fmt"), probed.get("color_range"), probed.get("color_space"),
                probed.get("color_primaries"), probed.get("color_transfer"),
            )
            encoder_rows.append({
                "recording_id": row["recording_id"],
                "model_id": row["model_id"],
                "device_id": row["device_id"],
                "role": row["role"],
                "profile_id": profile["id"],
                "family": profile["family"],
                "crf": profile["crf"],
                "film_grain": profile["film_grain"],
                "denoise": profile["denoise"] if profile["denoise"] is not None else "",
                "command": " ".join(command),
                "svt_version_line": encoded.get("svt_version_line"),
                "film_grain_line": encoded.get("film_grain_line") or "",
                "bitstream_sha256": encoded["bitstream_sha256"],
                "bitstream_bytes": destination.stat().st_size,
                "source_sha256": meta["sha256"],
                "decoded_range_mode": decision["mode"],
                "decoded_range_name": decision["name"],
                "bitstream_pix_fmt": probed.get("pix_fmt"),
                "bitstream_color_range": probed.get("color_range"),
                "bitstream_width": probed.get("width"),
                "bitstream_height": probed.get("height"),
                "bitstream_frames": probed.get("nb_frames"),
                "reused": reused,
            })
            frames = probed.get("nb_frames")
            if frames not in (None, "", "N/A") and int(frames) != KEEP_FRAMES:
                raise RuntimeError(f"bitstream frame count {frames} for {destination.name}")
            if int(probed.get("width") or 0) != WIDTH or int(probed.get("height") or 0) != HEIGHT:
                raise RuntimeError(f"bitstream geometry mismatch {destination.name}: {probed}")
            off_path, on_path, decoded = _decode(destination, row["recording_id"], profile["id"], encoded["bitstream_sha256"])
            if int(decoded["frame_count"]) != KEEP_FRAMES:
                raise RuntimeError(f"decoder frame count {decoded['frame_count']} for {destination.name}")
            difference = packed_grain_difference(off_path.read_bytes(), on_path.read_bytes())
            frames = decoded["frames"]
            present = sum(int(frame["film_grain_present"]) != 0 for frame in frames)
            base_all = all(bool(frame["base_equals_rendered"]) for frame in frames)
            evidence = {
                "evidence_status": "verified",
                "decoder_on_off_byte_equal": difference["decoder_on_off_byte_equal"],
                "decoder_grain_max_abs_all_planes": difference["decoder_grain_max_abs_all_planes"],
                "decoder_grain_sum_square_all_planes": difference["decoder_grain_sum_square_all_planes"],
                "grain_present_frames": present,
                "base_equals_rendered_all_frames": base_all,
                "off_sha256": sha256_file(off_path),
                "on_sha256": sha256_file(on_path),
                "bitstream_sha256": encoded["bitstream_sha256"],
            }
            passed = e0_control_passes(evidence) if profile["family"] == "E0" else None
            if profile["family"] == "E0" and passed is not True:
                e0_failures.append(row["recording_id"])
            decoder_rows.append({
                "recording_id": row["recording_id"],
                "profile_id": profile["id"],
                "family": profile["family"],
                "bitstream_sha256": encoded["bitstream_sha256"],
                "off_sha256": evidence["off_sha256"],
                "on_sha256": evidence["on_sha256"],
                "frame_count": decoded["frame_count"],
                "width": WIDTH,
                "height": HEIGHT,
                "dav1d_version": decoded["dav1d_version"],
                "decoded_range_mode": decision["mode"],
                "decoded_range_name": decision["name"],
                **{key: evidence[key] for key in (
                    "decoder_on_off_byte_equal",
                    "decoder_grain_max_abs_all_planes",
                    "decoder_grain_sum_square_all_planes",
                    "grain_present_frames",
                    "base_equals_rendered_all_frames",
                    "evidence_status",
                )},
                "e0_control_applicable": profile["family"] == "E0",
                "e0_control_pass": passed if passed is not None else "",
            })
            control_rows.append({
                "recording_id": row["recording_id"],
                "profile_id": profile["id"],
                "family": profile["family"],
                "e0_control_applicable": profile["family"] == "E0",
                "e0_control_pass": passed if passed is not None else "",
                "decoder_on_off_byte_equal": evidence["decoder_on_off_byte_equal"],
                "decoder_grain_max_abs_all_planes": evidence["decoder_grain_max_abs_all_planes"],
                "decoder_grain_sum_square_all_planes": evidence["decoder_grain_sum_square_all_planes"],
                "grain_present_frames": present,
                "base_equals_rendered_all_frames": base_all,
                "reconstruction_error_used_in_pass_rule": False,
            })
            for frame in frames:
                seed_lines.append({
                    "recording_id": row["recording_id"],
                    "profile_id": profile["id"],
                    "bitstream_sha256": encoded["bitstream_sha256"],
                    **frame,
                })
    write_csv(RESULTS / "encoder_manifest.csv", encoder_rows)
    write_csv(RESULTS / "decoder_output_manifest.csv", decoder_rows)
    write_csv(RESULTS / "negative_control_results.csv", control_rows)
    with (RESULTS / "effective_seed_manifest.jsonl").open("w", encoding="utf-8") as handle:
        for line in seed_lines:
            handle.write(json.dumps(line, sort_keys=True) + "\n")
    _matched_base(rows)
    if e0_failures:
        write_json(RESULTS / "e0_failure.json", {"recordings": e0_failures})
        raise RuntimeError(f"E0 negative control failed: {e0_failures}")
    return {"bitstreams": len(encoder_rows), "e0_failures": e0_failures}


def _decode(bitstream: Path, recording_id: str, profile_id: str, bitstream_sha: str) -> tuple[Path, Path, dict]:
    from r2b.codec import decode_pair

    off_path = ARRAYS / "decoded" / f"{recording_id}_{profile_id}_off.yuv"
    on_path = ARRAYS / "decoded" / f"{recording_id}_{profile_id}_on.yuv"
    sidecar = ARRAYS / "decoded" / f"{recording_id}_{profile_id}.json"
    if off_path.exists() and on_path.exists() and sidecar.exists():
        previous = json.loads(sidecar.read_text(encoding="utf-8"))
        if previous.get("bitstream_sha256") == bitstream_sha and previous.get("frame_count") == KEEP_FRAMES:
            log(f"reuse decode {recording_id} {profile_id}")
            return off_path, on_path, previous
    log(f"decode {recording_id} {profile_id}")
    decoded = decode_pair(bitstream, off_path, on_path, WIDTH, HEIGHT)
    decoded["bitstream_sha256"] = bitstream_sha
    write_json(sidecar, decoded)
    return off_path, on_path, decoded


def _probe_bitstream(path: Path) -> dict:
    from r2b.geometry import probe_source

    return probe_source(path)


def _matched_base(rows: list[dict]) -> None:
    from r2b.common import frame_bytes

    size = frame_bytes(WIDTH, HEIGHT)
    y_size = WIDTH * HEIGHT
    uv_size = y_size // 4
    results = []
    for row in rows:
        e0 = ARRAYS / "decoded" / f"{row['recording_id']}_E0-Q18_off.yuv"
        e1 = ARRAYS / "decoded" / f"{row['recording_id']}_E1-Q18-D0_off.yuv"
        left = e0.read_bytes()
        right = e1.read_bytes()
        equal = left == right
        if len(left) != len(right) or len(left) != KEEP_FRAMES * size:
            raise RuntimeError(f"matched base length mismatch {row['recording_id']}")
        a = np.frombuffer(left, dtype=np.uint8)
        b = np.frombuffer(right, dtype=np.uint8)
        diff = a.astype(np.int16) - b.astype(np.int16)
        cursor = 0
        per_plane = {}
        for name, plane in (("Y", y_size), ("U", uv_size), ("V", uv_size)):
            chunks = []
            for frame in range(KEEP_FRAMES):
                start = frame * size + cursor
                chunks.append(diff[start:start + plane])
            values = np.concatenate(chunks)
            per_plane[f"{name}_max_abs"] = int(np.max(np.abs(values))) if values.size else 0
            per_plane[f"{name}_unequal"] = int(np.count_nonzero(values))
            cursor += plane
        results.append({
            "recording_id": row["recording_id"],
            "model_id": row["model_id"],
            "device_id": row["device_id"],
            "role": row["role"],
            "e0_off_sha256": sha256_file(e0),
            "e1_off_sha256": sha256_file(e1),
            "packed_byte_equal": equal,
            "max_abs": int(np.max(np.abs(diff))),
            "mae": float(np.mean(np.abs(diff))),
            "unequal_samples": int(np.count_nonzero(diff)),
            **per_plane,
        })
    write_csv(RESULTS / "matched_base_reconstruction_results.csv", results)
