"""Encoder intervention, decoder factorial scores, and decision labels."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from .analysis import decision_label, factorial, frame_scores, qualifies, save_surface, threshold_flags
from .codec import decode_pair, encode, encode_command, record_from_log, yuv_metrics
from .color import yuv420p_to_rgb
from .common import R2B, accepted_freeze_hashes, frame_bytes, log, sha256_file, write_csv, write_json
from .geometry import slice_yuv
from .native_work import canonical_path, fingerprint_path, residual_path
from .prnu_local import process_sequence
from .rules import (
    BANK_START,
    DEVICES,
    ENCODED_PREFIXES,
    EVALUATION,
    FPS,
    PRESET,
    PRIMARY_PREFIX,
    PRIMARY_SUPPORT,
    PROFILES,
    REPRESENTATIVE_ENCODED_DEVICES,
    REPRESENTATIVE_ENCODED_PROFILES,
    REPRESENTATIVE_SURFACES,
    ROLES,
    SUPPORTS,
    THRESHOLDS,
    profile_by_id,
)

RESULTS = R2B / "results"
WIDTH = SUPPORTS["S640"]["width"]
HEIGHT = SUPPORTS["S640"]["height"]
MODE_PAIRS = (("off", "off", "BB"), ("on", "off", "GB"), ("off", "on", "BG"), ("on", "on", "GG"))
CONTRASTS = (
    ("native", "E0-Q28"),
    ("native", "E0-Q18"),
    ("E0-Q28", "E0-Q18"),
    ("E0-Q28", "E1-Q28-D0"),
    ("E1-Q28-D0", "E1-Q28-D1"),
    ("E0-Q18", "E1-Q18-D0"),
    ("E1-Q28-D0", "E1-Q18-D0"),
)


class Budget:
    def __init__(self, seconds: float):
        import time
        self.seconds = seconds
        self.start = time.monotonic()

    def elapsed(self) -> float:
        import time
        return time.monotonic() - self.start

    def exhausted(self) -> bool:
        return self.elapsed() >= self.seconds


def n96_path(device: str, role: str) -> Path:
    return R2B / "arrays" / "canonical" / f"{device}_{role}_S640_n96.yuv"


def bitstream_path(device: str, role: str, profile: str) -> Path:
    return R2B / "bitstreams" / f"{device}_{role}_{profile}.mp4"


def decoded_path(device: str, role: str, profile: str, mode: str) -> Path:
    return R2B / "arrays" / "decoded" / f"{device}_{role}_{profile}_{mode}.yuv"


def encoded_fingerprint(device: str, role: str, profile: str, mode: str, prefix: int) -> Path:
    return R2B / "fingerprints" / "encoded" / f"{device}_{role}_{profile}_{mode}_n{prefix}.npy"


def encoded_residual(device: str, role: str, profile: str, mode: str) -> Path:
    return R2B / "arrays" / "residuals" / "encoded" / f"{device}_{role}_{profile}_{mode}_w2.npy"


def grain_path(device: str, role: str, profile: str) -> Path:
    return R2B / "arrays" / "grain" / f"{device}_{role}_{profile}_luma_g.npy"


def _load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def ensure_n96(device: str, role: str) -> Path:
    destination = n96_path(device, role)
    source = canonical_path(device, role, "S640")
    meta_path = destination.with_suffix(".json")
    source_sha = sha256_file(source)
    meta = _load_json(meta_path)
    if meta and meta.get("complete") and meta.get("source_sha256") == source_sha and destination.exists():
        return destination
    slice_yuv(source, destination, WIDTH, HEIGHT, BANK_START, PRIMARY_PREFIX)
    write_json(meta_path, {"complete": True, "source_sha256": source_sha, "sha256": sha256_file(destination), "start": BANK_START, "count": PRIMARY_PREFIX})
    return destination


def run_encodes(budget: Budget, freeze_sha: str) -> list[dict]:
    missing = []
    stopped = False
    duplicate_verified = (_load_json(RESULTS / "e0_identical_computation.json") or {}).get("pass", False)
    for profile in PROFILES:
        for device in DEVICES:
            for role in ROLES:
                label = {"device": device, "role": role, "profile": profile["id"]}
                if stopped or budget.exhausted():
                    stopped = True
                    if not _recording_complete(device, role, profile["id"], freeze_sha):
                        missing.append({**label, "reason": "budget_exhausted_before_start"})
                    continue
                if _recording_complete(device, role, profile["id"], freeze_sha):
                    log(f"reuse encode {device} {role} {profile['id']}")
                    continue
                log(f"encode {device} {role} {profile['id']} elapsed {budget.elapsed():.0f}s")
                duplicate_verified = _one_recording(device, role, profile, freeze_sha, duplicate_verified)
    if stopped:
        log(f"budget stop with {len(missing)} missing recordings")
    return missing


def _recording_complete(device: str, role: str, profile_id: str, freeze_sha: str) -> bool:
    meta = _load_json(bitstream_path(device, role, profile_id).with_suffix(".json"))
    residual = encoded_residual(device, role, profile_id, "off")
    return bool(meta and meta.get("complete") and meta.get("freeze_sha256") in accepted_freeze_hashes(freeze_sha) and residual.exists())


def _one_recording(device: str, role: str, profile: dict, freeze_sha: str, duplicate_verified: bool) -> bool:
    source = ensure_n96(device, role)
    source_sha = sha256_file(source)
    destination = bitstream_path(device, role, profile["id"])
    meta_path = destination.with_suffix(".json")
    existing = _load_json(meta_path)
    if existing and existing.get("complete"):
        raise RuntimeError(f"refusing to overwrite completed bitstream metadata {destination.name}")
    log_path = R2B / "logs" / "encode" / f"{destination.stem}.log"
    if destination.exists() and destination.stat().st_size > 0 and log_path.exists():
        encoded = _reused_encode_record(source, destination, profile, log_path.read_text(encoding="utf-8"))
        log(f"reuse bitstream without re-encoding {destination.name}")
    else:
        encoded = encode(source, destination, WIDTH, HEIGHT, profile)
        (R2B / "logs" / "encode").mkdir(parents=True, exist_ok=True)
        log_path.write_text(encoded["log"], encoding="utf-8")
    decoded = decode_pair(
        destination,
        decoded_path(device, role, profile["id"], "off"),
        decoded_path(device, role, profile["id"], "on"),
        WIDTH,
        HEIGHT,
    )
    _check_timestamps(decoded["frames"], destination.name)
    off_bytes = decoded_path(device, role, profile["id"], "off").read_bytes()
    on_bytes = decoded_path(device, role, profile["id"], "on").read_bytes()
    identical = off_bytes == on_bytes
    if profile["family"] == "E0":
        if not identical or any(frame["film_grain_present"] for frame in decoded["frames"]) or any(not frame["base_equals_rendered"] for frame in decoded["frames"]):
            raise RuntimeError(f"E0 negative control failed for {destination.name}")
    mode_info = json.loads(canonical_path(device, role, "S640").with_suffix(".json").read_text(encoding="utf-8"))["range_mode"]
    _fingerprints_for_modes(device, role, profile, mode_info, identical, duplicate_verified)
    if profile["family"] == "E0" and identical and not duplicate_verified:
        _assert_independent_e0_match(device, role, profile["id"])
        duplicate_verified = True
        write_json(RESULTS / "e0_identical_computation.json", {"pass": True, "device": device, "role": role, "profile": profile["id"]})
    native = source.read_bytes()
    metrics = yuv_metrics(native, off_bytes)
    grain_energy, grain_frames = _grain_arrays(off_bytes, on_bytes)
    grain_out = grain_path(device, role, profile["id"])
    grain_out.parent.mkdir(parents=True, exist_ok=True)
    np.save(grain_out, grain_frames)
    write_json(R2B / "results" / "seeds" / f"{device}_{role}_{profile['id']}.json", decoded["frames"])
    duration = PRIMARY_PREFIX / FPS
    write_json(meta_path, {
        "complete": True,
        "freeze_sha256": freeze_sha,
        "device": device,
        "role": role,
        "profile": profile["id"],
        "crf": profile["crf"],
        "film_grain": profile["film_grain"],
        "denoise": profile["denoise"],
        "preset": PRESET,
        "fps": FPS,
        "threads": 1,
        "input_sha256": source_sha,
        "bitstream_sha256": sha256_file(destination),
        "bitstream_bytes": destination.stat().st_size,
        "bitrate_bps": destination.stat().st_size * 8 / duration,
        "command": encoded["command"],
        "reused_existing_bitstream": bool(encoded.get("reused_existing_bitstream", False)),
        "svt_version_line": encoded["svt_version_line"],
        "film_grain_line": encoded["film_grain_line"],
        "dav1d_version": decoded["dav1d_version"],
        "frame_count": decoded["frame_count"],
        "off_sha256": sha256_file(decoded_path(device, role, profile["id"], "off")),
        "on_sha256": sha256_file(decoded_path(device, role, profile["id"], "on")),
        "frames_identical": identical,
        "mae": metrics["mae"],
        "psnr": metrics["psnr"],
        "pixel_identical": metrics["identical"],
        "max_abs": metrics["max_abs"],
        "grain_energy_sum_square": grain_energy,
        "range_mode": mode_info,
    })
    return duplicate_verified


def _reused_encode_record(source: Path, destination: Path, profile: dict, log_text: str) -> dict:
    return record_from_log(log_text, encode_command(source, destination, WIDTH, HEIGHT, profile), profile, True)


def _check_timestamps(frames: list[dict], name: str) -> None:
    timestamps = [frame["timestamp"] for frame in frames]
    if not timestamps or timestamps[0] != 0:
        raise RuntimeError(f"{name} timestamps do not start at 0")
    if len(timestamps) > 1:
        step = timestamps[1] - timestamps[0]
        if any(timestamps[index] != index * step for index in range(len(timestamps))):
            raise RuntimeError(f"{name} timestamps are not evenly spaced")
    if len(frames) != PRIMARY_PREFIX:
        raise RuntimeError(f"{name} decoded {len(frames)} frames")


def _rgb_file(path: Path, mode: str, count: int) -> list[np.ndarray]:
    size = frame_bytes(WIDTH, HEIGHT)
    images = []
    with path.open("rb") as handle:
        for _ in range(count):
            payload = handle.read(size)
            images.append(yuv420p_to_rgb(payload, HEIGHT, WIDTH, mode))
    return images


def _save_estimation(device: str, role: str, profile_id: str, mode: str, images: list[np.ndarray], method: str) -> None:
    fingerprints, residuals = process_sequence(images, ENCODED_PREFIXES)
    residual_out = encoded_residual(device, role, profile_id, mode)
    residual_out.parent.mkdir(parents=True, exist_ok=True)
    np.save(residual_out, residuals)
    for prefix, array in fingerprints.items():
        path = encoded_fingerprint(device, role, profile_id, mode, prefix)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, array)
    write_json(residual_out.with_suffix(".json"), {"complete": True, "method": method, "mode": mode})


def _fingerprints_for_modes(device: str, role: str, profile: dict, mode_name: str, identical: bool, duplicate_verified: bool) -> None:
    off_images = _rgb_file(decoded_path(device, role, profile["id"], "off"), mode_name, PRIMARY_PREFIX)
    _save_estimation(device, role, profile["id"], "off", off_images, "computed")
    del off_images
    if identical and duplicate_verified:
        for prefix in ENCODED_PREFIXES:
            shutil.copy2(encoded_fingerprint(device, role, profile["id"], "off", prefix), encoded_fingerprint(device, role, profile["id"], "on", prefix))
        shutil.copy2(encoded_residual(device, role, profile["id"], "off"), encoded_residual(device, role, profile["id"], "on"))
        write_json(encoded_residual(device, role, profile["id"], "on").with_suffix(".json"), {
            "complete": True,
            "method": "copied_because_frame_bytes_identical",
            "mode": "on",
        })
        return
    on_images = _rgb_file(decoded_path(device, role, profile["id"], "on"), mode_name, PRIMARY_PREFIX)
    _save_estimation(device, role, profile["id"], "on", on_images, "computed")


def _assert_independent_e0_match(device: str, role: str, profile_id: str) -> None:
    for prefix in ENCODED_PREFIXES:
        left = np.load(encoded_fingerprint(device, role, profile_id, "off", prefix))
        right = np.load(encoded_fingerprint(device, role, profile_id, "on", prefix))
        if not np.array_equal(left, right):
            raise RuntimeError("identical E0 frames did not produce identical fingerprints")
    if not np.array_equal(np.load(encoded_residual(device, role, profile_id, "off")), np.load(encoded_residual(device, role, profile_id, "on"))):
        raise RuntimeError("identical E0 frames did not produce identical residuals")


def _grain_arrays(off_bytes: bytes, on_bytes: bytes) -> tuple[float, np.ndarray]:
    size = frame_bytes(WIDTH, HEIGHT)
    luma = WIDTH * HEIGHT
    frames = []
    energy = 0.0
    for offset in range(0, len(off_bytes), size):
        off = np.frombuffer(off_bytes[offset:offset + size], dtype=np.uint8)
        on = np.frombuffer(on_bytes[offset:offset + size], dtype=np.uint8)
        difference = on.astype(np.int16) - off.astype(np.int16)
        energy += float(np.square(difference.astype(np.float64)).sum())
        frames.append(difference[:luma].reshape(HEIGHT, WIDTH))
    return energy, np.stack(frames).astype(np.int16)


def analyze_encoded(native_qualification: list[dict]) -> dict:
    available = [profile["id"] for profile in PROFILES if all(_load_json(bitstream_path(device, role, profile["id"]).with_suffix(".json")) for device in DEVICES for role in ROLES)]
    log(f"analyzing encoded profiles {available}")
    score_rows = []
    matrices = {}
    for profile_id in available:
        profile = profile_by_id(profile_id)
        pairs = (("off", "off", "BB"),) if profile["family"] == "E0" else MODE_PAIRS
        for prefix in ENCODED_PREFIXES:
            for ref_mode, probe_mode, pair_name in pairs:
                for cohort, devices in (("full", DEVICES), ("eval", EVALUATION)):
                    rows = _encoded_matrix(profile_id, prefix, ref_mode, probe_mode, devices)
                    for row in rows:
                        row.update({"matrix_kind": "same", "profile": profile_id, "prefix": prefix, "ref_mode": ref_mode, "probe_mode": probe_mode, "mode_pair": pair_name, "cohort": cohort})
                        score_rows.append(row)
                    if cohort == "full":
                        matrices[(profile_id, prefix, pair_name)] = rows
        if PRIMARY_PREFIX:
            for direction in ("native_ref_encoded_probe", "encoded_ref_native_probe"):
                for cohort, devices in (("full", DEVICES), ("eval", EVALUATION)):
                    rows = _cross_matrix(profile_id, devices, direction)
                    for row in rows:
                        row.update({"matrix_kind": direction, "profile": profile_id, "prefix": PRIMARY_PREFIX, "ref_mode": "native" if direction.startswith("native") else "off", "probe_mode": "off" if direction.endswith("probe") else "native", "mode_pair": direction, "cohort": cohort})
                        score_rows.append(row)
    if score_rows:
        write_csv(RESULTS / "encoded_fingerprint_scores.csv", score_rows, list(score_rows[0].keys()))
    else:
        write_csv(RESULTS / "encoded_fingerprint_scores.csv", [], ["profile"])
    _write_encoder_tables(available)
    _write_contrasts(available, matrices, native_qualification)
    _write_factorial(available, matrices)
    _write_qualification_and_decisions(available, matrices, native_qualification)
    _write_thresholds(score_rows)
    _write_frames(available)
    _write_grain(available)
    _write_controls(available)
    _write_fingerprint_manifest()
    _write_surfaces(available)
    return {"available_profiles": available}


def _refs_probes(profile_id: str, prefix: int, ref_mode: str, probe_mode: str, devices) -> tuple[dict, dict]:
    references = {device: np.load(encoded_fingerprint(device, "flat", profile_id, ref_mode, prefix)) for device in devices}
    probes = {device: np.load(encoded_fingerprint(device, "outdoor", profile_id, probe_mode, prefix)) for device in devices}
    return references, probes


def _encoded_matrix(profile_id: str, prefix: int, ref_mode: str, probe_mode: str, devices) -> list[dict]:
    from .native_work import _role_matrix

    references, probes = _refs_probes(profile_id, prefix, ref_mode, probe_mode, devices)
    return _role_matrix(references, probes, tuple(devices))


def _cross_matrix(profile_id: str, devices, direction: str) -> list[dict]:
    from .native_work import _role_matrix

    if direction == "native_ref_encoded_probe":
        references = {device: np.load(fingerprint_path(device, "flat", "S640", PRIMARY_PREFIX)) for device in devices}
        probes = {device: np.load(encoded_fingerprint(device, "outdoor", profile_id, "off", PRIMARY_PREFIX)) for device in devices}
    else:
        references = {device: np.load(encoded_fingerprint(device, "flat", profile_id, "off", PRIMARY_PREFIX)) for device in devices}
        probes = {device: np.load(fingerprint_path(device, "outdoor", "S640", PRIMARY_PREFIX)) for device in devices}
    return _role_matrix(references, probes, tuple(devices))


def _write_encoder_tables(available: list[str]) -> None:
    encoder_rows = []
    decoder_rows = []
    seed_lines = []
    evidence_rows = []
    for profile in PROFILES:
        if profile["id"] not in available:
            continue
        for device in DEVICES:
            for role in ROLES:
                meta = _load_json(bitstream_path(device, role, profile["id"]).with_suffix(".json"))
                encoder_rows.append({
                    "device": device, "role": role, "profile": profile["id"], "crf": profile["crf"],
                    "film_grain": profile["film_grain"], "denoise": "" if profile["denoise"] is None else profile["denoise"],
                    "preset": PRESET, "fps": FPS, "threads": 1, "width": WIDTH, "height": HEIGHT,
                    "frame_count": meta["frame_count"], "bitrate_bps": meta["bitrate_bps"],
                    "bitstream_sha256": meta["bitstream_sha256"], "input_sha256": meta["input_sha256"],
                    "svt_version_line": meta["svt_version_line"] or "", "film_grain_line": meta["film_grain_line"] or "",
                    "command": " ".join(meta["command"]),
                })
                decoder_rows.append({
                    "device": device, "role": role, "profile": profile["id"], "frame_count": meta["frame_count"],
                    "bitstream_sha256": meta["bitstream_sha256"], "off_sha256": meta["off_sha256"], "on_sha256": meta["on_sha256"],
                    "frames_identical": meta["frames_identical"], "dav1d_version": meta["dav1d_version"],
                    "mae": meta["mae"], "psnr": meta["psnr"], "max_abs": meta["max_abs"],
                })
                for frame in json.loads((RESULTS / "seeds" / f"{device}_{role}_{profile['id']}.json").read_text(encoding="utf-8")):
                    seed_lines.append(json.dumps({
                        "device": device, "role": role, "profile": profile["id"], **frame,
                    }, sort_keys=True))
                residual_ncc = _residual_ncc(device, role, profile["id"])
                fingerprint_ncc = _same_recording_fingerprint(device, role, profile["id"])
                evidence_rows.append({
                    "row_type": "recording", "device": device, "role": role, "profile": profile["id"],
                    "bitrate_bps": meta["bitrate_bps"], "mae": meta["mae"], "psnr": meta["psnr"],
                    "native_to_base_residual_ncc_median": residual_ncc,
                    "native_to_base_fingerprint_ncc": fingerprint_ncc.get("ncc"),
                    "native_to_base_fingerprint_pce_fixed": fingerprint_ncc.get("pce_fixed"),
                    "grain_energy_sum_square": meta["grain_energy_sum_square"],
                })
    write_csv(RESULTS / "encoder_manifest.csv", encoder_rows, list(encoder_rows[0].keys()) if encoder_rows else ["profile"])
    write_csv(RESULTS / "decoder_output_manifest.csv", decoder_rows, list(decoder_rows[0].keys()) if decoder_rows else ["profile"])
    (RESULTS / "effective_seed_manifest.jsonl").write_text("\n".join(seed_lines) + ("\n" if seed_lines else ""), encoding="utf-8")
    write_json(RESULTS / "encoder_recording_metrics.json", evidence_rows)


def _residual_ncc(device: str, role: str, profile_id: str):
    native_meta = json.loads(residual_path(device, role, "S640").with_suffix(".json").read_text(encoding="utf-8"))
    positions = [int(value) for value in native_meta["positions"]]
    native = np.load(residual_path(device, role, "S640"), mmap_mode="r")
    encoded = np.load(encoded_residual(device, role, profile_id, "off"), mmap_mode="r")
    selected = np.stack([native[positions.index(BANK_START + offset)] for offset in range(PRIMARY_PREFIX)])
    values = []
    from .prnu_local import _paths
    _paths()
    from pce_scores import zero_lag_ncc
    for index in range(PRIMARY_PREFIX):
        values.append(zero_lag_ncc(selected[index], encoded[index]))
    usable = [value for value in values if value is not None]
    return float(np.median(usable)) if usable else None


def _same_recording_fingerprint(device: str, role: str, profile_id: str) -> dict:
    from .analysis import score_pair
    native = np.load(fingerprint_path(device, role, "S640", PRIMARY_PREFIX))
    encoded = np.load(encoded_fingerprint(device, role, profile_id, "off", PRIMARY_PREFIX))
    return score_pair(native, encoded, with_upstream=False)


def _probe_row(rows: list[dict], device: str) -> dict:
    return next(row for row in rows if row["relation"] == "genuine" and row["probe_device"] == device)


def _write_contrasts(available: list[str], matrices: dict, native_qualification: list[dict]) -> None:
    native_full = _native_primary_rows()
    evidence = json.loads((RESULTS / "encoder_recording_metrics.json").read_text(encoding="utf-8"))
    rows = list(evidence)
    pool = {"native": native_full}
    for profile_id in available:
        key = (profile_id, PRIMARY_PREFIX, "BB")
        if key in matrices:
            pool[profile_id] = matrices[key]
    for left_name, right_name in CONTRASTS:
        if left_name not in pool or right_name not in pool:
            continue
        for variant in ("fixed", "peak"):
            for device in DEVICES:
                left = _probe_row(pool[left_name], device)
                right = _probe_row(pool[right_name], device)
                rows.append({
                    "row_type": "attribution_contrast",
                    "contrast": f"{left_name}_vs_{right_name}",
                    "device": device,
                    "score_variant": variant,
                    "left_genuine": left[f"{variant}_genuine"],
                    "right_genuine": right[f"{variant}_genuine"],
                    "genuine_change": _subtract(right[f"{variant}_genuine"], left[f"{variant}_genuine"]),
                    "left_max_impostor": left[f"{variant}_max_impostor"],
                    "right_max_impostor": right[f"{variant}_max_impostor"],
                    "left_rank": left[f"{variant}_rank"],
                    "right_rank": right[f"{variant}_rank"],
                    "left_margin": left[f"{variant}_margin"],
                    "right_margin": right[f"{variant}_margin"],
                    "left_qualified": left[f"{variant}_qualified"],
                    "right_qualified": right[f"{variant}_qualified"],
                    "role": "",
                    "profile": "",
                })
    write_csv(RESULTS / "encoder_side_evidence_results.csv", rows, sorted({key for row in rows for key in row.keys()}))


def _native_primary_rows() -> list[dict]:
    import csv
    rows = []
    with (RESULTS / "native_fingerprint_scores.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["support"] == PRIMARY_SUPPORT and int(row["prefix"]) == PRIMARY_PREFIX and row["cohort"] == "full":
                rows.append(_coerce_score_row(row))
    return rows


def _coerce_score_row(row: dict) -> dict:
    out = dict(row)
    for key, value in row.items():
        if key.endswith(("qualified", "ranked_first", "tie")):
            out[key] = value == "true"
        elif key in {"ncc", "pce_fixed", "pce_peak", "pce_upstream", "fixed_genuine", "fixed_max_impostor", "fixed_margin", "peak_genuine", "peak_max_impostor", "peak_margin", "norm_ref", "norm_probe"}:
            out[key] = float(value) if value != "" else None
        elif key in {"fixed_rank", "peak_rank", "prefix", "shift_y", "shift_x"}:
            out[key] = int(value) if value != "" else None
    return out


def _subtract(right, left):
    if right is None or left is None:
        return None
    return float(right) - float(left)


def _write_factorial(available: list[str], matrices: dict) -> None:
    rows = []
    for profile in PROFILES:
        if profile["family"] != "E1" or profile["id"] not in available:
            continue
        for prefix in ENCODED_PREFIXES:
            needed = {name: matrices.get((profile["id"], prefix, name)) for name in ("BB", "GB", "BG", "GG")}
            if any(value is None for value in needed.values()):
                continue
            for device in DEVICES:
                for other in DEVICES:
                    cells = {name: next(row for row in needed[name] if row["ref_device"] == other and row["probe_device"] == device) for name in needed}
                    for variant, column in (("fixed", "pce_fixed"), ("peak", "pce_peak"), ("ncc", "ncc")):
                        contrast = factorial(cells["BB"][column], cells["GB"][column], cells["BG"][column], cells["GG"][column])
                        rows.append({
                            "profile": profile["id"], "prefix": prefix, "ref_device": other, "probe_device": device,
                            "relation": "genuine" if other == device else "different", "score_variant": variant,
                            **contrast,
                        })
    write_csv(RESULTS / "decoder_factorial_contrasts.csv", rows, list(rows[0].keys()) if rows else ["profile"])


def _write_qualification_and_decisions(available: list[str], matrices: dict, native_qualification: list[dict]) -> None:
    native_lookup = {
        (row["device"], row["score_variant"], int(row["prefix"])): row["qualified"] if isinstance(row["qualified"], bool) else row["qualified"] == "true"
        for row in native_qualification
        if row["support"] == PRIMARY_SUPPORT and row["cohort"] == "full"
    }
    qualification_rows = []
    decision_rows = []
    for profile_id in available:
        for prefix in ENCODED_PREFIXES:
            bb = matrices.get((profile_id, prefix, "BB"))
            gg = matrices.get((profile_id, prefix, "GG"))
            if bb is None:
                continue
            for device in DEVICES:
                probe = _probe_row(bb, device)
                for variant in ("fixed", "peak"):
                    qualification_rows.append({
                        "device": device, "profile": profile_id, "prefix": prefix, "mode_pair": "BB",
                        "score_variant": variant, "qualified": probe[f"{variant}_qualified"],
                        "ranked_first": probe[f"{variant}_ranked_first"], "rank": probe[f"{variant}_rank"],
                        "genuine_score": probe[f"{variant}_genuine"], "max_impostor": probe[f"{variant}_max_impostor"],
                        "margin": probe[f"{variant}_margin"], "tie": probe[f"{variant}_tie"],
                        "primary": prefix == PRIMARY_PREFIX and variant == "fixed",
                    })
                    if gg is None:
                        continue
                    gg_probe = _probe_row(gg, device)
                    names = _overtaking(gg, device, variant)
                    bb_qualified = bool(probe[f"{variant}_qualified"])
                    gg_first = bool(gg_probe[f"{variant}_ranked_first"])
                    native_flag = bool(native_lookup.get((device, variant, PRIMARY_PREFIX), False))
                    same_prefix_native = bool(native_lookup.get((device, variant, prefix), False))
                    native_for_class = native_flag if prefix == PRIMARY_PREFIX else same_prefix_native
                    crosses = any(
                        row["relation"] == "different" and row["probe_device"] == device and row[f"pce_{variant}"] is not None and row[f"pce_{variant}"] >= 100
                        for row in gg
                    )
                    ranked = bool(probe[f"{variant}_ranked_first"])
                    label = decision_label(
                        native_for_class, bb_qualified, gg_first, probe[f"{variant}_margin"], gg_probe[f"{variant}_margin"],
                        probe[f"{variant}_genuine"], gg_probe[f"{variant}_genuine"], crosses, bool(names) and ranked,
                    )
                    bitstream_ok = _bitstream_identity(device, profile_id)
                    witness = bool(prefix == PRIMARY_PREFIX and variant == "fixed" and label["strict_decision_degradation_witness"] and bitstream_ok)
                    decision_rows.append({
                        "device": device, "profile": profile_id, "prefix": prefix, "score_variant": variant,
                        "temporal_diagnostic": prefix != PRIMARY_PREFIX,
                        "native_qualified_primary": native_flag,
                        "native_qualified_same_prefix": same_prefix_native,
                        "bb_qualified": bb_qualified,
                        "bb_rank": probe[f"{variant}_rank"], "gg_rank": gg_probe[f"{variant}_rank"],
                        "bb_ranked_first": probe[f"{variant}_ranked_first"], "gg_ranked_first": gg_first,
                        "bb_margin": probe[f"{variant}_margin"], "gg_margin": gg_probe[f"{variant}_margin"],
                        "margin_change": _subtract(gg_probe[f"{variant}_margin"], probe[f"{variant}_margin"]),
                        "bb_genuine": probe[f"{variant}_genuine"], "gg_genuine": gg_probe[f"{variant}_genuine"],
                        "bb_max_impostor": probe[f"{variant}_max_impostor"], "gg_max_impostor": gg_probe[f"{variant}_max_impostor"],
                        "impostor_score_change": _subtract(gg_probe[f"{variant}_max_impostor"], probe[f"{variant}_max_impostor"]),
                        "overtaking_references": "|".join(names),
                        "bitstream_identity_ok": bitstream_ok,
                        "strict_primary_decision_degradation_witness": witness,
                        "peak_decision_degradation_witness": bool(variant == "peak" and bb_qualified and names and probe[f"{variant}_ranked_first"] and bitstream_ok),
                        "negative_reason": _negative_reason(witness if variant == "fixed" else False, bb_qualified, bool(probe[f"{variant}_ranked_first"]), bool(names), bitstream_ok),
                        **label,
                    })
    write_csv(RESULTS / "encoded_baseline_qualification.csv", qualification_rows, list(qualification_rows[0].keys()) if qualification_rows else ["profile"])
    write_csv(RESULTS / "decision_transition_results.csv", decision_rows, list(decision_rows[0].keys()) if decision_rows else ["profile"])


def _overtaking(rows: list[dict], device: str, variant: str) -> list[str]:
    genuine = _probe_row(rows, device)[f"pce_{variant}"]
    names = []
    if genuine is None:
        return names
    for row in rows:
        score = row[f"pce_{variant}"]
        if row["probe_device"] == device and row["relation"] == "different" and score is not None and score >= genuine:
            names.append(row["ref_device"])
    return names


def _bitstream_identity(device: str, profile_id: str) -> bool:
    ok = True
    for role in ROLES:
        meta = _load_json(bitstream_path(device, role, profile_id).with_suffix(".json"))
        ok = ok and bool(meta and meta["bitstream_sha256"])
        off = decoded_path(device, role, profile_id, "off")
        on = decoded_path(device, role, profile_id, "on")
        ok = ok and off.exists() and on.exists()
    return ok


def _negative_reason(witness: bool, qualified: bool, ranked: bool, overtook: bool, identity: bool) -> str:
    if witness:
        return ""
    if not identity:
        return "bitstream_identity_failed"
    if not qualified:
        return "bb_not_qualified"
    if not ranked:
        return "bb_not_unique_rank_one"
    if not overtook:
        return "gg_genuine_remains_strictly_ahead"
    return "not_a_fixed_coordinate_primary_witness"


def _write_thresholds(score_rows: list[dict]) -> None:
    rows = []
    for row in score_rows:
        if row.get("cohort") != "full":
            continue
        for variant, column in (("fixed", "pce_fixed"), ("peak", "pce_peak")):
            flags = threshold_flags(row.get(column))
            rows.append({
                "matrix_kind": row["matrix_kind"], "profile": row["profile"], "prefix": row["prefix"],
                "mode_pair": row["mode_pair"], "ref_device": row["ref_device"], "probe_device": row["probe_device"],
                "relation": row["relation"], "score_variant": variant, "score": row.get(column),
                **flags,
            })
    native_rows = _native_threshold_rows()
    write_csv(RESULTS / "diagnostic_threshold_crossings.csv", native_rows + rows, ["matrix_kind", "profile", "prefix", "mode_pair", "support", "ref_device", "probe_device", "relation", "score_variant", "score", "cross_30", "cross_60", "cross_100"])


def _native_threshold_rows() -> list[dict]:
    import csv
    rows = []
    with (RESULTS / "native_fingerprint_scores.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["cohort"] != "full":
                continue
            coerced = _coerce_score_row(row)
            for variant, column in (("fixed", "pce_fixed"), ("peak", "pce_peak")):
                flags = threshold_flags(coerced[column])
                rows.append({
                    "matrix_kind": "native", "profile": "native", "prefix": coerced["prefix"], "mode_pair": "native",
                    "support": row["support"], "ref_device": row["ref_device"], "probe_device": row["probe_device"],
                    "relation": row["relation"], "score_variant": variant, "score": coerced[column], **flags,
                })
    return rows


def _write_frames(available: list[str]) -> None:
    rows = []
    for profile in PROFILES:
        if profile["id"] not in available:
            continue
        pairs = (("off", "off", "BB"),) if profile["family"] == "E0" else MODE_PAIRS
        for ref_mode, probe_mode, pair_name in pairs:
            for ref in DEVICES:
                reference = np.load(encoded_fingerprint(ref, "flat", profile["id"], ref_mode, PRIMARY_PREFIX))
                for probe in DEVICES:
                    stack = np.load(encoded_residual(probe, "outdoor", profile["id"], probe_mode))
                    scored = frame_scores(reference, stack)
                    for index, score in enumerate(scored):
                        rows.append({
                            "workflow": "F1", "profile": profile["id"], "mode_pair": pair_name,
                            "ref_device": ref, "probe_device": probe,
                            "relation": "genuine" if ref == probe else "different",
                            "ref_prefix": PRIMARY_PREFIX, "probe_frame_index": index,
                            "native_index": BANK_START + index,
                            **score,
                        })
    write_csv(RESULTS / "encoded_frame_scores.csv", rows, list(rows[0].keys()) if rows else ["profile"])


def _write_grain(available: list[str]) -> None:
    from .prnu_local import _paths
    _paths()
    from pce_scores import zero_lag_ncc
    rows = []
    for profile_id in available:
        for role in ROLES:
            arrays = {device: np.load(grain_path(device, role, profile_id)) for device in DEVICES}
            residuals = {
                device: np.load(encoded_residual(device, role, profile_id, "on")).astype(np.float32)
                - np.load(encoded_residual(device, role, profile_id, "off")).astype(np.float32)
                for device in DEVICES
            }
            seeds = {device: json.loads((RESULTS / "seeds" / f"{device}_{role}_{profile_id}.json").read_text(encoding="utf-8")) for device in DEVICES}
            for left_index, left in enumerate(DEVICES):
                for right in DEVICES[left_index + 1:]:
                    for index in range(PRIMARY_PREFIX):
                        rows.append({
                            "profile": profile_id, "role_a": role, "role_b": role, "device_a": left, "device_b": right,
                            "scope": "frame", "frame_index": index,
                            "grain_ncc": zero_lag_ncc(arrays[left][index], arrays[right][index]),
                            "residual_change_ncc": zero_lag_ncc(residuals[left][index], residuals[right][index]),
                            "grain_energy_frame_a": float(np.square(arrays[left][index].astype(np.float64)).sum()),
                            "grain_energy_frame_b": float(np.square(arrays[right][index].astype(np.float64)).sum()),
                            "residual_change_energy_a": float(np.square(residuals[left][index]).sum()),
                            "residual_change_energy_b": float(np.square(residuals[right][index]).sum()),
                            "seed_equal": int(seeds[left][index]["seed"]) == int(seeds[right][index]["seed"]),
                            "grain_present_a": seeds[left][index]["film_grain_present"],
                            "grain_present_b": seeds[right][index]["film_grain_present"],
                        })
                    for count, scope in ((48, "mean48"), (96, "mean96")):
                        rows.append({
                            "profile": profile_id, "role_a": role, "role_b": role, "device_a": left, "device_b": right,
                            "scope": scope, "frame_index": "",
                            "grain_ncc": zero_lag_ncc(arrays[left][:count].mean(axis=0), arrays[right][:count].mean(axis=0)),
                            "residual_change_ncc": zero_lag_ncc(residuals[left][:count].mean(axis=0), residuals[right][:count].mean(axis=0)),
                            "grain_energy_frame_a": float(np.square(arrays[left][:count].astype(np.float64)).mean()),
                            "grain_energy_frame_b": float(np.square(arrays[right][:count].astype(np.float64)).mean()),
                            "residual_change_energy_a": float(np.square(residuals[left][:count]).mean()),
                            "residual_change_energy_b": float(np.square(residuals[right][:count]).mean()),
                            "seed_equal": sum(int(seeds[left][i]["seed"]) == int(seeds[right][i]["seed"]) for i in range(count)),
                            "grain_present_a": sum(frame["film_grain_present"] for frame in seeds[left][:count]),
                            "grain_present_b": sum(frame["film_grain_present"] for frame in seeds[right][:count]),
                        })
    write_csv(RESULTS / "grain_and_residual_change_results.csv", rows, list(rows[0].keys()) if rows else ["profile"])


def _write_controls(available: list[str]) -> None:
    rows = []
    for profile in PROFILES:
        if profile["id"] not in available:
            continue
        for device in DEVICES:
            for role in ROLES:
                meta = _load_json(bitstream_path(device, role, profile["id"]).with_suffix(".json"))
                frames = json.loads((RESULTS / "seeds" / f"{device}_{role}_{profile['id']}.json").read_text(encoding="utf-8"))
                present = sum(frame["film_grain_present"] for frame in frames)
                equal_flags = all(frame["base_equals_rendered"] for frame in frames)
                passed = True
                if profile["family"] == "E0":
                    passed = bool(meta["frames_identical"] and meta["max_abs"] == 0 and present == 0 and equal_flags)
                rows.append({
                    "device": device, "role": role, "profile": profile["id"], "family": profile["family"],
                    "frames_identical": meta["frames_identical"], "max_abs": meta["max_abs"],
                    "grain_present_frames": present, "base_equals_rendered": equal_flags,
                    "grain_energy_sum_square": meta["grain_energy_sum_square"],
                    "pass": passed,
                })
    write_csv(RESULTS / "negative_control_results.csv", rows, list(rows[0].keys()) if rows else ["profile"])


def _write_fingerprint_manifest() -> None:
    rows = []
    for path in sorted((R2B / "fingerprints").rglob("*.npy")):
        array = np.load(path, mmap_mode="r")
        rows.append({"relative_path": str(path.relative_to(R2B)), "sha256": sha256_file(path), "bytes": path.stat().st_size, "norm": float(np.linalg.norm(np.asarray(array, dtype=np.float64))), "shape": "x".join(str(v) for v in array.shape)})
    write_csv(RESULTS / "encoded_fingerprint_manifest.csv", rows, ["relative_path", "sha256", "bytes", "norm", "shape"])


def _write_surfaces(available: list[str]) -> None:
    for item in REPRESENTATIVE_SURFACES:
        if item["kind"] != "encoded" or item["profile"] not in available:
            continue
        left = np.load(encoded_fingerprint(item["ref"], "flat", item["profile"], item["ref_mode"], item["prefix"]))
        right = np.load(encoded_fingerprint(item["probe"], "outdoor", item["profile"], item["probe_mode"], item["prefix"]))
        save_surface(left, right, R2B / "witnesses" / f"{item['id']}_surface.npy")


def missing_profile_pairs(missing: list[dict]) -> list[str]:
    return [f"{item['device']}_{item['role']}_{item['profile']}" for item in missing]
