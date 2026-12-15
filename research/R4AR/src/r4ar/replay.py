"""Bounded pixel-to-fingerprint replay. Historical arrays are only read."""

from __future__ import annotations

import json
import platform
import sys

import numpy as np

from r4ar.common import ROOT, log, read_csv, sha256_array, sha256_file, write_json, write_union
from r4ar.protocol import (
    COMPLETE_W2_RECORDINGS,
    COMPLETE_W2_REPRESENTATIONS,
    EXPECTED_CANONICAL_BYTES,
    EXPECTED_CANONICAL_TOTAL,
    LEVELS,
    PRNU_COMMIT,
    REPLAY_RECORDINGS,
    REPLAY_REPRESENTATIONS,
    SIGMA,
    SLICE_POSITIONS,
    WAVELET,
)

REPLAY_DIR = ROOT / "research" / "R4AR" / "replay_arrays"


def build_resources() -> list[dict]:
    selection = {row["recording_id"]: row for row in read_csv(ROOT / "research" / "R3A" / "results" / "registered_source_selection.csv")}
    encoder = read_csv(ROOT / "research" / "R3A" / "results" / "encoder_manifest.csv")
    frames = read_csv(ROOT / "research" / "R3A" / "results" / "canonical_frame_manifest.csv")
    fingerprints = read_csv(ROOT / "research" / "R3A" / "results" / "fingerprint_manifest.csv")
    rows = []
    canonical_total = 0
    for recording in REPLAY_RECORDINGS:
        canonical = ROOT / "research" / "R3A" / "arrays" / "canonical" / f"{recording}.yuv"
        size = canonical.stat().st_size
        canonical_total += size
        meta_path = canonical.with_suffix(".json")
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        rows.append({
            "kind": "canonical_yuv",
            "recording_id": recording,
            "representation": "N",
            "relative_path": canonical.relative_to(ROOT).as_posix(),
            "bytes": size,
            "sha256": sha256_file(canonical),
            "historical_sha256": meta.get("sha256", ""),
            "sha_matches_historical_meta": sha256_file(canonical) == meta.get("sha256", None),
            "expected_bytes": EXPECTED_CANONICAL_BYTES,
            "size_matches_96_frames": size == EXPECTED_CANONICAL_BYTES,
            "range_mode": selection[recording]["range_mode"],
        })
        for representation, profile, mode_name in (
            ("B", "E1-Q18-D0", "off"),
            ("G", "E1-Q18-D0", "on"),
            ("E0", "E0-Q18", "off"),
        ):
            decoded = ROOT / "research" / "R3A" / "arrays" / "decoded" / f"{recording}_{profile}_{mode_name}.yuv"
            encoded = next(row for row in encoder if row["recording_id"] == recording and row["profile_id"] == profile)
            rows.append({
                "kind": "decoded_yuv",
                "recording_id": recording,
                "representation": representation,
                "relative_path": decoded.relative_to(ROOT).as_posix(),
                "bytes": decoded.stat().st_size,
                "sha256": sha256_file(decoded),
                "range_mode": encoded["decoded_range_mode"],
                "bitstream_relative_path": f"research/R3A/bitstreams/{recording}_{profile}.mp4",
                "bitstream_sha256": encoded["bitstream_sha256"],
                "bitstream_included": False,
                "bitstream_location": "PRIV12_R3A_PI_HANDOFF.zip and research/R3A/bitstreams",
            })
        for representation in REPLAY_REPRESENTATIONS:
            w2 = ROOT / "research" / "R3A" / "arrays" / "w2" / f"{recording}_{representation}.npy"
            rows.append({
                "kind": "w2_full",
                "recording_id": recording,
                "representation": representation,
                "relative_path": w2.relative_to(ROOT).as_posix(),
                "bytes": w2.stat().st_size,
                "sha256": sha256_file(w2),
                "hash_is_full_array_file": True,
                "included_in_complete_bundle": recording in COMPLETE_W2_RECORDINGS and representation in COMPLETE_W2_REPRESENTATIONS,
            })
            array = np.load(w2, mmap_mode="r")
            full_sha = rows[-1]["sha256"]
            for position in SLICE_POSITIONS:
                sl = np.array(array[position], copy=True)
                destination = REPLAY_DIR / "slices" / f"{recording}_{representation}_pos{position}.npy"
                destination.parent.mkdir(parents=True, exist_ok=True)
                np.save(destination, sl)
                rows.append({
                    "kind": "w2_slice",
                    "recording_id": recording,
                    "representation": representation,
                    "position": position,
                    "relative_path": destination.relative_to(ROOT).as_posix(),
                    "slice_sha256": sha256_file(destination),
                    "slice_array_sha256": sha256_array(sl),
                    "full_array_file_sha256": full_sha,
                    "hash_is_full_array_file": False,
                    "slice_is_not_the_full_w2_hash": True,
                })
    for row in frames:
        if row["recording_id"] in REPLAY_RECORDINGS:
            rows.append({"kind": "canonical_frame", **row})
    for row in fingerprints:
        if row["recording_id"] in REPLAY_RECORDINGS or row.get("device_key") in {"M03_A", "M03_B"}:
            if row["recording_id"] in REPLAY_RECORDINGS or row["name"].startswith("M03_A_") or row["name"].startswith("M03_B_P1_"):
                rows.append({
                    "kind": "fingerprint",
                    "recording_id": row["recording_id"],
                    "representation": row["representation"],
                    "name": row["name"],
                    "bank": row["bank"],
                    "relative_path": row["relative_path"],
                    "sha256": row["sha256"],
                    "shape": row["shape"],
                })
    rows.append({
        "kind": "canonical_total",
        "bytes": canonical_total,
        "expected_bytes": EXPECTED_CANONICAL_TOTAL,
        "matches_expected_uncompressed_size": canonical_total == EXPECTED_CANONICAL_TOTAL,
    })
    rows.append({
        "kind": "extraction_configuration",
        "wavelet": WAVELET,
        "levels": LEVELS,
        "sigma": SIGMA,
        "prnu_commit": PRNU_COMMIT,
        "fingerprint_formula": "RPsum/(NN+1), rgb2gray, zero_mean_total, wiener_dft",
        "color": "research/R2B/src/r2b/color.py yuv420p_to_rgb BT.601",
        "adapter": "research/R2A/src/prnu_adapter.py",
        "upstream": "research/R2A/third_party/prnu-python",
    })
    write_union(ROOT / "research" / "R4AR" / "results" / "representative_replay_resource_manifest.csv", rows)
    log(f"replay resources {len(rows)} canonical_bytes={canonical_total}")
    return rows


def run_replay() -> dict:
    from r2b.prnu_local import adapter, module, w2_from_residual
    from r3a.canonical import load_rgb_frames

    build_resources()
    prnu = module()
    finish = adapter().finish_fingerprint
    commit = (ROOT / "research" / "R2A" / "third_party" / "prnu-python" / "COMMIT").read_text(encoding="utf-8").strip()
    if commit != PRNU_COMMIT:
        raise RuntimeError(f"PRNU commit {commit}")
    array_rows = []
    regenerated = {}
    for representation in ("N", "B", "G"):
        log(f"replay M03_A enrollment {representation}")
        state, row = _consume(prnu, w2_from_residual, "M03_A_R1", representation, None, load_rgb_frames)
        array_rows.append(row)
        _state, fingerprint, probe_row = _finish_enrollment(prnu, w2_from_residual, finish, "M03_A_R2", representation, state, load_rgb_frames)
        array_rows.append(probe_row)
        target = ROOT / "research" / "R3A" / "fingerprints" / "primary" / f"M03_A_{representation}_ref192.npy"
        saved = REPLAY_DIR / "regenerated" / target.name
        saved.parent.mkdir(parents=True, exist_ok=True)
        np.save(saved, fingerprint)
        array_rows.append(_compare_fingerprint(saved, target, f"M03_A_{representation}_ref192"))
        regenerated[(representation, "reference")] = fingerprint
        log(f"replay M03_B_P1 probe {representation}")
        probe_state, probe_w2_row = _consume(prnu, w2_from_residual, "M03_B_P1", representation, None, load_rgb_frames)
        array_rows.append(probe_w2_row)
        probe_fp = finish(probe_state[0], probe_state[1])
        probe_target = ROOT / "research" / "R3A" / "fingerprints" / "primary" / f"M03_B_P1_{representation}_probe96.npy"
        probe_saved = REPLAY_DIR / "regenerated" / probe_target.name
        np.save(probe_saved, probe_fp)
        array_rows.append(_compare_fingerprint(probe_saved, probe_target, f"M03_B_P1_{representation}_probe96"))
        regenerated[(representation, "probe")] = probe_fp
    from r4a.metrics import correlation_from_arrays, pce_parts

    score_rows = []
    for representation in ("N", "B", "G"):
        original_reference = np.load(ROOT / "research" / "R3A" / "fingerprints" / "primary" / f"M03_A_{representation}_ref192.npy")
        original_probe = np.load(ROOT / "research" / "R3A" / "fingerprints" / "primary" / f"M03_B_P1_{representation}_probe96.npy")
        original_score = pce_parts(correlation_from_arrays(original_reference, original_probe), 0, 0)["S"]
        regenerated_score = pce_parts(
            correlation_from_arrays(regenerated[(representation, "reference")], regenerated[(representation, "probe")]),
            0,
            0,
        )["S"]
        score_rows.append({
            "representation": representation,
            "reference": f"M03_A_{representation}_ref192",
            "probe": f"M03_B_P1_{representation}_probe96",
            "original_fixed_pce": original_score,
            "regenerated_fixed_pce": regenerated_score,
            "score_difference": None if original_score is None or regenerated_score is None else regenerated_score - original_score,
        })
    write_union(ROOT / "research" / "R4AR" / "results" / "representative_replay_array_comparison.csv", array_rows)
    write_union(ROOT / "research" / "R4AR" / "results" / "representative_replay_score_comparison.csv", score_rows)
    environment = _environment(commit)
    write_json(ROOT / "research" / "R4AR" / "results" / "replay_environment.json", environment)
    log("replay complete")
    return {"arrays": array_rows, "scores": score_rows, "environment": environment}


def _consume(prnu, w2_from_residual, recording: str, representation: str, continued, load_rgb_frames):
    frames = _frames(recording, representation, load_rgb_frames)
    height, width, channels = frames[0].shape
    if continued is None:
        sum_residual = np.zeros((height, width, channels), np.float32)
        sum_norm = np.zeros((height, width, channels), np.float32)
    else:
        sum_residual = continued[0].copy()
        sum_norm = continued[1].copy()
    w2s = []
    for image in frames:
        residual = prnu.noise_extract(image, LEVELS, SIGMA)
        sum_residual += (residual * image / 255.0).astype(np.float32)
        sum_norm += (prnu.inten_scale(image) * prnu.saturation(image)) ** 2
        w2s.append(w2_from_residual(residual))
    stack = np.stack(w2s).astype(np.float32)
    original = np.load(ROOT / "research" / "R3A" / "arrays" / "w2" / f"{recording}_{representation}.npy")
    row = _compare_array(stack, original, f"{recording}_{representation}_w2")
    if not row["array_equal"]:
        path = REPLAY_DIR / "discrepancies" / f"{recording}_{representation}_w2.npy"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, stack)
        row["preserved_regenerated_path"] = path.relative_to(ROOT).as_posix()
    return (sum_residual, sum_norm), row


def _finish_enrollment(prnu, w2_from_residual, finish, recording, representation, state, load_rgb_frames):
    continued, row = _consume(prnu, w2_from_residual, recording, representation, state, load_rgb_frames)
    fingerprint = finish(continued[0], continued[1]).astype(np.float32)
    return continued, fingerprint, row


def _frames(recording: str, representation: str, load_rgb_frames):
    if representation == "N":
        path = ROOT / "research" / "R3A" / "arrays" / "canonical" / f"{recording}.yuv"
        selection = {row["recording_id"]: row for row in read_csv(ROOT / "research" / "R3A" / "results" / "registered_source_selection.csv")}
        mode = selection[recording]["range_mode"]
    else:
        profile = "E1-Q18-D0"
        mode_name = "on" if representation == "G" else "off"
        path = ROOT / "research" / "R3A" / "arrays" / "decoded" / f"{recording}_{profile}_{mode_name}.yuv"
        encoder = read_csv(ROOT / "research" / "R3A" / "results" / "encoder_manifest.csv")
        mode = next(row["decoded_range_mode"] for row in encoder if row["recording_id"] == recording and row["profile_id"] == profile)
    return load_rgb_frames(path, mode, 96)


def _compare_fingerprint(saved, target, name) -> dict:
    regenerated = np.load(saved)
    original = np.load(target)
    row = _compare_array(regenerated, original, name)
    row["kind"] = "fingerprint"
    row["regenerated_path"] = saved.relative_to(ROOT).as_posix()
    row["original_path"] = target.relative_to(ROOT).as_posix()
    row["original_file_sha256"] = sha256_file(target)
    row["regenerated_file_sha256"] = sha256_file(saved)
    return row


def _compare_array(candidate: np.ndarray, original: np.ndarray, name: str) -> dict:
    difference = candidate.astype(np.float64) - original.astype(np.float64)
    original_norm = float(np.linalg.norm(original.astype(np.float64)))
    return {
        "name": name,
        "kind": "w2" if name.endswith("_w2") else "array",
        "array_equal": bool(np.array_equal(candidate, original)),
        "max_abs": float(np.max(np.abs(difference))),
        "mean_abs": float(np.mean(np.abs(difference))),
        "relative_norm": float(np.linalg.norm(difference) / original_norm) if original_norm else None,
        "candidate_array_sha256": sha256_array(candidate),
        "original_array_sha256": sha256_array(original),
    }


def _environment(commit: str) -> dict:
    import numpy
    import pywt
    import scipy

    return {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "pywavelets": pywt.__version__,
        "prnu_commit": commit,
        "wavelet": WAVELET,
        "levels": LEVELS,
        "sigma": SIGMA,
        "independent_pi_execution": False,
        "local_replay_executed": True,
    }
