"""Standalone R8B replay. Run it outside the original research directory."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

ATOL = 1e-8
RTOL = 1e-10
PCE_ATOL = 1e-6
EXCLUSION_RADIUS = 5


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_zip(path: Path, destination: Path) -> None:
    sidecar = Path(str(path) + ".sha256").read_text(encoding="utf-8").split()[0]
    if sha256_file(path) != sidecar:
        raise SystemExit(f"zip hash mismatch {path.name}")
    with zipfile.ZipFile(path) as archive:
        bad = archive.testzip()
        if bad:
            raise SystemExit(f"crc failure {bad}")
        sums = archive.read("SHA256SUMS").decode("utf-8")
        for line in sums.splitlines():
            digest, name = line.split("  ", 1)
            payload = archive.read(name)
            if hashlib.sha256(payload).hexdigest() != digest:
                raise SystemExit(f"payload hash mismatch {name}")
        archive.extractall(destination)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def find_one(root: Path, name: str) -> Path:
    matches = [path for path in root.rglob(name) if path.is_file() and "SHA256SUMS" not in path.name]
    if len(matches) != 1:
        raise SystemExit(f"expected one {name}, found {len(matches)}")
    return matches[0]


def signed_shift(index: int, length: int) -> int:
    if index <= length // 2:
        return int(index)
    return int(index - length)


def correlation(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left_c = np.array(left, dtype=np.float64, copy=True)
    right_c = np.array(right, dtype=np.float64, copy=True)
    left_c -= left_c.mean()
    right_c -= right_c.mean()
    return np.real(np.fft.ifft2(np.fft.fft2(left_c) * np.conj(np.fft.fft2(right_c))))


def exclusion(shape, y: int, x: int) -> np.ndarray:
    height, width = shape
    mask = np.zeros(shape, dtype=bool)
    for dy in range(-EXCLUSION_RADIUS, EXCLUSION_RADIUS + 1):
        for dx in range(-EXCLUSION_RADIUS, EXCLUSION_RADIUS + 1):
            mask[(y + dy) % height, (x + dx) % width] = True
    return mask


def pce(surface: np.ndarray, y: int, x: int) -> dict:
    peak = float(surface[int(y), int(x)])
    background = surface[~exclusion(surface.shape, int(y), int(x))]
    energy = float(np.mean(np.square(background)))
    score = None if energy == 0.0 or not np.isfinite(energy) else float(peak * abs(peak) / energy)
    return {
        "S": score,
        "correlation": peak,
        "y": int(y),
        "x": int(x),
        "shift_y": int(-signed_shift(int(y), surface.shape[0])),
        "shift_x": int(-signed_shift(int(x), surface.shape[1])),
    }


def projection(array: np.ndarray, template: np.ndarray):
    centered = np.array(array, dtype=np.float64, copy=True)
    centered -= centered.mean()
    norm = float(np.linalg.norm(centered))
    if norm == 0.0:
        return None
    return float(np.inner(centered.ravel(), np.asarray(template, dtype=np.float64).ravel()) / norm)


def support_status(primary, controls) -> str:
    if primary is None or any(score is None for score in controls):
        return "UNDEFINED_SCORE"
    if primary >= 0.05 and all(primary > score for score in controls):
        return "CODEC_TEMPLATE_SUPPORTED"
    return "TEMPLATE_SUPPORT_NOT_ESTABLISHED"


def label_for(bb, gg, gb, bg, threshold: float) -> str:
    if bb is None or gg is None:
        return "UNDEFINED_SCORE"
    gg_hit = gg >= threshold
    bb_hit = bb >= threshold
    sides_below = gb is not None and bg is not None and gb < threshold and bg < threshold
    if gg_hit and bb_hit:
        return "BASE_PERSISTENT_CROSSING"
    if gg_hit and not bb_hit and sides_below:
        return "JOINT_DECODER_DEPENDENT_CROSSING"
    if gg_hit and not bb_hit:
        return "DECODER_DEPENDENT_CROSSING"
    if bb_hit and not gg_hit:
        return "DECODER_ASSOCIATED_SUPPRESSION"
    return "NO_REGISTERED_CROSSING"


def load_array(root: Path, fingerprint_id: str) -> np.ndarray:
    return np.load(find_one(root, fingerprint_id.replace("|", "__") + ".npy"))


def load_verified(root: Path, relative: str, digest: str) -> np.ndarray:
    path = find_one(root, Path(relative).name)
    if sha256_file(path) != digest:
        raise SystemExit(f"template hash mismatch {path.name}")
    return np.load(path)


def bundles(root: Path) -> dict:
    bank = read_csv(find_one(root, "template_bank_manifest.csv"))
    spectrum = read_csv(find_one(root, "spectrum_control_construction.csv"))
    phase_rows = read_csv(find_one(root, "h128_phase_manifest.csv"))
    built = {}
    seeds = set(range(61201, 61216))
    for support_key, support in (("full_center", "FULL_CENTER"), ("full_common_origin", "FULL_COMMON_ORIGIN")):
        group = [row for row in bank if row["geometry"] == "1920x1080" and row["sessions"] == "1" and row["support"] == support_key]
        by_offset = {int(row["schedule_offset"]): row for row in group}
        primary = load_verified(root, by_offset[0]["relative_path"], by_offset[0]["sha256"])
        wrong = [load_verified(root, by_offset[offset]["relative_path"], by_offset[offset]["sha256"]) for offset in range(128, 1921, 128)]
        parent = by_offset[0]["template_id"]
        phase_meta = sorted((row for row in spectrum if row["parent_template_id"] == parent and int(row["seed"]) in seeds), key=lambda row: int(row["seed"]))
        phase = [load_verified(root, row["relative_path"], row["sha256"]) for row in phase_meta]
        h128 = load_verified(root, by_offset[128]["relative_path"], by_offset[128]["sha256"])
        h128_controls = [load_verified(root, by_offset[offset]["relative_path"], by_offset[offset]["sha256"]) for offset in sorted(by_offset) if offset != 128]
        new_rows = [row for row in phase_rows if row["support"] == support]
        h128_phase = [load_verified(root, row["relative_path"], row["sha256"]) for row in sorted(new_rows, key=lambda row: int(row["seed"]))]
        built[("H0", support)] = {"primary": primary, "wrong": wrong, "phase": phase}
        built[("H128", support)] = {"primary": h128, "wrong": h128_controls, "phase": h128_phase}
    return built


def parse_scores(text: str) -> list[float]:
    return [float(part) for part in text.split() if part]


def close(left, right, tol=ATOL) -> bool:
    if left is None or right is None:
        return left is None and right is None
    return abs(float(left) - float(right)) <= tol


def replay_ccev(root: Path, errors: list[float]) -> dict:
    rows = read_csv(find_one(root, "observed_hypothesis_scores.csv"))
    template_bundles = bundles(root)
    reversals = 0
    applicable = {}
    for row in rows:
        array = load_array(root, row["fingerprint_id"])
        bundle = template_bundles[(row["hypothesis"], row["support"])]
        primary = projection(array, bundle["primary"])
        wrong = [projection(array, template) for template in bundle["wrong"]]
        phase = [projection(array, template) for template in bundle["phase"]]
        controls = wrong + phase
        status = support_status(primary, controls)
        maximum = max(controls)
        stored_wrong = parse_scores(row["wrong_scores"])
        stored_phase = parse_scores(row["phase_scores"])
        if status != row["status"] or not close(primary, row["primary_score"]) or not close(maximum, row["max_control_score"]):
            raise SystemExit(f"CCEV mismatch {row['fingerprint_id']} {row['hypothesis']}")
        if len(stored_wrong) != 15 or len(stored_phase) != 15:
            raise SystemExit("control score count is not 30")
        for stored, fresh in list(zip(stored_wrong, wrong)) + list(zip(stored_phase, phase)):
            errors.append(abs(stored - fresh))
            if not close(stored, fresh):
                raise SystemExit("individual control score mismatch")
        errors.append(abs(float(row["primary_score"]) - primary))
    reversal_rows = read_csv(find_one(root, "matched_content_reversal.csv"))
    by_key = {}
    for row in rows:
        if row["representation"] != "G":
            continue
        by_key[(row["recording_id"], row["condition"], row["window"], row["hypothesis"])] = row["status"] == "CODEC_TEMPLATE_SUPPORTED"
    checked = 0
    for row in reversal_rows:
        if row["condition"] != "FULL_CENTER":
            continue
        recording = row["recording_id"]
        fresh = by_key[(recording, "FULL_CENTER", "L128", "H128")] and not by_key[(recording, "FULL_CENTER", "L128", "H0")] and by_key[(recording, "FULL_CENTER", "R0", "H0")] and not by_key[(recording, "FULL_CENTER", "R0", "H128")]
        stored = row["matched_content_hypothesis_reversal"] in {"True", "true", "1"}
        if fresh != stored:
            raise SystemExit(f"reversal mismatch {recording}")
        checked += 1
        reversals += int(fresh)
    if checked != 12:
        raise SystemExit(f"reversal denominator {checked}")
    return {"ccev_rows": len(rows), "full_center_reversals": reversals}


def surfaces_for(arrays, reference, probe, support, left_window, right_window):
    base_l = arrays[(reference, left_window, support, "B")]
    grain_l = arrays[(reference, left_window, support, "G")]
    base_r = arrays[(probe, right_window, support, "B")]
    grain_r = arrays[(probe, right_window, support, "G")]
    delta_l = grain_l.astype(np.float64) - base_l.astype(np.float64)
    delta_r = grain_r.astype(np.float64) - base_r.astype(np.float64)
    surfaces = {
        "BB": correlation(base_l, base_r),
        "BG": correlation(base_l, grain_r),
        "GB": correlation(grain_l, base_r),
        "GG": correlation(grain_l, grain_r),
    }
    joint = correlation(delta_l, delta_r)
    identity = surfaces["GG"] - (surfaces["BB"] + correlation(base_l, delta_r) + correlation(delta_l, base_r) + joint)
    return surfaces, joint, identity


def replay_cfea(root: Path, errors: list[float]) -> dict:
    scores = read_csv(find_one(root, "observed_hypothesis_scores.csv"))
    arrays = {}
    for row in scores:
        if row["representation"] not in {"B", "G"} or row["hypothesis"] != "H0":
            continue
        key = (row["recording_id"], row["window"], row["support"], row["representation"])
        arrays.setdefault(key, load_array(root, row["fingerprint_id"]))
    pair_rows = read_csv(find_one(root, "pair_cfea_scores.csv"))
    grouped = {}
    for row in pair_rows:
        grouped.setdefault((row["reference_id"], row["probe_id"], row["condition_code"], row["support"]), []).append(row)
    conditions = {"A": ("L0", "L0"), "B": ("L128", "L128"), "C": ("R0", "R0"), "D": ("L128", "R0"), "E": ("R0", "L128")}
    failing = 0
    for key, stored_rows in grouped.items():
        reference, probe, code, support = key
        left_window, right_window = conditions[code]
        surfaces, joint, identity = surfaces_for(arrays, reference, probe, support, left_window, right_window)
        limit = ATOL + RTOL * np.abs(surfaces["GG"])
        failing += int(np.count_nonzero(np.abs(identity) > limit))
        gg_peak = np.unravel_index(int(np.argmax(surfaces["GG"])), surfaces["GG"].shape)
        bb_peak = np.unravel_index(int(np.argmax(surfaces["BB"])), surfaces["BB"].shape)
        modes = {
            "fixed_H0": {name: (0, 0) for name in surfaces},
            "common_HGG": {name: (int(gg_peak[0]), int(gg_peak[1])) for name in surfaces},
            "ordinary_peak_search": {name: np.unravel_index(int(np.argmax(surface)), surface.shape) for name, surface in surfaces.items()},
            "common_HBB": {name: (int(bb_peak[0]), int(bb_peak[1])) for name in surfaces},
        }
        for row in stored_rows:
            coordinates = modes[row["score_setting"]]
            parts = {name: pce(surfaces[name], *coordinates[name]) for name in surfaces}
            fresh_joint = float(joint[0, 0])
            errors.append(abs(fresh_joint - float(row["true_joint_component_fixed_zero"])))
            errors.append(abs(parts["GG"]["correlation"] - float(row["gg_correlation"])))
            errors.append(abs(parts["BB"]["correlation"] - float(row["bb_correlation"])))
            if not close(fresh_joint, row["true_joint_component_fixed_zero"]):
                raise SystemExit(f"joint mismatch {key}")
            if not close(parts["GG"]["S"], row["gg_pce"], PCE_ATOL) or not close(parts["BB"]["S"], row["bb_pce"], PCE_ATOL):
                raise SystemExit(f"PCE mismatch {key} {row['score_setting']}")
            fresh_label = label_for(parts["BB"]["S"], parts["GG"]["S"], parts["GB"]["S"], parts["BG"]["S"], float(row["threshold"]))
            if fresh_label != row["label"]:
                raise SystemExit(f"label mismatch {key} {row['score_setting']} {row['threshold']}")
            if int(row["component_identity_failing_cells"]) != int(np.count_nonzero(np.abs(identity) > limit)):
                raise SystemExit(f"identity cell count mismatch {key}")
    contrasts = read_csv(find_one(root, "temporal_origin_contrasts.csv"))
    selected = [row for row in pair_rows if row["support"] == "FULL_CENTER" and row["score_setting"] == "fixed_H0" and int(float(row["threshold"])) == 100 and row["relation"] == "different_device"]
    index = {(row["reference_id"], row["probe_id"], row["condition_code"]): row for row in selected}
    hits = {"L128_MATCHED_VERSUS_L128_R0": 0, "R0_MATCHED_VERSUS_R0_L128": 0}
    for row in contrasts:
        matched, mismatched = ("B", "D") if row["contrast"].startswith("L128") else ("C", "E")
        left = index[(row["reference_id"], row["probe_id"], matched)]
        right = index[(row["reference_id"], row["probe_id"], mismatched)]
        difference = float(left["true_joint_component_fixed_zero"]) - float(right["true_joint_component_fixed_zero"])
        errors.append(abs(difference - float(row["paired_difference"])))
        if not close(difference, row["paired_difference"]):
            raise SystemExit("contrast mismatch")
        hits[row["contrast"]] += int(float(left["true_joint_component_fixed_zero"]) > float(right["true_joint_component_fixed_zero"]))
    lodo = read_csv(find_one(root, "leave_one_device_out.csv"))
    if len(lodo) != 12:
        raise SystemExit("device sensitivity row count")
    return {"pair_rows": len(pair_rows), "identity_failing_cells": failing, "contrast_hits": hits, "contrast_rows": len(contrasts), "device_rows": len(lodo)}


def main() -> None:
    if len(sys.argv) != 5:
        raise SystemExit("usage: replay.py HANDOFF.zip BITSTREAMS.zip FINGERPRINTS.zip REPRODUCIBILITY.zip")
    if "research" in Path.cwd().parts and (Path.cwd() / "research").exists():
        raise SystemExit("run this replay outside the original workspace")
    root = Path.cwd() / "r8b_replay_extract"
    names = ("handoff", "bitstreams", "fingerprints", "reproducibility")
    for name, arg in zip(names, sys.argv[1:]):
        check_zip(Path(arg), root / name)
    errors = []
    ccev = replay_ccev(root, errors)
    cfea = replay_cfea(root, errors)
    result = {
        "passed": True,
        "max_abs_error": max(errors) if errors else 0.0,
        "score_tolerance": ATOL,
        "pce_tolerance": PCE_ATOL,
        "identity_atol": ATOL,
        "identity_rtol": RTOL,
        **ccev,
        **cfea,
    }
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
