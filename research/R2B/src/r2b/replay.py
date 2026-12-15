"""Representative pixel-to-fingerprint replay. Cases were registered before outcomes."""

from __future__ import annotations

import json

import numpy as np

from .analysis import score_pair
from .color import yuv420p_to_rgb
from .common import R2B, frame_bytes, read_csv
from .encoded_work import HEIGHT, WIDTH, decoded_path, encoded_fingerprint
from .native_work import canonical_path, fingerprint_path, residual_path
from .prnu_local import frame_residuals, process_sequence
from .rules import BANK_START, ENCODED_PREFIXES, NATIVE_PREFIXES, PRIMARY_PREFIX, REPRESENTATIVE_SURFACES


def replay() -> dict:
    checks = []
    checks.append(_native_frame())
    checks.append(_native_fingerprint())
    checks.append(_encoded_fingerprint())
    checks.extend(_surface_scores())
    return {"pass": all(item["status"] == "pass" for item in checks if item["status"] != "not_produced"), "checks": checks}


def _native_frame() -> dict:
    path = residual_path("D01", "flat", "S640")
    meta_path = path.with_suffix(".json")
    if not path.exists() or not meta_path.exists():
        return {"name": "D01_native_w2", "status": "not_produced"}
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    canonical = json.loads(canonical_path("D01", "flat", "S640").with_suffix(".json").read_text(encoding="utf-8"))
    image = _one_rgb(canonical_path("D01", "flat", "S640"), BANK_START, canonical["range_mode"])
    got = frame_residuals([image])[0]
    saved = np.load(path, mmap_mode="r")
    row = [int(v) for v in meta["positions"]].index(BANK_START)
    equal = bool(np.array_equal(got, saved[row]))
    return {"name": "D01_native_w2", "status": "pass" if equal else "fail"}


def _native_fingerprint() -> dict:
    path = fingerprint_path("D01", "flat", "S640", PRIMARY_PREFIX)
    if not path.exists():
        return {"name": "D01_native_fingerprint_n96", "status": "not_produced"}
    canonical = json.loads(canonical_path("D01", "flat", "S640").with_suffix(".json").read_text(encoding="utf-8"))
    images = _range_rgb(canonical_path("D01", "flat", "S640"), BANK_START, PRIMARY_PREFIX, canonical["range_mode"])
    fingerprints, _ = process_sequence(images, (PRIMARY_PREFIX,))
    equal = bool(np.array_equal(fingerprints[PRIMARY_PREFIX], np.load(path)))
    return {"name": "D01_native_fingerprint_n96", "status": "pass" if equal else "fail"}


def _encoded_fingerprint() -> dict:
    path = encoded_fingerprint("D01", "flat", "E1-Q28-D1", "off", PRIMARY_PREFIX)
    decoded = decoded_path("D01", "flat", "E1-Q28-D1", "off")
    if not path.exists() or not decoded.exists():
        return {"name": "D01_E1Q28D1_off_fingerprint_n96", "status": "not_produced"}
    mode = json.loads(canonical_path("D01", "flat", "S640").with_suffix(".json").read_text(encoding="utf-8"))["range_mode"]
    images = _range_rgb(decoded, 0, PRIMARY_PREFIX, mode)
    fingerprints, _ = process_sequence(images, ENCODED_PREFIXES)
    equal = bool(np.array_equal(fingerprints[PRIMARY_PREFIX], np.load(path)))
    return {"name": "D01_E1Q28D1_off_fingerprint_n96", "status": "pass" if equal else "fail"}


def _surface_scores() -> list[dict]:
    native_rows = read_csv(R2B / "results" / "native_fingerprint_scores.csv") if (R2B / "results" / "native_fingerprint_scores.csv").exists() else []
    encoded_rows = read_csv(R2B / "results" / "encoded_fingerprint_scores.csv") if (R2B / "results" / "encoded_fingerprint_scores.csv").exists() else []
    checks = []
    for item in REPRESENTATIVE_SURFACES:
        if item["kind"] == "native":
            left_path = fingerprint_path(item["ref"], "flat", item["support"], item["prefix"])
            right_path = fingerprint_path(item["probe"], "outdoor", item["support"], item["prefix"])
            match = [row for row in native_rows if row["support"] == item["support"] and int(row["prefix"]) == item["prefix"] and row["cohort"] == "full" and row["ref_device"] == item["ref"] and row["probe_device"] == item["probe"]]
        else:
            left_path = encoded_fingerprint(item["ref"], "flat", item["profile"], item["ref_mode"], item["prefix"])
            right_path = encoded_fingerprint(item["probe"], "outdoor", item["profile"], item["probe_mode"], item["prefix"])
            match = [row for row in encoded_rows if row.get("profile") == item["profile"] and str(row.get("prefix")) == str(item["prefix"]) and row.get("cohort") == "full" and row.get("ref_device") == item["ref"] and row.get("probe_device") == item["probe"] and row.get("ref_mode") == item["ref_mode"] and row.get("probe_mode") == item["probe_mode"]]
        if not left_path.exists() or not right_path.exists() or not match:
            checks.append({"name": item["id"], "status": "not_produced"})
            continue
        scored = score_pair(np.load(left_path), np.load(right_path), with_upstream=False)
        csv_value = float(match[0]["pce_fixed"]) if match[0]["pce_fixed"] != "" else None
        close = csv_value is not None and abs(scored["pce_fixed"] - csv_value) <= 1e-4
        checks.append({"name": item["id"], "status": "pass" if close else "fail", "recomputed_pce_fixed": scored["pce_fixed"], "csv_pce_fixed": csv_value})
    return checks


def _one_rgb(path, index: int, mode: str) -> np.ndarray:
    return _range_rgb(path, index, 1, mode)[0]


def _range_rgb(path, start: int, count: int, mode: str) -> list[np.ndarray]:
    size = frame_bytes(WIDTH, HEIGHT)
    images = []
    with path.open("rb") as handle:
        handle.seek(start * size)
        for _ in range(count):
            images.append(yuv420p_to_rgb(handle.read(size), HEIGHT, WIDTH, mode))
    return images
