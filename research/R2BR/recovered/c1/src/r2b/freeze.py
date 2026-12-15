"""Prospective R2B freeze. The event is written once and is not rewritten after outcomes."""

from __future__ import annotations

import hashlib
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .common import R2B, ROOT, sha256_file, write_json
from .rules import (
    ARCHIVES,
    BANK_COUNT,
    BANK_START,
    BUDGET_SECONDS,
    DEVICES,
    ENCODED_PREFIXES,
    EVALUATION,
    FIRST_FIVE,
    PRNU_COMMIT,
    PRIMARY_PREFIX,
    PRIMARY_SUPPORT,
    PROFILES,
    QUALIFY_PCE,
    QUALIFY_RATIO,
    R2A_PROTOCOL_SHA256,
    REPRESENTATIVE_SURFACES,
    SUPPORTS,
    THRESHOLDS,
    svt_params,
)

PROTOCOL_PATH = R2B / "manifests" / "r2b_frozen_protocol.yaml"
FREEZE_LIST = R2B / "manifests" / "r2b_preoutcome_freeze_sha256.txt"
FREEZE_EVENT = R2B / "manifests" / "r2b_freeze_event.json"


def protocol_text() -> str:
    profiles = "\n".join(
        f"  - id: {item['id']}\n    crf: {item['crf']}\n    film_grain: {item['film_grain']}\n"
        f"    denoise: {item['denoise'] if item['denoise'] is not None else 'null'}\n"
        f"    svt_params: \"{svt_params(item)}\""
        for item in PROFILES
    )
    supports = "\n".join(
        f"  {name}: {{width: {spec['width']}, height: {spec['height']}, crop: even_center, resize: false}}"
        for name, spec in SUPPORTS.items()
    )
    surfaces = "\n".join(f"  - {item['id']}" for item in REPRESENTATIVE_SURFACES)
    return f"""protocol: PRIV12-R2B
status: prospective_preoutcome_freeze
devices: [{", ".join(DEVICES)}]
development_device: D01
evaluation_devices: [{", ".join(EVALUATION)}]
reference_role: flat
probe_role: outdoor
cohort_rule: four devices are included because both native recordings exist; devices are not excluded by historical PCE
d02_d06: not downloaded and not resumed in R2B
spatial_supports:
{supports}
crop_formula: "x = ((display_width - out_width) // 2) // 2 * 2; y uses display_height and out_height"
temporal:
  first_five: [{", ".join(str(v) for v in FIRST_FIVE)}]
  bank_start: {BANK_START}
  bank_count: {BANK_COUNT}
  native_prefixes: [48, 96, 192]
  encoded_prefixes: [{", ".join(str(v) for v in ENCODED_PREFIXES)}]
primary_baseline: {PRIMARY_SUPPORT} prefix {PRIMARY_PREFIX}
color:
  matrix_when_metadata_absent: ITU-R BT.601
  explicit_full_range: no 16/235 or 16/240 scaling; chroma neutral 128; coefficients 1.402, 0.344136, 0.714136, 1.772
  explicit_limited_range: R2A scales 255/219 and 255/224 with the same coefficients
  absent_range_and_matrix_on_yuv420p: limited-range BT.601 fallback, recorded as a metadata gap
  rounding: numpy rint half-to-even then clip 0..255
  chroma: nearest 2x2 replication
  historical_r2a_representation: unchanged
prnu:
  repository: https://github.com/polimi-ispl/prnu-python
  commit: {PRNU_COMMIT}
  wavelet: db4
  levels: 4
  sigma: 5
  estimator: single-process extract_multiple_aligned formula, RPsum / (NN + 1)
  pce: signed circular, exclusion radius 5, cardinality 121 when the 11x11 neighborhood does not wrap onto itself
  upstream_pce: separate diagnostic, default neighborhood radius 2
  undefined_score: null, never coerced to zero
  tie: exact equality is not unique rank one
qualification:
  unique_rank_one: true
  minimum_pce: {QUALIFY_PCE}
  ratio: {QUALIFY_RATIO}
  comparison: "genuine >= 2 * max(1, largest other-reference score for that probe)"
  impostor_definition: the other references for the same probe, not the maximum cell of a different probe
  matrix_denominators: full 4 genuine and 12 different; evaluation submatrix 3 genuine and 6 different
  peak_search_flag: same three rules on peak-search PCE, reported separately
  primary_witness_score: fixed-coordinate PCE
encoder:
  implementation: SVT-AV1 Encoder Lib v4.0.1 via ffmpeg libsvtav1
  preset: 6
  fps: 15
  threads: 1
  pix_fmt: yuv420p
  resolution: 640x384
  frames: 96
  frame_origin: native presentation index 16
  seed_override: false
  profiles:
{profiles}
contrasts:
  principal: same representation on the flat reference and the outdoor probe
  names: [native_vs_E0-Q28, native_vs_E0-Q18, E0-Q28_vs_E0-Q18, E0-Q28_vs_E1-Q28-D0_grain_off, E1-Q28-D0_vs_E1-Q28-D1_grain_off, E0-Q18_vs_E1-Q18-D0_grain_off, E1-Q28-D0_vs_E1-Q18-D0_grain_off]
  interpretation: separately encoded streams; a contrast is the total configuration change, not one isolated mathematical term
  cross_matrices: reported separately and are not substituted for the principal contrasts
decoder:
  modes: [grain_off_base, grain_on_stream_seed]
  factorial: [BG-BB, GB-BB, GG-BB, GG-GB-BG+BB]
  interaction: score contrast, not a physical energy decomposition
  e0_control: grain-on bytes must equal grain-off bytes
decision:
  native_flag_for_primary: S640 prefix 96 of the same score variant
  encoded_48_is_temporal_diagnostic: true
  class_priority: [bb_reduces, bb_preserves, native_lost_during_encoding, gg_high_without_interpretable_decision, native_already_weak]
  strict_witness: qualified BB fixed-coordinate evidence, identical bitstream bytes across decoder modes, unique BB rank one, and a different-device reference that overtakes or ties under GG
  thresholds: [{", ".join(str(v) for v in THRESHOLDS)}]
  thresholds_are_not_population_false_positive_rates: true
representative_surfaces:
{surfaces}
budget_seconds: {BUDGET_SECONDS}
r2a_limitations:
  protocol_sha256: {R2A_PROTOCOL_SHA256}
  preoutcome_freeze: protocol yaml only; there was no complete pre-outcome implementation freeze
  retrospective_implementation_freeze: not created
  pi_wavelet_replay: not fully independent; PyWavelets was unavailable in the PI audit environment
archives:
{chr(10).join(f"  {name}: {{sha256: {item['sha256']}, bytes: {item['bytes']}}}" for name, item in ARCHIVES.items())}
"""


def _iter_files() -> list[Path]:
    roots = [R2B / "src", R2B / "tests", R2B / "configs", R2B / "manifests"]
    skipped = {"r2b_preoutcome_freeze_sha256.txt", "r2b_freeze_event.json"}
    files = []
    for root in roots:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            if "__pycache__" in path.parts or path.suffix == ".pyc" or path.name in skipped:
                continue
            files.append(path)
    prnu = ROOT / "research" / "R2A" / "third_party" / "prnu-python"
    for path in sorted(prnu.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            files.append(path)
    return files


def write_freeze() -> dict:
    if FREEZE_EVENT.exists():
        raise RuntimeError("freeze event already exists and will not be overwritten")
    PROTOCOL_PATH.write_text(protocol_text(), encoding="utf-8")
    lines = []
    for path in _iter_files():
        lines.append(f"{sha256_file(path)}  {path.relative_to(ROOT).as_posix()}")
    FREEZE_LIST.write_text("\n".join(lines) + "\n", encoding="utf-8")
    versions = {"python": sys.version, "numpy": np.__version__, "platform": platform.platform()}
    for name in ("scipy", "pywt", "matplotlib"):
        module = __import__(name)
        versions[name] = module.__version__
    event = {
        "event": "r2b_preoutcome_freeze",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "freeze_list_sha256": hashlib.sha256(FREEZE_LIST.read_bytes()).hexdigest(),
        "protocol_sha256": sha256_file(PROTOCOL_PATH),
        "file_count": len(lines),
        "versions": versions,
        "prnu_commit": PRNU_COMMIT,
        "evaluation_outcomes_observed_at_freeze": False,
        "observed_outcome_files": [],
        "note": "D01 may be used for implementation checks. This event is written before D04, D07, and D08 fingerprint scores.",
    }
    write_json(FREEZE_EVENT, event)
    return event


def verify_listed(list_path: Path) -> dict:
    if not list_path.exists():
        return {"pass": False, "reason": f"{list_path.name} is absent", "mismatches": []}
    mismatches = []
    checked = 0
    for line in list_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, relative = line.split(None, 1)
        path = ROOT / relative
        checked += 1
        if not path.exists() or sha256_file(path) != digest:
            mismatches.append(relative)
    return {"pass": not mismatches, "checked": checked, "mismatches": mismatches}


def verify_freeze() -> dict:
    if not FREEZE_LIST.exists() or not FREEZE_EVENT.exists() or not PROTOCOL_PATH.exists():
        return {"pass": False, "reason": "freeze files are absent", "mismatches": []}
    return verify_listed(FREEZE_LIST)


def resolve_active_freeze() -> dict:
    """Use correction C1 when it matches. The original freeze file is never rewritten."""
    original = verify_freeze()
    correction_list = R2B / "manifests" / "r2b_correction_c1_freeze_sha256.txt"
    correction_event = R2B / "manifests" / "r2b_correction_c1_event.json"
    if correction_list.exists() and correction_event.exists():
        correction = verify_listed(correction_list)
        if correction["pass"]:
            return {
                "pass": True,
                "identity": "correction_c1",
                "sha256": sha256_file(correction_list),
                "original_still_matches": original["pass"],
                "message": "correction C1 matches; the original pre-outcome freeze is preserved",
            }
        return {"pass": False, "identity": "correction_c1", "sha256": None, **correction}
    if original["pass"]:
        return {
            "pass": True,
            "identity": "original",
            "sha256": sha256_file(FREEZE_LIST),
            "original_still_matches": True,
            "message": "original pre-outcome freeze matches",
        }
    return {"pass": False, "identity": "original", "sha256": None, "message": "original freeze mismatch and correction C1 is absent", **original}
