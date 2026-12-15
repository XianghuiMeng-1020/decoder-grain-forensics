"""Build the R2BR correction tables and provenance records.

This module reads historical R2B artifacts. It does not rewrite them.
"""

from __future__ import annotations

import csv
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np

from r2br.controls import e0_control_passes, packed_grain_difference

ROOT = Path(__file__).resolve().parents[4]
R2B = ROOT / "research" / "R2B"
R2BR = ROOT / "research" / "R2BR"
DEVICES = ("D01", "D04", "D07", "D08")
ROLES = ("flat", "outdoor")
PROFILES = (
    ("E0-Q28", "E0"),
    ("E1-Q28-D1", "E1"),
    ("E1-Q28-D0", "E1"),
    ("E0-Q18", "E0"),
    ("E1-Q18-D0", "E1"),
)
SCIENTIFIC_FILES = (
    "results/negative_control_results.csv",
    "results/r2b_summary.json",
    "results/native_fingerprint_scores.csv",
    "results/native_baseline_qualification.csv",
    "results/native_frame_scores.csv",
    "results/encoded_fingerprint_scores.csv",
    "results/encoded_baseline_qualification.csv",
    "results/decision_transition_results.csv",
    "results/decoder_factorial_contrasts.csv",
    "results/diagnostic_threshold_crossings.csv",
    "results/encoder_side_evidence_results.csv",
    "results/encoded_fingerprint_manifest.csv",
)
ARCHIVES = {
    "P0": ("historical/PI_audited_archives/PRIV12_P0_PI_HANDOFF.zip", "823103221c2d3129383ec196876470ad552f27b301ee9159e86015d773852eb1", 221546926),
    "R0_R1A": ("PRIV12_R0_R1A_PI_HANDOFF.zip", "26f3695de846bd20cea68d6b87e4787cb0ca6e437ee148fa224e2c6218c4db34", 18166249),
    "R1B": ("PRIV12_R1B_PI_HANDOFF.zip", "fa74a98b5c6c1085f2fbc7716ef8fcdd403e5c6ff7bbdabec1814dbbe37ff280", 102455196),
    "R2A": ("PRIV12_R2A_PI_HANDOFF.zip", "bfa357b966f8d48b44833fe0e67763509f7ea0064f48fdf064d9f7f45a129566", 224324089),
    "R2B_full": ("PRIV12_R2B_PI_HANDOFF.zip", "f40c61df00cdf08b0e9de3270e66f19cbdd4e2e905e2ab0307c89241f2131690", 3283423185),
    "R2B_review": ("PRIV12_R2B_PI_REVIEW.zip", "5e73c36938c5b14ca87a179c886268e37ac7dff4b924991cb47f180f94b65519", 222256062),
}
CHANGED = (
    "src/r2b/codec.py",
    "src/r2b/common.py",
    "src/r2b/encoded_work.py",
    "src/r2b/freeze.py",
    "src/r2b/native_work.py",
    "src/r2b/pipeline.py",
    "tests/test_r2b.py",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _cell(row.get(key)) for key in fields})


def _cell(value):
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not np.isfinite(number):
            return ""
        return f"{number:.16g}"
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    return value


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _read_manifest(path: Path) -> dict[str, str]:
    listed = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, relative = line.split(None, 1)
            listed[relative] = digest
    return listed


def measure_pair(device: str, role: str, profile: str, family: str) -> dict:
    meta_path = R2B / "bitstreams" / f"{device}_{role}_{profile}.json"
    seed_path = R2B / "results" / "seeds" / f"{device}_{role}_{profile}.json"
    off_path = R2B / "arrays" / "decoded" / f"{device}_{role}_{profile}_off.yuv"
    on_path = R2B / "arrays" / "decoded" / f"{device}_{role}_{profile}_on.yuv"
    bitstream = R2B / "bitstreams" / f"{device}_{role}_{profile}.mp4"
    row = {
        "device": device,
        "role": role,
        "profile": profile,
        "family": family,
        "e0_control_applicable": family == "E0",
        "evidence_status": "missing",
        "reconstruction_max_abs": None,
        "reconstruction_mae": None,
        "reconstruction_psnr": None,
        "decoder_grain_max_abs_all_planes": None,
        "decoder_grain_sum_square_all_planes": None,
        "decoder_on_off_byte_equal": None,
        "grain_present_frames": None,
        "base_equals_rendered_all_frames": None,
        "stored_grain_energy_sum_square": None,
        "bitstream_sha256": None,
        "decoded_off_sha256": None,
        "decoded_on_sha256": None,
        "input_sha256": None,
        "bitstream_sha256_matches_file": None,
        "decoded_hashes_match_metadata": None,
    }
    if not meta_path.exists() or not seed_path.exists() or not off_path.exists() or not on_path.exists() or not bitstream.exists():
        row["corrected_pass"] = False if family == "E0" else None
        return row
    meta = _load_json(meta_path)
    frames = _load_json(seed_path)
    off = off_path.read_bytes()
    on = on_path.read_bytes()
    off_hash = sha256_bytes(off)
    on_hash = sha256_bytes(on)
    bitstream_hash = sha256_file(bitstream)
    difference = packed_grain_difference(off, on)
    present = sum(int(frame["film_grain_present"]) for frame in frames)
    base_equal = all(bool(frame["base_equals_rendered"]) for frame in frames) if frames else False
    hashes_match = off_hash == meta.get("off_sha256") and on_hash == meta.get("on_sha256")
    bitstream_match = bitstream_hash == meta.get("bitstream_sha256")
    if not difference["length_equal"]:
        status = "length_mismatch"
    elif not hashes_match or not bitstream_match:
        status = "hash_mismatch"
    else:
        status = "verified"
    row.update({
        "evidence_status": status,
        "reconstruction_max_abs": meta.get("max_abs"),
        "reconstruction_mae": meta.get("mae"),
        "reconstruction_psnr": meta.get("psnr"),
        "decoder_grain_max_abs_all_planes": difference["decoder_grain_max_abs_all_planes"],
        "decoder_grain_sum_square_all_planes": difference["decoder_grain_sum_square_all_planes"],
        "decoder_on_off_byte_equal": difference["decoder_on_off_byte_equal"],
        "grain_present_frames": present,
        "base_equals_rendered_all_frames": base_equal,
        "stored_grain_energy_sum_square": meta.get("grain_energy_sum_square"),
        "bitstream_sha256": bitstream_hash,
        "decoded_off_sha256": off_hash,
        "decoded_on_sha256": on_hash,
        "input_sha256": meta.get("input_sha256"),
        "bitstream_sha256_matches_file": bitstream_match,
        "decoded_hashes_match_metadata": hashes_match,
    })
    if family == "E0":
        row["corrected_pass"] = e0_control_passes(row)
    else:
        row["corrected_pass"] = None
    return row


def build_control_tables() -> tuple[list[dict], list[dict]]:
    original_rows = list(csv.DictReader((R2B / "results" / "negative_control_results.csv").open(encoding="utf-8")))
    original = {(row["device"], row["role"], row["profile"]): row for row in original_rows}
    corrected = []
    comparison = []
    for profile, family in PROFILES:
        for device in DEVICES:
            for role in ROLES:
                measured = measure_pair(device, role, profile, family)
                corrected.append(measured)
                source = original[(device, role, profile)]
                if family == "E0":
                    reason = (
                        "original pass required reconstruction max_abs == 0; "
                        "that field is canonical-source versus grain-off reconstruction error. "
                        "The corrected pass uses grain-on versus grain-off equality."
                    )
                else:
                    reason = (
                        "E0 control is not applicable. The original pass value true is the default "
                        "for a non-E0 row and is not a successful E0 test."
                    )
                if measured["evidence_status"] != "verified":
                    reason = f"evidence {measured['evidence_status']}; missing or unverified evidence is not a pass. " + reason
                comparison.append({
                    "device": device,
                    "role": role,
                    "profile": profile,
                    "family": family,
                    "original_pass": source["pass"],
                    "original_max_abs": source["max_abs"],
                    "corrected_reconstruction_max_abs": measured["reconstruction_max_abs"],
                    "corrected_decoder_grain_max_abs": measured["decoder_grain_max_abs_all_planes"],
                    "corrected_pass": measured["corrected_pass"],
                    "correction_reason": reason,
                    "bitstream_sha256": measured["bitstream_sha256"],
                    "decoded_off_sha256": measured["decoded_off_sha256"],
                    "decoded_on_sha256": measured["decoded_on_sha256"],
                    "input_sha256": measured["input_sha256"],
                })
    return corrected, comparison


CORRECTED_FIELDS = [
    "device", "role", "profile", "family", "e0_control_applicable", "evidence_status",
    "reconstruction_max_abs", "reconstruction_mae", "reconstruction_psnr",
    "decoder_grain_max_abs_all_planes", "decoder_grain_sum_square_all_planes",
    "decoder_on_off_byte_equal", "grain_present_frames", "base_equals_rendered_all_frames",
    "stored_grain_energy_sum_square", "corrected_pass",
    "bitstream_sha256", "decoded_off_sha256", "decoded_on_sha256", "input_sha256",
    "bitstream_sha256_matches_file", "decoded_hashes_match_metadata",
]
COMPARISON_FIELDS = [
    "device", "role", "profile", "family", "original_pass", "original_max_abs",
    "corrected_reconstruction_max_abs", "corrected_decoder_grain_max_abs", "corrected_pass",
    "correction_reason", "bitstream_sha256", "decoded_off_sha256", "decoded_on_sha256", "input_sha256",
]


def _summary_scientific_payload(payload: dict) -> dict:
    return {key: value for key, value in payload.items() if key not in {"handoff", "stage_index"}}


def scientific_hash_report() -> list[dict]:
    archive = zipfile.ZipFile(ROOT / "PRIV12_R2B_PI_HANDOFF.zip")
    rows = []
    for relative in SCIENTIFIC_FILES:
        workspace = R2B / relative
        workspace_bytes = workspace.read_bytes()
        member = archive.read(relative)
        workspace_hash = sha256_bytes(workspace_bytes)
        archive_hash = sha256_bytes(member)
        row = {
            "relative_path": relative,
            "workspace_sha256": workspace_hash,
            "full_handoff_sha256": archive_hash,
            "match": workspace_hash == archive_hash,
            "bytes": workspace.stat().st_size,
        }
        if relative == "results/r2b_summary.json" and workspace_hash != archive_hash:
            current = json.loads(workspace_bytes)
            sealed = json.loads(member)
            extra = sorted(set(current) - set(sealed))
            row["scientific_payload_match"] = _summary_scientific_payload(current) == _summary_scientific_payload(sealed)
            row["workspace_keys_added_after_zip"] = extra
            row["classification"] = "packaging metadata appended after the handoff zip was sealed; score payload unchanged"
        rows.append(row)
    with (R2B / "results" / "encoded_fingerprint_manifest.csv").open(encoding="utf-8") as handle:
        manifest = list(csv.DictReader(handle))
    fingerprint_mismatch = []
    for item in manifest:
        path = R2B / item["relative_path"]
        if not path.exists() or sha256_file(path) != item["sha256"]:
            fingerprint_mismatch.append(item["relative_path"])
    rows.append({
        "relative_path": "fingerprints_against_recorded_manifest",
        "workspace_sha256": "",
        "full_handoff_sha256": "",
        "match": not fingerprint_mismatch,
        "bytes": len(manifest),
        "mismatches": fingerprint_mismatch,
    })
    return rows


def base_reconstruction_identity() -> list[dict]:
    """Compare preserved grain-off outputs. This does not decode or encode again."""
    pairs = (("E0-Q28", "E1-Q28-D0"), ("E0-Q18", "E1-Q18-D0"))
    rows = []
    for left, right in pairs:
        for device in DEVICES:
            for role in ROLES:
                left_path = R2B / "arrays" / "decoded" / f"{device}_{role}_{left}_off.yuv"
                right_path = R2B / "arrays" / "decoded" / f"{device}_{role}_{right}_off.yuv"
                left_bytes = left_path.read_bytes()
                right_bytes = right_path.read_bytes()
                rows.append({
                    "device": device,
                    "role": role,
                    "left_profile": left,
                    "right_profile": right,
                    "byte_identical": left_bytes == right_bytes,
                    "left_sha256": sha256_bytes(left_bytes),
                    "right_sha256": sha256_bytes(right_bytes),
                })
    return rows


def verify_archives() -> list[dict]:
    rows = []
    for name, (relative, expected, size) in ARCHIVES.items():
        path = ROOT / relative
        actual = sha256_file(path) if path.exists() else None
        actual_size = path.stat().st_size if path.exists() else None
        rows.append({
            "archive": name,
            "path": relative,
            "expected_sha256": expected,
            "actual_sha256": actual,
            "expected_bytes": size,
            "actual_bytes": actual_size,
            "match": actual == expected and actual_size == size,
        })
    return rows


def verify_r2a_stage() -> dict:
    manifest = ROOT / "PRIV12_R2A_STAGE_SHA256.txt"
    preserved = R2B / "manifests" / "PRIV12_R2A_STAGE_SHA256.preserved.txt"
    listed = _read_manifest(manifest)
    missing = []
    mismatched = []
    for relative, digest in listed.items():
        path = ROOT / "research" / "R2A" / relative
        if not path.exists():
            missing.append(relative)
        elif sha256_file(path) != digest:
            mismatched.append(relative)
    return {
        "manifest_sha256": sha256_file(manifest),
        "preserved_copy_sha256": sha256_file(preserved),
        "preserved_copy_matches_manifest": sha256_file(manifest) == sha256_file(preserved),
        "entries": len(listed),
        "missing": missing,
        "mismatched": mismatched,
        "match_count": len(listed) - len(missing) - len(mismatched),
    }


def log_consistency() -> dict:
    stage = _read_manifest(ROOT / "PRIV12_R2B_STAGE_SHA256.txt")
    handoff_log = zipfile.ZipFile(ROOT / "PRIV12_R2B_PI_HANDOFF.zip").read("logs/r2b_execution.log")
    review_log = zipfile.ZipFile(ROOT / "PRIV12_R2B_PI_REVIEW.zip").read("logs/r2b_execution.log")
    workspace_log = (R2B / "logs" / "r2b_execution.log").read_bytes()
    lines = handoff_log.decode().splitlines(keepends=True)
    trimmed = "".join(lines[:-1]).encode()
    return {
        "stage_manifest_sha256": stage["logs/r2b_execution.log"],
        "full_handoff_sha256": sha256_bytes(handoff_log),
        "review_archive_sha256": sha256_bytes(review_log),
        "current_workspace_sha256": sha256_bytes(workspace_log),
        "stage_hash_equals_handoff_log_without_final_line": sha256_bytes(trimmed) == stage["logs/r2b_execution.log"],
        "removed_line_for_consistency_check_only": lines[-1],
        "pre_packaging_log_bytes_preserved_as_their_own_file": False,
        "note": "The consistency check is not an authentic recovered snapshot. Logging appended in place after the stage index was written.",
    }


def cross_reference_versions() -> dict:
    stage = _read_manifest(ROOT / "PRIV12_R2B_STAGE_SHA256.txt")
    c1 = _read_manifest(R2B / "manifests" / "r2b_correction_c1_freeze_sha256.txt")
    blocked = zipfile.ZipFile(ROOT / "PRIV12_R2B_PI_HANDOFF_BLOCKED_PRE_C1.zip").read("manifests/r2b_archive_cross_reference.json")
    handoff = zipfile.ZipFile(ROOT / "PRIV12_R2B_PI_HANDOFF.zip").read("manifests/r2b_archive_cross_reference.json")
    review = zipfile.ZipFile(ROOT / "PRIV12_R2B_PI_REVIEW.zip").read("manifests/r2b_archive_cross_reference.json")
    current = (R2B / "manifests" / "r2b_archive_cross_reference.json").read_bytes()
    destination = R2BR / "recovered" / "packaging"
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "cross_reference_blocked_run.json").write_bytes(blocked)
    (destination / "cross_reference_successful_handoff.json").write_bytes(handoff)
    return {
        "blocked_run_sha256": sha256_bytes(blocked),
        "c1_freeze_sha256": c1["research/R2B/manifests/r2b_archive_cross_reference.json"],
        "stage_manifest_sha256": stage["manifests/r2b_archive_cross_reference.json"],
        "full_handoff_sha256": sha256_bytes(handoff),
        "review_archive_sha256": sha256_bytes(review),
        "current_workspace_sha256": sha256_bytes(current),
        "blocked_matches_c1_and_stage": sha256_bytes(blocked) == c1["research/R2B/manifests/r2b_archive_cross_reference.json"] == stage["manifests/r2b_archive_cross_reference.json"],
        "handoff_matches_review_and_workspace": sha256_bytes(handoff) == sha256_bytes(review) == sha256_bytes(current),
        "classification": "packaging metadata written after each handoff build, not a pre-outcome scientific input",
    }


def implementation_versions() -> list[dict]:
    original = _read_manifest(R2B / "manifests" / "r2b_preoutcome_freeze_sha256.txt")
    c1 = _read_manifest(R2B / "manifests" / "r2b_correction_c1_freeze_sha256.txt")
    blocked = zipfile.ZipFile(ROOT / "PRIV12_R2B_PI_HANDOFF_BLOCKED_PRE_C1.zip")
    rows = []
    for relative in CHANGED:
        recovered = blocked.read(relative)
        current = (R2B / relative).read_bytes()
        recovered_hash = sha256_bytes(recovered)
        current_hash = sha256_bytes(current)
        freeze_key = "research/R2B/" + relative
        rows.append({
            "path": relative,
            "original_sha256": original[freeze_key],
            "recovered_pre_c1_sha256": recovered_hash,
            "original_version_available": recovered_hash == original[freeze_key],
            "recovery_source": "PRIV12_R2B_PI_HANDOFF_BLOCKED_PRE_C1.zip",
            "c1_sha256": c1[freeze_key],
            "current_sha256": current_hash,
            "current_matches_c1": current_hash == c1[freeze_key],
        })
    return rows
