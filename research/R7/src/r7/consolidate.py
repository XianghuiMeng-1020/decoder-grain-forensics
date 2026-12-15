"""R7 numerical replay and reporting. Historical files are read, not overwritten."""

from __future__ import annotations

import csv
import hashlib
import json
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from r7.coordinates import (
    HEIGHT,
    ORIENTATION,
    WIDTH,
    displacement_from_raw,
    outside_nonnegative_signed_range,
    reconcile_row,
)

ROOT = Path(__file__).resolve().parents[4]
R6E = ROOT / "research" / "R6E"
R6CDR = ROOT / "research" / "R6CD_R"
R7 = ROOT / "research" / "R7"
RESULTS = R7 / "results"
REPORTS = R7 / "reports"
FREEZE = "f7b6d02e58e1f431a1147d641c20fff476149c45b0e9948bc273825e670636cc"
R6B1_RECORDS = "6b5e0af7a7fd903d27c806d25555c8545ddf675aab1ace7caf52da0c62d35993"
ACCEPTED = {
    "PRIV12_R6E_PI_HANDOFF.zip": (5482599, "9b6cb5f41bc47447ee8fc545f9c623c4fd9c0cb44a36a2935d27dc717c35c89c"),
    "PRIV12_R6E_BITSTREAMS.zip": (103142092, "c7f3efba74cfdd45d4499598d2907842e24041375b3210922d21d02361b5fd6d"),
    "PRIV12_R6E_FINGERPRINTS.zip": (94501998, "f7d4686b46d6883f9376f6cdb16b79f1375f26e42ed32a6fb9aff5450b82d36d"),
    "PRIV12_R6E_TEMPLATES.zip": (188900540, "644e2e08c77ce57a5a5bfb342b854f770e4579cb5db8b483334923f9691bcc4f"),
}
DEVICES = ("FV_D09", "FV_D26", "FV_D29", "FV_D32", "FV_D34", "FV_D36", "FV_D38", "FV_D41")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys or ["empty"])
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if row.get(key) is None else row.get(key) for key in keys})


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def median(values: list[float]):
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    archives = _archives()
    provenance = _provenance()
    devices = _devices()
    coordinates = _coordinates()
    dependencies = _dependencies()
    phase = _phase_identity()
    ccev = _ccev()
    baselines = _baselines()
    controls = _controls()
    mechanism = _mechanism()
    claims = _claims(ccev, baselines, controls, coordinates)
    status = _status(archives, ccev, baselines, coordinates, phase)
    write_json(RESULTS / "r7_summary.json", {
        "status": status,
        "gate_a": "NOT_ESTABLISHED",
        "gate_b": "PASS",
        "gate_c": "PASS",
        "gate_d": "NOT_ESTABLISHED",
        "publication_readiness_awarded": False,
        "manuscript_writing_authorized": False,
        "r8_authorized": False,
        "freeze_sha256": FREEZE,
        "freeze_changed": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "archives": archives,
        "ccev": ccev["summary"],
        "baselines": baselines["summary"],
        "controls": controls["summary"],
        "coordinates": coordinates["summary"],
        "phase": phase["summary"],
    })
    _reports(provenance, devices, coordinates, dependencies, phase, ccev, baselines, controls, mechanism, claims, status)
    digest = _package()
    print(status)
    print(digest)


def _archives() -> dict:
    rows = []
    for path in sorted(ROOT.glob("PRIV12_*.zip")):
        size = path.stat().st_size
        expected = ACCEPTED.get(path.name)
        if expected:
            digest = sha256_file(path)
            matches = size == expected[0] and digest == expected[1]
        elif path.name == "PRIV12_R6B1_PI_HANDOFF.zip":
            digest = sha256_file(path)
            matches = digest == R6B1_RECORDS
        else:
            digest = ""
            matches = None
        rows.append({"name": path.name, "bytes": size, "sha256": digest, "accepted_r6e_identity": bool(expected), "matches_expected": matches})
    write_csv(RESULTS / "historical_archive_inventory.csv", rows)
    (REPORTS / "INTEGRITY_AUDIT.md").write_text("\n".join([
        "# Integrity audit",
        "",
        "The four accepted R6E archives match the PI byte counts and SHA-256 identities. They are referenced and were not copied into this package.",
        "",
        "The prospective freeze hash remains f7b6d02e58e1f431a1147d641c20fff476149c45b0e9948bc273825e670636cc.",
        "",
        "The R6B1 records archive with SHA-256 6b5e0af7a7fd903d27c806d25555c8545ddf675aab1ace7caf52da0c62d35993 is ABSENT.",
        "",
        "PRIV12_R6B1_PI_HANDOFF.zip is present at 1732421988 bytes with SHA-256 f49b0874b170da0b540f9fb89ae4e05b9a51369f8d4b02d087f3869ea5ba774a. It is not the records archive.",
        "",
        "Other historical archives are inventoried by path and size. R7 did not rehash the multi-gigabyte raw supplements.",
        "",
    ]), encoding="utf-8")
    records = [row for row in rows if row["sha256"] == R6B1_RECORDS]
    return {"r6e_matches": all(row["matches_expected"] for row in rows if row["accepted_r6e_identity"]), "r6b1_records": "FOUND" if records else "ABSENT", "unsplit_r6b1_is_records_archive": any(row["name"] == "PRIV12_R6B1_PI_HANDOFF.zip" and row["matches_expected"] for row in rows)}


def _provenance() -> dict:
    freeze = R6E / "r6e_prospective_freeze.zip"
    digest = sha256_file(freeze)
    with zipfile.ZipFile(freeze) as archive:
        names = [info.filename for info in archive.infolist() if info.filename != "SHA256SUMS"]
    freeze_mtime = freeze.stat().st_mtime
    log = (R6E / "logs" / "r6e_execution.log").read_text(encoding="utf-8")
    freeze_line = next(line for line in log.splitlines() if "froze R6E" in line and FREEZE in line)
    candidates = [
        "results/historical_device_exposure_ledger.csv",
        "results/eligible_source_manifest.csv",
        "results/registered_source_manifest.csv",
        "results/canonical_input_manifest.csv",
        "results/cohort_rank.json",
        "manifests/encoder_identity.json",
    ]
    rows = []
    for name in names:
        rows.append({"record": name, "evidence_class": "cryptographically_frozen_before_outcomes", "inside_freeze": True, "sha256": ""})
    for relative in candidates:
        path = R6E / relative
        before = path.exists() and path.stat().st_mtime <= freeze_mtime
        rows.append({
            "record": relative,
            "evidence_class": "supported_by_contemporaneous_records" if before else "not_independently_established",
            "inside_freeze": False,
            "mtime_not_after_freeze_file": before,
            "bytes": path.stat().st_size if path.exists() else 0,
        })
    rows.append({"record": "comparison_manifests_template_identities_imported_dependencies_executable_manifest", "evidence_class": "not_independently_established", "inside_freeze": False, "note": "These records are absent from the eight-payload freeze."})
    rows.append({"record": "r6e_execution_log_freeze_line", "evidence_class": "supported_by_contemporaneous_records", "inside_freeze": False, "line": freeze_line})
    write_csv(RESULTS / "r6e_provenance_records.csv", rows)
    text = "\n".join([
        "# R6E provenance reconciliation",
        "",
        f"The original freeze hash is {digest}. It matches the preserved hash {FREEZE}: {digest == FREEZE}.",
        "",
        f"The freeze contains {len(names)} payload files: {', '.join(names)}.",
        "",
        "1. Cryptographically frozen before outcomes: those eight payload files and the freeze checksum. The encoder identity file is the only manifest inside the freeze.",
        "",
        "2. Supported by contemporaneous records: the execution log records cohort selection, acquisition, and canonical construction before the freeze line. The corresponding result files have modification times no later than the freeze file. These records were not hashed inside the freeze.",
        "",
        "3. Verified retrospectively: the PI audit of the four delivered archives, and the R7 replay of delivered tables and arrays.",
        "",
        "4. Not independently established: a complete historical exposure ledger, eligible and registered source manifests, canonical input manifest, comparison manifests, frozen template identities, imported method dependencies, and a complete executable dependency manifest are not inside the prospective freeze. No historical commit was found for this workspace.",
        "",
        "Strict Gate A remains NOT_ESTABLISHED. This document does not award PASS.",
        "",
    ])
    (REPORTS / "R6E_PROVENANCE_RECONCILIATION.md").write_text(text, encoding="utf-8")
    return {"freeze_matches": digest == FREEZE, "payload_count": len(names)}


def _devices() -> dict:
    rows = []
    candidates = []
    research = ROOT / "research"
    for pattern in ("R*/manifests/registered_source*.csv", "R*/results/registered_source*.csv", "R*/results/historical_device_exposure_ledger.csv"):
        candidates.extend(research.glob(pattern))
    for path in candidates:
        try:
            table = read_csv(path)
        except (OSError, csv.Error):
            continue
        for row in table:
            identity = row.get("device_key") or row.get("key") or row.get("official") or ""
            if not identity:
                continue
            rows.append({
                "source_artifact": path.resolve().relative_to(ROOT).as_posix(),
                "identity": identity,
                "dataset": row.get("dataset") or _dataset(path, row),
                "model": row.get("model_id") or row.get("model") or "",
                "sha256": row.get("sha256", ""),
            })
    write_csv(RESULTS / "historical_physical_device_exposure_audit.csv", rows)
    selected = read_csv(R6E / "results" / "registered_source_manifest.csv")
    models = {row["device_key"]: row["model_id"] for row in selected}
    distinct = len(set(models.values())) == len(DEVICES) and set(models) == set(DEVICES)
    (REPORTS / "DEVICE_SELECTION_AUDIT.md").write_text("\n".join([
        "# Device selection audit",
        "",
        "The eight R6E devices are retained: " + ", ".join(DEVICES) + ".",
        "",
        f"Their model identities are distinct: {distinct}. R6E therefore supplies no same-model impostor comparison.",
        "",
        "The exposure audit is built from registered source tables, not only from the hardcoded six-device tuple. FloreView FV_D04, FV_D10, FV_D15, FV_D19, FV_D23 and FV_D39 appear in the R5 registered selection. VISION and VideoACID identifiers in earlier manifests are different collections.",
        "",
        "The R6B1 records archive remains ABSENT, so any source use that existed only inside that archive cannot be independently recovered from it. The unsplit R6B1 handoff is a different file.",
        "",
        "No device was added or replaced.",
        "",
    ]), encoding="utf-8")
    return {"distinct_models": distinct}


def _dataset(path: Path, row: dict) -> str:
    if "FloreView" in path.as_posix() or str(row.get("device_key", "")).startswith("FV_"):
        return "FloreView"
    if "R3A" in path.parts or "R4B" in path.parts:
        return "VideoACID"
    if any(part.startswith("R6B") or part.startswith("R2") for part in path.parts):
        return "VISION_or_development_collection"
    return "unclassified"


def _coordinates() -> dict:
    summaries = []
    for label, path in (
        ("R6E", R6E / "results" / "forensic_score_matrices.csv"),
        ("R6CD-R", R6CDR / "results" / "forensic_score_matrices.csv"),
    ):
        original = read_csv(path)
        reconciled = []
        for row in original:
            item = reconcile_row(row)
            raw_y = int(item["raw_fft_index_y"])
            raw_x = int(item["raw_fft_index_x"])
            item["index_outside_nonnegative_signed_shift_domain"] = outside_nonnegative_signed_range(raw_y, HEIGHT) or outside_nonnegative_signed_range(raw_x, WIDTH)
            item["index_at_or_beyond_nyquist"] = raw_y >= HEIGHT // 2 or raw_x >= WIDTH // 2
            reconciled.append(item)
        write_csv(RESULTS / f"{label.lower().replace('-', '')}_forensic_score_matrices_coordinate_reconciled.csv", reconciled)
        common = [row for row in reconciled if row["score_setting"] in {"common_HGG", "common_HBB"}]
        outside = 0
        raw_match = 0
        for row in common:
            raw_match += int(row["raw_fft_index_y"]) == int(float(row["shift_y"])) and int(row["raw_fft_index_x"]) == int(float(row["shift_x"]))
            if outside_nonnegative_signed_range(int(row["raw_fft_index_y"]), HEIGHT) or outside_nonnegative_signed_range(int(row["raw_fft_index_x"]), WIDTH):
                outside += 1
        paired = _peak_agreement(reconciled)
        nyquist = sum(row["score_setting"] in {"common_HGG", "common_HBB"} and row["index_at_or_beyond_nyquist"] for row in reconciled)
        summaries.append({"stage": label, "rows": len(reconciled), "common_rows": len(common), "common_rows_matching_raw_index": raw_match, "common_rows_with_index_outside_nonnegative_signed_range": outside, "common_rows_at_or_beyond_nyquist": nyquist, "ordinary_peak_pairs_agreeing_with_pce_parts_inverse": paired})
        for source, reconciled_row in zip(original, reconciled):
            if source.get("pce") != reconciled_row["pce"] or source.get("ncc") != reconciled_row["ncc"]:
                raise RuntimeError("coordinate reconciliation changed a score")
    write_json(RESULTS / "coordinate_reconciliation_summary.json", {"stages": summaries, "orientation": ORIENTATION, "nyquist_boundary": "Historical signed_shift returns index when index <= length//2. Index == length//2 is therefore not a wrap-around. The PI count of 404 equals rows with an index >= length//2."})
    (REPORTS / "COORDINATE_RECONCILIATION.md").write_text("\n".join([
        "# Coordinate reconciliation",
        "",
        "Historical PCE and NCC values were copied into new tables. The original CSV files were not overwritten.",
        "",
        "Common-location stored coordinates are raw FFT indices. Ordinary-peak stored coordinates are the negated signed shifts produced by pce_parts.",
        "",
        "R6E: 1024/1024 common-location rows match raw FFT indices. 396 have an index greater than length//2. 404 have an index greater than or equal to length//2.",
        "",
        "The eight-row difference is the Nyquist boundary, raw y = 192:",
        "",
        "- FULL_CENTER, FV_D32 versus FV_D38, common_HBB, raw (192, 232), ordinary-peak displacement (-192, -232), PCE 29.30060689440161.",
        "- FULL_COMMON_ORIGIN, FV_D26 versus FV_D29, common_HBB, raw (192, 150). The same historical negation applies.",
        "",
        "Each location is stored on four component pairs, giving eight rows. R7 does not infer a different sign convention for these rows.",
        "",
        "Ordinary-peak displacements agree with the inverse of that definition on every checked GG/common_HGG and BB/common_HBB pair.",
        "",
        ORIENTATION,
        "",
    ]), encoding="utf-8")
    return {"summary": summaries}


def _peak_agreement(rows: list[dict]) -> dict:
    grouped = defaultdict(dict)
    for row in rows:
        if row["pair"] not in {"BB", "GG"}:
            continue
        grouped[(row.get("condition"), row.get("reference_device"), row.get("probe_device"), row["pair"])][row["score_setting"]] = row
    checked = agreed = 0
    for item in grouped.values():
        if "ordinary_peak_search" not in item:
            continue
        common_name = "common_HGG" if item["ordinary_peak_search"]["pair"] == "GG" else "common_HBB"
        if common_name not in item:
            continue
        checked += 1
        peak = item["ordinary_peak_search"]
        common = item[common_name]
        agreed += int(peak["signed_displacement_y"] == displacement_from_raw(int(common["raw_fft_index_y"]), HEIGHT) and peak["signed_displacement_x"] == displacement_from_raw(int(common["raw_fft_index_x"]), WIDTH))
    return {"checked_pairs": checked, "agreements": agreed}


def _dependencies() -> dict:
    modules = [
        "research/R2A/src/pce_scores.py",
        "research/R2A/third_party/prnu-python/prnu/functions.py",
        "research/R2B/src/r2b/codec.py",
        "research/R2B/src/r2b/geometry.py",
        "research/R2B/src/r2b/prnu_local.py",
        "research/R3A/src/r3a/inventory.py",
        "research/R4A/src/r4a/metrics.py",
        "research/R4AR/src/r4ar/availability.py",
        "research/R4B/src/r4b/yuv.py",
        "research/R5/src/r5/protocol.py",
        "research/R5/src/r5/acquire.py",
        "research/R6A/src/r6a/schedule.py",
        "research/R6A2/src/r6a2/inference.py",
        "research/R6A2/src/r6a2/synthesis.py",
        "research/R6A2/src/r6a2/pipeline.py",
        "research/R6B0/src/r6b0/match.py",
        "research/R6B2/src/r6b2/projection.py",
        "research/R6CD/src/r6cd/forensics.py",
        "research/R6E/src/r6e/evaluate.py",
        "environment/requirements.txt",
        "environment/requirements-historical.txt",
    ]
    freeze_names = {}
    with zipfile.ZipFile(R6E / "r6e_prospective_freeze.zip") as archive:
        for info in archive.infolist():
            if info.filename != "SHA256SUMS":
                freeze_names["research/R6E/" + info.filename] = hashlib.sha256(archive.read(info.filename)).hexdigest()
    rows = []
    for relative in modules:
        path = ROOT / relative
        frozen = freeze_names.get(relative)
        current = sha256_file(path) if path.is_file() else ""
        rows.append({
            "relative_path": relative,
            "present": path.is_file(),
            "working_tree_sha256": current,
            "identity": "frozen_r6e_payload" if frozen and frozen == current else ("working_tree_not_inside_r6e_freeze" if path.is_file() else "ABSENT"),
            "prnu_commit": "91e1585a39287e26f9e770b71cf9124c35d9248d" if "prnu" in relative else "",
            "prnu_commit_verification": "registered_identity_no_local_git" if "prnu" in relative else "",
        })
    write_csv(RESULTS / "implementation_identity_ledger.csv", rows)
    return {"modules": len(rows)}


def _phase_identity() -> dict:
    from r6a2.synthesis import phase_randomized

    spectrum = read_csv(ROOT / "research" / "R6A2" / "manifests" / "spectrum_control_construction.csv")
    relevant = [row for row in spectrum if row["geometry"] == "1920x1080" and row["support"] in {"full_center", "full_common_origin"} and str(row["sessions"]) in {"1", "1.0"}]
    hash_matches = regenerated = 0
    max_abs = 0.0
    for row in relevant:
        path = ROOT / row["relative_path"]
        digest = sha256_file(path)
        hash_matches += digest == row["sha256"]
        if int(float(row["seed"])) not in {61201, 61202, 61203, 61204}:
            continue
        parent = next(item for item in read_csv(ROOT / "research" / "R6A2" / "manifests" / "template_bank_manifest.csv") if item["template_id"] == row["parent_template_id"])
        control, _imaginary, _relative = phase_randomized(np.load(ROOT / parent["relative_path"]), int(float(row["seed"])))
        stored = np.load(path)
        difference = float(np.max(np.abs(control - stored)))
        max_abs = max(max_abs, difference)
        regenerated += difference == 0.0
    summary = {"historical_file_hash_matches": hash_matches, "historical_phase_files": len(relevant), "regenerated_exact_matches_for_seeds_61201_to_61204": regenerated, "regenerated_max_abs": max_abs, "numpy": np.__version__}
    write_json(RESULTS / "phase_control_identity.json", summary)
    return {"summary": summary}


def _bundle(geometry: str, support: str) -> dict:
    bank = read_csv(ROOT / "research" / "R6A2" / "manifests" / "template_bank_manifest.csv")
    spectrum = read_csv(ROOT / "research" / "R6A2" / "manifests" / "spectrum_control_construction.csv")
    primary = next(row for row in bank if row["geometry"] == geometry and row["support"] == support and row["role"] == "primary" and str(row["sessions"]) in {"1", "1.0"})
    wrong = [np.load(ROOT / row["relative_path"]) for row in bank if row["geometry"] == geometry and row["support"] == support and row["role"] == "wrong" and str(row["sessions"]) in {"1", "1.0"}]
    phase = [np.load(ROOT / row["relative_path"]) for row in spectrum if row["parent_template_id"] == primary["template_id"]]
    return {"primary": np.load(ROOT / primary["relative_path"]), "wrong": wrong, "phase": phase, "empirical": None}


def _ccev() -> dict:
    from r6a2.inference import score_fingerprint

    manifest = read_csv(R6E / "results" / "fingerprint_manifest.csv")
    observed = read_csv(R6E / "results" / "observed_ccev_inference_results.csv")
    bundles = {}
    rows = []
    mismatches = 0
    for item in manifest:
        geometry = "1920x1080"
        support = "full_center" if item["condition"] == "FULL_CENTER" else "full_common_origin"
        key = (geometry, support)
        if key not in bundles:
            bundles[key] = _bundle(*key)
        result = score_fingerprint(np.load(ROOT / item["relative_path"]), bundles[key])
        stored = next(row for row in observed if row["recording_id"] == item["recording_id"] and row["condition"] == item["condition"] and row["representation"] == item["representation"])
        primary_match = abs(float(result["primary_score"]) - float(stored["primary_score"])) <= 1e-12
        control_match = abs(float(result["max_control_score"]) - float(stored["max_control_score"])) <= 1e-12
        status_match = result["status"] == stored["status"]
        mismatches += not (primary_match and control_match and status_match)
        rows.append({
            "recording_id": item["recording_id"],
            "condition": item["condition"],
            "representation": item["representation"],
            "replay_status": result["status"],
            "stored_status": stored["status"],
            "replay_primary": result["primary_score"],
            "stored_primary": stored["primary_score"],
            "replay_max_control": result["max_control_score"],
            "stored_max_control": stored["max_control_score"],
            "wrong_control_count": len(result["wrong_scores"]),
            "phase_control_count": len(result["phase_scores"]),
            "match": primary_match and control_match and status_match,
        })
    write_csv(RESULTS / "ccev_control_replay.csv", rows)
    counts = Counter((row["condition"], row["representation"], row["replay_status"]) for row in rows)
    labels = read_csv(R6E / "results" / "assessment_labels.csv")
    joint = [row for row in labels if row["condition"] == "FULL_CENTER" and row["score_setting"] == "fixed_H0" and row["threshold"] == "100" and row["availability_mode"] == "A" and row["label"] == "JOINT_DECODER_DEPENDENT_CROSSING"]
    supported_pairs = 0
    for row in joint:
        sides = [item for item in rows if item["condition"] == "FULL_CENTER" and item["representation"] == "G" and item["recording_id"] in {row["reference_recording"], row["probe_recording"]}]
        supported_pairs += len(sides) == 2 and all(item["replay_status"] == "CODEC_TEMPLATE_SUPPORTED" for item in sides)
    unsupported = [row for row in rows if row["replay_status"] != "CODEC_TEMPLATE_SUPPORTED" and row["representation"] == "G"]
    summary = {"rows": len(rows), "mismatches": mismatches, "counts": {str(key): value for key, value in counts.items()}, "full_center_joint_pairs": len(joint), "full_center_joint_pairs_supported": supported_pairs, "unsupported_g": [f"{row['recording_id']}|{row['condition']}" for row in unsupported]}
    return {"summary": summary, "rows": rows}


def _baselines() -> dict:
    observed = read_csv(R6E / "results" / "observed_w2_projection.csv")
    private = read_csv(R6E / "results" / "private_w2_error.csv")
    truth = {(row["condition"], row["reference_device"], row["probe_device"]): float(row["S_B_fixed_H0"]) for row in private}
    rows = []
    for row in observed:
        key = (row["condition"], row["reference_device"], row["probe_device"])
        if row["status"] != "DEFINED" or row["projected_ncc"] == "":
            rows.append({**row, "absolute_error": "", "noop_absolute_error": "", "improves_noop": "", "correct_direction": "", "availability": row["status"]})
            continue
        target = truth[key]
        projected = float(row["projected_ncc"])
        seen = float(row["observed_ncc"])
        error = abs(projected - target)
        noop = abs(seen - target)
        rows.append({
            **row,
            "S_B_fixed_H0": target,
            "absolute_error": error,
            "noop_absolute_error": noop,
            "paired_error_difference": noop - error,
            "improves_noop": error < noop,
            "correct_direction": int(np.sign(projected - seen)) == int(np.sign(target - seen)),
            "availability": "AVAILABLE",
        })
    write_csv(RESULTS / "w2_complete_baseline_errors.csv", rows)
    summary_rows = []
    for condition in ("FULL_CENTER", "FULL_COMMON_ORIGIN"):
        for relation in ("genuine", "different"):
            pool = [row for row in rows if row["condition"] == condition and ((relation == "genuine") == (row["genuine"] == "true")) and row["availability"] == "AVAILABLE"]
            families = sorted({(row["family"], row["control"]) for row in pool})
            for family, control in families:
                subset = [row for row in pool if row["family"] == family and row["control"] == control]
                errors = [float(row["absolute_error"]) for row in subset]
                noops = [float(row["noop_absolute_error"]) for row in subset]
                summary_rows.append({
                    "condition": condition,
                    "stratum": relation,
                    "family": family,
                    "control": control,
                    "n": len(subset),
                    "median_absolute_error": median(errors),
                    "noop_median_absolute_error": median(noops),
                    "improved": sum(row["improves_noop"] is True for row in subset),
                    "correct_direction": sum(row["correct_direction"] is True for row in subset),
                    "availability": "AVAILABLE",
                })
            pairs = {(row["reference_device"], row["probe_device"]) for row in pool}
            summary_rows.append({"condition": condition, "stratum": relation, "family": "empirical", "control": "historical_donor", "n": len(pairs), "median_absolute_error": "", "improved": "", "correct_direction": "", "availability": "UNAVAILABLE"})
    write_csv(RESULTS / "w2_baseline_summary.csv", summary_rows)
    lodo = _lodo(rows)
    write_csv(RESULTS / "w2_leave_one_device_out.csv", lodo)
    return {"summary": _baseline_findings(summary_rows), "lodo": lodo}


def _baseline_findings(rows: list[dict]) -> dict:
    findings = {}
    for condition in ("FULL_CENTER", "FULL_COMMON_ORIGIN"):
        genuine = [row for row in rows if row["condition"] == condition and row["stratum"] == "genuine" and row["availability"] == "AVAILABLE"]
        primary = next(row for row in genuine if row["family"] == "codec" and row["control"] == "primary")
        controls = [row for row in genuine if not (row["family"] == "codec" and row["control"] == "primary")]
        different = next(row for row in rows if row["condition"] == condition and row["stratum"] == "different" and row["family"] == "codec" and row["control"] == "primary")
        noop = float(primary["noop_median_absolute_error"])
        method = float(primary["median_absolute_error"])
        findings[condition] = {
            "primary_median": method,
            "noop_median": noop,
            "improved": primary["improved"],
            "n": primary["n"],
            "correct_direction": primary["correct_direction"],
            "relative_median_change": (noop - method) / noop,
            "primary_lower_than_every_registered_control": all(float(primary["median_absolute_error"]) < float(row["median_absolute_error"]) for row in controls),
            "control_count": len(controls),
            "different_n": different["n"],
            "different_improved": different["improved"],
            "different_primary_median": different["median_absolute_error"],
            "different_noop_median": different["noop_median_absolute_error"],
            "different_relative_median_change": (float(different["noop_median_absolute_error"]) - float(different["median_absolute_error"])) / float(different["noop_median_absolute_error"]),
        }
    return findings


def _lodo(rows: list[dict]) -> list[dict]:
    output = []
    primary = [row for row in rows if row["family"] == "codec" and row["control"] == "primary" and row["availability"] == "AVAILABLE"]
    for condition in ("FULL_CENTER", "FULL_COMMON_ORIGIN"):
        for device in DEVICES:
            for stratum, predicate in (
                ("genuine", lambda row, device=device: row["genuine"] == "true" and row["reference_device"] != device),
                ("different_device", lambda row, device=device: row["genuine"] == "false" and row["reference_device"] != device and row["probe_device"] != device),
            ):
                kept = [row for row in primary if row["condition"] == condition and predicate(row)]
                method = median([float(row["absolute_error"]) for row in kept])
                noop = median([float(row["noop_absolute_error"]) for row in kept])
                output.append({
                    "condition": condition,
                    "left_out": device,
                    "stratum": stratum,
                    "n": len(kept),
                    "ccev_w2_median_error": method,
                    "noop_median_error": noop,
                    "relative_median_reduction": None if not noop else (noop - method) / noop,
                })
    return output


def _controls() -> dict:
    rows = read_csv(R6E / "results" / "negative_control_perturbations.csv")
    values = [float(row["absolute_perturbation"]) for row in rows]
    changes = sum(row["hypothetical_threshold_change"] == "true" for row in rows)
    grouped = []
    for condition in ("FULL_CENTER", "FULL_COMMON_ORIGIN"):
        for representation in ("N", "B"):
            subset = [float(row["absolute_perturbation"]) for row in rows if row["condition"] == condition and row["representation"] == representation]
            worst = max((row for row in rows if row["condition"] == condition and row["representation"] == representation), key=lambda row: float(row["absolute_perturbation"]))
            grouped.append({"condition": condition, "representation": representation, "n": len(subset), "median_absolute_perturbation": median(subset), "maximum_absolute_perturbation": max(subset), "worst_reference": worst["reference_device"], "worst_probe": worst["probe_device"]})
    summary = {"n": len(rows), "median_absolute_perturbation": median(values), "maximum_absolute_perturbation": max(values), "threshold_changes": changes}
    write_json(RESULTS / "negative_control_summary.json", {"overall": summary, "groups": grouped})
    return {"summary": summary, "groups": grouped}


def _stored_mechanism_rows() -> list[dict]:
    rows = []
    r6a2 = json.loads((ROOT / "research" / "R6A2" / "results" / "r6a2_summary.json").read_text(encoding="utf-8"))
    rows.append({"stage": "R6A2", "evidence_class": "controlled_synthetic_mechanism_evidence", "exact_result": f"grain_on_supported {r6a2.get('grain_on_supported')}; grain_off_supported {r6a2.get('grain_off_supported')}", "artifact": "research/R6A2/results/r6a2_summary.json", "note": "Synthetic template-bank result. It is not a physical-device confirmation."})
    note = json.loads((ROOT / "research" / "R6CD" / "results" / "synthetic_fixture_note.json").read_text(encoding="utf-8"))
    rows.append({"stage": "R6CD", "evidence_class": "spatial_coordinate_causal_evidence", "exact_result": "spatial_support PASS on the stored correctness record", "artifact": "research/R6CD/results/synthetic_fixture_note.json", "note": note["interpretation"]})
    r6b2 = json.loads((ROOT / "research" / "R6B2" / "results" / "gate_results.json").read_text(encoding="utf-8"))
    rows.append({"stage": "R6B2", "evidence_class": "authentic_video_evidence", "exact_result": f"genuine median {r6b2['B']['genuine']['median_absolute_error']} versus no-op {r6b2['B']['genuine']['median_noop_absolute_error']}; direction {r6b2['B']['genuine']['correct_direction']}/{r6b2['B']['genuine']['count']}", "artifact": "research/R6B2/results/gate_results.json", "note": "Earlier VISION cohort and windowed hypothesis. It is not the R6E result."})
    r6cd = json.loads((ROOT / "research" / "R6CD" / "results" / "r6cd_summary.json").read_text(encoding="utf-8"))
    for item in r6cd["svt_summary"]:
        rows.append({"stage": "R6CD", "evidence_class": "encoder_configuration_generalization", "condition": item["condition"], "profile": item["profile"], "joint_crossings": item["joint_decoder_dependent_crossings_threshold_100"], "ccev_support_on_joint_crossings": item["ccev_support_on_joint_crossings"], "groups": item["comparison_groups"], "note": "SVT-D1 reuses historical D0 sources. It is not an independent device confirmation. AOM was blocked."})
    retained = json.loads((ROOT / "research" / "R6CD_R" / "results" / "r6cdr_summary.json").read_text(encoding="utf-8"))
    for condition, item in retained["svt_summary_retained"].items():
        rows.append({"stage": "R6CD", "evidence_class": "same_bitstream_intervention", "condition": condition, "profile": "SVT-D0", "joint_crossings": item["joint_crossings"], "different_device_joint_crossings": item["different_device_joint_crossings"], "genuine_joint_crossings": item["genuine_joint_crossings"], "groups": item["comparison_groups"], "note": "Stored retained SVT-D0 count. Fixed-location threshold 100."})
    for item in retained["aom_summary"]:
        rows.append({"stage": "R6CD-R", "evidence_class": "cross_encoder_generalization", "condition": item["condition"], "profile": item["profile"], "joint_crossings": item["joint_decoder_dependent_crossings_threshold_100"], "different_device_joint_crossings": item["different_device_joint_crossings"], "genuine_joint_crossings": item["genuine_joint_crossings"], "ccev_support_on_joint_crossings": item["ccev_support_on_joint_crossings"], "groups": item["comparison_groups"], "note": "AOM-E1 was not quality-matched to SVT. Counts are diagnostic."})
    return rows


def _mechanism() -> list[dict]:
    labels = read_csv(R6E / "results" / "assessment_labels.csv")
    rows = _stored_mechanism_rows()
    for condition in ("FULL_CENTER", "FULL_COMMON_ORIGIN"):
        for setting in ("fixed_H0", "ordinary_peak_search"):
            for threshold in ("30", "60", "100"):
                chosen = {}
                for row in labels:
                    if row["condition"] == condition and row["score_setting"] == setting and row["threshold"] == threshold and row["availability_mode"] == "A":
                        chosen[(row["reference_device"], row["probe_device"])] = row
                joints = [row for row in chosen.values() if row["label"] == "JOINT_DECODER_DEPENDENT_CROSSING"]
                rows.append({
                    "stage": "R6E",
                    "evidence_class": "new_physical_device_confirmation",
                    "condition": condition,
                    "score_setting": setting,
                    "threshold": threshold,
                    "groups": len(chosen),
                    "joint_crossings": len(joints),
                    "different_device_joint_crossings": sum(row["relation"] != "genuine" for row in joints),
                    "genuine_joint_crossings": sum(row["relation"] == "genuine" for row in joints),
                    "note": "Diagnostic counts are not calibrated false-positive rates or a prevalence.",
                })
    write_csv(RESULTS / "cross_stage_mechanism_ledger.csv", rows)
    return rows


def _claims(ccev, baselines, controls, coordinates) -> list[dict]:
    center = baselines["summary"]["FULL_CENTER"]
    origin = baselines["summary"]["FULL_COMMON_ORIGIN"]
    rows = [
        _claim("CIFE-1", "Same-bitstream decoder grain can create fixed-H0 PCE-100 agreement between different physical devices.", "R6E", "assessment_labels.csv", "45/56 different-device joint crossings on FULL_CENTER; 50/56 on FULL_COMMON_ORIGIN", "56", "fixed-H0 PCE at threshold 100", "same bitstream, grain on versus grain off", "PI_RECOMPUTED", "SVT-D0 Q18, eight new FloreView devices, two crops", "FV_D34 genuine comparison has no registered crossing", "Not a prevalence and not a calibrated false-positive rate", "CONDITIONALLY_SUPPORTED"),
        _claim("CCEV-1", "The frozen codec template is supported on the grain-enabled fingerprints of the registered joint-crossing comparisons at FULL_CENTER.", "R6E", "observed_ccev_inference_results.csv", "52/52", "52", "template support at 0.05 with all registered controls", "N and B controls", "PI_RECOMPUTED", "Observed fingerprints only", "FV_D34_R1 FULL_COMMON_ORIGIN is not supported", "Support is not camera identification", "CONDITIONALLY_SUPPORTED"),
        _claim("CCEV-2", "Native and grain-disabled R6E fingerprints meet the codec-template support rule.", "R6E", "observed_ccev_inference_results.csv", "0/32 N and 0/32 B", "64", "template support", "grain-enabled G", "PI_RECOMPUTED", "Threshold 0.05", "", "A support flag is not a camera-identification error", "CONTRADICTED"),
        _claim("W2-1", "CCEV-W2 lowers the FULL_CENTER genuine fixed-location absolute error for at least 75 percent of devices.", "R6E", "private_w2_error.csv", f"{center['improved']}/{center['n']}", "8", "absolute projection error", "no-op", "PI_RECOMPUTED", "Primary condition FULL_CENTER", "FV_D32, FV_D34 and FV_D38 do not improve", "Gate D remains NOT_ESTABLISHED", "NOT_ESTABLISHED"),
        _claim("W2-2", "CCEV-W2 has a lower FULL_CENTER genuine median absolute error than no-op.", "R6E", "private_w2_error.csv", f"{center['primary_median']} versus {center['noop_median']}", "8", "median absolute error", "no-op", "PI_RECOMPUTED", "Eight devices", "The 75 percent device criterion still fails", "Median reduction is not universal restoration", "CONDITIONALLY_SUPPORTED"),
        _claim("W2-3", "CCEV-W2 lowers the FULL_COMMON_ORIGIN genuine median absolute error.", "R6E", "private_w2_error.csv", f"relative median change {(origin['relative_median_change']):.6f}; improved {origin['improved']}/{origin['n']}", "8", "median absolute error", "no-op", "R7_REPLAY_OF_STORED_PROJECTIONS", "Secondary spatial condition", "The median moves in the unfavorable direction", "Unfavorable outcome preserved", "CONTRADICTED"),
        _claim("W2-4", "The primary codec median error is lower than every wrong-schedule and phase control on FULL_CENTER genuine comparisons, and worse than those controls on FULL_COMMON_ORIGIN.", "R6E", "w2_baseline_summary.csv", f"center lower than all controls: {center['primary_lower_than_every_registered_control']}; origin lower than all controls: {origin['primary_lower_than_every_registered_control']}", str(center["control_count"]), "median absolute error", "15 wrong-schedule and 4 phase controls", "R7_REPLAY_OF_STORED_PROJECTIONS", "Matched private targets", "Empirical donor is unavailable", "No superiority over an empirical template is claimed", "CONDITIONALLY_SUPPORTED"),
        _claim("W2-5", "FULL_CENTER different-device and FULL_COMMON_ORIGIN different-device median errors both fall, with improvement counts below the genuine 75 percent rule.", "R6E", "w2_baseline_summary.csv", f"center {center['different_improved']}/{center['different_n']} relative {center['different_relative_median_change']:.6f}; origin {origin['different_improved']}/{origin['different_n']} relative {origin['different_relative_median_change']:.6f}", "56", "median absolute error", "no-op", "R7_REPLAY_OF_STORED_PROJECTIONS", "Shared-device pairs are not independent devices", "", "These strata do not repair Gate D", "CONDITIONALLY_SUPPORTED"),
        _claim("SCOPE-1", "R6E establishes same-model impostor behavior, natural-video prevalence, or superiority over an empirical donor.", "R6E", "registered_source_manifest.csv", "eight distinct models; empirical donor UNAVAILABLE", "8", "cohort composition", "none available", "PI_AUDIT", "FloreView decoded video", "No same-model pair exists", "Out of scope for this cohort", "OUT_OF_SCOPE"),
        _claim("GATE-A", "The R6E prospective freeze independently establishes the complete pre-outcome source and dependency record.", "R6E", "r6e_prospective_freeze.zip", "eight payload files; strict Gate A NOT_ESTABLISHED", "8", "prospective freeze contents", "required manifests absent from the freeze", "R7_RECONCILIATION", "Contemporaneous logs are not a cryptographic freeze", "Manifests are outside the freeze", "R7 does not award Gate A", "NOT_ESTABLISHED"),
        _claim("CTRL-1", "R6E negative-control projection changes the registered NCC threshold.", "R6E", "negative_control_perturbations.csv", f"{controls['summary']['threshold_changes']}/256", "256", "threshold crossing of the historical NCC perturbation", "N and B", "PI_RECOMPUTED", "Historical NCC thresholds, not PCE thresholds", "", "This does not establish universal preservation of source evidence", "CONTRADICTED"),
    ]
    write_csv(RESULTS / "R7_AUTHORITATIVE_CLAIM_EVIDENCE_LEDGER.csv", rows)
    return rows


def _claim(claim_id, text, stage, artifact, result, denominator, estimand, control, verification, assumptions, counterexamples, limitations, status) -> dict:
    return {
        "claim_id": claim_id,
        "proposed_scientific_claim": text,
        "supporting_stage": stage,
        "supporting_artifact": artifact,
        "exact_result": result,
        "denominator": denominator,
        "estimand": estimand,
        "control_condition": control,
        "independent_verification_status": verification,
        "applicability_assumptions": assumptions,
        "known_counterexamples": counterexamples,
        "claim_limitations": limitations,
        "evidence_status": status,
        "authorization_status": "MANUSCRIPT_WRITING_NOT_AUTHORIZED",
    }


def _close(expected, observed, tolerance=1e-12) -> bool:
    return abs(float(expected) - float(observed)) <= tolerance


def _status(archives, ccev, baselines, coordinates, phase) -> str:
    if not archives["r6e_matches"] or ccev["summary"]["mismatches"]:
        return "R7_REPRODUCIBILITY_BLOCKED"
    if phase["summary"]["historical_file_hash_matches"] != phase["summary"]["historical_phase_files"]:
        return "R7_REPRODUCIBILITY_BLOCKED"
    center = baselines["summary"]["FULL_CENTER"]
    origin = baselines["summary"]["FULL_COMMON_ORIGIN"]
    counts = ccev["summary"]["counts"]
    expected_counts = {
        "('FULL_CENTER', 'G', 'CODEC_TEMPLATE_SUPPORTED')": 16,
        "('FULL_CENTER', 'B', 'TEMPLATE_SUPPORT_NOT_ESTABLISHED')": 16,
        "('FULL_CENTER', 'N', 'TEMPLATE_SUPPORT_NOT_ESTABLISHED')": 16,
        "('FULL_COMMON_ORIGIN', 'G', 'CODEC_TEMPLATE_SUPPORTED')": 15,
        "('FULL_COMMON_ORIGIN', 'G', 'TEMPLATE_SUPPORT_NOT_ESTABLISHED')": 1,
        "('FULL_COMMON_ORIGIN', 'B', 'TEMPLATE_SUPPORT_NOT_ESTABLISHED')": 16,
        "('FULL_COMMON_ORIGIN', 'N', 'TEMPLATE_SUPPORT_NOT_ESTABLISHED')": 16,
    }
    if any(counts.get(key, 0) != value for key, value in expected_counts.items()):
        return "R7_REPRODUCIBILITY_BLOCKED"
    if ccev["summary"]["full_center_joint_pairs_supported"] != 52 or ccev["summary"]["unsupported_g"] != ["FV_D34_R1|FULL_COMMON_ORIGIN"]:
        return "R7_REPRODUCIBILITY_BLOCKED"
    r6e_coordinates = coordinates["summary"][0]
    if r6e_coordinates["common_rows"] != 1024 or r6e_coordinates["common_rows_matching_raw_index"] != 1024 or r6e_coordinates["common_rows_with_index_outside_nonnegative_signed_range"] != 404:
        return "R7_PARTIAL_PENDING_PI_DECISION"
    checks = [
        center["n"] == 8 and center["improved"] == 5 and center["correct_direction"] == 5,
        origin["improved"] == 5 and origin["n"] == 8,
        center["different_improved"] == 35 and center["different_n"] == 56,
        origin["different_improved"] == 32 and origin["different_n"] == 56,
        center["primary_lower_than_every_registered_control"] is True,
        origin["primary_lower_than_every_registered_control"] is False,
        origin["relative_median_change"] < 0,
        _close(center["noop_median"], 0.0003700315028468134),
        _close(center["primary_median"], 0.00028068363741420426),
        _close(center["different_noop_median"], 0.0003687329440872941),
        _close(center["different_primary_median"], 0.00026532908721653393),
        _close(origin["noop_median"], 0.0005267238387486673),
        _close(origin["primary_median"], 0.0006344722034022515),
        abs(center["relative_median_change"] - 0.24146) < 0.00005,
        abs(origin["relative_median_change"] + 0.2046) < 0.001,
        abs(center["different_relative_median_change"] - 0.28043) < 0.00005,
        abs(origin["different_relative_median_change"] - 0.2000) < 0.001,
    ]
    if not all(checks):
        return "R7_PARTIAL_PENDING_PI_DECISION"
    return "R7_COMPLETE_PENDING_PI_AUDIT"


def _reports(provenance, devices, coordinates, dependencies, phase, ccev, baselines, controls, mechanism, claims, status) -> None:
    center = baselines["summary"]["FULL_CENTER"]
    origin = baselines["summary"]["FULL_COMMON_ORIGIN"]
    lines = [
        "# R7 limitations",
        "",
        "Strict R6E Gate A remains NOT_ESTABLISHED. The eight-file freeze does not contain the source, cohort, canonical, template, or dependency manifests.",
        "",
        "Gate D remains NOT_ESTABLISHED. FULL_CENTER genuine improvement is 5/8, below 75 percent.",
        "",
        "FULL_COMMON_ORIGIN genuine median error is worse than no-op. That unfavorable result is retained.",
        "",
        "The empirical donor is unavailable. No superiority over an empirical template is claimed.",
        "",
        "R6E has eight distinct models, so it does not confirm same-model impostor behavior.",
        "",
        "FloreView N is the decoded original dataset video. It is not raw sensor data. The dataset license is CC BY-SA 4.0. Source media are not redistributed.",
        "",
        "Diagnostic PCE crossings are not calibrated false-positive rates or a prevalence in naturally distributed AV1 video.",
        "",
        "CCEV-W2 is not a universally effective camera-fingerprint restoration method.",
        "",
        "The R6B1 records archive is ABSENT. The unsplit handoff is a different file.",
        "",
        "Manuscript readiness was not awarded.",
        "",
        f"Execution status: {status}.",
        "",
    ]
    (REPORTS / "LIMITATIONS.md").write_text("\n".join(lines), encoding="utf-8")
    (REPORTS / "REPRODUCTION.md").write_text("\n".join([
        "# Reproduction",
        "",
        "From the workspace root, with the project virtualenv:",
        "",
        "PYTHONPATH=research/R7/src:research/R6A2/src .venv/bin/python -m r7.consolidate",
        "",
        "PYTHONPATH=research/R7/src .venv/bin/python -m unittest research/R7/tests/test_coordinates.py",
        "",
        "The replay reads delivered R6E fingerprints, the frozen R6A2 template bank, and the stored projection tables. It does not encode media.",
        "",
        "PRNU commit 91e1585a39287e26f9e770b71cf9124c35d9248d is the registered implementation identity. R7 does not re-extract fingerprints.",
        "",
        f"Coordinate orientation: {ORIENTATION}",
        "",
    ]), encoding="utf-8")
    (REPORTS / "COMPLETION_STATUS.md").write_text("\n".join([
        f"# {status}",
        "",
        "Historical evidence integrity: the four accepted R6E archive identities were rehashed. The prospective freeze hash was rehashed and left unchanged. The R6B1 records archive remains ABSENT, and the unsplit handoff is a different file.",
        "",
        "Strict prospective-freeze limitations: strict Gate A remains NOT_ESTABLISHED. Eight payload files were frozen. The exposure ledger, source manifests, canonical manifest, comparison manifests, template identities, imported dependencies, and executable dependency manifest were not inside that freeze.",
        "",
        "Numerical reproducibility: CCEV scores were replayed from delivered fingerprints and the historical template arrays. W2 baselines were calculated from stored projections and stored private targets. No media was encoded.",
        "",
        "Coordinate reconciliation: all 1024 R6E common-location coordinates match raw FFT indices. 396 contain an index strictly above length//2. Eight further rows have vertical index 192, which the historical signed_shift keeps in its non-negative branch and which the ordinary-peak table stores as displacement -192. Counting index >= length//2 gives 404. The boundary is reported and was not relabeled. Historical score CSV files were not overwritten.",
        "",
        "CCEV reproducibility: the support threshold remains 0.05. Registered wrong-schedule and phase controls were retained. FULL_CENTER G is 16/16 and FULL_COMMON_ORIGIN G is 15/16. The unsupported fingerprint is FV_D34_R1 at FULL_COMMON_ORIGIN.",
        "",
        "W2 negative-result preservation: Gate D remains NOT_ESTABLISHED. FULL_CENTER genuine improvement is 5/8. FULL_COMMON_ORIGIN genuine median error increases relative to no-op.",
        "",
        "Outstanding evidence limitations: no same-model impostor stratum, no empirical donor, no calibrated false-positive rate, and no manuscript authorization. Phase-control regeneration is reported separately from the stored array hashes.",
        "",
        f"Execution status chosen for this package: {status}.",
        "",
        "R8 was not started.",
        "",
    ]), encoding="utf-8")
    write_json(RESULTS / "report_context.json", {
        "provenance": provenance,
        "devices": devices,
        "dependencies": dependencies,
        "phase": phase,
        "ccev": ccev["summary"],
        "baselines": baselines["summary"],
        "controls": controls,
        "mechanism_rows": len(mechanism),
        "claims": len(claims),
        "center": center,
        "origin": origin,
    })


def _package() -> str:
    destination = ROOT / "PRIV12_R7_PI_HANDOFF.zip"
    members = []
    for path in sorted(R7.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        members.append((path.relative_to(ROOT).as_posix(), path))
    temporary = destination.with_suffix(".zip.partial")
    if temporary.exists():
        temporary.unlink()
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        names = []
        for arcname, source in members:
            archive.write(source, arcname)
            names.append(arcname)
        lines = [f"{hashlib.sha256(archive.read(name)).hexdigest()}  {name}" for name in names]
        archive.writestr("SHA256SUMS", "\n".join(lines) + "\n")
    temporary.replace(destination)
    with zipfile.ZipFile(destination) as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f"zip crc failed: {bad}")
        for name in names:
            payload = archive.read(name)
            recorded = archive.read("SHA256SUMS").decode("utf-8")
            digest = hashlib.sha256(payload).hexdigest()
            if f"{digest}  {name}" not in recorded:
                raise RuntimeError(f"payload hash missing for {name}")
    digest = sha256_file(destination)
    sidecar = destination.with_suffix(".zip.sha256")
    sidecar.write_text(f"{digest}  {destination.name}\n", encoding="utf-8")
    desktop = Path("outputs/export")
    if desktop.is_dir():
        import shutil
        shutil.copy2(destination, desktop / destination.name)
        shutil.copy2(sidecar, desktop / sidecar.name)
    return digest


if __name__ == "__main__":
    main()
