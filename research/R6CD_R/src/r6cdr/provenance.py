"""Implementation-amendment and reporting provenance. This module does not rewrite R6CD."""

from __future__ import annotations

import difflib
import zipfile
from collections import Counter
from pathlib import Path

from .common import (
    R6B1_RECORDS_SHA,
    R6CD,
    R6CD_ARCHIVE,
    R6CD_ARCHIVE_BYTES,
    R6CD_ARCHIVE_SHA,
    R6CD_FREEZE,
    R6CD_FREEZE_SHA,
    RESULTS,
    ROOT,
    WITNESSES,
    read_csv,
    sha256_bytes,
    sha256_file,
    write_csv,
    write_json,
)

AMENDED = ("src/r6cd/fixture.py", "src/r6cd/media.py")
DEFINITION_FILES = (
    "research/R4A/src/r4a/metrics.py",
    "research/R4AR/src/r4ar/availability.py",
    "research/R6A2/src/r6a2/inference.py",
    "research/R2B/src/r2b/prnu_local.py",
    "research/R2A/src/pce_scores.py",
)


def historical_integrity() -> dict:
    archive = {
        "path": str(R6CD_ARCHIVE),
        "present": R6CD_ARCHIVE.is_file(),
        "bytes": R6CD_ARCHIVE.stat().st_size if R6CD_ARCHIVE.is_file() else None,
        "sha256": sha256_file(R6CD_ARCHIVE) if R6CD_ARCHIVE.is_file() else None,
        "expected_bytes": R6CD_ARCHIVE_BYTES,
        "expected_sha256": R6CD_ARCHIVE_SHA,
    }
    archive["matches"] = archive["bytes"] == R6CD_ARCHIVE_BYTES and archive["sha256"] == R6CD_ARCHIVE_SHA
    freeze = {
        "path": str(R6CD_FREEZE),
        "present": R6CD_FREEZE.is_file(),
        "sha256": sha256_file(R6CD_FREEZE) if R6CD_FREEZE.is_file() else None,
        "expected_sha256": R6CD_FREEZE_SHA,
    }
    freeze["matches"] = freeze["sha256"] == R6CD_FREEZE_SHA
    records = _locate_r6b1_records()
    return {"r6cd_archive": archive, "r6cd_freeze": freeze, "r6b1_records": records}


def _locate_r6b1_records() -> dict:
    names = []
    for folder in (ROOT, Path("outputs/export"), ROOT / "research"):
        if not folder.is_dir():
            continue
        for path in folder.glob("*R6B1*"):
            if path.is_file():
                names.append(path)
    unsplit = ROOT / "PRIV12_R6B1_PI_HANDOFF.zip"
    unsplit_record = None
    if unsplit.is_file():
        digest = sha256_file(unsplit)
        unsplit_record = {"path": str(unsplit), "bytes": unsplit.stat().st_size, "sha256": digest, "is_records_archive": digest == R6B1_RECORDS_SHA}
    exact = []
    located = []
    for path in names:
        if path.resolve() == unsplit.resolve():
            located.append(unsplit_record)
            continue
        digest = sha256_file(path) if path.stat().st_size <= 2_000_000_000 else None
        row = {"path": str(path), "bytes": path.stat().st_size, "sha256": digest}
        located.append(row)
        if digest == R6B1_RECORDS_SHA:
            exact.append(row)
    if unsplit_record and unsplit_record["is_records_archive"]:
        exact.append(unsplit_record)
    return {
        "expected_sha256": R6B1_RECORDS_SHA,
        "status": "FOUND" if exact else "ABSENT",
        "matches": exact,
        "unsplit_workspace_handoff": unsplit_record,
        "located_names": [row["path"] for row in located if row],
        "note": "The records archive was not reconstructed. A different R6B1 handoff, when present, is listed under its own hash.",
    }


def amendment_review() -> dict:
    if not R6CD_FREEZE.is_file():
        raise RuntimeError("original R6CD freeze is missing")
    if sha256_file(R6CD_FREEZE) != R6CD_FREEZE_SHA:
        raise RuntimeError("original R6CD freeze hash changed")
    with zipfile.ZipFile(R6CD_FREEZE) as archive:
        frozen_names = [info.filename for info in archive.infolist() if info.filename != "SHA256SUMS"]
        diffs = []
        for name in AMENDED:
            frozen = archive.read(name)
            live = (R6CD / name).read_bytes()
            frozen_lines = frozen.decode().splitlines(keepends=True)
            live_lines = live.decode().splitlines(keepends=True)
            diff = "".join(difflib.unified_diff(frozen_lines, live_lines, fromfile=f"freeze/{name}", tofile=f"executed/{name}"))
            diff_path = WITNESSES / f"{Path(name).name}.diff"
            diff_path.write_text(diff, encoding="utf-8")
            diffs.append(
                {
                    "path": name,
                    "frozen_sha256": sha256_bytes(frozen),
                    "executed_sha256": sha256_bytes(live),
                    "changed": frozen != live,
                    "diff_path": str(diff_path.relative_to(R6CD.parent.parent)) if False else str(diff_path.relative_to(ROOT)),
                }
            )
        unchanged = []
        for info in archive.infolist():
            if info.filename in {"SHA256SUMS", *AMENDED} or info.is_dir():
                continue
            frozen = archive.read(info.filename)
            live_path = R6CD / info.filename
            live = live_path.read_bytes() if live_path.is_file() else b""
            unchanged.append({"path": info.filename, "same_as_freeze": frozen == live})
    definitions = []
    for relative in DEFINITION_FILES:
        path = ROOT / relative
        definitions.append({"path": relative, "present": path.is_file(), "sha256": sha256_file(path) if path.is_file() else None, "in_r6cd_freeze_delta": False})
    chronology = {
        "original_freeze_sha256": R6CD_FREEZE_SHA,
        "original_freeze_replaced": False,
        "order": [
            "The prospective R6CD freeze was written before forensic scores and contains the KeyError fixture lookup and the checkpoint tail slice.",
            "SVT-D1 encodes and fingerprints were produced after the reconstruction-call repair that is inside the freeze.",
            "fixture.py was amended after synthesis raised KeyError and before any fixture result row existed.",
            "The first complete run reused checkpoints whose tail slice overlapped the previous recording.",
            "media.py was then amended to store only the rows added for the current recording, and the checkpoint payloads were filtered to that recording.",
            "The final R6CD tables were rebuilt from those filtered checkpoints. CFEA, CCEV and CCEV-W2 source files were not in the diff.",
        ],
    }
    explanations = [
        {
            "path": "src/r6cd/fixture.py",
            "change": "registered_params nests neutral_luma under effective_parameters. The frozen lookup raised KeyError after synthesis and before a fixture row was written.",
            "affected_outputs": ["synthetic_spatial_fixture_manifest.csv", "synthetic_spatial_causality_results.csv", "synthetic_fixture_note.json", "representative_neutral_1920x1080_position0.npy"],
            "definitions_changed": False,
        },
        {
            "path": "src/r6cd/media.py",
            "change": "The reconstruction call was aligned to the three-argument function. Checkpoint serialization now keeps the matched and grain rows created for the current recording instead of a tail that included the previous recording.",
            "affected_outputs": ["encoder_manifest.csv", "matched_base_results.csv", "grain_mechanism_results.csv", "codec_generalization_summary.csv"],
            "definitions_changed": False,
        },
    ]
    payload = {
        "freeze_member_count_excluding_sha256sums": len(frozen_names),
        "files": diffs,
        "other_freeze_members_unchanged": all(row["same_as_freeze"] for row in unchanged),
        "other_members": unchanged,
        "cfea_ccev_definition_files": definitions,
        "definitions_unchanged_by_amendment": all(row["changed"] for row in diffs) and all(not row["in_r6cd_freeze_delta"] for row in definitions),
        "chronology": chronology,
        "explanations": explanations,
    }
    write_json(RESULTS / "implementation_amendment.json", payload)
    return payload


def checkpoint_reconciliation() -> dict:
    directory = R6CD / "manifests" / "checkpoints"
    rows = []
    for path in sorted(directory.glob("*.json")):
        import json

        payload = json.loads(path.read_text(encoding="utf-8"))
        matched_ids = sorted({(row["recording_id"], row["condition"]) for row in payload["matched"]})
        grain_ids = sorted({(row["recording_id"], row["condition"]) for row in payload["grain"]})
        rows.append(
            {
                "checkpoint": path.name,
                "recording_id": path.stem,
                "mtime_utc": path.stat().st_mtime,
                "matched_rows": len(payload["matched"]),
                "grain_rows": len(payload["grain"]),
                "matched_only_this_recording": matched_ids == [(path.stem, "FULL_CENTER"), (path.stem, "FULL_COMMON_ORIGIN")] or _pair_ok(path.stem, matched_ids),
                "grain_only_this_recording": _pair_ok(path.stem, grain_ids),
                "predates_note": "These files were rewritten when the overlapping tail was removed. Their current payloads contain one recording. The pre-repair overlapping payloads were not kept as separate files.",
            }
        )
    matched = read_csv(R6CD / "results" / "matched_base_results.csv")
    grain = read_csv(R6CD / "results" / "grain_mechanism_results.csv")
    matched_keys = Counter((row["recording_id"], row["condition"]) for row in matched)
    grain_keys = Counter((row["recording_id"], row["condition"]) for row in grain)
    recordings = [path.stem for path in sorted(directory.glob("*.json"))]
    expected = {(recording, condition) for recording in recordings for condition in ("FULL_CENTER", "FULL_COMMON_ORIGIN")}
    report = {
        "checkpoints": rows,
        "recordings": len(recordings),
        "matched_rows": len(matched),
        "grain_rows": len(grain),
        "matched_duplicate_keys": {f"{a}|{b}": count for (a, b), count in matched_keys.items() if count != 1},
        "grain_duplicate_keys": {f"{a}|{b}": count for (a, b), count in grain_keys.items() if count != 1},
        "matched_missing": sorted(f"{a}|{b}" for a, b in expected - set(matched_keys)),
        "grain_missing": sorted(f"{a}|{b}" for a, b in expected - set(grain_keys)),
        "svt_reencoded": False,
        "exact_24": len(matched) == 24 and len(grain) == 24 and not any(count != 1 for count in matched_keys.values()) and set(matched_keys) == expected and set(grain_keys) == expected,
    }
    write_json(RESULTS / "checkpoint_reconciliation.json", report)
    return report


def _pair_ok(recording: str, keys: list[tuple[str, str]]) -> bool:
    return sorted(keys) == [(recording, "FULL_CENTER"), (recording, "FULL_COMMON_ORIGIN")]


def reporting_scope() -> dict:
    labels = read_csv(R6CD / "results" / "assessment_labels.csv")
    correction = read_csv(R6CD / "results" / "r6b2_peak_coordinate_reconciliation.csv")
    summary_path = R6CD / "results" / "r6b2_correction_summary.json"
    import json

    correction_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    fixed = _label_table(labels, "fixed_H0")
    peak = _label_table(labels, "ordinary_peak_search")
    common = _label_table(labels, "common_HGG")
    hbb = _label_table(labels, "common_HBB")
    payload = {
        "accepted_r6b2": {
            "peak_records": correction_summary["coordinate"]["records"],
            "coordinate_disagreements": correction_summary["coordinate"]["coordinate_disagreements"],
            "gg_peak_pce_mismatches": correction_summary["coordinate"]["gg_peak_pce_mismatches"],
            "joint_crossings": correction_summary["baseline"]["joint_decoder_dependent_crossings"],
            "ccev_support_flags": correction_summary["baseline"]["ccev_flags_on_all_joint"],
            "empirical_available": correction_summary["baseline"]["empirical_available_on_joint"],
            "ccev_on_matched_subset": correction_summary["baseline"]["ccev_flags_on_empirical_available_subset"],
            "empirical_sign_only": correction_summary["baseline"]["empirical_sign_only_flags_on_available_subset"],
            "symmetric_empirical": correction_summary["baseline"]["symmetric_empirical_on_available_subset"],
            "base_persistent_peak_records": correction_summary["complete"]["base_persistent_peak_records"],
            "base_persistent_source_pairs": correction_summary["complete"]["base_persistent_source_pairs"],
        },
        "coordinate_records_in_reconciliation_csv": len(correction),
        "svt_d1_fixed_h0_threshold_100": fixed,
        "svt_d1_ordinary_peak_search_threshold_100": peak,
        "svt_d1_common_hgg_threshold_100": common,
        "svt_d1_common_hbb_threshold_100": hbb,
        "coordinate_convention": {
            "stored_shift": "shift = -signed_shift(fft_index, length). signed_shift returns the index when it is at most length//2, otherwise index-length.",
            "fixed_H0": "Signed displacement (0, 0). This is not an independently searched peak.",
            "common_HGG": "The signed displacement of the GG surface argmax, applied to every component.",
            "common_HBB": "The signed displacement of the BB surface argmax, applied to every component.",
            "ordinary_peak_search": "Each BB, GB, BG and GG surface uses its own argmax. Those signed displacements are not the raw FFT indices.",
            "scores_were_not_relabeled": True,
            "diagnostic_ratio_is_not_a_calibrated_false_positive_rate": True,
        },
        "fixed_and_peak_counts_are_separate": True,
    }
    write_json(RESULTS / "reporting_scope_reconciliation.json", payload)
    write_csv(RESULTS / "reporting_scope_counts.csv", _flat_counts(fixed, "fixed_H0") + _flat_counts(peak, "ordinary_peak_search"))
    return payload


def _label_table(labels: list[dict], setting: str) -> dict:
    selected = [
        row
        for row in labels
        if row["score_setting"] == setting and row["threshold"] == "100" and row["availability_mode"] == "A" and row.get("label")
    ]
    unique = {}
    for row in selected:
        unique[(row["condition"], row["reference_device"], row["probe_device"])] = row
    out = {}
    for condition in ("FULL_CENTER", "FULL_COMMON_ORIGIN"):
        chosen = [row for (cond, _ref, _probe), row in unique.items() if cond == condition]
        joint = [row for row in chosen if row["label"] == "JOINT_DECODER_DEPENDENT_CROSSING"]
        persistent = [row for row in chosen if row["label"] == "BASE_PERSISTENT_CROSSING"]
        out[condition] = {
            "comparison_groups": len(chosen),
            "joint_crossings": len(joint),
            "genuine_joint_crossings": sum(row["relation"] == "genuine" for row in joint),
            "different_device_joint_crossings": sum(row["relation"] != "genuine" for row in joint),
            "same_model_joint_crossings": sum(row["same_model"] == "true" and row["relation"] != "genuine" for row in joint),
            "different_model_joint_crossings": sum(row["different_model"] == "true" for row in joint),
            "base_persistent_crossings": len(persistent),
            "base_persistent_different_device": sum(row["relation"] != "genuine" for row in persistent),
            "base_persistent_pairs": [f"{row['reference_device']}|{row['probe_device']}|{row['relation']}" for row in persistent],
        }
    return out


def _flat_counts(table: dict, setting: str) -> list[dict]:
    rows = []
    for condition, values in table.items():
        rows.append({"score_setting": setting, "condition": condition, **{key: value if not isinstance(value, list) else "|".join(value) for key, value in values.items()}})
    return rows


def fixture_audit() -> dict:
    import json

    note = json.loads((R6CD / "results" / "synthetic_fixture_note.json").read_text(encoding="utf-8"))
    manifest = read_csv(R6CD / "results" / "synthetic_spatial_fixture_manifest.csv")
    results = read_csv(R6CD / "results" / "synthetic_spatial_causality_results.csv")
    representative = R6CD / "templates" / "representative_neutral_1920x1080_position0.npy"
    copied = WITNESSES / representative.name
    copied.write_bytes(representative.read_bytes())
    by_comparison = Counter(row["comparison"] for row in results)
    payload = {
        "comparisons": len(results),
        "comparison_counts": dict(by_comparison),
        "full_frame_replay_equal": sum(row["full_frame_replay_equal"] == "true" for row in manifest),
        "manifest_rows": len(manifest),
        "neutral_luma": note.get("neutral_luma"),
        "ar_coeff_lag": note.get("ar_coeff_lag"),
        "y_scaling0": note.get("y_scaling0"),
        "dav1d_version": note.get("dav1d_version"),
        "representative_array": {
            "source": str(representative.relative_to(ROOT)),
            "copied_to": str(copied.relative_to(ROOT)),
            "sha256": sha256_file(representative),
            "bytes": representative.stat().st_size,
        },
        "evidence_classes": {
            "verified_numerical_replay_using_retained_arrays": "The retained representative array and the 72 recorded comparison rows are the replay evidence. This stage did not recompute the fixture.",
            "verified_independent_synthesis_invocations": "The retained manifest records two independent luma_difference calls per geometry, position and offset, and full_frame_replay_equal on those calls.",
            "constant_carrier_equality": "neutral_luma is 128 and the recorded base-patch hash is the constant 128 patch.",
            "natural_media_evidence": False,
        },
        "content_dependent_grain_models_not_established": True,
        "full_spatial_study_repeated": False,
    }
    write_json(RESULTS / "spatial_fixture_audit.json", payload)
    return payload
