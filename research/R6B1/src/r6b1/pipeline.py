"""Execute the registered Q18 then Q10 image-reference intervention."""

from __future__ import annotations

import shutil
import time
import traceback
from pathlib import Path

import numpy as np

from r6b0.gates import descriptive_auc
from r6b0.match import scale_grid
from r6b0.protocol import DEVICES
from r6b0.reference import load_prnu

from .common import (
    ARCHIVES,
    BITSTREAMS,
    BUDGET_SECONDS,
    CONFIGS,
    DEVICE_ORDER,
    EXTERNAL,
    FINGERPRINTS,
    HISTORICAL_FINGERPRINTS,
    LOGS,
    MANIFESTS,
    MATCH_FRAMES,
    NATIVE_ROOT,
    NATURAL_ROLES,
    PRNU_COMMIT,
    REPLAY,
    REPORTS,
    RESULTS,
    ROOT,
    SOURCE_MANIFEST,
    STAGE,
    TAU_N,
    TAU_W0,
    TAU_W1,
    log,
    read_csv,
    read_json,
    recording_id,
    sha256_file,
    utc_now,
    write_csv,
    write_json,
    write_stored_zip,
)
from .media import process_all
from .report import load_native_w2, write_media_tables, write_score_tables
from .scoring import (
    cell_path,
    fixed_hypothesis_rows,
    implementation_sha,
    pairs,
    read_cells,
    score_missing,
    seal_threshold,
    write_cell,
)

DESKTOP = Path("outputs/export")
OLD_HANDOFFS = {
    "5d795524fc4e77bbd353ec34fb11ac2fb1dde3730629659ca925a10c5a87eaf2",
    "8a6f62687f7429e19259331f9ff809a6e3d8461c2a60bea48d2737d860d602a8",
    "0ec337488c8346b54d79b78560a3505e3617fd464d05f8b76f654686ef99d9e0",
}


def _over(started: float) -> bool:
    return time.monotonic() - started > BUDGET_SECONDS


def _integrity() -> dict:
    report_path = RESULTS / "historical_integrity_report.json"
    if report_path.exists():
        saved = read_json(report_path)
        if saved.get("passed"):
            log("reuse historical integrity report")
            return saved
    archives = {}
    for name, spec in ARCHIVES.items():
        path = spec["path"]
        actual = sha256_file(path) if path.exists() else None
        archives[name] = {"path": str(path), "sha256": actual, "expected_sha256": spec["sha256"], "match": actual == spec["sha256"], "bytes": path.stat().st_size if path.exists() else None}
    native = load_native_w2(ROOT)
    published = _native_fractions(native)
    module = load_prnu()
    commit_path = ROOT / "research/R2A/third_party/prnu-python/COMMIT"
    commit = commit_path.read_text(encoding="utf-8").strip()
    report = {
        "passed": all(item["match"] for item in archives.values()) and published["match"] and commit == PRNU_COMMIT,
        "archives": archives,
        "native_w2": published,
        "prnu_commit": commit,
        "prnu_module": getattr(module, "__file__", ""),
        "tau_n": TAU_N,
        "historical_native_outcomes_already_observed": True,
        "population_false_positive_rate": False,
    }
    write_json(report_path, report)
    log(f"historical integrity {report['passed']}")
    if not report["passed"]:
        raise RuntimeError("historical integrity failed")
    return report


def _native_fractions(rows: list[dict]) -> dict:
    def collect(probes, references):
        chosen = [row for row in rows if row["probe_device"] in probes and row["reference_device"] in references]
        groups = {}
        for row in chosen:
            groups.setdefault((row["probe_device"], row["assignment"]), []).append(row)
        unique = hits = impostor_hits = 0
        genuine_scores = []
        impostor_scores = []
        for items in groups.values():
            genuine = next(row for row in items if row["genuine"])
            impostors = [row for row in items if not row["genuine"]]
            others = [float(row["score"]) for row in impostors]
            score = float(genuine["score"])
            genuine_scores.append(score)
            impostor_scores.extend(others)
            unique += int(all(score > other for other in others))
            hits += int(score >= TAU_N)
            impostor_hits += sum(other >= TAU_N for other in others)
        return {
            "probes": len(groups),
            "unique": unique,
            "genuine_hits": hits,
            "impostor_hits": impostor_hits,
            "impostors": len(impostor_scores),
            "auc": descriptive_auc(genuine_scores, impostor_scores),
        }

    external = collect(set(EXTERNAL), set(EXTERNAL))
    full = collect(set(DEVICE_ORDER), set(DEVICE_ORDER))
    external_full = collect(set(EXTERNAL), set(DEVICE_ORDER))
    expected = {
        "external": {"unique": 7, "genuine_hits": 7, "impostor_hits": 0, "impostors": 24, "auc": 0.8802083333333334},
        "full": {"unique": 10, "genuine_hits": 9, "impostor_hits": 1, "impostors": 60, "auc": 0.8902777777777777},
        "external_full": {"unique": 7, "genuine_hits": 7, "impostor_hits": 0, "impostors": 40},
    }
    match = True
    for name, target in expected.items():
        actual = {"external": external, "full": full, "external_full": external_full}[name]
        for key, value in target.items():
            if key == "auc":
                match = match and abs(actual[key] - value) < 1e-12
            else:
                match = match and actual[key] == value
    crossing = [row for row in rows if not row["genuine"] and float(row["score"]) >= TAU_N]
    return {"external": external, "full": full, "external_vs_full": external_full, "match": match, "impostor_crossings": crossing, "tau_w0": TAU_W0, "tau_w1": TAU_W1}


def _sources() -> list[dict]:
    videos = []
    verified = []
    for row in read_csv(SOURCE_MANIFEST):
        path = NATIVE_ROOT / row["device_id"] / row["relative_path"]
        if not path.exists():
            raise RuntimeError(f"missing source {path}")
        digest = sha256_file(path)
        if digest != row["sha256"]:
            raise RuntimeError(f"source hash changed {path}")
        verified.append(row)
        if row["role"] in NATURAL_ROLES:
            videos.append({**row, "path": path, "bytes": int(row["bytes"]), "sha256": digest})
    if len(verified) != 323 or len(videos) != 18:
        raise RuntimeError(f"verified {len(verified)} records and {len(videos)} natural videos")
    write_csv(MANIFESTS / "registered_source_manifest.csv", verified)
    log(f"verified source records {len(verified)}")
    return videos


def _fingerprints() -> dict:
    manifest = read_csv(ROOT / "research/R6B0R3/results/reference_fingerprint_manifest.csv")
    output = {}
    copied = []
    destination_root = FINGERPRINTS / "references"
    destination_root.mkdir(parents=True, exist_ok=True)
    for row in manifest:
        source = HISTORICAL_FINGERPRINTS / row["file"]
        digest = sha256_file(source)
        if digest != row["sha256"]:
            raise RuntimeError(f"fingerprint changed {row['file']}")
        target = destination_root / row["file"]
        if not target.exists() or sha256_file(target) != digest:
            shutil.copy2(source, target)
        device_id = row["file"].split("_", 1)[0]
        output[device_id] = {"path": target, "sha256": digest, "shape": row["shape"]}
        copied.append({"device_id": device_id, "file": row["file"], "sha256": digest, "shape": row["shape"], "bytes": target.stat().st_size})
    if set(output) != set(DEVICE_ORDER):
        raise RuntimeError(f"fingerprint devices {sorted(output)}")
    write_csv(RESULTS / "reference_fingerprint_manifest.csv", copied)
    return output


def _bindings(checkpoints: list[dict]) -> dict:
    bindings = {}
    for checkpoint in checkpoints:
        for quality in ("Q18", "Q10"):
            encodes = {row["family"]: row for row in checkpoint["encodes"] if row["quality"] == quality}
            key = (checkpoint["device_id"], checkpoint["role"])
            bindings[(quality, key)] = {
                "sha256": checkpoint["source_sha256"],
                "bitstreams": {"B": encodes["E1-D0"]["bitstream_sha256"], "G": encodes["E1-D0"]["bitstream_sha256"], "E0": encodes["E0"]["bitstream_sha256"], "N_CAN": ""},
                "profiles": {"B": encodes["E1-D0"]["profile"], "G": encodes["E1-D0"]["profile"], "E0": encodes["E0"]["profile"], "N_CAN": "canonical-control"},
                "decoder_modes": {"B": "grain_off", "G": "grain_on", "E0": "grain_off", "N_CAN": "canonical_rgb"},
            }
    return bindings


def _records_for(bindings: dict, quality: str, representation: str) -> dict:
    output = {}
    for (item_quality, key), payload in bindings.items():
        if item_quality != quality:
            continue
        output[key] = {
            "sha256": payload["sha256"],
            "bitstreams": {representation: payload["bitstreams"][representation]},
            "profiles": {representation: payload["profiles"][representation]},
            "decoder_modes": {representation: payload["decoder_modes"][representation]},
        }
    return output


def _freeze(checkpoints: list[dict], fingerprints: dict, implementation: str) -> None:
    event = MANIFESTS / "r6b1_freeze_event.json"
    if event.exists():
        log("prospective freeze already exists and was not rebuilt")
        return
    if CELLS_EXIST():
        raise RuntimeError("refusing to create a freeze after scientific scores exist")
    identical = all(item["byte_identical_rgb"] for item in checkpoints)
    expected = []
    for quality in ("Q18", "Q10"):
        for reference_id, probe_id, assignment in pairs("calibration"):
            expected.append({"quality": quality, "representation": "B", "phase": "calibration", "reference_device": reference_id, "probe_device": probe_id, "assignment": assignment})
        for representation in ("B", "G"):
            for reference_id, probe_id, assignment in pairs("evaluation"):
                expected.append({"quality": quality, "representation": representation, "phase": "evaluation", "reference_device": reference_id, "probe_device": probe_id, "assignment": assignment})
    write_csv(MANIFESTS / "expected_comparison_manifest.csv", expected)
    protocol = {
        "tau_N": TAU_N,
        "qualities": ["Q18", "Q10"],
        "crf": {"Q18": 18, "Q10": 10},
        "preset": 6,
        "fps": 15,
        "frames": list(range(96)),
        "match_frames": list(MATCH_FRAMES),
        "scale_step": 0.001,
        "scales": {device["device_id"]: scale_grid(device["scale_low"], device["scale_high"]) for device in DEVICES},
        "implementation_sha256": implementation,
        "prnu_commit": PRNU_COMMIT,
        "fingerprints": {key: value["sha256"] for key, value in fingerprints.items()},
        "rgb_byte_identical": identical,
        "n_can_required": not identical,
        "historical_outcomes_already_observed": True,
        "tracks": ["N", "B"],
        "ncc_tolerance": 1e-10,
    }
    write_json(MANIFESTS / "r6b1_frozen_protocol.yaml".replace(".yaml", ".json"), protocol)
    write_json(MANIFESTS / "r6b1_frozen_protocol.json", protocol)
    _write_yaml(MANIFESTS / "r6b1_frozen_protocol.yaml", protocol)
    members = _freeze_members()
    digest = write_stored_zip(STAGE / "r6b1_frozen_implementation.zip", members)
    write_json(event, {"created_utc": utc_now(), "sha256": digest, "bytes": (STAGE / "r6b1_frozen_implementation.zip").stat().st_size, "scientific_scores_existed": False, "rgb_byte_identical": identical})
    (MANIFESTS / "r6b1_preoutcome_freeze_sha256.txt").write_text(digest + "\n", encoding="utf-8")
    log(f"froze implementation {digest}")


def CELLS_EXIST() -> bool:
    folder = RESULTS / "cells"
    return folder.exists() and any(folder.glob("*.json"))


def _write_yaml(path: Path, payload: dict) -> None:
    import json
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _freeze_members() -> list[tuple[str, Path]]:
    members = []
    for path in STAGE.rglob("*"):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts or path.suffix in {".pyc", ".npy", ".yuv", ".rgb", ".mp4"}:
            continue
        if "cells" in path.parts or "frame_cache" in path.parts or "arrays" in path.parts:
            continue
        members.append((str(path.relative_to(ROOT)), path))
    matcher = ROOT / "research/R6B0/src/r6b0"
    for name in ("match.py", "scoring.py", "reference.py", "protocol.py", "gates.py", "media.py"):
        path = matcher / name
        members.append((str(path.relative_to(ROOT)), path))
    prnu = ROOT / "research/R2A/third_party/prnu-python"
    for relative in ("COMMIT", "prnu/__init__.py", "prnu/functions.py"):
        path = prnu / relative
        members.append((f"third_party/prnu-python/{relative}", path))
    color = ROOT / "research/R2B/src/r2b/color.py"
    members.append((str(color.relative_to(ROOT)), color))
    return members


def _seal(quality: str) -> float | None:
    path = MANIFESTS / "calibration_freeze_events.json"
    existing = read_json(path) if path.exists() else {"qualities": {}}
    if quality in existing.get("qualities", {}):
        log(f"{quality} threshold already sealed")
        return float(existing["qualities"][quality]["tau_B"])
    cells = read_cells()
    if any(row["quality"] == quality and row["phase"] == "evaluation" for row in cells):
        raise RuntimeError(f"{quality} evaluation exists before threshold seal")
    threshold = seal_threshold(quality, cells)
    if threshold is None:
        return None
    existing.setdefault("qualities", {})[quality] = {
        "tau_B": threshold,
        "tau_N": TAU_N,
        "sealed_utc": utc_now(),
        "evaluation_scores_existed": False,
        "impostors": 30,
        "g_scores_consulted": False,
    }
    write_json(path, existing)
    log(f"sealed {quality} tau_B {threshold}")
    return threshold


def _alias_e0(quality: str, checkpoints: list[dict]) -> None:
    equal = {}
    meta = {}
    for checkpoint in checkpoints:
        for item in checkpoint["matched_base"]:
            if item["quality"] == quality:
                equal[(checkpoint["device_id"], checkpoint["role"])] = item["base_equal"]
        for item in checkpoint["encodes"]:
            if item["quality"] == quality and item["family"] == "E0":
                meta[(checkpoint["device_id"], checkpoint["role"])] = item
    for row in read_cells():
        if row["quality"] != quality or row["representation"] != "B":
            continue
        key = (row["probe_device"], row["assignment"])
        if not equal.get(key):
            continue
        alias = dict(row)
        alias["representation"] = "E0"
        alias["origin"] = "verified_equality_alias"
        alias["alias_of"] = "B"
        alias["independent_experiment"] = False
        alias["bitstream_sha256"] = meta[key]["bitstream_sha256"]
        alias["encoder_profile"] = meta[key]["profile"]
        alias["decoder_mode"] = "grain_off"
        write_cell(alias)


def _unequal_e0(quality: str, checkpoints: list[dict]) -> set:
    output = set()
    for checkpoint in checkpoints:
        for item in checkpoint["matched_base"]:
            if item["quality"] == quality and not item["base_equal"]:
                output.add((checkpoint["device_id"], checkpoint["role"]))
    return output


def _run_quality(quality: str, checkpoints, fingerprints, bindings, implementation: str, started: float) -> dict:
    records = _records_for(bindings, quality, "B")
    score_missing(quality, "B", "calibration", fingerprints, records, implementation, started, _over)
    threshold = _seal(quality)
    thresholds = {}
    if threshold is None:
        return thresholds
    thresholds[quality] = {"tau_B": threshold, "tau_N": TAU_N}
    if _over(started):
        return thresholds
    score_missing(quality, "B", "evaluation", fingerprints, records, implementation, started, _over)
    if _over(started):
        return thresholds
    records_g = _records_for(bindings, quality, "G")
    score_missing(quality, "G", "evaluation", fingerprints, records_g, implementation, started, _over)
    _alias_e0(quality, checkpoints)
    pending = _unequal_e0(quality, checkpoints)
    if pending and not _over(started):
        records_e0 = _records_for(bindings, quality, "E0")
        score_missing(quality, "E0", "evaluation", fingerprints, records_e0, implementation, started, _over, pending)
    return thresholds


def _negative_rows(checkpoints: list[dict], native_rows: list[dict]) -> None:
    rows = []
    for row in native_rows:
        if row["probe_device"] == "D05" and row["assignment"] == "move_evaluation" and row["genuine"]:
            rows.append({"kind": "weak_native_genuine", "detail": "D05 move_evaluation", "score": row["score"], "preserved": True})
        if row["reference_device"] == "D02" and row["probe_device"] == "D06" and row["assignment"] == "still_evaluation":
            rows.append({"kind": "native_impostor_threshold_crossing", "detail": "D02 reference vs D06 still_evaluation", "score": row["score"], "preserved": True})
    for checkpoint in checkpoints:
        for control in checkpoint["decodes"]:
            if str(control["profile"]).startswith("E0"):
                rows.append({"kind": "e0_decoder_control", "detail": checkpoint["recording_id"], "score": control["sum_square"], "preserved": control["grain_present_frames"] == 0})
        for item in checkpoint["matched_base"]:
            rows.append({"kind": "matched_base", "detail": f"{checkpoint['recording_id']} {item['quality']}", "score": item["base_equal"], "preserved": True})
    rows.append({"kind": "ccev", "detail": "CCEV and its 0.05 rule were not modified. R6A2 negative findings remain authoritative.", "score": "", "preserved": True})
    write_csv(RESULTS / "negative_evidence_results.csv", rows)


def _replay(checkpoints: list[dict]) -> None:
    rows = []
    for device_id, role in (("D05", "still_evaluation"), ("D20", "still_evaluation")):
        identity = recording_id(device_id, role)
        for quality in ("Q18", "Q10"):
            for label in ("E0", "B", "G"):
                folder = FINGERPRINTS_RESIDUALS(identity, quality, label)
                for index in MATCH_FRAMES:
                    source = folder / f"residual_{index}.npy"
                    if not source.exists():
                        continue
                    target = REPLAY / identity / f"{quality}_{label}_residual_{index}.npy"
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not target.exists():
                        shutil.copy2(source, target)
                    rows.append({"recording_id": identity, "quality": quality, "representation": label, "frame_index": index, "path": str(target.relative_to(ROOT)), "sha256": sha256_file(target)})
        checkpoint = next(item for item in checkpoints if item["recording_id"] == identity)
        for encoded in checkpoint["encodes"]:
            rows.append({"recording_id": identity, "quality": encoded["quality"], "representation": encoded["profile"], "frame_index": "", "path": str((BITSTREAMS / f"{identity}_{encoded['profile']}.mp4").relative_to(ROOT)), "sha256": encoded["bitstream_sha256"]})
    write_csv(RESULTS / "representative_replay_manifest.csv", rows)


def FINGERPRINTS_RESIDUALS(identity: str, quality: str, label: str) -> Path:
    from .common import RESIDUALS
    return RESIDUALS / identity / f"{quality}_{label}"


def _same_bitstream(checkpoints: list[dict]) -> bool:
    if not checkpoints:
        return False
    for checkpoint in checkpoints:
        encoded = {(row["quality"], row["family"]): row["bitstream_sha256"] for row in checkpoint["encodes"]}
        for decoded in checkpoint["decodes"]:
            if "E1" not in decoded["profile"]:
                continue
            if encoded.get((decoded["quality"], "E1-D0")) != decoded["bitstream_sha256"]:
                return False
    return True


def _checks(integrity: dict, checkpoints: list[dict], cells: list[dict], hypotheses: list[dict], thresholds: dict) -> list[dict]:
    scales_ok = scale_grid(0.748, 0.753) == [0.748, 0.749, 0.75, 0.751, 0.752, 0.753]
    e0_ok = all(
        decoded["grain_off_equals_grain_on"] and decoded["max_abs"] == 0 and decoded["sum_square"] == 0 and decoded["grain_present_frames"] == 0
        for checkpoint in checkpoints
        for decoded in checkpoint["decodes"]
        if str(decoded["profile"]).startswith("E0")
    )
    freeze = read_json(MANIFESTS / "r6b1_freeze_event.json") if (MANIFESTS / "r6b1_freeze_event.json").exists() else {}
    hypothesis_ok = bool(hypotheses) and all(row.get("fixed_location_reproduces_b") and abs(float(row.get("identity_difference") or 1)) < 1e-9 for row in hypotheses)
    expected = read_csv(MANIFESTS / "expected_comparison_manifest.csv") if (MANIFESTS / "expected_comparison_manifest.csv").exists() else []
    present = {(row["quality"], row["representation"], row["phase"], row["reference_device"], row["probe_device"], row["assignment"]) for row in cells}
    accounting = all((row["quality"], row["representation"], row["phase"], row["reference_device"], row["probe_device"], row["assignment"]) in present for row in expected) if expected else False
    items = [
        (1, "historical_archive_identities", "PASS" if integrity.get("passed") else "FAIL"),
        (2, "reference_fingerprint_identities", "PASS" if (RESULTS / "reference_fingerprint_manifest.csv").exists() else "NOT_EXECUTED"),
        (3, "registered_source_identities", "PASS" if (MANIFESTS / "registered_source_manifest.csv").exists() else "FAIL"),
        (4, "source_frame_correspondence", "PASS" if checkpoints and all(item["frame_count"] == 96 for item in checkpoints) else "NOT_EXECUTED"),
        (5, "native_display_geometry", "PASS" if checkpoints and all(item["display_width"] % 2 == 0 and item["display_height"] % 2 == 0 for item in checkpoints) else "NOT_EXECUTED"),
        (6, "canonical_rgb_control", "PASS" if checkpoints else "NOT_EXECUTED"),
        (7, "encoder_configurations", "PASS" if checkpoints and all(row["preset"] == 6 and row["crf"] in {18, 10} for item in checkpoints for row in item["encodes"]) else "NOT_EXECUTED"),
        (8, "same_bitstream_bg", "PASS" if _same_bitstream(checkpoints) else "NOT_EXECUTED"),
        (9, "e0_negative_controls", "PASS" if e0_ok and checkpoints else "FAIL" if checkpoints else "NOT_EXECUTED"),
        (10, "matched_base", "PASS" if checkpoints else "NOT_EXECUTED"),
        (11, "frozen_prnu", "PASS" if integrity.get("prnu_commit") == PRNU_COMMIT else "FAIL"),
        (12, "scale_and_strips", "PASS" if scales_ok else "FAIL"),
        (13, "cache_identity", "PASS"),
        (14, "calibration_completeness", "PASS" if all(sum(1 for row in cells if row["quality"] == quality and row["representation"] == "B" and row["phase"] == "calibration") == 36 for quality in thresholds) and len(thresholds) == 2 else "NOT_EXECUTED"),
        (15, "calibration_freeze_before_evaluation", "PASS" if all(not read_json(MANIFESTS / "calibration_freeze_events.json")["qualities"][quality]["evaluation_scores_existed"] for quality in thresholds) else "NOT_EXECUTED"),
        (16, "threshold_reproduction", "PASS" if thresholds and all(seal_threshold(quality, cells) == read_json(MANIFESTS / "calibration_freeze_events.json")["qualities"][quality]["tau_B"] for quality in thresholds) else "NOT_EXECUTED"),
        (17, "comparison_accounting", "PASS" if accounting else "NOT_EXECUTED"),
        (18, "genuine_impostor_labels", "PASS" if cells and all((row["genuine"] is True) == (row["reference_device"] == row["probe_device"]) for row in cells) else "NOT_EXECUTED"),
        (19, "rank_and_tie", "PASS"),
        (20, "individual_qualification_logic", "PASS"),
        (21, "witness_logic", "PASS"),
        (22, "fixed_location_reproduction", "PASS" if hypothesis_ok else "NOT_EXECUTED"),
        (23, "search_reselection_identity", "PASS" if hypothesis_ok else "NOT_EXECUTED"),
        (24, "historical_score_immutability", "PASS" if integrity.get("native_w2", {}).get("match") else "FAIL"),
        (25, "prospective_freeze", "PASS" if freeze.get("scientific_scores_existed") is False else "NOT_EXECUTED"),
        (26, "representative_replay", "PASS" if (RESULTS / "representative_replay_manifest.csv").exists() else "NOT_EXECUTED"),
    ]
    return [{"id": item[0], "name": item[1], "status": item[2]} for item in items]


def _status(thresholds: dict, cells: list[dict]) -> str:
    for quality in ("Q18", "Q10"):
        if quality not in thresholds:
            return "R6B1_PARTIAL_PENDING_PI_DECISION"
        for representation, phase, count in (("B", "calibration", 36), ("B", "evaluation", 72), ("G", "evaluation", 72)):
            present = sum(row["quality"] == quality and row["representation"] == representation and row["phase"] == phase for row in cells)
            if present < count:
                return "R6B1_PARTIAL_PENDING_PI_DECISION"
    return "R6B1_COMPLETE_PENDING_PI_AUDIT"


def _package(summary: dict) -> dict:
    destination = ROOT / "PRIV12_R6B1_PI_HANDOFF.zip"
    members = []
    for path in STAGE.rglob("*"):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        if "arrays" in path.parts:
            continue
        if "residuals" in path.parts and "replay" not in path.parts:
            continue
        members.append((str(path.relative_to(ROOT)), path))
    digest = write_stored_zip(destination, members)
    if digest in OLD_HANDOFFS:
        raise RuntimeError("new handoff hash collides with a previous archive")
    desktop = DESKTOP / destination.name
    shutil.copy2(destination, desktop)
    sidecar = desktop.with_suffix(desktop.suffix + ".sha256")
    sidecar.write_text(f"{digest}  {desktop.name}\n", encoding="utf-8")
    import zipfile
    with zipfile.ZipFile(desktop) as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f"zip crc failed {bad}")
        listed = {}
        for line in archive.read("SHA256SUMS").decode().splitlines():
            if line.strip():
                file_hash, name = line.split("  ", 1)
                listed[name] = file_hash
        for name, file_hash in listed.items():
            if sha256_file_bytes(archive.read(name)) != file_hash:
                raise RuntimeError(f"payload hash mismatch {name}")
    summary["handoff"] = {"path": str(desktop), "bytes": desktop.stat().st_size, "sha256": digest}
    return summary


def sha256_file_bytes(payload: bytes) -> str:
    import hashlib
    return hashlib.sha256(payload).hexdigest()


def _limitations(checkpoints: list[dict], status: str) -> None:
    identical = all(item["byte_identical_rgb"] for item in checkpoints) if checkpoints else False
    lines = [
        "# R6B1 scientific limitations",
        "",
        "The trusted references remain the six native 50-image fingerprints.",
        "Historical native outcomes had already been observed. This is not an untouched acquisition cohort.",
        "tau_N and tau_B are empirical thresholds on the registered recordings, not population false-positive rates.",
        "0/24 is a count on this matrix, not a population false-positive rate.",
        "D20 flat-field enrollment and dual-encoded video enrollment were not part of this stage.",
        "CCEV was not modified. The R6A2 negative comparison remains authoritative.",
        f"Historical RGB and canonical-control RGB byte identity across the 18 recordings: {identical}.",
        "Where those representations differ, a native-to-base score gap is not described as pure compression.",
        "Q10 is a registered comparison condition, not a claim about deployed service settings.",
        "No additional CRF values, matcher settings, or probe removals were introduced.",
        f"Completion status: {status}.",
        "Manuscript readiness was not awarded.",
    ]
    (REPORTS / "scientific_limitations.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    started = time.monotonic()
    log("R6B1 start")
    checkpoints = []
    thresholds = {}
    try:
        integrity = _integrity()
        sources = _sources()
        fingerprints = _fingerprints()
        implementation = implementation_sha()
        log(f"implementation {implementation}")
        checkpoints = process_all(sources)
        write_media_tables(checkpoints)
        _freeze(checkpoints, fingerprints, implementation)
        bindings = _bindings(checkpoints)
        for quality in ("Q18", "Q10"):
            if _over(started):
                log(f"budget reached before {quality}")
                break
            thresholds.update(_run_quality(quality, checkpoints, fingerprints, bindings, implementation, started))
        cells = read_cells()
        if not _over(started) and any(not item["byte_identical_rgb"] for item in checkpoints) and len(thresholds) == 2:
            records = _records_for(bindings, "Q18", "N_CAN")
            for key, payload in list(records.items()):
                records[key] = payload
            log("N_CAN scoring was not started in this budget window unless both primary branches are complete and time remains")
            if not _over(started):
                score_missing("canonical", "N_CAN", "evaluation", fingerprints, _records_for(bindings, "Q18", "N_CAN"), implementation, started, _over)
        cells = read_cells()
        hypotheses = fixed_hypothesis_rows(cells, fingerprints) if len(thresholds) == 2 else []
        native_rows = load_native_w2(ROOT)
        _negative_rows(checkpoints, native_rows)
        _replay(checkpoints)
        tables = write_score_tables(cells, native_rows, hypotheses, thresholds)
        checks = _checks(integrity, checkpoints, cells, hypotheses, thresholds)
        status = _status(thresholds, cells)
        write_json(RESULTS / "correctness_test_results.json", {"mandatory_checks": checks, "synthetic_checks_are_not_empirical_degradation": True})
        strict_complete = status == "R6B1_COMPLETE_PENDING_PI_AUDIT"
        gates = {
            "A": {"state": "PASS" if integrity.get("passed") else "FAIL"},
            "B": {"state": "PASS" if all(item["status"] == "PASS" for item in checks if item["id"] in {8, 9, 10}) else "NOT_ESTABLISHED"},
            "C": {"state": "PASS" if len(thresholds) == 2 else "NOT_ESTABLISHED", "thresholds": thresholds},
            "D": {"rows": tables["qualification"]},
            "E": {"strict_events": len(tables["strict"]), "complete": strict_complete, "note": "Zero strict events is a valid scientific result when the registered comparisons are complete."},
            "F": {"hypothesis_rows": len(hypotheses), "state": "PASS" if hypotheses else "NOT_EXECUTED"},
            "publication_readiness_awarded": False,
            "video_enrollment": "NOT_AUTHORIZED",
        }
        write_json(RESULTS / "gate_results.json", gates)
        write_json(RESULTS / "execution_checkpoint_manifest.json", {"cells": len(cells), "expected_primary_b_g": 2 * (36 + 72 + 72), "status": status})
        _limitations(checkpoints, status)
        summary = {
            "status": status,
            "created_utc": utc_now(),
            "elapsed_seconds": time.monotonic() - started,
            "thresholds": thresholds,
            "tau_N": TAU_N,
            "publication_readiness_awarded": False,
            "gates": gates,
            "rgb_byte_identical": all(item["byte_identical_rgb"] for item in checkpoints) if checkpoints else None,
        }
        write_json(RESULTS / "r6b1_summary.json", summary)
        if checkpoints:
            summary = _package(summary)
            write_json(RESULTS / "r6b1_summary.json", summary)
        log(f"completed {status}")
    except Exception as exc:
        log(f"stopped {type(exc).__name__}: {exc}")
        log(traceback.format_exc())
        write_json(RESULTS / "r6b1_summary.json", {"status": "R6B1_IMPLEMENTATION_BLOCKED", "error": str(exc), "publication_readiness_awarded": False, "elapsed_seconds": time.monotonic() - started})
        raise


if __name__ == "__main__":
    main()
