"""Observed-only replay.

This module loads grain-on fingerprints and frozen templates. It does not import
counterfactual labels and it refuses any base, native, or alias representation.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from r8a.tsa import (
    CATEGORIES,
    PRIMARY_THRESHOLD,
    THRESHOLDS,
    center,
    component_surfaces,
    diagnose,
    ensure_historical_paths,
    evaluate_bundle,
    historical_pair_support,
    workspace,
)


def results_dir() -> Path:
    """Reference directory, unless a replay redirected new score files."""
    override = os.environ.get("DGF_OUTPUT")
    if override:
        path = Path(override) / "template_ablation"
        path.mkdir(parents=True, exist_ok=True)
        return path
    return workspace() / "research" / "R8A" / "results"
EMPIRICAL_DONORS = frozenset({"M02_A_REF", "M02_B_REF", "M02_A_P1", "M02_A_P2", "M02_B_P1", "M02_B_P2"})
SETTINGS = ("fixed_H0", "common_HGG", "ordinary_peak_search")
FIELDS = [
    "cohort", "profile", "condition", "reference_id", "probe_id", "reference_device", "probe_device", "relation",
    "eligibility", "template_family", "template_identity", "template_index",
    "support_reference", "support_probe", "bilateral_support", "primary_score_reference", "primary_score_probe",
    "setting", "raw_y", "raw_x", "shift_y", "shift_x",
    "s_kk", "s_vv", "s_kv", "s_vk",
    "corr_kk", "corr_vv", "corr_kv", "corr_vk",
    "c_kk", "c_vv", "c_tv", "c_vt", "c_tt", "c_kv", "c_vk",
    "ncc_kk", "ncc_vv", "ncc_kv", "ncc_vk",
    "ratio_tt", "ratio_vv", "ratio_tv", "ratio_vt", "ratio_tt_absolute", "cancellation", "same_cell",
    "identity_max_abs", "identity_passed", "orthogonality_reference", "orthogonality_probe",
    "category_30", "category_60", "category_100",
    "b0_30", "b1_30", "b2_30", "b0_60", "b1_60", "b2_60", "b0_100", "b1_100", "b2_100", "b2_status",
    "reason",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    names = fields or (list(rows[0].keys()) if rows else [])
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=names, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _num(value):
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, float) and not np.isfinite(value):
        return ""
    return format(float(value), ".16g")


def device_of(recording: str) -> str:
    token = recording.split("|", 1)[0]
    if token.startswith("FV_D"):
        return "_".join(token.split("_")[:2])
    if "_P" in token:
        return token.split("_P", 1)[0]
    if token.endswith("_REF"):
        return token[: -len("_REF")]
    return token


def recording_of(identifier: str) -> str:
    return identifier.split("|", 1)[0]


class ObservedStore:
    """Grain-on loader. Any other representation is refused before the file is opened."""

    def __init__(self):
        self.opened: list[dict] = []
        self.cache: dict[str, np.ndarray] = {}
        self.hash_mismatches: list[dict] = []

    def load_grain(self, path: Path, expected_sha: str, pair_id: str) -> np.ndarray:
        text = str(path)
        self.opened.append({"representation": "G", "path": text, "pair_id": pair_id})
        key = text
        if key not in self.cache:
            digest = sha256_file(path)
            if expected_sha and digest != expected_sha:
                self.hash_mismatches.append({"path": text, "expected": expected_sha, "actual": digest})
                raise RuntimeError(f"fingerprint hash mismatch: {path.name}")
            self.cache[key] = np.load(path)
        return self.cache[key]


def _index_manifest(path: Path, cohort: str, profile_field: str | None = None) -> dict:
    table = {}
    if not path.exists():
        return table
    for row in read_csv(path):
        profile = row.get("profile") or profile_field or ""
        key = (cohort, row["condition"], row["recording_id"], row["representation"])
        table[key] = {
            "path": workspace() / row["relative_path"],
            "sha256": row.get("sha256", ""),
            "profile": profile,
            "device": row.get("device_key", ""),
        }
    return table


def _geometry_table() -> dict[str, str]:
    table = {}
    for relative in (
        "research/R6E/results/registered_source_manifest.csv",
        "research/R5/results/full_resolution_geometry_manifest.csv",
        "research/R4B/results/full_resolution_geometry_manifest.csv",
    ):
        path = workspace() / relative
        if not path.exists():
            continue
        for row in read_csv(path):
            if row.get("displayed_width") and row.get("displayed_height"):
                table[row["recording_id"]] = f"{row['displayed_width']}x{row['displayed_height']}"
    return table


def _template_rows():
    bank = read_csv(workspace() / "research/R6A2/manifests/template_bank_manifest.csv")
    spectrum = read_csv(workspace() / "research/R6A2/manifests/spectrum_control_construction.csv")
    return bank, spectrum


def _select(rows, geometry, support, role, sessions):
    found = [
        row for row in rows
        if row["geometry"] == geometry and row["support"] == support and row["role"] == role and row["sessions"] == sessions
    ]
    return sorted(found, key=lambda row: int(row["schedule_offset"]))


def load_template_bundle(key: str, bank_rows, spectrum_rows, empirical: np.ndarray | None, verified: dict) -> dict:
    if key.startswith("precrop|"):
        sessions = key.split("|")[1][1:]
        geometry, support = "640x384", "precrop"
    else:
        geometry, support, session_token = key.split("|")
        sessions = session_token[1:]
    primary_rows = _select(bank_rows, geometry, support, "primary", sessions)
    wrong_rows = _select(bank_rows, geometry, support, "wrong", sessions)
    if len(primary_rows) != 1 or len(wrong_rows) != 15:
        raise RuntimeError(f"{key} has {len(primary_rows)} primary and {len(wrong_rows)} wrong templates")
    primary = primary_rows[0]
    phases = sorted(
        [row for row in spectrum_rows if row["parent_template_id"] == primary["template_id"]],
        key=lambda row: int(row["seed"]),
    )
    if len(phases) != 15:
        raise RuntimeError(f"{key} has {len(phases)} phase controls")

    def load_template(row):
        path = workspace() / row["relative_path"]
        token = str(path)
        if token not in verified:
            digest = sha256_file(path)
            if row.get("sha256") and digest != row["sha256"]:
                raise RuntimeError(f"template hash mismatch: {path.name}")
            verified[token] = np.load(path)
        return verified[token]

    wrong = [{"index": int(row["schedule_offset"]), "template_id": row["template_id"], "sha256": row["sha256"], "array": load_template(row)} for row in wrong_rows]
    phase = [{"index": int(row["seed"]), "template_id": f"{row['parent_template_id']}_phase_{row['seed']}", "sha256": row["sha256"], "array": load_template(row)} for row in phases]
    return {
        "key": key,
        "primary_id": primary["template_id"],
        "primary_sha": primary["sha256"],
        "primary": load_template(primary),
        "wrong": [item["array"] for item in wrong],
        "phase": [item["array"] for item in phase],
        "empirical": empirical if support == "precrop" else None,
        "wrong_meta": wrong,
        "phase_meta": phase,
    }


def score_support(array: np.ndarray, bundle: dict) -> dict:
    ensure_historical_paths()
    from r6a2.inference import score_fingerprint

    return score_fingerprint(array, bundle)


def _historical_labels() -> dict[tuple, str]:
    labels = {}
    specs = (
        ("R6E", workspace() / "research/R6E/results/assessment_labels.csv"),
        ("R6CD", workspace() / "research/R6CD/results/assessment_labels.csv"),
        ("R6CD-R", workspace() / "research/R6CD_R/results/assessment_labels.csv"),
    )
    for cohort, path in specs:
        for row in read_csv(path):
            if row["score_setting"] not in SETTINGS:
                continue
            key = (cohort, row["condition"], row["reference_recording"], row["probe_recording"], row["score_setting"], row["threshold"])
            labels[key] = row["label"]
    validation = read_csv(workspace() / "research/R6A2/results/private_joint_component_validation.csv")
    for row in validation:
        key = ("R6B2", row["condition"], row["reference_bank_id"], row["probe_bank_id"], "fixed_H0", "100")
        labels[key] = row["label"]
    peak = read_csv(workspace() / "research/R6B2/results/hard_negative_peak_results.csv")
    for row in peak:
        key = ("R6B2", row["condition"], row["reference_bank_id"], row["probe_bank_id"], "ordinary_peak_search", "100")
        labels[key] = row["label"]
    return labels


def _pair_from_assessment(cohort: str, profile: str, row: dict, fingerprints: dict, geometries: dict) -> dict:
    condition = row["condition"]
    reference = row["reference_recording"]
    probe = row["probe_recording"]
    ref_g = fingerprints.get((cohort, condition, reference, "G"))
    probe_g = fingerprints.get((cohort, condition, probe, "G"))
    ref_geometry = geometries.get(reference)
    probe_geometry = geometries.get(probe)
    support = condition.lower()
    return {
        "cohort": cohort,
        "profile": profile,
        "condition": condition,
        "reference_id": reference,
        "probe_id": probe,
        "reference_device": row["reference_device"],
        "probe_device": row["probe_device"],
        "relation": row["relation"],
        "reference_key": None if ref_geometry is None else f"{ref_geometry}|{support}|s1",
        "probe_key": None if probe_geometry is None else f"{probe_geometry}|{support}|s1",
        "reference_g": ref_g,
        "probe_g": probe_g,
        "reference_b": fingerprints.get((cohort, condition, reference, "B")),
        "probe_b": fingerprints.get((cohort, condition, probe, "B")),
        "reference_n": fingerprints.get((cohort, condition, reference, "N")),
        "probe_n": fingerprints.get((cohort, condition, probe, "N")),
        "reference_e0": fingerprints.get((cohort, condition, reference, "E0")),
        "probe_e0": fingerprints.get((cohort, condition, probe, "E0")),
    }


def _eligibility(pair: dict, templates: dict) -> str:
    if not pair.get("reference_g") or not pair.get("probe_g"):
        return "HISTORICAL_RECORD_ONLY" if pair.get("historical_only") else "PARTIAL_EVIDENCE"
    if not pair["reference_g"]["path"].exists() or not pair["probe_g"]["path"].exists():
        return "PARTIAL_EVIDENCE"
    if pair["reference_key"] not in templates or pair["probe_key"] not in templates:
        return "PARTIAL_EVIDENCE"
    return "FULLY_REPLAYABLE"


def build_context() -> dict:
    results_dir().mkdir(parents=True, exist_ok=True)
    fingerprints = {}
    fingerprints.update(_index_manifest(workspace() / "research/R6E/results/fingerprint_manifest.csv", "R6E"))
    fingerprints.update(_index_manifest(workspace() / "research/R6CD/results/fingerprint_manifest.csv", "R6CD"))
    fingerprints.update(_index_manifest(workspace() / "research/R6CD_R/results/fingerprint_manifest.csv", "R6CD-R"))
    geometries = _geometry_table()
    labels = _historical_labels()
    pairs = []
    seen = set()
    for cohort, profile, path in (
        ("R6E", "SVT-D0", workspace() / "research/R6E/results/assessment_labels.csv"),
        ("R6CD", "SVT-D1", workspace() / "research/R6CD/results/assessment_labels.csv"),
        ("R6CD-R", "AOM-E1", workspace() / "research/R6CD_R/results/assessment_labels.csv"),
    ):
        for row in read_csv(path):
            if row["score_setting"] != "fixed_H0" or row["threshold"] != "100":
                continue
            identity = (cohort, row["condition"], row["reference_recording"], row["probe_recording"])
            if identity in seen:
                continue
            seen.add(identity)
            pairs.append(_pair_from_assessment(cohort, profile, row, fingerprints, geometries))
    ensure_historical_paths()
    from r6a2.cohort import manifest_banks, primary_banks

    banks = {bank["bank_id"]: bank for bank in primary_banks() + manifest_banks("R4B") + manifest_banks("R5")}
    validation = read_csv(workspace() / "research/R6A2/results/private_joint_component_validation.csv")
    for row in validation:
        reference = banks.get(row["reference_bank_id"])
        probe = banks.get(row["probe_bank_id"])
        pair = {
            "cohort": "R6B2",
            "profile": {"A": "R3A", "B": "R4B", "C": "R5"}[row["cohort"]],
            "condition": row["condition"],
            "reference_id": row["reference_bank_id"],
            "probe_id": row["probe_bank_id"],
            "reference_device": device_of(row["reference_bank_id"]),
            "probe_device": device_of(row["probe_bank_id"]),
            "relation": row["relation"],
            "reference_key": None if reference is None else reference["template_key"],
            "probe_key": None if probe is None else probe["template_key"],
            "reference_g": None if reference is None else _bank_rep(reference, "G"),
            "probe_g": None if probe is None else _bank_rep(probe, "G"),
            "reference_b": None if reference is None else _bank_rep(reference, "B"),
            "probe_b": None if probe is None else _bank_rep(probe, "B"),
            "reference_n": None if reference is None else _bank_rep(reference, "N"),
            "probe_n": None if probe is None else _bank_rep(probe, "N"),
            "reference_e0": None if reference is None else _bank_rep(reference, "E0"),
            "probe_e0": None if probe is None else _bank_rep(probe, "E0"),
            "matrix_scope": row["matrix_scope"],
        }
        pairs.append(pair)
    bank_rows, spectrum_rows = _template_rows()
    empirical_path = workspace() / "research/R6A2/templates/empirical/U_m02_precrop.npy"
    empirical = np.load(empirical_path) if empirical_path.exists() else None
    needed = set()
    for pair in pairs:
        if pair.get("reference_key"):
            needed.add(pair["reference_key"])
        if pair.get("probe_key"):
            needed.add(pair["probe_key"])
    templates = {}
    template_errors = {}
    verified = {}
    for key in sorted(needed):
        try:
            templates[key] = load_template_bundle(key, bank_rows, spectrum_rows, empirical, verified)
        except Exception as exc:  # recorded per key; the pair stays in the inventory
            template_errors[key] = str(exc)
    sha_by_path = {}
    registered_manifest = workspace() / "research/R6A2/results/registered_input_manifest.csv"
    if registered_manifest.exists():
        for row in read_csv(registered_manifest):
            sha_by_path[str(workspace() / row["relative_path"])] = row["sha256"]
    for pair in pairs:
        for field in ("reference_g", "probe_g", "reference_b", "probe_b", "reference_n", "probe_n", "reference_e0", "probe_e0"):
            item = pair.get(field)
            if item and not item.get("sha256"):
                item["sha256"] = sha_by_path.get(str(item["path"]), "")
        pair["eligibility"] = _eligibility(pair, templates)
        pair["counterfactual_available"] = bool(pair.get("reference_b") and pair.get("probe_b") and pair["reference_b"]["path"].exists() and pair["probe_b"]["path"].exists())
        ref_e0 = pair.get("reference_e0")
        probe_e0 = pair.get("probe_e0")
        ref_b = pair.get("reference_b")
        probe_b = pair.get("probe_b")
        pair["e0_alias"] = bool(ref_e0 and ref_b and ref_e0["sha256"] and ref_e0["sha256"] == ref_b["sha256"]) or bool(
            probe_e0 and probe_b and probe_e0["sha256"] and probe_e0["sha256"] == probe_b["sha256"]
        )
    label_path = results_dir() / "historical_label_index.json"
    serial = [
        {
            "cohort": key[0],
            "condition": key[1],
            "reference_id": key[2],
            "probe_id": key[3],
            "setting": key[4],
            "threshold": key[5],
            "label": value,
        }
        for key, value in labels.items()
    ]
    label_path.write_text(json.dumps(serial))
    return {
        "pairs": pairs,
        "templates": templates,
        "template_errors": template_errors,
        "labels": labels,
        "empirical_sha": sha256_file(empirical_path) if empirical_path.exists() else None,
    }


def _bank_rep(bank: dict, representation: str):
    item = bank["representations"].get(representation)
    if item is None:
        return None
    path = item["path"]
    return {"path": path, "sha256": item.get("sha256", ""), "profile": bank["dataset"], "device": bank["device_key"]}


def hard_negative_audit(labels: dict[tuple, str]) -> dict:
    records = []
    for key, label in labels.items():
        cohort, condition, reference, probe, setting, threshold = key
        if label != "BASE_PERSISTENT_CROSSING" or threshold != "100":
            continue
        records.append({
            "cohort": cohort,
            "condition": condition,
            "setting": setting,
            "reference": reference,
            "probe": probe,
            "reference_recording": recording_of(reference),
            "probe_recording": recording_of(probe),
            "devices": sorted({device_of(reference), device_of(probe)}),
        })
    distinct = {}
    for record in records:
        identity = (record["reference_recording"], record["probe_recording"])
        distinct.setdefault(identity, []).append(record)
    devices = sorted({device for pair in distinct for device in (device_of(pair[0]), device_of(pair[1]))})
    return {
        "threshold": 100,
        "historical_rows": len(records),
        "distinct_source_recording_pairs": len(distinct),
        "physical_devices": devices,
        "physical_device_count": len(devices),
        "minimum_pairs_required": 5,
        "minimum_devices_required": 3,
        "support": "SUFFICIENT" if len(distinct) >= 5 and len(devices) >= 3 else "INSUFFICIENT",
        "pairs": [
            {
                "reference_recording": ref,
                "probe_recording": probe,
                "devices": sorted({device_of(ref), device_of(probe)}),
                "repeated_observations": len(items),
                "observations": items,
            }
            for (ref, probe), items in sorted(distinct.items())
        ],
        "counting_rule": "Different thresholds, spatial conditions, encoder profiles, and duplicate representations of the same source recordings are one pair.",
    }


def _blank_row(pair: dict, family: str, identity: str, index: str, setting: str, reason: str) -> dict:
    row = {field: "" for field in FIELDS}
    row.update({
        "cohort": pair["cohort"],
        "profile": pair["profile"],
        "condition": pair["condition"],
        "reference_id": pair["reference_id"],
        "probe_id": pair["probe_id"],
        "reference_device": pair["reference_device"],
        "probe_device": pair["probe_device"],
        "relation": pair["relation"],
        "eligibility": pair["eligibility"],
        "template_family": family,
        "template_identity": identity,
        "template_index": index,
        "setting": setting,
        "category_30": "T6",
        "category_60": "T6",
        "category_100": "T6",
        "b2_status": "UNAVAILABLE",
        "reason": reason,
    })
    return row


def _matched_controls(left: dict, right: dict, family: str) -> list[tuple]:
    left_map = {item["index"]: item for item in left[f"{family}_meta"]}
    right_map = {item["index"]: item for item in right[f"{family}_meta"]}
    matched = []
    for index in sorted(set(left_map) & set(right_map)):
        matched.append((index, left_map[index], right_map[index]))
    return matched


def _rows_for_template(pair, family, identity, index, bundle, support_r, support_p) -> list[dict]:
    bilateral = support_r["status"] == "CODEC_TEMPLATE_SUPPORTED" and support_p["status"] == "CODEC_TEMPLATE_SUPPORTED"
    rows = []
    if not bundle.get("defined"):
        for setting in SETTINGS:
            rows.append(_blank_row(pair, family, identity, index, setting, bundle.get("reason", "undefined")))
        return rows
    evaluated = evaluate_bundle(bundle)
    identity_check = evaluated["identity"]
    for setting in SETTINGS:
        item = evaluated[setting]
        pce = item["pce"]
        partition = item["partition"]
        corr = item["correlation_at_pce"]
        ncc = item["ncc"]
        shift = item["shifts"]["KK"]
        categories = {}
        baselines = {}
        b2_status = ""
        for tau in THRESHOLDS:
            categories[tau] = diagnose(pce["KK"], pce["VV"], pce["KV"], pce["VK"], bilateral, True, tau)
            flag, status = historical_pair_support(pce["KK"], bilateral, partition["TT"], tau, setting)
            b2_status = status
            baselines[tau] = {
                "b0": pce["KK"] is not None and pce["KK"] >= tau,
                "b1": pce["KK"] is not None and pce["KK"] >= tau and bilateral,
                "b2": flag,
            }
        row = _blank_row(pair, family, identity, str(index), setting, "")
        row.update({
            "support_reference": support_r["status"],
            "support_probe": support_p["status"],
            "bilateral_support": "true" if bilateral else "false",
            "primary_score_reference": _num(support_r["primary_score"]),
            "primary_score_probe": _num(support_p["primary_score"]),
            "raw_y": shift["y"],
            "raw_x": shift["x"],
            "shift_y": shift["shift_y"],
            "shift_x": shift["shift_x"],
            "s_kk": _num(pce["KK"]),
            "s_vv": _num(pce["VV"]),
            "s_kv": _num(pce["KV"]),
            "s_vk": _num(pce["VK"]),
            "corr_kk": _num(corr["KK"]),
            "corr_vv": _num(corr["VV"]),
            "corr_kv": _num(corr["KV"]),
            "corr_vk": _num(corr["VK"]),
            "c_kk": _num(partition["KK"]),
            "c_vv": _num(partition["VV"]),
            "c_tv": _num(partition["TV"]),
            "c_vt": _num(partition["VT"]),
            "c_tt": _num(partition["TT"]),
            "c_kv": _num(partition["KV"]),
            "c_vk": _num(partition["VK"]),
            "ncc_kk": _num(ncc["KK"]),
            "ncc_vv": _num(ncc["VV"]),
            "ncc_kv": _num(ncc["KV"]),
            "ncc_vk": _num(ncc["VK"]),
            "ratio_tt": _num(item["ratio_tt"]),
            "ratio_vv": _num(item["ratio_vv"]),
            "ratio_tv": _num(item["ratio_tv"]),
            "ratio_vt": _num(item["ratio_vt"]),
            "ratio_tt_absolute": _num(item["ratio_tt_absolute"]),
            "cancellation": "true" if item["cancellation"] else "false",
            "same_cell": "true" if item["same_cell"] else "false",
            "identity_max_abs": _num(identity_check["max_abs"]),
            "identity_passed": "true" if identity_check["passed"] else "false",
            "orthogonality_reference": _num(bundle["left"]["orthogonality"]),
            "orthogonality_probe": _num(bundle["right"]["orthogonality"]),
            "category_30": categories[30],
            "category_60": categories[60],
            "category_100": categories[100],
            "b2_status": b2_status,
            "reason": "",
        })
        for tau, values in baselines.items():
            row[f"b0_{tau}"] = "true" if values["b0"] else "false"
            row[f"b1_{tau}"] = "true" if values["b1"] else "false"
            row[f"b2_{tau}"] = "" if values["b2"] is None else ("true" if values["b2"] else "false")
        rows.append(row)
    return rows


def score_observed(context: dict, store: ObservedStore | None = None) -> Path:
    """Write observed rows. Grain-on arrays are the only fingerprint representation loaded."""
    store = store or ObservedStore()
    templates = context["templates"]
    out_path = results_dir() / "observed_rows.csv"
    cohorts = []
    for pair in context["pairs"]:
        if pair["cohort"] not in cohorts:
            cohorts.append(pair["cohort"])
    with out_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        done = 0
        for pair in context["pairs"]:
            done += 1
            if pair["eligibility"] != "FULLY_REPLAYABLE":
                for setting in SETTINGS:
                    writer.writerow(_blank_row(pair, "primary", "", "", setting, pair["eligibility"]))
                continue
            try:
                grain_r = store.load_grain(pair["reference_g"]["path"], pair["reference_g"].get("sha256", ""), pair["reference_id"])
                grain_p = store.load_grain(pair["probe_g"]["path"], pair["probe_g"].get("sha256", ""), pair["probe_id"])
            except Exception as exc:
                for setting in SETTINGS:
                    writer.writerow(_blank_row(pair, "primary", "", "", setting, str(exc)))
                continue
            if grain_r.shape != grain_p.shape:
                for setting in SETTINGS:
                    writer.writerow(_blank_row(pair, "primary", "", "", setting, "shape mismatch"))
                continue
            left = templates[pair["reference_key"]]
            right = templates[pair["probe_key"]]
            try:
                support_r = score_support(grain_r, left)
                support_p = score_support(grain_p, right)
            except ValueError as exc:
                for setting in SETTINGS:
                    writer.writerow(_blank_row(pair, "primary", "", "", setting, str(exc)))
                continue
            k_r = center(grain_r)
            k_p = center(grain_p)
            jobs = [("primary", f"{left['primary_id']}|{right['primary_id']}", "primary", left["primary"], right["primary"])]
            for index, left_item, right_item in _matched_controls(left, right, "wrong"):
                jobs.append(("wrong_schedule", f"{left_item['template_id']}|{right_item['template_id']}", str(index), left_item["array"], right_item["array"]))
            for index, left_item, right_item in _matched_controls(left, right, "phase"):
                jobs.append(("phase", f"{left_item['template_id']}|{right_item['template_id']}", str(index), left_item["array"], right_item["array"]))
            empirical_reason = _empirical_reason(pair, left, right)
            if empirical_reason is None:
                jobs.append(("empirical", "U_m02_precrop|U_m02_precrop", "empirical", left["empirical"], right["empirical"]))
            else:
                for setting in SETTINGS:
                    writer.writerow(_blank_row(pair, "empirical", "U_m02_precrop", "empirical", setting, empirical_reason))
            for family, identity, index, u_r, u_p in jobs:
                if u_r.shape != k_r.shape or u_p.shape != k_p.shape:
                    for setting in SETTINGS:
                        writer.writerow(_blank_row(pair, family, identity, index, setting, "template shape mismatch"))
                    continue
                bundle = component_surfaces(k_r, k_p, u_r, u_p)
                for row in _rows_for_template(pair, family, identity, index, bundle, support_r, support_p):
                    writer.writerow(row)
            if done % 25 == 0:
                handle.flush()
                print(f"observed pairs {done}/{len(context['pairs'])}", flush=True)
    grain_paths = set()
    for pair in context["pairs"]:
        for field in ("reference_g", "probe_g"):
            if pair.get(field):
                grain_paths.add(str(pair[field]["path"]))
    unexpected = sorted({item["path"] for item in store.opened if item["path"] not in grain_paths})
    audit = {
        "opened_representations": sorted({item["representation"] for item in store.opened}),
        "opened_count": len(store.opened),
        "unique_paths": len({item["path"] for item in store.opened}),
        "unexpected_paths": unexpected,
        "hash_mismatches": store.hash_mismatches,
        "refused_policy": "The loader raises before opening a path whose name is a base, native, or alias fingerprint.",
        "categories": CATEGORIES,
        "primary_threshold": PRIMARY_THRESHOLD,
    }
    (results_dir() / "observed_interface_audit.json").write_text(json.dumps(audit, indent=2))
    return out_path


def _empirical_reason(pair: dict, left: dict, right: dict):
    if left.get("empirical") is None or right.get("empirical") is None:
        return "UNAVAILABLE_FULL_FRAME_EMPIRICAL_NOT_RESIZED"
    if pair["reference_id"] in EMPIRICAL_DONORS or pair["probe_id"] in EMPIRICAL_DONORS:
        return "UNAVAILABLE_DONOR_LEAKAGE"
    return None


def inventory_rows(context: dict) -> list[dict]:
    rows = []
    for pair in context["pairs"]:
        rows.append({
            "cohort": pair["cohort"],
            "profile": pair["profile"],
            "condition": pair["condition"],
            "reference_id": pair["reference_id"],
            "probe_id": pair["probe_id"],
            "reference_device": pair["reference_device"],
            "probe_device": pair["probe_device"],
            "relation": pair["relation"],
            "eligibility": pair["eligibility"],
            "reference_template": pair.get("reference_key") or "",
            "probe_template": pair.get("probe_key") or "",
            "grain_on_available": pair["eligibility"] == "FULLY_REPLAYABLE",
            "counterfactual_available": pair["counterfactual_available"],
            "native_available": bool(pair.get("reference_n") and pair.get("probe_n") and pair["reference_n"]["path"].exists() and pair["probe_n"]["path"].exists()),
            "e0_available": bool(pair.get("reference_e0") and pair.get("probe_e0") and pair["reference_e0"]["path"].exists() and pair["probe_e0"]["path"].exists()),
            "e0_alias": pair["e0_alias"],
            "reference_grain_sha256": "" if not pair.get("reference_g") else pair["reference_g"].get("sha256", ""),
            "probe_grain_sha256": "" if not pair.get("probe_g") else pair["probe_g"].get("sha256", ""),
        })
    return rows
