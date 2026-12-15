"""Historical comparison identities. Original R4A rows are copied. Added groups are registered here."""

from __future__ import annotations

from pathlib import Path

from r4a.metrics import relation_fields
from r4ar.common import ROOT, read_csv, relative_to_root, sha256_file
from r4ar.protocol import (
    EXPECTED_E0,
    EXPECTED_FACTORIAL,
    EXPECTED_ORIGINAL,
    EXPECTED_R2A_ARCHIVED,
    EXPECTED_R2A_ARCHIVED_E0,
    EXPECTED_R2A_ARCHIVED_FACTORIAL,
    EXPECTED_R2B_D1,
    EXPECTED_TOTAL,
)

IDENTITY_FIELDS = [
    "comparison_id",
    "catalog_origin",
    "study",
    "aggregation",
    "profile",
    "encoder",
    "family",
    "frames_reference",
    "frames_probe",
    "reference_id",
    "probe_id",
    "condition_a",
    "condition_b",
    "reference_model",
    "probe_model",
    "reference_cohort",
    "probe_cohort",
    "matrix_scope",
    "reference_role",
    "probe_role",
    "genuine",
    "same_model",
    "different_model",
    "same_model_impostor",
    "relation",
    "model_contrast_available",
    "ref_b",
    "ref_g",
    "probe_b",
    "probe_g",
    "ref_b_sha256",
    "ref_g_sha256",
    "probe_b_sha256",
    "probe_g_sha256",
    "e0_basis",
    "historical_score_table",
    "historical_join",
]


def build_identities() -> tuple[list[dict], list[dict]]:
    notes = []
    original = _original_rows()
    archived, archived_notes = _r2a_archived()
    notes.extend(archived_notes)
    d1, d1_notes = _r2b_d1()
    notes.extend(d1_notes)
    rows = original + archived + d1
    ids = [row["comparison_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise RuntimeError("comparison identifiers are not unique")
    counts = {
        "original": len(original),
        "r2a_archived": len(archived),
        "r2a_archived_factorial": sum(row["family"] == "factorial" for row in archived),
        "r2a_archived_e0": sum(row["family"] == "e0_control" for row in archived),
        "r2b_d1": len(d1),
        "total": len(rows),
        "factorial": sum(row["family"] == "factorial" for row in rows),
        "e0_control": sum(row["family"] == "e0_control" for row in rows),
    }
    expected = {
        "original": EXPECTED_ORIGINAL,
        "r2a_archived": EXPECTED_R2A_ARCHIVED,
        "r2a_archived_factorial": EXPECTED_R2A_ARCHIVED_FACTORIAL,
        "r2a_archived_e0": EXPECTED_R2A_ARCHIVED_E0,
        "r2b_d1": EXPECTED_R2B_D1,
        "total": EXPECTED_TOTAL,
        "factorial": EXPECTED_FACTORIAL,
        "e0_control": EXPECTED_E0,
    }
    if counts != expected:
        raise RuntimeError(f"coverage counts {counts} != {expected}")
    notes.append(_independent_e0_inventory())
    notes.append({"status": "coverage_counts", **counts})
    return rows, notes


def _original_rows() -> list[dict]:
    source = read_csv(ROOT / "research" / "R4A" / "results" / "registered_comparison_manifest.csv")
    if len(source) != EXPECTED_ORIGINAL:
        raise RuntimeError(f"R4A manifest has {len(source)} rows")
    fingerprints = {
        row["path"]: row["sha256"]
        for row in read_csv(ROOT / "research" / "R4A" / "results" / "input_fingerprint_manifest.csv")
    }
    rows = []
    for source_row in source:
        paths = {name: _resolve(source_row[name]) for name in ("ref_b", "ref_g", "probe_b", "probe_g")}
        if not all(path.exists() for path in paths.values()):
            raise RuntimeError(f"original fingerprint missing for {source_row['comparison_id']}")
        rows.append(_row(
            comparison_id=source_row["comparison_id"],
            catalog_origin="r4a_original",
            study=source_row["study"],
            aggregation=source_row["aggregation"],
            profile=source_row["profile"],
            encoder=source_row["encoder"],
            family=source_row["family"],
            frames_reference=int(source_row["frames_reference"]),
            frames_probe=int(source_row["frames_probe"]),
            reference_id=source_row["reference_id"],
            probe_id=source_row["probe_id"],
            condition_a="",
            condition_b="",
            reference_model=source_row["reference_model"],
            probe_model=source_row["probe_model"],
            reference_cohort=source_row["reference_cohort"],
            probe_cohort=source_row["probe_cohort"],
            matrix_scope=source_row["matrix_scope"],
            reference_role=source_row["reference_role"],
            probe_role=source_row["probe_role"],
            genuine=_bool(source_row["genuine"]),
            same_model=_bool(source_row["same_model"]),
            different_model=_bool(source_row["different_model"]),
            same_model_impostor=_bool(source_row["same_model_impostor"]),
            relation=source_row["relation"],
            model_contrast_available=_bool(source_row["model_contrast_available"]),
            paths=paths,
            sha=_sha_map(paths, fingerprints),
            e0_basis=source_row.get("e0_basis", ""),
            historical_score_table="research/R4A/results",
            historical_join="preserved_r4a_result",
        ))
    return rows


def _r2a_archived() -> tuple[list[dict], list[dict]]:
    table = ROOT / "research" / "R2A" / "results" / "archived_fingerprint_scores.csv"
    rows = read_csv(table)
    grouped = {}
    for row in rows:
        key = (row["device_a"], row["device_b"], row["encoder"], row["condition_a"], row["condition_b"], row["frames"])
        grouped.setdefault(key, {})[(row["mode_a"], row["mode_b"])] = row
    notes = []
    specs = []
    folder = ROOT / "research" / "R2A" / "fingerprints" / "archived"
    for key in sorted(grouped):
        modes = grouped[key]
        if set(modes) != {("off", "off"), ("on", "off"), ("off", "on"), ("on", "on")}:
            notes.append({"status": "incomplete_archived_group", "key": "|".join(key)})
            continue
        device_a, device_b, encoder, condition_a, condition_b, frames = key
        family = "e0_control" if (condition_a, condition_b) == ("E0", "E0") else "factorial"
        paths = {
            "ref_b": folder / f"{device_a}_{encoder}_{condition_a}_off_n{frames}.npy",
            "ref_g": folder / f"{device_a}_{encoder}_{condition_a}_on_n{frames}.npy",
            "probe_b": folder / f"{device_b}_{encoder}_{condition_b}_off_n{frames}.npy",
            "probe_g": folder / f"{device_b}_{encoder}_{condition_b}_on_n{frames}.npy",
        }
        if not all(path.exists() for path in paths.values()):
            notes.append({"status": "missing_archived_fingerprint", "key": "|".join(key)})
            continue
        fields = _vision_relation(device_a, device_b)
        basis = ""
        if family == "e0_control":
            same_reference = sha256_file(paths["ref_b"]) == sha256_file(paths["ref_g"])
            same_probe = sha256_file(paths["probe_b"]) == sha256_file(paths["probe_g"])
            basis = "equality_verified_alias_same_sha256" if same_reference and same_probe else "distinct_stored_on_and_off"
        specs.append(_row(
            comparison_id=f"R2A__archived_n{frames}__{encoder}__{family}__{device_a}_{condition_a}__{device_b}_{condition_b}",
            catalog_origin="r4ar_added",
            study="R2A",
            aggregation=f"archived_n{frames}",
            profile=encoder,
            encoder=encoder,
            family=family,
            frames_reference=int(frames),
            frames_probe=int(frames),
            reference_id=f"{device_a}_{condition_a}",
            probe_id=f"{device_b}_{condition_b}",
            condition_a=condition_a,
            condition_b=condition_b,
            reference_model=device_a,
            probe_model=device_b,
            reference_cohort="historical_registered",
            probe_cohort="historical_registered",
            matrix_scope="historical_registered",
            reference_role="archived_reference",
            probe_role="archived_probe",
            paths=paths,
            sha={name: sha256_file(path) for name, path in paths.items()},
            e0_basis=basis,
            historical_score_table=table.relative_to(ROOT).as_posix(),
            historical_join="device_a|device_b|encoder|condition_a|condition_b|frames|mode_a|mode_b",
            **fields,
        ))
    return specs, notes


def _r2b_d1() -> tuple[list[dict], list[dict]]:
    table = ROOT / "research" / "R2B" / "results" / "encoded_fingerprint_scores.csv"
    rows = [row for row in read_csv(table) if row["profile"] == "E1-Q28-D1" and row["matrix_kind"] == "same"]
    by_key = {}
    for row in rows:
        key = (row["profile"], row["prefix"], row["ref_device"], row["probe_device"], row["ref_mode"], row["probe_mode"], row["matrix_kind"])
        signature = (row["pce_fixed"], row["pce_peak"], row["shift_y"], row["shift_x"])
        if key in by_key and by_key[key] != signature:
            raise RuntimeError(f"D1 historical PCE conflict {key}")
        by_key[key] = signature
    groups = sorted({(row["prefix"], row["ref_device"], row["probe_device"]) for row in rows if row["mode_pair"] == "BB"})
    folder = ROOT / "research" / "R2B" / "fingerprints" / "encoded"
    specs = []
    notes = []
    for prefix, reference, probe in groups:
        paths = {
            "ref_b": folder / f"{reference}_flat_E1-Q28-D1_off_n{prefix}.npy",
            "ref_g": folder / f"{reference}_flat_E1-Q28-D1_on_n{prefix}.npy",
            "probe_b": folder / f"{probe}_outdoor_E1-Q28-D1_off_n{prefix}.npy",
            "probe_g": folder / f"{probe}_outdoor_E1-Q28-D1_on_n{prefix}.npy",
        }
        if not all(path.exists() for path in paths.values()):
            notes.append({"status": "missing_d1_fingerprint", "prefix": prefix, "reference_id": reference, "probe_id": probe})
            continue
        fields = _vision_relation(reference, probe)
        specs.append(_row(
            comparison_id=f"R2B__n{prefix}__E1-Q28-D1__factorial__{reference}__{probe}",
            catalog_origin="r4ar_added",
            study="R2B",
            aggregation=f"n{prefix}",
            profile="E1-Q28-D1",
            encoder="svt",
            family="factorial",
            frames_reference=int(prefix),
            frames_probe=int(prefix),
            reference_id=reference,
            probe_id=probe,
            condition_a="",
            condition_b="",
            reference_model=reference,
            probe_model=probe,
            reference_cohort="historical_registered",
            probe_cohort="historical_registered",
            matrix_scope="historical_registered",
            reference_role="flat",
            probe_role="outdoor",
            paths=paths,
            sha={name: sha256_file(path) for name, path in paths.items()},
            e0_basis="",
            historical_score_table=table.relative_to(ROOT).as_posix(),
            historical_join="profile|prefix|ref_device|probe_device|ref_mode|probe_mode|matrix_kind=same",
            **fields,
        ))
    return specs, notes


def _independent_e0_inventory() -> dict:
    rows = read_csv(ROOT / "research" / "R2A" / "results" / "independent_capture_fingerprint_scores.csv")
    selected = [row for row in rows if row["reference_kind"] == "E0" and row["probe_kind"] == "E0"]
    return {
        "status": "r2a_independent_e0e0_not_expanded",
        "rows": len(selected),
        "detail": "These rows are one mode pair. They are not expanded into artificial four-mode comparisons.",
    }


def _vision_relation(reference: str, probe: str) -> dict:
    fields = relation_fields(reference, probe, reference, probe)
    fields["same_model"] = fields["genuine"]
    fields["different_model"] = not fields["genuine"]
    fields["same_model_impostor"] = False
    fields["model_contrast_available"] = False
    if not fields["genuine"]:
        fields["relation"] = "different_device"
    return fields


def _row(**kwargs) -> dict:
    paths = kwargs.pop("paths")
    sha = kwargs.pop("sha")
    row = {name: kwargs.get(name, "") for name in IDENTITY_FIELDS}
    for name, path in paths.items():
        row[name] = relative_to_root(path)
        row[f"{name}_sha256"] = sha[name]
    return row


def _resolve(value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return ROOT / path


def _sha_map(paths: dict, known: dict) -> dict:
    output = {}
    for name, path in paths.items():
        relative = relative_to_root(path)
        absolute = str(path.resolve())
        digest = known.get(absolute) or known.get(relative) or known.get(str(path))
        output[name] = digest or sha256_file(path)
    return output


def _bool(value: str) -> bool:
    return value in ("true", "True", "1")
