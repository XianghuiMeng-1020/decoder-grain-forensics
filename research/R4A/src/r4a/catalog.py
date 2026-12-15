"""Registered comparison lists. No scores are computed here."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from r4a.common import RESULTS, ROOT, parse_bool, read_csv, sha256_file, write_csv
from r4a.metrics import relation_fields
from r4a.protocol import WITNESS_SPECS

R3A_RESULTS = ROOT / "research" / "R3A" / "results"
R2A_FP = ROOT / "research" / "R2A" / "fingerprints" / "independent"
R2B_FP = ROOT / "research" / "R2B" / "fingerprints" / "encoded"


def build_catalog() -> tuple[list[dict], list[dict]]:
    from r3a.rules import ordered_devices, ordered_probes

    fingerprint_rows, fingerprint_index = _r3a_fingerprint_index()
    historical = _historical_r3a()
    specs: list[dict] = []
    notes: list[dict] = []
    for aggregation, ref_bank, probe_bank, ref_frames, probe_frames in (
        ("primary", "ref192", "probe96", 192, 96),
        ("secondary", "ref96", "probe48", 96, 48),
    ):
        for reference in ordered_devices():
            for probe in ordered_probes():
                specs.append(_r3a_spec(
                    fingerprint_index, historical, aggregation, ref_bank, probe_bank,
                    ref_frames, probe_frames, reference, probe, "factorial",
                ))
                specs.append(_r3a_spec(
                    fingerprint_index, historical, aggregation, ref_bank, probe_bank,
                    ref_frames, probe_frames, reference, probe, "e0_control",
                ))
    specs.extend(_r2b_specs(notes))
    specs.extend(_r2a_specs(notes))
    _write_fingerprint_manifest(fingerprint_rows, specs)
    _write_comparison_manifest(specs)
    return specs, notes


def _r3a_fingerprint_index() -> tuple[list[dict], dict]:
    rows = read_csv(R3A_RESULTS / "fingerprint_manifest.csv")
    index = {}
    for row in rows:
        path = ROOT / row["relative_path"]
        row = dict(row)
        row["path"] = path
        bank = row["bank"]
        if bank in ("ref192", "ref96"):
            key = (bank, row["representation"], row["device_key"])
        elif bank in ("probe96", "probe48"):
            key = (bank, row["representation"], row["recording_id"])
        else:
            continue
        if key in index:
            raise RuntimeError(f"duplicate R3A fingerprint key {key}")
        index[key] = row
    return rows, index


def _historical_r3a() -> dict:
    found = {}
    for name in ("primary_fingerprint_scores.csv", "secondary_aggregation_scores.csv"):
        for row in read_csv(R3A_RESULTS / name):
            key = (row["aggregation"], row["condition"], row["reference_device"], row["probe_recording"])
            found[key] = row
    return found


def _r3a_spec(index, historical, aggregation, ref_bank, probe_bank, ref_frames, probe_frames, reference, probe, family) -> dict:
    if family == "factorial":
        ref_rep, probe_rep = "B", "B"
        grain_rep = "G"
        condition = "GG"
    else:
        ref_rep = probe_rep = grain_rep = "E0"
        condition = "E0E0"
    ref_base = index[(ref_bank, ref_rep, reference)]
    probe_base = index[(probe_bank, probe_rep, probe)]
    if family == "factorial":
        ref_grain = index[(ref_bank, grain_rep, reference)]
        probe_grain = index[(probe_bank, grain_rep, probe)]
        e0_basis = ""
    else:
        ref_grain = ref_base
        probe_grain = probe_base
        b_ref = index[(ref_bank, "B", reference)]
        b_probe = index[(probe_bank, "B", probe)]
        e0_basis = "stored_E0_sha256_equals_B_and_no_distinct_E0_on_file"
        if ref_base["sha256"] != b_ref["sha256"] or probe_base["sha256"] != b_probe["sha256"]:
            e0_basis = "E0_sha256_does_not_equal_B"
    archived = historical.get((aggregation, "GG" if family == "factorial" else "E0E0", reference, probe), {})
    fields = relation_fields(reference, probe_base["device_key"], ref_base["model_id"], probe_base["model_id"])
    ref_cohort = _cohort(ref_base["model_id"])
    probe_cohort = _cohort(probe_base["model_id"])
    return _spec(
        study="R3A",
        aggregation=aggregation,
        profile="E1-Q18-D0" if family == "factorial" else "E0-Q18",
        encoder="",
        frames_reference=ref_frames,
        frames_probe=probe_frames,
        reference_id=reference,
        probe_id=probe,
        reference_model=ref_base["model_id"],
        probe_model=probe_base["model_id"],
        reference_cohort=ref_cohort,
        probe_cohort=probe_cohort,
        family=family,
        reference_role="enrollment_R1_R2",
        probe_role=probe_base["role"],
        ref_b=ref_base["path"],
        ref_g=ref_grain["path"],
        probe_b=probe_base["path"],
        probe_g=probe_grain["path"],
        ref_b_sha=ref_base["sha256"],
        ref_g_sha=ref_grain["sha256"],
        probe_b_sha=probe_base["sha256"],
        probe_g_sha=probe_grain["sha256"],
        e1_reference_bitstream_sha256=archived.get("e1_reference_bitstream_sha256", ""),
        e1_probe_bitstream_sha256=archived.get("e1_probe_bitstream_sha256", ""),
        e0_probe_bitstream_sha256=archived.get("e0_probe_bitstream_sha256", ""),
        historical_condition=condition,
        e0_basis=e0_basis,
        model_contrast_available=True,
        **fields,
    )


def _cohort(model_id: str) -> str:
    from r3a.rules import MODEL_BY_ID

    return MODEL_BY_ID[model_id]["cohort"]


def _r2b_specs(notes: list[dict]) -> list[dict]:
    rows = read_csv(ROOT / "research" / "R2B" / "results" / "encoded_fingerprint_scores.csv")
    specs = []
    seen = set()
    for row in rows:
        if row["mode_pair"] != "BB":
            continue
        profile = row["profile"]
        if profile not in ("E1-Q18-D0", "E1-Q28-D0", "E0-Q18", "E0-Q28"):
            notes.append({"study": "R2B", "status": "profile_not_registered_for_r4a", "profile": profile})
            continue
        prefix = int(row["prefix"])
        key = (profile, prefix, row["ref_device"], row["probe_device"])
        if key in seen:
            continue
        seen.add(key)
        family = "e0_control" if profile.startswith("E0") else "factorial"
        ref_b = R2B_FP / f"{row['ref_device']}_flat_{profile}_off_n{prefix}.npy"
        ref_g = R2B_FP / f"{row['ref_device']}_flat_{profile}_on_n{prefix}.npy"
        probe_b = R2B_FP / f"{row['probe_device']}_outdoor_{profile}_off_n{prefix}.npy"
        probe_g = R2B_FP / f"{row['probe_device']}_outdoor_{profile}_on_n{prefix}.npy"
        if not all(path.exists() for path in (ref_b, ref_g, probe_b, probe_g)):
            notes.append({
                "study": "R2B",
                "status": "missing_fingerprint",
                "profile": profile,
                "prefix": prefix,
                "reference_id": row["ref_device"],
                "probe_id": row["probe_device"],
                "ref_b_exists": ref_b.exists(),
                "ref_g_exists": ref_g.exists(),
                "probe_b_exists": probe_b.exists(),
                "probe_g_exists": probe_g.exists(),
            })
            continue
        fields = relation_fields(row["ref_device"], row["probe_device"], row["ref_device"], row["probe_device"])
        # VISION devices in this cohort are different camera models. same_model_impostor is not defined.
        fields["same_model"] = fields["genuine"]
        fields["different_model"] = not fields["genuine"]
        fields["same_model_impostor"] = False
        if not fields["genuine"]:
            fields["relation"] = "different_device"
        specs.append(_spec(
            study="R2B",
            aggregation=f"n{prefix}",
            profile=profile,
            encoder="svt",
            frames_reference=prefix,
            frames_probe=prefix,
            reference_id=row["ref_device"],
            probe_id=row["probe_device"],
            reference_model=row["ref_device"],
            probe_model=row["probe_device"],
            reference_cohort=row["cohort"],
            probe_cohort=row["cohort"],
            family=family,
            reference_role="flat",
            probe_role="outdoor",
            ref_b=ref_b,
            ref_g=ref_g,
            probe_b=probe_b,
            probe_g=probe_g,
            ref_b_sha="",
            ref_g_sha="",
            probe_b_sha="",
            probe_g_sha="",
            e1_reference_bitstream_sha256="",
            e1_probe_bitstream_sha256="",
            e0_probe_bitstream_sha256="",
            historical_condition="BB",
            e0_basis="distinct_E0_on_and_off_fingerprints" if family == "e0_control" else "",
            model_contrast_available=False,
            **fields,
        ))
    return specs


def _r2a_specs(notes: list[dict]) -> list[dict]:
    rows = read_csv(ROOT / "research" / "R2A" / "results" / "independent_capture_fingerprint_scores.csv")
    bb = {}
    gg = set()
    for row in rows:
        if row["workflow"] != "F2":
            continue
        key = (row["encoder"], int(row["frames"]), row["reference_device"], row["probe_device"])
        if row["reference_kind"] == "B" and row["probe_kind"] == "B":
            bb[key] = row
        if row["reference_kind"] == "G" and row["probe_kind"] == "G":
            gg.add(key)
    specs = []
    for key, row in sorted(bb.items()):
        encoder, frames, reference, probe = key
        if encoder not in ("svt", "aom"):
            continue
        if key not in gg:
            notes.append({"study": "R2A", "status": "gg_row_absent", "encoder": encoder, "frames": frames, "reference_id": reference, "probe_id": probe})
            continue
        ref_b = R2A_FP / f"{reference}_{encoder}_C_off_n{frames}.npy"
        ref_g = R2A_FP / f"{reference}_{encoder}_C_on_n{frames}.npy"
        probe_b = R2A_FP / f"probe_{probe}_{encoder}_E1_off_n{frames}.npy"
        probe_g = R2A_FP / f"probe_{probe}_{encoder}_E1_on_n{frames}.npy"
        if not all(path.exists() for path in (ref_b, ref_g, probe_b, probe_g)):
            notes.append({
                "study": "R2A",
                "status": "missing_fingerprint",
                "encoder": encoder,
                "frames": frames,
                "reference_id": reference,
                "probe_id": probe,
            })
            continue
        fields = relation_fields(reference, probe, reference, probe)
        fields["same_model"] = fields["genuine"]
        fields["different_model"] = not fields["genuine"]
        fields["same_model_impostor"] = False
        if not fields["genuine"]:
            fields["relation"] = "different_device"
        cohort = row.get("split_reference", "")
        specs.append(_spec(
            study="R2A",
            aggregation=f"n{frames}",
            profile=encoder,
            encoder=encoder,
            frames_reference=frames,
            frames_probe=frames,
            reference_id=reference,
            probe_id=probe,
            reference_model=reference,
            probe_model=probe,
            reference_cohort=cohort,
            probe_cohort=cohort,
            family="factorial",
            reference_role="flat_reference",
            probe_role="outdoor_probe",
            ref_b=ref_b,
            ref_g=ref_g,
            probe_b=probe_b,
            probe_g=probe_g,
            ref_b_sha="",
            ref_g_sha="",
            probe_b_sha="",
            probe_g_sha="",
            e1_reference_bitstream_sha256="",
            e1_probe_bitstream_sha256="",
            e0_probe_bitstream_sha256="",
            historical_condition="GG",
            e0_basis="R2A_has_no_separate_E0_on_fingerprint",
            model_contrast_available=False,
            **fields,
        ))
    e0_on = list(R2A_FP.glob("*_E0_on_*.npy"))
    notes.append({
        "study": "R2A",
        "status": "e0_on_fingerprint_count",
        "count": len(e0_on),
        "detail": "No distinct E0 grain-on fingerprint is used. A counterpart is not fabricated.",
    })
    return specs


def _spec(**kwargs) -> dict:
    ref_cohort = kwargs["reference_cohort"]
    probe_cohort = kwargs["probe_cohort"]
    if kwargs["study"] == "R3A":
        scope = "evaluation_only" if ref_cohort == "evaluation" and probe_cohort == "evaluation" else "includes_development"
    else:
        scope = "historical_registered"
    comparison_id = "__".join([
        kwargs["study"],
        kwargs["aggregation"],
        kwargs["profile"],
        kwargs["family"],
        kwargs["reference_id"],
        kwargs["probe_id"],
    ])
    availability = "A"
    if not all(Path(kwargs[name]).exists() for name in ("ref_b", "ref_g", "probe_b", "probe_g")):
        availability = "D"
    spec = dict(kwargs)
    spec["comparison_id"] = comparison_id
    spec["matrix_scope"] = scope
    spec["historical_availability"] = availability
    spec["witness_ids"] = _witness_ids(spec)
    return spec


def _witness_ids(spec: dict) -> str:
    found = []
    for item in WITNESS_SPECS:
        if item.get("availability_code"):
            continue
        if (
            item["study"] == spec["study"]
            and item["aggregation"] == spec["aggregation"]
            and item["reference_id"] == spec["reference_id"]
            and item["probe_id"] == spec["probe_id"]
            and item["family"] == spec["family"]
        ):
            found.append(item["witness_id"])
    return "|".join(found)


def _write_fingerprint_manifest(r3a_rows: list[dict], specs: list[dict]) -> None:
    used = {}
    for spec in specs:
        for role, key in (
            ("reference_base", "ref_b"),
            ("reference_grain_or_e0", "ref_g"),
            ("probe_base", "probe_b"),
            ("probe_grain_or_e0", "probe_g"),
        ):
            path = Path(spec[key])
            used.setdefault(str(path), {"path": path, "roles": set(), "studies": set(), "comparisons": 0})
            used[str(path)]["roles"].add(role)
            used[str(path)]["studies"].add(spec["study"])
            used[str(path)]["comparisons"] += 1
    r3a_by_path = {str(ROOT / row["relative_path"]): row for row in r3a_rows}
    rows = []
    for path_text, item in sorted(used.items()):
        path = item["path"]
        archived = r3a_by_path.get(path_text, {})
        array = np.load(path, mmap_mode="r")
        digest = sha256_file(path)
        rows.append({
            "path": str(path.relative_to(ROOT)),
            "sha256": digest,
            "archived_sha256": archived.get("sha256", ""),
            "sha256_matches_r3a_manifest": (digest == archived["sha256"]) if archived else "",
            "shape": "x".join(str(value) for value in array.shape),
            "dtype": str(array.dtype),
            "norm": float(np.linalg.norm(np.array(array, dtype=np.float64))),
            "studies": "|".join(sorted(item["studies"])),
            "roles": "|".join(sorted(item["roles"])),
            "comparison_count": item["comparisons"],
            "r3a_name": archived.get("name", ""),
            "representation": archived.get("representation", ""),
            "bank": archived.get("bank", ""),
        })
    write_csv(RESULTS / "input_fingerprint_manifest.csv", rows)


def _write_comparison_manifest(specs: list[dict]) -> None:
    rows = []
    for spec in specs:
        rows.append({
            "comparison_id": spec["comparison_id"],
            "study": spec["study"],
            "aggregation": spec["aggregation"],
            "profile": spec["profile"],
            "encoder": spec["encoder"],
            "family": spec["family"],
            "frames_reference": spec["frames_reference"],
            "frames_probe": spec["frames_probe"],
            "reference_id": spec["reference_id"],
            "probe_id": spec["probe_id"],
            "reference_model": spec["reference_model"],
            "probe_model": spec["probe_model"],
            "reference_cohort": spec["reference_cohort"],
            "probe_cohort": spec["probe_cohort"],
            "matrix_scope": spec["matrix_scope"],
            "reference_role": spec["reference_role"],
            "probe_role": spec["probe_role"],
            "genuine": spec["genuine"],
            "same_model": spec["same_model"],
            "different_model": spec["different_model"],
            "same_model_impostor": spec["same_model_impostor"],
            "relation": spec["relation"],
            "model_contrast_available": spec["model_contrast_available"],
            "historical_availability": spec["historical_availability"],
            "ref_b": str(Path(spec["ref_b"]).relative_to(ROOT)),
            "ref_g": str(Path(spec["ref_g"]).relative_to(ROOT)),
            "probe_b": str(Path(spec["probe_b"]).relative_to(ROOT)),
            "probe_g": str(Path(spec["probe_g"]).relative_to(ROOT)),
            "e1_reference_bitstream_sha256": spec["e1_reference_bitstream_sha256"],
            "e1_probe_bitstream_sha256": spec["e1_probe_bitstream_sha256"],
            "e0_probe_bitstream_sha256": spec["e0_probe_bitstream_sha256"],
            "e0_basis": spec["e0_basis"],
            "witness_ids": spec["witness_ids"],
        })
    write_csv(RESULTS / "registered_comparison_manifest.csv", rows)


def structural_expectations(specs: list[dict]) -> dict:
    def count(**wanted):
        return sum(1 for spec in specs if all(spec[key] == value for key, value in wanted.items()))

    return {
        "r3a_primary_factorial": count(study="R3A", aggregation="primary", family="factorial"),
        "r3a_secondary_factorial": count(study="R3A", aggregation="secondary", family="factorial"),
        "r3a_primary_e0": count(study="R3A", aggregation="primary", family="e0_control"),
        "r3a_primary_evaluation_factorial": count(study="R3A", aggregation="primary", family="factorial", matrix_scope="evaluation_only"),
        "r3a_primary_evaluation_different_device": sum(
            1 for spec in specs
            if spec["study"] == "R3A" and spec["aggregation"] == "primary" and spec["family"] == "factorial"
            and spec["matrix_scope"] == "evaluation_only" and not spec["genuine"]
        ),
        "witness_genuine": any(spec["witness_ids"] == "genuine" or spec["witness_ids"].startswith("genuine|") or "|genuine" in f"|{spec['witness_ids']}|" for spec in specs if spec["family"] == "factorial" and "genuine" in spec["witness_ids"].split("|")),
    }


def parse_manifest_bools(row: dict) -> dict:
    for key in ("genuine", "same_model", "different_model", "same_model_impostor", "model_contrast_available"):
        if key in row and isinstance(row[key], str):
            row[key] = parse_bool(row[key])
    return row
