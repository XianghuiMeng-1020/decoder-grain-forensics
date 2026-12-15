"""Non-scientific R6CD-R reporting closure. Original tables stay in place."""

from __future__ import annotations

import numpy as np

from .common import (
    CELLAR_LIBAOM_SHA,
    HISTORICAL_AOMENC_SHA,
    R6CD_R,
    RESULTS,
    ROOT,
    WORKING_LIBAOM_SHA,
    log,
    read_csv,
    sha256_file,
    write_csv,
    write_json,
)

QUANTITY = {
    "fixed_H0": "fixed_H0",
    "common_HGG": "common_HGG",
    "common_HBB": "common_HBB",
    "ordinary_peak_search": "independent_peak_search",
}
COORDINATE = {
    "fixed_H0": "signed_displacement_fixed_at_0_0",
    "common_HGG": "signed_displacement_of_GG_argmax_applied_to_every_component",
    "common_HBB": "signed_displacement_of_BB_argmax_applied_to_every_component",
    "ordinary_peak_search": "each_surface_uses_its_own_signed_argmax_displacement",
}
COMPONENT_NAME = {"H0": "fixed_H0", "HGG": "common_HGG", "HBB": "common_HBB"}


def reporting_closure() -> dict:
    original = read_csv(R6CD_R / "results" / "forensic_score_matrices.csv")
    reconciled = []
    relabeled = 0
    for row in original:
        setting = row["score_setting"]
        quantity = QUANTITY.get(setting, row.get("quantity"))
        if quantity != row.get("quantity"):
            relabeled += 1
        reconciled.append({
            **row,
            "quantity": quantity,
            "coordinate_representation": COORDINATE.get(setting, ""),
            "stored_shift_is_signed_displacement": True,
            "stored_shift_is_raw_fft_index": False,
            "pce_unchanged": True,
            "ncc_unchanged": True,
        })
    write_csv(RESULTS / "forensic_score_matrices_reconciled.csv", reconciled)
    components = read_csv(R6CD_R / "results" / "correlation_component_results.csv")
    joints = []
    for row in components:
        if row["coordinate"] not in COMPONENT_NAME:
            continue
        joints.append({
            "condition": row["condition"],
            "reference_device": row["reference_device"],
            "probe_device": row["probe_device"],
            "relation": row["relation"],
            "stored_coordinate": row["coordinate"],
            "coordinate": COMPONENT_NAME[row["coordinate"]],
            "true_joint": row["C_DD"],
            "C_BB": row["C_BB"],
            "C_DB": row["C_DB"],
            "C_BD": row["C_BD"],
            "C_GG": row["C_GG"],
            "evidence": "stored_r6cd_r_component_table",
            "independently_recomputed_in_r6e": False,
        })
    alignments = _alignments()
    write_csv(RESULTS / "private_ccev_validation_reconciled.csv", alignments + joints)
    toolchain = {
        "aomenc_sha256": HISTORICAL_AOMENC_SHA,
        "aomenc_identity": "recovered_historical_executable",
        "working_libaom_sha256": WORKING_LIBAOM_SHA,
        "historical_cellar_libaom_sha256": CELLAR_LIBAOM_SHA,
        "working_libaom_byte_identical_to_historical_cellar": False,
        "statement": "The recovered aomenc executable matches the audited Cellar hash. The local libaom dylib was install-name rewritten and re-signed, so it is not byte-identical to the historical Cellar library.",
    }
    write_json(RESULTS / "toolchain_provenance.json", toolchain)
    availability = {
        "r6cd_r_pce_ncc_cfea": "Verified by the PI from stored archives. R6E copies those stored numbers and does not recompute them.",
        "reconciled_quantity_labels": "Derived from the stored score_setting. Numerical PCE and NCC columns are copied.",
        "joint_contributions": "Copied from the stored CFEA component table. The previous filter looked for fixed_H0 and common_HGG, while the table stores H0, HGG and HBB.",
        "reference_side_alignments": "Recomputed in R6E from retained AOM-E1 fingerprints and the frozen primary template. The twelve historical reference recordings are preserved.",
        "probe_side_alignments": "Computed in R6E from retained probe fingerprints and the same frozen templates. No R6CD recording was encoded or decoded again.",
        "historical_r6b1_records_archive": "ABSENT unless an exact SHA-256 match is located. The unsplit handoff is a different file.",
    }
    write_json(RESULTS / "evidence_availability.json", availability)
    log(f"reporting closure relabeled {relabeled} quantity cells and exported {len(joints)} joint rows")
    return {
        "score_rows": len(reconciled),
        "quantity_cells_relabeled": relabeled,
        "joint_rows": len(joints),
        "alignment_rows": len(alignments),
        "reference_alignments": sum(row["side"] == "reference" for row in alignments),
        "probe_alignments": sum(row["side"] == "probe" for row in alignments),
        "original_score_csv_preserved": True,
        "working_libaom_byte_identical_to_historical_cellar": False,
    }


def _alignments() -> list[dict]:
    from r6a2.inference import projection_score

    manifest = read_csv(R6CD_R / "results" / "fingerprint_manifest.csv")
    by_key = {
        (row["condition"], row["recording_id"], row["representation"]): row
        for row in manifest
        if row["profile"] == "AOM-E1" and row["representation"] in {"B", "G"}
    }
    templates = read_csv(ROOT / "research" / "R6A2" / "manifests" / "template_bank_manifest.csv")
    primaries = {
        (row["geometry"], row["support"]): ROOT / row["relative_path"]
        for row in templates
        if row["role"] == "primary" and row["support"] in {"full_center", "full_common_origin"} and str(row["sessions"]) in {"1", "1.0"}
    }
    rows = []
    devices = ("FV_D04", "FV_D10", "FV_D19", "FV_D23", "FV_D15", "FV_D39")
    for condition in ("FULL_CENTER", "FULL_COMMON_ORIGIN"):
        support = "full_center" if condition == "FULL_CENTER" else "full_common_origin"
        for device in devices:
            geometry = "1280x720" if device == "FV_D15" else "1920x1080"
            template = np.load(primaries[(geometry, support)])
            for side, suffix in (("reference", "R1"), ("probe", "P1")):
                recording = f"{device}_{suffix}"
                grain = np.load(ROOT / by_key[(condition, recording, "G")]["relative_path"])
                base = np.load(ROOT / by_key[(condition, recording, "B")]["relative_path"])
                rows.append({
                    "recording_id": recording,
                    "condition": condition,
                    "side": side,
                    "true_change_alignment": projection_score(grain.astype(np.float64) - base.astype(np.float64), template),
                    "quantity": "private_alignment_to_unweighted_aggregate",
                    "template_sha256": sha256_file(primaries[(geometry, support)]),
                    "evidence": "recomputed_from_retained_fingerprints",
                    "independently_recomputed_in_r6e": True,
                })
    return rows
