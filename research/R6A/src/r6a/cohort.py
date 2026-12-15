"""Registered M02 development cohort. No other devices are addressable here."""

from __future__ import annotations

from .common import R3A_DECODED, R3A_FINGERPRINTS
from .protocol import DEVICES, REPRESENTATIONS


def fingerprint_path(stem: str, representation: str, suffix: str):
    return R3A_FINGERPRINTS / f"{stem}_{representation}_{suffix}.npy"


def primary_banks() -> list[dict]:
    banks = []
    for device in DEVICES:
        banks.append(
            {
                "bank_id": f"{device}_REF",
                "device": device,
                "kind": "reference",
                "sessions": 2,
                "recordings": ("R1", "R2"),
                "stem": device,
                "suffix": "ref192",
            }
        )
    for device in DEVICES:
        for probe in ("P1", "P2"):
            banks.append(
                {
                    "bank_id": f"{device}_{probe}",
                    "device": device,
                    "kind": "probe",
                    "sessions": 1,
                    "recordings": (probe,),
                    "stem": f"{device}_{probe}",
                    "suffix": "probe96",
                }
            )
    return banks


def recording_rows() -> list[dict]:
    rows = []
    for device in DEVICES:
        for recording in ("R1", "R2", "P1", "P2"):
            suffix = "recording96" if recording.startswith("R") else "probe96"
            rows.append(
                {
                    "recording_id": f"{device}_{recording}",
                    "device": device,
                    "recording": recording,
                    "stem": f"{device}_{recording}",
                    "suffix": suffix,
                }
            )
    return rows


def comparison_pairs() -> list[dict]:
    references = [bank for bank in primary_banks() if bank["kind"] == "reference"]
    probes = [bank for bank in primary_banks() if bank["kind"] == "probe"]
    pairs = []
    for reference in references:
        for probe in probes:
            pairs.append(
                {
                    "reference_bank": reference["bank_id"],
                    "probe_bank": probe["bank_id"],
                    "reference_device": reference["device"],
                    "probe_device": probe["device"],
                    "same_physical_device": reference["device"] == probe["device"],
                }
            )
    return pairs


def metadata_path(device: str, recording: str, condition: str):
    if condition == "E1":
        name = f"{device}_{recording}_E1-Q18-D0.json"
    elif condition == "E0":
        name = f"{device}_{recording}_E0-Q18.json"
    else:
        raise ValueError(condition)
    return R3A_DECODED / name


def allowed_identity_paths() -> set[str]:
    paths = set()
    for bank in primary_banks():
        for representation in REPRESENTATIONS:
            paths.add(str(fingerprint_path(bank["stem"], representation, bank["suffix"])))
    for recording in recording_rows():
        for representation in REPRESENTATIONS:
            paths.add(str(fingerprint_path(recording["stem"], representation, recording["suffix"])))
    return paths


def allowed_observed_paths() -> set[str]:
    return {str(fingerprint_path(bank["stem"], "G", bank["suffix"])) for bank in primary_banks()}


def allowed_private_fingerprint_paths() -> set[str]:
    paths = set()
    for bank in primary_banks():
        for representation in REPRESENTATIONS:
            paths.add(str(fingerprint_path(bank["stem"], representation, bank["suffix"])))
    return paths


def allowed_private_metadata_paths() -> set[str]:
    paths = set()
    for recording in recording_rows():
        paths.add(str(metadata_path(recording["device"], recording["recording"], "E1")))
        paths.add(str(metadata_path(recording["device"], recording["recording"], "E0")))
    return paths
