"""Registered banks and geometry hypotheses. This module does not score fingerprints."""

from __future__ import annotations

import hashlib
from pathlib import Path

from .common import ROOT, read_csv
from .protocol import (
    CROP_HEIGHT,
    CROP_WIDTH,
    COMMON_ORIGIN,
    CONDITION_SLOTS,
    COHORT_SLOTS,
    DEVELOPMENT_DEVICES,
    EVALUATION_DEVICES,
    HEIGHT,
    R4B_CONDITIONS,
    R5_CONDITIONS,
    REPRESENTATION_SLOTS,
    TOKEN_PREFIX,
    WIDTH,
)

ACID_DEVICES = DEVELOPMENT_DEVICES + EVALUATION_DEVICES
REPRESENTATIONS = ("N", "B", "G", "E0")


def token_for(bank_id: str, representation: str) -> str:
    payload = f"{TOKEN_PREFIX}|{bank_id}|{representation}".encode()
    return hashlib.sha256(payload).hexdigest()[:32]


def even_center_crop(display_width: int, display_height: int) -> tuple[int, int]:
    if CROP_WIDTH > display_width or CROP_HEIGHT > display_height:
        raise ValueError(f"crop does not fit {display_width}x{display_height}")
    x = ((display_width - CROP_WIDTH) // 2) // 2 * 2
    y = ((display_height - CROP_HEIGHT) // 2) // 2 * 2
    if x < 0 or y < 0 or x % 2 or y % 2:
        raise ValueError("crop origin is not an even non-negative coordinate")
    return x, y


def geometry_key(width: int, height: int) -> str:
    return f"{int(width)}x{int(height)}"


def cohort_name(device_key: str, dataset: str) -> str:
    if dataset == "R5":
        return "confirmation"
    if device_key in DEVELOPMENT_DEVICES:
        return "development"
    if device_key in EVALUATION_DEVICES:
        return "evaluation"
    raise ValueError(f"unregistered device {device_key}")


def load_geometry(path: Path) -> dict[str, dict]:
    rows = {}
    for row in read_csv(path):
        width = int(row["displayed_width"])
        height = int(row["displayed_height"])
        expected_x, expected_y = even_center_crop(width, height)
        observed_x = int(row["crop_x"])
        observed_y = int(row["crop_y"])
        origin_x = int(row["common_origin_x"])
        origin_y = int(row["common_origin_y"])
        if (observed_x, observed_y) != (expected_x, expected_y):
            raise ValueError(
                f"{row['recording_id']} crop {(observed_x, observed_y)} does not match even center {(expected_x, expected_y)}"
            )
        if (origin_x, origin_y) != COMMON_ORIGIN:
            raise ValueError(f"{row['recording_id']} common origin is not {COMMON_ORIGIN}")
        rows[row["recording_id"]] = {
            "recording_id": row["recording_id"],
            "displayed_width": width,
            "displayed_height": height,
            "geometry": geometry_key(width, height),
            "crop_x": observed_x,
            "crop_y": observed_y,
            "origin_x": origin_x,
            "origin_y": origin_y,
        }
    return rows


def _shape(text: str) -> tuple[int, int]:
    height, width = text.lower().split("x")
    return int(height), int(width)


def primary_banks() -> list[dict]:
    banks = []
    for device in ACID_DEVICES:
        group = cohort_name(device, "R4B")
        model = device.split("_")[0]
        banks.append(
            _bank(
                bank_id=f"{device}_REF",
                dataset="R3A",
                cohort="A",
                device_key=device,
                model_id=model,
                cohort_name=group,
                role="REF",
                condition="PRIMARY_PRECROP",
                sessions=2,
                stem=f"{device}",
                suffix="ref192",
            )
        )
        for probe in ("P1", "P2"):
            banks.append(
                _bank(
                    bank_id=f"{device}_{probe}",
                    dataset="R3A",
                    cohort="A",
                    device_key=device,
                    model_id=model,
                    cohort_name=group,
                    role=probe,
                    condition="PRIMARY_PRECROP",
                    sessions=1,
                    stem=f"{device}_{probe}",
                    suffix="probe96",
                )
            )
    return banks


def _bank(**fields) -> dict:
    representations = {}
    for representation in REPRESENTATIONS:
        relative = f"research/R3A/fingerprints/primary/{fields['stem']}_{representation}_{fields['suffix']}.npy"
        path = ROOT / relative
        representations[representation] = {"relative_path": relative, "path": path}
    fields["representations"] = representations
    fields["template_key"] = f"precrop|s{fields['sessions']}"
    fields["geometry"] = "640x384"
    fields["hypothesis_complete"] = True
    fields["exploratory_delivery"] = False
    return fields


def manifest_banks(dataset: str) -> list[dict]:
    if dataset == "R4B":
        manifest = ROOT / "research" / "R4B" / "results" / "fingerprint_manifest.csv"
        geometry = load_geometry(ROOT / "research" / "R4B" / "results" / "full_resolution_geometry_manifest.csv")
        conditions = R4B_CONDITIONS
        cohort = "B"
    elif dataset == "R5":
        manifest = ROOT / "research" / "R5" / "results" / "fingerprint_manifest.csv"
        geometry = load_geometry(ROOT / "research" / "R5" / "results" / "full_resolution_geometry_manifest.csv")
        conditions = R5_CONDITIONS
        cohort = "C"
    else:
        raise ValueError(dataset)
    grouped: dict[tuple, dict] = {}
    for row in read_csv(manifest):
        if row["condition"] not in conditions or row["role"] not in ("R1", "P1"):
            continue
        recording = row["recording_id"]
        key = (recording, row["condition"])
        bank = grouped.get(key)
        if bank is None:
            geo = geometry.get(recording)
            if geo is None and row["condition"] != "PRECROP_CENTER":
                raise ValueError(f"missing registered geometry for {recording}")
            geometry_name = "640x384" if row["condition"] == "PRECROP_CENTER" else geo["geometry"]
            bank = {
                "bank_id": f"{recording}|{row['condition']}",
                "dataset": dataset,
                "cohort": cohort,
                "device_key": row["device_key"],
                "model_id": row["model_id"],
                "cohort_name": row.get("cohort") or cohort_name(row["device_key"], dataset),
                "role": row["role"],
                "condition": row["condition"],
                "sessions": 1,
                "recording_id": recording,
                "geometry": geometry_name,
                "displayed_width": None if geo is None else geo["displayed_width"],
                "displayed_height": None if geo is None else geo["displayed_height"],
                "crop_x": None if geo is None else geo["crop_x"],
                "crop_y": None if geo is None else geo["crop_y"],
                "representations": {},
                "hypothesis_complete": True,
                "exploratory_delivery": row["condition"] == "DELIVERY_CENTER",
                "template_key": template_key(row["condition"], geometry_name, 1),
            }
            grouped[key] = bank
        relative = row["relative_path"]
        bank["representations"][row["representation"]] = {
            "relative_path": relative,
            "path": ROOT / relative,
            "sha256": row["sha256"],
            "shape": _shape(row["shape"]),
        }
    return list(grouped.values())


def template_key(condition: str, geometry: str, sessions: int) -> str:
    if condition in ("PRIMARY_PRECROP", "PRECROP_CENTER"):
        return f"precrop|s{sessions}"
    support = "full_center" if condition == "DELIVERY_CENTER" else condition.lower()
    return f"{geometry}|{support}|s{sessions}"


def relation(reference: dict, probe: dict) -> str:
    if reference["device_key"] == probe["device_key"]:
        return "genuine"
    if reference["model_id"] == probe["model_id"]:
        return "same_model_impostor"
    return "different_model_impostor"


def matrix_scope(reference: dict, probe: dict) -> str:
    left = reference["cohort_name"]
    right = probe["cohort_name"]
    if left == right == "evaluation":
        return "evaluation_only"
    if left == right == "confirmation":
        return "confirmation_cohort"
    if left == right == "development":
        return "development_only"
    return "includes_development"


def pairs_for(banks: list[dict]) -> list[dict]:
    references = [bank for bank in banks if bank["role"] in ("REF", "R1")]
    probes = [bank for bank in banks if bank["role"] in ("P1", "P2")]
    pairs = []
    for reference in references:
        for probe in probes:
            if reference["cohort"] != probe["cohort"] or reference["condition"] != probe["condition"]:
                continue
            if reference["cohort"] != "A" and reference["role"] == "R1" and probe["role"] != "P1":
                continue
            kind = relation(reference, probe)
            pairs.append(
                {
                    "reference": reference,
                    "probe": probe,
                    "relation": kind,
                    "genuine": kind == "genuine",
                    "same_model": reference["model_id"] == probe["model_id"],
                    "matrix_scope": matrix_scope(reference, probe),
                    "condition": reference["condition"],
                    "cohort": reference["cohort"],
                }
            )
    return pairs


def hypothesis_row(bank: dict) -> dict:
    complete = bool(bank["hypothesis_complete"])
    return {
        "bank_id": bank["bank_id"],
        "cohort": bank["cohort"],
        "condition": bank["condition"],
        "condition_slot": CONDITION_SLOTS[bank["condition"]],
        "cohort_slot": COHORT_SLOTS[bank["cohort"]],
        "device_key": bank["device_key"],
        "model_id": bank["model_id"],
        "role": bank["role"],
        "sessions": bank["sessions"],
        "codec_family": "AV1",
        "codec_implementation_hypothesis": "SVT-AV1 film-grain synthesis with the frozen R6A neutral parameters",
        "session_position_hypothesis": "primary schedule offset 0; two restarted sessions for R3A reference banks and one session otherwise",
        "original_codec_geometry": bank["geometry"],
        "spatial_support": support_text(bank),
        "template_key": bank["template_key"],
        "hypothesis_complete": complete,
        "exploratory_delivery": bank["exploratory_delivery"],
        "delivery_note": (
            "upstream full-center template is a hypothesis about retained structure, not a fitted delivery template"
            if bank["exploratory_delivery"]
            else ""
        ),
    }


def support_text(bank: dict) -> str:
    condition = bank["condition"]
    if condition in ("PRIMARY_PRECROP", "PRECROP_CENTER"):
        return f"historical {WIDTH}x{HEIGHT} pre-crop template"
    if condition == "FULL_CENTER":
        return f"even center crop {bank['crop_x']},{bank['crop_y']} {CROP_WIDTH}x{CROP_HEIGHT} from {bank['geometry']}"
    if condition == "FULL_COMMON_ORIGIN":
        return f"absolute origin {COMMON_ORIGIN[0]},{COMMON_ORIGIN[1]} {CROP_WIDTH}x{CROP_HEIGHT} from {bank['geometry']}"
    if condition == "FULL_CENTER_HALF":
        return f"2x2 area mean of the even center crop from {bank['geometry']}"
    if condition == "DELIVERY_CENTER":
        return f"upstream even center crop template from {bank['geometry']}"
    raise ValueError(condition)


def missing_representation_rows(banks: list[dict]) -> list[dict]:
    rows = []
    for bank in banks:
        for representation in REPRESENTATIONS:
            if representation not in bank["representations"]:
                rows.append(
                    {
                        "bank_id": bank["bank_id"],
                        "representation": representation,
                        "status": "UNAVAILABLE",
                        "reason": "representation is not in the historical fingerprint manifest",
                    }
                )
    return rows
