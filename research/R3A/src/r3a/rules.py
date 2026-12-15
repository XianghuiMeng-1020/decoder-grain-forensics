"""Registered R3A constants. Frozen before external-evaluation outcomes."""

from __future__ import annotations

SELECTION_SALT = "PRIV12-R3A-271203"
WIDTH = 640
HEIGHT = 384
SKIP_FRAMES = 16
KEEP_FRAMES = 96
MIN_FRAMES = SKIP_FRAMES + KEEP_FRAMES
SECONDARY_FRAMES = 48
FPS = 15
FRAME_POSITIONS = (0, 31, 63, 95)
QUALIFY_PCE = 100.0
QUALIFY_RATIO = 2.0
THRESHOLDS = (30, 60, 100)
EXCLUSION_CARDINALITY = 121
BUDGET_SECONDS = 4 * 60 * 60

MODELS = (
    {"model_id": "M02", "model_name": "Huawei Honor 6X", "archive": "M02_Huawei_Honor_6X.tar.gz", "cohort": "development"},
    {"model_id": "M03", "model_name": "Kodak Ektra", "archive": "M03_Kodak_Ektra.tar.gz", "cohort": "evaluation"},
    {"model_id": "M05", "model_name": "Moto E4", "archive": "M05_Moto_E4.tar.gz", "cohort": "evaluation"},
    {"model_id": "M07", "model_name": "Samsung Galaxy J7 Pro", "archive": "M07_Samsung_Galaxy_J7_Pro.tar.gz", "cohort": "evaluation"},
)
MODEL_BY_ID = {item["model_id"]: item for item in MODELS}
DEVICE_LABELS = ("A", "B")
ROLES = ("R1", "R2", "P1", "P2")
ENROLLMENT_ROLES = ("R1", "R2")
PROBE_ROLES = ("P1", "P2")
REPRESENTATIONS = ("N", "B", "G", "E0")
CONDITIONS = ("NN", "NB", "NG", "E0E0", "BB", "GB", "BG", "GG")
FACTORIAL = ("BB", "GB", "BG", "GG")

PROFILES = (
    {"id": "E0-Q18", "crf": 18, "film_grain": 0, "denoise": None, "family": "E0"},
    {"id": "E1-Q18-D0", "crf": 18, "film_grain": 8, "denoise": 0, "family": "E1"},
)

REPLAY_CASES = (
    {"model_id": "M02", "device_id": "A", "role": "R1"},
    {"model_id": "M02", "device_id": "B", "role": "P1"},
    {"model_id": "M03", "device_id": "A", "role": "R1"},
    {"model_id": "M03", "device_id": "B", "role": "P1"},
    {"model_id": "M07", "device_id": "A", "role": "P2"},
)

VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".3gp", ".mts", ".webm"}
HISTORICAL_SHA256 = {
    "P0": "823103221c2d3129383ec196876470ad552f27b301ee9159e86015d773852eb1",
    "R0_R1A": "26f3695de846bd20cea68d6b87e4787cb0ca6e437ee148fa224e2c6218c4db34",
    "R1B": "fa74a98b5c6c1085f2fbc7716ef8fcdd403e5c6ff7bbdabec1814dbbe37ff280",
    "R2A": "bfa357b966f8d48b44833fe0e67763509f7ea0064f48fdf064d9f7f45a129566",
    "R2B_full": "f40c61df00cdf08b0e9de3270e66f19cbdd4e2e905e2ab0307c89241f2131690",
    "R2B_review": "5e73c36938c5b14ca87a179c886268e37ac7dff4b924991cb47f180f94b65519",
    "R2BR": "5f4bd788a4975e39fd9aee90138986407cf35ca1f71476469c9818f2a4abcb6d",
}
R2BR_BYTES = 361447

CONDITION_REPRESENTATION = {
    "NN": ("N", "N"),
    "NB": ("N", "B"),
    "NG": ("N", "G"),
    "E0E0": ("E0", "E0"),
    "BB": ("B", "B"),
    "GB": ("G", "B"),
    "BG": ("B", "G"),
    "GG": ("G", "G"),
}


def device_key(model_id: str, device_id: str) -> str:
    return f"{model_id}_{device_id}"


def recording_id(model_id: str, device_id: str, role: str) -> str:
    return f"{model_id}_{device_id}_{role}"


def ordered_devices(cohort: str | None = None) -> list[str]:
    rows = []
    for model in MODELS:
        if cohort is not None and model["cohort"] != cohort:
            continue
        for device_id in DEVICE_LABELS:
            rows.append(device_key(model["model_id"], device_id))
    return rows


def ordered_probes(cohort: str | None = None) -> list[str]:
    rows = []
    for model in MODELS:
        if cohort is not None and model["cohort"] != cohort:
            continue
        for device_id in DEVICE_LABELS:
            for role in PROBE_ROLES:
                rows.append(recording_id(model["model_id"], device_id, role))
    return rows
