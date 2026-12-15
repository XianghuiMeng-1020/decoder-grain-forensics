"""Registered R5 constants. Frozen before FloreView scientific outcomes."""

from __future__ import annotations

ATOL = 1e-8
RTOL = 1e-10
THRESHOLDS = (30, 60, 100)
WIDTH = 640
HEIGHT = 384
HALF_WIDTH = 320
HALF_HEIGHT = 192
SKIP_FRAMES = 16
KEEP_FRAMES = 96
FRAME_END = SKIP_FRAMES + KEEP_FRAMES - 1
FRAME_POSITIONS = (0, 31, 63, 95)
COMMON_ORIGIN = (128, 128)
FPS = 15
THREADS = 1
BUDGET_SECONDS = 4 * 60 * 60
SEND_LIMIT = 450 * 1024 * 1024
HARD_ZIP_LIMIT = 500_000_000
PRNU_COMMIT = "91e1585a39287e26f9e770b71cf9124c35d9248d"
SVT_EXPECTED = "SVT-AV1 Encoder Lib v4.3.0"
SELECTION_SALT = "PRIV12-R5-FLOREVIEW-271207"
MAX_SELECTED_RECORDINGS = 12
MAX_ATTEMPTS_PER_LOCATION = 8
MIN_FRAMES = 112

ANCHORS = {
    "R4B_handoff": {
        "relative": "PRIV12_R4B_PI_HANDOFF.zip",
        "bytes": 261369728,
        "sha256": "8c54d1cdffba663d4ae1c9a1175dbe2ade6ee99f5c7b1f9f20f2ada27d4452b0",
    },
    "R4B_freeze": {
        "relative": "research/R4B/r4b_frozen_implementation.zip",
        "bytes": 397484,
        "sha256": "4917b082fce0b91f0f44f5520d4d5e33045596044e385273310d32edf70cc050",
    },
    "R4AR_handoff": {
        "relative": "PRIV12_R4AR_PI_HANDOFF.zip",
        "bytes": 34613751,
        "sha256": "7e3480297029fda58de61be3921041df6392ec4ccd1dbe5cfb09c2daa22680be",
    },
    "R3A_handoff": {
        "relative": "PRIV12_R3A_PI_HANDOFF.zip",
        "bytes": 395867915,
        "sha256": "9c64f547ed0312e370b56d803a0858b633d5553d7294e48deeddc507332d45e8",
    },
}

LOCAL_SUPPLEMENTS = {
    "PRIV12_R4B_REPLAY_CROPS_ORIGIN_A.zip": {
        "bytes": 460149252,
        "sha256": "d0f27a08bab120e6abae9f0490b52cf64a84e2a310db74bc65c6748fdcb60ffa",
    },
    "PRIV12_R4B_REPLAY_CROPS_DELIVERY.zip": {
        "bytes": 393302800,
        "sha256": "9916964d108e7057c5c1371a3b8cee65ed5251e410b5b873a503d5eb1c75c7fd",
    },
}

DEVICES = (
    {"key": "FV_D04", "official": "D04_Xiaomi_RedmiNote8T", "model": "Xiaomi_RedmiNote8T", "group": "X", "short": "D04"},
    {"key": "FV_D10", "official": "D10_Xiaomi_RedmiNote8T", "model": "Xiaomi_RedmiNote8T", "group": "X", "short": "D10"},
    {"key": "FV_D19", "official": "D19_Google_Pixel3a", "model": "Google_Pixel3a", "group": "G", "short": "D19"},
    {"key": "FV_D23", "official": "D23_Google_Pixel3a", "model": "Google_Pixel3a", "group": "G", "short": "D23"},
    {"key": "FV_D15", "official": "D15_Motorola_MotoG5", "model": "Motorola_MotoG5", "group": "M", "short": "D15"},
    {"key": "FV_D39", "official": "D39_Motorola_MotoG5", "model": "Motorola_MotoG5", "group": "M", "short": "D39"},
)

PROFILES = (
    {"id": "E0-Q18", "crf": 18, "film_grain": 0, "denoise": None, "family": "E0", "condition": "F0"},
    {"id": "E1-Q18-D0", "crf": 18, "film_grain": 8, "denoise": 0, "family": "E1", "condition": "F1"},
)

CONDITIONS = (
    "FULL_CENTER",
    "FULL_COMMON_ORIGIN",
    "FULL_CENTER_HALF",
    "DELIVERY_CENTER",
)

REPLAY_RECORDINGS = ("FV_D04_R1", "FV_D10_P1")

DATASET_INDEX = "https://lesc.dinfo.unifi.it/FloreView/FloreView_Dataset.txt"
README_URL = "https://lesc.dinfo.unifi.it/FloreView/readme.md"
STATISTICS_URL = "https://lesc.dinfo.unifi.it/FloreView/FloreView_Statistics.txt"
PAPER_PAGE = "https://lesc.dinfo.unifi.it/papers/floreview/"
DOI = "10.1109/ACCESS.2023.3321991"
LICENSE = "CC BY-SA 4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by-sa/4.0/"
