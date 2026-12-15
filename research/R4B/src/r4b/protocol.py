"""Registered R4B constants. Frozen before evaluation-device outcomes."""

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
PRESET = 6
THREADS = 1
H264_PRESET = "fast"
H264_CRF = 23
BUDGET_SECONDS = 4 * 60 * 60
SEND_LIMIT = 450 * 1024 * 1024
PRNU_COMMIT = "91e1585a39287e26f9e770b71cf9124c35d9248d"
WAVELET = "db4"
LEVELS = 4
SIGMA = 5.0
EXCLUSION_CARDINALITY = 121
SVT_EXPECTED = "SVT-AV1 Encoder Lib v4.3.0"

ANCHORS = {
    "R4AR_handoff": {
        "relative": "PRIV12_R4AR_PI_HANDOFF.zip",
        "bytes": 34613751,
        "sha256": "7e3480297029fda58de61be3921041df6392ec4ccd1dbe5cfb09c2daa22680be",
    },
    "R4AR_freeze": {
        "relative": "research/R4AR/r4ar_frozen_implementation.zip",
        "bytes": None,
        "sha256": "11034124ae7d96b1cc03fa71e891a3fa69d4ddfdfd7b1374e620ed8f82e68899",
    },
    "R4A_handoff": {
        "relative": "PRIV12_R4A_PI_HANDOFF.zip",
        "bytes": 57124258,
        "sha256": "2e81182abfaa60c1f33013f0467c723640e2ea79146c9107be7e8536a40b4661",
    },
    "R3A_handoff": {
        "relative": "PRIV12_R3A_PI_HANDOFF.zip",
        "bytes": 395867915,
        "sha256": "9c64f547ed0312e370b56d803a0858b633d5553d7294e48deeddc507332d45e8",
    },
    "R3A_canonical_replay": {
        "relative": "PRIV12_R3A_REPLAY_CANONICAL.zip",
        "bytes": 247943035,
        "sha256": "662e63a3b7cb50049cee96e4c6329a1063e6ccc8d7787f88ef5b37fbeb86f3b2",
    },
    "R3A_w2_slices": {
        "relative": "PRIV12_R3A_REPLAY_W2_SLICES.zip",
        "bytes": 110364384,
        "sha256": "8271ac94933aaf67dd0ec797c1d35838b526dba46cd9fc5381b102bc8a35b0a3",
    },
}

SUMMARY_ZIP_SHA = "58f71b500b2912dd10e4f9ad9fad39ef7c2f5481379926c7e653f9da1932e563"
SUMMARY_WORKSPACE_SHA = "a7f326c531d118eb49e567b8d015c1ecfbad07aab069b733e1fa6a5e058190c1"

DEVICES = ("M02_A", "M02_B", "M03_A", "M03_B", "M05_A", "M05_B", "M07_A", "M07_B")
EVALUATION_DEVICES = ("M03_A", "M03_B", "M05_A", "M05_B", "M07_A", "M07_B")
DEVELOPMENT_DEVICES = ("M02_A", "M02_B")
ROLES = ("R1", "P1")
REPLAY_RECORDINGS = ("M02_A_R1", "M02_B_P1", "M03_A_R1", "M03_B_P1", "M05_A_P1")

PROFILES = (
    {"id": "E0-Q18", "crf": 18, "film_grain": 0, "denoise": None, "family": "E0", "condition": "F0"},
    {"id": "E1-Q18-D0", "crf": 18, "film_grain": 8, "denoise": 0, "family": "E1", "condition": "F1"},
)

CONDITIONS = (
    "PRECROP_CENTER",
    "FULL_CENTER",
    "FULL_COMMON_ORIGIN",
    "FULL_CENTER_HALF",
    "DELIVERY_CENTER",
)

# Magnitude comparison uses the existing algebraic tolerance, not a new decision threshold.
DELIVERY_ZERO_ABS = ATOL

DISPLAYED_GEOMETRY = {
    "M02": (1920, 1080),
    "M03": (1920, 1080),
    "M05": (1080, 1920),
    "M07": (1920, 1080),
}
