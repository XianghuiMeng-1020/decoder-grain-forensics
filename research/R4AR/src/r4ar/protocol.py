"""Registered R4AR constants. These are a correction after R4A outcomes were observed."""

from __future__ import annotations

ATOL = 1e-8
RTOL = 1e-10
THRESHOLDS = (30, 60, 100)
EXCLUSION_RADIUS = 5
SEND_LIMIT = 500 * 1024 * 1024

ANCHORS = {
    "R4A_handoff": {
        "relative": "PRIV12_R4A_PI_HANDOFF.zip",
        "bytes": 57124258,
        "sha256": "2e81182abfaa60c1f33013f0467c723640e2ea79146c9107be7e8536a40b4661",
    },
    "R4A_replay": {
        "relative": "PRIV12_R3A_REPRESENTATIVE_REPLAY.zip",
        "bytes": 55140724,
        "sha256": "1acbb43db5059f3fe459457a1caa6e9ad4e874125ad95e6a6666d1db430fc03c",
    },
    "R4A_original_freeze": {
        "relative": "research/R4A/r4a_frozen_implementation.zip",
        "bytes": None,
        "sha256": "b8603a1bf2682ec1b7e9eb97cacc0720ca6013ed28339ea95760b088a9702561",
    },
    "R4A_c1_freeze": {
        "relative": "research/R4A/r4a_c1_frozen_implementation.zip",
        "bytes": None,
        "sha256": "6c0aa858681b97ad63828baa82e86c2505c23abe8cb7752b1e1ef454a11cdf65",
    },
    "R3A_handoff": {
        "relative": "PRIV12_R3A_PI_HANDOFF.zip",
        "bytes": 395867915,
        "sha256": "9c64f547ed0312e370b56d803a0858b633d5553d7294e48deeddc507332d45e8",
    },
    "R2B_review": {
        "relative": "PRIV12_R2B_PI_REVIEW.zip",
        "bytes": None,
        "sha256": "5e73c36938c5b14ca87a179c886268e37ac7dff4b924991cb47f180f94b65519",
    },
    "R2A_handoff": {
        "relative": "PRIV12_R2A_PI_HANDOFF.zip",
        "bytes": None,
        "sha256": "bfa357b966f8d48b44833fe0e67763509f7ea0064f48fdf064d9f7f45a129566",
    },
}

MODES = ("A", "B", "C", "D")
PERMITTED_ARRAYS = {
    "A": ("k_rg", "k_pg", "k_rb", "k_pb"),
    "B": ("k_rg", "k_pg", "k_rb"),
    "C": ("k_rg", "k_pg", "k_pb"),
    "D": ("k_rg", "k_pg"),
}

PARTIAL_LABELS = (
    "PARTIAL_DECODER_DEPENDENT_CROSSING",
    "PARTIAL_DECODER_ASSOCIATED_SUPPRESSION",
    "PARTIAL_CROSSING_PERSISTS",
    "PARTIAL_NO_REGISTERED_CROSSING",
    "UNDEFINED_PARTIAL_SCORE",
)

REPLAY_RECORDINGS = (
    "M02_A_R1",
    "M02_A_R2",
    "M02_B_P1",
    "M03_A_R1",
    "M03_A_R2",
    "M03_B_P1",
    "M07_A_P2",
)
SLICE_POSITIONS = (0, 31, 63, 95)
REPLAY_REPRESENTATIONS = ("N", "B", "G", "E0")
COMPLETE_W2_RECORDINGS = ("M03_A_R1", "M03_A_R2", "M03_B_P1")
COMPLETE_W2_REPRESENTATIONS = ("N", "B", "G")
CANONICAL_FRAME_BYTES = 640 * 384 * 3 // 2
EXPECTED_CANONICAL_BYTES = CANONICAL_FRAME_BYTES * 96
EXPECTED_CANONICAL_TOTAL = EXPECTED_CANONICAL_BYTES * len(REPLAY_RECORDINGS)

ANCHOR_COMPARISON = "R3A__primary__E1-Q18-D0__factorial__M03_A__M03_B_P1"
PI_ANCHOR_SCORES = {
    "BB": -0.0906831313242738,
    "BG": -0.848494363258515,
    "GB": 0.1513303573505467,
    "GG": 21137.47068646896,
    "GG_minus_BG": 21138.31918083221,
    "GG_minus_GB": 21137.31935611161,
}
PI_MEDIANS = {
    "GG_minus_BG": 795.21993660254,
    "GG_minus_GB": 793.9990716666983,
    "GG_minus_BB": 793.8154922062624,
    "previous_GB_minus_BB": -0.19462834920905392,
    "previous_BG_minus_BB": -0.047038115033082153,
}

EXPECTED_ORIGINAL = 784
EXPECTED_R2A_ARCHIVED = 84
EXPECTED_R2A_ARCHIVED_FACTORIAL = 66
EXPECTED_R2A_ARCHIVED_E0 = 18
EXPECTED_R2B_D1 = 32
EXPECTED_TOTAL = 900
EXPECTED_FACTORIAL = 562
EXPECTED_E0 = 338

PRNU_COMMIT = "91e1585a39287e26f9e770b71cf9124c35d9248d"
WAVELET = "db4"
LEVELS = 4
SIGMA = 5.0
