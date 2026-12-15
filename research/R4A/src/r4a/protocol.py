"""Registered R4A constants. These values are frozen before CFEA scores are computed."""

from __future__ import annotations

ATOL = 1e-8
RTOL = 1e-10
THRESHOLDS = (30, 60, 100)
EXCLUSION_RADIUS = 5
PREFIXES = (16, 32, 64, 96)

# Chosen from registered source order before any CFEA score is inspected.
WITNESS_SPECS = (
    {
        "witness_id": "genuine",
        "study": "R3A",
        "aggregation": "primary",
        "reference_id": "M02_A",
        "probe_id": "M02_A_P1",
        "family": "factorial",
    },
    {
        "witness_id": "same_model_different_device",
        "study": "R3A",
        "aggregation": "primary",
        "reference_id": "M02_A",
        "probe_id": "M02_B_P1",
        "family": "factorial",
    },
    {
        "witness_id": "different_model",
        "study": "R3A",
        "aggregation": "primary",
        "reference_id": "M02_A",
        "probe_id": "M03_A_P1",
        "family": "factorial",
    },
    {
        "witness_id": "e0_negative_control",
        "study": "R3A",
        "aggregation": "primary",
        "reference_id": "M02_A",
        "probe_id": "M02_A_P1",
        "family": "e0_control",
    },
    {
        "witness_id": "availability_mask_probe_grain",
        "study": "R3A",
        "aggregation": "primary",
        "reference_id": "M02_A",
        "probe_id": "M02_A_P1",
        "family": "factorial",
        "availability_code": "B",
    },
)

PI_MEAN_PATTERN_MEDIANS = {
    16: 0.02485504,
    32: 0.01301445,
    64: 0.00670702,
    96: 0.00456697,
}

REPLAY_RECORDINGS = (
    "M02_A_R1",
    "M02_A_R2",
    "M02_B_P1",
    "M03_A_R1",
    "M03_A_R2",
    "M03_B_P1",
    "M07_A_P2",
)

EXPECTED_ARCHIVES = {
    "R3A_handoff": {
        "relative": "PRIV12_R3A_PI_HANDOFF.zip",
        "bytes": 395867915,
        "sha256": "9c64f547ed0312e370b56d803a0858b633d5553d7294e48deeddc507332d45e8",
    },
    "R3A_pre_c2": {
        "relative": "PRIV12_R3A_PI_HANDOFF_SEALED_BEFORE_C2.zip",
        "sha256": "1798fa6057b30b4ea443a30e467ffe265ac445930d190f43e79628695c895a41",
    },
    "R3A_original_freeze": {
        "relative": "research/R3A/r3a_frozen_implementation.zip",
        "sha256": "f53b900751ca099a8f6cc7bb7d5a9fca699cc31da2a04d2d538d646500c1ba31",
    },
    "R3A_c1_freeze": {
        "relative": "research/R3A/r3a_c1_frozen_implementation.zip",
        "sha256": "be50f0b7aa4c1437c0a4cb487a4944ad2cee41824582cd8dac0b0db1240b958e",
    },
    "R3A_raw": {
        "relative": "PRIV12_R3A_RAW_EVIDENCE.zip",
        "bytes": 18155392440,
        "sha256": "e1565ef29eb184c4e65cf6e90fb7ef0c5f1fc65030dafcec1380aec6f20f09f7",
    },
}

HISTORICAL_STAGE_ARCHIVES = {
    "P0": ("historical/PI_audited_archives/PRIV12_P0_PI_HANDOFF.zip", "823103221c2d3129383ec196876470ad552f27b301ee9159e86015d773852eb1"),
    "R0_R1A": ("PRIV12_R0_R1A_PI_HANDOFF.zip", "26f3695de846bd20cea68d6b87e4787cb0ca6e437ee148fa224e2c6218c4db34"),
    "R1B": ("PRIV12_R1B_PI_HANDOFF.zip", "fa74a98b5c6c1085f2fbc7716ef8fcdd403e5c6ff7bbdabec1814dbbe37ff280"),
    "R2A": ("PRIV12_R2A_PI_HANDOFF.zip", "bfa357b966f8d48b44833fe0e67763509f7ea0064f48fdf064d9f7f45a129566"),
    "R2B_full": ("PRIV12_R2B_PI_HANDOFF.zip", "f40c61df00cdf08b0e9de3270e66f19cbdd4e2e905e2ab0307c89241f2131690"),
    "R2BR": ("PRIV12_R2BR_PI_HANDOFF.zip", "5f4bd788a4975e39fd9aee90138986407cf35ca1f71476469c9818f2a4abcb6d"),
}
