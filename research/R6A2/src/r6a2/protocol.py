"""Registered R6A2 constants. These values are not tuned on evaluation outcomes."""

from __future__ import annotations

WIDTH = 640
HEIGHT = 384
HALF_WIDTH = 320
HALF_HEIGHT = 192
NEUTRAL_LUMA = 128
SUPPORT_THRESHOLD = 0.05
HIGH_SCORE_PCE = 100
GATE_B_DENOMINATOR = 18
GATE_B_MIN_GRAIN_ON = 15
GATE_B_MAX_NATIVE = 2
GATE_B_MAX_GRAIN_OFF = 2
GATE_C_MIN_POSITIVE = 15
GATE_C_MIN_MEDIAN_ENERGY = 0.25
GATE_D_MIN_FLAG_FRACTION = 0.80
GATE_D_MAX_MEDIAN_RELATIVE = 0.50
GATE_E_MIN_FLAG_FRACTION = 0.70
JOIN_MAX_ABS_PCE = 1e-4
INSUFFICIENT_COMPETING_HIGH_SCORE_NEGATIVES_BELOW = 5
PHASE_SEEDS = tuple(range(61201, 61216))
B1_WRONG_OFFSET = 128
B2_PHASE_SEED = 61201
COMMON_ORIGIN = (128, 128)
CROP_WIDTH = 640
CROP_HEIGHT = 384
PRIMARY_SESSION_FRAMES = 96
EVALUATION_DEVICES = ("M03_A", "M03_B", "M05_A", "M05_B", "M07_A", "M07_B")
DEVELOPMENT_DEVICES = ("M02_A", "M02_B")
ACID_DEVICES = DEVELOPMENT_DEVICES + EVALUATION_DEVICES
R4B_CONDITIONS = (
    "PRECROP_CENTER",
    "FULL_CENTER",
    "FULL_COMMON_ORIGIN",
    "FULL_CENTER_HALF",
    "DELIVERY_CENTER",
)
R5_CONDITIONS = (
    "FULL_CENTER",
    "FULL_COMMON_ORIGIN",
    "FULL_CENTER_HALF",
    "DELIVERY_CENTER",
)
GATE_E_GROUPS = (
    ("R4B", "FULL_CENTER"),
    ("R4B", "FULL_COMMON_ORIGIN"),
    ("R5", "FULL_CENTER"),
    ("R5", "FULL_COMMON_ORIGIN"),
)
REPRESENTATION_SLOTS = {"N": "S0", "B": "S1", "G": "S2", "E0": "S3"}
CONDITION_SLOTS = {
    "PRIMARY_PRECROP": "C0",
    "PRECROP_CENTER": "C1",
    "FULL_CENTER": "C2",
    "FULL_COMMON_ORIGIN": "C3",
    "FULL_CENTER_HALF": "C4",
    "DELIVERY_CENTER": "C5",
}
COHORT_SLOTS = {"A": "KA", "B": "KB", "C": "KC"}
MISMATCH_GEOMETRY = {
    "1920x1080": "1080x1920",
    "1080x1920": "1920x1080",
    "1280x720": "1920x1080",
}
WITNESSES = (
    {"bank_id": "M03_A_REF", "kind": "first_evaluation_reference"},
    {"bank_id": "M05_B_P2", "kind": "registered_probe"},
    {"bank_id": "M07_B_P2", "kind": "registered_probe"},
    {"bank_id": "M02_A_REF", "kind": "development_thin_case"},
    {"pair_id": "FV_D10_R1__FV_D39_P1", "condition": "DELIVERY_CENTER", "kind": "mandatory_delivery_pair"},
)
HISTORICAL_ARCHIVES = (
    ("R3A", "PRIV12_R3A_PI_HANDOFF.zip", "9c64f547ed0312e370b56d803a0858b633d5553d7294e48deeddc507332d45e8", 395867915),
    ("R4AR", "PRIV12_R4AR_PI_HANDOFF.zip", "7e3480297029fda58de61be3921041df6392ec4ccd1dbe5cfb09c2daa22680be", 34613751),
    ("R4B", "PRIV12_R4B_PI_HANDOFF.zip", "8c54d1cdffba663d4ae1c9a1175dbe2ade6ee99f5c7b1f9f20f2ada27d4452b0", 261369728),
    ("R5", "PRIV12_R5_PI_HANDOFF.zip", "dfa7a991999d4e6a66fa0fce1ef7acb516d5ff3e5b4ae23c9b9fbb8389c01a2a", 252431782),
    ("R6A", "PRIV12_R6A_PI_HANDOFF.zip", "e90aaa2448e350fae1a1df18b1048ff239088cff135fd232e5ddd596f483b01f", 66056587),
)
R6A_FREEZE_SHA = "5b3aee1d5aac2768321743b865dc92d35ba3cb7a88cb667c86ca9028da9d1c0a"
R6A_PRIMARY_S1 = "6ef7b8e0ca4192a534a7efe7781fbb325d115c9d2ff5017ebaacc490a15e0672"
R6A_PRIMARY_S2 = "0cb9e26ed99cd9fae42c1e269af0d4d1a1a09d4cc90b8d6db7eb81e3204d3ab9"
R6A_CONTINUITY = {
    ("M02_A_P1", "G"): 0.5283563953399434,
    ("M02_A_P1", "B"): 0.00029466035423865515,
    ("M02_A_REF", "G"): 0.3680679758816974,
    ("M02_A_REF", "B"): 0.002383422344222492,
}
MANDATORY_DELIVERY_ORDINARY = {
    "BB": 111.35902551099305,
    "GB": 119.59786463379089,
    "BG": 100.49251087818168,
    "GG": 101.22302508958246,
}
FULL_GEOMETRIES = ((1920, 1080), (1080, 1920), (1280, 720))
TOKEN_PREFIX = "PRIV12-R6A2-TOKEN-v1"
LIMITATIONS = (
    "Historical CFEA outcomes on these cohorts were already observed. R6A2 is technical validation, not untouched independent confirmation.",
    "The 0.05 support threshold is a development-stage internal screening rule. It is not a calibrated forensic threshold, likelihood ratio, or population false-positive rate.",
    "Wrong-schedule and phase-randomized controls are fixed specificity diagnostics. They are not calibrated p-values.",
    "A supported template match is not proof of AV1 history, camera identity, or complete decoder contamination.",
    "Failure to establish template support is not proof that a video is uncontaminated.",
    "The projected component is an observed fingerprint component aligned with a registered codec-generated direction. It is not recovered camera noise and it is not removed from the media.",
    "CFEA uses grain-on and grain-off counterparts that observed-only inference does not receive. A smaller template error does not make CCEV a replacement for CFEA.",
    "The empirical development baseline uses six previously observed M02 counterfactuals. It is not the CCEV template and it is not resized onto other geometries.",
    "FULL_CENTER_HALF applies 2x2 area averaging separately to the rendered fixture and the neutral base. Absolute PCE values from 640x384 and 320x192 are not interchangeable.",
    "DELIVERY_CENTER reuses the upstream full-resolution center-crop template as a hypothesis about retained structure. It is an exploratory persistence diagnostic.",
    "S1/S2 changes both codec coordinates and pictured content. It does not isolate a pure coordinate effect.",
    "FloreView and VISION were released by the same University of Florence research group. They are separate acquisitions, not collections by different institutions.",
    "E0 grain-disabled files that are byte-identical to grain-off files are aliases, not additional independent negative recordings.",
    "Information separation is an interface and phase gate. It is not an adversarially secure operating-system sandbox.",
    "No manuscript readiness is awarded by this stage.",
)
STATUS_PASS = "R6A2_TECHNICAL_GATES_PASS_PENDING_PI_AUDIT"
STATUS_NOT_PASS = "R6A2_TECHNICAL_GATES_NOT_PASS_PENDING_PI_DECISION"
STATUS_PARTIAL = "R6A2_PARTIAL_PENDING_PI_DECISION"
STATUS_BLOCKED = "R6A2_IMPLEMENTATION_BLOCKED"
BUDGET_SECONDS = 90 * 60
ARCHIVE_BYTE_TARGET = 450 * 1024 * 1024
ARCHIVE_BYTE_CAP = 500_000_000
