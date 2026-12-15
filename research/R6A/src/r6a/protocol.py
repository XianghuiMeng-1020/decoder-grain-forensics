"""Registered R6A protocol constants. These values are not search parameters."""

from __future__ import annotations

WIDTH = 640
HEIGHT = 384
NEUTRAL_LUMA = 128
NEUTRAL_CHROMA = 128
BITDEPTH = 8
NUM_Y_POINTS = 2
Y_POINTS = ((0, 64), (255, 64))
CHROMA_SCALING_FROM_LUMA = 0
SCALING_SHIFT = 8
AR_COEFF_LAG = 0
AR_COEFF_SHIFT = 6
GRAIN_SCALE_SHIFT = 0
OVERLAP_FLAG = 1
CLIP_TO_RESTRICTED_RANGE = 0
SIGNALED_GRAIN_SCALING_MINUS_8 = 0
SIGNALED_AR_COEFF_SHIFT_MINUS_6 = 0
SESSION_FRAMES = 96
REFERENCE_SESSIONS = 2
PROBE_SESSIONS = 1
PRIMARY_SCHEDULE_OFFSET = 0
WRONG_SCHEDULE_OFFSETS = tuple(range(128, 1921, 128))
SEED_COUNT_FOR_BLOCKS = 1920 + SESSION_FRAMES
DEVICES = ("M02_A", "M02_B")
REPRESENTATIONS = ("N", "B", "G", "E0")
OBSERVED_REPRESENTATION = "G"
SCORE_DTYPE = "float64"
GATE_BANK_DENOMINATOR = 6
GATE_B_MIN_GRAIN_ON_WITNESSES = 5
GATE_C_MIN_GRAIN_ON_ABOVE_OFF = 5
GATE_D_MAX_NATIVE_WITNESSES = 1
GATE_D_MAX_GRAIN_OFF_WITNESSES = 1
GATE_E_MIN_VALID = 5
GATE_E_MIN_POSITIVE_ALIGNMENT = 5
GATE_E_MIN_MEDIAN_ENERGY = 0.10
HISTORICAL_ARCHIVES = (
    ("R3A", "PRIV12_R3A_PI_HANDOFF.zip", "9c64f547ed0312e370b56d803a0858b633d5553d7294e48deeddc507332d45e8"),
    ("R4AR", "PRIV12_R4AR_PI_HANDOFF.zip", "7e3480297029fda58de61be3921041df6392ec4ccd1dbe5cfb09c2daa22680be"),
    ("R4B", "PRIV12_R4B_PI_HANDOFF.zip", "8c54d1cdffba663d4ae1c9a1175dbe2ade6ee99f5c7b1f9f20f2ada27d4452b0"),
    ("R5", "PRIV12_R5_PI_HANDOFF.zip", "dfa7a991999d4e6a66fa0fce1ef7acb516d5ff3e5b4ae23c9b9fbb8389c01a2a"),
)
FORBIDDEN_PATH_TOKENS = ("M03", "M05", "M07", "FloreView", "FV_", "floreview")
LIMITATIONS = (
    "This pilot uses previously observed M02 development recordings and is not independent confirmation.",
    "A positive template match is not proof of AV1 encoding history, camera identity, or complete decoder contamination.",
    "A negative match is not proof that a video is uncontaminated.",
    "The template is a codec-conditioned candidate direction, not an estimate of the exact target grain.",
    "Wrong-schedule ranks are a fixed specificity diagnostic and are not calibrated p-values.",
    "directional_energy_fraction is the squared projection of the centered fingerprint change onto the template, not the fraction of camera evidence explained.",
    "J_template is not claimed to equal J_true, and the projected component is not a recovered camera fingerprint.",
    "Template subtraction is not implemented as a mitigation method.",
    "Passing the feasibility gates does not establish attribution accuracy or manuscript readiness.",
    "No new Strong-GO is awarded by this pilot.",
)
