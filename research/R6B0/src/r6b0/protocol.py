"""Frozen R6B0 constants. Do not change these after development scores exist."""

from __future__ import annotations

STATUS_QUALIFIED = "R6B0_NATIVE_WORKFLOW_QUALIFIED_PENDING_PI_AUDIT"
STATUS_NOT_QUALIFIED = "R6B0_NATIVE_WORKFLOW_NOT_QUALIFIED_PENDING_PI_DECISION"
STATUS_PARTIAL = "R6B0_PARTIAL_PENDING_PI_DECISION"
STATUS_RESOURCE = "R6B0_RESOURCE_BLOCKED"
STATUS_IMPLEMENTATION = "R6B0_IMPLEMENTATION_BLOCKED"

PAPER_DOI = "10.1016/j.fsidi.2025.301873"
PAPER_URL = "https://dfrws.org/wp-content/uploads/2025/03/Video-capturing-device-identification-thr_2025_Forensic-Science-Internationa.pdf"
PRESENTATION_URL = "https://dfrws.org/presentation/video-capturing-device-identification-through-block-based-prnu-matching/"
SECONDARY_URL = "https://doi.org/10.3390/jimaging8030057"
DATASET_URL = "https://doi.org/10.1186/s13635-017-0067-2"
AUTHOR_CODE_AVAILABLE = False
REIMPLEMENTATION = "paper_based_registered_convention"

PROMPT_PRNU_COMMIT = "91e1585a39287e26f9e770a71cf9124c35d9248d"
HISTORICAL_PRNU_COMMIT = "91e1585a39287e26f9e770b71cf9124c35d9248d"
PRNU_LEVELS = 4
PRNU_SIGMA = 5

FLAT_NAMESPACE = "PRIV12-R6B0-FLAT-REFERENCE-01"
VIDEO_NAMESPACE = "PRIV12-R6B0-VIDEO-SELECTION-01"
FLAT_IMAGE_COUNT = 50
ENROLLMENT_START = 16
ENROLLMENT_COUNT = 192
STRIP_COUNT = 6
SCALE_STEP = 0.001
VIDEO_SCALE = 1.0
VIDEO_TRANSLATION_RADIUS = 0
DOWNLOAD_ATTEMPTS = 3
REQUEST_GAP_SECONDS = 1.0
BUDGET_SECONDS = 3 * 60 * 60
ARCHIVE_BYTE_CAP = 500_000_000
ARCHIVE_BYTE_TARGET = 450 * 1024 * 1024

R6A2_HANDOFF = ("PRIV12_R6A2_PI_HANDOFF.zip", "bbd25256477f63c5f5e471c2b0ca8ef12ab4899f7e2cbb37dee11859b800df0f", 47799318)
R6A2_FULL = ("PRIV12_R6A2_TEMPLATE_BANK_FULL.zip", "bd3c6e40a9fd4784958904e4fd236517294697dae5e4190e206bd1ca5e07d782", 429289464)
R6A2_PRECROP = ("PRIV12_R6A2_TEMPLATE_BANK_PRECROP.zip", "1f0bc13acccbcbdef8c2583ff0ccc119e132f7b8c466bd359ea04f3797319f20", 123890752)
R6A2_FREEZE = ("research/R6A2/r6a2_frozen_implementation.zip", "adc01fbf5779c42c68f814d12c37b6423aeb7d404fb317b7af4e02cd98e29673", 334496)
HISTORICAL_ARCHIVES = (
    ("R3A", "PRIV12_R3A_PI_HANDOFF.zip", "9c64f547ed0312e370b56d803a0858b633d5553d7294e48deeddc507332d45e8", 395867915),
    ("R4AR", "PRIV12_R4AR_PI_HANDOFF.zip", "7e3480297029fda58de61be3921041df6392ec4ccd1dbe5cfb09c2daa22680be", 34613751),
    ("R4B", "PRIV12_R4B_PI_HANDOFF.zip", "8c54d1cdffba663d4ae1c9a1175dbe2ade6ee99f5c7b1f9f20f2ada27d4452b0", 261369728),
    ("R5", "PRIV12_R5_PI_HANDOFF.zip", "dfa7a991999d4e6a66fa0fce1ef7acb516d5ff3e5b4ae23c9b9fbb8389c01a2a", 252431782),
    ("R6A", "PRIV12_R6A_PI_HANDOFF.zip", "e90aaa2448e350fae1a1df18b1048ff239088cff135fd232e5ddd596f483b01f", 66056587),
)

DEVICES = (
    {"device_id": "D02", "official_dirname": "D02_Apple_iPhone4s", "model": "Apple_iPhone4s", "role": "development", "scale_low": 0.748, "scale_high": 0.753, "same_model_group": "Apple_iPhone4s", "previously_used_in_priv12": True},
    {"device_id": "D06", "official_dirname": "D06_Apple_iPhone6", "model": "Apple_iPhone6", "role": "development", "scale_low": 0.696, "scale_high": 0.713, "same_model_group": "Apple_iPhone6", "previously_used_in_priv12": True},
    {"device_id": "D05", "official_dirname": "D05_Apple_iPhone5c", "model": "Apple_iPhone5c", "role": "external", "scale_low": 0.681, "scale_high": 0.691, "same_model_group": "Apple_iPhone5c", "previously_used_in_priv12": False},
    {"device_id": "D14", "official_dirname": "D14_Apple_iPhone5c", "model": "Apple_iPhone5c", "role": "external", "scale_low": 0.681, "scale_high": 0.691, "same_model_group": "Apple_iPhone5c", "previously_used_in_priv12": False},
    {"device_id": "D15", "official_dirname": "D15_Apple_iPhone6", "model": "Apple_iPhone6", "role": "external", "scale_low": 0.696, "scale_high": 0.713, "same_model_group": "Apple_iPhone6", "previously_used_in_priv12": False},
    {"device_id": "D20", "official_dirname": "D20_Apple_iPadMini", "model": "Apple_iPadMini", "role": "external", "scale_low": 0.806, "scale_high": 0.821, "same_model_group": "Apple_iPadMini", "previously_used_in_priv12": False},
)

FRAME_BANKS = {
    "primary_nine": (1, 2, 3, 4, 5, 6, 7, 8, 9),
    "first_frame": (0,),
    "three_frame_prefix": (1, 2, 3),
    "one_frame_diagnostic": (1,),
}
PRIMARY_FRAME_BANK = "primary_nine"
SCALE_CONVENTION = "published_scale_is_video_linear_size_over_reference_linear_size"
SCALE_TRANSFORMATION = "bilinear_half_pixel_upscale_of_test_residual_by_inverse_scale"
INTERPOLATION = "half_pixel_center_bilinear_clip_outside_samples"
NCC_DEFINITION = "mean_centered_valid_window_normalized_cross_correlation"
TIE_ORDER = "smallest_frame_then_block_then_scale_millis_then_y_then_x"
UNDEFINED_SCORE = "zero_norm_or_no_admissible_finite_window"
STRIP_RULE = "six_horizontal_strips_first_remainder_rows_receive_one_extra_row"
ADMISSIBLE_REGION = "reference_excludes_the_same_upper_and_lower_pixel_heights_as_the_upscaled_test_strip"
W0_SCALE = "lower_median_of_the_inclusive_0.001_grid"
W0_STATISTIC = "historical_prnu_crosscorr_2d_signed_pce_neigh_radius_2"
LICENSE = "VISION dataset CC BY-SA 4.0"
GATE_C_UNIQUE = 3
GATE_C_DENOMINATOR = 4
GATE_D_UNIQUE = 6
GATE_D_GENUINE = 6
GATE_D_GENUINE_DENOMINATOR = 8
GATE_D_IMPOSTOR_CROSSINGS_MAX = 2
GATE_D_IMPOSTOR_DENOMINATOR = 24
GATE_E_UNIQUE = 6
GATE_E_DENOMINATOR = 8
