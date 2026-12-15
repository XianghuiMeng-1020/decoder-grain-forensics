"""Neutral-carrier spatial fixture. These comparisons are not natural-media evidence."""

from __future__ import annotations

import numpy as np

from .common import LIBRARY, RESULTS, TEMPLATES, log, sha256_bytes, write_csv, write_json


GEOMETRIES = ((1920, 1080), (1080, 1920), (1280, 720))
POSITIONS = (0, 31, 63, 95)
WRONG_OFFSET = 128


def run_fixture() -> dict:
    from r6a.schedule import load_historical_recurrence
    from r6a.synthesize import load_library, open_session, registered_params
    from r6a2.cohort import even_center_crop
    from .common import load_pce_scores

    zero_lag_ncc = load_pce_scores().zero_lag_ncc

    recurrence = [int(seed) for seed in load_historical_recurrence().recurrence(max(POSITIONS) + WRONG_OFFSET + 1)]
    library = load_library(LIBRARY)
    params = registered_params(library)
    effective = params["effective_parameters"]
    if int(effective["neutral_luma"]) != 128:
        raise RuntimeError(f"neutral luma {effective['neutral_luma']} is not the registered value 128")
    carriers = {}
    patterns = {}
    for width, height in GEOMETRIES:
        from .common import R6A2

        carrier = R6A2 / "templates" / "fixtures" / f"neutral_{width}x{height}.ivf"
        if not carrier.is_file():
            raise RuntimeError(f"neutral carrier missing {carrier}")
        with open_session(library, carrier) as session:
            if not session.carrier_was_constant or session.width != width or session.height != height:
                raise RuntimeError(f"carrier {width}x{height} is not the registered constant frame")
            for position in POSITIONS:
                for offset in (0, WRONG_OFFSET):
                    seed = recurrence[position + offset]
                    first = session.luma_difference(seed)
                    second = session.luma_difference(seed)
                    patterns[(width, height, position, offset)] = (first, second, seed)
        carriers[(width, height)] = carrier
        log(f"synthesized neutral {width}x{height}")
    manifest = []
    results = []
    base = np.full((384, 640), 128, dtype=np.uint8)
    base_hash = sha256_bytes(base.tobytes())
    for (width, height, position, offset), (first, second, seed) in patterns.items():
        manifest.append(
            {
                "width": width,
                "height": height,
                "position": position,
                "offset": offset,
                "seed": seed,
                "independent_calls": 2,
                "full_frame_replay_equal": bool(np.array_equal(first, second)),
                "carrier_constant_luma": int(effective["neutral_luma"]),
                "base_patch_sha256": base_hash,
                "natural_media": False,
            }
        )
    pairs = _comparisons(patterns, even_center_crop)
    for item in pairs:
        left = _crop(patterns[item["left_key"]][0], item["left_origin"])
        right = _crop(patterns[item["right_key"]][1], item["right_origin"])
        centered_left = left.astype(np.float64) - float(left.mean())
        centered_right = right.astype(np.float64) - float(right.mean())
        denom = float(np.linalg.norm(centered_left) * np.linalg.norm(centered_right))
        covariance = None if left.size == 0 else float(np.mean(centered_left * centered_right))
        results.append(
            {
                "comparison": item["comparison"],
                "left_geometry": f"{item['left_key'][0]}x{item['left_key'][1]}",
                "right_geometry": f"{item['right_key'][0]}x{item['right_key'][1]}",
                "left_position": item["left_key"][2],
                "right_position": item["right_key"][2],
                "left_seed": patterns[item["left_key"]][2],
                "right_seed": patterns[item["right_key"]][2],
                "left_origin_x": item["left_origin"][0],
                "left_origin_y": item["left_origin"][1],
                "right_origin_x": item["right_origin"][0],
                "right_origin_y": item["right_origin"][1],
                "base_patches_equal": int(effective["neutral_luma"]) == 128,
                "base_patch_sha256": base_hash,
                "grain_exact_equal": bool(np.array_equal(left, right)),
                "grain_energy_left": float(np.mean(np.square(left.astype(np.float64)))),
                "grain_energy_right": float(np.mean(np.square(right.astype(np.float64)))),
                "zero_lag_ncc": None if denom == 0.0 else float(zero_lag_ncc(left, right)),
                "zero_lag_covariance": covariance,
                "independent_synthesis": True,
                "natural_media_evidence": False,
            }
        )
    representative = patterns[(1920, 1080, 0, 0)][0]
    np.save(TEMPLATES / "representative_neutral_1920x1080_position0.npy", representative)
    write_csv(RESULTS / "synthetic_spatial_fixture_manifest.csv", manifest)
    write_csv(RESULTS / "synthetic_spatial_causality_results.csv", results)
    write_json(
        RESULTS / "synthetic_fixture_note.json",
        {
            "interpretation": "The fixture isolates spatial support on a constant neutral carrier. It does not establish the same behavior for every content-dependent grain model.",
            "dav1d_version": params["dav1d_version"],
            "neutral_luma": effective["neutral_luma"],
            "y_scaling0": effective["y_scaling0"],
            "ar_coeff_lag": effective["ar_coeff_lag"],
            "post_freeze_key_correction": "registered_params nests the values under effective_parameters. The prospective freeze raised KeyError before any fixture row was written. Fingerprint and CCEV code was not changed.",
        },
    )
    return {"manifest": manifest, "results": results, "params": params}


def _crop(frame: np.ndarray, origin: tuple[int, int]) -> np.ndarray:
    x_pos, y_pos = origin
    return np.array(frame[y_pos:y_pos + 384, x_pos:x_pos + 640], copy=True)


def _comparisons(patterns: dict, even_center_crop) -> list[dict]:
    rows = []
    for width, height in GEOMETRIES:
        center = even_center_crop(width, height)
        for position in POSITIONS:
            left = (width, height, position, 0)
            rows.append({"comparison": "A_same_geometry_same_seed_same_origin", "left_key": left, "right_key": left, "left_origin": (128, 128), "right_origin": (128, 128)})
            rows.append({"comparison": "B_horizontal_origin", "left_key": left, "right_key": left, "left_origin": (128, 128), "right_origin": (160, 128)})
            rows.append({"comparison": "C_vertical_origin", "left_key": left, "right_key": left, "left_origin": (128, 128), "right_origin": (128, 160)})
            rows.append({"comparison": "F_different_seed", "left_key": left, "right_key": (width, height, position, WRONG_OFFSET), "left_origin": (128, 128), "right_origin": (128, 128)})
    geometries = list(GEOMETRIES)
    for index, left_geometry in enumerate(geometries):
        for right_geometry in geometries[index + 1:]:
            for position in POSITIONS:
                left = (*left_geometry, position, 0)
                right = (*right_geometry, position, 0)
                rows.append({"comparison": "D_different_geometry_common_origin", "left_key": left, "right_key": right, "left_origin": (128, 128), "right_origin": (128, 128)})
                rows.append(
                    {
                        "comparison": "E_different_geometry_center_origin",
                        "left_key": left,
                        "right_key": right,
                        "left_origin": even_center_crop(*left_geometry),
                        "right_origin": even_center_crop(*right_geometry),
                    }
                )
    return rows
