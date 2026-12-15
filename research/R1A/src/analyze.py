"""Correlation, covariance, and paired-effect summaries for R1A."""

from __future__ import annotations

from metrics import frame_quantities, median_defined

PRIMARY = {"A": ("D04", "D06"), "B": ("D07", "D08")}


def cell(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, bool):
        return "true" if value else "false"
    return value


def _delta(left, right):
    if left is None or right is None:
        return None
    return left - right


def effect_row(label, direction, reference, intervened, index, replicate, native, alternative) -> dict:
    row = {
        "pair": label, "direction": direction, "device_reference": reference,
        "device_intervened": intervened, "presentation_index": index, "replicate_index": replicate,
        "native_grain_correlation": native["raw_grain_correlation"],
        "alternative_grain_correlation": alternative["raw_grain_correlation"],
        "delta_grain_correlation": _delta(native["raw_grain_correlation"], alternative["raw_grain_correlation"]),
        "native_highpass_grain_correlation": native["highpass_grain_correlation"],
        "alternative_highpass_grain_correlation": alternative["highpass_grain_correlation"],
        "native_residual_correlation": native["grain_on_residual_correlation"],
        "alternative_residual_correlation": alternative["grain_on_residual_correlation"],
        "delta_residual_correlation": _delta(native["grain_on_residual_correlation"], alternative["grain_on_residual_correlation"]),
        "native_direct_grain_covariance": native["direct_grain_covariance"],
        "alternative_direct_grain_covariance": alternative["direct_grain_covariance"],
        "delta_direct_grain_covariance": _delta(native["direct_grain_covariance"], alternative["direct_grain_covariance"]),
        "native_raw_grain_covariance": native["raw_grain_covariance"],
        "alternative_raw_grain_covariance": alternative["raw_grain_covariance"],
        "native_grain_associated_covariance": native["grain_associated_covariance"],
        "alternative_grain_associated_covariance": alternative["grain_associated_covariance"],
        "clipping_status": "unavailable",
    }
    for term in ("off_off", "off_grain", "grain_off", "grain_grain"):
        row["native_" + term] = native["terms"][term]
        row["alternative_" + term] = alternative["terms"][term]
        row["native_normalized_" + term] = native["normalized"][term]
        row["alternative_normalized_" + term] = alternative["normalized"][term]
    row["residual_identity_error"] = max(native["residual_identity_error"], alternative["residual_identity_error"])
    row["covariance_additivity_error"] = max(native["covariance_additivity_error"], alternative["covariance_additivity_error"])
    if native["normalized_sum_error"] is None or alternative["normalized_sum_error"] is None:
        row["normalized_sum_error"] = None
    else:
        row["normalized_sum_error"] = max(native["normalized_sum_error"], alternative["normalized_sum_error"])
    return {key: cell(value) for key, value in row.items()}


def slim_grain(label, direction, index, name, replicate, quantities) -> dict:
    payload = {
        "pair": label, "direction": direction, "presentation_index": index,
        "comparison": name, "replicate_index": replicate,
        "raw_grain_correlation": quantities["raw_grain_correlation"],
        "highpass_grain_correlation": quantities["highpass_grain_correlation"],
        "raw_grain_covariance": quantities["raw_grain_covariance"],
        "grain_a_std": quantities["grain_a_std"], "grain_b_std": quantities["grain_b_std"],
        "grain_a_mean_square": quantities["grain_a_energy"], "grain_b_mean_square": quantities["grain_b_energy"],
        "highpass_grain_a_mean_square": quantities["highpass_grain_a_energy"],
        "highpass_grain_b_mean_square": quantities["highpass_grain_b_energy"],
        "clipping_status": "unavailable",
    }
    return {key: cell(value) for key, value in payload.items()}


def slim_residual(label, direction, index, name, replicate, native, quantities) -> dict:
    on_value = quantities["grain_on_residual_correlation"]
    native_on = native["grain_on_residual_correlation"]
    delta = None
    if name != "native":
        delta = _delta(native_on, on_value)
    payload = {
        "pair": label, "direction": direction, "presentation_index": index,
        "comparison": name, "replicate_index": replicate,
        "grain_off_residual_correlation": quantities["grain_off_residual_correlation"],
        "grain_on_residual_correlation": on_value,
        "delta_residual_correlation_from_native": delta,
    }
    return {key: cell(value) for key, value in payload.items()}


def slim_covariance(label, direction, index, name, replicate, quantities) -> dict:
    row = {
        "pair": label, "direction": direction, "presentation_index": index,
        "comparison": name, "replicate_index": replicate,
        "raw_grain_covariance": quantities["raw_grain_covariance"],
        "direct_grain_covariance": quantities["direct_grain_covariance"],
        "grain_associated_covariance": quantities["grain_associated_covariance"],
        "on_covariance": quantities["on_covariance"],
        "normalization_denominator": quantities["normalization_denominator"],
        "covariance_additivity_error": quantities["covariance_additivity_error"],
        "normalized_sum_error": quantities["normalized_sum_error"],
        "residual_identity_error": quantities["residual_identity_error"],
        "clipping_status": "unavailable",
    }
    for term, value in quantities["terms"].items():
        row[term] = value
        row["normalized_" + term] = quantities["normalized"][term]
    return {key: cell(value) for key, value in row.items()}


def analyze(stored: dict) -> dict:
    grain_rows, residual_rows, covariance_rows, effect_rows = [], [], [], []
    max_identity = 0.0
    max_additivity = 0.0
    max_normalized = 0.0
    pairings = [("A", "D04", "D06"), ("B", "D07", "D08"), ("D01D02", "D01", "D02")]
    for label, first, second in pairings:
        for direction, reference, intervened in (("primary", first, second), ("reverse", second, first)):
            ref = stored[reference]
            other = stored[intervened]
            for index in range(16):
                native = frame_quantities(
                    ref["base_luma"][index], ref["native_luma"][index],
                    other["base_luma"][index], other["native_luma"][index],
                )
                max_identity = max(max_identity, native["residual_identity_error"])
                max_additivity = max(max_additivity, native["covariance_additivity_error"])
                if native["normalized_sum_error"] is not None:
                    max_normalized = max(max_normalized, native["normalized_sum_error"])
                grain_rows.append(slim_grain(label, direction, index, "native", "", native))
                residual_rows.append(slim_residual(label, direction, index, "native", "", native, native))
                covariance_rows.append(slim_covariance(label, direction, index, "native", "", native))
                for replicate in range(4):
                    alternative = frame_quantities(
                        ref["base_luma"][index], ref["native_luma"][index],
                        other["base_luma"][index], other["alt_luma"][replicate, index],
                    )
                    max_identity = max(max_identity, alternative["residual_identity_error"])
                    max_additivity = max(max_additivity, alternative["covariance_additivity_error"])
                    if alternative["normalized_sum_error"] is not None:
                        max_normalized = max(max_normalized, alternative["normalized_sum_error"])
                    effect_rows.append(effect_row(
                        label, direction, reference, intervened, index, replicate, native, alternative,
                    ))
                    grain_rows.append(slim_grain(label, direction, index, "alternative", replicate, alternative))
                    residual_rows.append(slim_residual(label, direction, index, "alternative", replicate, native, alternative))
                    covariance_rows.append(slim_covariance(label, direction, index, "alternative", replicate, alternative))
    return {
        "grain_rows": grain_rows, "residual_rows": residual_rows,
        "covariance_rows": covariance_rows, "effect_rows": effect_rows,
        "max_identity": max_identity, "max_additivity": max_additivity,
        "max_normalized": max_normalized,
    }


def _numbers(rows: list[dict], field: str) -> list:
    values = []
    for row in rows:
        text = row[field]
        values.append(None if text == "" else float(text))
    return values


def pair_summary(effect_rows: list[dict], seed_agreement: dict, controls_ok: bool) -> list[dict]:
    summaries = []
    for label in ("A", "B", "D01D02"):
        for direction in ("primary", "reverse"):
            chosen = [row for row in effect_rows if row["pair"] == label and row["direction"] == direction]
            position_delta_grain, position_alt_grain = [], []
            position_delta_residual, position_delta_direct = [], []
            negative = 0
            mixed_positions = 0
            valid = 0
            undefined = 0
            flat_delta, flat_alt = [], []
            for index in range(16):
                subset = [row for row in chosen if int(row["presentation_index"]) == index]
                deltas = _numbers(subset, "delta_grain_correlation")
                alts = _numbers(subset, "alternative_grain_correlation")
                residual = _numbers(subset, "delta_residual_correlation")
                direct = _numbers(subset, "delta_direct_grain_covariance")
                defined = [value for value in deltas if value is not None]
                valid += len(defined)
                undefined += len(deltas) - len(defined)
                negative += sum(1 for value in defined if 0 > value)
                if defined and 0 > min(defined) and max(defined) > 0:
                    mixed_positions += 1
                position_delta_grain.append(median_defined(deltas)[0])
                position_alt_grain.append(median_defined(alts)[0])
                position_delta_residual.append(median_defined(residual)[0])
                position_delta_direct.append(median_defined(direct)[0])
                flat_delta.extend(defined)
                flat_alt.extend(value for value in alts if value is not None)
            delta_grain = median_defined(position_delta_grain)[0]
            alt_grain = median_defined(position_alt_grain)[0]
            delta_residual = median_defined(position_delta_residual)[0]
            delta_direct = median_defined(position_delta_direct)[0]
            agreement = bool(seed_agreement[label])
            numerical = bool(
                agreement and controls_ok and undefined == 0 and valid == 64
                and delta_grain is not None and delta_grain >= 0.20
                and alt_grain is not None and 0.10 >= abs(alt_grain)
                and delta_direct is not None and delta_direct > 0
            )
            strong = bool(label in PRIMARY and direction == "primary" and numerical)
            summaries.append({
                "pair": label, "direction": direction,
                "role": "primary_pair" if label in PRIMARY else "development_diagnostic_pair",
                "grouping_unit": "acquisition_device_pair",
                "presentation_positions": 16, "alternative_seeds_per_position": 4,
                "valid_replicate_comparisons": valid, "undefined_replicate_comparisons": undefined,
                "median_position_delta_grain": cell(delta_grain),
                "median_position_alternative_grain_correlation": cell(alt_grain),
                "median_position_delta_residual": cell(delta_residual),
                "median_position_delta_direct_covariance": cell(delta_direct),
                "flat_median_delta_grain": cell(median_defined(flat_delta)[0]),
                "flat_median_alternative_grain_correlation": cell(median_defined(flat_alt)[0]),
                "minimum_delta_grain": cell(min(flat_delta) if flat_delta else None),
                "maximum_delta_grain": cell(max(flat_delta) if flat_delta else None),
                "negative_delta_grain_count": negative,
                "mixed_sign_positions": mixed_positions,
                "effective_seed_agreement": agreement,
                "meets_registered_numerical_criteria": numerical,
                "strong_seed_level_support": strong,
                "residual_reduction_at_least_0.005": bool(delta_residual is not None and delta_residual >= 0.005),
                "direct_covariance_reduced": bool(delta_direct is not None and delta_direct > 0),
                "population_confidence_interval": "not_authorized",
            })
    return summaries

