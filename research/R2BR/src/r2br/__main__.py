"""Write R2BR correction outputs. Historical R2B files are only read."""

from __future__ import annotations

import json

from r2br.execute import (
    COMPARISON_FIELDS,
    CORRECTED_FIELDS,
    R2BR,
    base_reconstruction_identity,
    build_control_tables,
    cross_reference_versions,
    implementation_versions,
    log_consistency,
    scientific_hash_report,
    verify_archives,
    verify_r2a_stage,
    write_csv,
    write_json,
)


def main() -> None:
    for name in ("results", "reports", "logs", "manifests"):
        (R2BR / name).mkdir(parents=True, exist_ok=True)
    corrected, comparison = build_control_tables()
    write_csv(R2BR / "results" / "negative_control_results_corrected.csv", corrected, CORRECTED_FIELDS)
    write_csv(R2BR / "results" / "negative_control_correction_comparison.csv", comparison, COMPARISON_FIELDS)
    payload = {
        "archives": verify_archives(),
        "r2a_stage": verify_r2a_stage(),
        "scientific_hashes": scientific_hash_report(),
        "implementation_versions": implementation_versions(),
        "log_consistency": log_consistency(),
        "cross_reference": cross_reference_versions(),
        "base_reconstruction_identity": base_reconstruction_identity(),
    }
    write_json(R2BR / "results" / "r2br_verification.json", payload)
    print(json.dumps({
        "e0_pass": [row["corrected_pass"] for row in corrected if row["family"] == "E0"],
        "archive_matches": [row["match"] for row in payload["archives"]],
        "r2a_match_count": payload["r2a_stage"]["match_count"],
        "scientific_matches": [row["match"] for row in payload["scientific_hashes"]],
    }, indent=2))


if __name__ == "__main__":
    main()
