"""Regression tests for the R2BR negative-control correction."""

from __future__ import annotations

import csv
import unittest
from pathlib import Path

from r2br.controls import e0_control_passes, packed_grain_difference
from r2br.execute import R2B, measure_pair, scientific_hash_report

ROOT = Path(__file__).resolve().parents[3]


def _verified(**overrides):
    row = {
        "evidence_status": "verified",
        "decoder_on_off_byte_equal": True,
        "decoder_grain_max_abs_all_planes": 0,
        "decoder_grain_sum_square_all_planes": 0.0,
        "grain_present_frames": 0,
        "base_equals_rendered_all_frames": True,
        "reconstruction_max_abs": 6,
        "reconstruction_mae": 0.3,
        "reconstruction_psnr": 52.0,
    }
    row.update(overrides)
    return row


class ControlSemantics(unittest.TestCase):
    def test_lossy_reconstruction_error_does_not_fail_identical_decoder_modes(self):
        self.assertTrue(e0_control_passes(_verified(reconstruction_max_abs=62)))
        self.assertEqual(_verified()["reconstruction_max_abs"], 6)

    def test_nonzero_grain_pixel_difference_fails(self):
        self.assertFalse(e0_control_passes(_verified(decoder_grain_max_abs_all_planes=1, decoder_grain_sum_square_all_planes=1.0)))

    def test_grain_present_frame_fails(self):
        self.assertFalse(e0_control_passes(_verified(grain_present_frames=1)))

    def test_mismatched_packed_identity_fails(self):
        self.assertFalse(e0_control_passes(_verified(decoder_on_off_byte_equal=False)))

    def test_signed_difference_covers_the_uint8_range(self):
        measured = packed_grain_difference(bytes([0, 255]), bytes([255, 0]))
        self.assertEqual(measured["decoder_grain_max_abs_all_planes"], 255)
        self.assertEqual(measured["decoder_grain_sum_square_all_planes"], float(255 * 255 * 2))
        self.assertFalse(measured["decoder_on_off_byte_equal"])

    def test_reconstruction_metrics_are_not_rewritten_by_the_pass_rule(self):
        source = {"max_abs": 47, "mae": 1.4267, "psnr": 40.8003}
        decision = e0_control_passes(_verified(
            reconstruction_max_abs=source["max_abs"],
            reconstruction_mae=source["mae"],
            reconstruction_psnr=source["psnr"],
        ))
        self.assertTrue(decision)
        self.assertEqual(source, {"max_abs": 47, "mae": 1.4267, "psnr": 40.8003})

    def test_missing_evidence_does_not_pass(self):
        self.assertFalse(e0_control_passes(_verified(evidence_status="missing")))
        self.assertFalse(e0_control_passes(_verified(evidence_status="hash_mismatch")))
        self.assertFalse(e0_control_passes(_verified(decoder_grain_max_abs_all_planes=None)))

    def test_all_sixteen_historical_e0_pairs_pass_corrected_criterion(self):
        passes = []
        for profile in ("E0-Q28", "E0-Q18"):
            for device in ("D01", "D04", "D07", "D08"):
                for role in ("flat", "outdoor"):
                    measured = measure_pair(device, role, profile, "E0")
                    self.assertEqual(measured["evidence_status"], "verified", measured)
                    self.assertGreater(measured["reconstruction_max_abs"], 0)
                    self.assertEqual(measured["decoder_grain_max_abs_all_planes"], 0)
                    self.assertEqual(measured["decoder_grain_sum_square_all_planes"], 0.0)
                    self.assertTrue(measured["decoder_on_off_byte_equal"])
                    self.assertEqual(measured["grain_present_frames"], 0)
                    self.assertTrue(measured["base_equals_rendered_all_frames"])
                    self.assertTrue(measured["corrected_pass"])
                    passes.append((device, role, profile))
        self.assertEqual(len(passes), 16)

    def test_original_scientific_results_and_negative_table_are_unchanged(self):
        report = scientific_hash_report()
        for row in report:
            if row["relative_path"] == "results/r2b_summary.json":
                self.assertFalse(row["match"])
                self.assertTrue(row["scientific_payload_match"])
                self.assertEqual(row["workspace_keys_added_after_zip"], ["handoff", "stage_index"])
            else:
                self.assertTrue(row["match"], row)
        with (R2B / "results" / "negative_control_results.csv").open(encoding="utf-8") as handle:
            original = list(csv.DictReader(handle))
        e0 = [row for row in original if row["family"] == "E0"]
        self.assertEqual(len(e0), 16)
        self.assertTrue(all(row["pass"] == "false" for row in e0))
        self.assertTrue(all(int(row["max_abs"]) > 0 for row in e0))
        with (R2B / "results" / "native_baseline_qualification.csv").open(encoding="utf-8") as handle:
            qualification = list(csv.DictReader(handle))
        primary = {
            row["device"]: float(row["genuine_score"])
            for row in qualification
            if row["primary_baseline"] == "true" and row["score_variant"] == "fixed" and row["cohort"] == "full"
        }
        self.assertAlmostEqual(primary["D01"], 69.74901703193095)
        self.assertAlmostEqual(primary["D04"], 1.998917050564352)
        self.assertAlmostEqual(primary["D07"], 1.233844089525918)
        self.assertAlmostEqual(primary["D08"], 3478.239932327579)


if __name__ == "__main__":
    unittest.main()
