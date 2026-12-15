"""Correctness tests for the frozen R2B rules. These tests do not score evaluation devices."""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "research" / "R2B" / "src"))
sys.path.append(str(ROOT / "research" / "R2A" / "src"))

from r2b.analysis import complete_rank, decision_label, factorial, matrix_denominators, qualifies, score_pair
from r2b.codec import decode_pair, encode
from r2b.color import range_decision, synthetic_patch_report, yuv420p_to_rgb
from r2b.common import sha256_file
from r2b.freeze import protocol_text
from r2b.geometry import crop_filter, even_center_crop, ffmpeg_raw
from r2b.native_work import _role_matrix
from r2b.prnu_local import extract_single_matches, module, process_sequence
from r2b.rules import ARCHIVES, DEVICES, EVALUATION, NATIVE_NAMES, SUPPORTS, svt_params


class RuleTests(unittest.TestCase):
    def test_crop_coordinates_and_filter(self):
        self.assertEqual(even_center_crop(1280, 720, 320, 240), (480, 240))
        self.assertEqual(even_center_crop(1280, 720, 640, 384), (320, 168))
        self.assertEqual(even_center_crop(800, 480, 320, 240), (240, 120))
        self.assertEqual(even_center_crop(800, 480, 640, 384), (80, 48))
        filt = crop_filter(640, 384, 320, 168, 0, 207)
        self.assertNotIn("scale", filt)
        self.assertIn("crop=640:384:320:168", filt)

    def test_color_ranges_and_historical_limited_match(self):
        report = synthetic_patch_report()
        self.assertTrue(report["pass"])
        self.assertEqual(range_decision("yuvj420p", "pc", None, None, None)["mode"], "full")
        absent = range_decision("yuv420p", None, None, None, None)
        self.assertEqual(absent["name"], "absent_metadata_fallback_bt601_limited")
        self.assertTrue(absent["fallback"])
        import color as r2a_color

        rng = np.random.default_rng(7)
        height, width = 240, 320
        raw = rng.integers(0, 256, size=height * width * 3 // 2, dtype=np.uint8).tobytes()
        self.assertTrue(np.array_equal(yuv420p_to_rgb(raw, height, width, "limited"), r2a_color.yuv420p_to_rgb(raw)))

    def test_rank_tie_qualification_and_factorial(self):
        unique = complete_rank(200, [10, 20, 30])
        self.assertTrue(unique["ranked_first"] and qualifies(unique))
        self.assertFalse(qualifies(complete_rank(50, [10])))
        self.assertFalse(qualifies(complete_rank(100, [60])))
        self.assertTrue(qualifies(complete_rank(120, [50])))
        tied = complete_rank(200, [200, 10])
        self.assertFalse(tied["ranked_first"] and qualifies(tied))
        incomplete = complete_rank(200, [None, 10])
        self.assertFalse(incomplete["ranked_first"])
        self.assertFalse(qualifies(incomplete))
        contrast = factorial(1, 2, 4, 8)
        self.assertEqual(contrast["bg_minus_bb"], 3)
        self.assertEqual(contrast["gb_minus_bb"], 1)
        self.assertEqual(contrast["gg_minus_bb"], 7)
        self.assertEqual(contrast["interaction"], 3)
        self.assertIsNone(factorial(1, None, 4, 8)["interaction"])
        label = decision_label(True, True, False, 10, 1, 100, 20, True, True)
        self.assertEqual(label["primary_class"], "bb_available_but_gg_reduces_discrimination")
        self.assertTrue(label["strict_decision_degradation_witness"])
        weak = decision_label(False, False, False, 1, 1, 10, 10, False, False)
        self.assertEqual(weak["primary_class"], "native_evidence_already_weak")
        self.assertEqual(matrix_denominators("full")["different_cells"], 12)
        self.assertEqual(matrix_denominators("eval")["genuine_cells"], 3)

    def test_protocol_text_records_the_registered_rules(self):
        text = protocol_text()
        self.assertIn("absent_range_and_matrix_on_yuv420p: limited-range BT.601 fallback", text)
        self.assertIn("film-grain=8:film-grain-denoise=0:keyint=-1:scd=0:lp=1", text)
        self.assertIn(svt_params({"film_grain": 0, "denoise": None}), text)
        self.assertIn("thresholds_are_not_population_false_positive_rates: true", text)

    def test_signed_pce_shift_exclusion_and_undefined(self):
        import pce_scores

        rng = np.random.default_rng(11)
        left = rng.normal(size=(64, 64))
        right = np.roll(left, (3, -2), axis=(0, 1))
        peak = pce_scores.peak_search_pce(left, right)
        self.assertEqual((peak["shift_y"], peak["shift_x"]), (3, -2))
        boundary = np.roll(left, (30, 31), axis=(0, 1))
        located = pce_scores.peak_search_pce(left, boundary)
        self.assertEqual((located["shift_y"], located["shift_x"]), (30, 31))
        same = pce_scores.peak_search_pce(left, left)
        self.assertEqual((same["shift_y"], same["shift_x"]), (0, 0))
        self.assertEqual(pce_scores.exclusion_cardinality((64, 64), 0, 0), 121)
        self.assertEqual(pce_scores.exclusion_cardinality((240, 320), 5, 5), 121)
        undefined = np.zeros((32, 32))
        undefined[0, 0] = 5
        self.assertIsNone(pce_scores.signed_pce_from_surface(undefined, 0, 0)["pce"])
        defined_zero = np.ones((32, 32))
        defined_zero[0, 0] = 0
        self.assertEqual(pce_scores.signed_pce_from_surface(defined_zero, 0, 0)["pce"], 0.0)
        before = left.copy()
        other = right.copy()
        score_pair(left, other, with_upstream=True)
        self.assertTrue(np.array_equal(left, before))

    def test_matrix_denominators_and_upstream_fingerprint(self):
        rng = np.random.default_rng(19)
        references = {device: rng.normal(size=(32, 32)) for device in DEVICES}
        probes = {device: references[device] + rng.normal(scale=0.01, size=(32, 32)) for device in DEVICES}
        full = _role_matrix(references, probes, DEVICES)
        evaluation = _role_matrix({device: references[device] for device in EVALUATION}, {device: probes[device] for device in EVALUATION}, EVALUATION)
        self.assertEqual(sum(row["relation"] == "genuine" for row in full), 4)
        self.assertEqual(sum(row["relation"] == "different" for row in full), 12)
        self.assertEqual(sum(row["relation"] == "genuine" for row in evaluation), 3)
        self.assertEqual(sum(row["relation"] == "different" for row in evaluation), 6)
        images = [rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8) for _ in range(2)]
        self.assertTrue(extract_single_matches(images[0]))
        fingerprints, _ = process_sequence(images, (2,))
        upstream = module().extract_multiple_aligned(images, processes=1)
        self.assertTrue(np.array_equal(fingerprints[2], upstream))

    def test_d01_frame_identity_and_real_w2(self):
        source = ROOT / "datasets" / "VISION" / "native" / NATIVE_NAMES[("D01", "flat")]
        with tempfile.TemporaryDirectory() as tmp:
            bank = Path(tmp) / "bank.yuv"
            ffmpeg_raw(source, bank, 640, 384, 320, 168, 16, 17, "yuv420p")
            alone = Path(tmp) / "alone.yuv"
            ffmpeg_raw(source, alone, 640, 384, 320, 168, 16, 16, "yuv420p")
            self.assertEqual(bank.read_bytes()[: alone.stat().st_size], alone.read_bytes())
            full = Path(tmp) / "full.yuv"
            ffmpeg_raw(source, full, 640, 384, 320, 168, 16, 16, "yuvj420p")
            self.assertEqual(full.read_bytes(), alone.read_bytes())
            image = yuv420p_to_rgb(alone.read_bytes(), 384, 640, "full")
        self.assertTrue(extract_single_matches(image))

    def test_archives_and_stage_manifest(self):
        for item in ARCHIVES.values():
            path = ROOT / item["relative"]
            self.assertTrue(path.exists())
            self.assertEqual(path.stat().st_size, item["bytes"])
            self.assertEqual(sha256_file(path), item["sha256"])
        protocol = ROOT / "research" / "R2A" / "manifests" / "r2a_frozen_protocol.yaml"
        self.assertEqual(sha256_file(protocol), "041a9fa8d1697c0fa325c1ea87518e2d7f827958c9c2d68caab7d21ec13797d6")
        stage = ROOT / "research" / "R2B" / "results" / "r2a_stage_artifact_verification.csv"
        with stage.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 650)
        self.assertTrue(all(row["status"] == "match" for row in rows))
        npz = [row for row in rows if row["kind"] == "omitted_intermediate_npz"]
        self.assertEqual(len(npz), 144)
        self.assertTrue(all(row["classification"] == "original_local_file_hash_matched" for row in npz))
        for row in (rows[0], npz[0], rows[-1]):
            path = ROOT / "research" / "R2A" / row["relative_path"]
            self.assertEqual(sha256_file(path), row["actual_sha256"])

    def test_synthetic_svt_controls_are_not_camera_results(self):
        from r2b.rules import profile_by_id

        rng = np.random.default_rng(3)
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "in.yuv"
            frame = rng.integers(0, 255, size=64 * 64 * 3 // 2, dtype=np.uint8).tobytes()
            source.write_bytes(frame * 4)
            e0 = profile_by_id("E0-Q28")
            d0 = profile_by_id("E1-Q28-D0")
            bitstream = Path(tmp) / "e0.mp4"
            encoded = encode(source, bitstream, 64, 64, e0)
            self.assertIn("SVT-AV1 Encoder Lib v4.0.1", encoded["svt_version_line"])
            self.assertIsNone(encoded["film_grain_line"])
            self.assertNotIn("scale", " ".join(encoded["command"]))
            decoded = decode_pair(bitstream, Path(tmp) / "off.yuv", Path(tmp) / "on.yuv", 64, 64)
            self.assertEqual(decoded["frame_count"], 4)
            self.assertEqual(Path(tmp).joinpath("off.yuv").read_bytes(), Path(tmp).joinpath("on.yuv").read_bytes())
            self.assertTrue(all(frame["film_grain_present"] == 0 and frame["base_equals_rendered"] for frame in decoded["frames"]))
            self.assertEqual(decoded["frames"][0]["timestamp"], 0)
            existing = ROOT / "research" / "R2B" / "bitstreams" / "D01_flat_E0-Q28.mp4"
            if existing.exists():
                decoded96 = decode_pair(existing, Path(tmp) / "e0_off.yuv", Path(tmp) / "e0_on.yuv", 640, 384)
                self.assertEqual(decoded96["frame_count"], 96)
                self.assertEqual(Path(tmp).joinpath("e0_off.yuv").read_bytes(), Path(tmp).joinpath("e0_on.yuv").read_bytes())
                self.assertTrue(all(frame["film_grain_present"] == 0 for frame in decoded96["frames"]))
            grain = Path(tmp) / "d0.mp4"
            grain_encode = encode(source, grain, 64, 64, d0)
            self.assertIn("1 / 0 / 8", " ".join(grain_encode["film_grain_line"].split()))


if __name__ == "__main__":
    unittest.main()
