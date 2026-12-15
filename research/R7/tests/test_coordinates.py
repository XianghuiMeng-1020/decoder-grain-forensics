"""Wrap-around and sign-convention checks. These do not alter historical scores."""

import unittest

from r7.coordinates import (
    displacement_from_raw,
    outside_nonnegative_signed_range,
    raw_from_displacement,
    reconcile_row,
    signed_shift,
)


class CoordinateConventionTest(unittest.TestCase):
    def test_boundaries(self):
        for length in (8, 384, 640):
            self.assertEqual(signed_shift(0, length), 0)
            self.assertEqual(signed_shift(length // 2, length), length // 2)
            self.assertEqual(signed_shift(length // 2 + 1, length), length // 2 + 1 - length)
            self.assertEqual(signed_shift(length - 1, length), -1)
            self.assertFalse(outside_nonnegative_signed_range(0, length))
            self.assertFalse(outside_nonnegative_signed_range(length // 2, length))
            self.assertTrue(outside_nonnegative_signed_range(length // 2 + 1, length))

    def test_inverse_round_trip(self):
        for length in (8, 384, 640):
            for index in range(length):
                shift = displacement_from_raw(index, length)
                self.assertEqual(raw_from_displacement(shift, length), index)

    def test_nonzero_and_wrapped_peaks(self):
        cases = [(1, 2, 8, 8), (5, 7, 8, 8), (0, 0, 384, 640), (192, 320, 384, 640), (193, 321, 384, 640), (383, 639, 384, 640)]
        for y, x, height, width in cases:
            shift_y = displacement_from_raw(y, height)
            shift_x = displacement_from_raw(x, width)
            self.assertEqual(raw_from_displacement(shift_y, height), y)
            self.assertEqual(raw_from_displacement(shift_x, width), x)
            if y <= height // 2:
                self.assertEqual(shift_y, -y)
            else:
                self.assertEqual(shift_y, -(y - height))

    def test_common_location_is_not_relabeled_as_a_signed_shift(self):
        row = reconcile_row({
            "score_setting": "common_HBB",
            "shift_y": "354",
            "shift_x": "9",
            "pce": "1.5",
            "ncc": "",
        })
        self.assertEqual(row["raw_fft_index_y"], 354)
        self.assertEqual(row["pce"], "1.5")
        self.assertNotEqual(row["signed_displacement_y"], 354)
        self.assertTrue(outside_nonnegative_signed_range(354, 384))

    def test_ordinary_peak_uses_its_own_inverse(self):
        row = reconcile_row({"score_setting": "ordinary_peak_search", "shift_y": "-10", "shift_x": "108", "pce": "23", "ncc": ""})
        self.assertEqual(row["signed_displacement_y"], -10)
        self.assertEqual(row["raw_fft_index_y"], 10)
        self.assertEqual(row["raw_fft_index_x"], raw_from_displacement(108, 640))
        self.assertEqual(row["pce"], "23")


if __name__ == "__main__":
    unittest.main()
