"""Checks for the paired formant timing fit. No reference audio required."""
import unittest

import numpy as np

from fit_coarticulation import CLASS, DISTANCE, fit, gestures


class CoarticulationTest(unittest.TestCase):
    def test_direction_and_pauses(self):
        phones = [("T", 0, 60), ("EH", 60, 165), ("N", 165, 210),
                  ("IY", 255, 355), ("S", 380, 490)]
        self.assertEqual(list(gestures(phones)), [
            (CLASS["T"], 0, 60, 165), (CLASS["N"], 1, 165, 60),
        ])

    def test_directional_timing_is_independent_of_formant_shift(self):
        # An F2 movement 50% longer in the reference. F1 and F3 only
        # change amplitude. With 100 examples the fit shrinks halfway.
        x = np.maximum(0, 1 - DISTANCE / 20)
        y = np.maximum(0, 1 - DISTANCE / 30)
        row = np.r_[CLASS["S"], 0, 40*x, 150*x, -80*x, -70*x, 90*y, 150*x]
        table = fit(np.tile(row, (100, 1)))
        np.testing.assert_array_equal(table[CLASS["S"], 0], [100, 125, 100])
        np.testing.assert_array_equal(table[:, 1], 100)
        np.testing.assert_array_equal(table[CLASS["N"]], 100)

    def test_unreliable_tracks_keep_original_timing(self):
        data = np.zeros((120, 2 + 6 * len(DISTANCE)))
        data[:100, 3] = np.nan
        np.testing.assert_array_equal(fit(data), 100)


if __name__ == "__main__":
    unittest.main()
