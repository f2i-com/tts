"""Tests for the physical vowel tone fit."""

import unittest

import numpy as np

from fit_phonation import VOWELS, bands, design, fit
from fit_source import POINTS
from fit_prosody import SR


class PhonationTests(unittest.TestCase):
    def setUp(self):
        n = 600
        self.rows = np.zeros((n * len(POINTS), 11))
        self.rows[:, 0] = np.repeat(np.arange(n) % 2, len(POINTS))
        self.rows[:, 1] = np.repeat((np.arange(n) // 2) % 2, len(POINTS))
        self.rows[:, 4] = np.tile(POINTS, n)

    def test_recovers_vowel_direction_and_air_movement(self):
        # Excess mid-band level for IY, deficit for IH. The teacher's
        # high band becomes quieter towards the end of both vowels.
        self.rows[:, 6] = np.where(self.rows[:, 0] == 0, 3, -5)
        self.rows[:, 10] = -40 - 8 * self.rows[:, 4]
        coeff = fit(self.rows)
        self.assertEqual(len(coeff["mid"]), len(VOWELS) + 5)
        self.assertGreater(coeff["mid"][0], 20)
        self.assertLess(coeff["mid"][1], -30)
        self.assertLess(coeff["air"][-3], -20)
        self.assertEqual(coeff["mid"][-3], 0)
        # The air controls use relative levels, so line gain cancels.
        self.rows[:, 10] += 11
        self.assertEqual(coeff, fit(self.rows))

    def test_feature_order_and_pitch_limits(self):
        self.rows[0, :6] = [3, 1, 1, 0.1, 0.75, 9]
        x = design(self.rows[:1])[0]
        np.testing.assert_array_equal(x[:-5], np.eye(len(VOWELS))[3])
        np.testing.assert_allclose(x[-5:], [0.5, 1.0, 0.5, 1 / 12, 8.0])

    def test_silence_and_unreliable_pitch_are_excluded(self):
        silent = bands(np.zeros(SR), "male", POINTS)
        self.assertTrue(np.isnan(silent).all())
        self.rows[::2, 8] = np.nan
        self.rows[1::2, 5] = -12
        with self.assertRaisesRegex(ValueError, "Too few"):
            fit(self.rows)

    def test_relative_bands_match_synthetic_harmonics(self):
        t = 2 * np.pi * 125 * np.arange(SR) / SR
        x = np.sin(t) + 0.1 * np.sin(20 * t) + 0.01 * np.sin(48 * t)
        values = bands(x, "male", POINTS)
        np.testing.assert_allclose(values[:, 1], -20, atol=0.05)
        np.testing.assert_allclose(values[:, 2], -40, atol=0.05)


if __name__ == "__main__":
    unittest.main()
