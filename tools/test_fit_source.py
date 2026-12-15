"""Checks for the paired vowel dynamics fit."""

import unittest

import numpy as np

from fit_source import POINTS, fit, table


class SourceFitTests(unittest.TestCase):
    def setUp(self):
        # A balanced set of vowels spanning two stress levels and pitches.
        self.rows = np.zeros((400 * len(POINTS), 11))
        self.rows[:, 1] = np.repeat(np.arange(400) % 2, len(POINTS))
        self.rows[:, 3] = 0.1
        self.rows[:, 4] = np.tile(POINTS, 400)
        self.rows[:, 5] = self.rows[:, 8] = np.repeat(np.arange(400) % 5 - 2, len(POINTS))

    def test_matching_points_and_bad_alignments(self):
        self.rows[::6, 8] = np.nan
        self.rows[1::6, 9] = -20
        self.rows[2::6, 5] = 12
        np.testing.assert_array_equal(table(self.rows), np.zeros((3, 7)))
        with self.assertRaisesRegex(ValueError, "reliable"):
            fit(self.rows[:10])

    def test_recovers_independent_pitch_level_and_tone_changes(self):
        position = 2 * self.rows[:, 4] - 1
        self.rows[:, 8] += self.rows[:, 1] - 0.5
        self.rows[:, 9] = -0.5 * self.rows[:, 8]
        self.rows[:, 10] = -3 * position
        pitch, level, tone = table(self.rows)
        self.assertGreater(pitch[0], 10)
        self.assertEqual(pitch[-1], 0)
        self.assertLess(level[-1], -8)
        self.assertAlmostEqual(level[0], 0, delta=1)
        self.assertLess(tone[2], -30)
        self.assertEqual(tone[-1], 0)


if __name__ == "__main__":
    unittest.main()
