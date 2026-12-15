"""Numerical checks for the physical voice control fitter."""
import unittest

import numpy as np

from fit_articulation import LIMITS, ONSET, PHONES, TERMS, fit, validate


class ArticulationTest(unittest.TestCase):
    def test_physical_pitch_onset_and_timing(self):
        rows = np.zeros((400, 12))
        rows[:, 4] = .1
        rows[:200, 0] = PHONES.index("IY")
        rows[200:, 0] = PHONES.index("S")
        rows[200:, 5] = np.log(1.12)
        rows[:, 6:9] = 50 + 100 * ONSET
        rows[:, 9:12] = -14
        table = fit(rows)
        vowel, consonant = (table[TERMS.index(key)] for key in ("IY", "S"))
        self.assertGreater(vowel[1], 0)
        self.assertGreater(vowel[3], 0)
        self.assertLess(vowel[2], 0)
        self.assertGreater(consonant[0], 0)
        np.testing.assert_array_equal(consonant[1:], 0)
        np.testing.assert_array_equal(table[TERMS.index("AA")], 0)
        for metric in validate(rows, table).values():
            self.assertLess(metric["after"], metric["before"])

    def test_no_pitch_evidence(self):
        rows = np.zeros((300, 12))
        rows[:, 1:4] = 1
        rows[:, 4] = .05
        rows[:, 5] = .8
        rows[:, 6:9] = np.nan
        table = fit(rows)
        self.assertTrue((abs(table) <= LIMITS).all())
        np.testing.assert_array_equal(table[:, 1:], 0)


if __name__ == "__main__":
    unittest.main()
