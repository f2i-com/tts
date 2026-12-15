"""Numerical checks for the offline duration fit."""
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from fit_cadence import Cadence, STRESS, fit, rhythm, solve, stress_labels
from fit_prosody import HOP


class CadenceTest(unittest.TestCase):
    def test_vowel_labels_follow_the_plan(self):
        phones = np.array([0, 22, 1, 16, 0, 2, 32])
        labels = stress_labels(phones, "K AE1 AY2 | AH0 T")
        np.testing.assert_array_equal(labels, [-1, -1, 1, 2, -1, 0, -1])
        with self.assertRaisesRegex(ValueError, "vowel count"):
            stress_labels(phones, "K AE1 T")

    def test_rate_cancels_and_differences_do_not_cross_pauses(self):
        phones = np.array([1, 22, 1, 2, 0, 2, 1])
        times = np.arange(len(phones))[:, None] * .1 + [0, .1]
        mapped = 1.2 * times.mean(axis=1)
        x, y, diff, change = rhythm(phones, times, mapped, np.eye(len(phones)))
        self.assertEqual(x.shape, (3, 8))
        np.testing.assert_allclose(x.mean(0), 0., atol=1e-12)
        np.testing.assert_allclose(y, 0., atol=1e-12)
        np.testing.assert_allclose(diff, [x[1] - x[0]], atol=1e-12)
        np.testing.assert_allclose(change, [0.], atol=1e-12)
        mapped[3] += .02
        _, _, _, change = rhythm(phones, times, mapped, np.eye(len(phones)))
        self.assertGreater(change[0], 0.)

    @staticmethod
    def pair(shift):
        return Cadence(np.array([.11, .075]), np.array([1, 0]), np.array([-shift, shift]),
                       np.ones(2), np.empty((0, 5)), np.empty(0), np.empty((0, 5)), np.empty(0))

    def test_pace_and_stress_constraints_are_per_voice(self):
        x = np.column_stack((np.eye(4), np.ones(4)))
        data = Cadence(*(np.concatenate(col) for col in zip(self.pair(.04), self.pair(.02))))
        female = np.array([False, False, True, True])
        delta = solve(x, np.ones(4), female, data)
        elapsed = (data.duration + HOP) * (x @ delta)
        relative = (data.duration + HOP) / data.duration
        for mask in (female, ~female):
            self.assertAlmostEqual(elapsed[mask].sum(), 0.)
            observed = np.diff((elapsed / data.duration)[mask])
            expected = STRESS * np.diff((relative * data.target)[mask])
            np.testing.assert_allclose(observed, expected)
        with self.assertRaisesRegex(ValueError, "unstressed"):
            solve(x, np.ones(4), female, data._replace(stress=np.ones(4)))

    def test_only_training_examples_affect_existing_duration_layer(self):
        layer = struct.pack("<BII4e", 0, 1, 4, 0., 0., 0., 0.) + struct.pack("<BIIe", 0, 1, 1, 0.)
        base = b"head" + layer + b"tail"
        keys = ["male_000", "female_000", "male_004", "female_004"]
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            for key, hidden in zip(keys, np.split(np.eye(4), 2)):
                np.savez(work / key, phones=np.ones(2), hidden=np.stack([hidden] * 3), offsets=[4, 0, 0])
            pairs = [self.pair(.04), self.pair(.02), self.pair(.09), self.pair(.07)]
            fitted = fit(base, work, keys, pairs)
            self.assertNotEqual(fitted, base)
            self.assertEqual(len(fitted), len(base))
            self.assertTrue(fitted.startswith(b"head") and fitted.endswith(b"tail"))
            pairs[-2:] = [self.pair(-.3), self.pair(-.4)]
            self.assertEqual(fitted, fit(base, work, keys, pairs))


if __name__ == "__main__":
    unittest.main()
