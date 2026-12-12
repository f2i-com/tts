"""Small numerical tests for the offline prosody fit. Run with unittest discover -s tools."""
import unittest

import numpy as np

from fit_prosody import HOP, training_key, vowel_intervals


class RhythmTest(unittest.TestCase):
    def test_split_keeps_both_voices_together(self):
        for voice in ("male", "female"):
            self.assertTrue(training_key(f"{voice}_003"))
            self.assertFalse(training_key(f"{voice}_004"))
            self.assertFalse(training_key(f"{voice}_719"))

    def test_duration_gradient_and_uniform_speed(self):
        # Two vowel centres separated by a consonant, then a third vowel.
        edges = HOP * np.array([0, 6, 9, 17, 23])
        times = np.column_stack((edges[:-1], edges[1:]))
        x, y = vowel_intervals(np.array([1, 21, 2, 3]), times, 1.3 * times.mean(1), np.eye(4))
        # Derivative with respect to log(1 + hops). The bias sees the sum.
        np.testing.assert_allclose(x[0], np.array([3.5, 4, 4.5, 0, 12]) / 10)
        np.testing.assert_allclose(x[1], np.array([0, 0, 4.5, 3.5, 8]) / 7)
        np.testing.assert_allclose(y, 0, atol=1e-12)

    def test_skips_pauses_and_unreliable_alignments(self):
        phones = np.array([1, 0, 2, 3])
        times = np.arange(4)[:, None] * .1 + [0, .1]
        x, y = vowel_intervals(phones, times, np.array([.05, .15, .25, .26]), np.eye(4))
        self.assertEqual(x.shape, (0, 5))
        self.assertEqual(y.shape, (0,))


if __name__ == "__main__":
    unittest.main()
