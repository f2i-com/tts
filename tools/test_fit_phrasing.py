import unittest
import numpy as np

from fit_phrasing import MIX, design, example, fit, pack


class PhrasingTests(unittest.TestCase):
    @staticmethod
    def pair(gap):
        return {
            "words": [["me", 0, 40], ["too", 40 + gap, 80 + gap]],
            "phones": [
                ["M", 0, 15],
                ["IY", 15, 40],
                ["T", 40 + gap, 55 + gap],
                ["UW", 55 + gap, 80 + gap],
            ],
            "frames": [[1840, 90, -200]] * (80 + gap),
        }

    def test_silent_gap_is_separate_from_vowels_and_consonants(self):
        rows = np.zeros((2, 52))
        rows[0, [27, 32, 41]] = 1
        rows[1, [25, 31]] = 1
        data = example(self.pair(60), self.pair(30), rows)
        self.assertEqual(data.shape, (2, 70))
        np.testing.assert_array_equal(data[:, 56:58], 0)
        self.assertLess(data[0, 58], 0)
        np.testing.assert_array_equal(data[:, -5], [1, 0])
        model = fit(data)
        self.assertLess(data[0, :56] @ model[2], 0)
        self.assertEqual(example(self.pair(60), self.pair(30), rows * 0).shape[0], 0)

    def test_alignment_checks(self):
        rows = np.zeros((2, 52))
        bad = self.pair(30)
        bad["phones"][0][0] = "S"
        with self.assertRaisesRegex(ValueError, "phones"):
            example(self.pair(30), bad, rows)
        bad = self.pair(30)
        bad["phones"][0][1] = -3
        with self.assertRaisesRegex(ValueError, "span"):
            example(self.pair(30), bad, rows)

    def test_register_order_and_control_units(self):
        rows = np.zeros((2, 52))
        rows[0, [27, 32]] = 1
        rows[1, [25, 31]] = 1
        np.testing.assert_array_equal(
            design(rows)[:, 52:], [[1, 0, 1, 0], [0, 1, 0, 1]]
        )
        weights = np.zeros((2, 7, 56))
        weights[1, 2, 41] = -0.4
        data = pack(weights, MIX)
        self.assertEqual(len(data), 784)
        self.assertEqual(data[:392], bytes(392))
        self.assertEqual(np.frombuffer(data, "i1").reshape(2, 7, 56)[1, 2, 41], -47)
        weights[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            pack(weights, MIX)
