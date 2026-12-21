"""Synthetic regression tests for the rhythm and vowel fits."""

import unittest
import numpy as np

from check_serena_vowels import matched
from fit_syllable_rhythm import WIDTH, example, fit, pack, release
from fit_tract_filter import PHONES


def take():
    return {
        "arp": "B OW1 T | IY0",
        "phones": [["B", 0, 10], ["OW", 10, 39], ["T", 39, 50], ["IY", 60, 80]],
        "words": [["boat", 0, 50], ["he", 60, 80]],
        "pitch": [1870] * 80,
    }


class RhythmTests(unittest.TestCase):
    def test_features_and_silence(self):
        rows = np.zeros((2, 52))
        rows[0, 25] = 1
        a = example(take(), take(), rows)
        self.assertEqual(a.shape, (4, WIDTH + 9))
        self.assertEqual(a[1, 52], 1)
        self.assertEqual(a[3, 52], 0)
        np.testing.assert_array_equal(a[:, 53:55], [[1, 0], [0, 0], [0, 1], [1, 1]])
        self.assertEqual(a[1, 62 + PHONES.index("OW")], 1)
        self.assertEqual(a[1, 62 + 41 + PHONES.index("B")], 1)
        self.assertEqual(a[3, 62 + 41], 1)
        self.assertEqual(a[2, 62 + 82], 1)
        self.assertTrue(np.all(a[:, WIDTH + 3 :] == 0))
        bad = take()
        bad["phones"][1][0] = "AW"
        with self.assertRaises(ValueError):
            example(take(), bad, rows)

    def test_fit_and_packing(self):
        source = take()
        target = take()
        target["phones"][1][2] = 30
        target["phones"][2][1] = 30
        data = example(source, target, np.ones((2, 52)))
        table = fit(data)
        self.assertLess(table[0] @ data[1, :WIDTH], 0)
        self.assertGreater(table[1] @ data[2, :WIDTH], 0)
        packed = pack(table)
        self.assertEqual(len(packed), 927)
        self.assertEqual(packed[-2:], bytes([16, 30]))
        with self.assertRaises(ValueError):
            pack(table * np.nan)

    def test_vowel_release(self):
        old = np.zeros((16, 3, 5, 17), dtype=np.int8)
        old[1, 0, 2, 2] = 12
        delta = np.zeros_like(old, dtype=float)
        self.assertEqual(release(old.tobytes(), delta), old.tobytes())
        delta[:, :, 4, 0] = -10
        new = np.frombuffer(release(old.tobytes(), delta), dtype=np.int8).reshape(
            old.shape
        )
        np.testing.assert_array_equal(new[:, :, :4], old[:, :, :4])
        self.assertTrue((new[:, :, 4] < 0).all())

    def test_matching_uses_the_same_vowels(self):
        x = np.sin(np.arange(80 * 120) * 2 * np.pi / 120)
        old = ([("OW", 5, 35), ("IY", 38, 68)], x)
        new = ([("OW", 5, 35), ("IY", 38, 60)], x)
        ref = ([("OW", 8, 38), ("IY", 41, 71)], x)
        n, long, ms, st, db = matched([(old, ref)], [(new, ref)])
        self.assertEqual((n, long), (2, 1))
        np.testing.assert_array_equal(ms, [0, 20])
        np.testing.assert_allclose(st, 0.0)
        np.testing.assert_allclose(db, 0.0)
