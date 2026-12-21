"""Small synthetic checks for the physical vowel fit. No model downloads."""

import unittest

import numpy as np

from check_serena_vowels import compare, joined
from fit_vowel_gesture import connected_release, contours, examples, fit, pack


class VowelMotionTests(unittest.TestCase):
    def test_word_comparison_requires_a_shared_join_and_aligns_the_reference(self):
        audio = np.sin(np.arange(9000) * 0.08)
        old = ({"words": [("in", 0, 20), ("the", 20, 40), ("car", 43, 65)]}, audio)
        new = ({"words": [("in", 0, 20), ("the", 20, 40), ("car", 40, 65)]}, audio)
        ref = (
            {"words": [("in", 3, 23), ("the", 23, 43), ("car", 43, 68)]},
            audio * 0.5,
        )
        n, count, ms, level, db = joined([(old, ref)], [(new, ref)])
        self.assertEqual((n, count), (3, 1))
        np.testing.assert_allclose(ms, [5, 0])
        np.testing.assert_allclose([level, db], 0, atol=1e-8)
        with self.assertRaises(ValueError):
            joined([(old, ref)], [(({"words": [("it", 0, 20)]}, audio), ref)])

    def test_long_vowel_comparison_uses_both_clocks_and_ignores_gain(self):
        audio = np.sin(np.arange(7200) * 0.08)
        voice = ([("IY", 7, 31), ("UW", 31, 54)], audio)
        target = ([("IY", 10, 34), ("UW", 34, 57)], audio * 0.5)
        count, error, drop = compare([(voice, target)])
        self.assertEqual(count, 1)
        self.assertAlmostEqual(error, 0.0)
        self.assertAlmostEqual(drop[0], drop[1])
        with self.assertRaises(ValueError):
            compare([(voice, ([("IY", 2, 16), ("UW", 16, 40)], audio))])

    def test_connected_release_keeps_the_middle_knot_and_tapers(self):
        data = np.zeros((16, 3, 5, 17))
        data[1, 2, 0, 1] = 126
        result = np.frombuffer(connected_release(data), "i1").reshape(data.shape)
        self.assertEqual(result[1, 2, 0, 1], 126)
        np.testing.assert_array_equal(result[:, :, 2], 0)
        self.assertTrue((np.diff(result[0, 0], axis=0) <= 0).all())
        self.assertLess(result[0, 0, -1, 0], 0)
        self.assertLess(result[0, 0, -1, 1], result[0, 0, -1, 0])

    def test_levels_ignore_recording_gain(self):
        x = np.sin(np.arange(9600) * (2 * np.pi * 190 / 24000))
        at = np.arange(10, 55, 4)
        np.testing.assert_allclose(contours(x, at), contours(0.25 * x, at), atol=1e-5)
        with self.assertRaises(ValueError):
            contours(np.zeros_like(x), at)

    def test_pairing_uses_the_individual_phone_boundaries(self):
        x = np.sin(np.arange(19200) * 0.08)
        for consonant, group in [("K", 0), ("L", 1), ("NG", 2)]:
            source = ([("IY", 10, 40), (consonant, 40, 55)], x)
            reference = ([("IY", 15, 51), (consonant, 51, 59)], x)
            ((key, bands),) = examples(source, reference)
            self.assertEqual(key, (0, group))
            self.assertEqual(bands.shape, (5, 17))
            self.assertTrue(np.isfinite(bands).all())
        with self.assertRaises(ValueError):
            examples(source, ([("AY", 12, 36)], x))

    def test_sparse_contexts_and_quantization(self):
        with self.assertRaises(ValueError):
            fit([])
        rows = [((4, 0), np.full((5, 17), 100.0)), ((7, 1), np.full((5, 17), -100.0))]
        table = fit(rows)
        self.assertEqual(table.shape, (16, 3, 5, 17))
        self.assertTrue(np.isfinite(table).all())
        self.assertGreater(table[4, 0, 0, 0], table[7, 1, 0, 0])
        data = pack(table)
        self.assertEqual(len(data), 4080)
        self.assertEqual(pack(fit(rows[::-1])), data)


if __name__ == "__main__":
    unittest.main()
