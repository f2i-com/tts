"""Offline checks for the timing and resonance tables used in speech."""

from collections import defaultdict
import unittest

import numpy as np

import fit_word_joins as fit


class JoinTests(unittest.TestCase):
    def test_adjacent_phones_share_a_45_ms_ramp(self):
        ids = np.repeat([fit.PHONES.index(p) for p in ["N", "DH"]], 15)
        words = np.repeat([0, 1], 15)
        rows, w = fit.features(ids, words, np.zeros_like(ids))
        np.testing.assert_array_equal(rows[14, 7:9], rows[15, 5:7])
        np.testing.assert_allclose(w[6:15, 7:9], w[23:14:-1, 5:7])
        self.assertTrue((np.diff(w[6:15, 7]) > 0).all())
        self.assertGreater(w[6, 7], 0)
        self.assertEqual(w[5, 7], 0)
        words[15] = -1
        _, w = fit.features(ids, words, np.zeros_like(ids))
        np.testing.assert_array_equal(w[:, 5:], 0)

    def test_identical_vowels_restart_at_the_next_word(self):
        ids = np.ones(12, dtype=int)
        word = np.repeat([0, 1], 6)
        rows, w = fit.features(ids, word, 1 - word)
        np.testing.assert_array_equal(rows[:6, -2:] - rows[6:, -2:], 16)
        np.testing.assert_allclose(w[:6, -1], w[6:, -1])
        np.testing.assert_allclose(w[:6, -1], -w[5::-1, -1])
        self.assertGreater(w[5, -1], 0)

    def test_timing_excludes_pauses_and_internal_transitions(self):
        pairs = defaultdict(list)
        plan = {
            "words": [("in", 0, 20), ("the", 20, 38)],
            "phones": [("IH", 0, 10), ("N", 10, 20), ("DH", 20, 30), ("AX", 30, 38)],
        }
        other = [("IH", 0, 8), ("N", 8, 13), ("DH", 13, 24), ("AX", 24, 38)]
        fit.collect(pairs, plan, other)
        self.assertEqual(dict(pairs), {(1, 7): [[10, 10, 5, 11]]})
        other[2] = ("DH", 14, 24)
        fit.collect(pairs, plan, other)
        self.assertEqual(len(pairs[1, 7]), 1)
        q = np.frombuffer(fit.timing(pairs), "i1").reshape(9, 9, 2)
        self.assertLess(q[1, 7, 0], 0)
        np.testing.assert_array_equal(q[0], 0)

    def test_pack_preserves_previous_filter_with_zero_residual(self):
        weights = np.zeros((fit.OLD_ROWS + fit.EXTRA_ROWS, 16))
        original = bytes([15] * (fit.OLD_ROWS * 16))
        old, flow = fit.pack(weights, original)
        self.assertEqual(old, original)
        self.assertEqual(flow, bytes(2336))
        weights[3, 1] = np.nan
        with self.assertRaises(ValueError):
            fit.pack(weights, original)


if __name__ == "__main__":
    unittest.main()
