"""Checks for the physical word and accent fitter."""

import unittest

import numpy as np

from fit_rhythm import design, fit, word_indices, words


class RhythmTests(unittest.TestCase):
    def test_plan_tokens_keep_stress_and_clause_breaks(self):
        # "I know, you do?"
        labels = words(
            "0,0,0,0,0 13,0,0,1,1 35,0,2,1,1 16,1,2,1,0 41,0,0,1,0 "
            "40,0,0,3,1 8,0,0,3,0 20,0,2,3,1 8,1,2,3,0 44,0,0,3,0"
        )
        self.assertEqual(labels[1], [0, 1, 2, 2, [("OW", 1)]])
        self.assertEqual(labels[2], [1, 3, 0, 2, [("UW", 0)]])

    def test_neighbours_stop_at_clause_and_sentence_boundaries(self):
        rows = np.array(
            [
                [0, 0, 1, 2, 3, 1],
                [0, 0, 1, 0, 2, 1],
                [0, 1, 0, 0, 1, 1],
                [1, 0, 3, 0, 2, 1],
                [1, 0, 3, 1, 1, 1],
            ]
        )
        x = design(rows)
        np.testing.assert_array_equal(x[:, 5], [0, 0, 0, 0, 1])
        np.testing.assert_array_equal(x[:, 6], [1, 0, 0, 0, 0])
        np.testing.assert_array_equal(x[:, 12], [1, 0, 1, 0, 1])
        np.testing.assert_array_equal(x[:, 15], [0, 0, 1, 0, 0])
        np.testing.assert_array_equal(x[:, 22], [0, 0, 0, 0, 1])
        indices = word_indices(rows, np.array([[0, 1], [0, 2], [1, 1]]))
        np.testing.assert_array_equal(indices, [1, 2, 4])

    def test_identical_readings_and_local_rise(self):
        w = []
        v = []
        for i in range(100):
            for j in range(5):
                t = j * 0.25
                w.append([i, 0, 0, 2, 3, 1, t, t + 0.25, t, t + 0.25])
                v.append([i, j, 0, 1, t + 0.05, t + 0.15, t + 0.05, t + 0.15, 0, 0, 0, 0, 0, 0])
        w, v = np.array(w), np.array(v)
        result = fit(w, v)
        for row in result.values():
            self.assertFalse(np.any(row))
        v[:, 11:14] = [-0.8, 0, 0.8]
        result = fit(w, v)
        self.assertFalse(np.any(result["pitch"]))
        self.assertGreater(sum(result["slope"]), 0)
        v[:, 11:14] = np.nan
        with self.assertRaisesRegex(ValueError, "voiced vowels"):
            fit(w, v)


if __name__ == "__main__":
    unittest.main()
