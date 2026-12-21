import unittest

import numpy as np

from fit_neural_timing import PHONES, fit
from fit_tract_overlay import phone_warp
from prepare_neural_teacher import training_jobs


class TeacherTests(unittest.TestCase):
    def test_rotation_and_holdout(self):
        jobs = training_jobs([str(i) for i in range(15)])
        for i in range(15):
            voices = {k for k, readings in jobs.items() if (i, str(i)) in readings}
            if i % 5 == 4:
                self.assertFalse(voices)
            else:
                self.assertEqual(len(voices), 4)
                self.assertTrue({"ryan", "serena"} <= voices)
        self.assertTrue(all(jobs.values()))
        with self.assertRaises(ValueError):
            training_jobs(["Good morning", " good   MORNING "])

    def test_alignment_preserves_order_and_resolves_shared_edges(self):
        source = [["W", 0, 10], ["IY", 10, 40]]
        target = [["W", 0, 8], ["IY", 12, 30]]
        warp = phone_warp(source, target)
        np.testing.assert_allclose(warp([0, 0.05, 0.2]), [0, 0.05, 0.15])
        for invalid in [
            [["Y", 0, 8], ["IY", 8, 20]],
            [["W", 0, 12], ["IY", 11, 20]],
            [["W", 0, 0], ["IY", 0, 20]],
        ]:
            with self.assertRaises(ValueError):
                phone_warp(source, invalid)

    def test_timing_table_separates_final_phones_and_registers(self):
        pairs = []
        for female in (0, 1):
            for first, last in [("S", "IY"), ("IY", "S")]:
                source = [(first, 0, 10), (last, 10, 30)]
                target = [(first, 0, 10), (last, 10, 30 if female else 20)]
                pairs.append((female, source, target))
        table = fit(pairs, 0.35)
        self.assertEqual(table.nbytes, 164)
        self.assertFalse(table[1].any())
        self.assertFalse(table[0, 0].any())
        self.assertFalse(table[:, :, 0].any())
        self.assertLess(table[0, 1, PHONES.index("IY")], 0)
        with self.assertRaises(ValueError):
            fit([], 0.35)
