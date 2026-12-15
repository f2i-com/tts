"""Keep training features, target units and the embedded weights in sync."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from fit_delivery import HIDDEN, INPUTS, OUTPUTS, collect, features, measure_corpus
from fit_tract_filter import ROOT


class DeliveryTests(unittest.TestCase):
    def test_neighbour_direction_distance_and_stress(self):
        ac = np.tile([110.0, 500.0, 1500.0, 2600.0, 1.0, 0.0], (150, 1))
        ac[:20, 0] *= 2 ** (-5 / 12)
        vowels = [(0, 20, 1), (30, 45, 0), (90, 110, 1)]
        x = features(ac, vowels, 1, False)
        self.assertEqual(x.shape, (INPUTS,))
        np.testing.assert_allclose(x[18:22], [-1, 0, 0, 1])
        np.testing.assert_array_equal(x[22:], [0, 2, 0, 0])
        self.assertEqual(features(ac, vowels, 2, True)[3], 1)

    def test_utterance_pitch_and_level_removed_but_slope_retained(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            key = "female_000"
            np.savez(root / "sequences.npz", keys=[key], lengths=[50])
            ac = np.tile([195.0, 500.0, 1500.0, 2600.0, 1.0, 0.0], (50, 1))
            ac.astype("<f4").tofile(root / (key + ".ac"))
            (root / (key + ".json")).write_text(
                json.dumps([["AE", 1, 0, 0.1], ["UW", 0, 0.15, 0.25]])
            )
            z = np.zeros((50, 9))
            z[:, [0, 4, 8]] = 1
            z[:, 5] = 3
            z[:, 6] = 2
            z[:8, 5] -= 1
            z[13:20, 5] += 1
            rows = collect(root, z)
            self.assertEqual(rows.shape, (2, INPUTS + OUTPUTS + 1))
            np.testing.assert_allclose(rows[:, [INPUTS, INPUTS + 3]], 0)
            np.testing.assert_allclose(rows[:, INPUTS + 1], [1, 0])

    def test_incorrect_training_split_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "lines.json").write_text(json.dumps(["A"] * 5))
            np.savez(root / "sequences.npz", keys=["female_004"])
            with self.assertRaisesRegex(ValueError, "Mismatched recording split"):
                measure_corpus(root, root, 1)

    def test_shipped_model_size(self):
        expected = (INPUTS + 8) * HIDDEN + (HIDDEN + 8) * OUTPUTS
        self.assertEqual((ROOT / "src/render/delivery.bin").stat().st_size, expected)


if __name__ == "__main__":
    unittest.main()
