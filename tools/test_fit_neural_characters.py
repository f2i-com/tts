"""Regression tests for the tiny per-phone neural character tables."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import fit_neural_characters as timbre


class CharacterTimbreTests(unittest.TestCase):
    def test_matched_speaker_training_uses_only_shared_approved_text(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            manifest = [
                {"text": "One.", "split": "training"},
                {"text": "Two.", "split": "training"},
                {"text": "Three.", "split": "validation"},
            ]
            (directory / "manifest.json").write_text(json.dumps(manifest))
            pairs = [
                (name, directory / name, directory / f"speaker_{id_:03d}.wav")
                for name in timbre.NAMES
                for id_ in (0, 1)
            ]
            groups = timbre.common_lines(pairs[:-1])
            self.assertEqual([g[0][2] for g in groups], ["One."] * 6)
            self.assertTrue(all(len(g) == 1 for g in groups))
            with self.assertRaises(ValueError):
                timbre.common_lines(pairs[:-2])
            with self.assertRaises(ValueError):
                timbre.common_lines(
                    pairs + [("ivy", directory, directory / "name_002.wav")]
                )

    def test_training_trajectory_respects_unvoiced_sounds_and_time_offset(self):
        phones = [("IY", 3, 9), ("N", 9, 13), ("Y", 13, 15), ("S", 15, 21)]
        ids, w = timbre.trajectory(phones, 160 * 8)
        np.testing.assert_array_equal(ids[:6], [0, 0, 0, 17, 17, 22])
        np.testing.assert_allclose(w.sum(1), [1, 1, 1, 0.32, 0.32, 0.72, 0, 0, 0])
        np.testing.assert_allclose(w[2], [1 / 3, 2 / 3])

    def test_residual_smoothing_stays_within_each_character_phone_and_knot(self):
        base = np.zeros((6, 23, 2, 62))
        candidate = base.copy()
        candidate[2, 4, 1, 23] = 4
        result = timbre.combine(base, candidate)
        self.assertGreater(result[2, 4, 1, 22], 0)
        result[2, 4, 1] = 0
        np.testing.assert_array_equal(result, 0)

    def test_learns_a_moving_resonance_without_fitting_rejected_frames(self):
        u = np.tile([0.2, 0.5, 0.8], 100)
        x = np.zeros((len(u), 3 + len(timbre.BANDS)))
        x[:, 1] = u
        x[:, 2] = 1
        x[:, 15:20] = 12 * (u[:, None] - 0.5)
        first = timbre.fit(x)
        self.assertLess(first[0, 0, 14], 0)
        self.assertGreater(first[0, 1, 14], 0)
        np.testing.assert_allclose(first[1, 0], first[1, 1])
        x[:, 2] = 0
        x[:, 3:] = 42
        with self.assertRaises(ValueError):
            timbre.fit(x)

    def test_quantization_matches_the_neural_renderer(self):
        weights = np.zeros((6, 23, 2, 62))
        weights[0, 0, 0, :2] = [1.0, -1.0]
        weights[-1, -1, -1, -1] = 20
        packed = timbre.pack(weights, 0.6)
        self.assertEqual(len(packed), 17112)
        values = np.frombuffer(packed, "i1")
        np.testing.assert_array_equal(values[[0, 1, -1]], [12, -12, 120])
        with self.assertRaises(ValueError):
            timbre.pack(weights[:, :, :, :32], 1)
        with self.assertRaises(ValueError):
            timbre.pack(weights, np.nan)
        weights[0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            timbre.pack(weights, 1)


if __name__ == "__main__":
    unittest.main()
