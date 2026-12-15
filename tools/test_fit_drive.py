"""Controller feature, measurement and export checks."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

import fit_drive as drive


class DriveTests(unittest.TestCase):
    def test_feature_positions_match_rust(self):
        ac = np.zeros((52, 6))
        ac[:, :4] = [104, 500, 1480, 2480]
        ac[2:50, 4] = 0.95
        x, ids = drive.inputs(ac, [("AE", 2, 50)], [("AE", True, 0.01, 0.25)], False)
        row = x[2]
        self.assertEqual(4, ids[2])
        self.assertEqual(row[:41].sum(), 1)
        self.assertEqual(row[4], 1)
        self.assertEqual(row[45], -1)
        self.assertEqual(row[53], 0)
        self.assertAlmostEqual(row[57], 0.9)
        np.testing.assert_allclose(row[71:74], [-1, -47 / 48, 1 - 2 * (47 / 48) ** 2])
        np.testing.assert_array_equal(row[74:78], [1.5, 1, 1, 1])
        self.assertEqual(row[79], 1)
        self.assertIsNone(drive.inputs(ac, [], [], True))

    def test_shift_separates_left_from_right(self):
        # A constant gain is not a formant shift.
        centres = np.array([[500, 1700, 2700]])
        hz = drive.FREQ[:220][None, :]

        def envelope(shift):
            return sum(
                18 * np.exp(-0.5 * ((hz - c - shift) / 145) ** 2) for c in centres[0]
            )

        a = envelope(0)
        left = drive.resonances(a, envelope(-40), centres)
        right = drive.resonances(a, envelope(40), centres)
        self.assertTrue(np.all(left[:, :3] < 0))
        self.assertTrue(np.all(right[:, :3] > 0))
        np.testing.assert_allclose(drive.resonances(a, a + 4, centres), 0, atol=1e-8)

    def test_frequency_and_level(self):
        t = np.arange(12000) / drive.RATE
        for female, f0 in [(False, 110), (True, 192)]:
            audio = np.sin(2 * np.pi * f0 * t)
            centres = np.array([0.125, 0.25])
            x, _ = drive.describe(audio, centres, female)
            y, _ = drive.describe(0.5 * audio, centres, female)
            np.testing.assert_allclose(2 ** (x[:, 0] / 12), f0, atol=0.5)
            np.testing.assert_allclose(x[:, 1] - y[:, 1], 6.0206, atol=0.001)

    def test_refuses_held_out_keys(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            np.savez(
                path / "sequences.npz",
                keys=["female_004"],
                timing=[[0, 1]],
                lengths=[1],
            )
            with self.assertRaisesRegex(ValueError, "Evaluation"):
                list(drive.jobs([(path, path)], path))

    def test_export_layout(self):
        model = drive.network()
        packed = drive.pack(model)
        self.assertEqual(len(packed), 11584)
        start = 0
        for layer in model[::2]:
            w = layer.weight.detach().numpy()
            n = w.shape[0]
            q = np.frombuffer(packed, "i1", w.size, start).reshape(w.shape)
            start += w.size
            scale, bias = np.frombuffer(packed, "<f4", 2 * n, start).reshape(2, n)
            start += 8 * n
            self.assertTrue(
                np.all(np.abs(q * scale[:, None] - w) <= scale[:, None] * 0.5001)
            )
            np.testing.assert_array_equal(bias, layer.bias.detach().numpy())
        self.assertEqual(start, len(packed))
