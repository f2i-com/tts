import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from fit_cycles import MODES, N, RATE, ROOT, SIZE, WIN, basis, cycles, train


class CyclesTests(unittest.TestCase):
    def test_adjacent_periods_ignore_fixed_gain_and_polarity(self):
        t = np.arange(len(WIN)) / RATE
        x = np.cos(2 * np.pi * t * 150) + 0.4 * np.cos(2 * np.pi * t * 450)
        y, d = cycles(np.array([x, -2 * x]) * WIN, np.array([150.0, 150.0]))
        np.testing.assert_allclose(y[0], y[1], atol=1e-5)
        np.testing.assert_allclose(d, 0, atol=1e-4)
        np.testing.assert_allclose(y.mean(1), 0, atol=1e-6)
        np.testing.assert_allclose(y.std(1), 1, atol=1e-6)
        # Alternating shape while holding the dominant frequency steady.
        x += 0.09 * np.cos(2 * np.pi * t * 375)
        _, delta = cycles(x[None] * WIN, np.array([150.0]))
        self.assertGreater(np.std(delta), 0.01)

    def test_basis_preserves_the_band_limit(self):
        rows = np.random.default_rng(61).normal(size=(512, 88 + 3 * N + 3))
        modes = basis(rows)
        self.assertEqual(modes.shape, (N, MODES))
        spectrum = np.fft.rfft(modes.T)
        np.testing.assert_allclose(spectrum[:, 0], 0.0, atol=1e-6)
        np.testing.assert_allclose(spectrum[:, 15:], 0.0, atol=1e-6)
        blob = (ROOT / "src/render/cycles.bin").read_bytes()
        self.assertEqual(len(blob), SIZE)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
    def test_can_train_and_export_on_cpu(self):
        rows = np.random.default_rng(61).normal(size=(512, 88 + 3 * N + 3)).astype("f")
        rows[:, -3:] = 1
        context = ROOT / "src/render/fold_context.bin"
        with TemporaryDirectory() as folder:
            output = Path(folder) / "cycles.bin"
            train(rows, output, context, epochs=1)
            self.assertEqual(output.stat().st_size, SIZE)
            with self.assertRaises(ValueError):
                train(rows[:, :-1], output, context, epochs=1)
