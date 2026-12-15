import unittest

import numpy as np

from fit_glottis import RATE, ROOT
from fit_vibration import CHANNELS, MODES, OUTPUTS, SIZE, STEPS, targets, trajectory


class VibrationTests(unittest.TestCase):
    def test_constant_glottis_has_no_artificial_pitch_or_level_motion(self):
        t = np.arange(RATE) / RATE
        x = np.sin(2 * np.pi * 200 * t) + 0.33 * np.sin(2 * np.pi * 400 * t)
        spans = np.array([[0.25, 0.55]])
        trace, voiced = trajectory(x, spans, True, True)
        self.assertTrue(voiced.all())
        self.assertEqual(trace.shape, (1, STEPS, CHANNELS))
        self.assertTrue(np.isfinite(trace).all())
        self.assertLess(np.ptp(trace[0, :, 0]), 0.03)
        self.assertLess(np.ptp(trace[0, :, 1]), 0.02)
        _, voiced = trajectory(np.zeros_like(x), spans, True, False)
        self.assertFalse(voiced.any())

    def test_motion_is_invariant_to_register_and_gain(self):
        rng = np.random.default_rng(118)
        y = rng.normal(size=(100, STEPS, CHANNELS))
        z = rng.normal(size=(100, STEPS, 2))
        mu, w, a = targets(y, z)
        y[:, :, 0] += 12
        z[:, :, 1] -= 6
        mu2, w2, a2 = targets(y, z)
        np.testing.assert_allclose(mu, mu2, atol=1e-8)
        self.assertEqual(w.shape, (OUTPUTS, MODES))
        np.testing.assert_allclose(a @ w.T, a2 @ w2.T, atol=1e-8)
        modes = w.reshape(STEPS, CHANNELS, MODES)
        np.testing.assert_allclose(modes.sum(axis=0), 0, atol=1e-8)
        np.testing.assert_allclose(
            (modes * np.linspace(-1, 1, STEPS)[:, None, None]).sum(0), 0, atol=1e-8
        )

    def test_shipped_vibration_model(self):
        raw = (ROOT / "src/render/vibration.bin").read_bytes()
        self.assertEqual(len(raw), SIZE)
        pos = 0
        for n, m in ((20, 32), (32, OUTPUTS + MODES), (MODES, OUTPUTS)):
            pos += n * m
            item = np.frombuffer(raw, "<f4", 2 * m, offset=pos)
            self.assertTrue(np.isfinite(item).all())
            self.assertTrue((item[:m] > 0).all())
            pos += 8 * m
        self.assertEqual(pos, len(raw))
