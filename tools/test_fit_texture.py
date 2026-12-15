"""Regression checks for the voiced texture targets."""

import unittest

import numpy as np

from fit_fold_context import RATE, ROOT, WIN
from fit_texture import SIZE, texture


class TextureTests(unittest.TestCase):
    def test_harmonic_peaks_and_floors_move_independently(self):
        phase = 2 * np.pi * 250 * np.arange(len(WIN)) / RATE
        # One harmonic and one half-harmonic in each of the three bands.
        partials = np.array([10, 18, 27, 10.5, 18.5, 27.5])
        tones = 0.02 * np.sin(partials[:, None] * phase)
        base = np.sin(phase) + tones.sum(axis=0)
        frames = np.vstack([base, base + tones]) * WIN
        y = texture((frames, np.full(7, 250), np.ones(7), np.zeros(7)))

        # Doubling one tone should lift just its own channel by about 6 dB.
        expected = np.eye(6, 10, k=4) * (20 * np.log10(2))
        np.testing.assert_allclose(y[1:] - y[0], expected, atol=0.1)

    def test_gain_does_not_change_texture(self):
        phase = 2 * np.pi * 160 * np.arange(len(WIN)) / RATE
        tone = np.sin(phase) + 0.05 * np.random.default_rng(58).normal(size=len(WIN))
        frames = np.array([tone, tone / 8]) * WIN
        y = texture((frames, np.full(2, 160), np.ones(2), np.array([0, -18])))
        self.assertTrue(np.isfinite(y).all())
        np.testing.assert_allclose(y[0], y[1], atol=1e-5)

    def test_embedded_weight_size(self):
        self.assertEqual((ROOT / "src/render/texture.bin").stat().st_size, SIZE)
