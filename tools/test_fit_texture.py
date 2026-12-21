"""Regression checks for the voiced texture targets."""

import unittest

import numpy as np

from fit_fold_context import RATE, ROOT, WIN
from fit_texture import SIZE, cycle_windows, texture


class TextureTests(unittest.TestCase):
    def test_pitch_glide_does_not_leak_into_the_noise_target(self):
        # H32 moves through the upper band by more than 400 Hz in 50 ms.
        # It should remain distinct from H32.5, including on repeated and
        # irregularly spaced time-aligned teacher windows.
        t = np.arange(-4800, 4800) / RATE
        samples = np.array([4320, 4720, 4720, 4900, 5180])
        for slope in (-280, 0, 280):
            phase = 2 * np.pi * (190 * t + 0.5 * slope * t**2)
            vowel = np.sin(phase) + 0.08 * np.sin(32 * phase)

            def measure(x):
                return texture(cycle_windows(x, samples, False), cycles=True)

            clean = measure(vowel)
            airy = measure(vowel + 0.03 * np.sin(32.5 * phase))
            np.testing.assert_array_equal(clean[1], clean[2])
            np.testing.assert_allclose(clean[:, 6], 20 * np.log10(0.08), atol=0.5)
            self.assertTrue(np.all(clean[:, 6] - clean[:, 9] > 20))
            np.testing.assert_allclose(
                airy[:, 6] - airy[:, 9], 20 * np.log10(8 / 3), atol=1
            )

    def test_cycle_analysis_is_finite_on_silence(self):
        track = cycle_windows(np.zeros(4800), [600, 2400, 4000], True)
        self.assertTrue(np.isfinite(texture(track, cycles=True)).all())
        self.assertFalse(track[2].any())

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
