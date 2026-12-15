"""Contracts shared by the glottal learner and the streamed source."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from fit_fold_context import ROOT, RATE, WIN, WIDTHS, colour, features, unpack


class TestFoldContext(unittest.TestCase):
    def test_embedded_weights(self):
        blob = (ROOT / "src/render/fold_context.bin").read_bytes()
        layers = unpack(blob)
        for (weight, bias), n, m in zip(layers, WIDTHS[:-1], WIDTHS[1:], strict=True):
            self.assertEqual(weight.shape, (m, n))
            self.assertEqual(bias.shape, (m,))
            self.assertTrue(np.isfinite(weight).all() and np.isfinite(bias).all())
        for bad in [blob[:-1], bytes(len(blob))]:
            with self.assertRaises(ValueError):
                unpack(bad)

    def test_aligned_articulation_and_padding(self):
        cfg = json.loads((ROOT / "profiles/qwen_male.json").read_text())
        with TemporaryDirectory() as directory:
            work = Path(directory)
            ac = np.tile([cfg["pitchHz"], 550, 1650, 2600, 0.9, 0], (49, 1))
            ac.astype("<f4").tofile(work / "v.ac")
            vis = np.zeros((49, 9), dtype="<f4")
            vis[40:, 0] = 0.75
            vis.tofile(work / "v.vis")
            (work / "v.phones.json").write_text('[["IY",1,48]]')
            (work / "v.json").write_text('[["IY",1,0.005,0.24]]')
            x, _, lengths, _ = features(work, "v", cfg)
        self.assertEqual(x.shape, (49, WIDTHS[0]))
        self.assertEqual(x[24, 9], 1)
        self.assertEqual(lengths[24], 47)
        np.testing.assert_allclose(x[24, 84:87], [0, 23 / 16, 1])
        np.testing.assert_allclose(x[[0, 23, 24, 48], 83], [-1, -1, 0.5, 0.5])

    def test_voiced_peaks_are_separate_from_air(self):
        t = np.arange(len(WIN)) / RATE
        tone = np.sin(2 * np.pi * 200 * t)
        tone += 0.05 * np.sin(2 * np.pi * 3200 * t)
        hiss = np.random.default_rng(5613).standard_normal(len(t))
        frames = np.array([tone, tone + 0.09 * hiss]) * WIN
        y = colour(frames, np.full(2, 200), np.array([0.99, 0.9]), np.zeros(2))
        self.assertEqual(y.shape, (2, 16))
        self.assertTrue(np.isfinite(y).all())
        self.assertGreater(y[1, 12], y[0, 12])
        self.assertGreater(y[1, 15], y[0, 15])
