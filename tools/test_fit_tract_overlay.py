"""Checks for the shared physical speech filter's training data and serialization."""

import struct
import unittest

import numpy as np

import fit_excitation as pulse
from pack_tract import V5_SIZE, V6_SIZE, extract_base
from fit_tract_overlay import (
    BANK,
    BANDS,
    CHANNELS,
    DIM,
    F0_REF,
    HOP,
    LAYERS,
    LIMIT,
    PHONES,
    ROOT,
    SR,
    controls,
    features,
)


class OverlayFitTests(unittest.TestCase):
    def test_spectrum_grid_and_hop(self):
        self.assertEqual(BANK.shape, (257, BANDS))
        np.testing.assert_allclose(BANK.sum(0), 1, atol=3e-6)
        times = np.arange(40 * HOP) / SR
        bands, energy = features(np.sin(2 * np.pi * 1200 * times))
        self.assertEqual(bands.shape, (41, BANDS))
        self.assertEqual(energy.shape, (41,))
        self.assertTrue(np.isfinite(bands).all())
        self.assertEqual(bands[20].argmax(), BANK[26].argmax())
        silence, _ = features(np.zeros_like(times))
        self.assertTrue(np.isfinite(silence).all())

    def test_features_match_inference_layout(self):
        ac = np.array(
            [[150.0, 550.0, 1650.0, 2600.0, 0.9, 0.1], [0.0, 2000.0, 3200.0, 900.0, 0.0, 0.55]]
        )
        vis = np.zeros((2, 9))
        vis[:, 0] = 0.65
        vis[:, 8] = np.nan
        ph = np.array([PHONES.index("AE"), PHONES.index("S")])
        x = controls(ac, vis, ph)
        self.assertEqual(x.shape, (2, CHANNELS - BANDS))
        self.assertTrue(np.isfinite(x).all())
        np.testing.assert_allclose(x[0, :7], [0, 0.9, 0.1, 0, 0, 0, 0.65], atol=1e-6)
        np.testing.assert_array_equal(x[:, 7:].argmax(1), ph)
        np.testing.assert_array_equal(x[:, 7:].sum(1), [1, 1])
        self.assertEqual(x[1, 3], 2.0)

    def test_combined_model_budget(self):
        data = (ROOT / "overlays/tract.ttso").read_bytes()
        # The optional neural speaker responses have their own 5 MB budget.
        tables = list((ROOT / "src").glob("*/*.bin"))
        neural = sum(f.stat().st_size for f in tables if f.parent.name == "neural")
        self.assertEqual(neural, 17112 + 4 + 5 * 193 * 4)
        self.assertLess((ROOT / "overlays/neural.ttsn").stat().st_size + neural, 5_000_000)
        embedded = sum(f.stat().st_size for f in tables) - neural
        self.assertEqual(pulse.checked_size(data), len(data) + embedded)
        self.assertLess(len(data) + embedded, 5_000_000)
        folds = (ROOT / "src/render/phonation.bin").stat().st_size
        sustain = (ROOT / "src/render/sustain.bin").stat().st_size
        # Replacing a controller must count the candidate instead of the old file.
        fixed = len(data) + embedded - folds
        candidate = bytes(4_999_999 - fixed)
        self.assertEqual(pulse.checked_size(data, phonation=candidate), 4_999_999)
        self.assertEqual(pulse.checked_size(data, b"x", phonation=candidate), 5_000_000 - sustain)
        with self.assertRaises(ValueError):
            pulse.checked_size(data, phonation=candidate + b"x")
        with self.assertRaises(ValueError):
            pulse.checked_size(data, phonation=b"")

    def test_shipped_filter(self):
        data = (ROOT / "overlays/tract.ttso").read_bytes()
        header = struct.unpack_from("<4sIBBHfff", data)
        magic, version, gender, layers, dim = header[:5]
        self.assertIn(version, (5, 6))
        self.assertEqual((magic, gender, layers, dim), (b"TTSO", 2, LAYERS, DIM))
        np.testing.assert_allclose(header[5:], [LIMIT, F0_REF, 0.38])
        # Quantized projections store per-row scales and biases. The
        # depthwise weights, layer norms and residual gains are f32.
        stem = (3 * CHANNELS + 8 + 8) * DIM
        block = (4 * DIM + 16 + 8 + 3 * 8 + 4) * DIM
        head = 8 * DIM + BANDS * (DIM + 8)
        excitation = (pulse.INPUTS * 6 // 8 + 8) * pulse.HIDDEN
        excitation += (pulse.HIDDEN * 6 // 8 + 8) * pulse.OUTPUTS
        base = extract_base(data)
        self.assertEqual(len(base), 24 + stem + LAYERS * block + head + excitation)
        self.assertEqual(len(data), V6_SIZE if version == 6 else V5_SIZE)

    def test_pulse_measurement(self):
        # A harmonic pulse remains coherent even with a fractional period.
        t = np.arange(HOP * 60) / SR
        for voice, f0 in [("male", 132), ("female", 219)]:
            phase = 2 * np.pi * f0 * t
            y = np.cos(phase) + 0.5 * np.cos(2 * phase + 0.7)
            row = pulse.analyse(y, voice)[15:-15]
            np.testing.assert_allclose(np.exp(row[:, 1]), f0, rtol=0.002)
            self.assertTrue(np.all(row[:, 3] > 0.97))
            np.testing.assert_allclose(row[:, 8] - row[:, 9], np.log(2), atol=0.06)
            np.testing.assert_allclose(np.arctan2(row[:, 15], row[:, 12]), 0.7, atol=0.04)
        self.assertTrue(np.isfinite(pulse.analyse(np.zeros_like(t), "male")).all())

    def test_pulse_targets_preserve_unvoiced_and_pitch_baseline(self):
        n = 80
        rows = np.ones((n, CHANNELS + BANDS + 1))
        rows[0, 49] = 0
        rows[1, -1] = 0
        a = np.ones((n, 18))
        b = a.copy()
        b[:40, 1] += 0.15
        b[40:, 1] -= 0.16
        b[:, 5] = 0.75
        usable, targets = pulse.targets(rows, np.column_stack((a, b)), [40, 40])
        self.assertFalse(usable[:2].any())
        self.assertTrue(usable[2:].all())
        self.assertEqual(targets.shape, (n, pulse.OUTPUTS))
        np.testing.assert_allclose(targets[:, 5], 0.5, atol=1e-6)
        np.testing.assert_allclose(targets[:, 8], 0.0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
