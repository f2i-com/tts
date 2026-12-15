"""Tests for the shared within-vowel training representation."""

import unittest

import numpy as np

import fit_sustain as fit
from fit_tract_overlay import ROOT


class SustainTests(unittest.TestCase):
    def test_basis_ignores_speaker_offset(self):
        # Recover the change within the vowel without learning its base pitch.
        coefficients = np.array([1.5, -0.3, 0.1])
        y = fit.SHAPE @ coefficients + 11.0
        np.testing.assert_allclose(fit.PROJECTION @ y, coefficients, atol=1e-10)

    def test_control_layout_at_sentence_boundaries(self):
        ac = np.tile([104.0, 550.0, 1650.0, 2600.0, 0.85, 0.0], (30, 1))
        values = fit.controls(ac, 0, 30, False, 1, True)
        expected = [-1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.7, 0.7, 0, 0, -1]
        np.testing.assert_allclose(values, expected, atol=1e-6)
        ac[:, 0] = 195.5
        ac[-1, 4] = 0.0
        values = fit.controls(ac, 0, 30, True, 0, False)
        self.assertEqual(len(values), fit.INPUTS)
        np.testing.assert_allclose(values[:5], [1, 0, -1, -1, 0], atol=1e-6)
        self.assertEqual(values[14], -1)

    def test_packed_controller_dimensions(self):
        data = (ROOT / "src/render/sustain.bin").read_bytes()
        size = (fit.INPUTS + 8) * fit.HIDDEN + (fit.HIDDEN + 8) * fit.OUTPUTS
        self.assertEqual(len(data), size)
        self.assertEqual(size, 880)
        pos = 0
        for inputs, outputs in [(fit.INPUTS, fit.HIDDEN), (fit.HIDDEN, fit.OUTPUTS)]:
            pos += inputs * outputs
            scales, bias = np.frombuffer(data, "<f4", 2 * outputs, pos).reshape(2, outputs)
            self.assertTrue(np.isfinite(bias).all() and np.isfinite(scales).all())
            self.assertTrue((scales > 0).all())
            pos += 8 * outputs


if __name__ == "__main__":
    unittest.main()
