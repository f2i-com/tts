"""Tests for the trajectory fit and vowel-centred training windows."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import fit_vowel_motion as fit
from fit_connected import sustained_centres
from fit_tract_filter import ROOT, encode


class MotionTests(unittest.TestCase):
    def test_centres_use_inclusive_130ms_threshold(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            labels = root / "male_000.json"
            labels.write_text(json.dumps([["AA", 1, 0, 0.125], ["AE", 0, 0.2, 0.33]]))
            self.assertEqual(list(sustained_centres(root, "male_000", 66)), [53])
            with self.assertRaisesRegex(ValueError, "boundaries"):
                list(sustained_centres(root, "male_000", 65))

    def test_collect_rejects_octave_jumps_and_unvoiced_regions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.savez(root / "sequences.npz", keys=["female_000"], lengths=[40])
            (root / "female_000.json").write_text(json.dumps([["IY", 1, 0, 0.2]]))
            np.tile([196, 500, 1600, 2600, 1, 0], (40, 1)).astype("<f4").tofile(
                root / "female_000.ac"
            )
            data = np.zeros((40, 9))
            data[:, [0, 4, 8]] = 1
            (row,) = fit.collect(root, data)
            self.assertEqual(row.shape, (fit.INPUTS + 7 * len(fit.POSITIONS),))
            self.assertEqual(row[0], 1)
            for col, value in [(0, 0), (4, 0), (5, 12)]:
                invalid = data.copy()
                invalid[20, col] = value
                with self.assertRaisesRegex(ValueError, "No aligned"):
                    fit.collect(root, invalid)

    def test_partial_update_keeps_both_biases_and_output_weights(self):
        source = bytes(880)
        fitted = bytes([1]) * len(source)
        updated = fit.input_update(source, fitted)
        # 24 rows of 18 bytes and 24 little-endian f32 scales.
        self.assertEqual(updated, fitted[:528] + source[528:])
        with self.assertRaises(ValueError):
            fit.input_update(source, fitted[:-1])

    def test_blend_preserves_controller_layout_and_interpolates_parameters(self):
        import torch

        raw = (ROOT / "src/render/sustain.bin").read_bytes()
        updated = fit.resume(raw)
        with torch.no_grad():
            updated[2].bias.add_(1)
        new = encode(updated)
        self.assertEqual(fit.blend(raw, new, 1), new)
        result = fit.resume(fit.blend(raw, new, 0.4))
        torch.testing.assert_close(result[2].bias, updated[2].bias - 0.6)
        self.assertEqual(fit.input_update(raw, encode(result)), raw)
        for value in [0, 1.1]:
            with self.assertRaises(ValueError):
                fit.blend(raw, new, value)

    def test_controller_round_trip(self):
        raw = (ROOT / "src/render/sustain.bin").read_bytes()
        self.assertEqual(raw, encode(fit.resume(raw)))
        for invalid in (raw[:-1], raw + b"x"):
            with self.assertRaises(ValueError):
                fit.resume(invalid)

    def test_voice_and_recording_offsets_do_not_induce_motion(self):
        import torch

        curve = torch.linspace(-1, 1, 11)[None, :, None].expand(2, -1, 3)
        groups = torch.eye(2)
        same = fit.motion_loss(curve, curve + 10, groups)
        flat = fit.motion_loss(curve * 0, curve, groups)
        self.assertAlmostEqual(float(same[1]), 0, places=5)
        self.assertGreater(flat[0], same[0])
        self.assertGreater(flat[1], same[1])


if __name__ == "__main__":
    unittest.main()
