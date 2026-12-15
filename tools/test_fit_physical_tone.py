"""Checks for the CPU calibration of physical tone controls."""

import struct
import unittest
from unittest.mock import patch

import numpy as np

import fit_physical_tone as tone


class PhysicalToneTests(unittest.TestCase):
    def test_shared_training_subset_skips_reserved_and_out_of_range_readings(self):
        lines = [f"Sentence {i} is just long enough." for i in range(180)]
        lines[0] = "Too short."
        lines[1] = "Here is a sentence with too many words to use."
        indices = tone.select_readings(lines)
        self.assertEqual(indices, tone.select_readings(lines))
        self.assertEqual(len(set(indices)), 92)
        self.assertTrue(all(i > 1 and i % 5 != 4 for i in indices))

    def test_rejects_duplicate_validation_line_or_no_training_data(self):
        lines = [f"Sentence {i} is just long enough." for i in range(5)]
        lines[4] = lines[0].upper().replace(" ", "   ")
        with self.assertRaisesRegex(ValueError, "distinct"):
            tone.select_readings(lines)
        with self.assertRaisesRegex(ValueError, "training"):
            tone.select_readings(["Too short."])

    def test_spectral_balance_is_independent_of_level(self):
        # A voiced signal with harmonics throughout the measured spectrum.
        time = np.arange(tone.RATE // 3) / tone.RATE
        x = sum(np.sin(2 * np.pi * 123 * i * time) / i for i in range(1, 89))
        np.testing.assert_allclose(tone.spectrum(x), tone.spectrum(0.2 * x), atol=1e-6)
        for bad in [np.zeros(2048), np.full(1024, np.nan), np.stack([x, x]), x[:100]]:
            with self.assertRaises(ValueError):
                tone.spectrum(bad)

    @patch("fit_physical_tone.sf.read")
    def test_requires_matching_sample_rates(self, read):
        read.return_value = (np.ones(1024), 16000)
        with self.assertRaisesRegex(ValueError, "24000"):
            tone.recording("example.wav")

    @patch("fit_physical_tone.render")
    def test_probes_one_control_at_a_time_without_overwriting_the_profile(self, render):
        initial = [18.0, -18.0] + [0.0] * 8
        profile = {"gender": "male", "tone": initial.copy()}

        def response(wasm, settings, texts):
            values = np.array(settings["tone"])
            self.assertTrue((np.abs(values) <= 18).all())
            self.assertLessEqual(np.abs(values - initial).sum(), 1.0)
            return np.pad(values, (0, 8))

        render.side_effect = response
        target = np.pad(initial, (0, 8))
        target[0] -= 2
        target[1] += 2
        fitted = tone.fit(None, profile, ["example"], target)
        self.assertEqual(render.call_count, 11)
        self.assertEqual(profile["tone"], initial)
        self.assertLess(fitted[0], initial[0])
        self.assertGreater(fitted[1], initial[1])
        self.assertEqual(tone.fit(None, profile, ["example"], np.pad(initial, (0, 8))), initial)

    def test_invalid_tone_fails_before_rendering(self):
        for bad in [[], [0.0] * 9, [np.nan] * 10, [19] * 10, ["0"] * 10]:
            with self.assertRaisesRegex(ValueError, "tone"):
                tone.fit(None, {"gender": "female", "tone": bad}, [], None)

    @patch("fit_physical_tone.subprocess.check_output")
    def test_waveform_count_and_length_must_match(self, run):
        x = np.sin(np.arange(2400) * 2 * np.pi * 180 / tone.RATE).astype("<f4")
        block = struct.pack("<I", len(x)) + x.tobytes()
        run.return_value = block
        np.testing.assert_allclose(tone.render("engine", {}, ["one"]), tone.spectrum(x))
        for invalid in [b"", block[:-1], block + block]:
            run.return_value = invalid
            with self.assertRaises(ValueError):
                tone.render("engine", {}, ["one"])


if __name__ == "__main__":
    unittest.main()
