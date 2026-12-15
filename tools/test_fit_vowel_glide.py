"""Test the spectral displacement estimator and compact glide layout."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

import fit_vowel_glide as glide


class VowelGlideTests(unittest.TestCase):
    def test_known_spectral_trajectory_in_hz(self):
        # Three independent resonances with both positive and negative
        # frequency slopes, changing level and an off-centre midpoint.
        centres = np.array([500, 1500, 2700])
        slope = np.array([30, -40, 50])
        arch = np.array([-28, 37, 30])
        audio = np.zeros(glide.RATE)
        times = np.array([0.2, 0.5, 0.8])
        n = len(glide.WINDOW)
        freq = np.fft.rfftfreq(n, 1 / glide.RATE)
        rng = np.random.default_rng(3)
        phase = np.exp(1j * rng.uniform(-np.pi, np.pi, len(freq)))
        for t, shift, gain in zip(times, [-slope, arch, slope], [1, 0.5, 1.5]):
            start = round(t * glide.RATE) - n // 2
            distance = (freq[:, None] - centres - shift) / 100
            peaks = np.exp(-0.5 * distance**2).sum(1)
            audio[start : start + n] = gain * np.fft.irfft(phase * (peaks + 0.0001))
        result, _ = glide.motion(audio, times[None], centres[None])
        np.testing.assert_allclose(result[0], np.column_stack([slope, arch]), atol=4)

    def test_matching_audio_has_no_glide_and_skips_short_or_diphthong_spans(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            key = "female_000"
            audio = np.random.default_rng(5).normal(0, 0.01, glide.RATE).astype("<f4")
            audio.tofile(root / (key + ".f32"))
            sf.write(root / (key + ".wav"), audio, glide.RATE, subtype="FLOAT")
            ac = np.tile([200, 500, 1500, 2700, 1, 0], (200, 1))
            ac.astype("<f4").tofile(root / (key + ".ac"))
            labels = [["IY", 0, 0.10, 0.18], ["EY", 1, 0.2, 0.4], ["ER", 1, 0.5, 0.7]]
            (root / (key + ".json")).write_text(json.dumps(labels))
            timing = np.column_stack([np.arange(200) / 200, np.ones(200)])
            rows = glide.measure((root, root, key, timing))
            self.assertEqual(rows.shape, (1, 11))
            np.testing.assert_array_equal(rows[0, :2], [1, 10])
            np.testing.assert_allclose(rows[0, 5:], 0, atol=1e-4)

    def test_mismatched_training_split_is_rejected_before_audio_is_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "lines.json").write_text(json.dumps(["A"] * 5))
            keys = [f"{g}_{i:03}" for g in glide.VOICES for i in [0, 1, 2, 4]]
            np.savez(root / "sequences.npz", keys=keys)
            with self.assertRaisesRegex(ValueError, "Recording split mismatch"):
                glide.collect(root, root, None)

    def test_robust_fit_and_byte_order(self):
        values = [12, -19, -22, 3, 9, 13]
        rows = np.tile([1, 10, 1, 1, 1, *values], (200, 1))
        rows[0, 5:] = -1000
        raw = glide.fit(rows)
        self.assertEqual(len(raw), 132)
        self.assertEqual(raw[:-6], bytes(126))
        np.testing.assert_allclose(np.frombuffer(raw[-6:], "i1"), values, atol=1)
        model = Path(__file__).resolve().parents[1] / "src/render/glide.bin"
        self.assertEqual(model.stat().st_size, len(raw))


if __name__ == "__main__":
    unittest.main()
