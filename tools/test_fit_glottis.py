import unittest
import json
import numpy as np

from fit_glottis import RATE, ROOT, SPEAKERS, controls, extract, predict


class GlottisTest(unittest.TestCase):
    def test_inverse_filter_and_phase(self):
        t = np.arange(RATE // 2) / RATE
        for hz, female in [(110, False), (225, True)]:
            w = np.sin(2 * np.pi * hz * t) + 0.45 * np.sin(4 * np.pi * hz * t)
            rows = extract(w, female)
            self.assertGreater(len(rows), 25)
            self.assertLess(abs(np.median(rows[:, 0]) - hz), 1)
            y = rows[:, 4:]
            np.testing.assert_allclose(y.mean(1), 0, atol=1e-6)
            np.testing.assert_allclose((y * y).mean(1), 1, atol=1e-6)
            self.assertTrue(np.all(y[:, 0] < -1.0))
            np.testing.assert_allclose(extract(-w, female), rows, atol=1e-5)

    def test_no_pulses_from_silence(self):
        for n in (0, 100, 24000):
            self.assertIsNone(extract(np.zeros(n), False))

    def test_resuming_rejects_invalid_weights(self):
        from fit_glottis import unpack_layers

        blob = (ROOT / "src/render/phonation.bin").read_bytes()
        for invalid in [blob[:-1], blob + b"x", bytes(len(blob))]:
            self.assertRaises(ValueError, unpack_layers, invalid)
        self.assertEqual(
            [w.shape for w, b in unpack_layers(blob)], [(96, 12), (96, 96), (64, 96)]
        )

    def test_character_and_dynamic_response(self):
        blob = (ROOT / "src/render/phonation.bin").read_bytes()
        self.assertEqual(len(blob), 18560)
        characters = []
        for name in SPEAKERS.values():
            cfg = json.loads((ROOT / f"profiles/qwen_{name}.json").read_text())
            x = np.array([*controls(cfg), 0.0, 0.25, 0.0, 0.0], dtype="f")
            y = predict(blob, x)
            characters.append(y)
            self.assertLess(y[0], -1.0)
            x[8:] = [0.5, -1.0, -0.3, -0.2]
            self.assertGreater(np.std(y - predict(blob, x)), 0.03)
        for i, y in enumerate(characters):
            for other in characters[:i]:
                self.assertGreater(np.std(y - other), 0.03)
