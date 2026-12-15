"""Training/inference contract for the physical voice filter."""

import re
import unittest

import numpy as np

from fit_tract_filter import (
    BANDS,
    CATEGORIES,
    CONTROLS,
    DIM,
    PHONES,
    RATE,
    ROOT,
    encode,
    features,
    pack_filter,
    spectrum,
)


class TractFilterTests(unittest.TestCase):
    def test_context_and_frame_controls(self):
        ac = np.tile([104.0, 550.0, 1650.0, 2600.0, 0.5, 0.01], (13, 1))
        vis = np.zeros((13, 9))
        vis[:, 8] = np.nan  # The final RMS is not known during streaming.
        ac[10, 4] = 0.9
        ac[0, 0] = 900
        ph = np.arange(13)
        x = features(ac, vis, ph, False)
        self.assertTrue(np.isfinite(x).all())
        self.assertEqual(x.shape, (13, 3 + CONTROLS))
        np.testing.assert_array_equal(x[[0, 6, 12], :3], [[0, 0, 6], [0, 6, 12], [6, 12, 12]])
        np.testing.assert_allclose(x[6, 3:10], [-1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.01])
        self.assertAlmostEqual(x[6, -5], 0.4)
        self.assertEqual(x[0, 4], 1.5)

    def test_recording_gain_does_not_change_targets(self):
        t = np.arange(RATE) / RATE
        x = np.sin(2 * np.pi * 2300 * t) * (1 + t)
        points = np.linspace(0.1, 0.9, 50)
        level, bands = spectrum(x, points)
        quiet, shape = spectrum(0.1 * x, points)
        np.testing.assert_allclose(level, quiet, atol=0.001)
        np.testing.assert_allclose(bands, shape, atol=0.001)
        self.assertEqual(BANDS[bands.mean(0).argmax()], 2350)

    def test_int8_rows_include_scale_and_bias(self):
        class Tensor:
            def __init__(self, v):
                self.v = np.asarray(v)

            def detach(self):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return self.v

        class Layer:
            weight = Tensor([[-2.0, 1.0, 2.0], [0.0, 0.0, 0.0]])
            bias = Tensor([1.0, -0.5])

        data = encode([Layer()])
        w = np.frombuffer(data[:6], dtype="i1").reshape(2, 3)
        scale, bias = np.frombuffer(data[6:], dtype="<f4").reshape(2, 2)
        np.testing.assert_allclose(w * scale[:, None], Layer.weight.v, atol=0.01)
        np.testing.assert_array_equal(bias, Layer.bias.v)

    def test_filter_packing_preserves_scale_bias_and_signed_codes(self):
        layers = [(CATEGORIES + CONTROLS, DIM), (DIM, DIM), (DIM, len(BANDS) + 1)]
        raw = bytearray()
        for i, o in layers:
            raw.extend(np.array([-127, 127, -4, 4], "i1").tobytes() * (i * o // 4))
            raw.extend(np.full(o, 1 / 127, "<f4").tobytes())
            raw.extend(np.arange(o, dtype="<f4").tobytes())
        packed = pack_filter(raw)
        for i, o in layers:
            n = i * o * 3 // 4
            self.assertEqual(packed[:n], bytes([225, 247, 7]) * (i * o // 4))
            np.testing.assert_allclose(np.frombuffer(packed, "<f4", o, n), 1 / 31)
            np.testing.assert_array_equal(np.frombuffer(packed, "<f4", o, n + 4 * o), np.arange(o))
            packed = packed[n + 8 * o :]
        self.assertFalse(packed)
        for invalid in (raw[:-1], raw + b"x"):
            with self.assertRaises(ValueError):
                pack_filter(invalid)

    def test_shipped_model_matches_phone_order_and_packed_dimensions(self):
        rust = (ROOT / "src/phone.rs").read_text(encoding="utf8")
        enum = rust.split("pub enum Ph {", 1)[1].split("}", 1)[0]
        self.assertEqual(re.findall(r"^\s*([A-Z]+)(?: = 0)?,", enum, re.M), PHONES)
        expected = sum(
            i * o * 3 // 4 + 8 * o
            for i, o in [(CATEGORIES + CONTROLS, DIM), (DIM, DIM), (DIM, len(BANDS) + 1)]
        )
        self.assertEqual((ROOT / "src/render/tract_filter.bin").stat().st_size, expected)


if __name__ == "__main__":
    unittest.main()
