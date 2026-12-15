"""Check the training representation independently of listening tests."""
import struct
import unittest

import numpy as np
import torch

from compact_neural import Block, Projection, WINDOW, MELS, training_data
from pack_neural import _V4Reader


class CompactTests(unittest.TestCase):
    def test_windows_respect_recording_boundaries(self):
        def clip(v, frames):
            data = np.full((frames, MELS), v, dtype="<f4")
            return struct.pack("<I", data.size) + data.tobytes()

        mel, starts = training_data(clip(1, WINDOW + 1) + clip(2, 40) + clip(3, WINDOW))
        self.assertEqual(starts.tolist(), [0, 1, WINDOW + 1])
        for i in starts:
            self.assertTrue((mel[i:i+WINDOW] == mel[i]).all())
        for bad in [b"", clip(1, 40), clip(1, WINDOW)[:-1], clip(np.nan, WINDOW)]:
            with self.assertRaises(ValueError):
                training_data(bad)

    def test_ternary_forward_and_shadow_gradient(self):
        codes = np.tile(np.arange(-8, 8), (4, 2))
        layer = Projection(codes, np.full((4, 1), .04), ternary=True)
        self.assertEqual(set(layer.integers().flatten().tolist()), {-1, 0, 1})
        layer().sum().backward()
        self.assertTrue((layer.codes.grad > 0).all())
        layer.codes.requires_grad_(False)
        self.assertTrue(layer().requires_grad)
        self.assertTrue(torch.isfinite(Projection(codes * 0, np.zeros((4, 1)), True)()).all())

    def test_exported_ternary_codes_and_scales(self):
        codes = np.tile(np.arange(-8, 8), (32, 2))
        p = (codes, np.full((32, 1), .005))
        bias = np.zeros(32, dtype="f4")
        block = Block([np.zeros((7, 32)), bias, bias, bias, p, bias, p, bias, bias], "mixed")
        payload = block.pack()
        header = b"TTSN" + struct.pack("<I", 4) + bytes(76) + struct.pack("<I", 88 + len(payload))
        reader = _V4Reader(header + payload + bytes(4))
        tensors = [reader.tensor() for _ in range(9)]
        np.testing.assert_array_equal(tensors[4][0], codes)
        self.assertEqual(set(np.unique(tensors[6][0])), {-1, 0, 1})
        for i, layer in [(4, block.up), (6, block.down)]:
            q, s = tensors[i]
            np.testing.assert_allclose(q * s, layer().detach().numpy(), rtol=.001)


if __name__ == "__main__":
    unittest.main()
