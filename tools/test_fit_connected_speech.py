"""Offline tests for the physical connected-speech fit. No model downloads."""

import unittest

import numpy as np
import torch

from fit_connected_speech import (
    HOP,
    PHONES,
    TABLE,
    contexts,
    example,
    filter_audio,
    filter_basis,
    pack,
)


class ConnectedSpeechTests(unittest.TestCase):
    def test_contexts_stop_at_nearest_boundary(self):
        ids = np.array([0, 2, 2, 1] + [2] * 13 + [3, 0])
        index, weights = contexts(ids)
        np.testing.assert_array_equal(weights[[0, -1]], 0)
        np.testing.assert_allclose(weights[4], [1, 1, 0, 0.54, 0])
        np.testing.assert_allclose(weights[5], [1, 5 / 6, 0, 0.54, 0])
        np.testing.assert_allclose(weights[6], [1, 4 / 6, 0, 0.54, 0])
        np.testing.assert_allclose(weights[7], [1, 3 / 6, 0, 0, 0])
        np.testing.assert_allclose(weights[10], [1, 0, 0, 0, 0])
        np.testing.assert_allclose(weights[16], [1, 0, 1, 0, 0.54])
        np.testing.assert_array_equal(
            index[3], np.arange(5) * len(PHONES) + [1, 1, 1, 0, 2]
        )

    def test_aligned_target_and_label_checks(self):
        x = np.sin(np.arange(27 * HOP) * 0.04)
        physical = (x, [("UW", 2, 20), ("V", 20, 26)])
        reference = (x, [("UW", 1, 14), ("V", 14, 25)])
        _, ids, ref, same, text, _ = example(physical, reference, physical, "Move it.")
        self.assertEqual(text, "MOVE|IT")
        self.assertEqual(ids[20], PHONES.index("V"))
        self.assertTrue(np.isfinite(ref).all())
        np.testing.assert_allclose(same, 0)
        with self.assertRaises(ValueError):
            example(physical, reference, reference, "Move it.")
        with self.assertRaises(ValueError):
            example(physical, (x, [("IH", 0, 24)]), physical, "Move it.")

    def test_filter_gradient_and_silence(self):
        x = torch.zeros(2, HOP * 9)
        x[1, 4 * HOP + 10] = 1.0
        shape = torch.zeros(2, 9, 16, requires_grad=True)
        y, _ = filter_audio(x, shape, torch.tensor(filter_basis(), dtype=torch.float32))
        torch.testing.assert_close(y, x)
        y.square().sum().backward()
        self.assertTrue(torch.isfinite(shape.grad).all())
        self.assertGreater(shape.grad[1].abs().sum().item(), 0.0)
        self.assertEqual(shape.grad[0].abs().sum().item(), 0.0)

    def test_signed_layout(self):
        table = torch.zeros(TABLE)
        table[3, 0, 15] = -0.25
        table[2, 9, 0] = 9
        data = pack(table, 1.0, 1.0)
        self.assertEqual(len(data), 3280)
        self.assertEqual(data[3 * 41 * 16 + 15], 251)
        self.assertEqual(data[(2 * 41 + 9) * 16], 100)
        table[2, 9, 0] = float("nan")
        with self.assertRaises(ValueError):
            pack(table, 1.0, 1.0)
