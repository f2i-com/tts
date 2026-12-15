"""Numerical checks for offline vocoder channel pruning."""
import unittest

import numpy as np

from prune_vocoder import prune, scale_table


def decode(codes, scales):
    table, indices = scale_table(scales)
    return codes * np.repeat(table.astype(float)[indices], 32, axis=1)


class PruneTest(unittest.TestCase):
    def test_low_bit_output_projection(self):
        for levels, lo, hi in [(3, -1, 1), (8, -4, 3)]:
            _, codes, scales, bias = prune(self.w1, self.b1, self.w2, self.b2,
                                            self.gamma, self.x, 64, levels=levels)
            self.assertEqual((codes.min(), codes.max()), (lo, hi))
            self.assertTrue(np.isfinite(decode(codes, scales)).all())
            self.assertTrue(np.isfinite(bias).all())

    def setUp(self):
        rng = np.random.default_rng(23)
        self.w1 = rng.standard_normal((128, 4)).astype("f4")
        self.b1 = rng.standard_normal(128).astype("f4")
        self.w2 = rng.standard_normal((4, 128)).astype("f4")
        self.b2 = rng.standard_normal(4).astype("f4")
        self.gamma = np.ones(4, dtype="f4")
        self.x = rng.normal(0.5, 0.4, (512, 128)).astype("f4")

    def run_prune(self, width):
        return prune(self.w1, self.b1, self.w2, self.b2, self.gamma, self.x, width)

    def test_drops_unused_channels_and_preserves_mean_after_packing(self):
        self.w2[:, 1::2] = 0
        self.w2[0] = 0
        for a in (self.w1, self.b1, self.w2, self.b2, self.gamma, self.x):
            a.flags.writeable = False
        keep, codes, scales, bias = self.run_prune(64)
        np.testing.assert_array_equal(np.sort(keep), np.arange(0, 128, 2))
        self.assertTrue(np.all(np.diff(self.x[:, keep].var(0)) <= 0))
        self.assertEqual(codes.shape, (4, 64))
        self.assertEqual(codes.dtype, np.int8)
        self.assertTrue(codes.min() >= -8 and codes.max() <= 7)
        self.assertEqual(scales.shape, (4, 2))
        self.assertEqual(bias.shape, (4,))
        decoded = decode(codes, scales)
        np.testing.assert_array_equal(decoded[0], 0)
        mean = self.x.mean(0)
        expected = self.w2.astype(float) @ mean + self.b2
        np.testing.assert_allclose(decoded @ mean[keep] + bias, expected, atol=1e-12)

    def test_refits_correlated_channels_across_gptq_blocks(self):
        # The last 32 channels duplicate an existing signal with a DC shift.
        # Their lower weights should be folded into the first 32 channels.
        self.x[:, 96:] = self.x[:, :32] + 0.25
        self.w2[:, :96] = 1
        self.w2[:, 96:] = 0.5
        keep, codes, scales, bias = self.run_prune(96)
        np.testing.assert_array_equal(np.sort(keep), np.arange(96))
        target = self.x @ self.w2.T + self.b2
        estimate = self.x[:, keep] @ decode(codes, scales).T + bias
        baseline = self.x[:, keep] @ self.w2[:, keep].T
        baseline += (target - baseline).mean(0)
        self.assertLess(np.linalg.norm(target - estimate), 0.2 * np.linalg.norm(target - baseline))

    def test_residual_gain_affects_selection(self):
        self.gamma[1:] = 0
        self.w2[0, :96] = 0
        self.w2[1:, :96] *= 100
        keep, *_ = self.run_prune(32)
        np.testing.assert_array_equal(np.sort(keep), np.arange(96, 128))

    def test_constant_scale_table(self):
        for value in (0, 0.25):
            table, indices = scale_table(np.full((3, 4), value))
            self.assertEqual(table.dtype, np.float16)
            self.assertEqual(table.shape, (256,))
            self.assertEqual(indices.shape, (3, 4))
            self.assertEqual(indices.dtype, np.uint8)
            np.testing.assert_array_equal(indices, 0)
            np.testing.assert_array_equal(table, np.float16(max(value, 1e-7)))

    def test_rejects_bad_shapes_width_and_calibration(self):
        for width in (0, -32, 45, 160, 64.5):
            with self.assertRaisesRegex(ValueError, "width"):
                self.run_prune(width)
        for x in (self.x[:1], self.x[:, :-1], np.zeros_like(self.x), np.full_like(self.x, np.nan)):
            with self.assertRaisesRegex(ValueError, "calibration"):
                prune(self.w1, self.b1, self.w2, self.b2, self.gamma, x, 64)
        self.b2 = self.b2[:, None]
        with self.assertRaisesRegex(ValueError, "dimensions"):
            self.run_prune(64)


if __name__ == "__main__":
    unittest.main()
