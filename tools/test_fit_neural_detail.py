"""Small deterministic checks for the neural decoder fit."""

import struct
import unittest

import numpy as np

import fit_neural_detail as detail
import fit_tone as tone


class DetailTests(unittest.TestCase):
    def test_disused_sounds_and_pauses_do_not_transfer(self):
        student = np.ones((64, len(tone.BANDS)))
        teacher = student + 1.0
        ids = np.repeat([0, 1, 29, 34], 16)
        train = np.ones(64, bool)
        train[-8:] = False
        female = np.zeros(64, bool)
        parts = detail.targets(student, teacher, np.ones(64), ids, train, female)
        self.assertTrue(all(np.isfinite(x).all() for x in parts))
        for x in parts:
            np.testing.assert_array_equal(x[:16], 0)
            np.testing.assert_array_equal(x[48:], 0)
        self.assertGreater(parts[0][20].mean(), parts[0][35].mean())

    def test_only_training_pairs_affect_the_projection(self):
        rng = np.random.default_rng(71)
        data = bytearray(88)
        rows, dim = 8, 4
        struct.pack_into("<5I", data, 8, dim, 0, 0, 0, rows)
        data += struct.pack("<BII", 1, rows, dim)
        data += np.full(rows, 0.005, "<f4").tobytes() + tone.encode(bytes(rows * dim))
        data += struct.pack("<BII", 0, 1, rows) + bytes(2 * rows)
        struct.pack_into("<I", data, 84, len(data))
        bank = b"sound bank"
        data += bank
        keys = ["male_000", "female_000", "male_004", "female_004"]
        student = rng.standard_normal((96, len(tone.BANDS)))
        reference = student + rng.standard_normal(student.shape)
        x = rng.standard_normal((96, dim)).astype("f")
        weights = np.ones(96)

        def fitted():
            return detail.fit(
                data,
                88,
                x,
                keys,
                [24] * 4,
                student,
                reference,
                weights,
                np.ones(96, int),
            )

        first = fitted()
        self.assertTrue(tone.projection(first, 88, rows, dim)[1].any())
        self.assertEqual(first[struct.unpack_from("<I", first, 84)[0] :], bank)
        x[48:] *= 100
        reference[48:] -= 10
        self.assertEqual(fitted(), first)
        weights[:24] = 0
        with self.assertRaises(ValueError):
            fitted()


if __name__ == "__main__":
    unittest.main()
