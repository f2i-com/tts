"""Regression tests for the optional offline acoustic fit."""
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

import fit_tone as tone


class ToneTest(unittest.TestCase):
    def test_spectral_shape_is_independent_of_volume(self):
        t = np.arange(tone.RATE) / tone.RATE
        signal = np.sin(2 * np.pi * 225 * t) + .2 * np.sin(2 * np.pi * 3700 * t)
        points = np.linspace(.05, .95, 40)
        bands, _ = tone.envelope(signal, points)
        quieter, _ = tone.envelope(.25 * signal, points)
        np.testing.assert_allclose(bands, quieter)
        with self.assertRaises(ValueError):
            tone.envelope(np.zeros_like(signal), points)

    def test_repeat_fit_keeps_already_refined_weights(self):
        # Repeatedly dividing the original quantization step by four would
        # clip the peaks of the second projection even with zero update.
        weights = np.array([[25., -24., 0.], [-25., 0., 4.]])
        scales = np.ones(2)
        for _ in range(2):
            scales = tone.refined_scales(weights, scales)
            codes = tone.quantize(weights, scales, np.eye(3))
            np.testing.assert_array_equal(codes * scales[:, None], weights)
        np.testing.assert_array_equal(scales, [.25, .25])

    def test_validation_audio_cannot_change_the_fit(self):
        rng = np.random.default_rng(85)
        projection = struct.pack("<BII", 1, 8, 4) + np.full(8, .005, dtype="<f4").tobytes() + tone.encode(bytes(32))
        bias = struct.pack("<BII", 0, 1, 8) + bytes(16)
        data = bytearray(88) + projection + bias
        struct.pack_into("<5I", data, 8, 4, 0, 0, 0, 8)
        struct.pack_into("<I", data, 84, len(data))
        data.extend(bytes(4))
        keys = ["male_000", "female_000", "male_004", "female_004"]
        x = rng.standard_normal((40, 4)).astype(np.float32)
        student = rng.standard_normal((40, len(tone.BANDS)))
        teacher = student + rng.standard_normal(student.shape)

        for fit in (tone.fit, tone.fit_transitions):
            with self.subTest(fit=fit.__name__):
                features, reference = x.copy(), teacher.copy()

                def fitted():
                    return fit(data, 88, features, keys, [10] * 4, student, reference, np.ones(40))

                expected = fitted()
                self.assertTrue(tone.projection(expected, 88, 8, 4)[1].any())
                features[20:] *= 20
                reference[20:] += 100
                self.assertEqual(fitted(), expected)

    def test_decoder_phone_labels_follow_hops_across_pauses(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            times = tone.F.HOP * np.array([[0, 3], [3, 4], [4, 6], [12, 13]])
            np.savez(work / "male_000", phones=[1, 0, 29, 32], times=times)
            ids = tone.frame_phones(work, ["male_000"], [7])
            np.testing.assert_array_equal(ids, [1, 1, 1, 0, 29, 29, 32])
            with self.assertRaisesRegex(ValueError, "decoder length"):
                tone.frame_phones(work, ["male_000"], [8])

    def test_clarity_keeps_voices_and_consonant_groups_separate(self):
        phones = np.array([1, 0, 29, 30, 31, 23, 16, 29])
        female = np.array([False] * 6 + [True] * 2)
        confidence = np.ones(len(phones))
        confidence[3] = 0.
        reference = np.array([4., 10., -2., 30., 3., 3., -4., 1.])[:, None]
        student = np.zeros_like(reference)
        shift = tone.clarity_targets(phones, female, student, reference, confidence)[:, 0]
        self.assertGreater(shift[0], 0)
        self.assertLess(shift[6], 0)
        self.assertLess(shift[2], 0)
        self.assertGreater(shift[7], 0)
        self.assertGreater(shift[4], 0)
        self.assertEqual(shift[4], shift[5])
        np.testing.assert_array_equal(shift[[1, 3]], 0.)
        confidence[6] = 0.
        with self.assertRaisesRegex(ValueError, "both voices"):
            tone.clarity_targets(phones, female, student, reference, confidence)

    def test_clarity_preserves_low_mel_rows_and_excludes_held_out_speech(self):
        keys = ["male_000", "female_000", "male_004", "female_004"]
        phones = np.tile([1, 16, 29, 30, 31], 4)
        x = np.tile(np.eye(5), (4, 1)).astype(np.float32)
        student = np.zeros((len(x), len(tone.BANDS)))
        teacher = student + 3.
        scales = np.full(8, .005, dtype="<f4")
        source = np.tile(np.arange(5, dtype="i1"), (8, 1))
        data = bytearray(88) + struct.pack("<BII", 1, 8, 5) + scales.tobytes() + tone.encode(source.tobytes())
        data += struct.pack("<BII", 0, 1, 8) + bytes(16)
        struct.pack_into("<5I", data, 8, 5, 0, 0, 0, 8)
        struct.pack_into("<I", data, 84, len(data))
        data.extend(b"bank")

        def run():
            return tone.fit_clarity(data, 88, x, keys, [5] * 4, student, teacher, np.ones(len(x)), phones)

        result = run()
        new_scales, codes, _ = tone.projection(result, 88, 8, 5)
        np.testing.assert_array_equal(new_scales[:4], scales[:4])
        np.testing.assert_array_equal(codes[:4], source[:4])
        self.assertTrue(np.any(codes[5:] != source[5:]))
        self.assertEqual(result[-4:], b"bank")
        x[10:] = np.nan
        teacher[10:] = np.nan
        self.assertEqual(result, run())

    def test_transitions_never_span_two_recordings(self):
        # Each clip is shorter than the lag, even though their concatenation
        # has enough frames for a fit.
        keys = ["male_000", "male_001", "female_000", "female_001"]
        x = np.ones((16, 4), dtype=np.float32)
        bands = np.ones((16, len(tone.BANDS)))
        with self.assertRaisesRegex(ValueError, "reliable transitions"):
            tone.fit_transitions(b"", 0, x, keys, [4] * 4, bands, bands, np.ones(16))

    def test_repack_keeps_bias_and_bank_intact(self):
        rng = np.random.default_rng(715)
        scales = np.array([.1, .2], dtype="<f4")
        codes = rng.integers(-25, 26, size=(2, 256), dtype=np.int8)
        head = bytes(84) + bytes(4) + struct.pack("<BII", 1, 2, 256)
        tensor = scales.tobytes() + tone.encode(codes.tobytes())
        bias = struct.pack("<BIIee", 0, 1, 2, -.5, .125)
        bank = b"test bank"
        source = bytearray(head + tensor + bias + bank)
        struct.pack_into("<I", source, 84, len(source) - len(bank))
        scale, decoded, end = tone.projection(source, 88, 2, 256)
        np.testing.assert_array_equal(decoded, codes)
        self.assertEqual(tone.replace_projection(source, 88, end, scale, decoded), source)
        zeros = np.zeros_like(decoded)
        changed = tone.replace_projection(source, 88, end, scale, zeros)
        self.assertLess(len(changed), len(source))
        _, new, after = tone.projection(changed, 88, 2, 256)
        np.testing.assert_array_equal(new, zeros)
        self.assertEqual(changed[after:], bias + bank)
        self.assertEqual(changed[struct.unpack_from("<I", changed, 84)[0]:], bank)


if __name__ == "__main__":
    unittest.main()
