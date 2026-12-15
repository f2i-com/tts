"""Small numerical tests for the offline prosody fit. Run with unittest discover -s tools."""
import struct
import unittest

import numpy as np

from fit_prosody import (
    HOP, emphasis_update, fit, fit_emphasis, fit_pitch_glides, layer,
    training_key, vowel_dynamics, vowel_intervals, vowel_pairs,
)


class EmphasisTest(unittest.TestCase):
    def test_pairs_stay_within_a_phrase(self):
        i, j, weight = vowel_pairs(np.array([1, 17, 2, 16, 3, 0, 4, 0, 5, 6]))
        np.testing.assert_array_equal(i, [0, 2, 3, 8])
        np.testing.assert_array_equal(j, [2, 3, 4, 9])
        self.assertTrue(weight[1] > max(weight[0], weight[2], weight[3]))
        self.assertEqual(len(vowel_pairs(np.array([0, 18, 0]))[0]), 0)

    def test_endpoint_constraints_and_speaker_means(self):
        phones = np.tile([0, 1, 2, 0], 4)
        reliable = phones > 0
        female = np.arange(len(phones)) >= 8
        x = np.eye(len(phones))
        endings = np.tile(["", "", ".", "", "", "", "?", ""], 2)
        y = np.where(endings == ".", .21, -.1)
        for pitch in (True, False):
            delta = emphasis_update(x, y, reliable, phones, female, endings, np.zeros(len(phones)), pitch)
            for sex in (True, False):
                self.assertAlmostEqual(delta[reliable & (female == sex)].mean(), 0.)
            constrained = female != pitch
            self.assertAlmostEqual(delta[constrained & (endings == "?")].mean(), 0.)
            self.assertGreater(delta[constrained & (endings == ".")].mean(), 0.)

    def test_fit_keeps_size_timing_and_voicing_and_excludes_held_out_targets(self):
        pitch = (struct.pack("<BII6e", 0, 3, 2, 0., 0., 0., 0., .25, .5)
                 + struct.pack("<BII3e", 0, 1, 3, 0., 0., .75))
        energy = (struct.pack("<BII4e", 0, 2, 2, 0., 0., 0., 0.)
                  + struct.pack("<BII2e", 0, 1, 2, 0., 0.))
        base = b"timing" + pitch + energy + b"tail"
        phones = np.tile([0, 1, 2, 0], 4)
        female = np.tile(np.repeat([False, True], 4), 2)
        train = np.arange(len(phones)) < 8
        hidden = np.stack([np.column_stack((phones == 1, phones == 2))] * 3)
        features = hidden, train, female, [0, 6, 6 + len(pitch)], phones
        targets = np.zeros((len(phones), 5))
        targets[phones == 1, 1:] = .18
        targets[phones == 2, 1:] = -.18
        weights = np.ones_like(targets)
        endings = np.full(len(train), "")
        result = fit_emphasis(base, features, targets, weights, endings)
        self.assertEqual(len(result), len(base))
        self.assertTrue(result.startswith(b"timing") and result.endswith(b"tail"))
        matrix, bias = layer(result, 6, 3, 2)
        np.testing.assert_array_equal(matrix[2], [.25, .5])
        self.assertEqual(bias[2], .75)
        for values in (matrix, layer(result, 6 + len(pitch), 2, 2)[0]):
            self.assertGreater(values[0, 0], values[0, 1])
            np.testing.assert_array_equal(values[0], values[1])
        targets[~train] *= -10
        self.assertEqual(result, fit_emphasis(base, features, targets, weights, endings))
        weights[phones == 2, 1] = .06
        with self.assertRaisesRegex(ValueError, "aligned pairs"):
            fit_emphasis(base, features, targets, weights, endings)


class DynamicsTest(unittest.TestCase):
    def test_glide_fit_preserves_register_voicing_and_held_out_split(self):
        # One input channel per speaker. The third row and bias encode voicing.
        base = (struct.pack("<BII6e", 0, 3, 2, 0., 0., 0., 0., .25, .5)
                + struct.pack("<BII3e", 0, 1, 3, 0., 0., .75))
        train = np.array([True, True, True, True, False, False])
        female = np.array([False, True] * 3)
        hidden = np.stack([np.column_stack((~female, female))] * 3)
        features = (hidden, train, female, [0, 0, 0], np.ones(6))
        targets = np.zeros((6, 5))
        targets[:, 1:3] = [-.15, .55]
        weights = np.ones_like(targets)
        result = fit_pitch_glides(base, features, targets, weights)
        matrix, bias = layer(result, 0, 3, 2)
        np.testing.assert_array_equal(matrix[2], [.25, .5])
        self.assertEqual(bias[2], .75)
        predictions = matrix[:2] + bias[:2, None]
        self.assertTrue((predictions[1] > predictions[0]).all())
        np.testing.assert_allclose(predictions.mean(axis=0), 0., atol=.0002)
        targets[~train] *= -10
        self.assertEqual(result, fit_pitch_glides(base, features, targets, weights))
        weights[:, 2] = .06
        with self.assertRaisesRegex(ValueError, "voiced training"):
            fit_pitch_glides(base, features, targets, weights)

    def test_glide_uses_two_reliable_vowel_measurements(self):
        phones = np.array([1, 16, 0, 17, 3, 2])
        targets = np.zeros((len(phones), 5))
        targets[:, 3:] = [.1, .3]
        targets[-1, 3:] = [-.7, .7]
        weights = np.ones_like(targets)
        weights[4, 4] = .06
        y, w = vowel_dynamics(phones, targets, weights)
        np.testing.assert_allclose(y[:2, 3:], [[-.076, .284]] * 2)
        np.testing.assert_allclose(w[:2, 3:], 1.6)
        np.testing.assert_allclose(y[-1, 3:], [-.8, .8])
        np.testing.assert_array_equal(y[2:5], targets[2:5])
        np.testing.assert_array_equal(w[2:5], weights[2:5])
        np.testing.assert_array_equal(y[:, :3], targets[:, :3])
        np.testing.assert_array_equal(w[:, :3], weights[:, :3])

    def test_energy_fit_leaves_other_weights_and_held_out_data_alone(self):
        prefix = b"unchanged"
        base = (prefix + struct.pack("<BII", 0, 2, 1) + bytes(4)
                + struct.pack("<BII", 0, 1, 2) + bytes(4) + b"suffix")
        train = np.array([True, True, False, False])
        features = (np.ones((3, 4, 1)), train, np.array([True, False] * 2),
                    [0, 0, len(prefix)], np.ones(4))
        y = np.full((4, 5), .15)

        def run():
            return fit(base, features, y, np.ones_like(y), None, amounts=(0., 0., .42))

        result = run()
        y[~train] = -.6
        self.assertEqual(run(), result)
        self.assertNotEqual(result, base)
        self.assertEqual(len(result), len(base))
        self.assertTrue(result.startswith(prefix) and result.endswith(b"suffix"))


class RhythmTest(unittest.TestCase):
    def test_split_keeps_both_voices_together(self):
        for voice in ("male", "female"):
            self.assertTrue(training_key(f"{voice}_003"))
            self.assertFalse(training_key(f"{voice}_004"))
            self.assertFalse(training_key(f"{voice}_719"))

    def test_duration_gradient_and_uniform_speed(self):
        # Two vowel centres separated by a consonant, then a third vowel.
        edges = HOP * np.array([0, 6, 9, 17, 23])
        times = np.column_stack((edges[:-1], edges[1:]))
        x, y = vowel_intervals(np.array([1, 21, 2, 3]), times, 1.3 * times.mean(1), np.eye(4))
        # Derivative with respect to log(1 + hops). The bias sees the sum.
        np.testing.assert_allclose(x[0], np.array([3.5, 4, 4.5, 0, 12]) / 10)
        np.testing.assert_allclose(x[1], np.array([0, 0, 4.5, 3.5, 8]) / 7)
        np.testing.assert_allclose(y, 0, atol=1e-12)

    def test_skips_pauses_and_unreliable_alignments(self):
        phones = np.array([1, 0, 2, 3])
        times = np.arange(4)[:, None] * .1 + [0, .1]
        x, y = vowel_intervals(phones, times, np.array([.05, .15, .25, .26]), np.eye(4))
        self.assertEqual(x.shape, (0, 5))
        self.assertEqual(y.shape, (0,))


if __name__ == "__main__":
    unittest.main()
