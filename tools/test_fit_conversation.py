import importlib.util
import struct
import unittest

import numpy as np

from fit_conversation import ROOT, SIZE, anchors, assemble, character, restore_pauses
from fit_expression import SPEAKERS, STYLES, fit


class ConversationTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
    def test_restore_round_trip_and_invalid_weights(self):
        from torch import nn

        from fit_conversation import WIDTHS, pack, restore

        model = nn.Sequential(
            nn.Linear(56, 40),
            nn.Tanh(),
            nn.Linear(40, 24),
            nn.Tanh(),
            nn.Linear(24, 12),
        )
        blob = (ROOT / "src/render/conversation.bin").read_bytes()
        restore(model, blob)
        self.assertEqual(pack(model, SIZE), blob)
        with self.assertRaises(ValueError):
            restore(model, blob[:-1])

        first_scale = WIDTHS[0] * WIDTHS[1]
        for offset, value in [
            (first_scale, 0.0),
            (first_scale, np.inf),
            (SIZE - 4, np.nan),
        ]:
            with self.subTest(offset=offset, value=value):
                invalid = bytearray(blob)
                struct.pack_into("<f", invalid, offset, value)
                with self.assertRaises(ValueError):
                    restore(model, invalid)

    def test_bounds_and_independence_from_timbre(self):
        cfg = dict(gender="female", speed=1.01, expressiveness=1.5, crispness=1.12)
        np.testing.assert_allclose(character(cfg), [1.0, 0.0, 0.36, 0.36])
        np.testing.assert_array_equal(
            character(cfg), character(dict(cfg, openQuotient=0.63))
        )
        self.assertEqual((ROOT / "src/render/conversation.bin").stat().st_size, SIZE)
        self.assertEqual(
            (ROOT / "src/render/expression.bin").stat().st_size, len(STYLES) * 4
        )

    def test_warp_recovers_a_hesitation_without_lengthening_the_words(self):
        x = np.ones(24000)
        x[7200:14400] = 0.0
        mapped = np.array([[0.1, 0.43], [0.51, 0.9]])
        restore_pauses(x, mapped.copy(), mapped)
        np.testing.assert_allclose(mapped, [[0.1, 0.30], [0.60, 0.9]], atol=0.01)
        joined = np.array([[0.1, 0.45], [0.45, 0.9]])
        restore_pauses(x, joined.copy(), joined)
        self.assertEqual(joined[0, 1], joined[1, 0])

    def test_mask_missing_voicing_and_normalize_register_per_speaker(self):
        track = (np.arange(20) / 200, np.ones((20, 2)), 100.0)
        _, valid = anchors(track, np.array([[0.0, 0.10], [0.5, 0.7]]))
        self.assertTrue(valid[0].all() and not valid[1].any())
        records = [
            (
                np.zeros((1, 56)),
                np.zeros((1, 12)),
                np.ones((1, 12)),
                "female",
                True,
                pitch,
                speaker,
            )
            for pitch, speaker in [(2.0, "a"), (-3.0, "b")]
        ]
        data = assemble(records)
        self.assertEqual(data.shape, (2, 80))
        np.testing.assert_array_equal(data[:, 58:61], 0.0)

    def test_style_fit_centres_each_character_and_rejects_missing_styles(self):
        voices = np.repeat(list(SPEAKERS), len(STYLES) * 2)
        tags = np.tile(STYLES, len(SPEAKERS) * 2)
        values = np.zeros((len(tags), 4))
        values[:, 0] = np.repeat(np.arange(len(SPEAKERS)), len(STYLES) * 2)
        values[tags == "delighted", 0] += 2.0
        controls = fit(values, voices, tags)
        self.assertEqual(controls[STYLES.index("delighted"), 0], 48)
        self.assertEqual(controls[STYLES.index("casual"), 0], 0)
        with self.assertRaises(ValueError):
            fit(values[:-1], voices[:-1], tags[:-1])
