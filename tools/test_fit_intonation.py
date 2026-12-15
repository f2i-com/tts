import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from fit_connected import character_recordings
from fit_glottis import SPEAKERS
from fit_intonation import contour, fit, TYPES


class IntonationTest(unittest.TestCase):
    def test_table_scope_and_bounds(self):
        self.assertIsNone(contour(np.zeros(12000), False))
        rows = [
            (t, f, np.full(18, 100 if f else -100))
            for t in TYPES
            for f in [False, True]
        ]
        raw = fit(rows)
        self.assertEqual(len(raw), 108)
        table = np.frombuffer(raw, "i1").reshape(3, 2, 18)
        self.assertTrue(np.all(table[:, 0] == -48))
        self.assertTrue(np.all(table[:, 1] == 48))
        self.assertRaises(ValueError, fit, rows[1:])

    def test_character_split(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            lines = list("abcde")
            rows = [
                dict(
                    index=i,
                    text=t,
                    split="training" if i < 4 else "validation",
                    **{name: {"ok": i != 2} for name in SPEAKERS},
                )
                for i, t in enumerate(lines)
            ]
            (p / "lines.json").write_text(json.dumps(lines))
            (p / "manifest.json").write_text(json.dumps(rows))
            self.assertEqual(
                character_recordings(p), [(k, i) for k in SPEAKERS for i in (0, 1, 3)]
            )
            rows[-1]["split"] = "training"
            (p / "manifest.json").write_text(json.dumps(rows))
            self.assertRaises(ValueError, character_recordings, p)
