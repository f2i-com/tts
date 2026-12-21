"""Distil word timing, comma pauses and pitch contours into the physical player.

Use the engine and profiles from before this fit. Both speech models run only
to create examples. Each row at playback needs 56 signed bytes per control.
"""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from fit_conversation import EXPORT, ROOT, anchors, describe
from fit_tract_filter import PHONES


SCALES = np.array([0.004, 0.004, 0.008, 0.02, 0.02, 0.02, 0.02])


def design(rows):
    start, end = rows[:, 25], rows[:, 27]
    resumed, more = rows[:, 31], rows[:, 32]
    arch = 1 - rows[:, 35] ** 2
    return np.column_stack(
        [rows, arch * more, arch * resumed, end * more, start * resumed]
    )


def measure(clip):
    words = np.asarray([w[1:] for w in clip["words"]])
    lengths = np.zeros((len(words), 2))
    for phone, start, end in clip["phones"]:
        i = np.searchsorted(words[:, 1], (start + end) / 2)
        if i >= len(words) or start < words[i, 0] or end > words[i, 1] or start >= end:
            raise ValueError("Invalid phoneme span")
        lengths[i, int(PHONES.index(phone) > 16)] += end - start
    gap = np.r_[words[1:, 0] - words[:-1, 1], 0]
    if np.any(gap < 0):
        raise ValueError("Overlapping words")
    pitch, voice, energy = np.array(clip["frames"]).T
    db = (energy - np.quantile(energy, 0.90)) * 0.1
    use = (voice >= 18) & (db > -16) & (pitch > 0)
    if use.sum() < 12:
        raise ValueError("No usable voicing")
    # Keep the original speaker's register. Learn the contour around it.
    st = 12 * np.log2(pitch[use] / np.median(pitch[use]))
    marks, valid = anchors(
        (np.flatnonzero(use) / 200, np.column_stack([st, db[use]]), None),
        words / 200,
    )
    return lengths, gap, marks, valid


def example(a, b, rows):
    for label in ("words", "phones"):
        if [v[0] for v in a[label]] != [v[0] for v in b[label]]:
            raise ValueError("Different " + label)
    if len(a["words"]) != len(rows):
        raise ValueError("Word count differs from the plan")
    at, ag, am, av = measure(a)
    bt, bg, bm, bv = measure(b)
    # A 20 ms prior keeps a very short single segment from driving the fit.
    duration = np.log((bt + 4) / (at + 4))
    gap = np.log((bg + 1) / (ag + 1))
    valid = av & bv
    pitch, db = (bm - am).transpose(2, 0, 1)
    level = (db * valid).sum(1) / valid.sum(1).clip(1)
    comma = (rows[:, 41] == 1) & (rows[:, 27] == 1) & (ag > 0)
    targets = np.column_stack([duration, gap, pitch, level])
    masks = np.column_stack([(at > 0) & (bt > 0), comma, valid, valid.any(1)])
    # A short standalone reply keeps the earlier delivery.
    active = np.max(rows[:, [31, 32, 34]], axis=1) > 0
    return np.column_stack([design(rows), targets, masks])[active]


def fit(data):
    # Robust ridge regression, with independent masks for silence and voicing.
    x, targets, masks = np.split(data, [56, 63], axis=1)
    weights = []
    for y, valid, limit in zip(targets.T, masks.T, [0.24, 0.24, 0.42, 2, 2, 2, 2.4]):
        if valid.sum() == 0:
            raise ValueError("Need voiced speech and nonterminal commas")
        w = valid
        for _ in range(6):
            xt = x.T * w
            beta = np.linalg.solve(xt @ x + 25 * np.eye(56), xt @ y)
            w = valid / np.maximum(1, np.abs(x @ beta - y) / limit)
        weights.append(beta)
    return np.stack(weights)


def pack(weights, mix):
    if np.shape(weights) != (2, 7, 56) or np.shape(mix) != (2, 7):
        raise ValueError("Incompatible phrasing table shape")
    values = weights * (np.array(mix) / SCALES)[:, :, None]
    if not np.isfinite(values).all():
        raise ValueError("Expected two sets of finite phrasing coefficients")
    return np.rint(values).clip(-127, 127).astype("i1").tobytes()


# Transfer fractions for timing (vowel, consonant, comma), pitch at three
# positions, and level. The two registers differ in pace and accent depth.
MIX = np.array(
    [
        [0.16, 0.115, 0.78, 0.34, 0.34, 0.34, 0.18],
        [0.32, 0.05, 0.94, 0.68, 0.68, 0.68, 0.42],
    ]
)


def train(args):
    lines = json.loads(args.prompts.read_text(encoding="utf8"))
    if (
        not isinstance(lines, list)
        or not lines
        or any(
            not isinstance(t, str) or not t.strip() or any(c in t for c in "\r\n")
            for t in lines
        )
    ):
        raise ValueError("Expected a JSON array of single-line training prompts")
    if len(set(lines)) != len(lines):
        raise ValueError("Duplicate training prompt")
    plans = describe(lines, args.exporter)
    models = []
    for gender in ("male", "female"):
        samples = []
        # Bound memory without letting minibatch boundaries split a sentence.
        for start in range(0, len(lines), 64):
            texts = lines[start : start + 64]
            process = subprocess.run(
                [
                    "node",
                    ROOT / "tools/render_cadence.mjs",
                    args.wasm,
                    args.tract,
                    args.teacher,
                    args.profiles / f"qwen_{gender}.json",
                ],
                input=json.dumps(texts).encode(),
                stdout=subprocess.PIPE,
                check=True,
            )
            for encoded, plan in zip(
                process.stdout.splitlines(), plans[start : start + 64], strict=True
            ):
                samples.append(example(*json.loads(encoded), plan))
        data = np.vstack(samples)
        models.append(fit(data))
        print(
            gender,
            len(data),
            "words,",
            int(data[:, -5].sum()),
            "comma pauses",
            flush=True,
        )
    return pack(np.stack(models), MIX)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("output", type=Path)
    for option in ("--wasm", "--tract", "--teacher", "--profiles"):
        parser.add_argument(option, required=True, type=Path)
    parser.add_argument("--exporter", type=Path, default=EXPORT)
    args = parser.parse_args()
    data = train(args)
    args.output.write_bytes(data)
    print(len(data), "bytes")


if __name__ == "__main__":
    main()
