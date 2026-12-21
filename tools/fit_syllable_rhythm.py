"""Measure residual timing and vowel pitch for trained female speech.

Use a frozen pre-fit WASM and the corresponding Serena profile for timing.
For the second pass use a build with the new cadence table and the previous
vowel table. Training and evaluation prompts must stay separate.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from fit_conversation import EXPORT, describe
from fit_tract_filter import PHONES, ROOT
from fit_vowel_gesture import paired_renders, examples, fit as fit_vowels

WIDTH = 52 + 10 + 3 * len(PHONES)
ANCHORS = np.array([0.15, 0.50, 0.85])


def pitch(clip):
    """Sample pitch on this reading's own 5 ms time axis, in semitones."""
    f = np.array(clip["pitch"]) / 10
    times = np.array([s + (e - s) * ANCHORS for _, s, e in clip["phones"]])
    return 12 * np.log2(
        np.interp(times, np.arange(len(f)) + 0.5, np.maximum(f, 80)) / 187.0
    )


def example(a, b, rows):
    for key in ("phones", "words"):
        if [k[0] for k in a[key]] != [k[0] for k in b[key]]:
            raise ValueError(f"Different {key} in reference")
    if not a["phones"] or not len(rows) or len(a["words"]) != len(rows):
        raise ValueError("Need a matching nonempty word plan")
    ids = np.array([PHONES.index(k[0]) for k in a["phones"]])
    stress = np.array([int(x[-1]) for x in a["arp"].split() if x[-1].isdigit()])
    vowel = (ids > 0) & (ids <= 16)
    if vowel.sum() != len(stress):
        raise ValueError("Vowel stress mismatch")
    primary = np.zeros(len(ids))
    primary[vowel] = stress == 1
    s, e = np.array([k[1:] for k in a["phones"]]).T
    t, u = np.array([k[1:] for k in b["phones"]]).T
    ws, we = np.array([k[1:] for k in a["words"]]).T
    word = np.searchsorted(we, (s + e) * 0.5).clip(0, len(rows) - 1)
    onset = s == ws[word]
    end = e == we[word]
    prev = np.r_[0, ids[:-1]]
    prev[s != np.r_[0, e[:-1]]] = 0
    nxt = np.r_[ids[1:], 0]
    nxt[e != np.r_[s[1:], 0]] = 0
    # Same order as src/render/cadence.rs. A pause breaks the context.
    extra = np.column_stack(
        [
            primary,
            onset,
            end,
            prev == 0,
            nxt == 0,
            (e - s - 20).clip(-16, 32) / 16,
            onset * rows[word, 25],
            end * rows[word, 27],
            primary * rows[word, 29],
            primary * rows[word, 27],
        ]
    )
    one_hot = np.eye(len(PHONES))
    return np.column_stack(
        [
            rows[word],
            extra,
            one_hot[ids],
            one_hot[prev],
            one_hot[nxt],
            vowel,
            e - s,
            u - t,
            pitch(a),
            pitch(b),
        ]
    )


def fit(data):
    """Robust ridge fits for vowel and consonant duration and three pitch targets."""
    x = data[:, :WIDTH]
    vowel, source, teacher = data[:, WIDTH : WIDTH + 3].T
    before, after = data[:, WIDTH + 3 : WIDTH + 6], data[:, WIDTH + 6 :]
    vowel = vowel > 0
    good = (source > 0) & (teacher > 0)
    if not (good & vowel).any() or not (good & ~vowel).any():
        raise ValueError("Need both vowel and consonant examples")
    duration = np.log((teacher + 1.5) / (source + 1.5))

    def estimate(target, ok, penalty, limit):
        r = x[ok]
        t = target[ok]
        w = np.ones(len(r))
        for _ in range(5):
            xt = r.T * w
            beta = np.linalg.solve(xt @ r + penalty * np.eye(WIDTH), xt @ t)
            w = 1 / np.maximum(1, abs(r @ beta - t) / limit)
        return beta

    weights = [
        estimate(duration, good & vowel, 14, 0.24),
        estimate(duration, good & ~vowel, 14, 0.24),
    ]
    # Transfer part of the residual around 70% of the physical pitch excursion.
    for i in range(3):
        weights.append(
            estimate(after[:, i] - 0.70 * before[:, i], good & vowel, 35, 2.0)
        )
    return np.array(weights)


def pack(weights):
    if weights.shape != (5, WIDTH) or not np.isfinite(weights).all():
        raise ValueError("Invalid rhythm fit")
    mix = np.array([0.30, 0.08, 0.55, 0.55, 0.55])
    units = np.array([0.004, 0.004, 0.025, 0.025, 0.025])
    q = np.rint(weights * mix[:, None] / units[:, None]).clip(-127, 127).astype("i1")
    # Pitch contraction in percent, peak delay in half-percent of a vowel.
    return q.tobytes() + bytes([round(0.30 * 0.55 * 100), 30])


def release(original, residual):
    """Update the previous five-knot table after retiming the vowels."""
    old = np.frombuffer(original, "i1").reshape(16, 3, 5, 17).astype(float)
    if residual.shape != old.shape or not np.isfinite(residual).all():
        raise ValueError("Invalid vowel fit")
    colour = residual[..., 1:].clip(-6, 6)
    db = residual[..., 0].clip(-6, 4)
    db -= db[:, :, 1:3].mean(-1, keepdims=True)
    db[:, :, 4] = 0.4 * db[:, :, 4] + 0.6 * db[:, :, 3]
    db = db.clip(-4, 2.5) * 0.24
    old[..., 0] += 0.26 * 20 * db
    old[..., 1:] += 20 * (colour * 0.19 + 0.74 * db[..., None])
    return np.rint(old).clip(-126, 126).astype("i1").tobytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--wasm", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, default=ROOT / "overlays/neural.ttsn")
    parser.add_argument("--exporter", type=Path, default=EXPORT)
    parser.add_argument(
        "--previous-vowels", type=Path, help="Run the second pass on a retimed engine"
    )
    args = parser.parse_args()
    lines = json.loads(args.prompts.read_text(encoding="utf8"))
    if (
        not isinstance(lines, list)
        or not lines
        or not all(
            isinstance(v, str) and v.strip() and len(v.splitlines()) == 1 for v in lines
        )
    ):
        parser.error("Supply a JSON list of single-line sentences")
    pairs = paired_renders(
        lines,
        args.wasm,
        args.profiles,
        args.teacher,
        rhythm=args.previous_vowels is None,
    )
    if args.previous_vowels:
        rows = [row for pair in pairs for row in examples(*pair)]
        blob = release(args.previous_vowels.read_bytes(), fit_vowels(rows))
    else:
        plans = describe(lines, args.exporter)
        rows = np.vstack(
            [example(a, b, x) for (a, b), x in zip(pairs, plans, strict=True)]
        )
        blob = pack(fit(rows))
    args.output.write_bytes(blob)
    print(f"{len(rows)} examples from {len(lines)} readings, {len(blob)} bytes")


if __name__ == "__main__":
    main()
