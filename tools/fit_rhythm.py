"""Learn word durations, pitch accents and pauses from paired Qwen3-TTS readings.

Build the native plan exporter with cargo build --release --example say. Use
a matching pkg/tts.js and the physical WASM and JSON profiles from before
the fit. The inputs follow fit_source.py. Every fifth sentence is reserved.

python tools/fit_rhythm.py recordings target/rhythm --wasm path/to/baseline.wasm
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from fit_articulation import VOWELS, regress
from fit_prosody import SPEAKERS, aligned_audio, contours, training_key
from fit_source import ROOT, render_training


def words(tokens):
    """Word and syllable labels from the native --plan-tokens export."""
    clause = -1
    out = []
    for tok in tokens.split():
        ph, stress, weight, kind, initial = map(int, tok.split(","))
        if not ph or ph > 40:
            clause += 1
            continue
        if initial:
            out.append([clause, kind, weight, 0, []])
        out[-1][3] += 1
        if ph <= len(VOWELS):
            out[-1][-1].append((VOWELS[ph - 1], int(stress == 1)))
    return out


def measure(job):
    work, refs, key, tokens = job
    voice = key.split("_")[0]
    labels = words(tokens)
    spans = np.array(json.loads((work / (key + ".words.json")).read_text()))
    vowels = json.loads((work / (key + ".json")).read_text())
    if len(spans) != len(labels) or [tuple(v[:2]) for v in vowels] != [
        v for w in labels for v in w[-1]
    ]:
        raise ValueError("Mismatched word or vowel labels in " + key)
    x, y, warp = aligned_audio(work, refs, key)
    mapped = warp(spans)
    ordinal = int(key.split("_")[1])
    wrows = []
    vrows = []
    for j, (clause, kind, weight, nphones, nuclei) in enumerate(labels):
        wrows.append([ordinal, clause, kind, weight, nphones, len(nuclei), *spans[j], *mapped[j]])
        for k, (_, stress) in enumerate(nuclei):
            vrows.append([ordinal, j, k, stress])
    if not vrows:
        return np.array(wrows), np.empty((0, 14))
    t = np.array([v[2:] for v in vowels])
    rt = warp(t)
    points = np.array([0.22, 0.50, 0.78])
    times = t[:, :1] + np.diff(t) * points
    rtimes = rt[:, :1] + np.diff(rt) * points
    p, _, v = contours(x, voice, times)
    rp, _, rv = contours(y, voice, rtimes)
    bad = (v * rv < 0.65) | (np.diff(t) < 0.045) | (np.diff(rt) < 0.04)
    p[bad] = rp[bad] = np.nan
    scale = 12 / np.log(2)
    return np.array(wrows), np.column_stack([vrows, t, rt, p * scale, rp * scale])


def gather(work, refs, workers):
    rows = [line.split("\t") for line in (work / "tokens.tsv").read_text().splitlines()]
    data = {}
    with ProcessPoolExecutor(workers) as pool:
        for v in SPEAKERS:
            jobs = [(work, refs, f"{v}_{int(i):03}", t) for i, t in rows]
            result = list(pool.map(measure, jobs, chunksize=4))
            for s, r in zip(["words", "vowels"], zip(*result)):
                data[v + "_" + s] = np.vstack(r)
            print(v, len(jobs), len(data[v + "_words"]), len(data[v + "_vowels"]), flush=True)
    np.savez(work / "rhythm.npz", **data)


def design(w):
    """Predictors shared by the timing and pitch fits, in timeline/rhythm.rs order."""
    sentence, clause, kind, weight, phones, syllables = w[:, :6].T
    onset = np.flatnonzero(np.r_[True, (np.diff(sentence) != 0) | (np.diff(clause) != 0)])
    lengths = np.diff(np.r_[onset, len(w)])
    start = np.repeat(onset, lengths)
    size = np.repeat(lengths, lengths)
    pos = np.arange(len(w)) - start
    left = size - 1 - pos
    nuclear = np.repeat(np.maximum.reduceat(np.where(weight == 2, pos, -1), onset), lengths)
    nucleus = pos == np.where(nuclear < 0, size - 1, nuclear)
    first, last = pos == 0, left == 0
    weak = weight == 0
    previous = np.roll(weak, 1) & ~first
    following = np.roll(weak, -1) & ~last
    return np.column_stack(
        [
            np.ones(len(w)),
            weak,
            weight == 1,
            np.clip((phones - 3) * 0.5, -1, 2),
            np.clip(syllables - 1, 0, 2),
            previous,
            following,
            weak & following,
            first,
            pos == 1,
            left == 1,
            last,
            nucleus,
            2 * pos / np.maximum(size - 1, 1) - 1,
            size <= 3,
            first & (clause != 0),
            kind == 1,
            kind == 2,
            kind == 3,
            kind == 4,
            last & (kind == 1),
            last & (kind == 2),
            last & (kind == 3),
            last & (kind == 4),
            weak & first,
            weak & last,
        ]
    ).astype(float)


def word_indices(w, v):
    starts = np.flatnonzero(np.r_[True, np.diff(w[:, 0]) != 0])
    i = np.searchsorted(w[starts, 0], v[:, 0])
    return starts[i] + v[:, 1].astype(int)


def fit(w, v):
    if not np.isfinite(w).all() or not np.isfinite(v[:, :8]).all():
        raise ValueError("Invalid alignment")
    x = design(w)
    d = w[:, 7] - w[:, 6]
    rd = w[:, 9] - w[:, 8]
    # No audio lead-in or tail. Robust loss caps the impact of alignment slips.
    length = np.log((rd + 0.015) / (d + 0.015))
    keep = (rd > 0.035) & (rd > 0.4 * d) & (rd < 2.5 * d)
    idx = word_indices(w, v)
    # A beat runs from one vowel centre to the next. A boundary annotation
    # that steals time from one word gives it to the next. Beat lengths
    # constrain the fit even when individual word boundaries are uncertain.
    centers = v[:, 4:6].mean(1)
    source = np.diff(centers)
    reference = np.diff(v[:, 6:8].mean(1))
    a, b = idx[:-1], idx[1:]
    ok = (
        (w[a, 0] == w[b, 0])
        & (w[a, 1] == w[b, 1])
        & (source > 0.07)
        & (reference > 0.5 * source)
        & (reference < 2 * source)
        & (b <= a + 1)
    )
    a, b = a[ok], b[ok]
    fraction = np.where(a == b, 1, (w[a, 7] - centers[:-1][ok]) / source[ok]).clip(0, 1)[:, None]
    beats = fraction * x[a] + (1 - fraction) * x[b]
    beat_goal = np.log(reference[ok] / source[ok])
    tempo = regress(
        np.vstack([x, beats]),
        np.r_[length, beat_goal],
        np.r_[keep * np.minimum(d / 0.18, 1), np.ones(len(beats))],
        0.19,
        50,
    )
    # Preserve the user pause multiplier. Estimate only the additional
    # milliseconds at a continuing clause within a reading.
    gap = (w[1:, 8] - w[:-1, 9]) - (w[1:, 6] - w[:-1, 7])
    join = (w[1:, 0] == w[:-1, 0]) & (w[1:, 1] != w[:-1, 1]) & (w[:-1, 2] == 1)
    pause = np.clip(np.median(gap[join]) * 1000, -20, 40) if join.sum() >= 30 else 0
    stressed = v[:, 3]
    y = np.column_stack(
        [x[idx], stressed, (v[:, 2] == 0) * stressed, stressed * x[idx, 12], stressed * x[idx, 18]]
    )
    delta = v[:, 11:14] - v[:, 8:11]
    delta[np.abs(delta) > 10] = np.nan
    n = np.isfinite(delta).sum(axis=1)
    pitch = np.nansum(delta, axis=1) / np.maximum(n, 1)
    if (n >= 2).sum() < 50 or np.isfinite(delta[:, [0, 2]]).all(1).sum() < 30:
        raise ValueError("Too few voiced vowels to estimate the pitch contour")
    weight = np.minimum((v[:, 5] - v[:, 4]) / 0.09, 1)
    level = regress(y, pitch, weight * (n >= 2), 2.4, 80)
    slope = regress(y, delta[:, 2] - delta[:, 0], weight, 1.6, 110)
    return {
        "duration": quantize(tempo, 100),
        "pitch": quantize(level, 20),
        "slope": quantize(slope, 20),
        "pause": round(pause),
    }


def quantize(values, scale):
    return np.rint(values * scale).clip(-127, 127).astype(int).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("refs", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--wasm", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, default=ROOT / "profiles")
    parser.add_argument("--say", type=Path, default=ROOT / "target/release/examples/say")
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    work = args.work
    if not args.refit:
        work.mkdir(exist_ok=False, parents=True)
        jobs, workers = render_training(args, "--words")
        path = work / "lines.tsv"
        path.write_text(
            "".join(f"{i}\t{' '.join(t.splitlines())}\n" for i, t in jobs), encoding="utf8"
        )
        tokens = subprocess.check_output([args.say, "--plan-tokens", path])
        (work / "tokens.tsv").write_bytes(tokens)
        gather(work, args.refs, workers)
    with np.load(work / "rhythm.npz") as data:
        tables = {}
        for g in SPEAKERS:
            w, v = data[g + "_words"], data[g + "_vowels"]
            if any(not training_key(f"{g}_{int(i)}") for i in np.unique(np.r_[w[:, 0], v[:, 0]])):
                raise ValueError("Reserved sentences present in training data")
            if len(w) < 100 or len(v) < 100:
                raise ValueError("Too few words to fit prosody")
            tables[g] = fit(w, v)
    result = json.dumps(tables, indent=None)
    print(result)
    (work / "rhythm.json").write_text(result + "\n")


if __name__ == "__main__":
    main()
