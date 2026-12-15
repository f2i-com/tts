"""Fit phone and accent controls for the physical voice from paired recordings.

Build with cargo build --release --features dev-hooks --example say, then run
python tools/fit_articulation.py recordings target/articulation
The reference layout and sentence split match fit_prosody.py. Only settings
are exported. The reserved set measures predicted control changes on the
original alignments, before the renderer's smoothing and frame rounding.

Use the resulting male.json or female.json as the articulation object of a
voice profile. Each phone's row gives [duration %, pitch cents, gain in
tenths of a dB, onset pitch cents]. Vowels also add the applicable stress
(primary), nuclear (accented word) and final (clause-final word) rows.
An omitted row means four zeros. Re-run with --refit to reuse the same
physical renders and alignments when adjusting the regression.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from fit_prosody import E, SPEAKERS, aligned_audio, contours, training_key

VOWELS = "IY IH EH AE AA AO UH UW AH AX ER EY AY OY AW OW".split()
PHONES = VOWELS + "P B T D K G CH JH F V TH DH S Z SH ZH HH M N NG L R W Y".split()
TERMS = PHONES + ["stress", "nuclear", "final"]
POINTS = np.array([.2, .5, .8])
ONSET = np.exp(-2.6 * POINTS)  # frames.rs decays micro_f0 across a phone
LIMITS = np.array([12, 90, 18, 90])


def render(say, work, key, text):
    """Match token-level features to absolute, frame-rounded times, including gaps."""
    features = work / (key + ".txt")
    features.unlink(missing_ok=True)
    result = subprocess.run(
        [say, "--voice", key.split("_")[0], "--timing", text, work / (key + ".wav")],
        env={**os.environ, "VS_FEATURES_FILE": str(features)},
        check=True, stdout=subprocess.PIPE, encoding="utf8",
    )
    if not features.exists():
        raise RuntimeError("Build the say example with --features dev-hooks")
    # --timing and the waveform pass append identical blocks.
    labels = [line.split() for line in features.read_text().split("END")[0].splitlines()]
    times, context = [], []
    for line in result.stdout.splitlines():
        cols = line.split()
        if len(cols) != 4 or not cols[0].isdigit():
            continue
        tok, phone, start, end = cols
        item = labels[int(tok)]
        if item[:2] != [tok, phone]:
            raise ValueError(f"Misaligned token in {key}: {line}")
        times.append((int(start), int(end)))
        context.append((PHONES.index(phone), item[2] == "1", int(item[7]), int(item[6])))
    return np.array(times) / 1000., np.array(context)


def measure(job):
    say, refs, work, key, text = job
    speaker = key.split("_")[0]
    times, context = render(say, work, key, text)
    student, teacher, warp = aligned_audio(work, refs, key)
    d = times[:, 1] - times[:, 0]
    rd = np.diff(warp(times), axis=1).ravel()
    valid = (rd >= .015) & (rd >= .4 * d) & (rd <= 2.5 * d)
    if not valid.any():
        raise ValueError(f"No aligned sounds in {key}")
    # Remove the global speaking rate, leaving the rhythm within this line.
    duration = np.log((rd + .01) / (d + .01))
    duration -= np.median(duration[valid])
    points = times[:, :1] + d[:, None] * POINTS
    p, e, v = contours(student, speaker, points)
    rp, re, rv = contours(teacher, speaker, warp(points))
    pitch = (rp - p) * (1200 / np.log(2))
    pitch[(v * rv < .6) | (np.abs(pitch) > 700)] = np.nan
    level = (re - e) * (200 / np.log(10))
    level[np.minimum(e, re) < -2.3] = np.nan
    rows = np.column_stack([context, d, duration, pitch, level])
    return key, rows[valid]


def collect(args):
    lines = json.loads((args.refs / "lines.json").read_text(encoding="utf8"))
    jobs = [(args.say, args.refs, args.work, f"{speaker}_{i:03}", text)
            for i, text in enumerate(lines[:args.count]) for speaker in SPEAKERS]
    with ProcessPoolExecutor(args.workers) as pool:
        data = {}
        for n, (key, rows) in enumerate(pool.map(measure, jobs, chunksize=4), 1):
            data[key] = rows
            if n % 200 == 0:
                print(f"Aligned {n}/{len(jobs)} recordings", flush=True)
    return data


def design(rows):
    phone = rows[:, 0].astype(int)
    vowel = phone < len(VOWELS)
    x = np.eye(len(TERMS))[phone]
    x[vowel, -3:] = rows[vowel, 1:4]
    return x, vowel


def regress(x, y, weights, tolerance, ridge=50):
    """Huber regression. Shrink rare phones towards the original voice."""
    keep = np.isfinite(y) & (weights > 0)
    x, y, weights = x[keep], y[keep], weights[keep]
    beta = np.zeros(x.shape[1])
    for _ in range(5):
        w = weights * tolerance / np.maximum(tolerance, np.abs(y - x @ beta))
        xt = x.T * w
        beta = np.linalg.solve(xt @ x + ridge * np.eye(len(beta)), xt @ y)
    return beta


def fit(rows):
    x, vowel = design(rows)
    weight = np.minimum(rows[:, 4] / .06, 1.)
    # DTW can assign a boundary to either neighbour. Use each phone's median
    # log ratio so occasional large shifts do not lengthen short sounds. Leave
    # stress timing to the existing duration model and avoid rare-phone fits.
    duration = np.zeros(len(TERMS))
    for i in range(len(PHONES)):
        ratios = rows[rows[:, 0] == i, 5]
        n = len(ratios)
        if n >= 50:
            duration[i] = np.median(ratios) * n / (n + 50)
    pitch, level = rows[:, 6:9], rows[:, 9:12]
    # Learn the change *within* voiced vowels separately from their register.
    # Only endpoint pairs with two reliable F0 measurements contribute.
    delta = pitch[:, 0] - pitch[:, -1]
    onset = regress(x, delta, weight * vowel, 100, ridge=100) / (ONSET[0] - ONSET[-1])
    # Fit every reliable sample with the onset contribution removed.
    samples = np.repeat(x, len(POINTS), axis=0)
    w = np.repeat(weight * vowel / len(POINTS), len(POINTS))
    corrected = pitch - (x @ onset)[:, None] * ONSET
    cents = regress(samples, corrected.ravel(), w, 160)
    gain = regress(samples, level.ravel(), w, 25)
    # Move partway towards the teacher. Integer settings use %, cents, 0.1 dB,
    # cents. Runtime also limits the sum when several accent rules overlap.
    table = np.column_stack([100 * np.expm1(.5 * duration), .6 * cents, .4 * gain, .6 * onset])
    fitted = np.rint(np.clip(table, -LIMITS, LIMITS))
    # Keep room for the global expression and level controls of the profile.
    return np.rint(fitted * [1., .7, .6, .7]).astype(int)


def validate(rows, table):
    """Mean absolute residuals on held-out controls, with quantization and caps."""
    x, vowel = design(rows)
    duration, cents, gain, onset = np.clip(x @ table, -LIMITS, LIMITS).T
    pitch = rows[vowel, 6:9]
    metrics = {}

    def compare(name, target, prediction):
        ok = np.isfinite(target)
        metrics[name] = dict(samples=int(ok.sum()), before=float(np.abs(target[ok]).mean()),
                             after=float(np.abs((target - prediction)[ok]).mean()))

    compare("log_duration_x100", 100 * rows[:, 5], 100 * np.log1p(duration / 100))
    compare("pitch_cents", pitch, cents[vowel, None] + onset[vowel, None] * ONSET)
    compare("level_db", rows[vowel, 9:12] / 10, gain[vowel, None] / 10)
    compare("pitch_change_cents", pitch[:, 0] - pitch[:, -1], onset[vowel] * (ONSET[0] - ONSET[-1]))
    return metrics


def export(data, work):
    summary = {}
    for speaker in SPEAKERS:
        keys = [key for key in data if key.startswith(speaker + "_")]
        train = [data[k] for k in keys if training_key(k)]
        heldout = [data[k] for k in keys if not training_key(k)]
        if not train or not heldout:
            raise ValueError("Provide at least five paired sentences for training and validation")
        table = fit(np.vstack(train))
        result = {name: row.tolist() for name, row in zip(TERMS, table) if row.any()}
        (work / f"{speaker}.json").write_text(json.dumps(result, separators=(",", ":")) + "\n")
        summary[speaker] = dict(training=len(train), heldout=len(heldout),
                                metrics=validate(np.vstack(heldout), table))
    report = json.dumps(summary, indent=2, allow_nan=False)
    (work / "validation.json").write_text(report + "\n")
    print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("refs", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--say", type=Path, default=E.SAY)
    parser.add_argument("--count", type=int, help="Limit the number of paired sentences")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--refit", action="store_true", help="Reuse measurements from this work directory")
    args = parser.parse_args()
    if args.work.resolve() == args.refs.resolve():
        parser.error("Choose a separate work directory to keep the recordings intact")
    if args.refs.resolve() == args.work.resolve():
        parser.error("choose a separate work directory to preserve the reference recordings")
    args.work.mkdir(exist_ok=True, parents=True)
    cache = args.work / "measurements.npz"
    if args.refit:
        with np.load(cache) as data:
            export(data, args.work)
    else:
        data = collect(args)
        np.savez(cache, **data)
        export(data, args.work)


if __name__ == "__main__":
    main()
