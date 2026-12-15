"""Fit physical speech source dynamics from paired Qwen3-TTS readings.

python tools/fit_source.py recordings target/source --wasm path/to/baseline.wasm
Use the physical engine and profiles from before the fit. Requires Node, a
built pkg/tts.js, NumPy, SciPy and soundfile. As in fit_articulation, every
fifth sentence is reserved. --refit reuses the aligned observations.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

from fit_articulation import VOWELS, regress
from fit_prosody import E, SPEAKERS, SR, aligned_audio, training_key

POINTS = np.array([0.18, 0.32, 0.5, 0.68, 0.82])
ROOT = Path(__file__).resolve().parents[1]


def voiced_spectra(x, voice, t):
    """Local pitch relative to the line median and 40 ms power spectra."""
    f0, voiced = E.f0_track(x, SR, voice)
    times = 0.020 + 0.005 * np.arange(len(f0))
    if voiced.sum() < 5:
        return None
    pitch = 12 * np.log2(f0[voiced] / np.median(f0[voiced]))
    p = np.interp(t.ravel(), times[voiced], pitch)
    p[np.interp(t.ravel(), times, voiced.astype(float), left=0, right=0) < 0.85] = np.nan
    win = int(0.04 * SR)
    index = np.rint(t.ravel() * SR).astype(int)[:, None] + np.arange(win) - win // 2
    spec = np.abs(np.fft.rfft(x[index.clip(0, len(x) - 1)] * np.hanning(win), 1024)) ** 2
    freq = np.fft.rfftfreq(1024, 1 / SR)

    return p, freq, spec


def acoustic(x, voice, t):
    """Semitones, relative level and spectral balance at matching vowel positions."""
    result = voiced_spectra(x, voice, t)
    if result is None:
        return np.full((t.size, 3), np.nan)
    p, freq, spec = result

    def db(lo, hi):
        return 10 * np.log10(spec[:, (freq >= lo) & (freq < hi)].sum(1) + 1e-10)

    level = db(65, 7500)
    return np.column_stack((p, level - np.percentile(level, 85), db(1000, 4000) - db(65, 1000)))


def measure(job, extract=acoustic):
    work, refs, key = job
    voice = key.split("_")[0]
    vowels = json.loads((work / (key + ".json")).read_text())
    if not vowels:
        return np.empty((0, 11))
    x, y, warp = aligned_audio(work, refs, key)
    spans = np.array([row[2:] for row in vowels])
    mapped = warp(spans)
    d, rd = (np.diff(s, axis=1).ravel() for s in (spans, mapped))
    usable = (d >= 0.065) & (rd >= 0.055) & (rd >= 0.5 * d) & (rd <= 2 * d)
    if not usable.any():
        return np.empty((0, 11))
    context = np.array(
        [
            (VOWELS.index(ph), stress, i == len(vowels) - 1, d[i])
            for i, (ph, stress, *_) in enumerate(vowels)
        ]
    )
    values = []
    for signal, times, duration in ((x, spans, d), (y, mapped, rd)):
        points = times[usable, :1] + duration[usable, None] * POINTS
        values.append(extract(signal, voice, points))
    return np.column_stack(
        [np.repeat(context[usable], len(POINTS), axis=0), np.tile(POINTS, usable.sum()), *values]
    )


def render_training(args, *options):
    lines = json.loads((args.refs / "lines.json").read_text(encoding="utf-8-sig"))
    if (
        not isinstance(lines, list)
        or len(lines) < 5
        or any(not isinstance(t, str) or not t.strip() for t in lines)
    ):
        raise ValueError("Expected at least five nonempty sentences")
    if len({" ".join(t.casefold().split()) for t in lines}) != len(lines):
        raise ValueError("Use distinct training and validation sentences")
    jobs = [(i, text) for i, text in enumerate(lines) if training_key(f"male_{i:03}")]

    def render(chunk):
        subprocess.run(
            [
                "node",
                ROOT / "tools/render_source.mjs",
                args.wasm,
                args.profiles,
                args.work,
                *options,
            ],
            input=json.dumps(chunk).encode(),
            check=True,
        )

    workers = min(len(jobs), args.workers)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(render, (jobs[i::workers] for i in range(workers))))
    return jobs, workers


def collect(args):
    jobs, workers = render_training(args)
    return gather(args.work, args.refs, jobs, workers)


def gather(work, refs, jobs, workers, measurement=measure):
    with ProcessPoolExecutor(workers) as pool:
        data = {}
        for voice in SPEAKERS:
            tasks = [(work, refs, f"{voice}_{i:03}") for i, _ in jobs]
            data[voice] = np.vstack(list(pool.map(measurement, tasks, chunksize=4)))
            print(voice, len(jobs), "sentences", len(data[voice]), "vowel samples", flush=True)
        return data


def slopes(rows, start):
    """Compare the same vowels, accounting for their different resonances and lengths."""
    phone, stress, last, duration, phase = rows[:, :5].T
    pitch, level, tilt = rows[:, start : start + 3].T
    t = 2 * phase - 1
    gestures = np.column_stack([stress - 0.5, last, t, 1 / 3 - t * t, t * (stress - 0.5), t * last])
    # One intercept per vowel and a duration adjustment absorb static differences.
    nuisance = np.column_stack([np.eye(len(VOWELS))[phone.astype(int)], np.log(duration / 0.1)])
    x = np.column_stack([nuisance, gestures])
    w = np.ones(len(rows))
    contour = regress(x, pitch, w, 2, ridge=150)[-6:]
    # Condition level and spectral balance on measured pitch separately for
    # each speaker. This avoids treating louder high notes as extra stress.
    x = np.column_stack([x, pitch])
    pressure = regress(x, level, w, 3, ridge=150)[-7:]
    firmness = regress(x, tilt, w, 5, ridge=150)[-7:]
    return np.array([np.r_[contour, 0], pressure, firmness])


def fit(rows):
    valid = np.isfinite(rows).all(axis=1)
    for k in (5, 8):
        valid &= (np.abs(rows[:, k]) < 10) & (rows[:, k + 1] > -15)
    rows = rows[valid]
    if len(rows) < 50:
        raise ValueError("Too few reliable vowel samples")
    return slopes(rows, 8) - slopes(rows, 5)


def table(rows):
    # 0.05 semitones or dB per unit of each feature.
    return np.rint(fit(rows) * 20).clip(-127, 127).astype(int)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("refs", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--wasm", type=Path, default=ROOT / "pkg/tts.wasm")
    parser.add_argument("--profiles", type=Path, default=ROOT / "profiles")
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    cache = args.work / "measurements.npz"
    if not args.refit:
        args.work.mkdir(exist_ok=False, parents=True)
        np.savez(cache, **collect(args))
    with np.load(cache) as data:
        result = {v: table(data[v]).tolist() for v in SPEAKERS}
    (args.work / "source.json").write_text(json.dumps(result) + "\n")
    for v, rows in result.items():
        print(v, rows)


if __name__ == "__main__":
    main()
