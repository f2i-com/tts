"""Fit vowel-dependent voicing colour from paired Qwen3-TTS recordings.

Use the physical build and profiles from before the correction. The layout
matches fit_source.py. The pitch and timing of the baseline stay fixed.

python tools/fit_phonation.py recordings target/phonation --wasm path/to/baseline.wasm
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from fit_articulation import VOWELS, regress
from fit_source import ROOT, SPEAKERS, gather, measure, render_training, voiced_spectra


def bands(x, voice, t):
    result = voiced_spectra(x, voice, t)
    if result is None:
        return np.full((t.size, 3), np.nan)
    pitch, freq, power = result

    def db(lo, hi):
        return 10 * np.log10(power[:, (freq >= lo) & (freq < hi)].sum(1) + 1e-10)

    low = db(65, 900)
    # Normalise the upper breath band to the line so that vowel identity
    # and position can change its level even at constant pitch.
    return np.column_stack((pitch, db(1900, 3500) - low, db(4800, 7300) - np.percentile(low, 85)))


def measure_colour(job):
    return measure(job, bands)


def design(rows):
    phone, stress, last, _, phase, pitch = rows[:, :6].T
    t = phase * 2 - 1
    return np.column_stack(
        [
            np.eye(len(VOWELS))[phone.astype(int)],
            stress - 0.5,
            last,
            t,
            1 / 3 - t * t,
            pitch.clip(-6, 8),
        ]
    )


def fit(rows):
    keep = np.isfinite(rows).all(1) & (np.abs(rows[:, 5]) < 10) & (np.abs(rows[:, 8]) < 10)
    rows = rows[keep]
    if len(rows) < 100:
        raise ValueError("Too few paired voiced samples")
    x = design(rows)
    # Estimate how much excess 1.9-3.5 kHz energy comes from the tract,
    # and the relative amplitude of the teacher's upper breath band.
    mid = rows[:, 6] - rows[:, 9]
    air = rows[:, 10] - np.median(rows[:, 10])
    out = {}
    for name, target in [("mid", mid), ("air", air)]:
        coef = regress(x, target, np.ones(len(x)), 5, ridge=120)
        out[name] = np.rint(coef * 10).clip(-127, 127).astype(int).tolist()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("refs", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--wasm", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, default=ROOT / "profiles")
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    cache = args.work / "measurements.npz"
    if not args.refit:
        args.work.mkdir(exist_ok=False, parents=True)
        jobs, workers = render_training(args)
        np.savez(cache, **gather(args.work, args.refs, jobs, workers, measure_colour))
    with np.load(cache) as data:
        result = {v: fit(data[v]) for v in SPEAKERS}
    text = json.dumps(result)
    (args.work / "phonation.json").write_text(text + "\n", encoding="utf8")
    print(text)


if __name__ == "__main__":
    main()
