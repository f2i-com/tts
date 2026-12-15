"""Fit sentence openings and endings from checked Qwen character pairs.

Use --pair WORK REFS for each prepare_characters.py training set. Each row
holds 9 pitch corrections at 40 ms intervals from the first and last
strongly voiced windows. Register and sentence length are left to the voice.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter
import soundfile as sf

from fit_connected import character_recordings
from fit_glottis import RATE, WIN, periodic

TYPES = ".?!"


def contour(x, female):
    if len(x) < len(WIN):
        return None
    windows = np.lib.stride_tricks.sliding_window_view(x, len(WIN))[::240] * WIN
    hz, confidence = periodic(windows, female)
    energy = windows.std(axis=1)
    valid = np.flatnonzero(
        (confidence > 0.70) & (energy > np.quantile(energy, 0.94) * 10 ** (-18 / 20))
    )
    if len(valid) < 30:
        return None
    pitch = median_filter(12 * np.log2(hz[valid]), 5, mode="nearest")
    pitch = (pitch - pitch.mean()).clip(-12, 12)
    offsets = np.arange(0, 36, 4)
    ix = np.r_[valid[0] + offsets, valid[-1] - offsets]
    return np.interp(ix, valid, pitch)


def pair(job):
    work, refs, key, kind, female = job
    x = np.fromfile(work / (key + ".f32"), "<f4")
    y, rate = sf.read(refs / (key + ".wav"))
    if rate != RATE or y.ndim != 1:
        raise ValueError("Expected 24 kHz mono speech")
    a, b = contour(x, female), contour(y, female)
    if a is not None and b is not None:
        return kind, female, b - a


def fit(rows):
    out = []
    for kind in TYPES:
        for female in [False, True]:
            matches = [v for k, f, v in rows if k == kind and f == female]
            if not matches:
                raise ValueError("Missing sentence type or register")
            # Shrink rare groups towards the authored contour. Discard
            # outlying changes and encode in sixteenths of a semitone.
            delta = np.median(matches, axis=0) * len(matches) / (len(matches) + 18)
            out.append(np.rint(16 * delta.clip(-3, 3)).astype("i1"))
    return np.stack(out).tobytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pair", nargs=2, type=Path, action="append", required=True)
    args = parser.parse_args()
    jobs = []
    for work, refs in args.pair:
        lines = json.loads((refs / "lines.json").read_text())
        voices = json.loads((refs / "voices.json").read_text())
        for speaker, i in character_recordings(refs):
            kind = lines[i].strip()[-1]
            if kind in TYPES:
                jobs.append(
                    (
                        work,
                        refs,
                        f"{speaker}_{i:03}",
                        kind,
                        voices[speaker]["gender"] == "female",
                    )
                )
    with ThreadPoolExecutor(6) as pool:
        rows = [r for r in pool.map(pair, jobs) if r is not None]
    data = fit(rows)
    args.output.write_bytes(data)
    print(len(rows), "paired readings,", len(data), "bytes")


if __name__ == "__main__":
    main()
