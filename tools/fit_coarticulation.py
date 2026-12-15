"""Measure how F1, F2 and F3 settle inside vowels next to each consonant class.

Build with cargo build --release --features dev-hooks --example say. Run
python tools/fit_coarticulation.py recordings target/joins
with paired recordings as for fit_articulation.py, numpy, scipy, soundfile and
praat-parselmouth. The synthesizer supplies phone boundaries. Measure both
waveforms with the same tracker so its analysis window affects both equally.
Every fifth sentence is reserved. The tables in timing.json are percentages,
ordered as stops, fricatives, nasals, liquids, glides. Each contains one row
per vowel edge (entry then exit), in F1, F2, F3 order. Only these constants
go into the physical renderer. Use --refit to reuse the saved measurements.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from copy_synth import clean, formant_tracks
from fit_prosody import E, SPEAKERS, aligned_audio, training_key

STEADY = "IY IH EH AE AA AO UH UW AH AX ER".split()
GROUPS = ("P B T D K G CH JH", "F V TH DH S Z SH ZH", "M N NG", "L R", "W Y")
CLASS = {p: i for i, group in enumerate(GROUPS) for p in group.split()}
DISTANCE = np.arange(0, 46, 5)  # ms into the vowel from either edge


def gestures(phones):
    """Each half of a monophthong, oriented from the consonant to the nucleus."""
    for i, (ph, start, end) in enumerate(phones):
        if ph not in STEADY or end - start < 80:
            continue
        if i and phones[i - 1][2] == start and phones[i - 1][0] in CLASS:
            yield CLASS[phones[i - 1][0]], 0, start, end
        if i + 1 < len(phones) and phones[i + 1][1] == end and phones[i + 1][0] in CLASS:
            yield CLASS[phones[i + 1][0]], 1, end, start


def measure(job):
    say, refs, work, key, text = job
    voice = key.split("_")[0]
    # Start at the class rules every time, even when the fitted table is installed.
    result = subprocess.run([say, "--voice", voice, "--timing", text, work / (key + ".wav")],
                            env={**os.environ, "VS_TUNE": "coart_fit=0"},
                            check=True, stdout=subprocess.PIPE, encoding="utf8")
    phones = []
    for line in result.stdout.splitlines():
        cols = line.split()
        if len(cols) == 4 and cols[0].isdigit():
            phones.append((cols[1], int(cols[2]), int(cols[3])))
    edges = np.array(list(gestures(phones)), dtype=float)
    if not len(edges):
        return key, np.empty((0, 2 + 6 * len(DISTANCE)))
    _, _, warp = aligned_audio(work, refs, key)
    times = edges[:, 2:] / 1000
    mapped = warp(times)
    duration = np.abs(np.diff(times, axis=1))
    target_duration = np.abs(np.diff(mapped, axis=1))
    valid = (target_duration >= np.maximum(.065, .55 * duration)) & (target_duration <= 1.85 * duration)
    # Use the alignment only at the edges. Warping individual samples would
    # force the two gestures to have artificially similar shapes.
    rows = [edges[:, :2]]
    for directory, spans in ((work, times), (refs, mapped)):
        ts, formants = formant_tracks(directory / (key + ".wav"), voice)
        tracks = clean(formants)
        tracks[tracks == 0] = np.nan
        half = .5 * (spans[:, 1:] - spans[:, :1])
        points = spans[:, :1] + np.sign(half) * np.minimum(DISTANCE / 1000, abs(half))
        centre = spans.mean(axis=1, keepdims=True)
        for track in tracks.T:
            contour = np.interp(points, ts, track, left=np.nan, right=np.nan)
            rows.append(contour - np.interp(centre, ts, track))
    return key, np.column_stack(rows)[valid[:, 0]]


def collect(args):
    lines = json.loads((args.refs / "lines.json").read_text(encoding="utf-8-sig"))
    if not isinstance(lines, list) or len(lines) < 5 or any(not isinstance(s, str) or not s.strip() for s in lines):
        raise ValueError("Expected at least five nonempty sentences")
    if len({" ".join(s.casefold().split()) for s in lines}) != len(lines):
        raise ValueError("Use distinct sentences for training and validation")
    jobs = [(args.say, args.refs, args.work, f"{voice}_{i:03}", text)
            for i, text in enumerate(lines) for voice in SPEAKERS
            if training_key(f"{voice}_{i:03}")]
    data = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for n, (key, rows) in enumerate(pool.map(measure, jobs, chunksize=4), 1):
            data[key] = rows
            if n % 200 == 0 or n == len(jobs):
                print(f"Aligned {n}/{len(jobs)} recordings", flush=True)
    return data


def fit(rows):
    """Ratio of effective transition widths, grouped by neighbour and direction.

    Integrate the median departure from the vowel centre over the first
    40 ms. Subtract the residual near the centre, then normalise by the
    displacement at the boundary so vowel brightness cannot set duration.
    For a smoothstep this area is half its width. Shrink sparse estimates
    towards the original timing, particularly word-final glides.
    """
    table = np.full((len(GROUPS), 2, 3), 100, dtype=int)
    for group, side, formant in np.ndindex(table.shape):
        select = (rows[:, 0] == group) & (rows[:, 1] == side)
        curves = rows[select, 2:].reshape(-1, 2, 3, len(DISTANCE))[:, :, formant]
        curves = curves[np.isfinite(curves).all(axis=(1, 2))]
        if len(curves) < 30:
            continue
        delta = np.median(np.abs(curves), axis=0)
        delta -= delta[:, -2:].mean(axis=1, keepdims=True)
        if np.min(delta[:, 0]) < 10:
            continue
        width = 2.5 + 5 * np.clip(delta[:, 1:8] / delta[:, :1], 0, 1).sum(axis=1)
        ratio = np.clip(width[1] / width[0], .8, 1.8)
        table[group, side, formant] = round(100 + 100 * (ratio - 1) * len(curves) / (len(curves) + 100))
    return table


def export(data, work):
    tables = {}
    for speaker in SPEAKERS:
        train = [data[k] for k in data if k.startswith(speaker + "_") and training_key(k)]
        if not any(len(part) for part in train):
            raise ValueError(f"No measurable {speaker} vowel transitions")
        rows = np.vstack(train)
        tables[speaker] = fit(rows).tolist()
        print(speaker, len(train), "recordings,", len(rows), "vowel boundaries")
        for group, pair in zip(GROUPS, tables[speaker]):
            print(group, pair)
    (work / "timing.json").write_text(json.dumps(tables, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("refs", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--say", type=Path, default=E.SAY)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    cache = args.work / "measurements.npz"
    if not args.refit:
        args.work.mkdir(exist_ok=False, parents=True)
        np.savez(cache, **collect(args))
    with np.load(cache) as data:
        export(data, args.work)


if __name__ == "__main__":
    main()
