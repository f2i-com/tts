"""Fit the compact duration predictor to stress and rhythm in paired speech.

Use the reference layout and dev-hooks exporter from fit_prosody.py. Only
the existing fp16 duration weights and bias are changed.
"""
from __future__ import annotations

import argparse
import os
import re
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numpy as np

import fit_prosody as F


# Calibrated on paired conversational readings.
STRESS = .39
RATE = .62
RIDGE = .01


class Cadence(NamedTuple):
    duration: np.ndarray
    stress: np.ndarray
    target: np.ndarray
    weight: np.ndarray
    intervals: np.ndarray
    spacing: np.ndarray
    differences: np.ndarray
    changes: np.ndarray


def stress_labels(phones, arpabet):
    stress = np.full(len(phones), -1, dtype=np.int8)
    vowels = (phones > 0) & (phones <= 16)
    labels = re.findall(r"[A-Z]+([012])", arpabet)
    if len(labels) != vowels.sum():
        raise ValueError("Pronunciation and duration features disagree on vowel count")
    stress[vowels] = np.asarray(labels, dtype=np.int8)
    return stress


def rhythm(phones, times, mapped, hidden):
    spans = list(F.vowel_spans(phones, times, mapped, hidden))
    if len(spans) < 2:
        # A single interval only tells us how fast the speaker talked.
        empty = np.empty((0, hidden.shape[1] + 1))
        return empty, np.empty(0), empty, np.empty(0)
    left, right, rows, goals = map(np.asarray, zip(*spans))
    # Compare neighbours only when they share a vowel. This also excludes
    # intervals separated by silence or an unreliable alignment.
    adjacent = right[:-1] == left[1:]
    differences = np.diff(rows, axis=0)[adjacent]
    changes = np.diff(goals)[adjacent].clip(-.48, .48)
    rows -= rows.mean(axis=0)
    spacing = (goals - np.median(goals)).clip(-.35, .35)
    return rows, spacing, differences, changes


def measure(job):
    work, refs, key = job
    with np.load(work / (key + ".npz")) as item:
        phones = item["phones"]
        times = item["times"] - F.HOP / 2
        hidden = item["hidden"][0]
        labels = stress_labels(phones, str(item["arpabet"]))
    _, _, map_time = F.aligned_audio(work, refs, key)
    duration = np.diff(times, axis=1).ravel()
    reference = np.diff(map_time(times), axis=1).ravel()
    speech = phones != 0
    reliable = speech & (reference >= .015) & (reference > .45 * duration) & (reference < 2.25 * duration)
    if not reliable.any():
        raise ValueError(f"Could not align {key}")
    # Normalise each take before converting back to log(1 + hops).
    rate = np.median(np.log(reference[reliable] / duration[reliable]))
    target = np.zeros(len(phones))
    target[reliable] = np.log((reference[reliable] * np.exp(-rate) + F.HOP)
                              / (duration[reliable] + F.HOP)).clip(-.38, .38)
    weight = np.where(reliable, np.minimum(duration / .055, 1.), np.where(speech, .15, 5.))
    # Consonant boundaries are less reliable than vowel centres. Anchor
    # those predictions to the original while still fitting whole syllables.
    target[phones > 16] = 0.
    weight[phones > 16] += 6.
    return Cadence(duration, labels, target, weight,
                   *rhythm(phones, times, map_time(times.mean(axis=1)), hidden))


def solve(x, phones, female, data):
    """Constrain each voice's overall pace and primary vs weak vowel duration."""
    d = data.duration
    design = np.vstack((x, data.intervals, data.differences))
    targets = np.concatenate((data.target, data.spacing, data.changes))
    weights = np.concatenate((data.weight, np.full(len(data.spacing), 2.), np.ones(len(data.changes))))
    xtw = design.T * weights
    gram = xtw @ design + RIDGE * weights.sum() * np.eye(x.shape[1])
    delta = np.linalg.solve(gram, xtw @ targets) * RATE

    constraints, goals = [], []
    # Convert changes in predicted log(1 + hops) to relative changes in time.
    relative = (d + F.HOP) / np.maximum(.01, d)
    for voice in F.SPEAKERS:
        use = (female == (voice == "female")) & (phones != 0)
        if not use.any():
            raise ValueError(f"Missing speech for {voice}")
        constraints.append((d[use] + F.HOP) @ x[use] / d[use].sum())
        goals.append(0.)
        # Transfer part of the reference stress correction. Secondary stress
        # still contributes to the interval fit, outside this constraint.
        contrast = np.zeros(len(d))
        for label, sign in ((1, 1.), (0, -1.)):
            mask = use & (data.stress == label) & (data.weight > .35)
            if not mask.any():
                raise ValueError(f"Need both primary and unstressed vowels for {voice}")
            contrast[mask] = sign * relative[mask] / mask.sum()
        constraints.append(contrast @ x)
        goals.append(STRESS * (contrast @ data.target))

    # Project the regularised least-squares solution onto the constraints.
    c = np.array(constraints)
    z = np.linalg.solve(gram, c.T)
    return delta - z @ np.linalg.lstsq(c @ z, c @ delta - goals, rcond=None)[0]


def fit(base, work, keys, pairs):
    train = [key for key in keys if F.training_key(key)]
    if not train or len(train) == len(keys) or len(pairs) != len(keys):
        raise ValueError("Need aligned training and validation recordings")
    hidden, _, female, offsets, phones = F.examples(work, train)
    x = np.column_stack((hidden[0], np.ones(len(phones))))
    selected = [pair for key, pair in zip(keys, pairs) if F.training_key(key)]
    data = Cadence(*(np.concatenate(column) for column in zip(*selected)))
    delta = solve(x, phones, female, data)

    result = bytearray(base)
    matrix, bias = F.layer(result, offsets[0], 1, hidden.shape[-1])
    original = np.r_[matrix[0], bias].astype(float)
    updated = (original + delta).astype("<f2")
    if not np.isfinite(updated).all():
        raise ValueError("Non-finite duration update")
    matrix[0], bias[0] = updated[:-1], updated[-1]

    for voice in F.SPEAKERS:
        held = [p for k, p in zip(keys, pairs) if not F.training_key(k) and k.startswith(voice + "_")]
        rows = np.concatenate([p.intervals for p in held])
        y = np.concatenate([p.spacing for p in held])
        if len(y):
            prediction = rows @ (updated - original)
            print(f"{voice} held-out linearised log spacing MAE "
                  f"{np.mean(abs(y)):.5f} -> {np.mean(abs(y - prediction)):.5f}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.workers < 1 or args.output.exists():
        parser.error("Choose a positive worker count and an unused output path")
    base = args.base.read_bytes()
    if base[:4] != b"TTSN" or int.from_bytes(base[4:8], "little") not in (3, 4):
        parser.error("Expected a compact TTSN v3 or v4 base model")
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp) / "features"
        keys = F.collect(args.base.resolve(), args.references, work, args.workers)
        print(f"Aligning {len(keys)} reference recordings", flush=True)
        with ProcessPoolExecutor(args.workers) as pool:
            pairs = list(pool.map(measure, [(work, args.references, k) for k in keys], chunksize=3))
        result = fit(base, work, keys, pairs)
    with args.output.open("xb") as output:
        output.write(result)
    print(f"Wrote {len(result):,} bytes to {args.output}")


if __name__ == "__main__":
    main()
