"""Fit compact monophthong formant trajectories to aligned Qwen3 recordings.

Supply one or more --dataset WORK REFS pairs. WORK is the directory made by
fit_connected.prepare. The output consists of signed int8 Hz in row-major
order [male, female][IY..ER][F1..F3][slope, arch]. Slope is half the change
from 25% to 75%, arch the midpoint departure from the mean of the shoulders.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.fft import rfft
from scipy.ndimage import gaussian_filter1d

PHONES = "IY IH EH AE AA AO UH UW AH AX ER".split()
VOICES = ("male", "female")
RATE = 24000
HOP = 120
WINDOW = np.hanning(1056)
HZ = 20
FREQ = np.arange(80, 4400, HZ)
WIDTH = np.array([220, 300, 310])
POS = np.array([0.25, 0.50, 0.75])


def motion(audio, times, centre):
    """Estimate regional displacement of the smoothed log spectral envelope.

    Linearise translation of the central envelope over each formant region.
    Fit a separate local gain intercept so loudness is not mistaken for motion.
    """
    idx = np.rint(times * RATE).astype(int)
    frames = np.pad(audio, len(WINDOW) // 2)[idx[:, :, None] + np.arange(len(WINDOW))]
    spectrum = np.abs(rfft(frames * WINDOW, RATE // HZ))
    # Suppress harmonic ripple and avoid following the numerical noise floor.
    peak = spectrum.max(axis=-1, keepdims=True)
    db = 20 * np.log10(spectrum / (peak + 1e-10) + 0.00032)
    env = gaussian_filter1d(db, 130 / HZ, axis=-1)[:, :, FREQ // HZ]
    weights = np.exp(-0.5 * ((FREQ - centre[:, :, None]) / WIDTH[:, None]) ** 2)
    weights /= weights.sum(-1, keepdims=True)
    slope = (env[:, 2] - env[:, 0]) * 0.5
    arch = env[:, 1] - 0.5 * (env[:, 0] + env[:, 2])
    # Positive horizontal shift reduces level on the rising side of a peak.
    grad = -np.gradient(env.mean(1), HZ, axis=-1)[:, None, :]
    grad = grad - (grad * weights).sum(-1, keepdims=True)
    power = (weights * grad**2).sum(-1)
    target = np.stack([slope, arch], axis=1)
    change = (grad * weights) @ target.transpose(0, 2, 1)
    return change / (power[:, :, None] + 0.005**2), power


def measure(job):
    work, refs, key, timing = job
    ac = np.fromfile(work / (key + ".ac"), "<f4").reshape(-1, 6)
    if len(ac) != len(timing):
        raise ValueError(f"Invalid control length for {key}")
    spans = []
    for tag, _, on, off in json.loads((work / (key + ".json")).read_text()):
        first, last = round(on * RATE / HOP), round(off * RATE / HOP)
        if tag in PHONES and last - first >= 18:
            spans.append((PHONES.index(tag), first, last))
    if not spans:
        return None
    tag, start, end = np.array(spans).T
    dur = end - start
    idx = start[:, None] + dur[:, None] * POS
    x = np.fromfile(work / (key + ".f32"), "<f4")
    y, rate = sf.read(refs / (key + ".wav"), dtype="float32")
    if rate != RATE or y.ndim != 1 or len(x) != len(timing) * HOP:
        raise ValueError(f"Invalid audio for {key}")
    times = np.interp(idx, np.arange(len(ac)), timing[:, 0])
    speed = np.diff(times) / (0.25 * dur[:, None] * HOP / RATE)
    keep = (speed.min(1) > 0.42) & (speed.max(1) < 2.2)
    keep &= (times[:, 0] > 0.022) & (times[:, 2] < len(y) / RATE - 0.022)
    if not keep.any():
        return None
    tag, idx, dur, times = tag[keep], idx[keep], dur[keep], times[keep]
    centre = ac[idx[:, 1].astype(int), 1:4]
    src, a = motion(x, idx * HOP / RATE, centre)
    ref, b = motion(y, times, centre)
    # Downweight short or weakly resolved formant regions.
    power = np.minimum(a, b)
    confidence = (power / (power + 0.012**2)) * np.clip(
        (dur[:, None] - 14) / 15, 0.2, 1
    )
    voice = VOICES.index(key.split("_")[0])
    return np.column_stack(
        [np.full_like(tag, voice), tag, confidence, (ref - src).reshape(-1, 6)]
    )


def collect(work, refs, pool):
    lines = json.loads((refs / "lines.json").read_text(encoding="utf-8-sig"))
    keys = [f"{g}_{i:03}" for g in VOICES for i in range(len(lines)) if i % 5 != 4]
    with np.load(work / "sequences.npz") as z:
        if not np.array_equal(z["keys"], keys):
            raise ValueError(f"Recording split mismatch for {work}")
        lengths, timing = z["lengths"], z["timing"]
        if (
            lengths.shape != (len(keys),)
            or np.any(lengths < 1)
            or timing.shape != (sum(lengths), 2)
            or not np.isfinite(timing).all()
        ):
            raise ValueError(f"Invalid timing for {work}")
        maps = np.split(timing, np.cumsum(lengths)[:-1])
    jobs = [(work, refs, key, timing) for key, timing in zip(keys, maps)]
    rows = [r for r in pool.map(measure, jobs, chunksize=16) if r is not None]
    if not rows:
        raise ValueError(f"No aligned monophthongs for {work}")
    print(
        f"{work}: {len(keys)} training utterances, {sum(map(len, rows))} vowels",
        flush=True,
    )
    return np.vstack(rows)


def fit(rows, *, verbose=False):
    result = np.zeros((2, len(PHONES), 3, 2))
    for voice, name in enumerate(VOICES):
        for ph, tag in enumerate(PHONES):
            group = rows[(rows[:, 0] == voice) & (rows[:, 1] == ph)]
            if not len(group):
                continue
            weights = group[:, 2:5, None]
            residual = group[:, 5:].reshape(-1, 3, 2)
            # Robust regression, with shrinkage to a neutral trajectory when rare.
            estimate = np.zeros((3, 2))
            for _ in range(8):
                error = np.abs(residual - estimate) / np.array([65, 95, 105])[:, None]
                w = weights / np.maximum(error, 1)
                estimate = (w * residual).sum(0) / (w.sum(0) + 4)
            result[voice, ph] = estimate
            if verbose:
                print(name, tag, len(group), np.rint(estimate).astype(int).ravel())
    return np.rint(result).clip(-127, 127).astype("i1").tobytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, nargs=2, action="append", required=True)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        rows = np.vstack([collect(work, refs, pool) for work, refs in args.dataset])
    if not np.isfinite(rows).all():
        raise ValueError("Nonfinite motion estimate")
    args.output.write_bytes(fit(rows, verbose=True))


if __name__ == "__main__":
    main()
