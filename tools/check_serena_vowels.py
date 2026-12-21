"""Measure timing, pitch and spectral shape on longer readings.

Run after npm run build:wasm. Use --wasm and --profiles for a frozen build.
This is an acoustic comparison only. It cannot measure listener preference.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from fit_tract_filter import RATE, ROOT
from fit_vowel_gesture import VOWELS, paired_renders

HZ = np.fft.rfftfreq(1024, 1 / RATE)
CENTRES = np.geomspace(110, 6800, 21)
BANK = np.exp(-0.5 * ((HZ[:, None] - CENTRES) / np.maximum(165, 0.105 * CENTRES)) ** 2)
BANK /= BANK.sum(axis=0)


def measure(audio, times, *, pitch=False):
    index = np.rint(times.reshape(-1, 1) * 120).astype(int) + np.arange(-432, 432)
    x = np.take(audio / audio.std(), index, mode="clip") * np.hanning(864)
    power = abs(np.fft.rfft(x, n=1024)) ** 2
    level = power.sum(axis=1, keepdims=True)
    db = 10 * np.log10(level + 1e-9)
    shape = 10 * np.log10((power @ BANK) / (level + 1e-9) + 1e-10)
    if not pitch:
        return np.column_stack([db, shape]).reshape(*times.shape, -1)
    # Estimate F0 from the actual waveform. Correct autocorrelation for
    # taper loss and reject frames without a clear periodic peak.
    ac = np.fft.irfft(power)
    lags = np.arange(72, 198)
    corr = ac[:, lags] / (ac[:, :1] + 1e-7) * np.exp(0.000009 * lags**2)
    st = 12 * np.log2(120 / lags[corr.argmax(axis=1)])
    st[corr.max(axis=1) <= 0.45] = np.nan
    return np.column_stack([db, st, shape]).reshape(*times.shape, -1)


def matched(previous, current):
    """Keep exactly the same vowels and valid pitch samples across builds."""
    positions = np.linspace(0.15, 0.85, 8)
    durations, rows = [], []
    for (old, _), (new, neural) in zip(previous, current, strict=True):
        takes = (old, new, neural)
        points = []
        for group in zip(*(phones for phones, _ in takes), strict=True):
            if len({name for name, _, _ in group}) != 1:
                raise ValueError("Different pronunciations")
            if group[0][0] not in VOWELS:
                continue
            length = np.array([b - a for _, a, b in group])
            durations.append(length * 5)
            if np.all(length >= [24, 24, 15]):
                points.append([a + (b - a) * positions for _, a, b in group])
        if points:
            times = np.array(points).transpose(1, 0, 2)
            times[2] -= 3
            rows.append(
                np.stack(
                    [
                        measure(audio, t, pitch=True)
                        for (_, audio), t in zip(takes, times)
                    ]
                )
            )
    if not rows:
        raise ValueError("No matched long vowels")
    timing = np.array(durations)
    data = np.concatenate(rows, axis=1)
    valid = np.isfinite(data[:, :, :, 1]).all(0)
    if not valid.any():
        raise ValueError("No shared voiced pitch samples")
    errors = abs(data[:2] - data[2])
    ms = np.mean(abs(timing[:, :2] - timing[:, 2:]), axis=0)
    st = errors[:, :, :, 1][:, valid].mean(axis=1)
    db = errors[:, :, :, 2:].mean(axis=(1, 2, 3))
    return len(durations), data.shape[1], ms, st, db


def joined(previous, current):
    """Compare the same uninterrupted word joins in all three recordings."""
    lengths, rows = [], []
    for (old, _), (new, neural) in zip(previous, current, strict=True):
        takes = (old, new, neural)
        words = [plan["words"] for plan, _ in takes]
        if any([w[0] for w in take] != [w[0] for w in words[0]] for take in words[1:]):
            raise ValueError("Different word sequences")
        if not words[0]:
            continue
        starts, ends = np.array([[(s, e) for _, s, e in take] for take in words]).T
        lengths.extend(5 * (ends - starts))
        shared = (ends[:-1] == starts[1:]).all(axis=1)
        if not shared.any():
            continue
        # Sample every 10 ms from 45 ms before to 45 ms after the join.
        # The neural waveform leads its timing labels by three 5 ms frames.
        centres = ends[:-1][shared].T - np.array([[0], [0], [3]])
        times = centres[:, :, None] + np.arange(-9, 10, 2)
        rows.append(np.stack([measure(y, t) for (_, y), t in zip(takes, times)]))
    if not rows:
        raise ValueError("No shared uninterrupted word boundaries")
    data = np.concatenate(rows, axis=1)
    delta = data[:2] - data[2]
    level = delta[..., 0]
    level -= level.mean(axis=-1, keepdims=True)
    timing = np.asarray(lengths)
    ms = np.mean(abs(timing[:, :2] - timing[:, 2:]), axis=0)
    return (
        len(lengths),
        data.shape[1],
        ms,
        abs(level).mean(axis=(1, 2)),
        abs(delta[..., 1:]).mean(axis=(1, 2, 3)),
    )


def compare(pairs):
    rows = []
    positions = np.linspace(0.15, 0.85, 8)
    for (phones, x), (ref, y) in pairs:
        if [v[0] for v in phones] != [v[0] for v in ref]:
            raise ValueError(
                "The neural and physical voices must agree on pronunciation"
            )
        # A 120 ms physical vowel with 75 ms or more of corresponding
        # neural speech. The reference envelope leads its labels by 15 ms.
        points = [
            (a + (b - a) * positions, c + (d - c) * positions - 3)
            for (v, a, b), (_, c, d) in zip(phones, ref)
            if v in VOWELS and b - a >= 24 and d - c >= 15
        ]
        if points:
            u, w = np.array(points).transpose(1, 0, 2)
            rows.append(np.stack([measure(x, u), measure(y, w)]))
    if not rows:
        raise ValueError("No eligible vowel pairs")
    data = np.concatenate(rows, axis=1)
    spectra = data[:, :, :, 1:]
    levels = data[:, :, :, 0]
    drop = levels[:, :, :2].mean(2) - levels[:, :, -2:].mean(2)
    return data.shape[1], np.mean(abs(spectra[0] - spectra[1])), np.median(drop, axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wasm", type=Path, default=ROOT / "pkg/tts.wasm")
    parser.add_argument("--profiles", type=Path, default=ROOT / "profiles")
    parser.add_argument("--teacher", type=Path, default=ROOT / "overlays/neural.ttsn")
    parser.add_argument("--before", type=Path, help="Compare with a previous SDK build")
    parser.add_argument("--before-profiles", type=Path)
    parser.add_argument(
        "--joins", action="store_true", help="Compare word joins instead of vowels"
    )
    parser.add_argument(
        "--prompts", type=Path, default=ROOT / "tests/serena_sentences.json"
    )
    args = parser.parse_args()
    if args.joins and not args.before:
        parser.error("--joins needs --before for paired measurements")
    lines = json.loads(args.prompts.read_text(encoding="utf8"))
    if args.before:
        previous = paired_renders(
            lines,
            args.before,
            args.before_profiles or args.profiles,
            args.teacher,
            with_words=args.joins,
        )
        current = paired_renders(
            lines, args.wasm, args.profiles, args.teacher, with_words=args.joins
        )
        if args.joins:
            n, count, ms, level, db = joined(previous, current)
            print(f"{n} words, {count} shared uninterrupted joins")
            for label, values in (
                ("Word duration MAE (ms)", ms),
                ("Join level contour MAE (dB)", level),
                ("Join spectral MAE (dB)", db),
            ):
                print(f"{label}  {values[0]:.3f} -> {values[1]:.3f}")
            return
        n, long, ms, st, db = matched(previous, current)
        print(f"{n} vowels, including {long} long vowels shared by both builds")
        for label, values in (
            ("Duration MAE (ms)", ms),
            ("Long vowel F0 MAE (st)", st),
            ("Spectral MAE (dB)", db),
        ):
            print(f"{label}  {values[0]:.3f} -> {values[1]:.3f}")
        return
    count, mae, (tract, neural) = compare(
        paired_renders(lines, args.wasm, args.profiles, args.teacher)
    )
    print(
        f"{count} vowels in {len(lines)} readings, mean spectral difference {mae:.3f} dB"
    )
    print(
        f"Median level drop {tract:.3f} dB in the tract, {neural:.3f} dB in the neural reference"
    )


if __name__ == "__main__":
    main()
