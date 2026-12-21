"""Fit the periodic closure and air controls against aligned Qwen3-TTS recordings.

Use --pair WORK REFS for each collection prepared with prepare_characters.py,
the complete v5 or v6 overlay, and the previous physical renderer.
"""

import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np
from scipy.fft import rfft
from scipy.ndimage import map_coordinates, median_filter
from scipy.signal import butter, sosfiltfilt

from fit_drive import pack
from fit_fold_context import (
    HOP,
    RATE,
    aligned_frames,
    collect,
    colour,
    harmonic_levels,
    windows,
)

BANDS = ((1500, 3500), (3500, 5500), (5500, 8000))
PITCH_FILTER = butter(4, 2000, fs=RATE, output="sos")
# H1-H4, three peak levels and three between-harmonic levels, all in dB.
SCALE = np.array([5, 6, 8, 8, 7, 9, 9, 7, 9, 9])
WIDTHS = (88, 32, 24, 10)
SIZE = sum((n + 8) * m for n, m in zip(WIDTHS, WIDTHS[1:]))


def cycle_windows(audio, samples, female):
    """Follow pitch glides before measuring noise between harmonics.

    Estimate phase on a uniform grid in each recording independently.
    Alignment can skip or repeat teacher timestamps, so integrate the
    pitch *before* looking up the requested measurement centres.
    """
    grid = np.arange(0, len(audio), HOP)
    # A strong upper partial can pull the autocorrelation peak away
    # from the fundamental. Only filter the pitch analysis signal.
    _, hz, confidence, level = windows(sosfiltfilt(PITCH_FILTER, audio), grid, female)
    hz = median_filter(hz, size=3, mode="nearest")
    phase = np.r_[0, np.cumsum((hz[1:] + hz[:-1]) * (0.5 * HOP / RATE))]
    # Four periods put the harmonics four bins apart. At the tracker's
    # minimum 65 Hz, 256 samples per period still cover the 8 kHz band.
    centres = np.interp(samples, grid, phase)
    at = centres[:, None] + np.arange(-512, 512) / 256
    positions = np.interp(at, phase, grid)
    frames = map_coordinates(audio, [positions], order=3, mode="reflect")
    return (
        frames * np.hanning(1025)[:-1],
        *(np.interp(samples, grid, v) for v in (hz, confidence, level)),
    )


def cycle_colour(frames, hz, confidence, level):
    power = abs(rfft(frames)) ** 2
    k = np.arange(1, 125)
    peaks = power[:, 4 * k]
    valleys = (power[:, 4 * k - 2] + power[:, 4 * k + 2]) / 2
    return harmonic_levels(hz[:, None] * k, peaks, valleys, level, confidence, BANDS)


def texture(track, cycles=False):
    # Remove absolute gain and measure each speaker at their own pitch.
    v = cycle_colour(*track) if cycles else colour(*track, ranges=BANDS)
    peaks = v[:, 8:11]
    floor = peaks + v[:, 11:14]
    return np.column_stack([v[:, :4], peaks, floor])


def extract(job, cycles=False):
    pair = aligned_frames(job, cycle_windows if cycles else windows)
    if pair is None:
        return None
    student, teacher, good, inputs, held, links = pair
    changes = (texture(teacher, cycles) - texture(student, cycles))[good] / SCALE
    return np.column_stack([inputs, changes.clip(-2, 2), held, *links]).astype("f")


def dataset(pairs, workers, cycles=False):
    seen = set()
    sets = []
    for work, refs in pairs:
        for text in json.loads((refs / "lines.json").read_text(encoding="utf8")):
            key = " ".join(text.lower().split())
            if key in seen:
                raise ValueError("Duplicate prompt across collections")
            seen.add(key)
        sets.append(
            collect(
                work,
                refs,
                workers,
                extractor=partial(extract, cycles=cycles),
                outputs=10,
            )
        )
    return np.vstack(sets)


def train(data, output, epochs=22, device="cpu"):
    import torch
    from torch import nn
    from torch.nn import functional as F

    if epochs <= 0 or not len(data):
        raise ValueError("Need voiced data and a positive epoch count")
    torch.manual_seed(5819)
    model = nn.Sequential(
        nn.Linear(88, 32), nn.Tanh(), nn.Linear(32, 24), nn.Tanh(), nn.Linear(24, 10)
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0036)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00018)
    x, y, held, short, long = torch.tensor(data, device=device).split(
        [88, 10, 1, 1, 1], 1
    )
    scale = torch.tensor(SCALE, device=device, dtype=x.dtype)[None]
    for epoch in range(epochs):
        lag = 1 if epoch % 2 == 0 else 5
        mask = short if lag == 1 else long
        for ids in torch.randperm(len(data), device=device).split(3072):
            previous = (ids - lag * mask[ids, 0].long()).clamp_min(0)
            ix = torch.cat((ids, previous))
            noise = 0.018 * torch.randn_like(x[ids])
            error = model(x[ix] + noise.repeat(2, 1)) - y[ix]
            weight = 1 + 0.75 * held[ix]

            def penalty(e):
                return F.smooth_l1_loss(
                    e, torch.zeros_like(e), beta=0.56, reduction="none"
                )

            # Match both total colour and contrast. An airy voice and a dark
            # voice can have the same harmonic peaks with different floors.
            db = error * scale
            contrast = db[:, 4:7] - db[:, 7:10]
            loss = (weight * penalty(error)).mean()
            loss += 0.44 * (weight * penalty(contrast / 6.0)).mean()
            # A pair shares its perturbation and cannot cross a phone edge.
            a, b = torch.cat([error, contrast / 6.0], dim=1).chunk(2)
            loss += 0.26 * (mask[ids] * penalty(a - b)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
        schedule.step()
        if epoch in (0, epochs - 1):
            print("epoch", epoch + 1, "batch loss", round(loss.item(), 5), flush=True)
    blob = pack(model, expected_size=SIZE)
    output.write_bytes(blob)
    print(
        len(data), "voiced frames,", int(held.sum()), "sustained,", len(blob), "bytes"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pair", nargs=2, type=Path, action="append", required=True)
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--cycles", action="store_true", help="Measure four pitch periods per frame"
    )
    args = parser.parse_args()
    train(
        dataset(args.pair, args.workers, args.cycles),
        args.output,
        args.epochs,
        args.device,
    )


if __name__ == "__main__":
    main()
