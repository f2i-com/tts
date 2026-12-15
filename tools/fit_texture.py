"""Fit the periodic closure and air controls against aligned Qwen3-TTS recordings.

Use --pair WORK REFS for each collection prepared with prepare_characters.py,
the complete v5 overlay, and the previous physical renderer.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from fit_drive import pack
from fit_fold_context import aligned_frames, collect, colour

BANDS = ((1500, 3500), (3500, 5500), (5500, 8000))
# H1-H4, three peak levels and three between-harmonic levels, all in dB.
SCALE = np.array([5, 6, 8, 8, 7, 9, 9, 7, 9, 9])
WIDTHS = (88, 32, 24, 10)
SIZE = sum((n + 8) * m for n, m in zip(WIDTHS, WIDTHS[1:]))


def texture(track):
    # Remove absolute gain and measure each speaker at their own pitch.
    v = colour(*track, ranges=BANDS)
    peaks = v[:, 8:11]
    floor = peaks + v[:, 11:14]
    return np.column_stack([v[:, :4], peaks, floor])


def extract(job):
    pair = aligned_frames(job)
    if pair is None:
        return None
    student, teacher, good, inputs, held, links = pair
    changes = (texture(teacher) - texture(student))[good] / SCALE
    return np.column_stack([inputs, changes.clip(-2, 2), held, *links]).astype("f")


def dataset(pairs, workers):
    seen = set()
    sets = []
    for work, refs in pairs:
        for text in json.loads((refs / "lines.json").read_text(encoding="utf8")):
            key = " ".join(text.lower().split())
            if key in seen:
                raise ValueError("Duplicate prompt across collections")
            seen.add(key)
        sets.append(collect(work, refs, workers, extractor=extract, outputs=10))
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
    args = parser.parse_args()
    train(dataset(args.pair, args.workers), args.output, args.epochs, args.device)


if __name__ == "__main__":
    main()
