"""Continue the 880-byte sustain controller using aligned, held vowels.

Prepare each corpus with fit_connected.py using the engine containing the
starting sustain.bin. References and renders are measured separately, so
alignment changes the sample locations without changing the pitch.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from fit_delivery import measure_corpus
from fit_sustain import HIDDEN, INPUTS, OUTPUTS, controls
from fit_tract_filter import encode

# Observe the middle 60% of the vowel. The onsets and releases often include
# adjacent consonants, whose pitch is unreliable.
POSITIONS = np.linspace(0.20, 0.80, 11)


def collect(work, measurements):
    with np.load(work / "sequences.npz") as data:
        lengths, keys = data["lengths"], data["keys"]
    if measurements.shape != (sum(lengths), 9) or len(lengths) != len(keys):
        raise ValueError("Mismatched vowel measurements")
    rows = []
    pos = 0
    for key, length in zip(keys, lengths):
        ac = np.fromfile(work / (key + ".ac"), "<f4").reshape(-1, 6)
        vowels = json.loads((work / (key + ".json")).read_text())
        signal = measurements[pos : pos + length]
        pos += length
        if len(ac) != length:
            raise ValueError(f"Invalid frame count for {key}")
        for i, (_, stress, on, off) in enumerate(vowels):
            start, end = round(on * 200), round(off * 200)
            n = end - start
            if n < 22:
                continue
            indices = start + np.floor(n * POSITIONS).astype(int)
            samples = signal[indices]
            if samples[:, [0, 4]].min() < 0.60 or samples[:, 6].min() < -22:
                continue
            if np.ptp(samples[:, [1, 5]], axis=0).max() > 9:
                continue
            if not 0.48 < np.median(samples[:, 8]) < 2.1:
                continue
            x = controls(ac, start, end, key.startswith("female"), stress, i == len(vowels) - 1)
            accent = 12 * np.log2(ac[indices, 0] / ac[start + n // 2, 0])
            rows.append(np.r_[x, accent, samples[:, 1:4].ravel(), samples[:, 5:8].ravel()])
    if not rows:
        raise ValueError("No aligned sustained vowels")
    return np.asarray(rows, dtype=np.float32)


def resume(blob):
    import torch
    from torch import nn

    net = nn.Sequential(nn.Linear(INPUTS, HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, OUTPUTS))
    pos = 0
    with torch.no_grad():
        for layer in (net[0], net[2]):
            n = layer.out_features
            q = np.frombuffer(blob, "i1", layer.weight.numel(), pos).reshape(n, -1)
            pos += q.nbytes
            scale, bias = np.frombuffer(blob, "<f4", 2 * n, pos).reshape(2, n)
            pos += 8 * n
            layer.weight.copy_(torch.from_numpy(q * scale[:, None]))
            layer.bias.copy_(torch.from_numpy(bias.copy()))
    if pos != len(blob):
        raise ValueError("Unexpected sustain controller size")
    return net


def shape(x, v, accent):
    """Approximate the change in pitch, level and spectral tilt in sustain.rs."""
    import torch

    phase = x.new_tensor(POSITIONS * 2 - 1)
    t = torch.pi * phase
    edge = ((1 - phase.abs()) * 2.1).clamp_max(1)
    strength = (x[:, 1:2] + 13 / 16).clamp(0, 1)
    mix = edge.square() * (3 - 2 * edge) * strength
    gain = torch.where(x[:, :1] > 0, 0.48, 0.65)
    slope = (0.5 * t).sin()
    arch = t.cos()
    a, b, c, d, e, f, g, _ = v.split(1, dim=1)
    pitch = gain * (2 * a * (slope + 0.24 * t.sin()) + b * arch + c * (2 * t).sin() + 0.86 * accent)
    pressure = 0.16 * (3 * d * slope + 2 * e * arch)
    tilt = 0.55 * (4 * f * slope + 3 * g * arch) - 0.48 * pressure
    return torch.stack(
        [pitch.clamp(-2, 2), pressure.clamp(-3.5, 3.5), tilt.clamp(-3.5, 3.5)], 2
    ) * mix.unsqueeze(2)


def motion_loss(prediction, teacher, groups):
    """Match shape per vowel and amount of movement across related vowels."""
    import torch

    def describe(z):
        # Constant offsets reflect the speaker and recording gain. Leave them alone.
        centred = z - z.mean(1, keepdim=True)
        change = z[:, 3:] - z[:, :-3]
        return torch.cat([centred, change], dim=1)

    a, b = describe(prediction), describe(teacher)
    paired = ((a - b).square() + 0.08).sqrt().mean()
    # Minimising the paired error alone averages rises and falls together.
    # Also compare the average absolute movement, separately by voice,
    # stress and whether this is the last vowel.
    w = groups.T / groups.sum(0).clamp_min(1).unsqueeze(1)
    motion = w @ (a.abs() - b.abs()).mean(1)
    return paired, motion.abs().mean()


def input_update(blob, updated):
    """Keep the existing actuator calibration and update the input projection only."""
    end = (INPUTS + 4) * HIDDEN
    if len(blob) != len(updated) or len(blob) != (INPUTS + 8) * HIDDEN + (HIDDEN + 8) * OUTPUTS:
        raise ValueError("Unexpected sustain controller size")
    return updated[:end] + blob[end:]


def blend(blob, fitted, fraction):
    """Interpolate in parameter space before quantizing each row again."""
    import torch

    if not 0 < fraction <= 1:
        raise ValueError("Use a fraction in (0, 1]")
    if fraction == 1:
        return fitted
    net = resume(blob)
    with torch.no_grad():
        for old, new in zip(net.parameters(), resume(fitted).parameters()):
            old.lerp_(new, fraction)
    return encode(net)


def train(rows, blob, epochs=55, movement=0.27, input_only=True, update=1.0):
    import torch

    torch.set_num_threads(2)
    torch.manual_seed(4117)
    net = resume(blob)
    if not np.isfinite(rows).all():
        raise ValueError("Nonfinite vowel measurements")
    x, accent, src, ref = torch.from_numpy(rows).split(
        (INPUTS, len(POSITIONS), 3 * len(POSITIONS), 3 * len(POSITIONS)), 1
    )
    old = net(x).detach()
    initial = shape(x, old, accent)
    unit = x.new_tensor([1.3, 2.6, 3.6])
    source = src.reshape(len(x), -1, 3) - initial
    target = ref.reshape(len(x), -1, 3) / unit
    mask = (x[:, [0, 2, 3]] > 0).long()
    groups = torch.nn.functional.one_hot(mask @ torch.tensor([4, 2, 1]), 8).float()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0001)
    for epoch in range(epochs):
        for j in torch.randperm(len(x)).split(768):
            v = net(x[j])
            pred = (source[j] + shape(x[j], v, accent[j])) / unit
            paired, motion = motion_loss(pred, target[j], groups[j])
            prior = (v - old[j]).square().mean()
            loss = paired + movement * motion + 0.043 * prior
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
    with torch.no_grad():
        if not torch.isfinite(net(x)).all():
            raise ValueError("Unstable fit")
        raw = encode(net)
        result = blend(blob, raw, update)
        if input_only:
            result = input_update(blob, result)
        v = resume(result)(x)
        if not torch.isfinite(v).all():
            raise ValueError("Unstable fit")
        for label, out in [("before", old), ("after", v)]:
            pred = (source + shape(x, out, accent)) / unit
            scores = motion_loss(pred, target, groups)
            print(
                len(x), label, "paired and movement losses", *[round(s.item(), 5) for s in scores]
            )
        print("RMS change", (v - old).square().mean(0).sqrt().numpy().round(3))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--pair", action="append", nargs=2, type=Path, required=True, metavar=("WORK", "REFS")
    )
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=55)
    parser.add_argument("--movement", type=float, default=0.27)
    parser.add_argument(
        "--update", type=float, default=1.0, help="Fraction of the fitted change to export"
    )
    parser.add_argument(
        "--all-layers", action="store_true", help="Also update biases and the output projection"
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.workers < 1 or args.movement < 0:
        parser.error("Use positive epochs and workers and nonnegative movement weight")
    if not 0 < args.update <= 1:
        parser.error("Use 0 < update <= 1")
    rows = [collect(work, measure_corpus(work, refs, args.workers)) for work, refs in args.pair]
    args.output.write_bytes(
        train(
            np.vstack(rows),
            args.source.read_bytes(),
            args.epochs,
            args.movement,
            not args.all_layers,
            args.update,
        )
    )


if __name__ == "__main__":
    main()
