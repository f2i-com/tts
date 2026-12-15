"""Fit the shared, pre-synthesis syllable controller to paired Qwen3-TTS speech."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

import fit_excitation as pulse
from fit_sustain import controls
from fit_tract_overlay import HOP, SR
from fit_tract_filter import encode


def measure(job):
    work, refs, key, timing = job
    x = np.fromfile(work / (key + ".f32"), "<f4")
    y, sr = sf.read(refs / (key + ".wav"), dtype="float32")
    if sr != SR or y.ndim != 1 or len(x) != len(timing) * HOP:
        raise ValueError(f"Invalid pair {key}")

    def trajectory(audio):
        z = pulse.analyse(audio, key.split("_")[0])
        return np.column_stack(
            [
                z[:, 0],
                z[:, 1] * (12 / np.log(2)),
                z[:, 2] * (20 / np.log(10)),
                (z[:, 8] - z[:, 9]) * (20 / np.log(10)),
            ]
        )

    ref = trajectory(y)
    mapped = [np.interp(timing[:, 0], np.arange(len(ref)) * HOP / SR, a) for a in ref.T]
    return np.column_stack([trajectory(x)[:-1], *mapped, timing[:, 1]]).astype("f4")


def measure_corpus(work, refs, workers):
    keys = [f"{g}_{i:03}" for g, i in pulse.recordings(refs)]
    with np.load(work / "sequences.npz") as data:
        if not np.array_equal(data["keys"], keys):
            raise ValueError("Mismatched recording split")
        maps = np.split(data["timing"], np.cumsum(data["lengths"])[:-1])
    jobs = [(work, refs, k, t) for k, t in zip(keys, maps)]
    with ProcessPoolExecutor(workers) as pool:
        signals = list(pool.map(measure, jobs, chunksize=4))
    print(f"Measured {len(signals)} utterances from {refs}", flush=True)
    return np.vstack(signals)


INPUTS, HIDDEN, OUTPUTS = 26, 32, 8
SCALE = np.array([3.0, 1.6, 0.9, 4.0, 2.4, 2.0, 5.0, 3.0], dtype=np.float32)
# Compare the centre and two sides of the vowel. Use medians over a few
# frames to reduce pitch-tracker errors around stops and onsets.
POSITIONS = np.array([0.18, 0.23, 0.28, 0.45, 0.50, 0.55, 0.72, 0.77, 0.82])


def features(ac, vowels, index, female):
    a, b, stress = vowels[index]
    values = controls(ac, a, b, female, stress, index == len(vowels) - 1)
    nearby = []
    for step in [-1, 1]:
        k = index + step
        gap = 100
        if 0 <= k < len(vowels):
            c, d, s = vowels[k]
            gap = a - d if step < 0 else c - b
        if gap > 40:
            nearby.extend([0.0, 2.0, 0.0, 0.0])
        else:
            delta = 12 * np.log2(ac[(c + d) // 2, 0] / ac[(a + b) // 2, 0])
            nearby.extend([delta / 5, (gap - 10) / 15, (d - c - 20) / 12, 2 * s - 1])
    return np.r_[values, np.clip(nearby, -2, 2)]


def collect(work, signals):
    with np.load(work / "sequences.npz") as data:
        keys, lengths = data["keys"], data["lengths"]
    if signals.shape != (sum(lengths), 9):
        raise ValueError("Inconsistent excitation measurements")
    out = []
    pos = 0
    for key, n in zip(keys, lengths):
        ac = np.fromfile(work / (key + ".ac"), "<f4").reshape(-1, 6)
        vowels = [
            (round(on * 200), round(off * 200), stress)
            for _, stress, on, off in json.loads((work / (key + ".json")).read_text())
        ]
        z = signals[pos : pos + n]
        pos += n
        if not vowels:
            continue
        anchors, corrections, confidence = [], [], []
        for i, (a, b, stress) in enumerate(vowels):
            if b - a < 9:
                continue
            samples = z[a + np.floor(POSITIONS * (b - a)).astype(int)]
            left, mid, right = np.median(samples.reshape(3, 3, 9), axis=1)
            if min(left[0], left[4], mid[0], mid[4], right[0], right[4]) < 0.54:
                continue
            if np.max(np.ptp(samples[:, [1, 5]], axis=0)) > 9 or not 0.38 < mid[8] < 2.4:
                continue
            anchors.append(features(ac, vowels, i, key.startswith("female")))
            delta = np.stack([left, mid, right])[:, 5:8] - np.stack([left, mid, right])[:, 1:4]
            centre = delta.mean(0)
            slope = (delta[2] - delta[0]) / 2
            arch = delta[1] - 0.5 * (delta[0] + delta[2])
            corrections.append(
                [centre[0], slope[0], arch[0], centre[1], slope[1], arch[1], centre[2], slope[2]]
            )
            confidence.append(min(1, (b - a) / 20) * min(mid[0], mid[4]))
        if len(anchors) < 2:
            continue
        target = np.array(corrections)
        # Preserve the user's habitual pitch and overall loudness. Only fit
        # relative emphasis and within-vowel changes.
        target[:, [0, 3]] -= np.median(target[:, [0, 3]], axis=0)
        out.append(np.column_stack([anchors, target, confidence]))
    if not out:
        raise ValueError("No aligned vowel pairs")
    return np.vstack(out).astype(np.float32)


def train(rows, epochs=100):
    import torch
    from torch import nn

    torch.set_num_threads(2)
    torch.manual_seed(4011)
    if not np.isfinite(rows).all():
        raise ValueError("Nonfinite vowel data")
    x = torch.from_numpy(rows[:, :INPUTS])
    y = torch.from_numpy((rows[:, INPUTS:-1] / SCALE).clip(-2.0, 2.0))
    confidence = torch.from_numpy(rows[:, -1:])
    net = nn.Sequential(nn.Linear(INPUTS, HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, OUTPUTS))
    opt = torch.optim.AdamW(net.parameters(), lr=0.005, weight_decay=0.015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0003)
    for epoch in range(epochs):
        for j in torch.randperm(len(rows)).split(512):
            pred = net(x[j])
            loss = ((pred - y[j]).square().add(0.16).sqrt() * confidence[j]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        schedule.step()
    pred = net(x).detach()
    if not torch.isfinite(pred).all():
        raise ValueError("Unstable fit")
    print(
        len(rows), "vowels, normalized error", float(y.abs().mean()), float((pred - y).abs().mean())
    )
    print("Output spread", np.round(pred.std(0).numpy() * SCALE, 3))
    return encode(net)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--pair", nargs=2, type=Path, action="append", required=True, metavar=("WORK", "REFS")
    )
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()
    if args.workers < 1 or args.epochs < 1:
        parser.error("workers and epochs must be positive")
    rows = []
    for work, refs in args.pair:
        rows.append(collect(work, measure_corpus(work, refs, args.workers)))
    result = train(np.vstack(rows), args.epochs)
    args.output.write_bytes(result)


if __name__ == "__main__":
    main()
