"""Learn a small, shared vocal-fold controller for sustained physical vowels.

Use the same training renders and paired labels as fit_excitation.py. Inputs
are per-vowel controls available before the physical source emits any samples.
"""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import numpy as np
import fit_excitation as excitation
from fit_excitation import recordings
from fit_tract_filter import encode
import fit_tract_overlay as base

INPUTS, HIDDEN, OUTPUTS = 18, 24, 8
PHASE = np.linspace(-0.64, 0.64, 7)
SHAPE = np.column_stack(
    [np.sin(0.5 * np.pi * PHASE), np.cos(np.pi * PHASE), np.sin(2 * np.pi * PHASE)]
)
# Fit the offset as a nuisance variable: a different habitual pitch or
# recording level should not raise or lower the entire utterance.
PROJECTION = np.linalg.pinv(np.column_stack([SHAPE, np.ones(len(PHASE))]))[:3]
SCALE = np.array([2.0, 1.0, 1.0, 3.0, 2.0, 4.0, 3.0, 0.5])


def controls(ac, start, end, female, stress, last):
    n = end - start
    a, c, b = [ac[start + int(k * n)] for k in (0.2, 0.5, 0.8)]
    pa, pc, pb = np.log2([a[0], c[0], b[0]]) * 12.0
    prev = ac[max(0, start - 5), 4]
    after = ac[min(len(ac) - 1, end + 4), 4]
    return np.clip(
        [
            1 if female else -1,
            (n - 30) / 16,
            2 * stress - 1,
            2 * int(last) - 1,
            (pc - 12 * np.log2(195.5 if female else 104)) / 6,
            (pb - pa) / 3,
            (pc - 0.5 * (pa + pb)) / 1.5,
            (c[1] - 550) / 320,
            (c[2] - 1650) / 800,
            (c[3] - 2600) / 600,
            (b[1] - a[1]) / 250,
            (b[2] - a[2]) / 450,
            (b[3] - a[3]) / 380,
            prev * 2 - 1,
            after * 2 - 1,
            (b[4] - a[4]) * 3,
            (c[4] - 0.85) * 5,
            2 * start / len(ac) - 1,
        ],
        -2.0,
        2.0,
    )


def collect(work, refs, labels):
    lengths = np.load(work / "sequences.npz")["lengths"]
    if lengths.sum() != len(labels) or labels.shape[1] != 36:
        raise ValueError("Expected paired excitation measurements for each control frame")
    out = []
    keys = recordings(refs)
    if len(keys) != len(lengths):
        raise ValueError("Mismatched training split")
    pos = 0
    for (g, k), size in zip(keys, lengths):
        key = f"{g}_{k:03}"
        ac = np.fromfile(work / (key + ".ac"), "<f4").reshape(-1, 6)
        vowels = json.loads((work / (key + ".json")).read_text())
        if len(ac) != size:
            raise ValueError(f"Invalid control length for {key}")
        for index, (_, stress, on, off) in enumerate(vowels):
            start, end = round(on * 200), round(off * 200)
            n = end - start
            if n < 17:
                continue
            ix = pos + start + np.floor((0.5 + 0.5 * PHASE) * n).astype(int)
            x, y = np.split(labels[ix], 2, axis=1)
            if min(x[:, 0].min(), y[:, 0].min()) < 0.56 or y[:, 2].min() < -2.5:
                continue
            if max(np.ptp(x[:, 1]), np.ptp(y[:, 1])) > 0.59:
                continue
            inp = controls(ac, start, end, g == "female", stress, index == len(vowels) - 1)

            def contour(data):
                pitch = data[:, 1] * (12 / np.log(2))
                level = data[:, 2] * (20 / np.log(10))
                tilt = (data[:, 8] - data[:, 9]) * (20 / np.log(10))
                z = PROJECTION @ np.column_stack([pitch, level, tilt])
                return np.r_[z[:, 0], z[:2, 1], z[:2, 2], data[2:5, 5].mean()]

            out.append(np.r_[inp, contour(x), contour(y)])
        pos += size
    if not out:
        raise ValueError("No usable voiced intervals")
    return np.array(out, dtype=np.float32)


def train(rows, epochs=140):
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.manual_seed(3711)
    x, src, teacher = np.split(rows, [INPUTS, INPUTS + OUTPUTS], axis=1)
    # Learn the correction relative to the physical voice.
    target = ((teacher - src) / SCALE).clip(-2.0, 2.0).astype(np.float32)
    weights = np.clip(1 + x[:, 1], 0.45, 1.75)
    inputs = torch.from_numpy(x)
    output = torch.from_numpy(target)
    weights = torch.from_numpy(weights[:, None])
    model = nn.Sequential(nn.Linear(INPUTS, HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, OUTPUTS))
    opt = torch.optim.AdamW(model.parameters(), lr=0.006, weight_decay=0.015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0003)
    for epoch in range(epochs):
        for idx in torch.randperm(len(x)).split(512):
            diff = model(inputs[idx]) - output[idx]
            loss = (weights[idx] * torch.sqrt(0.25 + diff.square())).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        schedule.step()
    print(
        "Usable vowels",
        len(rows),
        "mean absolute error before/after",
        round(float(output.abs().mean()), 4),
        round(float((model(inputs).detach() - output).abs().mean()), 4),
    )
    blob = encode(model)
    if not np.isfinite(target).all() or not torch.isfinite(model(inputs)).all():
        raise ValueError("Nonfinite sustain fit")
    return blob


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original_refs", type=Path)
    parser.add_argument(
        "original_work", type=Path, help="Existing v3 training directory with excitation.npy"
    )
    parser.add_argument("refs", type=Path, help="A second corpus of phrases with sustained vowels")
    parser.add_argument("work", type=Path)
    parser.add_argument("--wasm", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True, help="Previous shared voice model")
    parser.add_argument("--profiles", type=Path, default=base.ROOT / "profiles")
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--refit", action="store_true")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--device")
    args = parser.parse_args()
    if args.steps < 0 or args.workers < 1:
        parser.error("Expected a nonnegative step count and positive worker count")
    if args.work.resolve() == args.original_work.resolve():
        parser.error("Use a separate directory for the additional speech")

    def texts(refs):
        return {
            " ".join(line.lower().split())
            for line in json.loads((refs / "lines.json").read_text(encoding="utf-8-sig"))
        }

    if texts(args.refs) & texts(args.original_refs):
        parser.error("Keep the two corpora disjoint, including held-out sentences")
    cache = args.work / "excitation.npy"
    if not args.refit:
        args.work.mkdir(exist_ok=False, parents=True)
        jobs, workers = base.render_training(args, "--detail")
        rows, lengths = base.gather(args.work, args.refs, jobs, workers)
        np.savez(args.work / "sequences.npz", rows=rows, lengths=lengths)
        np.save(cache, excitation.gather(args.work, args.refs, workers))
    original_labels = np.load(args.original_work / "excitation.npy")
    original = collect(args.original_work, args.original_refs, original_labels)
    extra = collect(args.work, args.refs, np.load(cache))
    controller = train(np.vstack([original] + [extra] * 3))
    raw = args.source.read_bytes()
    if args.steps:
        raw = excitation.refine(
            args.original_work,
            args.original_refs,
            raw,
            args.device,
            args.steps,
            3720,
            (args.work, args.refs),
        )
    shared = excitation.train(args.original_work, original_labels, raw, args.device, 30, args.work)
    total = excitation.checked_size(shared, controller)
    (args.work / "sustain.bin").write_bytes(controller)
    (args.work / "voice.ttso").write_bytes(shared)
    print("Combined physical model", total, "bytes")


if __name__ == "__main__":
    main()
