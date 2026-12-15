"""Train the shared pre-synthesis controller from aligned Qwen3-TTS pairs.

WORK contains fit_connected.prepare data. Renders in BASE/name are from the
previous release with its normal overlay, identical text, profiles and timing.
Only training utterances are read. No reference audio is used by the client.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.fft import irfft, rfft
from scipy.ndimage import gaussian_filter1d

from fit_tract_filter import PHONES

RATE = 24000
HOP = 120
WINDOW = np.hanning(1056).astype("f")
FFT = 1200
HZ = RATE / FFT
FREQ = np.arange(FFT // 2 + 1) * HZ
AC = irfft(abs(rfft(WINDOW, 2 * len(WINDOW))) ** 2)
SCALE = np.array([4, 5, 6, 5, 9, 0.11, 55, 100, 120, 5, 5, 5], dtype="f")


def inputs(ac, phones, vowels, female):
    """Same normalized features and +/-100 ms context as render/drive.rs."""
    n = len(ac)
    ids = np.zeros(n, dtype=np.int32)
    for name, start, end in phones:
        ids[start:end] = PHONES.index(name)
    stress = {round(start * 200) for _, primary, start, _ in vowels if primary}
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(ids))]
    end = np.r_[starts[1:], n]
    duration = np.repeat(end - starts, end - starts)
    begin = np.repeat(starts, end - starts)
    t = 2 * (np.arange(n) - begin + 0.5) / duration - 1
    is_vowel = (ids >= 1) & (ids <= 16)
    idx = np.flatnonzero(is_vowel)
    if not len(idx):
        return None
    features = np.column_stack(
        (
            3 * np.log2(np.maximum(50, ac[:, 0]) / (195.5 if female else 104.0)),
            (ac[:, 1:4] - [550, 1650, 2600]) / [320, 800, 600],
            2 * ac[:, 4:6] - 1,
        )
    )
    x = np.empty((n, 80), dtype="f")
    x[:, :41] = np.eye(41)[ids]
    for i, dt in enumerate((-20, -7, 0, 7, 20)):
        x[:, 41 + i * 6 : 47 + i * 6] = features[np.clip(np.arange(n) + dt, 0, n - 1)]
    x[:, 71:] = np.column_stack(
        (
            np.full(n, 1 if female else -1),
            t,
            1 - 2 * t * t,
            (duration - 24) / 16,
            np.isin(begin, list(stress)),
            begin == idx[0],
            begin + duration == idx[-1] + 1,
            2 * np.arange(n) / n - 1,
            is_vowel,
        )
    )
    return x.clip(-2, 2), ids


def describe(audio, centres, female):
    pos = np.rint(centres * RATE).astype(int).clip(0, len(audio) - 1)
    frames = (
        np.pad(audio, len(WINDOW) // 2)[pos[:, None] + np.arange(len(WINDOW))] * WINDOW
    )
    power = abs(rfft(frames, FFT)) ** 2
    corr = irfft(abs(rfft(frames, 2 * len(WINDOW))) ** 2)
    lo, hi = (100, 420) if female else (60, 280)
    lag = np.arange(round(RATE / hi) - 1, round(RATE / lo) + 2)
    corr = corr[:, lag] / (corr[:, :1] + 1e-12) * (AC[0] / AC[lag])
    ix = (corr[:, 1:-1] - np.linspace(0, 0.12, len(lag) - 2)).argmax(1) + 1
    a, b, c = corr[np.arange(len(ix))[:, None], ix[:, None] + [-1, 0, 1]].T
    f0 = RATE / (
        lag[ix] + np.clip(0.5 * (c - a) / np.maximum(2 * b - a - c, 1e-8), -0.5, 0.5)
    )

    def db(power):
        return 10 * np.log10(power + 1e-10)

    def harmonic(mult):
        k = f0 * mult / HZ
        j = k.astype(int)
        i = np.arange(len(j))
        return db(power[i, j] * (1 - (k - j)) + power[i, j + 1] * (k - j))

    level = db(power.sum(1))
    low = db(power[:, 3:45].sum(1))
    mid = db(power[:, 45:195].sum(1))
    high = db(power[:, 200:400].sum(1))
    desc = np.column_stack(
        (
            12 * np.log2(f0),
            level,
            harmonic(1) - harmonic(2),
            mid - low,
            high - low,
            1 - b.clip(0, 1),
        )
    )
    # Smooth across harmonics before tracking motion of the spectral envelope.
    env = db(gaussian_filter1d(power[:, :235], 7, axis=1)) - level[:, None]
    return desc, env


def resonances(src, ref, centre):
    # A moving peak has opposite signs on its two sides. Fit a horizontal
    # shift and a separate change in prominence against the local background.
    grad = -np.gradient(src, HZ, axis=1)
    delta = ref - src
    change, level = [], []
    for f, width in zip(centre.T, [210, 280, 310]):
        distance = (FREQ[None, : src.shape[1]] - f[:, None]) / width
        w = np.exp(-0.5 * distance**2)
        w /= w.sum(1, keepdims=True).clip(1e-9)
        g = grad - (grad * w).sum(1, keepdims=True)
        change.append((g * delta * w).sum(1) / ((g * g * w).sum(1) + 0.014**2))
        peak = w * w
        peak /= peak.sum(1, keepdims=True).clip(1e-9)
        level.append(2 * ((peak - w) * delta).sum(1))
    return np.column_stack(change + level)


def measure(task):
    work, refs, baseline, key, timing = task
    female = key.startswith("female_")
    ac = np.fromfile(work / (key + ".ac"), "<f4").reshape(-1, 6)

    def read(suffix):
        return json.loads((work / (key + suffix)).read_text())

    data = inputs(ac, read(".phones.json"), read(".json"), female)
    if data is None:
        return None
    x, ids = data
    src = np.fromfile(baseline / (key + ".f32"), "<f4")
    ref, rate = sf.read(refs / (key + ".wav"), dtype="float32")
    if (
        len(src) != len(ac) * HOP
        or len(timing) != len(ac)
        or rate != RATE
        or ref.ndim != 1
    ):
        raise ValueError("Mismatched reference or physical audio for " + key)
    frames = np.flatnonzero(((x[:, 79] > 0) | (ids >= 34)) & (ac[:, 4] > 0.32))[::2]
    if not len(frames):
        return None
    time, speed = timing[frames].T
    u, a = describe(src, frames / 200, female)
    v, b = describe(ref, time, female)
    valid = (
        (speed > 0.50)
        & (speed < 1.95)
        & (time > 0.022)
        & (time < len(ref) / RATE - 0.022)
    )
    for z in (u, v):
        valid &= (z[:, 5] < 0.36) & (z[:, 1] > np.percentile(z[:, 1], 90) - 22)
    if valid.sum() < 8:
        return None
    delta = v - u
    # Pitch and loudness are edits relative to the current speaker. A
    # mismatch in recording gain or habitual register must not move them.
    delta[:, :2] -= np.median(delta[valid, :2], axis=0)
    y = np.column_stack((delta, resonances(a, b, ac[frames, 1:4]))) / SCALE
    # Form pairs 40 ms apart within the same vowel. Fit both absolute
    # target and motion, with no derivatives across a phone boundary.
    same = (frames[4:] - frames[:-4] == 8) & (ids[frames[4:]] == ids[frames[:-4]])
    same &= np.lib.stride_tricks.sliding_window_view(valid, 5).all(1)
    start = np.flatnonzero(same)
    if not len(start):
        return None
    i = np.column_stack((start, start + 4))
    return np.concatenate([x[frames[i]], y[i].clip(-2.5, 2.5)], axis=2).astype("f")


def jobs(pairs, base):
    for work, refs in pairs:
        with np.load(work / "sequences.npz") as z:
            times = np.split(z["timing"], np.cumsum(z["lengths"])[:-1])
            for key, timing in zip(z["keys"], times, strict=True):
                if int(key.split("_")[1]) % 5 == 4:
                    raise ValueError("Evaluation audio in training cache")
                yield work, refs, base / work.name, str(key), timing


def prepare(args):
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [
            v
            for v in pool.map(measure, jobs(args.pair, args.base), chunksize=8)
            if v is not None
        ]
    data = np.concatenate(rows)
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite controls")
    print(len(rows), "recordings,", len(data), "matched movements", flush=True)
    np.save(args.output, data)


def pack(model, expected_size=11584):
    """Signed 8-bit row weights, followed by scales and biases for Layer::read."""
    out = bytearray()
    for layer in model:
        if not hasattr(layer, "weight"):
            continue
        w = layer.weight.detach().cpu().numpy()
        scale = np.max(np.abs(w), axis=1).clip(1e-8) / 127
        out.extend(np.rint(w / scale[:, None]).astype("i1").tobytes())
        out.extend(scale.astype("<f4").tobytes())
        out.extend(layer.bias.detach().cpu().numpy().astype("<f4").tobytes())
    if len(out) != expected_size:
        raise ValueError("Unexpected controller shape")
    return out


def network():
    from torch import nn

    return nn.Sequential(
        nn.Linear(80, 72), nn.Tanh(), nn.Linear(72, 56), nn.Tanh(), nn.Linear(56, 12)
    )


def train(args):
    import torch
    from torch.nn.functional import smooth_l1_loss

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = torch.as_tensor(np.load(args.data), device=device)
    model = network().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.steps, eta_min=0.00015
    )
    for step in range(args.steps):
        batch = data[torch.randint(len(data), (2048,), device=device)]
        target = batch[:, :, 80:]
        pred = model(batch[:, :, :80])
        delta = pred[:, 1] - pred[:, 0]
        change = target[:, 1] - target[:, 0]
        fit = smooth_l1_loss(pred, target, beta=0.5)
        # Encourage movement within sustained sounds without trying to
        # copy uncorrelated cycle noise or pitch detection errors.
        motion = smooth_l1_loss(delta, change, beta=0.35)
        spread = (delta.std(0) - 0.5 * change.std(0)).abs().mean()
        loss = fit + 0.8 * motion + 0.15 * spread
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % 1000 == 0 or step == args.steps - 1:
            print(
                step,
                "fit, motion, spread:",
                *(round(v.item(), 5) for v in (fit, motion, spread)),
                flush=True,
            )
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite loss")
    args.output.write_bytes(pack(model))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    p = commands.add_parser("prepare")
    p.add_argument(
        "--pair",
        action="append",
        type=Path,
        nargs=2,
        metavar=("WORK", "REFS"),
        required=True,
    )
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("output", type=Path)
    p.set_defaults(run=prepare)
    t = commands.add_parser("train")
    t.add_argument("data", type=Path)
    t.add_argument("output", type=Path)
    t.add_argument("--seed", type=int, default=47)
    t.add_argument("--steps", type=int, default=8000)
    t.set_defaults(run=train)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
