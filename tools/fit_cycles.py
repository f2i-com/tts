"""Learn closure-aligned changes between consecutive glottal pulses.

Use the paired output of prepare_characters.py with the previous shared
overlay. Inverse filtering estimates excitation from radiated sound, not
direct measurements of the vocal folds. All data and fitting stay offline.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.fft import rfft, irfft

from fit_fold_context import aligned_frames, collect, unpack
from fit_glottis import RATE, ROOT, WIN
from fit_drive import pack

N = 64
MODES = 8
SIZE = (128 + 8) * MODES * 2 + (MODES + 8) * N


def cycles(frames, hz):
    """Sample two adjacent periods from one common inverse filter.

    Locate the strongest closure in the first period and use the same
    polarity and gain for both. Phase-align the second period to the first
    to avoid learning pitch-estimator errors as changes in fold shape.
    """
    order = 24
    pre = frames.copy()
    pre[:, 1:] -= 0.96 * frames[:, :-1]
    ac = irfft(abs(rfft(pre, 4096)) ** 2)[:, : order + 1]
    ac[:, 0] *= 1.0005
    k = np.arange(order)
    lpc = np.linalg.solve(ac[:, abs(k[None] - k[:, None])], -ac[:, 1:, None])[:, :, 0]
    den = np.column_stack((np.ones(len(hz)), lpc)) * 0.995 ** np.arange(order + 1)
    # Remove the analysis taper before measuring change in amplitude.
    raw = frames / WIN.clip(0.02)
    spec = rfft(raw, 2048) * rfft(den, 2048)
    freq = np.arange(spec.shape[1]) * RATE / 2048
    cutoff = np.minimum(5900, 24 * hz[:, None])
    spec *= np.clip((cutoff - freq) / (0.3 * cutoff), 0, 1)
    wave = irfft(spec)
    period = RATE / hz[:, None]
    k = np.arange(len(hz))[:, None]
    centre = len(WIN) // 2
    search = np.arange(centre - 380, centre)
    pos = search[np.argmax(abs(wave[:, search]) * (search >= centre - period), axis=1)]
    phase = np.arange(2 * N) / N - 0.5
    t = pos[:, None] + period * phase
    i = np.floor(t).astype(int)
    samples = wave[k, i] + (t - i) * (wave[k, i + 1] - wave[k, i])
    a, b = np.split(-np.sign(wave[k, pos[:, None]]) * samples, 2, axis=1)
    a -= a.mean(1, keepdims=True)
    b -= b.mean(1, keepdims=True)
    # Refine the phase estimate to a fraction of one of the 64 samples.
    z = rfft(b)
    corr = irfft(rfft(a) * z.conj(), n=4 * N)
    shifts = np.arange(-16, 17)
    shift = shifts[np.argmax(corr[:, shifts], axis=1)]
    z *= np.exp(-2j * np.pi / (4 * N) * shift[:, None] * np.arange(z.shape[1]))
    b = irfft(z)
    mean = 0.5 * (a + b)
    rms = np.sqrt((mean**2).mean(1, keepdims=True)).clip(1e-8)
    y = np.roll(mean / rms, N // 2, axis=1)
    d = np.roll((b - a) / (np.sqrt(2) * rms), N // 2, axis=1)
    return y, d


def extract(job):
    pair = aligned_frames(job)
    if pair is None:
        return None
    a, b, good, x, held, links = pair
    student, old = cycles(a[0][good], a[1][good])
    teacher, new = cycles(b[0][good], b[1][good])
    valid = (np.std(old, axis=1) < 0.65) & (np.std(new, axis=1) < 0.65)
    return np.column_stack([x, teacher - student, old, new, held, *links])[
        valid
    ].astype("f")


def dataset(pairs, workers):
    seen, sets = set(), []
    for work, refs in pairs:
        for text in json.loads((refs / "lines.json").read_text(encoding="utf8")):
            key = " ".join(text.lower().split())
            if key in seen:
                raise ValueError("Duplicate prompt across collections")
            seen.add(key)
        sets.append(collect(work, refs, workers, extractor=extract, outputs=3 * N))
    return np.vstack(sets)


def basis(data):
    """Find a small set of pulse shapes shared by the conditional mean and noise."""
    delta, old, new = np.split(data[:, 88:-3], 3, axis=1)
    # Limit the contribution of isolated alignment errors. Keep the
    # harmonics with stable phase, avoiding noise above the tract bands.
    h = np.arange(N // 2 + 1)
    low = np.clip((15 - h) / 6, 0, 1)
    low[0] = 0
    filt = irfft(rfft(np.eye(N)) * low)
    cov = new.T @ new + 0.045 * (delta.T @ delta)
    _, vectors = np.linalg.eigh(filt @ cov @ filt)
    return vectors[:, -MODES:].astype("f")


def train(data, output, context, epochs=25, device="cpu"):
    import torch
    from torch import nn

    if epochs < 1 or data.ndim != 2 or data.shape[1] != 88 + 3 * N + 3:
        raise ValueError("Expected aligned pulse pairs and positive epochs")
    torch.manual_seed(6103)
    axes = basis(data)
    # Reuse the three hidden layers already evaluated by the context
    # model. Training reads the exact signed int8 weights used by the CPU.
    x = torch.as_tensor(data[:, :88], device=device)
    for w, b in unpack(context.read_bytes())[:-1]:
        x = torch.tanh(
            x @ torch.tensor(w.T, device=device) + torch.tensor(b, device=device)
        )
    targets = data[:, 88:-3].reshape(-1, 3, N) @ axes
    delta, old, new = torch.tensor(targets, device=device).unbind(1)
    held = torch.tensor(data[:, -3:-2], device=device)
    # Fit conditional changes to the central pulse and a distribution
    # for the cycle residuals. Account for the movement already present
    # in the synthesized pairs in the variance likelihood.
    level = new.square().mean(0).sqrt().clamp_min(0.01)
    motion = (new / level).square().clamp_max(12)
    floor = (old / level).square().clamp_max(12)
    # Predict both variances in training so that a single noisy estimate
    # of the previous source never contaminates the per-frame target.
    head = nn.Linear(128, MODES * 3).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=0.003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, 0.00018)
    for _ in range(epochs):
        for i in torch.randperm(len(x), device=device).split(2048):
            mean, logvar, original = head(x[i]).chunk(3, 1)
            loss = (mean - delta[i].clamp(-5, 5)).square()
            for pred, measure in [(logvar, motion), (original, floor)]:
                log = pred.clamp(-5, 4)
                loss = loss + log + measure[i] * torch.exp(-log)
            opt.zero_grad(set_to_none=True)
            (loss * (1 + held[i])).mean().backward()
            opt.step()
        scheduler.step()

    # Distil the missing standard deviation into eight linear outputs.
    # Include only a fraction of the original noise as it is independent
    # of the structured, glottis-synchronous part of the movement.
    export = nn.Linear(128, 2 * MODES)
    decoder = nn.Linear(MODES, N)
    with torch.no_grad():
        mean, logvar, original = head(x).chunk(3, 1)
        print(
            "Predicted teacher / source rms",
            level.cpu().numpy(),
            floor.mean(0).sqrt().cpu().numpy(),
        )
        missing = (
            logvar.clamp(-5, 4).exp() - 0.80 * original.clamp(-5, 4).exp()
        ).clamp(0, 4)
        labels = torch.cat((mean, missing.sqrt() * level), dim=1)
        design = torch.cat((x, torch.ones_like(x[:, :1])), dim=1)
        coef = torch.linalg.solve(
            design.T @ design + 5 * torch.eye(129, device=device), design.T @ labels
        )
        export.weight.copy_(coef[:-1].T)
        export.bias.copy_(coef[-1])
        decoder.weight.copy_(torch.from_numpy(axes))
        decoder.bias.zero_()
        print("Output rms", labels.square().mean(0).sqrt().cpu().numpy())
    blob = pack([export, decoder], expected_size=SIZE)
    output.write_bytes(blob)
    print(len(data), "paired frames,", len(blob), "bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pair", nargs=2, type=Path, action="append", required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--context", type=Path, default=ROOT / "src/render/fold_context.bin"
    )
    args = parser.parse_args()
    train(
        dataset(args.pair, args.workers),
        args.output,
        args.context,
        args.epochs,
        args.device,
    )


if __name__ == "__main__":
    main()
