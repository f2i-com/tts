"""Fit a shared, phase-aligned glottal derivative from local Qwen3-TTS speech.

Use a checked character corpus with manifest.json and ID_NNN.wav files.
The targets are estimates of periodic excitation after inverse filtering.
Microphone audio alone cannot identify a unique glottal flow waveform.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.fft import rfft, irfft
from scipy.signal import butter, sosfilt
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
SPEAKERS = dict(
    ryan="male",
    aiden="cedar",
    dylan="kit",
    uncle_fu="basil",
    serena="female",
    vivian="ivy",
    ono_anna="pippa",
    sohee="mara",
)
RATE = 24000
WIN = np.hanning(1200)
HOP = 240
FFT = 4096
WINDOW_AC = irfft(abs(rfft(WIN, FFT)) ** 2)
HIGH_PASS = butter(2, 55, "high", fs=RATE, output="sos")
SAMPLES = 64
WIDTHS = (12, 96, 96, SAMPLES)


def controls(c):
    """Same continuous speaker controls as render/phonation.rs, no speaker ID."""
    female = c["gender"] == "female"
    return np.clip(
        [
            1 if female else -1,
            (c["pitchHz"] - (195 if female else 110)) / 30,
            c["tractLengthCm"] - (14.4 if female else 17.2),
            (c.get("warmth", 0.62 if female else 0.56) - 0.6) * 5,
            (c["openQuotient"] - 0.66) * 16,
            (c.get("closure", 0.43 if female else 0.78) - 0.55) * 4,
            (c["breathiness"] - 0.13) * 10,
            (c.get("chestResonance", 0.48 if female else 0.54) - 0.5) * 6,
        ],
        -2,
        2,
    )


def periodic(x, female):
    """Window-corrected autocorrelation with a first-strong-peak preference."""
    ac = irfft(abs(rfft(x, FFT)) ** 2)[:, :400] / WINDOW_AC[:400]
    ac /= ac[:, :1].clip(1e-12)
    lo, hi = (52, 240) if female else (68, 366)
    a = ac[:, lo:hi]
    peaks = (a > ac[:, lo - 1 : hi - 1]) & (a >= ac[:, lo + 1 : hi + 1])
    best = np.where(peaks, a, 0).max(axis=1)
    lag = lo + np.argmax(peaks & (a >= 0.91 * best[:, None]), axis=1)
    left, m, r = ac[np.arange(len(x))[:, None], lag[:, None] + [-1, 0, 1]].T
    lag = lag + (0.5 * (r - left) / (2 * m - left - r).clip(1e-9)).clip(-0.5, 0.5)
    return RATE / lag, best


def pulses(x, hz):
    """Estimate tract poles on pre-emphasized sound, remove from un-emphasized
    harmonics. Taper the upper partials and register the largest closure at 0.
    """
    order = 24
    pre = x.copy()
    pre[:, 1:] -= 0.96 * x[:, :-1]
    ac = irfft(abs(rfft(pre, FFT)) ** 2)[:, : order + 1]
    ac[:, 0] *= 1.0005
    k = np.arange(order)
    A = ac[:, abs(k[None, :] - k[:, None])]
    lpc = np.linalg.solve(A, -ac[:, 1:, None])[:, :, 0]
    # Slight bandwidth expansion limits the influence of individual harmonics.
    den = np.column_stack((np.ones(len(x)), lpc)) * 0.995 ** np.arange(order + 1)
    # Move the analysis centre to zero before interpolating the complex bins.
    z = rfft(
        np.roll(np.pad(x, ((0, 0), (0, FFT - x.shape[1]))), -x.shape[1] // 2, axis=1)
    )
    z *= rfft(den, FFT)
    h = np.arange(1, SAMPLES // 2)
    freq = hz[:, None] * h
    bins = (freq * FFT / RATE).clip(0, FFT // 2 - 1)
    j = bins.astype(int)
    i = np.arange(len(x))[:, None]
    harm = z[i, j] + (z[i, j + 1] - z[i, j]) * (bins - j)
    harm *= np.clip((7500 - freq) / 2300, 0, 1) * np.clip((30 - h) / 9, 0, 1)
    wave = irfft(np.column_stack((np.zeros(len(x)), harm)), n=SAMPLES * 4)
    pos = np.argmax(abs(wave), axis=1)
    polarity = np.sign(wave[np.arange(len(x)), pos])
    y = (
        -polarity[:, None]
        * wave[i, (pos[:, None] + 4 * np.arange(SAMPLES)) % (SAMPLES * 4)]
    )
    return y / np.sqrt(np.mean(y * y, axis=1, keepdims=True)).clip(1e-10)


def extract(audio, female):
    if len(audio) < len(WIN):
        return None
    frames = (
        np.lib.stride_tricks.sliding_window_view(sosfilt(HIGH_PASS, audio), len(WIN))[
            ::HOP
        ]
        * WIN
    )
    hz, confidence = periodic(frames, female)
    level = np.sqrt(np.mean(frames**2, axis=1))
    db = 20 * np.log10(level.clip(1e-9) / max(np.quantile(level, 0.9), 1e-8))
    valid = (confidence > 0.74) & (db > -20)
    idx = np.flatnonzero(valid)
    if not len(idx):
        return None
    y = pulses(frames[idx], hz[idx])
    # +/- 20ms derivatives, suppress pitch differences across a voicing break.
    a, b = np.maximum(0, idx - 2), np.minimum(len(hz) - 1, idx + 2)
    slope = np.where(valid[a] & valid[b], np.log2(hz[b] / hz[a]) * 6, 0.0)
    x = np.column_stack((hz[idx], (db[idx] + 6) / 8, slope, (db[b] - db[a]) / 12))
    return np.column_stack((x, y))


def read_clip(job):
    name, digest, female = job
    if hashlib.sha256(name.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Audio checksum mismatch for {name}")
    w, rate = sf.read(name)
    if rate != RATE or w.ndim != 1 or not np.isfinite(w).all():
        raise ValueError(f"Expected finite mono 24 kHz audio at {name}")
    return extract(w, female)


def dataset(refs, workers):
    rows = json.loads((refs / "manifest.json").read_text())
    keys = [r["index"] for r in rows]
    if len(keys) != len(set(keys)) or len(set(r["text"] for r in rows)) != len(rows):
        raise ValueError("Duplicate prompt in reference set")
    train, valid = [], []
    with ThreadPoolExecutor(workers) as pool:
        for speaker, name in SPEAKERS.items():
            c = json.loads((ROOT / f"profiles/qwen_{name}.json").read_text())
            batches = []
            for split in ("training", "validation"):
                jobs = [
                    (
                        refs / f"{speaker}_{r['index']:03}.wav",
                        r[speaker]["sha256"],
                        c["gender"] == "female",
                    )
                    for r in rows
                    if r["split"] == split and r[speaker]["ok"]
                ]
                batches.append(
                    np.concatenate(
                        [a for a in pool.map(read_clip, jobs) if a is not None]
                    )
                )
            base = np.median(batches[0][:, 0])
            print(speaker, [len(b) for b in batches], round(base, 1), flush=True)
            for dest, batch in zip((train, valid), batches):
                batch[:, 0] = 3 * np.log2(batch[:, 0] / base)
                batch[:, :4] = batch[:, :4].clip(-2, 2)
                dest.append(
                    np.column_stack((np.tile(controls(c), (len(batch), 1)), batch))
                )
    return tuple(np.concatenate(rows).astype("f") for rows in (train, valid))


def unpack_layers(blob):
    """Decode the int8 weights exactly as the playback layers read them."""
    size = sum((n + 8) * m for n, m in zip(WIDTHS, WIDTHS[1:]))
    if len(blob) != size:
        raise ValueError("Invalid pulse model length")
    offset = 0
    layers = []
    for n, m in zip(WIDTHS, WIDTHS[1:]):
        w = np.frombuffer(blob, "i1", m * n, offset).reshape(m, n)
        offset += m * n
        scale, bias = np.frombuffer(blob, "<f4", 2 * m, offset).reshape(2, m)
        offset += 8 * m
        if (
            not np.isfinite(scale).all()
            or not np.isfinite(bias).all()
            or np.any(scale <= 0)
        ):
            raise ValueError("Invalid pulse scale or bias")
        layers.append((w * scale[:, None], bias.copy()))
    return layers


def predict(blob, x):
    """Check the actual int8 rows using the runtime's layout."""
    for w, bias in unpack_layers(blob):
        x = x @ w.T + bias
        if len(bias) != SAMPLES:
            x = np.tanh(x)
    if not np.isfinite(x).all():
        raise ValueError("Invalid pulse model")
    x = x - x.mean(-1, keepdims=True)
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True)).clip(1e-5)


def train(train_data, validation, device, epochs, resume=None):
    import torch
    from torch import nn
    from fit_drive import pack

    torch.manual_seed(5319)
    net = nn.Sequential(
        nn.Linear(12, 96),
        nn.Tanh(),
        nn.Linear(96, 96),
        nn.Tanh(),
        nn.Linear(96, SAMPLES),
    ).to(device)
    if resume is not None:
        with torch.no_grad():
            for layer, (w, b) in zip(net[::2], unpack_layers(resume), strict=True):
                layer.weight.copy_(torch.from_numpy(w))
                layer.bias.copy_(torch.from_numpy(b))
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.00065 if resume is not None else 0.003
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00015)

    def normalized(y):
        y = y - y.mean(-1, keepdim=True)
        return y / y.square().mean(-1, keepdim=True).clamp_min(1e-8).sqrt()

    def spectrum(y):
        return torch.log1p(torch.fft.rfft(y, dim=-1).abs()[:, 1:30])

    def loss(y, t):
        return (y - t).square().mean() + 0.55 * (
            spectrum(y) - spectrum(t)
        ).square().mean()

    data = torch.tensor(train_data, device=device)
    vx, vy = torch.tensor(validation, device=device).split([12, SAMPLES], dim=1)
    base = normalized(data[:, 12:].mean(0, keepdim=True)).expand_as(vy)
    print("Single fixed pulse validation loss", loss(base, vy).item())
    if resume is not None:
        with torch.no_grad():
            print(
                "Previous pulse validation loss", loss(normalized(net(vx)), vy).item()
            )
    for epoch in range(epochs):
        for idx in torch.randperm(len(data), device=device).split(768):
            x, y = data[idx].split([12, SAMPLES], dim=1)
            # Small perturbations discourage memorization of the eight knob settings.
            yhat = net(x + 0.045 * torch.randn_like(x))
            error = loss(normalized(yhat), y) + 0.01 * (
                yhat.mean(1).square().mean()
                + (yhat.square().mean(1) - 1).square().mean()
            )
            opt.zero_grad(set_to_none=True)
            error.backward()
            opt.step()
        schedule.step()
        if (epoch + 1) % 10 == 0:
            with torch.no_grad():
                print(epoch + 1, loss(normalized(net(vx)), vy).item(), flush=True)
    blob = pack(net, expected_size=18560)
    with torch.no_grad():
        output = torch.tensor(predict(blob, validation[:, :12]), device=device)
        print("Packed validation loss", loss(output, vy).item())
        print(
            "Packed pulse RMSE against float",
            (output - normalized(net(vx))).square().mean().sqrt().item(),
        )
        shared = validation[:, :12].copy()
        shared[:, :8] = train_data[:, :8].mean(axis=0)
        print(
            "Packed validation loss with shared mean speaker controls",
            loss(torch.tensor(predict(blob, shared), device=device), vy).item(),
        )
    return blob


def main():
    from fit_excitation import checked_size

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("refs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument(
        "--resume", type=Path, help="Start from a previous phonation.bin"
    )
    parser.add_argument(
        "--extra",
        type=Path,
        action="append",
        default=[],
        help="Additional character corpus",
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("At least one epoch required")
    corpora = [args.refs, *args.extra]
    seen = set()
    for refs in corpora:
        for row in json.loads((refs / "manifest.json").read_text()):
            text = " ".join(row["text"].lower().split())
            if text in seen or row["split"] != (
                "validation" if row["index"] % 5 == 4 else "training"
            ):
                raise ValueError(
                    "Duplicate sentence or invalid split in character data"
                )
            seen.add(text)
    pairs = [dataset(refs, args.workers) for refs in corpora]
    data, validation = (np.concatenate(rows) for rows in zip(*pairs))
    print("Voiced windows", len(data), "training", len(validation), "validation")
    blob = train(
        data,
        validation,
        args.device,
        args.epochs,
        args.resume.read_bytes() if args.resume else None,
    )
    total = checked_size((ROOT / "overlays/tract.ttso").read_bytes(), phonation=blob)
    args.out.write_bytes(blob)
    print(f"{len(blob)} pulse bytes, {total} combined bytes")


if __name__ == "__main__":
    main()
