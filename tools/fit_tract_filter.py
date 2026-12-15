"""Learn a small residual filter for the physical renderer from aligned speech.

python tools/fit_tract_filter.py recordings target/filter --wasm path/to/baseline.wasm
Use a pre-filter engine. The recordings and held-out split follow fit_source.py.
Only the offline learner needs PyTorch, NumPy, SciPy and soundfile.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from fit_source import ROOT, SPEAKERS, aligned_audio, render_training

# Matches the repr(u8) discriminants of Ph.
PHONES = "SIL IY IH EH AE AA AO UH UW AH AX ER EY AY OY AW OW P B T D K G CH JH F V TH DH S Z SH ZH HH M N NG L R W Y".split()
BANDS = np.array(
    [125, 310, 510, 730, 980, 1260, 1580, 1940, 2350, 2820, 3360, 4000, 4800, 5800, 7000, 8500]
)
RATE = 24000
HOP = 0.005


def features(ac, vis, ph, female):
    """Use pre-render frame controls. The last viseme (measured RMS) is excluded."""
    pitch, f1, f2, f3, voice, noise = ac.T
    indices = np.arange(len(ac))
    a = np.maximum(indices - 4, 0)
    b = np.minimum(indices + 4, len(ac) - 1)
    continuous = np.column_stack(
        [
            np.full(len(ac), 1 if female else -1),
            (pitch / (195.5 if female else 104) - 1) * 2,
            (f1 - 550) / 320,
            (f2 - 1650) / 800,
            (f3 - 2600) / 600,
            voice,
            noise,
            vis[:, :8],
            voice[b] - voice[a],
            noise[b] - noise[a],
            (f1[b] - f1[a]) / 400,
            (f2[b] - f2[a]) / 900,
            (f3[b] - f3[a]) / 800,
        ]
    )
    context = np.column_stack(
        [ph[np.maximum(indices - 6, 0)], ph, ph[np.minimum(indices + 6, len(ac) - 1)]]
    )
    return np.column_stack([context, continuous.clip(-1.5, 1.5)]).astype(np.float32)


def spectrum(audio, times):
    # Triangular bands, with a 30 ms Hann window and a local noise floor.
    k = np.rint(times * RATE).astype(int)[:, None] + np.arange(-360, 360)
    x = audio[k.clip(0, len(audio) - 1)] * np.hanning(720)
    power = np.abs(np.fft.rfft(x, n=1024)) ** 2
    hz = np.fft.rfftfreq(1024, 1 / RATE)[:, None]
    e = np.r_[0, BANDS, 10200]
    bank = np.maximum(
        0, np.minimum((hz - e[:-2]) / (e[1:-1] - e[:-2]), (e[2:] - hz) / (e[2:] - e[1:-1]))
    )
    level = 10 * np.log10(power.sum(1) + 1e-10)
    bands = 10 * np.log10(power @ bank + 1e-10)
    return level - np.percentile(level, 85), (bands - level[:, None]).clip(-60, 0)


def measure(job):
    work, refs, key = job
    ac = np.fromfile(work / (key + ".ac"), "<f4").reshape(-1, 6)
    vis = np.fromfile(work / (key + ".vis"), "<f4").reshape(-1, 9)
    ph = np.zeros(len(ac), dtype=int)
    for phone, start, end in json.loads((work / (key + ".phones.json")).read_text()):
        ph[start:end] = PHONES.index(phone)
    x = features(ac, vis, ph, key.startswith("female_"))
    _, _, warp = aligned_audio(work, refs, key)
    times = (np.arange(0, len(ph), 2) + 0.5) * HOP
    mapped = warp(times)
    rate = (warp(times + 0.035) - warp(times - 0.035)) / 0.070
    values = []
    for folder, t in [(work, times), (refs, mapped)]:
        audio, sr = sf.read(folder / (key + ".wav"))
        if sr != RATE or audio.ndim != 1:
            raise ValueError("Expected mono 24 kHz speech for " + key)
        values.append(spectrum(audio, t))
    (src_db, src), (ref_db, ref) = values
    keep = (ph[::2] != 0) & (src_db > -36) & (ref_db > -36) & (rate > 0.32) & (rate < 2.8)
    # Separate within-line dynamics from timbre. This keeps overall volume
    # independent of the recording gain of the teacher.
    y = np.column_stack([ref_db - src_db, ref - src])
    return np.column_stack([x[::2], y])[keep].astype(np.float32)


def collect(work, refs, jobs, workers):
    tasks = [(work, refs, f"{voice}_{i:03}") for voice in SPEAKERS for i, _ in jobs]
    with ProcessPoolExecutor(workers) as pool:
        arrays = list(pool.map(measure, tasks, chunksize=6))
    return np.vstack(arrays)


DIM = 32
CONTROLS = 20
CATEGORIES = 3 * len(PHONES)


def encode(model):
    """Each linear layer stores signed bytes followed by f32 row scales and biases."""
    out = bytearray()
    for layer in model:
        if not hasattr(layer, "weight"):
            continue
        w = layer.weight.detach().cpu().numpy()
        scales = np.maximum(np.abs(w).max(1), 1e-8) / 127
        out.extend(np.rint(w / scales[:, None]).clip(-127, 127).astype("i1").tobytes())
        out.extend(scales.astype("<f4").tobytes())
        out.extend(layer.bias.detach().cpu().numpy().astype("<f4").tobytes())
    return bytes(out)


def pack_filter(raw):
    """Requantize each filter projection to six bits, four values per three bytes."""
    out = bytearray()
    for i, o in ((CATEGORIES + CONTROLS, DIM), (DIM, DIM), (DIM, len(BANDS) + 1)):
        n = i * o
        q = np.frombuffer(raw, "i1", n).astype(np.float32)
        scales = np.frombuffer(raw, "<f4", o, n)
        bias = raw[n + 4 * o : n + 8 * o]
        if len(bias) != 4 * o:
            raise ValueError("Truncated tract filter")
        raw = raw[n + 8 * o :]
        # The symmetric signed range -31..31 reserves the most negative code.
        codes = np.rint(q * (31 / 127)).clip(-31, 31).astype(np.int32).reshape(-1, 4)
        words = ((codes & 63) << np.arange(0, 24, 6)).sum(1).astype("<u4")
        out.extend(words.view(np.uint8).reshape(-1, 4)[:, :3].tobytes())
        out.extend((scales * (127 / 31)).astype("<f4").tobytes())
        out.extend(bias)
    if raw:
        raise ValueError("Trailing data in tract filter")
    return bytes(out)


def train(rows, device, epochs):
    import torch
    from torch import nn

    torch.manual_seed(340)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if len(rows) < 1000 or not np.isfinite(rows).all():
        raise ValueError("Too few reliable frames or nonfinite targets")
    data = torch.tensor(rows, dtype=torch.float32, device=device)
    labels = data[:, :3].long() + torch.arange(3, device=device) * len(PHONES)
    onehot = data.new_zeros(len(data), CATEGORIES).scatter_(1, labels, 1.0)
    x = torch.cat([onehot, data[:, 3 : 3 + CONTROLS]], dim=1)
    y = data[:, 3 + CONTROLS :].clip(-22, 22)
    model = nn.Sequential(
        nn.Linear(x.shape[1], DIM),
        nn.Tanh(),
        nn.Linear(DIM, DIM),
        nn.Tanh(),
        nn.Linear(DIM, 1 + len(BANDS)),
    ).to(device)
    # Scale the last layer back to dB at export. Huber loss reduces the
    # influence of uncertain timing at stop releases and quiet syllables.
    optim = torch.optim.AdamW(model.parameters(), lr=0.006, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, epochs, eta_min=0.0004)
    for epoch in range(epochs):
        total = data.new_tensor(0.0)
        for ix in torch.randperm(len(data), device=device).split(4096):
            loss = nn.functional.smooth_l1_loss(model(x[ix]) * 8, y[ix], beta=4.0)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            total += loss.detach() * len(ix)
        schedule.step()
        if epoch % 5 == 0 or epoch + 1 == epochs:
            print(epoch + 1, "loss", round(total.item() / len(data), 5), flush=True)
    with torch.no_grad():
        model[-1].weight.mul_(8.0)
        model[-1].bias.mul_(8.0)
    return pack_filter(encode(model))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("refs", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--wasm", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, default=ROOT / "profiles")
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--refit", action="store_true")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--device")
    args = parser.parse_args()
    if args.epochs < 1 or args.workers < 1:
        parser.error("workers and epochs must be positive")
    cache = args.work / "frames.npy"
    if not args.refit:
        args.work.mkdir(parents=True, exist_ok=False)
        jobs, workers = render_training(args, "--tract")
        np.save(cache, collect(args.work, args.refs, jobs, workers))
    data = np.load(cache)
    print(len(data), "aligned frames", flush=True)
    packed = train(data, args.device, args.epochs)
    (args.work / "tract_filter.bin").write_bytes(packed)
    print(len(packed), "bytes")


if __name__ == "__main__":
    main()
