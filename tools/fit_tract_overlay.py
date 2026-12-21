"""Train the shared TTSO v2 spectral model for the physical voices.

python tools/fit_tract_overlay.py recordings target/overlay --wasm pkg/tts.wasm
Use the current Qwen-trained physical profiles. See the recording layout in
fit_source.py. Every fifth sentence stays out of all stages of the fit.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.signal import resample_poly

import align
from fit_source import ROOT, SPEAKERS, render_training
from fit_tract_filter import PHONES

BANDS = 48
CHANNELS = BANDS + 7 + len(PHONES)
DIM = 160
LAYERS = 8
LIMIT = 2.0
F0_REF = np.log(150.0)
SR = 24000
HOP = 120
WINDOW = np.pad(np.hanning(481)[:-1], (16, 16))


def filterbank():
    mel = 2595 * np.log10(1 + np.linspace(0, SR / 2, 257) / 700)
    centres = np.linspace(0, mel[-1], BANDS)
    tri = np.maximum(0, 1 - np.abs(mel[:, None] - centres) / (centres[1] * 1.15))
    return tri / (tri.sum(0) + 1e-6)


BANK = filterbank()


def features(x):
    signal = np.pad(x, 256, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(signal, 512)[::HOP]
    power = abs(np.fft.rfft(frames * WINDOW)) ** 2
    bark = 0.5 * np.log((power @ BANK).clip(1e-10))
    level = 0.5 * np.log(power.sum(1).clip(1e-10))
    return bark, level


def controls(ac, vis, phones):
    f0, f1, f2, f3, voiced, noise = ac.T
    return np.column_stack(
        [
            np.log(f0.clip(50)) - F0_REF,
            voiced,
            noise,
            ((f1 - 550) / 320).clip(-2, 2),
            ((f2 - 1650) / 800).clip(-2, 2),
            ((f3 - 2600) / 600).clip(-2, 2),
            vis[:, 0],
            np.eye(len(PHONES))[phones],
        ]
    )


def phone_warp(source, target):
    """Map two readings of one plan, using phone edges in 5 ms frames."""
    if not source or [p[0] for p in source] != [p[0] for p in target]:
        raise ValueError("Teacher and tract phone sequences disagree")
    anchors = []
    for sequence in (source, target):
        spans = np.asarray([p[1:] for p in sequence], dtype=float)
        if (
            not np.isfinite(spans).all()
            or (spans[:, 1] <= spans[:, 0]).any()
            or (np.diff(spans.ravel()) < 0).any()
        ):
            raise ValueError("Invalid phone timing")
        anchors.append(spans.ravel() * HOP / SR)
    # At a shared edge one speaker may have a silent gap. Place that
    # boundary midway through the gap instead of dropping one endpoint.
    x, y = anchors
    edges, starts, counts = np.unique(x, return_index=True, return_counts=True)
    mapped = np.add.reduceat(y, starts) / counts
    return lambda t: np.interp(t, edges, mapped)


def measure(task, *, timing=False, paired_phones=False):
    work, refs, key = task
    student = np.fromfile(work / (key + ".f32"), "<f4")
    teacher, rate = sf.read(refs / (key + ".wav"))
    ac = np.fromfile(work / (key + ".ac"), "<f4").reshape(-1, 6)
    vis = np.fromfile(work / (key + ".vis"), "<f4").reshape(-1, 9)
    if rate != SR or teacher.ndim != 1 or len(student) != len(ac) * HOP:
        raise ValueError("Expected matched mono 24 kHz speech for " + key)
    phone = np.zeros(len(ac), dtype=int)
    source = json.loads((work / (key + ".phones.json")).read_text())
    for name, start, end in source:
        phone[start:end] = PHONES.index(name)
    t = np.arange(len(ac)) * HOP / SR
    if paired_phones:
        warp = phone_warp(source, json.loads((refs / (key + ".phones.json")).read_text()))
        # In the v1.6 neural voice, changes in band energy lead its phone
        # labels by five frames relative to the tract. Shift the acoustic
        # targets only. Word timing and the duration ratios stay intact.
        mapped = np.maximum(warp(t) - 5 * HOP / SR, 0.0)
        speed = (warp(t + 0.04) - warp(t - 0.04)) / 0.08
    else:
        warp = align.warp(resample_poly(student, 2, 3), 16000, resample_poly(teacher, 2, 3), 16000)
        mapped = warp(t[:, None] - 0.0125 + np.arange(-2, 3) * 0.010).mean(1) + 0.0125
        speed = (warp(t + 0.0275) - warp(t - 0.0525)) / 0.080
    src, level = features(student)
    ref, rl = features(teacher)
    src = src[:-1]
    level = level[:-1]
    # Match overall level, then use a common timing map for all frequencies.
    offset = np.percentile(rl, 85) - np.percentile(level, 85)
    axis = np.arange(len(rl)) * HOP / SR

    def match(x):
        return np.interp(mapped, axis, x) - offset

    # Smooth energy across harmonics and time. A pitch difference should
    # not be interpreted as a narrow notch in the voice's spectral envelope.
    def smooth(log_energy):
        return np.log(gaussian_filter(np.exp(log_energy), (1.6, 0.8)))

    target = np.column_stack([match(b) for b in smooth(ref).T]) - smooth(src)
    gain = match(gaussian_filter1d(rl, 2.0)) - gaussian_filter1d(level, 2.0)
    # Avoid copying room level and uncertain boundaries into the prediction.
    reliable = (
        (speed > 0.32)
        & (speed < 2.7)
        & (level > np.percentile(level, 85) - 4.4)
        & (match(rl) > np.percentile(level, 85) - 4.4)
        & (phone != 0)
    )
    residual = (target - 0.55 * gain[:, None]).clip(-LIMIT, LIMIT)
    x = np.column_stack([(src + 4) / 3, controls(ac, vis, phone)])
    data = np.column_stack([x, residual, reliable]).astype(np.float32)
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite training data for " + key)
    if timing:
        return data, np.column_stack([mapped, speed]).astype(np.float32)
    return data


def gather(work, refs, jobs, workers):
    tasks = [(work, refs, f"{g}_{i:03}") for g in SPEAKERS for i, _ in jobs]
    with ProcessPoolExecutor(workers) as pool:
        arrays = list(pool.map(measure, tasks, chunksize=5))
    return np.vstack(arrays), np.array([len(a) for a in arrays])


def network():
    import torch
    from torch import nn

    class Block(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.dw = nn.Conv1d(DIM, DIM, 3, groups=DIM, dilation=d, padding=d)
            self.norm = nn.LayerNorm(DIM, eps=1e-6)
            self.pw1 = nn.Linear(DIM, 2 * DIM)
            self.pw2 = nn.Linear(2 * DIM, DIM)
            self.gamma = nn.Parameter(torch.full((DIM,), 0.1))

        def forward(self, x):
            h = self.dw(x.transpose(1, 2)).transpose(1, 2)
            h = self.pw2(nn.functional.gelu(self.pw1(self.norm(h))))
            return x + self.gamma * h

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Conv1d(CHANNELS, DIM, 3, padding=1)
            self.norm0 = nn.LayerNorm(DIM, eps=1e-6)
            self.blocks = nn.Sequential(*[Block(1 << (i % 4)) for i in range(LAYERS)])
            self.norm1 = nn.LayerNorm(DIM, eps=1e-6)
            self.head = nn.Linear(DIM, BANDS)
            with torch.no_grad():
                self.head.weight.mul_(0.1)
                self.head.bias.zero_()

        def forward(self, x):
            h = self.norm0(self.stem(x.transpose(1, 2)).transpose(1, 2))
            return LIMIT * torch.tanh(self.head(self.norm1(self.blocks(h))))

    return Net()


def export(model, strength):
    """Encode the shared TTSO v2 payload. Major matrices use signed int8."""
    data = bytearray(struct.pack("<4sIBBHfff", b"TTSO", 2, 2, LAYERS, DIM, LIMIT, F0_REF, strength))

    def floats(t):
        v = t.detach().cpu().numpy().astype("<f4")
        if not np.isfinite(v).all():
            raise ValueError("Nonfinite weights")
        data.extend(v.tobytes())

    def layer(module, quantized=False):
        w = module.weight
        if quantized:
            w = w.flatten(1)
            scale = w.detach().abs().amax(1).clamp_min(1e-8) / 127.0
            data.extend(
                (w.detach() / scale[:, None])
                .round()
                .clamp(-127, 127)
                .cpu()
                .numpy()
                .astype("i1")
                .tobytes()
            )
            floats(scale)
        else:
            floats(w)
        floats(module.bias)

    layer(model.stem, True)
    layer(model.norm0)
    for block in model.blocks:
        layer(block.dw)
        layer(block.norm)
        layer(block.pw1, True)
        layer(block.pw2, True)
        floats(block.gamma)
    layer(model.norm1)
    layer(model.head, True)
    if len(data) >= 1_000_000:
        raise ValueError("Model exceeds 1 MB")
    return bytes(data)


def train(work, device, epochs, strength):
    import torch

    torch.manual_seed(3501)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    with np.load(work / "sequences.npz") as data:
        rows = torch.from_numpy(data["rows"]).to(device)
        lengths = torch.from_numpy(data["lengths"]).to(device)
    if not len(rows) or lengths.sum() != len(rows) or rows[:, -1].sum() < 1000:
        raise ValueError("Insufficient aligned speech")
    model = network().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.01)
    # Stop at epoch 10 of a 24-epoch schedule to preserve consonant clarity.
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(epochs, 24), eta_min=0.00008)
    print("frames", len(rows), "reliable", int(rows[:, -1].sum()), device, flush=True)
    # 1 s crops. Avoid crossing sentence boundaries or learning from padding.
    width = 200
    count = 64
    positions = torch.arange(width, device=device)
    starts = lengths.cumsum(0) - lengths
    sentences = torch.repeat_interleave(
        torch.arange(len(lengths), device=device), (lengths + width - 1) // width
    )
    for epoch in range(epochs):
        mean = rows.new_tensor(0.0)
        order = sentences[torch.randperm(len(sentences), device=device)]
        for ids in order.split(count):
            n = lengths[ids]
            offset = (torch.rand(len(ids), device=device) * (n - width + 1).clamp_min(1)).long()
            valid = positions[None, :] < n[:, None]
            ix = (starts[ids] + offset)[:, None] + positions
            batch = rows[ix.clamp_max(len(rows) - 1)] * valid.unsqueeze(-1)
            x, y, mask = torch.split(batch, [CHANNELS, BANDS, 1], dim=-1)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, enabled=device.type == "cuda", dtype=torch.bfloat16
            ):
                pred = model(x)
            residual = pred.float() - y
            loss = (mask * torch.sqrt(residual.square() + 0.04)).sum() / (
                BANDS * mask.sum().clamp_min(1)
            )
            # Limit rapid gain changes that can create audible frame boundaries.
            loss = loss + 0.10 * pred.float().diff(dim=1).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            mean += loss.detach() * len(ids)
        schedule.step()
        print(epoch + 1, "loss", round(mean.item() / len(sentences), 5), flush=True)
    blob = export(model, strength)
    (work / "tract.ttso").write_bytes(blob)
    print("TTSO", len(blob), "bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("refs", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--wasm", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, default=ROOT / "profiles")
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--refit", action="store_true")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--strength", type=float, default=0.38)
    parser.add_argument("--device")
    args = parser.parse_args()
    if args.workers < 1 or args.epochs < 1 or not 0 <= args.strength <= 1:
        parser.error("Expected positive epochs and workers and a strength in 0..1")
    if not args.refit:
        args.work.mkdir(exist_ok=False, parents=True)
        jobs, workers = render_training(args, "--detail")
        rows, lengths = gather(args.work, args.refs, jobs, workers)
        np.savez(args.work / "sequences.npz", rows=rows, lengths=lengths)
        del rows
    train(args.work, args.device, args.epochs, args.strength)


if __name__ == "__main__":
    main()
