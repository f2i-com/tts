"""Train the TTSO v4 pulse model against paired physical and Qwen speech.

First run fit_tract_overlay.py, then use its output directory as work.
The optional WavLM feature loss is offline and adds no deployment dependencies.
"""

from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import struct
import numpy as np
import soundfile as sf
from scipy.fft import rfft, irfft
from scipy.signal import resample_poly
from scipy.ndimage import gaussian_filter1d

import align
import fit_tract_overlay as base
from pack_tract import extract_base, pack_matrix

SR, HOP = base.SR, base.HOP
WIN = 1056
HANN = np.hanning(WIN)
NFFT = WIN * 2
LAG_GAIN = irfft(abs(rfft(HANN, NFFT)) ** 2)[:WIN]
FREQ = np.fft.rfftfreq(NFFT, 1 / SR)
EDGES = [60, 900, 1900, 3500, 4800, 8000]


def analyse(x, gender):
    """Measure pitch-synchronous energy and periodicity every 5 ms."""
    y = np.lib.stride_tricks.sliding_window_view(np.pad(x, WIN // 2), WIN)[::HOP] * HANN
    spectrum = rfft(y, NFFT)
    power = abs(spectrum) ** 2
    energy = (y * y).sum(1)
    lo, hi = (60, 280) if gender == "male" else (100, 420)
    lags = np.arange(round(SR / hi) - 1, round(SR / lo) + 2)
    ac = irfft(power)[:, lags] / (energy[:, None] + 1e-15) * LAG_GAIN[0] / LAG_GAIN[lags]
    # Prefer the first matching period over its multiples.
    peak = 1 + np.argmax(ac[:, 1:-1] - 0.12 * np.linspace(0, 1, len(lags) - 2), axis=1)
    a, b, c = ac[np.arange(len(y))[:, None], peak[:, None] + np.arange(-1, 2)].T
    delay = lags[peak] + (0.5 * (c - a) / np.maximum(1.0e-12, 2 * b - a - c)).clip(-0.5, 0.5)
    f0 = SR / delay
    corr = np.cos((2 * np.pi / SR) * delay[:, None] * FREQ)
    gain = LAG_GAIN[0] / np.interp(delay, lags, LAG_GAIN[lags])
    ratios = []
    for low, high in zip(EDGES, EDGES[1:]):
        s = slice(*np.searchsorted(FREQ, [low, high]))
        p = power[:, s]
        ratios.append(((p * corr[:, s]).sum(1) * gain / (p.sum(1) + 1e-12)).clip(-0.2, 1))
    # Sub-bin interpolation of the first four partials, relative to RMS.
    idx = f0[:, None] * (NFFT / SR) * np.arange(1, 5)
    k = idx.astype(int)
    i = np.arange(len(y))[:, None]
    amp = power[i, k] * (k + 1 - idx) + power[i, k + 1] * (idx - k)
    harmonic = 0.5 * np.log((1e-12 + amp) / (1e-12 + energy[:, None] * WIN / 3))
    # The time origin is the centre of the analysis window. Compensating
    # before interpolation avoids phase cancellation between adjacent bins.
    a = spectrum[i, k] * (1j**k)
    b1 = spectrum[i, k + 1] * (1j ** (k + 1))
    angles = np.angle(a * (k + 1 - idx) + b1 * (idx - k))
    relative = angles[:, 1:] - angles[:, :1] * np.arange(2, 5)
    level = 0.5 * np.log(energy + 1e-12)
    return np.column_stack(
        [
            b.clip(0, 1),
            np.log(f0),
            level - np.percentile(level, 85),
            *ratios,
            harmonic.clip(-5, 1),
            np.cos(relative),
            np.sin(relative),
        ]
    )


def measure(job):
    work, refs, gender, n = job
    key = f"{gender}_{n:03}"
    src = np.fromfile(work / (key + ".f32"), "<f4")
    ref, rate = sf.read(refs / (key + ".wav"))
    if rate != SR or ref.ndim != 1 or len(src) % HOP:
        raise ValueError(f"Expected paired mono 24 kHz audio for {key}")
    warp = align.warp(resample_poly(src, 2, 3), 16000, resample_poly(ref, 2, 3), 16000)
    t = np.arange(len(src) // HOP) * HOP / SR
    mapped = warp(t[:, None] - 0.0125 + np.arange(-2, 3) * 0.010).mean(1) + 0.0125
    x = analyse(src, gender)[:-1]
    y = analyse(ref, gender)
    axis = np.arange(len(y)) * HOP / SR
    return np.column_stack([x, *[np.interp(mapped, axis, v) for v in y.T]]).astype(np.float32)


def gather(work, refs, workers):
    jobs = [(work, refs, g, n) for g, n in recordings(refs)]
    with ProcessPoolExecutor(workers) as pool:
        arrays = list(pool.map(measure, jobs, chunksize=4))
    with np.load(work / "sequences.npz") as data:
        if not np.array_equal(data["lengths"], [len(x) for x in arrays]):
            raise ValueError("Mismatched training utterances")
    return np.vstack(arrays)


INPUTS = 200
HIDDEN = 216
OUTPUTS = 16


def unpack(raw):
    """Read the exact quantized v2 trunk used by the browser, excluding any previous extension."""
    import torch

    if int.from_bytes(raw[4:8], "little") in (5, 6):
        raw = extract_base(raw)
    net = base.network().eval()
    pos = 24
    magic, version, gender, layers, dim = struct.unpack_from("<4sIBBH", raw)
    expected = (b"TTSO", 2, base.LAYERS, base.DIM)
    if (magic, gender, layers, dim) != expected or version not in (2, 3, 4):
        raise ValueError("Expected a shared physical TTSO")

    def read(dtype, n):
        nonlocal pos
        a = np.frombuffer(raw, dtype, n, pos)
        pos += a.nbytes
        return torch.tensor(a.copy())

    def floats(t):
        t.copy_(read("<f4", t.numel()).view_as(t))

    def layer(m, q=False):
        if q:
            n = len(m.bias)
            q8 = read("i1", m.weight.numel()).reshape(n, -1)
            m.weight.copy_((q8 * read("<f4", n)[:, None]).view_as(m.weight))
        else:
            floats(m.weight)
        floats(m.bias)

    with torch.no_grad():
        layer(net.stem, True)
        layer(net.norm0)
        for b in net.blocks:
            layer(b.dw)
            layer(b.norm)
            layer(b.pw1, True)
            layer(b.pw2, True)
            floats(b.gamma)
        layer(net.norm1)
        layer(net.head, True)
    return net, raw[:pos]


def network():
    from torch import nn

    return nn.Sequential(nn.Linear(INPUTS, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, OUTPUTS))


def checked_size(blob, sustain=None, *, phonation=None):
    """Count the overlay and shared embedded weights, substituting any new exports."""
    replacements = {"render/sustain.bin": sustain, "render/phonation.bin": phonation}
    total = len(blob)
    for name in json.loads(Path(__file__).with_name("voice_weights.json").read_text()):
        candidate = replacements.get(name)
        size = (base.ROOT / "src" / name).stat().st_size if candidate is None else len(candidate)
        if not size:
            raise ValueError(f"Empty embedded weights: {name}")
        total += size
    if total >= 5_000_000:
        raise ValueError(f"Combined physical model must be under 5 MB ({total} bytes)")
    return total


def export(trunk, head):
    blob = bytearray(trunk)
    struct.pack_into("<I", blob, 4, 4)
    for m in [head[0], head[2]]:
        codes, scales = pack_matrix(m.weight.detach().cpu().numpy())
        bias = m.bias.detach().cpu().numpy().astype("<f4")
        if not np.isfinite(bias).all():
            raise ValueError("Non-finite excitation bias")
        blob.extend(codes)
        blob.extend(scales.tobytes())
        blob.extend(bias.tobytes())
    checked_size(blob)
    return bytes(blob)


def inputs(net, rows, lengths, device):
    """Use the frozen speech representation plus the live tract's low spectrum and controls."""
    import torch

    x = torch.as_tensor(rows[:, : base.CHANNELS], device=device)
    net = net.to(device)
    z = x.new_empty(len(x), INPUTS)
    with torch.no_grad():
        offset = 0
        for batch in range(0, len(lengths), 32):
            n = lengths[batch : batch + 32].tolist()
            part = x[offset : offset + sum(n)]
            frames = torch.nn.utils.rnn.pad_sequence(part.split(n), batch_first=True)
            h = net.norm0(net.stem(frames.transpose(1, 2)).transpose(1, 2))
            # Mask the padded tail after every layer, just as in single-sentence inference.
            valid = (
                torch.arange(frames.size(1), device=device)[None, :]
                < torch.tensor(n, device=device)[:, None]
            )
            for block in net.blocks:
                h = block(h * valid[:, :, None])
            h = net.norm1(h)[valid]
            z[offset : offset + sum(n)] = torch.cat((h, part[:, :33], part[:, 48:55]), dim=1)
            offset += sum(n)
    return z


def targets(rows, labels, lengths):
    x, y = np.split(labels, 2, axis=1)
    usable = (
        (rows[:, -1] > 0.5)
        & (rows[:, 49] > 0.3)
        & (x[:, 0] > 0.55)
        & (y[:, 0] > 0.5)
        & (abs(x[:, 1] - y[:, 1]) < 0.48)
    )
    # The frequency mismatch between speakers is not a pitch correction. Learn
    # local pitch inflections, excluding the speaker's mean pitch and slow drift.
    pitch = y[:, 1] - x[:, 1]
    offsets = np.empty_like(pitch)
    start = 0
    for n in lengths:
        s = slice(start, start + n)
        weights = usable[s].astype(float)

        def mean(v):
            return gaussian_filter1d(v, 12.0)

        offsets[s] = pitch[s] - mean(weights * pitch[s]) / mean(weights).clip(0.05)
        start += n
    # The ratio of autocorrelations is the fraction of the periodic component
    # to retain. Discount bands where the input is already largely aperiodic.
    share = (x[:, 4:7] - y[:, 4:7]) / np.maximum(0.48, x[:, 4:7])
    share *= ((x[:, 4:7] - 0.05) / 0.45).clip(0, 1)
    partials = y[:, 8:12] - x[:, 8:12]
    level = y[:, 2] - x[:, 2]
    # Correct for opposite waveform polarity in the recording chain. Complex
    # phase differences avoid discontinuities at the -pi / +pi boundary.
    phase = (y[:, 12:15] + 1j * y[:, 15:18]) * (x[:, 12:15] - 1j * x[:, 15:18]) * [-1, 1, -1]
    return usable, np.column_stack(
        [
            partials.clip(-1.5, 1.5),
            2 * share.clip(-0.25, 0.85),
            level.clip(-1.0, 1.0),
            12 * offsets.clip(-0.1, 0.1),
            3 * (1 - y[:, 0]),
            phase.real,
            phase.imag,
        ]
    ).astype(np.float32)


def train(work, labels, raw, device, epochs, sustain=None):
    import torch

    torch.manual_seed(3611)
    # Use full precision for the pulse fit even after mixed-precision refinement.
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    with np.load(work / "sequences.npz") as a:
        rows, lengths = a["rows"], a["lengths"]
    if sustain is not None:
        with np.load(sustain / "sequences.npz") as a:
            extra, sizes = a["rows"], a["lengths"]
        paired = np.load(sustain / "excitation.npy")
        if len(extra) != len(paired) or sizes.sum() != len(extra):
            raise ValueError("Mismatched sustained excitation cache")
        # Keep the general voice fit, giving the dedicated corpus three
        # presentations per epoch so its small sample count is still useful.
        rows = np.concatenate([rows] + [extra] * 3)
        lengths = np.concatenate([lengths] + [sizes] * 3)
        labels = np.concatenate([labels] + [paired] * 3)
    trunk, raw = unpack(raw)
    if labels.shape != (len(rows), 36) or lengths.sum() != len(rows):
        raise ValueError("Mismatched excitation cache")
    good, labels = targets(rows, labels, lengths)
    print("paired voiced frames", good.sum(), flush=True)
    if good.sum() < 1000 or not np.isfinite(labels).all():
        raise ValueError("Insufficient aligned voiced data")
    x = inputs(trunk, rows, lengths, device)[good]
    y = torch.as_tensor(labels[good], device=device)
    head = network().to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=0.002, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0001)
    for epoch in range(epochs):
        total = x.new_tensor(0.0)
        for idx in torch.randperm(len(x), device=device).split(4096):
            opt.zero_grad(set_to_none=True)
            diff = head(x[idx]) - y[idx]
            loss = torch.sqrt(diff.square() + 0.16).mean()
            loss.backward()
            opt.step()
            total += loss.detach() * len(idx)
        sched.step()
        if epoch % 5 == 0 or epoch == epochs - 1:
            print(epoch + 1, float(total) / len(x), flush=True)
    return export(raw, head)


def recordings(refs):
    """Match the row order in fit_tract_overlay.gather, omitting the held-out sentences in both voices."""
    lines = json.loads((refs / "lines.json").read_text(encoding="utf-8-sig"))
    return [(g, n) for g in base.SPEAKERS for n in range(len(lines)) if n % 5 != 4]


def refine(work, refs, raw, device, steps, seed, sustain=None):
    """Fine-tune the spectral network through differentiable resynthesis.

    WavLM is a frozen, offline perceptual loss. Its weights are never exported.
    Pool each clip before comparing it to account for different phone durations.
    """
    import torch
    import torch.nn.functional as F
    import torchaudio
    from transformers import WavLMForXVector

    torch.manual_seed(seed)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    encoder = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").wavlm
    encoder.encoder.layers = encoder.encoder.layers[:6]
    encoder = encoder.to(device).eval().requires_grad_(False)
    resample = torchaudio.transforms.Resample(SR, 16000).to(device)
    net, _ = unpack(raw)
    net = net.to(device)
    width, batch = 180, 16
    datasets = [(work, refs)]
    if sustain:
        datasets.append(sustain)
    batches, sizes, signals, targets, centres = [], [], [], [], []
    for directory, recordings_path in datasets:
        with np.load(directory / "sequences.npz") as data:
            sizes.append(torch.as_tensor(data["lengths"], device=device))
            batches.append(torch.as_tensor(data["rows"], device=device))
        for g, n in recordings(recordings_path):
            key = f"{g}_{n:03}"
            signals.append(np.fromfile(directory / (key + ".f32"), "<f4"))
            ref, sr = sf.read(recordings_path / (key + ".wav"), dtype="float32")
            if sr != SR or ref.ndim != 1:
                raise ValueError(f"Expected mono 24 kHz speech for {key}")
            targets.append(ref)
            if sustain:
                intervals = json.loads((directory / (key + ".json")).read_text())
                # Explicitly centre half the crops on a sustained vowel. Include
                # multiple occurrences to sample each vowel, even in longer lines.
                for _, _, on, off in intervals:
                    if off - on >= 0.13 - 1e-6:
                        centres.append((len(signals) - 1, round((on + off) * 100)))
    lengths = torch.cat(sizes)
    rows = torch.cat(batches)
    del batches
    if not np.array_equal([len(x) for x in signals], lengths.cpu().numpy() * HOP):
        raise ValueError("Paired waveforms do not match cached control sequences")
    counts = torch.tensor([len(x) for x in targets], device=device)
    src = torch.as_tensor(np.concatenate(signals), device=device)
    dst = torch.as_tensor(np.concatenate(targets), device=device)
    del signals, targets
    starts = lengths.cumsum(0) - lengths
    ref_starts = counts.cumsum(0) - counts
    valid = torch.where((lengths > width) & (counts > width * HOP))[0]
    if not len(valid):
        raise ValueError("Need paired utterances longer than 900 ms")
    if sustain:
        focus = torch.tensor(centres, device=device, dtype=torch.long)
        if not len(focus):
            raise ValueError("No sustained vowels found")
        focus = focus[torch.isin(focus[:, 0], valid)]
        if not len(focus):
            raise ValueError("No sustained vowels in eligible clips")
        # Weight the smaller, dedicated corpus more heavily.
        focus = torch.cat([focus] + [focus[focus[:, 0] >= len(sizes[0])]] * 3)
    # Rust uses triangular interpolation across mel centres. The analysis
    # bank has a different normalization (sums over bins instead of bands).
    mel = 2595 * np.log10(1 + np.linspace(0, SR / 2, 257) / 700)
    centres = np.linspace(0, mel[-1], base.BANDS)
    synthesis = np.maximum(0, 1 - np.abs(mel[:, None] - centres) / (centres[1] * 1.15))
    synthesis /= synthesis.sum(1, keepdims=True) + 1e-6
    bank = torch.tensor(synthesis.T, device=device, dtype=torch.float32)
    weights = torch.tensor(
        np.repeat([1, 0.72, 0.85], [15, 17, 16]), device=device, dtype=torch.float32
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.00009, betas=(0.8, 0.99))
    pos = torch.arange(width, device=device)[None]
    spos = torch.arange(width * HOP, device=device)[None]
    hann = torch.hann_window(480, device=device)

    def features(audio):
        a = resample(audio)
        u = (a - a.mean(1, keepdim=True)) / a.std(dim=1, keepdim=True).clamp(min=1e-5)
        with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.bfloat16):
            out = encoder(u, output_hidden_states=True).hidden_states
            return [F.normalize(v.float(), dim=2) for v in out[::2]]

    def statistics(z):
        return torch.cat((z.mean(1), z.std(1), z.diff(dim=1).std(1)), 1)

    for step in range(steps):
        ids = valid[torch.randint(len(valid), (batch,), device=device)]
        r = torch.rand(batch, device=device)
        if sustain:
            count = batch // 2
            chosen = focus[torch.randint(len(focus), (count,), device=device)]
            ids[:count] = chosen[:, 0]
            shift = (r[:count] - 0.5) * 40
            r[:count] = ((chosen[:, 1] + shift - width / 2) / (lengths[ids[:count]] - width)).clamp(
                0, 1 - 1e-6
            )
        off = starts[ids] + (r * (lengths[ids] - width + 1)).long()
        sample = rows[off[:, None] + pos]
        wave = src[(off * HOP)[:, None] + spos]
        ref_start = ref_starts[ids] + (r * (counts[ids] - width * HOP + 1)).long()
        ref = dst[ref_start[:, None] + spos]
        bins = torch.stft(wave, 512, HOP, 480, hann, return_complex=True)
        x, label, reliable = sample.split([base.CHANNELS, base.BANDS, 1], dim=2)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.bfloat16):
            out = net(x).float()
        # Fit at a slightly stronger mix than the playback default.
        vowel = x[:, :, 56:72].sum(2, keepdims=True)
        delta = (out * (0.49 * weights) * (1 - 0.32 * vowel)) @ bank
        shaped = bins * torch.cat([delta, delta[:, -1:]], 1).transpose(1, 2).exp()
        audio = torch.istft(shaped, 512, HOP, 480, hann)
        prediction = features(audio)
        with torch.no_grad():
            target = features(ref)
        distance = torch.stack(
            [
                (statistics(u) - statistics(v)).square().sum(1).mean()
                for u, v in zip(prediction, target)
            ]
        )
        aligned = (torch.sqrt((out - label).square() + 0.04) * reliable).mean()
        loss = (
            0.65 * aligned
            + 0.043 * out.square().mean()
            + 0.09 * out.diff(dim=1).square().mean()
            + 1.55 * distance.sum()
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step % 100 == 0:
            print("perceptual", step, round(loss.item(), 5), flush=True)
    return base.export(net, 0.38)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("refs", type=Path)
    parser.add_argument("work", type=Path, help="training directory from fit_tract_overlay.py")
    parser.add_argument("output", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument(
        "--refit", action="store_true", help="Reuse excitation labels for the same training set"
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=1501,
        help="Perceptual training updates (zero skips the WavLM pass)",
    )
    parser.add_argument(
        "--continue-steps",
        type=int,
        default=2000,
        help="Updates after reloading quantized weights, if --steps is positive",
    )
    args = parser.parse_args()
    if min(args.steps, args.continue_steps) < 0:
        parser.error("step counts cannot be negative")
    if min(args.workers, args.epochs) < 1:
        parser.error("workers and epochs must be positive")
    cache = args.work / "excitation.npy"
    trunk = args.work / "tract.ttso"
    if args.output.resolve() == trunk.resolve():
        parser.error("Choose an output distinct from the v2 training checkpoint")
    if not args.refit:
        np.save(cache, gather(args.work, args.refs, args.workers))
    raw = trunk.read_bytes()
    if args.steps:
        raw = refine(args.work, args.refs, raw, args.device, args.steps, 3620)
        # The second pass starts from the actual quantized projection matrices.
        if args.continue_steps:
            raw = refine(args.work, args.refs, raw, args.device, args.continue_steps, 3621)
    blob = train(args.work, np.load(cache), raw, args.device, args.epochs)
    args.output.write_bytes(blob)
    print(args.output, len(blob), "bytes")


if __name__ == "__main__":
    main()
