"""Train the context-dependent vocal-fold source with aligned Qwen3-TTS speech.

Use prepare_characters.py with a full v5 or v6 overlay and the preceding engine.
Only checked training recordings are accepted. The unit of inference is
one voiced 5 ms frame, including a short window of articulatory context.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.fft import rfft
from scipy.signal import sosfilt
import soundfile as sf

from fit_connected import character_recordings
from fit_glottis import ROOT, RATE, WIN, HIGH_PASS, SPEAKERS, controls, periodic, pulses
from fit_tract_filter import PHONES

HOP = 120
WIDTHS = (88, 128, 128, 128, 80)
SIZE = sum((a + 8) * b for a, b in zip(WIDTHS, WIDTHS[1:]))
# Residuals in dB. First eight partials, high-frequency energy in three
# bands, energy between partials in those bands, level, and periodicity.
SCALES = np.array([4, 5, 6, 7, 8, 8, 8, 8, 6, 7, 9, 6, 6, 6, 5, 6])


def features(work, key, cfg):
    ac = np.fromfile(work / (key + ".ac"), "<f4").reshape(-1, 6)
    jaw = np.fromfile(work / (key + ".vis"), "<f4").reshape(-1, 9)[:, 0]
    f0, f1, f2, f3, voice, noise = ac.T
    context = np.column_stack(
        [
            3 * np.log2(f0.clip(50) / cfg["pitchHz"]),
            (f1 - 550) / 320,
            (f2 - 1650) / 800,
            (f3 - 2600) / 600,
            2 * voice - 1,
            2 * noise - 1,
            2 * jaw - 1,
        ]
    )
    phones = np.zeros(len(ac), dtype=int)
    for ph, start, end in json.loads((work / (key + ".phones.json")).read_text()):
        phones[start:end] = PHONES.index(ph)
    stress = np.zeros(len(ac))
    for _, flag, a, b in json.loads((work / (key + ".json")).read_text()):
        stress[round(200 * a) : round(200 * b)] = flag
    splits = np.r_[0, np.flatnonzero(np.diff(phones)) + 1, len(ac)]
    length = np.repeat(np.diff(splits), np.diff(splits))
    indices = np.arange(len(ac))
    place = (2 * (indices - np.repeat(splits[:-1], np.diff(splits))) + 1) / length - 1
    x = np.column_stack(
        [
            np.tile(controls(cfg), (len(ac), 1)),
            np.eye(len(PHONES))[phones],
            *[
                context[(indices + offset).clip(0, len(ac) - 1)]
                for offset in (-16, -5, 0, 5, 16)
            ],
            place,
            (length - 24) / 16,
            stress,
            2 * indices / len(ac) - 1,
        ]
    )
    return x.clip(-2, 2), phones, length, voice


def windows(audio, samples, female):
    filtered = sosfilt(HIGH_PASS, audio)
    frames = (
        np.lib.stride_tricks.sliding_window_view(
            np.pad(filtered, len(WIN) // 2), len(WIN)
        )[samples]
        * WIN
    )
    f0, conf = periodic(frames, female)
    db = 20 * np.log10(frames.std(1).clip(1e-8))
    return frames, f0, conf, db - np.percentile(db, 90)


def colour(
    frames, hz, confidence, level, *, ranges=((1100, 2600), (2600, 4500), (4500, 8000))
):
    # Measure partials at each signal's own pitch. Smooth amplitude
    # around the peaks. Restrict comparisons to a common physical band.
    fft = 2048
    power = abs(rfft(frames, fft)) ** 2
    h = np.arange(1, 129) * hz[:, None]

    def sample(freq):
        at = (freq * fft / RATE).clip(0, fft // 2 - 1)
        i = at.astype(int)
        rows = np.arange(len(frames))[:, None]
        return power[rows, i] + (at - i) * (power[rows, i + 1] - power[rows, i])

    peak = sample(h)
    valley = (sample(h - hz[:, None] / 2) + sample(h + hz[:, None] / 2)) / 2
    return harmonic_levels(h, peak, valley, level, confidence, ranges)


def harmonic_levels(h, peak, valley, level, confidence, ranges):
    total = peak[:, :4].sum(1).clip(1e-8)
    harmonic = 10 * np.log10(peak[:, :8] / total[:, None] + 1e-5)
    bands, between = [], []
    for lo, hi in ranges:
        w = np.clip(np.minimum(h - lo, hi - h) / 300 + 0.5, 0, 1)
        e = (peak * w).sum(1).clip(1e-10)
        bands.append(10 * np.log10(e / total + 1e-6))
        between.append(10 * np.log10((valley * w).sum(1) / e + 1e-5))
    return np.column_stack(
        [
            harmonic,
            *bands,
            *between,
            level,
            10 * np.log10((1 - confidence).clip(0.005, 1)),
        ]
    )


def aligned_frames(job, analyse=windows):
    work, refs, key, cfg, timing, digest = job
    wav = refs / (key + ".wav")
    if hashlib.sha256(wav.read_bytes()).hexdigest() != digest:
        raise ValueError("Teacher checksum mismatch for " + key)
    ref, sr = sf.read(wav)
    wave = np.fromfile(work / (key + ".f32"), "<f4")
    x, phone, length, voice = features(work, key, cfg)
    if (
        sr != RATE
        or ref.ndim != 1
        or len(wave) != len(x) * HOP
        or len(x) != len(timing)
    ):
        raise ValueError("Invalid recording pair: " + key)
    mapped, speed = timing.T
    vowel = (phone >= 1) & (phone <= 16)
    frames = np.flatnonzero(
        (vowel | (phone >= PHONES.index("M")))
        & (voice > 0.2)
        & (mapped > 0.025)
        & (mapped < len(ref) / RATE - 0.025)
        & (speed > 0.35)
        & (speed < 2.5)
    )
    if len(frames) < 3:
        return None
    female = cfg["gender"] == "female"
    a = analyse(wave, frames * HOP, female)
    b = analyse(ref, np.rint(mapped[frames] * RATE).astype(int), female)
    good = (a[2] > 0.71) & (b[2] > 0.74) & (a[3] > -17) & (b[3] > -18)
    if good.sum() < 3:
        return None
    ii = frames[good]
    long = vowel[ii] & (length[ii] >= 26)
    # Identify 5 and 25 ms pairs strictly within the same voiced phone.
    runs = np.cumsum(np.r_[True, phone[1:] != phone[:-1]])
    links = []
    for lag in (1, 5):
        valid = np.zeros(len(ii), dtype=bool)
        valid[lag:] = (ii[lag:] - ii[:-lag]) == lag
        valid[lag:] &= runs[ii[lag:]] == runs[ii[:-lag]]
        links.append(valid)
    return a, b, good, x[ii], long, links


def extract(job):
    pair = aligned_frames(job)
    if pair is None:
        return None
    a, b, good, x, long, links = pair
    delta = (colour(*b) - colour(*a)) / SCALES
    targets = pulses(b[0][good], b[1][good])
    return np.column_stack([x, targets, delta[good].clip(-2, 2), long, *links]).astype(
        "f"
    )


def collect(work, refs, workers, *, extractor=extract, outputs=WIDTHS[-1]):
    keys = character_recordings(refs)
    rows = json.loads((refs / "manifest.json").read_text())
    with np.load(work / "sequences.npz") as data:
        if data["overlay_version"] not in (5, 6) or not np.array_equal(
            data["keys"], [f"{v}_{i:03}" for v, i in keys]
        ):
            raise ValueError("Expected aligned v5 or v6 training clips")
        spans = np.split(data["timing"], np.cumsum(data["lengths"])[:-1])
    jobs = []
    for (v, i), timing in zip(keys, spans, strict=True):
        cfg = json.loads((ROOT / f"profiles/qwen_{SPEAKERS[v]}.json").read_text())
        jobs.append((work, refs, f"{v}_{i:03}", cfg, timing, rows[i][v]["sha256"]))
    with ProcessPoolExecutor(workers) as pool:
        clips = [a for a in pool.map(extractor, jobs, chunksize=6) if a is not None]
    data = np.vstack(clips)
    if not np.isfinite(data).all() or data.shape[1] != WIDTHS[0] + outputs + 3:
        raise ValueError("Invalid source targets")
    print(
        work,
        len(clips),
        "clips",
        len(data),
        "frames",
        int(data[:, -3].sum()),
        "held",
        flush=True,
    )
    return data


def unpack(blob):
    if len(blob) != SIZE:
        raise ValueError("Invalid context network size")
    pos = 0
    layers = []
    for n, m in zip(WIDTHS, WIDTHS[1:]):
        q = np.frombuffer(blob, "i1", n * m, offset=pos).reshape(m, n)
        pos += n * m
        scale, bias = np.frombuffer(blob, "<f4", 2 * m, offset=pos).reshape(2, m)
        pos += 8 * m
        if (scale <= 0).any() or not (
            np.isfinite(scale).all() and np.isfinite(bias).all()
        ):
            raise ValueError("Invalid context model")
        layers.append((q * scale[:, None], bias.copy()))
    return layers


def train(data, output, epochs=12, device="cpu", save=()):
    import torch
    from torch import nn
    from torch.nn import functional as F
    from fit_drive import pack

    torch.manual_seed(5613)
    if epochs < 1:
        raise ValueError("Need at least one training epoch")
    model = nn.Sequential(
        nn.Linear(88, 128),
        nn.Tanh(),
        nn.Linear(128, 128),
        nn.Tanh(),
        nn.Linear(128, 128),
        nn.Tanh(),
        nn.Linear(128, 80),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0022)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=0.00016
    )
    both = torch.tensor(data, device=device)
    x, y, c, hold, short, long = both.split([88, 64, 16, 1, 1, 1], dim=-1)
    print(len(data), "voiced frames,", int(hold.sum()), "from long vowels", flush=True)

    # Pulse shape, harmonic envelope, mixed excitation and local movement
    # are supervised simultaneously. Adjacent observations never cross
    # an unvoiced boundary or extend into a different clip.
    def spectrum(rate):
        return torch.log1p(torch.fft.rfft(rate, dim=1).abs()[:, 1:30])

    spec = torch.cat([spectrum(v) for v in y.split(4096)])
    for epoch in range(epochs):
        for ix in torch.randperm(len(data), device=device).split(1536):
            lag = 1 if epoch % 2 == 0 else 5
            mask = (short if lag == 1 else long)[ix]
            j = torch.cat((ix, (ix - lag).clamp_min(0)))
            k = x[j]
            # The same perturbation on both sides of a pair prevents
            # the motion loss from learning to turn input noise into buzz.
            perturb = 0.026 * torch.randn_like(k[: len(ix)])
            pred, ac = model(k + perturb.repeat(2, 1)).split([64, 16], dim=-1)
            level = pred.mean(1, keepdim=True)
            power = (pred - level).square().mean(1, keepdim=True)
            rate = (pred - level) / power.clamp_min(1.0e-6).sqrt()
            bands = spectrum(rate)
            weight = 1 + 0.65 * hold[j]
            pulse = (rate - y[j]).square().mean(1, keepdim=True)
            env = (bands - spec[j]).square().mean(1, keepdim=True)
            fit = F.smooth_l1_loss(ac, c[j], beta=0.55, reduction="none").mean(
                1, keepdim=True
            )
            loss = (weight * (pulse + 0.55 * env + 0.42 * fit)).mean()
            loss = loss + 0.012 * (level.square() + (power - 1).square()).mean()
            delta = torch.cat((bands[:, :12] - spec[j, :12], ac - c[j]), dim=1)
            a, b = delta.chunk(2)
            diff = F.smooth_l1_loss(a, b, beta=0.24, reduction="none")
            loss = loss + 0.23 * (diff * mask).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.5, error_if_nonfinite=True
            )
            optimizer.step()
        scheduler.step()
        if (epoch + 1) % 5 == 0 or epoch + 1 in save or epoch == 0:
            print("epoch", epoch + 1, "batch loss", round(loss.item(), 5), flush=True)
        if epoch + 1 == epochs or epoch + 1 in save:
            blob = pack(model, expected_size=SIZE)
            unpack(blob)
            dest = (
                output
                if epoch + 1 == epochs
                else output.with_suffix(f".{epoch + 1}.bin")
            )
            dest.write_bytes(blob)
            print("Export", dest, len(blob), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--pair",
        nargs=2,
        type=Path,
        action="append",
        required=True,
        metavar=("WORK", "REFS"),
    )
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--save", type=int, nargs="*", default=[])
    args = parser.parse_args()
    seen = set()
    for _, refs in args.pair:
        for text in json.loads((refs / "lines.json").read_text()):
            key = " ".join(text.lower().split())
            if key in seen:
                raise ValueError("Repeated prompt across corpora")
            seen.add(key)
    data = np.vstack([collect(work, refs, args.workers) for work, refs in args.pair])
    train(data, args.output, args.epochs, args.device, args.save)


if __name__ == "__main__":
    main()
