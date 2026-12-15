"""Train a small conditional model of motion within a voiced vowel.

Use prepare_characters.py with a full v5 or v6 overlay on the previous build.
The renderer and the teacher may have different pitches and vowel lengths.
Measure their trajectories separately on the interior of each matched vowel.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.fft import rfft
from scipy.ndimage import gaussian_filter1d
from scipy.signal import sosfilt
import soundfile as sf

from fit_connected import character_recordings
from fit_glottis import (
    ROOT,
    SPEAKERS,
    RATE,
    HIGH_PASS,
    WIN,
    controls,
    periodic,
    pulses,
)

STEPS, CHANNELS, MODES = 13, 7, 16
OUTPUTS = STEPS * CHANNELS
SIZE = 7360
# Semitones, dB of level, dB of H1..4, radians of relative H2 phase.
SCALE = np.array([1.2, 2.0, 0.7, 1.6, 2.4, 2.8, 0.30])


def trajectory(audio, spans, female, source):
    offsets = np.linspace(0.08, 0.92, STEPS)
    centres = spans[:, :1] + offsets * np.diff(spans)
    indices = np.rint(RATE * centres).astype(int).ravel()
    frames = (
        np.lib.stride_tricks.sliding_window_view(
            np.pad(sosfilt(HIGH_PASS, audio), len(WIN) // 2), len(WIN)
        )[indices]
        * WIN
    )
    hz, confidence = periodic(frames, female)
    levels = 20 * np.log10(frames.std(1).clip(1e-8))
    healthy = (confidence > 0.75) & (levels > np.max(levels) - 21)
    pitch = 12 * np.log2(hz)
    y = [pitch, levels]
    if source:
        # Work with partials rather than averaging independent phase-aligned
        # pulses. Polarity and small closure registration shifts are ambiguous
        # after inverse filtering. Eliminate the latter with a relative phase.
        spectrum = rfft(pulses(frames, hz))[:, 1:5]
        amplitudes = 20 * np.log10(np.abs(spectrum).clip(0.5))
        y.extend(amplitudes.T)
        phase = np.angle(spectrum[:, 1]) - 2 * np.angle(spectrum[:, 0])
        z = np.exp(1j * phase.reshape(-1, STEPS))
        # Remove polarity flips by choosing the closest equivalent modulo pi.
        # Follow the nearest branch between adjacent observations. Limit
        # unreliable jumps when the second harmonic nearly disappears.
        step = 0.5 * np.angle((z[:, 1:] * z[:, :-1].conj()) ** 2)
        track = np.pad(np.cumsum(step.clip(-0.5, 0.5), axis=1), ((0, 0), (1, 0)))
        y.append((track - track.mean(axis=1, keepdims=True)).ravel())
    y = np.stack(y, axis=1).reshape(len(spans), STEPS, -1)
    good = healthy.reshape(-1, STEPS).sum(1) >= STEPS - 2
    good &= np.max(np.abs(np.diff(y[:, :, 0])), axis=1) < 2.2
    return y, good


def clip(job):
    key, cfg, work, refs, timing, digest = job
    wav = refs / (key + ".wav")
    if hashlib.sha256(wav.read_bytes()).hexdigest() != digest:
        raise ValueError("Checksum mismatch for " + key)
    teacher, sr = sf.read(wav)
    student = np.fromfile(work / (key + ".f32"), "<f4")
    ac = np.fromfile(work / (key + ".ac"), "<f4").reshape(-1, 6)
    if (
        sr != RATE
        or teacher.ndim != 1
        or len(ac) != len(timing)
        or len(student) != len(ac) * 120
    ):
        raise ValueError("Invalid training pair " + key)
    meta = json.loads((work / (key + ".json")).read_text())
    inputs, times = [], []
    for j, (_, stress, on, off) in enumerate(meta):
        a, b = round(200 * on), round(200 * off)
        n = b - a
        if n < 18 or n > 96 or b >= len(ac):
            continue
        left, right = timing[[a, b], 0]
        if not (
            0 <= left < right < len(teacher) / RATE
            and 0.08 <= right - left <= 0.48
            and 0.5 <= (right - left) / (off - on) <= 2.1
        ):
            continue
        lo, mid, hi = ac[[a + n // 5, a + n // 2, a + 4 * n // 5]]
        pitch = 12 * np.log2(np.maximum(50, [lo[0], mid[0], hi[0]]) / cfg["pitchHz"])
        x = [
            *controls(cfg),
            (n - 30) / 16,
            2 * stress - 1,
            1 if j + 1 == len(meta) else -1,
            pitch[1] / 6,
            (pitch[2] - pitch[0]) / 3,
            (pitch[1] - pitch.mean()) / 1.5,
            (mid[1] - 550) / 300,
            (mid[2] - 1650) / 800,
            (hi[1] - lo[1]) / 260,
            (hi[2] - lo[2]) / 600,
            (mid[4] - 0.65) * 3,
            (hi[4] - lo[4]) * 3,
        ]
        inputs.append(x)
        times.append([on, off, left, right])
    if not times:
        return []
    female = cfg["gender"] == "female"
    times = np.array(times)
    y, ok = trajectory(teacher, times[:, 2:], female, True)
    z, voiced = trajectory(student, times[:, :2], female, False)
    return [(inputs[i], y[i], z[i]) for i in np.flatnonzero(ok & voiced)]


def collect(pairs, workers):
    jobs, seen = [], set()
    for work, refs in pairs:
        rows = json.loads((refs / "manifest.json").read_text())
        keys = character_recordings(refs)
        for row in rows:
            text = " ".join(row["text"].lower().split())
            if text in seen:
                raise ValueError("Repeated character prompt across sets")
            seen.add(text)
        with np.load(work / "sequences.npz") as data:
            if data["overlay_version"] not in (5, 6) or not np.array_equal(
                data["keys"], [f"{s}_{i:03}" for s, i in keys]
            ):
                raise ValueError("Expected aligned v5 or v6 training clips")
            spans = np.split(data["timing"], np.cumsum(data["lengths"])[:-1])
        for (speaker, index), timing in zip(keys, spans, strict=True):
            name = SPEAKERS[speaker]
            cfg = json.loads((ROOT / f"profiles/qwen_{name}.json").read_text())
            jobs.append(
                (
                    f"{speaker}_{index:03}",
                    cfg,
                    work,
                    refs,
                    timing,
                    rows[index][speaker]["sha256"],
                )
            )
    counts = dict.fromkeys(SPEAKERS, 0)
    rows = []
    with ThreadPoolExecutor(workers) as pool:
        for job, batch in zip(jobs, pool.map(clip, jobs), strict=True):
            counts[job[0].rsplit("_", 1)[0]] += len(batch)
            rows.extend(batch)
    print("Matched training vowels", len(rows), counts, flush=True)
    if min(counts.values()) == 0:
        raise ValueError("Need matched vowels for every speaker")
    x, y, z = map(np.stack, zip(*rows))
    return x.clip(-2, 2), y, z


def targets(y, student):
    """Separate predictable motion and the joint distribution of fluctuations."""

    def centre(v):
        return v - v.mean(1, keepdims=True)

    z = centre(student) / SCALE[:2]
    teacher = centre((y - np.median(y, axis=1, keepdims=True)) / SCALE)
    teacher = centre(teacher.clip(-2.8, 2.8))
    mean = teacher.copy()
    mean[:, :, :2] -= z.clip(-2.8, 2.8)
    mean = centre(gaussian_filter1d(mean, 0.85, axis=1))
    # Keep the authored glide. Fit the smaller, faster departures from
    # a straight line across each vowel, including cross-harmonic movement.
    t = np.linspace(-1, 1, STEPS)
    residual = teacher - t[None, :, None] * (
        (teacher * t[None, :, None]).sum(axis=1, keepdims=True) / (t @ t)
    )
    residual = residual.reshape(len(y), OUTPUTS)
    residual -= residual.mean(0)
    eig, vectors = np.linalg.eigh(residual.T @ residual / len(y))
    scale = np.sqrt(eig[-MODES:].clip(1e-8))
    basis = vectors[:, -MODES:] * scale
    latent = residual @ vectors[:, -MODES:] / scale
    print("Variance in 16 motion modes", round(eig[-MODES:].sum() / eig.sum(), 4))
    return mean.reshape(len(y), OUTPUTS), basis, latent


def train(x, y, z):
    import torch
    from torch import nn
    from fit_drive import pack

    torch.manual_seed(5541)
    mean, weights, latent = targets(y, z)
    # Fit the conditional scale of each mode with Gaussian likelihood.
    # The browser samples one set of amplitudes per vowel, never per hop.
    x, mean, latent = (
        torch.tensor(a, dtype=torch.float32) for a in (x, mean, latent.clip(-3, 3))
    )
    net = nn.Sequential(nn.Linear(20, 32), nn.Tanh(), nn.Linear(32, OUTPUTS + MODES))
    basis = nn.Linear(MODES, OUTPUTS)
    with torch.no_grad():
        basis.weight.copy_(torch.from_numpy(weights))
        basis.bias.zero_()
    opt = torch.optim.AdamW(net.parameters(), lr=0.009, weight_decay=0.06)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 40)
    for _ in range(40):
        for ix in torch.randperm(len(x)).split(128):
            pred = net(x[ix] + 0.06 * torch.randn_like(x[ix]))
            mu, log = pred.split([OUTPUTS, MODES], dim=1)
            level = log.clamp(-1, 0.65)
            nll = 0.5 * (latent[ix] * (-level).exp()).square() + level
            loss = nn.functional.smooth_l1_loss(mu, mean[ix]) + 0.18 * nll.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        schedule.step()
    return pack([net[0], net[2], basis], expected_size=SIZE)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--pair",
        nargs=2,
        type=Path,
        action="append",
        required=True,
        metavar=("WORK", "REFS"),
    )
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    blob = train(*collect(args.pair, args.workers))
    args.output.write_bytes(blob)
    print("Vibration model bytes", len(blob))


if __name__ == "__main__":
    main()
