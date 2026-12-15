"""Learn word timing, pauses, and pitch and level contours from paired Qwen3-TTS.

Build the shared text feature exporter with
cargo build --release --features dev-hooks --example conversation
and run prepare_characters.py with the preceding engine and full v5 or v6 overlay.
Pass one --pair WORK REFS for each collection. Validation lines never enter
the fit, including the per-speaker reference pitch calculation.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter

from fit_connected import character_recordings
from fit_glottis import ROOT, RATE, SPEAKERS, WIN, periodic
from fit_drive import pack

EXPORT = (
    ROOT
    / "target/release/examples"
    / ("conversation.exe" if os.name == "nt" else "conversation")
)
WIDTHS = (56, 40, 24, 12)
SIZE = sum((a + 8) * b for a, b in zip(WIDTHS, WIDTHS[1:]))
# First two controls in log time, next three in semitones, last three in dB.
SCALES = [0.21, 0.68, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 0.42, 0.42, 0.22, 4.0]


def describe(lines, exporter):
    result = subprocess.run(
        [exporter],
        input="".join(t + "\n" for t in lines),
        encoding="utf8",
        stdout=subprocess.PIPE,
        check=True,
    )
    rows = [np.array(json.loads(t)) for t in result.stdout.splitlines()]
    if len(rows) != len(lines) or any(x.ndim != 2 or x.shape[1] != 52 for x in rows):
        raise ValueError("Invalid plan exporter output")
    return rows


def character(c):
    female = c["gender"] == "female"
    return np.clip(
        [
            1 if female else -1,
            (c["expressiveness"] - 1.5) * 5,
            (c["speed"] - 0.98) * 12,
            (c["crispness"] - 1.1) * 18,
        ],
        -1.5,
        1.5,
    )


def track(wave, female):
    # Sample every 5 ms to match the physical frame clock.
    window = (
        np.lib.stride_tricks.sliding_window_view(np.pad(wave, len(WIN) // 2), len(WIN))[
            ::120
        ]
        * WIN
    )
    hz, confidence = periodic(window, female)
    rms = 20 * np.log10(window.std(1).clip(1e-7))
    level = rms - np.quantile(rms, 0.90)
    valid = (confidence > 0.7) & (level > -17)
    times = np.flatnonzero(valid) / 200
    if len(times) < 12:
        return None
    st = median_filter(12 * np.log2(hz[valid]), size=5, mode="nearest")
    return times, np.column_stack([st - np.median(st), level[valid]]), np.median(st)


def delivery(track, spans):
    # Supervise the extent and speed of intonation separately. Matching
    # individual points alone tends to average away expressive accents.
    t, values, _ = track
    st = values[:, 0]
    width = np.diff(np.quantile(st, [0.05, 0.95]))[0]
    step = np.abs(np.diff(np.interp(np.arange(t[0], t[-1], 0.05), t, st)))
    length = np.diff(spans).clip(0.02).sum()
    return np.array(
        [
            np.log(max(width, 2.0)),
            np.log(max(step.mean(), 0.25)),
            np.log(length),
            np.mean(st[t >= t[-1] - 0.065]),
        ]
    )


def anchors(track, spans):
    # Average the voiced neighbourhood, skipping closures and aperiodic tails.
    t, values, _ = track
    starts, ends = spans.T
    length = (ends - starts)[:, None]
    centres = starts[:, None] + length * np.array([0.20, 0.50, 0.80])
    width = (0.19 * length).clip(0.027, 0.080)
    distance = (t - centres[:, :, None]) / width[:, :, None]
    weights = np.exp(-0.5 * distance**2)
    valid = weights.sum(2) >= 1.5
    return (weights @ values) / weights.sum(2, keepdims=True).clip(1e-6), valid


def restore_pauses(wave, spans, mapped):
    """A time warp can assign a long hesitation to a neighbouring syllable."""
    power = (wave[: len(wave) // 120 * 120].reshape(-1, 120) ** 2).mean(1)
    envelope = np.convolve(power, np.full(4, 0.25), mode="same")
    active = np.flatnonzero(envelope > np.quantile(envelope, 0.9) * 0.001)
    gaps = np.flatnonzero(np.diff(active) >= 12)
    if not len(gaps):
        return
    start = (active[gaps] + 1) / 200
    end = active[gaps + 1] / 200
    for i in np.flatnonzero(spans[1:, 0] - spans[:-1, 1] > 0.03):
        centre = (mapped[i, 1] + mapped[i + 1, 0]) * 0.5
        distance = np.maximum(start - centre, centre - end)
        k = np.argmin(distance)
        if (
            distance[k] <= 0.08
            and start[k] > mapped[i, 0] + 0.04
            and end[k] < mapped[i + 1, 1] - 0.04
        ):
            mapped[i, 1], mapped[i + 1, 0] = start[k], end[k]


def measure(job):
    work, refs, key, cfg, text, features, timing, digest = job
    teacher = refs / (key + ".wav")
    if hashlib.sha256(teacher.read_bytes()).hexdigest() != digest:
        raise ValueError("Teacher checksum mismatch " + key)
    y, rate = sf.read(teacher)
    x = np.fromfile(work / (key + ".f32"), "<f4")
    spans = np.array(json.loads((work / (key + ".words.json")).read_text()))
    if (
        rate != RATE
        or y.ndim != 1
        or len(x) != 120 * len(timing)
        or spans.shape != (len(features), 2)
    ):
        raise ValueError("Mismatched recording " + key)
    female = cfg["gender"] == "female"
    a, b = track(x, female), track(y, female)
    if a is None or b is None:
        return None
    mapped = np.interp(spans, np.arange(len(timing)) / 200, timing[:, 0])
    # The silent padding before and after the take is not a word duration.
    mapped[0, 0] = max(mapped[0, 0], b[0][0] - (a[0][0] - spans[0, 0]).clip(0, 0.15))
    mapped[-1, 1] = min(
        mapped[-1, 1], b[0][-1] + (spans[-1, 1] - a[0][-1]).clip(0, 0.20)
    )
    restore_pauses(y, spans, mapped)
    dur = np.diff(spans).ravel()
    other = np.diff(mapped).ravel()
    gaps = np.r_[spans[1:, 0] - spans[:-1, 1], 0.0]
    pauses = np.r_[mapped[1:, 0] - mapped[:-1, 1], 0.0]
    time = np.log(other.clip(0.025) / dur.clip(0.025))
    pause = np.log(pauses.clip(0.025) / gaps.clip(0.025))
    av, va = anchors(a, spans)
    bv, vb = anchors(b, mapped)
    pitch, level = (bv - av).transpose(2, 0, 1)
    valid = va & vb & (other[:, None] > 0.045)
    masks = np.column_stack(
        [
            (other > 0.035) & (dur > 0.045) & (abs(time) < 1.1),
            (gaps > 0.03) & (features[:, 41] == 1),
            valid,
            valid,
        ]
    )
    inputs = np.column_stack([features, np.tile(character(cfg), (len(spans), 1))])
    phrase = delivery(b, mapped) - delivery(a, spans)
    targets = np.column_stack(
        [time, pause, pitch, level, np.tile(phrase, (len(spans), 1))]
    )
    masks = np.column_stack([masks, np.ones((len(spans), 4))])
    return (
        inputs,
        targets,
        masks,
        cfg["gender"],
        text.endswith("."),
        b[2] - a[2],
        key.rsplit("_", 1)[0],
    )


def collect(work, refs, workers, exporter):
    records = character_recordings(refs)
    rows = json.loads((refs / "manifest.json").read_text(encoding="utf8"))
    ids = sorted({i for _, i in records})
    plans = dict(
        zip(ids, describe([rows[i]["text"] for i in ids], exporter), strict=True)
    )
    with np.load(work / "sequences.npz") as data:
        if data["overlay_version"] not in (5, 6) or not np.array_equal(
            data["keys"], [f"{v}_{i:03}" for v, i in records]
        ):
            raise ValueError("Expected checked training pairs from a v5 or v6 player")
        timing = np.split(data["timing"], np.cumsum(data["lengths"])[:-1])
    jobs = []
    for (v, i), t in zip(records, timing, strict=True):
        cfg = json.loads((ROOT / f"profiles/qwen_{SPEAKERS[v]}.json").read_text())
        jobs.append(
            (
                work,
                refs,
                f"{v}_{i:03}",
                cfg,
                rows[i]["text"],
                plans[i],
                t,
                rows[i][v]["sha256"],
            )
        )
    with ProcessPoolExecutor(workers) as pool:
        clips = [v for v in pool.map(measure, jobs, chunksize=8) if v is not None]
    print(work, len(clips), "clips", sum(len(c[0]) for c in clips), "words", flush=True)
    return clips


def assemble(clips):
    # Preserve each character's register. Transfer only the change from their
    # normal statement pitch, then the contour around each utterance's median.
    centres = {
        v: np.median([row[5] for row in clips if row[6] == v and row[4]])
        for v in {row[6] for row in clips}
    }
    data = []
    for x, targets, mask, _, _, offset, speaker in clips:
        y = targets.copy()
        y[:, 2:5] += 0.64 * np.clip(offset - centres[speaker], -4, 4)
        data.append(np.column_stack([x, (y / SCALES).clip(-2.0, 2.0), mask]))
    result = np.vstack(data).astype("f")
    if result.shape[1] != 80 or not np.isfinite(result).all():
        raise ValueError("Invalid conversational targets")
    return result


def restore(model, blob):
    """Read the same int8 rows, scales and biases as the player."""
    import torch

    if len(blob) != SIZE:
        raise ValueError("Invalid conversational weights")
    offset = 0
    with torch.no_grad():
        for layer in model:
            if not isinstance(layer, torch.nn.Linear):
                continue
            n, m = layer.weight.shape
            q = np.frombuffer(blob, "i1", n * m, offset).reshape(n, m)
            offset += n * m
            scales, bias = np.frombuffer(blob, "<f4", n * 2, offset).reshape(2, n)
            if not (
                np.isfinite(bias).all()
                and (scales > 0).all()
                and np.isfinite(scales).all()
            ):
                raise ValueError("Invalid conversational scales or biases")
            offset += 8 * n
            layer.weight.copy_(torch.from_numpy(scales[:, None] * q))
            layer.bias.copy_(torch.from_numpy(bias.copy()))
    if offset != SIZE:
        raise ValueError("Incompatible conversation network")


def train(data, output, epochs=28, resume=None):
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.manual_seed(5719)
    torch.set_num_threads(2)
    model = nn.Sequential(
        nn.Linear(56, 40), nn.Tanh(), nn.Linear(40, 24), nn.Tanh(), nn.Linear(24, 12)
    )
    if resume is not None:
        restore(model, resume.read_bytes())
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.0016 if resume else 0.004, weight_decay=0.035
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=0.0002
    )
    x, targets, masks = torch.from_numpy(data).split([56, 12, 12], dim=1)
    if resume is not None:
        # Rendered pairs already contain the previous performance. Learn
        # changes around it. Preserve comma timing and fit the sentence
        # release separately with fit_intonation.py. Phrase targets are
        # less sensitive to alignment noise than individual word edges.
        scale = torch.tensor(
            [1.3, 0.0, 1.6, 1.6, 1.6, 1.35, 1.35, 1.35, 0.64, 0.85, 2.65, 0.0]
        )
        with torch.no_grad():
            targets = model(x) + targets * scale
    # Commas are sparse. Give their observed pauses their own loss weight.
    weights = masks * torch.tensor(
        [1.4, 8.0, 1.0, 1.0, 1.0, 0.42, 0.42, 0.42, 0.8, 0.6, 0.75, 0.55]
    )
    for epoch in range(epochs):
        for ix in torch.randperm(len(x)).split(256):
            inputs = x[ix] + 0.025 * torch.randn_like(x[ix])
            y = model(inputs)
            err = F.smooth_l1_loss(y, targets[ix], reduction="none", beta=0.58)
            loss = (weights[ix] * err).mean()
            # Match within-word pitch changes as well as the three heights.
            slope = (y[:, 2:5] - targets[ix, 2:5]).diff(dim=1)
            valid = masks[ix, 2:4] * masks[ix, 3:5]
            loss += 0.09 * (valid * slope.abs()).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
        schedule.step()
    blob = pack(model, expected_size=SIZE)
    output.write_bytes(blob)
    print(len(data), "words,", int(masks[:, 1].sum()), "commas,", len(blob), "bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pair", nargs=2, type=Path, action="append", required=True)
    parser.add_argument("--exporter", type=Path, default=EXPORT)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument(
        "--resume", type=Path, help="Controller used when rendering the input pairs"
    )
    parser.add_argument("--epochs", type=int, default=28)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Need at least one epoch")
    seen = set()
    clips = []
    for work, refs in args.pair:
        for line in json.loads((refs / "lines.json").read_text(encoding="utf8")):
            key = " ".join(line.lower().split())
            if key in seen:
                raise ValueError("Duplicate prompt across corpora")
            seen.add(key)
        clips.extend(collect(work, refs, args.workers, args.exporter))
    train(assemble(clips), args.output, args.epochs, args.resume)


if __name__ == "__main__":
    main()
