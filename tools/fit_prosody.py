"""Fit the output layers of a compact TTSN v3 or v4 model to paired speech.

Build the native feature exporter with:
    cargo build --release --features dev-hooks --example say

A reference directory holds lines.json (a list of English sentences) with
male_000.wav, female_000.wav, etc. Use clean, matched recordings. No audio
or new layers are stored in the updated model. Requires numpy, scipy and soundfile.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

import align
import eval as E

SPEAKERS = ("male", "female")
HOP = 256 / 24000
SR = 16000


def training_key(key):
    """Reserve the same sentences in both voices for every objective."""
    return int(key.split("_")[1]) % 5 != 4


def render(overlay, work, jobs, part):
    # Each process appends to its own stream, matching the order of its TSV.
    batch = work / f"{part}.tsv"
    features = work / f"{part}.bin"
    batch.write_text("".join(f"{voice}\t{work / (key + '.wav')}\t{text}\n"
                             for key, voice, text in jobs), encoding="utf8")
    subprocess.run([E.SAY, "--batch", batch, "--overlay", overlay], check=True,
                   stdout=subprocess.DEVNULL, env={**os.environ, "VS_PROSODY_FILE": str(features)})
    with features.open("rb") as f:
        for key, voice, _ in jobs:
            ident, spk, parts, dim = struct.unpack("<4sIII", f.read(16))
            if ident != b"TSP1" or spk != SPEAKERS.index(voice) or not parts:
                raise ValueError(f"Invalid feature record for {key}")
            arrays = []
            for _ in range(parts):
                start, n = struct.unpack("<II", f.read(8))
                phones = np.fromfile(f, "u1", n)
                offsets, hidden = [], []
                for _ in range(3):
                    offsets.append(struct.unpack("<I", f.read(4))[0])
                    hidden.append(np.fromfile(f, "<f4", n * dim).reshape(n, dim))
                hops = np.fromfile(f, "u1", n)
                edges = start / 200 + np.r_[0, hops.cumsum()] * HOP
                arrays.append((phones, edges[:-1], edges[1:], *hidden))
            np.savez(work / key, offsets=offsets, phones=np.concatenate([a[0] for a in arrays]),
                     times=np.concatenate([np.stack(a[1:3], axis=1) for a in arrays]),
                     hidden=np.concatenate([np.stack(a[3:]) for a in arrays], axis=1))
        if f.read(1):
            raise ValueError("unexpected trailing features")


def collect(overlay, refs, work, workers):
    lines = json.loads((refs / "lines.json").read_text(encoding="utf-8-sig"))
    if not isinstance(lines, list) or len(lines) < 5:
        raise ValueError("Provide at least five sentences for the train/validation split")
    if any(not isinstance(s, str) or not s.strip() or "\n" in s or "\r" in s or "\t" in s for s in lines):
        raise ValueError("Expected one nonempty sentence per entry")
    if len({" ".join(s.casefold().split()) for s in lines}) != len(lines):
        raise ValueError("Use distinct sentences so training and validation do not overlap")
    jobs = [(f"{voice}_{i:03d}", voice, text) for i, text in enumerate(lines) for voice in SPEAKERS]
    for key, _, _ in jobs:
        path = refs / (key + ".wav")
        if not path.is_file():
            raise FileNotFoundError(path)
    work.mkdir(parents=True, exist_ok=False)
    with ThreadPoolExecutor(workers) as pool:
        tasks = [pool.submit(render, overlay, work, jobs[i::workers], i)
                 for i in range(min(workers, len(jobs)))]
        for t in tasks:
            t.result()
    return [key for key, _, _ in jobs]


def contours(x, speaker, points):
    """Measure relative pitch and level, keeping each speaker's own register."""
    f0, voiced = E.f0_track(x, SR, speaker)
    if voiced.sum() < 6:
        raise ValueError("Too little voiced speech to measure pitch")
    t = .020 + .005 * np.arange(len(f0))
    pitch = np.log(f0[voiced])
    p = np.interp(points, t[voiced], pitch - np.median(pitch))
    confidence = np.interp(points, t, voiced.astype(float), left=0, right=0)
    # 40 ms RMS at the pitch track's frame centres.
    power = np.r_[0., np.cumsum(x.astype(float) ** 2)]
    level = .5 * np.log((power[640:] - power[:-640])[::80] / 640 + 1e-10)
    e = np.interp(points, t, level - np.percentile(level, 85))
    return p, e, confidence


def vowel_intervals(phones, times, mapped, hidden):
    """Add a rhythm target that tolerates shifts in consonant boundaries.

    For two neighbouring vowel centres, the interval consists of half of
    each vowel plus the intervening consonants. Linearise its log duration
    with respect to the predictor outputs, which use log(1 + hops).
    """
    vowels = np.flatnonzero((phones >= 1) & (phones <= 16))
    duration = times[:, 1] - times[:, 0]
    centres = times.mean(axis=1)
    rows, goals = [], []
    for a, b in zip(vowels, vowels[1:]):
        if np.any(phones[a:b] == 0):
            continue
        length = centres[b] - centres[a]
        target = mapped[b] - mapped[a]
        if length < .06 or not .5 * length < target < 2 * length:
            continue
        factors = (duration[a:b+1] + HOP) / length
        factors[[0, -1]] *= .5
        rows.append(np.r_[factors @ hidden[a:b+1], factors.sum()])
        goals.append(np.log(target / length))

    x = np.asarray(rows).reshape(-1, hidden.shape[1] + 1)
    y = np.asarray(goals)
    if len(y):
        # Transfer differences in rhythm without imposing the teacher's pace.
        y = np.clip(y - np.median(y), -.35, .35)
    return x, y


def measure_pair(job):
    work, refs, key, speaker, pitch_std, energy_std = job
    with np.load(work / (key + ".npz")) as item:
        phones = item["phones"]
        duration_hidden = item["hidden"][0]
        # The iSTFT centres frame zero at sample zero.
        times = item["times"] - .5 * HOP
    student, teacher = [E.resample(*E.load(d / (key + ".wav")), SR) for d in (work, refs)]
    warp = align.warp(student, SR, teacher, SR)

    def map_time(t):
        # Map the centres of the 25 ms cepstral windows. Average adjacent
        # frames to limit the effects of individual DTW repeats/skips.
        return warp(t[..., None] - .0125 + np.array([-.01, 0., .01])).mean(axis=-1) + .0125

    samples = times @ np.array([[.75, .25], [.25, .75]])
    p, e, v = contours(student, speaker, samples)
    rp, re, rv = contours(teacher, speaker, map_time(samples))
    d = times[:, 1] - times[:, 0]
    rd = np.diff(map_time(times), axis=1).ravel()
    speech = phones != 0
    vowel = (phones >= 1) & (phones <= 16)
    reliable = speech & (rd >= .015) & (rd <= 2.5 * d) & (rd >= .4 * d)
    # Remove most of the global speaking-rate difference. Cap local changes
    # so an extra breath or a mismatched word cannot dominate the fit.
    duration = np.log((rd + HOP) / (d + HOP))
    if not reliable.any():
        raise ValueError(f"Could not align {key}")
    duration -= .65 * np.median(duration[reliable])
    pitch = (rp - p) / pitch_std
    energy = (re - e) / energy_std

    # A zero target on pauses and uncertain frames anchors those predictions
    # to the original network. Never train the independent voicing output.
    targets = np.zeros((len(d), 5))
    weights = np.full_like(targets, .06)
    weights[~speech] = 1.
    targets[reliable, 0] = duration[reliable].clip(-.48, .48)
    weights[reliable, 0] = np.minimum(d[reliable] / .06, 1.)
    voiced = reliable[:, None] & (v * rv > .6)
    targets[:, 1:3] = np.where(voiced, pitch.clip(-1.8, 1.8), 0.)
    weights[:, 1:3] = np.where(voiced, np.where(vowel[:, None], 1., .5), weights[:, 1:3])
    strong = reliable[:, None] & (np.minimum(e, re) > -2.8)
    targets[:, 3:] = np.where(strong, energy.clip(-.7, .7), 0.)
    weights[:, 3:] = np.where(strong, np.where(vowel[:, None], 1., .5), weights[:, 3:])
    rhythm = vowel_intervals(phones, times, map_time(times.mean(axis=1)), duration_hidden)
    return targets, weights, rhythm


def align_pairs(data, work, refs, keys, workers):
    male, female, _, energy = struct.unpack_from("<4f", data, 68)
    scales = {"male": .95 * max(.15, male), "female": max(.15, female)}
    jobs = []
    for key in keys:
        spk = key.split("_")[0]
        jobs.append((work, refs, key, spk, scales[spk], energy))
    with ProcessPoolExecutor(workers) as pool:
        pairs = list(pool.map(measure_pair, jobs))
    targets, weights, intervals = zip(*pairs)
    rows, goals = zip(*intervals)
    train = np.repeat([training_key(k) for k in keys], [len(g) for g in goals])
    rhythm = np.concatenate(rows), np.concatenate(goals), train
    return np.concatenate(targets), np.concatenate(weights), rhythm


def examples(work, keys):
    """Hold out every fifth sentence for both voices, before fitting."""
    hidden, split, speaker, phones = [], [], [], []
    offsets = None
    for key in keys:
        voice = key.split("_")[0]
        with np.load(work / (key + ".npz")) as item:
            if offsets is not None and not np.array_equal(item["offsets"], offsets):
                raise ValueError("Inconsistent feature offsets")
            offsets = item["offsets"]
            h = item["hidden"]
            phones.append(item["phones"])
            hidden.append(h)
            split.extend([training_key(key)] * h.shape[1])
            speaker.extend([voice == "female"] * h.shape[1])
    return np.concatenate(hidden, axis=1), np.array(split), np.array(speaker), offsets, np.concatenate(phones)


def layer(data, offset, rows, dim):
    """Return views of the two fp16 tensors of an exported linear layer."""
    off = int(offset)
    b = off + 9 + 2 * rows * dim
    if (struct.unpack_from("<BII", data, off) != (0, rows, dim)
            or struct.unpack_from("<BII", data, b) != (0, 1, rows)):
        raise ValueError("Expected fp16 variance predictor tensors")
    matrix = np.frombuffer(data, "<f2", rows * dim, off + 9).reshape(rows, dim)
    bias = np.frombuffer(data, "<f2", rows, b + 9)
    return matrix, bias


def solve(x, y, weights, ridge, continuity, silence, pitch=None):
    """Fit both ends of a glide together on frozen network activations."""
    dim, channels = x.shape[1], y.shape[1]
    gram = np.zeros((dim * channels, dim * channels))
    rhs = np.zeros(dim * channels)
    for i in range(channels):
        block = slice(i * dim, (i + 1) * dim)
        xtw = x.T * weights[:, i]
        gram[block, block] = xtw @ x + ridge * weights[:, i].sum() * np.eye(dim)
        rhs[block] = xtw @ y[:, i]

    if channels == 2:
        # Penalise a mismatch between the change at one phone's end and
        # the next phone's start. Don't join takes or cross a pause.
        pair = np.column_stack((-x[1:], x[:-1]))
        confidence = np.minimum(weights[:-1, 1], weights[1:, 0])
        confidence[silence[:-1] | silence[1:]] = 0.
        gram += (pair.T * (continuity * confidence)) @ pair

    update = np.linalg.solve(gram, rhs)
    if pitch is not None:
        # Keep the speaker's mean and avoid compressing the melody when
        # a reference accents different words. Constrain each endpoint
        # separately, while respecting the coupling in the full solution.
        original, female = pitch
        constraints = np.zeros((dim * 2, 8))
        for i in range(2):
            p = original[:, i]
            stats = np.column_stack((female, ~female, p * female, p * ~female))
            constraints[i * dim:(i + 1) * dim, i * 4:(i + 1) * 4] = (x.T * weights[:, i]) @ stats
        q = np.linalg.solve(gram, constraints)
        update -= q @ np.linalg.lstsq(constraints.T @ q, constraints.T @ update, rcond=None)[0]
    return update.reshape(channels, dim).T


def fit(base, features, targets, weights, rhythm, amounts=(.65, .25, .28),
        ridge=.025, continuity=.9, interval_weight=1.6):
    hidden, train, female, offsets, phones = features
    data = bytearray(base)
    if not train.any() or train.all():
        raise ValueError("Need both training and validation sentences")

    silence = phones[train] == 0
    heads = [("duration", 1, [0]), ("pitch", 3, [1, 2]), ("energy", 2, [3, 4])]
    for h, (name, rows, cols) in enumerate(heads):
        x = np.column_stack((hidden[h], np.ones(len(train))))
        matrix, bias = layer(data, offsets[h], rows, x.shape[1] - 1)
        n = len(cols)  # Leave the third (voicing) row of the pitch head untouched.
        old = np.vstack((matrix[:n].T, bias[:n])).astype(float)
        y, w = targets[:, cols], weights[:, cols]
        importance = w[train]
        importance[silence] = 4. if h == 0 else .3
        pitch = (x[train] @ old, female[train]) if h == 1 else None
        xx, yy = x[train], y[train]
        if h == 0:
            intervals, goals, use = rhythm
            xx = np.vstack((xx, intervals[use]))
            yy = np.vstack((yy, goals[use, None]))
            importance = np.vstack((importance, np.full((use.sum(), 1), interval_weight)))
        update = solve(xx, yy, importance, ridge, continuity, silence, pitch)
        new = (old + amounts[h] * update).astype("<f2")
        if not np.isfinite(new).all():
            raise ValueError(f"Non-finite {name} coefficients")
        matrix[:n], bias[:n] = new[:-1].T, new[-1]

        if h == 0 and (~use).any():
            error = goals[~use] - intervals[~use] @ (new - old)[:, 0]
            print(f"Vowel intervals held-out RMSE {np.sqrt(np.mean(goals[~use] ** 2)):.5f}"
                  f" -> {np.sqrt(np.mean(error ** 2)):.5f}")

        # Report both voices separately using the rounded weights.
        for voice in SPEAKERS:
            valid = ~train & (female == (voice == "female"))
            error = y[valid] - x[valid] @ (new - old)
            before = np.sqrt(np.average(y[valid] ** 2, weights=w[valid]))
            after = np.sqrt(np.average(error ** 2, weights=w[valid]))
            print(f"{voice} {name} held-out RMSE {before:.5f} -> {after:.5f}")
    return data


BANDS = np.geomspace(125, 10000, 20)


def spectrum(path):
    """Broad-band energy relative to total power, in dB."""
    import soundfile as sf

    x, sr = sf.read(path)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr < 22050:
        return None
    count = len(x) // 1024
    if count < 2:
        raise ValueError(f"Recording too short: {path}")
    hz = np.fft.rfftfreq(1024, 1 / sr)
    blocks = x[:count * 1024].reshape(count, 1024) * np.hanning(1024)
    power = np.mean(abs(np.fft.rfft(blocks)) ** 2, axis=0)
    if not np.isfinite(power).all() or power.sum() <= 0:
        raise ValueError(f"Invalid recording: {path}")
    distance = np.log2(np.maximum(hz, 1) / BANDS[:, None])
    filters = np.exp(-.5 * (distance / .32) ** 2)
    return 10 * np.log10(filters @ power / power.sum() + 1e-12)


def fit_postnet(data, work, refs, keys, amount=.15):
    """Fit a small treble correction shared by the two speech voices."""
    differences = {voice: [] for voice in SPEAKERS}
    for key in keys:
        voice = key.split("_")[0]
        if not training_key(key):
            continue
        ref = spectrum(refs / (key + ".wav"))
        if ref is None:
            print("Skipping PostNet fit for narrow-band references")
            return
        differences[voice].append(ref - spectrum(work / (key + ".wav")))

    # Only recover frequencies with a consistent deficit in BOTH speakers.
    male, female = (np.median(differences[s], axis=0) for s in SPEAKERS)
    gain = np.minimum(male, female).clip(0., 5.)
    # In compact overlays the last PostNet bias immediately precedes the
    # quantized Vocos input convolution. Validate both tensor headers.
    mels, _, _, voc_dim = struct.unpack_from("<4I", data, 24)
    bank, = struct.unpack_from("<I", data, 84)
    header = struct.pack("<BII", 1, voc_dim, mels * 7)
    offset = data.find(header, 88, bank) - 2 * mels
    if (offset < 97 or data.count(header, 88, bank) != 1
            or struct.unpack_from("<BII", data, offset - 9) != (0, 1, mels)):
        raise ValueError("Cannot locate the final fp16 PostNet bias")
    bias = np.frombuffer(data, "<f2", mels, offset)
    hz = 700 * ((1 + 12000 / 700) ** (np.arange(1, mels + 1) / (mels + 1)) - 1)
    db = np.interp(hz, BANDS, gain)
    db *= np.interp(hz, [4700, 6500, 9600, 12000], [0, 1, 1, 0])
    bias[:] = bias + (amount * np.log(10) / 20) * db
    print(f"Peak speech PostNet correction {amount * db.max():.2f} dB")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Select a new output file, keeping the original for comparison")
    if args.workers < 1:
        parser.error("Expected a positive worker count")
    base = args.base.read_bytes()
    if base[:4] != b"TTSN" or int.from_bytes(base[4:8], "little") not in (3, 4):
        parser.error("Expected a compact TTSN v3 or v4 base model")
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp) / "features"
        keys = collect(args.base.resolve(), args.references, work, args.workers)
        print(f"Aligning {len(keys)} reference recordings", flush=True)
        targets, weights, rhythm = align_pairs(base, work, args.references, keys, args.workers)
        result = fit(base, examples(work, keys), targets, weights, rhythm)
        fit_postnet(result, work, args.references, keys)
    with args.output.open("xb") as out:
        out.write(result)
    print(f"Wrote {args.output} ({len(result)} bytes)")


if __name__ == "__main__":
    main()
