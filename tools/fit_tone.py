"""Fine-tune an existing TTSN v4 Mel projection with paired recordings.

Use the same reference layout and native dev-hooks exporter as fit_prosody.py.
Only training needs Python, NumPy, SciPy and SoundFile. The updated projection
uses the existing INT8 representation and the original inference path.
"""
from __future__ import annotations

import argparse
import os
import struct
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

import fit_prosody as F
from pack_neural import encode

RATE = 24000
BANDS = np.geomspace(160, 10500, 20)
FREQ = np.fft.rfftfreq(1024, 1 / RATE)
BANK = np.exp(-.5 * (np.log2(np.maximum(FREQ, 1) / BANDS[:, None]) / .30) ** 2)


def envelope(samples, points):
    """Measure broad spectral shape in dB separately from level and pitch."""
    signal = np.pad(samples, 512)
    idx = np.rint(points * RATE).astype(int).clip(0, len(samples))
    windows = np.lib.stride_tricks.sliding_window_view(signal, 1024)[idx]
    power = abs(np.fft.rfft(windows * np.hanning(1024), axis=1)) ** 2
    level = power.sum(axis=1)
    if not np.isfinite(level).all() or level.max() <= 0:
        raise ValueError("Invalid or silent recording")
    level = np.maximum(level, level.max() * 1e-10)
    bands = 10 * np.log10(power @ BANK.T / level[:, None] + 1.e-7)
    # Suppress individual pitch periods without smearing across syllables.
    return gaussian_filter1d(bands, 1.2, axis=0), 10 * np.log10(level / np.percentile(level, 90))


def aligned_pair(job):
    work, refs, key = job
    with np.load(work / (key + ".npz")) as npz:
        points = npz["frame_times"]
    signals = [F.E.load(d / (key + ".wav")) for d in (work, refs)]
    if any(sr != RATE for _, sr in signals):
        raise ValueError(f"Expected 24 kHz audio for {key}")
    (a, _), (b, _) = signals
    warp = F.align.warp(F.E.resample(a, RATE, F.SR), F.SR, F.E.resample(b, RATE, F.SR), F.SR)
    mapped = warp(points[:, None] - .0125 + np.array([-.01, 0., .01])).mean(axis=1) + .0125
    student, level = envelope(a, points)
    teacher, ref_level = envelope(b, mapped)
    # Confidence drops on silence, breaths and mismatched boundaries.
    confidence = np.clip((np.minimum(level, ref_level) + 35) / 20, 0, 1)
    confidence *= np.clip((18 - abs(level - ref_level)) / 12, 0, 1)
    return student, teacher, confidence


def projection(data, offset, rows, cols):
    """Read one v4 INT8 projection. Check the following bias before splicing."""
    if struct.unpack_from("<BII", data, offset) != (1, rows, cols):
        raise ValueError("Expected an INT8 Mel projection")
    start = offset + 9
    scales = np.frombuffer(data, "<f4", rows, start)
    if not np.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("Invalid row scales")
    pos = start + 4 * rows
    slots = []
    for symbol in range(256):
        freq = data[pos]
        pos += 1
        if freq >= 128:
            if not data[pos]:
                raise ValueError("Noncanonical code frequency")
            freq = (freq & 127) | (data[pos] << 7)
            pos += 1
        if len(slots) + freq > 4096:
            raise ValueError("Invalid code frequencies")
        slots.extend((symbol, freq, i) for i in range(freq))
    if len(slots) != 4096:
        raise ValueError("Incomplete code frequencies")
    states = list(struct.unpack_from("<4I", data, pos))
    if min(states) < 65536:
        raise ValueError("Invalid coder state")
    pos += 16
    codes = bytearray(rows * cols)
    for i in range(len(codes)):
        state = states[i % 4]
        codes[i], freq, slot = slots[state & 4095]
        state = (state >> 12) * freq + slot
        if state < 65536:
            state = (state << 16) | struct.unpack_from("<H", data, pos)[0]
            pos += 2
        states[i % 4] = state
    if states != [65536] * 4 or struct.unpack_from("<BII", data, pos) != (0, 1, rows):
        raise ValueError("Invalid Mel projection boundary")
    return scales, np.frombuffer(codes, "i1").reshape(rows, cols), pos


def refined_scales(weights, scales):
    """Get finer steps while retaining the old INT8 grid when it fits."""
    peak = np.max(np.abs(weights), axis=1)
    if not np.isfinite(peak).all():
        raise ValueError("Non-finite projection weights")
    # On a repeat fit most rows already use nearly the full code range.
    # An integer divisor represents the old coefficients exactly. Expand
    # the step instead if a new peak actually requires a wider range.
    limit = np.maximum(peak / 127, np.finfo(np.float32).tiny)
    divisor = np.floor(scales / limit).clip(1, 4)
    return np.maximum(scales / divisor, limit).astype("<f4")


def quantize(weights, scales, covariance):
    """Propagate each rounding error into the remaining input channels."""
    inv = np.linalg.inv(covariance)
    upper = np.linalg.cholesky(inv).T
    w = weights / scales[:, None]
    q = np.empty(w.shape, dtype="i1")
    for i in range(w.shape[1]):
        q[:, i] = np.rint(w[:, i]).clip(-127, 127)
        error = (w[:, i] - q[:, i]) / upper[i, i]
        w[:, i:] -= error[:, None] * upper[i, i:]
    return q


def replace_projection(data, offset, end, scales, codes):
    bank, = struct.unpack_from("<I", data, 84)
    if not 88 <= offset < end < bank <= len(data) - 4:
        raise ValueError("Invalid tensor or sound bank offsets")
    packed = scales.astype("<f4").tobytes() + encode(codes.tobytes())
    result = bytearray(data[:offset + 9] + packed + data[end:])
    struct.pack_into("<I", result, 84, bank + len(result) - len(data))
    return result


def design(work, keys, sizes):
    with np.load(work / (keys[0] + ".npz")) as item:
        offset = int(item["mel_offset"])
        dim = item["decoder"].shape[1]
    x = np.empty((sum(sizes), dim), dtype=np.float32)
    start = 0
    for key, size in zip(keys, sizes):
        with np.load(work / (key + ".npz")) as item:
            if int(item["mel_offset"]) != offset:
                raise ValueError("Inconsistent Mel projection offsets")
            x[start:start+size] = item["decoder"]
        start += size
    return offset, x


def fit(data, offset, x, keys, sizes, student, teacher, confidence, *, ridge=.04):
    """Fit in broad bands. Preserve spectral contrast across phones."""
    valid = np.repeat([not F.training_key(key) for key in keys], sizes)
    female = np.repeat([key.startswith("female_") for key in keys], sizes)
    dim = x.shape[1]
    target = np.zeros_like(student)
    for is_female in (False, True):
        select = female == is_female
        use = select & ~valid & (confidence > .6)
        if not use.any():
            raise ValueError("Insufficient aligned speech for both voices")
        # Fit the colour of each voice independently. Avoid transferring
        # narrow pitch harmonics or suppressing the student's articulation
        # when a reference emphasises a different word.
        delta = teacher[use] - student[use]
        centre = np.median(delta, axis=0)
        mean = student[use].mean(axis=0)
        tone = student[use] - mean
        slope = (tone * (delta - centre)).sum(axis=0) / np.maximum((tone**2).sum(axis=0), 1e-8)
        deviations = student[select] - mean
        residual = teacher[select] - student[select] - centre - slope * deviations
        # Ease the lower voice's sharpest resonances while recovering
        # detail in the upper voice. Shape broad peaks relative to the
        # adjacent bands, without shifting any pitch harmonics.
        local = deviations - gaussian_filter1d(deviations, 1.5, axis=1)
        if is_female:
            colour, detail, contrast, peak, treble = .06, .11, .05, .02, 1.10
        else:
            colour, detail, contrast, peak, treble = .045, .10, -.07, -.13, 1.05
        target[select] = (
            treble * np.interp(BANDS, [2200, 5500, 10500], [0, 1, .7])
            + peak * local.clip(-7, 7)
            + colour * centre.clip(-6, 6)
            + detail * residual.clip(-8, 8)
            + contrast * deviations.clip(-15, 15)
        )

    # Anchor quiet and uncertain frames to the original projection.
    weight = (.12 + .88 * confidence) * ~valid
    xw = x.T * weight.astype(np.float32)
    gram = (xw @ x).astype(float) / weight.sum()
    gram += np.eye(dim) * ridge * np.trace(gram) / dim
    rhs = (xw @ (target * confidence[:, None]).astype(np.float32)) / weight.sum()
    update = np.linalg.solve(gram, rhs)
    return update_projection(data, offset, update, gram)


def fit_transitions(data, offset, x, keys, sizes, student, teacher, confidence):
    """Learn changes in spectral shape across five Mel hops (53 ms)."""
    lag = 5
    take = np.repeat([F.training_key(key) for key in keys], sizes)
    female = np.repeat([key.startswith("female_") for key in keys], sizes)
    utterance = np.repeat(np.arange(len(keys)), sizes)
    use = take[lag:] & (utterance[lag:] == utterance[:-lag])
    weight = np.minimum(confidence[lag:], confidence[:-lag])[use].astype(np.float32)
    higher = female[lag:][use]

    def change(values):
        return (values[lag:] - values[:-lag])[use]

    dx = change(x)
    source, reference = change(student), change(teacher)
    target = np.empty_like(source, dtype=np.float32)
    for is_female, strength in ((False, .085), (True, .35)):
        sel = higher == is_female
        w = weight[sel, None]
        if not w.any():
            raise ValueError("Need reliable transitions for both voices")
        a, b = source[sel], reference[sel]
        # Subtract the part already explained by this speaker's own
        # transitions. A direct difference fit can dull consonants when
        # the reference is a few milliseconds early or late.
        slope = (a * b * w).sum(axis=0) / np.maximum((a * a * w).sum(axis=0), 1e-6)
        target[sel] = (b - slope * a).clip(-9, 9).astype(np.float32) * np.float32(strength)

    # Anchor the absolute spectrum, including in quiet frames where the
    # differences alone give little information about the correct level.
    xw = dx.T * weight
    anchor = (take * (.2 + .8 * confidence)).astype(np.float32)
    gram = (xw @ dx + .32 * (x.T @ (anchor[:, None] * x))).astype(float)
    gram += np.eye(x.shape[1]) * .045 * np.trace(gram) / x.shape[1]
    return update_projection(data, offset, np.linalg.solve(gram, xw @ target), gram)


def frame_phones(work, keys, sizes):
    """Recover phone IDs at decoder resolution from the exported hop counts."""
    frames = []
    for key, size in zip(keys, sizes):
        with np.load(work / (key + ".npz")) as item:
            times = item["times"]
            hops = np.rint((times[:, 1] - times[:, 0]) / F.HOP).astype(int)
            if (hops < 0).any() or hops.sum() != size:
                raise ValueError(f"Inconsistent decoder length for {key}")
            frames.append(np.repeat(item["phones"], hops))
    return np.concatenate(frames)


def clarity_targets(phones, female, student, teacher, confidence):
    """Estimate a broad spectral correction for each voice and phone family."""
    # Ph IDs from src/phone.rs. Keep S/Z separate from SH/ZH and CH/JH.
    vowels = (phones >= 1) & (phones <= 16)
    sonorants = phones >= 34
    alveolar = (phones == 29) | (phones == 30)
    postalveolar = np.isin(phones, [23, 24, 31, 32])
    other = (phones != 0) & ~(vowels | sonorants | alveolar | postalveolar)
    targets = np.zeros_like(student, dtype=np.float32)
    for is_female, amount in ((False, .05), (True, .16)):
        voice = female == is_female
        if not np.any(voice & vowels & (confidence > .65)):
            raise ValueError("Need well-aligned training vowels for both voices")
        # Transfer a fraction of the median difference. The upper voice
        # needs more high-frequency energy on vowels. Leave silence alone.
        for group, strength in ((vowels, amount), (sonorants, .8 * amount),
                                (alveolar, .39), (postalveolar, .39), (other, .016)):
            use = voice & group
            reliable = use & (confidence > .65)
            if reliable.any():
                delta = np.median(teacher[reliable] - student[reliable], axis=0)
                targets[use] = confidence[use, None] * strength * delta.clip(-12, 12)
    return targets


def fit_clarity(data, offset, x, keys, sizes, student, teacher, confidence, phones):
    """Distil phone-dependent upper-band differences into the shared decoder."""
    train = np.repeat([F.training_key(key) for key in keys], sizes)
    female = np.repeat([key.startswith("female_") for key in keys], sizes)
    c = confidence[train]
    target = clarity_targets(phones[train], female[train], student[train], teacher[train], c)
    # A low-confidence frame targets zero change, anchoring quiet passages.
    # Accumulate in double precision so near-ties in the INT8 fit are stable.
    features = x[train].astype(float)
    xw = features.T * (.25 + .75 * c)
    gram = xw @ features
    gram += np.eye(x.shape[1]) * .025 * np.trace(gram) / x.shape[1]
    update = np.linalg.solve(gram, xw @ target)
    return update_projection(data, offset, update, gram, band=(2450, 3800, 9000, 11500))


def update_projection(data, offset, update, gram, *, band=None):
    dim, _, _, _, rows = struct.unpack_from("<5I", data, 8)
    scales, original, end = projection(data, offset, rows, dim)
    # Mel amplitudes use natural log. Taper the edges of the audible range.
    hz = 700 * ((1 + 12000 / 700) ** (np.arange(1, rows + 1) / (rows + 1)) - 1)
    taper = np.interp(hz, (150, 420, 9300, 11800) if band is None else band, [0, 1, 1, 0])
    shift = np.array([np.interp(hz, BANDS, u) for u in update]).T
    shift *= (np.log(10) / 20 * taper)[:, None]
    weights = scales[:, None] * original + shift
    refined = refined_scales(weights, scales)
    codes = quantize(weights, refined, gram)
    if band is not None:
        # Quantising a second time can change even an untouched row's scale.
        refined[taper == 0] = scales[taper == 0]
        codes[taper == 0] = original[taper == 0]
    return replace_projection(data, offset, end, refined, codes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--clarity", action="store_true",
                      help="Fit upper-band detail in vowels and consonants")
    mode.add_argument("--transitions", action="store_true",
                      help="Fit pitch glides and spectral transitions using the same baseline recordings")
    args = parser.parse_args()
    if args.output.exists() or args.workers < 1:
        parser.error("Choose a new output file and a positive worker count")
    data = args.base.read_bytes()
    if data[:8] != b"TTSN" + struct.pack("<I", 4):
        parser.error("Expected a compact TTSN v4 base model")

    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp) / "features"
        keys = F.collect(args.base.resolve(), args.references, work, args.workers, decoder=True)
        print(f"Aligning {len(keys)} reference recordings", flush=True)
        jobs = [(work, args.references, key) for key in keys]
        with ProcessPoolExecutor(args.workers) as pool:
            pairs = list(pool.map(aligned_pair, jobs, chunksize=2))
        student, teacher, confidence = map(np.concatenate, zip(*pairs))
        sizes = [len(row[2]) for row in pairs]
        del pairs
        offset, x = design(work, keys, sizes)
        if args.clarity:
            phones = frame_phones(work, keys, sizes)
            result = fit_clarity(data, offset, x, keys, sizes, student, teacher, confidence, phones)
        elif args.transitions:
            targets, weights, _ = F.align_pairs(data, work, args.references, keys, args.workers)
            data = F.fit_pitch_glides(data, F.examples(work, keys), targets, weights)
            result = fit_transitions(data, offset, x, keys, sizes, student, teacher, confidence)
        else:
            result = fit(data, offset, x, keys, sizes, student, teacher, confidence)
    with args.output.open("xb") as out:
        out.write(result)
    print(f"Wrote {args.output} ({len(result):,} bytes)")


if __name__ == "__main__":
    main()
