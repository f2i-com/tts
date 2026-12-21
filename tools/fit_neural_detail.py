"""Refit the shared INT8 Mel projection from aligned neural and reference speech.

Use the pre-fit TTSN v4 file and paired 24 kHz reference recordings with
the same layout as fit_prosody.py. Build the native dev-hooks exporter first.
Only the Mel output weights and the bank offset change. Neither inference
nor custom voice presets need the recordings or any training dependencies.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import struct
import tempfile

import numpy as np
from scipy.ndimage import gaussian_filter1d

import fit_prosody as prosody
import fit_tone as tone


# Columns follow the two speaker embeddings. Rows control transfer of the
# median, spread, aligned residual, articulation and local spectral contrast.
STRENGTH = np.array(
    [
        [0.04, 0.18],
        [0.20, 0.15],
        [0.30, 0.13],
        [0.06, 0.05],
        [0.12, 0.08],
    ]
)


def targets(student, teacher, confidence, phones, train, female):
    """Compare like sounds. Keep uncertain or sparsely sampled phones neutral."""
    centre = np.zeros_like(student)
    spread = np.zeros_like(student)
    detail = np.zeros_like(student)
    contrast = np.zeros_like(student)
    for voice in (False, True):
        for ph in range(1, 41):
            frames = train & (female == voice) & (phones == ph)
            clear = frames & (confidence > 0.65)
            if clear.sum() < 12:
                continue
            ref, src = teacher[clear], student[clear]
            delta = np.median(ref - src, axis=0)
            dev = student[frames] - np.median(src, axis=0)
            centre[frames] = delta.clip(-8, 8)
            contrast[frames] = dev.clip(-10, 10)
            ratio = ref.std(0).clip(1e-6) / src.std(0).clip(1e-6)
            spread[frames] = np.log(ratio).clip(-0.3, 0.3) * contrast[frames]
            # A small timing mismatch can average away detail. Keep the
            # component of the student's variation not predicted by the
            # reference instead of fitting the raw difference.
            cov = ((ref - ref.mean(0)) * (src - src.mean(0))).mean(0)
            keep = (1 - cov / src.var(0).clip(1e-8)).clip(0, 1)
            residual = teacher[frames] - student[frames] - delta
            detail[frames] = (residual + dev * keep).clip(-8, 8)
    voiced = ((phones >= 1) & (phones <= 16)) | (phones >= 34)
    sibilant = np.isin(phones, [23, 24, 29, 30, 31, 32])
    centre *= np.where(voiced, 1, np.where(sibilant, 0.65, 0.35))[:, None]
    centre *= np.interp(
        tone.BANDS, [150, 290, 1200, 3000, 5800, 10500], [0, 0.35, 0.8, 0.85, 1, 0.75]
    )
    contrast *= np.where(voiced, 1, 0.5)[:, None]
    spread *= np.where(voiced, 1, 0.5)[:, None]
    local = contrast - gaussian_filter1d(contrast, 1.45, axis=1)
    return centre, spread, detail, contrast, local


def fit(data, offset, x, keys, sizes, student, teacher, confidence, phones):
    train = np.repeat([prosody.training_key(k) for k in keys], sizes)
    female = np.repeat([k.startswith("female_") for k in keys], sizes)
    for voice in (False, True):
        if not np.any(train & (female == voice) & (confidence > 0.65) & (phones != 0)):
            raise ValueError("Need aligned speech from both voices")
    if not all(np.isfinite(y).all() for y in (x, student, teacher, confidence)):
        raise ValueError("Invalid decoder features or recordings")
    # Fit the five objectives independently against the same regularised
    # covariance. This makes it possible to tune their strengths efficiently.
    weight = (train * (0.20 + 0.80 * confidence)).astype(np.float32)
    xw = x.T * weight
    gram = (xw @ x).astype(float)
    gram += np.eye(len(gram)) * 0.03 * np.trace(gram) / len(gram)
    if np.trace(gram) <= 0:
        raise ValueError("No nonzero training features")
    parts = targets(student, teacher, confidence, phones, train, female)
    update = np.zeros((x.shape[1], len(tone.BANDS)))
    for target, gains in zip(parts, STRENGTH, strict=True):
        for voice, gain in enumerate(gains):
            response = target * confidence[:, None] * (female == voice)[:, None]
            rhs = xw @ response.astype(np.float32)
            update += gain * np.linalg.solve(gram, rhs)
    # Preserve the lower harmonics. Transfer from the reference ramps in
    # above 900 Hz to keep short, pitched syllables responsive to pitchHz.
    return tone.update_projection(
        data, offset, update, gram, band=(900, 1400, 9300, 11800)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.output.exists() or args.workers < 1:
        parser.error("Choose a new output and a positive worker count")
    data = args.base.read_bytes()
    if data[:8] != struct.pack("<4sI", b"TTSN", 4):
        parser.error("Expected a compact TTSN v4 model")
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp) / "features"
        keys = prosody.collect(
            args.base.resolve(), args.references, work, args.workers, decoder=True
        )
        jobs = [(work, args.references, key) for key in keys]
        print(f"Aligning {len(keys)} paired readings", flush=True)
        with ProcessPoolExecutor(args.workers) as pool:
            pairs = list(pool.map(tone.aligned_pair, jobs, chunksize=5))
        student, teacher, confidence = map(np.concatenate, zip(*pairs))
        sizes = [len(item[2]) for item in pairs]
        del pairs
        offset, x = tone.design(work, keys, sizes)
        phones = tone.frame_phones(work, keys, sizes)
        result = fit(data, offset, x, keys, sizes, student, teacher, confidence, phones)
    if len(result) > 5_000_000:
        parser.error("This fit would exceed 5,000,000 bytes")
    with args.output.open("xb") as out:
        out.write(result)
    print(f"Wrote {args.output} ({len(result):,} bytes)")


if __name__ == "__main__":
    main()
