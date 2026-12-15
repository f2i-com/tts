"""Fit ten tone controls for each physical voice from paired Qwen3-TTS recordings.

From the repository root, run

    python tools/fit_physical_tone.py recordings target/physical-tone --wasm baseline.wasm --profiles profiles

Use the engine and qwen_male.json and qwen_female.json profiles from before the
fit. The recordings directory contains lines.json (a list of unique sentences)
and paired 24 kHz mono WAVs named male_000.wav, female_000.wav, etc. We take up
to 92 six-to-nine-word readings from the training split for each speaker.

Use a fresh output directory. Copy the male and female arrays from tone.json
into the corresponding profile's tone field. Existing settings are left intact.
Requires NumPy, soundfile, Node and a matching pkg/tts.js loader. Runs on CPU.
"""

from __future__ import annotations

import argparse
import json
import struct
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from fit_prosody import SPEAKERS, training_key

ROOT = Path(__file__).resolve().parents[1]
RATE = 24000
BANDS = 10
# FFT bin boundaries for 18 broad bands from 94 Hz to 10.8 kHz.
EDGES = [4, 7, 10, 14, 19, 26, 33, 42, 54, 69, 88, 112, 142, 176, 216, 265, 320, 384, 460]
# A 40 ms periodic Hann window centred in a 1024-point transform.
WINDOW = np.pad(np.hanning(961)[:-1], 32)
# Calibrated on training readings. The full fit brightened the higher voice too much.
STRENGTH = {"male": 0.70, "female": 0.15}


def select_readings(lines):
    """Use identical sentence indices in both voices and never probe the validation set."""
    if not isinstance(lines, list) or any(not isinstance(t, str) or not t.strip() for t in lines):
        raise ValueError("Expected a list of nonempty sentences")
    if len({" ".join(t.casefold().split()) for t in lines}) != len(lines):
        raise ValueError("Use distinct training and validation sentences")
    eligible = [
        i for i, t in enumerate(lines) if training_key(f"male_{i:03}") and 6 <= len(t.split()) <= 9
    ]
    if not eligible:
        raise ValueError("No six-to-nine-word training sentences")
    count = min(len(eligible), 92)
    return np.random.default_rng(6081).choice(eligible, count, replace=False).tolist()


def spectrum(x):
    """Measure relative energy in fairly loud frames dominated by low harmonics."""
    if x.ndim != 1 or len(x) < 960 or not np.isfinite(x).all():
        raise ValueError("Expected at least 40 ms of finite mono audio")
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, 512, mode="reflect"), 1024)[::240]
    power = abs(np.fft.rfft(frames * WINDOW, axis=1)) ** 2
    energy = power.sum(1)
    voiced = (energy > 0.045 * energy.max()) & (power[:, :35].sum(1) > 0.4 * energy)
    if not voiced.any():
        raise ValueError("No reliable voiced frames")
    avg = power[voiced].mean(0)
    bands = np.array([avg[a:b].sum() for a, b in zip(EDGES, EDGES[1:])])
    db = 10 * np.log10(np.maximum(bands, 1e-8))
    return db - db[:12].mean()


def recording(path):
    x, rate = sf.read(path)
    if rate != RATE:
        raise ValueError(f"Expected {RATE} Hz audio in {path}")
    try:
        return spectrum(x)
    except ValueError as error:
        raise ValueError(f"{path} - {error}") from error


def render(wasm, profile, texts):
    """Read one length-prefixed float32 waveform per sentence from the physical engine."""
    raw = subprocess.check_output(
        ["node", ROOT / "tools/render_physical_tone.mjs", wasm],
        input=json.dumps({"profile": profile, "texts": texts}).encode(),
    )
    offset = 0
    spectra = []
    for text in texts:
        if offset + 4 > len(raw):
            raise ValueError("Missing physical waveform")
        n = struct.unpack_from("<I", raw, offset)[0]
        offset += 4
        try:
            spectra.append(spectrum(np.frombuffer(raw, "<f4", n, offset)))
        except ValueError as error:
            raise ValueError(f"Physical render of {text!r} - {error}") from error
        offset += 4 * n
    if offset != len(raw):
        raise ValueError("Unexpected data after the final physical waveform")
    return np.mean(spectra, axis=0)


def correction(response, difference):
    """Solve for smooth changes, accounting for the overlap between tone controls."""
    # Limit the influence of the upper bands where frication and noise dominate.
    weights = np.diag([1.0] * 13 + [0.7, 0.3, 0.04, 0.04, 0.04])
    smooth = np.diff(np.eye(BANDS), axis=0)
    penalty = 0.4 * np.eye(BANDS) + 0.5 * smooth.T @ smooth
    return np.linalg.solve(
        response.T @ weights @ response + penalty, response.T @ weights @ difference
    )


def fit(wasm, profile, texts, target):
    tone = np.asarray(profile.get("tone", [0.0] * BANDS))
    if (
        tone.shape != (BANDS,)
        or tone.dtype.kind not in "iuf"
        or not np.isfinite(tone).all()
        or np.any(np.abs(tone) > 18)
    ):
        raise ValueError("Expected ten tone settings between -18 and 18 dB")
    baseline = render(wasm, profile, texts)
    # Measure the effect of one dB in each band separately. Step down near
    # the engine's upper limit so that the whole probe stays in range.
    response = []
    for i, value in enumerate(tone):
        delta = 1 if value <= 17 else -1
        probe = tone.astype(float)
        probe[i] += delta
        measured = render(wasm, {**profile, "tone": probe.tolist()}, texts)
        response.append((measured - baseline) / delta)
    change = correction(np.column_stack(response), target - baseline)
    updated = tone + STRENGTH[profile["gender"]] * change
    return np.round(updated.clip(-18, 18), 1).tolist()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("refs", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--wasm", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, default=ROOT / "profiles")
    args = parser.parse_args()

    lines = json.loads((args.refs / "lines.json").read_text(encoding="utf-8-sig"))
    ids = select_readings(lines)
    texts = [lines[i] for i in ids]
    args.work.mkdir(exist_ok=False, parents=True)
    result = {}
    for speaker in SPEAKERS:
        path = args.profiles / f"qwen_{speaker}.json"
        profile = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(profile, dict) or profile.get("gender") != speaker:
            raise ValueError(f"Expected a {speaker} profile in {path}")
        target = np.mean([recording(args.refs / f"{speaker}_{i:03}.wav") for i in ids], axis=0)
        result[speaker] = fit(args.wasm, profile, texts, target)
        print(speaker, len(ids), "training readings", result[speaker], flush=True)
    (args.work / "tone.json").write_text(json.dumps(result) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
