"""Fit script style presets from accepted Qwen3-TTS character readings.

python tools/fit_expression.py target/paired57 recordings/cast57 target/expression.bin
"""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from fit_connected import character_recordings
from fit_conversation import track
from fit_glottis import ROOT, SPEAKERS, RATE

STYLES = (
    "curious",
    "delighted",
    "reassuring",
    "surprised",
    "hesitant",
    "disappointed",
    "inviting",
    "relieved",
    "playful",
    "casual",
)


def observe(job):
    work, refs, key, female, digest = job
    path = refs / (key + ".wav")
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Stale recording " + key)
    ref, sr = sf.read(path)
    if sr != RATE or ref.ndim != 1:
        raise ValueError("Expected mono 24 kHz audio")
    base = np.fromfile(work / (key + ".f32"), "<f4")

    def measure(x):
        t, values, register = track(x, female)
        width = np.diff(np.quantile(values[:, 0], [0.05, 0.95]))[0]
        power = np.mean(x[: len(x) // 120 * 120].reshape(-1, 120) ** 2, 1)
        active = np.flatnonzero(power > np.quantile(power, 0.9) * 0.001)
        gaps = np.diff(active) - 1
        length = (active[-1] - active[0] + 1 - gaps[gaps > 14].sum()) * 0.005
        pause = 0.005 * gaps.max()
        return register, np.log(max(width, 2)), np.log(length), pause

    a, b = measure(base), measure(ref)
    # Physical readings control for the text's inherent length and punctuation.
    return np.array([b[0], b[1], a[2] - b[2], b[3] - a[3]])


def fit(values, speakers, labels):
    # Centre each speaker first so a rejected line cannot bias the mixture
    # toward a character with a naturally higher register or faster pace.
    rows = []
    for voice in SPEAKERS:
        data = values[speakers == voice]
        styles = labels[speakers == voice]
        if any(np.sum(styles == name) < 2 for name in STYLES):
            raise ValueError("Insufficient coverage for " + voice)
        rows.append(
            [
                np.median(data[styles == name], axis=0) - np.median(data, axis=0)
                for name in STYLES
            ]
        )
    changes = np.median(rows, axis=0)
    # Conservative transfer. Keep the character's own pitch register and
    # learned punctuation response, especially the rise on a question.
    gain = np.array([0.50, 0.46, 0.50, 1.15])
    limit = np.array([1.7, 0.18, 0.13, 0.24])
    controls = np.clip(changes * gain, -limit, limit)
    if not np.isfinite(controls).all():
        raise ValueError("Invalid style targets")
    return np.rint(controls * [48, 500, 500, 500]).astype("i1")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("refs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    recipe = json.loads(
        (ROOT / "tools/qwen_characters_57.json").read_text(encoding="utf8")
    )
    rows = json.loads((args.refs / "manifest.json").read_text(encoding="utf8"))
    records = character_recordings(args.refs)
    if [r["text"] for r in rows] != recipe["lines"] or len(rows) != len(
        recipe["styles"]
    ):
        raise ValueError("Unexpected prompts")
    jobs = []
    for v, i in records:
        cfg = json.loads((ROOT / f"profiles/qwen_{SPEAKERS[v]}.json").read_text())
        jobs.append(
            (
                args.work,
                args.refs,
                f"{v}_{i:03}",
                cfg["gender"] == "female",
                rows[i][v]["sha256"],
            )
        )
    with ProcessPoolExecutor(6) as pool:
        values = np.stack(list(pool.map(observe, jobs, chunksize=8)))
    controls = fit(
        values,
        np.array([v for v, _ in records]),
        np.array([recipe["styles"][i] for _, i in records]),
    )
    for name, row in zip(STYLES, controls):
        print(name, row)
    args.output.write_bytes(controls.tobytes())


if __name__ == "__main__":
    main()
