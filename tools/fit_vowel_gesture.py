"""Fit the physical female vowel trajectories from a frozen neural reference.

Use the pre-fit speech engine and profiles. The input is a JSON list of training
sentences. Each pair is rendered on its own 5 ms phone clock. No recordings,
decoder or pitch contours are packed into the output.
"""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import soundfile as sf

from fit_tract_filter import BANDS, PHONES, RATE, ROOT


VOWELS = PHONES[1:17]
KNOTS = np.linspace(0.1, 0.9, 5)
HZ = np.fft.rfftfreq(1024, 1 / RATE)
BANK = np.exp(-0.5 * ((HZ[:, None] - BANDS) / np.maximum(165, 0.088 * BANDS)) ** 2)
BANK /= BANK.sum(axis=0)


def contours(audio, positions):
    """Local power and level-independent colour in the renderer's 16 bands."""
    if audio.ndim != 1 or not np.isfinite(audio).all() or audio.std() < 1e-8:
        raise ValueError("Expected non-silent mono speech")
    indices = np.rint(positions[:, None] * 120).astype(int) + np.arange(-384, 384)
    frames = np.take(audio / audio.std(), indices, mode="clip") * np.hanning(768)
    power = abs(np.fft.rfft(frames, n=1024)) ** 2
    db = 10 * np.log10(power.sum(axis=1, keepdims=True) + 1e-10)
    bands = 10 * np.log10(power @ BANK + 1e-10)
    return np.hstack([db, bands - db])


def examples(physical, neural):
    (phones, source), (targets, teacher) = physical, neural
    if [v for v, _, _ in phones] != [v for v, _, _ in targets]:
        raise ValueError("The two voices must use the same pronunciation")
    groups, left, right = [], [], []
    for j, ((v, a, b), (_, c, d)) in enumerate(zip(phones, targets)):
        if v not in VOWELS or b - a < 18 or d - c < 14:
            continue
        following = phones[j + 1] if j + 1 < len(phones) else None
        next_phone = following[0] if following and following[1] - b < 4 else "SIL"
        if next_phone in ("M", "N", "NG"):
            context = 2
        elif next_phone in ("SIL", "P", "T", "K", "CH", "F", "TH", "S", "SH", "HH"):
            context = 0
        else:
            context = 1
        groups.append((VOWELS.index(v), context))
        left.extend(a + (b - a) * KNOTS)
        # The acoustic envelope leads this teacher's labels by about 15 ms.
        # Stay inside the target so the next sound contributes less at release.
        right.extend(c + (d - c) * (0.06 + 0.88 * KNOTS) - 3)
    if not groups:
        return []
    difference = contours(teacher, np.asarray(right)) - contours(
        source, np.asarray(left)
    )
    return list(zip(groups, difference.reshape(-1, 5, 17)))


def fit(rows):
    """Shrink rare vowel and context combinations towards their marginal fits."""
    if not rows:
        raise ValueError("No matched sustained vowels")
    keys, changes = map(np.asarray, zip(*rows))
    common = np.median(changes, axis=0)

    def estimate(mask, prior):
        n = mask.sum()
        if not n:
            return prior
        return prior + (np.median(changes[mask], axis=0) - prior) * n / (n + 25)

    table = np.empty((len(VOWELS), 3, 5, 17))
    for v in range(len(VOWELS)):
        vowel = keys[:, 0] == v
        for j in range(3):
            context = keys[:, 1] == j
            prior = estimate(vowel, common) + (estimate(context, common) - common)
            table[v, j] = estimate(vowel & context, prior)
    return table


def pack(table):
    """Split level between glottal pressure and the existing tract filter."""
    level = np.clip(table[..., 0], -7, 4)
    level = (level - level[:, :, 1:3].mean(axis=-1, keepdims=True)).clip(-5, 3)
    # Limit sensitivity to the last few frames, especially before a stop.
    level[:, :, -1] = 0.6 * level[:, :, -1] + 0.4 * level[:, :, -2]
    level = 0.2 * level + 0.42 * np.array([0.5, 1, 0.7, 0.25, 0])
    spectrum = table[..., 1:].clip(-7, 8)
    spectrum -= 0.25 * spectrum.mean(axis=2, keepdims=True)
    # Keep the existing voice's low harmonics and high-frequency air.
    spectrum *= np.array([0.65] * 5 + [1] * 6 + [0.8] * 5) * 0.44
    db = np.concatenate(
        [0.35 * level[..., None], spectrum + 0.65 * level[..., None]], axis=-1
    )
    return connected_release(np.rint(db / 0.05).clip(-126, 126))


def connected_release(original):
    """Recalibrate the existing five knots for the connected-speech filter.

    Start with quantized values so a previous fit can be updated without
    rendering the corpus again. Share the gentle fall between pressure and
    the tract. The runtime still fades the gesture out at each boundary.
    """
    q = np.array(original, dtype=float, copy=True).reshape(16, 3, 5, 17)
    release = np.array([0.6, 0.35, 0, -1.15, -2.55]) * 0.6 * 20
    q[..., 1:] *= 1.5
    q[..., 1:] += 0.72 * release[:, None]
    q[..., 0] += 0.28 * release
    return np.rint(q).clip(-126, 126).astype("i1").tobytes()


def load(folder, i, *, with_words=False):
    key = f"female_{i:03}"
    suffix = ".rhythm.json" if with_words else ".phones.json"
    labels = json.loads((folder / (key + suffix)).read_text(encoding="utf8"))
    audio, rate = sf.read(folder / (key + ".wav"))
    if rate != RATE:
        raise ValueError("Expected 24 kHz audio")
    return labels, audio


def paired_renders(lines, wasm, profiles, teacher, *, rhythm=False, with_words=False):
    """Yield phone/audio pairs, rhythm labels alone, or full labels with audio."""
    if rhythm and with_words:
        raise ValueError("Select either rhythm labels or labelled audio")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        refs = work / "refs"
        refs.mkdir()
        subprocess.run(
            [
                "node",
                ROOT / "tools/render_source.mjs",
                wasm,
                profiles,
                work,
                "--rhythm" if rhythm or with_words else "--vowels",
                "female",
                "female",
                "",
                teacher,
                refs,
            ],
            input=json.dumps(list(enumerate(lines))),
            text=True,
            check=True,
        )
        for i in range(len(lines)):
            if rhythm:
                name = f"female_{i:03}.rhythm.json"
                yield tuple(
                    json.loads((folder / name).read_text(encoding="utf8"))
                    for folder in (work, refs)
                )
            else:
                yield tuple(
                    load(folder, i, with_words=with_words) for folder in (work, refs)
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--wasm", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    args = parser.parse_args()
    lines = json.loads(args.prompts.read_text(encoding="utf8"))
    if not isinstance(lines, list) or not all(
        isinstance(s, str) and s.strip() for s in lines
    ):
        parser.error("Provide a JSON list of nonempty training sentences")
    rows = []
    for pair in paired_renders(lines, args.wasm, args.profiles, args.teacher):
        rows.extend(examples(*pair))
    data = pack(fit(rows))
    args.output.write_bytes(data)
    print(f"{len(rows)} vowels from {len(lines)} sentences, {len(data)} bytes")


if __name__ == "__main__":
    main()
