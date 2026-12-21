"""Fit word-boundary timing and resonance from paired Serena readings.

Use the preceding SDK, matching profiles, and its original connected.bin.
The three output tables belong together. No teacher audio is stored in them.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import soundfile as sf

import fit_connected_speech as speech
from fit_tract_filter import PHONES, ROOT, RATE

OLD_ROWS = speech.TABLE[0] * len(PHONES)
EDGE_ROWS = 2 * len(PHONES)
EXTRA_ROWS = EDGE_ROWS + 64
GROUPS = (
    PHONES[1:17],
    ["M", "N", "NG"],
    ["L", "R", "W", "Y"],
    ["T"],
    ["D"],
    ["S", "Z"],
    ["F", "V", "TH", "SH", "ZH", "HH"],
    ["DH"],
    ["P", "B", "K", "G", "CH", "JH"],
)
CLASS = {ph: i for i, phones in enumerate(GROUPS) for ph in phones}


def features(ids, words, stresses):
    """Shared smoothstep ramp across each adjacent word pair."""
    t = np.arange(len(ids))
    idx, coef = speech.contexts(ids)
    rows = []
    weights = []
    for direction in (-1, 1):
        dist = np.full(len(ids), 10)
        for step in range(9, 0, -1):
            before = (t + (step - 1) * direction).clip(0, len(ids) - 1)
            after = (t + step * direction).clip(0, len(ids) - 1)
            use = (
                (words >= 0)
                & (words[after] >= 0)
                & (words[after] == words + direction)
                & (words[before] == words)
            )
            dist[use] = step
        near = ids[(t + (dist - 1) * direction).clip(0, len(ids) - 1)]
        far = ids[(t + dist * direction).clip(0, len(ids) - 1)]
        left, right = (far, near) if direction < 0 else (near, far)
        w = np.maximum(0, 1 - (dist - 0.5) / 9)
        w = w * w * (3 - 2 * w)
        rows.extend([left, right + len(PHONES)])
        weights.extend([w, w])

    vowel = (ids >= 1) & (ids <= 16)
    group = (ids - 1).clip(0, 15) + 16 * (stresses == 1)
    hit = np.r_[True, (ids[1:] != ids[:-1]) | (words[1:] != words[:-1])]
    start = np.maximum.accumulate(np.where(hit, t, 0))
    end = np.minimum.accumulate(np.where(np.r_[hit[1:], True], t + 1, len(ids))[::-1])[
        ::-1
    ]
    pos = 2 * ((t - start + 0.5) / (end - start)) - 1
    rows.extend([EDGE_ROWS + group, EDGE_ROWS + 32 + group])
    weights.extend([0.85 * vowel, vowel * pos])
    return np.column_stack([idx, np.stack(rows, 1) + OLD_ROWS]), np.column_stack(
        [coef, np.stack(weights, 1)]
    )


def collect(pairs, plan, other):
    """Log duration ratios for uninterrupted joins, on the original 5 ms grid."""
    edges = {
        end
        for (_, _, end), (_, start, _) in zip(plan["words"], plan["words"][1:])
        if start == end
    }
    a, b = plan["phones"], other
    for (ph, s, e), (nh, j, k), (_, m, n), (_, r, t) in zip(a, a[1:], b, b[1:]):
        if e in edges and j == e and n == r:
            pairs[CLASS[ph], CLASS[nh]].append([e - s, k - j, n - m, t - r])


def timing(pairs):
    values = np.zeros((9, 9, 2))
    for (i, j), items in pairs.items():
        samples = np.asarray(items)
        log_ratio = np.log((samples[:, 2:] + 2) / (samples[:, :2] + 2))
        values[i, j] = np.median(log_ratio, axis=0) * len(samples) / (len(samples) + 25)
    values *= 0.17
    # Apply more of the residual for /ð/, adjoining sibilants and hiatus.
    values[:, 7] *= 3
    values[1, 7, 0] *= 3
    values[5, 5] *= 3
    values[0, 0] *= 2
    return np.rint(values.clip(-0.23, 0.12) * 500).astype("i1").tobytes()


def pack(weights, original):
    if weights.shape != (OLD_ROWS + EXTRA_ROWS, 16) or not np.isfinite(weights).all():
        raise ValueError("Invalid join weights")
    q = weights.astype(float) * 20
    q[:OLD_ROWS] *= 0.32
    q[OLD_ROWS : OLD_ROWS + EDGE_ROWS] *= 0.62
    q[OLD_ROWS + EDGE_ROWS :] *= 0.32
    q[:OLD_ROWS] += np.frombuffer(original, "i1").reshape(OLD_ROWS, 16)
    result = np.rint(q).clip(-126, 126).astype("i1").tobytes()
    return result[: len(original)], result[len(original) :]


def item(pairs, plan, x, reference, enhanced, text):
    base = speech.example((x, plan["phones"]), reference, enhanced, text)
    ids = base[1]
    words = np.full(len(ids), -1)
    stress = np.zeros(len(ids))
    for i, (_, start, end) in enumerate(plan["words"]):
        words[start:end] = i
    vowels = [(s, e) for ph, s, e in plan["phones"] if ph in PHONES[1:17]]
    signs = [int(ph[-1]) for ph in plan["arp"].split() if ph[-1].isdigit()]
    for (start, end), value in zip(vowels, signs, strict=True):
        stress[start:end] = value
    collect(pairs, plan, reference[1])
    return (*base, *features(ids, words, stress), reference[0])


def prepare(args, lines):
    data = []
    pairs = defaultdict(list)
    with tempfile.TemporaryDirectory() as tmp:
        dry, neural, enh = [Path(tmp) / k for k in ("dry", "neural", "enhanced")]
        for d in (dry, neural, enh):
            d.mkdir()
        for folder, mode, rest in (
            (dry, "--rhythm", ["", args.teacher, neural]),
            (enh, "--vowels", [args.overlay]),
        ):
            subprocess.run(
                [
                    "node",
                    ROOT / "tools/render_source.mjs",
                    args.wasm,
                    args.profiles,
                    folder,
                    mode,
                    "female",
                    "female",
                    *rest,
                ],
                input=json.dumps(list(enumerate(lines))),
                text=True,
                check=True,
            )
        for i, line in enumerate(lines):
            stem = dry / f"female_{i:03d}"
            x, rate = sf.read(stem.with_suffix(".wav"), dtype="float32")
            if (
                rate != RATE
                or x.ndim != 1
                or len(x) % speech.HOP
                or not np.isfinite(x).all()
                or x.std() < 1e-7
            ):
                raise ValueError(f"Invalid physical render at {stem}")
            plan = json.loads(
                stem.with_suffix(".rhythm.json").read_text(encoding="utf8")
            )
            data.append(
                item(
                    pairs,
                    plan,
                    x,
                    speech.read_take(neural, i),
                    speech.read_take(enh, i),
                    line,
                )
            )
    return data, pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--wasm", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument(
        "--previous", type=Path, required=True, help="Pre-fit connected.bin"
    )
    parser.add_argument("--teacher", type=Path, default=ROOT / "overlays/neural.ttsn")
    parser.add_argument("--overlay", type=Path, default=ROOT / "overlays/tract.ttso")
    parser.add_argument(
        "--steps", type=int, default=480, help="Learning rate schedule length"
    )
    parser.add_argument(
        "--stop-at", type=int, default=320, help="Save this earlier checkpoint"
    )
    parser.set_defaults(neural=9.0, ctc=0.21, scale=0.65, mix=0.2, perceptual=2.0)
    args = parser.parse_args()
    lines = json.loads(args.prompts.read_text(encoding="utf8"))
    if (
        not isinstance(lines, list)
        or len(lines) < 18
        or not all(isinstance(v, str) and v.strip() for v in lines)
    ):
        parser.error("Supply at least 18 English prompts")
    previous = args.previous.read_bytes()
    if len(previous) != OLD_ROWS * 16 or min(args.steps, args.stop_at) < 1:
        parser.error("Expected a previous connected table and a positive step count")
    data, pairs = prepare(args, lines)
    fitted = speech.train(data, args, extra_rows=EXTRA_ROWS)
    connected, flow = pack(fitted, previous)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, blob in (
        ("connected", connected),
        ("flow", flow),
        ("joins", timing(pairs)),
    ):
        (args.output / (name + ".bin")).write_bytes(blob)
        print(name, len(blob), "bytes")


if __name__ == "__main__":
    main()
