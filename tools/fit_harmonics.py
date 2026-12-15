"""Fit the two low harmonic ratios of the v3 physical voice on held vowels.

Inputs are aligned training vowels. Each row contributes once, so a single
very long vowel cannot dominate. Output is 4 F1 rows by 4 F0 columns with
two signed bytes per cell in eighths of a decibel, H1-H2 then H1-H3.
"""

import argparse
import json
import subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import soundfile as sf
from scipy.fft import rfft, irfft

RENDER = r"""
const fs = require("node:fs");
const [wasm, model] = process.argv.slice(1);
const {exports:w} = new WebAssembly.Instance(new WebAssembly.Module(fs.readFileSync(wasm)), {});
const glue = new TextDecoder().decode(new Uint8Array(w.memory.buffer,w.tts_glue_ptr(),w.tts_glue_len()));
const {TTS} = Function("wasm",glue)(w);
const {cfg,texts} = JSON.parse(fs.readFileSync(0,"utf8"));
const voice = new TTS(cfg.gender);
voice.configure({folds:false,...cfg});
if(voice.loadOverlay(fs.readFileSync(model)) !== "any") throw Error("Expected a shared overlay");
voice.setOverlayStrength(0.38);
for(const text of texts) {
 const s = voice.speak(text);
 if(s.sampleRate !== 24000) throw Error("Expected 24 kHz");
 const header = Buffer.alloc(4);
 header.writeUInt32LE(s.samples.length);
 process.stdout.write(header);
 process.stdout.write(Buffer.from(new Uint8Array(s.samples.buffer,s.samples.byteOffset,s.samples.byteLength)));
}
voice.free();
"""

RATE = 24000
W = 1056
N = 2 * W
hann = np.hanning(W)
norm = irfft(abs(rfft(hann, N)) ** 2)[:W]
offsets = np.arange(-2, 3) * 120


def db(x):
    return 10 * np.log10(x + 1.0e-14)


def describe(x, spans, male):
    center = np.rint(spans.mean(1) * RATE).astype(int)
    start = (center[:, None] + offsets).ravel()
    frames = np.pad(x, W // 2)[start[:, None] + np.arange(W)] * hann
    ft = rfft(frames, N)
    p = abs(ft) ** 2
    e = (frames**2).sum(1)
    lo, hi = (60, 280) if male else (100, 420)
    lags = np.arange(round(RATE / hi) - 1, round(RATE / lo) + 2)
    ac = irfft(p)[:, lags] * norm[0] / ((e[:, None] + 1.0e-15) * norm[lags])
    idx = 1 + np.argmax(ac[:, 1:-1] - 0.12 * np.linspace(0, 1, len(lags) - 2), axis=1)
    a, b, c = ac[np.arange(len(idx))[:, None], idx[:, None] + np.arange(-1, 2)].T
    lag = lags[idx] + (0.5 * (c - a) / np.maximum(1.0e-12, 2 * b - a - c)).clip(-0.5, 0.5)
    f0 = RATE / lag
    # Interpolate the centered spectrum at H1..H3 frequencies.
    j = (N / RATE) * f0[:, None] * np.arange(1, 4)
    k = j.astype(int)
    r = np.arange(len(k))[:, None]
    x1 = ft[r, k] * (1j**k)
    x2 = ft[r, k + 1] * (1j ** (k + 1))
    v = x1 * (k + 1 - j) + x2 * (j - k)
    h = db(abs(v) ** 2) - db(e[:, None] * (W / 3))
    return np.column_stack(
        (12 * np.log2(f0 / 100), b.clip(0, 1), h[:, 0] - h[:, 1], h[:, 0] - h[:, 2])
    ).reshape(len(center), 5, 4)


def emit(what):
    work, refs, keys, warps, wasm, model, cfg = what
    lines = json.loads((refs / "lines.json").read_text(encoding="utf-8-sig"))
    g = keys[0].split("_")[0]
    texts = [lines[int(k.split("_")[1])] for k in keys]
    args = ["node", "-e", RENDER, wasm, model]
    buf = subprocess.check_output(args, input=json.dumps(dict(texts=texts, cfg=cfg)).encode())
    offset = 0
    data = []
    for key, warp in zip(keys, warps):
        n = int.from_bytes(buf[offset : offset + 4], "little")
        wave = np.frombuffer(buf, dtype="<f4", count=n, offset=offset + 4)
        offset += 4 * n + 4
        if n != len(warp) * 120 or not np.isfinite(wave).all():
            raise ValueError(f"Wrong frame count or invalid audio for {key}")
        vowels = json.loads((work / (key + ".json")).read_text())
        spans = np.array(
            [
                (int(round(on * 200)), int(round(off * 200)))
                for ph, st, on, off in vowels
                if off - on >= 0.1099
            ]
        )
        if not len(spans):
            continue
        center = spans.mean(1).astype(int)
        mark = warp[center]
        teacher, sr = sf.read(refs / (key + ".wav"), dtype=np.float32)
        if sr != 24000 or teacher.ndim != 1 or not np.isfinite(teacher).all():
            raise ValueError(f"Expected 24 kHz mono audio for {key}")
        good = (
            (mark[:, 0] > 0.040)
            & (mark[:, 0] < len(teacher) / sr - 0.040)
            & (mark[:, 1] >= 0.48)
            & (mark[:, 1] <= 2.1)
        )
        if not good.any():
            continue
        spans, center, mark = [a[good] for a in [spans, center, mark]]
        ac = np.fromfile(work / (key + ".ac"), "<f4").reshape(-1, 6)
        if len(ac) != len(warp):
            raise ValueError(f"Inconsistent control count for {key}")
        ac = ac[center[:, None] + np.arange(-2, 3)].mean(1)
        male = g == "male"
        q = describe(teacher, np.tile(mark[:, 0:1], (1, 2)), male)
        b = describe(wave, spans / 200, male)
        selected = targets(ac, mark[:, 1], b, q)
        if len(selected):
            data.append(selected)
    if offset != len(buf):
        raise ValueError("Unexpected bytes after render")
    return data


def gather(pairs, wasm, model, profiles, workers=6):
    if workers < 1:
        raise ValueError("Expected positive workers")
    tasks = []
    for work, refs in pairs:
        work, refs = Path(work), Path(refs)
        with np.load(work / "sequences.npz") as z:
            keys = z["keys"]
            if (
                not len(keys)
                or len(keys) != len(z["lengths"])
                or sum(z["lengths"]) != len(z["timing"])
            ):
                raise ValueError(f"Invalid alignment data for {work}")
            if any(int(k.split("_")[1]) % 5 == 4 for k in keys):
                raise ValueError(f"Reserved clip included in {work}")
            warps = np.split(z["timing"], np.cumsum(z["lengths"])[:-1])
        for g in ("male", "female"):
            cfg = json.loads((Path(profiles) / ("qwen_" + g + ".json")).read_text(encoding="utf8"))
            ix = np.where(np.char.startswith(keys, g))[0]
            if not len(ix):
                continue
            for lane in np.array_split(ix, max(1, len(ix) // 42)):
                tasks.append((work, refs, keys[lane], [warps[i] for i in lane], wasm, model, cfg))
    with ProcessPoolExecutor(workers) as pool:
        rows = [r for group in pool.map(emit, tasks) for r in group]
    if not rows:
        raise ValueError("No eligible long vowel pairs")
    return np.vstack(rows)


def basis(hz, first, step):
    position = np.clip((hz - first) / step, 0, 3)
    return np.maximum(0, 1 - np.abs(position[:, None] - np.arange(4)))


def fit(f0, f1, difference):
    """Robust bilinear fit with shrinkage in poorly sampled cells."""
    if difference.shape != (len(f0), 2) or len(f0) != len(f1) or len(f0) == 0:
        raise ValueError("Expected paired harmonic measurements")
    if not np.isfinite(np.column_stack((f0, f1, difference))).all():
        raise ValueError("Nonfinite harmonic measurements")
    x = basis(f0, 95, 50)
    y = basis(f1, 310, 120)
    design = (x[:, None, :] * y[:, :, None]).reshape(-1, 16)
    weights = np.zeros((16, 2))
    for _ in range(12):
        residual = difference - design @ weights
        # Downweight phase cancellations, tracking errors and misalignments.
        trust = 1 / np.maximum(1, np.abs(residual) / 4)
        for k in range(2):
            w = design.T * trust[:, k]
            weights[:, k] = np.linalg.solve(w @ design + 6 * np.eye(16), w @ difference[:, k])
    return np.rint(8 * weights).clip(-120, 120).astype("i1").tobytes()


def targets(ac, speed, student, teacher):
    """Match only reliable five-frame windows at the centre of each vowel."""
    ok = (speed > 0.55) & (speed < 1.85) & (ac[:, 4] > 0.60)
    for signal in (student, teacher):
        ok &= (signal[:, :, 1].min(1) > 0.68) & (np.ptp(signal[:, :, 0], axis=1) < 4)
    before, after = [np.median(a[ok, :, 2:4], axis=1) for a in (student, teacher)]
    return np.column_stack((ac[ok, :2], after - before))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--pair", action="append", nargs=2, type=Path, required=True, metavar=("WORK", "REFS")
    )
    parser.add_argument("--wasm", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, default=Path("profiles"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    rows = gather(args.pair, args.wasm, args.model, args.profiles, args.workers)
    raw = fit(rows[:, 0], rows[:, 1], rows[:, 2:])
    args.output.write_bytes(raw)
    print(f"Fitted {len(rows)} vowels, {len(raw)} bytes")
    print(np.frombuffer(raw, "i1").reshape(4, 8) / 8)


if __name__ == "__main__":
    main()
