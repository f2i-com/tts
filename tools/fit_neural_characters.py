"""Learn per-phone changes in neural timbre from a checked character corpus.

Render with the target TTSN, disabling any previous character correction.
Keep training audio, holdouts and intermediate files out of the runtime.
Pass --separate for the second fit on matched lines from all six speakers.
This step needs PyTorch, Transformers, microsoft/wavlm-base-plus-sv and
facebook/wav2vec2-base-960h. Low-precision GPU training can vary slightly.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d

import align
from fit_connected import character_recordings
from fit_glottis import SPEAKERS, ROOT, RATE

# Matches the public neuralCharacter IDs and the two contiguous Ph ranges.
NAMES = ("cedar", "ivy", "kit", "pippa", "basil", "mara")
PHONES = "IY IH EH AE AA AO UH UW AH AX ER EY AY OY AW OW M N NG L R W Y".split()
BANDS = np.arange(62) * 6 * RATE / 1024
FREQ = np.fft.rfftfreq(1024, 1 / RATE)
BANK = np.exp(-0.5 * ((FREQ[:, None] - BANDS) / np.maximum(150, BANDS * 0.08)) ** 2)
BANK /= BANK.sum(axis=0)


def render(args, folder):
    profiles = folder / "profiles"
    profiles.mkdir()
    for name in NAMES:
        file = f"qwen_{name}.json"
        profile = json.loads((args.profiles / file).read_text(encoding="utf8"))
        profile.pop("neuralCharacter", None)
        profile.pop("neuralAmount", None)
        (profiles / file).write_text(json.dumps(profile), encoding="utf8")
    pairs = []
    held = set()
    batches = {name: [] for name in NAMES}
    for refs in args.refs:
        rows = json.loads((refs / "manifest.json").read_text(encoding="utf8"))
        accepted = set(character_recordings(refs))
        for row in rows:
            if row["split"] == "validation":
                held.add(row["text"].lower().strip())
        for speaker, name in SPEAKERS.items():
            if name not in batches:
                continue
            for i, row in enumerate(rows):
                if (speaker, i) not in accepted:
                    continue
                wav = refs / f"{speaker}_{i:03}.wav"
                if (
                    hashlib.sha256(wav.read_bytes()).hexdigest()
                    != row[speaker]["sha256"]
                ):
                    raise ValueError(f"Reference changed: {wav}")
                batches[name].append((row["text"], wav))

    def synth(name):
        jobs = []
        for text, wav in batches[name]:
            if text.lower().strip() in held:
                continue
            key = f"{name}_{len(jobs):03}"
            pairs.append((name, folder / key, wav))
            jobs.append((len(jobs), text))
        if not jobs:
            raise ValueError(f"No training recordings for {name}")
        subprocess.run(
            [
                "node",
                ROOT / "tools/render_source.mjs",
                args.wasm,
                profiles,
                folder,
                "--vowels",
                name,
                name,
                args.model,
            ],
            input=json.dumps(jobs),
            text=True,
            check=True,
        )

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(synth, NAMES))
    return sorted(pairs)


def envelope(y, times):
    indices = np.rint(times * RATE).astype(int).clip(0, len(y))
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(y, 512), 1024)[indices]
    power = abs(np.fft.rfft(frames * np.hanning(1024))) ** 2
    level = power.sum(axis=1)
    shape = 10 * np.log10((power @ BANK) / (level[:, None] + 1.0e-10) + 1.0e-9)
    return shape, 10 * np.log10((level + 1.0e-9) / (np.percentile(level, 90) + 1.0e-9))


def extract(pair):
    name, stem, wav = pair
    x, sr = sf.read(stem.with_suffix(".wav"))
    y, rate = sf.read(wav)
    if (
        sr != RATE
        or rate != RATE
        or any(
            a.ndim != 1 or not np.isfinite(a).all() or a.std() < 1.0e-7 for a in (x, y)
        )
    ):
        raise ValueError(f"Expected two non-silent mono 24 kHz recordings: {stem}")
    phones = json.loads(stem.with_suffix(".phones.json").read_text())
    # Labelled 5 ms frames include the lead of the neural synthesizer.
    points = np.array(
        [
            (PHONES.index(ph), u, (a + (b - a) * u - 3) / 200)
            for ph, a, b in phones
            if ph in PHONES and b - a >= 6
            for u in (0.2, 0.35, 0.5, 0.65, 0.8)
        ]
    )
    if not len(points):
        return name, np.empty((0, 3 + len(BANDS)))
    at = points[:, 2]
    warp = align.warp(x, sr, y, rate)
    mapped = warp(at - 0.0125) + 0.0125
    src, level = envelope(x, at)
    dest, other = envelope(y, mapped)
    confidence = np.clip((np.minimum(level, other) + 26) / 16, 0, 1) * np.clip(
        (16 - abs(level - other)) / 12, 0, 1
    )
    return name, np.column_stack((points[:, :2], confidence, dest - src))


def fit(rows):
    """Shrink noisy phones towards the character's average spectral shape."""
    index, pos, w = rows[:, :3].T
    if w.sum() < 10:
        raise ValueError("Too few aligned frames")
    delta = rows[:, 3:].clip(-12, 12)
    common = np.average(delta, axis=0, weights=w)
    result = []
    for i in range(len(PHONES)):
        valid = index == i
        weights = w[valid]
        u = pos[valid]
        design = np.column_stack([1 - u, u])
        lhs = design.T * weights
        prior = 35 * np.eye(2) + 25 * np.array([[1, -1], [-1, 1]])
        coeff = np.linalg.solve(lhs @ design + prior, lhs @ (delta[valid] - common))
        result.append(common + coeff)
    result = gaussian_filter1d(result, 0.68, axis=-1)
    return result - result[..., :10].mean(axis=-1, keepdims=True) * 0.65


def pack(table, strength):
    if table.shape != (6, len(PHONES), 2, len(BANDS)) or not np.isfinite(table).all():
        raise ValueError("Invalid character table")
    if not np.isfinite(strength):
        raise ValueError("Invalid table strength")
    return np.rint(table * strength * 20).clip(-120, 120).astype("i1").tobytes()


def common_lines(pairs):
    """Only compare voices saying the same line with six approved recordings."""
    manifests = {}
    groups = {name: {} for name in NAMES}
    for name, stem, wav in pairs:
        key = wav.parent
        if key not in manifests:
            manifests[key] = json.loads(
                (key / "manifest.json").read_text(encoding="utf8")
            )
        index = int(wav.stem.rsplit("_", 1)[1])
        row = manifests[key][index]
        if row["split"] != "training":
            raise ValueError("Unexpected validation recording")
        groups[name][row["text"]] = (stem, wav)
    texts = sorted(set.intersection(*(set(g) for g in groups.values())))
    if not texts:
        raise ValueError("No common prompts across the six voices")
    return [[(*g[t], t) for t in texts] for g in groups.values()]


def trajectory(phones, samples):
    """Approximate the engine's two time knots and phone-dependent gain at 16 kHz."""
    # Each 10 ms analysis step spans two 5 ms frames. Compensate the
    # neural labels' 15 ms lead-in before mapping into the audio.
    t = np.arange(samples // 160 + 1) * 2 + 3
    ids = np.zeros(len(t), np.int64)
    weights = np.zeros((len(t), 2), np.float32)
    for ph, start, end in phones:
        if ph not in PHONES or end <= start:
            continue
        idx = PHONES.index(ph)
        selected = (t >= start) & (t < end)
        ids[selected] = idx
        u = (t[selected] - start) / (end - start)
        mix = 1.0 if idx < 16 else 0.32 if idx < 19 else 0.72
        weights[selected] = np.column_stack([1 - u, u]) * mix
    return ids, weights


def refine(pairs, baseline, steps=220):
    """Fit speaker separation on matched prompts, retaining a speech-recognition loss.

    Keep both pretrained encoders frozen. The differentiable approximation
    filters the same voiced phones and spectral knots as neural/tract.rs.
    Only the table is updated.
    """
    import torch
    import torch.nn.functional as F
    from scipy.signal import resample_poly
    from transformers import WavLMForXVector, Wav2Vec2ForCTC
    from huggingface_hub import hf_hub_download
    import eval as E

    def audio(path):
        x, rate = sf.read(path, dtype="float32")
        if rate != RATE or x.ndim != 1 or len(x) < RATE // 5:
            raise ValueError(f"Invalid speaker example {path}")
        return torch.from_numpy(resample_poly(x, 2, 3)).float()

    def example(stem, target, text):
        x = audio(stem.with_suffix(".wav"))
        ids, weights = trajectory(
            json.loads(stem.with_suffix(".phones.json").read_text()), len(x)
        )
        return x, torch.from_numpy(ids), torch.from_numpy(weights), audio(target), text

    groups = common_lines(pairs)
    src = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mixed = src.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.set_num_threads(2)
    torch.manual_seed(72)
    rng = np.random.default_rng(72)
    model = (
        WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv")
        .to(src)
        .requires_grad_(False)
        .eval()
    )

    def emb(x, lengths):
        mask = torch.arange(x.shape[1], device=src) < lengths[:, None]
        x = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1.0e-6)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mixed):
            sp = model(x, attention_mask=mask.long()).embeddings
        return F.normalize(sp.float())

    data = []
    chosen = rng.choice(len(groups[0]), min(len(groups[0]), 192), replace=False)
    for group in groups:
        data.append([example(*group[j]) for j in chosen])
    print("Matched speaker prompts", len(chosen), flush=True)

    def stack(xs):
        return torch.nn.utils.rnn.pad_sequence(xs, batch_first=True).to(src)

    def lengths(xs):
        return torch.tensor([len(x) for x in xs], device=src)

    with torch.no_grad():
        # Average the reference embeddings over different lines to keep
        # the timbre target independent of a particular line's delivery.
        ids = []
        for g in data:
            examples = [v[3] for v in g]
            reps = [
                emb(stack(examples[i : i + 12]), lengths(examples[i : i + 12]))
                for i in range(0, len(g), 12)
            ]
            ids.append(F.normalize(torch.cat(reps).mean(0), dim=0))
        ref = torch.stack(ids)
    center = torch.tensor(baseline * 0.6, dtype=torch.float32, device=src)
    table = torch.nn.Parameter(center.clone())
    opt = torch.optim.AdamW([table], lr=0.093, weight_decay=0.0)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 220, eta_min=0.025)
    # Map a 640-point STFT to the table's 140.625 Hz grid.
    freq = torch.arange(321, device=src) * 25 / float(BANDS[1])
    left = freq.long().clamp(0, 60)
    frac = freq - left
    fade = ((8000 - torch.arange(321, device=src) * 25) / 480).clip(0, 1)
    win = torch.hann_window(640, device=src)
    names = torch.arange(6, device=src)
    title = "facebook/wav2vec2-base-960h"
    modelctc = (
        Wav2Vec2ForCTC.from_pretrained(title).requires_grad_(False).eval().to(src)
    )
    vocab = json.loads(Path(hf_hub_download(title, "vocab.json")).read_text())
    labels = []
    for *_, text in data[0]:
        label = E.norm_text(text).upper().replace(" ", "|")
        if not label or any(c not in vocab for c in label):
            raise ValueError(f"Unsupported training text for the recognizer: {text!r}")
        labels.append(
            torch.tensor([vocab[c] for c in label], dtype=torch.long, device=src)
        )
    # Compare only characters sharing one base voice.
    siblings = torch.tensor(
        [[0, 2], [2, 4], [0, 4], [1, 3], [1, 5], [3, 5]], device=src
    )
    for step in range(steps):
        ix = rng.integers(len(data[0]))
        batch = [g[ix] for g in data]
        xs, ids, pos, _, _ = zip(*batch)
        samples = stack(xs)
        spec = torch.stft(samples, 640, 160, window=win, return_complex=True)
        delta = (table[names[:, None], stack(ids)] * stack(pos)[:, :, :, None]).sum(2)
        db = F.conv1d(
            delta.transpose(1, 2),
            samples.new_tensor([0.25, 0.5, 0.25]).reshape(1, 1, 3).expand(62, -1, -1),
            padding=1,
            groups=62,
        )
        response = (
            db[:, left] * (1 - frac[None, :, None])
            + db[:, left + 1] * frac[None, :, None]
        ) * fade[None, :, None]
        y = torch.istft(
            spec * (response * 0.11512925).exp(),
            640,
            160,
            window=win,
            length=samples.shape[-1],
        )
        sp = emb(y, lengths(xs))
        match = (sp * ref).sum(1).mean()
        similar = ((sp @ sp.T)[siblings[:, 0], siblings[:, 1]]).mean()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mixed):
            rec = modelctc(
                (y - y.mean(1, keepdim=True)) / (y.std(1, keepdim=True) + 1.0e-6)
            ).logits.float()
        lab = labels[ix]
        dec = F.ctc_loss(
            rec.log_softmax(-1).transpose(0, 1),
            lab.repeat(6, 1),
            ((lengths(xs) - 400) // 320 + 1).cpu(),
            torch.full((6,), len(lab)),
            blank=modelctc.config.pad_token_id,
            zero_infinity=True,
        )
        # Encourage separation while preserving each voice's reference
        # identity and the recognizer's ability to recover the words.
        # Dampen sharp peaks and abrupt changes within a phone.
        loss = (
            0.10 * dec
            + 0.9 * similar
            - 0.75 * match
            + 0.001 * (table - center).square().mean()
            + 0.0025 * table.diff(dim=-1).square().mean()
            + 0.00065 * table.diff(dim=2).square().mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
        with torch.no_grad():
            table.clamp_(-6, 6)
        if (step + 1) % 20 == 0 or step == 0:
            print(
                step + 1,
                "match",
                float(match.detach()),
                "sim",
                float(similar.detach()),
                "diff",
                float((table.detach() - center).square().mean().sqrt()),
                flush=True,
            )
    return table.detach().cpu().numpy()


def combine(baseline, refined):
    """Damp narrow-band changes before rounding to the engine's 0.05 dB grid."""
    delta = gaussian_filter1d(refined - 0.6 * baseline, 0.65, axis=-1)
    return 0.75 * baseline + 0.38 * delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("refs", type=Path, nargs="+")
    parser.add_argument("--wasm", type=Path, default=ROOT / "pkg/tts.wasm")
    parser.add_argument("--profiles", type=Path, default=ROOT / "profiles")
    parser.add_argument("--model", type=Path, default=ROOT / "overlays/neural.ttsn")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--strength", type=float, default=0.6)
    parser.add_argument(
        "--separate",
        action="store_true",
        help="Refine voice identity with WavLM and a frozen recognizer",
    )
    args = parser.parse_args()
    if args.workers < 1 or not np.isfinite(args.strength):
        parser.error("Expected a positive worker count and finite table strength")
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        pairs = render(args, Path(tmp))
        print("Rendered", len(pairs), "reference pairs", flush=True)
        groups = {name: [] for name in NAMES}
        with ProcessPoolExecutor(args.workers) as pool:
            for name, rows in pool.map(extract, pairs, chunksize=8):
                groups[name].append(rows)
        table = np.stack([fit(np.concatenate(groups[k])) for k in NAMES])
        if args.separate:
            # Keep the saved .npy on the same scale as the initial fit so
            # both tables use the existing --strength adjustment.
            table = combine(table, refine(pairs, table)) / 0.6
    np.save(args.output / "characters.npy", table)
    data = pack(table, args.strength)
    (args.output / "characters.bin").write_bytes(data)
    print("Fitted", len(data), "bytes", {k: len(v) for k, v in groups.items()})


if __name__ == "__main__":
    main()
