"""Fit the small connected-speech EQ in src/render/tract_filter.rs.

Supply the *pre-correction* WASM and Serena profile and a JSON list of phrases.
The neural teacher and Tract+ only render training targets. All gradient
updates are confined to the table. No recognizer or overlay is exported.
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from eval import norm_text
from fit_tract_filter import BANDS, PHONES, RATE, ROOT

TAPS = 24
HOP = 120
CONTEXT = 6
N_BANDS = len(BANDS)
TABLE = (5, len(PHONES), N_BANDS)
HZ = np.fft.rfftfreq(1024, 1 / RATE)
BANK = np.exp(-0.5 * ((HZ[:, None] - BANDS) / np.maximum(150, 0.088 * BANDS)) ** 2)
BANK /= BANK.sum(axis=0)


def read_take(folder, i):
    stem = folder / f"female_{i:03d}"
    x, rate = sf.read(stem.with_suffix(".wav"), dtype="float32")
    if (
        rate != RATE
        or x.ndim != 1
        or len(x) % HOP
        or not np.isfinite(x).all()
        or x.std() < 1e-7
    ):
        raise ValueError(f"Invalid 24 kHz render at {stem}")
    return x, json.loads(stem.with_suffix(".phones.json").read_text())


def spectral(y, pos):
    index = np.rint(HOP * pos[:, None]).astype(int) + np.arange(-360, 360)
    x = np.take(y / y.std(), index, mode="clip")
    power = abs(np.fft.rfft(x * np.hanning(720), n=1024)) ** 2
    return 10 * np.log10(power @ BANK + 1e-7)


def example(physical, neural, enhanced, sentence):
    x, phones = physical
    y, other = neural
    z, same = enhanced
    if phones != same or len(z) != len(x):
        raise ValueError("Tract+ must share the dry voice's timing")
    if [p[0] for p in phones] != [p[0] for p in other]:
        raise ValueError("Teacher pronunciation mismatch")
    n = len(x) // HOP
    ids = np.zeros(n, dtype=np.int64)
    t = np.arange(n) + 0.5
    warp = np.zeros(n)
    for (ph, s, e), (_, j, k) in zip(phones, other):
        if not (0 <= s <= e <= n and 0 <= j <= k <= len(y) // HOP):
            raise ValueError("Phone outside render")
        if e == s:
            continue
        ids[s:e] = PHONES.index(ph)
        # Same 15 ms offset as the neural target in fit_vowel_gesture.
        warp[s:e] = j + (t[s:e] - s) / (e - s) * (k - j) - 3
    base = spectral(x, t)
    ref = (spectral(y, warp) - base).clip(-12, 12)
    trg = (spectral(z, t) - base).clip(-12, 12)
    return (
        x,
        ids,
        ref.astype("f"),
        trg.astype("f"),
        norm_text(sentence).upper().replace(" ", "|"),
        z,
    )


def prepare(args, sentences):
    with tempfile.TemporaryDirectory() as tmp:
        base, ref, enh = [
            Path(tmp) / name for name in ("physical", "neural", "enhanced")
        ]
        for path in (base, ref, enh):
            path.mkdir()
        for directory, options in (
            (base, ["", args.teacher, ref]),
            (enh, [args.overlay]),
        ):
            subprocess.run(
                [
                    "node",
                    ROOT / "tools" / "render_source.mjs",
                    args.wasm,
                    args.profiles,
                    directory,
                    "--vowels",
                    "female",
                    "female",
                    *options,
                ],
                input=json.dumps(list(enumerate(sentences))),
                text=True,
                check=True,
            )
        return [
            example(read_take(base, i), read_take(ref, i), read_take(enh, i), line)
            for i, line in enumerate(sentences)
        ]


def contexts(ids):
    """Current phone, onset, release, and phones 30 ms either side."""
    time = np.arange(len(ids))

    def edge(direction):
        length = np.zeros_like(ids)
        active = np.ones_like(ids, dtype=bool)
        for step in range(1, CONTEXT + 1):
            j = time + direction * step
            active &= (j >= 0) & (j < len(ids)) & (ids[j.clip(0, len(ids) - 1)] == ids)
            length += active
        return (CONTEXT - length) / CONTEXT

    prev = ids[np.maximum(0, time - CONTEXT)]
    nxt = ids[np.minimum(time + CONTEXT, len(ids) - 1)]
    features = np.column_stack([ids, ids, ids, prev, nxt]) + np.arange(5) * len(PHONES)
    weights = np.column_stack(
        [
            np.ones(len(ids)),
            edge(-1),
            edge(1),
            0.54 * (ids != prev),
            0.54 * (ids != nxt),
        ]
    )
    weights[ids == 0] = 0
    return features, weights


def filter_basis():
    w = (np.arange(128) + 0.5) / 128
    curves = np.stack([np.interp(RATE / 2 * w, BANDS, r) for r in np.eye(N_BANDS)])
    return (
        curves
        @ np.cos(np.pi * w[:, None] * np.arange(TAPS))
        / 128
        * (np.log(10) / 20)
        * np.r_[1, np.full(TAPS - 1, 2)]
    )


def filter_audio(x, shape, basis):
    """Differentiable approximation on dry PCM. Truncate smoothing after
    seven frames and use a 64-point FFT to recover minimum-phase taps.
    """
    batch, n = shape.shape[:2]
    smooth = shape.new_tensor(0.65 * 0.35 ** np.arange(7)[::-1].copy())[None, None]
    padded = F.pad(shape.transpose(1, 2).reshape(-1, 1, n), (6, 0))
    db = F.conv1d(padded, smooth).view(batch, N_BANDS, n).transpose(1, 2)
    cepstrum = db @ basis
    taps = torch.fft.irfft(torch.fft.rfft(cepstrum, n=64).exp())[..., :TAPS]
    history = F.pad(x, (TAPS - 1, 0)).unfold(1, TAPS, 1).view(batch, n, HOP, TAPS)
    current = taps.flip(-1)
    previous = F.pad(current[:, :-1], (0, 0, 1, 0))

    def apply(k):
        return (history @ k.unsqueeze(-1)).squeeze(-1)

    ramp = (torch.arange(HOP, device=x.device) + 0.5) / HOP
    output = torch.lerp(apply(previous), apply(current), ramp).reshape(batch, -1)
    return output, db


def pack(table, vowels, consonants):
    if tuple(table.shape) != TABLE or not torch.isfinite(table).all():
        raise ValueError("Invalid filter table")
    q = (table.detach().clamp(-5, 5) * 20).round().cpu().numpy().astype(float)
    # Preserve the silence-context rows when tuning the two groups separately.
    if vowels == consonants:
        q *= vowels
    else:
        q[:, 1:17] *= vowels
        q[:, 17:] *= consonants
    return np.rint(q).clip(-126, 126).astype("i1").tobytes()


def train(data, args, *, extra_rows=0):
    """Optionally fit extra word and vowel rows with fit_word_joins.py."""
    import torchaudio
    from huggingface_hub import hf_hub_download
    from transformers import Wav2Vec2ForCTC, WavLMForXVector

    torch.manual_seed(124)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    rng = np.random.default_rng(126)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float, device=device)

    name = "facebook/wav2vec2-base-960h"
    vocab = json.loads(Path(hf_hub_download(name, "vocab.json")).read_text())
    asr = Wav2Vec2ForCTC.from_pretrained(name).requires_grad_(False).to(device).eval()
    resamp = torchaudio.transforms.Resample(RATE, 16000).to(device)
    encoder = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").wavlm
    encoder.encoder.layers = encoder.encoder.layers[:6]
    encoder = encoder.to(device).requires_grad_(False).eval()

    def normalize(x):
        a = resamp(x)
        return (a - a.mean(1, keepdim=True)) / (a.std(1, keepdim=True) + 1e-6)

    def extract(a):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mixed):
            layers = encoder(a, output_hidden_states=True).hidden_states
        return torch.cat([F.normalize(k.float(), dim=-1) for k in layers[::2]], dim=2)

    def inputs(item):
        x, ids, ref, trg, txt, aud = item[:6]
        if extra_rows:
            features, weight, neural = item[6:]
        else:
            features, weight = contexts(ids)
            neural = None
        text = torch.tensor(
            [vocab[c] for c in txt if c in vocab], device=device, dtype=torch.long
        )
        if not text.numel():
            raise ValueError("Expected English words for the transcription loss")
        return (
            tensor(neural) if extra_rows else None,
            tensor(aud),
            tensor(x),
            torch.tensor(features, device=device),
            tensor(weight),
            tensor(ref),
            tensor(trg),
            text,
        )

    mixed = device.type == "cuda" and torch.cuda.is_bf16_supported()
    data = [inputs(it) for it in sorted(data, key=lambda it: len(it[1]))]
    basis = tensor(filter_basis())
    table = torch.nn.Parameter(
        torch.zeros((TABLE[0] * TABLE[1] + extra_rows, N_BANDS), device=device)
    )
    opt = torch.optim.AdamW([table], lr=0.077)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=0.0077)

    def stack(a):
        return torch.nn.utils.rnn.pad_sequence(a, batch_first=True)

    steps = min(args.steps, args.stop_at) if extra_rows else args.steps
    for it in range(steps):
        # Keep padding small by sampling a window of similar lengths.
        i = rng.integers(len(data) - 18 + 1)
        batch = rng.choice(18, 8, replace=False) + i
        neural, aud, x, idx, coef, ref, trg, txt = zip(*[data[j] for j in batch])
        txlen = torch.tensor(list(map(len, txt)))
        ns = torch.tensor(list(map(len, idx)))
        x, idx, coef, ref, trg, txt = map(stack, (x, idx, coef, ref, trg, txt))
        gain = table.clamp(-5, 5)
        shape = (coef[..., None] * gain[idx]).sum(2).clamp(-7.0, 6.0)
        revised, db = filter_audio(x, shape, basis)
        a = normalize(revised)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mixed):
            logits = asr(a).logits.float()
        loss = F.ctc_loss(
            logits.log_softmax(-1).transpose(0, 1),
            txt,
            (ns * 80 - 400) // 320 + 1,
            txlen,
            blank=asr.config.pad_token_id,
            zero_infinity=True,
        )
        mask = (coef[..., 0] > 0).float()
        pred = 0.5 * (db + F.pad(db[:, :-1], (0, 0, 1, 0)))
        goal = args.scale * (args.mix * trg + (1 - args.mix) * ref)
        fit = (
            F.smooth_l1_loss(pred, goal, beta=2.0, reduction="none").mean(-1) * mask
        ).mean()
        # Tract+ shares the exact waveform timing. Neural speech has a
        # different clock, so compare pooled features without aligning frames.
        with torch.no_grad():
            right = extract(normalize(stack(aud)))
            if extra_rows:
                reference = extract(normalize(stack(neural)))
        left = extract(a)
        local = (left - right).square().sum(2).mean()
        overall = (left.mean((0, 1)) - right.mean((0, 1))).square().sum()
        voice = 0.0
        if extra_rows:
            centre = (left.mean((0, 1)) - reference.mean((0, 1))).square().sum()
            spread = (left.std((0, 1)) - reference.std((0, 1))).square().sum()
            voice = args.neural * (centre + 0.25 * spread)
        cost = (
            voice
            + args.perceptual * (local * 0.17 + overall)
            + args.ctc * loss
            + 0.105 * fit
            + 0.0018 * gain.square().mean()
            + 0.002 * gain.diff(dim=-1).square().mean()
            + 0.002 * shape.diff(dim=1).square().mean()
        )
        opt.zero_grad()
        cost.backward()
        torch.nn.utils.clip_grad_norm_([table], max_norm=0.08, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if (it + 1) % 40 == 0 or it + 1 == steps:
            print(
                f"Step {it + 1}  CTC {loss.item():.4f}  spectrum {fit.item():.4f}",
                flush=True,
            )
    if extra_rows:
        return table.detach().clamp(-5, 5).cpu().numpy()
    return pack(table.view(TABLE), args.vowels, args.consonants)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sentences", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--wasm", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, default=ROOT / "overlays/neural.ttsn")
    parser.add_argument("--overlay", type=Path, default=ROOT / "overlays/tract.ttso")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--perceptual", type=float, default=6.0)
    parser.add_argument("--ctc", type=float, default=0.18)
    parser.add_argument("--scale", type=float, default=0.25)
    parser.add_argument(
        "--mix", type=float, default=0.55, help="Tract+ share of spectral target"
    )
    parser.add_argument("--vowels", type=float, default=1.0)
    parser.add_argument("--consonants", type=float, default=1.0)
    args = parser.parse_args()
    sentences = json.loads(args.sentences.read_text(encoding="utf-8"))
    if (
        not isinstance(sentences, list)
        or len(sentences) < 18
        or not all(isinstance(s, str) and s.strip() for s in sentences)
    ):
        parser.error("Supply a JSON list of at least 18 English sentences")
    if args.steps < 1 or not 0 <= args.mix <= 1:
        parser.error("Expected positive steps and a mix between zero and one")
    data = prepare(args, sentences)
    args.output.write_bytes(train(data, args))


if __name__ == "__main__":
    main()
