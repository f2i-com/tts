"""Fine-tune the spectral and pulse networks and export a v4 base for fit_refiner.py."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import soundfile as sf

import fit_excitation as pulse
import fit_tract_overlay as base
from fit_tract_overlay import HOP, SR
from pack_tract import convert


def prepare(args):
    args.work.mkdir(parents=True, exist_ok=True)
    jobs, workers = base.render_training(args, "--detail")
    pairs = [(args.work, args.refs, f"{g}_{i:03}") for g in base.SPEAKERS for i, _ in jobs]
    with ProcessPoolExecutor(workers) as pool:
        data = list(pool.map(partial(base.measure, timing=True), pairs, chunksize=4))
    rows, timing = zip(*data)
    np.savez(
        args.work / "sequences.npz",
        keys=[key for _, _, key in pairs],
        rows=np.vstack(rows),
        timing=np.vstack(timing),
        lengths=[len(r) for r in rows],
    )
    print(f"Aligned {len(rows)} training clips in {args.work}", flush=True)


def load_model(raw):
    """Resume the two base networks from a v3 through v6 overlay."""
    import torch

    version = int.from_bytes(raw[4:8], "little")
    if version in (4, 5, 6):
        raw = convert(raw, unpack=True)
    elif version != 3:
        raise ValueError("Connected speech training needs a TTSO v3 through v6 model")
    net, trunk = pulse.unpack(raw)
    head = pulse.network()
    pos = len(trunk)
    with torch.no_grad():
        for layer in (head[0], head[2]):
            n = layer.out_features
            q = np.frombuffer(raw, "i1", layer.weight.numel(), pos).reshape(n, -1)
            pos += q.nbytes
            param = np.frombuffer(raw, "<f4", 2 * n, pos)
            pos += param.nbytes
            layer.weight.copy_(torch.from_numpy(q * param[:n, None]))
            layer.bias.copy_(torch.from_numpy(param[n:].copy()))
    if pos != len(raw):
        raise ValueError("Unexpected TTSO v3 length")
    return net, head


def sustained_centres(work, key, length):
    """Return frame centres of vowels lasting at least 130 ms."""
    for _, _, on, off in json.loads((work / (key + ".json")).read_text()):
        start, end = round(on * SR / HOP), round(off * SR / HOP)
        if not 0 <= start < end <= length:
            raise ValueError(f"Invalid vowel boundaries in {key}")
        if end - start >= 26:
            yield (start + end) // 2


def character_recordings(refs):
    """Only accepted training examples, using the same holdout across the cast."""
    from fit_glottis import SPEAKERS

    rows = json.loads((refs / "manifest.json").read_text(encoding="utf8"))
    lines = json.loads((refs / "lines.json").read_text(encoding="utf8"))
    if len(set(" ".join(t.lower().split()) for t in lines)) != len(lines):
        raise ValueError("Repeated character prompt")
    if len(rows) != len(lines) or any(
        row["index"] != i or row["text"] != lines[i]
        or row["split"] != ("validation" if i % 5 == 4 else "training")
        for i, row in enumerate(rows)
    ):
        raise ValueError("Character manifest and prompt split disagree")
    return [(name, row["index"]) for name in SPEAKERS for row in rows
            if row["split"] == "training" and row[name]["ok"]]


def sampler(datasets, device, batch=16, width=180, holds=False, rendered=None, source_version=4):
    """Keep utterance boundaries and the teacher time of every physical frame."""
    import torch

    sizes, batches, timing, signals, targets = [], [], [], [], []
    sustained = []
    for work, refs in datasets:
        with np.load(work / "sequences.npz") as data:
            lengths = data["lengths"]
            if data.get("overlay_version", 4) != source_version:
                raise ValueError(f"Train the refiner with v{source_version} source renders")
            keys = character_recordings(refs) if "characters" in data else pulse.recordings(refs)
            if not np.array_equal(data["keys"], [f"{g}_{n:03}" for g, n in keys]):
                raise ValueError("Unexpected training split for " + str(work))
            sizes.append(len(lengths))
            batches.append(torch.as_tensor(data["rows"], device=device))
            timing.append(torch.as_tensor(data["timing"], device=device))
        if (
            len(keys) != len(lengths)
            or sum(lengths) != len(batches[-1])
            or timing[-1].shape != (sum(lengths), 2)
        ):
            raise ValueError("Regenerate training cache for " + str(work))
        for (g, n), length in zip(keys, lengths):
            key = f"{g}_{n:03}"
            # The refiner trains on the actual playback of the same
            # utterance. Its controls and alignment are unchanged.
            folder = work if rendered is None else rendered / work.name
            src = np.fromfile(folder / (key + ".f32"), "<f4")
            ref, sr = sf.read(refs / (key + ".wav"), dtype="float32")
            if sr != SR or ref.ndim != 1 or len(src) != length * HOP:
                raise ValueError(f"Invalid paired audio for {key}")
            if holds and length >= width and len(ref) >= width * HOP:
                sustained.extend((len(signals), t) for t in sustained_centres(work, key, length))
            signals.append(src)
            targets.append(ref)
    lengths = torch.tensor([len(x) // HOP for x in signals], device=device)
    counts = torch.tensor([len(x) for x in targets], device=device)
    src = torch.as_tensor(np.concatenate(signals), device=device)
    dst = torch.as_tensor(np.concatenate(targets), device=device)
    starts = lengths.cumsum(0) - lengths
    ref_starts = counts.cumsum(0) - counts
    rows = torch.cat(batches)
    maps = torch.cat(timing)

    # Draw at least half the crops uniformly across the pooled data. Divide the
    # remaining crops evenly among corpora to include the smaller dialogue sets.
    eligible = (lengths >= width) & (counts >= width * HOP)
    groups = [torch.where(eligible)[0]]
    for group in torch.split(torch.arange(len(lengths), device=device), sizes):
        groups.append(group[eligible[group]])
    if any(not len(x) for x in groups):
        raise ValueError("Need at least one sufficiently long pair per corpus")
    # A batch may have fewer non-pooled slots than reference corpora.
    # Sample the corpus first, then a valid clip from that corpus.
    grouped = torch.cat(groups[1:])
    group_sizes = torch.tensor([len(g) for g in groups[1:]], device=device)
    starts_in_group = group_sizes.cumsum(0) - group_sizes
    if holds:
        if not sustained:
            raise ValueError("Need sustained vowels for --holds")
        anchors = torch.tensor(sustained, device=device)
    pos = torch.arange(width, device=device)
    samples = torch.arange(width * HOP, device=device)

    def draw():
        n = batch // 2
        subset = torch.randint(len(sizes), (n,), device=device)
        within = (torch.rand(n, device=device) * group_sizes[subset]).long()
        balanced = grouped[starts_in_group[subset] + within]
        pooled = groups[0][torch.randint(len(groups[0]), (batch - n,), device=device)]
        ids = torch.cat((pooled, balanced))
        offset = (torch.rand(batch, device=device) * (lengths[ids] - width + 1)).long()
        if holds:
            # Use half of each batch for held vowels. Keep the per-corpus
            # draws in the other half to retain consonant and dialogue coverage.
            clip, centre = anchors[torch.randint(len(anchors), (n,), device=device)].unbind(1)
            ids[:n] = clip
            offset[:n] = torch.minimum((centre - width // 2).clamp_min(0), lengths[clip] - width)
        off = starts[ids] + offset
        idx = off[:, None] + pos
        mapping, speed = maps[idx].unbind(2)
        # Centre on the matching word, without time-stretching teacher audio.
        centre = (mapping[:, width // 2] * SR).round().long()
        start = torch.minimum((centre - width * HOP // 2).clamp_min(0), counts[ids] - width * HOP)
        wave = src[(off * HOP)[:, None] + samples]
        ref = dst[(ref_starts[ids] + start)[:, None] + samples]
        return rows[idx], wave, ref, mapping - start[:, None] / SR, speed

    return draw


def predict(net, head, x):
    import torch

    h = net.norm0(net.stem(x.transpose(1, 2)).transpose(1, 2))
    h = net.norm1(net.blocks(h))
    gain = base.LIMIT * torch.tanh(net.head(h))
    control = head(torch.cat((h, x[:, :, :33], x[:, :, 48:55]), dim=2))
    return gain, control


def renderer(device, *, phonation=False, width=180):
    """Differentiable approximation of polish.rs at the default playback strength.

    Follow the client gain, phase and aspiration paths. The phonation pass
    also simulates breath, tilt and fractional delay over a fixed-length crop.
    Vowel boundaries are estimated from consecutive phone features.
    """
    import torch
    import torch.nn.functional as F

    def constant(array):
        return torch.as_tensor(array, dtype=torch.float32, device=device)

    hz = np.linspace(0, SR / 2, 257)
    mel = 2595 * np.log10(1 + hz / 700)
    centres = np.linspace(0, mel[-1], base.BANDS)
    synthesis = np.maximum(0, 1 - np.abs(mel[:, None] - centres) / (centres[1] * 1.15))
    bank = constant((synthesis / (synthesis.sum(1, keepdims=True) + 1e-6)).T)
    weights = constant(np.repeat([1, 0.72, 0.85], [15, 17, 16]))
    air = constant(
        np.stack([np.interp(hz, [650, 1300, 2550, 3950, 5500], y) for y in np.eye(5)[1:4]])
    )
    lift = constant(((hz - 3800) / 3800).clip(0, 1))
    freq = constant(hz)
    hann = torch.hann_window(480, device=device)
    amp = constant([0.48, 0.4, 0.15, 0.11])
    share = constant([0.095, 0.19, 0.10])

    if phonation:
        from voiced_loss import cycle_model, harmonic_balance, vowel_balance

        cycles, retime = cycle_model(device, width)
        grid = np.fromfile(base.ROOT / "src/polish/harmonics.bin", "i1").reshape(4, 4, 2)
        ratios = constant(grid * (np.log(10) / 160))
        vowel_air = constant([0.19, 0.70, 0.095])
        pulse_motion = constant([-0.53, 0.53, 0.24, 0.0])
        pulse_phase = constant([0.18, 0.27, 0.306])
        bands = constant(np.arange(base.BANDS))
        presence = ((bands - 12) / 10).clamp(0, 1)
        top = ((bands - 34) / 8).clamp(0, 1)
        triangle = constant([1, 2, 3, 4, 5, 0, 5, 4, 3, 2, 1])[None, None] / 30

    def render(wave, x, gain, v):
        def stft(w):
            return torch.stft(w, 512, HOP, 480, hann, return_complex=True).transpose(1, 2)

        bins = stft(wave)
        spec = bins[:, :-1]
        energy = spec.abs().square()
        vowel = x[:, :, 56:72].sum(2, keepdim=True)
        envelope = gain * (0.38 * weights) * (1 - 0.4 * vowel)
        if phonation:
            # Include the v3 transition and upper-band correction from connect().
            loudness = 0.5 * (energy[:, :, 1:170].sum(2) + 1e-10).log()
            mean = F.conv1d(F.pad(loudness[:, None], (5, 5), mode="replicate"), triangle)
            dip = 0.5 * (mean[:, 0] - loudness).clamp(0, 0.75)
            sonorant = x[:, :, -7:].sum(2, keepdim=True)
            envelope = (
                envelope
                + dip.unsqueeze(-1) * (1 - x[:, :, 55:56])
                + 0.10 * sonorant * presence
                + 0.14 * (sonorant + vowel) * top
            )
        delta = envelope @ bank
        f0 = (150 * x[:, :, 48:49].exp()).clamp(60, 440)
        mix = ((x[:, :, 49:50] - 0.28) * 1.65).clamp(0, 1) * (1 - x[:, :, 50:51])
        if phonation:
            high_pitch = ((f0 - 135) / 55).clamp(0, 1)
            mix = mix * (0.50 - (0.11 + 0.085 * high_pitch) * vowel)
        ratio = energy[:, :, 85:170].sum(2, True) / energy[:, :, 2:21].sum(2, True).clamp_min(1e-12)
        bright = 1.8 * mix * (1 - 2 * ratio.sqrt()).clamp_min(0)
        level = 0.22 * v[:, :, 7:8].clamp(-0.65, 0.45) * mix
        h = freq / f0
        harmonics = [(1 - (h - i).abs()).clamp_min(0) for i in range(1, 5)]
        parts = v[:, :, :4].clamp(-0.85, 0.75) * amp * mix
        if phonation:
            motion, effort, breath, delay = cycles(v, x, mix)
            drive, colour, air_gain, rotation, weight = vowel_balance(energy, x, f0)
            adjustment = harmonic_balance(f0, 550 + 320 * x[:, :, 51:52], ratios)
            parts = parts + motion + drive * pulse_motion + 0.60 * weight * adjustment
            level = level + 0.035 * effort + 0.32 * drive
            bright = bright * air_gain
            delta = delta + colour @ air
            # Follow the physical third formant through sustained vowels.
            # Approximate the register at the vowel centre by the local F0.
            offset = freq - (2600 + 600 * x[:, :, 53:54])
            register = ((f0 - 140) / 80).clamp(0, 1)
            peak = (0.18 + 0.08 * register) * (1 - offset.abs() / 260).clamp_min(0)
            body = (0.11 + 0.05 * register) * (1 - (offset - 550).abs() / 430).clamp_min(0)
            delta = delta + torch.log1p(weight * (body - peak) * (mix > 0))
        log_amplitude = delta + level + sum(w * a for w, a in zip(harmonics, parts.split(1, 2)))
        cos, sin = v[:, :, 10:13], v[:, :, 13:16]
        confidence = (cos.square() + sin.square()).clamp(1e-8, 1).sqrt()
        angle = (
            torch.atan2(sin, cos.clamp_min(0.15))
            * confidence
            * mix
            * (1.5 - f0 / 200).clamp(0.4, 0.9)
        )
        if phonation:
            angle = angle + drive * pulse_phase - rotation
        phase = sum(w * a for w, a in zip(harmonics[1:], angle.split(1, 2)))
        if phonation:
            phase = phase + breath * (
                0.17 * (3 - h).clamp(0, 1) + 0.62 * (freq / 2900).clamp_max(1)
            )
        share_gain = share
        if phonation:
            share_gain = share + vowel * (vowel_air - share)
        fraction = (v[:, :, 4:7] * share_gain * mix).clamp(0, 0.62) @ air
        avg = F.avg_pool1d(F.avg_pool1d(energy, 3, 1, 1), 3, 1, 1)
        noise = stft(torch.randn_like(wave))[:, :-1]
        spec = spec * (1 - fraction).sqrt() + noise * (fraction * avg / 180 + 1e-14).sqrt()
        scale = log_amplitude.exp() * (1 + bright * lift) * (1 + 0.08 * phase.square())
        correction = torch.complex(scale * phase.cos(), scale * phase.sin())
        shaped = torch.cat((spec * correction, bins[:, -1:] * correction[:, -1:]), 1)
        result = torch.istft(shaped.transpose(1, 2), 512, HOP, 480, hann)
        return retime(result, delay) if phonation else result

    return render


def local_distance(u, v, mapping, speed):
    """Compare 100 ms neighbourhoods, accounting for different phone durations."""
    import torch
    import torch.nn.functional as F

    def neighbourhood(z):
        return F.avg_pool1d(z.transpose(1, 2), 5, 1, 2, count_include_pad=False).transpose(1, 2)

    # WavLM uses 25 ms windows with a 20 ms hop. Interpolate the teacher
    # features at the mapped physical window centres, excluding crop edges.
    n = u.shape[1]
    mid = torch.arange(n, device=u.device) * 4 + 2
    t = (0.5 * (mapping[:, mid] + mapping[:, mid + 1]) - 0.0125) / 0.02
    valid = (t >= 1) & (t <= v.shape[1] - 2) & (speed[:, mid] > 0.32) & (speed[:, mid] < 2.7)
    j = t.floor().long().clamp(0, v.shape[1] - 2)
    teacher = neighbourhood(v)
    k = torch.arange(len(u), device=u.device)[:, None]
    matched = torch.lerp(teacher[k, j], teacher[k, j + 1], (t - j).unsqueeze(-1).clamp(0, 1))
    d = (neighbourhood(u) - matched).square().sum(2)
    return (d * valid).sum() / valid.sum().clamp_min(1)


def checkpoint(net, head, previous, update):
    """Blend the exported checkpoint with the starting TTSO on the CPU."""
    import torch

    raw = pulse.export(base.export(net, 0.38), head)
    if update == 1:
        return raw
    # Blend the deployable endpoints. This keeps the same result when a
    # candidate is saved and reloaded for listening before interpolation.
    net, head = load_model(raw)
    with torch.no_grad():
        for new, old in zip((net, head), previous):
            for a, b in zip(new.parameters(), old.parameters()):
                a.lerp_(b.cpu(), 1 - update)
    return pulse.export(base.export(net, 0.38), head)


def train(args):
    import copy
    import torch
    import torch.nn.functional as F
    import torchaudio
    from transformers import WavLMForXVector

    torch.manual_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    encoder = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").wavlm
    encoder.encoder.layers = encoder.encoder.layers[:6]
    encoder = encoder.to(device).eval().requires_grad_(False)
    resample = torchaudio.transforms.Resample(SR, 16000).to(device)

    def features(audio):
        a = resample(audio)
        u = (a - a.mean(1, keepdim=True)) / a.std(dim=1, keepdim=True).clamp_min(1e-5)
        with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.bfloat16):
            out = encoder(u, output_hidden_states=True).hidden_states
            return [F.normalize(v.float(), dim=2) for v in out[::2]]

    def statistics(z):
        return torch.cat((z.mean(1), z.std(1), z.diff(dim=1).std(1)), 1)

    if args.phonation:
        from voiced_loss import VoicedLoss

        voicing = VoicedLoss(device, holds=args.holds)
    render = renderer(device, phonation=args.phonation)
    source = args.model.read_bytes()
    net, head = [m.to(device) for m in load_model(source)]
    if int.from_bytes(source[4:8], "little") in (5, 6):
        print("Exporting a v4 base. Render it again before training a new refiner.", flush=True)
    previous = [copy.deepcopy(m).requires_grad_(False) for m in (net, head)]
    opt = torch.optim.AdamW(
        [{"params": net.parameters(), "lr": 6e-5}, {"params": head.parameters(), "lr": 4e-5}],
        betas=(0.8, 0.99),
    )
    sample = sampler(args.pair, device, holds=args.holds)
    params = list(net.parameters()) + list(head.parameters())
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        rows, wave, ref, mapping, speed = sample()
        x = rows[:, :, : base.CHANNELS]
        labels, reliable = rows[:, :, base.CHANNELS : -1], rows[:, :, -1:]
        with torch.no_grad():
            _, anchor = predict(*previous, x)
            target = features(ref)
        gain, controls = predict(net, head, x)
        audio = render(wave, x, gain, controls)
        prediction = features(audio)
        global_loss = sum(
            (statistics(u) - statistics(v)).square().sum(1).mean()
            for u, v in zip(prediction, target)
        )
        local = sum(local_distance(u, v, mapping, speed) for u, v in zip(prediction, target))
        aligned = (torch.sqrt((gain - labels).square() + 0.04) * reliable).mean()
        prior = ((controls - anchor).square() * x[:, :, 49:50]).mean()
        loss = (
            0.56 * aligned
            + 0.030 * gain.square().mean()
            + 0.08 * gain.diff(dim=1).square().mean()
            + 1.20 * global_loss
            + 1.20 * local
            + 0.40 * prior
        )
        if args.phonation:
            tone = voicing(audio, ref, mapping, speed, x, reliable)
            loss = loss + args.phonation * tone
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        if step == 1 or step % 100 == 0:
            print(
                step,
                *(round(float(a.detach()), 5) for a in (loss, global_loss, local, aligned, prior)),
                flush=True,
            )
        if step in args.save or step == args.steps:
            exported = checkpoint(net, head, previous, args.update)
            if args.export_pulse_only:
                # Retain the deployed spectral bytes and the new format version.
                _, trunk = pulse.unpack(source)
                exported = exported[:8] + trunk[8:] + exported[len(trunk) :]
            dest = args.output if step == args.steps else args.output.with_suffix(f".{step}.ttso")
            dest.write_bytes(exported)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("work", type=Path)
    prep.add_argument("refs", type=Path)
    prep.add_argument("--profiles", type=Path, default=base.ROOT / "profiles")
    prep.add_argument("--wasm", type=Path, default=base.ROOT / "pkg/tts.wasm")
    prep.add_argument("--workers", type=int, default=6)
    fit = sub.add_parser("train")
    fit.add_argument("model", type=Path)
    fit.add_argument("output", type=Path)
    fit.add_argument(
        "--pair", nargs=2, type=Path, action="append", required=True, metavar=("WORK", "REFS")
    )
    fit.add_argument(
        "--holds", action="store_true", help="Centre half of each batch on sustained vowels"
    )
    fit.add_argument("--steps", type=int, default=2400)
    fit.add_argument("--seed", type=int, default=3811)
    fit.add_argument("--device")
    fit.add_argument(
        "--update", type=float, default=1.0, help="Fraction of the learned weight change to export"
    )
    fit.add_argument(
        "--phonation", type=float, default=0.0, help="Weight for the voiced timbre loss"
    )
    fit.add_argument(
        "--export-pulse-only",
        action="store_true",
        help="Train both networks but export only the pulse changes over the original model",
    )
    fit.add_argument("--save", type=int, nargs="*", default=[])
    args = parser.parse_args()
    if args.action == "train" and (not 0 < args.update <= 1 or args.phonation < 0):
        parser.error("Use 0 < update <= 1 and a nonnegative phonation weight")
    if args.action == "train" and args.steps <= 0:
        parser.error("--steps must be positive")
    if args.action == "prepare":
        prepare(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
