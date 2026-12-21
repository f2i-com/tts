"""Train the v5 or v6 refiner on aligned physical and Qwen3-TTS readings.

The source is always the actual physical engine with its complete v4 or v5 overlay.
Only the additional frame network is trained. Inference needs no teacher,
alignment, recording, embedding model or discriminator.
"""

import argparse
from pathlib import Path
import struct

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import fit_connected as connected
from pack_tract import BASE_SIZE, V5_SIZE, V6_SIZE, extract_base

DIM = 224
DETAIL_DIM = 192
DILATIONS = (1, 2, 4, 8, 2, 1)

HOP = 120
FFT = 512


class Block(nn.Module):
    def __init__(self, d, dim):
        super().__init__()
        self.dw = nn.Conv1d(dim, dim, 3, groups=dim, dilation=d, padding=d)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pw1 = nn.Linear(dim, dim * 2)
        self.pw2 = nn.Linear(dim * 2, dim)
        self.gamma = nn.Parameter(torch.full((dim,), 0.15))

    def forward(self, x):
        h = self.dw(x.transpose(1, 2)).transpose(1, 2)
        return x + self.gamma * self.pw2(F.gelu(self.pw1(self.norm(h))))


class Refiner(nn.Module):
    def __init__(self, dim=DIM):
        super().__init__()
        self.stem = nn.Linear(304, dim)
        self.norm0 = nn.LayerNorm(dim, eps=1e-6)
        self.blocks = nn.Sequential(*[Block(d, dim) for d in DILATIONS])
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.head = nn.Linear(dim, 544)
        with torch.no_grad():
            self.head.weight.mul_(0.02)
            self.head.bias.zero_()
            self.head.bias[512:] = -4.0

    def forward(self, x):
        h = self.norm0(self.stem(x))
        return self.head(self.norm1(self.blocks(h)))


def projection_calibration(low, mid, high, phase, breath):
    if not all(0 <= v <= 2 for v in (low, mid, high, phase)) or not 0 < breath <= 2:
        raise ValueError("Invalid output calibration")
    scale = np.ones(544, dtype=np.float32)
    offset = np.zeros_like(scale)
    scale[:256] = np.interp(
        np.arange(256) * 24000 / FFT,
        [0, 650, 1500, 3300, 4900, 8400, 11999],
        [low, low, mid, mid, high, high, high * 0.2],
    )
    scale[256:512] = phase
    offset[512:] = np.float32(np.log(breath))
    return scale, offset


def calibrate(data, low, mid, high, phase, breath):
    """Adjust the last projection without requantizing matrices or adding bytes.

    Low, mid and high control how much of each correction to trust. The
    physical renderer supplies the extreme treble beyond the teacher
    encoder's 8 kHz limit. The breath parameter scales the sigmoid odds.
    """
    scale, offset = projection_calibration(low, mid, high, phase, breath)
    rows = np.frombuffer(
        data, dtype="<f4", count=1088, offset=len(data) - 1088 * 4
    ).reshape(2, 544)
    rows *= scale
    rows[1] += offset


def pack_rows(w):
    """Per-output int8 values and scale shared by training and export."""
    scale = w.abs().amax(1).clamp_min(1e-8) / 127
    return (w / scale[:, None]).round().clamp(-127, 127), scale


def packed_forward(net, x):
    # Only the linear projections are quantized. Keep the full-precision
    # parameters for Adam and copy gradients through the rounded weights.
    weights = {}
    for name, layer in net.named_modules():
        if isinstance(layer, nn.Linear):
            w = layer.weight
            q, scale = pack_rows(w.detach())
            weights[name + ".weight"] = w + (q * scale[:, None] - w.detach())
    return torch.func.functional_call(net, weights, (x,))


def export(model, base, strength=1.0, calibration=None):
    version = 6 if model.stem.out_features == DETAIL_DIM else 5
    size = V5_SIZE if version == 6 else BASE_SIZE
    if base[:8] != struct.pack("<4sI", b"TTSO", version - 1) or len(base) != size:
        raise ValueError(
            f"Use the v{version - 1} overlay that produced the training audio"
        )
    if version == 6:
        extract_base(base)  # Validate the complete first pass before appending.
    if not 0 <= strength <= 1:
        raise ValueError("Refiner mix must be in [0,1]")
    data = bytearray(
        b"TTSO" + struct.pack("<I", version) + base[8:] + struct.pack("<f", strength)
    )

    def floats(x):
        a = x.detach().cpu().numpy().astype("<f4")
        if not np.isfinite(a).all():
            raise ValueError("Nonfinite weights")
        data.extend(a.tobytes())

    def emit(layer):
        w = layer.weight.detach()
        if isinstance(layer, nn.Linear):
            q, scale = pack_rows(w)
            data.extend(q.cpu().numpy().astype("i1").tobytes())
            floats(scale)
        else:
            floats(w)
        floats(layer.bias)

    emit(model.stem)
    emit(model.norm0)
    for block in model.blocks:
        for layer in (block.dw, block.norm, block.pw1, block.pw2):
            emit(layer)
        floats(block.gamma)
    emit(model.norm1)
    emit(model.head)
    if len(data) != (V6_SIZE if version == 6 else V5_SIZE):
        raise ValueError(f"Unexpected v{version} model dimensions")
    if calibration is not None:
        calibrate(data, *calibration)
    connected.pulse.checked_size(data)
    return bytes(data)


def spectrum(wave, window):
    return torch.stft(wave, FFT, HOP, 480, window, return_complex=True).transpose(1, 2)


def refine(net, wave, controls, window, strength=1.0, calibration=None):
    spec = spectrum(wave, window)
    energy = spec[:, :-1, :256].abs().square()
    x = torch.cat(
        ((0.5 * energy.clamp_min(1e-10).log() + 3.0) / 3.0, 2.0 * controls), dim=2
    )
    z = net(x) if calibration is None else packed_forward(net, x)
    # Preserve direct supervision of the unconstrained spectral correction.
    # The audio losses see the attenuated gains used at playback.
    gain = 1.5 * z[:, :, :256].tanh()
    raw = z
    if calibration is not None:
        scale, offset = calibration
        z = z * scale + offset
    playback_gain = gain if calibration is None else 1.5 * z[:, :, :256].tanh()
    phase = 0.85 * z[:, :, 256:512].tanh()
    breath = 0.8 * torch.sigmoid(z[:, :, 512:])
    # Draw independent zero-mean complex noise of unit expected power.
    # The energy comes from the original tract in 375 Hz bands.
    rms = energy.reshape(*energy.shape[:2], 32, 8).mean(-1).sqrt()
    leak = (rms * breath).repeat_interleave(8, dim=-1)
    noise = torch.view_as_complex(
        (torch.rand((*leak.shape, 2), device=wave.device) - 0.5) * np.sqrt(6.0)
    )
    revised = (
        spec[:, :-1, :256]
        * torch.polar((strength * playback_gain).exp(), strength * phase)
        + strength * noise * leak
    )
    bins = torch.cat((torch.cat((revised, spec[:, :-1, 256:]), 2), spec[:, -1:]), 1)
    audio = torch.istft(
        bins.transpose(1, 2), FFT, HOP, 480, window, length=wave.size(1)
    )

    def level(a):
        return a.square().mean(1, keepdim=True).clamp_min(1e-10).sqrt()

    audio = audio * (level(wave) / level(audio))
    # Penalise pre-activation logits. Saturating the bounded gains
    # would otherwise evade the gradient on the correction itself.
    penalty = raw[:, :, :512].square().mean() + breath.square().mean()
    smooth = (
        gain.diff(dim=1).square().mean()
        + 0.3 * gain.diff(dim=2).square().mean()
        + phase.diff(dim=1).square().mean()
    )
    return audio, penalty, smooth, gain, spec


def encoder(device):
    from transformers import WavLMForXVector
    import torchaudio

    e = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").wavlm
    e.encoder.layers = e.encoder.layers[:6]
    e = e.to(device).eval().requires_grad_(False)
    resample = torchaudio.transforms.Resample(24000, 16000).to(device)

    def features(audio):
        a = resample(audio)
        u = (a - a.mean(1, keepdim=True)) / a.std(1, keepdim=True).clamp_min(1e-5)
        with torch.autocast(
            device.type, enabled=device.type == "cuda", dtype=torch.bfloat16
        ):
            out = e(u, output_hidden_states=True).hidden_states
            return [F.normalize(v.float(), dim=2) for v in out[::2]]

    return features


class SpeechCritic:
    """Training-only classifier for local texture in the frozen speech features."""

    def __init__(self, device, width=4 * 768, transitions=False):
        self.transitions = transitions
        self.net = nn.Sequential(
            nn.Linear(width * (3 if transitions else 1), 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 1),
        ).to(device)
        self.optimizer = torch.optim.AdamW(
            self.net.parameters(), lr=0.0002, betas=(0.5, 0.99)
        )

    def context(self, features):
        # Keep windows within one take. Incoming and outgoing changes
        # expose both gradual movements and abrupt changes of direction.
        x = torch.cat(features, -1)
        if not self.transitions:
            return x
        delta = x.diff(dim=1)
        return torch.cat((x[:, 1:-1], delta[:, :-1], delta[:, 1:]), -1)

    def __call__(self, generated, reference):
        # Classify local events independently in each reading so the
        # critic cannot learn alignment errors between the two takes.
        x = self.context(generated)
        y = self.context(reference)
        self.optimizer.zero_grad(set_to_none=True)
        loss = (
            self.net(x.detach()).square().mean()
            + (self.net(y.detach()) - 1).square().mean()
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.net.parameters(), 5.0, error_if_nonfinite=True
        )
        self.optimizer.step()
        self.net.requires_grad_(False)
        prediction = self.net(x)
        self.net.requires_grad_(True)
        return (prediction - 1).square().mean()


def phone_contrast(student, teacher, mapping, speed, phones):
    """Distinguish aligned phones from other sounds in the same utterance.

    Keeping the negatives in the same utterance prevents the network from
    solving the task by recognizing the speaker. A repeated phone is never
    a negative. WavLM centres are 12.5 ms into each 20 ms step.
    """
    mid = torch.arange(student.shape[1], device=student.device) * 4 + 2
    pos = (0.5 * (mapping[:, mid] + mapping[:, mid + 1]) - 0.0125) / 0.02
    ids = phones[:, mid].argmax(-1)
    valid = (
        (ids != 0)
        & (pos >= 1)
        & (pos <= teacher.shape[1] - 2)
        & (speed[:, mid] > 0.4)
        & (speed[:, mid] < 2.4)
        & (phones[:, mid + 1].argmax(-1) == ids)
    )
    j = pos.long().clamp(0, teacher.shape[1] - 2)
    k = torch.arange(len(student), device=student.device)[:, None]
    target = torch.lerp(
        teacher[k, j], teacher[k, j + 1], (pos - j).clamp(0, 1).unsqueeze(-1)
    )
    scores = student @ F.normalize(target, dim=-1).transpose(1, 2) / 0.07
    correct = scores.diagonal(dim1=1, dim2=2)
    negative = (ids[:, :, None] != ids[:, None, :]) & valid[:, None, :]
    # Include the positive explicitly, even for a crop of one sustained vowel.
    margin = (scores - correct.unsqueeze(-1)).masked_fill(~negative, -torch.inf)
    cost = F.pad(margin, (0, 1)).logsumexp(-1)
    weights = valid * (1.0 + (ids > 16).float())
    return (weights * cost).sum() / weights.sum().clamp_min(1)


def perceptual(
    features,
    a,
    b,
    mapping,
    speed,
    source=None,
    preserve=0.0,
    style=0.0,
    critic=None,
    weight=0.0,
    phones=None,
    clarity=0.0,
):
    def stats(z):
        return torch.cat((z.mean(1), z.std(1), z.diff(dim=1).std(1)), 1)

    with torch.no_grad():
        y = features(b)
    x = features(a)
    local = sum(connected.local_distance(u, v, mapping, speed) for u, v in zip(x, y))
    if clarity:
        local = local + clarity * phone_contrast(x[-1], y[-1], mapping, speed, phones)
    global_fit = sum((stats(u) - stats(v)).square().sum(1).mean() for u, v in zip(x, y))
    if style:
        # Match systematic differences across recordings. Pairwise frame
        # error alone can average away details at uncertain alignments.
        global_fit = global_fit + style * sum(
            (stats(u).mean(0) - stats(v).mean(0)).square().sum() for u, v in zip(x, y)
        )
    if preserve:
        # Unlike the teacher, the physical source has the exact timing and
        # speaker requested by the user. Anchor the higher speech features
        # frame by frame while letting the early acoustic layers change.
        with torch.no_grad():
            original = features(source)
        local = local + preserve * sum(
            (u - v).square().sum(-1).mean() for u, v in zip(x[-2:], original[-2:])
        )
    if critic is not None:
        global_fit = global_fit + weight * critic(x, y)
    return local + global_fit


def residual_target(x, y, t, mask, contrast=0.0):
    """Supervise gain directly to prevent a constant attenuation being
    hidden by final RMS matching. Smooth out individual pitch harmonics
    before comparing different speakers' time-aligned vocal resonances.
    """

    def smooth(spec):
        e = spec[:, :, :256].abs().square()
        env = F.avg_pool2d(
            e[:, None], (5, 7), 1, (2, 3), count_include_pad=False
        ).squeeze(1)
        total = env.mean(2, keepdim=True)
        colour = 0.5 * ((env + total * 0.0002 + 1e-7) / (total + 1e-7)).log()
        return colour

    src = smooth(x)[:, :-1]
    ref = smooth(y)
    k = torch.arange(len(t), device=t.device)[:, None]
    j = t.long().clamp(0, ref.size(1) - 2)
    dst = torch.lerp(ref[k, j], ref[k, j + 1], (t - j).clamp(0, 1).unsqueeze(2))
    # Reduce emphasis above 7 kHz where the signal is mostly aspiration.
    taper = 1.0 - ((torch.arange(256, device=t.device) - 148) / 58).clamp(0, 1) * 0.9
    delta = dst - src
    if contrast:
        # Teacher and tract have different fundamental frequencies. Fit
        # local peak contrast without moving a peak to the teacher F0.
        def peaks(z):
            energy = z[:, :, :256].abs().square()
            log = 0.5 * (energy + 1e-8).log()
            highpass = log - F.avg_pool1d(log, 9, 1, 4, count_include_pad=False)
            spread = F.avg_pool2d(
                highpass[:, None].square(), (7, 17), 1, (3, 8), count_include_pad=False
            )[:, 0].sqrt()
            return highpass, spread

        src_hp, src_width = peaks(x)
        _, dst_width = peaks(y)
        width = torch.lerp(
            dst_width[k, j], dst_width[k, j + 1], (t - j).clamp(0, 1).unsqueeze(2)
        )
        scale = (width / (src_width[:, :-1] + 0.04) - 1.0).clamp(-0.15, 0.65)
        delta = delta + contrast * scale * src_hp[:, :-1].clamp(-1.3, 1.3)
    return (delta * 0.72).clamp(-1.1, 1.1) * taper * mask[:, :, None]


def vowel_motion(gain, goal, src, dst, t, vowels, mask, match_extent, playback=None):
    """Match changes in resonance and loudness *within* a voiced nucleus.

    The ordinary colour target removes frame energy. Here, differences in
    log level also give a pressure cue independent of recording volume.
    Require a continuous valid vowel over both 25 ms windows and the gap.
    """
    lag = 16  # 80 ms
    span = lag + 5
    active = vowels * mask.unsqueeze(2)
    same = F.avg_pool1d(active.transpose(1, 2), span, 1).amax(1) >= 0.999

    def change(x):
        return x[:, lag:] - x[:, :-lag]

    def level(power):
        return 0.5 * F.avg_pool1d(power[:, None], 5, 1).squeeze(1).clamp_min(1e-8).log()

    # Interpolate teacher power at the mapped time, without resampling its
    # waveform or trying to align individual harmonics across speakers.
    power = dst.abs().square().mean(2)
    j = t.long().clamp(0, power.size(1) - 2)
    teacher = level(
        torch.lerp(power.gather(1, j), power.gather(1, j + 1), (t - j).clamp(0, 1))
    )
    energy = src[:, :-1, :256].abs().square()
    # The gain target describes a full correction. When fitting the packed
    # model, measure the actual envelope after mixing, noise and resynthesis.
    revised = (
        energy * (2 * gain).exp()
        if playback is None
        else playback[:, :-1, :256].abs().square()
    )
    before = level(energy.mean(2))
    after = level(revised.mean(2))
    correction = (change(teacher) - change(before)).clamp(-0.65, 0.65)
    amplitude = F.smooth_l1_loss(
        change(after - before), correction, beta=0.18, reduction="none"
    )
    bands = F.avg_pool2d((gain - goal)[:, None, :, :160], (5, 8), (1, 8))
    delta = change(bands.squeeze(1))
    colour = F.smooth_l1_loss(
        delta, torch.zeros_like(delta), beta=0.25, reduction="none"
    ).mean(2)
    if not match_extent:
        return ((colour + 0.45 * amplitude) * same).sum() / same.sum().clamp_min(1)

    # A signed loss alone rewards averaging away glides whose direction
    # varies between takes. Also match how much the envelope moves, in
    # 375 Hz bands. Remove broadband gain before measuring that motion.
    def envelope(power):
        e = F.avg_pool2d(power[:, None, :, :144], (5, 8), (1, 8)).squeeze(1)
        log = 0.5 * (e + 1e-7).log()
        return log - log.mean(2, keepdim=True)

    def excursion(x):
        return (change(x).square().mean(2) + 1e-5).sqrt()

    predicted = envelope(revised)
    ref = envelope(dst.abs().square())
    # The first pooled envelope is centred on frame two.
    pos = (t[:, 2:-2] - 2).clamp(0, ref.size(1) - 1)
    k = torch.arange(len(t), device=t.device)[:, None]
    teacher = torch.lerp(
        ref[k, pos.long()], ref[k, pos.ceil().long()], (pos - pos.floor()).unsqueeze(2)
    )
    motion = F.smooth_l1_loss(
        excursion(predicted), excursion(teacher), beta=0.22, reduction="none"
    )
    total = 0.35 * colour + 0.35 * amplitude + motion
    return (total * same).sum() / same.sum().clamp_min(1)


def aligned(
    ref,
    mapping,
    speed,
    valid,
    window,
    gain,
    source,
    contrast=0.0,
    vowels=None,
    motion=0.0,
    match_extent=False,
    playback=None,
):
    target = spectrum(ref, window)
    t = mapping * 200
    mask = valid * (speed > 0.45) * (speed < 2.3) * (t > 1) * (t < target.size(1) - 2)
    target_gain = residual_target(source, target, t, mask, contrast)
    fit = 1.4 * F.smooth_l1_loss(gain, target_gain, beta=0.28)
    if motion:
        fit = fit + motion * vowel_motion(
            gain,
            target_gain,
            source,
            target,
            t,
            vowels,
            mask,
            match_extent,
            spectrum(playback, window) if playback is not None else None,
        )
    return fit


def connected_colour(audio, ref, mapping, speed, rows, window):
    """Compare the tone across connected sounds in the reconstructed audio.

    Timing maps the centre of each physical frame into the reference. Use
    broad bands so small pitch differences don't look like missing energy.
    """

    def bands(wave):
        power = spectrum(wave, window)[:, :, :168].abs().square()
        bins = power.reshape(*power.shape[:2], 7, 24).sum(-1)
        return F.avg_pool1d(bins.transpose(1, 2), 5, 1, 2).transpose(1, 2)

    generated = bands(audio)[:, :-1]
    teacher = bands(ref)
    pos = mapping * (24000 / HOP)
    valid = (rows[:, :, -1] > 0) & (speed > 0.45) & (speed < 2.3)
    valid = valid & (pos >= 2) & (pos < teacher.size(1) - 3)
    k = torch.arange(len(pos), device=pos.device)[:, None]
    j = pos.long().clamp(0, teacher.size(1) - 2)
    aligned = torch.lerp(
        teacher[k, j], teacher[k, j + 1], (pos - j).clamp(0, 1).unsqueeze(2)
    )

    # Remove a single recording gain per crop. Normalising every frame
    # separately would erase the dip as a vowel gives way to a nasal.
    def log_envelope(x):
        power = x.sum(2) * valid
        mean = power.sum(1) / valid.sum(1).clamp_min(1)
        return 0.5 * (x / mean[:, None, None].clamp_min(1e-6) + 1e-6).log()

    err = log_envelope(generated) - log_envelope(aligned)
    vowel = rows[:, :, 56:72].sum(2)
    sonorant = rows[:, :, 89:96].sum(2)  # M, N, NG, L, R, W, Y
    groups = torch.stack((vowel, sonorant, 1 - vowel - sonorant - rows[:, :, 55]), 2)
    groups = groups * valid.unsqueeze(2)
    counts = groups.sum(1)
    bias = torch.bmm(groups.transpose(1, 2), err) / counts.clamp_min(1).unsqueeze(2)

    def robust(x):
        return F.smooth_l1_loss(
            x, torch.zeros_like(x), reduction="none", beta=0.4
        ).mean(-1)

    weight = (counts / 8).clamp(0, 1)
    colour = (robust(bias) * weight).sum() / weight.sum().clamp_min(1)

    # At a join, compare the direction and extent of the change over
    # 40 ms. Skip silence, edges of crops and gaps in the alignment.
    span = 9
    active = groups.sum(2)
    keep = F.avg_pool1d(active[:, None], span, 1).squeeze(1) > 0.999
    crosses = (groups[:, 8:] - groups[:, :-8]).abs().sum(2) > 0.5
    keep = keep & crosses
    change = robust(err[:, 8:] - err[:, :-8])
    joins = (change * keep).sum() / keep.sum().clamp_min(1)
    return colour + 0.6 * joins


class Texture(nn.Module):
    """Patch discriminators at two time scales, only used during training."""

    def __init__(self):
        super().__init__()
        self.nets = nn.ModuleList()
        for size in (256, 1024):
            self.register_buffer(f"window{size}", torch.hann_window(size))
            blocks = []
            channels = 1
            for i, out in enumerate((16, 32, 48, 64, 96)):
                blocks.append(
                    nn.Sequential(
                        nn.Conv2d(
                            channels,
                            out,
                            (5, 5),
                            stride=(2, 1 if i in (0, 3) else 2),
                            padding=2,
                        ),
                        nn.LeakyReLU(0.15),
                    )
                )
                channels = out
            blocks.append(nn.Conv2d(channels, 1, 3, padding=1))
            self.nets.append(nn.ModuleList(blocks))

    def forward(self, w):
        w = w / w.square().mean(1, keepdim=True).clamp_min(1e-6).sqrt()
        results = []
        for n, layers in zip((256, 1024), self.nets):
            z = torch.stft(
                w, n, n // 4, n, getattr(self, f"window{n}"), return_complex=True
            )
            h = (z.abs() + 0.01).log().unsqueeze(1) * 0.35
            maps = []
            for layer in layers:
                h = layer(h)
                maps.append(h)
            results.append(maps)
        return results


def texture_loss(disc, optimizer, wave, ref):
    optimizer.zero_grad(set_to_none=True)
    real = disc(ref)
    fake = disc(wave.detach())
    dloss = sum(
        (x[-1] - 1).square().mean() + y[-1].square().mean() for x, y in zip(real, fake)
    )
    dloss.backward()
    torch.nn.utils.clip_grad_norm_(disc.parameters(), 5.0, error_if_nonfinite=True)
    optimizer.step()
    disc.requires_grad_(False)
    real = disc(ref)
    fake = disc(wave)
    loss = sum((v[-1] - 1).square().mean() for v in fake)
    for x, y in zip(real, fake):
        for u, v in zip(x[:-1], y[:-1]):
            loss = (
                loss
                + (u.mean(3) - v.mean(3)).abs().mean()
                + (u.std(3) - v.std(3)).abs().mean()
            )
    disc.requires_grad_(True)
    return loss


def harmonic_features(wave, detail=False):
    """Pitch-relative colour on 50 ms Hann windows with a 10 ms hop.

    Measure the fundamental against the next three partials, plus harmonic
    level and peak-to-valley contrast in the presence and upper bands.
    Separate F0 estimates let the student keep its chosen register.
    """
    n = 2048
    window = torch.hann_window(1200, device=wave.device, dtype=wave.dtype)
    spec = torch.stft(wave, n, 2 * HOP, len(window), window, return_complex=True)
    power = spec.transpose(1, 2).abs().square()
    # Hold the pitch tracker fixed while backpropagating through the spectrum.
    with torch.no_grad():
        ac = torch.fft.irfft(power)
        wc = torch.fft.irfft(torch.fft.rfft(window, n=n).abs().square())
        corr = ac[..., :385] / ac[..., :1].clamp_min(1e-8) * (wc[0] / wc[:385])
        a, b, c = corr[..., 49:-2], corr[..., 50:-1], corr[..., 51:]
        peaks = torch.where((b > a) & (b >= c), b, 0.0)
        # Earliest near-maximum peak, to avoid selecting octave errors.
        peak = peaks.amax(-1, keepdim=True)
        ix = (peaks >= 0.91 * peak).float().argmax(-1, keepdim=True)
        left, mid, right = [z.gather(-1, ix) for z in (a, b, c)]
        lag = (
            50
            + ix
            + (0.5 * (right - left) / (2 * mid - left - right).clamp_min(1e-7)).clamp(
                -0.5, 0.5
            )
        )
        f0 = 24000.0 / lag
        voiced = (mid[..., 0] > 0.72) & (ac[..., 0] > 1e-6)
        h = torch.arange(1, 130, device=wave.device, dtype=wave.dtype)
        freq = h * f0

    def sample(f):
        index = (f * (n / 24000.0)).clamp(0, n // 2 - 1)
        j = index.long()
        return torch.lerp(power.gather(-1, j), power.gather(-1, j + 1), index - j)

    harmonics = sample(freq)
    valleys = sample(freq - 0.5 * f0)
    # A relative floor suppresses tiny bins, particularly on soft edges.
    total = harmonics[..., :4].sum(-1, keepdim=True).clamp_min(1e-7)

    def level(e):
        return 0.5 * (e / total + 1e-7).log()

    low = level(harmonics[..., :4])
    features = [low[..., :1] - low[..., 1:4]]
    bands = (
        [(1500, 3500), (3500, 5500), (5500, 8000)]
        if detail
        else [(1200, 4500), (4500, 8000)]
    )
    for lo, hi in bands:
        mask = (freq >= lo) & (freq < hi)
        p = level((harmonics * mask).sum(-1, keepdim=True))
        v = level((valleys * mask).sum(-1, keepdim=True))
        # Count contrast twice in both the robust and bias terms. This
        # gives it the same weight as peak and floor combined.
        features.extend([p, v, p - v, p - v] if detail else [p, p - v])
    return torch.cat(features, -1), voiced


def harmonic_motion(predicted, target, mask):
    """Match the extent of harmonic changes over 40 ms of continuous voicing."""
    # Windows must stay inside one clip. Compare the average amount of
    # change, since the two speakers need not swell on the very same cycle.
    valid = mask.unfold(1, 5, 1).all(-1)

    def movement(features):
        delta = (features[:, 4:, :3] - features[:, :-4, :3]).abs().clamp_max(2.)
        return (delta * valid).sum((0, 1)) / valid.sum().clamp_min(1)

    return F.smooth_l1_loss(movement(predicted), movement(target), beta=0.15)


def harmonic_loss(audio, ref, mapping, speed, rows, detail=False, motion=0.0):
    """Compare reliable mapped vowels without matching absolute pitch or gain."""
    predicted, voiced = harmonic_features(audio, detail)
    target, periodic = harmonic_features(ref, detail)
    # Exclude the final centred STFT frame and windows crossing boundaries.
    pos = mapping[:, ::2] * 100.0
    valid = (
        (speed[:, ::2] > 0.45)
        & (speed[:, ::2] < 2.3)
        & (pos > 2)
        & (pos < target.size(1) - 3)
    )
    ids = pos.round().long().clamp(0, target.size(1) - 1)
    k = torch.arange(len(audio), device=audio.device)[:, None]
    vowel = rows[:, :, 56:72].sum(-1) * rows[:, :, -1]
    inside = F.avg_pool1d(vowel[:, None], 9, 2, 4).squeeze(1) > 0.99
    mask = (inside & valid & voiced[:, : pos.size(1)] & periodic[k, ids]).unsqueeze(2)
    delta = (predicted[:, : pos.size(1)] - target[k, ids]).clamp(-3.0, 3.0)
    count = mask.sum().clamp_min(1)
    # Balance local absolute error with systematic bias. Noisy individual
    # estimates should not force a large correction on any one frame.
    absolute = (
        F.smooth_l1_loss(delta, torch.zeros_like(delta), beta=0.3, reduction="none")
        * mask
    ).sum() / (count * delta.size(-1))
    bias = (delta * mask).sum((0, 1)) / count
    loss = absolute + 0.5 * bias.square().mean()
    if motion:
        loss = loss + motion * harmonic_motion(
            predicted[:, : pos.size(1)], target[k, ids], mask
        )
    return loss


def train(args):
    torch.manual_seed(args.seed)
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    base = args.model.read_bytes()
    version = int.from_bytes(base[4:8], "little")
    if version not in (4, 5):
        raise ValueError("Expected a v4 or v5 model to build on")
    if version == 5:
        extract_base(base)
    model = Refiner(DETAIL_DIM if version == 5 else DIM).to(device)
    if args.resume:
        model.load_state_dict(
            torch.load(args.resume, map_location=device, weights_only=True)
        )

    def write(dest):
        data = export(model, base, args.mix, args.calibrate)
        dest.write_bytes(data)
        print(
            dest,
            "overlay",
            len(data),
            "total",
            connected.pulse.checked_size(data),
            flush=True,
        )

    if not args.steps:
        write(args.output)
        return
    window = torch.hann_window(480, device=device)
    calibration = None
    if args.packed:
        calibration = tuple(
            torch.as_tensor(x, device=device, dtype=torch.float32)
            for x in projection_calibration(*args.calibrate)
        )
    features = encoder(device) if args.perceptual else None
    sample = connected.sampler(
        args.pair,
        device,
        batch=args.batch,
        width=144,
        holds=args.holds,
        rendered=args.rendered,
        source_version=version,
    )
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.8, 0.99))
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, args.steps, eta_min=args.lr * 0.12
    )
    if args.texture:
        disc = Texture().to(device)
        dopt = torch.optim.AdamW(disc.parameters(), lr=0.00018, betas=(0.5, 0.99))
    critic = SpeechCritic(device, transitions=args.transitions) if args.critic else None
    for step in range(1, args.steps + 1):
        rows, wave, ref, mapping, speed = sample()
        optim.zero_grad(set_to_none=True)
        audio, penalty, smooth, gain, source = refine(
            model,
            wave,
            rows[:, :, 48:96],
            window,
            args.mix if args.packed else args.playback,
            calibration,
        )
        fit = aligned(
            ref,
            mapping,
            speed,
            rows[:, :, -1],
            window,
            gain,
            source,
            args.contrast,
            rows[:, :, 56:72],
            args.motion,
            args.match_extent,
            audio if args.packed else None,
        )
        loss = fit + args.penalty * penalty + 0.14 * smooth
        if args.harmonics:
            loss = loss + args.harmonics * harmonic_loss(
                audio, ref, mapping, speed, rows, args.detail, args.harmonic_motion
            )
        if args.joins:
            loss = loss + args.joins * connected_colour(
                audio, ref, mapping, speed, rows, window
            )
        if args.texture:
            loss = loss + args.texture * min(1.0, step / 350) * texture_loss(
                disc, dopt, audio, ref
            )
        speech = 0.0
        if features:
            speech = perceptual(
                features,
                audio,
                ref,
                mapping,
                speed,
                wave,
                args.preserve,
                args.style,
                critic,
                args.critic * min(1.0, step / 120),
                rows[:, :, 55:96],
                args.clarity,
            )
            loss = loss + args.perceptual * speech
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
        schedule.step()
        if step in (1, args.steps) or step % 100 == 0:
            print(
                step,
                *[
                    round(float(torch.as_tensor(v).detach()), 5)
                    for v in (loss, fit, speech, penalty, smooth)
                ],
                flush=True,
            )
        if step in args.save or step == args.steps:
            dest = (
                args.output
                if step == args.steps
                else args.output.with_suffix(f".{step}.ttso")
            )
            write(dest)
            torch.save(model.state_dict(), dest.with_suffix(".pt"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rendered", type=Path)
    parser.add_argument("--pair", type=Path, nargs=2, action="append")
    parser.add_argument("--perceptual", type=float, default=1.0)
    parser.add_argument(
        "--style",
        type=float,
        default=0.0,
        help="Match batch-level acoustic and motion statistics in the speech encoder",
    )
    parser.add_argument(
        "--preserve",
        type=float,
        default=0.0,
        help="Anchor content to the physical source in the perceptual loss",
    )
    parser.add_argument(
        "--detail",
        action="store_true",
        help="Include three noise floors and emphasize voiced harmonic contrast",
    )
    parser.add_argument(
        "--critic",
        type=float,
        default=0.0,
        help="Train a frame discriminator on the perceptual encoder features",
    )
    parser.add_argument(
        "--transitions",
        action="store_true",
        help="Give the speech critic changes into and out of each frame",
    )
    parser.add_argument("--texture", type=float, default=0.0)
    parser.add_argument(
        "--harmonics",
        type=float,
        default=0.0,
        help="Match pitch-relative harmonic levels and contrast inside vowels",
    )
    parser.add_argument(
        "--harmonic-motion",
        type=float,
        default=0.0,
        help="Match changes in the first four harmonics inside voiced vowels",
    )
    parser.add_argument("--contrast", type=float, default=0.0)
    parser.add_argument(
        "--clarity", type=float, default=0.0,
        help="Match individual phones against other sounds in the same WavLM crop",
    )
    parser.add_argument(
        "--motion",
        type=float,
        default=0.0,
        help="Weight for within-vowel resonance and level changes",
    )
    parser.add_argument(
        "--match-extent",
        action="store_true",
        help="Include unsigned spectral movement in --motion",
    )
    parser.add_argument(
        "--playback",
        type=float,
        default=1.0,
        help="Refinement strength for reconstructed audio losses",
    )
    parser.add_argument(
        "--joins",
        type=float,
        default=0.0,
        help="Match Qwen spectral balance and transitions between sound classes",
    )
    parser.add_argument(
        "--packed",
        action="store_true",
        help="Use the export int8 projections, calibration and internal mix for audio losses",
    )
    parser.add_argument("--penalty", type=float, default=0.18)
    parser.add_argument("--lr", type=float, default=0.00035)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=48)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--holds", action="store_true")
    parser.add_argument("--device")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--save", nargs="*", type=int, default=[])
    parser.add_argument(
        "--calibrate",
        type=float,
        nargs=5,
        metavar=("LOW", "MID", "HIGH", "PHASE", "BREATH"),
    )
    parser.add_argument("--mix", type=float, default=1.0)
    args = parser.parse_args()
    if not args.steps and not args.resume:
        parser.error("--steps 0 requires a trained checkpoint via --resume")
    if args.steps and (not args.rendered or not args.pair):
        parser.error("Training requires --rendered and at least one --pair")
    if args.output.resolve() == args.model.resolve():
        parser.error("Keep the input baseline for future fits")
    if args.packed and (
        args.playback != 1.0 or args.mix <= 0 or args.calibrate is None
    ):
        parser.error(
            "--packed requires --calibrate and positive --mix, and replaces --playback"
        )
    if not 0 < args.playback <= 1:
        parser.error("--playback must be in (0, 1]")
    if not np.isfinite(args.harmonics) or args.harmonics < 0:
        parser.error("--harmonics must be finite and nonnegative")
    if (
        not np.isfinite(args.harmonic_motion)
        or args.harmonic_motion < 0
        or (args.harmonic_motion and not args.harmonics)
    ):
        parser.error("--harmonic-motion requires nonnegative weight and --harmonics")
    if args.transitions and not args.critic:
        parser.error("--transitions requires --critic")
    if not np.isfinite(args.clarity) or args.clarity < 0 or (args.clarity and not args.perceptual):
        parser.error("--clarity requires nonnegative weight and --perceptual")
    if (
        not np.isfinite(args.critic)
        or args.critic < 0
        or (args.critic and not args.perceptual)
    ):
        parser.error(
            "--critic needs a nonnegative weight and an active perceptual loss"
        )
    if not np.isfinite(args.joins) or args.joins < 0:
        parser.error("--joins must be finite and nonnegative")
    if args.steps < 0 or args.batch < 2 or not 0 <= args.mix <= 1 or args.lr <= 0:
        parser.error("Invalid training parameters")
    if (
        not np.isfinite(args.motion)
        or args.motion < 0
        or (args.match_extent and not args.motion)
    ):
        parser.error("Use positive --motion with --match-extent")
    if (
        not np.isfinite(args.style)
        or args.style < 0
        or (args.style and not args.perceptual)
    ):
        parser.error("--style needs a nonnegative weight and an active perceptual loss")
    if (
        not np.isfinite(args.preserve)
        or args.preserve < 0
        or (args.preserve and not args.perceptual)
    ):
        parser.error(
            "--preserve needs a nonnegative weight and an active perceptual loss"
        )
    if args.detail and not args.harmonics:
        parser.error("--detail requires --harmonics")
    train(args)


if __name__ == "__main__":
    main()
