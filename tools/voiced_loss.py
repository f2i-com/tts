"""Pitch-synchronous loss used only for offline vocal tract training.

Measure each recording at its own pitch. Comparing raw FFT bins between
different pitches would teach the model to suppress individual harmonics.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from fit_tract_overlay import HOP, SR


class VoicedLoss:
    # A 44 ms window covers multiple cycles even in the lower voice.
    window = 1056
    fft = window * 2
    stride = 2

    def __init__(self, device, holds=False):
        self.holds = holds
        self.hann = torch.hann_window(self.window, periodic=False, device=device)
        freq = torch.fft.rfftfreq(self.fft, 1 / SR, device=device)
        self.freq = freq
        edges = (60, 900, 1900, 3500, 4800, 8000, 10800)
        self.bands = torch.stack(
            [(freq >= a) & (freq < b) for a, b in zip(edges, edges[1:])], 1
        ).float()
        # At one glottal period of delay the analysis windows only overlap
        # partially. Divide the measured correlation by that of the windows.
        window_spec = torch.fft.rfft(self.hann, self.fft)
        overlap = torch.fft.irfft(window_spec.abs().square())
        self.correction = overlap[0] / overlap[: SR // 60 + 2]
        self.lags = torch.arange(SR // 440, SR // 60 + 1, device=device)
        self.penalty = torch.linspace(0, 0.12, len(self.lags), device=device)
        self.harmonics = torch.arange(1, 4, device=device)
        # Broad bands can hide a narrow peak followed by a trough. Measure
        # both sides at the same frequencies for the speaker and reference.
        self.centres = torch.arange(1800, 4000, 200, device=device)
        offsets = freq[:, None] - self.centres
        self.peak = (1 - offsets.abs() / 300).clamp_min(0)
        self.shoulder = (1 - (offsets - 500).abs() / 300).clamp_min(0)

    def contrast(self, power):
        return 0.5 * ((power @ self.peak + 1e-8).log() - (power @ self.shoulder + 1e-8).log())

    def period(self, power):
        # Choose the period without gradients. The sub-sample correction can
        # still train pitch movement inside a vowel at either speaker's F0.
        ac = torch.fft.irfft(power)
        ac = ac[:, :, : len(self.correction)] / ac[:, :, :1].clamp_min(1e-10)
        ac = ac * self.correction
        peak = (ac.detach()[:, :, self.lags] - self.penalty).argmax(2, keepdim=True) + self.lags[0]
        a, b, c = [ac.gather(2, peak + j) for j in (-1, 0, 1)]
        shift = (0.5 * (c - a) / (2 * b - a - c).clamp_min(1e-4)).clamp(-0.5, 0.5)
        return peak + shift, b.detach(), self.correction[peak]

    def describe(self, audio, *, pitch=False):
        bins = torch.stft(
            audio, self.fft, self.stride * HOP, self.window, self.hann, return_complex=True
        )
        power = bins.transpose(1, 2).abs().square()
        lag, confidence, gain = self.period(power if pitch else power.detach())
        # Keep the spectral comparison independent of the pitch objective.
        period = lag.detach()
        energy = power @ self.bands
        phase = (2 * torch.pi / SR) * period * self.freq
        ac = ((power * phase.cos()) @ self.bands) * gain / energy.clamp_min(1e-8)
        # Interpolate the first three harmonics and measure their log amplitude
        # ratio. Separately compare the wider spectral tilt above 900 Hz.
        pos = (self.fft / period) * self.harmonics
        lo = pos.long()
        h = torch.lerp(power.gather(2, lo), power.gather(2, lo + 1), pos - lo)
        partial = 0.5 * h.clamp_min(1e-8).log()
        balance = partial[:, :, :1] - partial[:, :, 1:]
        log_energy = 0.5 * energy.clamp_min(1e-8).log()
        tilt = log_energy[:, :, 1:] - log_energy[:, :, :1]
        descriptors = [balance, ac[:, :, 1:4].clamp(-0.2, 1), tilt]
        if pitch:
            descriptors.append(self.contrast(power))
            descriptors.append(12 * torch.log2((SR / 150) / lag))
        return torch.cat(descriptors, 2), confidence.squeeze(2)

    @staticmethod
    def pitch_motion(src, target, good):
        """Compare 40 ms glides in semitones, independent of the voice register."""
        a = src[:, 4:] - src[:, :-4]
        b = target[:, 4:] - target[:, :-4]
        # Exclude pitch tracking jumps. Give each crop equal influence.
        valid = good & (a.detach().abs() < 4) & (b.abs() < 4)
        count = valid.sum(1).clamp_min(1)
        direction = F.smooth_l1_loss(a, b, beta=0.5, reduction="none")
        movement = ((a.abs() - b.abs()) * valid).sum(1) / count
        return ((direction * valid).sum(1) / count).mean() + F.smooth_l1_loss(
            movement, torch.zeros_like(movement), beta=0.3
        )

    def __call__(self, audio, reference, mapping, speed, x, reliable):
        src, src_conf = self.describe(audio, pitch=self.holds)
        with torch.no_grad():
            ref, ref_conf = self.describe(reference, pitch=self.holds)
            # Map the centres of the windows. Exclude unreliable alignments,
            # plosives, edges, unvoiced speech and implausible pitch tracks.
            i = torch.arange(6, x.shape[1] - 6, self.stride, device=audio.device)
            j = (mapping[:, i] * (SR / (HOP * self.stride))).round().long()
            ok = (j >= 3) & (j < ref.shape[1] - 3)
            j = j.clamp(0, ref.shape[1] - 1)
            k = torch.arange(len(audio), device=audio.device)[:, None]
            ix = i // self.stride
            ok &= (speed[:, i] > 0.45) & (speed[:, i] < 2.1) & (reliable[:, i, 0] > 0)
            ok &= (x[:, i, 49] > 0.5) & (src_conf[:, ix] > 0.65) & (ref_conf[k, j] > 0.65)
            ok &= (x[:, i, 56:72].sum(2) + x[:, i, -7:].sum(2)) > 0
            target = ref[k, j, :10]
            # Keep close vowels separate. The second and third harmonics carry
            # different amounts of the first resonance as the mouth opens.
            close = (x[:, i, 51] * 320 + 550) < 480
        if self.holds:
            pitch = src[:, ix, -1]
            f3 = 2600 + 600 * x[:, i, 53:54]
            near = (1 - (f3 - self.centres).abs() / 200).clamp_min(0)
            resonance = ((src[:, ix, 10:-1] - ref[k, j, 10:-1]) * near).sum(2)
            src = src[:, :, :10]
        pooled = self.distance(src[:, ix], target, ok)
        lower = self.distance(src[:, ix], target, ok & close)
        upper = self.distance(src[:, ix], target, ok & ~close)
        total = pooled + 0.45 * (lower + upper)
        if self.holds and ix.numel() >= 5:
            # Compare changes over 40 ms inside one vowel. Both ends and
            # the intervening windows must be voiced and reliably aligned.
            vowel = x[:, i, 56:72]
            same = vowel.unfold(1, 5, 1).amin(-1).sum(2) > 0
            good = same & ok.unfold(1, 5, 1).all(-1)
            # The middle window is at least 20 ms from either phone boundary.
            error = resonance[:, 2:-2]
            penalty = F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none", beta=0.4)
            total = total + 0.22 * (penalty * good).sum() / good.sum().clamp_min(1)
            total = total + 0.35 * self.pitch_motion(pitch, ref[k, j, -1], good)
            # Match both direction and magnitude. A rise and a fall can
            # cancel in the signed mean even when each is too large.
            src_step = src[:, ix[4:]] - src[:, ix[:-4]]
            ref_step = target[:, 4:] - target[:, :-4]
            total = total + 0.65 * self.distance(src_step, ref_step, good)
            total = total + 0.55 * self.distance(src_step.abs(), ref_step.abs(), good)
        return total

    @staticmethod
    def distance(src, target, valid):
        # Match persistent timbre differences and within-clip variation,
        # allowing room for individual pronunciation and emphasis.
        w = valid.unsqueeze(-1).float()
        count = w.sum(1).clamp_min(1)

        def moments(a):
            mean = (a * w).sum(1) / count
            var = ((a - mean[:, None]).square() * w).sum(1) / count
            return mean, (var + 1e-4).sqrt()

        a, std_a = moments(src)
        b, std_b = moments(target)
        scale = src.new_tensor([0.85, 0.40, 1.1, 1.25, 0.65, 0.18, 0.23, 0.13, 0.10, 0.05])
        per_clip = F.smooth_l1_loss(a * scale, b * scale, reduction="none", beta=0.20)
        spread = F.smooth_l1_loss(std_a * scale, std_b * scale, reduction="none", beta=0.20)
        return ((per_clip + 0.30 * spread) * (count >= 5)).mean()


def harmonic_balance(f0, f1, ratios):
    """Interpolate log amplitude ratios as in excitation::harmonic_delta."""
    x = ((f0 - 95) / 50).clamp(0, 3)
    y = ((f1 - 310) / 120).clamp(0, 3)
    i = x.squeeze(2).long().clamp_max(2)
    j = y.squeeze(2).long().clamp_max(2)
    u = x - i.unsqueeze(2)
    v = y - j.unsqueeze(2)
    lo = torch.lerp(ratios[j, i], ratios[j, i + 1], u)
    hi = torch.lerp(ratios[j + 1, i], ratios[j + 1, i + 1], u)
    a, b = torch.lerp(lo, hi, v).split(1, 2)
    first = (0.24 * a + 0.10 * b).clamp(-0.35, 0.48)
    return torch.cat([first, first - a, first - b, torch.zeros_like(a)], 2)


@torch.no_grad()
def vowel_balance(energy, x, f0):
    """Reproduce the tract's within-vowel motion at the default strength.

    Treat crop edges as boundaries. The training features contain phones but
    not word indices, so adjacent identical vowels can share a span here.
    """
    n = x.shape[1]
    if n <= 17:
        empty = f0.new_zeros((*x.shape[:2], 3))
        return torch.zeros_like(f0), empty, torch.ones_like(f0), empty, torch.zeros_like(f0)
    # Channel 55 starts the ARPAbet one-hot vector. Vowels run from
    # IY through OW. ER (11) is the last monophthong.
    phone = x[:, :, 55:].argmax(2)
    pos = torch.arange(n, device=x.device)[None, :]
    changes = phone[:, 1:] != phone[:, :-1]
    start = torch.where(F.pad(changes, (1, 0), value=True), pos, 0).cummax(1).values
    end = (
        torch.where(F.pad(changes, (0, 1), value=True), pos + 1, n).flip(1).cummin(1).values.flip(1)
    )
    duration = end - start
    active = (phone >= 1) & (phone <= 16) & (duration > 17)
    weight = ((duration - 17) / 16).clamp(0, 1) * active
    edge = (torch.minimum(pos - start + 1, end - pos) / 7).clamp_max(1)
    weight = (weight * edge.square() * (3 - 2 * edge)).unsqueeze(-1)
    bounds = [(2, 23), (19, 41), (41, 75), (75, 105)]
    power = torch.stack([energy[:, :, a:b].sum(2) for a, b in bounds], 2)
    bands = 0.5 * power.clamp_min(1e-12).log()
    bands[:, :, 1:] -= bands[:, :, :1].clone()
    integral = F.pad(bands.cumsum(1), (0, 0, 1, 0))
    batch = torch.arange(len(x), device=x.device)[:, None]
    margin = duration // 5
    mean = (integral[batch, end - margin] - integral[batch, start + margin]) / (
        duration - 2 * margin
    ).unsqueeze(-1)
    middle = torch.maximum(start + 2, torch.minimum(end - 3, pos)).clamp(2, n - 3)
    # Two three-frame averages give the same triangular window as balance().
    smooth = F.avg_pool1d(F.avg_pool1d(bands.transpose(1, 2), 3, 1), 3, 1).transpose(1, 2)
    residual = smooth[batch, middle - 2] - mean
    delta = residual[:, :, :1].clamp(-0.48, 0.36) * weight
    inside = (pos > start) & (pos < end - 1) & (x[:, :, 49] > 0.28) & (x[:, :, 50] < 1)
    centre = f0[batch, (start + end) // 2]
    pitch = ((centre - 140) / 80).clamp(0, 1)
    depth = torch.where(phone <= 11, 1.0, 0.48).unsqueeze(2)
    phase = ((pos - start + 0.5) / duration - 0.5) * torch.pi
    drive = 0.28 * delta - 0.13 * phase.sin().unsqueeze(2) * weight
    modulation = (0.23 + 0.17 * pitch) * residual[:, :, 1:].clamp(-0.65, 0.65) * weight
    high = pitch * weight
    correction = (modulation + drive) * depth + torch.cat(
        [torch.zeros_like(high), -0.24 * high, 0.28 * high], 2
    )
    colour = correction.clamp(-0.42, 0.42) * inside.unsqueeze(2)
    air = 1 + (0.4 * (drive + weight * residual[:, :, 2:3])).clamp(-0.35, 0.30) * inside.unsqueeze(
        2
    )
    # Approximate the measured phase response as the harmonics move
    # through the tract resonances. Taper both ends of the vowel.
    active_weight = weight * inside.unsqueeze(2)
    change = (12 * (f0 / centre).log2()).clamp(-1.5, 1.5) * active_weight
    turn = (0.28 + 0.15 * pitch) * change
    rotation = torch.cat([0.5 * turn, turn, turn], 2)
    air = air * (1 + (1 - 0.15 * pitch) * active_weight)
    return delta, colour, air, rotation, active_weight


def cycle_model(device, width=180):
    """Time-varying pulse effort, breath and phase as in excitation.rs."""

    index = torch.arange(width, device=device)
    lag = index[:, None] - index

    def decay(alpha):
        return (lag >= 0) * alpha ** lag.clamp_min(0)

    effort_filter = (0.493 * decay(0.87)).T.contiguous()
    breath_filter = (0.694 * decay(0.72)).T.contiguous()
    tilt = torch.tensor([-0.054, 0.037, 0.021, 0.019], device=device)
    balance = torch.tensor([0.19, -0.17, -0.24, 0.0], device=device)
    # Each row is the leaky integral of one impulse. Smooth in both directions.
    smooth = decay(0.55) * 0.45
    smooth[:, 0] /= 0.45
    delay = (smooth.flip((0, 1)) @ smooth @ decay(0.91)).T.contiguous()
    pos = torch.arange(width * HOP, device=device)
    u = pos[:HOP] / HOP

    def controls(v, x, mix):
        strength = (v[:, :, 9] / 0.30).clamp(0.35, 1.8).sqrt()
        effort = (torch.randn_like(strength) @ effort_filter) * strength
        breath = (torch.randn_like(strength) @ breath_filter) * strength
        vowels = x[:, :, 56:72].sum(2)
        effort = effort * (1 + 0.88 * vowels)
        pitch = v[:, :, 8].clamp(-0.8, 0.8) * ((0.86 + 0.14 * vowels) / 12)
        pitch = (pitch + 0.002 * effort) * mix[:, :, 0]
        displacement = (HOP * pitch @ delay).clamp(-42, 42)
        close = ((50.0 - x[:, :, 51:52] * 320.0) / 225.0).clamp(0, 1) * x[:, :, 56:72].sum(
            2, keepdim=True
        )
        parts = (effort.unsqueeze(-1) * tilt + close * balance) * mix
        return parts, effort.unsqueeze(-1) * mix, 1.2 * breath.unsqueeze(-1) * mix, displacement

    def retime(audio, offsets):
        # Cubic interpolation with a bounded fractional delay.
        end = F.pad(offsets[:, 1:], (0, 1), mode="replicate")
        offset = torch.lerp(offsets.unsqueeze(-1), end.unsqueeze(-1), u).flatten(1)
        at = pos + offset.floor().long()
        j = at.clamp(1, len(pos) - 3)
        a, b, c, d = [audio.gather(1, j + i) for i in (-1, 0, 1, 2)]
        x = offset - offset.floor()
        y = b + 0.5 * x * (c - a + x * (2 * a - 5 * b + 4 * c - d + x * (3 * (b - c) + d - a)))
        return torch.where((at >= 1) & (at < len(pos) - 2), y, audio)

    return controls, retime
