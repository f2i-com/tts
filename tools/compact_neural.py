"""Offline compression and quantization-aware distillation of the TTSN v4 vocoder.

Build the native feature exporter with cargo build --release --features dev-hooks
--example say. Set VS_VOCODER_FILE to an empty file and run say with the full
overlay and --batch on representative male and female speech. Then run:

    python tools/compact_neural.py overlays/neural.ttsn mel.bin compact.ttsn

Only the hidden projections and local parameters of the Vocos blocks are fitted.
The acoustic network, input and spectrum head, and sound bank are copied verbatim.
NumPy and PyTorch are training dependencies only.
"""
import argparse
import os
import struct
from pathlib import Path

# Small calibration matrices benefit from a modest number of BLAS threads.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pack_neural import pack_int4, read_vocoder
from prune_vocoder import prune, scale_table

WINDOW = 92
MELS = 100
GROUP = 32


def training_data(data):
    """Return contiguous frames and window start indices that never cross clips."""
    clips, starts = [], []
    offset = total = 0
    while offset < len(data):
        if offset + 4 > len(data):
            raise ValueError("truncated Mel record")
        count, = struct.unpack_from("<I", data, offset)
        offset += 4
        if not count or count % MELS or offset + 4 * count > len(data):
            raise ValueError("invalid Mel record length")
        clip = np.frombuffer(data, "<f4", count, offset).reshape(-1, MELS)
        offset += 4 * count
        if not np.isfinite(clip).all():
            raise ValueError("nonfinite Mel features")
        if len(clip) >= WINDOW:
            starts.append(np.arange(total, total + len(clip) - WINDOW + 1))
            clips.append(clip)
            total += len(clip)
    if not clips:
        raise ValueError(f"need at least one clip of {WINDOW} Mel frames")
    return torch.from_numpy(np.concatenate(clips)), torch.from_numpy(np.concatenate(starts))


def ternary_scale(weights):
    """Least-squares scale per group for the starting three-value representation."""
    scale = weights.abs().amax(-1, keepdim=True) * 0.53
    for _ in range(5):
        q = (weights / scale.clamp_min(1e-7)).round().clamp(-1, 1)
        scale = (weights * q).sum(-1, keepdim=True) / q.square().sum(-1, keepdim=True).clamp_min(1)
    return scale.clamp_min(1e-5)


class Projection(nn.Module):
    """Train group gains and optionally learn discrete signs and zeros via an STE."""

    def __init__(self, codes, scales, ternary=False):
        super().__init__()
        self.shape = codes.shape
        codes = torch.tensor(codes, dtype=torch.float32).reshape(-1, GROUP)
        scale = torch.tensor(scales, dtype=torch.float32).reshape(-1, 1)
        self.ternary = ternary
        if ternary:
            weights = codes * scale
            scale = ternary_scale(weights)
            self.codes = nn.Parameter((weights / scale).clamp(-1.1, 1.1))
        else:
            self.register_buffer("codes", codes)
        self.scale = nn.Parameter(scale)

    def integers(self):
        if not self.ternary:
            return self.codes
        # Exact ternary forward pass. Backpropagate through the floating
        # shadow weights, then stop changing signs for the final scale fit.
        hard = self.codes.detach().round().clamp(-1, 1)
        return hard + (self.codes - self.codes.detach())

    def forward(self):
        return (self.integers() * self.scale).view(self.shape)

    def pack(self):
        codes = self.integers().detach().cpu().numpy().reshape(self.shape).astype("i1")
        scales = self.scale.detach().cpu().numpy().reshape(self.shape[0], -1)
        return pack_int4(codes, *scale_table(scales))


def pack_half(value):
    data = value.detach().cpu().numpy()
    if not np.isfinite(data).all() or np.abs(data).max() > 65504:
        raise ValueError("invalid half-precision parameters")
    return struct.pack("<BII", 0, *np.atleast_2d(data).shape) + data.astype("<f2").tobytes()


class Block(nn.Module):
    def __init__(self, tensors, precision=None):
        super().__init__()
        dw, bias, gain, offset, up, b1, down, b2, gamma = tensors
        self.local = nn.ParameterList([nn.Parameter(torch.tensor(x, dtype=torch.float32))
                                       for x in (dw, bias, gain, offset, b1, b2, gamma)])
        self.up = Projection(*up, ternary=precision == "ternary")
        self.down = Projection(*down, ternary=precision in ("ternary", "mixed"))

    def hidden(self, x):
        dw, bias, gain, offset, b1, _, _ = self.local
        h = F.conv1d(x.transpose(1, 2), dw.T.unsqueeze(1), bias, padding=3, groups=512)
        h = F.layer_norm(h.transpose(1, 2), (512,), gain, offset, 1e-6)
        return F.gelu(F.linear(h, self.up(), b1))

    def forward(self, x):
        return x + F.linear(self.hidden(x), self.down(), self.local[5]) * self.local[6]

    def pack(self):
        dw, bias, gain, offset, b1, b2, gamma = self.local
        return b"".join([pack_half(dw), pack_half(bias), pack_half(gain), pack_half(offset),
                         self.up.pack(), pack_half(b1), self.down.pack(), pack_half(b2),
                         pack_half(gamma)])


def embed(mel, params):
    weights, bias, gain, offset = params
    kernel = weights.view(512, 7, MELS).transpose(1, 2)
    h = F.conv1d(mel.transpose(1, 2), kernel, bias, padding=3)
    return F.layer_norm(h.transpose(1, 2), (512,), gain, offset, 1e-6)


@torch.no_grad()
def initialize(source, tensors, teacher, calibration, width, precision):
    """Calibrate on the full model's post-GELU activations, one block at a time."""
    full_width, = struct.unpack_from("<I", source, 40)
    student = nn.ModuleList()
    for i, block in enumerate(teacher):
        section = tensors[4 + 9*i:13 + 9*i]
        if width < full_width or precision == "int3":
            x = block.hidden(calibration)
            up, b1, _, b2, gamma = section[4:]
            keep, codes, scales, bias = prune(
                block.up().cpu().numpy(), b1, block.down().cpu().numpy(), b2, gamma,
                x.flatten(0, 1).cpu().numpy(), width, levels=8 if precision == "int3" else 16)
            section[4:] = [(up[0][keep], up[1][keep]), b1[keep], (codes, scales), bias, gamma]
            calibration = calibration + F.linear(x, block.down(), block.local[5]) * block.local[6]
        student.append(Block(section, precision))
    return student


def predict(blocks, x, head):
    states = []
    for block in blocks:
        x = block(x)
        states.append(x)
    gain, offset, weights, bias = head
    h = F.layer_norm(x, (512,), gain, offset, 1e-6)
    return states, h, F.linear(h, weights, bias)


def spectrum(y, window):
    """Overlap-add the decoder frames as in the engine and remeasure the result."""
    magnitude, phase = y.chunk(2, dim=-1)
    signal = torch.polar(magnitude.clamp(-12, 4.60517).exp(), phase)
    frames = torch.fft.irfft(signal) * window
    length = 256 * (frames.shape[1] + 3)
    waveform = F.fold(frames.transpose(1, 2), (1, length), (1, 1024), stride=(1, 256))
    # The Hann overlap normalization is constant in this interior region.
    framed = waveform[:, 0, 0].unfold(1, 1024, 256)[:, 2:-2]
    return torch.fft.rfft(framed * window).abs().clamp_min(1e-5)


def objective(reference, prediction, window, progress):
    states, h, y = reference
    other, hy, yp = prediction
    # Exclude the padded edges and measure circular phase error, weighting
    # perceptually important, louder bins more than near-silent bins.
    y, yp = y[:, 8:-8], yp[:, 8:-8]
    magnitude, phase = (y - yp).chunk(2, dim=-1)
    weight = torch.softmax(y[..., :513].clamp(-7, 2) * .7, dim=-1) * 513
    direct = ((magnitude.abs() + 2 * (.5 * phase).sin().abs()) * (weight + .2)).mean()
    a, b = spectrum(y, window), spectrum(yp, window)
    audio = (a.log() - b.log()).abs().mean() + 2 * (a.pow(.4) - b.pow(.4)).abs().mean()
    blocks = sum((s - t).square().mean() / (s.square().mean() + 1e-6)
                 for s, t in zip(states, other))
    return .35 * direct + audio + (.4 + 3 * max(0, 1 - 2*progress)) * blocks + (hy - h).square().mean()

def train(teacher, student, sample, head, steps):
    projections = [layer for layer in student.modules() if isinstance(layer, Projection)]
    latent = [p.codes for p in projections if p.ternary]
    gains = [p.scale for p in projections]
    local = [v for block in student for v in block.local]
    optimizer = torch.optim.Adam([{"params": latent, "lr": .0015},
                                  {"params": gains, "lr": .00015 if latent else .00009},
                                  {"params": local, "lr": .0004 if latent else .0003}],
                                 fused=gains[0].is_cuda)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.000002)
    window = torch.hann_window(1024, device=gains[0].device)
    for step in range(steps):
        if step == int(steps * .72):
            for tensor in latent:
                tensor.requires_grad_(False)
        with torch.no_grad():
            x = sample(16)
            reference = predict(teacher, x, head)
        loss = objective(reference, predict(student, x, head), window, step / steps)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        with torch.no_grad():
            for scale in gains:
                scale.clamp_(min=.00005)
            for t in latent:
                t.clamp_(-1.1, 1.1)
        if step % 500 == 0 or step + 1 == steps:
            print(f"Step {step+1}/{steps}, loss {loss.item():.4f}", flush=True)


def compact(source, features, width, precision, steps, device):
    if len(source) < 88 or source[:8] != b"TTSN\x04\0\0\0":
        raise ValueError("expected a TTSN v4 overlay")
    dim, full_width, layers, kernel, fft, hop = struct.unpack_from("<6I", source, 36)
    if ((dim, kernel, fft, hop) != (512, 7, 1024, 256) or not 1 <= layers <= 64
            or struct.unpack_from("<I", source, 24)[0] != MELS):
        raise ValueError("unsupported vocoder geometry")
    if not 0 < width <= full_width or width % GROUP or steps < 1:
        raise ValueError("need positive steps and a valid width in groups of 32")

    mel, starts = (t.to(device) for t in training_data(features))
    start, end, tensors = read_vocoder(source)
    teacher = nn.ModuleList(Block(tensors[i:i+9]) for i in range(4, len(tensors)-4, 9))
    teacher.requires_grad_(False).to(device)
    inputs = [torch.tensor(t, device=device) for t in tensors[:4]]
    head = [torch.tensor(t, device=device) for t in tensors[-4:]]
    offsets = torch.arange(WINDOW, device=device)

    def sample(count):
        first = starts[torch.randint(len(starts), (count, 1), device=device)]
        return embed(mel[first + offsets], inputs)

    student = initialize(source, tensors, teacher, sample(320), width, precision).to(device)
    train(teacher, student, sample, head, steps)
    blocks = b"".join(layer.pack() for layer in student)
    result = bytearray(source[:start] + blocks + source[end:])
    bank, = struct.unpack_from("<I", source, 84)
    struct.pack_into("<I", result, 40, width)
    struct.pack_into("<I", result, 84, bank + len(result) - len(source))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("features", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--width", type=int, default=928)
    parser.add_argument("--precision", choices=("ternary", "mixed", "int3"), default="int3",
                        help="Vocos input/output projection precision: ternary/ternary, "
                             "INT4/ternary or INT4/INT3 respectively")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.output.resolve() in (args.source.resolve(), args.features.resolve()):
        parser.error("use a separate path for the compact overlay")
    torch.manual_seed(123)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    source = args.source.read_bytes()
    result = compact(source, args.features.read_bytes(), args.width,
                     args.precision, args.steps, args.device)
    args.output.write_bytes(result)
    print(f"{len(source):,} -> {len(result):,} bytes ({1-len(result)/len(source):.1%} smaller)")


if __name__ == "__main__":
    main()
