"""Make the compact CPU overlay from the v1.4.0 neural.ttsn (TTSN v2).

    python tools/pack_neural.py original.ttsn overlays/neural.ttsn
    python tools/pack_neural.py --speech-only overlays/neural.ttsn speech.ttsn

Quantization and vocoder editing require NumPy. Removing the SFX bank from
a v3 or v4 overlay needs only Python's standard library.
"""
import argparse
import hashlib
import struct
from pathlib import Path

# Edit points in the original v1.4 sound bank. Several clips begin with a
# fragment of the preceding syllable, followed by silence and the actual
# breath or laugh. Cut in the silence, retaining a little lead-in. The
# second value restores log-Mel level on breaths masked by a loud syllable.
# Keys are (sound, speaker, take), values are (frames to skip, log gain).
BANK_SHA256 = "37da82cff39bb3d5f5c8627a7a50e80c949b53ad54d3d5bf7c0d7cacff84be73"
CUTS = {
    ("laugh", 1, 0): (24, 0),
    ("chuckle", 1, 1): (31, 0),
    ("snicker", 1, 0): (31, 0),
    ("gasp", 0, 0): (17, 0),
    ("gasp", 0, 2): (22, 1.0),
    ("gasp", 1, 0): (21, 2.0),
    ("gasp", 1, 1): (34, 0),
    ("gasp", 1, 2): (18, 1.6),
    ("inhale", 0, 1): (17, 0),
    ("exhale", 0, 0): (37, 0),
    ("exhale", 1, 0): (43, 0.8),
    ("sigh", 0, 0): (21, 0),
    ("sigh", 0, 1): (40, 0),
    ("sigh", 0, 2): (27, 0.9),
    ("sigh", 1, 0): (22, 0.8),
    ("shh", 1, 0): (20, 0),
}


def encode(data, alphabet=256):
    """Byte rANS with four interleaved 32-bit states and 16-bit renormalization.

    Each tensor gets a 4096-slot distribution. Give every used symbol a slot,
    then apportion the remainder in proportion to the histogram.
    """
    from collections import Counter

    counts = Counter(data)
    slots = 4096 - len(counts)
    freq = [int(i in counts) + counts[i] * slots // len(data) for i in range(alphabet)]
    order = sorted(counts, key=lambda i: -(counts[i] * slots % len(data)))
    for i in order[:4096 - sum(freq)]:
        freq[i] += 1
    start = []
    offset = 0
    table = bytearray()
    for f in freq:
        start.append(offset)
        offset += f
        # v4 stores each 0..4096 frequency as one or two unsigned LEB128 bytes.
        if f < 128:
            table.append(f)
        else:
            table.extend((128 | (f & 127), f >> 7))

    states = [1 << 16] * 4
    stream = bytearray()
    for i in reversed(range(len(data))):
        symbol = data[i]
        state = states[i % 4]
        f = freq[symbol]
        if state >= f << 20:
            stream.append((state >> 8) & 255)
            stream.append(state & 255)
            state >>= 16
        states[i % 4] = (state // f << 12) + state % f + start[symbol]
    stream.reverse()
    return bytes(table) + struct.pack("<4I", *states) + stream


# The scale stream needs its own frequency table. On smaller matrices
# a byte per index is cheaper. Keep this cutoff in sync with packed.rs.
SCALE_THRESHOLD = 4096


def _scale_bytes(indices):
    return encode(indices) if len(indices) >= SCALE_THRESHOLD else indices


def pack_int4(codes, table, indices):
    """Serialize a complete v4 INT4 tensor with signed codes and 32-column groups."""
    import numpy as np

    codes, table, indices = map(np.asarray, (codes, table, indices))
    if (codes.ndim != 2 or not codes.size or codes.shape[1] % 32
            or codes.dtype.kind not in "iu" or codes.min() < -8 or codes.max() > 7):
        raise ValueError("expected a matrix of signed INT4 codes in groups of 32")
    rows, cols = codes.shape
    if (indices.shape != (rows, cols // 32) or indices.dtype.kind not in "iu"
            or indices.min() < 0 or indices.max() > 255):
        raise ValueError("expected a byte index for each INT4 group")
    if (table.shape != (256,) or not np.isfinite(table).all()
            or table.min() < 0 or table.max() > np.finfo(np.float16).max):
        raise ValueError("expected a table of 256 finite, nonnegative float16 scales")

    unsigned = (codes.astype("i1") + 8).astype("u1")
    packed = unsigned[:, ::2] | (unsigned[:, 1::2] << 4)
    return (struct.pack("<BII", 2, rows, cols) + table.astype("<f2").tobytes()
            + _scale_bytes(indices.astype("u1").tobytes()) + encode(packed.tobytes()))


def _tensor_counts(source):
    """Tensor counts in storage order for v2 through v4."""
    _, _, enc, dec, _, _, _, post, _, _, voc = struct.unpack_from("<11I", source, 4)
    return (
        6 + 16 * enc + 2,          # embeddings, encoder, norm
        3 * 10 + 3 * 2,            # duration, pitch and energy, projections
        9 * dec + 4 * post + 2,    # decoder, Mel output and PostNet
        4 + 9 * voc + 4,           # Vocos input, blocks, norm and head
    )


class _V4Reader:
    """Read tensor streams up to the sound bank, mirroring src/neural/packed.rs."""

    def __init__(self, source):
        if len(source) < 88 or source[:8] != b"TTSN\x04\0\0\0":
            raise ValueError("expected a TTSN v4 overlay")
        bank, = struct.unpack_from("<I", source, 84)
        if not 88 < bank <= len(source) - 4:
            raise ValueError("invalid sound bank offset")
        self.data = memoryview(source)[:bank]
        self.pos = 88

    def take(self, n):
        end = self.pos + n
        if end > len(self.data):
            raise ValueError("truncated TTSN tensor stream")
        data = self.data[self.pos:end]
        self.pos = end
        return data

    def decode(self, n):
        # Interleaved rANS streams have no length prefix. Even acoustic
        # tensors we discard must be decoded to find the vocoder.
        table = []
        for symbol in range(256):
            freq = self.take(1)[0]
            if freq >= 128:
                high = self.take(1)[0]
                if not high:
                    raise ValueError("noncanonical TTSN frequency")
                freq = (freq & 127) | (high << 7)
            if len(table) + freq > 4096:
                raise ValueError("invalid TTSN frequency table")
            table.extend((symbol, freq, offset) for offset in range(freq))
        if len(table) != 4096:
            raise ValueError("incomplete TTSN frequency table")
        states = list(struct.unpack("<4I", self.take(16)))
        if min(states) < 65536:
            raise ValueError("invalid TTSN coder state")
        data = bytearray(n)
        for i in range(n):
            state = states[i & 3]
            data[i], freq, offset = table[state & 4095]
            state = (state >> 12) * freq + offset
            if state < 65536:
                state = (state << 16) | int.from_bytes(self.take(2), "little")
            states[i & 3] = state
        if states != [65536] * 4:
            raise ValueError("corrupt TTSN code stream")
        return data

    def tensor(self):
        import numpy as np

        tag, rows, cols = struct.unpack("<BII", self.take(9))
        count = rows * cols
        # Bound decoded allocations by the largest supported PostNet
        # convolution (1024 channels and a five-sample kernel).
        if not 0 < count <= 1024 * 1024 * 5:
            raise ValueError("invalid TTSN tensor size")
        if tag == 0:
            values = np.frombuffer(self.take(count * 2), "<f2").astype("f4")
            return values if rows == 1 else values.reshape(rows, cols)
        if tag == 1:
            scales = np.frombuffer(self.take(rows * 4), "<f4")
            codes = np.frombuffer(self.decode(count), "i1").reshape(rows, cols)
            return codes * scales[:, None]
        if tag != 2 or cols % 32:
            raise ValueError(f"unexpected tensor {tag} with shape {rows} x {cols}")
        table = np.frombuffer(self.take(512), "<f2").astype("f4")
        groups = count // 32
        raw = self.decode(groups) if groups >= SCALE_THRESHOLD else self.take(groups)
        scales = table[np.frombuffer(raw, "u1")].reshape(rows, cols // 32)
        packed = np.frombuffer(self.decode(count // 2), "u1")
        codes = np.empty(count, dtype="i1")
        codes[::2] = packed & 15
        codes[1::2] = packed >> 4
        codes -= 8
        return codes.reshape(rows, cols), scales


def read_vocoder(source: bytes):
    """Return (blocks_start, blocks_end, tensors) from a TTSN v4 overlay.

    The byte range spans only the ConvNeXt blocks. The tensor list includes
    the input convolution and norm, all blocks, the final norm and the head.
    INT4 tensors are (signed codes, float32 group scales). Other tensors are
    float32 matrices or flat vectors.
    """
    reader = _V4Reader(source)
    encoder, predictors, decoder, vocoder = _tensor_counts(source)
    for _ in range(encoder + predictors + decoder):
        reader.tensor()
    tensors = [reader.tensor() for _ in range(4)]
    blocks_start = reader.pos
    tensors.extend(reader.tensor() for _ in range(vocoder - 8))
    blocks_end = reader.pos
    tensors.extend(reader.tensor() for _ in range(4))
    if reader.pos != len(reader.data):
        raise ValueError("incorrect TTSN sound bank offset")
    return blocks_start, blocks_end, tensors


def mel_residuals(mel):
    """Reversible two-dimensional prediction, with zeroes at the edges."""
    import numpy as np

    # Use signed arithmetic: the extrapolation can be below zero.
    padded = np.pad(mel.astype(np.int16), ((1, 0), (1, 0)))
    left = padded[1:, :-1]
    above = padded[:-1, 1:]
    prediction = (left + above - padded[:-1, :-1]).clip(np.minimum(left, above), np.maximum(left, above))
    return ((mel - prediction) & 63).astype("u1").tobytes()


def pack(source, speech_only, *, steps=(4, 5, 3), offsets=None):
    """Pack v2 as v4. Optionally record each output tensor's header offset."""
    if source[:4] != b"TTSN":
        raise ValueError("expected a TTSN overlay")
    version, = struct.unpack_from("<I", source, 4)
    if version in (3, 4) and speech_only:
        bank, = struct.unpack_from("<I", source, 84)
        if not 88 < bank <= len(source) - 4:
            raise ValueError("invalid sound bank offset")
        return source[:bank] + bytes(4)
    if version != 2:
        raise ValueError("quantize the original v2 file only (avoid repeated rounding)")

    import numpy as np

    # Speaker statistics and geometry are unchanged. Add a bank offset so a
    # speech-only client can omit the entire bank without touching the weights.
    out = bytearray(source[:84] + bytes(4))
    struct.pack_into("<I", out, 4, 4)
    pos = 84
    tensor = 0

    def take(n):
        nonlocal pos
        data = source[pos:pos + n]
        if len(data) != n:
            raise ValueError("truncated v2 overlay")
        pos += n
        return data

    def tensors(count, step):
        nonlocal tensor
        if not 1 <= step <= 127:
            raise ValueError("expected quantization steps between 1 and 127")
        for _ in range(count):
            if offsets is not None:
                offsets[tensor] = len(out)
            tensor += 1
            header = take(9)
            out.extend(header)
            tag, rows, cols = struct.unpack("<BII", header)
            n = rows * cols
            if tag == 0:
                values = np.frombuffer(take(n * 4), "<f4")
                out.extend(values.astype("<f2").tobytes())
            elif tag == 1:
                # Refit each row's scale by least squares after rounding its
                # integer codes. Use finer steps for the vocoder.
                scales = np.frombuffer(take(rows * 4), "<f4")
                w = np.frombuffer(take(n), "i1").reshape(rows, cols).astype(float)
                q = np.rint(w / step)
                gain = (w * q).sum(1) / np.maximum(1, (q * q).sum(1))
                out.extend((scales * gain).astype("<f4").tobytes())
                out.extend(encode(q.astype("i1").tobytes()))
            elif tag == 2 and cols % 32 == 0:
                # Keep the trained INT4 nibbles intact. Log spacing gives
                # similar relative precision across quiet and loud groups.
                scales = np.frombuffer(take(n // 16), "<f2").astype(float)
                if not np.all(np.isfinite(scales) & (scales > 0)):
                    raise ValueError("expected finite positive INT4 scales")
                logs = np.log(scales)
                lo = logs.min()
                delta = max((logs.max() - lo) / 255, 1e-12)
                table = np.exp(lo + np.arange(256) * delta)
                out.extend(table.astype("<f2").tobytes())
                indices = np.rint((logs - lo) / delta).astype("u1").tobytes()
                out.extend(_scale_bytes(indices))
                out.extend(encode(take(n // 2)))
            else:
                raise ValueError(f"unexpected tensor {tag} with shape {rows} x {cols}")

    mels, = struct.unpack_from("<I", source, 24)
    encoder, decoder, vocoder = steps
    for count, step in zip(_tensor_counts(source), (encoder, encoder, decoder, vocoder)):
        tensors(count, step)
    struct.pack_into("<I", out, 84, len(out))
    if speech_only or pos == len(source):
        return out + bytes(4)

    cuts = CUTS if hashlib.sha256(source[pos:]).hexdigest() == BANK_SHA256 else {}
    count, = struct.unpack("<I", take(4))
    out.extend(struct.pack("<I", count))
    for _ in range(count):
        header = take(source[pos] + 3)  # id length, id, gender, take
        out.extend(header)
        skip, gain = cuts.get((header[1:-2].decode(), *header[-2:]), (0, 0))
        frames, low, scale = struct.unpack("<Iff", take(12))
        out.extend(struct.pack("<Iff", frames - skip, low + gain, scale * 255 / 63))
        mel = np.frombuffer(take(frames * mels), "u1").reshape(frames, mels)[skip:]
        q = np.rint(mel.astype(float) * (63 / 255)).astype("u1")
        out.extend(encode(mel_residuals(q), 64))
    if pos != len(source):
        raise ValueError("unexpected data after the v2 sound bank")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--speech-only", action="store_true")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("use a separate output file")
    original = args.input.read_bytes()
    packed = pack(original, args.speech_only)
    args.output.write_bytes(packed)
    print(f"{len(original):,} -> {len(packed):,} bytes ({1 - len(packed) / len(original):.1%} smaller)")
