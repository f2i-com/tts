"""Pack the two TTSO v3 excitation matrices as signed 6-bit rows for v4.

The spectral model, excitation biases and dimensions are unchanged. Use
--base to recover the original v4 overlay from v5 or v6, --v5 to remove
only the second refiner, or --unpack for tools that require v3 coefficients.
"""

import argparse
from pathlib import Path
import struct

import numpy as np


TRUNK = 943_768
LAYERS = ((216, 200), (16, 216))
BASE_SIZE = TRUNK + sum(n * (8 + m * 3 // 4) for n, m in LAYERS)
V5_SIZE = 2_454_412  # v4 base, float32 mix and the six-block refiner
V6_SIZE = 3_570_832  # v5, another float32 mix and the 192-channel refiner


def _validate_refiners(raw, version):
    if raw[:12] != struct.pack("<4sIBBH", b"TTSO", version, 2, 8, 160):
        raise ValueError(f"Expected a shared TTSO v{version} model")
    size = V6_SIZE if version == 6 else V5_SIZE
    if len(raw) != size:
        raise ValueError(f"Expected {size} bytes for TTSO v{version}")
    offsets = (BASE_SIZE, V5_SIZE) if version == 6 else (BASE_SIZE,)
    for offset in offsets:
        (mix,) = struct.unpack_from("<f", raw, offset)
        if not 0 <= mix <= 1:
            raise ValueError("Refiner mix must be finite and in [0, 1]")


def extract_v5(raw):
    """Recover the exact single-refiner overlay from a v6 model."""
    _validate_refiners(raw, 6)
    return struct.pack("<4sI", b"TTSO", 5) + raw[8:V5_SIZE]


def extract_base(raw):
    """Recover the original v4 overlay from a v5 or v6 model."""
    version = int.from_bytes(raw[4:8], "little")
    if version not in (5, 6):
        raise ValueError("Expected a shared TTSO v5 or v6 model")
    _validate_refiners(raw, version)
    # Refiners append to the original quantized data. Do not re-encode the rows,
    # since even a one-bit change in a scale can change the training audio.
    return struct.pack("<4sI", b"TTSO", 4) + raw[8:BASE_SIZE]


def fit_row(row):
    """Least-squares scale for signed codes -32..31."""
    x = row.astype(np.float64)
    if not x.any():
        return row, 1.0
    # Decreasing the scale from infinity increments a code's magnitude at
    # |x| / (k + 1/2). In that order, accumulate x.q and q.q for every
    # candidate row. Each increment adds |x| and 2k+1 respectively.
    mag = abs(x)
    odd = 2 * np.arange(32) + 1
    i, k = np.nonzero((mag[:, None] > 0) & ((odd < 63) | (x[:, None] < 0)))
    order = np.argsort(mag[i] / odd[k])[::-1]
    dot = np.cumsum(mag[i[order]])
    norm = np.cumsum(odd[k[order]])
    # Minimum squared error is x.x - (x.q)^2 / (q.q).
    best = np.argmax(dot**2 / norm)
    scale = dot[best] / norm[best]
    return np.rint(x / scale).clip(-32, 31).astype("i1"), scale


def pack_matrix(weights, scales=1.0):
    """Fit float weights directly, or rescale a v3 matrix of int8 codes."""
    if not np.isfinite(weights).all():
        raise ValueError("Non-finite excitation weights")
    rows, factors = zip(*(fit_row(row) for row in weights))
    groups = np.stack(rows).astype(np.uint32).reshape(-1, 4) & 63
    words = (groups << np.array([0, 6, 12, 18], dtype=np.uint32)).sum(1, dtype="<u4")
    data = words.view("u1").reshape(-1, 4)[:, :3].tobytes()
    return data, (scales * np.asarray(factors)).astype("<f4")


def unpack_matrix(data):
    groups = np.frombuffer(data, "u1").reshape(-1, 3)
    words = np.pad(groups, ((0, 0), (0, 1))).view("<u4")
    codes = (words >> np.array([0, 6, 12, 18], dtype=np.uint32)) & 63
    return ((codes ^ 32).astype("i1") - 32).tobytes()


def convert(raw, unpack=False):
    if unpack and int.from_bytes(raw[4:8], "little") in (5, 6):
        raw = extract_base(raw)
    version, target = (4, 3) if unpack else (3, 4)
    if raw[:12] != struct.pack("<4sIBBH", b"TTSO", version, 2, 8, 160):
        raise ValueError(f"Expected a shared TTSO v{version} model")
    size = TRUNK + sum(n * (8 + (m * 3 // 4 if unpack else m)) for n, m in LAYERS)
    if len(raw) != size:
        raise ValueError(f"Expected {size} bytes for TTSO v{version}")
    out = bytearray(raw[:TRUNK])
    struct.pack_into("<I", out, 4, target)
    pos = TRUNK
    for n, m in LAYERS:
        stop = pos + n * (m * 3 // 4 if unpack else m)
        scales, biases = np.frombuffer(raw, "<f4", 2 * n, stop).reshape(2, n)
        if not (np.isfinite(scales).all() and np.isfinite(biases).all()):
            raise ValueError("Non-finite excitation parameters")
        if unpack:
            weights = unpack_matrix(raw[pos:stop])
        else:
            q = np.frombuffer(raw, "i1", n * m, pos).reshape(n, m)
            weights, scales = pack_matrix(q, scales)
        out.extend(weights)
        out.extend(scales.tobytes())
        out.extend(biases.tobytes())
        pos = stop + 8 * n
    return bytes(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--base", action="store_true", help="Recover the v4 base from v5 or v6")
    mode.add_argument("--v5", action="store_true", help="Recover the v5 overlay from v6")
    mode.add_argument("--unpack", action="store_true", help="Expand a v4, v5 or v6 base to v3")
    args = parser.parse_args()
    source = args.source.read_bytes()
    if args.base:
        result = extract_base(source)
    elif args.v5:
        result = extract_v5(source)
    else:
        result = convert(source, args.unpack)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(result)
    print(f"{len(source):,} -> {len(result):,} bytes")


if __name__ == "__main__":
    main()
