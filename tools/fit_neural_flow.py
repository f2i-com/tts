"""Train the small long-form neural predictors on paired readings.

Use the dev-hooks say exporter and the reference layout of fit_prosody.py.
Exclude bad takes by stem (e.g. --exclude male_000) so the validation split
and the indices of all other recordings stay fixed.
"""
import argparse
import os
from pathlib import Path
import struct
import tempfile
from unittest.mock import patch

import numpy as np

import fit_prosody as prosody

DIM = 192
# One log duration, two pitch endpoints and two log energy endpoints.
AMOUNTS = np.array([.61, .79, .79, .38, .38])[:, None]


def signature(base, energy_offset):
    """Match flow::matches over the encoder and all three variance predictors."""
    # v4 header, then the encoder through the final fp16 weight and bias.
    end = int(energy_offset) + 2 * 9 + 2 * (DIM + 1) * 2
    code = 0
    for byte in base[88:end]:
        code = (((code << 5) | (code >> 27)) ^ byte) & 0xffffffff
    return struct.pack("<I", code)


def residual(base, fitted, offsets):
    def read(data, i, width):
        matrix, bias = prosody.layer(data, offsets[i], width, DIM)
        # Pitch has a third output predicting voicing. Do not change it.
        return np.column_stack((matrix[:2], bias[:2])).astype(np.float32)

    rows = [read(fitted, i, width) - read(base, i, width)
            for i, width in enumerate((1, 3, 2))]
    delta = (np.vstack(rows) * AMOUNTS).astype("<f4")
    if not np.isfinite(delta).all() or not delta.any():
        raise ValueError("Expected finite, nonzero predictors")
    return delta


def train(base, features, targets, weights, rhythm):
    hidden, train_mask, _, offsets, phones = features
    print("Full fit before scaling")
    fitted = prosody.fit(base, features, targets, weights, rhythm,
                         amounts=(1., 1., 1.), ridge=.095, continuity=.85,
                         interval_weight=5.5)
    delta = residual(base, fitted, offsets)
    valid = ~train_mask & (phones != 0)
    print("Deployed weights, held-out speech RMSE at full long-form strength")
    for i, (name, cols) in enumerate((("duration", slice(0, 1)), ("pitch", slice(1, 3)),
                                      ("energy", slice(3, 5)))):
        x = np.column_stack((hidden[i, valid], np.ones(valid.sum())))
        y, w = targets[valid, cols], weights[valid, cols]
        before = np.sqrt(np.average(y ** 2, weights=w))
        after = np.sqrt(np.average((y - x @ delta[cols].T) ** 2, weights=w))
        print(f"{name} {before:.5f} -> {after:.5f}")
    return signature(base, offsets[2]) + delta.tobytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--exclude", action="append", default=[])
    args = parser.parse_args()
    if args.workers < 1 or args.output.exists():
        parser.error("Use a positive number of workers and a new output file")
    base = args.base.read_bytes()
    if base[:12] != struct.pack("<4sII", b"TTSN", 4, DIM):
        parser.error("Expected a TTSN v4 base with dimension 192")
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp) / "features"
        # Disable an already installed residual during baseline alignment.
        with patch.dict(os.environ, VS_BASE_PROSODY="1"):
            keys = prosody.collect(args.base.resolve(), args.references, work, args.workers)
        excluded = set(args.exclude)
        if excluded.difference(keys):
            parser.error("Unknown reference in --exclude")
        keys = [k for k in keys if k not in excluded]
        if not all({prosody.training_key(k) for k in keys if k.startswith(v + "_")} == {True, False}
                   for v in prosody.SPEAKERS):
            parser.error("Need train and validation readings from each speaker")
        print(f"Training on {sum(map(prosody.training_key, keys))} of {len(keys)} readings")
        aligned = prosody.align_pairs(base, work, args.references, keys, args.workers)
        data = train(base, prosody.examples(work, keys), *aligned)
    with args.output.open("xb") as out:
        out.write(data)
    print(f"Wrote {len(data)} bytes to {args.output}")


if __name__ == "__main__":
    main()
