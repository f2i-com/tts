"""Fit compact timing corrections from paired tract and neural renderings."""

import argparse
import json
from pathlib import Path

import numpy as np

from fit_connected import character_recordings
from fit_tract_filter import PHONES
from fit_tract_overlay import phone_warp


def fit(pairs, amount):
    """Shrink rare phone estimates towards their class, especially at the tail."""
    if not 0 < amount <= 1:
        raise ValueError("Expected a transfer amount in (0, 1]")
    by_phone = {}
    groups = {}
    for female, source, target in pairs:
        phone_warp(source, target)  # Reject different pronunciations or invalid spans.
        for i, ((ph, a, b), (_, c, d)) in enumerate(zip(source, target)):
            idx = PHONES.index(ph)
            final = i + 1 == len(source)
            value = np.log((d - c) / (b - a))
            by_phone.setdefault((female, final, idx), []).append(value)
            groups.setdefault((female, final, idx <= 16), []).append(value)

    table = np.zeros((2, 2, len(PHONES)), dtype="i1")
    for female in (0, 1):
        for final in (0, 1):
            for idx in range(1, len(PHONES)):
                group = groups.get((female, final, idx <= 16))
                if not group:
                    raise ValueError("Missing vowel or consonant group")
                values = by_phone.get((female, final, idx), [])
                # Robust against occasional one-frame stops and long hesitations.
                prior = np.median(group)
                ratio = prior
                if values:
                    weight = len(values) / (len(values) + 24)
                    ratio += weight * (np.median(values) - prior)
                change = np.expm1(amount * np.clip(ratio, -0.68, 0.38))
                table[female, final, idx] = np.rint(100 * change)
    # A physical burst still needs time to develop. Limit the correction
    # to stops/affricates, fricatives and the final consonant separately.
    stop, fricative, nasal = (PHONES.index(p) for p in ("P", "F", "M"))
    table[:, :, stop:fricative] = table[:, :, stop:fricative].clip(-5, 5)
    table[:, :, fricative:nasal] = table[:, :, fricative:nasal].clip(-10, 10)
    table[:, 1, stop:] = table[:, 1, stop:].clip(-6, 6)
    return table


def recordings(work, refs):
    for voice, index in character_recordings(refs):
        name = f"{voice}_{index:03}.phones.json"
        source, target = (json.loads((d / name).read_text()) for d in (work, refs))
        yield voice in ("serena", "vivian", "ono_anna", "sohee"), source, target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("refs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--amount", type=float, required=True)
    args = parser.parse_args()
    table = fit(recordings(args.work, args.refs), args.amount)
    args.output.write_bytes(table.tobytes())
