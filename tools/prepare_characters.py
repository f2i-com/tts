"""Prepare checked Qwen pairs for the refiner or vocal-fold training.

Use v4 to train the first refiner, v5 to train the second, or a complete
v5 or v6 overlay to measure the full player.
Runs with the local browser engine and a corpus from qwen_characters.py.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from functools import partial
from pathlib import Path
import hashlib
import json
import subprocess

import numpy as np
from fit_glottis import ROOT, SPEAKERS
from fit_connected import character_recordings
from fit_tract_overlay import measure
from pack_tract import BASE_SIZE, extract_base


def prepare(refs, work, model, wasm, profiles, workers):
    raw = model.read_bytes()
    version = int.from_bytes(raw[4:8], "little")
    if version in (5, 6):
        extract_base(raw)  # Validate both the layout and all mix values before rendering.
    elif len(raw) != BASE_SIZE or raw[:8] != b"TTSO\x04\x00\x00\x00":
        raise ValueError("Expected a v4 base or a complete v5 or v6 overlay")
    records = character_recordings(refs)
    rows = json.loads((refs / "manifest.json").read_text(encoding="utf8"))
    tasks = []
    for name, i in records:
        key = f"{name}_{i:03}"
        if (
            hashlib.sha256((refs / (key + ".wav")).read_bytes()).hexdigest()
            != rows[i][name]["sha256"]
        ):
            raise ValueError("Checksum mismatch for " + key)
        tasks.append((work, refs, key))
    work.mkdir(parents=True, exist_ok=True)

    def render(name):
        jobs = [(i, rows[i]["text"]) for speaker, i in records if speaker == name]
        subprocess.run(
            [
                "node",
                ROOT / "tools/render_source.mjs",
                wasm,
                profiles,
                work,
                "--detail",
                name,
                SPEAKERS[name],
                model,
            ],
            input=json.dumps(jobs).encode(),
            check=True,
        )

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(render, SPEAKERS))
    print(f"Rendered {len(tasks)} training clips", flush=True)
    align_pairs(work, tasks, version, workers)


def align_pairs(work, tasks, version, workers, *, paired_phones=False):
    """Align the rendered tract with recordings or a second rendering of its plan."""
    measure_pair = partial(measure, timing=True, paired_phones=paired_phones)
    with ProcessPoolExecutor(workers) as pool:
        data = list(pool.map(measure_pair, tasks, chunksize=4))
    aligned, timing = zip(*data)
    np.savez(
        work / "sequences.npz",
        keys=[key for _, _, key in tasks],
        characters=True,
        overlay_version=version,
        rows=np.vstack(aligned),
        timing=np.vstack(timing),
        lengths=[len(r) for r in aligned],
    )
    print(f"Aligned {sum(map(len, aligned))} frames", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("refs", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--wasm", type=Path, default=ROOT / "pkg/tts.wasm")
    parser.add_argument("--profiles", type=Path, default=ROOT / "profiles")
    parser.add_argument("--workers", type=int, default=6)
    prepare(**vars(parser.parse_args()))
