"""Render an offline TTSN teacher and a physical v5 student on the same text.

Input files are JSON arrays of prompts. Reserve every fifth line and use
only the remaining prompts, with Ryan, Serena and two rotating characters.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess

from fit_glottis import ROOT, SPEAKERS
from pack_tract import V5_SIZE, extract_base
from prepare_characters import align_pairs


def training_jobs(lines):
    if not lines or any(not isinstance(t, str) or not t.strip() for t in lines):
        raise ValueError("Expected nonempty prompts")
    if len({" ".join(t.lower().split()) for t in lines}) != len(lines):
        raise ValueError("Duplicate prompt")
    jobs = {v: [] for v in SPEAKERS}
    for i, text in enumerate(lines):
        if i % 5 == 4:
            continue
        for cast in (
            ("ryan", "aiden", "dylan", "uncle_fu"),
            ("serena", "vivian", "ono_anna", "sohee"),
        ):
            for voice in (cast[0], cast[1 + i % 3]):
                jobs[voice].append((i, text))
    return jobs


def prepare(args):
    physical = args.tract.read_bytes()
    if len(physical) != V5_SIZE:
        raise ValueError("Use a v5 physical overlay to fit the v6 refiner")
    extract_base(physical)
    if args.teacher.read_bytes()[:8] != b"TTSN\x04\x00\x00\x00":
        raise ValueError("Expected a v4 neural teacher")

    lines = []
    for path in args.prompts:
        batch = json.loads(path.read_text(encoding="utf8"))
        if not isinstance(batch, list) or len(lines) % 5:
            raise ValueError("Each input must start on a new five-line split")
        lines.extend(batch)
    jobs = training_jobs(lines)
    refs, work = args.output / "refs", args.output / "pairs"
    for folder in (refs, work):
        folder.mkdir(parents=True, exist_ok=True)

    def render(voice):
        subprocess.run(
            [
                "node",
                ROOT / "tools/render_source.mjs",
                args.wasm,
                args.profiles,
                work,
                "--detail",
                voice,
                SPEAKERS[voice],
                args.tract,
                args.teacher,
                refs,
            ],
            input=json.dumps(jobs[voice]).encode(),
            check=True,
        )

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(render, SPEAKERS))

    rows = [
        dict(
            index=i,
            text=text,
            split="validation" if i % 5 == 4 else "training",
            **{voice: {"ok": False} for voice in SPEAKERS},
        )
        for i, text in enumerate(lines)
    ]
    tasks = []
    for voice, prompts in jobs.items():
        for index, _ in prompts:
            key = f"{voice}_{index:03}"
            digest = hashlib.sha256((refs / (key + ".wav")).read_bytes()).hexdigest()
            rows[index][voice] = dict(ok=True, sha256=digest)
            tasks.append((work, refs, key))
    (refs / "lines.json").write_text(json.dumps(lines), encoding="utf8")
    (refs / "manifest.json").write_text(json.dumps(rows), encoding="utf8")
    print(f"Rendered {len(tasks)} pairs", flush=True)
    align_pairs(work, tasks, 5, args.workers, paired_phones=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("prompts", type=Path, nargs="+")
    parser.add_argument("--wasm", type=Path, required=True)
    parser.add_argument("--tract", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, default=ROOT / "profiles")
    parser.add_argument("--workers", type=int, default=4)
    prepare(parser.parse_args())
