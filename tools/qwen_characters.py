"""Rebuild or verify the eight-character English reference set, offline.

    python tools/qwen_characters.py target/qwen53/rebuilt
    python tools/qwen_characters.py target/qwen53/refs --verify
    python tools/qwen_characters.py target/qwen54/rebuilt --recipe tools/qwen_characters_54.json
    python tools/qwen_characters.py target/qwen54/refs --recipe tools/qwen_characters_54.json --verify

Recipes such as qwen_characters_57.json can supply one style per line and
a direction per style. Each character keeps its own base instruction.

Generation needs a CUDA teacher environment with qwen-tts and cached models
Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice and facebook/wav2vec2-base-960h.
Verification checks audio against the saved hashes and transcripts without
loading the models. Fresh generations can vary even with the same seeds.

Use only entries with row[speaker]["ok"] and row["split"] == "training".
Each validation sentence is held out for every speaker.
"""

import argparse
import difflib
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.fft import irfft, rfft

RATE = 24000


def write(path, data):
    path.write_text(json.dumps(data, indent=2))


def render(root, lines, voices, suffixes):
    import torch
    from huggingface_hub import snapshot_download
    from qwen_tts import Qwen3TTSModel

    model = Qwen3TTSModel.from_pretrained(
        snapshot_download(
            "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
            revision="b611c9f8f2ad5c741ed9c7a0a6a3750e43e0dfd7",
            local_files_only=True,
        ),
        device_map="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    )
    # Preserve the original two GPU batches and seed order on a single GPU.
    for lane in range(2):
        for start in range(0, len(lines), 10):
            jobs = [
                (i, v)
                for i in range(start, min(start + 10, len(lines)))
                for v in list(voices)[lane::2]
            ]
            torch.manual_seed(5300 + lane + start)
            with torch.inference_mode():
                audio, rate = model.generate_custom_voice(
                    text=[lines[i] for i, _ in jobs],
                    language="English",
                    speaker=[voices[v]["speaker"] for _, v in jobs],
                    instruct=[voices[v]["instruct"] + suffixes[i] for i, v in jobs],
                    temperature=0.72,
                    max_new_tokens=98,
                )
            if rate != RATE:
                raise ValueError(f"Unexpected teacher rate {rate}")
            for (i, v), x in zip(jobs, audio, strict=True):
                sf.write(
                    root / f"{v}_{i:03}.wav", np.squeeze(x), rate, subtype="PCM_16"
                )
            print(f"Rendered lane {lane}, first sentence {start}", flush=True)


def pitch(samples):
    """Median voiced F0 via window-corrected autocorrelation, 50 ms / 10 ms hop."""
    frames = np.lib.stride_tricks.sliding_window_view(samples, 1200)[::240]
    rms = frames.std(axis=1)
    frames = frames[rms > 0.1 * np.percentile(rms, 90)]
    window = np.hanning(1200)

    def corr(x):
        ac = irfft(abs(rfft(x, n=2400)) ** 2, n=2400)[:, :350]
        return ac / np.maximum(ac[:, :1], 1e-10)

    lags = np.arange(54, 337)
    ac = (corr(window * frames) / corr(window[None]))[:, lags]
    best = (ac - 0.0005 * lags).argmax(axis=1)
    voiced = ac[np.arange(len(ac)), best] > 0.6
    return round(float(np.median(RATE / lags[best[voiced]])), 1) if voiced.any() else 0


def score(path, text, hyp=None):
    x, rate = sf.read(path)
    if (
        rate != RATE
        or x.ndim != 1
        or sf.info(path).subtype != "PCM_16"
        or len(x) < 1200
    ):
        raise ValueError(f"Invalid recording {path}")
    if hyp is None:
        import eval as metrics

        hyp = metrics.transcribe(metrics.resample(x, rate, 16000))
    a, b = (re.sub("[^a-z]", "", s.lower()) for s in (text, hyp))
    ratio = difflib.SequenceMatcher(None, a, b).ratio()
    rms = x[: len(x) // 240 * 240].reshape(-1, 240).std(axis=1)
    active = np.flatnonzero(rms > max(0.002, 0.025 * np.percentile(rms, 95)))
    gap = int(np.max(np.diff(active)) * 10 - 10) if len(active) > 1 else 10000
    spw = (
        0.01 * (active[-1] - active[0] + 1) / len(text.split())
        if len(active) > 1
        else 0
    )
    ok = bool(
        abs(x).max() < 1
        and x.std() > 0.005
        and 0.12 < spw < 0.59
        and gap <= 600
        and ratio >= 0.88
    )
    return dict(
        ok=ok,
        similarity=ratio,
        seconds=len(x) / rate,
        hyp=hyp,
        pitch_hz=pitch(x),
        gap_ms=gap,
        seconds_per_word=float(spw),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def summarize(rows, v):
    clips = [row[v] for row in rows if row[v]["ok"]]
    train = sum(row[v]["ok"] for row in rows if row["split"] == "training")
    if not clips:
        raise ValueError(f"No accepted audio for {v}")
    return dict(
        checked=len(rows),
        accepted=len(clips),
        training=train,
        validation=len(clips) - train,
        median_hz=round(float(np.median([c["pitch_hz"] for c in clips])), 1),
        mean_similarity=round(float(np.mean([c["similarity"] for c in clips])), 4),
        seconds=round(sum(c["seconds"] for c in clips), 2),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--recipe",
        type=Path,
        default=Path(__file__).with_suffix(".json"),
        help="Prompt and speaker JSON (defaults to the original qwen53 recipe)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Check an existing set without writing files",
    )
    args = parser.parse_args()
    recipe = json.loads(args.recipe.read_text(encoding="utf-8-sig"))
    lines, voices = recipe["lines"], recipe["voices"]
    if (
        not isinstance(lines, list)
        or not lines
        or not all(isinstance(t, str) and t.strip() for t in lines)
    ):
        parser.error("Expected a nonempty list of prompts")
    if (
        not isinstance(voices, dict)
        or len(voices) != 8
        or not all(re.fullmatch("[a-z_]+", v) for v in voices)
    ):
        parser.error(
            "Expected eight speaker IDs using lowercase letters and underscores"
        )
    extra = {}
    suffixes = [""] * len(lines)
    if "styles" in recipe or "directions" in recipe:
        styles, directions = recipe.get("styles"), recipe.get("directions")
        if (
            not isinstance(styles, list)
            or len(styles) != len(lines)
            or not isinstance(directions, dict)
            or not all(
                isinstance(key, str)
                and isinstance(directions.get(key), str)
                and directions[key].strip()
                for key in styles
            )
        ):
            parser.error("Expected one style per prompt and a direction for each style")
        suffixes = [" " + directions[key] for key in styles]
        extra = dict(styles=styles, directions=directions)
    root = args.directory
    if args.verify:
        saved = json.loads((root / "manifest.json").read_text())
    else:
        os.environ.update(
            HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false"
        )
        root.mkdir(parents=True, exist_ok=False)
        (root / "lines.txt").write_text("\n".join(lines) + "\n")
        render(root, lines, voices, suffixes)

    rows = []
    for i, text in enumerate(lines):
        row = dict(index=i, text=text, split="validation" if i % 5 == 4 else "training")
        for v in voices:
            row[v] = score(
                root / f"{v}_{i:03}.wav",
                text,
                saved[i][v]["hyp"] if args.verify else None,
            )
        rows.append(row)
    stats = {v: summarize(rows, v) for v in voices}
    for name, data in dict(
        lines=lines, voices=voices, manifest=rows, stats=stats, **extra
    ).items():
        path = root / f"{name}.json"
        if args.verify:
            if data != json.loads(path.read_text()):
                raise ValueError(f"Metadata mismatch in {path}")
        else:
            write(path, data)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
