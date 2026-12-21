"""After npm run build:wasm and node tools/build_compact.mjs, run python tests/compact_player.py."""

import hashlib
import json
from pathlib import Path
import subprocess

from playwright.sync_api import expect, sync_playwright


ROOT = Path(__file__).resolve().parents[1]
VOICES = {"Serena": "female", "Ryan": "male", "Cedar": "cedar", "Ivy": "ivy",
          "Kit": "kit", "Pippa": "pippa", "Basil": "basil", "Mara": "mara"}
LINE = "At 7:30, the harbour was quiet. Did you notice the phosphorescent waves?"


def reference():
    """Check the compact ABI against SDK floats and return the expected WAV hashes."""
    js = """
        import assert from "node:assert/strict";
        import { createHash } from "node:crypto";
        import fs from "node:fs";
        import { renderCompact } from "./tools/compact.mjs";
        const load = file => new WebAssembly.Instance(new WebAssembly.Module(fs.readFileSync(file))).exports;
        const compact = load("pkg/tract-compact.wasm"), full = load("pkg/tts.wasm");
        const glue = new TextDecoder().decode(new Uint8Array(full.memory.buffer, full.tts_glue_ptr(), full.tts_glue_len()));
        const { TTS } = Function("wasm", glue)(full);
        const [line, ...keys] = process.argv.slice(1);
        const hashes = keys.map(key => {
          const profile = JSON.parse(fs.readFileSync("profiles/qwen_" + key + ".json"));
          const voice = new TTS(profile);
          const pcm = renderCompact(compact, profile, line);
          assert.ok(pcm.length > 24000 && pcm.every(Number.isFinite));
          assert.deepEqual(pcm, voice.speak(line).samples, key);
          const wav = voice.speakWav(line);
          voice.free();
          return createHash("sha256").update(wav).digest("hex");
        });
        console.log(JSON.stringify(hashes));
    """
    return json.loads(subprocess.check_output(
        ["node", "--input-type=module", "-e", js, LINE, *VOICES.values()], cwd=ROOT,
    ))


def check(page):
    path = ROOT / "pkg/tract-compact.html"
    assert path.stat().st_size < 600_000
    errors, requests = [], []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("request", lambda req: requests.append(req.url) if not req.url.startswith("blob:") else None)
    page.goto(path.as_uri())
    expect(page.locator("#save")).to_be_visible()
    assert page.locator("#voice option").all_text_contents() == list(VOICES)
    assert page.locator("#voice option:checked").inner_text() == "Serena"

    def audio():
        with page.expect_download() as event:
            page.click("#save")
        return hashlib.sha256(event.value.path().read_bytes()).hexdigest()

    page.fill("#text", LINE)
    expected = reference()
    for name, digest in zip(VOICES, expected):
        page.select_option("#voice", label=name)
        assert audio() == digest, name
    page.fill("#pitchHz", "205")
    page.click("#play")
    assert audio() != expected[-1]
    page.click("#reset")
    assert audio() == expected[-1]
    page.set_viewport_size({"width": 320, "height": 720})
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert requests == [path.as_uri()], requests
    assert not errors, errors


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        check(browser.new_page())
        browser.close()
    print("Compact player matches unfiltered physical speech for all eight voices, offline.")
