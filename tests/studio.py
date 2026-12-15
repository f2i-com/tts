"""Browser regression checks. Run python tests/studio.py after npm run build."""

import json
import subprocess
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
LINE = "We leave the beach in June."
CHARACTERS = {
    "Ryan": "male", "Serena": "female", "Cedar": "cedar", "Ivy": "ivy",
    "Kit": "kit", "Pippa": "pippa", "Basil": "basil", "Mara": "mara",
}


def reference(profile_id, script=None):
    """Render directly from the source profile and deployed model."""
    return subprocess.check_output(
        [
            "node",
            "--input-type=module",
            "-e",
            """
            import fs from "node:fs";
            import init, { TTS } from "./pkg/tts.js";
            await init(fs.readFileSync("pkg/tts.wasm"));
            const [id, line, characters] = process.argv.slice(1);
            const load = id => JSON.parse(fs.readFileSync("profiles/qwen_" + id + ".json"));
            const profile = load(id);
            const v = new TTS(profile.gender);
            v.configure(profile);
            v.loadOverlay(fs.readFileSync("overlays/tract.ttso"));
            if (characters) {
              for (const [name, file] of Object.entries(JSON.parse(characters))) {
                v.registerVoice(name.toLowerCase(), load(file));
              }
            }
            process.stdout.write(characters ? v.speakScriptWav(line) : v.speakWav(line));
            """,
            profile_id,
            script or LINE,
            json.dumps(CHARACTERS) if script else "",
        ],
        cwd=ROOT,
    )


def check(page):
    errors, external = [], []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("request", lambda r: external.append(r.url) if r.url.startswith("http") else None)

    def download(button="download"):
        with page.expect_download() as event:
            page.locator("#" + button).click()
        return event.value.path().read_bytes()

    def adjust(selector, value):
        page.locator(selector).evaluate(
            """(el, v) => {
              el.value = v;
              el.dispatchEvent(new Event("input", { bubbles: true }));
            }""",
            value,
        )

    page.set_default_timeout(6000)
    page.goto((ROOT / "demo/index.html").as_uri())
    page.wait_for_selector("html[data-ready='1']")
    page.fill("#text", LINE)
    ryan, serena = reference("male"), reference("female")
    assert download() == ryan
    assert page.locator("#modelStrength").input_value() == "38"
    assert page.locator("#tractCards .vc-name").all_text_contents() == list(CHARACTERS)
    # The director can use every character before any of their cards are selected.
    page.click("#modeScriptBtn")
    page.fill("#text", "")
    for name in CHARACTERS:
        page.locator("#characterTags").get_by_text(name, exact=True).click()
    assert page.locator("#text").input_value() == "".join(f"[{name.lower()}] " for name in CHARACTERS)
    page.get_by_role("button", name="The puppy").click()
    expressive = page.locator("#text").input_value()
    assert all(f"[{name.lower()}, " in expressive for name in CHARACTERS)
    assert download() == reference("male", expressive)
    page.get_by_role("button", name="Night train").click()
    scene = page.locator("#text").input_value()
    assert all(f"[{name.lower()}]" in scene for name in CHARACTERS)
    assert download() == reference("male", scene)
    page.click("#modeSpeechBtn")
    recordings = {ryan, serena}
    for name, profile_id in CHARACTERS.items():
        if name in ("Ryan", "Serena"):
            continue
        page.click(f'[data-card-id="profile:qwen_{profile_id}"]')
        audio = download()
        assert audio == reference(profile_id), name
        assert audio not in recordings, name
        recordings.add(audio)
    page.click('[data-tab="tabPhysics"]')
    page.click("#srcFoldsBtn")
    folds = download()
    assert folds != audio
    page.click('[data-card-id="profile:qwen_ivy"]')
    assert not page.is_checked("#folds")
    page.click('[data-card-id="profile:qwen_mara"]')
    assert page.is_checked("#folds") and download() == folds
    page.click("#resetVoiceBtn")
    assert download() == audio
    page.click('[data-card-id="profile:qwen_female"]')
    assert download() == serena
    page.click("#bypassBtn")
    dry = download()
    page.select_option("#overlaySelect", "none")
    assert download() == dry != serena
    page.select_option("#overlaySelect", "tract")
    assert download() == serena
    page.click('[data-tab="tabSounds"]')
    page.select_option("#soundSelect", "UW")
    adjust('[data-key="vowels.2"]', 1.2)
    adjust('[data-key="articulation.0"]', 12)
    adjusted = download()
    assert adjusted != serena
    page.click("#soundReset")
    assert download() == serena
    adjust("#modelStrength", 67)
    adjust('[data-key="pitchHz"]', 220)
    edited = download()
    assert edited != serena
    page.click("#voiceFiles summary")
    setup = download("saveSetup")
    assert json.loads(setup)["strength"] == 67
    page.click("#resetVoiceBtn")
    assert download() == serena
    page.set_input_files(
        "#profileFile", {"name": "setup.json", "mimeType": "application/json", "buffer": setup}
    )
    page.wait_for_function("document.querySelector('#modelStrength').value === '67'")
    assert download() == edited
    page.click('[data-card-id="profile:qwen_kit"]')
    page.click('[data-card-id="profile:qwen_female"]')
    assert download() == edited
    page.click("#modeScriptBtn")
    # Dialogue has its own mixing stage. Compare both renders in that mode.
    page.fill("#text", LINE)
    untagged = download()
    page.fill("#text", "[serena] " + LINE)
    assert download() == untagged
    page.click("#modeSpeechBtn")
    page.click("#resetVoiceBtn")
    assert download() == serena
    page.set_viewport_size({"width": 390, "height": 844})
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert not errors, errors
    assert not external, external


if __name__ == "__main__":
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        check(browser.new_page())
        browser.close()
    print("Offline studio matches all character profiles and restores edited audio.")
