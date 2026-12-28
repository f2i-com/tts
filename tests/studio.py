"""Browser regression checks. Run python tests/studio.py after npm run build."""

import hashlib
import json
import subprocess
from pathlib import Path
from urllib.parse import parse_qs, urljoin, urlsplit

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
LINE = "We leave the beach in June."
CHARACTERS = {
    "Ryan": "male", "Serena": "female", "Cedar": "cedar", "Ivy": "ivy",
    "Kit": "kit", "Pippa": "pippa", "Basil": "basil", "Mara": "mara",
}


def reference(profile_id, script=None, model="tract.ttso"):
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
            const [id, line, characters, model] = process.argv.slice(1);
            const load = id => JSON.parse(fs.readFileSync("profiles/qwen_" + id + ".json"));
            const profile = load(id);
            const v = new TTS(profile.gender);
            v.configure(profile);
            v.loadOverlay(fs.readFileSync("overlays/" + model));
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
            model,
        ],
        cwd=ROOT,
    )


def check_hosted(page, url):
    """Exercise the actual HTTP loader, including first use and model reuse."""
    requests, errors = [], []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("request", lambda request: requests.append(urlsplit(request.url).path))

    def overlays():
        return [Path(p).name for p in requests if p.endswith((".ttso", ".ttsn"))]

    def audio():
        with page.expect_download() as event:
            page.click("#download")
        return event.value.path().read_bytes()

    page.goto(url)
    page.wait_for_selector("html[data-ready='1']")
    page.fill("#text", LINE)
    model = page.locator("#overlaySelect")
    assert model.input_value() == "neural"
    assert page.locator("#voiceName").inner_text() == "Ryan"
    assert not page.is_visible("#neuralHint")
    assert audio() == reference("male", model="neural.ttsn")
    page.click('[data-card-id="profile:qwen_female"]')
    expect(page.locator("#neuralControls")).to_be_visible()
    assert not page.is_visible("#strengthWrap")
    assert audio() == reference("female", model="neural.ttsn")
    assert overlays() == ["neural.ttsn"]

    model.select_option("tract")
    expect(page.locator("#strengthWrap")).to_be_visible()
    assert page.locator("#modelStrength").input_value() == "38"
    serena = reference("female")
    assert audio() == serena
    assert overlays() == ["neural.ttsn", "tract.ttso"]
    model.select_option("bark")
    expect(model).to_be_enabled()
    assert model.input_value() == "bark"
    assert overlays() == ["neural.ttsn", "tract.ttso", "male.ttso", "female.ttso"]
    model.select_option("none")
    assert audio() != serena
    model.select_option("neural")
    expect(page.locator("#neuralControls")).to_be_visible()
    model.select_option("tract")
    expect(page.locator("#strengthWrap")).to_be_visible()
    assert audio() == serena
    assert len(overlays()) == 4, overlays()
    requests.clear()
    page.goto(url + "?model=tract")
    page.wait_for_selector("html[data-ready='1']")
    assert model.input_value() == "tract"
    assert page.is_visible("#neuralHint")
    assert overlays() == ["tract.ttso"]
    assert not errors, errors


def check_dist_versions(url, requests):
    """Compare the browser's actual cache keys to the published payloads."""
    dist = ROOT / "dist"
    observed = {}
    for request in requests:
        asset = urlsplit(request)
        observed.setdefault(asset.path, set()).update(parse_qs(asset.query).get("v", []))
    expected = {}
    for asset in ("styles.css", "app.js", "tts.js", "tts.wasm", "overlays/neural.ttsn", "overlays/tract.ttso"):
        expected[asset] = hashlib.sha256((dist / asset).read_bytes()).hexdigest()[:16]
    # Every profile URL shares a revision of the whole profile set.
    profiles = hashlib.sha256()
    for path in sorted((dist / "profiles").glob("*.json")):
        profiles.update(path.read_bytes())
    for profile in CHARACTERS.values():
        expected[f"profiles/qwen_{profile}.json"] = profiles.hexdigest()[:16]
    for asset, revision in expected.items():
        path = urlsplit(urljoin(url, asset)).path
        assert observed.get(path) == {revision}, (asset, observed.get(path), revision)
    assert urlsplit(urljoin(url, "studio.js")).path not in observed


def check_designer(page, url, *, offline=False):
    """The same neural model drives presets, edits, pinned voices and dialogue."""
    errors, requests = [], []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("request", lambda request: requests.append(request.url))

    def download(button="download"):
        with page.expect_download() as event:
            page.click("#" + button)
        return event.value.path().read_bytes()

    def set_slider(key, value):
        control = page.locator(f'[data-key="{key}"]')
        expect(control).to_be_visible()
        control.evaluate(
            """(el, value) => {
              el.value = value;
              el.dispatchEvent(new Event("input", { bubbles: true }));
            }""",
            value,
        )

    page.set_default_timeout(12000)
    page.goto(url)
    page.wait_for_selector("html[data-ready='1']")
    assert page.locator("#overlaySelect").input_value() == "neural"
    assert page.is_visible("#neuralControls")
    assert not page.is_visible('[data-key="breathiness"]')
    page.fill("#text", LINE)
    assert not page.is_visible("#slidersTimbre")
    original = download()
    assert original == reference("male", model="neural.ttsn")

    if not offline:
        timbres = {original}
        for i in range(1, 7):
            page.select_option("#neuralCharacter", str(i))
            timbres.add(download())
        assert len(timbres) == 7
        set_slider("neuralAmount", 0)
        assert download() == original
        page.click("#resetVoiceBtn")
        assert not page.is_visible("#slidersTimbre")
        for key in ("neuralBlend", "neuralBrightness", "neuralWeight"):
            set_slider(key, 0.6)
            assert download() != original, key
            page.click("#resetVoiceBtn")
            assert download() == original
        starters = set()
        for name in ("Rowan", "Theo", "June", "Nell", "Alice"):
            page.click(f'[data-card-id="neural:{name}"]')
            starters.add(download())
        assert len(starters) == 5 and original not in starters
        models = [urlsplit(r).path for r in requests if "/overlays/" in urlsplit(r).path]
        assert len(models) == 1 and models[0].endswith("/overlays/neural.ttsn"), models

    june = '[data-card-id="neural:June"]'
    page.click(june)
    default = download()
    page.select_option("#neuralCharacter", "4")
    set_slider("neuralAmount", 0.72)
    set_slider("neuralWeight", -0.64)
    edited = download()
    assert default != edited
    page.click('[data-card-id="profile:qwen_male"]')
    page.click(june)
    assert download() == edited
    page.fill("#characterName", "Sam & Kit")
    page.click("#pinCharacter button")
    assert page.locator("#pinnedCards .vc-name").inner_text() == "Sam & Kit"
    page.click("#voiceFiles summary")
    setup = download("saveSetup")
    saved = json.loads(setup)
    assert saved["model"] == "neural" and saved["characterName"] == "Sam & Kit"
    assert saved["voice"] == json.loads(download("saveProfile"))
    assert saved["voice"]["neuralCharacter"] == 4
    assert saved["voice"]["neuralAmount"] == 0.72
    assert saved["voice"]["neuralWeight"] == -0.64
    page.click(june)
    page.click("#resetVoiceBtn")
    assert download() == default
    page.click('[data-card-id="voice_1"]')
    assert download() == edited

    page.reload()
    page.wait_for_selector("html[data-ready='1']")
    page.fill("#text", LINE)
    page.set_input_files(
        "#profileFile", {"name": "sam.json", "mimeType": "application/json", "buffer": setup}
    )
    expect(page.locator("#pinnedCards .vc-name")).to_have_text("Sam & Kit")
    assert download() == edited
    page.click("#modeScriptBtn")
    page.fill("#text", LINE)
    untagged = download()
    page.click('[data-card-id="neural:Theo"]')
    page.fill("#text", "")
    page.locator("#neuralTags").get_by_text("June", exact=True).click()
    assert page.input_value("#text") == "[june] "
    page.fill("#text", "")
    page.locator("#characterTags").get_by_text("Sam & Kit", exact=True).click()
    assert page.input_value("#text") == "[voice_1] "
    page.fill("#text", "[voice_1] " + LINE)
    assert download() == untagged
    page.click("#modeSingBtn")
    assert not page.is_visible("#neuralControls")
    page.click("#modeSpeechBtn")
    assert page.is_visible("#neuralControls")
    # Existing saved voices without neural keys reset to the original timbre.
    legacy = json.dumps({"gender": "female", "pitchHz": 177}).encode()
    page.set_input_files(
        "#profileFile", {"name": "legacy.json", "mimeType": "application/json", "buffer": legacy}
    )
    expect(page.locator("#voiceName")).to_have_text("legacy.json")
    assert page.input_value("#neuralCharacter") == "0"
    assert not page.is_visible("#slidersTimbre")
    assert page.input_value('[data-key="neuralAmount"]') == "1"
    for field in ("neuralBlend", "neuralBrightness", "neuralWeight"):
        assert page.input_value(f'[data-key="{field}"]') == "0"
    page.set_viewport_size({"width": 390, "height": 844})
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert not errors, errors
    if offline:
        assert not [r for r in requests if r.startswith("http")]
    else:
        page.select_option("#overlaySelect", "tract")
        expect(page.locator("#strengthWrap")).to_be_visible()
        check_dist_versions(url, requests)
        assert not errors, errors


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
    assert page.locator("#overlaySelect").input_value() == "neural"
    assert not page.is_visible("#neuralHint")
    page.fill("#text", LINE)
    assert download() == reference("male", model="neural.ttsn")
    page.select_option("#overlaySelect", "tract")
    expect(page.locator("#strengthWrap")).to_be_visible()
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
    page.select_option("#overlaySelect", "neural")
    expect(page.locator("#neuralControls")).to_be_visible()
    page.set_input_files(
        "#profileFile", {"name": "setup.json", "mimeType": "application/json", "buffer": setup}
    )
    page.wait_for_function("document.querySelector('#modelStrength').value === '67'")
    expect(page.locator("#strengthWrap")).to_be_visible()
    assert page.locator("#overlaySelect").input_value() == "tract"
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
    page.goto((ROOT / "dist/index.html").as_uri() + "?model=tract")
    page.wait_for_selector("html[data-ready='1']")
    assert page.locator("#overlaySelect").input_value() == "tract"
    page.fill("#text", LINE)
    assert download() == ryan
    assert not errors, errors
    assert not external, external


if __name__ == "__main__":
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        check(browser.new_page())
        check_designer(browser.new_page(), (ROOT / "pkg/neural.html").as_uri(), offline=True)
        with subprocess.Popen(
            ["node", "demo/serve.mjs"], cwd=ROOT, stdout=subprocess.PIPE, text=True
        ) as server:
            try:
                url = server.stdout.readline().removeprefix("tts demo: ").strip()
                check_hosted(browser.new_page(), url)
                check_designer(browser.new_page(), urljoin(url, "../dist/"))
            finally:
                server.terminate()
        browser.close()
    print("Hosted and local studios start neural. Tract links, switching and saved edits round-trip.")
