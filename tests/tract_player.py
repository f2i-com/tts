"""Check the self-contained players with python tests/tract_player.py after npm run build:tract."""

from pathlib import Path

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def check(page, pkg):
    requests, errors = [], []
    page.on("request", lambda req: requests.append(req.url) if req.url.startswith("http") else None)
    page.on("pageerror", lambda error: errors.append(str(error)))

    def audio():
        with page.expect_download() as event:
            page.click("#save")
        return event.value.path().read_bytes()

    light = pkg / "tract.html"
    assert light.stat().st_size < 1_000_000
    assert b"neuralFile" not in light.read_bytes()
    page.goto(light.as_uri())
    expect(page.locator("#save")).to_be_visible()
    assert not page.locator("#switchModel").count()

    full = pkg / "tract-plus.html"
    assert full.stat().st_size < 5_000_000
    page.goto(full.as_uri())
    expect(page.locator("#save")).to_be_visible()
    size = page.locator("header span")
    tract_size = size.text_content()
    page.fill("#text", "We leave the beach in June.")
    page.select_option("#voice", "3")
    page.check("#folds")
    page.fill("#pitch", "201")
    page.fill("#length", "15.8")
    page.fill("#detail", "47")
    page.click("#play")
    physical = audio()

    page.set_input_files("#neuralFile", {"name": "broken.ttsn", "mimeType": "application/octet-stream", "buffer": b"TTSN"})
    expect(page.locator("#status")).to_contain_text("valid neural.ttsn")
    assert audio() == physical
    with page.expect_file_chooser() as chooser:
        page.click("#switchModel")
    model = ROOT / "overlays/neural.ttsn"
    chooser.value.set_files(model)
    expect(page.locator("#voice option")).to_have_text(["Male", "Female"])
    expect(size).to_contain_text(f"{model.stat().st_size:,} bytes")
    for selector in ("#folds", "#detail", "#plain"):
        assert not page.is_visible(selector)
    assert page.input_value("#text") == "We leave the beach in June."
    male = audio()
    page.select_option("#voice", "1")
    female = audio()
    page.fill("#pitch", "220")
    page.click("#play")
    assert len({male, female, audio(), physical}) == 4
    page.click("#reset")
    assert audio() == female
    page.click("#switchModel")
    assert page.locator("#voice option").count() == 8
    expect(size).to_have_text(tract_size)
    assert page.input_value("#voice") == "3"
    assert page.input_value("#pitch") == "201"
    assert page.input_value("#length") == "15.8"
    assert page.input_value("#detail") == "47"
    assert page.is_checked("#folds")
    assert audio() == physical
    assert not requests, requests
    assert not errors, errors


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        check(browser.new_page(), ROOT / "pkg")
        browser.close()
    print("Both players work offline. Neural pitch changes and the original tract audio is restored.")
