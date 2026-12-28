// Checks that whoever is speaking on the built page is the one being drawn:
//
//   node tests/faces.mjs http://localhost:8080/dist/ [chromium|firefox]
//
// The engine calls the selected voice just "male" or "female" in anything it speaks in pieces, such
// as a line with a [giggle] in it, so a face looked up by that name would be the wrong one.
// Needs Playwright. Set PLAYWRIGHT to its folder if it isn't installed here. The browser has to be
// able to play sound, and Playwright's WebKit can't on Windows. PARALLEL sets how many run at once.
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { PEOPLE } from "../site/people.mjs";

const playwright = createRequire(import.meta.url)(process.env.PLAYWRIGHT || "playwright");
const [address, name = "chromium"] = process.argv.slice(2);
if (!address) throw new Error("Give the address of the built page, such as http://localhost:8080/dist/");
const nameOf = (id) => id[0].toUpperCase() + id.slice(1);

// Notes each change of speaker, as drawn in the photo and on the studio's stage.
function watch() {
  const site = globalThis.ttsSite;
  const frame = site.frame;
  globalThis.seen = [];
  site.frame = (info) => {
    frame(info);
    if (!info.playing || info.t < 0) return;
    const badge = document.querySelector("#activeSpeakerBadge");
    const now = {
      photo: document.querySelector("#photo .person.live .seat")?.dataset.who || "",
      lit: document.querySelector("#photo .person.on")?.dataset.who || "",
      caption: document.querySelector("#caption b")?.textContent || "",
      stage: document.querySelector("#faceStage .seat:not(.waiting)")?.dataset.who || "",
      badge: badge.hidden ? "" : badge.textContent,
    };
    if (JSON.stringify(now) !== JSON.stringify(globalThis.seen.at(-1))) globalThis.seen.push(now);
  };
}

async function open(browser) {
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
  page.setDefaultTimeout(45000);
  page.errors = [];
  page.on("pageerror", (e) => page.errors.push(e.message));
  await page.goto(address);
  await page.waitForSelector("html[data-ready='1']");
  await page.evaluate(watch);
  return page;
}

/** Does something that makes sound, and gives back everyone who was drawn until it ended. */
async function during(page, act, ...args) {
  await page.evaluate(() => { document.querySelector("#stop").click(); globalThis.seen = []; });
  await page.evaluate(act, ...args);
  await page.waitForFunction(() => globalThis.seen.length);
  await page.waitForFunction(() => !document.documentElement.hasAttribute("data-playing"));
  return page.evaluate(() => globalThis.seen);
}
const only = (seen, key) => [...new Set(seen.map((s) => s[key]))];

const click = (selector) => document.querySelector(selector).click();
const type = ([mode, text]) => {
  document.querySelector(mode).click();
  if (text) document.querySelector("#text").value = text;
  document.querySelector("#speak").click();
};

const checks = [];
const check = (title, run) => checks.push({ title, run });

// Everyone's own line, from the photo at the top. Pippa's ends in a giggle.
for (const person of PEOPLE) {
  check(`${nameOf(person.id)} in the photo`, async (page) => {
    const seen = await during(page, click, `#names [data-who="${person.id}"]`);
    for (const key of ["photo", "lit"]) assert.deepEqual(only(seen, key), [person.id], key);
    assert.deepEqual(only(seen, "caption"), [nameOf(person.id)]);
  });
}

check("a sound typed for each of them", async (page) => {
  await page.fill("#heroText", "Oh. [sigh] Yes.");
  for (const { id } of PEOPLE) {
    const seen = await during(page, click, `#names [data-who="${id}"]`);
    assert.deepEqual([only(seen, "photo"), only(seen, "caption")], [[id], [nameOf(id)]]);
  }
});

check("[female] and [male] are still themselves", async (page) => {
  await page.fill("#heroText", "This is my own voice. [female] This one is hers, not mine. [male] And this one is his, not mine. [/voice] Now it's me again.");
  const seen = await during(page, click, '#names [data-who="kit"]');
  assert.deepEqual(seen.map((s) => s.photo).filter((who, i, all) => who !== all[i - 1]), ["kit", "june", "theo", "kit"]);
});

// The studio, with one of each kind of voice card.
for (const id of ["pippa", "rowan", "alice", "kit"]) {
  const { card } = PEOPLE.find((p) => p.id === id);
  check(`${nameOf(id)} in the studio`, async (page) => {
    await page.locator("#faceStage").scrollIntoViewIfNeeded();
    await page.evaluate(click, `.voice-card[data-card-id="${card}"]`);
    await page.waitForFunction(([name, who]) => document.querySelector("#voiceName").textContent === name
      && document.querySelector("#faceStage .seat:not(.waiting)")?.dataset.who === who, [nameOf(id), id]);
    const makes = {
      script: () => during(page, type, ["#modeScriptBtn", "[happy] Hello. [giggle] Hi."]),
      whisper: () => during(page, type, ["#modeScriptBtn", "[whisper] Come here."]),
      "longer throat": () => during(page, type, ["#modeScriptBtn", "Hi. [tract=16] Hi."]),
      sound: () => during(page, click, "#soundQuick button"),
      song: () => during(page, type, ["#modeSingBtn", ""]),
    };
    for (const [what, make] of Object.entries(makes)) {
      const seen = await make();
      assert.deepEqual(only(seen, "stage"), [id], what);
      for (const badge of only(seen, "badge")) assert.match(badge, new RegExp(`^${nameOf(id)}(,|$)`), what);
    }
  });
}

check("a choir, a choir of one, and one person after a choir", async (page) => {
  await page.locator("#faceStage").scrollIntoViewIfNeeded();
  await page.evaluate(click, '.voice-card[data-card-id="neural:June"]');
  await page.evaluate(click, "#modeSingBtn");
  await page.evaluate(click, "#singViewChorusBtn");
  const row = () => page.evaluate(() => {
    const el = document.querySelector("#castRow");
    return el.classList.contains("quiet") ? [] : Array.from(el.children, (img) => img.dataset.who);
  });
  const sing = async () => {
    await page.evaluate(() => { document.querySelector("#stop").click(); globalThis.seen = []; document.querySelector("#speak").click(); });
    await page.waitForFunction(() => globalThis.seen.length > 0 && globalThis.seen.at(-1).stage === "june");
  };
  await sing();
  assert.deepEqual(await row(), ["june", "ivy", "kit", "rowan"]);

  await page.evaluate(click, '#names [data-who="cedar"]');
  await page.waitForFunction(() => globalThis.seen.at(-1).stage === "cedar");
  assert.deepEqual(await row(), [], "only Cedar while Cedar speaks");

  await page.evaluate(click, '.voice-card[data-card-id="neural:June"]');
  await page.evaluate(() => {
    for (const box of [...document.querySelectorAll(".chorus-row input[type=checkbox]")].slice(1)) if (box.checked) box.click();
  });
  await sing();
  assert.deepEqual([...new Set((await page.evaluate(() => globalThis.seen)).map((s) => s.stage))], ["june"]);
  assert.deepEqual(await row(), []);
});

const browser = await playwright[name].launch(name === "chromium" ? { args: ["--autoplay-policy=no-user-gesture-required", "--mute-audio"] }
  : { firefoxUserPrefs: { "media.autoplay.default": 0, "media.volume_scale": "0.0" } });
let failed = 0;
const queue = [...checks];
await Promise.all(Array.from({ length: Number(process.env.PARALLEL) || 4 }, async () => {
  for (let next; (next = queue.shift());) {
    const page = await open(browser);
    try {
      await next.run(page);
      assert.deepEqual(page.errors, []);
      console.log(`PASS ${next.title}`);
    } catch (error) {
      failed++;
      console.log(`FAIL ${next.title}\n     ${String(error.message).replace(/\n/g, "\n     ")}`);
    }
    await page.close();
  }
}));
await browser.close();
console.log(`${checks.length - failed} of ${checks.length} passed`);
process.exit(failed ? 1 : 0);
