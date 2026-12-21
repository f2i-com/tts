// Embed the engine and all character settings. The small edition needs no external model.
import fs from "node:fs";
import { gzipSync, gunzipSync } from "node:zlib";
import { buildStudio, readEngine } from "./build_studio.mjs";
import { encodePayload, decodePayload } from "./inline_payload.mjs";
import { packPronunciation, restore } from "./pack_pronunciation.mjs";

const read = file => fs.readFileSync(new URL(file, import.meta.url));

const engine = readEngine();
const characters = {
  Serena: "female", Ryan: "male", Cedar: "cedar", Ivy: "ivy",
  Kit: "kit", Pippa: "pippa", Basil: "basil", Mara: "mara",
};
const profiles = Object.entries(characters).map(([label, id]) => ({
  label, ...JSON.parse(read("../profiles/qwen_" + id + ".json")),
}));
// Reuse the player's gzip decoder for the stylesheet and all eight presets.
const source = read("tract_demo.html").toString().replace(/\r/g, "").replace(/^ +/gm, "");
const style = /<style>([\s\S]*?)<\/style>/;
const css = source.match(style)[1];
const template = source.replace(style, "<style>main{visibility:hidden}</style>")
  .replace("{{restore}}", () => restore.toString())
  .replace("{{decode}}", () => decodePayload.toString().replace(/\r/g, "").replace(/^ +/gm, ""));
// Keep the regular studio's WASM unchanged. Only these two standalone players
// reconstruct the text tables from the column data and the settings payload.
const { packed, tables } = packPronunciation(gunzipSync(engine.wasm));
const wasm = encodePayload(gzipSync(packed, { level: 9, memLevel: 7 }));

function build(name, model) {
  const page = template
    // Strip optional controls and model code before inserting any binary payloads.
    .replace(/{{#plus}}([\s\S]*?){{\/plus}}/g, (_, body) => model ? body : "")
    .replace(/\n\n+/g, "\n")
    .replace("{{control}}", model ? "Model strength" : "Tract detail")
    .replace("{{compare}}", model ? "Play without overlay" : "Play at 0% detail")
    .replace("{{edition}}", model ? "Model · " + model.size.toLocaleString("en-US") + " bytes" : "Offline · 24 kHz");
  // The controller and markup are trusted parts of this template, identical
  // for every utterance. Pack them with the CSS and profiles in one stream.
  const player = /<main>([\s\S]*?)<\/main>\s*<script>([\s\S]*?)<\/script>/;
  const [, markup, controls] = page.match(player);
  const settings = encodePayload(gzipSync(JSON.stringify({ css, profiles, markup, controls, tables }), { level: 9 }));
  const data = model ? 'await unpack("' + encodePayload(model.data) + '")' : 'null';
  const html = page.replace(player, "<main></main>")
    .replace(/{{(settings|model|wasm)}}/g, (_, key) => ({ settings, model: data, wasm })[key]);
  const size = Buffer.byteLength(html);
  if (!model && size >= 1_000_000) throw new Error("Portable demo exceeds 1 MB (" + size + " bytes)");
  if (model && size >= 5_000_000) throw new Error("Offline tract player must stay below 5 MB (" + size + " bytes)");
  fs.writeFileSync(new URL("../pkg/" + name, import.meta.url), html);
  console.log("Created pkg/" + name + " (" + size + " bytes)");
}

build("tract.html");
if (process.argv.includes("--model")) build("tract-plus.html", buildStudio(engine));
