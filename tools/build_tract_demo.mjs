// Embed the engine and all character settings. The small edition needs no external model.
import fs from "node:fs";
import { gzipSync } from "node:zlib";
import { buildStudio, readEngine } from "./build_studio.mjs";
import { encodePayload, decodePayload } from "./inline_payload.mjs";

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
const source = read("tract_demo.html").toString().replace(/^ +/gm, "");
const style = /<style>([\s\S]*?)<\/style>/;
const css = source.match(style)[1];
const settings = encodePayload(gzipSync(JSON.stringify({ css, profiles }), { level: 9 }));
const template = source.replace(style, "<style>main{visibility:hidden}</style>")
  .replace("{{settings}}", () => settings)
  .replace("{{decode}}", () => decodePayload.toString());
const wasm = encodePayload(engine.wasm);

function build(name, model) {
  const encoded = model ? encodePayload(model.data) : "";
  const html = template
    .replace("{{control}}", model ? "Model strength" : "Tract detail")
    .replace("{{compare}}", model ? "Play without overlay" : "Play at 0% detail")
    .replace("{{edition}}", model ? "Model · " + model.size.toLocaleString("en-US") + " bytes" : "Offline · 24 kHz")
    .replace(/{{(model|wasm)}}/g, (_, key) => key === "model" ? encoded : wasm);
  const size = Buffer.byteLength(html);
  if (!model && size >= 1_000_000) throw new Error("Portable demo exceeds 1 MB (" + size + " bytes)");
  fs.writeFileSync(new URL("../pkg/" + name, import.meta.url), html);
  console.log("Created pkg/" + name + " (" + size + " bytes)");
}

build("tract.html");
if (process.argv.includes("--model")) build("tract-plus.html", buildStudio(engine));
