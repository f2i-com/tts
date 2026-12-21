// Export teacher and physical speech on the same 5 ms clock. No audio is retained.
import fs from "node:fs";
import init from "../pkg/tts.js";

const [wasm, tract, neural, profile] = process.argv.slice(2);
const { TTS } = await init(fs.readFileSync(wasm));
const config = JSON.parse(fs.readFileSync(profile, "utf8"));
const physical = new TTS(config);
const teacher = new TTS(config.gender);
const model = fs.readFileSync(tract), reference = fs.readFileSync(neural);
if (model.toString("ascii", 0, 4) !== "TTSO" || reference.toString("ascii", 0, 4) !== "TTSN" ||
    physical.loadOverlay(model) !== "any" || teacher.loadOverlay(reference) !== "any") {
  throw Error("Expected a shared tract overlay and a neural reference, in that order");
}

function describe({words, phones, samples, acoustics, acousticFields}) {
  const spans = (list, key) => list.map(p => [p[key], Math.round(p.start * 200), Math.round(p.end * 200)]);
  const f = acousticFields.indexOf("f0"), v = acousticFields.indexOf("voicing");
  if (f < 0 || v < 0 || samples.length * acousticFields.length !== 120 * acoustics.length) {
    throw Error("Expected voiced pitch and complete 5 ms frames");
  }
  const frames = [];
  for (let i = 0, k = 0; i < samples.length; i += 120, k += acousticFields.length) {
    let energy = 0;
    for (let j = i; j < i + 120; j++) energy += samples[j] ** 2;
    frames.push([Math.round(10 * acoustics[k + f]), Math.round(100 * acoustics[k + v]),
      Math.round(100 * Math.log10(1e-10 + energy / 120))]);
  }
  return {words: spans(words, "word"), phones: spans(phones, "phone"), frames};
}

for (const text of JSON.parse(fs.readFileSync(0, "utf8"))) {
  const a = describe(physical.speak(text)), b = describe(teacher.speak(text));
  console.log(JSON.stringify([a, b]));
}
physical.free();
teacher.free();
