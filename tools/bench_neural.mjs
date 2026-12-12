// Run from the repository root after npm run build:wasm. Optionally pass
// model/wasm pairs to alternate measurements of multiple builds.
import fs from "node:fs";
import os from "node:os";
import { gzipSync } from "node:zlib";
import init from "../pkg/tts.js";

const paths = process.argv.slice(2);
if (!paths.length) paths.push("overlays/neural.ttsn", "pkg/tts.wasm");
if (paths.length % 2) throw Error("usage: node tools/bench_neural.mjs [model.ttsn engine.wasm] ...");

const mib = (n) => (n / 1048576).toFixed(2);
const median = (values) => [...values].sort((a, b) => a - b)[Math.floor(values.length / 2)];
const models = [];
console.log(process.version, os.cpus()[0].model);
for (let i = 0; i < paths.length; i += 2) {
  const file = paths[i];
  const data = fs.readFileSync(file);
  const { TTS, exports } = await init(fs.readFileSync(paths[i + 1]));
  const voice = new TTS("female");
  const memory = () => mib(exports.memory.buffer.byteLength);
  const start = performance.now();
  voice.loadOverlay(data);
  const load = performance.now() - start;
  const label = `${file} (${paths[i + 1]})`;
  console.log(label, data.length, "bytes,", gzipSync(data).length, "gzip bytes,",
    load.toFixed(1), "ms first load,", memory(), "MiB WASM after load");
  models.push({ label, voice, memory, speech: [], effects: [] });
}

// Two warmups, then seven timed passes. Measure returned audio seconds per
// elapsed second so differences in predicted durations do not bias the rate.
for (let pass = -2; pass < 7; pass++) {
  const order = pass % 2 ? [...models].reverse() : models;
  for (const { voice, speech, effects } of order) {
    const start = performance.now();
    voice.configure("female");
    const a = voice.speak("Can you hear me? I thought the train was leaving at nine.");
    voice.configure("male");
    const b = voice.speak("If you give me a minute, I'll check the schedule and call you right back.");
    const mid = performance.now();
    const laugh = voice.sound("laugh", { durationMs: 2300 });
    const end = performance.now();
    if (pass >= 0) {
      speech.push(1000 * (a.duration + b.duration) / (mid - start));
      effects.push(1000 * laugh.duration / (end - mid));
    }
  }
}
for (const { label, voice, speech, effects, memory } of models) {
  console.log(label, median(speech).toFixed(2), "x speech,", median(effects).toFixed(2),
    "x laugh,", memory(), "MiB WASM after rendering");
  voice.free();
}
