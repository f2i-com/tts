// Baseline for fit_drive.py prepare. For each corpus, use BASE/<WORK name>
// as the output directory and the same release for WASM, profiles and overlay.
import fs from "node:fs";
import path from "node:path";

const [wasm, profiles, overlay, refs, out] = process.argv.slice(2);
if (process.argv.length !== 7) {
  throw new Error("Usage: node tools/render_drive.mjs WASM PROFILES OVERLAY REFS OUT");
}

function readJson(file) {
  return JSON.parse(fs.readFileSync(file, "utf8").replace(/^\uFEFF/, ""));
}

// Use the trusted previous release's embedded SDK so a newer local build
// cannot change how the baseline voices are configured.
const { instance } = await WebAssembly.instantiate(fs.readFileSync(wasm), {});
const w = instance.exports;
const glue = new Uint8Array(w.memory.buffer, w.tts_glue_ptr(), w.tts_glue_len());
const { TTS } = Function("wasm", new TextDecoder().decode(glue))(w);
const model = fs.readFileSync(overlay);
const lines = readJson(path.join(refs, "lines.json"));
if (!Array.isArray(lines) || !lines.length || !lines.every(line => typeof line === "string")) {
  throw new Error("Expected a nonempty list of texts in lines.json");
}
fs.mkdirSync(out, { recursive: true });
for (const gender of ["male", "female"]) {
  const profile = readJson(path.join(profiles, "qwen_" + gender + ".json"));
  const voice = new TTS(gender);
  try {
    voice.configure({ ...profile, folds: false });
    if (voice.loadOverlay(model) !== "any") throw new Error("Expected a shared tract overlay");
    for (const [i, text] of lines.entries()) {
      if (i % 5 === 4) continue; // Keep evaluation lines out of training.
      const key = gender + "_" + String(i).padStart(3, "0");
      const { samples, sampleRate } = voice.speak(text);
      if (sampleRate !== 24000) throw new Error("Expected 24 kHz audio for " + key);
      fs.writeFileSync(path.join(out, key + ".f32"), samples);
    }
  } finally {
    voice.free();
  }
}
