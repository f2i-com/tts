// Render one physical tone setting for the training sentences supplied by
// fit_physical_tone.py. Preserve quiet harmonics with lossless float samples.
import fs from "node:fs";
import init from "../pkg/tts.js";

const { TTS } = await init(fs.readFileSync(process.argv[2]));
const { profile, texts } = JSON.parse(fs.readFileSync(0, "utf8"));
const voice = new TTS(profile);
try {
  for (const text of texts) {
    const { samples, sampleRate } = voice.speak(text);
    if (sampleRate !== 24000 || !samples.length) {
      throw new Error("Expected 24 kHz speech for " + text);
    }
    const block = Buffer.allocUnsafe(4 + samples.length * 4);
    block.writeUInt32LE(samples.length, 0);
    for (let i = 0; i < samples.length; ++i) {
      block.writeFloatLE(samples[i], 4 + 4 * i);
    }
    process.stdout.write(block);
  }
} finally {
  voice.free();
}
