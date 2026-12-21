// Paired physical speech renders for fit_source.py and fit_rhythm.py. Keep the exact voice
// settings, stress labels and frame-rounded vowel boundaries together.
import fs from "node:fs";
import path from "node:path";
import init from "../pkg/tts.js";

const [wasm, profiles, dir, mode, speaker, profileId, overlay, teacher, refs] = process.argv.slice(2);
const { TTS, encodeWav } = await init(fs.readFileSync(wasm));
const jobs = JSON.parse(fs.readFileSync(0, "utf8"));
for (const gender of speaker ? [speaker] : ["male", "female"]) {
  const config = JSON.parse(fs.readFileSync(path.join(profiles, "qwen_" + (profileId || gender) + ".json"), "utf8"));
  // Always render an uncorrected baseline for the residual filter.
  if (mode === "--tract") delete config.tractDetail;
  const voice = new TTS(config);
  if (overlay && voice.loadOverlay(fs.readFileSync(overlay)) !== "any") {
    throw new Error("Expected shared physical overlay");
  }
  // Render the same plan with the stock neural voice. Use the original
  // register for each gender, without copying tract profile settings.
  const reference = teacher && new TTS(config.gender);
  if (reference && (!refs || reference.loadOverlay(fs.readFileSync(teacher)) !== "any")) {
    throw new Error("Expected a shared neural teacher and reference directory");
  }
  function rhythm(out, speech, arp) {
    const spans = (list, key) => list.map(p =>
      [p[key], Math.round(p.start * 200), Math.round(p.end * 200)]);
    const fields = speech.acousticFields;
    const f0 = fields.indexOf("f0");
    if (f0 < 0) throw new Error("Missing pitch track");
    const pitch = [];
    for (let i = f0; i < speech.acoustics.length; i += fields.length)
      pitch.push(Math.round(10 * speech.acoustics[i]));
    fs.writeFileSync(out + ".rhythm.json", JSON.stringify({
      arp, pitch, words: spans(speech.words, "word"), phones: spans(speech.phones, "phone"),
    }));
  }
  for (const [index, text] of jobs) {
    const out = path.join(dir, gender + "_" + String(index).padStart(3, "0"));
    const speech = voice.speak(text);
    if (reference) {
      const take = reference.speak(text);
      const dest = path.join(refs, path.basename(out));
      if (mode === "--rhythm") rhythm(dest, take, reference.arpabet(text));
      fs.writeFileSync(dest + ".wav", encodeWav(take.samples, take.sampleRate));
      fs.writeFileSync(dest + ".phones.json", JSON.stringify(take.phones.map(p =>
        [p.phone, Math.round(p.start * 200), Math.round(p.end * 200)])));
    }
    const plan = voice.arpabet(text).split(/\s+/).filter(s => s !== "|");
    const vowels = plan.filter(s => /[012]$/.test(s));
    const spans = speech.phones.filter(p => /^(IY|IH|EH|AE|AA|AO|UH|UW|AH|AX|ER|EY|AY|OY|AW|OW)$/.test(p.phone));
    if (spans.length !== vowels.length || spans.some((p, i) => p.phone !== vowels[i].slice(0, -1))) {
      throw new Error("Vowel alignment mismatch in " + out);
    }
    if (mode === "--rhythm") {
      rhythm(out, speech, voice.arpabet(text));
    } else if (mode === "--vowels") {
      fs.writeFileSync(out + ".phones.json", JSON.stringify(speech.phones.map(p =>
        [p.phone, Math.round(p.start * 200), Math.round(p.end * 200)])));
    } else if (mode === "--tract" || mode === "--detail") {
      // Keep the same 5 ms phone and articulator controls as the renderer.
      const acoustic = speech.acoustics;
      fs.writeFileSync(out + ".ac", new Uint8Array(acoustic.buffer, acoustic.byteOffset, acoustic.byteLength));
      const frames = speech.visemes;
      fs.writeFileSync(out + ".vis", new Uint8Array(frames.buffer, frames.byteOffset, frames.byteLength));
      fs.writeFileSync(out + ".phones.json", JSON.stringify(speech.phones.map(p =>
        [p.phone, Math.round(p.start * 200), Math.round(p.end * 200)])));
    }
    if (mode === "--words" || mode === "--detail") {
      fs.writeFileSync(out + ".words.json", JSON.stringify(speech.words.map(w => [w.start, w.end])));
    }
    if (mode === "--detail") {
      fs.writeFileSync(out + ".f32", new Uint8Array(speech.samples.buffer, speech.samples.byteOffset, speech.samples.byteLength));
    } else {
      fs.writeFileSync(out + ".wav", encodeWav(speech.samples, speech.sampleRate));
    }
    fs.writeFileSync(out + ".json", JSON.stringify(spans.map((p, i) =>
      [p.phone, +vowels[i].endsWith("1"), p.start, p.end])));
  }
  voice.free();
  reference?.free();
}
