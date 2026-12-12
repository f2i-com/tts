// Smoke test of the built self-contained WebAssembly package (`pkg/tts.wasm` + `pkg/tts.js`).
//
//   npm run build
//   node tests/smoke.mjs
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const wasmBytes = fs.readFileSync(path.join(root, "pkg", "tts.wasm"));

// --- 1. Pure single-file `tts.wasm` test (ZERO `.js` files, ZERO external imports!) -------
const rawMod = new WebAssembly.Module(wasmBytes);
assert.equal(WebAssembly.Module.imports(rawMod).length, 0, "tts.wasm has zero external imports");
const rawInst = new WebAssembly.Instance(rawMod, {});
const w = rawInst.exports;
const internalGlue = new TextDecoder().decode(
  new Uint8Array(w.memory.buffer, w.tts_glue_ptr(), w.tts_glue_len())
);
const { TTS: StandaloneTTS, encodeWav: standaloneWav } = Function("wasm", internalGlue)(w);
const standalone = new StandaloneTTS();
const standaloneSpeech = standalone.speak("Hello from standalone WebAssembly!");
assert.equal(standaloneSpeech.sampleRate, 24000);
assert.ok(standaloneSpeech.samples.length > 12000);
assert.equal(String.fromCharCode(...standaloneWav(standaloneSpeech.samples.slice(0, 64)).slice(0, 4)), "RIFF");
standalone.free();

// Also verify raw C-ABI directly on `tts.wasm` without even running the JS glue:
const rawHandle = w.tts_new(0, 0);
assert.ok(rawHandle >= 1);
const msgBytes = new TextEncoder().encode("Direct C ABI.");
const inPtr = w.tts_alloc(msgBytes.length);
new Uint8Array(w.memory.buffer, inPtr, msgBytes.length).set(msgBytes);
assert.equal(w.tts_speak_wav(rawHandle, inPtr, msgBytes.length), 0);
const wavView = new Uint8Array(w.memory.buffer, w.tts_bytes_ptr(), w.tts_bytes_len());
assert.equal(String.fromCharCode(...wavView.slice(0, 4)), "RIFF");
w.tts_drop(rawHandle);

// --- 2. ES module loader (`pkg/tts.js`) ---------------------------------------------------
const { initSync, TTS, encodeWav } = await import(pathToFileURL(path.join(root, "pkg", "tts.js")).href);
initSync(wasmBytes);

const TEXT = "Hello! It is 3.5 degrees outside, isn't it?";
const peak = (x) => x.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
const medianPitch = (speech) => {
  const x = speech.samples;
  const sr = speech.sampleRate;
  const win = Math.round(sr * 0.05);
  let best = 0, bestE = 0;
  for (let s = 0; s + 2 * win < x.length; s += win) {
    let e = 0;
    for (let i = 0; i < win; i++) e += x[s + i] ** 2;
    if (e > bestE) { bestE = e; best = s; }
  }
  let lagBest = 0, cBest = -Infinity;
  for (let lag = Math.floor(sr / 400); lag < Math.floor(sr / 60); lag++) {
    let c = 0;
    for (let i = 0; i < win; i++) c += x[best + i] * x[best + i + lag];
    if (c > cBest) { cBest = c; lagBest = lag; }
  }
  return sr / lagBest;
};

// --- voices -------------------------------------------------------------------------------
const male = new TTS();
const female = new TTS("female");
assert.equal(male.gender, "male");
assert.equal(female.settings.gender, "female");
assert.deepEqual(TTS.presets().map((p) => p.id), ["male", "deep", "husky", "crisp", "elder", "female", "bright", "soft", "mellow", "whisper"]);
assert.throws(() => new TTS("no_such_voice"), /unknown voice/);
assert.deepEqual(new TTS(TTS.presets()[5]).settings, female.settings);
assert.deepEqual(new TTS("clear_alto").settings, female.settings, "earlier preset ids still work");
assert.throws(() => new TTS({ gender: "robot" }), /gender/);

// --- one-shot synthesis -------------------------------------------------------------------
const m = male.speak(TEXT);
const f = female.speak(TEXT);
for (const speech of [m, f]) {
  assert.equal(speech.sampleRate, 24000);
  assert.ok(speech.samples instanceof Float32Array && speech.samples.length > 24000);
  assert.ok(Math.abs(speech.duration - speech.samples.length / 24000) < 1e-9);
  assert.ok(speech.samples.every((v) => Number.isFinite(v) && Math.abs(v) <= 1));
  assert.ok(peak(speech.samples) > 0.5);
  assert.equal(speech.text, "Hello! It is three point five degrees outside, isn't it?");
  assert.deepEqual(speech.words.map((w) => w.word), ["hello", "it", "is", "three", "point", "five", "degrees", "outside", "isn't", "it"]);
  assert.ok(speech.words.every((w, i, a) => w.start < w.end && (i === 0 || a[i - 1].end <= w.start + 1e-9)));
  assert.equal(speech.visemes.length % speech.visemeFields.length, 0);
  assert.equal(speech.visemes.length / speech.visemeFields.length, Math.round(speech.duration * speech.visemeRate));
  assert.equal(speech.acoustics.length / speech.acousticFields.length, speech.visemes.length / speech.visemeFields.length);
  assert.ok(Array.isArray(speech.phones) && speech.phones.length > speech.words.length);
  assert.ok(speech.phones.every((p, i, a) => p.start < p.end && p.ipa.length > 0 && (i === 0 || a[i - 1].end <= p.start + 1e-9)));
}
const [pm, pf] = [medianPitch(m), medianPitch(f)];
assert.ok(pm > 75 && pm < 210, `male pitch ${pm}`);
assert.ok(pf > 140 && pf < 420, `female pitch ${pf}`);
assert.deepEqual(Array.from(male.speak(TEXT).samples.slice(0, 5000)), Array.from(m.samples.slice(0, 5000)), "deterministic");
assert.equal(male.speak("").samples.length, 0);

// --- configuration ------------------------------------------------------------------------
male.configure({ speed: 1.5 });
assert.ok(male.speak(TEXT).duration < m.duration * 0.8);
male.configure("deep");
assert.equal(male.settings.pitchHz, 86);
const before = JSON.stringify(male.settings);
assert.throws(() => male.configure({ speed: 1.2, pitchHZ: 120 }), /unknown setting "pitchHZ"/);
assert.throws(() => male.configure({ speed: "1.2" }), /speed must be a finite number/);
assert.throws(() => male.configure({ speed: NaN }), /speed must be a finite number/);
assert.throws(() => male.configure({ preset: "female", gender: "x" }), /gender/);
assert.throws(() => male.configure({ pitchHz: 200, vowels: { XX: [1, 1, 1] } }), /vowel/);
assert.equal(JSON.stringify(male.settings), before);
male.configure({ speed: undefined, pitchHz: 86 });
assert.equal(JSON.stringify(male.settings), before);
male.setGender("female");
assert.equal(male.gender, "female");
male.configure({ pitchHz: 99999 });
assert.equal(male.settings.pitchHz, 350);

// --- natural variation: seeded, repeatable, re-rollable -----------------------------------
const takes = new TTS({ variation: 0.5, seed: 1 });
const take1 = takes.speak(TEXT);
assert.deepEqual(Array.from(takes.speak(TEXT).samples.slice(0, 8000)), Array.from(take1.samples.slice(0, 8000)));
takes.configure({ seed: 2 });
assert.equal(takes.settings.seed, 2);
const take2 = takes.speak(TEXT);
assert.notDeepEqual(Array.from(take2.samples.slice(0, 8000)), Array.from(take1.samples.slice(0, 8000)));
assert.ok(Math.abs(take2.duration / take1.duration - 1) < 0.2);
takes.configure({ variation: 0 });
const flat1 = takes.speak(TEXT);
takes.configure({ seed: 99 });
assert.deepEqual(Array.from(takes.speak(TEXT).samples.slice(0, 8000)), Array.from(flat1.samples.slice(0, 8000)));
takes.configure("deep_bass");
assert.equal(takes.settings.pitchHz, 86);
assert.equal(takes.settings.variation, 0, "a preset keeps the chosen variation");
takes.free();

// --- tone controls and voice profiles -----------------------------------------------------
assert.deepEqual(Array.from(TTS.toneBandsHz()), [125, 250, 500, 1000, 1500, 2200, 3000, 4000, 5500, 8000]);
const tonal = new TTS("male");
assert.deepEqual(tonal.settings.tone, new Array(10).fill(0));
const plain = tonal.speak(TEXT);
const treble = (x) => {
  let d = 0, e = 0;
  for (let i = 1; i < x.length; i++) { d += (x[i] - x[i - 1]) ** 2; e += x[i] ** 2; }
  return d / e;
};
tonal.configure({ presence: 9, brightness: 6 });
const bright = tonal.speak(TEXT);
assert.equal(bright.samples.length, plain.samples.length, "tone does not change timing");
assert.ok(treble(bright.samples) > treble(plain.samples) * 1.5, "presence and brightness add treble");
tonal.configure({ presence: 0, brightness: 0, bass: -40, tone: [0, 0, 0, 0, 0, 0, 99, 0, 0, 0] });
assert.equal(tonal.settings.bass, -12, "tone controls are clamped");
assert.equal(tonal.settings.tone[6], 18);
const copied = new TTS({ gender: "female", pitchHz: 180, tractLengthCm: 14.7, speed: 1.2, expressiveness: 0.8, tone: [-4, 2, 2, -1, 2, -4, -8, 3, 6, 6] });
assert.equal(copied.settings.tone[6], -8);
const copiedSpeech = copied.speak(TEXT);
assert.ok(copiedSpeech.samples.every((v) => Number.isFinite(v) && Math.abs(v) <= 1) && peak(copiedSpeech.samples) > 0.3);
tonal.free();
copied.free();

// --- formant shifts, speaker vowels, pauses, breaths & simulated folds --------------------
assert.deepEqual(TTS.vowelNames().slice(0, 3), ["IY", "IH", "EH"]);
const plainVoice = new TTS("male");
assert.deepEqual(plainVoice.settings.vowels, {});
const shaped = new TTS({ formants: [1.05, 0.95, 1, 1.1, 1.1], vowels: { uw: [1, 1.2, 1] }, pauses: 2, breaths: 0.8 });
assert.deepEqual(shaped.settings.formants, [1.05, 0.95, 1, 1.1, 1.1]);
assert.deepEqual(shaped.settings.vowels, { UW: [1, 1.2, 1] });
assert.equal(shaped.settings.pauses, 2);
assert.equal(shaped.settings.breaths, 0.8);
assert.throws(() => shaped.configure({ vowels: { XX: [1, 1, 1] } }), /vowel/);
const twoSentences = "One moment. Here is the next sentence.";
assert.ok(shaped.speak(twoSentences).duration > plainVoice.speak(twoSentences).duration + 0.4);
const restored = new TTS(shaped.settings);
assert.deepEqual(restored.settings, shaped.settings);
assert.equal(plainVoice.settings.openQuotient, 0.66);
assert.equal(plainVoice.settings.folds, false);

const folded = new TTS({ gender: "female", folds: true });
const foldedSpeech = folded.speak(TEXT);
assert.ok(foldedSpeech.samples.every(Number.isFinite));
assert.ok(Math.abs(foldedSpeech.duration - new TTS("female").speak(TEXT).duration) < 0.01);
folded.configure("deep");
assert.equal(folded.settings.folds, true);
assert.throws(() => folded.configure({ folds: "yes" }), /folds must be true or false/);
folded.free();
plainVoice.free();
shaped.free();
restored.free();

// --- streaming equals one-shot loudness and length ----------------------------------------
const stream = female.stream(TEXT);
const chunks = [];
while (!stream.done) {
  const c = stream.read(777);
  if (!c.length) break;
  chunks.push(c);
}
const total = chunks.reduce((n, c) => n + c.length, 0);
assert.ok(Math.abs(total / 24000 - stream.duration) < 1e-6);
assert.ok(Math.abs(total - f.samples.length) <= 240);
const streamed = new Float32Array(total);
chunks.reduce((off, c) => (streamed.set(c, off), off + c.length), 0);
assert.ok(Math.abs(peak(streamed) - peak(f.samples)) < 0.02);
stream.free();

// --- pronunciation tools and WAV ----------------------------------------------------------
assert.equal(female.arpabet("hello"), "HH EH0 L OW1");
female.addWord("hello", "HH AX L OW1");
assert.equal(female.arpabet("hello"), "HH AX0 L OW1");
assert.throws(() => female.addWord("x", "NOPE"));
assert.equal(female.loadDictionary("zzyzx Z AY1 Z IH0 K S\n"), 1);
assert.equal(female.arpabet("zzyzx"), "Z AY1 Z IH0 K S");
assert.ok(female.phonemize("thank you").startsWith("/"));
const wav = female.speakWav("Hi.");
assert.equal(String.fromCharCode(...wav.slice(0, 4)), "RIFF");
assert.equal(encodeWav(new Float32Array(10)).length, 44 + 20);

// --- random voice creation (partial constraints) & reusable named voices ------------------
const randFem = TTS.randomVoice({ gender: "female", speed: 1.24, seed: 42 });
assert.equal(randFem.gender, "female");
assert.equal(randFem.speed, 1.24);
assert.deepEqual(TTS.randomVoice({ gender: "female", speed: 1.24, seed: 42 }), randFem, "seeded randomVoice is deterministic");

const cast = new TTS();
const aliceProfile = cast.randomize({ name: "alice", gender: "female", warmth: 0.74, seed: 101 });
const bobProfile = cast.randomize({ name: "bob", gender: "male", pitchHz: 91, seed: 202 });
assert.equal(aliceProfile.gender, "female");
assert.equal(aliceProfile.warmth, 0.74);
assert.equal(bobProfile.gender, "male");
assert.equal(bobProfile.pitchHz, 91);
assert.ok("alice" in cast.voices() && "bob" in cast.voices());

// Reuse [alice] and [bob] across dialogue AND singing!
const randomScene = cast.speakScript(
  "[alice, excited] Hi Bob, my voice was generated dynamically! [bob, calm] And I can keep my exact voice in every scene."
);
assert.equal(randomScene.segments.length, 2);
assert.equal(randomScene.segments[0].gender, "female");
assert.equal(randomScene.segments[0].voice, "alice");
assert.equal(randomScene.segments[1].gender, "male");
assert.equal(randomScene.segments[1].voice, "bob");

// Configured voice on `cast` (currently `bob`) is used automatically when singing without overriding `voice`!
const bobSings = cast.sing("C3:1 E3:1 G3:2", "Sing my song", 112);
assert.equal(bobSings.segments[0].gender, "male");
assert.equal(bobSings.segments[0].tractLengthCm, bobProfile.tractLengthCm);
cast.free();

// --- scripted multi-voice dialogue & singing / chorus WASM API ----------------------------
assert.ok(Math.abs(TTS.noteToHz("A4") - 440) < 0.01);
assert.equal(TTS.noteToHz("R"), 0);
assert.ok(TTS.voiceIds().includes("soprano") && TTS.voiceIds().includes("woman_a"));
assert.ok(TTS.styleNames().includes("excited"));

const dialogue = female.speakScript(
  "[male, speed=0.95] Hello there! [pause=180ms] [female, excited, speed=1.18] Hi! Can we sing too? [soprano, sing bpm=120] C5:1=Yes G4:1.5=we C5:2=can! [/sing]"
);
assert.equal(dialogue.segments.length, 3);
assert.equal(dialogue.segments[0].gender, "male");
assert.equal(dialogue.segments[1].gender, "female");
assert.equal(dialogue.segments[2].singing, true);
assert.ok(dialogue.samples.length > 24000 * 2 && peak(dialogue.samples) > 0.5);

const cueDialogue = female.speakScript([
  { voice: "woman_a", style: "happy", text: "Structured JSON cues work out of the box." },
  { pauseMs: 150 },
  { voice: "man_b", warmth: 0.72, text: "Ideal for AI agents on any web page." },
]);
assert.equal(cueDialogue.segments.length, 2);
assert.equal(String.fromCharCode(...female.speakScriptWav("[female] Quick test.").slice(0, 4)), "RIFF");

const soloSong = female.sing("C4:1 C4:1 G4:1 G4:1", "Twinkle twinkle", 120);
assert.equal(soloSong.words.length, 4);
assert.ok(soloSong.duration > 1.8 && peak(soloSong.samples) > 0.5);

const objSong = female.sing({
  bpm: 116,
  voice: "soprano",
  notes: [
    { note: "E5", beats: 1, lyric: "Shine" },
    { rest: 0.5 },
    { note: "C5", beats: 2, lyric: "bright" },
  ],
});
assert.equal(objSong.words.length, 2);
assert.equal(String.fromCharCode(...female.singWav("C4:1=La G4:1=la").slice(0, 4)), "RIFF");

const choir = female.singChorus({
  bpm: 108,
  parts: [
    { name: "Soprano", voice: "soprano", notes: "E5:1 D5:1 C5:2", lyrics: "Sing in tune" },
    { name: "Alto", voice: "alto", notes: "C5:1 B4:1 G4:2", lyrics: "Sing in tune" },
    { name: "Tenor", voice: "tenor", notes: "G4:1 F4:1 E4:2", lyrics: "Sing in tune" },
    { name: "Bass", voice: "deep", notes: "C3:1 G3:1 C3:2", lyrics: "Sing in tune" },
  ],
});
assert.equal(choir.words.length, 3);
assert.ok(choir.segments[0].singing && peak(choir.samples) > 0.5);

const dslChoir = female.singChorus(`[bpm=102 lyrics="Twinkle twinkle"]
[part name="Soprano" voice=soprano]
C5:1 C5:1 G5:1 G5:1  // inline comments & shared header lyrics work cleanly!
[part name="Bass" voice=deep]
C3:1 C3:1 E3:1 C3:1  # hash comment too`);
assert.equal(dslChoir.words.length, 4);
assert.ok(peak(dslChoir.samples) > 0.5);

const bareLyricsScore = female.singChorus(`bpm: 108
lyrics: Shine on bright star
C5:1 D5:1 E5:1 C5:1`);
assert.equal(bareLyricsScore.words.length, 4);
assert.ok(peak(bareLyricsScore.samples) > 0.5);

const maleBase = new TTS("male");
const womanArc = maleBase.speakScript(
  "[woman_a, calm, speed=0.86] We can start slowly, warmly, and gently, taking our time on every word. [inhale] [excited, speed=1.22, pitch=+2st] Then suddenly speed right up with bright energy when something thrilling happens! [pause=280ms] [whisper, slow] Or drop to an intimate whisper... [woman_a, reset] before returning smoothly to normal."
);
assert.equal(womanArc.segments.length, 4);
assert.ok(womanArc.segments.every((s) => s.gender === "female" && s.voice === "woman_a"));
assert.equal(womanArc.segments[3].pitchHz, 186);

// --- Sounds that are not words: laughter, sighs, coughs, "mm-hm", whistles ---------------
const sounds = TTS.sounds();
assert.ok(sounds.length >= 50, `${sounds.length} sounds`);
assert.deepEqual(TTS.soundNames(), sounds.map((x) => x.id));
for (const id of ["laugh", "giggle", "chuckle", "sigh", "gasp", "cough", "hmm", "uh-huh", "shh", "whistle"]) {
  assert.ok(sounds.some((x) => x.id === id), `sound ${id}`);
}
assert.ok(sounds.every((x) => x.label && x.about && ["laughter", "breath", "reaction", "voice", "mouth", "body"].includes(x.group)));

const laugh = maleBase.sound("laugh");
assert.ok(laugh.duration > 0.8 && laugh.duration < 3 && peak(laugh.samples) > 0.5);
assert.deepEqual(laugh.words.map((x) => x.word), ["[laugh]"]);
assert.equal(laugh.segments[0].sound, "laugh");
assert.ok(maleBase.sound("laugh", { length: 2 }).duration > laugh.duration * 1.4);
assert.ok(maleBase.sound("laugh", { length: "long", intensity: "strong" }).duration > laugh.duration * 1.2);
assert.equal(String.fromCharCode(...maleBase.soundWav("sigh").slice(0, 4)), "RIFF");
assert.throws(() => maleBase.sound("no such sound"), /unknown sound/);
assert.throws(() => maleBase.sound("laugh", { intensity: NaN }), /intensity/);
// every one of them renders, in both voices
for (const voice of [maleBase, female]) {
  for (const snd of sounds) {
    const out = voice.sound(snd.id);
    assert.ok(out.duration > 0.15 && out.duration < 6, `${snd.id}: ${out.duration} s`);
    assert.ok(out.samples.every((v) => Number.isFinite(v) && Math.abs(v) <= 1), snd.id);
    assert.ok(peak(out.samples) > 0.02, `${snd.id} is silent`);
  }
}
// in a script they are tags, made by whoever is speaking, and take their place among the words
const funny = maleBase.speakScript("[female] That is ridiculous! [giggle] [deep] Hmm. [sigh] Quite. [laugh=strong]");
assert.deepEqual(funny.words.map((x) => x.word), ["that", "is", "ridiculous", "[giggle]", "hmm", "[sigh]", "quite", "[laugh]"]);
assert.deepEqual(funny.segments.map((x) => x.sound ?? null), [null, "giggle", null, "sigh", null, "laugh"]);
assert.equal(funny.segments[1].gender, "female");
assert.equal(funny.segments[3].voice, "deep");
// ... or cues from an agent
const cueSounds = maleBase.speakScript([
  { voice: "female", text: "Oh no." },
  { sound: "gasp" },
  { voice: "deep", sound: "chuckle", intensity: 0.8, text: "Never mind." },
]);
assert.deepEqual(cueSounds.segments.map((x) => x.sound ?? null), [null, "gasp", "chuckle", null]);
assert.equal(cueSounds.segments[2].gender, "male");
// a duration instead of a length: as a tag, a cue, or an option
const near = (a, b, tol = 0.12) => Math.abs(a - b) < tol;
assert.ok(near(maleBase.speakScript("[laugh=3s]").duration, 3), "laugh for 3 s");
assert.ok(near(maleBase.speakScript("[sigh duration=2s]").duration, 2));
assert.ok(near(maleBase.sound("giggle", { durationMs: 2500 }).duration, 2.5));
assert.ok(near(maleBase.speakScript([{ sound: "shh", durationMs: 1800 }]).duration, 1.8));
assert.ok(maleBase.sound("hiccup", { durationMs: 3000 }).duration < 0.8, "a hiccup stays a hiccup");
assert.throws(() => maleBase.sound("laugh", { durationMs: "long" }), /durationMs/);

// Laughing while speaking: a setting of the voice, and a delivery in a script
assert.equal(maleBase.settings.laughter, 0);
assert.ok(TTS.styleNames().includes("laughing"));
const joke = "I can't believe you actually did that! That is the funniest thing I have heard all week.";
const straight = new TTS({ gender: "female", variation: 0 });
const amused = new TTS({ gender: "female", variation: 0, laughter: 0.7 });
assert.equal(amused.settings.laughter, 0.7);
const told = straight.speak(joke);
const laughed = amused.speak(joke);
assert.deepEqual(laughed.words.map((x) => x.word), told.words.map((x) => x.word));
assert.ok(laughed.duration > told.duration + 0.4, `${laughed.duration} vs ${told.duration}`);
// Pitch of the voiced frames, from the acoustics that come with every utterance.
const sortedVoicedF0 = (speech, start = 0, end = speech.duration) => {
  const n = speech.acousticFields.length;
  const [iF0, iV] = [speech.acousticFields.indexOf("f0"), speech.acousticFields.indexOf("voicing")];
  const f0 = [];
  for (let k = Math.round(start * speech.visemeRate); k < Math.round(end * speech.visemeRate); k++) {
    if (speech.acoustics[k * n + iV] > 0.4) f0.push(speech.acoustics[k * n + iF0]);
  }
  return f0.sort((a, b) => a - b);
};
const voicedMedianF0 = (speech, start, end) => {
  const f0 = sortedVoicedF0(speech, start, end);
  return f0[f0.length >> 1];
};
assert.ok(voicedMedianF0(laughed) > voicedMedianF0(told) * 1.03, `${voicedMedianF0(laughed)} vs ${voicedMedianF0(told)}`);
const scene = straight.speakScript("[laughing] You should have seen his face! [/laughing] Anyway.");
assert.equal(scene.segments.length, 2);
assert.ok(scene.words.every((x) => !x.word.startsWith("[")));
assert.throws(() => new TTS({ laughter: "lots" }), /laughter/);
straight.free();
amused.free();
maleBase.free();

// Optional client-CPU voice polish overlay (.ttso)
{
  const ovVoice = new TTS("male");
  assert.equal(ovVoice.hasOverlay(), false);
  const rawAudio = ovVoice.speak("Testing the optional voice overlay.");
  const maleOvBytes = fs.readFileSync(path.join(root, "overlays", "male.ttso"));
  const femaleOvBytes = fs.readFileSync(path.join(root, "overlays", "female.ttso"));
  assert.equal(ovVoice.loadOverlay(maleOvBytes), "male");
  assert.equal(ovVoice.loadOverlay(femaleOvBytes), "female");
  assert.equal(ovVoice.hasOverlay(), true);
  ovVoice.setOverlayStrength(0.35);
  const ovAudio = ovVoice.speak("Testing the optional voice overlay.");
  assert.equal(ovAudio.samples.length, rawAudio.samples.length);
  assert.ok(ovAudio.samples.every((v) => Number.isFinite(v) && Math.abs(v) <= 1));
  assert.ok(ovAudio.samples.some((v, i) => Math.abs(v - rawAudio.samples[i]) > 1e-4));
  const scriptAudio = ovVoice.speakScript("[male] Hello there. [female] Hi back!");
  assert.ok(scriptAudio.samples.length > 24000);
  ovVoice.clearOverlay();
  assert.equal(ovVoice.hasOverlay(), false);
  const neuralPath = path.join(root, "overlays", "neural.ttsn");
  if (fs.existsSync(neuralPath)) {
    const neuralBytes = fs.readFileSync(neuralPath);
    assert.equal(neuralBytes.readUInt32LE(4), 4);
    assert.ok(neuralBytes.length < 10_000_000, "full overlay fits in 10 MB");
    assert.equal(ovVoice.loadOverlay(neuralBytes), "any");
    assert.equal(ovVoice.hasOverlay(), true);
    assert.throws(() => ovVoice.loadOverlay(neuralBytes.subarray(0, -1)), /TTSN|overlay/);
    assert.equal(ovVoice.hasOverlay(), true, "failed upload must leave the previous model usable");
    const nm = ovVoice.speak("Hello there! Isn't this much more natural?");
    assert.ok(nm.samples.length > 24000, `neural male duration too short: ${nm.duration}`);
    assert.ok(nm.samples.every((v) => Number.isFinite(v) && Math.abs(v) <= 1));
    assert.ok(nm.words.length >= 6);
    ovVoice.configure({ gender: "female" });
    const nf = ovVoice.speak("Yes, it runs right on CPU.");
    assert.ok(nf.samples.length > 18000);
    const questionSpan = (expressiveness) => {
      ovVoice.configure({ expressiveness });
      const notes = sortedVoicedF0(ovVoice.speak("Did you find it?"));
      const quantile = q => notes[Math.floor(notes.length * q)];
      return 12 * Math.log2(quantile(0.95) / quantile(0.05));
    };
    const defaultExpression = ovVoice.settings.expressiveness;
    assert.ok(questionSpan(0) < 0.01);
    const softSpan = questionSpan(0.8);
    const defaultSpan = questionSpan(defaultExpression);
    assert.ok(defaultSpan > 3.5 && defaultSpan > softSpan && softSpan > 0);
    // Neural laughter & vocal sound effects
    const nlaugh = ovVoice.sound("laugh", { intensity: 0.7, length: 1.0 });
    assert.ok(nlaugh.samples.length > 10000 && nlaugh.samples.every((v) => Number.isFinite(v) && Math.abs(v) <= 1));
    const nsigh = ovVoice.sound("sigh", { durationMs: 1200 });
    assert.ok(Math.abs(nsigh.duration - 1.2) < 0.2, `neural sigh duration: ${nsigh.duration}`);
    const ncough = ovVoice.sound("cough");
    assert.ok(ncough.samples.length > 6000);
    const ns = ovVoice.speakScript("[male] Hello there. [laugh] [female, laughing] Hi back! [/laughing] [sigh]");
    assert.ok(ns.samples.length > 48000);

    const sentence = "Please wait, I think I left something behind.";
    const gap = (sp) => sp.words[2].start - sp.words[1].end;
    ovVoice.configure({ pauses: 1, variation: 0.5, seed: 0 });
    const normal = ovVoice.speak(sentence);
    assert.ok(gap(normal) > 0.05 && gap(normal) < 0.22);
    assert.equal(normal.visemes.length / normal.visemeFields.length * 120, normal.samples.length);
    assert.deepEqual(ovVoice.speak(sentence).samples, normal.samples, "repeatable default take");
    const thinking = ovVoice.speak("Please wait... I think I left something behind.");
    assert.deepEqual(ovVoice.speak("Please wait… I think I left something behind.").samples, thinking.samples);
    assert.ok(gap(thinking) > gap(normal) + 0.12, "hesitation is longer than a comma");
    assert.equal(thinking.samples.length, thinking.visemes.length / thinking.visemeFields.length * 120);
    const confirmation = ovVoice.speak("You brought the tickets, didn't you?");
    assert.ok(confirmation.words[4].start - confirmation.words[3].end < 0.13);
    const repeat = "We can do it. We can do it. We can do it.";
    const take = ovVoice.speak(repeat);
    const registers = [0, 4, 8].map(i => voicedMedianF0(take, take.words[i].start, take.words[i + 3].end));
    assert.ok(Math.max(...registers) - Math.min(...registers) > 1, "vary the pitch between repeated sentences");
    assert.deepEqual(take.samples, ovVoice.speak(repeat).samples);
    const line = "The sun had already gone down by the time they reached the river. Nobody said a word.";
    const spoken = ovVoice.speak(line);
    ovVoice.configure({ breaths: 0 });
    const quiet = ovVoice.speak(line);
    assert.equal(spoken.samples.length, spoken.visemes.length / spoken.visemeFields.length * 120);
    assert.deepEqual(quiet.words, spoken.words);
    assert.equal(quiet.samples.length, spoken.samples.length);
    assert.notDeepEqual(quiet.samples, spoken.samples);
    ovVoice.configure({ breaths: 0.25, brightness: -3, room: 0 });
    const dry = ovVoice.speak(sentence);
    assert.deepEqual(dry.words, normal.words);
    assert.notDeepEqual(dry.samples, normal.samples);
    ovVoice.configure({ brightness: 0, room: 0.52 });
    ovVoice.configure({ pauses: 0.3 });
    assert.ok(gap(ovVoice.speak(sentence)) < gap(normal));
    ovVoice.configure({ pauses: 2 });
    assert.ok(gap(ovVoice.speak(sentence)) > gap(normal));
    ovVoice.configure({ pauses: 1, variation: 0 });
    const regular = ovVoice.speak(sentence);
    assert.notDeepEqual(regular.samples, normal.samples, "variation works with seed zero");
    ovVoice.configure({ seed: 12 });
    assert.deepEqual(ovVoice.speak(sentence).samples, regular.samples);

    // The speech-only export ends at the bank offset with a zero count.
    const bank = neuralBytes.readUInt32LE(84);
    assert.equal(neuralBytes.readUInt32LE(bank), 141);
    const speechOnly = Buffer.from(neuralBytes.subarray(0, bank + 4));
    assert.ok(speechOnly.length < 9.1 * 1024 * 1024, "speech-only overlay fits in 9.1 MiB");
    speechOnly.writeUInt32LE(0, bank);
    assert.equal(ovVoice.loadOverlay(speechOnly), "any");
    assert.deepEqual(ovVoice.speak(sentence).samples, regular.samples, "same speech without the bank");
    assert.ok(ovVoice.sound("laugh").samples.length > 10000, "DSP sound fallback");
    ovVoice.clearOverlay();
    assert.equal(ovVoice.hasOverlay(), false);
  }
  assert.throws(() => ovVoice.loadOverlay(new Uint8Array([1, 2, 3, 4])), /overlay/);
  ovVoice.free();
}

console.log(`ok: self-contained tts.wasm works (male ${pm.toFixed(0)} Hz, female ${pf.toFixed(0)} Hz, ${m.duration.toFixed(1)} s speech, dialogue ${dialogue.duration.toFixed(1)} s, choir ${choir.duration.toFixed(1)} s)`);
