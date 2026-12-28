# TTS (`tts.computer`)

**TTS** ([tts.computer](https://tts.computer)) is a human voice and singing synthesizer written in pure Rust and compiled to a **single self-contained WebAssembly file (`tts.wasm`)**.

TTS turns English text, dialogue scripts, or notes and lyrics into 24 kHz audio. [Voice Studio](https://tts.computer/) opens with Ryan using [neural speech](overlays/neural.ttsn). [Design your own characters](#design-a-neural-character) with a shared model under 5 MB including 141 vocal effects. You can also open the [trained vocal tract](https://tts.computer/?model=tract) directly. Both run locally. The neural speech renderer can use [WebGPU with automatic CPU fallback](#webgpu-neural-speech).

- **Single-file self-contained `tts.wasm`** (~2.24 MB raw, ~850 KB gzipped) — **0 external WASM imports**, with the complete JavaScript `TTS` SDK baked directly inside `tts.wasm` itself (grab it from [GitHub Releases](https://github.com/f2i-com/tts/releases))
- **Studio default neural overlay (`4.74 MiB`)** covering both male and female voices plus 141 vocal sound effects ([details](#optional-neural-voice--sfx-overlay-neuralttsn)), or **4.30 MiB** speech-only (`neural-speech.ttsn`). The 185 KB Bark polish overlays (`male.ttso` / `female.ttso`) and 3.57 MB Qwen physical tract overlay (`tract.ttso`) are also available for physical speech.
- **~400–500× faster than real time** in pure physical vocal-tract mode; outputs 24 kHz mono PCM or ready-to-save 16-bit WAV
- **Dynamic voice creation & reuse** (`TTS.randomVoice()`, `voice.randomize()`, `voice.registerVoice()`) — lock any parameters, randomize the rest within human anatomy, and reuse the voice across dialogue and song
- **Multi-voice scripted dialogue & singing** (`voice.speakScript()`, `voice.sing()`, `voice.singChorus()`) — inline speed, pitch, emotion styles, whispers, breaths, solo melodies, and 4-part harmonies
- **53 vocal sounds, ten of them kinds of laughter** (`[laugh]`, `[giggle]`, `[sigh]`, `[gasp]`, `[cough]`, `[hmm]`, `[uh-huh]`, `[shh]`, `[whistle]` …, or `voice.sound("laugh")`) — performed physically by the vocal tract by default, or rendered through **141 voice-matched neural SFX blueprints** when `neural.ttsn` is loaded; each for as long as you ask (`[laugh=3s]`), and a voice can laugh *while* it speaks (`[laughing]`, or the `laughter` setting)
- **200 Hz lip-sync visemes, F0–F3 acoustics, and word/phoneme timings** included with every utterance — locked 1:1 to exact neural token durations and real SFX audio energy when `neural.ttsn` is loaded

## WebGPU neural speech

In Voice Studio, choose **Speech → Neural**. The **Neural speech** selector defaults to **Auto**. The device label shows **Local WebGPU** or **Local CPU**. Choose **CPU only** to release the GPU. Try this locally with `npm run build` followed by `npm run demo`. For hosted pages, browsers require a secure context such as HTTPS or localhost.

WebGPU runs the acoustic decoder, PostNet and Vocos neural vocoder for plain speech. The CPU still handles pronunciation, phoneme encoding, pitch and duration, the inverse FFT, finishing and timing. Scripts, singing, whispers, sound effects and physical voices use the existing CPU path. The synchronous JavaScript APIs and native Rust APIs continue to work without WebGPU.

Use the optional [`webgpu.mjs`](src/webgpu.mjs) module with the matching `tts.wasm` and either neural overlay. It needs no extra model, network calls or browser dependencies. The standalone helper defaults to Serena and returns 24 kHz mono, 16-bit WAV bytes.

```js
import { createSynthesizer } from "./webgpu.mjs";

const bytes = async path => {
  const response = await fetch(path);
  if (!response.ok) throw new Error(path + " could not be loaded");
  return response.arrayBuffer();
};
const synth = await createSynthesizer(
  await bytes("./tts.wasm"),
  await bytes("./overlays/neural.ttsn"),
  { voice: "female", onFallback: reason => console.info(reason) }
);
try {
  const wav = await synth.speakWav("Would you like a window seat?");
  console.log(synth.backend, wav.byteLength, synth.fallbackReason);
} finally {
  await synth.dispose();
}
```

For the SDK's word timings, lip sync, dictionary and voice settings, use `speakAsync` after loading the neural overlay. Re-enable WebGPU if you replace the overlay.

```js
import init, { TTS } from "./tts.js";
import * as webgpu from "./webgpu.mjs";

await init();
const voice = new TTS("male");
voice.loadOverlay(await (await fetch("./overlays/neural.ttsn")).arrayBuffer());
await voice.enableWebGPU(webgpu);
const { samples, words, visemes } = await voice.speakAsync("The lake is quiet.");
console.log(voice.backend, samples.length, words, visemes.length);
voice.disableWebGPU();
voice.free();
```

Pass `{ gpu: null }` to force CPU. In Node, pass a GPU object through the same option, for example `{ gpu: create([]) }` with `create` from the optional `webgpu` package. Missing, denied or software adapters, failed setup and device loss switch the renderer to CPU. A failed GPU phrase causes a fresh CPU render of the whole request. The default timeout for each setup stage and each phrase on the GPU is 10 seconds. Set `timeoutMs` to adjust it. Invalid model data or malformed input still raises an error.

The default neural decoder uploads about 26.2 MiB of unpacked weights once. Scratch buffers require roughly 1.34 MiB per second of audio in the current phrase, excluding driver overhead. GPU setup and transfer costs can outweigh the gain on very short prompts. Reuse a renderer across requests.

`npm test` includes CPU and adapter-fallback checks. To exercise actual hardware, run `npm install --no-save --package-lock=false webgpu@0.6.2` and `npm run test:webgpu` after building. The hardware test requires a working adapter, checks the waveform against the CPU renderer, validates word timing and device loss, and reports warm median timings for both paths.

## Listen to the voices

[Hear Rowan, Theo, June and Nell in The Last Train](demo/audio/The-Last-Train-Neural.mp3). All four use the same neural model. [Make your own character](#design-a-neural-character) or [compare longer readings by Ryan and Serena](demo/audio/Neural-Rhythm-comparison.mp3). Each voice reads the same sentence twice at matched loudness. The updated readings start at 0:09 and 0:28.

[Hear Serena's word transitions and sustained vowels](demo/audio/Serena-Flow-comparison.mp3). Each passage plays twice at matched loudness, previous compact voice first. The updated readings start at 0:08 and 0:25. Listen for “getting off the bus” and “on the arm of my chair”.

[Hear Serena's updated rhythm](demo/audio/Serena-Rhythm-comparison.mp3). The previous compact player reads each passage first, then the new one reads it at matched loudness. The updated readings begin at 0:08 and 0:26. Listen for “before breakfast” in the orchard sentence and “the next morning” in the glove story.

[Compare Serena in connected speech](demo/audio/Serena-Connected-comparison.mp3). The previous and updated compact voices read the same sentence and short story at matched loudness. The new readings begin at 0:07 and 0:24. Listen to “leave the key” and “back home” in the first sentence, then “lake” and “feeding” in the story.

[Compare sustained vowels in compact Serena](demo/audio/Serena-Vowels-comparison.mp3). Each passage plays twice at matched loudness, with the updated version starting at 0:06 and 0:20. Listen for the ends of “sea”, “moon”, “sky” and “blue”.

[Hear the Serena clarity comparison](demo/audio/Serena-Clarity-comparison.mp3). The harbour and scarf passages each play twice at matched loudness with Tract+ at 38%. The updated versions begin at 0:07 and 0:25.

[Listen to Serena reading a long sentence and a paragraph](demo/audio/Serena-Long-Form-comparison.mp3). Each passage plays twice at matched volume, with the [new phrasing](#phrasing-in-longer-sentences) second. The new readings start at 0:08 and 0:29.

For the preceding training round, compare [the original and updated vocal tract](demo/audio/Tract-Transfer-comparison.mp3) and [the original and updated neural voices](demo/audio/Neural-Prosody-comparison.mp3). Each MP3 plays the same line twice, v1.6.0 first, then repeats the comparison with a second speaker. The clips are matched for loudness.

### Original v1.6.0 neural demos

These original 24 kHz WAVs and scores are from the v1.6.0 release, before the [latest prosody training](#neural-prosody-update).

| Sample | Voice & Content | Duration | Unseen UTMOS | Listen / Download |
|---|---|---:|---:|---|
| **Male speech** | *"I thought the rain would last all afternoon. Then the sky turned blue, and we could see the sea again. It felt wonderful to step outside into the warm evening air."* | 9.11 s | **4.45** | [WAV (Release)](https://github.com/f2i-com/tts/releases/download/v1.6.0/demo_male_5mb.wav) · [Repo](demo/audio/demo_male_5mb.wav) |
| **Female speech** | *"Good morning! Honestly, I can't believe how realistic a five megabyte voice model can sound right on your CPU. Shall we take a walk down to the bakery?"* | 8.47 s | **4.47** | [WAV (Release)](https://github.com/f2i-com/tts/releases/download/v1.6.0/demo_female_5mb.wav) · [Repo](demo/audio/demo_female_5mb.wav) |
| **Two-speaker dialogue + laughter** | Male & female conversation with inline `[chuckle]` and `[laugh]` vocal SFX | 16.96 s | — | [WAV (Release)](https://github.com/f2i-com/tts/releases/download/v1.6.0/demo_dialogue_5mb.wav) · [Repo](demo/audio/demo_dialogue_5mb.wav) |

### What's new in v1.9.1

- The website now shows the character who is speaking when a line has a sound, a whisper or a song in it. Before, Pippa's giggle brought up June, and the name on the caption was "female".
- Choir pictures no longer stay up while one person speaks from the photo.

The engine, the models and the JavaScript API are the same as in v1.8.0.

### What's new in v1.9.0

- [Speech-to-speech](https://tts.computer/#speech-to-speech) on the website: say a sentence, correct what [STT](https://github.com/f2i-com/stt) heard, and hear a character read it. Everything runs in the browser. [How it works](speech-demo/README.md).
- Alice joins the neural characters, with a low, warm voice and a dry delivery. She is a preset for the shared model. Use `[alice]` in Dialogue.
- "On this device" in Voice Studio shows where speech ran, how long it took, and what was downloaded.
- The sources of [tts.computer](https://tts.computer/) are now in this repository, and `tts-demo-site.zip` is the whole website.

The engine, the models and the JavaScript API are the same as in v1.8.0.

### What's new in v1.8.0

Voice Studio now tries [WebGPU for neural speech](#webgpu-neural-speech) by default. The device badge shows where your speech runs. Select **CPU only** to keep graphics memory free. The new asynchronous renderer preserves word and viseme timings and retries a failed request on CPU. Existing synchronous code still runs on CPU.

### What's new in v1.7.0

- [Voice Studio](https://tts.computer/) starts in neural mode online and offline. The hosted app downloads the selected model only. JavaScript and Rust callers still control when to load model data.
- [Compare longer readings](demo/audio/Neural-Phrase-Join.mp3) with smoother phrase breaks and learned timing, pitch and emphasis. The complete neural model uses 4,992,206 bytes including effects and embedded weights.
- [Hear four custom voices](demo/audio/The-Last-Train-Neural.mp3). Change the timbre, speaker blend, weight and brightness, pin a character for dialogue, or save its setup.
- [Compact offline speech](#compact-offline-speech) fits eight physical voices and the player into a single HTML file under 600 KB.

### v1.6.0 release notes

- **Single neural overlay.** The v1.6.0 file contained 4,969,816 bytes including the 141 effects and 4,505,069 bytes for speech alone.
- **Higher Realism Than the Old 10 MB Model.** Trained on an expanded **3,691-clip** UTMOS-curated studio corpus (`mean training UTMOS 4.444`), pairing a consonant-focused `dim=192`, `post_dim=128×4` QAT acoustic network (`1.62 MB`) with an end-to-end co-adapted `L=8, mlp=576` full-parameter STE `INT4_g32` `Vocos-24kHz` vocoder (`2.89 MB`). Reaches **4.30 / 4.38** unseen blind UTMOS (**4.34 avg**, beating the removed 9.51 MiB model's 4.32 and 6.88 MiB compact model's 4.21), **4.42 / 4.31** blind SQUIM, **4.2% / 4.2%** blind WER, and **3.86% / 4.04%** blind PER.
- **Faster & Lighter on Client CPU (WASM SIMD128).** Loads in **33.4 ms**, renders speech at **21.49× real time** (laughs at **29.30× RT**), and uses just **14.13 MiB** WASM memory after load (`16.38 MiB` after rendering).
- **Smoother Expressive Male Intonation.** Added a symmetric upper-pitch soft-knee (`src/neural.rs`) for the male voice, eliminating expressive falsetto spikes (`231–271 Hz`) and lifting unseen male style naturalness by `+0.11` UTMOS.
- **Web Studio modes.** The v1.6.0 release selected neural speech over HTTP.

### v1.5 & Compact CPU engine notes

- Both neural voices now use the physical renderer's vowel and resonance targets. Adjust tract length, F1–F5 or any of the 16 vowels while keeping pitch and timing independent. The full overlay still fits in 10 MB.
- The current TTSN v4 overlay is 27.2% smaller than the original v1.4.0 file. It retains both speakers, all vocoder layers and the full set of sound effects. The updated engine loads versions 1 through 4.
- The current voices use a refined acoustic decoder. In sentences with one comma, a break between two longer groups of words gets a little more time. Lists, short tags and one-word introductions keep their previous timing.
- Pitch and tempo vary slightly across words and successive sentences. The default seed gives a repeatable reading. Set `variation: 0` to remove this drift. The voice keeps its pitch up through lists, gives low yes/no questions a gentle lift and stresses the changing words in short corrections such as “the **blue** one, not the **red** one.”
- The female neural voice gives flatter phrases more pitch movement and gives stressed vowels slightly more time. On falling phrases the last accent carries into the final vowel. A quiet ending gets up to 2 dB of support before the room effect. Wider pitch glides and rising questions retain their own contours. The standard female preset keeps its 190.5 Hz pitch setting and `expressiveness: 1.17`. Reduce `expressiveness` for a calmer reading.
- Both `...` and `…` mark a hesitation. A short confirmation such as “didn't you?” follows closely after a comma. A choice such as “tea, juice, or coffee?” ends with a falling pitch. Same-speaker style changes preserve sentence breaks in neural scripts. To specify the length of a break yourself, use a tag such as `[pause=350ms]`.
- The pronunciation planner uses nearby words to distinguish “Have you **read** it?” from “Can she **read** it?” and “We're **live**” from “We **live** here.” Custom pronunciations take priority when the context is ambiguous.
- The engine scales sentence breaks with the length of the thought and fits a soft breath inside longer pauses. Set `voice.configure({ breaths: 0, room: 0 })` for quiet pauses and a dry voice. These controls leave word timing intact. Use `pauses` to change the timing and `brightness` to adjust consonant clarity.
- Matrix operations process two outputs over four frames together on WASM SIMD128, x86-64 SSE and AArch64 NEON. The engine reuses temporary buffers between layers and reads the overlay directly from the WASM input buffer.

### Original v1.4 release

- **Optional neural voice and sound effects.** The v1.4 release introduced a FastPitch-ConvNeXt acoustic model, a four-layer PostNet and a quantized Vocos vocoder. That release kept the overlay weights out of the base WASM.
- **Voice-Matched Neural Laughter & Vocal Sound Effects (141 Blueprints).** Embedded inside each full-featured neural overlay (~465 KB for the sound bank) are 141 multi-take, context-seeded, ASR-gated, active-RMS-calibrated vocal sound blueprints across 46 male / 45 female sounds (laughter, chuckles, giggles, guffaws, sighs, gasps, coughs, yawns, throat clears, shushes, reactions). Long repeatable laughs (`[laugh=3s]`) crossfade-stitch multiple takes in Mel space instead of slow-motion stretching, and `[laughing]` weaves a natural trailing chuckle with balanced loudness.
- **Exact Neural Lip-Sync & Audio-Driven SFX Mouth Animation.** Replaced stretched physical frames in neural mode with exact neural token-duration 5 ms frames (`120` samples/frame locked across multi-sentence pauses, `[laughing]` chuckles, and multi-cue scripts — **~18 ms mean word-onset accuracy** vs audio CTC) plus real audio/Mel-driven jaw, lip, and voicing animation on every neural laugh burst.
- **Ultra-Light 185 KB Bark Polish Overlays (`overlays/male.ttso`, `overlays/female.ttso`).** An optional 185 KB client-CPU Bark-band spectral refinement pass for projects that want pure physical vocal-tract speed (~400× RT) with warmer spectral balance (`voice.loadOverlay()` auto-detects `.ttsn` vs `.ttso`, and `voice.setOverlayStrength(0..1)` dials the `.ttso` blend).
- **Physical Vocal-Tract & Studio Upgrades.** Blocked L1-resident velvet room convolution, mirrored branch-free symmetric FIR in the 2-mass vocal-fold simulator (`folds`), silent-path short-circuiting, automatic syntactic phrasing splits for long comma-less clauses (`>= 13` words), coordinated letter *"A"* handling (*"Plan A"*, *"Option A, B, or C"*), pitch-dependent return-phase softening, WASM `simd128` builds, and a 3-mode voice selector in the demo studio (`Vocal tract (DSP)` / `Bark polish (185 KB)` / `Neural voice + SFX (13 MB CPU)`).

### What's New in v1.3

Vocal-tract phase dispersion, open-glottis subglottal coupling, breath-group pitch declination, and sound-by-sound coarticulation bring both voices past **4.05 UTMOS** on blind unseen sentences (3.78 / 3.78 → **3.91 / 3.97** on CMU Arctic, **4.05 / 4.06** on unseen held-out, **3.93 / 3.99** on conversational speech; SQUIM up to **4.25 / 4.75**), while cutting phoneme error rates below human studio recordings (**5.4% / 6.2%** on unseen held-out, **6.5% / 5.4%** on conversational speech) and zero-LM word error down to **7.7% / 9.4%** on conversational speech.

- **Voiced-only phase dispersion and per-gender vocal-tract tone curves.** Four causal all-pass sections (~1 ms round-trip delay of a 14–17.5 cm tract) relax the zero-phase peakiness of the glottal wavetable on the voiced path alone, leaving stop bursts and fricatives crisp at the lips. Each gender now carries its own 10-band voiced tone curve paired with calibrated `F4/F5/F6` laryngeal speaker's formant clusters (3451 / 3941 / 4489 Hz male, 3960 / 5060 Hz female), instead of sharing one curve that notched the male `F3`.
- **Open-glottis subglottal coupling and smooth laryngeal drift.** While the folds are open, the trachea damps the first resonance and couples its own pole-zero pair (`subglottal` 0.28 male, 0.34 female); uncorrelated per-cycle step jitter is removed from the male pulse in favour of smooth physiological flutter and walk, and female closure is firmer (`closure` 0.43).
- **Breath-group pitch declination and lively contour range.** Subglottal pressure drifts gently down across each clause (`decl` 0.38 / 0.40) while phrase-final loudness decay is softened so trailing words stay clear; short comma clauses share their sentence's pitch centre, bringing pitch movement (~3.1 st SD) into line with real studio readers.
- **Rhotic `[ɚ]` offglides, `/ɑr/` vs `/ɑ/`, and post-liquid coarticulation.** Post-vocalic `/r/` (*rare*, *there*, *start*) uses a vocalic `[ɚ]` offglide rather than lip-rounded onset `[ɹʷ]` (which made *rare* and *there* sound like *rever* and *very*); `/ɑr/` (*start*, *large*, *tomorrow*) retracts cleanly away from `[æɹ]` while non-rhotic `/ɑ/` (*pot*, *sock*) keeps a high `F3`; and coda `/l r/` supply proper left-hand formant context to following stops (*helps*, *garbage*).
- **Crisper stop clusters, velar loci, and word junctures.** `/tr/` (*trail*, *train*) gets postalveolar affrication, `/spr/` (*spring*) caps its labial burst below alveolar hiss, utterance-initial `/b d g/` carry light pre-voicing (*Gad*, *Gregson*), pre-velar `/ɪ/` raises before `/ŋ g/` (*raining*, *pink*), and pre-tonic `tə-` (*tomorrow*, *today*) coheres as one word.
- **A truer woman's voice and warmer man's voice.** Her third formants are brought down to a real woman's (they stood 5–15% above hers in every vowel), and the second formants of her front vowels half way down; his voice source rolls off above about 850 Hz to match his reader's balance.
- **"go", "got", "but", "could" and "joy" sound like themselves.** Back-velar `/k g/` bursts sit as a narrow peak just above the vowel's `F2`; `/b p m/` follow the vowel half way instead of gliding up from `/w/`; `/ʊ/` (*could*, *good*) is closer to the readers'; `/ɔɪ/` (*joy*, *voice*, *boy*) holds its rounded start for 40% of the vowel and glides all the way front; and the man's `/iː/` (*keep*, *each*) no longer drifts toward *cape*.
- **Words the dictionary does not know are pronounced properly.** The letter-to-sound rules for the start of a word (7,700 of them, keyed `#.h.i HH`) were being skipped as comments, so an unknown word lost its first sounds. With them, 74% of rare dictionary words come out exactly right instead of 66%, the embedded lexicon shrinks from 21,700 to 16,100 entries for the same 50,000 words, and `tts.wasm` is ~150 KB smaller (~591 KB gzipped).
- **Everyday talk, dates, phone numbers, `creak`, richer `randomVoice()`, and four new voices:** casual contractions and slang (*hiya*, *g'day*, *y'know*, *c'mon*, *outta*, *tryna*, *AI*, *iOS*, *arvo*), drawn-out spellings (*sooo*, *pleeease*), natural times/dates/phone numbers/version strings (`3:30pm`, `17/11/2026`, `+61 412 345 678`, `v1.3.0`), true breathy HNR drop on `breathiness`, a new `creak` vocal-fry control (`[creak=0.9]`), anatomical `TTS.randomVoice()` diversity, and four new presets (`crisp`, `elder`, `soft`, `mellow`).

### What's New in v1.2

Consonants and voices fitted to how two real readers speak, measured sound by sound (`tools/phones.py`): 3.61 / 3.63 → 3.78 / 3.78 predicted naturalness and 8% / 8% → 7% / 7% phoneme error rate.

- **Sharper upper formants**: the second and third resonances of every sound are narrower, more so in the male voice, so the formants stand out of the spectrum as a real voice's do.
- **The "th" of *the*, *that*, *this*** after a pause or a consonant is a soft stop — silent for most of its length, the voice setting in at the release — instead of a buzzing fricative.
- **/z/ really loses its voice** before a pause or another consonant (the rule existed; the voice bar kept buzzing through it), and before voiced consonants too.
- **Dark /l/ before vowels** (*lazy*, *blue*), as American speakers have it, not a clear European one.
- **/u/ after t d n s sh ch j y** (*too*, *do*, *new*, *you*) starts with the tongue still forward and glides back.
- **Less hiss in /v/ and /f/**, and an /h/ between voiced sounds that keeps the voice going (male voice).
- **Default voices**: tract length 17.0 cm (male, was 17.5) and 14.2 cm (female, was 13.9), closer to the readers' formants. The singer voices and presets with their own tract length are unchanged, and sung vowels keep their earlier resonance widths.

### What's New in v1.1

- **Laughter and vocal sounds**: 53 sounds in six groups — laughs, breaths, reactions, voice, mouth, body — as script tags (`[laugh]`, `[sigh]`, `[cough]`, `[hmm]`, `[whistle]` …) or from code (`voice.sound("laugh")`, `voice.playSound()`, `voice.soundWav()`, `TTS.sounds()`), each with a strength, a length, or a set duration (`[laugh=strong]`, `[laugh=3s]`, `{ durationMs: 3000 }`). See [Laughter & Vocal Sounds](#4-laughter--vocal-sounds).
- **Laughing while speaking**: the new `laughter` setting and the `[chuckling]` / `[laughing]` / `[giggling]` deliveries change how the words themselves are said, from a smile in the voice to laughter breaking through them.
- **More natural speech**: pronouns and auxiliaries are no longer accented and dwelt on, the duration model is refitted, /k g/ bursts are compact and loudness is steadier from word to word — 9% / 8% → 8% / 8% phoneme error rate and 3.55 / 3.59 → 3.61 / 3.63 predicted naturalness (see [benchmarks](#how-it-works--benchmarks)).
- **Timings for sounds**: every sound takes its place in `words` and `segments` (`sound: "laugh"`), so captions and lip-sync follow it.
- **Redesigned demo studio**: a sound palette that inserts or auditions any sound, a "Laughing while speaking" slider, and worked examples in the pronunciation trainer.
- **Apache-2.0 licence** (`LICENSE`).

---

## Quick Start: Embed `tts.wasm` Anywhere

### Option 1: Single `.wasm` File Only (Zero `.js` Files!)

Download **`tts.wasm`** from [Releases](https://github.com/f2i-com/tts/releases) and drop it next to any HTML file. Because `tts.wasm` has **zero external imports** and carries its own JavaScript glue internally (`tts_glue_ptr` / `tts_glue_len`), 4 lines load the full `TTS` engine:

```html
<!doctype html>
<button id="say">Speak</button>

<script type="module">
  // Load ONLY tts.wasm — its complete JavaScript `TTS` class lives inside the WASM!
  async function loadTTS(url = "./tts.wasm") {
    const { instance: { exports: w } } = await WebAssembly.instantiateStreaming(fetch(url));
    return Function("wasm", new TextDecoder().decode(
      new Uint8Array(w.memory.buffer, w.tts_glue_ptr(), w.tts_glue_len())
    ))(w);
  }

  const { TTS } = await loadTTS("./tts.wasm");
  const voice = new TTS();

  document.getElementById("say").onclick = () => {
    voice.play("Hello! Everything you hear comes from a single WebAssembly file.");
  };
</script>
```

### Option 2: ES Module Loader (`tts.js` + `tts.wasm`)

If you use a bundler (Vite, Webpack, Rollup) or strict CSP (`script-src 'self'`), import `tts.js`:

```js
import init, { TTS, encodeWav } from "./tts.js";

await init(); // fetches ./tts.wasm (or pass a custom URL / Uint8Array)

const voice = new TTS(); // default male, or new TTS("female")
await voice.play("Hello! It is 3.5 degrees outside.");
```

### Option 3: Node.js / Bun / Deno

```js
import fs from "node:fs";
import { initSync, TTS } from "./pkg/tts.js";

initSync(fs.readFileSync("./pkg/tts.wasm"));

const voice = new TTS("female");
fs.writeFileSync("hello.wav", voice.speakWav("Hello from Node!"));
```

*(Or without `tts.js` in Node: `const { instance: { exports: w } } = await WebAssembly.instantiate(fs.readFileSync("./tts.wasm"));` and unpack `tts_glue_ptr` / `tts_glue_len` identically to Option 1.)*

---

## The website and its speech-to-speech demo

`npm run build` makes the whole of [tts.computer](https://tts.computer/) in `dist/`, and `npm run build:site` makes it again without rebuilding the engine. Upload the folder to any static host, at the root or in a subfolder, and serve it over HTTPS. The page's own sources are in `site/`, and Voice Studio is in `demo/`.

The site includes a [speech-to-speech demo](https://tts.computer/#speech-to-speech). It records a sentence, shows what [STT](https://github.com/f2i-com/stt) heard, and reads the corrected words in one of the thirteen voices. This is transcription followed by synthesis, all in the browser. The first build downloads the pinned STT release and checks it. [How the demo works, how to update STT, and how to test both projects together](speech-demo/README.md).

## Qwen-trained vocal tract

### Compact offline speech

Run `npm run build:compact` with the Rust `wasm32-unknown-unknown` target and Binaryen's `wasm-opt` on your path. Open **`pkg/tract-compact.html`** directly from disk. It includes all eight voice presets, the full pronunciation tables, pitch, speed, tract length, tract detail and WAV export. The build rejects files of 600,000 bytes or more. No model downloads are needed.

The compact build exports only the speech interface. It stores the pronunciation tables in a compressed form and restores them byte for byte on startup. This build measured **597,536 bytes** for the complete HTML file, including all eight voices. The file uses Windows-1252 for binary data. Preserve its bytes if you copy it or serve it over HTTP, and use `Content-Type: text/html; charset=windows-1252`. The separate `pkg/tract-compact.wasm` is the unpacked speech module for use with [renderCompact](tools/compact.mjs).

Run `npm run build:wasm` and `python tests/compact_player.py` to compare compact PCM and exported WAVs with the regular SDK using the same profiles without an overlay. Use the full SDK for scripts, singing or optional models.

### Full controls and optional models

Run `npm run build:tract` and open **`pkg/tract-plus.html`** for the self-contained physical voices. To try the optional model offline, click **Load neural voice…** and choose [neural.ttsn](overlays/neural.ttsn). **Return to vocal tract** restores the physical voice and settings. No files are uploaded.

For more controls, open [Voice Studio](demo/index.html) after building, or run `npm run demo` for the hosted version. Both start on Ryan with **Neural**. Choose **Trained vocal tract** or open [the tract view](https://tts.computer/?model=tract) for the physical voices at 38% overlay strength. Choose **Night train** for an eight-character conversation. **Bypass** turns off the overlay.

The **Long vowels** example makes it easy to compare the sound of “afternoon”, “blue” and “sea”. Turn on **Hear each change** for automatic playback while editing.

| Panel | Controls |
|---|---|
| Essentials | Pitch, tract length, pace, expression, breaths, pauses, volume and room |
| Tract | Equation pulse or simulated folds, whisper, F1–F5, closure, airway, roughness, vibrato and tract detail |
| Tone | Bass, presence, brightness and a ten-band equalizer |
| Sounds | Select a vowel to change its first three formants, duration, pitch, level or onset. Select a consonant for duration, or adjust emphasis on stressed vowels, main accents and phrase endings. |
| Words and API | Teach pronunciations or copy a snippet with the current voice and model settings |

Each character keeps independent edits while the page is open. Use `[ryan]`, `[serena]`, `[cedar]`, `[ivy]`, `[kit]`, `[pippa]`, `[basil]` and `[mara]` in dialogue. Singing uses the physical engine alone. **Save or load a voice** offers a reusable voice JSON file and a **Save setup** option that also remembers the speech model, strength and bypass. The model weights stay in the player. **Download WAV** renders the current text with the current controls.

```js
// With the engine initialized, load only the profile you want.
const profile = await fetch("./profiles/qwen_female.json").then(r => r.json());
const voice = new TTS(profile);
voice.configure({ tractLengthCm: 14.6, pitchHz: 186, folds: true });
const speech = voice.speak("Should we save these for Saturday?");
```

The [male](profiles/qwen_male.json) and [female](profiles/qwen_female.json) profiles contain settings only. The physical renderer generates the sound. Qwen runs only during reference generation. The built-in networks shape vowel movement and filter the vocal tract output. You can add a second, shared speech model to refine the result. For a custom voice, start with the settings in either file and register the edited object with `voice.registerVoice(name, profile)`.

We used `tools/fit_voice.py` on 64 Qwen3-TTS recordings per speaker to estimate the global controls, then tested smaller changes to the physical defaults. The full pitch and tone fit sounded too bright, particularly on the higher voice. We also aligned 1,501 sentences per speaker against physical renders. [The articulation fitter](tools/fit_articulation.py) learns timing, pitch and level changes from 1,201 of those sentences and checks its predictions on the other 300. It uses the same split for both voices.

Each `articulation` row contains four integers in this order — duration change in percent, pitch in cents, level in tenths of a dB, and an onset pitch change in cents that fades through the vowel. Vowels also add any applicable `stress`, `nuclear` and `final` rows for primary stress, the main accented word and the last word of the clause. Consonants use timing only. The combined changes are limited to 12%, 90 cents, 1.8 dB and 90 cents in either direction. Set `articulation: {}` to remove them. These controls apply to the physical speech path.

To fit this part of a profile, put the sentence list in `recordings/lines.json` and matching recordings in `male_000.wav`, `female_000.wav`, etc. in the same directory. Use the returned `male.json` or `female.json` as the profile's `articulation` object.

```sh
cargo build --release --example say --features dev-hooks
python tools/fit_articulation.py recordings target/articulation
```

### Character dialogue and lip sync

Listen to [Night train](demo/audio/Night-train.mp3) or use the [24 kHz WAV](demo/audio/Night-train.wav) with its [animation data](demo/audio/Night-train.json). The same data comes from `speak` and `speakScript`. Register the character profiles used by a script with `voice.registerVoice(name, profile)` first.

```js
// Use elapsed audio time in seconds. For a script, select the rig by segment.
function mouthAt(speech, seconds) {
  const { visemes, visemeFields, visemeRate } = speech;
  const frame = Math.floor(seconds * visemeRate);
  const offset = frame * visemeFields.length;
  if (seconds < 0 || offset >= visemes.length) return null;
  const active = item => item.start <= seconds && seconds < item.end;
  return {
    voice: speech.segments?.find(active)?.voice,
    phone: speech.phones.find(active)?.phone,
    values: Object.fromEntries(visemeFields.map((name, i) => [name, visemes[offset + i]]))
  };
}
```

Each 5 ms frame contains jaw, tongue, lip and velum positions plus energy. Use the continuous positions for animation, including transitions between phonemes. The phone spans also carry IPA and start and end times in seconds. The example contains 119 phones and 2,970 frames over 14.85 seconds. The JSON rounds the positions to five decimal places.

### Shared vocal tract model under 5 MB

All eight characters share [tract.ttso](overlays/tract.ttso) (3,570,832 bytes) and [21 embedded weight files](tools/voice_weights.json) (126,725 bytes). Together these total **3,697,557 bytes**. Including all eight JSON presets brings this to **3,703,648 bytes**. The build also checks that the entire offline player stays below 5,000,000 bytes.

Run `npm run build:tract` and open `pkg/tract-plus.html` to compare voices offline. The complete file is about 4.81 MB including the engine, controls and eight profiles. **Play without overlay** uses the same profile with the built-in controllers, neural pulse and filter. The lighter `pkg/tract.html` is still available.

```js
const profile = await fetch("./profiles/qwen_female.json").then(r => r.json());
const voice = new TTS(profile);
const model = await fetch("./overlays/tract.ttso").then(r => r.arrayBuffer());
voice.loadOverlay(model);
voice.setOverlayStrength(0.38); // Default. Zero bypasses this overlay.
const speech = voice.speak("How was the trip? I heard you had the beach to yourselves.");
```

The physical renderer supplies the waveform. Every 5 ms the network reads the spectrum, phone, pitch, formants, jaw position, voicing and noise. It adjusts the spectral envelope in 48 bands. A [second output](src/polish/excitation.rs) reshapes the first four harmonics and replaces part of the repeating upper harmonics with airflow noise shaped by the current tract resonances. During sustained vowels, the physical source adjusts pitch, pressure and closure together. The resonances and vocal folds follow the learned pitch glide. The pulse source integrates the learned derivative to estimate airflow. Both the pulse and the two-mass simulation now use their respective airflow to vary breath noise, subglottal coupling and the damping of the first two resonances. The overlay shifts energy between the first two harmonics as the voice softens. Word and phone timings stay intact. Pitch, tract length, formants and the built-in `tractDetail` control still work.

Use `speak` or `speakScript` with the pulse source or simulated folds. Whispers, singing, sound effects and incremental `stream` rendering bypass the shared model. Loading it replaces a previously loaded neural voice. Use `clearOverlay()` to return to the current physical profile. Deploy the updated engine alongside TTSO v6. It also reads v1 through v5 overlays.

The [spectral trainer](tools/fit_tract_overlay.py) uses 1,201 aligned Qwen3-TTS readings per voice and reserves 300 per voice. The [excitation trainer](tools/fit_excitation.py) refines the eight convolution blocks using a frozen WavLM speech encoder, then learns pulse controls from paired voiced frames. The browser loads signed 8-bit spectral weights and signed 6-bit pulse weights. Qwen and WavLM run only during data preparation and training.

Use the recording layout described above with mono 24 kHz audio, current profiles and a built WASM package. Training uses NumPy, SciPy, soundfile and PyTorch. The perceptual pass also needs torchaudio, Transformers and `microsoft/wavlm-base-plus-sv`.

```sh
python tools/fit_tract_overlay.py recordings target/overlay --wasm pkg/tts.wasm
python tools/fit_excitation.py recordings target/overlay target/overlay/voice.ttso
```

Use a fresh working directory. Each trainer supports `--refit` to reuse its own cached measurements for unchanged data. The first writes the v2 checkpoint `target/overlay/tract.ttso`. The second writes the shared v4 model `target/overlay/voice.ttso`. Pass `--steps 0` to skip perceptual training. Load the v4 file directly or copy it to `overlays/tract.ttso` and rebuild the demo.

#### Word transitions and vowel tone in compact Serena

Serena keeps voicing through “in the”, shares the hiss in “is still” and softens the release of the final T in “it was”. On either side of a word boundary the tract gradually changes its resonance over 45 ms. Pauses stop the transition. Each vowel also has a different response at its beginning and end, depending on stress.

The [fit](tools/fit_word_joins.py) used 550 paired readings, with neural Serena as the reference for timing and tone and Tract+ as an additional reference on the physical voice's clock. We selected step 320 of a 480-step schedule. The resulting changes to `connected.bin` and the two new tables (`flow.bin`, 2,336 bytes, and `joins.bin`, 162 bytes) run locally. The physical vocal tract generates all the speech without loading either overlay. The controls apply to expressive trained female speech. The filter follows the tract detail setting.

The comparison uses [56 new readings](tests/serena_joins.json), [60 paragraphs](tests/serena_paragraphs.json) and [72 sentences](tests/serena_sentences.json). All 188 were outside this fit. The analysis compares 4,788 uninterrupted word transitions and 1,862 vowels lasting at least 120 ms in both physical builds and 75 ms in the neural reference.

| Mean absolute difference from neural Serena | Previous | Updated |
|---|---:|---:|
| Word duration | 36.2 ms | 34.1 ms |
| Level changes around word boundaries | 5.40 dB | 5.19 dB |
| Spectral shape around word boundaries | 6.49 dB | 6.26 dB |
| Spectral shape of long vowels | 3.24 dB | 3.16 dB |
| Level of long vowels | 3.75 dB | 3.65 dB |

Whisper small made 18 word errors in 5,349 words in each build. Wav2Vec2 errors fell from 300 to 260, though that recognizer also guided training. Two automated naturalness scores went down slightly, UTMOS from 4.13 to 4.09 and SQUIM from 4.90 to 4.85. The acoustic changes are measurable, but listener preference is still open. [Hear the paired readings](demo/audio/Serena-Flow-comparison.mp3).

To repeat the comparison, keep the earlier SDK and its matching profiles. Run each check on the desired prompt file. The first command measures changes across words and the second measures long vowels.

```sh
python tools/check_serena_vowels.py --before before/tts.wasm --before-profiles before/profiles --prompts tests/serena_joins.json --joins
python tools/check_serena_vowels.py --before before/tts.wasm --before-profiles before/profiles --prompts tests/serena_joins.json
```

For a new fit, supply a JSON array of English sentences and the original filter table from the same build as the input SDK. Install the dependencies used by the connected speech trainer. Copy all three output tables together into `src/render/` before rebuilding.

```sh
python tools/fit_word_joins.py prompts.json target/joins --wasm before/tts.wasm --profiles before/profiles --previous before/connected.bin
```

#### Rhythm and sustained pitch in compact Serena

The [rhythm controller](src/render/cadence.rs) changes how long each sound lasts, using its neighbours, syllable stress and position in the sentence. It gives early stressed vowels more time to reach their pitch peak, then shapes pitch at 15%, 50% and 85% through each vowel. Changes blend across voiced sounds and stop at pauses. The controller preserves stop bursts and runs only on trained female speech with articulation and expression enabled. Whisper bypasses it. The new 927-byte table and the revised 4,080-byte vowel table work offline without either overlay.

The [two-pass fit](tools/fit_syllable_rhythm.py) measured 19,475 sounds in 550 paired readings, then adjusted tone and level on 4,086 sustained vowels after retiming. The Serena profile and both optional overlays stayed unchanged.

The [60 new paragraphs](tests/serena_paragraphs.json) were reserved until after tuning. They contain 2,289 words. The comparison used the same 770 long vowels in both builds, each at least 120 ms in both physical readings and 75 ms in the neural reference. Pitch was measured from the audio at eight positions, keeping only positions with a clear pitch in all three readings.

| Mean absolute difference from neural | Previous | Updated |
|---|---:|---:|
| Word duration | 40.4 ms | 36.3 ms |
| Vowel duration | 23.7 ms | 20.1 ms |
| Pitch on long vowels | 1.98 semitones | 1.69 semitones |
| Spectral shape on long vowels | 3.28 dB | 3.18 dB |

Whisper small made five word errors in each version of the paragraph set. UTMOS fell from 4.197 to 4.158 and SQUIM from 4.917 to 4.888. The physical reading still averaged 10.74 seconds per passage against 9.60 seconds for the neural voice. Across the broader 463 readings, including development material, Whisper errors fell from 120 to 109 and Wav2Vec2 errors rose from 463 to 483. These automatic comparisons do not establish listener preference.

After building the SDK, compare the current and saved builds on the same passages with

```sh
python tools/check_serena_vowels.py --before before/tts.wasm --before-profiles before/profiles --prompts tests/serena_paragraphs.json
```

To train on new text, supply a JSON list of sentences and a frozen SDK and profiles from before the rhythm update. Build the plan exporter and fit the timing and pitch table first.

```sh
cargo build --release --features dev-hooks --example conversation
python tools/fit_syllable_rhythm.py prompts.json target/cadence.bin --wasm before/tts.wasm --profiles before/profiles
```

For the second pass, use the new cadence table in a build with the preceding vowel table. Save that build as `retimed/tts.wasm` and keep a copy of the preceding table at `before/vowel.bin`.

```sh
python tools/fit_syllable_rhythm.py prompts.json target/vowel.bin --wasm retimed/tts.wasm --profiles before/profiles --previous-vowels before/vowel.bin
```

#### Connected speech in compact Serena

Serena adjusts the tone at the beginning, middle and end of each sound according to its neighbours within 30 ms. The [existing tract filter](src/render/tract_filter.rs) reads a 3,280-byte table of signed corrections for 41 phones in 16 frequency bands. This applies to trained female speech with articulation settings, expression and tract detail enabled. Whisper bypasses it. Longer vowels also change colour more through the vowel and taper in level toward the following consonant. The speaker profile, pitch plan and word durations stayed fixed.

The [trainer](tools/fit_connected_speech.py) uses an approximation of the changing filter, including the crossfade between successive responses. This follows the approach of training through signal processing in [DDSP](https://github.com/magenta/ddsp) and the treatment of filter transitions in [GOLF](https://www.isca-archive.org/interspeech_2024/yu24b_interspeech.html). It uses phone-aligned neural spectra, timing-matched Tract+ spectra and speech features, and a transcription loss. Only the small table goes into the player. [GlottDNN's pulse windows](https://aalto-speech.github.io/GlottDNN/vocoder_config/) also suggested smoothing the edges of the pulse variation. [VocalTractLab's fricative work](https://www.vocaltractlab.de/publications/birkholz-2014-issp.pdf#page=3) informed the separate treatment of airflow and voicing at quiet /v/ and /ð/ endings.

To fit another table, build the SDK and use a frozen engine and profiles from **before** the connected-speech changes, with the preceding vowel fit in place. Supply a JSON list of English sentences. Training uses PyTorch, torchaudio, Transformers, Wav2Vec2 and WavLM. The two overlay paths default to the local files in `overlays/`.

```sh
python tools/fit_connected_speech.py prompts.json target/connected.bin --wasm before/tts.wasm --profiles before/profiles
```

The local fit used a pool of 550 prompts. The comparison covered 403 different readings outside that pool with both overlays disabled. Of those, 72 longer sentences were reserved until after tuning. The compact player's output matched the 403 evaluated WAVs byte for byte.

| Measure | Previous | Updated |
|---|---:|---:|
| Whisper small word errors across 5,452 words | 138 | 115 |
| Independent phone recognition errors across 18,041 phones | 1,094 | 946 |
| Mean absolute spectral difference from neural, 2,141 long vowels | 3.73 dB | 3.35 dB |
| Median level drop across a vowel (neural 4.75 dB) | 2.05 dB | 3.23 dB |
| UTMOS / SQUIM predictions | 4.082 / 4.817 | 4.175 / 4.774 |

The vowel comparison uses eight positions in each vowel and 21 smoothed frequency bands after level normalization. It includes vowels lasting at least 120 ms in the tract and 75 ms in the reference. The pitch difference stayed close to 2.06 semitones. On the 72 reserved sentences, phone recognition errors fell from 274 to 216 and Whisper errors from six to four in 1,613 words. On the 60 shorter vowel prompts, Whisper errors rose from six to nine. Wav2Vec2 word errors fell from 517 to 349 overall, but the same recognizer contributed to training. These are automatic checks. The two predicted quality scores disagree, so [listen to the comparison](demo/audio/Serena-Connected-comparison.mp3) to judge naturalness.

Run `python tools/check_serena_vowels.py` after building the SDK to repeat the acoustic comparison on the [72 sentences](tests/serena_sentences.json). With the same neural overlay, this produced 569 vowel pairs. Spectral error fell from 3.744 to 3.369 dB and the median level drop rose from 2.006 to 3.126 dB. Pass `--wasm` and `--profiles` to check a saved build. Keep these sentences out of future training data.

#### Sustained vowels in compact Serena

The [physical renderer](src/render/vowel.rs) now adjusts pressure, fold contact, breath noise and resonance over the course of longer vowels. It interpolates between five positions and tapers both ends. A vowel can lead into a closed or quiet sound, another voiced sound, or a nasal consonant. Trained female profiles with articulation settings use the adjustment above 105 ms, reaching full strength at 175 ms. Whisper, zero expression and zero tract detail bypass it. Serena also uses a 4% lower fifth resonance. Word durations and the pitch contour stay as before.

The design draws on [Pink Trombone's glottal controls](https://github.com/asmecher/voxhumana/blob/master/Pink%20Trombone.html), [VocalTractLab's timed gestures](https://vocaltractlab.de/download-vocaltractlab/VTL2.2-Manual.pdf#page=18) and [Praat's KlattGrid](https://www.fon.hum.uva.nl/praat/manual/KlattGrid.html). The existing synthesizer still generates the audio. The compact player includes no recordings or external voice models.

The [trainer](tools/fit_vowel_gesture.py) measured 3,976 aligned vowel pairs from 550 sentences. The packed 4,080 bytes hold 16 vowels × 3 following sound classes × 5 positions × 17 signed corrections. To fit new data, supply a JSON list of training sentences and the physical engine and profiles **before** this adjustment, along with the matching neural teacher. Build `pkg/tts.js` first.

```sh
python tools/fit_vowel_gesture.py prompts.json target/vowel.bin --wasm before/tts.wasm --profiles before/profiles --teacher overlays/neural.ttsn
```

The local evaluation covered 331 distinct readings outside that fit. It used the previous 271 readings plus 60 vowel-focused prompts. Among 1,572 vowels lasting at least 120 ms in the physical voice and 75 ms in the reference, the mean absolute difference in spectral shape fell from **4.15 to 3.73 dB**. This compares 20 smoothed frequency bands at eight positions per vowel after removing overall level. The median drop in level across those positions increased from 1.66 to 2.08 dB. The neural voice dropped 4.70 dB.

The change in overall quality is less clear. UTMOS moved from 4.107 to 4.099 and SQUIM from 4.759 to 4.782. Automatic transcription errors rose from 370 to 374 in 3,839 words. These measurements compare physical voices with overlays off. [Listen to the comparison](demo/audio/Serena-Vowels-comparison.mp3) to judge the sound.

#### Serena clarity comparison

The [Serena preset](profiles/qwen_female.json) now uses a 187 Hz starting pitch, a little more expression, 12% tract detail and a 1% reduction in the third and fourth resonances. It keeps the fitted phone timing and pitch adjustments while removing the extra vowel gain and onset offsets. The female voice now eases into words at certain voiced joins over 14 ms. The planner keeps a distinct “or” after “hour” and at clause starts.

The [frame generator](src/frames.rs) now lets the lips move while the tongue holds a sibilant. Both noise peaks move as the lips round for “Sue” or relax at the end of “goose”. The same gesture drives the lip animation and stops at a pause. This is a small approximation of overlapping [articulatory gestures in VocalTractLab](https://vocaltractlab.de/index.php?page=vocaltractlab-features) and the [effect of lip rounding on fricatives](https://www.lsadc.org/Files/Language/Language%202018/94.4_09Beddor.pdf). The existing resonators still generate the sound.

These local comparisons used the same 154 readings as the phrasing test below plus 117 additional readings. Each row compares the previous physical Serena with the updated one. Tract+ used the same shared overlay at 38% in both runs. WavLM similarity is the cosine between mean speaker embeddings and the optional neural female voice on the same text.

| Mode | Word errors on 1,945 words | Word errors on 1,361 additional words | UTMOS on 271 readings | WavLM similarity on additional readings |
| --- | ---: | ---: | ---: | ---: |
| Physical only | 200 → 189 | 150 → 146 | 4.051 → 4.100 | 0.849 → 0.859 |
| Tract+ | 101 → 95 | 102 → 95 | 4.262 → 4.295 | 0.939 → 0.941 |
| Neural reference | 58 | 34 | 4.343 | 1.000 |

These are automated estimates. The changes were modest and the quality estimators disagreed. SQUIM fell from 4.808 to 4.793 for physical speech and 4.606 to 4.555 for Tract+. Average playback time increased from 3.66 to 3.76 seconds, compared with 3.36 seconds for the neural reference. [Listen to the paired readings](demo/audio/Serena-Clarity-comparison.mp3) to judge the trade-off.

The optional `--clarity` loss in [fit_refiner.py](tools/fit_refiner.py) uses aligned speech features to distinguish different speech sounds within one recording. It requires perceptual training. Trial weights did not consistently improve the results, so this comparison retains the previous trained overlay.

#### Phrasing in longer sentences

The [phrasing fit](tools/fit_phrasing.py) paired 1,249 prompts read by the previous physical Serena and Ryan with the optional neural voices. It used 13,698 words and 437 comma pauses per voice. The 784-byte table in [the physical renderer](src/render/conversation.rs) adjusts vowel and consonant durations separately, the pause at an internal comma, pitch at three points in each word and voiced level. The fold source and vocal tract still generate the audio. The neural model is only needed to train or compare voices.

The effect fades in from seven to twelve words and applies across connected clauses. Short standalone replies keep their earlier phrasing. Flat delivery, whisper and profiles without articulation settings skip this table. The revised Serena and Ryan profiles also change the sound of short lines. Serena has less breath noise and room sound, with a slightly quicker pace. Ryan speaks in a slightly higher register. Both use less of the built-in tract filter with the same shared overlay at 38%.

The comparison below uses 130 CMU Arctic lines of at least ten words and 24 new conversational passages, excluded from this phrasing fit. Timing is the mean absolute difference from the optional neural voice between the first word's start and the last word's end. UTMOS and SQUIM estimate naturalness automatically. Neither measures listener preference.

| 154 readings per voice | Timing gap | UTMOS | SQUIM | Transcription errors in 1,945 words |
| --- | ---: | ---: | ---: | ---: |
| Serena, previous → updated | 407 → 258 ms | 4.158 → 4.256 | 4.549 → 4.621 | 97 → 101 |
| Ryan, previous → updated | 208 → 210 ms | 4.022 → 4.092 | 4.088 → 4.116 | 94 → 103 |

Serena's mean word duration error fell from 46 to 40 ms. The neural female reference scored 4.360 UTMOS and had 58 transcription errors. Recognition on longer readings is still a weakness. On the separate 706 shorter validation clips across all eight presets, errors fell from 134 to 124 in 4,759 words and UTMOS rose from 4.047 to 4.070.

To repeat the fit, use the previous physical engine, profiles and overlay alongside the updated neural model. Pass a JSON array of training prompts, keeping evaluation text in a separate file. The local fit used conversational material, joined clauses and sentences from the first 300 CMU Arctic lines. The exporter uses the same planner cues as the player.

```sh
cargo build --release --features dev-hooks --example conversation
python tools/fit_phrasing.py training.json target/phrasing.bin \
  --wasm previous/tts.wasm --profiles previous/profiles \
  --tract previous/tract.ttso --teacher overlays/neural.ttsn
```

After evaluating the output, install it as `src/render/phrasing.bin` and run `npm run build:tract`. Use the engine from before the phrasing update when collecting examples. The trainer fits the difference still present in those examples.

#### Learning speech timing and tone from the neural voice

The starting point was the physical engine, profiles, pulse texture and shared model from [v1.6.0](https://github.com/f2i-com/tts/tree/5ec32b80518dd862e5a250afff63c87ffde0f25a). The original neural voice provided examples during training. The physical player still generates speech with its own vocal folds and tract.

For 368 sentences we paired Ryan, Serena and two rotating characters with neural readings of the same text. The [preparation tool](tools/prepare_neural_teacher.py) aligns each pair by phoneme and accounts for the 25 ms offset between the two renderers' acoustic transitions. The [refiner](tools/fit_refiner.py) learns how the spectrum and relative strength of harmonics change through a vowel. A separate [164-byte timing table](tools/fit_neural_timing.py) adjusts durations for expressive profiles with articulation settings, including a separate estimate for the last sound. It limits corrections to stops and final consonants. These adjustments happen before the engine computes word, phoneme and lip timings.

On 92 reserved sentences read by Ryan and Serena, the mean absolute difference from the neural reference fell from 30.1 to 26.5 ms per phoneme. The mean absolute duration difference per recording fell from 377 to 310 ms. After alignment and level matching, the mean absolute difference in frequency-band level fell from 7.12 to 6.53 dB.

| Development comparison with v1.6.0 at 38% strength | UTMOS before → after | Transcription errors before → after | Words |
| --- | ---: | ---: | ---: |
| 706 validation clips, eight voices | 3.987 → 4.047 | 136 → 134 | 4,759 |
| 336 multi-sentence clips, eight voices | 4.030 → 4.091 | 71 → 57 | 3,272 |
| 200 longer CMU Arctic readings, Ryan and Serena | 3.996 → 4.064 | 146 → 135 | 2,346 |

The automatic scores disagree on some recordings. On the longer passages, SQUIM improved for Ryan (4.02 → 4.11) and dropped for Serena (4.93 → 4.49). These tests helped select the checkpoint. They measure estimated speech quality and transcription errors. Listener preference is still untested.

To reproduce the fit, put the v1.6.0 WASM, both original overlays and the matching floating-point [cycles-v6.pt checkpoint](#pulse-variation-in-the-eight-voices) in `original/`. The six local prompt lists contain 460 distinct lines in total. Each fifth line is held out. The training inputs and checkpoints are separate from the player.

```sh
python tools/pack_tract.py original/tract.ttso target/transfer/v5.ttso --v5
python tools/prepare_neural_teacher.py target/transfer recordings/cast{53,54,55,56,57,58}/lines.json \
  --wasm original/tts.wasm --tract target/transfer/v5.ttso --teacher original/neural.ttsn
python tools/fit_neural_timing.py target/transfer/pairs target/transfer/refs target/transfer/timing.bin --amount .20
python tools/fit_refiner.py target/transfer/v5.ttso target/transfer/bridge.ttso --rendered target/transfer \
  --pair target/transfer/pairs target/transfer/refs --resume original/cycles-v6.pt \
  --packed --holds --detail --steps 1450 --save 360 830 --batch 14 --seed 6402 --lr .000082 \
  --perceptual 1.12 --preserve 1.85 --style 5.9 --penalty .12 --texture .018 --motion .45 \
  --match-extent --contrast .64 --joins .20 --harmonics .9 --harmonic-motion .48 \
  --critic 1.25 --transitions --mix .51 --calibrate .32 .80 .76 .48 .08
```

The selected files are `target/transfer/bridge.ttso` for `overlays/tract.ttso` and `target/transfer/timing.bin` for `src/render/timing.bin`. Keep the v1.6.0 `src/render/texture.bin`. Run `npm run build:tract` and `python tests/tract_player.py` to check the rebuilt players.

#### Short replies and connected speech

The next two sections document earlier experiments. The current engine retains the short-reply, closure and peak handling changes. The sample scenes use the earlier experimental weights.

In [The Last Biscuit](demo/audio/The-Last-Biscuit-comparison.mp3), listen to Serena's “What?” at 6.4 and 9.7 seconds. A single question word now rises like an echo question. A full “What did he do?” keeps its falling contour. Short replies leave a shorter, quieter breath before the next sentence. The pause grows with the number of syllables spoken since the previous sentence boundary, including words before a comma.

In “like to” and “first time”, the tongue can move to the next consonant while the airway is still closed. The timing model used to stretch the first closure back to a full stop. The [timeline](src/timeline.rs) now shortens that closure without cutting off the following release. Word, phone and mouth timings follow the same change.

The [refiner trainer](tools/fit_refiner.py) can now judge how speech changes into and out of each frame. It measures both changes inside each recording so differences in pace between recordings don't become the training signal. This extra network runs only during training. The physical tract and the existing two refinement stages still produce the audio.

Across the eight presets, the gap after “What?” in Serena's line averaged 426 ms before and 252 ms after. The /k/ in “I like to read” went from 96 to 66 ms. A faster word timing fit was also tested. The player retains the previous word controller, which gave clearer dialogue in the comparison.

The table compares this pass with [the vowel fit](#following-pitch-through-vowels) at 38% overlay strength. Each error count is the sum of substitutions, deletions and insertions from automatic transcription.

| Readings | Words | Errors before → after | UTMOS before → after |
| --- | ---: | ---: | ---: |
| 706 validation clips, eight voices | 4,759 | 131 → 132 | 4.002 → 4.003 |
| 336 multi-sentence clips, eight voices | 3,272 | 67 → 66 | 4.047 → 4.040 |
| 200 longer CMU Arctic readings, Ryan and Serena | 2,346 | 155 → 147 | 4.010 → 4.006 |

These are development comparisons. The recordings include lines used to compare candidates and investigate pronunciation errors. The average automatic naturalness estimate was nearly unchanged, from 4.015 to 4.013. Listener preference has not been measured.

To repeat the refinement, start with the floating-point `target/voice.pt`, `target/tract-v5.ttso` and six sets of v5 renders from [the vowel fit](#following-pitch-through-vowels). The selected checkpoint is `target/transitions.450.ttso`. Keep the full schedule when retraining because it sets the learning rate at each step.

```sh
set --
for n in 53 54 55 56 57 58; do
  set -- "$@" --pair target/data$n recordings/cast$n
done
python tools/fit_refiner.py target/tract-v5.ttso target/transitions.ttso --rendered target "$@" \
  --resume target/voice.pt --packed --holds --detail --steps 1250 --save 450 850 --batch 14 --seed 6301 \
  --lr .000055 --perceptual 1.12 --preserve 1.85 --style 6.8 --penalty .11 --texture .012 \
  --motion .48 --match-extent --contrast .64 --joins .25 --harmonics .93 --critic 1.6 --transitions \
  --mix .51 --calibrate .18 .81 .72 .39 .05
```

The earlier comparison used `target/transitions.450.ttso` in place of `overlays/tract.ttso`.

#### Following pitch through vowels

[Hear The Race Home](demo/audio/The-Race-Home.mp3) or [compare it with the preceding version](demo/audio/The-Race-Home-comparison.mp3).

The [texture trainer](tools/fit_texture.py) now has a `--cycles` option. It follows four periods of the voice at a time, so a pitch glide moves the analysis window with the harmonics. This helps separate the sound of fold closure from airflow noise. The fit used 574,132 voiced frames from 2,799 paired Qwen3-TTS readings across the eight characters. The controller still occupies 4,352 bytes. The physical oscillator and tract generate the waveform. The last v6 refinement pass was fine-tuned on fresh v5 renders, and the output now rounds loud peaks above 0.9.

The comparison with `5ec32b8` used the same profiles at 38% strength. UTMOS estimates naturalness automatically. Word error rates count transcription errors across all words in each set.

| Speech sample | UTMOS before | UTMOS after | Word error before | Word error after |
| --- | ---: | ---: | ---: | ---: |
| 706 validation clips, eight voices | 3.987 | 4.002 | 2.86% | 2.75% |
| 200 longer CMU Arctic readings, Ryan and Serena | 3.996 | 4.010 | 6.22% | 6.61% |

The 706 clips include 120 used to compare candidates. All 706 retained their exact sample counts and word and phone timings. The longer set used 100 different sentences, each spoken twice. Its SQUIM estimate rose from 4.476 to 4.486, while transcription errors rose from 146 to 155 in 2,346 words. The changes are small and listener preference remains untested.

To repeat the fit, use the preceding engine and overlay (commit `5ec32b8`) under `previous/`, its floating-point `cycles-v6.pt` checkpoint from [the preceding training round](#pulse-variation-in-the-eight-voices), and the six local recording sets. The commands below produce candidate weights under `target/`. The recording sets and training checkpoints are separate from the player.

```sh
python tools/pack_tract.py previous/tract.ttso target/tract-v5.ttso --v5
set --
for n in 53 54 55 56 57 58; do
  python tools/prepare_characters.py recordings/cast$n target/full$n previous/tract.ttso --wasm previous/tts.wasm
  set -- "$@" --pair target/full$n recordings/cast$n
done
python tools/fit_texture.py target/texture.bin --cycles --epochs 28 "$@"
set --
for n in 53 54 55 56 57 58; do
  python tools/prepare_characters.py recordings/cast$n target/data$n target/tract-v5.ttso --wasm previous/tts.wasm
  set -- "$@" --pair target/data$n recordings/cast$n
done
python tools/fit_refiner.py target/tract-v5.ttso target/voice.ttso --rendered target "$@" \
  --resume previous/cycles-v6.pt --packed --holds --detail --steps 1350 --batch 14 --seed 6201 \
  --lr .000076 --perceptual .92 --preserve 1.25 --style 6.8 --penalty .095 --texture .016 \
  --motion .48 --match-extent --contrast .64 --joins .14 --harmonics .93 --critic 1.3 \
  --mix .53 --calibrate .34 .83 .84 .51 .07
python tools/fit_refiner.py target/tract-v5.ttso target/tract.ttso --steps 0 --resume target/voice.pt \
  --mix .51 --calibrate .18 .81 .72 .39 .05
```

Install `target/texture.bin` in `src/render/` and `target/tract.ttso` in `overlays/`, then rebuild with `npm run build:tract`.

#### Pulse variation in the eight voices

[Listen to Fireflies](demo/audio/Fireflies.mp3) or [compare the previous and updated voices at matched loudness](demo/audio/Fireflies-comparison.mp3). Each line in the comparison plays twice, previous first. The order is Ryan, Serena, Cedar, Ivy, Kit, Mara, Basil and Pippa.

The [pulse model](src/render/cycles.rs) adds 3,200 bytes to the physical engine. It uses the same articulatory context as the existing glottal source. It predicts a correction to the average pulse and eight amounts of variation for a set of learned waveforms. A repeatable draw at the start of each period varies the excitation and the corresponding air flow. The physical oscillator still sets the period. The extra variation follows the voice's seed and variation controls. It runs with the default detailed pulse source. The optional simulated two-mass folds retain their own vibration.

The [trainer](tools/fit_cycles.py) used 548,808 pairs of voiced frames from the six existing Qwen3-TTS recording sets. It estimated adjacent pulses by inverse filtering and aligning each pair at closure. These are estimates from audio. They do not directly measure the folds. The separate [texture network](tools/fit_texture.py) was retrained on 556,511 paired frames. The last neural overlay pass was also fine-tuned. On vowel interiors it now compares the energy of each pitch period with its neighbours to reduce unwanted changes in loudness.

Across 424 matched held vowels from all eight voices, the average cycle-to-cycle change in the first four relative harmonic levels increased from 0.481 to 0.505 dB. Qwen averaged 0.711 dB. Local shimmer fell from 0.481 to 0.456 dB, compared with 0.392 dB for Qwen. One more vowel fell outside the pitch tracking range for comparison. On the 120 validation clips used for model selection, transcription errors rose from 16 to 18 in 871 words. On 1,060 other Ryan and Serena clips, durations were identical, mean word error went from 3.42% to 3.43%, UTMOS from 4.065 to 4.070 and SQUIM from 4.434 to 4.432. The differences are small. A synthetic edge remains audible.

To repeat the source fit, save the preceding engine and v6 overlay under `previous/`. Use the recordings described in [Vocal texture](#vocal-texture) and leave the matching `fold_context.bin` in place. The following commands write candidate weights under `target/`.

```sh
set --
for n in 53 54 55 56 57 58; do
  python tools/prepare_characters.py recordings/cast$n target/pulse$n previous/tract.ttso --wasm previous/tts.wasm
  set -- "$@" --pair target/pulse$n recordings/cast$n
done
python tools/fit_cycles.py target/cycles.bin --epochs 25 --device cuda "$@"
python tools/fit_texture.py target/texture.bin --epochs 22 --device cuda "$@"
```

Copy the selected files into `src/render/` and run `npm run build:tract`. The source works with the existing v6 overlay. To also repeat the final overlay fit, use the preceding v6 training checkpoint (`target/delivery.pt` below) and its v5 prefix. This fit used an intermediate build of the new pulse generator, so the final engine will produce slightly different training audio.

```sh
python tools/pack_tract.py previous/tract.ttso target/tract-v5.ttso --v5
set --
for n in 53 54 55 56 57 58; do
  python tools/prepare_characters.py recordings/cast$n target/new$n target/tract-v5.ttso --wasm pkg/tts.wasm
  set -- "$@" --pair target/new$n recordings/cast$n
done
python tools/fit_refiner.py target/tract-v5.ttso target/warm.ttso --rendered target "$@" \
  --steps 720 --batch 16 --seed 6133 --lr .000061 --resume target/delivery.pt --perceptual .57 --preserve 2.1 \
  --style 2.8 --penalty .135 --texture .009 --motion .46 --match-extent --contrast .58 --joins .09 --harmonics 1.25 \
  --detail --packed --mix .44 --calibrate .32 .70 .62 .34 .055 --holds --save 180 430 --critic .42
python tools/fit_refiner.py target/tract-v5.ttso target/tone.ttso --rendered target "$@" \
  --steps 750 --batch 16 --seed 6134 --lr .000075 --resume target/delivery.pt --perceptual .75 --preserve 1.8 \
  --style 4.7 --penalty .10 --texture .014 --motion .41 --contrast .55 --joins .10 --harmonics .58 \
  --detail --packed --mix .47 --calibrate .27 .76 .72 .53 .08 --holds --save 210 480 --critic .95
```

Combine the two checkpoints before quantization. Run from the repository root.

```python
from pathlib import Path
import sys
import torch
sys.path.insert(0, "tools")
import fit_refiner as fit

p = Path("target")
a, b = [torch.load(p / name, map_location="cpu", weights_only=True)
        for name in ("tone.pt", "warm.430.pt")]
net = fit.Refiner(fit.DETAIL_DIM)
net.load_state_dict({k: torch.lerp(a[k], b[k], 0.30) for k in a})
torch.save(net.state_dict(), p / "cycles-v6.pt")
blob = fit.export(net, (p / "tract-v5.ttso").read_bytes(), .49, [.29, .775, .82, .45, .07])
(p / "cycles-v6.ttso").write_bytes(blob)
```

Copy `target/cycles-v6.ttso` to `overlays/tract.ttso` and rebuild the offline player.

#### Conversational timing and vowel tone

[Listen to the campfire scene](demo/audio/The-campfire.mp3) or [hear each line before and after the update](demo/audio/Delivery-comparison.mp3). The comparison matches loudness and plays the previous voice first. The order is Ryan, Serena, Cedar, Ivy, Kit, Mara, Basil and Pippa.

The word model learned timing, pitch and level adjustments from 18,470 words in six sets of Qwen3-TTS readings. The physical engine gives brief unstressed vowels a pitch glide and eases deep pitch drops at the ends of statements. The harmonic filter follows the pitch movement of the simulated folds. The last neural pass also learned from a classifier trained to distinguish physical speech from Qwen speech using frozen WavLM features. This classifier runs only during training.

**Timing and compatibility.** Generate fresh phoneme and mouth tracks with the new audio. The browser API is unchanged. Rust callers constructing `Frame` literals should set the new `source_pitch_offset_hz` field to `0.0` for frames without additional fold motion.

On 706 validation clips across the eight voices, mean absolute error in active speech duration fell from 302 to 281 ms. Across 438 statements, the average pitch drop at the end went from 3.43 to 2.70 semitones. Qwen averaged 2.29. On 323 final vowels at least 180 ms long, average pitch movement across the central 50 ms fell from 1.97 to 1.58 semitones, closer to Qwen's 1.49. Overall pitch range narrowed from 10.88 to 10.63 semitones, still short of Qwen's 11.94.

The 120 validation clips from set 58 helped choose the model. Spectral error fell from 4.08 to 3.96 dB, but transcription errors rose from 13 to 16 in 871 words. On a separate 1,060-clip comparison of Ryan and Serena, mean word error fell from 3.68% to 3.42%, SQUIM rose from 4.412 to 4.434 and UTMOS fell from 4.093 to 4.065. These automated measures disagree on quality. Listen for the remaining synthetic tone on held vowels.

To continue training, save the previous engine, shared overlay and matching word weights under `previous/`. Use the recording sets and floating-point checkpoint from the section below. Always pair a controller with recordings made using that controller. This run used an intermediate build with the updated word weights before the final pitch adjustments. Rebuilding with the current engine will give slightly different alignments.

```sh
cargo build --release --features dev-hooks --example conversation
set --
for n in 53 54 55 56 57 58; do
  python tools/prepare_characters.py recordings/cast$n target/words$n previous/tract.ttso --wasm previous/tts.wasm
  set -- "$@" --pair target/words$n recordings/cast$n
done
python tools/fit_conversation.py target/conversation.bin --resume previous/conversation.bin --epochs 24 "$@"
# Install the new controller and rebuild the engine before rendering the next set.
cp target/conversation.bin src/render/conversation.bin
npm run build:wasm
python tools/pack_tract.py previous/tract.ttso target/tract-v5.ttso --v5
set --
for n in 53 54 55 56 57 58; do
  python tools/prepare_characters.py recordings/cast$n target/fit$n target/tract-v5.ttso --wasm pkg/tts.wasm
  set -- "$@" --pair target/fit$n recordings/cast$n
done
python tools/fit_refiner.py target/tract-v5.ttso target/delivery.ttso --rendered target "$@" \
  --steps 800 --batch 18 --seed 6002 --lr .000085 --resume target/tract-v6.pt --perceptual .54 \
  --preserve 2.0 --style 3.4 --penalty .105 --texture .006 --motion .57 --match-extent --contrast .68 \
  --joins .12 --harmonics .41 --detail --packed --mix .52 --calibrate .30 .80 .72 .42 .14 --holds --critic .78
```

Copy the selected overlay to `overlays/tract.ttso` and run `npm run build:tract` to rebuild the offline player.

#### Second neural pass for all eight voices

[Listen to The Piano](demo/audio/The-piano.mp3) or [compare the two versions at matched loudness](demo/audio/Neural-comparison.mp3). Each character reads the same line twice, first with v5 and then with v6. The order is Ryan, Serena, Cedar, Ivy, Kit, Mara, Basil and Pippa.

The new [192-channel refiner](src/polish/refiner.rs) adjusts the level and phase of individual frequencies and the amount of breath noise in 375 Hz bands. It processes the sound after the existing 224-channel refiner and syllable emphasis. Both passes follow the same physical controls. The extra pass adds 1,116,420 bytes. On one desktop CPU in Chromium, synthesis across the eight presets ran at 19.8 times real time, down from 27.4 with v5.

Training used 2,799 Qwen3-TTS readings from sets 53 through 58, aligned to 1,127,690 frames of v5 speech. The [trainer](tools/fit_refiner.py) compares harmonic peaks with the energy between them. It uses a frozen speech encoder to match acoustic changes across recordings while keeping speech features close to the original tract output. The two later rounds simulate the signed 8-bit projections used in the browser.

On 393 sustained vowels, the mean difference between the first and fourth harmonic levels rose from 9.02 to 9.67 dB, compared with 14.49 dB in Qwen. On the 120 validation clips from set 58, the error in the long-term spectrum fell from 4.27 to 4.08 dB and transcription errors fell from 15 to 13 in 871 words. These clips helped choose the model. In a separate 1,060-clip Ryan and Serena comparison, mean word error went from 3.77% to 3.68%, SQUIM from 4.405 to 4.412 and UTMOS from 4.102 to 4.093. Duration stayed identical. These automatic scores do not establish listener preference.

To recover the smaller model, run the first command below. To repeat the fit, use the Qwen recordings described in [Vocal texture](#vocal-texture) and render them again with the extracted v5 file.

```sh
python tools/pack_tract.py overlays/tract.ttso target/tract-v5.ttso --v5
set --
for n in 53 54 55 56 57 58; do
  python tools/prepare_characters.py recordings/cast$n target/paired$n target/tract-v5.ttso --wasm pkg/tts.wasm
  set -- "$@" --pair target/paired$n recordings/cast$n
done
python tools/fit_refiner.py target/tract-v5.ttso target/voice.ttso --rendered target "$@" \
  --steps 2200 --batch 16 --seed 5902 --lr .00027 --perceptual 1.15 --penalty .105 --texture .046 \
  --motion .33 --contrast .62 --joins .08 --harmonics .38 --playback .82 --mix .62 \
  --calibrate .64 .92 .89 .61 .14 --save 220 510 900 1500
python tools/fit_refiner.py target/tract-v5.ttso target/air.ttso --rendered target "$@" \
  --steps 1140 --batch 14 --seed 5912 --lr .00009 --resume target/voice.pt --perceptual .88 --preserve 1.72 --penalty .11 --texture .016 \
  --motion .46 --contrast 1.0 --joins .12 --harmonics 1.34 --detail --packed --mix .58 \
  --calibrate .31 .9 .85 .53 .1 --save 170 430 770
python tools/fit_refiner.py target/tract-v5.ttso target/tract-v6.ttso --rendered target "$@" \
  --steps 700 --batch 20 --seed 5921 --lr .00007 --resume target/air.430.pt --perceptual .55 --preserve 1.65 --style 2.7 --penalty .10 --texture .007 \
  --motion .51 --match-extent --contrast .73 --joins .08 --harmonics .45 --detail --packed --mix .45 \
  --calibrate .24 .71 .64 .46 .1 --holds --save 150 420
```

Copy the resulting `target/tract-v6.ttso` to `overlays/tract.ttso` and run `npm run build:tract`.

#### Neural vocal folds

The [pulse network](src/render/phonation.rs) runs before the physical resonators, including when the overlay is bypassed. For voiced speech it predicts 64 samples of a flow derivative every 5 ms. Its inputs are the eight character controls in [the trainer](tools/fit_glottis.py) and the current relative pitch, level and their changes. The renderer interpolates adjacent predictions at the oscillator phase and keeps control of timing, pitch, closure and jitter. The lower voices use a change from the network's neutral pulse to preserve clarity. The mix fades out above 280 Hz and uses only the band-limited equation pulse from 365 Hz. Select **Simulated folds** to use the two-mass oscillator with the same physical tract. Setting `tractDetail` or expressiveness to zero disables the neural pulse.

The 18,560-byte network uses two 96-unit hidden layers and signed 8-bit row weights. We generated 70 English prompts in each of eight Qwen3-TTS voices and checked the recordings. Of 560 clips, 424 passed for training and 109 passed for validation. All voices use the same split by prompt. The trainer estimates periodic excitation by removing an LPC estimate of the tract from voiced harmonics, aligning on closure and fitting both waveform and harmonic losses. The estimates cannot recover the exact motion of real vocal folds. No teacher audio or Qwen runtime ships in the model.

With local teacher weights and the dependencies listed in [the generation script](tools/qwen_characters.py), rebuild in a fresh directory.

```sh
python tools/qwen_characters.py target/character-refs
python tools/qwen_characters.py target/character-refs --verify
python tools/fit_glottis.py target/character-refs src/render/phonation.bin --device cuda
npm run build:tract
```

The initial packed network scored 0.427 on the held-out pulse loss versus 0.528 for one fixed average pulse. This tests pulse reconstruction. In the complete eight-character player, word recognition made 35 errors in 639 words before and after the change. On a separate 1,060-clip Ryan and Serena comparison, predicted UTMOS rounded to 4.10 in both builds. Mean word error went from 3.74% to 3.76%. Listener preference is still an open question.

#### Continuing the eight-character model

[Listen to the volume-matched comparison](demo/audio/Character-comparison.mp3). Ryan, Serena and Cedar each say a line twice, with the previous version first and the updated version second. Both use the same presets and 38% overlay strength.

We generated another 60 prompts in all eight voices using [the second Qwen3-TTS recipe](tools/qwen_characters_54.json). Of 480 recordings, 376 passed for training and 93 for validation. The two sets together provided 800 training readings. After 28 more epochs on 100,357 voiced windows, validation loss on 24,607 windows fell from 0.4183 to 0.4157 with the packed pulse network. We also continued training the shared v5 refiner on 316,336 aligned frames from these readings. The selected checkpoint is step 450. The first four harmonics now favour the fundamental slightly more during voiced vowels.

The [intonation trainer](tools/fit_intonation.py) measured 799 usable pairs. It learned pitch changes near the beginning and end of statements, questions and exclamations for two vocal registers. The 108-byte table follows the first and last voiced frames, fading out on short replies. Expressiveness controls its strength. Changing `tractDetail` leaves the pitch contour alone. Both the duration and the phoneme plan are preserved.

Across the 93 new validation clips, the mean error between the synthesised and reference spectra in eight frequency bands fell from 4.56 to 4.38 dB. Automated transcription made 11 errors in 637 words, down from 15. On a separate set of 1,060 Ryan and Serena clips, predicted UTMOS rose from 4.100 to 4.110 and mean word error went from 3.76% to 3.72%. These automated comparisons informed model selection. The results vary by voice and do not measure listener preference.

To repeat this continuation, keep the previous engine, overlay and pulse weights in `previous/` and the original floating-point refiner checkpoint in `target/blend43.pt`. The checkpoint is a local training artifact. Use the same profiles throughout.

```sh
python tools/qwen_characters.py recordings/cast53
python tools/qwen_characters.py recordings/cast54 --recipe tools/qwen_characters_54.json
python tools/fit_glottis.py recordings/cast53 target/phonation.bin --extra recordings/cast54 --resume previous/phonation.bin --epochs 28 --device cuda
python tools/pack_tract.py previous/tract.ttso target/v4.ttso --base
for n in 53 54; do
  python tools/prepare_characters.py "recordings/cast$n" "target/aligned$n" target/v4.ttso --wasm previous/tts.wasm
done
python tools/fit_refiner.py target/v4.ttso target/adapt.ttso --resume target/blend43.pt --pair target/aligned53 recordings/cast53 --pair target/aligned54 recordings/cast54 --rendered target --holds --packed --mix .54 --calibrate .13 .91 .63 .31 .20 --steps 970 --seed 5410 --batch 14 --lr .000037 --perceptual .72 --penalty .124 --texture .016 --motion .92 --match-extent --contrast .93 --joins .13 --save 450
```

For the pitch measurements, rebuild the previous engine with the new `phonation.bin` and save it as `target/pulse.wasm`. Keep the previous sentence contours during this step so the trainer measures the entire pitch correction once.

```sh
for n in 53 54; do
  python tools/prepare_characters.py "recordings/cast$n" "target/active$n" target/v4.ttso --wasm target/pulse.wasm
done
python tools/fit_intonation.py target/intonation.bin --pair target/active53 recordings/cast53 --pair target/active54 recordings/cast54
```

Install `target/adapt.450.ttso` as `overlays/tract.ttso`, copy the new `phonation.bin` and `intonation.bin` into `src/render/`, then rebuild with `npm run build:tract`.

#### Motion of the vocal folds on long vowels

Listen to [Moonlight](demo/audio/Moonlight.mp3) or the [volume-matched comparison](demo/audio/Vowel-comparison.mp3). Ryan, Serena, Cedar, Ivy, Kit, Mara, Basil and Pippa speak in that order. In the comparison each line plays twice, with the previous engine and weights first.

The [vibration model](src/render/vibration.rs) adds 7,360 bytes to the shared weights. It starts to act after 110 ms of vowel duration and reaches full strength at 180 ms. It predicts 13 points across each vowel and tapers the changes at both ends. Each point describes pitch, level, four harmonic amplitudes and the phase of the second harmonic relative to the first. The [pulse source](src/render/phonation.rs) uses the character's physical pulse as its phase reference and integrates the changed derivative to update airflow. The simulated folds use the predicted changes in pitch, pressure and firmness.

A 32-unit network predicts the expected changes and the strength of 16 shared patterns of variation. One draw per vowel keeps pitch and pulse shape coordinated across successive cycles and streaming buffers. The existing `variation` control scales this draw. Zero uses only the predicted mean. The same script, settings and `seed` reproduce the same take. Setting `tractDetail` or expressiveness to zero disables this controller. The model estimates acoustic changes from synthesised speech. Qwen recordings cannot tell us the exact motion of human folds.

We recorded [70 additional lines](tools/qwen_characters_55.json) with all eight Qwen3-TTS voices. Of 560 recordings, 429 passed for training and 108 for validation. With the two previous sets, this gave 1,229 training recordings. The pulse network trained for another 40 epochs on 147,827 voiced windows. Its packed validation loss on 37,914 windows fell from 0.4300 to 0.4254. The [vibration trainer](tools/fit_vibration.py) used 2,853 matched vowels, including 1,537 lasting at least 130 ms in the physical voice.

For comparison we found 357 stable vowels at least 130 ms long in both versions of the text, across 226 validation recordings. We measured changes inside the central 80 ms. H1 and H2 are the first two harmonics. The last row measures the first four harmonics relative to the energy in the first eight.

| Mean absolute change | Previous | Updated | Qwen3-TTS |
|---|---:|---:|---:|
| H1 minus H2 over 20 ms (dB) | 1.250 | 1.344 | 1.728 |
| H1 minus H2 over 50 ms (dB) | 2.488 | 2.726 | 3.482 |
| Level over 20 ms (dB) | 0.907 | 0.952 | 1.044 |
| Shape between consecutive cycles (dB) | 0.479 | 0.494 | 0.714 |

The effect was clearest on the 173 vowels that reached the full 180 ms threshold in the physical voice. On those vowels the 50 ms change in H1 minus H2 rose from 2.41 to 2.93 dB, compared with 3.27 dB for Qwen. The remaining 184 vowels changed little on this measure (2.56 to 2.53 dB).

On the 108 new validation recordings, transcription errors went from 32 to 31 in 742 words and predicted UTMOS went from 3.888 to 3.877. Stronger movement improved some acoustic comparisons but sounded uneven. We used these recordings for model selection. Across a separate set of 1,060 Ryan and Serena clips, mean word error was 3.72% before and 3.73% after. UTMOS moved from 4.110 to 4.104 and SQUIM from 4.408 to 4.418. These scores do not establish a listener preference.

To continue training, use the two earlier sets plus the new prompts. Save the starting engine and its matching v5 overlay and pulse model in `previous/`. Fit the vibration controller against the complete player. The refiner itself needs the v4 base as input.

```sh
python tools/qwen_characters.py recordings/cast55 --recipe tools/qwen_characters_55.json
python tools/qwen_characters.py recordings/cast55 --recipe tools/qwen_characters_55.json --verify
python tools/fit_glottis.py recordings/cast53 target/phonation.bin --extra recordings/cast54 --extra recordings/cast55 --resume previous/phonation.bin --epochs 40 --device cuda
for n in 53 54 55; do
  python tools/prepare_characters.py "recordings/cast$n" "target/paired$n" previous/tract.ttso --wasm previous/tts.wasm
done
python tools/fit_vibration.py target/vibration.bin --pair target/paired53 recordings/cast53 --pair target/paired54 recordings/cast54 --pair target/paired55 recordings/cast55
```

Copy the new `phonation.bin` and `vibration.bin` to `src/render/` and rebuild the engine. For the last step we used the earlier local float checkpoint, paired 469,726 frames and selected step 230. The renders for that pass used a stronger prototype of the controller before the final listening adjustments. For a fresh fit, render with the current engine.

```sh
node tools/build_wasm.mjs
python tools/pack_tract.py previous/tract.ttso target/v4.ttso --base
for n in 53 54 55; do
  python tools/prepare_characters.py "recordings/cast$n" "target/active$n" target/v4.ttso --wasm pkg/tts.wasm
done
python tools/fit_refiner.py target/v4.ttso target/renew.ttso --resume target/adapt.450.pt --pair target/active53 recordings/cast53 --pair target/active54 recordings/cast54 --pair target/active55 recordings/cast55 --rendered target --holds --packed --mix .54 --calibrate .13 .91 .63 .31 .20 --steps 1050 --batch 14 --seed 5507 --lr .000041 --perceptual .85 --penalty .143 --texture .023 --motion .82 --match-extent --contrast .86 --joins .16 --save 230 490 780
```

Compare the saved checkpoints, install the selected file as `overlays/tract.ttso`, then run `npm run build:tract`.

#### Neural excitation across neighbouring sounds

Listen to [Last ferry](demo/audio/Last-ferry.mp3) or the [volume-matched comparison](demo/audio/Excitation-comparison.mp3). The comparison plays the previous version first and the new version second for Ryan, Serena, Cedar, Ivy, Kit, Mara, Basil and Pippa, in that order.

The [new network](src/render/fold_context.rs) reads the voice controls, phone, stress, timing and five frames of pitch, formants, voicing, noise and jaw position spanning 80 ms on either side. Every 5 ms of voiced vowels and sonorants it predicts a 64-point pulse derivative and 16 corrections. The physical source uses them to adjust the first eight harmonics, vocal effort, closure sharpness and the air escaping between the folds. The effect tapers at phone boundaries. Pitch and phase still come from the oscillator. The two-mass simulation and whispers bypass this network.

All eight characters share the same 57,984 bytes of signed 8-bit weights, row scales and biases. The three hidden layers each have 128 units. The engine keeps two successive pulses for interpolation. Incremental speech can use this source even when the optional v5 overlay is bypassed. No teacher audio goes to the browser.

We generated [80 new lines](tools/qwen_characters_56.json) per character with Qwen3-TTS. Of 640 clips, 491 passed the training checks and 127 passed validation checks. The [trainer](tools/fit_fold_context.py) used 338,177 voiced frames from 1,718 usable clips across all four sets. It gave extra weight to 112,789 frames from vowels lasting at least 130 ms and learned how the spectrum changes over 5 and 25 ms. We selected a 12-epoch run. The validation recordings informed checkpoint and blend selection.

Of 512 matched validation vowels, 508 remained trackable in the new output. The table covers the 247 lasting at least 180 ms in synthesis. Contrast measures the level of harmonics relative to the energy between them. Movement measures the mean absolute change in that contrast over 50 ms.

| On long vowels, in dB | Previous | Updated | Qwen3-TTS |
| --- | ---: | ---: | ---: |
| Contrast from 1.5 to 8 kHz | 7.80 | 8.82 | 11.09 |
| Contrast from 3.5 to 5.5 kHz | 3.15 | 4.28 | 8.01 |
| Movement from 3.5 to 5.5 kHz | 3.92 | 4.62 | 5.72 |
| Contrast from 5.5 to 8 kHz | 0.09 | 0.15 | 3.44 |

On the 127 new validation clips, automated transcription errors fell from 24 to 21 across 872 words. UTMOS rose from 4.027 to 4.042. Across a separate 1,060 Ryan and Serena clips, mean word error rose from 3.73% to 3.83%, UTMOS rose from 4.104 to 4.111 and SQUIM fell from 4.418 to 4.409. These results show changes in vowel acoustics with mixed evidence for overall quality. Listener preference remains untested.

To retrain, keep the preceding engine and full v5 overlay in `previous/`. Use the three recording sets above plus the new recipe. Render every set with the same starting engine and profiles.

```sh
python tools/qwen_characters.py recordings/cast56 --recipe tools/qwen_characters_56.json
python tools/qwen_characters.py recordings/cast56 --recipe tools/qwen_characters_56.json --verify
for n in 53 54 55 56; do
  python tools/prepare_characters.py recordings/cast$n target/paired$n previous/tract.ttso --wasm previous/tts.wasm
done
python tools/fit_fold_context.py target/fold_context.bin --pair target/paired53 recordings/cast53 --pair target/paired54 recordings/cast54 --pair target/paired55 recordings/cast55 --pair target/paired56 recordings/cast56 --epochs 12 --device cuda
```

Copy `target/fold_context.bin` to `src/render/` and run `npm run build:tract`. The v5 overlay stays unchanged.

#### Conversational rhythm and expression

Open Voice Studio in script mode and select **The puppy** to hear all eight characters. Listen to [the tagged scene](demo/audio/The-puppy.mp3) or the [volume-matched comparison](demo/audio/Rhythm-comparison.mp3). The comparison uses the same untagged text and voice settings for both engines, previous first and updated second. The order is Ryan, Serena, Kit, Ivy, Mara, Cedar, Basil and Pippa.

Ordinary text uses [a shared word-level controller](src/render/conversation.rs). It reads neighbouring words, punctuation, syllables, stress, phrase position and delivery settings. It adjusts word durations and comma pauses before rasterization, then shapes the pitch and level at three points in each word. It also learns pitch range, movement over 50 ms, tempo and final pitch. The two physical sound sources use this timing. Setting expressiveness to zero or whispering bypasses the controller. Manual script pauses keep their specified duration. Re-render lip sync with the new audio because the word times change. Rust callers constructing a `Timeline` directly can set `word_contours` to an empty vector for an unmodified contour.

The [style fit](tools/fit_expression.py) pools the eight characters after normalizing each speaker. The ten tags adjust pitch, expressiveness, speed and pause length relative to the selected voice. They work with the built-in speakers and registered profiles. For example, try the same sentence with two different directions.

```js
voice.speakScript(`[female, hesitant] Oh, I thought it was you.
[female, delighted] Oh, I thought it was you!`);
```

The [new recipe](tools/qwen_characters_57.json) includes ten lines for each of ten directions. Of 800 local Qwen3-TTS readings, 591 passed the training checks and 149 passed validation. The [rhythm trainer](tools/fit_conversation.py) used 15,172 words from 2,309 usable recordings across five sets. Two hidden layers of 40 and 24 units produce 12 outputs per word. The network uses 4,096 bytes including row scales and biases. The ten style presets use 40 more bytes. The physical source and v5 overlay weights stay unchanged.

On 586 validation clips across all five sets, mean absolute error against Qwen fell from 328 to 309 ms for the span of audible speech and from 3.62 to 3.30 semitones for pitch range. The average longest gap on the 50 readings with internal breaks moved from 109 to 247 ms, compared with 268 ms in the reference. Across 114 yes/no questions the ending rose by 3.92 semitones, up from 3.31, against 3.86 in Qwen. The validation results helped select the blend. Each direction has just two validation prompts, so comparisons by emotion are preliminary.

These comparisons use automatic delivery without explicit tags. On the 149 new readings transcription errors fell from 10 to 8 across 998 words, while UTMOS fell from 4.003 to 3.976. On a separate 1,060 Ryan and Serena readings mean word error moved from 3.83% to 3.74%, UTMOS from 4.111 to 4.102 and SQUIM stayed near 4.409. Listener preference remains untested.

Use the four earlier reference sets and the v5 player from before the conversational update. Re-render all sets to include word timings. The exporter uses the same Rust planner as inference.

```sh
python tools/qwen_characters.py recordings/cast57 --recipe tools/qwen_characters_57.json
python tools/qwen_characters.py recordings/cast57 --recipe tools/qwen_characters_57.json --verify
cargo build --release --features dev-hooks --example conversation
for n in 53 54 55 56 57; do
  python tools/prepare_characters.py recordings/cast$n target/paired$n previous/tract.ttso --wasm previous/tts.wasm
done
python tools/fit_conversation.py target/conversation.bin --pair target/paired53 recordings/cast53 --pair target/paired54 recordings/cast54 --pair target/paired55 recordings/cast55 --pair target/paired56 recordings/cast56 --pair target/paired57 recordings/cast57
python tools/fit_expression.py target/paired57 recordings/cast57 target/expression.bin
```

Copy `conversation.bin` and `expression.bin` to `src/render/` and run `npm run build:tract`.

#### Vocal texture

[Listen to the eight voices in Lighthouse](demo/audio/Lighthouse.mp3) or [compare the previous and updated voices](demo/audio/Texture-comparison.mp3). In the comparison, each character reads one line twice at matched loudness, previous version first. The order is Ryan, Serena, Cedar, Ivy, Kit, Mara, Basil and Pippa.

The [texture controller](tools/fit_texture.py) learns how the rendered speech differs from Qwen at the first four harmonics, at higher harmonic peaks and in the gaps between them. It uses the character settings, vowel, pitch and nearby articulation to adjust the fold pulse and air independently. Two short pressure waves follow each fold closure. Their timing follows the actual pitch and jitter, and their width follows the upper tract resonance. The v5 overlay preserves more periodic energy in vowels.

The [recording prompts](tools/qwen_characters_58.json) produced 640 local Qwen3-TTS readings. Of those, 488 passed training checks and 120 passed validation checks. Across six sets, the fit used 546,398 voiced frames from 2,797 readings. The loss gave extra weight to 183,334 frames in vowels lasting at least 130 ms. Two hidden layers of 32 and 24 units predict ten corrections. The quantized weights, scales and biases occupy 4,352 bytes. The eight voices still share one unchanged v5 overlay file.

On 392 matched vowels lasting at least 180 ms, the mean contrast between harmonic peaks and the surrounding noise moved closer to Qwen in all three bands. These validation recordings helped select the blend.

| Frequency range | Previous | Updated | Qwen |
| --- | ---: | ---: | ---: |
| 1.5–3.5 kHz | 11.11 dB | 12.11 dB | 13.77 dB |
| 3.5–5.5 kHz | 4.41 dB | 4.66 dB | 8.30 dB |
| 5.5–8 kHz | 0.17 dB | 0.53 dB | 3.63 dB |

Cycle-to-cycle variation in the lower harmonics remained below the reference. Across the 120 new validation clips, both versions had 15 transcription errors in 871 words and scored 4.049 on UTMOS. On a separate 1,060 Ryan and Serena readings, mean word error moved from 3.74% to 3.77%, SQUIM from 4.409 to 4.405 and UTMOS stayed at 4.102. These are acoustic measurements and automated estimates. Listener preference is untested.

To reproduce the fit, use sets 53 through 57 from the earlier rounds and the v5 player from just before this texture update. Pair all six sets again so that the correction targets include the previous conversation and expression controls.

```sh
python tools/qwen_characters.py recordings/cast58 --recipe tools/qwen_characters_58.json
python tools/qwen_characters.py recordings/cast58 --recipe tools/qwen_characters_58.json --verify
for n in 53 54 55 56 57 58; do
  python tools/prepare_characters.py recordings/cast$n target/paired$n previous/tract.ttso --wasm previous/tts.wasm
done
python tools/fit_texture.py target/texture.bin --device cuda \
  --pair target/paired53 recordings/cast53 --pair target/paired54 recordings/cast54 \
  --pair target/paired55 recordings/cast55 --pair target/paired56 recordings/cast56 \
  --pair target/paired57 recordings/cast57 --pair target/paired58 recordings/cast58
```

Copy `texture.bin` to `src/render/` and run `npm run build:tract`. Qwen and the training recordings stay off the client.

#### Sustained vowels

The [vowel controller](src/render/sustain.rs) uses duration, stress, pitch, voicing and formant movement. Its effect grows between 85 and 165 ms and tapers off at both ends of the vowel. The controller adjusts the drive to the pulse generator or simulated vocal folds. The pitch and formant control values reported to the client stay unchanged. Both the offline and streaming physical voices use this controller when tract detail is enabled.

The [sustain trainer](tools/fit_sustain.py) continues from the shared v3 model. It uses a second set of 120 Qwen3-TTS readings per voice with different sentences from the first set. Every fifth sentence stays out of training for both voices. The fit includes 96 new training pairs, 2,000 perceptual updates with half of each batch centred on longer vowels, then 30 epochs of pulse training. Use the same baseline WASM and profile versions as the original fit.

```sh
python tools/fit_sustain.py recordings target/overlay vowel-recordings target/sustain --source target/overlay/voice.ttso --wasm pkg/tts.wasm
```

Copy `target/sustain/sustain.bin` to `src/render/sustain.bin` and `target/sustain/voice.ttso` to `overlays/tract.ttso`, then run `npm run build:tract`. Use `--refit` to reuse existing measurements with unchanged data.

Before the connected speech fit, we evaluated the vowel controller at 38% strength with the default pulse source. There were 807 paired vowels lasting at least 130 ms in both the engine and the Qwen reference. We counted a centre as nearly flat if pitch varied by less than 0.25 semitones in its middle 50 ms. The comparison is against the previous shared v3 model.

| Voice | Matched vowels | Previous | Updated | Qwen reference |
|---|---:|---:|---:|---:|
| Ryan | 315 | 21.9% | 11.4% | 9.8% |
| Serena | 492 | 23.6% | 14.0% | 10.4% |

#### Connected speech

The [connected speech trainer](tools/fit_connected.py) resumes both parts of a v3 or v4 model from their quantized weights. When given v5 it extracts the base and exports v4. Render new training inputs and refit the additional network after changing the base. It fits the spectral envelope and vocal pulses together at the default 38% strength. It compares 100 ms regions of speech at corresponding points in the Qwen reading, using the same time alignment as the spectral fit. The renderer also eases short level dips over a 25 ms radius and restores some upper harmonics in vowels, nasals and approximants. This adds no learned weights.

The connected speech pass added 225 Qwen3-TTS dialogue lines per voice, including questions and contractions. Every fifth line was reserved for evaluation across all three sets. That left 1,477 training clips per voice (1,201 general, 96 sustained and 180 conversational). Prepare the clips with the vowel controller already built into the engine. Use a separate working directory for each set.

```sh
python tools/fit_connected.py prepare target/connected/general recordings
python tools/fit_connected.py prepare target/connected/vowels vowel-recordings
python tools/fit_connected.py prepare target/connected/dialogue dialogue-recordings
python tools/fit_connected.py train target/sustain/voice.ttso target/connected/voice.ttso --pair target/connected/general recordings --pair target/connected/vowels vowel-recordings --pair target/connected/dialogue dialogue-recordings --steps 2400
```

To continue from the distributed model, use `overlays/tract.ttso` as the input to `train`. Keep the output separate until evaluated. Reuse prepared data only with unchanged recordings, physical renderer and profiles. To update the offline player, copy the new model to `overlays/tract.ttso` and run `npm run build:tract`.

At 38%, the largest 5 ms level change near vowel and obstruent boundaries moved closer to the Qwen readings. The mean fell from 7.46 to 6.95 dB for Ryan (Qwen 6.71) and from 7.53 to 6.91 dB for Serena (Qwen 7.07). Both the pulse and simulated fold renders kept identical word and phone timings across 600 matched readings each.

| Automated check | Previous | Connected speech |
|---|---:|---:|
| UTMOS on 1,060 readings | 4.148 | 4.181 |
| SQUIM on the same readings | 4.371 | 4.355 |
| Mean utterance word error on the same readings | 5.18% | 4.31% |
| Word error on 90 separate dialogue prompts read by both voices | 4.88% | 3.37% |

The quality estimates disagree slightly. Listening comparisons are still needed to judge naturalness. Local Node WASM playback rendered about 52 times faster than real time.

#### Vowel tone and airflow

The vowel tone checkpoint continues from the connected speech checkpoint. The [voiced loss](tools/voiced_loss.py) estimates the pitch of each recording independently in 44 ms windows. It compares the first three harmonics, the balance of energy across frequency bands and the amount of repetition from one cycle to the next. It scores vowels with a low first formant separately to capture the tone of “ee” and “oo”. The training simulation includes pulse effort, breath variation and small timing shifts. Playback uses the actual first formant to adjust the low harmonics and concentrates extra airflow in the middle frequencies of voiced vowels.

We added 140 Qwen3-TTS phrases per voice. Every fifth phrase was held back, leaving 112 new training clips and 1,589 total training clips per voice. Run the three preparation commands above and prepare the fourth set in the same format. The following pass starts from the previous v3 checkpoint, runs 1,600 updates and keeps half the weight change. Both endpoints use the browser quantization format. The exported model still contains just one set of weights.

```sh
python tools/fit_connected.py prepare target/connected/tone tone-recordings
python tools/fit_connected.py train target/connected/voice.ttso target/connected/tone.ttso --pair target/connected/general recordings --pair target/connected/vowels vowel-recordings --pair target/connected/dialogue dialogue-recordings --pair target/connected/tone tone-recordings --steps 1600 --seed 3933 --phonation 0.32 --update 0.5
```

To continue training the current voice, start from `overlays/tract.ttso` and use a separate output file. The offline training renderer approximates the pulse controls. Final playback gains were calibrated separately on training phrases.

At 38% strength the middle frequencies of held vowels became less periodic. This table shows mean autocorrelation at one pitch period in the 1.9–3.5 kHz band. The same 807 vowels lasted at least 130 ms in both readings.

| Voice | Connected speech | Current | Qwen reference |
|---|---:|---:|---:|
| Ryan | 0.543 | 0.504 | 0.451 |
| Serena | 0.671 | 0.651 | 0.629 |

Across 1,060 readings, UTMOS went from 4.181 to 4.192, SQUIM from 4.355 to 4.381 and mean utterance word error from 4.31% to 4.15%. Phoneme error rose from 4.38% to 4.48%. On 180 independent readings SQUIM improved from 4.299 to 4.348 and word error stayed near 6.6%. The smaller 56-reading Qwen holdout had mixed results, with mean word error rising from 2.33% to 3.10%. These are automated checks. The offline player supports listening at different strengths with the same voice controls.

#### Syllable transitions and phrase endings

The [syllable controller](src/render/delivery.rs) uses each vowel and its two neighbours to predict changes in pitch, driving pressure and vocal fold closure. This helps shape short vowels as well as sustained sounds. The renderer smooths the changes over 5 ms frames, stops smoothing at silence and preserves word and phone times. The overlay now applies less correction to individual harmonics and lets more airflow through in the middle frequencies of vowels.

Both voices share one new 1,408-byte network. The filter stores four signed six-bit weights in three bytes and decodes them once when first used. This saves 1,536 bytes. The two controllers still use signed eight-bit weights.

The training set grew by 150 Qwen3-TTS sentences per voice. Reserving every fifth sentence left 120 new examples and 1,709 training recordings per voice across five sets. The [controller trainer](tools/fit_delivery.py) used 24,388 aligned vowels. It removes the median pitch and level differences within each utterance so the user can still control the voice.

To fit a replacement controller, prepare all five sets with `fit_connected.py prepare` using the same reference layout as above. Use a baseline build with the previous sustain controller and without the syllable correction when measuring the residuals. The following example uses the four directories above and a fifth set in `phrase-recordings`.

```sh
python tools/fit_connected.py prepare target/connected/phrases phrase-recordings
python tools/fit_delivery.py target/connected/delivery.bin --pair target/connected/general recordings --pair target/connected/vowels vowel-recordings --pair target/connected/dialogue dialogue-recordings --pair target/connected/tone tone-recordings --pair target/connected/phrases phrase-recordings
```

Copy the fitted file to `src/render/delivery.bin`, rebuild the engine and repeat preparation with that build before training the overlay. For the shipped overlay we ran 1,400 updates from the vowel tone checkpoint, kept 45% of the weight change and calibrated the playback gains separately. For another pass from the current model, use a separate output file.

```sh
python tools/fit_connected.py train overlays/tract.ttso target/connected/next.ttso --pair target/connected/general recordings --pair target/connected/vowels vowel-recordings --pair target/connected/dialogue dialogue-recordings --pair target/connected/tone tone-recordings --pair target/connected/phrases phrase-recordings --steps 1400 --seed 4028 --phonation 0.15 --update 0.45
```

At 38% strength, both voices followed the reference pitch changes between stressed and unstressed vowels more closely. The measured end-of-statement volume drop also moved towards the reference. Timing and phone labels stayed identical on 600 paired readings in each vocal fold mode.

| Measurement | Previous | Updated | Qwen3-TTS |
|---|---:|---:|---:|
| Ryan, mean pitch step between vowels of different stress (absolute semitones) | 4.17 | 3.93 | 3.44 |
| Serena, same measure | 3.49 | 3.31 | 2.43 |
| Ryan, 1.9–3.5 kHz autocorrelation on 315 held vowels | 0.504 | 0.448 | 0.451 |
| Serena, same measure on 492 held vowels | 0.651 | 0.650 | 0.629 |

The change in periodicity was mostly in Ryan's voice. These measures do not establish an overall listening preference. On 1,060 readings, mean word error went from 4.15% to 4.00%, UTMOS from 4.192 to 4.185 and SQUIM from 4.381 to 4.364. Word error rose from 5.58% to 6.28% on 180 independent readings and from 2.85% to 3.47% on the 60 new held-out readings.

#### Movement during sustained vowels

A further 120 Qwen3-TTS lines per speaker brought the total to 1,805 training utterances per voice. We used 96 new lines for fitting and kept 24 for evaluation. The [sustain trainer](tools/fit_vowel_motion.py) resumed the existing 880-byte network and used 8,838 reliable vowels. It compares pitch, level and the balance of the first two harmonics at 11 points through each vowel. It also matches the amount of movement across vowels grouped by speaker, stress and sentence position. This helps keep rising and falling examples from averaging into a flat pitch. After fitting, the trainer exports the new input weights and their scales. Keeping the previous biases and output projection gave a gentler response. Use `--all-layers` to compare a full update.

The [formant fit](tools/fit_vowel_glide.py) used 11,214 monophthongs to estimate how the first three resonance regions move. Each voice stores two signed bytes per resonance for each of 11 vowels. The renderer limits the shift to 8.5% of each configured formant and leaves the first and last frames unchanged. Diphthongs keep their existing formant paths. Both physical sources use the correction, with no change to the public frame data.

To fit from the preceding checkpoint, prepare the six sets with the engine containing the starting sustain weights. Each reference directory has the layout described above. These commands use a POSIX shell. Keep the starting WASM for future comparisons.

```sh
set --
for name in general vowels dialogue tone phrases holds; do
  python tools/fit_connected.py prepare "target/held/$name" "recordings/$name" --wasm pkg/tts.wasm
  set -- "$@" --pair "target/held/$name" "recordings/$name"
done
python tools/fit_vowel_motion.py src/render/sustain.bin target/held/sustain.bin "$@" --movement 0.27
set --
for name in general vowels dialogue tone phrases holds; do
  set -- "$@" --dataset "target/held/$name" "recordings/$name"
done
python tools/fit_vowel_glide.py "$@" --output target/held/glide.bin
```

The formant table describes a correction to the starting engine. Use a build with the glide disabled when replacing the table. Copy both fitted files to `src/render/`, run `npm run build:wasm`, then repeat preparation with the rebuilt engine before continuing the shared overlay. Half of each batch centres on vowels at least 130 ms long. The additional loss measures changes over 40 ms within a vowel. The playback gains were calibrated separately.

```sh
set --
for name in general vowels dialogue tone phrases holds; do
  python tools/fit_connected.py prepare "target/refit/$name" "recordings/$name"
  set -- "$@" --pair "target/refit/$name" "recordings/$name"
done
python tools/fit_connected.py train overlays/tract.ttso target/refit/next.ttso "$@" --holds --phonation 0.28 --steps 1450 --seed 4118 --update 0.47
```

We compared 807 paired vowels lasting at least 130 ms in both recordings. Pitch range is measured over the central 50 ms. For the separate tone measurement we used 440 held monophthongs with clear pitch tracks. We compared the spectral envelope from 180 to 3,600 Hz at 25% and 75% of the vowel and measured the standard deviation of the difference across frequencies.

| Measurement | Previous | Updated | Qwen3-TTS |
|---|---:|---:|---:|
| Ryan, mean pitch range in semitones | 0.69 | 0.77 | 1.38 |
| Serena, mean pitch range in semitones | 0.96 | 1.01 | 1.30 |
| Ryan, median change in tone in dB | 2.18 | 2.45 | 4.23 |
| Serena, median change in tone in dB | 2.73 | 3.30 | 4.82 |

Word and phone times were unchanged for 600 paired readings in each physical mode. At 38% strength the larger 1,060-reading set showed little overall change. UTMOS moved from 4.185 to 4.189, SQUIM stayed near 4.364 and mean word error increased from 4.00% to 4.05%. Word error on a separate 180-reading set fell from 6.28% to 5.90%. The 48 new held-out readings went from 3.03% to 2.73%. These checks measure specific acoustic and recognition effects. Listening is still needed to judge naturalness.

### Tone during longer vowels

The next pass added 100 Qwen3-TTS sentences per speaker. We used 80 for training and reserved every fifth line for evaluation, bringing the training set to 1,885 recordings per voice. Ryan and Serena still share one 992,280-byte overlay. The four small tables and controllers in the physical renderer brought total model data to 999,956 bytes at this stage.

The [voicing loss](tools/voiced_loss.py) compares both the direction and the size of changes over 40 ms. The training renderer estimates the motion of three frequency bands relative to the lower harmonics. It uses a 25 ms triangular average and measures deviations from the middle 60% of each vowel. Training uses phone boundaries within the crop. Playback also separates adjacent words that end and begin with the same vowel.

At playback, [the pulse correction](src/polish/excitation.rs) follows these changes in the tract signal and softens upper harmonics toward the release. The effect fades in for vowels longer than 85 ms and reaches full strength at 165 ms. Diphthongs get less correction because the tongue is already moving. Higher pitches get less pulse shaping to preserve the first resonance. With tract detail enabled, the [physical source](src/render.rs) concentrates more of the high-frequency breath near peak airflow and keeps a little leakage between pulses.

To repeat the continuation, start with the previous model and its matching engine. Use the earlier six recording sets and the new set under `recordings/longer`. The training renderer uses fixed pulse gains. We calibrated the playback gains separately after fitting.

```sh
set --
for name in general vowels dialogue tone phrases holds longer; do
  python tools/fit_connected.py prepare "target/vowels/$name" "recordings/$name"
  set -- "$@" --pair "target/vowels/$name" "recordings/$name"
done
python tools/fit_connected.py train overlays/tract.ttso target/vowels/next.ttso "$@" --holds --phonation 0.32 --steps 1700 --seed 4261 --update 0.54
```

For each held monophthong we measured the change over 40 ms near its centre. The tone measurement compares the level in the 1.9–3.5 kHz band with the level below 900 Hz. The table gives the median absolute change in dB across 191 Ryan vowels and 249 Serena vowels. Both readings of each vowel lasted at least 130 ms.

| Measurement | Previous | Updated | Qwen3-TTS |
|---|---:|---:|---:|
| Ryan, change in tone | 1.37 | 1.58 | 2.06 |
| Serena, change in tone | 1.44 | 2.09 | 2.97 |
| Ryan, change in overall level | 0.89 | 1.02 | 1.47 |
| Serena, change in overall level | 0.97 | 1.13 | 1.65 |

The typical change in tone came closer to Qwen for both speakers. Some differences remain. For example, Ryan’s pitch range in the central 50 ms of longer vowels fell from 0.77 to 0.74 semitones against a reference of 1.38. Word and phone timings matched the previous version across all 600 readings in each physical mode.

At 38% model strength, mean word error on 1,060 readings moved from 4.05% to 3.99%. UTMOS rose from 4.189 to 4.197 and SQUIM fell from 4.364 to 4.351. The new 40 reserved readings had a lower mean word error (4.39% to 3.66%), while a separate set of 180 readings had a slight increase (5.90% to 6.08%). These automated checks give mixed results for overall quality. Listen to both versions at the same volume to judge the difference.

### Pitch movement and harmonic phase

We added 90 Qwen3-TTS sentences per speaker. We reserved every fifth sentence, bringing the training set to 1,957 utterances per speaker. Both voices still use the same 992,280-byte overlay. The four embedded controllers and tables kept model data at 999,956 bytes for this version.

The [voicing loss](tools/voiced_loss.py) now measures pitch changes in semitones across 40 ms of the same vowel. It compares both the direction and typical size of those changes. This lets Ryan and Serena retain their own pitch settings. The [sustain controller](tools/fit_vowel_motion.py) was fitted on 9,406 aligned vowels. We kept 40% of its input weight update to moderate changes in loudness. At playback the [pulse correction](src/polish/excitation.rs) uses the vowel’s centre pitch as a reference for shifting the phases of harmonics two through four. It also restores some upper frequencies in darker vowels.

For this continuation, use the previous engine and weights to prepare all eight corpora as above, adding the new recordings under `recordings/body`. Both fits start from that same version. The training simulation approximates the physical response and the playback gains were calibrated separately.

```sh
set --
for name in vowels dialogue tone phrases holds longer general body; do
  set -- "$@" --pair "target/vowels/$name" "recordings/$name"
done
python tools/fit_vowel_motion.py src/render/sustain.bin target/vowels/next.bin "$@" --movement 0.64 --epochs 55 --update 0.4
set --
for name in general vowels dialogue tone phrases holds longer body; do
  set -- "$@" --pair "target/vowels/$name" "recordings/$name"
done
python tools/fit_connected.py train overlays/tract.ttso target/vowels/next.ttso "$@" --holds --phonation 0.38 --steps 1600 --seed 4339 --update 0.48
```

At 38% model strength the median absolute pitch change over 40 ms moved toward the teacher on the same 440 held monophthongs.

| Pitch change in semitones | Previous | Updated | Qwen3-TTS |
|---|---:|---:|---:|
| Ryan | 0.488 | 0.560 | 0.802 |
| Serena | 0.703 | 0.759 | 0.902 |

Word and phone timing stayed identical for 600 readings in each physical mode. The broader results were mixed. Across 1,060 readings SQUIM rose from 4.351 to 4.366, UTMOS moved from 4.197 to 4.193 and mean word error rose from 3.99% to 4.13%. Mean word error fell from 6.08% to 5.88% on a separate 180 readings and from 1.93% to 1.59% on the 36 new reserved readings. These changes are small and the pitch measurement alone cannot establish a listening preference.

### Harmonic balance on sustained vowels

We generated 100 new Qwen3-TTS readings per speaker and reserved every fifth one for evaluation. The nine training sets now contain 2,037 readings each for Ryan and Serena. The [harmonic fitter](tools/fit_harmonics.py) compared the middle of 11,092 aligned vowels with the corresponding audio from the previous engine. It learned how the levels of the second and third harmonics relative to the fundamental vary with pitch and the first formant. Both voices share the resulting 32-byte table. The renderer eases the correction in on longer vowels and backs off near quiet edges.

To repeat this pass, start with the previous overlay and the engine without this correction. Using an engine with the correction already applied would fit only the residual difference. Keep the reference audio in the directories used for the earlier passes and put the new recordings in `recordings/clear`.

```sh
set --
for name in general vowels dialogue tone phrases holds longer body clear; do
  python tools/fit_connected.py prepare "target/ratios/$name" "recordings/$name"
  set -- "$@" --pair "target/ratios/$name" "recordings/$name"
done
python tools/fit_harmonics.py target/ratios/harmonics.bin "$@" --wasm pkg/tts.wasm --model overlays/tract.ttso
cp target/ratios/harmonics.bin src/polish/harmonics.bin
python tools/fit_connected.py train overlays/tract.ttso target/ratios/next.ttso "$@" --holds --phonation 0.41 --steps 1800 --seed 4407 --update 0.52 --export-pulse-only
```

The training run updated both networks. We kept the previous spectral weights and exported 52% of the learned pulse change because updating both gave poorer results on the development set. The following measurements use 38% model strength. They show mean absolute error in the level difference between the fundamental and the third harmonic (H1 minus H3) against Qwen3-TTS. Lower values indicate a closer match.

| Long vowels | Ryan, previous | Ryan, updated | Serena, previous | Serena, updated |
|---|---:|---:|---:|---:|
| All 870 measured vowels | 7.02 dB | 6.39 dB | 6.29 dB | 5.65 dB |
| First formant below 460 Hz | 13.10 dB | 10.39 dB | 8.72 dB | 7.19 dB |

Word and phone timing stayed identical on 600 readings in each physical mode. On 1,060 readings, mean word error went from 4.13% to 4.11%, UTMOS from 4.193 to 4.188 and SQUIM from 4.366 to 4.365. Mean word error rose from 5.88% to 6.03% on a separate 180 readings and from 2.50% to 3.21% on the 40 newly reserved readings. The closer harmonic match is specific to vowel tone. The broader scores do not establish an overall improvement in naturalness.

### Third-formant balance on long vowels

The next training pass added 100 Qwen3-TTS sentences for each voice. Reserving every fifth line left 2,117 training recordings per voice, 4,234 in all. The [voicing loss](tools/voiced_loss.py) compares energy around the third formant with energy 500 Hz above it. A single broad frequency band had hidden a narrow peak followed by a dip. The [physical renderer](src/polish/excitation.rs) now softens that peak and lifts the adjacent frequencies gradually during sustained vowels. The correction follows changes to the actual formant, including manual edits, and fades at the edges.

Prepare the nine earlier sets and the new `round` set with the previous engine as above. Keep the existing harmonic table for this pass. The training run used both networks and exported the pulse change over the previous spectral weights. To reproduce that selection, use the previous model as the starting file.

```sh
set --
for name in general vowels dialogue tone phrases holds longer body clear round; do
  python tools/fit_connected.py prepare "target/resonance/$name" "recordings/$name"
  set -- "$@" --pair "target/resonance/$name" "recordings/$name"
done
python tools/fit_connected.py train overlays/tract.ttso target/resonance/next.ttso "$@" --holds --phonation 0.43 --steps 2000 --seed 4518 --update 0.42 --export-pulse-only
```

At 38% strength the mean absolute error in the third-formant contrast against Qwen3-TTS fell from 9.90 to 8.61 dB on 387 long Ryan vowels and from 14.74 to 12.58 dB on 483 long Serena vowels. Word and phone timing matched the previous build across 600 readings in each fold mode. On the 40 newly reserved readings, mean word error stayed at 2.05%. Across 1,060 readings it stayed near 4.11%, while UTMOS fell from 4.188 to 4.184 and SQUIM from 4.365 to 4.350. The measurements support a closer match for this particular resonance. Overall listening preference remains uncertain.

### Pitch, airflow and resonance during speech

The [shared controller](src/render/drive.rs) runs before the vocal folds and resonators. Every 5 ms it reads the current sound, stress, position in the vowel, pitch, voicing, noise and the first three formants, with 100 ms of context on either side. It adjusts pitch, pressure, closure, air leakage, resonance frequencies and bandwidths. On longer vowels it follows the predicted glide between the first and third quarters. The settings apply to both physical sources. Setting `tractDetail` to zero bypasses these changes.

The [training code](tools/fit_drive.py) compares each physical reading with an aligned Qwen3-TTS recording and learns both the correction and its change over 40 ms. This pass reused the ten existing sets. Of 4,234 training recordings, 4,233 yielded 232,750 usable pairs. Every fifth line stayed out of training. Level and pitch differences are relative to each reading's median. The acoustic targets are proxies for control changes. They do not measure the speaker's vocal anatomy.

To repeat the fit, use the preceding engine **without** this controller, its profiles and its overlay at the default 38% strength. Keep its matching training data or prepare it with the same engine. The commands below assume that the old files are in `previous/` and the ten sets have the same layout as above.

```sh
set --
for name in general vowels dialogue tone phrases holds longer body clear round; do
  python tools/fit_connected.py prepare "target/fit/$name" "recordings/$name" --wasm previous/tts.wasm
  node tools/render_drive.mjs previous/tts.wasm previous/profiles previous/tract.ttso "recordings/$name" "target/baseline/$name"
  set -- "$@" --pair "target/fit/$name" "recordings/$name"
done
python tools/fit_drive.py prepare target/fit/drive.npy --base target/baseline "$@"
python tools/fit_drive.py train target/fit/drive.npy target/fit/drive.bin --steps 8000 --seed 47
python tools/pack_tract.py previous/tract.ttso target/fit/tract.ttso
```

The last command converts a v3 overlay to v4. It leaves the spectral weights untouched and fits signed six-bit weights and one scale per row for the two pulse projections. A v4 overlay needs no further packing. To try the result, copy `drive.bin` into `src/render/`, copy `tract.ttso` into `overlays/` and run `npm run build`. The standalone web player also needs `npm run build:tract`.

#### Listening and measurement

We used 600 readings outside training to compare the controller settings with the previous engine and the Qwen3-TTS references. Word and phone timings were identical in pulse and simulated-fold modes. In pulse mode we measured pitch steps between neighbouring vowels and pitch change across the middle 80 ms of 542 matched long vowels. The table shows the sizes of those changes in semitones.

| Voice and measurement | Previous | Updated | Qwen3-TTS |
|---|---:|---:|---:|
| Ryan, between vowels | 3.21 | 2.81 | 2.77 |
| Serena, between vowels | 2.90 | 2.59 | 2.38 |
| Ryan, within long vowels | 1.02 | 1.25 | 1.70 |
| Serena, within long vowels | 1.23 | 1.34 | 1.51 |

These changes bring the pitch movement closer to the references. Both voices still descend too quickly across statements. On a broader set of 1,060 readings, average word error moved from 4.11% to 3.89%, UTMOS from 4.184 to 4.173 and SQUIM from 4.350 to 4.339. The small drops in the automated quality scores warrant a listening comparison. For a quick check, try “Where did you learn that tune?” and “We need a bigger spoon.” at the default model strength.

### Neural refinement of the physical voice

The earlier two-voice model used one TTSO v5 file. Its first stage contains the previous v4 tract and pulse weights. During strong vowels the renderer retains more of the physical harmonics, particularly in the lower register. The new [refiner](src/polish/refiner.rs) takes the resulting audio and the corresponding phone, pitch, formants, voicing, noise and jaw position. Every 5 ms it adjusts the magnitude and phase of 256 frequency bins and controls aspiration in 32 bands. Aspiration follows the energy already present in each band. Silent bands remain silent. Six temporal blocks use neighbouring frames to follow articulation through a word. The large projections are stored as signed eight-bit weights.

**Using the smaller model.** To deploy the previous 980,616-byte download, run `python tools/pack_tract.py overlays/tract.ttso target/tract-v4.ttso --base`. Load that file with the same API. This extracts the original weights exactly. The browser only needs the file you select.

**Training.** The [trainer](tools/fit_refiner.py) initially used 4,234 Qwen3-TTS recordings across ten sets, paired with 2,025,572 frames of local speech rendered with the previous model. Every fifth line stayed out of training. The loss compares the aligned spectral envelope and speech features from a frozen WavLM encoder. Two small training-only discriminators compare shorter and longer windows of speech. Half the sampled crops centre on long vowels. The encoder, discriminators and teacher audio stay off the client.

Use the corresponding v4 engine, profiles and overlay to render inputs. Reuse a `sequences.npz` alignment only with matching physical controls and timing. Each work directory must have a unique name. The initial v4 file can be extracted from v5 as described above. The training environment needs the Python packages used for connected speech, including the WavLM checkpoint. This shell example assumes the recording layout used earlier.

```sh
set --
for name in general vowels dialogue tone phrases holds longer body clear round; do
  python tools/fit_connected.py prepare "target/fit/$name" "recordings/$name" --wasm previous/tts.wasm
  node tools/render_drive.mjs previous/tts.wasm previous/profiles target/tract-v4.ttso "recordings/$name" "target/rendered/$name"
  set -- "$@" --pair "target/fit/$name" "recordings/$name"
done
python tools/fit_refiner.py target/tract-v4.ttso target/refined.ttso --rendered target/rendered "$@" --seed 4861 --steps 1750 --batch 14 --lr .00023 --perceptual .45 --penalty .12 --texture .034 --holds --mix .55 --calibrate .2 .86 .63 .25 .2
```

The model strength in the player still defaults to 38%. The internal mix and output calibration are separate. They temper changes to the bass, middle frequencies, treble, phase and aspiration. To re-export a checkpoint with different settings, pass `--resume target/refined.pt --steps 0` with the desired mix and calibration. To update playback, put the selected file in `overlays/tract.ttso` and rebuild the site and offline players.

#### Fine-tuning both voices on sustained vowels

The next three passes kept the v4 stage fixed. The first used the ten sets above. The other two added 80 new Qwen3-TTS readings per voice, bringing the training pool to 4,394 recordings and 2,093,636 physical frames. Another 20 new lines per voice stayed out of training. The last pass used audio rendered again with the revised physical source before its final listening calibration.

`--motion` compares two 25 ms windows 80 ms apart. A pair counts only when the windows and every intervening frame are valid and share a vowel. The trainer measures changes in level and spectral balance. `--match-extent` also compares how far the spectrum moves in 375 Hz bands, so averaging different performances into a flat tone carries a cost. Both options affect training only.

To continue from the initial checkpoint, keep the shell arguments from the example above. Here `revised/tts.wasm` is the physical build for the last pass. Use the same v4 overlay, profiles, line order and held-out split for every render.

```sh
python tools/fit_refiner.py target/tract-v4.ttso target/motion.ttso --rendered target/rendered "$@" --resume target/refined.pt --steps 1000 --seed 4901 --batch 14 --lr .000075 --perceptual .39 --penalty .13 --texture .03 --motion .46 --contrast .52 --holds

python tools/fit_connected.py prepare target/fit/new recordings/new --wasm previous/tts.wasm
node tools/render_drive.mjs previous/tts.wasm previous/profiles target/tract-v4.ttso recordings/new target/rendered/new
set -- "$@" --pair target/fit/new recordings/new
python tools/fit_refiner.py target/tract-v4.ttso target/colour.ttso --rendered target/rendered "$@" --resume target/motion.pt --steps 1600 --seed 4902 --batch 14 --lr .000084 --perceptual .5 --penalty .115 --texture .032 --motion .72 --match-extent --contrast .8 --holds

for name in general vowels dialogue tone phrases holds longer body clear round new; do
  node tools/render_drive.mjs revised/tts.wasm previous/profiles target/tract-v4.ttso "recordings/$name" "target/revised/$name"
done
python tools/fit_refiner.py target/tract-v4.ttso target/updated.ttso --rendered target/revised "$@" --resume target/colour.pt --steps 1350 --seed 4903 --batch 14 --lr .000052 --perceptual .58 --penalty .12 --texture .033 --motion .98 --match-extent --contrast .98 --holds --mix .55 --calibrate .18 .96 .61 .28 .2
```

#### Training for connected speech

The next fit reused the 4,394 paired Qwen3-TTS training recordings. It keeps the same model format, weight count and 38% default strength. The first stage still generates speech with the physical tract. When the mouth closes for a nasal, the velum now allows some upper frequencies to radiate through the nose. The source can start voicing over the last 20 ms of outgoing turbulence before a vowel. An active stop burst or silence interrupts the ramp.

The renderer also checks how quickly pitch falls within a clause. When a long clause drops steeply, the first accent softens and a later stressed vowel can carry more emphasis. The adjustment fades at the boundaries. After neural refinement, a small gain change follows the level of each vowel relative to nearby vowels in that clause. It fades to zero at both ends of each vowel.

The trainer’s `--joins` option compares seven bands of the reconstructed speech with the aligned reference. It measures spectral balance separately for vowels, sonorants and other consonants, and compares the direction of changes over 40 ms at their boundaries. The measurements exclude gaps and pauses. `--playback` controls how strongly the refiner acts when computing audio losses. This lets it train closer to its playback setting.

For a continuation run, keep the eleven `--pair` arguments above. Start with the unquantized `target/updated.pt` checkpoint. The selected first pass used step 460. For the second pass, render the same lines again through the revised physical source. The final pressure, pitch and nasal settings were calibrated after training.

```sh
python tools/fit_refiner.py target/tract-v4.ttso target/tone.ttso --rendered target/revised "$@" --resume target/updated.pt --steps 1350 --seed 5021 --batch 14 --lr .000059 --perceptual .86 --penalty .155 --texture .022 --motion .70 --match-extent --contrast .88 --joins .19 --playback .66 --holds --save 460
for name in general vowels dialogue tone phrases holds longer body clear round new; do
  node tools/render_drive.mjs pkg/tts.wasm profiles target/tract-v4.ttso "recordings/$name" "target/connected/$name"
done
python tools/fit_refiner.py target/tract-v4.ttso target/connected.ttso --rendered target/connected "$@" --resume target/tone.460.pt --steps 1350 --seed 5031 --batch 14 --lr .000054 --perceptual .65 --penalty .147 --texture .012 --motion .75 --match-extent --contrast .83 --joins .14 --playback .84 --holds --mix .55 --calibrate .18 .96 .61 .28 .2
```

#### Training with the browser's quantized weights

The next round added 110 new Qwen3-TTS sentences for Ryan and Serena. Both versions of each sentence stayed on the same side of the split. We used 88 new readings per voice for fitting and reserved 22 per voice. The full training pool now has 4,570 recordings spanning 2,169,499 physical frames.

The trainer's `--packed` option rounds each linear layer to its exported int8 values during the forward pass. The optimizer keeps floating-point weights and passes gradients through rounding. Reconstructed audio uses the calibrated projection and the internal mix. The within-vowel loss measures level and spectral movement on that audio, while the direct gain target still supervises the full correction. This approximates browser playback during training. The waveform still differs because of random excitation, numerical precision and the final emphasis stage.

For this pass we continued from the connected-speech checkpoint, used step 420 of the initial quantized run and trained again with the new recordings and fresh physical renders. We took step 810 of the second run and interpolated 43% of the way from the connected-speech weights to those weights before quantizing. That produces one shared network. The v4 stage, voice controls and 38% player strength remain unchanged. The combined learned payload stays at **2,473,704 bytes** including 19,292 bytes embedded in the engine.

In the physical renderer, the second and third resonances broaden slightly as the tongue moves forward. The extra damping falls away when the third resonance drops into an /r/. Sustained vowels receive additional damping of the periodic source in the middle of the vowel. Pressure and fold closure now track changes in effort more closely. Short stressed vowels get a small pitch gesture, and the gesture ends at a word boundary even when the next word begins with the same vowel.

To continue training, keep the eleven earlier `--pair` arguments. Add the new paired recordings and render all twelve sets with the same physical build and profiles. This example starts from a floating-point checkpoint and uses the selected playback calibration.

```sh
python tools/fit_connected.py prepare target/fit/colour recordings/colour --wasm pkg/tts.wasm
set -- "$@" --pair target/fit/colour recordings/colour
for name in general vowels dialogue tone phrases holds longer body clear round new colour; do
  node tools/render_drive.mjs pkg/tts.wasm profiles target/tract-v4.ttso "recordings/$name" "target/packed/$name"
done
python tools/fit_refiner.py target/tract-v4.ttso target/next.ttso --rendered target/packed "$@" --resume target/blend43.pt --steps 1260 --seed 5112 --batch 14 --lr .000043 --perceptual .55 --penalty .13 --texture .019 --motion .97 --match-extent --contrast .93 --joins .12 --holds --packed --mix .54 --calibrate .13 .91 .63 .31 .20 --save 380 810
```

We compared 542 sustained vowels in the same 600 readings using the default source. Each measurement spans 80 ms near the vowel centre.

| Change within a held vowel | Ryan before | Ryan after | Ryan Qwen | Serena before | Serena after | Serena Qwen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pitch (semitones) | 1.49 | 1.53 | 1.70 | 1.51 | 1.51 | 1.51 |
| Level (dB) | 2.29 | 2.44 | 2.83 | 2.85 | 3.06 | 3.89 |
| Spectral movement (dB) | 4.41 | 4.45 | 5.50 | 5.04 | 5.07 | 6.36 |

Mean energy in the 1.4–2.4 kHz band fell by 0.24 dB for Ryan and 0.22 dB for Serena. With simulated folds the reductions were 0.15 and 0.26 dB. In that mode Ryan's level movement barely changed and Serena's rose by 0.04 dB. All 600 readings in each mode preserved sample counts and word and phone timing.

Across 1,060 readings mean word error changed from 3.66% to 3.64%. The automatic quality estimates fell slightly, from 4.118 to 4.105 for UTMOS and from 4.345 to 4.340 for SQUIM. The held-vowel changes narrow specific acoustic differences. The tests do not establish an overall listener preference.

#### Smoother consonants and connected speech

The physical renderer now interpolates the gains of both frication resonances along with airflow every 0.625 ms. When a hiss starts next to a vowel, its frequencies come from the consonant. A silent gap clears the filter memories, including the high-pass stages on the noise path. The oscillator also has three additional band-limited pulse shapes for notes above the ordinary speech range. They are generated locally from the existing pulse equations.

For expressive speech with tract detail enabled, a short word-final /t/ or /d/ can carry voicing between vowels in the same clause. A stressed onset and a longer closure reduce this overlap. Inside a word, the renderer checks for a voiced closure from the pronunciation planner before softening a tap. A breathy /h/ between vowels keeps a little voicing along with its aspiration. The source and windpipe now follow the gradual transition from turbulent air to periodic flow. A parallel nasal outlet carries part of the sound through /m/, /n/ and /ng/ while the mouth closes. All of these changes use the existing model.

In 600 paired readings we measured the level of consonants between two vowels with no pause. For each consonant we averaged five 20 ms windows and compared that level with the centres of its two neighbouring vowels. The table gives the median drop in dB for the default pulse source. A smaller gap means the sound carries through the word boundary more continuously. The target depends on the sound.

| Consonant | Examples | Before | After | Qwen3-TTS |
| --- | ---: | ---: | ---: | ---: |
| Word-final /t/ | 92 | 18.1 | 9.3 | 7.8 |
| Word-final /d/ | 52 | 9.5 | 8.7 | 8.1 |
| Word-initial /h/ | 104 | 14.8 | 13.2 | 8.6 |
| Word-final /n/ | 58 | 2.9 | 2.3 | 1.2 |
| Word-final /ng/ | 39 | 4.0 | 3.4 | 1.1 |

All 600 readings retained their word and phone times and sample counts with both the pulse source and the simulated folds. Across a separate comparison of 1,060 readings, which includes these 600 texts, mean word error went from 3.64% to 3.74%. UTMOS went from 4.105 to 4.100 and SQUIM from 4.340 to 4.335. The clearer change is in how sounds connect. Long vowels still have less spectral movement than the reference recordings, and a softened final /t/ can be heard as /d/.

#### Comparing the connected speech update with the preceding build

The average pitch contour of statements moved closer to Qwen3-TTS. For each voice, the measurement samples 187 statements at ten equally spaced positions between the first and last voiced frames, then subtracts each statement’s mean pitch. The table shows the mean absolute difference between the two average contours. Individual readings vary more. Across 84 questions per voice, the same error went from 0.76 to 0.81 semitones for Ryan and remained at 0.66 for Serena.

| Measurement | Ryan before | Ryan after | Serena before | Serena after |
| --- | ---: | ---: | ---: | ---: |
| Mean statement contour error (semitones) | 0.96 | 0.79 | 0.80 | 0.70 |
| Average absolute level change between successive vowel centres (dB) | 2.34 | 2.86 | 2.18 | 2.68 |
| WavLM speaker similarity on 300 held-out lines per voice | 0.847 | 0.852 | 0.902 | 0.904 |

Across 1,060 readings, mean word error moved from 3.78% to 3.66%. Automatic quality estimates slipped from 4.144 to 4.118 for UTMOS and from 4.350 to 4.345 for SQUIM. Average pitch range also narrowed by 0.31 semitones. Movement within held vowels changed little. WavLM contributes to training, so the increase in similarity is not an independent test of naturalness. The paired tests confirmed identical word and phone timings and sample counts on 600 sentences with each physical source.

#### Held vowels after the earlier fine-tuning pass

For the default pulse source, we compared changes over 80 ms near the middle of 542 held vowels in matching sentences. Pitch is in semitones. Level and spectral movement are in dB. The comparison uses 217 vowels for Ryan and 325 for Serena.

| Voice | Measurement | Original v5 | Updated v5 | Qwen3-TTS |
| --- | --- | ---: | ---: | ---: |
| Ryan | Pitch | 1.25 | 1.47 | 1.70 |
| Ryan | Level | 2.11 | 2.36 | 2.83 |
| Ryan | Spectral movement | 4.25 | 4.48 | 5.50 |
| Serena | Pitch | 1.34 | 1.49 | 1.51 |
| Serena | Level | 2.40 | 2.87 | 3.89 |
| Serena | Spectral movement | 4.84 | 5.07 | 6.36 |

On 300 held-out sentences per voice, WavLM similarity to the reference rose from 0.840 to 0.847 for Ryan and from 0.900 to 0.902 for Serena. On the 20 new held-out lines per voice, it rose from 0.825 to 0.828 and from 0.891 to 0.892 respectively. WavLM also contributes to training. Across 1,060 readings the automatic quality estimates disagreed. SQUIM rose from 4.338 to 4.350 and UTMOS fell from 4.162 to 4.144. Mean word error was nearly unchanged at 3.78% versus 3.82%. These measures do not establish a human listening preference.

With simulated folds the pressure adjustment is calibrated separately. Across the same held vowels, spectral movement went from 4.06 to 4.28 dB for Ryan and from 5.42 to 5.85 dB for Serena. Level changes were nearly unchanged for Ryan and increased from 1.92 to 2.26 dB for Serena. All 600 readings in each source mode retained their previous word and phone timings and sample counts.

A local CPU benchmark in Node alternated both v5 builds on 20 sentences per voice. After warm-up the median speed was 19.0× real time for the original v5 and 18.8× for the updated model. Compare builds within the same run because CPU speed varies.

#### Comparing v4 and the original v5

On 300 held-out lines per voice, average WavLM speaker similarity to the corresponding Qwen3-TTS reading rose from 0.821 to 0.840 for Ryan and from 0.883 to 0.900 for Serena. The training loss also uses WavLM, so this comparison favours matching the reference voice. Human listening preference remains untested.

Across 1,060 readings, mean word error moved from 3.89% to 3.82%, UTMOS from 4.173 to 4.162 and SQUIM from 4.339 to 4.338. Word and phone timing stayed identical across 600 readings with each of the two physical sources. A local Node CPU benchmark alternating the two versions on 20 sentences per voice measured 48.3× real time for v4 and 26.7× for v5 after warm-up. Speed varies with the client.

### Tract detail and offline playback

Run `npm run build:tract` and open `pkg/tract.html` directly in a browser with WebAssembly SIMD and gzip `DecompressionStream` support. The complete offline file is under 1 MB. It embeds the compressed engine and eight profiles. **Play at 0% detail** lets you compare the same text and voice settings. **Save WAV** saves the last rendering.

The [filter](src/render/tract_filter.rs) reads the current phone, neighbouring phones, pitch, the first three formants and the articulator controls every 5 ms. Two 32-unit hidden layers predict a level change and corrections in 16 frequency bands. A 24-tap filter applies the smoothed response before room reflections and limiting. The model has no recorded audio or waveform generator. It keeps its state across streaming calls.

Set `voice.configure({ tractDetail: 0 })` to disable the built-in neural pulse, filter, voice controllers and their learned formant changes. The setting is independent of `loadOverlay`. The plain voices leave it off. All eight character presets enable it for physical speech. It fades out with expressiveness. Whispers, songs and sound effects bypass it.

The [fitter](tools/fit_tract_filter.py) used 545,096 aligned frames from 1,201 Qwen3-TTS readings per speaker. It reserves every fifth sentence for comparison. Use the same recording layout as above, with 24 kHz mono files, and install PyTorch, NumPy, SciPy and soundfile.

```sh
npm run build:wasm
python tools/fit_tract_filter.py recordings target/filter --wasm pkg/tts.wasm
```

The renderer disables the filter while collecting examples. Add `--refit` to train again from saved measurements. To use the new weights, copy `target/filter/tract_filter.bin` to `src/render/tract_filter.bin` and rebuild. Keep the engine and profile versions together.

In the original filter tests across 300 reserved sentences per speaker, mean absolute error in relative band levels fell from 9.34 to 9.05 dB for Ryan and from 9.20 to 8.58 dB for Serena. The same test with simulated folds went from 9.82 to 9.63 dB and 8.96 to 8.33 dB respectively. Word and phone timings matched in both modes. On 1,060 readings with the default pulse source, average utterance word error fell from 8.70% to 7.83%. UTMOS rose from 4.06 to 4.08. SQUIM fell for Ryan and rose for Serena, with little change overall. These are automated estimates. Listener preference may vary.

### Rhythm, intonation and tone

The physical renderer adjusts each word's duration according to its position in the phrase, nearby weak words, syllable count and sentence type. For example, a word after a comma can take more time than the same word in the middle of a phrase. The pitch accent also depends on stress and the position of the main accent. Strong accents can peak a little later in the vowel. The final vowel keeps its release before a consonant cluster, as in “asked”.

The [timing and accent tables](src/timeline/rhythm.rs) occupy 174 bytes for both voices. They apply to physical speech, including custom voices. The amount follows `expressiveness` up to one and is disabled for whispers. The `speed`, `pauses` and `pitchHz` controls still set the overall pace, pause lengths and pitch.

Ryan and Serena also have individual ten-band `tone` settings. The [tone fitter](tools/fit_physical_tone.py) measures how each band changes the sound of the vocal tract, then fits a smooth correction to the balance of frequencies in 92 Qwen3-TTS readings per speaker. It applies a smaller correction to Serena to avoid excessive brightness. You can change the spectrum independently of the phrasing by editing `tone` in the profile.

To reproduce the fits, use the paired recordings above, the physical WASM and profiles from before these changes, the matching `pkg/tts.js` loader, Node, NumPy, SciPy and soundfile. Each command needs its own output directory.

```sh
cargo build --release --example say
python tools/fit_rhythm.py recordings target/rhythm --wasm path/to/baseline.wasm --profiles profiles
python tools/fit_physical_tone.py recordings target/physical-tone --wasm path/to/baseline.wasm --profiles profiles
```

[The rhythm fitter](tools/fit_rhythm.py) measures word lengths, intervals between vowel centres, pauses and pitch at three points per vowel. It uses the same 1,201 training sentences per voice and excludes the other 300. Use `--refit` on the rhythm command to reuse the measured data. Copy the rows from `rhythm.json` into the Rust tables and rebuild the engine. The arrays in `tone.json` go into the corresponding profiles.

### Vocal-fold tension and airflow

Both physical voices vary the pitch target, pressure and closure through each vowel. The changes depend on stress, position in the vowel, pitch and whether the vowel ends the utterance. They ease in and out across consonants and stop at pauses. With `folds: true`, the pitch target drives fold tension, and the renderer varies lung pressure and the gap between the folds. The default pulse source follows the same timing through pulse frequency, amplitude, closure shape and breath noise.

The two [pitch, pressure and closure tables](src/render/source.rs) use 42 bytes in total and apply to physical speech, including custom voices of the corresponding gender. The amount follows `expressiveness` from zero to one. Whisper, songs and sound effects keep their own envelopes. Pitch, open quotient, breathiness, tract length and formants remain adjustable.

[The source fitter](tools/fit_source.py) uses the same 1,201 training readings per speaker and leaves 300 aside. It compares five points in each aligned vowel with the corresponding Qwen3-TTS recording. It estimates changes in pitch, relative level and the balance of high and low harmonics. Pressure and closure are inferred from these acoustic cues. The renderer scales the corrections separately for each voice and source type.

To repeat the fit, use the recordings above, Node, NumPy, SciPy, soundfile, and the matching `pkg/tts.js` loader. Use the physical engine and profiles from **before** the change since the fitter estimates differences from that baseline.

```sh
python tools/fit_source.py recordings target/source --wasm path/to/baseline.wasm --profiles profiles
```

Use a new output directory for each measurement run. Add `--refit` to reuse its saved measurements. The rows of `source.json` correspond to the pitch, level and spectral balance rows in the control tables. Rebuild the engine after updating them.

### Vowel tone and breath

The physical renderer softens the buzz from the vocal folds by a different amount for each vowel. The adjustment changes with stress, pitch and position in the vowel. It acts on the voiced source before the renderer adds consonant noise. A small amount of air follows the opening of the folds. Setting either `air` or `breathiness` to zero mutes this extra air.

At normal expressiveness, small fluctuations in loudness can move independently of pitch. Part of the damping while the folds are open now comes from widening the first resonance, which reduces the unwanted shift in its frequency. These changes work with the default pulse source and `folds: true`. They fade out as `expressiveness` approaches zero.

[The tone fitter](tools/fit_phonation.py) compares five points per aligned vowel using the same 1,201 Qwen3-TTS training readings per voice. It estimates excess energy at 1.9–3.5 kHz relative to 65–900 Hz and learns how the 4.8–7.3 kHz level changes in the recordings. The [four rows of coefficients](src/render/source.rs) take 84 bytes in total. No extra file is loaded at runtime.

On 300 reserved readings per voice we compared the same vowel centres in both builds using the default pulse source. The table shows the mean absolute difference from Qwen3-TTS for the 1.9–3.5 kHz balance. This measures one aspect of tone. It does not measure listener preference.

| Voice | Matched vowels | Previous | Updated |
|---|---:|---:|---:|
| Ryan | 1,324 | 5.79 dB | 5.30 dB |
| Serena | 1,635 | 8.77 dB | 7.09 dB |

To reproduce the fit, use the physical build with the earlier pitch, pressure, closure and rhythm changes in place, before applying the vowel tone adjustment.

```sh
python tools/fit_phonation.py recordings target/phonation --wasm path/to/baseline.wasm --profiles profiles
```

Use a new output directory or add `--refit` to reuse that fitter's measurements. For each voice, copy the `mid` and `air` rows from `phonation.json` into the corresponding `MALE_COLOUR` or `FEMALE_COLOUR` table, then rebuild. Each row starts with the vowels in `VOWEL_KEYS` order followed by stress, final vowel, position, arch and pitch. Values are in tenths of a decibel.

### Physical coarticulation

In physical speech, the first three formants move at separate rates as a vowel follows or approaches a consonant. The timing depends on the voice, the direction of the transition and the neighbouring consonant. A stop counts as one sound even when it includes a closure, burst and aspiration. Pauses separate the formant movements of adjacent phrases.

[The coarticulation fitter](tools/fit_coarticulation.py) uses the same sentence split as the articulation fitter. It measures how quickly each resonance settles towards the middle of a steady vowel in the physical and Qwen3-TTS recordings. The two timing tables occupy 60 bytes in the engine. They apply to physical voices of the corresponding gender, including custom profiles. Pitch, tract length and formant controls remain editable.

To repeat the fit, install `numpy`, `scipy`, `soundfile` and `praat-parselmouth`. Use the same native build and recordings as above and choose a new output directory.

```sh
python tools/fit_coarticulation.py recordings target/joins
```

The resulting `timing.json` follows the row order of the timing tables in [frames.rs](src/frames.rs). Rebuild the engine after updating those tables.

## Optional Neural Voice & SFX Overlay (`neural.ttsn`)

Pass the bytes from [the neural model](overlays/neural.ttsn) (`4.74 MiB` / `4.97 MB`, including all 141 vocal sound effects) to `voice.loadOverlay(bytes)` once per voice instance. Deploy the overlay with the engine from the same build. Older engines cannot read v4. Refresh cached copies of both files together.

| Mode | Model Asset | Extra Download | Client-CPU Speed (WASM SIMD128) | Best For |
|---|---|---:|---:|---|
| **Vocal tract (DSP)** *(no overlay)* | None | **0 B** | **~400–500× RT** | Instant load, tiny footprint, singing, custom random vocal tracts, whispers |
| **Bark polish (`.ttso`)** | `male.ttso` / `female.ttso` | **185 KB** each | **~300× RT** | DSP speed & full voice controls with warmer studio spectral balance |
| **Qwen-trained vocal tract** | `qwen_male.json` / `qwen_female.json` | **996 / 895 bytes** | ~443× RT in a local test | Editable physical voices with the vowel controller and filter built into WASM |
| **Tract + trained model** | `tract.ttso` | **3,570,832 bytes** | ~20× RT in a local Chromium test | Eight physical character presets with shared pulse, source control and spectral filtering |
| **Neural (optional)** | **`neural.ttsn`** | **4.74 MiB** (`4.97 MB`) | **21.5× RT** (`33 ms` load, `16.4 MiB` WASM RAM) | Realistic male & female voices with adjustable resonances, 141 neural vocal SFX and lip-sync |
| **Neural speech only** | `neural-speech.ttsn` | **4.30 MiB** (`4.51 MB`) | **21.5× RT** | Identical speech weights; explicit sound cues use the physical synthesizer |

> **Notes on behavior when `neural.ttsn` is loaded:**
> - One single file (`neural.ttsn`) covers **both male and female voices** plus **141 neural SFX blueprints** (`laugh`, `chuckle`, `giggle`, `guffaw`, `sigh`, `gasp`, `cough`, `ahem`, `yawn`, `shh`, `hmm`, reactions, etc.).
> - Neural speech responds to `tractLengthCm`, `formants`, `vowels`, `pitchHz`, `speed`, `expressiveness`, `pauses`, `breaths`, `variation`/`seed`, `room`, `brightness`, `volume` and `laughter`. The automatic breath uses the physical renderer and works in the speech-only export.
> - Whispers (`[whisper]`), singing (`sing` / `singChorus`), and mechanical mouth sounds (`whistle`, `fweet`, `tsk`, `brr`, `raspberry`, `snore`) automatically fall back to the physical vocal-tract synthesizer — so full mixed dialogue scripts work seamlessly.
> - Call `voice.clearOverlay()` at any time to remove external overlays without reloading WASM. Set `tractDetail` to zero to bypass the built-in filter too.

### Design a neural character

Run `npm run build`, then open **`pkg/neural.html`** directly from disk. The standalone page includes the player, engine, voice presets, and the neural model, so the full page is about 8.03 MB. It works offline. The [hosted Studio](https://tts.computer/) also starts in neural mode. The offline site bundle includes both models so you can switch without a network connection.

1. Choose Rowan, Theo, June, Nell or Alice under **Neural characters**, or start with any of the eight voices. These five are presets for the shared model, not separately trained speakers.
2. Choose a **Timbre**, then adjust its strength, speaker blend, brightness and vocal weight. Use **Hear each change** to compare the same sentence as you edit. Pitch, speed, expression and tract length also work in neural speech.
3. Enter a name and select **Pin voice**. In **Dialogue**, click the name to insert its tag, such as `[voice_1]`. A pin lasts for this session. Use **Save setup** to keep the selected character and model choice. **Load JSON** restores it. A setup stores settings only.

Try [The Last Train](demo/audio/The-Last-Train-Neural.mp3) in Dialogue.

```text
[rowan] We missed the last train.
[theo] Then why can I hear one coming?
[june] That old track has been closed for years.
[nell] Look at the window. Somebody is waving at us.
```

The Studio registers the four tags above, and `[alice]`. In the JavaScript API, register your own names on the same instance. One model handles the entire script.

```js
import init, { TTS } from "./tts.js";
await init();
const voice = new TTS("female");
voice.loadOverlay(await (await fetch("./overlays/neural.ttsn")).arrayBuffer());
voice.configure({
  neuralCharacter: 6, neuralAmount: 0.9, neuralBlend: 0.5,
  neuralWeight: 0.42, neuralBrightness: -0.29, pitchHz: 168,
  speed: 0.87, expressiveness: 1.28, tractLengthCm: 15.5, pauses: 1.05, room: 0.32
});
voice.registerVoice("june", voice.settings);
voice.registerVoice("nell", {
  preset: "female", neuralCharacter: 4, neuralAmount: 1, neuralBlend: 0.08,
  neuralBrightness: 0.32, neuralWeight: -0.34, pitchHz: 214,
  speed: 0.94, expressiveness: 1.19, tractLengthCm: 13.7, pauses: 1.05, room: 0.3
});
await voice.playScript("[june] Did you hear that? [nell] I thought it was you.");
```

| Setting | Range | Effect |
|---|---|---|
| `neuralCharacter` | 0–6 | 0 Original, 1 Cedar, 2 Ivy, 3 Kit, 4 Pippa, 5 Basil, 6 Mara |
| `neuralAmount` | 0–1 | Strength of the selected timbre. At zero the original spectrum is restored. |
| `neuralBlend` | 0–1 | Mixes up to 32% of the other speaker's learned embedding before the encoder. May change timing. |
| `neuralBrightness` | −1 to 1 | Darker or brighter upper harmonics in voiced sounds |
| `neuralWeight` | −1 to 1 | Lighter or fuller lower harmonics in voiced sounds |

The two trained speakers remain the anchors. The blend stops short of an even mix because the decoder could switch registers within a sentence. The six timbres use learned changes to vowel, nasal and approximant resonances. They can be combined with either speaker. The character filters leave phase, pitch controls, pronunciation and word timing intact. Vocal effects keep the selected base speaker. Singing and whisper still use the physical renderer.

### Pitch and vocal tract controls

In the hosted Studio, turn on **Hear each change** to compare pitch and tract settings on the same sentence.

- Under **Essentials**, shorten the tract to raise the resonances or lengthen it to lower them. The presets start at 17.55 cm for the male voice and 14.2 cm for the female voice. Pitch has a separate slider.
- Under **Tract**, move F1 for vowel openness, F2 for tongue frontness, or F3–F5 for the higher resonances. Start with changes of 5–10%. Larger changes can affect vowel identity.
- Under **Tone & vowels**, drag an individual vowel vertically for F1 or horizontally for F2. The API also supports F3 for each vowel.

With either neural overlay loaded, the following example changes the resonances, then raises pitch by two semitones for one line. In neural mode `pitchHz` shifts the voice relative to its preset. Actual pitch varies from syllable to syllable.

```js
voice.configure("female");
voice.configure({
  tractLengthCm: 15,
  formants: [1.04, 1, 1, 0.96, 1],
  vowels: { UW: [1, 1.08, 1] }
});
await voice.play("The moon is bright tonight.");
await voice.playScript("[pitch=+2st] The moon is bright tonight.");
```

The neural model supplies the speech spectrum, pitch and timing. Before waveform reconstruction, [the tract filter](src/neural/tract.rs) follows each vowel and its transitions, using the physical renderer's frequency scales, vowel tables and upper resonances. It shapes the existing peaks relative to the speaker's reference tract, smoothing changes across three frames and leaving the predicted phases intact. It limits the gain change to about 10 dB in either direction.

Vocal fold simulation remains part of the physical renderer. Whispers, singing and the Rust `stream()` API still use that renderer. Neural sound effects retain their own voicing and bypass the speech filter.

### Compression and training

The hosted demo starts with `overlays/neural.ttsn` and fetches `overlays/tract.ttso` when you select the trained vocal tract. The site build adds content hashes to asset URLs so browsers pick up updated voices and engine code together. The single shipped neural model (`4,971,230` bytes / `4.74 MiB` including all 141 vocal sound effects, or `4,506,483` bytes / `4.30 MiB` speech-only) replaces the earlier `9.51 MiB` and `6.88 MiB` files: it pairs a compact `dim=192`, `post_dim=128×4` QAT acoustic network (`1.62 MB`) with an 8-layer, `mlp=576` full-parameter STE `INT4_g32` QAT `Vocos-24kHz` vocoder (`2.89 MB`) co-adapted end-to-end on a 3,691-clip UTMOS-curated studio corpus (`mean training UTMOS 4.444`).

| Model | Model bytes (incl. 141 SFX) | Unseen BLIND UTMOS (male / female) | Speech speed (`bench_neural.mjs`) |
|---|---:|---:|---:|
| **v1.6.0 `overlays/neural.ttsn` (before the prosody update)** | **4,969,816** (`4.74 MiB`) | **4.30 / 4.38** (**4.34 avg**) | **21.49× RT** (`29.30×` laugh) |
| Previous full v1.5 (removed) | 9,975,524 (`9.51 MiB`) | 4.25 / 4.39 (4.32 avg) | 14.36× RT |
| Previous compact v1.5 (removed) | 7,214,736 (`6.88 MiB`) | 4.15 / 4.27 (4.21 avg) | 19.31× RT |

Speed is the median from `tools/bench_neural.mjs` in Node 24 on a Ryzen 9 9950X3D (`33.4 ms` first load, `14.13 MiB` WASM memory after load, `16.38 MiB` after rendering).

To make another compact model, build the native example with `dev-hooks` as above. Set `VS_VOCODER_FILE` to a fresh file path such as `mel.bin`, then render both voices with `say --overlay overlays/neural.ttsn --batch jobs.tsv`. The exporter appends features for each rendered clip. Use real WAV output paths in the batch and unset the variable after capture. The offline fitter needs NumPy and PyTorch. The browser needs only the chosen TTSN file and the existing engine.

```sh
python tools/compact_neural.py overlays/neural.ttsn mel.bin pkg/neural-compact.ttsn
python tools/compact_neural.py overlays/neural.ttsn mel.bin pkg/neural-ternary.ttsn --precision ternary --width 1536 --steps 10000
```

### Smaller speech-only export

To generate a speech-only file from the current weights, run this command after building the package. It uses only the Python standard library.

```sh
python tools/pack_neural.py --speech-only overlays/neural.ttsn pkg/neural-speech.ttsn
```

Load the resulting file with the same API. Explicit sound cues such as `[laugh]` use the physical renderer. The automatic neural chuckle at the end of `[laughing]` speech requires the full bank.

### Neural detail and character training

The neural model totals **4,992,206 bytes**. The overlay contains 4,971,230 bytes including all 141 effects. The engine embeds 17,112 bytes of character filters and 3,864 bytes for long-form speech. The Studio build verifies the compiled tables against their source files and checks the combined size. Use the rebuilt engine with the overlay to get the updated voices.

The [long-form trainer](tools/fit_neural_flow.py) learns small adjustments to phone duration and both ends of the pitch and energy curves. These use the existing network's hidden features. Adjustments start at eight words per window and reach full strength at twelve. Short replies, silence and the voicing prediction are left alone. The renderer keeps up to 32 words together and prefers written punctuation when a longer sentence needs another window.

[Listen for “walked back again without even thinking”](demo/audio/Neural-Phrase-Join.mp3). Serena reads first, followed by Ryan. The gap before “without” fell from 240 to 45 ms for Serena and from 305 to 30 ms for Ryan. The updated readings start at 0:09.5 and 0:29.

The fit used 205 paired readings from Qwen and reserved 50 for validation. With the learned adjustments at full strength, held-out prediction error fell from 0.208 to 0.204 for log duration, 0.843 to 0.833 for normalized pitch and 0.250 to 0.247 for normalized energy. On [60 other passages](tests/serena_paragraphs.json) read by both Studio voices, Whisper small made six word errors in 4,578 words with each build. Wav2Vec2 went from 76 to 74. Mean UTMOS rose from 4.131 to 4.150 and SQUIM fell from 4.526 to 4.516. These are automated checks. Listen to the [comparison](demo/audio/Neural-Rhythm-comparison.mp3) to judge the phrasing.

The six learned timbres share the acoustic model. A second training pass used 192 matching prompts across the six voices to separate their resonances while preserving speech recognition. The Studio presets also differ in pace, pitch, tract length and speaker blend. Across the same 24 passages, the average WavLM cosine similarity between different starter characters fell from 0.750 to 0.702. For the same character across passages it rose from 0.978 to 0.980. WavLM also guided training, and some evaluation lines helped tune the presets. Whisper small counted 11 then 8 errors in 2,764 words. Wav2Vec2 counted 62 then 68.

To repeat the long-form fit, build the native exporter with `cargo build --release --features dev-hooks --example say`. Use the paired WAV layout described in [fit_prosody.py](tools/fit_prosody.py). The training prompts concatenate [sentences](tests/serena_sentences.json) and [joins](tests/serena_joins.json), then sort by word count, keeping the input order for ties. The original run excluded one unusually slow take with `--exclude male_000`. Use that option only for rejected recordings in your own data.

```sh
python tools/fit_neural_flow.py overlays/neural.ttsn references flow.bin
```

After validation, copy the result to `src/neural/flow.bin` and run `npm run build`. The engine checks that the encoder and predictors match the training base. Refit if you change those weights.

#### Earlier decoder and character fits

The [decoder fit](tools/fit_neural_detail.py) updated the shared quantized Mel output using 1,392 paired readings, leaving the low harmonics below 900 Hz intact. On 348 reserved readings the mean spectral error across 20 bands fell from 4.87 to 4.79 dB for the lower voice and from 5.30 to 5.17 dB for the higher voice. The engine also gives adjacent repetitions a small pitch contrast when variation is enabled.

Across 930 additional readings the automated scores were mixed. UTMOS went from 4.264 to 4.273 and SQUIM from 4.322 to 4.319. Whisper small counted 49 then 50 errors in 10,168 words. Wav2Vec2 counted 219 then 224. On the final 550 readings alone Whisper counted 18 errors each time. The acoustic comparisons measure similarity to the references. Listener preference remains open.

The [character trainer](tools/fit_neural_characters.py) used 1,737 checked pairs from character sets 53–57. Each timbre has two 62-band responses per voiced sound, interpolated over its duration. On 229 separate readings from set 58, switching the filters on reduced mean absolute spectral error from 6.95 to 6.17 dB across those sounds. All six voices improved on that measure and retained the same phone timings.

To refit, use the neural prosody export setup below and a separate target directory. The first command uses the earlier neural model and paired references with the same layout as the prosody trainer. The second takes character reference directories containing `manifest.json`, `lines.json` and the matching 24 kHz recordings.

```sh
python tools/fit_neural_detail.py before.ttsn references updated.ttsn
python tools/fit_neural_characters.py target/characters set53/refs set54/refs set55/refs set56/refs set57/refs --model updated.ttsn --separate
```

The optional `--separate` pass uses PyTorch, Transformers, WavLM and Wav2Vec2 during training. After validation, copy `updated.ttsn` to `overlays/neural.ttsn` and `target/characters/characters.bin` to `src/neural/characters.bin`, then run `npm run build`.

### Neural prosody update

The previous prosody update refitted timing, pitch and energy on 2,402 paired readings from Ryan and Serena, with 600 readings reserved. The voicing output, spectral decoder, vocoder and all 141 effects stayed fixed. The full file was 4,969,816 bytes. The speech-only export was 4,505,069 bytes. Both are separate from the physical player.

On 283 additional sentences rendered in both voices, UTMOS moved from 4.266 to 4.285 and SQUIM from 4.285 to 4.292. Automatic transcription errors fell from 121 to 112 in 4,354 words. Mean phoneme error rose slightly from 5.55% to 5.59%. The updated clips average 50 ms longer. These small differences are estimates. [Hear the two versions side by side](demo/audio/Neural-Prosody-comparison.mp3).

To start from v1.6.0 with the paired 24 kHz reference layout below, use a fresh output path and run

```sh
cargo build --release --features dev-hooks --example say
python tools/fit_prosody.py original/neural.ttsn references tuned.ttsn --prosody-only --workers 6
```

### Preparing and fine-tuning the full model

For deployment, use the tuned `overlays/neural.ttsn` in this checkout. To make the v4 **starting weights** for training, get the original `overlays/neural.ttsn` from the `v1.4.0` tag and run `python tools/pack_neural.py original.ttsn base.ttsn` with NumPy installed. The packer keeps the trained INT4 codes, indexes group scales, refits lower-precision row weights, and uses half precision for floating-point tensors. It encodes six-bit Mel values as differences from a prediction based on adjacent times and frequencies. The v4 format uses rANS for integer codes and larger scale-index arrays, with variable-length frequency tables. The engine decodes them once when loading the overlay. Synthesis requires no Python or external libraries.

The v1.5.0 overlay was fine-tuned in three rounds using the local Qwen3-TTS 1.7B CustomVoice model with Ryan and Serena. The first round used 200 English sentence pairs. We added 255 new pairs for the second round, training both voices on 364 pairs and holding out 91. The third round added 265 pairs, bringing the total to 720 sentences read by both voices. We fitted the model on 576 sentences and reserved 144 for validation.

The model learns timing, relative pitch and loudness. The duration fit also uses the spacing between neighbouring vowel centres within a phrase. It removes the typical speed difference for each recording so that the fit can learn where a speaker lingers and where they hurry. The fit couples the ends of adjacent speech sounds to smooth transitions and skips pauses. A separate PostNet adjustment restores a little high-frequency detail where both voices consistently fall below the corresponding reference recordings.

Across the three training rounds, the speaker embeddings, voicing output, vocoder and sound bank stay fixed. The client needs no reference audio or Qwen installation. The engine eases large jumps in volume on high notes, softens deep falls in the lower voice and gives full yes/no questions more lift than short confirmation tags. After shaping a phrase, the engine expands the female pitch range slightly. Both voices sustain a little more pitch through exclamations, tapering the adjustment on notes that are already high.

To fit another set of reference readings, install NumPy, SciPy and SoundFile. Put a JSON array of at least five distinct English sentences in `references/lines.json` with matching `male_000.wav`, `female_000.wav`, `male_001.wav`, `female_001.wav` and so on. Use clean, matched readings at 24 kHz. Training skips the PostNet adjustment if a training recording has a sample rate below 22.05 kHz. Then run

```sh
cargo build --release --features dev-hooks --example say
python tools/fit_prosody.py base.ttsn references tuned.ttsn
```

The prosody tool reserves every fifth sentence for both voices. It prints prediction errors on these examples after rounding the weights to half precision. Compare the rendered voices on fresh text before deploying a new fit. The error report measures agreement with the reference contours. Listener preference needs a separate comparison.

#### Fine-tuning the acoustic decoder

A fourth pass used 200 additional sentence pairs from local Qwen3-TTS. Of the 920 pairs, 736 went into training and 184 were reserved for validation. This pass updated the existing layer that converts decoder features into Mel spectra. The fit uses aligned 24 kHz speech, compares broad frequency bands relative to each frame's level and downweights quiet or poorly aligned passages. It learns separate targets for each voice and fits one shared INT8 matrix. The voice embeddings, timing and pitch predictors, vocoder and sound effects remain unchanged.

To run this pass on a v4 model, build the same native exporter and use the same reference layout as above. Both the model's speech and the references must be at 24 kHz. Use a clean copy of the input model for each experiment. The tool adjusts the row scales and re-encodes the matrix, so check the output size and listen to the result before deployment.

~~~sh
python tools/fit_tone.py base.ttsn references refined.ttsn
python -m unittest discover -s tools -p "test_fit*.py"
~~~

#### Fine-tuning vowel dynamics

For the hybrid voices we recorded another 100 sentence pairs with local Qwen3-TTS and kept 77 after screening both readings for transcription, pace and long silences. The combined set has 997 sentences per voice. We trained on 798 and reserved 199 for validation, keeping both readings of each sentence together.

To update only the energy predictor, use the native exporter and reference layout above. Start with the overlay you want to improve. Keep its matching engine for comparison because the timing and gain settings affect the alignment.

```sh
python tools/fit_prosody.py base.ttsn references dynamics.ttsn --vowel-dynamics
```

This option gives extra weight to vowels with reliable measurements at both the first and third quarter. It estimates how the level changes across the vowel and reduces the influence of absolute loudness differences. It leaves the timing, pitch and voicing predictors, decoder, vocoder and sound effects untouched. The fitted weights occupy the same number of bytes. Qwen3-TTS is only used to make training recordings.

#### Fine-tuning pitch glides and transitions

For the next training round we generated 168 more sentence pairs with local Qwen3-TTS, using Ryan and Serena. We retained 117 pairs after checking the transcription, pacing and silence in both voices. The combined set now has 1,114 sentences per voice, with 892 used for training and 222 reserved for validation.

Use the v4 overlay, matching native exporter and 24 kHz reference layout described above. This command fits both changes from the same baseline render.

```sh
python tools/fit_tone.py base.ttsn references glides.ttsn --transitions
```

The pitch fit compares the first and third quarter of each voiced phone. It gives more weight to movement across the phone than to its average pitch, and preserves each speaker's mean predicted register. The acoustic fit compares changes in broad frequency bands over 53 ms within each recording. The two voices share one INT8 projection, with a lighter correction for the male voice. Both fits use the existing network layers. The duration, voicing and energy outputs, vocoder and sound bank keep their original weights.

#### Fine-tuning syllable timing

We recorded another 188 sentences with both Ryan and Serena using local Qwen3-TTS. We kept 137 pairs after checking the words, pace and silence in both readings. Of the 1,251 paired sentences, 1,001 were used for fitting and 250 for validation. Every fifth sentence stays out of the fit in both voices.

Use the same native exporter and paired 24 kHz references as above. Start from the overlay before this timing pass.

```sh
python tools/fit_cadence.py base.ttsn references cadence.ttsn
```

The fit measures how far apart neighbouring vowel centres are and how that spacing changes from one syllable to the next. It skips pauses and uncertain alignments, and limits changes to consonants. For each voice it learns part of the difference between stressed and unstressed vowel lengths while preserving the predicted average pace. Only the existing duration weights and bias change. This adds no model bytes or client-side work.

#### Fine-tuning conversational emphasis

We generated 180 new sentences in both Ryan and Serena with local Qwen3-TTS. We kept 127 pairs after checking transcription, pace and silence in both recordings. The full set contains 1,378 sentences per voice. We used 1,103 for training and reserved every fifth sentence for validation in both voices.

Use the matching native exporter and paired references described above. Start from the model after the syllable timing pass.

```sh
python tools/fit_prosody.py base.ttsn references emphasis.ttsn --emphasis
```

This pass fits the change in pitch and energy from one vowel to the next. It skips pauses and poorly aligned vowels. It also learns from two recurring differences at the ends of statements. The male voice often went too low in pitch, and the female voice often became too quiet. The fit treats question endings separately and preserves each voice's mean predicted pitch and energy on reliable vowels.

The update shifts both ends of each predicted glide together. It reuses the existing FP16 pitch and energy layers, leaving the voicing decision, syllable timing and client code unchanged. Qwen3-TTS is only used to produce the training recordings.

#### Fine-tuning vowel tone and consonant clarity

For this round we generated 176 new sentences in both Ryan and Serena with local Qwen3-TTS. We retained 123 pairs after checking the words, pace and silence in both recordings. Each voice contributed 1,201 training readings and 300 validation readings. The split keeps both versions of each sentence together.

Use a clean copy of the overlay after the emphasis pass, the matching native exporter and the paired 24 kHz recordings described above.

```sh
python tools/fit_tone.py base.ttsn references clarity.ttsn --clarity
```

The trainer measures the relative energy in broad frequency bands for each voice. It estimates separate corrections for vowels, nasal and liquid sounds and glides, S/Z, SH/ZH/CH/JH, and other consonants. Only well-aligned frames contribute to the reference medians. Quiet or uncertain frames limit how far the weights can move.

The corrections fit into the existing INT8 decoder projection. Only rows centred above 2,450 Hz and below 11,500 Hz can change. The speech engine, timing, pitch and sound effects keep their previous settings. The entropy-coded size can change slightly when the trainer repacks the weights.

### Setup in the Browser (ES Module)

Place `neural.ttsn` next to `tts.wasm` (or in `./overlays/neural.ttsn`) and load it once into your `TTS` instance:

```js
import init, { TTS } from "./tts.js";

await init(); // loads ./tts.wasm
const voice = new TTS("female");

// Load the neural voices once and reuse this instance.
const modelBytes = new Uint8Array(await (await fetch("./overlays/neural.ttsn")).arrayBuffer());
voice.loadOverlay(modelBytes); // returns "any" (handles both male & female + SFX)

// Natural neural speech with exact 200 Hz lip-sync visemes & word timings:
await voice.play("Hello! This neural voice runs 100% on your CPU in WebAssembly.");

// Multi-speaker dialogue + neural laughter, gasps, sighs & whispers in one call:
await voice.playScript(`
  [female, cheerful] You will never guess what happened at the meeting. [giggle]
  [deep, calm] [hmm] Go on.
  [female] The projector fell off the table, [gasp] and everyone kept talking! [laugh]
  [deep] [chuckle] Of course he did. [sigh=1.2s] Mondays.
`);

// Return to the current physical voice.
voice.clearOverlay();
```

### Setup with Single-File `tts.wasm` Only (Zero `.js` Files)

```html
<script type="module">
  const { instance: { exports: w } } = await WebAssembly.instantiateStreaming(fetch("./tts.wasm"));
  const { TTS } = Function("wasm", new TextDecoder().decode(
    new Uint8Array(w.memory.buffer, w.tts_glue_ptr(), w.tts_glue_len())
  ))(w);

  const voice = new TTS("female");
  const model = await fetch("./neural.ttsn").then(r => r.arrayBuffer());
  voice.loadOverlay(model);

  await voice.play("Lifelike neural speech and laughter, straight from two static files! [chuckle]");
</script>
```

### Setup in Node.js / Bun / Deno

```js
import fs from "node:fs";
import { initSync, TTS } from "./pkg/tts.js";

initSync(fs.readFileSync("./pkg/tts.wasm"));

const voice = new TTS("female");
voice.loadOverlay(fs.readFileSync("./overlays/neural.ttsn"));

fs.writeFileSync("neural.wav", voice.speakWav("Hello from client-CPU neural TTS!"));
fs.writeFileSync("laugh.wav", voice.soundWav("laugh", { intensity: 0.8 }));
```

### Setup in Native Rust & CLI

```rust
use tts::{TTS, VoiceConfig};

let mut synth = TTS::new(VoiceConfig::female());
synth.load_overlay(&std::fs::read("overlays/neural.ttsn")?)?;

let speech = synth.speak("Hello from pure Rust neural TTS!");
std::fs::write("out.wav", speech.to_wav())?;
```

```sh
# Native CLI with both neural voices and sound effects
cargo run --release --example say -- --voice female --overlay overlays/neural.ttsn "Hello from TTS!" neural.wav
cargo run --release --example say -- --script --overlay overlays/neural.ttsn "[female] Guess what! [giggle] [male] [chuckle] Tell me." scene.wav

# Or with the lightweight 185 KB Bark polish overlays:
cargo run --release --example say -- --voice male --overlay overlays/male.ttso --overlay-strength 0.8 "Warm studio voice." bark.wav
```

### Optional 185 KB Bark Polish Overlay (`.ttso`)

If you want to keep pure physical DSP speed (~300× RT) and tiny downloads, load the gender-specific `.ttso` files instead:

```js
const voice = new TTS("female");
voice.loadOverlay(await fetch("./overlays/female.ttso").then(r => r.arrayBuffer()));
voice.loadOverlay(await fetch("./overlays/male.ttso").then(r => r.arrayBuffer()));
voice.setOverlayStrength(0.8); // optional 0..1 blend strength (null = model default)
```

### Self-Hosting `neural.ttsn`

Serve `neural.ttsn` as a static binary. Running `npm run build` copies `overlays/*.ttsn` and `overlays/*.ttso` into `dist/overlays/` and sets the binary content type, CORS and caching headers in `dist/_headers`. The model is already compressed, so additional gzip compression saves less than 1%.

---

## JavaScript & WebAssembly API

### 1. Basic Speech & Lip-Sync Data

```js
const voice = new TTS();                        // default male voice
const speech = voice.speak("Hello! It is $5.99 today.");

// Play in browser in 1 line (auto-manages AudioContext):
const handle = await voice.play("Hello there!"); // { speech, stop(), done }

// Or play `speech.samples` on your own Web Audio graph:
const ctx = new AudioContext();
const buf = ctx.createBuffer(1, speech.samples.length, speech.sampleRate);
buf.copyToChannel(speech.samples, 0);
const src = ctx.createBufferSource();
src.buffer = buf;
src.connect(ctx.destination);
src.start();
```

`voice.speak()` (as well as `speakScript`, `sing`, and `singChorus`) returns:

| Field | Type | Description |
|---|---|---|
| `samples` | `Float32Array` | Mono PCM audio in `-1..1` |
| `sampleRate` | `24000` | Output sample rate in Hz |
| `duration` | `number` | Length in seconds |
| `text` | `string` | Normalized spoken text (`"five dollars and ninety nine cents"`) |
| `ipa` | `string` | IPA transcription |
| `words` | `Array<{ word, start, end }>` | Word timestamps in seconds |
| `phones` | `Array<{ phone, ipa, start, end }>` | Phoneme timestamps in seconds |
| `segments` | `Array<{ start, end, voice, gender, pitchHz, tractLengthCm, singing, sound? }>` | Speaker/singing timeline (on `speakScript`, `sing`, `singChorus`, `sound`); `sound` is the id of a laugh, sigh … |
| `visemes` | `Float32Array` | 9 articulatory values per 5 ms frame (200 Hz): `[jaw, tongueHeight, tongueFront, tongueTip, lipRound, lipSpread, lipClose, velum, energy]` |
| `acoustics` | `Float32Array` | 6 acoustic values per 5 ms frame: `[f0, f1, f2, f3, voicing, noise]` |

Direct WAV helpers (return `Uint8Array` 16-bit 24 kHz `.wav` bytes):
- `voice.speakWav(text)`
- `voice.speakScriptWav(script)`
- `voice.soundWav(name, { intensity?, length?, durationMs? })`
- `voice.singWav(score, lyrics?, bpm?)`
- `voice.singChorusWav(chorus)`
- `encodeWav(samples, sampleRate = 24000)`

---

### 2. Dynamic Random Voice Creation & Reuse

Create brand-new, anatomically coherent human voices on the fly — locking any parameters you care about while randomizing the rest — and reuse them across dialogue and singing. Each random voice gets a body size (tract length and pitch together), its own resonances and vowels, a kind of voice (soft and breathy, pressed and bright, gravelly or plain) and its own speaking style:

```js
const voice = new TTS();

// A) Generate a reusable VoiceSettings JSON object (lock gender & speed, randomize the rest):
const heroProfile = TTS.randomVoice({ gender: "female", speed: 1.08 });
const villainProfile = TTS.randomVoice({ gender: "male", pitchHz: 88, roughness: 0.28, seed: 42 });

// Reuse the profile in a new TTS instance, configure(), or save to JSON / localStorage:
const heroVoice = new TTS(heroProfile);

// B) Randomize an instance in-place & register a reusable [tag] name in one step:
voice.randomize({ name: "alice", gender: "female", warmth: 0.72 });
voice.randomize({ name: "bob",   gender: "male",   pitchHz: 94 });

// Or register any saved/custom profile under a name:
voice.registerVoice("narrator", heroProfile);

// Now [alice], [bob], and [narrator] work everywhere — scripts, JSON cues, and choruses!
await voice.playScript(`
  [narrator, calm] Deep in the studio, two newly created voices met for the first time.
  [alice, excited] Hey Bob! My vocal tract was generated dynamically!
  [bob, serious] And we keep our exact voiceprints across every line of dialogue.
`);
```

---

### 3. Scripted Multi-Voice Dialogue & AI Control

Steer voices, speed, pitch, emotions, whispers, pauses, breaths, and mid-sentence singing from a single string or a structured JSON array (ideal for LLM / AI tool calls):

```js
// Inline-tagged script:
const scene = voice.speakScript(`
  [woman_a, calm, speed=0.88] We can start slowly and warmly...
  [inhale]
  [excited, speed=1.20, pitch=+2st] Then speed right up when something thrilling happens!
  [pause=260ms]
  [whisper, slow] Drop to an intimate whisper...
  [reset] and return cleanly to modal voice,
  [chuckle] laugh about it, [sigh]
  [soprano, sing bpm=112] C5:1=or E5:1=burst G5:1.5=in- C5:2=to song! [/sing]
`);

// Or pass structured JSON cues from an AI agent:
const aiScene = voice.speakScript([
  { voice: "female", style: "cheerful", speed: 1.08, text: "Ready when you are!" },
  { pauseMs: 200 },
  { voice: "deep", style: "calm", warmth: 0.75, text: "Let's begin." },
  { sound: "chuckle", intensity: 0.8 },
]);
```

**Supported inline script tags (`[...]`):**
- **Speakers / Voices**: `male`, `female`, `deep`, `husky`, `bright`, `whisper`, `woman_a`, `woman_b`, `man_a`, `man_b`, `soprano`, `alto`, `tenor`, `baritone`, `bass_singer`, plus any custom voice registered with `voice.registerVoice(name, ...)` or `voice.randomize({ name, ... })`.
- **Learned delivery** supports `curious`, `delighted`, `reassuring`, `surprised`, `hesitant`, `disappointed`, `inviting`, `relieved`, `playful` and `casual`.
- **Styles**: `excited`, `happy`, `calm`, `sad`, `serious`, `dramatic`, `urgent`, `fast`, `slow`, `louder`, `softer`, `whisper`, and laughing while speaking: `chuckling`, `laughing`, `giggling` (ended by `[/laughing]` or `[reset]`).
- **Relative / Exact Controls**: `speed=1.2`, `pitch=+3st` (or `pitch=195Hz`), `tract=14.5`, `expr=1.4`, `warmth=0.75`, `breathiness=0.3`, `roughness=0.2`, `vibrato=0.35`, `creak=0.8`, `laughter=0.6`, `folds`, `pulse`.
- **Timing & Reset**: `[pause=300ms]`, `[inhale]`, `[reset]` (restores the active speaker's clean modal voice), `[/voice]` (reverts to the `TTS` instance's base voice), `[sing bpm=112] ... [/sing]`.
- **Laughter & vocal sounds**: `[laugh]`, `[giggle]`, `[sigh]`, `[gasp]`, `[cough]`, `[hmm]` …, optionally with a strength and a duration (`[laugh=strong]`, `[laugh=3s]`, `[sigh duration=1.5s]`) — see the next section.

---

### 4. Laughter & Vocal Sounds

Sounds that are not words are performed by the same vocal tract that speaks: a sequence of poses (pitch, mouth shape, voice, breath, hiss) the renderer is driven through. No sound is a recording, so each one follows the voice that makes it — any pitch, any tract length, a whisper.

```js
// In a script (or in plain `voice.play()` text) they are tags, made by whoever is speaking:
await voice.playScript(`
  [female, cheerful] You will never guess what happened at the meeting. [giggle]
  [deep, calm] [hmm] Go on.
  [female] The projector fell off the table, [gasp] and everyone just carried on! [laugh]
  [deep] [chuckle] Of course they did. [sigh] Mondays.
`);

// How strongly (0..1, or faint / gentle / strong / max) and how long (a factor, or short / long):
voice.speakScript("[laugh=strong] [sigh length=1.5] [giggle intensity=0.9 length=2]");

// ... or for a set time: a number with a unit, on its own or as duration= / dur= / for=
voice.speakScript("[laugh=3s] [sigh 2s] [giggle duration=4s] [shh=2500ms] [snore for=5s]");

// On their own, from code:
const laugh = voice.sound("laugh");                                   // the same Speech object as speak()
await voice.playSound("guffaw", { intensity: 0.9, length: 1.5 });
await voice.playSound("laugh", { durationMs: 3000 });                 // three seconds of it
voice.speakScript([{ sound: "sigh", durationMs: 1500 }, { text: "Fine." }]);
TTS.sounds();   // [{ id: "laugh", label: "Laugh", group: "laughter", about: "An open, easy laugh: ha-ha-ha-ha." }, …]
```

| Group | Sounds |
|---|---|
| Laughter | `laugh` `chuckle` `giggle` `guffaw` `cackle` `snicker` `hoho` `hehe` `nervous` `evil` |
| Breath | `inhale` `exhale` `gasp` `sigh` `yawn` `sniff` `pant` `phew` |
| Reactions | `hmm` `mm` `mhm` `uh-huh` `uh-uh` `uh-oh` `uh` `um` `huh` `aha` `oh` `ooh` `aww` `ahh` `ugh` `eww` |
| Voice | `hum` `groan` `scream` `sob` `whimper` |
| Mouth | `shh` `psst` `tsk` `kiss` `brr` `grr` `raspberry` `whistle` `fweet` |
| Body | `cough` `ahem` `hiccup` `sneeze` `snore` |

A duration is met by performing more or less of the sound, not by playing it slower: three seconds of laughter has more calls in it, a five-second snore is more breaths, a two-second sigh is one long sigh. What cannot last longer stays what it is (a hiccup is a hiccup).

**Laughing while speaking.** `laughter` (0–1) is a setting of the voice like any other, and `[chuckling]`, `[laughing]`, `[giggling]` are deliveries that turn it on in a script. It changes how the words are said rather than adding a sound beside them: a little is a smile in the voice (the pitch lifts, the vowels brighten as the lips spread, breath leaks through); more, and the laugh breaks into the stressed vowels as real laugh calls and spills out after the sentence. The words and their timings stay in `words`, so captions and lip-sync still follow.

```js
const amused = new TTS({ gender: "female", laughter: 0.6 });
await amused.play("I can't believe you actually did that!");

await voice.playScript(`
  [female, laughing] And then he tried to pick it up, and dropped it again! [/laughing]
  [female] Anyway. [laughter=0.9] Stop it, I can't breathe! [reset] Fine.
`);
```

Other names work too (`[haha]`, `[tee-hee]`, `[clearthroat]`, `[mwahaha]`). Each sound takes its place in `words` (as `"[laugh]"`) and in `segments` (with `sound: "laugh"`), so captions and lip-sync follow it; two laughs in one script are never the same laugh. The laugh follows what is measured in people — a train of short voiced calls about five a second, each followed by a puff of breath, the pitch around twice the speaking voice and sinking — and its numbers were set against an AudioSet tagger (`tools/sounds.py`), which hears laughter in all 20 laughs here (ten kinds, two voices) and puts the right name on 48 of the 68 renderings it is asked about. The cough, the breaths, the sneeze and the snore were reshaped against measurements of real recordings (how long, how fast they rise and die away, where their energy lies): a cough turned out to be air torn through the throat with very little voice in it, and it and the throat-clearing are now recognised. The sneeze, the snore, the sob and the sniff are not yet: they have the measured shape but are still stylised.

---

### 5. Musical Lyric Singing & Multi-Voice Chorus

Singing automatically uses the voice configured on your `TTS` instance unless you specify `voice`:

```js
// Create or configure any voice, then let it sing!
const singer = new TTS({ gender: "female", pitchHz: 210, vibrato: 0.35 });

// Multi-syllable English words ("Twinkle", "little", "wonder") split across notes automatically;
// use `~` to hold/slur a vowel across multiple pitches (melisma) and `R:1` for rests:
await singer.playSong(
  "C4:1 C4:1 G4:1 G4:1 | A4:1 A4:1 G4:2",
  "Twinkle twinkle little star",
  108
);

// Four-part SATB chorus mixed in sample-accurate sync with natural ensemble micro-detuning:
const choir = singer.singChorus({
  bpm: 102,
  parts: [
    { name: "Lead",    notes: "E4:1.5 D4:0.5 C4:2", lyrics: "Shine on bright" }, // uses `singer`'s voice!
    { name: "Soprano", voice: "soprano", notes: "G4:1.5 F4:0.5 E4:2", lyrics: "Shine on bright" },
    { name: "Tenor",   voice: "tenor",   notes: "C4:1.5 B3:0.5 G3:2", lyrics: "Shine on bright" },
    { name: "Bass",    voice: "deep",    notes: "C3:1.5 G2:0.5 C3:2", lyrics: "Shine on bright" },
  ],
});
```

---

### 6. Voice Controls & Presets

```js
new TTS();                                          // default male voice
new TTS("female");                                  // default female voice
new TTS("deep");                                    // built-in preset: "male", "deep", "husky", "crisp", "elder", "female", "bright", "soft", "mellow", "whisper"
new TTS({ gender: "female", pitchHz: 205, folds: true });

voice.setGender("female");                          // switch gender, keeping speed & volume
voice.configure({ breathiness: 0.2, warmth: 0.7 }); // atomic update (throws on unknown keys without mutating)
voice.settings;                                     // plain JSON-serializable object of all current settings
TTS.presets();                                      // [{ id, label, gender, pitchHz, … }]
TTS.voiceIds();                                     // all named preset + speaker + choir archetype IDs
TTS.styleNames();                                   // all expressive style names
TTS.sounds();                                       // laughs, sighs, coughs … [{ id, label, group, about }]
TTS.noteToHz("F#4");                                // 369.994…
```

| Control | Range | Effect |
|---|---|---|
| `pitchHz` | `60–350` | Average fundamental frequency (male ≈ `85–145`, female ≈ `165–250`) |
| `tractLengthCm` | `12.2–21.5` | Vocal-tract length in cm. Shorter tracts raise formants in both physical and neural speech. |
| `speed` | `0.55–1.75` | Speaking rate multiplier |
| `expressiveness` | `0–3` | Intonation contour depth (`0` = monotone, `1` = natural lively default) |
| `warmth` | `0–1` | Softer vocal-fold closure |
| `chestResonance` | `0–1` | Sub-fundamental chest body |
| `breathiness` | `0–0.85` | Breath in the voice: above the plain voices' `0.12` / `0.2` the pulse slackens and breath streams through, up to a really breathy voice |
| `roughness` | `0–0.75` | Cycle-to-cycle jitter, shimmer & creak |
| `crispness` | `0.45–1.6` | Consonant burst/fricative energy |
| `nasality` | `0–0.8` | Velopharyngeal nasal coupling on vowels |
| `vibrato` | `0–1` | Pitch vibrato depth |
| `creak` | `0–1` | Vocal fry as a phrase runs out (`0` = none, `0.5` = default, `1` = strong and early) |
| `whisper` | `boolean` | Unvoiced whisper phonation |
| `folds` | `boolean` | Simulate physical 2-mass vocal folds instead of the LF equation pulse |
| `openQuotient` | `0.5–0.74` | Share of each glottal cycle the folds remain open |
| `closure` | `0–1` | Abruptness of vocal-fold closure (`0` = soft/dark, `1` = bright harmonics) |
| `subglottal` | `0–1` | Tracheal coupling while the glottis is open |
| `pitchCoupling` | `0–1` | Open-quotient widening as pitch rises |
| `air` | `0–1` | Upper vocal-tract resonances above 5 kHz |
| `tractDetail` | `0–1` | Built-in speech filter strength. Defaults to 0, Ryan uses 0.45 and Serena uses 0.32. |
| `room` | `0–1` | Studio room reflection (`0` = dry, `0.52` for the standard male and female voices) |
| `pauses` / `breaths` | `0.3–3` / `0–1` | Clause pause scaling and audible sentence-break inhalations |
| `laughter` | `0–1` | Laughing while speaking: `0.3` a smile in the voice, `0.6` laughing through the words, `0.9` helpless |
| `bass` / `presence` / `brightness` | `-12–12` dB | Macro voiced tone shaping |
| `tone` | `10 × -18–18` dB | 10-band voiced EQ (`TTS.toneBandsHz()`: 125 Hz … 8 kHz) |
| `formants` | `5 × 0.75–1.35` | Global `[F1, F2, F3, F4, F5]` multipliers |
| `vowels` | `{ UW: [f1, f2, f3] }` | Per-vowel `[F1, F2, F3]` multipliers (`TTS.vowelNames()`) |
| `variation` / `seed` | `0–1` / `u32` | Repeatable changes in tempo and pitch across words and sentences |
| `volume` | `0–4` | Output gain |

---

### 7. Streaming, Pronunciation & Speaker Profiles

```js
// Low-latency chunked streaming (loudness-calibrated to match speak()):
const stream = voice.stream(longArticleText);
while (!stream.done) {
  const pcmChunk = stream.read(4800); // 0.2 s Float32Array chunks at 24 kHz
}
stream.free();

// Custom pronunciations & CMUdict:
voice.addWord("tts", "T IY1 T IY1 EH1 S");
voice.phonemize("Hello world!"); // IPA
voice.arpabet("Hello world!");   // ARPAbet

// Load a fitted real-speaker profile (pure JSON settings, zero audio samples):
const slt = await (await fetch("./profiles/arctic_slt.json")).json();
const speaker = new TTS(slt);
```

---

### 8. Raw C-ABI WebAssembly Exports (Non-JS Hosts)

Because `tts.wasm` has **zero host imports**, any WebAssembly runtime (`wasmtime`, `wazero`, `wasmer`, Rust, Go, Python, C#) can call its linear-memory exports directly without JavaScript:

- `tts_new(opts_ptr, opts_len) -> handle` (`(0, 0)` for default male, or UTF-8 preset/JSON)
- `tts_alloc(len) -> ptr` (reusable UTF-8 / binary input scratch buffer)
- `tts_load_overlay(handle, ptr, len) -> 0|1|2` (`0` = male, `1` = female, `2` = any/neural `.ttsn`; `< 0` on error)
- `tts_clear_overlay(handle) -> 0`, `tts_set_overlay_strength(handle, strength) -> 0` (`< 0` resets to default), `tts_has_overlay(handle) -> 0|1`
- `tts_speak_wav(handle, ptr, len) -> 0` / `tts_speak_script_wav` / `tts_sing_wav` / `tts_sing_chorus_wav`
- `tts_bytes_ptr() -> ptr`, `tts_bytes_len() -> len` (ready-to-play 16-bit 24 kHz RIFF `.wav`)
- `tts_drop(handle)`

---

## How It Works & Benchmarks

1. **Text & Normalization** (`src/text.rs`, `src/lexicon.rs`, `src/g2p.rs`, `src/plan.rs`): Expands currency, dates, times, fractions, units, abbreviations, and Roman numerals; looks up words in a compact 16k-exception lexicon + learned G2P rules that together pronounce the 50,000 most common English words exactly as the CMU dictionary does, and three in four rarer ones; a word drawn out in writing ("sooo") is read as the word it stands for.
2. **Prosody & Allophones** (`src/plan.rs`, `src/durations.rs`, `src/timeline.rs`): Three weights of word — content words are said in full and accented, pronouns and auxiliaries (`he`, `would`, `have`) are hurried through like `the` and `of`, longer prepositions and conjunctions keep their form but not an accent, and a pronoun at the end of a phrase leaves the main accent to the verb (`I *saw* him`) — with phone durations fitted to two readers for each, phrase-final lengthening, alveolar flaps (`water`, `butter`), front/back velars with a compact burst, a dark `/l/` in onset and coda, the stop-like "th" of `the` after a pause or consonant, `/z/` that gives up its voice before a consonant, a `/u/` that glides back from the front after `t d n s`, and three-phase sentence breaths.
3. **Coarticulation & Intonation** (`src/frames.rs`, `src/sing.rs`): Class-specific formant transitions, diphthong trajectories, expressive statement/question/continuation F0 contours, plus singing portamento, bloom vibrato, and Sundberg high-pitch jaw/$F_1$ tracking.
4. **Glottal Source & Vocal-Tract Cascade** (`src/render.rs`, `src/folds.rs`): Band-limited Liljencrants-Fant glottal pulses (with female posterior-chink spectral tilt and vowel-offset abduction) or physical 2-mass Ishizaka-Flanagan vocal folds driving a 5-formant cascade (its second and third resonances as sharp as a real voice's, not the textbook widths), nasal pole-zero branch, fricative/burst resonators, and studio room reflection.
5. **Laughter & Vocal Sounds** (`src/vocal.rs`, `src/frames.rs`): Each sound is a short performance for the same renderer — poses for pitch, mouth, voice, breath and hiss — plus a whistled tone for the two sounds made by the air in the mouth rather than the folds. A duration is met by performing more or less of it. Laughing while speaking works on the frames of the speech itself: the pitch lifts, the formants move as the lips spread, and laugh calls are cut into the stressed vowels and added after the sentence.
6. **Optional Client-CPU Neural Voice & SFX Overlay** (`src/neural.rs`, `src/polish.rs`): When `overlays/neural.ttsn` is loaded, the exact Rust `Plan` phoneme tokens drive a quantized `FastPitch-ConvNeXt` (`dim=256`, smooth intra-phone F0/energy glides, 4-layer PostNet) + `INT4_g32` QAT `Vocos-24kHz` + 1024-pt radix-2 iSTFT pipeline (plus 141 embedded voice-matched Mel SFX blueprints), executing 4-frame batched WASM `simd128` matrix multiplies directly on client CPU and emitting exact neural-duration lip-sync frames locked to `120` samples/frame.

### CPU measurements

Run `node tools/bench_neural.mjs` after `npm run build:wasm`. To compare builds, pass alternating overlay and WASM paths, for example `node tools/bench_neural.mjs old.ttsn old.wasm overlays/neural.ttsn pkg/tts.wasm`. The benchmark warms up twice and reports median audio seconds per wall-clock second over seven passes. It measures first load from bytes already in memory. The memory figure covers WASM linear memory and excludes JavaScript and browser overhead.

One local run on a Ryzen 9 9950X3D with Node 24.19.0 and SIMD128 gave the following results. Client hardware and browser performance vary.

| Metric | Original v1.4.0 | Initial compact engine and TTSN v3 |
|---|---:|---:|
| Overlay bytes, including sound bank | 13,708,629 | 10,173,157 |
| Gzip bytes | 12,095,536 | 10,104,594 |
| WASM linear memory after load | 41.50 MiB | 24.56 MiB |
| First load from memory | 10.6 ms | 37.2 ms |
| Speech, both voices | 12.62× real time | 17.57× real time |
| Laughter | 15.31× real time | 21.56× real time |

The smaller download trades extra decoding time at load for lower memory use. Keep the voice instance alive across utterances. On 80 additional prompts per voice (30 Harvard sentences and 50 CMU Arctic sentences), mean predicted naturalness went from 4.29 to 4.31 UTMOS. That change was within measurement uncertainty. Mean SQUIM was 4.44 in both builds, and phoneme error was about 5.9% in both. These are automated estimates.

In a separate run on the same machine, the initial compact engine rendered speech at 17.52× real time and the updated phrasing at 17.63×. Both used the same overlay and 24.56 MiB of WASM memory after loading. The updated WASM grew by 6,246 bytes.

For that phrasing update, across 355 English prompts per voice, mean SQUIM rose from 4.39 to 4.47 and UTMOS from 4.340 to 4.347. Most of the UTMOS change came from the female voice. On the 89 prompts per voice held back from tuning, SQUIM went from 4.50 to 4.57, the small UTMOS change was within measurement uncertainty, and word error was 4.24% in both versions. These automated scores do not measure listener preference.

The subsequent female intonation adjustment widened the average pitch range from 6.87 to 7.77 semitones across 355 lines, measured between the 5th and 95th percentiles of voiced pitch in each recording. For the 85 lines originally below six semitones, the average rose from 5.17 to 6.87. On 120 additional lines held back from tuning, the average rose from 6.78 to 7.71, with no clear change in predicted naturalness or word error. The model files stayed identical.

The Qwen-guided fit and ending adjustments were compared with the previous compact build on 214 different English prompts per voice, separate from the fitting recordings. The female voice's average pitch range rose from 7.71 to 8.10 semitones. Across both voices UTMOS went from 4.338 to 4.324, SQUIM from 4.448 to 4.458 and mean per-clip word error from 3.86% to 4.00%. The automated ratings were mixed. Throughput on the same desktop was 17.38× before and 17.42× after, with unchanged overlay size and WASM linear memory.

The second round kept both overlay sizes unchanged. This run measured 17.09× before and 17.06× after on the same CPU. The WASM engine grew by 1,260 bytes. Both builds used 24.56 MiB of linear memory after loading. Average utterance length increased by 3.1% on the main set.

| Second round | UTMOS before → after | SQUIM before → after | Mean per-clip word error |
|---|---:|---:|---:|
| 428 readings, including development prompts | 4.324 → 4.324 | 4.458 → 4.468 | 4.00% → 3.95% |
| 170 separate readings excluded from tuning | 4.292 → 4.316 | 4.588 → 4.597 | 4.31% → 3.98% |

The separate set contained 85 sentences per voice. Both voices had slightly higher predicted naturalness there, though the differences were within measurement uncertainty. Female word error decreased, while male word error rose by 0.10 percentage points.

#### Third Qwen training round and TTSN v4

The new overlay saves 204,004 bytes compared with the second round. The v4 encoding preserves the precision of the v3 weights and all 141 sound effects. Only the speech predictor weights and final speech PostNet bias change during fitting. The speech-only export saves another 464,747 bytes.

| Same CPU, Node 24.19.0 | Second round | Third round |
|---|---:|---:|
| Full overlay | 10,173,157 bytes | 9,969,153 bytes |
| Speech only | 9,580,504 bytes | 9,504,406 bytes |
| WASM linear memory after load | 24.56 MiB | 24.38 MiB |
| First load from memory | 41.5 ms | 46.1 ms |
| Speech, both voices | 16.30× real time | 16.25× real time |

Both voices had lower timing, pitch and energy prediction errors on the 144 validation sentences. The following comparisons use rendered speech on different text. The first row combines the 214 and 85 prompts per voice used during development. The second uses 120 additional CMU Arctic sentences per voice excluded from fitting and tuning.

| Third round | UTMOS before → after | SQUIM before → after | Mean per-clip word error |
|---|---:|---:|---:|
| 598 development readings | 4.322 → 4.295 | 4.504 → 4.530 | 3.96% → 3.92% |
| 240 additional readings | 4.323 → 4.307 | 4.484 → 4.495 | 3.93% → 4.13% |

On the additional readings, average duration increased by 1.6%. The female pitch range widened from 8.29 to 8.66 semitones and the male range changed from 14.49 to 14.44. The automated quality estimates were mixed. On these readings the differences in the two ratings and word error were within measurement uncertainty.

#### Acoustic decoder and clause timing after v1.5.0

This pass adds 6,323 bytes. The full overlay is 9,975,476 bytes and the speech-only version is 9,510,729 bytes. The same desktop benchmark measured 17.38× real time for v1.5.0 and 17.42× for this build. Both used 24.38 MiB of WASM linear memory after loading.

Across 52 held-out readings with a single comma between substantial clauses, the median quiet gap increased from 130 to 190 ms. The median Qwen gap was 303 ms. Mean absolute timing error relative to the corresponding Qwen reading fell from 175 to 133 ms. We measured silence using a smoothed 20 ms energy window near the aligned break, with a threshold 21 dB below each recording's 93rd percentile level.

| Readings compared with v1.5.0 | UTMOS before → after | SQUIM before → after | Mean per-clip word error |
|---|---:|---:|---:|
| 838 previously tested readings | 4.298 → 4.299 | 4.520 → 4.536 | 3.98% → 3.86% |
| 200 fresh conversational readings | 4.314 → 4.314 | 4.455 → 4.470 | 2.59% → 3.00% |

Across all 1,038 readings, mean word error was 3.71% before and 3.69% after. Mean phoneme error rose from 5.92% to 6.03%. UTMOS was effectively unchanged and SQUIM rose slightly. These estimates do not establish listener preference.

#### Phrase endings

The next engine pass used the existing Qwen3-TTS recordings to tune the shapes of phrase endings. The overlay bytes are unchanged. Low male yes/no questions begin rising earlier, and only the deepest falls get extra support in statements and questions such as “Where have you been?” The female voice holds the pitch up a little longer on flatter phrases, with a shorter gesture for brief replies. These changes happen before the user's pitch and expressiveness settings.

The table shows median pitch in semitones relative to each utterance's median voiced pitch. The measurements use recordings from the 184 validation sentences per voice. We used this set to compare candidate contours.

| Window measured from the last voiced frame | Previous engine | Updated engine | Qwen |
|---|---:|---:|---:|
| 26 male yes/no questions, last 60 ms of voicing | +2.72 | +4.60 | +6.50 |
| 81 male statements, last 60 ms of voicing | −9.39 | −9.05 | −8.35 |
| 81 female statements, 300 to 200 ms before the end | −1.46 | −0.99 | −0.70 |
| 81 female statements, last 60 ms of voicing | −3.55 | −3.57 | −5.99 |

Across the 1,038 previous readings and 160 readings of fresh text, clip lengths were identical. UTMOS changed from 4.299 to 4.298, SQUIM from 4.500 to 4.498 and mean word error from 3.49% to 3.53%. These small differences were within measurement uncertainty. The female voice still finishes statements higher relative to its own pitch than the reference does.

#### Neural speech with tract resonances

We used the existing local Qwen3-TTS recordings to compare vowel spectra and tested several filter strengths. This pass changes the engine only. The full model remains 9,975,476 bytes including both voices and 141 sound effects. On the Ryzen 9 9950X3D with Node 24.19, a paired run measured 16.95× real time before and 16.79× with the filter. Both used 24.38 MiB of WASM linear memory.

With preset settings, all 1,198 readings kept their original lengths. SQUIM rose from 4.498 to 4.512, UTMOS changed from 4.298 to 4.297 and mean word error moved from 3.53% to 3.51%. The change in signal quality was small. The naturalness estimate was essentially flat.

We also checked the audio of 11 long vowels per voice. Moving each formant from 90% to 110% of its preset shifted the local spectral centre upward in all 110 comparisons. This measures how the energy moved around each resonance. The actual spectral peaks depend on the available harmonics. Individual edits to all 16 vowels changed the corresponding speech and left unrelated test words unchanged.

#### Hybrid vowel dynamics

The next pass refitted the two energy outputs and adjusted how the engine sustains stressed vowels. In the higher voice, pitch rises cause less of a volume jump and quieter endings get a little more support. In phrases with four or more vowels, the final vowel can linger before a comma. The higher voice also releases a stressed penultimate vowel sooner. The engine applies a small extra treble lift to both voices.

We compared 184 validation sentences per voice with the matching Qwen3-TTS readings. We aligned the previous hybrid audio to the references once and kept the same vowel selection for both builds. The table shows mean absolute differences in relative level at nine positions across each vowel. The second measure compares the change in level from the first quarter to the last quarter of a stressed vowel.

| Difference from reference | Previous hybrid | Updated hybrid |
|---|---:|---:|
| Male, 1,739 vowels | 3.72 dB | 3.69 dB |
| Female, 1,797 vowels | 3.62 dB | 3.54 dB |
| Male, change across 872 stressed vowels | 4.42 dB | 4.23 dB |
| Female, change across 882 stressed vowels | 4.74 dB | 4.64 dB |

Across 1,378 paired readings including 180 on new text, mean per-clip word error changed from 3.25% to 3.23%. UTMOS decreased from 4.294 to 4.284 and SQUIM from 4.500 to 4.498. The closer level contours do not establish an overall listener preference.

The full overlay remains 9,975,476 bytes and the speech-only export is 9,510,729 bytes. A paired run with Node 24.19 on the Ryzen 9 9950X3D measured 14.89× real time before and 14.91× after. Both used 24.38 MiB of WASM memory after rendering.

#### Hybrid pitch glides and transitions

Both voices tended to lose pitch too early on stressed vowels. Alongside the new pitch and acoustic weights, the engine eases falling accents inside a phrase and carries the adjustment through the neighbouring phone boundaries. This adjustment leaves level and rising notes alone. The higher voice also has a small range adjustment to retain its expressiveness after fitting.

We used the original 199 validation sentences per voice for paired comparisons with Qwen3-TTS. On reliably voiced vowels inside readings with at least four vowels, we measured pitch change from the first quarter to the third quarter. For spectral changes, we compared 20 broad frequency bands over five Mel hops on well-aligned frames. We used the same reference alignment for both builds.

| Mean absolute difference from Qwen3-TTS | Previous hybrid | Updated hybrid |
|---|---:|---:|
| Pitch change across 664 stressed male vowels | 2.19 semitones | 2.05 semitones |
| Pitch change across 718 stressed female vowels | 1.53 semitones | 1.43 semitones |
| Male spectral change | 3.66 dB | 3.66 dB |
| Female spectral change | 4.19 dB | 4.16 dB |

Across 1,598 readings, including 220 on fresh text, mean per-clip word error changed from 3.08% to 3.04%. UTMOS rose from 4.282 to 4.286 and SQUIM fell from 4.486 to 4.479. The male pitch range narrowed from 13.67 to 13.29 semitones and the female range changed from 8.50 to 8.48. These automated comparisons cannot determine listener preference.

The full model grew by 38 bytes to 9,975,514 bytes. The speech-only export is 9,510,767 bytes. A paired Node 24.19 run on the Ryzen 9 9950X3D measured 17.45× real time before and 17.50× after, with 24.38 MiB of WASM memory after rendering in both cases.

#### Hybrid syllable timing

We compared the two WASM builds with the same Qwen3-TTS alignments on 250 reserved sentences per voice. For 249 eligible sentences in each voice we measured the difference between the mean log lengths of primary-stressed and unstressed vowels. We also measured the time between adjacent vowel centres, excluding pauses and matching the total duration of the accepted intervals within each sentence.

| Mean absolute difference from Qwen3-TTS | Previous hybrid | Updated hybrid |
|---|---:|---:|
| Male vowel stress contrast (log ratio) | 0.13066 | 0.12758 |
| Female vowel stress contrast (log ratio) | 0.11254 | 0.10887 |
| Male vowel spacing | 31.01 ms | 30.98 ms |
| Female vowel spacing | 29.53 ms | 29.32 ms |

The timing change was small. Stress contrast moved closer to Qwen in both voices, while individual consonant lengths moved slightly further away. Across 1,838 readings, including 240 on new text, mean per-clip word error stayed at 2.92% to two decimal places. UTMOS changed from 4.283 to 4.282 and SQUIM stayed at 4.474. These estimates give no clear overall preference.

The full model remains 9,975,514 bytes and the speech-only export remains 9,510,767 bytes. Two paired runs on the Ryzen 9 9950X3D with Node 24.19 measured 17.19–17.36× real time before training and 16.87–16.97× after. Both used 24.38 MiB of WASM memory after rendering.

#### Hybrid conversational emphasis

We compared 550 held-out readings to Qwen3-TTS using the same time alignments and voicing checks for both builds. For each pair of adjacent, reliably voiced vowels we measured how pitch and level changed between their centres. We excluded pairs that crossed a pause.

| Mean absolute difference from Qwen3-TTS | Previous hybrid | Updated hybrid |
|---|---:|---:|
| Male pitch change, 1,421 pairs | 3.717 semitones | 3.643 semitones |
| Female pitch change, 1,610 pairs | 2.461 semitones | 2.418 semitones |
| Male level change | 3.570 dB | 3.549 dB |
| Female level change | 3.323 dB | 3.302 dB |

All 2,078 test readings, including 240 on new text, retained their duration. The mean pitch range narrowed from 13.11 to 12.80 semitones for the male voice and from 8.44 to 8.38 for the female voice. Mean per-clip word error changed from 2.94% to 2.93%. UTMOS changed from 4.278 to 4.274 and SQUIM from 4.466 to 4.462. The small differences in these automated scores do not establish a listener preference.

The full model is still 9,975,514 bytes and the speech-only export is 9,510,767 bytes. Two paired Node 24.19 runs on the Ryzen 9 9950X3D measured 17.01–17.13× real time before and 17.03–17.10× after training. Both used 24.38 MiB of WASM memory after rendering.

#### Hybrid vowel tone and consonant clarity

We compared 600 held-out readings to Qwen3-TTS. Both builds used the same time alignment and selection of well-aligned sounds. We measured the fraction of vowel energy in each frequency band at the centre of each vowel. For sibilants we measured the energy-weighted mean frequency above 3 kHz. Smaller errors indicate a closer match to the recordings.

| Mean absolute difference from Qwen3-TTS | Previous hybrid | Updated hybrid |
|---|---:|---:|
| Male vowels, 2–5 kHz | 10.34 dB | 10.17 dB |
| Female vowels, 5–10 kHz | 7.77 dB | 7.19 dB |
| Male S/Z | 884 Hz | 746 Hz |
| Female S/Z | 659 Hz | 628 Hz |
| Male SH/ZH/CH/JH | 1,260 Hz | 1,110 Hz |
| Female SH/ZH/CH/JH | 446 Hz | 388 Hz |

In 2,318 paired readings, mean per-clip word error changed from 2.90% to 2.78%. On the 240 readings of fresh text, word error stayed at 2.64%. Each reading kept its original duration. The SQUIM estimate rose from 4.457 to 4.464 and UTMOS changed from 4.276 to 4.275. The clearest measured improvement was in how closely the consonants matched Qwen. Overall listener preference remains untested.

The full model grew by 10 bytes to 9,975,524 bytes. The speech-only export is 9,510,777 bytes. Across four paired runs with Node 24.19 on the Ryzen 9 9950X3D, the previous build averaged 12.37× real time and the updated one averaged 12.51×. Individual runs ranged from about 10× to 16× for both builds, with 24.38 MiB of WASM memory after rendering.

For speech quality comparisons with the repository evaluation tools, build `cargo build --release --example say` and use `python tools/eval.py score --tag compact --say="--overlay overlays/neural.ttsn"`. See `tools/eval.py` for reference recordings and scoring model requirements.

### Historical release benchmarks

The v1.4 column below refers to the original TTSN v2 overlay. The table compares past releases on held-out sentences against human recordings (`tools/eval.py` and `tools/closeness.py`).

| Metric (male / female) | Original Port | TTS v1.0 | TTS v1.2 | TTS v1.3 (DSP) | TTS v1.4 + `neural.ttsn` (12.5 MiB) | **TTS v1.6 + `neural.ttsn` (4.74 MiB)** | Human Recordings |
|---|---|---|---|---|---|---|---|
| Phoneme error rate — unseen DEV (`arctic/harvard/style`) | 38% / 44% | 9% / 8% | 7% / 7% | 8% / 7% | 5.3% / 5.0% | **5.4% / 5.1%** | 6–10% |
| Phoneme error rate — blind unseen (`heldout/fresh30`) | — | — | 7% / 7% | 5.4% / 6.2% | 3.5% / 3.4% | **3.9% / 4.0%** | 6–9% |
| Predicted naturalness, UTMOS 1–5 — unseen DEV | 2.69 / 2.38 | 3.55 / 3.59 | 3.78 / 3.78 | 3.91 / 3.97 | 4.29 / 4.35 | **4.27 / 4.36** | 4.3–4.4 |
| Predicted naturalness, UTMOS 1–5 — blind unseen | — | — | 3.77 / 3.86 | 4.05 / 4.06 | 4.28 / 4.32 | **4.30 / 4.38** | 4.3–4.4 |
| Signal quality, SQUIM — blind unseen | — | — | 3.79 / 4.15 | 4.21 / 4.78 | 4.53 / 4.21 | **4.42 / 4.31** | 4.5–4.9 |
| Client-CPU WASM SIMD128 speed | — | ~400× RT | ~400× RT | ~450× RT | 12.8× RT (15.4× SFX) | **21.5× RT** (29.3× SFX) | — |

The step from v1.0 comes from how words are weighted (pronouns and auxiliaries no longer accented and dwelt on), a duration model refitted for it, compact /k g/ bursts and steadier loudness from word to word. Those held-out sentences were looked at while it was made; on 30 further sentences that no tuning has seen, the same step is +0.03 / +0.08 naturalness and 1.8 / 2.6 points fewer misheard sounds.

The step from v1.1 to v1.2 comes from looking inside the sounds rather than at whole sentences (`tools/phones.py`): the level through every consonant, and the formants of every vowel and glide, in two readers and in the synthesizer on up to 300 of the same sentences. Where both readers differed from the synthesizer in the same way, the rule was changed and kept only if the two judges above agreed (several faithful changes were not kept: unreleased stops before consonants lost intelligibility, louder nasals lost naturalness). On 30 newly written sentences that none of it has seen, the step is +0.17 / +0.09 naturalness and 2.0 / 0.0 points fewer misheard sounds.

The step from v1.2 to v1.3 separates the voiced tract path from lip/tooth turbulence so that per-gender 10-band tone curves and 4-section causal phase dispersion (~1 ms round-trip tract delay) warm and disperse the glottal harmonics without dulling bursts, turns on open-phase subglottal tracheal coupling and breath-group pitch declination, aligns the `F4/F5/F6` laryngeal speaker's formant cluster, and refines rhotic `[ɚ]` offglides, `/ɑr/` vs `/ɑ/`, coda `/l r/` coarticulation, and `/tr/`/`/spr/` stop clusters. On 20 blind unseen held-out sentences both voices cross 4.05 UTMOS (5.4% / 6.2% PER), and on 40 conversational sentences they reach 3.93 / 3.99 UTMOS, 4.21 / 4.78 SQUIM, and 7.7% / 9.4% zero-LM word error rate.

The step from v1.3 to v1.4 keeps `tts.wasm` 100% pure vocal-tract synthesis by default (with faster blocked velvet-noise room rendering, branch-free mirrored 2-mass vocal-fold FIR, and long-clause syntactic phrasing splits) while adding an optional pure-Rust client-CPU neural voice + vocal SFX runtime (`overlays/neural.ttsn`, 13.07 MB raw / 11.56 MB gzipped, plus 185 KB `.ttso` Bark polish overlays). Trained on 2,448 clean studio utterances aligned to exact Rust `Plan` tokens with Speech+SFX teacher-distilled `INT4_g32` QAT `Vocos-24kHz`, `neural.ttsn` delivers **4.29 / 4.35** unseen DEV and **4.28 / 4.32** blind UTMOS, **4.53 / 4.21** blind SQUIM, **3.5% / 3.4%** blind PER, 141 ASR-gated voice-matched SFX blueprints, and ~18 ms word-locked lip-sync at **~12.8× real time** on client CPU in WASM SIMD128.

The step to v1.6 shrinks the neural overlay by **62%** vs v1.4 (and **50%** vs the removed v1.5 full file) down to a single **`4.74 MiB`** (`4,969,816` bytes, incl. all 141 vocal SFX; `4.30 MiB` speech-only) while raising blind naturalness to **4.30 / 4.38 UTMOS** (**4.34 avg**, `4.2% / 4.2%` blind WER) and boosting client-CPU WASM SIMD128 speed to **21.49× real time** (`33.4 ms` load, `16.38 MiB` WASM RAM). It combines an expanded 3,691-clip UTMOS-curated studio corpus (`mean UTMOS 4.444`), end-to-end co-adapted `dim=192 / post=128×4` acoustic + `L=8 / mlp=576` STE `INT4_g32` QAT `Vocos-24kHz` weights, symmetric male upper-pitch soft-knee limiting, and Qwen-trained physical vocal-tract profiles (`overlays/tract.ttso`).

---

## Build, Test & Static Hosting Deployment

Requires Rust (with `rustup target add wasm32-unknown-unknown`) and Node.js 18+:

```sh
npm run build      # builds pkg/ AND an upload-ready static site in dist/ (including overlays/)
npm test           # runs Rust release unit tests + Node WASM smoke tests
python tests/studio.py  # optional offline checks with Python Playwright and Chromium
npm run demo       # starts local studio at http://localhost:8080/demo/
python tools/sounds.py check   # what an AudioSet tagger hears in every laugh, sigh and cough
python tools/phones.py levels  # each consonant's level through time, next to two real readers

# Native CLI example (pure physical vocal tract):
cargo run --release --example say -- --voice female "Hello from TTS!" hello.wav
cargo run --release --example say -- --script "[female, excited] Hi! [deep] Hello." scene.wav
cargo run --release --example say -- --script "[female] That is ridiculous! [giggle] [deep] [hmm] Quite. [sigh]" sounds.wav
cargo run --release --example say -- --script "[female, laughing] You should have seen his face! [/laughing] [sigh=1.5s]" laughing.wav
cargo run --release --example say -- --sing "[bpm=112] C4:1=Shine E4:1=on G4:2=bright" song.wav

# Native CLI with the optional neural overlay
cargo run --release --example say -- --voice female --overlay overlays/neural.ttsn "Hello from neural TTS!" neural.wav
cargo run --release --example say -- --script --overlay overlays/neural.ttsn "[female] Guess what! [giggle] [deep] [chuckle] Tell me." neural_scene.wav
```

To deploy the demo to any static web host (Cloudflare Pages, Netlify, Vercel, S3, Apache/Nginx root, or a subfolder), upload the contents of **`dist/`** (`index.html`, `app.js`, `styles.css`, `tts.wasm`, `tts.js`, `tts.d.ts`, `_headers`, `profiles/`, `overlays/`). Every asset path inside `dist/` is `./`-relative so it works at `/` or in any subdirectory with zero server configuration. For physical voices with the shared speech filter, keep `dist/overlays/tract.ttso`. Omit `dist/overlays/` if you only want the built-in filter. Use HTTP compression for the smaller WASM transfer.

---

## License

TTS is created by [f2i.com](https://f2i.com) and released as open source under the [Apache License 2.0](LICENSE).

### Third-Party Data

`src/lexicon_common.txt` and `src/g2p_rules.txt` are derived offline from the CMU Pronouncing Dictionary (© Carnegie Mellon University, BSD 2-Clause — see `src/lexicon_common.LICENSE`). All synthesis, DSP, singing, scripting, and WebAssembly code is original to this project with zero runtime dependencies.
