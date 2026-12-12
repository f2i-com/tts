# TTS (`tts.computer`)

**TTS** ([tts.computer](https://tts.computer)) is a human voice and singing synthesizer written in pure Rust and compiled to a **single self-contained WebAssembly file (`tts.wasm`)**.

TTS turns English text, dialogue scripts, or notes and lyrics into 24 kHz audio. The default physical synthesizer has no bundled weights, recordings or external dependencies. For neural speech on the client CPU, load **`neural.ttsn` (9.51 MiB)**. Both modes run locally in Rust or WebAssembly without a GPU or server.

- **Single-file self-contained `tts.wasm`** (~1.95 MB raw, ~670 KB gzipped) — **0 external WASM imports**, **0 bundled weights**, with the complete JavaScript `TTS` SDK baked directly inside `tts.wasm` itself (grab it from [GitHub Releases](https://github.com/f2i-com/tts/releases))
- **Two optional neural voices** with 141 vocal sound effects in a single 9.51 MiB [overlay](#optional-neural-voice--sfx-overlay-neuralttsn). The speech-only export is 9.06 MiB. The 185 KB Bark polish overlays (`male.ttso` / `female.ttso`) are also available for physical speech.
- **~400–500× faster than real time** in pure physical vocal-tract mode; outputs 24 kHz mono PCM or ready-to-save 16-bit WAV
- **Dynamic voice creation & reuse** (`TTS.randomVoice()`, `voice.randomize()`, `voice.registerVoice()`) — lock any parameters, randomize the rest within human anatomy, and reuse the voice across dialogue and song
- **Multi-voice scripted dialogue & singing** (`voice.speakScript()`, `voice.sing()`, `voice.singChorus()`) — inline speed, pitch, emotion styles, whispers, breaths, solo melodies, and 4-part harmonies
- **53 vocal sounds, ten of them kinds of laughter** (`[laugh]`, `[giggle]`, `[sigh]`, `[gasp]`, `[cough]`, `[hmm]`, `[uh-huh]`, `[shh]`, `[whistle]` …, or `voice.sound("laugh")`) — performed physically by the vocal tract by default, or rendered through **141 voice-matched neural SFX blueprints** when `neural.ttsn` is loaded; each for as long as you ask (`[laugh=3s]`), and a voice can laugh *while* it speaks (`[laughing]`, or the `laughter` setting)
- **200 Hz lip-sync visemes, F0–F3 acoustics, and word/phoneme timings** included with every utterance — locked 1:1 to exact neural token durations and real SFX audio energy when `neural.ttsn` is loaded

### New in v1.5.0 — Compact CPU voices

- The TTSN v4 overlay is 27.3% smaller than the original v1.4.0 file. It retains both speakers, all vocoder layers and the full set of sound effects. The updated engine loads versions 1 through 4.
- Pitch and tempo vary slightly across words and successive sentences. The default seed gives a repeatable reading. Set `variation: 0` to remove this drift. The voice keeps its pitch up through lists, gives low yes/no questions a gentle lift and stresses the changing words in short corrections such as “the **blue** one, not the **red** one.”
- The female neural voice gives flatter phrases more pitch movement and gives stressed vowels slightly more time. On falling phrases the last accent carries into the final vowel. A quiet ending gets up to 2 dB of support before the room effect. Wider pitch glides and rising questions retain their own contours. The standard female preset keeps its 190.5 Hz pitch setting and `expressiveness: 1.17`. Reduce `expressiveness` for a calmer reading.
- Both `...` and `…` mark a hesitation. A short confirmation such as “didn't you?” follows closely after a comma. A choice such as “tea, juice, or coffee?” ends with a falling pitch. Same-speaker style changes preserve sentence breaks in neural scripts. To specify the length of a break yourself, use a tag such as `[pause=350ms]`.
- The pronunciation planner uses nearby words to distinguish “Have you **read** it?” from “Can she **read** it?” and “We're **live**” from “We **live** here.” Custom pronunciations take priority when the context is ambiguous.
- The engine scales sentence breaks with the length of the thought and fits a soft breath inside longer pauses. Set `voice.configure({ breaths: 0, room: 0 })` for quiet pauses and a dry voice. These controls leave word timing intact. Use `pauses` to change the timing and `brightness` to adjust consonant clarity.
- Matrix operations process two outputs over four frames together on WASM SIMD128, x86-64 SSE and AArch64 NEON. The engine reuses temporary buffers between layers and reads the overlay directly from the WASM input buffer.

### Original v1.4 release

- **Optional neural voice and sound effects.** The v1.4 release introduced a FastPitch-ConvNeXt acoustic model, a four-layer PostNet and a quantized Vocos vocoder. The base WASM file contains no weights.
- **Voice-Matched Neural Laughter & Vocal Sound Effects (141 Blueprints).** Embedded inside `neural.ttsn` (~1.3 MB) are 141 multi-take, context-seeded, ASR-gated, active-RMS-calibrated vocal sound blueprints across 46 male / 45 female sounds (laughter, chuckles, giggles, guffaws, sighs, gasps, coughs, yawns, throat clears, shushes, reactions). Long repeatable laughs (`[laugh=3s]`) crossfade-stitch multiple takes in Mel space instead of slow-motion stretching, and `[laughing]` weaves a natural trailing chuckle with balanced loudness.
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

## Optional Neural Voice & SFX Overlay (`neural.ttsn`)

Pass the bytes from [`overlays/neural.ttsn`](overlays/neural.ttsn) to `voice.loadOverlay(bytes)` once per voice instance. Deploy the overlay with the engine from the same build. Older engines cannot read v4. Refresh cached copies of both files together.

| Mode | Model Asset | Extra Download | Client-CPU Speed (WASM SIMD128) | Best For |
|---|---|---:|---:|---|
| **Vocal tract (DSP)** *(default)* | None | **0 B** | **~400–500× RT** | Instant load, tiny footprint, singing, custom random vocal tracts, whispers |
| **Bark polish (`.ttso`)** | `male.ttso` / `female.ttso` | **185 KB** each | **~300× RT** | DSP speed & full voice controls with warmer studio spectral balance |
| **Neural voice + SFX (`.ttsn`)** | **`neural.ttsn`** | **9.51 MiB** (9.49 MiB gzip) | See CPU measurements below | Two voices, neural laughter, sighs, gasps, coughs and reactions with lip-sync |
| **Neural speech only** | `neural-speech.ttsn` | **9.06 MiB** | Same speech engine | Identical speech weights, explicit sound cues use the physical synthesizer |

> **Notes on behavior when `neural.ttsn` is loaded:**
> - One single file (`neural.ttsn`) covers **both male and female voices** plus **141 neural SFX blueprints** (`laugh`, `chuckle`, `giggle`, `guffaw`, `sigh`, `gasp`, `cough`, `ahem`, `yawn`, `shh`, `hmm`, reactions, etc.).
> - Neural speech responds to `pitchHz`, `speed`, `expressiveness`, `pauses`, `breaths`, `variation`/`seed`, `room`, `brightness`, `volume` and `laughter`. The automatic breath uses the physical renderer and works in the speech-only export.
> - Whispers (`[whisper]`), singing (`sing` / `singChorus`), and mechanical mouth sounds (`whistle`, `fweet`, `tsk`, `brr`, `raspberry`, `snore`) automatically fall back to the physical vocal-tract synthesizer — so full mixed dialogue scripts work seamlessly.
> - Call `voice.clearOverlay()` at any time to switch back to pure physical DSP without reloading WASM.

### Smaller speech-only export

Download `neural-speech.ttsn` from the [v1.5.0 release](https://github.com/f2i-com/tts/releases/tag/v1.5.0) to omit the sound bank. To generate the same file locally after building the package, run this command using the Python standard library.

```sh
python tools/pack_neural.py --speech-only overlays/neural.ttsn pkg/neural-speech.ttsn
```

Load the resulting file with the same API. Explicit sound cues such as `[laugh]` use the physical renderer. The automatic neural chuckle at the end of `[laughing]` speech requires the full bank.

### Preparing and fine-tuning the compact model

For deployment, use the tuned `overlays/neural.ttsn` in this checkout. To make the v4 **starting weights** for training, get the original `overlays/neural.ttsn` from the `v1.4.0` tag and run `python tools/pack_neural.py original.ttsn base.ttsn` with NumPy installed. The packer keeps the trained INT4 codes, indexes group scales, refits lower-precision row weights, and uses half precision for floating-point tensors. It encodes six-bit Mel values as differences from a prediction based on adjacent times and frequencies. The v4 format uses rANS for integer codes and larger scale-index arrays, with variable-length frequency tables. The engine decodes them once when loading the overlay. Synthesis requires no Python or external libraries.

The current overlay was fine-tuned in three rounds using the local Qwen3-TTS 1.7B CustomVoice model with Ryan and Serena. The first round used 200 English sentence pairs. We added 255 new pairs for the second round, training both voices on 364 pairs and holding out 91. The third round added 265 pairs, bringing the total to 720 sentences read by both voices. We fitted the model on 576 sentences and reserved 144 for validation.

The model learns timing, relative pitch and loudness. The duration fit also uses the spacing between neighbouring vowel centres within a phrase. It removes the typical speed difference for each recording so that the fit can learn where a speaker lingers and where they hurry. The fit couples the ends of adjacent speech sounds to smooth transitions and skips pauses. A separate PostNet adjustment restores a little high-frequency detail where both voices consistently fall below the corresponding reference recordings.

Across the three training rounds, the speaker embeddings, voicing output, vocoder and sound bank stay fixed. The client needs no reference audio or Qwen installation. The engine eases large jumps in volume on high notes, softens deep falls in the lower voice and gives full yes/no questions more lift than short confirmation tags. After shaping a phrase, the engine expands the female pitch range slightly. Both voices sustain a little more pitch through exclamations, tapering the adjustment on notes that are already high.

To fit another set of reference readings, install NumPy, SciPy and SoundFile. Put a JSON array of at least five distinct English sentences in `references/lines.json` with matching `male_000.wav`, `female_000.wav`, `male_001.wav`, `female_001.wav` and so on. Use clean, matched readings at 24 kHz. Training skips the PostNet adjustment if a training recording has a sample rate below 22.05 kHz. Then run

```sh
cargo build --release --features dev-hooks --example say
python tools/fit_prosody.py base.ttsn references tuned.ttsn
```

The tool reserves every fifth sentence for both voices. It prints prediction errors on these examples after rounding the weights to half precision. Compare the rendered voices on fresh text before deploying a new fit. The error report measures agreement with the reference contours. Listener preference needs a separate comparison.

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

// Switch back to pure physical vocal-tract DSP anytime:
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
| `tractLengthCm` | `12.2–21.5` | Vocal-tract length; shorter raises formants (male ≈ `17.0`, female ≈ `14.2`) |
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

For speech quality comparisons with the repository evaluation tools, build `cargo build --release --example say` and use `python tools/eval.py score --tag compact --say="--overlay overlays/neural.ttsn"`. See `tools/eval.py` for reference recordings and scoring model requirements.

### Historical release benchmarks

The v1.4 column below refers to the original TTSN v2 overlay. The table compares past releases on held-out sentences against human recordings (`tools/eval.py` and `tools/closeness.py`).

| Metric (male / female) | Original Port | TTS v1.0 | TTS v1.2 | TTS v1.3 (DSP) | **TTS v1.4 + `neural.ttsn`** | Human Recordings |
|---|---|---|---|---|---|---|
| Phoneme error rate — unseen DEV (`arctic/harvard/style`) | 38% / 44% | 9% / 8% | 7% / 7% | 8% / 7% | **5.3% / 5.0%** | 6–10% |
| Phoneme error rate — blind unseen (`heldout/fresh30`) | — | — | 7% / 7% | 5.4% / 6.2% | **3.5% / 3.4%** | 6–9% |
| Predicted naturalness, UTMOS 1–5 — unseen DEV | 2.69 / 2.38 | 3.55 / 3.59 | 3.78 / 3.78 | 3.91 / 3.97 | **4.29 / 4.35** | 4.3–4.4 |
| Predicted naturalness, UTMOS 1–5 — blind unseen | — | — | 3.77 / 3.86 | 4.05 / 4.06 | **4.28 / 4.32** | 4.3–4.4 |
| Signal quality, SQUIM — blind unseen | — | — | 3.79 / 4.15 | 4.21 / 4.78 | **4.53 / 4.21** | 4.5–4.9 |
| Client-CPU WASM SIMD128 speed | — | ~400× RT | ~400× RT | ~450× RT | **12.8× RT** (15.4× SFX) | — |

The step from v1.0 comes from how words are weighted (pronouns and auxiliaries no longer accented and dwelt on), a duration model refitted for it, compact /k g/ bursts and steadier loudness from word to word. Those held-out sentences were looked at while it was made; on 30 further sentences that no tuning has seen, the same step is +0.03 / +0.08 naturalness and 1.8 / 2.6 points fewer misheard sounds.

The step from v1.1 to v1.2 comes from looking inside the sounds rather than at whole sentences (`tools/phones.py`): the level through every consonant, and the formants of every vowel and glide, in two readers and in the synthesizer on up to 300 of the same sentences. Where both readers differed from the synthesizer in the same way, the rule was changed and kept only if the two judges above agreed (several faithful changes were not kept: unreleased stops before consonants lost intelligibility, louder nasals lost naturalness). On 30 newly written sentences that none of it has seen, the step is +0.17 / +0.09 naturalness and 2.0 / 0.0 points fewer misheard sounds.

The step from v1.2 to v1.3 separates the voiced tract path from lip/tooth turbulence so that per-gender 10-band tone curves and 4-section causal phase dispersion (~1 ms round-trip tract delay) warm and disperse the glottal harmonics without dulling bursts, turns on open-phase subglottal tracheal coupling and breath-group pitch declination, aligns the `F4/F5/F6` laryngeal speaker's formant cluster, and refines rhotic `[ɚ]` offglides, `/ɑr/` vs `/ɑ/`, coda `/l r/` coarticulation, and `/tr/`/`/spr/` stop clusters. On 20 blind unseen held-out sentences both voices cross 4.05 UTMOS (5.4% / 6.2% PER), and on 40 conversational sentences they reach 3.93 / 3.99 UTMOS, 4.21 / 4.78 SQUIM, and 7.7% / 9.4% zero-LM word error rate.

The step from v1.3 to v1.4 keeps `tts.wasm` 100% pure vocal-tract synthesis by default (with faster blocked velvet-noise room rendering, branch-free mirrored 2-mass vocal-fold FIR, and long-clause syntactic phrasing splits) while adding an optional pure-Rust client-CPU neural voice + vocal SFX runtime (`overlays/neural.ttsn`, 13.07 MB raw / 11.56 MB gzipped, plus 185 KB `.ttso` Bark polish overlays). Trained on 2,448 clean studio utterances aligned to exact Rust `Plan` tokens with Speech+SFX teacher-distilled `INT4_g32` QAT `Vocos-24kHz`, `neural.ttsn` delivers **4.29 / 4.35** unseen DEV and **4.28 / 4.32** blind UTMOS, **4.53 / 4.21** blind SQUIM, **3.5% / 3.4%** blind PER, 141 ASR-gated voice-matched SFX blueprints, and ~18 ms word-locked lip-sync at **~12.8× real time** on client CPU in WASM SIMD128.

---

## Build, Test & Static Hosting Deployment

Requires Rust (with `rustup target add wasm32-unknown-unknown`) and Node.js 18+:

```sh
npm run build      # builds pkg/ AND an upload-ready static site in dist/ (including overlays/)
npm test           # runs Rust release unit tests + Node WASM smoke tests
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

To deploy the demo to any static web host (Cloudflare Pages, Netlify, Vercel, S3, Apache/Nginx root, or a subfolder), upload the contents of **`dist/`** (`index.html`, `app.js`, `styles.css`, `tts.wasm`, `tts.js`, `tts.d.ts`, `_headers`, `profiles/`, `overlays/`). Every asset path inside `dist/` is `./`-relative so it works at `/` or in any subdirectory with zero server configuration. Omit `dist/overlays/` if you only want the zero-model ~2 MB physical vocal-tract bundle.

---

## License

TTS is created by [f2i.com](https://f2i.com) and released as open source under the [Apache License 2.0](LICENSE).

### Third-Party Data

`src/lexicon_common.txt` and `src/g2p_rules.txt` are derived offline from the CMU Pronouncing Dictionary (© Carnegie Mellon University, BSD 2-Clause — see `src/lexicon_common.LICENSE`). All synthesis, DSP, singing, scripting, and WebAssembly code is original to this project with zero runtime dependencies.
