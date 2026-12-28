// Connects the shared speech-to-speech demo, the menu and the "On this device" panel to this
// site. The demo itself is in ../speech-demo, and f2i-com/stt uses a pinned copy of it.
import { mount } from "../speech-demo/demo.js";
import { devicePanel } from "../speech-demo/panel.js";
import { Measurements } from "../speech-demo/measure.js";
import { setUpNav } from "../speech-demo/nav.js";
import { ANCHOR } from "../speech-demo/markup.js";
import { readAssets } from "../speech-demo/assets.js";

const assets = readAssets(new URL("./speech-assets.json", import.meta.url));

// The studio's engine. It is compiled once, and the demo's worker gets the compiled copy.
let module = null;
let studio = null;
let settle;
const settled = new Promise((done) => { settle = done; });
async function compile(url) {
  try {
    return await WebAssembly.compileStreaming(fetch(url));
  } catch {
    // Some hosts send .wasm with the wrong type, which rules out streaming.
    const response = await fetch(url);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return WebAssembly.compile(await response.arrayBuffer());
  }
}

setUpNav();
const demo = mount(document.querySelector(`#${ANCHOR} .sd`), {
  sizes: () => assets.sizes("demo"),
  defaultVoice: () => studio?.speaker || "",
  onSound: () => studio?.stop(),
  engines: {
    stt: () => assets.engine("stt"),
    async tts() {
      // Wait for the studio's own download instead of starting a second one beside it.
      await settled;
      return assets.engine("tts", { wasm: await module?.catch(() => null), model: studio?.model });
    },
  },
});

const measure = new Measurements();
document.getElementById("studioPanel").append(devicePanel({
  measure, engines: ["tts"], sizes: () => assets.sizes("studio"),
}));

let speaker = "";
const { connect } = globalThis.ttsSite;
Object.assign(globalThis.ttsSite, {
  /** Resolves to the compiled engine, or null so the studio loads it in its own way. */
  engine(url) {
    module = compile(url);
    return module.catch(() => null);
  },
  connect(api) {
    studio = api;
    connect(api);
    demo.voiceChanged();
    settle();
  },
  failed() {
    document.documentElement.dataset.failed = "1";
    settle();
  },
  playing: () => demo.quiet(),
  changed() {
    if (!studio || studio.speaker === speaker) return;
    speaker = studio.speaker;
    demo.voiceChanged();
  },
  ran: (run) => measure.ran("tts", run),
  loaded({ totalMs, backend, memory }) {
    const files = performance.getEntriesByType("resource").filter((r) => /\/(tts\.wasm|neural\.ttsn)(\?|$)/.test(r.name));
    const downloadMs = files.length ? Math.min(totalMs, files.reduce((sum, r) => sum + r.duration, 0)) : null;
    measure.loaded("tts", { downloadMs, startMs: totalMs - (downloadMs ?? 0), backend, memory });
  },
});
