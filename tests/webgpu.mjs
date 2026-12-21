// Default checks need no browser or dependency. With --gpu we additionally
// require a hardware adapter and compare the complete decoder against WASM.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { initSync, TTS } from "../pkg/tts.js";
import * as webgpu from "../pkg/webgpu.mjs";

const bytes = readFileSync(new URL("../pkg/tts.wasm", import.meta.url));
const model = readFileSync(new URL("../overlays/neural.ttsn", import.meta.url));
const speechOnly = Buffer.from(model.subarray(0, model.readUInt32LE(84) + 4));
speechOnly.writeUInt32LE(0, speechOnly.length - 4);
const create = options => webgpu.createSynthesizer(bytes, speechOnly, options);
const phrase = "Let’s book a haircut for Friday afternoon.";
initSync(bytes);
const voice = new TTS("female");
voice.loadOverlay(model);
const reference = voice.speakWav(phrase);

const cpu = await create({ gpu: null });
assert.equal(cpu.backend, "cpu");
assert.equal(cpu.fallbackReason, null);
assert.deepEqual(await cpu.speakWav(phrase), reference);
await assert.rejects(cpu.speakWav(null), TypeError);
await assert.rejects(create({ gpu: null, timeoutMs: -1 }), RangeError);
await assert.rejects(webgpu.createSynthesizer(bytes, model.subarray(0, 15), { gpu: null }));
const words = ["Short.", phrase];
const many = await Promise.all(words.map(text => cpu.speakWav(text)));
assert.deepEqual(many, words.map(text => voice.speakWav(text)));

for (const [requestAdapter, pattern] of [
  [async () => null, /adapter/],
  [async () => ({ info: { isFallbackAdapter: true } }), /adapter/],
  [async () => ({ isFallbackAdapter: true }), /adapter/],
  [async () => { throw new Error("No permission"); }, /permission/],
  [async () => ({ requestDevice: async () => { throw new Error("Device busy"); } }), /busy/],
  [() => new Promise(() => {}), /timed out/],
]) {
  const reports = [];
  const synth = await create({ gpu: { requestAdapter }, onFallback: msg => reports.push(msg), timeoutMs: 100 });
  assert.equal(synth.backend, "cpu");
  assert.match(synth.fallbackReason, pattern);
  assert.deepEqual(reports, [synth.fallbackReason]);
  assert.deepEqual(await synth.speakWav(phrase), reference);
  await synth.dispose();
  await assert.rejects(synth.speakWav(phrase), /disposed/);
}

// CI usually has no hardware adapter. Check the emitted graph, weight layout
// and phrase protocol there as well as on machines with real WebGPU.
{
  const { instance: { exports: w } } = await WebAssembly.instantiate(bytes, {});
  const upload = input => {
    const ptr = w.tts_alloc(input.length);
    new Uint8Array(w.memory.buffer, ptr, input.length).set(input);
    return [ptr, input.length];
  };
  const handle = w.tts_new(0, 0);
  assert.equal(w.tts_load_overlay(handle, ...upload(speechOnly)), 2);
  const hidden = model.readUInt32LE(8);
  const widths = [hidden];
  for (let i = 0; ; i++) {
    const result = w.tts_gpu_layer(handle, i);
    if (result === 0) break;
    assert.equal(result, 1);
    const json = new TextDecoder().decode(new Uint8Array(w.memory.buffer, w.tts_json_ptr(), w.tts_json_len()));
    const [kind, from, to, input, output, taps, mode] = JSON.parse(json);
    assert.equal(input, widths[from]);
    assert.notEqual(from, to);
    if (mode >= 2) assert.equal(output, widths[to]); // Residual has a live source.
    if (kind === "project") {
      assert.equal(w.tts_samples_len(), output * (taps * input + (mode === 3 ? 2 : 1)));
    } else {
      assert.equal(kind, "norm");
      assert.equal(input, output);
      assert.equal(w.tts_samples_len(), output * (taps ? taps + 3 : 2));
    }
    widths[to] = output;
  }
  assert.equal(widths[4], 1026);
  const text = new TextEncoder().encode(phrase);
  assert.equal(w.tts_gpu_start(handle, ...upload(text), false), 1);
  const frames = w.tts_samples_len() / hidden;
  assert.ok(frames > 0 && Number.isInteger(frames));
  w.tts_alloc_f32(frames * widths[4]);
  assert.equal(w.tts_gpu_next(), -1, "All-zero readback must fail");
  w.tts_gpu_cancel();
  assert.equal(w.tts_speak_wav(handle, ...upload(text)), 0);
  assert.ok(w.tts_bytes_len() > 44, "CPU still works after invalid GPU output");
  w.tts_drop(handle);
}

const absent = { requestAdapter: async () => null };
assert.equal(await voice.enableWebGPU(webgpu, { gpu: absent }), "cpu");
assert.deepEqual(await voice.speakAsync(phrase), voice.speak(phrase));
voice.disableWebGPU();

if (process.argv.includes("--gpu")) {
  const { create: createGPU } = await import(process.env.WEBGPU_MODULE || "webgpu");
  const gpu = createGPU([]);
  let device;
  const intercept = {
    async requestAdapter() {
      const adapter = await gpu.requestAdapter();
      assert.ok(adapter, "No GPU adapter");
      console.log("Adapter", adapter.info.vendor, adapter.info.architecture);
      return {
        info: adapter.info,
        async requestDevice() {
          device = await adapter.requestDevice();
          return device;
        },
      };
    },
  };

  const synth = await create({ gpu: intercept });
  assert.equal(synth.backend, "webgpu", synth.fallbackReason);
  const compare = (actual, expected) => {
    assert.equal(actual.length, expected.length);
    let power = 0;
    let diff = 0;
    for (let i = 0; i < actual.length; ++i) {
      power += expected[i] ** 2;
      diff += (actual[i] - expected[i]) ** 2;
    }
    const snr = 10 * Math.log10(power / diff);
    assert.ok(snr > 50, "SNR vs CPU " + snr + " dB");
    return snr;
  };
  const pcm = wav => new Int16Array(wav.buffer, wav.byteOffset + 44, (wav.byteLength - 44) / 2);
  const inputs = [...words, "Let's give this a try. How does it sound? That was fast!"];
  const results = await Promise.all(inputs.map(text => synth.speakWav(text)));
  for (let i = 0; i < inputs.length; ++i) {
    const expected = await cpu.speakWav(inputs[i]);
    assert.deepEqual(results[i].subarray(0, 44), expected.subarray(0, 44));
    const snr = compare(pcm(results[i]), pcm(expected));
    console.log("Speech", pcm(expected).length / 24000, "seconds,", snr.toFixed(1), "dB vs CPU");
  }
  assert.equal(synth.backend, "webgpu", synth.fallbackReason);
  await assert.rejects(synth.speakWav(42), TypeError);
  assert.equal(synth.backend, "webgpu");
  const medians = [];
  for (const engine of [cpu, synth]) {
    const runs = [];
    for (let i = 0; i < 7; i++) {
      const start = performance.now();
      await engine.speakWav(phrase);
      runs.push(performance.now() - start);
      globalThis.gc?.();
    }
    medians.push(runs.sort((a, b) => a - b)[3]);
  }
  assert.equal(synth.backend, "webgpu", synth.fallbackReason);
  console.log("Median CPU / GPU ms", ...medians.map(v => v.toFixed(1)));
  console.log("Warm ratio", (medians[0] / medians[1]).toFixed(2));
  device.destroy();
  assert.deepEqual(await synth.speakWav(phrase), reference);
  assert.equal(synth.backend, "cpu");
  assert.ok(synth.fallbackReason);
  await synth.dispose();

  // Same WASM instance, two independent voices, speech timing and dictionary.
  const other = new TTS("male");
  other.loadOverlay(model);
  other.addWord("zazzle", "Z AE1 Z AH0 L");
  const line = "Zazzle. Shall we try another sentence?";
  for (const t of [voice, other]) {
    assert.equal(await t.enableWebGPU(webgpu, { gpu, onFallback: console.error }), "webgpu");
  }
  const speakers = [voice, other];
  const actual = await Promise.all(speakers.map(t => t.speakAsync(line)));
  for (const [i, t] of speakers.entries()) {
    const expected = t.speak(line);
    assert.equal(t.backend, "webgpu");
    compare(actual[i].samples, expected.samples);
    assert.deepEqual(actual[i].words, expected.words);
    assert.deepEqual(actual[i].phones, expected.phones);
    assert.equal(actual[i].visemes.length, expected.visemes.length);
    assert.equal(actual[i].acoustics.length, expected.acoustics.length);
    t.configure({ whisper: true });
    assert.deepEqual(await t.speakAsync("A secret."), t.speak("A secret."));
    t.clearOverlay();
    assert.equal(t.backend, "cpu");
  }
  other.free();
}

voice.free();
await cpu.dispose();
console.log("WebGPU voice tests passed.");
