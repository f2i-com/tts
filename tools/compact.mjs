/** Render with the exports of pkg/tract-compact.wasm, returning independent 24 kHz PCM. */
export function renderCompact(w, profile, text) {
  const input = new TextEncoder().encode(JSON.stringify(profile) + "\n" + text);
  const ptr = w.input(input.length);
  new Uint8Array(w.memory.buffer, ptr, input.length).set(input);
  const count = w.speak();
  if (!count) throw Error("Enter a valid voice and some words to speak.");
  return new Float32Array(w.memory.buffer, w.samples(), count).slice();
}
