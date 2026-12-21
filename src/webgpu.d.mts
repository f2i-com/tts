import type { VoiceOptions } from "./tts.js";

export interface GPUOptions {
  /** Defaults to navigator.gpu. Pass null for CPU or a GPU from a Node WebGPU implementation. */
  gpu?: { requestAdapter(): Promise<unknown> } | null;
  onFallback?: (message: string) => void;
  /** Maximum wait for each initialization stage or each phrase, in milliseconds. */
  timeoutMs?: number;
}

export interface Synthesizer {
  readonly backend: "cpu" | "webgpu";
  readonly fallbackReason: string | null;
  speakWav(text: string): Promise<Uint8Array>;
  dispose(): Promise<void>;
}

export function createSynthesizer(
  wasmBytes: ArrayBuffer | Uint8Array, model: ArrayBuffer | Uint8Array,
  options?: GPUOptions & { voice?: string | VoiceOptions },
): Promise<Synthesizer>;
