import assert from "node:assert/strict";
import fs from "node:fs";

// Exercise the same speech object an avatar would sample from its playback clock.
export function checkPhysicalLipSync(TTS, overlay) {
  const line = "Bob moved my blue map.";
  for (const id of ["male", "female", "basil", "cedar", "ivy", "kit", "mara", "pippa"]) {
    const profile = new URL(`../profiles/qwen_${id}.json`, import.meta.url);
    const voice = new TTS(JSON.parse(fs.readFileSync(profile)));
    const plain = voice.speak(line);
    voice.loadOverlay(overlay);
    const speech = voice.speak(line);
    voice.free();

    const { words, phones, visemes, visemeFields, visemeRate, samples, sampleRate } = speech;
    assert.equal(samples.length, plain.samples.length, id);
    assert.notDeepEqual(samples, plain.samples, id);
    assert.deepEqual(words, plain.words, id);
    assert.deepEqual(phones, plain.phones, id);
    assert.deepEqual(visemes, plain.visemes, id);
    assert.deepEqual(words.map(w => w.word), ["bob", "moved", "my", "blue", "map"], id);
    for (const track of [words, phones]) {
      assert.ok(track.every(({ start, end }, i) =>
        start >= (i ? track[i - 1].end : 0) && end > start && end <= speech.duration), id);
    }
    assert.equal(visemeRate, 200, id);
    const frames = visemes.length / visemeFields.length;
    assert.equal(frames * sampleRate, samples.length * visemeRate, id);
    assert.ok(visemes.every(x => x >= 0 && x <= 1), id);

    const middle = phone => {
      const span = phones.find(p => p.phone === phone);
      assert.ok(span?.ipa, `${id} missing ${phone}`);
      return (span.start + span.end) / 2;
    };
    const mouth = (phone, field) => {
      const frame = Math.floor(middle(phone) * visemeRate);
      const channel = visemeFields.indexOf(field);
      assert.ok(channel >= 0, field);
      return visemes[frame * visemeFields.length + channel];
    };
    assert.ok(mouth("M", "lipClose") > 0.75 && mouth("P", "lipClose") > 0.75, id);
    assert.ok(mouth("UW", "lipRound") > 0.75 && mouth("UW", "lipClose") < 0.25, id);
    assert.ok(mouth("AA", "jaw") > 0.7 && mouth("AA", "lipRound") < 0.25, id);

    // Compare 20 ms of actual audio at the open vowel and the quiet stop closure.
    const power = phone => {
      const sample = Math.round(middle(phone) * sampleRate);
      const radius = Math.round(0.01 * sampleRate);
      return samples.subarray(sample - radius, sample + radius).reduce((sum, x) => sum + x * x, 0);
    };
    assert.ok(power("AA") > 4 * power("P"), `${id} sound at vowel vs. closure`);
  }
}
