use super::{
    silent_rest_frame, Frame, MelFrameMeta, VoiceConfig, FRAME_MS, HOP, SAMPLES_PER_FRAME,
};
use crate::plan::MINOR_BREAK;
use crate::render::Room;

/// A rise in pitch need not carry an equally strong increase in volume.
/// Ease the measured excess on voiced passages relative to this phrase's
/// register, so moving the pitch slider doesn't move the level as well.
pub(super) fn balance_accents(samples: &mut [f32], frames: &[MelFrameMeta], female: bool) {
    let mut sum = 0.0;
    let mut weight = 0.0;
    for frame in frames {
        sum += frame.f0_hz * frame.voicing;
        weight += frame.voicing;
    }
    if weight < 5.0 || sum <= 0.0 {
        return;
    }
    let center = sum / weight;
    // The higher voice gains more level as pitch rises. Compensate by
    // about 0.55 dB per semitone near its centre, 0.18 for the lower voice.
    let amount = if female { 1.10 } else { 0.36 };
    let mut gain = 1.0;
    for (hop, frame) in samples.chunks_mut(HOP).zip(frames) {
        // Stressed vowels tend to lose energy early, especially in the
        // lower voice. Move a little of the attack toward the release.
        let sustain = if frame.ph.is_vowel() && frame.stress == 1 {
            let tilt = if female { 0.11 } else { 0.19 };
            tilt * (frame.u - 0.5)
        } else {
            0.0
        };
        let shift = (amount * (1.0 - frame.f0_hz / center) + sustain).clamp(-0.14, 0.14);
        let target = 1.0 + frame.voicing * shift;
        // Smooth the gain across several glottal cycles.
        let next = gain + 0.40 * (target - gain);
        let step = (next - gain) / HOP as f32;
        for (j, x) in hop.iter_mut().enumerate() {
            *x *= gain + j as f32 * step;
        }
        gain = next;
    }
}

/// The female voice can lose level before finishing its final vowel.
/// Compare voiced vowel levels within this reading, leaving naturally
/// strong endings alone. Apply at most 2 dB before room and lip-sync.
pub(super) fn support_ending(samples: &mut [f32], frames: &[MelFrameMeta]) {
    let vowel = |f: &MelFrameMeta| f.ph.is_vowel() && f.voicing > 0.5;
    let Some(last) = frames.iter().rposition(vowel) else {
        return;
    };
    // About 160 ms of ending, with enough preceding speech for a baseline.
    if last < 35 {
        return;
    }
    let mut power = [0.0f32; 2];
    let mut count = [0; 2];
    for (i, frame) in frames.iter().enumerate().take(last + 1) {
        if !vowel(frame) {
            continue;
        }
        let bin = usize::from(i + 15 > last);
        let start = (i * HOP).saturating_sub(HOP / 2);
        if let Some(window) = samples.get(start..start + HOP) {
            power[bin] += window.iter().map(|x| x * x).sum::<f32>();
            count[bin] += 1;
        }
    }
    if count[0] < 10 || count[1] < 3 || power[1] < 1e-5 {
        return;
    }
    let ratio = (power[0] * count[1] as f32 / (power[1] * count[0] as f32)).sqrt();
    // Keep a natural fall of at least 1.9 dB. Ease the gain in and out
    // around the vowel so the trailing fricatives stay soft.
    let lift = (0.80 * ratio - 1.0).clamp(0.0, 0.258);
    if lift > 0.0 {
        let start = (last - 30) * HOP;
        for (j, x) in samples.iter_mut().skip(start).take(38 * HOP).enumerate() {
            let t = j as f32 / HOP as f32;
            let u = (t / 18.0).min((38.0 - t) / 8.0).min(1.0);
            *x *= 1.0 + lift * u * u * (3.0 - 2.0 * u);
        }
    }
}

/// Restore a little of the consonant band lost in the Mel reconstruction,
/// followed by the diffuse early reflections used by the physical voice.
/// Process before measuring lip-sync energy and setting the final gain.
pub(super) fn finish_chunk(samples: &mut [f32], cfg: &VoiceConfig) {
    let (wet, shelf) = if cfg.gender == crate::Gender::Male {
        (0.32, 4.55)
    } else {
        (0.46, 4.95)
    };
    let mut room = (cfg.room > 0.0).then(|| Room::new(wet * cfg.room));
    let gain = 10f64.powf((shelf + cfg.brightness) / 20.0) - 1.0;
    // First-order high shelf with a 2.6 kHz corner at the engine's 24 kHz.
    let a = 1.0 / (1.0 + (std::f64::consts::PI * 2600.0 / crate::SAMPLE_RATE as f64).tan());
    let (mut prev, mut high) = (0.0, 0.0);
    for frame in samples.chunks_exact_mut(SAMPLES_PER_FRAME) {
        let mut buf = [0.0; SAMPLES_PER_FRAME];
        for (dst, &sample) in buf.iter_mut().zip(frame.iter()) {
            let x = sample as f64;
            high = a * (x - prev) + (2.0 * a - 1.0) * high;
            prev = x;
            *dst = x + gain * high;
        }
        if let Some(room) = room.as_mut() {
            room.add_frame(&mut buf);
        }
        for (dst, y) in frame.iter_mut().zip(buf) {
            *dst = y as f32;
        }
    }
}

/// Allow a longer beat after a long thought. The current and next chunks
/// already have a tail and a lead-in, so only add the extra time here.
pub(crate) fn append_gap(
    samples: &mut Vec<f32>,
    frames: &mut Vec<Frame>,
    cfg: &VoiceConfig,
    punc: char,
    spoken_seconds: f64,
    variation: f64,
) {
    let extra = match punc {
        MINOR_BREAK => return,
        ',' => 0.06,
        ';' | ':' => 0.10,
        '…' => 0.23 + 0.04 * spoken_seconds.min(2.5),
        _ => 0.085 + 0.040 * spoken_seconds.min(4.5),
    };
    let gap = (extra * (1.0 + variation) * cfg.pauses / cfg.speed).clamp(0.0, 0.60);
    let count = (gap * crate::FRAME_RATE as f64).round() as usize;
    let start = frames.len();
    samples.resize(samples.len() + count * SAMPLES_PER_FRAME, 0.0);
    for i in start..start + count {
        frames.push(silent_rest_frame(
            i as f64 * FRAME_MS / 1000.0,
            cfg.pitch_hz,
        ));
    }

    // Fit an intake within the pause. Short replies and fast, close joins
    // stay quiet. The same physical breath works with or without the SFX bank.
    if crate::plan::is_continuation_mark(punc)
        || spoken_seconds < 2.8
        || count < 30
        || cfg.breaths <= 0.0
    {
        return;
    }
    let len = (count - 10).min(42);
    let offset = start + count - len - 4;
    let (pcm, inhale) = crate::script::render_inhale_cue(len as f64 * FRAME_MS, 0.5, cfg);
    let rms = (pcm.iter().map(|&x| x * x).sum::<f32>() / pcm.len() as f32).sqrt();
    let gain = 0.007 * cfg.breaths as f32 / rms.max(1e-5);
    // Fade both edges, including any residual room tail, over 5 ms.
    let last = pcm.len() - 1;
    for (i, x) in pcm.into_iter().enumerate() {
        let fade = i.min(last - i).min(SAMPLES_PER_FRAME) as f32 / SAMPLES_PER_FRAME as f32;
        samples[offset * SAMPLES_PER_FRAME + i] = x * gain * fade;
    }
    for (dst, mut src) in frames[offset..].iter_mut().zip(inhale) {
        src.t_sec = dst.t_sec;
        src.rms *= 0.25 * cfg.breaths;
        *dst = src;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vowel() -> MelFrameMeta {
        MelFrameMeta {
            ph: crate::phone::Ph::IY,
            word_idx: 0,
            clause_idx: 0,
            stress: 1,
            u: 0.5,
            f0_hz: 190.0,
            voicing: 1.0,
        }
    }

    #[test]
    fn accent_balance_is_smooth_bounded_and_independent_of_register() {
        for female in [false, true] {
            let mut frames = [vowel(); 32];
            let run = |frames: &[MelFrameMeta]| {
                let mut samples = vec![1.0; frames.len() * HOP];
                balance_accents(&mut samples, frames, female);
                samples
            };
            assert!(run(&frames).iter().all(|&x| x == 1.0));
            for f in &mut frames[16..] {
                f.f0_hz *= 2.0;
            }
            let samples = run(&frames);
            assert!(samples[15 * HOP] > 1.0 && samples[31 * HOP] < 1.0);
            assert!(samples.iter().all(|&x| (0.859..=1.141).contains(&x)));
            assert!(samples.windows(2).all(|x| (x[1] - x[0]).abs() < 0.001));
            for f in &mut frames {
                f.f0_hz *= 0.5;
            }
            assert_eq!(run(&frames), samples);
            for f in &mut frames {
                f.voicing = 0.0;
            }
            assert!(run(&frames).iter().all(|&x| x == 1.0));
        }
    }

    #[test]
    fn only_stressed_vowels_get_a_later_peak() {
        for female in [false, true] {
            let mut frames = [vowel(); 12];
            for (i, frame) in frames.iter_mut().enumerate() {
                frame.u = i as f32 / 11.0;
            }
            let run = |frames: &[MelFrameMeta]| {
                let mut samples = vec![1.0; frames.len() * HOP];
                balance_accents(&mut samples, frames, female);
                samples
            };
            let samples = run(&frames);
            assert!(samples[3 * HOP] < 1.0 && samples[11 * HOP] > 1.0);
            assert!(samples.iter().all(|&x| (0.859..=1.141).contains(&x)));
            for frame in &mut frames {
                frame.stress = 0;
            }
            assert!(run(&frames).iter().all(|&x| x == 1.0));
            for frame in &mut frames {
                frame.stress = 1;
                frame.ph = crate::phone::Ph::M;
            }
            assert!(run(&frames).iter().all(|&x| x == 1.0));
        }
    }

    #[test]
    fn ending_support_is_bounded_and_only_for_quiet_voiced_tails() {
        let mut frames = [vowel(); 64];
        let mut samples = vec![0.1; 64 * HOP];
        let strong = samples.clone();
        support_ending(&mut samples, &frames);
        assert_eq!(samples, strong);

        samples[46 * HOP..].fill(0.04);
        let quiet = samples.clone();
        support_ending(&mut samples, &frames);
        assert_eq!(samples[..33 * HOP], quiet[..33 * HOP]);
        assert!(samples[55 * HOP] > 0.049);
        assert!(samples.iter().zip(&quiet).all(|(s, q)| *s <= 1.259 * q));

        for frame in &mut frames[46..] {
            frame.voicing = 0.0;
        }
        samples.clone_from(&quiet);
        support_ending(&mut samples, &frames);
        assert_eq!(samples, quiet);
    }

    #[test]
    fn breath_fits_the_pause_and_preserves_rest_timing() {
        let gap = |seconds, punc, breaths| {
            let mut config = VoiceConfig::male();
            config.breaths = breaths;
            let mut pcm = vec![0.0; SAMPLES_PER_FRAME];
            let mut frames = vec![silent_rest_frame(0.0, config.pitch_hz)];
            append_gap(&mut pcm, &mut frames, &config, punc, seconds, 0.0);
            assert_eq!(pcm.len(), frames.len() * SAMPLES_PER_FRAME);
            for (i, frame) in frames.iter().enumerate() {
                assert_eq!(frame.word, -1);
                assert_eq!(frame.av, 0.0);
                assert!((frame.t_sec - i as f64 * 0.005).abs() < 1e-9);
            }
            pcm
        };
        let long = gap(4.0, '.', 0.25);
        let dry = gap(4.0, '.', 0.0);
        let short = gap(1.0, '.', 0.25);
        assert!(long.len() > short.len());
        assert_eq!(long.len(), dry.len());
        assert!(long.iter().any(|x| x.abs() > 0.001));
        assert!(long.iter().all(|x| x.abs() < 0.05));
        assert!(dry.iter().chain(&short).all(|&x| x == 0.0));
        assert!(gap(4.0, ',', 1.0).iter().all(|&x| x == 0.0));
        assert_eq!(gap(4.0, MINOR_BREAK, 1.0).len(), SAMPLES_PER_FRAME);
    }
}
