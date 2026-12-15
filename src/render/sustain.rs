//! Predict a smooth within-vowel trajectory before driving either larynx.
//! The model is shared by both physical profiles. See tools/fit_sustain.py.
use super::source::Motion;
use super::tract_filter::{voice, Layer};
use super::{Frame, Gender, OnceLock, Ph, VoiceConfig};

struct Model {
    input: Layer<18, 24>,
    output: Layer<24, 8>,
}

fn model() -> &'static Model {
    static MODEL: OnceLock<Model> = OnceLock::new();
    MODEL.get_or_init(|| {
        let data: &[u8; 880] = include_bytes!("sustain.bin");
        // Decode the packed bytes once. Avoid embedding an extra copy of
        // the decoded matrices in optimized WebAssembly instructions.
        let mut bytes = std::hint::black_box(&data[..]);
        let input = Layer::read(&mut bytes);
        let output = Layer::read(&mut bytes);
        assert!(bytes.is_empty());
        Model { input, output }
    })
}

pub(super) fn features(
    frames: &[Frame],
    start: usize,
    end: usize,
    last: usize,
    female: bool,
) -> [f32; 18] {
    let n = end - start;
    let a = &frames[start + n / 5];
    let c = &frames[start + n / 2];
    let b = &frames[start + 4 * n / 5];
    let pitch = |f: &Frame| 12.0 * (f.f0.max(50.0) as f32).log2();
    let reference = if female { 195.5f32 } else { 104. };
    [
        if female { 1. } else { -1. },
        (n as f32 - 30.) / 16.,
        if frames[start].stress == 1 { 1. } else { -1. },
        if end > last { 1. } else { -1. },
        (pitch(c) - 12. * reference.log2()) / 6.,
        (pitch(b) - pitch(a)) / 3.,
        (pitch(c) - 0.5 * (pitch(a) + pitch(b))) / 1.5,
        (c.f1 as f32 - 550.) / 320.,
        (c.f2 as f32 - 1650.) / 800.,
        (c.f3 as f32 - 2600.) / 600.,
        (b.f1 - a.f1) as f32 / 250.,
        (b.f2 - a.f2) as f32 / 450.,
        (b.f3 - a.f3) as f32 / 380.,
        voice(&frames[start.saturating_sub(5)]) * 2. - 1.,
        voice(&frames[(end + 4).min(frames.len() - 1)]) * 2. - 1.,
        (voice(b) - voice(a)) * 3.,
        (voice(c) - 0.85) * 5.,
        2. * start as f32 / frames.len() as f32 - 1.,
    ]
    .map(|v| v.clamp(-2., 2.))
}

fn predict(frames: &[Frame], start: usize, end: usize, last: usize, female: bool) -> [f32; 8] {
    let input = features(frames, start, end, last, female);
    let net = model();
    net.output
        .forward(&net.input.forward(&input).map(f32::tanh))
}

// Signed Hz, indexed by speaker, monophthong and resonance. See
// tools/fit_vowel_glide.py. Diphthongs already have moving targets.
fn glide(phone: Ph, female: bool) -> Option<&'static [u8]> {
    const COUNT: usize = Ph::ER as usize - Ph::IY as usize + 1;
    const DATA: &[u8; 2 * COUNT * 6] = include_bytes!("glide.bin");
    let index = (phone as usize).checked_sub(Ph::IY as usize)?;
    if index >= COUNT {
        return None;
    }
    let offset = 6 * (index + usize::from(female) * COUNT);
    Some(&DATA[offset..offset + 6])
}

pub(super) fn apply(frames: &[Frame], motion: &mut [Motion], cfg: &VoiceConfig) {
    if cfg.whisper || cfg.expressiveness <= 0. || cfg.tract_detail <= 0. {
        return;
    }
    let Some(last) = frames.iter().rposition(|f| f.phone.is_vowel()) else {
        return;
    };
    let female = cfg.gender == Gender::Female;
    let amount = (cfg.tract_detail as f32 / if female { 0.32 } else { 0.45 }).min(1.2)
        * cfg.expressiveness.min(1.) as f32;
    // A file supplied for calibration already specifies every pitch sample.
    let pitch_gain = if female { 0.48 } else { 0.65 };
    #[cfg(feature = "dev-hooks")]
    let pitch_gain = if std::env::var_os("VS_F0_FILE").is_some() {
        0.
    } else {
        pitch_gain
    };
    let mut start = 0;
    while start <= last {
        if !frames[start].phone.is_vowel() {
            start += 1;
            continue;
        }
        let mut end = start + 1;
        while end <= last
            && frames[end].phone == frames[start].phone
            && frames[end].word == frames[start].word
        {
            end += 1;
        }
        let n = end - start;
        // Fade in from 85 to 165 ms. Fit one trajectory for the whole
        // vowel so no state resets when a streaming buffer ends mid-hold.
        if n > 17 {
            let v = predict(frames, start, end, last, female);
            let strength = amount * ((n as f32 - 17.) / 16.).min(1.);
            let centre = frames[start + n / 2].f0.max(50.);
            let drift = glide(frames[start].phone, female);
            // Diphthongs carry more of the learned change as a pitch glide.
            let pitch_scale = if drift.is_none() { 1.15 } else { 0.94 };
            for i in start..end {
                let f = &frames[i];
                let m = &mut motion[i];
                let u = (2. * (i - start) as f32 + 1.) / n as f32 - 1.;
                let t = u * std::f32::consts::PI;
                let edge = ((1. - u.abs()) * 2.1).min(1.);
                let mix = edge * edge * (3. - 2. * edge) * strength;
                // The three basis functions match the training projection:
                // overall slope, central arch, then a change in slope.
                let slope = (0.5 * t).sin();
                let arch = t.cos();
                if let Some(row) = drift.filter(|_| i > start && i + 1 < end) {
                    // The fitted shoulders are a quarter and three quarters
                    // through the vowel. Taper each correction at the joins.
                    let level = mix * 1.75;
                    for (k, hz) in [f.f1, f.f2, f.f3].into_iter().enumerate() {
                        let rise = row[2 * k] as i8 as f32;
                        let curve = row[2 * k + 1] as i8 as f32;
                        let offset = level
                            * (rise * (slope * std::f32::consts::SQRT_2)
                                + curve * (arch - 1. / 3.));
                        let limit = 0.085 * hz.max(0.) as f32;
                        m.formant_offset_hz[k] = offset.clamp(-limit, limit);
                    }
                }
                let accent = (12. * (f.f0.max(50.) / centre).log2()) as f32;
                // Concentrate a little more
                // of the predicted movement in the body of the vowel.
                let motion_slope = slope + 0.24 * t.sin();
                let residual = 2. * v[0] * motion_slope + v[1] * arch + v[2] * (2. * t).sin();
                // The last nucleus already carries the phrase release.
                // Avoid doubling its descent on a sustained final vowel.
                let gain = if end > last { 0.38 } else { 0.86 };
                let pitch = pitch_gain * (residual + gain * accent) * pitch_scale;
                let pressure = (3. * v[3] * slope + 2. * v[4] * arch) * 0.19;
                let tilt = (4. * v[5] * slope + 3. * v[6] * arch) * 0.58 - pressure * 0.48;
                let air = (-v[7]).clamp(0., 1.1) * 0.7;
                let pitch_shift = pitch.clamp(-2., 2.) * mix;
                // Scale the existing pressure ratio in dB. Ease the closure
                // and increase leakage as the upper harmonics subside.
                m.pitch_offset_hz = f.f0 as f32 * (2f32.powf(pitch_shift / 12.) - 1.);
                m.pressure =
                    ((1. + m.pressure) * 10f32.powf(pressure.clamp(-3.5, 3.5) * mix / 20.) - 1.)
                        .clamp(-0.42, 0.55);
                let release = tilt.clamp(-3.5, 3.5) * mix;
                m.firmness = (m.firmness - 0.32 * release).clamp(-2.5, 2.5);
                m.laxity = 0.042 * release;
                m.softness = (m.softness + 0.044 * release + 0.16 * air * mix).clamp(0., 0.55);
                m.air *= 1. + (1.6 * air + 0.11 * release) * mix;
            }
        }
        start = end;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::silent_tail_frame;

    fn vowel(cfg: &VoiceConfig) -> Frame {
        let mut f = silent_tail_frame(cfg.pitch_hz);
        f.phone = Ph::UW;
        f.stress = 1;
        f.f0 = cfg.pitch_hz;
        f.av = 0.95;
        f
    }

    #[test]
    fn modulates_long_vowels_without_crossing_word_boundaries() {
        for mut cfg in [VoiceConfig::male(), VoiceConfig::female()] {
            cfg.tract_detail = 0.4;
            // Identical vowels in neighbouring words must remain separate.
            let mut frames = vec![vowel(&cfg); 64];
            for f in &mut frames[..16] {
                f.word = 0;
            }
            for f in &mut frames[16..] {
                f.word = 1;
            }
            frames.push(silent_tail_frame(cfg.pitch_hz));
            let mut motion = vec![Motion::default(); frames.len()];
            apply(&frames, &mut motion, &cfg);
            for i in (0..16).chain([64]) {
                assert_eq!(motion[i].pitch_offset_hz, 0.);
                assert_eq!(motion[i].pressure, 0.);
            }
            assert!(motion[16..64].iter().any(|m| m.pitch_offset_hz.abs() > 0.1));
            assert!(motion[16..64].iter().any(|m| m.pressure.abs() > 0.001));
            assert!(motion[16..64].iter().any(|m| m.firmness.abs() > 0.001));
            for m in &motion[16..64] {
                assert!(
                    (12.0 * (1. + f64::from(m.pitch_offset_hz) / cfg.pitch_hz).log2()).abs()
                        <= 2.401
                );
            }
        }
    }

    #[test]
    fn resonance_changes_are_bounded_and_stop_at_diphthongs() {
        for mut cfg in [VoiceConfig::female(), VoiceConfig::male()] {
            cfg.tract_detail = 1.;
            let mut frames = vec![vowel(&cfg); 80];
            for f in &mut frames[..40] {
                f.phone = Ph::IY;
            }
            for f in &mut frames[40..] {
                f.phone = Ph::EY;
            }
            let mut motion = vec![Motion::default(); frames.len()];
            apply(&frames, &mut motion, &cfg);
            assert!(motion[..40]
                .iter()
                .any(|m| m.formant_offset_hz[2].abs() > 2.));
            for (m, f) in motion[..40].iter().zip(&frames) {
                for (delta, hz) in m.formant_offset_hz.into_iter().zip([f.f1, f.f2, f.f3]) {
                    assert!(delta.abs() <= 0.085 * hz as f32);
                }
            }
            for i in [0, 39] {
                assert_eq!(motion[i].formant_offset_hz, [0.; 3]);
            }
            assert!(motion[40..].iter().all(|m| m.formant_offset_hz == [0.; 3]));
        }
    }

    #[test]
    fn disabled_controls_leave_held_vowels_untouched() {
        for (detail, expression, whisper) in [(0., 1., false), (1., 0., false), (1., 1., true)] {
            let mut cfg = VoiceConfig::female();
            cfg.tract_detail = detail;
            cfg.expressiveness = expression;
            cfg.whisper = whisper;
            let frames = vec![vowel(&cfg); 60];
            let mut motion = vec![Motion::default(); frames.len()];
            apply(&frames, &mut motion, &cfg);
            assert!(motion.iter().all(|m| m.pitch_offset_hz == 0.));
            assert!(motion.iter().all(|m| m.formant_offset_hz == [0.; 3]));
            assert!(motion.iter().all(|m| m.pressure == 0. && m.firmness == 0.));
        }
    }
}
