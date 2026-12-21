//! One correlated vocal-fold trajectory per vowel. See tools/fit_vibration.py.
//! The decoder works on relative motion. It never replaces the selected
//! register, vowel duration, or the phase accumulator of the oscillator.
use super::phonation::character;
use super::source::Motion;
use super::tract_filter::{voice, Layer};
use super::{Frame, Gender, OnceLock, VoiceConfig};

const STEPS: usize = 13;
const CHANNELS: usize = 7;
const OUTPUTS: usize = STEPS * CHANNELS;
const MODES: usize = 16;

struct Model {
    input: Layer<20, 32>,
    output: Layer<32, { OUTPUTS + MODES }>,
    basis: Layer<MODES, OUTPUTS>,
}

fn model() -> &'static Model {
    static MODEL: OnceLock<Model> = OnceLock::new();
    MODEL.get_or_init(|| {
        let data: &[u8; 7360] = include_bytes!("vibration.bin");
        let mut bytes = std::hint::black_box(&data[..]);
        let input = Layer::read(&mut bytes);
        let output = Layer::read(&mut bytes);
        let basis = Layer::read(&mut bytes);
        assert!(bytes.is_empty());
        Model {
            input,
            output,
            basis,
        }
    })
}

fn features(vowel: &[Frame], last: bool, cfg: &VoiceConfig) -> [f32; 20] {
    let n = vowel.len();
    let a = &vowel[n / 5];
    let c = &vowel[n / 2];
    let b = &vowel[4 * n / 5];
    let pitch = |f: &Frame| 12. * (f.f0.max(50.) / cfg.pitch_hz).log2() as f32;
    let mut x = [0.; 20];
    x[..8].copy_from_slice(&character(cfg));
    x[8..].copy_from_slice(&[
        (n as f32 - 30.) / 16.,
        if vowel[0].stress == 1 { 1. } else { -1. },
        if last { 1. } else { -1. },
        pitch(c) / 6.,
        (pitch(b) - pitch(a)) / 3.,
        (2. * pitch(c) - pitch(a) - pitch(b)) / 4.5,
        (c.f1 as f32 - 550.) / 300.,
        (c.f2 as f32 - 1650.) / 800.,
        (b.f1 - a.f1) as f32 / 260.,
        (b.f2 - a.f2) as f32 / 600.,
        (voice(c) - 0.65) * 3.,
        (voice(b) - voice(a)) * 3.,
    ]);
    x.map(|v| v.clamp(-2., 2.))
}

// Use a separate random stream for each take. Four uniforms approximate
// a unit normal with bounded tails. No new noise is drawn during rendering.
fn draw(state: &mut u32) -> f32 {
    let mut sum = 0.;
    for _ in 0..4 {
        *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        sum += (*state as i32) as f32 * (0.8660254 / 2147483648.);
    }
    sum
}

fn predict(x: &[f32; 20], state: &mut u32, variation: f32) -> [f32; OUTPUTS] {
    let net = model();
    let h = net.input.forward(x).map(f32::tanh);
    let y = net.output.forward(&h);
    let z = std::array::from_fn(|i| {
        let sd = y[OUTPUTS + i].clamp(-1., 0.65).exp();
        draw(state) * sd * variation
    });
    let residual = net.basis.forward(&z);
    // Keep the glides and stress already supplied by the prosody model.
    // Attenuate the mean correction on pitch and level, retaining the
    // short departures from that mean that accompany changes of timbre.
    std::array::from_fn(|i| {
        let scale = match i % CHANNELS {
            0 => 0.063,
            1 => 0.198,
            _ => 1.,
        };
        y[i] * scale + residual[i]
    })
}

pub(super) fn apply(frames: &[Frame], motion: &mut [Motion], cfg: &VoiceConfig) {
    if cfg.whisper || cfg.expressiveness <= 0. || cfg.tract_detail <= 0. {
        return;
    }
    let Some(last) = frames.iter().rposition(|f| f.phone.is_vowel()) else {
        return;
    };
    #[cfg(feature = "dev-hooks")]
    let fixed_pitch = std::env::var_os("VS_F0_FILE").is_some();
    #[cfg(not(feature = "dev-hooks"))]
    let fixed_pitch = false;
    let female = cfg.gender == Gender::Female;
    let amount = (cfg.tract_detail as f32 / if female { 0.32 } else { 0.45 }).min(1.2)
        * cfg.expressiveness.min(1.) as f32;
    let variation = (2. * cfg.variation as f32).sqrt();
    // Vary the draw across phrases even at the default seed. Exclude
    // durations and pitch so those edits don't choose a different take.
    let mut rng = cfg.seed ^ 0x6af48569;
    let mut previous = None;
    for f in frames {
        if previous != Some((f.phone, f.word)) {
            rng = (rng ^ f.phone as u32).wrapping_mul(0x01000193);
            previous = Some((f.phone, f.word));
        }
    }
    let mut start = 0;
    while start <= last {
        let first = &frames[start];
        if !first.phone.is_vowel() {
            start += 1;
            continue;
        }
        let mut end = start + 1;
        while end <= last && frames[end].phone == first.phone && frames[end].word == first.word {
            end += 1;
        }
        let n = end - start;
        // Short vowels still own their place in the sequence so a
        // duration edit cannot reassign the next vowel's trajectory.
        rng = rng.wrapping_add(0x9e3779b9);
        // A full trajectory needs room to develop. Avoid compressing
        // the same movement into a brief, unstressed syllable.
        if n > 22 {
            let x = features(&frames[start..end], end > last, cfg);
            let mut local = rng;
            let path = predict(&x, &mut local, variation);
            let depth = ((n as f32 - 22.) / 14.).min(1.) * amount;
            for i in start + 1..end - 1 {
                let f = &frames[i];
                let m = &mut motion[i];
                // Interpolate the 8..92% interior. Taper both ends to the
                // unmodified pulse before the neighbouring consonant.
                let t = (i - start) as f32 / n as f32;
                let u = (t.min(1. - t) * 4.8).min(1.);
                let gain = depth * u * u * (3. - 2. * u) * ((voice(f) - 0.15) * 3.).clamp(0., 1.);
                let at = ((t - 0.08) / 0.84).clamp(0., 1.) * (STEPS - 1) as f32;
                let j = (at as usize).min(STEPS - 2);
                let delta = |k: usize| {
                    let v = j * CHANNELS + k;
                    let y = path[v] + (at - j as f32) * (path[v + CHANNELS] - path[v]);
                    y.clamp(-2., 2.) * gain
                };
                if !fixed_pitch {
                    let semitones = delta(0) * 0.164;
                    m.pitch_offset_hz +=
                        (f.f0 as f32 + m.pitch_offset_hz) * (2f32.powf(semitones / 12.) - 1.);
                }
                let db = delta(1) * 0.34;
                m.pressure = ((1. + m.pressure) * 10f32.powf(db / 20.) - 1.).clamp(-0.45, 0.6);
                let tilt = delta(2) * 0.7 - delta(3) * 1.6;
                // The simulated larynx responds to pressure and contact.
                // The neural source can also shape individual partials.
                m.firmness = (m.firmness - 0.072 * tilt).clamp(-2.6, 2.6);
                if !cfg.folds {
                    m.partials = [
                        0.7 * delta(2),
                        1.6 * delta(3),
                        2.4 * delta(4),
                        2.8 * delta(5),
                        0.21 * delta(6),
                    ];
                }
            }
        }
        if female && n > 21 && !cfg.articulation.is_empty() {
            super::vowel::apply(frames, motion, start, end, cfg);
        }
        start = end;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::{silent_tail_frame, Ph};

    fn held(cfg: &VoiceConfig, count: usize) -> Vec<Motion> {
        let mut frame = silent_tail_frame(160.);
        frame.phone = Ph::IY;
        frame.av = 0.85;
        frame.word = 0;
        let mut motion = vec![Motion::default(); count];
        apply(&vec![frame; count], &mut motion, cfg);
        motion
    }

    #[test]
    fn vibration_stays_inside_voiced_holds_and_respects_the_take() {
        for mut cfg in [VoiceConfig::male(), VoiceConfig::female()] {
            cfg.tract_detail = 0.5;
            let trajectory =
                |c: &VoiceConfig| held(c, 56).iter().map(|m| m.partials).collect::<Vec<_>>();
            let p = trajectory(&cfg);
            assert_eq!(p, trajectory(&cfg));
            assert_eq!(p[0], [0.; 5]);
            assert_eq!(p[55], [0.; 5]);
            assert!(p[8..44].windows(2).any(|w| w[0] != w[1]));
            assert!(p.iter().flatten().all(|v| v.abs() < 7.));
            cfg.seed = 113;
            assert_ne!(p, trajectory(&cfg));
            assert!(held(&cfg, 17).iter().all(|m| m.partials == [0.; 5]));
            cfg.variation = 0.;
            let regular = trajectory(&cfg);
            cfg.seed = 163;
            assert_eq!(regular, trajectory(&cfg));
            cfg.folds = true;
            let physical = held(&cfg, 56);
            assert!(physical.iter().any(|m| m.firmness != 0.));
            assert!(physical.iter().all(|m| m.partials == [0.; 5]));
            cfg.folds = false;
            cfg.whisper = true;
            assert!(trajectory(&cfg).iter().all(|p| *p == [0.; 5]));
            cfg.whisper = false;
            cfg.tract_detail = 0.;
            assert!(trajectory(&cfg).iter().all(|p| *p == [0.; 5]));
        }
    }

    #[test]
    fn lengthening_a_short_vowel_does_not_change_the_next_draw() {
        let mut cfg = VoiceConfig::female();
        cfg.tract_detail = 0.32;
        let render = |n| {
            let mut first = silent_tail_frame(180.);
            first.phone = Ph::IY;
            first.av = 0.7;
            let mut last = first.clone();
            last.phone = Ph::AA;
            let frames = [vec![first; n], vec![last; 44]].concat();
            let mut motion = vec![Motion::default(); frames.len()];
            apply(&frames, &mut motion, &cfg);
            motion[n + 20].partials
        };
        assert_ne!(render(15), [0.; 5]);
        assert_eq!(render(15), render(35));
    }
}
