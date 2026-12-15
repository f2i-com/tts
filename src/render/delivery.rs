//! Syllable-centred controls for both physical larynges. See tools/fit_delivery.py.
use super::source::Motion;
use super::tract_filter::Layer;
use super::{sustain, Frame, Gender, OnceLock, Ph, VoiceConfig};

struct Model {
    input: Layer<26, 32>,
    output: Layer<32, 8>,
}

fn model() -> &'static Model {
    static MODEL: OnceLock<Model> = OnceLock::new();
    MODEL.get_or_init(|| {
        let data: &[u8; 1408] = include_bytes!("delivery.bin");
        // Decode the packed bytes once. Avoid embedding an extra copy of
        // the decoded matrices in optimized WebAssembly instructions.
        let mut bytes = std::hint::black_box(&data[..]);
        let input = Layer::read(&mut bytes);
        let output = Layer::read(&mut bytes);
        assert!(bytes.is_empty());
        Model { input, output }
    })
}

type Span = (usize, usize);

fn neighbour(frames: &[Frame], current: Span, other: Option<Span>) -> [f32; 4] {
    let (a, b) = current;
    if let Some((c, d)) = other {
        let gap = if c < a { a - d } else { c - b };
        if gap <= 40 && frames[a].clause_idx == frames[c].clause_idx {
            let f0 = |i: usize| frames[i].f0.max(50.) as f32;
            return [
                12. * (f0((c + d) / 2) / f0((a + b) / 2)).log2() / 5.,
                (gap as f32 - 10.) / 15.,
                ((d - c) as f32 - 20.) / 12.,
                if frames[c].stress == 1 { 1. } else { -1. },
            ]
            .map(|x| x.clamp(-2., 2.));
        }
    }
    [0., 2., 0., 0.]
}

pub(super) fn apply(frames: &[Frame], motion: &mut [Motion], cfg: &VoiceConfig) {
    if cfg.whisper || cfg.tract_detail <= 0. || cfg.expressiveness <= 0. {
        return;
    }
    let mut spans = Vec::new();
    let mut i = 0;
    while i < frames.len() {
        let start = i;
        i += 1;
        if !frames[start].phone.is_vowel() {
            continue;
        }
        while i < frames.len()
            && frames[i].phone == frames[start].phone
            && frames[i].word == frames[start].word
        {
            i += 1;
        }
        spans.push((start, i));
    }
    let Some(&(_, end)) = spans.last() else {
        return;
    };
    let net = model();
    let female = cfg.gender == Gender::Female;
    let amount = (cfg.tract_detail as f32 / if female { 0.32 } else { 0.45 }).min(1.2)
        * cfg.expressiveness.min(1.) as f32;
    let mut drive = vec![[0f32; 3]; frames.len()];
    for (k, &(a, b)) in spans.iter().enumerate() {
        let n = b - a;
        if n < 9 {
            continue;
        }
        let mut input = [0.; 26];
        input[..18].copy_from_slice(&sustain::features(frames, a, b, end - 1, female));
        input[18..22].copy_from_slice(&neighbour(
            frames,
            (a, b),
            k.checked_sub(1).map(|j| spans[j]),
        ));
        input[22..].copy_from_slice(&neighbour(frames, (a, b), spans.get(k + 1).copied()));
        let v = net
            .output
            .forward(&net.input.forward(&input).map(f32::tanh));
        let scale = amount * ((n as f32 - 6.) / 8.).min(1.);
        let centre = frames[(a + b) / 2].f0.max(50.);
        // Retain a little of the original accent. The last vowel already
        // has a phrase-ending rise or fall, so do not amplify it again.
        let accent_gain = if b == end { 0. } else { 0.36 };
        let slope_gain = if b == end { 0.78 } else { 0.60 };
        for t in a..b {
            // The shoulders are at 23% and 77% of the vowel. The basis
            // functions have zero mean at the three training anchors.
            let u = ((t - a) as f32 + 0.5) / n as f32;
            let slope = ((u - 0.5) * std::f32::consts::PI).sin() / 0.750111;
            let arch = 2. / 3. - slope * slope;
            let accent = (12. * (frames[t].f0.max(50.) / centre).log2()) as f32;
            // Outputs are in semitones, dB of pressure and dB of H1-H2.
            // Use less of the absolute targets than the within-vowel
            // changes to preserve the speaker's pitch and loudness.
            let pitch = 0.06 * (3. * v[0]).clamp(-3., 3.)
                + slope_gain * (1.6 * v[1] * slope + 0.9 * v[2] * arch)
                + accent_gain * accent.clamp(-2., 2.);
            let emphasis = (4. * v[3]).clamp(-3.5, 3.5);
            let pressure = 0.06 * emphasis + 0.44 * (2.4 * v[4] * slope + 2. * v[5] * arch);
            let tilt = 0.08 * (5. * v[6] + 3. * v[7] * slope);
            drive[t] = [
                pitch.clamp(-2.3, 2.3),
                pressure.clamp(-3.2, 3.2),
                tilt.clamp(-3., 3.),
            ]
            .map(|x| x * scale);
        }
    }
    // Smooth the correction in both directions, without carrying motion
    // across a pause. Keep the original accent timing and frame labels.
    for reverse in [false, true] {
        let mut last = [0f32; 3];
        for j in 0..drive.len() {
            let i = if reverse { drive.len() - j - 1 } else { j };
            if frames[i].phone == Ph::SIL {
                last = [0.; 3];
                continue;
            }
            for (a, b) in drive[i].iter_mut().zip(&mut last) {
                *b += 0.2 * (*a - *b);
                *a = *b;
            }
        }
    }
    #[cfg(feature = "dev-hooks")]
    let fixed = std::env::var_os("VS_F0_FILE").is_some();
    #[cfg(not(feature = "dev-hooks"))]
    let fixed = false;
    for ((f, m), [pitch, pressure, tilt]) in frames.iter().zip(motion).zip(drive) {
        if pitch == 0. && pressure == 0. && tilt == 0. {
            continue;
        }
        if !fixed {
            m.pitch_offset_hz += (f.f0 as f32 + m.pitch_offset_hz) * (2f32.powf(pitch / 12.) - 1.);
        }
        m.pressure = ((1. + m.pressure) * 10f32.powf(pressure / 20.) - 1.).clamp(-0.45, 0.6);
        m.firmness = (m.firmness - 0.27 * tilt).clamp(-2.6, 2.6);
        m.laxity += 0.035 * tilt;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::silent_tail_frame;

    fn vowel(cfg: &VoiceConfig) -> Frame {
        let mut f = silent_tail_frame(cfg.pitch_hz);
        f.phone = Ph::AE;
        f.stress = 1;
        f.f0 = cfg.pitch_hz;
        f.av = 0.95;
        f
    }

    #[test]
    fn changes_short_vowels_but_resets_at_silence() {
        for mut cfg in [VoiceConfig::male(), VoiceConfig::female()] {
            cfg.tract_detail = 0.4;
            let mut frames = vec![vowel(&cfg); 20];
            frames[16] = silent_tail_frame(cfg.pitch_hz);
            let mut motion = vec![Motion::default(); frames.len()];
            apply(&frames, &mut motion, &cfg);
            assert!(motion[..16].iter().any(|m| m.pitch_offset_hz.abs() > 0.01));
            assert!(motion[..16].iter().any(|m| m.pressure.abs() > 0.001));
            for m in &motion[16..] {
                assert_eq!(
                    (m.pitch_offset_hz, m.pressure, m.firmness, m.laxity),
                    (0., 0., 0., 0.)
                );
            }
        }
    }

    #[test]
    fn neighbour_features_respect_clauses() {
        let mut frames = vec![vowel(&VoiceConfig::male()); 45];
        for f in &mut frames[..20] {
            f.f0 *= 2f64.powf(-5. / 12.);
        }
        let context = |f: &[Frame]| neighbour(f, (30, 45), Some((0, 20)));
        let [pitch, gap, duration, stress] = context(&frames);
        assert!((pitch + 1.).abs() < 0.00001);
        assert_eq!([gap, duration, stress], [0., 0., 1.]);
        frames[30].clause_idx += 1;
        assert_eq!(context(&frames), [0., 2., 0., 0.]);
    }

    #[test]
    fn disabled_delivery_leaves_existing_motion_intact() {
        for (detail, expression, whisper) in [(0., 1., false), (1., 0., false), (1., 1., true)] {
            let mut cfg = VoiceConfig::female();
            cfg.tract_detail = detail;
            cfg.expressiveness = expression;
            cfg.whisper = whisper;
            let mut motion = vec![Motion::default(); 30];
            motion[14].pressure = 0.125;
            apply(&vec![vowel(&cfg); 30], &mut motion, &cfg);
            assert_eq!(motion[14].pressure, 0.125);
            assert!(motion
                .iter()
                .all(|m| m.pitch_offset_hz == 0. && m.firmness == 0.));
        }
    }
}
