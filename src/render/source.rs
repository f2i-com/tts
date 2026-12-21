//! Small control trajectories fitted from paired speech (tools/fit_source.py).
//! For the pitch and pressure fit, the columns are primary stress, final vowel,
//! position within the vowel, its arch, stress times position, final times position, and pitch in semitones.
//! Rows are residual pitch, level and spectral balance in units of 0.05 st
//! or 0.05 dB. They are acoustic observations, not measured lung pressures.

use crate::config::{vowel_index, Gender, VoiceConfig, VOWEL_COUNT};
use crate::frames::Frame;
use crate::phone::Ph;

type Fit = [[i8; 7]; 3];
const MALE: Fit = [
    [-85, 55, 12, -8, 34, 14, 0],
    [36, -16, -9, -22, 20, 8, -5],
    [-12, 11, -7, -46, 17, 4, 3],
];
const FEMALE: Fit = [
    [-49, 13, 7, -8, 29, -18, 0],
    [33, -12, -8, -21, 14, 2, -10],
    [-8, -41, -14, -32, 23, -21, 0],
];

// tools/fit_phonation.py, in tenths of a dB. First the per-vowel value
// in VOWEL_KEYS order, then stress, final, position, arch and pitch.
// Rows are excess harmonic energy and relative upper-band level.
type Colour = [[i8; VOWEL_COUNT + 5]; 2];
const MALE_COLOUR: Colour = [
    [
        60, 35, 28, 40, 12, -1, 11, 48, 18, 38, -14, 45, 15, 3, 7, 28, 7, -5, 7, -8, -1,
    ],
    [
        25, 21, 16, 30, -42, -62, 17, -20, -3, -7, -120, 39, 11, -10, 0, -35, -6, -13, -2, 10, 3,
    ],
];
const FEMALE_COLOUR: Colour = [
    [
        102, 51, 57, 85, 46, 28, 9, 39, 38, 67, 55, 102, 72, 6, 70, 50, 19, 19, 9, 18, 0,
    ],
    [
        -22, 2, 19, 32, -13, -33, -13, -48, 17, -9, -64, 1, 24, 0, 5, -32, -1, -18, -19, 27, 3,
    ],
];

#[derive(Clone, Copy, Default)]
pub(super) struct Motion {
    pub pressure: f32,
    pub firmness: f32,
    pub softness: f32,
    pub air: f32,
    pub frication: [f32; 4],
    // Within-vowel adjustments to the source, after the frame contour.
    pub pitch_offset_hz: f32,
    /// H1-H4 magnitude changes in dB and H2 phase in radians.
    pub partials: [f32; 5],
    pub formant_offset_hz: [f32; 3],
    pub vowel: super::vowel::Gesture,
    pub laxity: f32,
    pitch: f32,
}

impl Motion {
    pub(super) fn levels(&self, f: &Frame) -> [f64; 4] {
        let [av, avb, ah, af] = self.frication.map(f64::from);
        [f.av + av, f.avb + avb, f.ah + ah, f.af + af]
    }

    fn smooth(&mut self, other: Self) {
        // Muscle and respiratory changes span several 5 ms frames.
        self.pressure += (other.pressure - self.pressure) * 0.68;
        self.firmness += (other.firmness - self.firmness) * 0.68;
        self.softness += (other.softness - self.softness) * 0.68;
        self.air += (other.air - self.air) * 0.68;
        self.pitch += (other.pitch - self.pitch) * 0.68;
    }
}

/// Adjust the requested pitch before the renderer converts it to fold
/// tension or pulse frequency. Keep the other controls private to
/// the renderer so chunking never changes their timing.
pub(super) fn contour(frames: &mut [Frame], cfg: &VoiceConfig) -> Vec<Motion> {
    if cfg.whisper || cfg.expressiveness == 0.0 {
        return Vec::new();
    }
    let Some(last) = frames.iter().rposition(|f| f.phone.is_vowel()) else {
        return Vec::new();
    };
    // The two presets respond differently to closure and pressure. Apply
    // only a fraction of the pitch residual so pitch accents stay distinct.
    let (fit, pitch_gain, pressure_gain, firmness_gain, support) = match (cfg.gender, cfg.folds) {
        // A little extra closure at the vowel nucleus retains definition
        // in the pulse voices, especially when they drop in pitch.
        (Gender::Male, false) => (&MALE, 0.08, 0.4, 0.6, 0.8),
        (Gender::Female, false) => (&FEMALE, 0.08, 0.3, 1.1, 0.5),
        (Gender::Male, true) => (&MALE, 0.03, 0.35, 0.4, 2.0),
        (Gender::Female, true) => {
            // With a wide starting gap the higher-pitched folds can lose
            // contact. Recover at most 36 micrometres during vowels. Taper
            // to zero at the solver's reference open quotient.
            let wide = ((cfg.open_quotient - 0.66) / 0.06).clamp(0.0, 1.0) as f32;
            (&FEMALE, 0.05, 0.35, 0.5, 3.5 * wide)
        }
    };
    // A full spectral match dulls the vowels. Apply a partial correction
    // to voiced harmonics only. The simulated male folds start brighter.
    let (colour, rate, bias, air_gain, air_ref, breath_ref) = match cfg.gender {
        Gender::Male => (
            &MALE_COLOUR,
            0.045,
            if cfg.folds { 4.0 } else { 1.0 },
            0.004,
            0.21,
            0.07,
        ),
        Gender::Female => (&FEMALE_COLOUR, 0.03, 0.5, 0.014, 0.12, 0.18),
    };
    // Scale around the reference settings, allowing either control to mute it.
    let air_gain = (air_gain
        * (cfg.air / air_ref).clamp(0.0, 1.5)
        * (cfg.breathiness / breath_ref).clamp(0.0, 1.5).sqrt()) as f32;
    let mut track = vec![Motion::default(); frames.len()];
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
        let index = vowel_index(first.phone).expect("vowel in VOWEL_KEYS");
        let stress = if first.stress == 1 { 0.5 } else { -0.5 };
        let final_vowel = if end > last { 1.0 } else { 0.0 };
        for i in start..end {
            let t = (2.0 * (i - start) as f64 + 1.0) / (end - start) as f64 - 1.0;
            let pitch = (12.0 * (frames[i].f0 / cfg.pitch_hz).log2()).clamp(-6.0, 8.0);
            let x = [
                stress,
                final_vowel,
                t,
                1.0 / 3.0 - t * t,
                t * stress,
                t * final_vowel,
                pitch,
            ];
            let predict = |row: &[i8; 7]| {
                row.iter()
                    .zip(x)
                    .map(|(&w, v)| f64::from(w) * v)
                    .sum::<f64>() as f32
                    * 0.05
            };
            let predict_db = |row: &[i8; VOWEL_COUNT + 5]| {
                let features = [stress, final_vowel, t, x[3], pitch];
                row[VOWEL_COUNT..]
                    .iter()
                    .zip(features)
                    .fold(f64::from(row[index]), |sum, (&w, v)| sum + f64::from(w) * v)
                    as f32
                    * 0.1
            };
            track[i] = Motion {
                softness: ((predict_db(&colour[0]) + bias) * rate).clamp(0.0, 0.48),
                air: air_gain * 10f32.powf(predict_db(&colour[1]).clamp(-6.0, 4.0) / 20.0),
                pitch: predict(&fit[0]),
                pressure: predict(&fit[1]),
                firmness: predict(&fit[2]) + support,
                ..Motion::default()
            };
        }
        start = end;
    }
    // Symmetric smoothing permits preparation for a vowel. A pause stops
    // the gesture in either direction, including across a short breath.
    for i in 0..frames.len() {
        if frames[i].phone != Ph::SIL {
            let prev = if i > 0 && frames[i].clause_idx == frames[i - 1].clause_idx {
                track[i - 1]
            } else {
                Motion::default()
            };
            track[i].smooth(prev);
        }
    }
    for i in (0..frames.len()).rev() {
        if frames[i].phone != Ph::SIL {
            let next = if i + 1 < frames.len() && frames[i].clause_idx == frames[i + 1].clause_idx {
                track[i + 1]
            } else {
                Motion::default()
            };
            track[i].smooth(next);
        }
    }
    // Partial corrections preserve the pitch accent and vocal character
    // of the preset. Airflow and spectral balance also interact acoustically.
    let amount = cfg.expressiveness.min(1.0) as f32;
    // The development pitch track supplied to rasterize already specifies
    // the pitch to reproduce, including its shape within each vowel.
    #[cfg(feature = "dev-hooks")]
    let pitch_gain = if std::env::var_os("VS_F0_FILE").is_some() {
        0.0
    } else {
        pitch_gain
    };
    for (f, m) in frames.iter_mut().zip(&mut track) {
        m.softness *= amount;
        m.air *= amount;
        m.pitch = (m.pitch * amount * pitch_gain).clamp(-0.8, 0.8);
        m.pressure = (m.pressure * amount * pressure_gain).clamp(-2.2, 2.2);
        m.firmness = (m.firmness * amount * firmness_gain).clamp(-2.0, 2.0);
        if m.pitch != 0.0 {
            f.f0 = (f.f0 * 2f64.powf(f64::from(m.pitch) / 12.0)).clamp(62.0, 520.0);
        }
        m.pressure = 10f32.powf(m.pressure / 20.0) - 1.0;
    }
    track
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
        f
    }

    #[test]
    fn pitch_pressure_and_closure_move_during_a_sustained_vowel() {
        for cfg in [VoiceConfig::male(), VoiceConfig::female()] {
            let mut frames = vec![vowel(&cfg); 32];
            let motion = contour(&mut frames, &cfg);
            assert_eq!(motion.len(), frames.len());
            assert!((frames[5].f0 - frames[26].f0).abs() > 0.1);
            assert!((motion[5].pressure - motion[16].pressure).abs() > 0.001);
            assert!((motion[5].firmness - motion[16].firmness).abs() > 0.01);
            for (f, m) in frames.iter().zip(motion) {
                assert!((12.0 * (f.f0 / cfg.pitch_hz).log2()).abs() <= 0.801);
                assert!(m.pressure.abs() < 0.29 && m.firmness.abs() <= 2.0);
            }
        }
    }

    #[test]
    fn a_pause_blocks_anticipation_even_within_one_clause() {
        let cfg = VoiceConfig::male();
        let pause = silent_tail_frame(cfg.pitch_hz);
        let mut frames = [vowel(&cfg), pause.clone(), vowel(&cfg)];
        let motion = contour(&mut frames, &cfg);
        assert_eq!(motion[1].pressure, 0.0);
        assert_eq!(motion[1].firmness, 0.0);
        assert_eq!(motion[1].air, 0.0);
        assert_eq!(motion[1].softness, 0.0);
        assert_eq!(frames[1].f0, pause.f0);
        let mut isolated = [vowel(&cfg)];
        let single = contour(&mut isolated, &cfg);
        assert_eq!(frames[2].f0, isolated[0].f0);
        assert_eq!(motion[2].pressure, single[0].pressure);
        assert_eq!(motion[2].firmness, single[0].firmness);
        assert_eq!(motion[2].air, single[0].air);
        assert_eq!(motion[2].softness, single[0].softness);
    }

    #[test]
    fn tone_changes_with_vowel_and_follows_the_air_controls() {
        for mut cfg in [VoiceConfig::male(), VoiceConfig::female()] {
            for folds in [false, true] {
                cfg.folds = folds;
                cfg.air = 0.12;
                cfg.breathiness = 0.15;
                let render = |phone, cfg: &VoiceConfig| {
                    let mut f = vowel(cfg);
                    f.phone = phone;
                    contour(&mut vec![f; 40], cfg)
                };
                let bright = render(Ph::IY, &cfg);
                let dark = render(Ph::AO, &cfg);
                assert!(bright[20].softness > dark[20].softness);
                assert!(bright[20].air > dark[20].air);
                assert!((bright[8].softness - bright[30].softness).abs() > 0.01);
                for m in bright.iter().chain(&dark) {
                    assert!((0.0..=0.48).contains(&m.softness));
                    assert!((0.0..0.042).contains(&m.air));
                }
                cfg.air = 0.0;
                assert!(render(Ph::IY, &cfg).iter().all(|m| m.air == 0.0));
                cfg.air = 0.12;
                cfg.breathiness = 0.0;
                let dry = render(Ph::IY, &cfg);
                assert!(dry.iter().all(|m| m.air == 0.0));
                assert_eq!(dry[20].softness, bright[20].softness);
            }
        }
    }

    #[test]
    fn simulated_folds_support_wide_openings_only() {
        let mut cfg = VoiceConfig::female();
        cfg.folds = true;
        let mut firmness = |opening| {
            cfg.open_quotient = opening;
            let mut frames = vec![vowel(&cfg); 32];
            contour(&mut frames, &cfg)[16].firmness
        };
        assert_eq!(firmness(0.55), firmness(0.66));
        assert!(firmness(0.68) < firmness(0.72));
        assert_eq!(firmness(0.72), firmness(0.74));
    }

    #[test]
    fn no_drive_for_whisper_flat_delivery_or_silence() {
        let mut cfg = VoiceConfig::female();
        assert!(contour(&mut [], &cfg).is_empty());
        assert!(contour(&mut [silent_tail_frame(cfg.pitch_hz)], &cfg).is_empty());
        let mut frames = [vowel(&cfg)];
        cfg.whisper = true;
        assert!(contour(&mut frames, &cfg).is_empty());
        cfg.whisper = false;
        cfg.expressiveness = 0.0;
        assert!(contour(&mut frames, &cfg).is_empty());
        assert_eq!(frames[0].f0, cfg.pitch_hz);
    }
}
