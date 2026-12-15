//! Per-word pacing and vowel accents from tools/fit_rhythm.py.
use crate::config::{Gender, VoiceConfig};
use crate::plan::{Clause, Weight};

struct Fit {
    // Log-duration percent, then relative pitch and vowel movement in 0.05 st.
    duration: [i8; 26],
    pitch: [i8; 30],
    slope: [i8; 30],
    pause: i8,
}

const MALE: Fit = Fit {
    duration: [
        1, -2, 0, -1, 1, 4, -2, 1, -8, 0, -1, -3, 1, -5, -1, 6, -3, -5, -1, 2, 12, 1, -5, 3, 9, 0,
    ],
    pitch: [
        13, 14, 41, -1, -7, -10, 3, 13, 21, 12, 6, -10, -6, 40, -1, 5, 8, 7, 10, 3, -10, -8, 19, 6,
        -4, 1, -33, -25, 16, -22,
    ],
    slope: [
        -11, -6, -13, 4, 1, 1, 12, 6, 3, 1, -2, -5, 1, -2, 3, 1, 2, -1, 4, -3, 5, 2, -7, -2, -2, 0,
        20, 10, 8, -8,
    ],
    pause: 0,
};

const FEMALE: Fit = Fit {
    duration: [
        5, -1, 2, 0, 0, 2, 1, 0, -11, -3, -5, 1, -4, 0, 3, 13, -2, -3, -5, -2, 10, 0, -8, 3, -1, 1,
    ],
    pitch: [
        1, 18, 34, 1, 2, -2, 3, 12, 24, 3, 11, -22, -13, 50, 4, 12, 14, 8, 5, 4, -16, -13, 7, 11,
        -7, 0, -29, -10, 15, -5,
    ],
    slope: [
        -16, 0, -8, 1, 8, 5, 5, 10, -1, 4, 3, -12, 1, -5, 3, 3, 2, 0, 4, 0, -2, 5, -10, 4, -15, 0,
        18, 13, 7, -12,
    ],
    pause: 10,
};

fn fit(cfg: &VoiceConfig) -> &'static Fit {
    match cfg.gender {
        Gender::Male => &MALE,
        Gender::Female => &FEMALE,
    }
}

fn amount(cfg: &VoiceConfig) -> f64 {
    if cfg.whisper {
        0.0
    } else {
        cfg.expressiveness.clamp(0.0, 1.0)
    }
}

pub(super) fn comma_ms(cfg: &VoiceConfig) -> f64 {
    amount(cfg) * f64::from(fit(cfg).pause)
}

#[derive(Default, Clone, Copy)]
pub(super) struct Accent {
    pub height: f64,
    pub onset: f64,
}

pub(super) struct Delivery {
    pub duration: f64,
    pub unstressed: Accent,
    pub stressed: Accent,
    pub initial_stress: Accent,
}

pub(super) fn delivery(
    cfg: &VoiceConfig,
    clause: &Clause,
    resumed: bool,
    i: usize,
    nuclear: bool,
    syllables: usize,
) -> Delivery {
    let amount = amount(cfg);
    if amount == 0.0 {
        return Delivery {
            duration: 1.0,
            unstressed: Accent::default(),
            stressed: Accent::default(),
            initial_stress: Accent::default(),
        };
    }
    let w = &clause.words[i];
    let len = clause.words.len();
    let left = len - i - 1;
    let first = i == 0;
    let last = left == 0;
    let weak = w.weight == Weight::Weak;
    let prev = i > 0 && clause.words[i - 1].weight == Weight::Weak;
    let next = !last && clause.words[i + 1].weight == Weight::Weak;
    let wh = clause.is_question && !clause.is_yes_no_question;
    let yes = clause.is_yes_no_question;
    let more = clause.is_continuation();
    let excl = clause.is_exclaim;
    let b = |flag: bool| u8::from(flag) as f64;
    // Keep the order identical to design() in the fitter.
    let features = [
        1.0,
        b(weak),
        b(w.weight == Weight::Light),
        ((w.phones.len() as f64 - 3.0) * 0.5).clamp(-1.0, 2.0),
        syllables.saturating_sub(1).min(2) as f64,
        b(prev),
        b(next),
        b(weak && next),
        b(first),
        b(i == 1),
        b(left == 1),
        b(last),
        b(nuclear),
        2.0 * i as f64 / (len - 1).max(1) as f64 - 1.0,
        b(len <= 3),
        b(first && resumed),
        b(more),
        b(wh),
        b(yes),
        b(excl),
        b(last && more),
        b(last && wh),
        b(last && yes),
        b(last && excl),
        b(weak && first),
        b(weak && last),
    ];
    let f = fit(cfg);
    let dot = |row: &[i8]| {
        row.iter()
            .zip(features)
            .map(|(&n, x)| f64::from(n) * x)
            .sum::<f64>()
    };
    let pitch = dot(&f.pitch);
    let slope = dot(&f.slope);
    // Apply most of the timing fit. Neighbouring pitch accents overlap
    // and the source already moves within vowels, so transfer smaller
    // fractions of the residual accent height and slope.
    let accent = |primary: bool, initial: bool| {
        let extra = |row: &[i8; 30]| {
            if primary {
                f64::from(row[26])
                    + b(initial) * f64::from(row[27])
                    + b(nuclear) * f64::from(row[28])
                    + b(yes) * f64::from(row[29])
            } else {
                0.0
            }
        };
        let height = ((pitch + extra(&f.pitch)) * 0.05 * 0.15).clamp(-1.8, 1.8);
        let change = ((slope + extra(&f.slope)) * 0.05 * 0.08).clamp(-0.95, 0.95);
        // micro_f0 decays as exp(-2.6 u). The fit measures the difference
        // between 22% and 78% through the vowel, 0.433 of the onset term.
        let st = std::f64::consts::LN_2 / 12.0 * amount;
        Accent {
            height: st * height,
            onset: -st * change / 0.433,
        }
    };
    Delivery {
        duration: (dot(&f.duration) * 0.01 * 0.8 * amount)
            .clamp(-0.14, 0.14)
            .exp(),
        unstressed: accent(false, false),
        stressed: accent(true, false),
        initial_stress: accent(true, true),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{timeline::build_timeline, TTS};

    #[test]
    fn delivery_is_local_and_bounded() {
        for cfg in [VoiceConfig::male(), VoiceConfig::female()] {
            let plan = TTS::new(cfg.clone()).plan("I think we left it on the train.");
            let c = &plan.clauses[0];
            let start = delivery(&cfg, c, false, 0, false, 1);
            let resumed = delivery(&cfg, c, true, 0, false, 1);
            assert!(resumed.duration > start.duration);
            for i in 0..c.words.len() {
                let d = delivery(&cfg, c, false, i, i + 1 == c.words.len(), 1);
                assert!(d.duration.ln().abs() < 0.141);
                assert_ne!(d.initial_stress.height, d.unstressed.height);
                assert_ne!(d.initial_stress.onset, d.stressed.onset);
                assert!(d.initial_stress.height.abs() < 0.11);
            }
        }
    }

    #[test]
    fn flat_and_whisper_skip_fitted_delivery() {
        let mut cfg = VoiceConfig::female();
        let plan = TTS::new(cfg.clone()).plan("Is that right?");
        let c = &plan.clauses[0];
        assert!(comma_ms(&cfg) > 0.0);
        for whisper in [true, false] {
            cfg.whisper = whisper;
            cfg.expressiveness = if whisper { 1.0 } else { 0.0 };
            let d = delivery(&cfg, c, false, 0, false, 1);
            assert_eq!(d.duration, 1.0);
            assert_eq!(d.stressed.height, 0.0);
            assert_eq!(d.unstressed.onset, 0.0);
            assert_eq!(comma_ms(&cfg), 0.0);
        }
    }

    #[test]
    fn release_follows_final_vowel_even_before_a_cluster() {
        let cfg = VoiceConfig::male();
        let plan = TTS::new(cfg.clone()).plan("We asked.");
        let timeline = build_timeline(&plan, &cfg);
        let vowels: Vec<_> = timeline
            .segments
            .iter()
            .filter(|s| s.phone.is_vowel())
            .collect();
        assert!(vowels.len() >= 2);
        assert!(vowels.last().unwrap().is_phrase_tail);
        let mut whisper = cfg.clone();
        whisper.whisper = true;
        assert!(!build_timeline(&plan, &whisper)
            .segments
            .iter()
            .any(|s| s.is_phrase_tail));
        assert_eq!(vowels.iter().filter(|s| s.is_phrase_tail).count(), 1);
    }
}
