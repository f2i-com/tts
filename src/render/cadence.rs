//! Relative phone timing and three-point vowel accents from tools/fit_syllable_rhythm.py.
use super::{Frame, Gender, Ph, VoiceConfig};
use crate::timeline::{Seg, Shape};

const N: usize = Ph::Y as usize + 1;
const WIDTH: usize = 52 + 10 + 3 * N;
// Two duration rows, three pitch rows and two shared controls.
const DATA: &[u8; 5 * WIDTH + 2] = include_bytes!("cadence.bin");

pub(crate) fn enabled(cfg: &VoiceConfig) -> bool {
    cfg.gender == Gender::Female
        && !cfg.whisper
        && cfg.expressiveness > 0.
        && !cfg.articulation.is_empty()
}

pub(super) fn schedule(
    segments: &mut [Seg],
    start: usize,
    end: usize,
    row: &[f32; 52],
    cfg: &VoiceConfig,
) {
    let amount = cfg.expressiveness.min(1.) as f32;
    let mut i = start;
    while i < end {
        // A stop can span closure, burst and aspiration. Use the whole
        // phone when predicting timing, but leave the actual burst alone.
        let mut j = i + 1;
        while j < end && segments[j].token == segments[i].token {
            j += 1;
        }
        let phone = segments[i].phone;
        let prev = if i == 0 {
            Ph::SIL
        } else {
            segments[i - 1].phone
        };
        let next = segments.get(j).map_or(Ph::SIL, |s| s.phone);
        let ms = segments[i..j].iter().map(|s| s.s.dur).sum::<f64>();
        let b = |v: bool| u8::from(v) as f32;
        let stress = b(segments[i].stress == 1);
        let first = b(i == start);
        let last = b(j == end);
        let extra = [
            stress,
            first,
            last,
            b(prev == Ph::SIL),
            b(next == Ph::SIL),
            ((ms * cfg.speed / 0.97 - 100.) / 80.).clamp(-1., 2.) as f32,
            first * row[25],
            last * row[27],
            stress * row[29],
            stress * row[27],
        ];
        let predict = |k: usize| {
            let w = &DATA[k * WIDTH..][..WIDTH];
            let mut sum = 0.;
            for (x, &q) in row.iter().chain(&extra).zip(w) {
                sum += x * q_as_float(q);
            }
            for (a, p) in [phone, prev, next].into_iter().enumerate() {
                sum += q_as_float(w[62 + a * N + p as usize]);
            }
            sum
        };
        let vowel = phone.is_vowel();
        let mut shift = 0.004 * predict(usize::from(!vowel));
        if i == start {
            shift += join_time(prev, phone, 1);
        }
        if j == end {
            shift += join_time(phone, next, 0);
        }
        let shift = shift.clamp(-0.32, 0.28) * amount;
        for s in &mut segments[i..j] {
            if s.shape != Shape::Burst {
                s.s.dur *= f64::from(shift).exp();
            }
            if vowel {
                if s.stress == 1 && s.accent_boost > 0. && row[29] == 0. {
                    // Give early stresses time to rise. Leave the main
                    // clause accent and final quarter of the sentence alone.
                    let delay = q_as_float(DATA[5 * WIDTH + 1]) * 0.005;
                    s.peak_delay = f64::from(delay * amount * (0.5 - row[36]).clamp(0., 1.));
                }
                for k in 0..3 {
                    s.cadence[k] = 0.025 * predict(k + 2);
                }
            }
        }
        i = j;
    }
}

fn q_as_float(v: u8) -> f32 {
    v as i8 as f32
}

// Two sides of one uninterrupted word boundary. The nine classes are
// vowels, nasals, approximants, /t/, /d/, /s,z/, other fricatives, /ð/
// and remaining stops and affricates. Never shorten an actual pause.
fn join_time(a: Ph, b: Ph, side: usize) -> f32 {
    const GROUP: [u8; N] = [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 3, 4, 8, 8, 8, 8, 6, 6, 6, 7, 5,
        5, 6, 6, 6, 1, 1, 1, 2, 2, 2, 2,
    ];
    const PAIR: &[u8; 9 * 9 * 2] = include_bytes!("joins.bin");
    if a == Ph::SIL || b == Ph::SIL {
        return 0.;
    }
    let k = 9 * GROUP[a as usize] as usize + GROUP[b as usize] as usize;
    0.002 * q_as_float(PAIR[2 * k + side])
}

pub(crate) fn shape(
    frames: &mut [Frame],
    segments: &[Seg],
    bounds: &[(usize, usize)],
    cfg: &VoiceConfig,
) {
    let amount = cfg.expressiveness.min(1.) as f32;
    let shrink = q_as_float(DATA[5 * WIDTH]) * 0.01;
    let mut controls = vec![0f32; frames.len()];
    for (s, &(a, b)) in segments.iter().zip(bounds) {
        if !s.phone.is_vowel() {
            continue;
        }
        for i in a..b {
            let pos = (((i - a) as f32 + 0.5) / (b - a) as f32 - 0.15) / 0.35;
            let t = pos.clamp(0., 2.);
            let k = (t as usize).min(1);
            let y = s.cadence;
            let target = y[k] + (t - k as f32) * (y[k + 1] - y[k]);
            let st = (frames[i].f0.max(50.) / cfg.pitch_hz).log2() as f32 * 12.;
            controls[i] = (target - shrink * st).clamp(-3.2, 3.2);
        }
    }
    // Blend into voiced neighbours in both directions without shifting the
    // pitch peak or carrying an accent across the next breath.
    for reverse in [false, true] {
        let mut prev = 0.;
        for t in 0..frames.len() {
            let i = if reverse { frames.len() - 1 - t } else { t };
            if frames[i].word < 0 {
                prev = 0.;
                continue;
            }
            prev += 0.25 * (controls[i] - prev);
            controls[i] = prev;
        }
    }
    for (f, pitch) in frames.iter_mut().zip(controls) {
        f.f0 = (f.f0 * f64::from(pitch * amount / 12.).exp2()).clamp(55., 520.);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{timeline::build_timeline, TTS};

    #[test]
    fn timing_is_scoped_to_expressive_trained_female_speech() {
        let plan = TTS::new(VoiceConfig::female())
            .plan("The moon was still high when we reached the house. Did you see the light?");
        let off = |cfg: &VoiceConfig| {
            let timeline = build_timeline(&plan, cfg);
            assert!(timeline
                .segments
                .iter()
                .all(|s| s.cadence == [0.; 3] && s.peak_delay == 0.));
        };
        let mut cfg = VoiceConfig::female();
        off(&cfg);
        cfg.articulation.insert("AY".into(), [0; 4]);
        let timeline = build_timeline(&plan, &cfg);
        assert!(timeline
            .segments
            .iter()
            .any(|s| s.cadence[0] != s.cadence[2]));
        for s in &timeline.segments {
            assert!((0.0..=0.151).contains(&s.peak_delay));
            if !s.phone.is_vowel() {
                assert_eq!(s.cadence, [0.; 3]);
            }
            if s.phone == Ph::AY || s.phone == Ph::AW {
                assert!(s.intrinsic_f0 < 0.);
            }
        }
        cfg.whisper = true;
        off(&cfg);
        cfg.whisper = false;
        cfg.expressiveness = 0.;
        off(&cfg);
        cfg.expressiveness = 1.;
        cfg.gender = Gender::Male;
        off(&cfg);
    }

    #[test]
    fn pause_resets_pitch_smoothing_and_bursts_keep_their_duration() {
        let mut cfg = VoiceConfig::female();
        cfg.articulation.insert("AY".into(), [0; 4]);
        let plan = TTS::new(cfg.clone()).plan("Take your time, keep it quiet.");
        let mut segments = build_timeline(&plan, &cfg).segments;
        let bursts = |s: &[Seg]| {
            s.iter()
                .filter(|v| v.shape == Shape::Burst)
                .map(|v| v.s.dur)
                .collect::<Vec<_>>()
        };
        let old = bursts(&segments);
        assert!(!old.is_empty());
        let end = segments.iter().rposition(|s| s.word == 0).unwrap() + 1;
        let start = segments.iter().position(|s| s.word == 0).unwrap();
        schedule(&mut segments, start, end, &plan.cues()[0], &cfg);
        assert_eq!(old, bursts(&segments));

        let mut vowel = segments.into_iter().find(|s| s.phone.is_vowel()).unwrap();
        vowel.cadence = [2.; 3];
        let mut frames = vec![crate::render::silent_tail_frame(cfg.pitch_hz); 40];
        for (i, f) in frames.iter_mut().enumerate() {
            f.word = if i < 20 {
                0
            } else if i == 20 {
                -1
            } else {
                1
            };
            f.f0 = cfg.pitch_hz;
        }
        shape(&mut frames, &[vowel], &[(0, 20)], &cfg);
        assert!(frames[10].f0 > cfg.pitch_hz);
        assert!(frames[20..].iter().all(|f| f.f0 == cfg.pitch_hz));
    }
}
