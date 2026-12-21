//! Coordinated vowel gestures measured in tools/fit_vowel_gesture.py.
//! Five positions per vowel and following sound class. One pressure correction
//! and sixteen tract bands per position, all in units of 0.05 dB.
use super::{source::Motion, Frame, Ph, VoiceConfig};

const KNOTS: usize = 5;
const WIDTH: usize = 17;
const TABLE: &[u8; 16 * 3 * KNOTS * WIDTH] = include_bytes!("vowel.bin");

#[derive(Clone, Copy, Default)]
pub(super) struct Gesture {
    row: u8,
    frac: f32,
    depth: f32,
}

impl Gesture {
    fn value(self, channel: usize) -> f32 {
        let i = usize::from(self.row) * WIDTH + channel;
        let a = TABLE[i] as i8 as f32;
        let b = TABLE[i + WIDTH] as i8 as f32;
        (a + self.frac * (b - a)) * self.depth
    }

    pub(super) fn colour(self, db: &mut [f32; 16]) {
        if self.depth > 0. {
            for (j, v) in db.iter_mut().enumerate() {
                *v += self.value(j + 1) * 0.05;
            }
        }
    }
}

pub(super) fn apply(
    frames: &[Frame],
    motion: &mut [Motion],
    start: usize,
    end: usize,
    cfg: &VoiceConfig,
) {
    let next = frames.get(end).map_or(Ph::SIL, |f| f.phone);
    let context = match next {
        Ph::M | Ph::N | Ph::NG => 2,
        _ if next.is_voiced() => 1,
        _ => 0,
    };
    let base = (frames[start].phone as usize - Ph::IY as usize) * 3 + context;
    let n = (end - start) as f32;
    let amount = (cfg.tract_detail as f32 / 0.12).min(1.)
        * cfg.expressiveness.min(1.) as f32
        * ((n - 21.) / 14.).min(1.);
    // Soften fold contact during release. Scale the existing air rather
    // than injecting a separate hiss outside the glottal open phase.
    const AIR: [f32; KNOTS] = [5., 12., 16., 27., 41.];
    for i in start + 1..end - 1 {
        let u = (i - start) as f32 / (n - 1.);
        let pos = (5. * u - 0.5).clamp(0., 4.);
        let row = (pos as usize).min(3);
        let edge = ((i - start).min(end - 1 - i) as f32 / 3.).min(1.);
        let g = Gesture {
            row: (base * KNOTS + row) as u8,
            frac: pos - row as f32,
            depth: edge * edge * (3. - 2. * edge) * amount,
        };
        let m = &mut motion[i];
        m.vowel = g;
        let db = g.value(0) * 0.05;
        m.pressure = ((1. + m.pressure) * 10f32.powf(db / 20.) - 1.).clamp(-0.55, 0.6);
        let air = (AIR[row] + g.frac * (AIR[row + 1] - AIR[row])) * g.depth * 0.01;
        m.air *= 1. + air;
        m.softness = (m.softness + 0.11 * air).clamp(0., 0.55);
        m.firmness = (m.firmness - 0.35 * air).clamp(-2.6, 2.6);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::{silent_tail_frame, vibration};

    fn hold(cfg: &VoiceConfig, n: usize, next: Ph) -> Vec<Motion> {
        let mut f = silent_tail_frame(187.);
        f.phone = Ph::OW;
        f.av = 0.85;
        let mut frames = vec![f; n + 1];
        frames[n].phone = next;
        let mut motion = vec![Motion::default(); frames.len()];
        vibration::apply(&frames, &mut motion, cfg);
        motion
    }

    #[test]
    fn short_or_disabled_gestures_leave_the_filter_alone() {
        let off = |cfg: &VoiceConfig, n| {
            assert!(hold(cfg, n, Ph::T).iter().all(|m| m.vowel.depth == 0.));
        };
        for mut cfg in [VoiceConfig::female(), VoiceConfig::male()] {
            cfg.tract_detail = 0.12;
            off(&cfg, 40);
            cfg.articulation.insert("OW".into(), [0; 4]);
            off(&cfg, 21);
            if cfg.gender == super::super::Gender::Male {
                off(&cfg, 40);
            }
            cfg.whisper = true;
            off(&cfg, 40);
            cfg.whisper = false;
            cfg.tract_detail = 0.;
            off(&cfg, 40);
        }
    }

    #[test]
    fn smooth_release_uses_the_following_consonant() {
        let mut cfg = VoiceConfig::female();
        cfg.tract_detail = 0.12;
        cfg.articulation.insert("OW".into(), [0; 4]);
        let bands = |next| {
            let m = hold(&cfg, 48, next);
            for i in [0, 47, 48] {
                assert_eq!(m[i].vowel.depth, 0.);
            }
            assert!(m[1].vowel.depth < m[2].vowel.depth);
            assert!(m[46].vowel.depth < m[45].vowel.depth);
            let mut db = [0.; 16];
            m[42].vowel.colour(&mut db);
            assert!(db.iter().any(|v| v.abs() > 0.1));
            assert!(db.iter().all(|v| v.abs() <= 6.3));
            db
        };
        assert_ne!(bands(Ph::T), bands(Ph::L));
        assert_ne!(bands(Ph::L), bands(Ph::N));
        assert_eq!(bands(Ph::N), bands(Ph::NG));
    }
}
