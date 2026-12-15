//! Apply the oral tract to the neural spectrum before overlap-add. Vocos
//! already predicts a voiced spectrum with resonances. Transfer the change
//! from the speaker's reference tract, retaining harmonic spacing and phase.
use super::{MelFrameMeta, VoiceConfig, N_BINS, N_FFT};
use crate::config::{vowel_index, Gender};
use crate::{phone::Ph, render, tables, SAMPLE_RATE};
use std::f64::consts::PI;

/// Unscaled oral resonances of the current phone. Use the same target for
/// the acoustic animation and the filter, including throughout a diphthong.
pub(super) struct Pose {
    vowel: Option<usize>,
    hz: [f64; 3],
    bw: [f64; 3],
}

impl Pose {
    pub(super) fn at(m: MelFrameMeta) -> Option<Self> {
        if m.ph == Ph::SIL {
            return None;
        }
        let vowel = vowel_index(m.ph);
        if let Some(d) = tables::diph(m.ph) {
            let a = tables::spec(d.a)?;
            let b = tables::spec(d.b)?;
            let t = crate::frames::diphthong_glide(m.ph, m.u as f64);
            let mix = |x, y| x + (y - x) * t;
            Some(Self {
                vowel,
                hz: [mix(d.f1a, d.f1b), mix(d.f2a, d.f2b), mix(a.f3, b.f3)],
                bw: [mix(a.b1, b.b1), mix(a.b2, b.b2), mix(a.b3, b.b3)],
            })
        } else {
            let s = tables::spec(m.ph)?;
            Some(Self {
                vowel,
                hz: [s.f1, s.f2, s.f3],
                bw: [s.b1, s.b2, s.b3],
            })
        }
    }

    pub(super) fn frequencies(&self, cfg: &VoiceConfig) -> [f64; 3] {
        let scale = cfg.formant_scales();
        let shape = self.vowel.map_or([1.0; 3], |i| cfg.vowel_shape(i));
        let f = |i: usize| self.hz[i] * scale[i] * shape[i];
        let f1 = f(0).clamp(200.0, 1180.0);
        let f2 = f(1).clamp(f1 + 170.0, 3250.0);
        let f3 = f(2).clamp(f2 + 210.0, 4150.0);
        [f1, f2, f3]
    }

    fn poles(&self, cfg: &VoiceConfig, f0: f64, excursion: f64) -> [Pole; 5] {
        let [f1, f2, f3] = self.frequencies(cfg);
        let [(base, b4), (f5, b5)] = render::upper_formants(cfg);
        let f4 = render::fourth_formant(base, f2, excursion);
        let (w2, w3) = render::formant_sharpness(cfg.gender == Gender::Female);
        let [b1, b2, b3] = self.bw;
        // Resolve the envelope across adjacent harmonics. Very narrow
        // physical poles would colour individual harmonics as F0 changes.
        let pole = |hz: f64, width: f64| {
            Pole::new(hz, (width * width + f0 * f0 + (0.065 * hz).powi(2)).sqrt())
        };
        [
            pole(f1, b1),
            pole(f2, b2 * w2),
            pole(f3, b3 * w3),
            pole(f4, b4),
            pole(f5, b5),
        ]
    }
}

/// Squared magnitude denominator of a physical resonator, apart from a
/// frequency-independent factor: (cos(omega) - center)^2 + width_sq.
struct Pole {
    center: f32,
    width_sq: f32,
}

impl Pole {
    fn new(hz: f64, bw: f64) -> Self {
        let angle = 2.0 * PI * hz / SAMPLE_RATE as f64;
        let decay = PI * bw / SAMPLE_RATE as f64;
        Self {
            center: (angle.cos() * decay.cosh()) as f32,
            width_sq: (angle.sin() * decay.sinh()).powi(2) as f32,
        }
    }

    // Compare with a three-times-wider resonance at the same position.
    // This isolates the peak and removes the cascade's broad spectral tilt.
    fn log_peak(&self, x: f32) -> f32 {
        let d = (x - self.center).powi(2) + self.width_sq;
        0.5 * (1.0 + 8.0 * self.width_sq / d).ln()
    }
}

// Sample the broad response every second FFT bin up to 8.44 kHz.
const POINTS: usize = 181;
type Curve = [f32; POINTS];

fn response(
    m: MelFrameMeta,
    cfg: &VoiceConfig,
    reference: &VoiceConfig,
    grid: &Curve,
    out: &mut Curve,
) {
    out.fill(0.0);
    let mix = match m.ph {
        ph if ph.is_vowel() => 1.0,
        Ph::L | Ph::R | Ph::W | Ph::Y => 0.72,
        Ph::M | Ph::N | Ph::NG => 0.32,
        _ => return,
    } * m.voicing.clamp(0.0, 1.0);
    let Some(pose) = Pose::at(m) else { return };
    let f0 = m.f0_hz as f64;
    let excursion = (f0 / cfg.pitch_hz - 1.0).clamp(-1.0, 1.0);
    let base = pose.poles(reference, f0, excursion);
    let custom = cfg.tract_length_cm != reference.tract_length_cm
        || cfg.formants != reference.formants
        || pose
            .vowel
            .is_some_and(|i| cfg.vowels[i] != reference.vowels[i]);
    let target = custom.then(|| pose.poles(cfg, f0, excursion));
    // Keep the natural resonances in the neural spectrum. Reinforce the
    // upper formants mainly on stressed vowels, with more F5 in the
    // higher voice as in the paired readings. Peak log gain is ln(3).
    let contrast = match cfg.gender {
        Gender::Male => [-0.03, 0.05, 0.08, 0.06, 0.02],
        Gender::Female => [0.03, 0.02, 0.03, 0.04, 0.10],
    };
    let accent = if m.stress == 1 { 1.0 } else { 0.60 };
    for i in 0..5 {
        for (g, &x) in out.iter_mut().zip(grid) {
            let old = base[i].log_peak(x);
            let new = target.as_ref().map_or(old, |p| p[i].log_peak(x));
            *g += 1.35 * (new - old) + accent * contrast[i] * new;
        }
    }
    // Limit combined changes to +/-10 dB and roll off above 7.5 kHz.
    for (k, g) in out.iter_mut().enumerate() {
        let taper = ((POINTS - 1 - k) as f32 / 20.0).min(1.0);
        *g = g.clamp(-1.15, 1.15) * mix * taper;
    }
}

/// Filter log magnitudes only. A symmetric three-frame smoother follows
/// articulation without delaying the sound or changing the length.
pub(super) fn shape_spectrum(spec: &mut [f32], frames: &[MelFrameMeta], cfg: &VoiceConfig) {
    debug_assert_eq!(spec.len(), frames.len() * 2 * N_BINS);
    let reference = VoiceConfig::for_gender(cfg.gender);
    let grid = std::array::from_fn(|k| (4.0 * PI * k as f64 / N_FFT as f64).cos() as f32);
    let mut curves = [[0.0; POINTS]; 3];
    if let Some(&first) = frames.first() {
        response(first, cfg, &reference, &grid, &mut curves[0]);
    }
    for (t, row) in spec.chunks_exact_mut(2 * N_BINS).enumerate() {
        let next = &mut curves[(t + 1) % 3];
        if let Some(&m) = frames.get(t + 1) {
            response(m, cfg, &reference, &grid, next);
        } else {
            next.fill(0.0);
        }
        let prev = &curves[(t + 2) % 3];
        let curr = &curves[t % 3];
        let next = &curves[(t + 1) % 3];
        let mut left = 0.0;
        for k in 0..POINTS {
            let gain = 0.25 * (prev[k] + 2.0 * curr[k] + next[k]);
            row[k * 2] += gain;
            if k != 0 {
                row[k * 2 - 1] += 0.5 * (left + gain);
            }
            left = gain;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(ph: Ph) -> MelFrameMeta {
        MelFrameMeta {
            ph,
            stress: 1,
            u: 0.5,
            voicing: 1.0,
            f0_hz: 170.0,
            word_idx: 0,
            clause_idx: 0,
        }
    }

    // A flat spectrum makes the physical transfer function directly observable.
    fn spectrum(cfg: &VoiceConfig, ph: Ph) -> Vec<f32> {
        let mut spec = vec![0.0; 3 * 2 * N_BINS];
        shape_spectrum(&mut spec, &[frame(ph); 3], cfg);
        for row in spec.chunks_exact(2 * N_BINS) {
            assert!(row[N_BINS..].iter().all(|&phase| phase == 0.0));
            assert!(row[..N_BINS].iter().all(|g| g.abs() <= 1.151));
        }
        spec[2 * N_BINS..3 * N_BINS].to_vec()
    }

    #[test]
    fn each_formant_moves_energy_from_its_old_peak_to_its_new_one() {
        let bin = |hz: f64| (hz * N_FFT as f64 / SAMPLE_RATE as f64).round() as usize;
        let peaks = |cfg: &VoiceConfig| {
            let [f1, f2, f3] = Pose::at(frame(Ph::AA)).unwrap().frequencies(cfg);
            let [(base, _), (f5, _)] = render::upper_formants(cfg);
            [
                f1,
                f2,
                f3,
                render::fourth_formant(base, f2, 170.0 / cfg.pitch_hz - 1.0),
                f5,
            ]
        };
        for cfg in [VoiceConfig::male(), VoiceConfig::female()] {
            let original = spectrum(&cfg, Ph::AA);
            for (i, hz) in peaks(&cfg).iter().enumerate() {
                let mut changed = cfg.clone();
                changed.formants[i] = 0.9;
                let adjusted = spectrum(&changed, Ph::AA);
                let old = bin(*hz);
                let new = bin(peaks(&changed)[i]);
                assert!(adjusted[old] < original[old], "F{} old peak", i + 1);
                assert!(adjusted[new] > original[new], "F{} new peak", i + 1);
            }
        }
    }

    #[test]
    fn extreme_settings_preserve_phase_and_leave_frication_and_silence_alone() {
        for mut cfg in [VoiceConfig::male(), VoiceConfig::female()] {
            for (length, scale) in [(12.2, 1.35), (21.5, 0.75)] {
                cfg.tract_length_cm = length;
                cfg.formants = [scale; 5];
                for ph in crate::config::VOWEL_KEYS {
                    assert!(spectrum(&cfg, ph).iter().any(|g| g.abs() > 0.1));
                }
                for ph in [Ph::SIL, Ph::SH, Ph::T] {
                    assert_eq!(spectrum(&cfg, ph), vec![0.0; N_BINS]);
                }
            }
        }
    }
}
