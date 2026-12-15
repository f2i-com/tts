//! Context-dependent glottal excitation, trained by tools/fit_fold_context.py.
//! Estimate both a closure-aligned derivative and changes in harmonic and
//! inter-harmonic energy. The physical source still owns phase and pitch.
use super::tract_filter::{noise, voice, Layer};
use super::{Frame, OnceLock, Ph};

struct Model {
    input: Layer<88, 128>,
    hidden: Layer<128, 128>,
    next: Layer<128, 128>,
    output: Layer<128, 80>,
}

fn model() -> &'static Model {
    static MODEL: OnceLock<Model> = OnceLock::new();
    MODEL.get_or_init(|| {
        let data: &[u8; 57984] = include_bytes!("fold_context.bin");
        let mut bytes = std::hint::black_box(&data[..]);
        let input = Layer::read(&mut bytes);
        let hidden = Layer::read(&mut bytes);
        let next = Layer::read(&mut bytes);
        let output = Layer::read(&mut bytes);
        assert!(bytes.is_empty());
        Model {
            input,
            hidden,
            next,
            output,
        }
    })
}

// The texture fit sees the same physical controls as the pulse generator.
// It measures peak and between-harmonic energy independently, after the
// rest of the signal path. See tools/fit_texture.py.
fn texture(x: &[f32; 88]) -> [f32; 10] {
    type Network = (Layer<88, 32>, Layer<32, 24>, Layer<24, 10>);
    static NET: OnceLock<Network> = OnceLock::new();
    let (input, hidden, output) = NET.get_or_init(|| {
        let data: &[u8; 4352] = include_bytes!("texture.bin");
        let mut bytes = std::hint::black_box(&data[..]);
        let layers = (
            Layer::read(&mut bytes),
            Layer::read(&mut bytes),
            Layer::read(&mut bytes),
        );
        assert!(bytes.is_empty());
        layers
    });
    let h = input.forward(x).map(f32::tanh);
    let h = hidden.forward(&h).map(f32::tanh);
    let y = output.forward(&h);
    let db = [5., 6., 8., 8., 7., 9., 9., 7., 9., 9.];
    std::array::from_fn(|i| (y[i] * db[i]).clamp(-12., 12.))
}

pub(super) struct Prediction {
    pub pulse: [f32; 64],
    pub scales: [f32; 8],
    pub partials: [f32; 8],
    pub strength: f32,
    // Linear pressure, voiced shelf, breath leak, glottal chink.
    // Then the two upper resonances excited by each closure.
    pub drive: [f32; 6],
}

// Store just the current phone boundaries. A stream never needs to
// allocate an array of per-frame neural predictions for the utterance.
#[derive(Default)]
pub(super) struct Context {
    first: usize,
    end: usize,
}

impl Context {
    fn features(
        &mut self,
        frames: &[Frame],
        i: usize,
        character: &[f32; 8],
        base: f32,
    ) -> [f32; 88] {
        let f = &frames[i];
        if i >= self.end {
            self.first = i;
            while self.first > 0 && frames[self.first - 1].phone == f.phone {
                self.first -= 1;
            }
            self.end = i + 1;
            while self.end < frames.len() && frames[self.end].phone == f.phone {
                self.end += 1;
            }
        }
        let mut x = [0.; 88];
        x[..8].copy_from_slice(character);
        x[8 + f.phone as usize] = 1.;
        for (row, offset) in x[49..84].chunks_exact_mut(7).zip([-16, -5, 0, 5, 16]) {
            let g = &frames[i.saturating_add_signed(offset).min(frames.len() - 1)];
            row.copy_from_slice(&[
                3. * ((g.f0 as f32).max(50.) / base).log2(),
                (g.f1 as f32 - 550.) / 320.,
                (g.f2 as f32 - 1650.) / 800.,
                (g.f3 as f32 - 2600.) / 600.,
                2. * voice(g) - 1.,
                2. * noise(g) - 1.,
                2. * g.jaw as f32 - 1.,
            ]);
        }
        let n = (self.end - self.first) as f32;
        x[84..].copy_from_slice(&[
            (2. * (i - self.first) as f32 + 1.) / n - 1.,
            (n - 24.) / 16.,
            if f.stress == 1 && f.phone.is_vowel() {
                1.
            } else {
                0.
            },
            2. * i as f32 / frames.len() as f32 - 1.,
        ]);
        x.map(|v| v.clamp(-2., 2.))
    }

    pub(super) fn predict(
        &mut self,
        frames: &[Frame],
        i: usize,
        character: &[f32; 8],
        base: f32,
    ) -> Option<Prediction> {
        let f = &frames[i];
        if !(f.phone.is_vowel() || f.phone as u8 >= Ph::M as u8) || voice(f) <= 0.2 {
            return None;
        }
        let x = self.features(frames, i, character, base);
        let net = model();
        let h = net.input.forward(&x).map(f32::tanh);
        let h = net.hidden.forward(&h).map(f32::tanh);
        let h = net.next.forward(&h).map(f32::tanh);
        let y = net.output.forward(&h);
        let centre = y[..64].iter().sum::<f32>() / 64.;
        let scale = (y[..64].iter().map(|v| (v - centre).powi(2)).sum::<f32>() / 64.)
            .max(1e-8)
            .sqrt()
            .recip();
        let mut pulse = std::array::from_fn(|j| (y[j] - centre) * scale);
        // Ease in over a few frames at joins. Preserve short closures
        // and keep voicing from creeping into the following consonant.
        let edge = ((i - self.first + 1).min(self.end - i) as f32 / 5.).min(1.);
        let strength =
            edge * (2.5 * (voice(f) - 0.2)).min(1.) * if f.phone.is_vowel() { 1. } else { 0.48 };
        let cycle_scales = super::cycles::predict(&h, strength, &mut pulse);
        let residual = &y[64..];
        let scales = [4., 5., 6., 7., 8., 8., 8., 8.];
        let colour = texture(&x);
        let partials = std::array::from_fn(|j| {
            let change = (residual[j] * scales[j]).clamp(-7., 7.);
            let body = if j < 4 { 0.21 * colour[j] } else { 0. };
            (change * 0.10 + body) * strength
        });
        // Gains are relative to the user's settings. Boost coherent high
        // partials independently of the floor between them. Never add new
        // noise to a dry voice or replace an authored level envelope.
        let db = |v: f32| (10f32.powf(v / 20.) - 1.) * strength;
        let brightness = 0.25 * residual[8] + 0.8 * residual[9] + residual[10];
        let leak = residual[13] + 0.28 * residual[15];
        let chink = residual[11] + 0.5 * residual[12] + 0.35 * residual[15];
        let contact = |peak: f32, floor: f32| {
            strength * (0.19 + 0.036 * peak + 0.17 * (peak - floor)).clamp(0., 1.65)
        };
        let drive = [
            db((0.90 * residual[14]).clamp(-1.1, 1.1)),
            (1.54 * brightness + 0.027 * colour[4]).clamp(-0.8, 1.8) * strength,
            db((5.4 * leak + 0.149 * colour[9]).clamp(-6., 4.)),
            db((4.6 * chink + 0.125 * (colour[7] + colour[8]) * 0.5).clamp(-6., 4.)),
            contact(colour[5], colour[8]),
            contact(colour[6], colour[9]),
        ];
        Some(Prediction {
            pulse,
            scales: cycle_scales,
            partials,
            strength,
            drive,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::{phonation::character, silent_tail_frame, VoiceConfig};

    #[test]
    fn texture_depends_on_character_and_vowel() {
        let mut frames = [silent_tail_frame(150.)];
        frames[0].phone = Ph::IY;
        frames[0].av = 0.85;
        let response = |frames: &[Frame], cfg: &VoiceConfig| {
            let x = Context::default().features(frames, 0, &character(cfg), 150.);
            let y = texture(&x);
            assert!(y.iter().all(|v| (-12. ..=12.).contains(v)));
            y
        };
        let a = response(&frames, &VoiceConfig::male());
        let b = response(&frames, &VoiceConfig::female());
        frames[0].phone = Ph::AA;
        let c = response(&frames, &VoiceConfig::male());
        for other in [b, c] {
            assert_ne!(a[..4], other[..4]);
            assert_ne!(a[4..7], other[4..7]);
            assert_ne!(a[7..], other[7..]);
        }
    }

    #[test]
    fn context_tracks_phone_edges_and_nearby_articulation() {
        for cfg in [VoiceConfig::female(), VoiceConfig::male()] {
            let c = character(&cfg);
            let base = cfg.pitch_hz as f32;
            let mut frames = vec![silent_tail_frame(cfg.pitch_hz); 49];
            for f in &mut frames[1..48] {
                f.phone = Ph::IY;
                f.stress = 1;
                f.av = 0.89;
                f.f0 = cfg.pitch_hz;
            }
            let mut net = Context::default();
            assert!(net.predict(&frames, 0, &c, base).is_none());
            let start = net.predict(&frames, 1, &c, base).unwrap();
            let x = net.features(&frames, 24, &c, base);
            assert_eq!(x[9], 1.);
            assert_eq!(x[84..87], [0., 23. / 16., 1.]);
            let mid = net.predict(&frames, 24, &c, base).unwrap();
            assert!(start.strength < mid.strength);
            assert!(mid.pulse.iter().sum::<f32>().abs() < 0.001);
            assert!((mid.pulse.iter().map(|v| v * v).sum::<f32>() - 64.).abs() < 0.001);
            assert!(mid.drive.iter().all(|&v| (-1.0..=1.8).contains(&v)));
            frames[40].jaw = 0.8;
            let changed = net.predict(&frames, 24, &c, base).unwrap();
            assert_ne!(changed.pulse, mid.pulse);
            assert_ne!(changed.drive, mid.drive);
            let end = net.predict(&frames, 47, &c, base).unwrap();
            assert_eq!(start.strength, end.strength);
            frames[48].phone = Ph::M;
            assert!(net.predict(&frames, 48, &c, base).is_none());
            frames[48].av = 0.8;
            let nasal = net.predict(&frames, 48, &c, base).unwrap();
            assert!(nasal.strength > 0. && nasal.strength < end.strength);
            frames[48].phone = Ph::S;
            assert!(net.predict(&frames, 48, &c, base).is_none());
        }
    }
}
