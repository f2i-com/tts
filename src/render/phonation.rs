//! A character-conditioned glottal pulse for the LF source. Targets are
//! inverse-filtered estimates from Qwen speech (tools/fit_glottis.py).
//! The oscillator still owns pitch, phase, jitter and the voicing gate.
use super::fold_context::{Context, Prediction};
use super::source::Motion;
use super::tract_filter::Layer;
use super::{Frame, Gender, OnceLock, VoiceConfig, SAMPLES_PER_FRAME};

/// A short, tapered pressure wave centred on LF closure. The fourth
/// and sixth harmonics of the window frequency excite the two upper
/// bands independently. Both have zero mean over this window.
#[inline]
pub(super) fn contact_pulse(u: f64, gains: [f64; 2]) -> f64 {
    if u.abs() >= 1. {
        return 0.;
    }
    let c = (std::f64::consts::PI * u).cos();
    let c2 = 2. * c * c - 1.;
    let c4 = 2. * c2 * c2 - 1.;
    let c6 = c2 * (2. * c4 - 1.);
    0.5 * (1. + c) * (gains[0] * c4 + gains[1] * c6)
}

const N: usize = 64;
struct Model {
    input: Layer<12, 96>,
    hidden: Layer<96, 96>,
    output: Layer<96, N>,
}

fn model() -> &'static Model {
    static NET: OnceLock<Model> = OnceLock::new();
    NET.get_or_init(|| {
        let data: &[u8; 18560] = include_bytes!("phonation.bin");
        let mut bytes = std::hint::black_box(&data[..]);
        let model = Model {
            input: Layer::read(&mut bytes),
            hidden: Layer::read(&mut bytes),
            output: Layer::read(&mut bytes),
        };
        assert!(bytes.is_empty());
        model
    })
}

/// First eight partials of the character's physical pulse, with time zero
/// at closure. Retain the profile's LF phase even when the learned
/// derivative and LF source have different harmonic balances.
struct Partials {
    coefficients: [[f32; 2]; 8],
}

fn basis() -> &'static [[f32; 2]; N] {
    static BASIS: OnceLock<[[f32; 2]; N]> = OnceLock::new();
    BASIS.get_or_init(|| {
        std::array::from_fn(|i| {
            let (sin, cos) = (std::f32::consts::TAU * i as f32 / N as f32).sin_cos();
            [cos, sin]
        })
    })
}

impl Partials {
    fn new(renderer: &super::Renderer) -> Self {
        use super::{glottal_tables, UG_SIZE};
        let modal = &renderer.pulses.table(renderer.st.oq_idx).eg_modal;
        let warm = &glottal_tables().eg_warm;
        let mix = renderer.warmth as f32 * if renderer.is_female { 0.76 } else { 0.64 };
        let mut coefficients = [[0.; 2]; 8];
        // A band-limited table avoids aliasing in this projection.
        let level = super::MIP_HARMONICS
            .iter()
            .position(|&h| h < N / 2)
            .unwrap();
        for i in 0..N {
            let j = level * UG_SIZE
                + ((i * UG_SIZE / N + (0.78 * UG_SIZE as f32).round() as usize) % UG_SIZE);
            let sample = (modal[j] + mix * (warm[j] - modal[j])) * (2. / N as f32);
            for (h, c) in coefficients.iter_mut().enumerate() {
                let [cos, sin] = basis()[i * (h + 1) % N];
                c[0] += cos * sample;
                c[1] += sin * sample;
            }
        }
        Self { coefficients }
    }

    fn vary(&self, rate: &mut [f32; N], delta: [f32; 5], context: Option<&Prediction>) {
        // Compensate for part of the downstream pulse blend. Use additive
        // differences so the LF pulse still sets the underlying timbre.
        for (h, &[a, b]) in self.coefficients.iter().enumerate() {
            let motion = if h < 4 { delta[h] } else { 0. };
            let db = (motion + context.map_or(0., |p| p.partials[h])).clamp(-4., 4.);
            let gain = 10f32.powf(db / 20.);
            let phase = if h == 1 {
                delta[4].clamp(-0.48, 0.48)
            } else {
                0.
            };
            let (sin, cos) = phase.sin_cos();
            let x = 2.77 * (gain * (a * cos + b * sin) - a);
            let y = 2.77 * (gain * (b * cos - a * sin) - b);
            for (i, sample) in rate.iter_mut().enumerate() {
                let [c, s] = basis()[i * (h + 1) % N];
                *sample += c * x + s * y;
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Pulse {
    rate: [f32; N],
    flow: [f32; N],
    drive: [f32; 6],
    scales: [f32; 8],
}

impl Pulse {
    fn predict(
        x: &[f32; 12],
        changes: Option<(&Partials, [f32; 5])>,
        context: Option<Prediction>,
    ) -> Self {
        let net = model();
        let h = net.input.forward(x).map(f32::tanh);
        let mut rate = net.output.forward(&net.hidden.forward(&h).map(f32::tanh));
        // Match LF table units. Remove DC before integrating so that flow
        // wraps continuously even after row quantization.
        let mean = rate.iter().sum::<f32>() / N as f32;
        let scale = ((rate.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / N as f32)
            .max(1e-10))
        .sqrt()
        .recip();
        for v in &mut rate {
            *v = (*v - mean) * scale;
        }
        if let Some(p) = &context {
            let mix = p.strength * 0.69;
            for (a, b) in rate.iter_mut().zip(p.pulse) {
                *a += mix * (b - *a);
            }
        }
        if let Some((partials, delta)) = changes {
            if delta != [0.; 5] || context.is_some() {
                partials.vary(&mut rate, delta, context.as_ref());
            }
        }
        let mut flow = [0.; N];
        let (mut sum, mut lo, mut hi) = (0f32, 0f32, 0f32);
        for (v, f) in rate.iter().zip(&mut flow) {
            *f = sum + 0.5 * *v;
            sum += *v;
            lo = lo.min(*f);
            hi = hi.max(*f);
        }
        let gain = (hi - lo).max(1e-5).recip();
        Self {
            rate,
            scales: context.as_ref().map_or([0.; 8], |p| p.scales),
            drive: context.map_or([0.; 6], |p| p.drive),
            flow: flow.map(|v| ((v - lo) * gain).clamp(0., 1.)),
        }
    }
}

// Cache only the adjacent frames plus a neutral lower-register pulse.
pub(super) struct Source {
    character: [f32; 8],
    pitch: f32,
    partials: Partials,
    context: Context,
    pub(super) cycle: super::cycles::Cycle,
    neutral: Option<[f32; N]>,
    current: Option<Pulse>,
    next: Option<Pulse>,
}

pub(super) fn character(c: &VoiceConfig) -> [f32; 8] {
    let female = c.gender == Gender::Female;
    [
        if female { 1. } else { -1. },
        (c.pitch_hz - if female { 195. } else { 110. }) / 30.,
        c.tract_length_cm - if female { 14.4 } else { 17.2 },
        (c.warmth - 0.6) * 5.,
        (c.open_quotient - 0.66) * 16.,
        (c.closure - 0.55) * 4.,
        (c.breathiness - 0.13) * 10.,
        (c.chest_resonance - 0.5) * 6.,
    ]
    .map(|v| v.clamp(-2., 2.) as f32)
}

impl Source {
    pub(super) fn new(c: &VoiceConfig, renderer: &super::Renderer) -> Self {
        let female = c.gender == Gender::Female;
        let character = character(c);
        Self {
            character,
            partials: Partials::new(renderer),
            context: Context::default(),
            cycle: super::cycles::Cycle::new(c.seed, c.variation as f32),
            pitch: c.pitch_hz as f32,
            neutral: (!female).then(|| Pulse::predict(&[0.; 12], None, None).rate),
            current: None,
            next: None,
        }
    }

    fn predict(&mut self, frames: &[Frame], motion: &[Motion], i: usize) -> Option<Pulse> {
        frames.get(i)?;
        let voice = |j: usize| {
            let [av, avb, _, _] = motion[j].levels(&frames[j]);
            (av + 0.7 * avb).clamp(0., 1.) as f32
        };
        if voice(i) < 0.01 {
            return None;
        }
        let a = i.saturating_sub(4);
        let b = (i + 4).min(frames.len() - 1);
        let hz = |j: usize| (frames[j].f0 as f32 + motion[j].pitch_offset_hz).max(50.);
        // AV is linear. Use its dB level as a proxy for the reference
        // level relative to a strong vowel, with +/-20 ms of context.
        let db = |j: usize| 20. * voice(j).max(0.01).log10();
        let slope = if voice(a).min(voice(b)) > 0.1 {
            6. * (hz(b) / hz(a)).log2()
        } else {
            0.
        };
        let mut x = [0.; 12];
        x[..8].copy_from_slice(&self.character);
        x[8..].copy_from_slice(&[
            3. * (hz(i) / self.pitch).log2(),
            (db(i) + 6.) / 8.,
            slope,
            (db(b) - db(a)) / 12.,
        ]);
        Some(Pulse::predict(
            &x.map(|v| v.clamp(-2., 2.)),
            Some((&self.partials, motion[i].partials)),
            self.context.predict(frames, i, &self.character, self.pitch),
        ))
    }

    pub(super) fn advance(
        &mut self,
        frames: &[Frame],
        motion: &[Motion],
        i: usize,
    ) -> [[f32; 6]; 2] {
        self.current = if i == 0 {
            self.predict(frames, motion, 0)
        } else {
            self.next.take()
        };
        self.next = self.predict(frames, motion, i + 1);
        [&self.current, &self.next].map(|p| p.as_ref().map_or([0.; 6], |p| p.drive))
    }

    pub(super) fn begin_cycle(&mut self, sample: usize) {
        let t = sample as f32 / SAMPLES_PER_FRAME as f32;
        let a = self.current.as_ref().map_or([0.; 8], |p| p.scales);
        let b = self.next.as_ref().map_or([0.; 8], |p| p.scales);
        self.cycle.begin(std::array::from_fn(|k| a[k] + t * (b[k] - a[k])));
    }

    #[inline]
    pub(super) fn blend(
        &self,
        phase: f64,
        sample: usize,
        mix: f64,
        rate: f64,
        flow: f64,
    ) -> (f64, f64) {
        let (a, b) = match (&self.current, &self.next) {
            (Some(a), Some(b)) => (a, b),
            (Some(p), None) | (None, Some(p)) => (p, p),
            _ => return (rate, flow),
        };
        // LF closures line up at 0.78. The learned pulse starts at closure.
        let x = ((phase + (1. - 0.78)) * N as f64) as f32;
        let i = (x as usize) & (N - 1);
        let j = (i + 1) & (N - 1);
        let u = x - (x as usize) as f32;
        let t = sample as f32 / SAMPLES_PER_FRAME as f32;
        let interp = |p: &[f32; N], q: &[f32; N]| {
            let left = p[i] + (p[j] - p[i]) * u;
            let right = q[i] + (q[j] - q[i]) * u;
            f64::from(left + t * (right - left))
        };
        // Blending in the whole pulse dulls the lower voices. Keep
        // their LF closure and add the learned change from neutral instead.
        let reference = self
            .neutral
            .as_ref()
            .map_or(rate, |p| f64::from(p[i] + (p[j] - p[i]) * u));
        let (change, air) = self.cycle.at(phase);
        (
            rate + mix * (interp(&a.rate, &b.rate) - reference + change),
            flow + mix * ((interp(&a.flow, &b.flow) + air).clamp(0., 1.) - flow),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::{silent_tail_frame, Ph, Renderer};

    #[test]
    fn closure_is_bounded_and_adds_no_dc() {
        for gains in [[1., 0.], [0., 1.], [0.25, 0.55]] {
            let peak = gains[0] + gains[1];
            assert_eq!(contact_pulse(0., gains), peak);
            for u in [-2., -1., 1., 2.] {
                assert_eq!(contact_pulse(u, gains), 0.);
            }
            let mut sum = 0.;
            for i in -128..128 {
                let u = f64::from(i) / 128.;
                let v = contact_pulse(u, gains);
                assert!(v.abs() <= peak);
                assert_eq!(v, contact_pulse(-u, gains));
                sum += v;
            }
            assert!(sum.abs() < 1e-10);
        }
    }

    #[test]
    fn derivative_and_flow_match_across_cycle_and_frame_boundaries() {
        let c = VoiceConfig::female();
        let mut source = Source::new(&c, &Renderer::new(vec![silent_tail_frame(c.pitch_hz)], &c));
        let mut frames = vec![silent_tail_frame(c.pitch_hz); 10];
        for (i, f) in frames.iter_mut().enumerate() {
            f.av = 0.5 + 0.05 * i as f64;
            f.f0 = c.pitch_hz + i as f64 * 3.;
        }
        let motion = vec![Motion::default(); frames.len()];
        source.advance(&frames, &motion, 0);
        let p = source.current.unwrap();
        assert!(p.rate.iter().sum::<f32>().abs() < 0.001);
        assert!((p.rate.iter().map(|v| v * v).sum::<f32>() - N as f32).abs() < 0.001);
        assert!(p.rate[0] < -1.);
        assert!(p.flow.iter().all(|v| (0.0..=1.0).contains(v)));
        assert_ne!(p.rate, source.next.unwrap().rate);
        let end = source.blend(1., SAMPLES_PER_FRAME, 0.5, 0., 0.);
        source.advance(&frames, &motion, 1);
        let start = source.blend(0., 0, 0.5, 0., 0.);
        assert!((end.0 - start.0).abs() < 1e-5 && (end.1 - start.1).abs() < 1e-5);
        assert_eq!(source.blend(0.2, 10, 0., 0.6, 0.2), (0.6, 0.2));
    }

    #[test]
    fn neural_folds_follow_the_speech_controls_and_stream_continuously() {
        for mut cfg in [VoiceConfig::male(), VoiceConfig::female()] {
            let mut frames = vec![silent_tail_frame(cfg.pitch_hz); 60];
            for f in &mut frames[2..58] {
                f.phone = Ph::AE;
                f.f0 = cfg.pitch_hz;
                f.stress = 1;
                f.av = 0.89;
            }
            let renderer = |c: &VoiceConfig| Renderer::speech(frames.clone(), c);
            assert!(renderer(&cfg).phonation.is_none());
            cfg.tract_detail = 0.45;
            assert!(Renderer::new(frames.clone(), &cfg).phonation.is_none());
            let mut detailed = renderer(&cfg);
            let mut chunked = renderer(&cfg);
            let mut plain = renderer(&cfg);
            assert!(plain.phonation.take().is_some());
            let mut pcm = vec![0.; frames.len() * SAMPLES_PER_FRAME];
            let mut chunks = pcm.clone();
            let mut lf = pcm.clone();
            detailed.render(frames.len(), &mut pcm);
            plain.render(frames.len(), &mut lf);
            for block in chunks.chunks_mut(7 * SAMPLES_PER_FRAME) {
                chunked.render(7, block);
            }
            assert_ne!(pcm, lf);
            assert_eq!(pcm, chunks);
            cfg.folds = true;
            assert!(renderer(&cfg).phonation.is_none());
            cfg.folds = false;
            cfg.whisper = true;
            assert!(renderer(&cfg).phonation.is_none());
            cfg.whisper = false;
            cfg.expressiveness = 0.;
            assert!(renderer(&cfg).phonation.is_none());
        }
    }
}
