//! A small, shared spectral correction for the physical voices. The network
//! predicts a relative level and a smooth spectral envelope from articulator
//! controls. Only the vocal tract supplies samples. See tools/fit_tract_filter.py.

use super::{Frame, Gender, OnceLock, Ph, VoiceConfig, SAMPLES_PER_FRAME as HOP};

const PHONES: usize = Ph::Y as usize + 1;
const CONTROLS: usize = 20;
const DIM: usize = 32;
const BANDS: usize = 16;
const TAPS: usize = 24;
const HZ: [f32; BANDS] = [
    125., 310., 510., 730., 980., 1260., 1580., 1940., 2350., 2820., 3360., 4000., 4800., 5800.,
    7000., 8500.,
];

// Each projection stores quantized rows followed by a scale and bias per output.
// Decode once, transposing to make runs of output channels contiguous.
pub(super) struct Layer<const I: usize, const O: usize> {
    w: [[f32; O]; I],
    b: [f32; O],
}

impl<const I: usize, const O: usize> Layer<I, O> {
    pub(super) fn read(bytes: &mut &[u8]) -> Self {
        Self::decode(bytes, false)
    }

    // Only the spectral filter is packed. Source controllers use i8.
    fn decode(bytes: &mut &[u8], packed: bool) -> Self {
        let n = if packed { I * O * 3 / 4 } else { I * O };
        let (weights, floats) = bytes.split_at(n);
        let get = |i: usize| f32::from_le_bytes(floats[4 * i..4 * i + 4].try_into().unwrap());
        let mut w = [[0.; O]; I];
        for j in 0..O {
            let scale = get(j);
            for i in 0..I {
                let index = j * I + i;
                let q = if packed {
                    let at = index / 4 * 3;
                    let bits =
                        u32::from_le_bytes([weights[at], weights[at + 1], weights[at + 2], 0]);
                    let v = (bits >> ((index % 4) * 6)) as i8;
                    (v << 2) >> 2
                } else {
                    weights[index] as i8
                };
                w[i][j] = q as f32 * scale;
            }
        }
        *bytes = &floats[8 * O..];
        Self {
            w,
            b: std::array::from_fn(|j| get(O + j)),
        }
    }

    pub(super) fn forward(&self, x: &[f32; I]) -> [f32; O] {
        let mut y = self.b;
        for (&v, row) in x.iter().zip(&self.w) {
            for j in 0..O {
                y[j] += v * row[j];
            }
        }
        y
    }
}

struct Model {
    input: Layer<{ 3 * PHONES + CONTROLS }, DIM>,
    hidden: Layer<DIM, DIM>,
    output: Layer<DIM, { BANDS + 1 }>,
    basis: [[f32; TAPS]; BANDS],
}

fn model() -> &'static Model {
    static MODEL: OnceLock<Model> = OnceLock::new();
    MODEL.get_or_init(|| {
        let data: &[u8; 5256] = include_bytes!("tract_filter.bin");
        // Decode the packed bytes once. Avoid embedding an extra copy of
        // the decoded matrices in optimized WebAssembly instructions.
        let mut bytes = std::hint::black_box(&data[..]);
        let input = Layer::decode(&mut bytes, true);
        let hidden = Layer::decode(&mut bytes, true);
        let output = Layer::decode(&mut bytes, true);
        assert!(bytes.is_empty());
        Model {
            input,
            hidden,
            output,
            basis: basis(),
        }
    })
}

// Cosine transform of linearly interpolated log magnitude. Fold negative
// quefrencies onto the positive side to get a causal, minimum-phase filter.
fn basis() -> [[f32; TAPS]; BANDS] {
    let mut basis = [[0.; TAPS]; BANDS];
    const N: usize = 128;
    for k in 0..N {
        let w = (k as f32 + 0.5) / N as f32;
        let hz = w * super::SAMPLE_RATE as f32 * 0.5;
        let hi = HZ.partition_point(|&f| f < hz).clamp(1, BANDS - 1);
        let f = ((hz - HZ[hi - 1]) / (HZ[hi] - HZ[hi - 1])).clamp(0., 1.);
        for i in 0..TAPS {
            let cosine = (std::f32::consts::PI * w * i as f32).cos();
            let scale = (std::f32::consts::LN_10 / 20.) / N as f32;
            let v = scale * if i == 0 { 1. } else { 2. * cosine };
            basis[hi - 1][i] += v * (1. - f);
            basis[hi][i] += v * f;
        }
    }
    basis
}

pub(super) fn voice(f: &Frame) -> f32 {
    (f.av + f.avb * 0.7).clamp(0., 1.) as f32
}
pub(super) fn noise(f: &Frame) -> f32 {
    (f.af * 2.2 + f.ah * 1.8).clamp(0., 1.) as f32
}

impl Model {
    fn predict(&self, frames: &[Frame], i: usize, female: bool) -> [f32; BANDS + 1] {
        let f = &frames[i];
        let last = frames.len() - 1;
        let a = &frames[i.saturating_sub(4)];
        let b = &frames[(i + 4).min(last)];
        let base_pitch = if female { 195.5 } else { 104.0 };
        let controls = [
            if female { 1. } else { -1. },
            (f.f0 as f32 / base_pitch - 1.) * 2.,
            (f.f1 as f32 - 550.) / 320.,
            (f.f2 as f32 - 1650.) / 800.,
            (f.f3 as f32 - 2600.) / 600.,
            voice(f),
            noise(f),
            f.jaw as f32,
            f.t_h as f32,
            f.t_f as f32,
            f.t_tip as f32,
            f.lip_r as f32,
            f.lip_s as f32,
            f.lip_c as f32,
            f.velum as f32,
            voice(b) - voice(a),
            noise(b) - noise(a),
            (b.f1 - a.f1) as f32 / 400.,
            (b.f2 - a.f2) as f32 / 900.,
            (b.f3 - a.f3) as f32 / 800.,
        ];
        // Select just three rows for the one-hot phone contexts at +/-30 ms.
        let mut h = self.input.b;
        for (offset, index) in [i.saturating_sub(6), i, (i + 6).min(last)]
            .into_iter()
            .enumerate()
        {
            let row = &self.input.w[offset * PHONES + frames[index].phone as usize];
            for j in 0..DIM {
                h[j] += row[j];
            }
        }
        for (v, row) in controls.into_iter().zip(&self.input.w[3 * PHONES..]) {
            let v = v.clamp(-1.5, 1.5);
            for j in 0..DIM {
                h[j] += v * row[j];
            }
        }
        let h = self.hidden.forward(&h.map(f32::tanh));
        self.output.forward(&h.map(f32::tanh))
    }

    fn taps(&self, db: &[f32; BANDS]) -> [f32; TAPS] {
        let mut c = [0.; TAPS];
        for (v, row) in db.iter().zip(&self.basis) {
            for j in 0..TAPS {
                c[j] += v * row[j];
            }
        }
        // Exponentiate the real cepstrum by power-series recurrence.
        let mut h = [0.; TAPS];
        h[0] = c[0].exp();
        for n in 1..TAPS {
            let mut sum = 0.;
            for j in 1..=n {
                sum += j as f32 * c[j] * h[n - j];
            }
            h[n] = sum / n as f32;
        }
        h
    }
}

// A word ending and the next onset share one response. Fade it in and
// out over 45 ms, stopping immediately at silence. Separate vowel rows
// follow the stress and the progress through the nucleus.
fn flow(frames: &[Frame], i: usize, db: &mut [f32; BANDS]) {
    const FLOW: &[u8; (2 * PHONES + 64) * BANDS] = include_bytes!("flow.bin");
    let mut add = |row: usize, weight: f32| {
        for (v, &byte) in db.iter_mut().zip(&FLOW[row * BANDS..]) {
            *v += byte as i8 as f32 * weight;
        }
    };
    let f = &frames[i];
    if f.word < 0 {
        return;
    }
    for direction in [-1isize, 1] {
        for step in 1..=9 {
            let at = i.wrapping_add_signed(direction * step);
            let Some(other) = frames.get(at) else { break };
            if other.word == f.word {
                continue;
            }
            if other.word >= 0 && other.clause_idx == f.clause_idx {
                let boundary = if direction < 0 { at + 1 } else { at };
                let t = 1. - (step as f32 - 0.5) / 9.;
                let weight = t * t * (3. - 2. * t);
                add(frames[boundary - 1].phone as usize, weight);
                add(PHONES + frames[boundary].phone as usize, weight);
            }
            break;
        }
    }
    if f.phone.is_vowel() {
        let same = |g: &Frame| g.phone == f.phone && g.word == f.word;
        let left = frames[..i].iter().rev().take_while(|g| same(g)).count();
        let right = frames[i + 1..].iter().take_while(|g| same(g)).count();
        let position = (left as f32 - right as f32) / (left + right + 1) as f32;
        let vowel =
            2 * PHONES + f.phone as usize - Ph::IY as usize + 16 * usize::from(f.stress == 1);
        add(vowel, 0.85);
        add(vowel + 32, position);
    }
}

// tools/fit_connected_speech.py fits the body and both edges separately. The neighbouring
// targets supply context up to 30 ms before or after a transition. Everything
// is on the existing 5 ms clock and feeds the same minimum-phase filter.
fn connected(frames: &[Frame], i: usize, amount: f32, target: &mut [f32; BANDS]) {
    const DATA: &[u8; 5 * PHONES * BANDS] = include_bytes!("connected.bin");
    const RANGE: usize = 6;
    let phone = frames[i].phone;
    let row = |j: usize| frames[j].phone;
    let left = (1..=RANGE)
        .take_while(|&k| i >= k && row(i - k) == phone)
        .count();
    let right = (1..=RANGE)
        .take_while(|&k| i + k < frames.len() && row(i + k) == phone)
        .count();
    let prev = row(i.saturating_sub(RANGE));
    let next = row((i + RANGE).min(frames.len() - 1));
    let rows = [
        (phone, 1.),
        (phone, (RANGE - left) as f32 / RANGE as f32),
        (phone, (RANGE - right) as f32 / RANGE as f32),
        (prev, if prev == phone { 0. } else { 0.54 }),
        (next, if next == phone { 0. } else { 0.54 }),
    ];
    let mut db = [0.; BANDS];
    for (k, (ph, weight)) in rows.into_iter().enumerate() {
        if weight == 0. {
            continue;
        }
        let start = (k * PHONES + ph as usize) * BANDS;
        for j in 0..BANDS {
            db[j] += weight * DATA[start + j] as i8 as f32;
        }
    }
    flow(frames, i, &mut db);
    for j in 0..BANDS {
        target[j] += amount * (db[j] * 0.05).clamp(-7., 6.);
    }
}

pub(super) struct Filter {
    female: bool,
    pub(super) mix: f32,
    clarity: f32,
    db: [f32; BANDS],
    previous: [f32; TAPS],
    history: [f32; TAPS - 1],
}

const IDENTITY: [f32; TAPS] = {
    let mut taps = [0.; TAPS];
    taps[0] = 1.;
    taps
};

impl Filter {
    pub fn new(cfg: &VoiceConfig) -> Self {
        Self {
            female: cfg.gender == Gender::Female,
            mix: (cfg.tract_detail.clamp(0., 1.) * cfg.expressiveness.clamp(0., 1.)) as f32,
            clarity: if cfg.gender == Gender::Female && !cfg.articulation.is_empty() && !cfg.whisper
            {
                ((cfg.tract_detail / 0.12).clamp(0., 1.) * cfg.expressiveness.clamp(0., 1.)) as f32
            } else {
                0.
            },
            db: [0.; BANDS],
            previous: IDENTITY,
            history: [0.; TAPS - 1],
        }
    }

    pub fn reset(&mut self) {
        self.db.fill(0.);
        self.history.fill(0.);
        self.previous = IDENTITY;
    }

    pub fn process(
        &mut self,
        frames: &[Frame],
        i: usize,
        vowel: super::vowel::Gesture,
        samples: &mut [f64; HOP],
    ) {
        let net = model();
        let mut target = [0.; BANDS];
        if let Some(f) = frames.get(i).filter(|f| f.phone != Ph::SIL) {
            let pred = net.predict(frames, i, self.female);
            // The lower voice benefits most on voiced consonants. Give its
            // vowels less correction and protect the dry consonant attacks.
            let level = pred[0].clamp(-8., 6.) * 0.6;
            let strength = self.mix
                * if self.female || (f.phone.is_voiced() && !f.phone.is_vowel()) {
                    1.0
                } else if f.phone.is_vowel() {
                    0.4
                } else {
                    0.25
                };
            for j in 0..BANDS {
                let shape = pred[j + 1].clamp(-10., 10.);
                let band = if j < 5 { 1.0 } else { 0.8 };
                target[j] = strength * (level + band * shape).clamp(-10., 8.);
            }
            if self.clarity > 0. {
                connected(frames, i, self.clarity, &mut target);
            }
        }
        vowel.colour(&mut target);
        for j in 0..BANDS {
            self.db[j] += 0.65 * (target[j] - self.db[j]);
        }
        let taps = net.taps(&self.db);
        // Crossfade over a frame. The input history and the last response
        // follow the renderer, so splitting a stream never restarts a filter.
        let mut input = [0f32; HOP + TAPS - 1];
        input[..TAPS - 1].copy_from_slice(&self.history);
        for j in 0..HOP {
            input[TAPS - 1 + j] = samples[j] as f32;
        }
        self.history.copy_from_slice(&input[HOP..]);
        let mut y = [0f32; HOP];
        for k in 0..TAPS {
            let from = self.previous[k];
            let step = (taps[k] - from) / HOP as f32;
            for j in 0..HOP {
                y[j] += input[TAPS - 1 - k + j] * (from + (j + 1) as f32 * step);
            }
        }
        for j in 0..HOP {
            samples[j] = y[j] as f64;
        }
        self.previous = taps;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::Renderer;
    use crate::TTS;

    #[test]
    fn a_flat_spectrum_changes_only_gain() {
        for db in [-5., 0., 7.] {
            let h = model().taps(&[db; BANDS]);
            assert!((h[0] - 10f32.powf(db / 20.)).abs() < 1e-5);
            assert!(h[1..].iter().all(|v| v.abs() < 1e-5));
        }
    }

    #[test]
    fn signed_six_bit_rows_match_training_order() {
        let mut data = vec![225, 247, 7]; // -31, 31, -1, 1
        data.extend(0.5f32.to_le_bytes());
        data.extend(2f32.to_le_bytes());
        let mut bytes = &data[..];
        let layer = Layer::<4, 1>::decode(&mut bytes, true);
        assert_eq!(layer.w, [[-15.5], [15.5], [-0.5], [0.5]]);
        assert_eq!(layer.b, [2.]);
        assert!(bytes.is_empty());
    }

    #[test]
    fn connected_speech_respects_voice_and_bypass_controls() {
        for mut cfg in [VoiceConfig::male(), VoiceConfig::female()] {
            cfg.tract_detail = 0.12;
            cfg.expressiveness = 1.;
            assert_eq!(Filter::new(&cfg).clarity, 0.);
            cfg.articulation.insert("OW".into(), [0; 4]);
            if cfg.gender == Gender::Male {
                assert_eq!(Filter::new(&cfg).clarity, 0.);
                continue;
            }
            assert_eq!(Filter::new(&cfg).clarity, 1.);
            cfg.whisper = true;
            assert_eq!(Filter::new(&cfg).clarity, 0.);
            cfg.whisper = false;
            cfg.tract_detail = 0.06;
            assert_eq!(Filter::new(&cfg).clarity, 0.5);
            cfg.expressiveness = 0.;
            assert_eq!(Filter::new(&cfg).clarity, 0.);
        }
    }

    #[test]
    fn vowel_body_is_steady_and_both_edges_respond_to_context() {
        let mut vowel = crate::render::silent_tail_frame(187.);
        vowel.phone = Ph::OW;
        let mut frames = vec![vowel; 24];
        frames[0].phone = Ph::B;
        frames[23].phone = Ph::T;
        let curve = |i| {
            let mut db = [0.; BANDS];
            connected(&frames, i, 1., &mut db);
            assert!(db.iter().all(|v| (-7.0..=6.0).contains(v)));
            db
        };
        assert_eq!(curve(7), curve(16));
        assert_ne!(curve(1), curve(7));
        assert_ne!(curve(22), curve(16));
        assert_ne!(curve(1), curve(22));
    }

    #[test]
    fn both_words_share_a_tapered_response_unless_separated() {
        let mut f = crate::render::silent_tail_frame(187.);
        f.word = 0;
        f.clause_idx = 0;
        f.phone = Ph::T;
        let mut frames = vec![f; 30];
        for g in &mut frames[15..] {
            g.word = 1;
            g.phone = Ph::W;
        }
        let curve = |frames: &[Frame], i| {
            let mut db = [0.; BANDS];
            flow(frames, i, &mut db);
            db
        };
        let neutral = [0.; BANDS];
        assert_eq!(curve(&frames, 5), neutral);
        assert_ne!(curve(&frames, 6), neutral);
        assert_eq!(curve(&frames, 14), curve(&frames, 15));
        assert_ne!(curve(&frames, 14), curve(&frames, 6));
        frames[15].clause_idx = 1;
        assert_eq!(curve(&frames, 14), neutral);
        frames[15].word = -1;
        assert_eq!(curve(&frames, 14), neutral);
        assert_eq!(curve(&frames, 16), neutral);
    }

    #[test]
    fn held_vowel_response_tracks_progress_and_stress() {
        let mut f = crate::render::silent_tail_frame(187.);
        f.word = 0;
        f.phone = Ph::IY;
        let curve = |stress, i| {
            let mut db = [0.; BANDS];
            flow(&vec![Frame { stress, ..f.clone() }; 36], i, &mut db);
            db
        };
        assert_ne!(curve(1, 5), curve(1, 30));
        assert_ne!(curve(1, 16), curve(0, 16));
    }

    #[test]
    fn no_excitation_no_signal_even_with_maximum_detail() {
        let mut cfg = VoiceConfig::female();
        cfg.tract_detail = 1.;
        let mut filter = Filter::new(&cfg);
        let mut f = crate::render::silent_tail_frame(cfg.pitch_hz);
        f.phone = Ph::AE;
        f.av = 1.;
        let frames = [f];
        let mut samples = [0.; HOP];
        filter.process(&frames, 0, Default::default(), &mut samples);
        assert!(filter.db.iter().any(|v| v.abs() > 0.001));
        assert_eq!(samples, [0.; HOP]);
        samples[HOP - 1] = 1.;
        filter.process(&frames, 0, Default::default(), &mut samples);
        filter.reset();
        samples.fill(0.);
        filter.process(&frames, 0, Default::default(), &mut samples);
        assert_eq!(samples, [0.; HOP]);
    }

    #[test]
    fn filter_keeps_its_state_across_stream_chunks() {
        for mut cfg in [VoiceConfig::male(), VoiceConfig::female()] {
            cfg.tract_detail = 1.;
            cfg.articulation.insert("AY".into(), [0; 4]);
            for folds in [false, true] {
                cfg.folds = folds;
                let engine = TTS::new(cfg.clone());
                let (_, frames, _) = engine.prepare("Could we try again? Take your time.");
                let n = frames.len();
                let render = |chunk: usize, cfg: &VoiceConfig| {
                    let mut renderer = Renderer::speech(frames.clone(), cfg);
                    let mut pcm = vec![0.; n * HOP];
                    for output in pcm.chunks_mut(chunk * HOP) {
                        assert_eq!(renderer.render(output.len() / HOP, output), output.len());
                    }
                    pcm
                };
                let expected = render(n, &cfg);
                assert!(expected.iter().all(|v| v.is_finite() && v.abs() <= 1.));
                for chunk in [1, 7, 64] {
                    assert_eq!(render(chunk, &cfg), expected);
                }
                let mut off = cfg.clone();
                off.tract_detail = 0.;
                assert_ne!(render(n, &off), expected);
            }
        }
    }
}
