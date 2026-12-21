//! Learn residual motion from aligned physical and Qwen speech before
//! either glottal source runs. Training and units in tools/fit_drive.py.
use super::source::Motion;
use super::tract_filter::{noise, voice, Layer};
use super::{Frame, Gender, OnceLock, Ph, VoiceConfig};

struct Model {
    input: Layer<80, 72>,
    hidden: Layer<72, 56>,
    output: Layer<56, 12>,
}

fn model() -> &'static Model {
    static MODEL: OnceLock<Model> = OnceLock::new();
    MODEL.get_or_init(|| {
        let data: &[u8; 11584] = include_bytes!("drive.bin");
        let mut bytes = std::hint::black_box(&data[..]);
        let input = Layer::read(&mut bytes);
        let hidden = Layer::read(&mut bytes);
        let output = Layer::read(&mut bytes);
        assert!(bytes.is_empty());
        Model {
            input,
            hidden,
            output,
        }
    })
}

struct Context<'a> {
    frames: &'a [Frame],
    first: usize,
    last: usize,
    female: bool,
}

impl Context<'_> {
    fn inputs(&self, i: usize, start: usize, end: usize) -> [f32; 80] {
        let mut x = [0.; 80];
        let ph = self.frames[i].phone;
        x[ph as usize] = 1.;
        let base = if self.female { 195.5 } else { 104. };
        for (dst, dt) in x[41..71].chunks_exact_mut(6).zip([-20, -7, 0, 7, 20]) {
            let f = &self.frames[i.saturating_add_signed(dt).min(self.frames.len() - 1)];
            dst.copy_from_slice(&[
                3. * (f.f0.max(50.) as f32 / base).log2(),
                (f.f1 as f32 - 550.) / 320.,
                (f.f2 as f32 - 1650.) / 800.,
                (f.f3 as f32 - 2600.) / 600.,
                2. * voice(f) - 1.,
                2. * noise(f) - 1.,
            ]);
        }
        let len = (end - start) as f32;
        let t = (2. * (i - start) as f32 + 1.) / len - 1.;
        let flag = |b: bool| if b { 1. } else { 0. };
        x[71..].copy_from_slice(&[
            if self.female { 1. } else { -1. },
            t,
            1. - 2. * t * t,
            (len - 24.) / 16.,
            flag(self.frames[start].stress == 1),
            flag(start == self.first),
            flag(end == self.last + 1),
            2. * i as f32 / self.frames.len() as f32 - 1.,
            flag(ph.is_vowel()),
        ]);
        x.map(|v| v.clamp(-2., 2.))
    }

    fn predict(&self) -> Vec<[f32; 12]> {
        let net = model();
        let mut out = vec![[0.; 12]; self.frames.len()];
        let mut end = 0;
        while end < out.len() {
            let start = end;
            let ph = self.frames[start].phone;
            while end < out.len() && self.frames[end].phone == ph {
                end += 1;
            }
            if !ph.is_vowel() && (ph as u8) < Ph::M as u8 {
                continue;
            }
            let mut mean = [0.; 12];
            for (j, row) in out[start..end].iter_mut().enumerate() {
                let x = self.inputs(start + j, start, end);
                let h = net.input.forward(&x).map(f32::tanh);
                *row = net.output.forward(&net.hidden.forward(&h).map(f32::tanh));
                for (m, v) in mean.iter_mut().zip(*row) {
                    *m += v / (end - start) as f32;
                }
            }
            // Favour motion over a constant shift of the speaker's register,
            // vowel identity or volume. Short phones get gentler adjustments.
            let detail = ((end - start) as f32 / 18.).min(1.);
            for (i, row) in out[start..end].iter_mut().enumerate() {
                let strength = ((voice(&self.frames[start + i]) - 0.2) * 1.8).clamp(0., 1.);
                for (k, v) in row.iter_mut().enumerate() {
                    let steady = match k {
                        0 | 1 => 0.48,
                        6..=8 => 0.32,
                        _ => 0.8,
                    };
                    *v = strength * (steady * mean[k] + detail * (*v - mean[k]));
                }
            }
        }
        out
    }
}

pub(super) fn apply(frames: &mut [Frame], motion: &mut [Motion], cfg: &VoiceConfig) {
    if cfg.whisper || cfg.tract_detail <= 0. || cfg.expressiveness <= 0. {
        return;
    }
    let Some(first) = frames.iter().position(|f| f.phone.is_vowel()) else {
        return;
    };
    let last = frames.iter().rposition(|f| f.phone.is_vowel()).unwrap();
    let female = cfg.gender == Gender::Female;
    let scale = (cfg.tract_detail as f32 / if female { 0.32 } else { 0.45 }).min(1.2)
        * cfg.expressiveness.min(1.) as f32;
    let predictions = Context {
        frames,
        first,
        last,
        female,
    }
    .predict();
    #[cfg(feature = "dev-hooks")]
    let fixed = std::env::var_os("VS_F0_FILE").is_some();
    #[cfg(not(feature = "dev-hooks"))]
    let fixed = false;

    // Convert normalised residuals to modest edits. Pitch and level
    // are in semitones and dB. Resonance shifts use the training scales
    // in Hz, and prominence is applied to the current bandwidth.
    let pitch_gain = 1.4;
    let pressure_gain = 0.75;
    let tilt_gain = 0.72;
    let air_gain = 1.55;
    let formant_gain = 1.4;
    let width_gain = 0.5;
    let declination_gain = 0.14;
    for i in 0..frames.len() {
        let f = &frames[i];
        if !f.phone.is_vowel() && (f.phone as u8) < Ph::M as u8 {
            continue;
        }
        // A symmetric 25 ms window softens joins and has no phase delay.
        let mut p = [0.; 12];
        for j in i.saturating_sub(2)..=(i + 2).min(frames.len() - 1) {
            if frames[(i + j) / 2].phone == Ph::SIL {
                continue;
            }
            let weight = (3 - i.abs_diff(j)) as f32 / 9.;
            for (v, b) in p.iter_mut().zip(predictions[j]) {
                *v += weight * b;
            }
        }
        let amount = scale * if f.phone.is_vowel() { 1. } else { 0.5 };
        let source = amount * if cfg.folds { 0.65 } else { 1. };
        let m = &mut motion[i];
        if !fixed {
            // Matched recordings have less pitch fall across a sentence.
            // Interpolate the measured bias across the spoken portion.
            let pos = ((i as f32 - first as f32) / (last - first).max(1) as f32).clamp(0., 1.);
            let curve = (2. * pos - 1.).clamp(-0.75, 0.55);
            let depth = ((last - first) as f32 / 220.).min(1.);
            let pitch =
                (source * (pitch_gain * p[0] + declination_gain * curve * depth)).clamp(-2., 2.);
            m.pitch_offset_hz += (f.f0 as f32 + m.pitch_offset_hz) * (2f32.powf(pitch / 12.) - 1.);
        }
        let level = (pressure_gain * source * p[1]).clamp(-3., 3.);
        m.pressure = ((1. + m.pressure) * 10f32.powf(level / 20.) - 1.).clamp(-0.45, 0.6);
        // H1-H2 and upper-band energy inform closure and leakage. A
        // multiplicative air adjustment honours an explicitly dry source.
        let soften = (tilt_gain * source * (p[2] - 0.65 * p[3])).clamp(-1.5, 1.5);
        m.firmness = (m.firmness - 0.52 * soften).clamp(-2.6, 2.6);
        m.laxity += 0.055 * soften;
        m.softness = (m.softness + 0.06 * soften).clamp(0., 0.55);
        m.air *= 1. + (air_gain * source * (0.5 * p[4] + 0.35 * p[5])).clamp(-0.6, 1.4);
        let f = &mut frames[i];
        for (k, (hz, bw)) in [(f.f1, &mut f.b1), (f.f2, &mut f.b2), (f.f3, &mut f.b3)]
            .into_iter()
            .enumerate()
        {
            let delta = amount * formant_gain * [55., 100., 120.][k] * p[6 + k];
            let limit = 0.09 * hz.max(0.) as f32;
            m.formant_offset_hz[k] = (m.formant_offset_hz[k] + delta).clamp(-limit, limit);
            *bw *= f64::from(1. - (width_gain * amount * p[9 + k]).clamp(-0.32, 0.2));
        }
    }
    reinforce_glides(frames, motion, cfg, scale, fixed);
    if !fixed {
        phrase_balance(frames, motion, scale);
    }
    frication(frames, motion, female, scale, super::cadence::enabled(cfg));
    onset(frames, motion, scale);
    link_vowels(frames, motion, scale.min(1.));
}

// Maintain some fold vibration through a short constriction between
// vowels. Keep the segment lengths and the public voicing track intact.
fn link_vowels(frames: &[Frame], motion: &mut [Motion], scale: f32) {
    let mut end = 0;
    while end < frames.len() {
        let start = end;
        let f = &frames[start];
        end += 1;
        if !matches!(f.phone, Ph::T | Ph::D | Ph::HH) {
            continue;
        }
        while end < frames.len()
            && frames[end].phone == f.phone
            && frames[end].word == f.word
            && frames[end].clause_idx == f.clause_idx
        {
            end += 1;
        }
        if start == 0 || end == frames.len() {
            continue;
        }
        let left = &frames[start - 1];
        let right = &frames[end];
        if !left.phone.is_vowel()
            || !right.phone.is_vowel()
            || left.clause_idx != f.clause_idx
            || right.clause_idx != f.clause_idx
        {
            continue;
        }
        let h = f.phone == Ph::HH;
        // Inside a word the planner already selects voiced taps. Its voice
        // bar distinguishes "water" from a silent closure in "kitten".
        // Keep a word-initial stop such as the /t/ in "a table" intact.
        let internal = !h && f.word == right.word;
        if (h && f.word == left.word)
            || (!h && f.word != left.word)
            || (internal && (right.stress != 0 || !f.is_closure || f.avb < 0.05))
        {
            continue;
        }
        let n = end - start;
        // Keep deliberate, long closures and strongly accented releases clear.
        let limit = if h {
            30.
        } else if internal {
            13.
        } else {
            21.
        };
        let short = ((limit - n as f32) / 6.).clamp(0., 1.);
        let accent = if right.stress == 1 { 0.30 } else { 1. };
        let strength = if h {
            0.85
        } else if internal {
            0.38
        } else {
            0.92
        };
        let amount = scale * short * accent * strength;
        let drive = voice(left).min(voice(right));
        for i in start..end {
            let fr = &frames[i];
            let m = &mut motion[i];
            let u = (i - start) as f32 / n as f32;
            let (level, release) = if h {
                // The partly closed folds modulate aspiration. Compensate
                // for the lost breath and relax closure through /h/.
                m.laxity += amount * 0.04;
                m.frication[2] += amount * 0.70 * fr.ah as f32;
                (0.53, 0.)
            } else {
                // The tongue briefly contacts the alveolar ridge. Let
                // voicing recover as the contact gives way to the next vowel.
                let opening = if fr.is_closure { 0. } else { u * u };
                let (level, release) = if f.phone == Ph::D {
                    (0.46, 0.69)
                } else {
                    (0.56, 0.84)
                };
                (level + 0.33 * opening, release)
            };
            let current = fr.av as f32 + m.frication[0];
            m.frication[0] += (level * drive - current).max(0.) * amount;
            m.frication[2] -= amount * release * 0.8 * fr.ah as f32;
            m.frication[3] -= amount * release * fr.af as f32;
        }
    }
}

// Measure the pitch descent within each clause in semitones. On the
// paired statements, most of the excess is already present at the
// first accent. Ease that accent, carry some of it into the next stressed
// syllables, and taper off ahead of the final boundary tone.
fn phrase_balance(frames: &[Frame], motion: &mut [Motion], scale: f32) {
    let mut end = 0;
    while end < frames.len() {
        let start = end;
        let clause = frames[start].clause_idx;
        while end < frames.len() && frames[end].clause_idx == clause {
            end += 1;
        }
        if clause < 0 || end - start < 100 {
            continue;
        }
        let vowels = |i: &usize| frames[*i].phone.is_vowel();
        let Some(a) = (start..end).find(vowels) else {
            continue;
        };
        let b = (a..end).rfind(vowels).unwrap();
        let len = (b - a) as f32;
        if len < 90. {
            continue;
        }

        let mut early = (0., 0.);
        let mut late = (0., 0.);
        for i in (a..=b).filter(vowels) {
            let u = (i - a) as f32 / len;
            let region = if u < 0.34 {
                &mut early
            } else if (0.55..0.9).contains(&u) {
                &mut late
            } else {
                continue;
            };
            region.0 += frames[i].f0 as f32;
            region.1 += 1.;
        }
        if early.1 < 6. || late.1 < 6. {
            continue;
        }
        let onset = (early.0 / early.1).max(50.);
        let tail = (frames[b].f0 as f32).max(50.);
        let fall = 12. * (onset / (late.0 / late.1).max(50.)).log2();
        let descent = 12. * (onset / tail).log2();
        let weight = ((fall - 2.4) / 4.).clamp(0., 1.)
            * ((descent - 3.) / 3.).clamp(0., 1.)
            * ((len - 90.) / 120.).min(1.)
            * scale;
        if weight == 0. {
            continue;
        }

        // Find a later primary stress already carrying an accent. Reinforce
        // just this nucleus, preserving the pitch spread of a lively phrase.
        let mut peak = a;
        let mut score = 0.;
        let mut i = a;
        while i <= b {
            let start = i;
            let f = &frames[i];
            i += 1;
            if !f.phone.is_vowel() || f.stress != 1 {
                continue;
            }
            while i <= b && frames[i].phone == f.phone && frames[i].word == f.word {
                i += 1;
            }
            let centre = (start + i) / 2;
            let u = (centre - a) as f32 / len;
            if !(0.34..0.89).contains(&u) {
                continue;
            }
            let value = (frames[centre].f0 as f32 / onset)
                * (0.6 + 0.4 * ((i - start) as f32 / 22.).min(1.));
            if value > score {
                peak = centre;
                score = value;
            }
        }
        for i in a..=b {
            let f = &frames[i];
            if f.phone == Ph::SIL {
                continue;
            }
            let m = &mut motion[i];
            let u = (i - a) as f32 / len;
            let curve = ((u - 0.45) / 0.27).clamp(-1., 1.);
            let edge = ((i - a).min(b - i) as f32 / 15.).min(1.);
            let dz = i.abs_diff(peak) as f32 / 23.;
            let focus = if peak > a && dz < 3. {
                (-0.5 * dz * dz).exp()
            } else {
                0.
            };
            let shift = weight * edge * (0.52 * curve + 2.35 * (focus - 0.10));
            let hz = f.f0 as f32 + m.pitch_offset_hz;
            m.pitch_offset_hz += hz * (2f32.powf(shift / 12.) - 1.);
        }
    }
}

fn onset(frames: &[Frame], motion: &mut [Motion], scale: f32) {
    // Start a soft fold pulse under the last few milliseconds of the
    // outgoing turbulence. Don't extend across pauses or a stop burst.
    for i in 1..frames.len() {
        if !frames[i].phone.is_vowel()
            || !matches!(
                frames[i - 1].phone,
                Ph::F | Ph::TH | Ph::S | Ph::SH | Ph::HH | Ph::P | Ph::K | Ph::T | Ph::CH
            )
        {
            continue;
        }
        for d in 1..=4.min(i) {
            let f = &frames[i - d];
            if f.phone != frames[i - 1].phone || f.is_burst || f.af + f.ah <= 0.0005 {
                break;
            }
            let amount = (5 - d) as f32 * 0.25;
            let overlap = voice(&frames[i]) * amount * amount * scale;
            motion[i - d].frication[0] += 0.13 * overlap;
        }
    }
}

fn reinforce_glides(
    frames: &[Frame],
    motion: &mut [Motion],
    cfg: &VoiceConfig,
    scale: f32,
    fixed: bool,
) {
    let female = cfg.gender == Gender::Female;
    let last_vowel = frames.iter().rposition(|f| f.phone.is_vowel()).unwrap_or(0);
    // Reinforcing the pressure slope in the lower simulated register
    // flattens the level change. Let the solver follow its learned pressure
    // and the local effort alone there. The higher register needs more drive.
    let slope_gain = match (cfg.folds, female) {
        (true, false) => 0.,
        (true, true) => 2.6,
        (false, _) => 1.45,
    };
    // A fit to the average correction can flatten held vowels. Reinforce
    // the predicted glide across each vowel with a smooth gesture. Use
    // the two shoulders to determine direction, so the centre stays put
    // and rapid fluctuations in individual frames aren't amplified.
    let mut end = 0;
    while end < frames.len() {
        let start = end;
        let ph = frames[start].phone;
        while end < frames.len()
            && frames[end].phone == ph
            && frames[end].word == frames[start].word
        {
            end += 1;
        }
        let n = end - start;
        // A reduced vowel often lasts less than one 50 ms pitch gesture.
        // Let the descent begin in the preceding sonorant and finish in
        // the following one. The sine taper keeps both edges continuous.
        if !fixed
            && end <= last_vowel
            && frames[start].stress == 0
            && n < 25
            && matches!(ph, Ph::AX | Ph::IH | Ph::UW)
        {
            let centre = start + n / 2;
            let depth = (if ph == Ph::AX { 0.40 } else { 0.20 })
                * scale
                * ((25 - n) as f32 / 10.).min(1.);
            let connected = |f: &Frame| f.clause_idx == frames[start].clause_idx && f.phone != Ph::SIL;
            let mut left = centre;
            let mut right = centre + 1;
            while left > centre.saturating_sub(9) && connected(&frames[left - 1]) {
                left -= 1;
            }
            while right < (centre + 10).min(frames.len()) && connected(&frames[right]) {
                right += 1;
            }
            for t in left..right {
                let f = &frames[t];
                let u = (t as f32 - centre as f32) * (std::f32::consts::PI / 10.);
                let m = &mut motion[t];
                let hz = f.f0 as f32 + m.pitch_offset_hz;
                m.pitch_offset_hz += hz * (2f32.powf(-depth * u.sin() / 12.) - 1.);
            }
        }
        if n < 12 || !ph.is_vowel() {
            continue;
        }
        let a = start + n / 4;
        let b = end - 1 - n / 4;
        let left = motion[a];
        let right = motion[b];
        let hz = |t: usize, m: Motion| (frames[t].f0 as f32 + m.pitch_offset_hz).max(50.);
        let rise = (hz(b, right) / hz(a, left)).log2().clamp(-0.18, 0.18);
        let pressure = (right.pressure - left.pressure).clamp(-0.32, 0.32);
        let depth = scale * (n.saturating_sub(18) as f32 / 13.).min(1.);
        // A stressed, short vowel has time for a pitch accent before
        // it has enough voiced cycles for a full pressure gesture.
        let accent = if frames[start].stress > 0 {
            depth + 0.08 * (scale * ((n - 11) as f32 / 12.).min(1.) - depth)
        } else {
            depth
        };
        // Estimate effort relative to the centre of the same vowel. Keep
        // the absolute volume and the shape of short phones independent.
        let effort = |f: &Frame, m: Motion| voice(f) * (1. + m.pressure);
        let centre =
            (a..=b).map(|i| effort(&frames[i], motion[i])).sum::<f32>() / (b + 1 - a) as f32;
        // Serena's long-vowel pitch range is already near the teacher's.
        let pitch_scale = if female { 0.29 } else { 0.49 };
        for t in start..end {
            let u = (t - start) as f32 / (n - 1) as f32;
            let gesture = 0.5 * ((2. * u - 1.) * std::f32::consts::PI).sin();
            let amount = depth * gesture;
            let m = &mut motion[t];
            let f = &frames[t];
            let source = amount * if cfg.folds { 0.55 } else { 1. };
            if !fixed {
                let pitch_gesture = accent * gesture * if cfg.folds { 0.55 } else { 1. };
                m.pitch_offset_hz +=
                    hz(t, *m) * (2f32.powf(pitch_gesture * pitch_scale * rise) - 1.);
            }
            // Taper at both joins. Ease closure as pressure falls, and
            // recover a firmer source as the vowel gathers strength.
            let taper = ((t - start).min(end - 1 - t) as f32 / 5.).min(1.);
            // The periodic buzz stands out on held vowels. Bring in
            // extra glottal damping only after the vowel has opened and
            // release it before the next consonant or word boundary.
            m.softness += 0.13 * depth * taper * (1. - m.softness);
            let swing = ((effort(f, *m) - centre) / centre.max(0.3)).clamp(-0.42, 0.32)
                * depth
                * taper
                * if cfg.folds { 0.55 } else { 1. };
            m.firmness = (m.firmness + 1.60 * swing).clamp(-2.6, 2.6);
            m.pressure =
                (m.pressure + source * slope_gain * pressure + 0.55 * swing).clamp(-0.45, 0.6);
            for (k, hz) in [f.f1, f.f2, f.f3].into_iter().enumerate() {
                let shift = right.formant_offset_hz[k] - left.formant_offset_hz[k];
                let limit = 0.1 * hz.max(0.) as f32;
                m.formant_offset_hz[k] =
                    (m.formant_offset_hz[k] + amount * 0.12 * shift).clamp(-limit, limit);
            }
        }
    }
}

// Shape fricative airflow after the existing acoustic trajectory is
// complete. Keep the public pitch, voicing and noise tracks unchanged.
fn frication(frames: &mut [Frame], motion: &mut [Motion], female: bool, scale: f32, linked: bool) {
    let mut end = 0;
    while end < frames.len() {
        let start = end;
        let ph = frames[start].phone;
        while end < frames.len() && frames[end].phone == ph {
            end += 1;
        }
        let n = end - start;
        if n < 3 || !matches!(ph, Ph::S | Ph::F | Ph::DH) {
            continue;
        }
        let into_vowel = end < frames.len()
            && frames[end].phone.is_vowel()
            && frames[start].clause_idx == frames[end].clause_idx;
        if ph == Ph::DH {
            // A connected "th" starts voicing sooner. Read the existing
            // closure envelope ahead, easing back into the original release.
            if !into_vowel || start == 0 {
                continue;
            }
            let prev = frames[start - 1].phone;
            // The planner already linked /ð/ across these word boundaries.
            if linked && frames[start - 1].word != frames[start].word
                && matches!(prev, Ph::M | Ph::N | Ph::NG | Ph::D) {
                continue;
            }
            if prev.is_vowel() || matches!(prev, Ph::SIL | Ph::L | Ph::W | Ph::Y) {
                continue;
            }
            let late = if matches!(prev, Ph::M | Ph::N | Ph::NG | Ph::R) {
                0.30
            } else {
                0.60
            };
            let onset = late * (1. - 0.48 * scale as f64);
            for i in start..end - 1 {
                let u = (i - start) as f64 / (n - 1) as f64;
                let ahead = ((late - onset) * (1. - u) / (1. - onset)) * (n - 1) as f64;
                let j = (i + ahead as usize).min(end - 2);
                let lerp = |f: fn(&Frame) -> f64| {
                    let a = f(&frames[j]);
                    (a + (f(&frames[j + 1]) - a) * ahead.fract() - f(&frames[i])) as f32
                };
                motion[i].frication = [
                    lerp(|f| f.av),
                    lerp(|f| f.avb),
                    lerp(|f| f.ah),
                    lerp(|f| f.af),
                ];
            }
            continue;
        }
        // The jet builds into the next vowel and decays before a closure.
        let skew = match (ph, female, into_vowel) {
            (Ph::S, true, true) => 0.13,
            (Ph::S, true, false) => -0.29,
            (_, _, true) => 0.07,
            _ => -0.12,
        };
        let level = if ph == Ph::F {
            0.
        } else if female {
            0.15
        } else {
            -0.10
        };
        for i in start + 1..end - 1 {
            let u = (i - start) as f64 / (n - 1) as f64;
            let amount = scale as f64 * (std::f64::consts::PI * u).sin();
            let flow = skew * (2. * u * u * (3. - 2. * u) - 1.);
            let f = &mut frames[i];
            motion[i].frication[3] = (f.af * amount * (level + flow)) as f32;
            let jet = 1. + amount * (0.05 + 0.12 * flow);
            f.fric_f1 = (f.fric_f1 * jet).min(9500.);
            f.fric_f2 = (f.fric_f2 * jet).min(10200.);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::silent_tail_frame;

    fn sustained(cfg: &VoiceConfig) -> Vec<Frame> {
        let mut frames = vec![silent_tail_frame(cfg.pitch_hz); 52];
        for f in &mut frames[2..50] {
            f.f0 = cfg.pitch_hz;
            f.phone = Ph::AE;
            f.stress = 1;
            f.av = 0.95;
        }
        frames
    }

    #[test]
    fn phrase_balance_follows_declination_without_disturbing_rises() {
        let mut frames = vec![silent_tail_frame(110.); 460];
        for (i, f) in frames.iter_mut().enumerate() {
            f.phone = if i % 45 < 24 { Ph::AE } else { Ph::L };
            f.stress = 1;
            f.clause_idx = (i / 230) as i32;
            f.av = 0.8;
            f.f0 = if i < 230 {
                155. - i as f64 * 0.32
            } else {
                100. + (i - 230) as f64 * 0.18
            };
        }
        let mut motion = vec![Motion::default(); frames.len()];
        phrase_balance(&frames, &mut motion, 1.);
        assert!(motion[35].pitch_offset_hz < 0.);
        assert!(motion[170].pitch_offset_hz > 0.);
        assert_eq!(motion[0].pitch_offset_hz, 0.);
        assert_eq!(motion[229].pitch_offset_hz, 0.);
        assert!(motion[230..].iter().all(|m| m.pitch_offset_hz == 0.));
        assert!(motion.iter().all(|m| m.pressure == 0. && m.firmness == 0.));
    }

    #[test]
    fn fold_onset_only_overlaps_active_airflow_before_a_vowel() {
        let mut frames = vec![silent_tail_frame(110.); 9];
        for f in &mut frames[1..7] {
            f.phone = Ph::T;
            f.ah = 0.06;
        }
        frames[4].is_burst = true;
        frames[7].phone = Ph::IY;
        frames[7].av = 0.9;
        let mut motion = vec![Motion::default(); frames.len()];
        onset(&frames, &mut motion, 1.);
        assert!(motion[..5].iter().all(|m| m.frication == [0.; 4]));
        assert!(motion[5].frication[0] > 0.);
        assert!(motion[5].frication[0] < motion[6].frication[0]);
        assert!(motion[7..].iter().all(|m| m.frication == [0.; 4]));
        assert_eq!(frames[6].av, 0.);
        frames[6].ah = 0.;
        let mut motion = vec![Motion::default(); frames.len()];
        onset(&frames, &mut motion, 1.);
        assert!(motion.iter().all(|m| m.frication == [0.; 4]));
    }

    #[test]
    fn agrees_with_training_features() {
        let mut frames = sustained(&VoiceConfig::male());
        frames[2].f0 = 104.;
        let ctx = Context {
            frames: &frames,
            first: 2,
            last: 49,
            female: false,
        };
        let x = ctx.inputs(2, 2, 50);
        assert_eq!(x[..41].iter().sum::<f32>(), 1.);
        assert_eq!(x[4], 1.);
        assert_eq!(x[45], -1.);
        assert_eq!(x[53], 0.);
        assert!((x[57] - 0.90).abs() < 1e-6);
        assert_eq!(x[71], -1.);
        assert!((x[72] + 47. / 48.).abs() < 1e-6);
        assert_eq!(&x[74..78], &[1.5, 1., 1., 1.]);
        assert_eq!(x[79], 1.);
    }

    #[test]
    fn movement_is_bounded_and_leaves_pauses_and_user_controls_intact() {
        for mut cfg in [VoiceConfig::male(), VoiceConfig::female()] {
            cfg.tract_detail = 1.;
            for folds in [false, true] {
                cfg.folds = folds;
                let mut frames = sustained(&cfg);
                let mut motion = vec![Motion::default(); frames.len()];
                apply(&mut frames, &mut motion, &cfg);
                assert_ne!(motion[8].formant_offset_hz, motion[38].formant_offset_hz);
                assert_ne!(motion[8].pressure, motion[38].pressure);
                assert_ne!(frames[8].b2, frames[38].b2);
                for (f, m) in frames.iter().zip(motion) {
                    assert_eq!(m.air, 0.);
                    if f.phone == Ph::SIL {
                        assert_eq!(m.formant_offset_hz, [0.; 3]);
                        assert_eq!(m.pitch_offset_hz, 0.);
                        assert_eq!(m.pressure, 0.);
                        assert_eq!(f.b1, 110.);
                        continue;
                    }
                    assert_eq!(f.f0, cfg.pitch_hz);
                    assert!(m.pitch_offset_hz.abs() <= 0.22 * cfg.pitch_hz as f32);
                    assert!((-0.45..=0.6).contains(&m.pressure));
                    for (delta, hz) in m.formant_offset_hz.into_iter().zip([f.f1, f.f2, f.f3]) {
                        assert!(delta.abs() <= 0.106 * hz as f32);
                    }
                    assert!((87.9..145.3).contains(&f.b1));
                }
            }
        }
    }

    #[test]
    fn reduced_vowels_glide_without_crossing_a_pause_or_bending_the_release() {
        let cfg = VoiceConfig::male();
        let mut frames = sustained(&cfg)[2..42].to_vec();
        for f in &mut frames {
            f.phone = Ph::AX;
            f.stress = 0;
        }
        frames[0..10].iter_mut().for_each(|f| f.phone = Ph::N);
        frames[9].phone = Ph::SIL;
        frames[18..24].iter_mut().for_each(|f| f.phone = Ph::N);
        let mut motion = vec![Motion::default(); frames.len()];
        reinforce_glides(&frames, &mut motion, &cfg, 1., true);
        assert!(motion.iter().all(|m| m.pitch_offset_hz == 0.));
        reinforce_glides(&frames, &mut motion, &cfg, 1., false);
        assert!(motion[..10].iter().all(|m| m.pitch_offset_hz == 0.));
        assert!(motion[11].pitch_offset_hz > 0.);
        assert!(motion[17].pitch_offset_hz < 0.);
        assert!(motion[24..].iter().all(|m| m.pitch_offset_hz == 0.));
    }

    #[test]
    fn short_accents_do_not_cross_a_word_boundary_or_override_fixed_pitch() {
        let cfg = VoiceConfig::female();
        let mut frames = sustained(&cfg)[2..34].to_vec();
        for (i, f) in frames.iter_mut().enumerate() {
            f.word = (i / 16) as i32;
            f.f0 += (i % 16) as f64;
            f.stress = if i < 16 { 1 } else { 0 };
        }
        let mut motion = vec![Motion::default(); frames.len()];
        reinforce_glides(&frames, &mut motion, &cfg, 1., true);
        assert!(motion.iter().all(|m| m.pitch_offset_hz == 0.));
        reinforce_glides(&frames, &mut motion, &cfg, 1., false);
        assert!(motion[4].pitch_offset_hz < 0.);
        assert!(motion[11].pitch_offset_hz > 0.);
        assert!(motion[0].pitch_offset_hz.abs() < 1e-6);
        assert!(motion[15..].iter().all(|m| m.pitch_offset_hz.abs() < 1e-6));
        assert!(motion.iter().all(|m| m.pressure == 0. && m.firmness == 0.));
    }

    #[test]
    fn effort_tracks_the_vowel_interior_and_preserves_both_joins() {
        for mut cfg in [VoiceConfig::male(), VoiceConfig::female()] {
            for folds in [false, true] {
                cfg.folds = folds;
                let mut frames = sustained(&cfg);
                frames[7].av = 0.6;
                frames[42].av = 1.0;
                let mut motion = vec![Motion::default(); frames.len()];
                reinforce_glides(&frames, &mut motion, &cfg, 1., false);
                assert!(motion[25].softness > motion[3].softness);
                assert_eq!(motion[2].softness, 0.);
                assert_eq!(motion[49].softness, 0.);
                assert!(motion[7].pressure < 0. && motion[7].firmness < 0.);
                assert!(motion[42].pressure > 0. && motion[42].firmness > 0.);
                for i in [0, 2, 25, 49, 51] {
                    assert!(motion[i].pressure.abs() < 1e-6);
                    assert!(motion[i].firmness.abs() < 1e-6);
                }
            }
        }
    }

    #[test]
    fn bypasses_whispers_silence_and_inactive_settings() {
        for (detail, expression, whisper) in [(0., 1., false), (1., 0., false), (1., 1., true)] {
            let mut cfg = VoiceConfig::female();
            cfg.tract_detail = detail;
            cfg.expressiveness = expression;
            cfg.whisper = whisper;
            let mut frames = sustained(&cfg);
            let mut motion = vec![Motion::default(); frames.len()];
            apply(&mut frames, &mut motion, &cfg);
            assert!(frames.iter().all(|f| f.b3 == 185.));
            assert!(motion.iter().all(|m| m.firmness == 0.
                && m.pressure == 0.
                && m.pitch_offset_hz == 0.
                && m.formant_offset_hz == [0.; 3]));
        }
    }

    #[test]
    fn consonant_airflow_follows_the_next_sound() {
        for female in [false, true] {
            for phone in [Ph::S, Ph::F] {
                for next in [Ph::AE, Ph::K] {
                    let mut frames = vec![silent_tail_frame(104.); 10];
                    for f in &mut frames[..9] {
                        f.phone = phone;
                        f.af = 0.6;
                        f.fric_f1 = 6300.;
                    }
                    frames[9].phone = next;
                    let mut motion = vec![Motion::default(); 10];
                    frication(&mut frames, &mut motion, female, 1., false);
                    let early = motion[2].levels(&frames[2])[3];
                    let late = motion[6].levels(&frames[6])[3];
                    assert_eq!(early < late, next.is_vowel());
                    assert!(frames[2].fric_f1 > 6300.);
                    assert!(frames[..9].iter().all(|f| f.af == 0.6));
                    assert_eq!(motion[0].frication, [0.; 4]);
                    assert_eq!(motion[8].frication, [0.; 4]);
                }
            }
        }
    }

    #[test]
    fn linking_preserves_unvoiced_internal_closures() {
        let mut frames = sustained(&VoiceConfig::male());
        for f in &mut frames[16..23] {
            f.phone = Ph::T;
            f.is_closure = true;
            f.av = 0.;
        }
        frames[23].stress = 0;
        let mut motion = vec![Motion::default(); frames.len()];
        link_vowels(&frames, &mut motion, 1.);
        assert!(motion.iter().all(|m| m.frication == [0.; 4]));
        frames[16].avb = 0.16;
        link_vowels(&frames, &mut motion, 1.);
        assert!(motion[16].frication[0] > 0.);
    }

    #[test]
    fn linking_keeps_onsets_and_clause_boundaries_clear() {
        let mut frames = sustained(&VoiceConfig::female());
        let candidate = |frames: &[Frame]| {
            let mut motion = vec![Motion::default(); frames.len()];
            link_vowels(frames, &mut motion, 1.);
            assert!(motion[..16]
                .iter()
                .chain(&motion[26..])
                .all(|m| m.frication == [0.; 4]));
            motion[21].levels(&frames[21])
        };
        for f in &mut frames[16..26] {
            f.phone = Ph::T;
            f.av = 0.;
            f.af = 0.4;
            f.is_burst = true;
        }
        for f in &mut frames[26..] {
            f.word = 2;
            f.stress = 0;
        }
        let [av, _, _, af] = candidate(&frames);
        assert!(av > 0.25 && af > 0. && af < 0.2);
        frames[26].clause_idx += 1;
        assert_eq!(candidate(&frames), [0., 0., 0., 0.4]);
        frames[26].clause_idx -= 1;
        frames[15].phone = Ph::SIL;
        assert_eq!(candidate(&frames), [0., 0., 0., 0.4]);
        frames[15].phone = Ph::AE;
        for f in &mut frames[16..26] {
            f.word = 2;
        }
        assert_eq!(candidate(&frames), [0., 0., 0., 0.4]);
        for f in &mut frames[16..26] {
            f.phone = Ph::HH;
            f.is_burst = false;
            f.af = 0.;
            f.ah = 0.12;
        }
        let [av, _, ah, af] = candidate(&frames);
        assert!(av > 0. && ah > 0.12 && af == 0.);
        // A missing breath or disabled tract detail must stay silent.
        frames[21].ah = 0.;
        assert_eq!(candidate(&frames)[2], 0.);
        let mut bypass = vec![Motion::default(); frames.len()];
        link_vowels(&frames, &mut bypass, 0.);
        assert!(bypass
            .iter()
            .all(|m| m.frication == [0.; 4] && m.laxity == 0.));
    }

    #[test]
    fn voiced_th_keeps_pause_onsets_and_uses_only_its_own_frames() {
        for prev in [Ph::SIL, Ph::S, Ph::AA] {
            let mut frames = vec![silent_tail_frame(104.); 13];
            frames[0].phone = prev;
            for (i, f) in frames[1..12].iter_mut().enumerate() {
                f.phone = Ph::DH;
                f.av = (i as f64 - 6.).max(0.) * 0.07;
            }
            frames[12].phone = Ph::AE;
            frames[12].av = 0.99;
            let mut motion = vec![Motion::default(); 13];
            frication(&mut frames, &mut motion, false, 1., false);
            assert_eq!(motion[6].levels(&frames[6])[0] > 0., prev == Ph::S);
            assert_eq!(motion[11].frication, [0.; 4]);
            assert_eq!(motion[12].frication, [0.; 4]);
            assert_eq!(frames[6].av, 0.);
        }
    }
}
