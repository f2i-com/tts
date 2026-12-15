//! Voiced excitation conditioned on both the physical waveform and the
//! context already computed by the shared speech network.
use super::*;

const INPUTS: usize = TRACT_DIM + 33 + 7;
const HIDDEN: usize = 216;
const OUTPUTS: usize = 16;

pub(super) struct Head {
    w: Vec<f32>,
    b: Vec<f32>,
    out_w: Vec<f32>,
    out_b: Vec<f32>,
}

impl Head {
    pub(super) fn read(r: &mut ByteReader<'_>, packed: bool) -> Result<Self, String> {
        let matrix = if packed {
            ByteReader::mat_q6
        } else {
            ByteReader::mat_q8
        };
        Ok(Self {
            w: matrix(r, HIDDEN, INPUTS)?,
            b: r.vec_f32(HIDDEN)?,
            out_w: matrix(r, OUTPUTS, HIDDEN)?,
            out_b: r.vec_f32(OUTPUTS)?,
        })
    }

    pub(super) fn predict(
        &self,
        h: &[f32],
        features: &[f32],
        strength: f32,
        refiner_mix: f32,
    ) -> Vec<Pulse> {
        // The v5 refiner contributes a noise floor. Preserve more of the
        // periodic signal as its mix rises to the trained value. A bypassed
        // refiner must leave the original v4 excitation exactly intact.
        let wet = (refiner_mix / 0.54).min(1.);
        let dry = 1. - wet;
        let vowel_air = [
            dry * 0.19 + wet * 0.17,
            dry * 0.70 + wet * 0.18,
            dry * 0.095 + wet * 0.057,
        ];
        let mut input = [0.; INPUTS * 4];
        let mut mid = [0.; HIDDEN * 4];
        let mut prediction = [0.; OUTPUTS * 4];
        let mut pulses = Vec::with_capacity(h.len() / TRACT_DIM);
        let mut rng = 0xc17a0b37u32;
        let mut movement = 0.;
        let mut delay = 0.;
        let mut breath = 0.;
        for (states, rows) in h
            .chunks(4 * TRACT_DIM)
            .zip(features.chunks(4 * TRACT_CHANNELS))
        {
            let count = states.len() / TRACT_DIM;
            for ((dst, state), row) in input
                .chunks_exact_mut(INPUTS)
                .zip(states.chunks_exact(TRACT_DIM))
                .zip(rows.chunks_exact(TRACT_CHANNELS))
            {
                dst[..TRACT_DIM].copy_from_slice(state);
                dst[TRACT_DIM..INPUTS - 7].copy_from_slice(&row[..33]);
                dst[INPUTS - 7..].copy_from_slice(&row[N_BARK..N_BARK + 7]);
            }
            let hidden = &mut mid[..count * HIDDEN];
            project(&self.w, &self.b, &input[..count * INPUTS], hidden, true);
            for x in hidden.iter_mut() {
                *x = gelu_f32(*x);
            }
            project(
                &self.out_w,
                &self.out_b,
                hidden,
                &mut prediction[..count * OUTPUTS],
                true,
            );
            for (v, row) in prediction
                .chunks_exact(OUTPUTS)
                .zip(rows.chunks_exact(TRACT_CHANNELS))
            {
                let f0 = (150. * row[N_BARK].exp()).clamp(60., 440.);
                let voiced =
                    ((row[N_BARK + 1] - 0.28) * 1.65).clamp(0., 1.) * (1. - row[N_BARK + 2]);
                let phone = N_BARK + 7;
                let vowel = row
                    [phone + crate::phone::Ph::IY as usize..=phone + crate::phone::Ph::OW as usize]
                    .contains(&1.);
                // At higher pitch the first few harmonics carry most of
                // the vowel. Ease the pulse correction as they spread out,
                // keeping the slower changes in balance() independent.
                let correction = if vowel {
                    0.39 - 0.085 * ((f0 - 135.) / 55.).clamp(0., 1.)
                } else {
                    0.50
                };
                let mix = voiced * (strength / 0.38).min(1.6) * correction;
                // Local motion is linked across changes of pitch, loudness and
                // pulse tilt. Noise intensity follows predicted periodicity.
                let air = (v[9] / 0.30).clamp(0.35, 1.8);
                movement = 0.87 * movement + 0.493 * random(&mut rng);
                let effort = movement * air.sqrt() * if vowel { 1.88 } else { 1. };
                breath = 0.72 * breath + 0.694 * random(&mut rng);
                let level = (v[7].clamp(-0.65, 0.45) * 0.22 + effort * 0.035) * mix;
                let pitch_mix = if vowel { 1. } else { 0.86 };
                let pitch = (v[8].clamp(-0.8, 0.8) / 12. * pitch_mix + 0.002 * effort) * mix;
                delay = (delay * 0.91 + HOP as f32 * pitch).clamp(-42., 42.);
                let mut partials = [0.; 4];
                for (i, p) in partials.iter_mut().enumerate() {
                    *p = (v[i].clamp(-0.85, 0.75) * [0.48, 0.40, 0.15, 0.11][i]
                        + [-0.054, 0.037, 0.021, 0.019][i] * effort)
                        * mix;
                }
                if vowel {
                    balance_close_vowel(&mut partials, row[N_BARK + 3], mix);
                }
                let airflow = if vowel {
                    vowel_air
                } else {
                    [0.095, 0.19, 0.10]
                };
                let mut share = [0.; 3];
                for (i, s) in share.iter_mut().enumerate() {
                    *s = (airflow[i] * v[4 + i] * mix).clamp(0., 0.62);
                }
                // The relative phases of H2-H4 set the shape of each pulse.
                // Confidence falls when the target phase vectors disagree.
                // At higher pitches the same partials also carry more of
                // the first formant, so limit their rotation.
                let phase_mix = (1.5 - f0 / 200.).clamp(0.4, 0.9);
                let mut offsets = [0.; 3];
                for (i, angle) in offsets.iter_mut().enumerate() {
                    let (cos, sin) = (v[10 + i], v[13 + i]);
                    *angle = sin.atan2(cos.max(0.15))
                        * (cos * cos + sin * sin).min(1.).sqrt()
                        * mix
                        * phase_mix;
                }
                pulses.push(Pulse {
                    colour: [0.; 3],
                    resonance: [0.; 3],
                    brightness: 1.8 * mix.min(1.),
                    offsets,
                    f0,
                    level,
                    partials,
                    share,
                    delay,
                    phase: mix * air.sqrt() * breath * 1.2,
                });
            }
        }
        // Smooth both ways so timing corrections stay centred on the
        // network prediction instead of lagging the vowel.
        for i in 1..pulses.len() {
            let before = pulses[i - 1].delay;
            pulses[i].delay = 0.55 * before + 0.45 * pulses[i].delay;
        }
        for i in (0..pulses.len() - 1).rev() {
            pulses[i].delay = 0.55 * pulses[i + 1].delay + 0.45 * pulses[i].delay;
        }
        pulses
    }
}

/// In the paired readings, close vowels have less energy in H2 and H3
/// relative to H1. Track the actual first resonance so formant and tract
/// edits move the correction with the vowel. Fade it out from 375 to 600 Hz.
fn balance_close_vowel(partials: &mut [f32; 4], normalized_f1: f32, mix: f32) {
    let f1 = 550. + 320. * normalized_f1;
    let amount = ((600. - f1) / 225.).clamp(0., 1.) * mix;
    partials[0] += 0.19 * amount;
    partials[1] -= 0.17 * amount;
    partials[2] -= 0.24 * amount;
}

// A local stream keeps renders reproducible regardless of preceding calls.
pub(super) fn random(state: &mut u32) -> f32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    (x as i32) as f32 * (1.7320508 / 2147483648.)
}

#[cfg_attr(test, derive(Clone, Default))]
pub(super) struct Pulse {
    colour: [f32; 3],
    resonance: [f32; 3],
    brightness: f32,
    offsets: [f32; 3],
    f0: f32,
    level: f32,
    partials: [f32; 4],
    share: [f32; 3],
    delay: f32,
    phase: f32,
}

impl Pulse {
    pub(super) fn follow_pitch(&mut self, frame: &Frame) {
        if frame.source_pitch_offset_hz != 0. {
            self.f0 = (frame.f0 as f32 + frame.source_pitch_offset_hz).clamp(60., 440.);
        }
    }

    #[inline]
    fn resonance_gain(&self, hz: f32) -> f32 {
        let [f3, cut, lift] = self.resonance;
        let delta = hz - f3;
        let peak = (1. - delta.abs() / 260.).max(0.);
        let shoulder = (1. - (delta - 550.).abs() / 430.).max(0.);
        1. + lift * shoulder - cut * peak
    }
}

/// Ease brief level dips between sounds. The paired readings have gentler
/// transitions over 5Ã¢â‚¬â€œ25 ms, especially on the consonant side of a vowel.
pub(super) fn connect(frames: &[Frame], re: &[f32], im: &[f32], env: &mut [f32], strength: f32) {
    use crate::phone::Ph;
    let n = env.len() / N_BARK;
    let level: Vec<f32> = re
        .chunks_exact(N_BINS)
        .zip(im.chunks_exact(N_BINS))
        .take(n)
        .map(|(r, i)| {
            let power: f32 = (1..170).map(|b| r[b] * r[b] + i[b] * i[b]).sum();
            0.5 * (1e-10 + power).ln()
        })
        .collect();
    let amount = (strength / 0.38).min(1.35);
    for (t, row) in env.chunks_exact_mut(N_BARK).enumerate() {
        let phone = frames[t.min(frames.len() - 1)].phone;
        if phone == Ph::SIL {
            continue;
        }
        // Symmetric triangular window. Leave peaks alone and limit the
        // lift to about 3 dB at the default strength. No noise is added.
        let dip: f32 = (1..=5)
            .map(|j| {
                let a = level[t.saturating_sub(j)];
                let b = level[(t + j).min(n - 1)];
                (a + b - 2. * level[t]) * (6 - j) as f32 / 30.
            })
            .sum();
        let gain = 0.50 * dip.clamp(0., 0.75);
        // Nasals and approximants lose more upper partials than vowels.
        // Leave fricatives and the low harmonics out of the tilt change.
        let sonorant = matches!(
            phone,
            Ph::M | Ph::N | Ph::NG | Ph::L | Ph::R | Ph::W | Ph::Y
        );
        let presence = if sonorant { 0.10 } else { 0. };
        let air = if sonorant || phone.is_vowel() {
            0.14
        } else {
            0.
        };
        for (b, v) in row.iter_mut().enumerate() {
            let mid = ((b as f32 - 12.) / 10.).clamp(0., 1.);
            let high = ((b as f32 - 34.) / 8.).clamp(0., 1.);
            *v += amount * (gain + presence * mid + air * high);
        }
    }
}

// Observe the lower harmonics and the colour around the vocal tract
// resonances separately. Values are natural log amplitude, relative to
// this vowel alone. Do not let a neighbouring consonant drive the change.
fn motion_bands(re: &[f32], im: &[f32], f0: f32) -> [f32; 6] {
    let energy = |a: usize, b: usize| {
        let power: f32 = (a..b).map(|k| re[k] * re[k] + im[k] * im[k]).sum();
        0.5 * power.max(1e-12).ln()
    };
    // Interpolate power between FFT bins to follow pitch changes
    // without jumps when a partial crosses a bin boundary.
    let harmonic = |multiple: f32| {
        let index = multiple * f0 * (N_FFT as f32 / SR_F32);
        let i = index as usize;
        let fraction = index - i as f32;
        let power = |b: usize| re[b] * re[b] + im[b] * im[b];
        0.5 * ((1. - fraction) * power(i) + fraction * power(i + 1))
            .max(1e-12)
            .ln()
    };
    let h1 = harmonic(1.);
    let low = energy(2, 23);
    [
        low,
        energy(19, 41) - low,
        energy(41, 75) - low,
        energy(75, 105) - low,
        h1 - harmonic(2.),
        h1 - harmonic(3.),
    ]
}

// Learned H1-H2 and H1-H3 residuals, in eighths of a dB. Interpolate
// across pitch and first formant so tract and pitch controls stay continuous.
// Grid axes match tools/fit_harmonics.py. Convert to natural log amplitudes.
fn harmonic_delta(f0: f32, f1: f32) -> [f32; 2] {
    let table: &[u8; 32] = std::hint::black_box(include_bytes!("harmonics.bin"));
    let x = ((f0 - 95.) / 50.).clamp(0., 3.);
    let y = ((f1 - 310.) / 120.).clamp(0., 3.);
    let i = (x as usize).min(2);
    let j = (y as usize).min(2);
    let u = x - i as f32;
    let v = y - j as f32;
    std::array::from_fn(|k| {
        let read = |a: usize, b: usize| table[2 * (4 * b + a) + k] as i8 as f32;
        let row = |b: usize| (1. - u) * read(i, b) + u * read(i + 1, b);
        ((1. - v) * row(j) + v * row(j + 1)) * (std::f32::consts::LN_10 / 160.)
    })
}

// Share the correction across H1-H3 to avoid a large step in loudness.
// Close vowels also need some of the movement already in the tract signal.
fn shape_harmonics(p: &mut Pulse, f1: f32, pitch: f32, weight: f32, motion: [f32; 2]) {
    let [h2, h3] = harmonic_delta(p.f0, f1);
    let close = ((620. - f1) / 215.).clamp(0., 1.);
    let movement = weight * close * (0.32 + pitch * 0.4);
    let step2 = movement * motion[0].clamp(-0.42, 0.42);
    let step3 = movement * motion[1].clamp(-0.52, 0.52);
    let amount = 0.60 * weight;
    let first = 0.3 * step2 + 0.2 * step3 + amount * (h2 * 0.24 + h3 * 0.10).clamp(-0.35, 0.48);
    p.partials[0] += first;
    p.partials[1] += first - step2 - amount * h2;
    p.partials[2] += first - step3 - amount * h3;
}

pub(super) fn balance(
    pulses: &mut [Pulse],
    frames: &[Frame],
    re: &[f32],
    im: &[f32],
    strength: f32,
) {
    let len = frames.len().min(pulses.len());
    let mut energy: Vec<[f32; 6]> = Vec::new();
    let mut start = 0;
    while start < len {
        if !frames[start].phone.is_vowel() {
            start += 1;
            continue;
        }
        let mut end = start + 1;
        while end < len
            && frames[start].phone == frames[end].phone
            && frames[start].word == frames[end].word
        {
            end += 1;
        }
        let n = end - start;
        if n > 17 {
            energy.clear();
            for t in start..end {
                let k = t * N_BINS;
                energy.push(motion_bands(&re[k..], &im[k..], pulses[t].f0));
            }
            // Exclude onsets and releases from the reference level.
            let core = &energy[n / 5..n - n / 5];
            let mean: [f32; 6] =
                std::array::from_fn(|k| core.iter().map(|a| a[k]).sum::<f32>() / core.len() as f32);
            let amount = (strength / 0.38).min(1.5) * ((n as f32 - 17.) / 16.).min(1.);
            let centre = pulses[start + n / 2].f0;
            let pitch = ((centre - 140.) / 80.).clamp(0., 1.);
            // Diphthongs already change colour as the tongue moves.
            let depth = if frames[start].phone as u8 <= crate::phone::Ph::ER as u8 {
                1.
            } else {
                0.48
            };
            let gain = 0.23 + pitch * 0.17;
            for (i, p) in pulses[start..end].iter_mut().enumerate() {
                if p.brightness <= 0. {
                    continue;
                }
                // A 25 ms triangular average smooths individual pulses.
                let j = i.clamp(2, n - 3);
                let smooth = |k: usize| {
                    (energy[j - 2][k]
                        + 2. * energy[j - 1][k]
                        + 3. * energy[j][k]
                        + 2. * energy[j + 1][k]
                        + energy[j + 2][k])
                        / 9.
                        - mean[k]
                };
                let edge = ((i + 1).min(n - i) as f32 / 7.).min(1.);
                let weight = edge * edge * (3. - 2. * edge) * amount;
                let delta = smooth(0).clamp(-0.48, 0.36) * weight;
                let tilt = delta * 1.06;
                p.partials[0] -= 0.5 * tilt;
                p.partials[1] += 0.5 * tilt;
                p.level += delta * 0.32;
                if i == 0 || i + 1 == n {
                    continue;
                }
                // Held vowels have a narrow third resonance and a dip just
                // above it. Follow the actual tract so manual edits move
                // both sides together. Leave vowel boundaries untouched.
                p.resonance = [
                    frames[start + i].f3 as f32,
                    weight * (0.18 + 0.08 * pitch),
                    weight * (0.11 + 0.05 * pitch),
                ];
                shape_harmonics(
                    p,
                    frames[start + i].f1 as f32,
                    pitch,
                    weight,
                    [smooth(4), smooth(5)],
                );
                // As the vowel releases, ease the higher partials and
                // aspiration together. Follow the local pressure for phase.
                let position = (i as f32 + 0.5) / n as f32;
                let fade = (std::f32::consts::PI * (position - 0.5)).sin() * weight * 0.13;
                let effort = delta * 0.28 - fade;
                p.partials[2] += delta * 0.24;
                p.brightness *= (1. + (effort + weight * smooth(2)) * 0.4).clamp(0.65, 1.3);
                // Held vowels lose upper detail, especially in the lower
                // voice. replace() suppresses this lift on bright spectra.
                p.brightness *= 1. + weight * (1. - 0.15 * pitch);
                let high = pitch * weight;
                for (k, g) in p.colour.iter_mut().enumerate() {
                    let motion = smooth(k + 1).clamp(-0.65, 0.65) * weight;
                    let bias = [-0.07 * weight * (1. - pitch), -0.295 * high, 0.28 * high][k];
                    *g = ((gain * motion + effort) * depth + bias).clamp(-0.42, 0.42);
                }
                // As the harmonics move past the tract resonances, their
                // phases relative to H1 shift with pitch. The pitch at the
                // vowel centre anchors the change under pitch edits.
                let change = (12. * (p.f0 / centre).log2()).clamp(-1.5, 1.5) * weight;
                let rotation = change * (0.28 + 0.15 * pitch);
                let phase = delta * 0.18;
                p.offsets[0] += phase - 0.5 * rotation;
                p.offsets[1] += phase * 1.5 - rotation;
                p.offsets[2] += phase * 1.7 - rotation;
            }
        }
        start = end;
    }
}

// Restore part of the tract's original upper harmonics during strong
// voicing. The subsequent refiner can learn additional aspiration, but
// cannot reconstruct harmonics lost when the pulse is mixed with noise.
pub(super) fn preserve(pulses: &mut [Pulse], frames: &[Frame], mix: f32) {
    let presence = 1.3;
    let brightness = 0.36;
    let air = 0.44;
    let middle = 0.10;
    for (p, frame) in pulses.iter_mut().zip(frames) {
        if !frame.phone.is_vowel() || p.brightness <= 0. {
            continue;
        }
        let voiced = ((frame.av as f32 - 0.2) * 2.).clamp(0., 1.);
        let register = ((p.f0 - 135.) / 60.).clamp(0., 1.);
        let weight = (voiced * mix).min(1.);
        p.share[1] *= 1. - (presence * weight * (1. - register)).min(0.95);
        p.share[2] *= 1. - (air * weight).min(0.95);
        p.brightness *= 1. + brightness * weight;
        p.colour[0] -= middle * weight;
        // The fundamental is weak relative to H2-H4 in the paired vowels.
        // Spread the change over those four partials, letting the higher
        // voices keep more of their first formant. The noise mix is unchanged.
        let body = weight * (0.284 - 0.095 * register);
        p.partials[0] += body;
        p.partials[1] -= body * 0.32;
        p.partials[2] -= body * 0.55;
        p.partials[3] -= body * 0.40;
    }
}

pub(super) fn replace(dsp: &BarkDsp, pulses: &[Pulse], spec_re: &mut [f32], spec_im: &mut [f32]) {
    let mut state = 0xb5c2c837;
    let mut noise = [0.; N_FFT];
    let mut re = [0.; N_FFT];
    let mut im = [0.; N_FFT];
    for (t, (r, i)) in spec_re
        .chunks_exact_mut(N_BINS)
        .zip(spec_im.chunks_exact_mut(N_BINS))
        .enumerate()
    {
        let p = &pulses[t.min(pulses.len() - 1)];
        noise.copy_within(HOP.., 0);
        for s in &mut noise[N_FFT - HOP..] {
            *s = random(&mut state);
        }
        if p.brightness == 0. {
            continue;
        }
        for j in 0..N_FFT {
            re[j] = noise[j] * dsp.win[j];
            im[j] = 0.;
        }
        fft_512(dsp, &mut re, &mut im);
        let mut energy = [0.; N_BINS];
        for b in 0..N_BINS {
            energy[b] = r[b] * r[b] + i[b] * i[b];
        }
        // The offline speech encoder operates at 16 kHz. Its loss has
        // little influence near 8 kHz and none above. Restore some of the
        // physical tract's upper spectrum only on dark, voiced frames.
        // Suppress this correction when sibilants are already prominent.
        let low: f32 = energy[2..21].iter().sum();
        let high: f32 = energy[85..170].iter().sum();
        let lift = p.brightness * (1. - 2. * (high / low.max(1e-12)).sqrt()).max(0.);
        let level = p.level.exp();
        let colour = [0., p.colour[0], p.colour[1], p.colour[2], 0.];
        for b in 0..N_BINS {
            let hz = b as f32 * (SR_F32 / N_FFT as f32);
            let h = hz / p.f0;
            let mut amp = level * (1. + lift * ((hz - 3800.) / 3800.).clamp(0., 1.));
            let mut offset = 0.;
            if h < 5. {
                let mut log = 0.;
                for (n, &v) in p.partials.iter().enumerate() {
                    let w = (1.0 - (h - (n + 1) as f32).abs()).max(0.);
                    log += v * w;
                    if n > 0 {
                        offset += w * p.offsets[n - 1];
                    }
                }
                amp *= log.exp();
            }
            if (650.0..5500.).contains(&hz) {
                // Replace part of the pulse train with continuous aspiration.
                // Power comes from the local tract resonances. The expected
                // FFT bin power of unit variance noise is sum(window^2) = 180.
                let w = [650., 1300., 2550., 3950., 5500.];
                let a = [0., p.share[0], p.share[1], p.share[2], 0.];
                let j = if hz < w[1] {
                    0
                } else if hz < w[2] {
                    1
                } else if hz < w[3] {
                    2
                } else {
                    3
                };
                let f = (hz - w[j]) / (w[j + 1] - w[j]);
                let u = a[j] + f * (a[j + 1] - a[j]);
                let gain = colour[j] + f * (colour[j + 1] - colour[j]);
                // The bounded log gain permits a quadratic approximation to exp.
                amp *= 1. + gain * (1. + 0.5 * gain);
                amp *= p.resonance_gain(hz);
                let e = energy[b - 2]
                    + 2. * energy[b - 1]
                    + 3. * energy[b]
                    + 2. * energy[b + 1]
                    + energy[b + 2];
                let s = (u * e / (9. * 180.)).sqrt();
                let keep = (1. - u).sqrt();
                r[b] = keep * r[b] + s * re[b];
                i[b] = keep * i[b] + s * im[b];
            }
            let phase =
                offset + p.phase * (0.17 * (3. - h).clamp(0., 1.) + 0.62 * (hz / 2900.).min(1.));
            let (sin, cos) = phase.sin_cos();
            let gain = amp * (1. + 0.08 * phase * phase);
            (r[b], i[b]) = (
                gain * (cos * r[b] - sin * i[b]),
                gain * (sin * r[b] + cos * i[b]),
            );
        }
    }
}

/// A leaky integral converts local F0 corrections into fractional delays.
/// Cubic interpolation keeps the clip duration and limits drift to 1.75 ms.
pub(super) fn retime(pulses: &[Pulse], samples: &mut [f32]) {
    let input = samples.to_vec();
    for (t, frame) in samples.chunks_mut(HOP).enumerate() {
        let start = pulses[t].delay;
        let slope = (pulses[(t + 1).min(pulses.len() - 1)].delay - start) / HOP as f32;
        for (j, s) in frame.iter_mut().enumerate() {
            let offset = start + j as f32 * slope;
            let k = offset.floor();
            let pos = (t * HOP + j) as isize + k as isize;
            if pos >= 1 && pos + 2 < input.len() as isize {
                let at = pos as usize;
                let (a, b, c, d) = (input[at - 1], input[at], input[at + 1], input[at + 2]);
                let x = offset - k;
                *s = b + 0.5
                    * x
                    * (c - a + x * (2. * a - 5. * b + 4. * c - d + x * (3. * (b - c) + d - a)));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn harmonic_pitch_tracks_fold_motion_once_and_stays_in_range() {
        use crate::{VoiceConfig, TTS};
        let mut frame = TTS::new(VoiceConfig::female()).speak("See.").frames[0].clone();
        frame.f0 = 200.;
        let mut pulse = Pulse {
            f0: 199.75,
            ..Default::default()
        };
        // No motion must preserve the pitch already decoded by the head.
        frame.source_pitch_offset_hz = 0.;
        pulse.follow_pitch(&frame);
        assert_eq!(pulse.f0, 199.75);

        for (base, offset, expected) in [
            (200., 12.5, 212.5),
            (200., -10.25, 189.75),
            (65., -10., 60.),
            (430., 20., 440.),
        ] {
            frame.f0 = base;
            frame.source_pitch_offset_hz = offset;
            pulse.follow_pitch(&frame);
            assert_eq!(pulse.f0, expected);
            pulse.follow_pitch(&frame);
            assert_eq!(pulse.f0, expected);
        }
    }

    #[test]
    fn resonance_follows_formant_edits_and_is_local() {
        let mut pulse = Pulse::default();
        assert_eq!(pulse.resonance_gain(2500.), 1.);
        for f3 in [2300., 3050., 3600.] {
            pulse.resonance = [f3, 0.26, 0.16];
            assert_eq!(pulse.resonance_gain(f3), 0.74);
            assert_eq!(pulse.resonance_gain(f3 + 550.), 1.16);
            assert_eq!(pulse.resonance_gain(f3 - 300.), 1.);
            assert_eq!(pulse.resonance_gain(f3 + 1000.), 1.);
        }
    }

    #[test]
    fn fitted_harmonics_track_pitch_and_formants_continuously() {
        let raw = include_bytes!("harmonics.bin");
        for j in 0..4 {
            for i in 0..4 {
                let ratio = harmonic_delta(95. + 50. * i as f32, 310. + 120. * j as f32);
                for k in 0..2 {
                    let db = raw[2 * (4 * j + i) + k] as i8 as f32 / 8.;
                    assert!((ratio[k] * 20. / std::f32::consts::LN_10 - db).abs() < 1e-5);
                }
            }
        }
        assert_eq!(harmonic_delta(60., 200.), harmonic_delta(95., 310.));
        assert_eq!(harmonic_delta(440., 950.), harmonic_delta(245., 670.));
        let centre = harmonic_delta(120., 370.);
        for k in 0..2 {
            let corners = harmonic_delta(95., 310.)[k]
                + harmonic_delta(145., 310.)[k]
                + harmonic_delta(95., 430.)[k]
                + harmonic_delta(145., 430.)[k];
            assert!((centre[k] - corners * 0.25).abs() < 1e-6);
        }
    }

    #[test]
    fn low_harmonic_balance_requires_a_voiced_vowel_and_a_live_mix() {
        use crate::{VoiceConfig, TTS};
        let mut frames = TTS::new(VoiceConfig::female()).speak("Once.").frames;
        let mut pulses = vec![
            Pulse {
                brightness: 1.,
                f0: 200.,
                ..Default::default()
            };
            3
        ];
        for f in &mut frames[..3] {
            f.av = 0.9;
            f.phone = crate::phone::Ph::AA;
        }
        frames[1].av = 0.;
        frames[2].phone = crate::phone::Ph::Z;
        preserve(&mut pulses, &frames, 0.);
        assert!(pulses.iter().all(|p| p.partials == [0.; 4]));
        preserve(&mut pulses, &frames, 0.54);
        assert!(pulses[0].partials[0] > 0.);
        assert!(pulses[0].partials[1..].iter().all(|v| *v < 0.));
        assert!(pulses[1..].iter().all(|p| p.partials == [0.; 4]));
    }

    #[test]
    fn local_variation_changes_only_the_lower_partials_of_close_vowels() {
        let run = |f1, weight, motion| {
            let mut pulse = Pulse {
                f0: 120.,
                ..Default::default()
            };
            shape_harmonics(&mut pulse, f1, 0., weight, motion);
            pulse.partials
        };
        let movement = [1., -1.];
        assert_eq!(run(350., 0., movement), [0.; 4]);
        assert_eq!(run(700., 1., movement), run(700., 1., [0.; 2]));
        let steady = run(350., 1., [0.; 2]);
        let varied = run(350., 1., movement);
        assert!(varied[0] - varied[1] > steady[0] - steady[1]);
        assert!(varied[0] - varied[2] < steady[0] - steady[2]);
        assert_eq!(varied[3], 0.);
        assert_eq!(varied, run(350., 1., [100., -100.]));
    }

    #[test]
    fn held_vowel_motion_is_local_and_follows_the_tract() {
        use crate::{phone::Ph, VoiceConfig, TTS};
        let frame = TTS::new(VoiceConfig::female()).speak("See.").frames[0].clone();
        let mut frames = vec![frame; 53];
        for (i, frame) in frames.iter_mut().enumerate() {
            frame.phone = if i == 52 { Ph::SIL } else { Ph::IY };
            frame.word = if i < 36 { 0 } else { 1 };
        }
        let mut re = vec![0.; frames.len() * N_BINS];
        let im = vec![0.; re.len()];
        for (i, bins) in re.chunks_exact_mut(N_BINS).enumerate() {
            bins[17] = if (8..14).contains(&i) { 2. } else { 1. };
            bins[30] = 1.;
            bins[55] = if (20..26).contains(&i) { 100. } else { 1. };
            bins[85] = 1.;
        }
        let run = |re: &[f32], strength| {
            let mut pulses = vec![
                Pulse {
                    brightness: 1.,
                    f0: 140.,
                    ..Default::default()
                };
                frames.len()
            ];
            pulses[12].brightness = 0.;
            balance(&mut pulses, &frames, re, &im, strength);
            pulses
        };
        let unchanged = |p: &Pulse| {
            p.level == 0. && p.partials == [0.; 4] && p.offsets == [0.; 3] && p.colour == [0.; 3]
        };
        assert!(run(&re, 0.).iter().all(unchanged));
        let v = run(&re, 0.38);
        // Compare the level response at the same pitch and F1. Both
        // versions have the same learned, nonzero harmonic baseline.
        let mut flat = re.clone();
        for bins in flat.chunks_exact_mut(N_BINS) {
            bins[17] = 1.;
        }
        let reference = run(&flat, 0.38);
        assert!(v[10].level > reference[10].level);
        assert!(v[10].partials[0] < reference[10].partials[0]);
        assert!(v[10].partials[2] > reference[10].partials[2]);
        assert!(v[22].colour[1] > v[22].colour[0] && v[22].brightness > 1.);
        assert!(unchanged(&v[12]) && v[12].brightness == 0.);
        assert!(v[36..].iter().all(unchanged));
        re[36 * N_BINS..].fill(1e6);
        for (old, new) in v.iter().zip(run(&re, 0.38)) {
            assert_eq!(old.colour, new.colour);
            assert_eq!(old.level, new.level);
            assert_eq!(old.brightness, new.brightness);
            assert!(new.colour.iter().all(|x| x.abs() <= 0.42));
        }
    }

    #[test]
    fn pulse_phase_follows_pitch_relative_to_the_vowel_centre() {
        use crate::{phone::Ph, VoiceConfig, TTS};
        let mut frame = TTS::new(VoiceConfig::female()).speak("Oh.").frames[0].clone();
        frame.phone = Ph::UW;
        let frames = vec![frame; 41];
        let mut spectrum = vec![1.; frames.len() * N_BINS];
        spectrum[14 * N_BINS..20 * N_BINS].fill(1e-3);
        let run = |pitch: f32, slope: f32| {
            let mut pulses: Vec<Pulse> = (0..41)
                .map(|i| Pulse {
                    f0: pitch + (i as f32 - 20.) * slope,
                    brightness: 1.,
                    ..Default::default()
                })
                .collect();
            balance(
                &mut pulses,
                &frames,
                &spectrum,
                &vec![0.; spectrum.len()],
                1.,
            );
            pulses
        };
        let flat = run(240., 0.);
        let rising = run(240., 1.5);
        assert!(rising[10].offsets[1] > flat[10].offsets[1]);
        assert_eq!(rising[20].offsets, flat[20].offsets);
        assert!(rising[30].offsets[1] < flat[30].offsets[1]);
        for p in &rising {
            assert!(p.colour.iter().all(|x| x.abs() <= 0.42));
            assert!(p.offsets.iter().all(|x| x.abs() < 1.2));
        }
    }

    #[test]
    fn close_vowel_balance_follows_formants_and_voice_strength() {
        let run = |hz: f32, mix: f32| {
            let mut harmonics = [0.; 4];
            balance_close_vowel(&mut harmonics, (hz - 550.) / 320., mix);
            harmonics
        };
        let full = run(375., 1.);
        assert!(full[0] > 0. && full[1] < 0. && full[2] < 0. && full[3] == 0.);
        assert_eq!(full, run(200., 1.));
        assert_eq!(run(487.5, 1.), run(375., 0.5));
        assert_eq!(run(600., 1.), [0.; 4]);
        assert_eq!(run(280., 0.), [0.; 4]);
    }
}
