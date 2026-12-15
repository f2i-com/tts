//! Complex spectral corrections for the rendered tract. See tools/fit_refiner.py.
use super::*;

const INPUT: usize = HALF_FFT + TRACT_CHANNELS - N_BARK;
const BAND: usize = 8; // 375 Hz
const OUTPUT: usize = 2 * HALF_FFT + HALF_FFT / BAND;

const DILATIONS: [usize; 6] = [1, 2, 4, 8, 2, 1];

pub(super) struct Refiner {
    pub(super) mix: f32,
    input_w: Vec<f32>,
    input_b: Vec<f32>,
    norm0_w: Vec<f32>,
    norm0_b: Vec<f32>,
    blocks: Vec<ConvBlock>,
    norm1_w: Vec<f32>,
    norm1_b: Vec<f32>,
    head_w: Vec<f32>,
    head_b: Vec<f32>,
}

impl Refiner {
    pub(super) fn read(r: &mut ByteReader<'_>, dim: usize) -> Result<Self, String> {
        let mix = r.f32()?;
        if !(0.0..=1.0).contains(&mix) {
            return Err("invalid refiner strength".into());
        }
        Ok(Self {
            mix,
            input_w: r.mat_q8(dim, INPUT)?,
            input_b: r.vec_f32(dim)?,
            norm0_w: r.vec_f32(dim)?,
            norm0_b: r.vec_f32(dim)?,
            blocks: r.blocks(dim, DILATIONS.len())?,
            norm1_w: r.vec_f32(dim)?,
            norm1_b: r.vec_f32(dim)?,
            head_w: r.mat_q8(OUTPUT, dim)?,
            head_b: r.vec_f32(OUTPUT)?,
        })
    }

    fn predict(&self, input: &[f32]) -> Vec<f32> {
        let dim = self.input_b.len();
        let frames = input.len() / INPUT;
        let mut h = vec![0.; frames * dim];
        for (src, dst) in input.chunks(4 * INPUT).zip(h.chunks_mut(4 * dim)) {
            project(&self.input_w, &self.input_b, src, dst, true);
        }
        for row in h.chunks_exact_mut(dim) {
            layer_norm(row, &self.norm0_w, &self.norm0_b);
        }
        process_blocks(&mut h, dim, &self.blocks, true, &DILATIONS);
        let mut out = vec![0.; frames * OUTPUT];
        for (src, dst) in h.chunks_mut(4 * dim).zip(out.chunks_mut(4 * OUTPUT)) {
            for row in src.chunks_exact_mut(dim) {
                layer_norm(row, &self.norm1_w, &self.norm1_b);
            }
            project(&self.head_w, &self.head_b, src, dst, true);
        }
        out
    }
}

// Complete the last hop, then reflect around both endpoints like torch.stft.
// Repeat the reflection if the entire utterance fits inside a half window.
pub(super) fn pad(samples: &[f32]) -> Vec<f32> {
    let len = samples.len().div_ceil(HOP) * HOP;
    let mut sig = vec![0.; len + N_FFT];
    let end = HALF_FFT + len;
    sig[HALF_FFT..HALF_FFT + samples.len()].copy_from_slice(samples);
    if len > 1 {
        for i in 1..=HALF_FFT {
            let mut d = i;
            while d >= len {
                d = d.abs_diff(2 * (len - 1));
            }
            sig[HALF_FFT - i] = sig[HALF_FFT + d];
            sig[end - 1 + i] = sig[end - 1 - d];
        }
    }
    sig
}

pub(super) fn spectrum(dsp: &BarkDsp, sig: &[f32], re: &mut [f32; N_FFT], im: &mut [f32; N_FFT]) {
    for i in 0..N_FFT {
        re[i] = sig[i] * dsp.win[i];
        im[i] = 0.;
    }
    fft_512(dsp, re, im);
}

// The caller supplies the conjugated bins from DC through Nyquist.
pub(super) fn overlap_add(
    dsp: &BarkDsp,
    re: &mut [f32; N_FFT],
    im: &mut [f32; N_FFT],
    num: &mut [f32],
    den: &mut [f32],
) {
    im[0] = 0.;
    im[HALF_FFT] = 0.;
    for b in 1..HALF_FFT {
        re[N_FFT - b] = re[b];
        im[N_FFT - b] = -im[b];
    }
    fft_512(dsp, re, im);
    for i in 0..N_FFT {
        let w = dsp.win[i];
        num[i] += (re[i] / N_FFT as f32) * w;
        den[i] += w * w;
    }
}

fn modify(re: &mut [f32; N_FFT], im: &mut [f32; N_FFT], z: &[f32], mix: f32, seed: &mut u32) {
    for start in (0..HALF_FFT).step_by(BAND) {
        // Use raw tract energy here. The log magnitude floor is only for
        // network input, so even a fully open noise gate leaves silence alone.
        let mut energy = 0.;
        for b in start..start + BAND {
            energy += re[b] * re[b] + im[b] * im[b];
        }
        let breath = 0.8 / (1. + (-z[2 * HALF_FFT + start / BAND]).exp());
        // random() has unit variance. The complex pair shares one unit of power.
        let noise = mix * breath * (energy / (2 * BAND) as f32).sqrt();
        for b in start..start + BAND {
            let gain = (mix * 1.5 * z[b].tanh()).exp();
            let (sin, cos) = (mix * 0.85 * z[HALF_FFT + b].tanh()).sin_cos();
            let (x, y) = (re[b], im[b]);
            re[b] = gain * (x * cos - y * sin) + noise * excitation::random(seed);
            im[b] = gain * (y * cos + x * sin) + noise * excitation::random(seed);
        }
    }
}

fn synthesize(dsp: &BarkDsp, sig: &[f32], samples: &mut [f32], y: &[f32], mix: f32, mut seed: u32) {
    let mut re = [0.; N_FFT];
    let mut im = [0.; N_FFT];
    let mut num = vec![0.; sig.len()];
    let mut den = vec![0.; sig.len()];
    let frames = y.len() / OUTPUT;
    // Recompute these small FFTs instead of retaining two more utterance-sized
    // spectral buffers during inference. The final centred frame is unmodified.
    for t in 0..=frames {
        let off = t * HOP;
        spectrum(dsp, &sig[off..], &mut re, &mut im);
        if t < frames {
            modify(
                &mut re,
                &mut im,
                &y[t * OUTPUT..(t + 1) * OUTPUT],
                mix,
                &mut seed,
            );
        }
        for v in &mut im[..N_BINS] {
            *v = -*v;
        }
        overlap_add(dsp, &mut re, &mut im, &mut num[off..], &mut den[off..]);
    }
    for (i, s) in samples.iter_mut().enumerate() {
        *s = num[HALF_FFT + i] / den[HALF_FFT + i].max(1e-11);
    }
}

pub(super) fn apply(
    dsp: &BarkDsp,
    samples: &mut [f32],
    features: &[f32],
    model: &Refiner,
    mix: f32,
    second_pass: bool,
) {
    if mix <= 0. || samples.is_empty() {
        return;
    }
    let sig = pad(samples);
    let frames = samples.len().div_ceil(HOP);
    debug_assert_eq!(features.len(), frames * TRACT_CHANNELS);
    let mut input = vec![0.; frames * INPUT];
    let mut re = [0.; N_FFT];
    let mut im = [0.; N_FFT];
    for (t, x) in input.chunks_exact_mut(INPUT).enumerate() {
        spectrum(dsp, &sig[t * HOP..], &mut re, &mut im);
        for b in 0..HALF_FFT {
            let energy = re[b] * re[b] + im[b] * im[b];
            x[b] = (0.5 * energy.max(1e-10).ln() + 3.) / 3.;
        }
        let controls = &features[t * TRACT_CHANNELS + N_BARK..(t + 1) * TRACT_CHANNELS];
        for (v, &c) in x[HALF_FFT..].iter_mut().zip(controls) {
            *v = 2. * c;
        }
    }
    let y = model.predict(&input);
    drop(input);
    debug_assert_eq!(y.len(), frames * OUTPUT);
    // Repeatable breath on every render, independent between the two passes.
    let seed = if second_pass {
        0xbe73_95ca
    } else {
        0x64e2_8713
    };
    synthesize(dsp, &sig, samples, &y, mix, seed);
}

// Shaping successive spectra can turn a change in harmonic balance into
// a jump in loudness. Compare a complete pitch period to the neighbouring
// periods. Keep the slower syllable envelope and the two vowel joins.
pub(super) fn steady(samples: &mut [f32], frames: &[Frame], mix: f32) {
    let n = frames.len().min(samples.len() / HOP);
    let mut gains = vec![0f32; n];
    for t in 4..n.saturating_sub(4) {
        let f = &frames[t];
        if !f.phone.is_vowel()
            || f.av < 0.35
            || frames[t - 4].phone != f.phone
            || frames[t + 4].phone != f.phone
            || frames[t - 4].word != frames[t + 4].word
        {
            continue;
        }
        let period =
            (24000. / (f.f0 as f32 + f.source_pitch_offset_hz).clamp(80., 420.)).round() as usize;
        let at = t * HOP - period / 2;
        let energy = |i: usize| samples[i..i + period].iter().map(|x| x * x).sum::<f32>() + 1e-8;
        let ratio = (energy(at - period) + energy(at + period)) / (2. * energy(at));
        gains[t] = (mix * 0.627 * (ratio.sqrt() - 1.)).clamp(-0.065, 0.065);
    }
    for (chunk, g) in samples.chunks_exact_mut(HOP).zip(gains.windows(2)) {
        for (i, sample) in chunk.iter_mut().enumerate() {
            *sample *= 1. + g[0] + (g[1] - g[0]) * (i as f32 / HOP as f32);
        }
    }
}

// The spectral fit compresses differences in emphasis between consecutive
// syllables. Recover a fraction of that contrast within each clause. Use
// only the centre of voiced vowels to estimate a level, keeping closure
// transients and sibilants out of the measurement.
pub(super) fn emphasis(samples: &mut [f32], frames: &[Frame], mix: f32) {
    let n = frames.len().min(samples.len() / HOP);
    let mut vowels = Vec::new();
    let mut end = 0;
    while end < n {
        let start = end;
        let f = &frames[start];
        end += 1;
        if !f.phone.is_vowel() {
            continue;
        }
        while end < n && frames[end].phone == f.phone && frames[end].word == f.word {
            end += 1;
        }
        if end - start < 6 {
            continue;
        }
        let edge = (end - start) / 4;
        let core = &samples[(start + edge) * HOP..(end - edge) * HOP];
        let power = core.iter().map(|x| x * x).sum::<f32>() / core.len() as f32;
        if power > 1e-9 {
            vowels.push((start, end, 0.5 * power.ln()));
        }
    }
    let amount = (mix / 0.55).min(1.);
    for (i, &(a, b, level)) in vowels.iter().enumerate() {
        let mut delta = 0.;
        let mut count = 0;
        for &(c, d, other) in &vowels[i.saturating_sub(2)..(i + 3).min(vowels.len())] {
            if c == a
                || frames[c].clause_idx != frames[a].clause_idx
                || (c + d).abs_diff(a + b) > 270
            {
                continue;
            }
            delta += (level - other).clamp(-0.6, 0.6);
            count += 1;
        }
        if count == 0 {
            continue;
        }
        let gain = ((0.25 * delta / count as f32).clamp(-0.19, 0.15) * amount).exp() - 1.;
        let span = &mut samples[a * HOP..b * HOP];
        let ramp = (span.len() / 3).min(6 * HOP) as f32;
        let last = span.len() - 1;
        for (j, sample) in span.iter_mut().enumerate() {
            let u = (j.min(last - j) as f32 / ramp).min(1.);
            *sample *= 1. + gain * u * u * (3. - 2. * u);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steady_preserves_consonants_and_edges_and_reduces_excess_cycle_energy() {
        use crate::{VoiceConfig, TTS};
        let example = TTS::new(VoiceConfig::female()).speak("A day.").frames;
        let mut frames = vec![example[0].clone(); 32];
        for f in &mut frames {
            f.phone = crate::phone::Ph::AE;
            f.av = 0.9;
            f.f0 = 200.;
            f.source_pitch_offset_hz = 0.;
        }
        frames[20].phone = crate::phone::Ph::S;
        let mut audio = vec![0.25; HOP * frames.len()];
        for i in [1, 12, 20, 29] {
            audio[i * HOP - HOP / 2..i * HOP + HOP / 2].fill(0.4);
        }
        let original = audio.clone();
        steady(&mut audio, &frames, 0.);
        assert_eq!(audio, original);
        steady(&mut audio, &frames, 0.5);
        assert!(audio[12 * HOP] < original[12 * HOP]);
        for i in [1, 20, 29] {
            assert_eq!(audio[i * HOP], original[i * HOP]);
        }
        assert!(audio.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn vowel_contrast_does_not_cross_a_clause_or_change_consonants() {
        use crate::phone::Ph;
        use crate::{VoiceConfig, TTS};
        let example = TTS::new(VoiceConfig::female()).speak("A day.").frames;
        let mut frames = vec![example[0].clone(); 38];
        for (i, frame) in frames.iter_mut().enumerate() {
            frame.clause_idx = if i < 25 { 0 } else { 1 };
            frame.phone = if i % 13 == 12 { Ph::S } else { Ph::AE };
        }
        let mut y = vec![0.1; frames.len() * HOP];
        y[..12 * HOP].fill(0.22);
        let orig = y.clone();
        emphasis(&mut y, &frames, 0.);
        assert_eq!(y, orig);
        emphasis(&mut y, &frames, 0.55);
        assert!(y[5 * HOP] > orig[5 * HOP]);
        assert!(y[18 * HOP] < orig[18 * HOP]);
        assert_eq!(y[0], orig[0]);
        assert_eq!(&y[12 * HOP - 1..=13 * HOP], &orig[12 * HOP - 1..=13 * HOP]);
        assert_eq!(&y[25 * HOP..], &orig[25 * HOP..]);
    }

    #[test]
    fn reflection_and_overlap_add_recover_the_entire_input() {
        for n in [HOP, HOP * 2, HOP * 7 + 13] {
            let x: Vec<_> = (0..n).map(|i| (0.3 * i as f32 + 1.).sin()).collect();
            let sig = pad(&x);
            assert_eq!(sig[HALF_FFT - 1], x[1]);
            if n % HOP == 0 {
                assert_eq!(sig[HALF_FFT + n], x[n - 2]);
            }
            let mut output = vec![0.; n];
            let y = vec![1.; n.div_ceil(HOP) * OUTPUT];
            synthesize(bark_dsp(), &sig, &mut output, &y, 0., 1);
            assert!(x.iter().zip(output).all(|(&a, b)| (a - b).abs() < 2e-6));
        }
    }

    #[test]
    fn phase_and_gain_use_the_original_complex_bin() {
        let mut re = [0.; N_FFT];
        let mut im = [0.; N_FFT];
        let mut z = [0.; OUTPUT];
        re[22] = 3.;
        im[22] = 4.;
        re[HALF_FFT] = 17.;
        z[22] = (2f32.ln() / 1.5).atanh();
        z[HALF_FFT + 22] = (0.5f32 / 0.85).atanh();
        z[2 * HALF_FFT..].fill(-100.);
        modify(&mut re, &mut im, &z, 1., &mut 29);
        let (s, c) = 0.5f32.sin_cos();
        assert!((re[22] - 2. * (3. * c - 4. * s)).abs() < 2e-6);
        assert!((im[22] - 2. * (4. * c + 3. * s)).abs() < 2e-6);
        assert_eq!(re[HALF_FFT], 17.);
    }

    #[test]
    fn breath_is_repeatable_and_limited_to_bands_with_energy() {
        let render = |mix| {
            let mut re = [0.; N_FFT];
            let mut im = [0.; N_FFT];
            re[11] = 2.;
            modify(&mut re, &mut im, &[0.; OUTPUT], mix, &mut 43);
            im
        };
        let full = render(1.);
        assert_eq!(full, render(1.));
        assert!(full[8..16].iter().any(|v| v.abs() > 0.01));
        assert!(full[..8].iter().chain(&full[16..]).all(|&v| v == 0.));
        assert_eq!(full.map(|v| 0.5 * v), render(0.5));
    }
}
