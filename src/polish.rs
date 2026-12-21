//! Optional lightweight client-CPU spectral polish overlay (`DynamicBarkF0Net`).
//!
//! Unpacks quantized `.ttso` overlay weights (v1 per voice, v2 through v6 shared)
//! without external dependencies and applies a frame-synchronous 200 Hz (5 ms hop) dynamic
//! 48-Bark spectral envelope refinement conditioned on the audio + pitch/voicing.
//! TTSO v3 also predicts voiced pulse shape, aspiration and local pitch movement.
//! V4 packs only the pulse predictor into six bits per weight.
//! V5 adds a second, complex-valued correction conditioned on the rendered audio.
//! V6 adds a smaller refiner trained on the complete v5 output.
//! The physical renderer has its own optional filter, independent of these overlays.

mod excitation;
mod refiner;

use crate::config::Gender;
use crate::frames::Frame;
use crate::render::SAMPLES_PER_FRAME;
use std::f32::consts::TAU;
use std::sync::OnceLock;

const N_FFT: usize = 512;
const HALF_FFT: usize = N_FFT / 2; // 256 (reflect pad per side)
const N_BINS: usize = N_FFT / 2 + 1; // 257
const WIN_LEN: usize = 480;
const HOP: usize = SAMPLES_PER_FRAME; // 120 (exact 5 ms at 24 kHz, 4x COLA with 480-sample Hann)
const N_BARK: usize = 48;
const IN_CH: usize = N_BARK + 2; // 48 Bark + log(f0) + voicing
const TRACT_CHANNELS: usize = N_BARK + 7 + crate::phone::Ph::Y as usize + 1;
const TRACT_DIM: usize = 160;
const TRACT_LAYERS: usize = 8;
const TTSO_MAGIC: &[u8; 4] = b"TTSO";
const SR_F32: f32 = 24_000.0;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum OverlayGender {
    Male,
    Female,
    Any,
}

impl OverlayGender {
    fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(OverlayGender::Male),
            1 => Ok(OverlayGender::Female),
            2 => Ok(OverlayGender::Any),
            _ => Err(format!("invalid overlay gender tag {v}")),
        }
    }

    pub fn matches(self, g: Gender) -> bool {
        match self {
            OverlayGender::Male => g == Gender::Male,
            OverlayGender::Female => g == Gender::Female,
            OverlayGender::Any => true,
        }
    }
}

struct ConvBlock {
    dw_w: Vec<f32>,   // [dim * 3] laid out [c * 3 + tap]
    dw_b: Vec<f32>,   // [dim]
    norm_w: Vec<f32>, // [dim]
    norm_b: Vec<f32>, // [dim]
    pw1_w: Vec<f32>,  // [2*dim * dim]
    pw1_b: Vec<f32>,  // [2*dim]
    pw2_w: Vec<f32>,  // [dim * 2*dim]
    pw2_b: Vec<f32>,  // [dim]
    gamma: Vec<f32>,  // [dim]
}

/// Decoded client-CPU neural vocal polish overlay (loaded from `.ttso` binary bytes).
pub struct VoiceOverlay {
    channels: usize,
    pub gender: OverlayGender,
    pub dim: usize,
    pub layers: usize,
    pub max_log: f32,
    pub f0_log_ref: f32,
    pub default_strength: f32,
    // `in_proj` reorganized at load from [dim, IN_CH, 3] -> [3, dim, IN_CH] for contiguous dot products.
    in_proj_taps: [Vec<f32>; 3],
    in_proj_b: Vec<f32>,
    norm0_w: Vec<f32>,
    norm0_b: Vec<f32>,
    blocks: Vec<ConvBlock>,
    norm1_w: Vec<f32>,
    norm1_b: Vec<f32>,
    head_w: Vec<f32>, // [N_BARK * dim]
    head_b: Vec<f32>, // [N_BARK]
    excitation: Option<excitation::Head>,
    refiners: Vec<refiner::Refiner>,
}

struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).ok_or("overlay truncated")?;
        if end > self.data.len() {
            return Err("overlay binary is truncated".into());
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, String> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn blocks(&mut self, dim: usize, layers: usize) -> Result<Vec<ConvBlock>, String> {
        let mlp = dim * 2;
        let mut blocks = Vec::with_capacity(layers);
        for _ in 0..layers {
            blocks.push(ConvBlock {
                dw_w: self.vec_f32(dim * 3)?,
                dw_b: self.vec_f32(dim)?,
                norm_w: self.vec_f32(dim)?,
                norm_b: self.vec_f32(dim)?,
                pw1_w: self.mat_q8(mlp, dim)?,
                pw1_b: self.vec_f32(mlp)?,
                pw2_w: self.mat_q8(dim, mlp)?,
                pw2_b: self.vec_f32(dim)?,
                gamma: self.vec_f32(dim)?,
            });
        }
        Ok(blocks)
    }

    fn f32(&mut self) -> Result<f32, String> {
        let b = self.take(4)?;
        let v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        if !v.is_finite() {
            return Err("non-finite scalar in overlay".into());
        }
        Ok(v)
    }

    fn vec_f32(&mut self, n: usize) -> Result<Vec<f32>, String> {
        let b = self.take(n * 4)?;
        let mut out = Vec::with_capacity(n);
        for c in b.chunks_exact(4) {
            let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            out.push(if v.is_finite() { v } else { 0.0 });
        }
        Ok(out)
    }

    fn mat_q8(&mut self, rows: usize, cols: usize) -> Result<Vec<f32>, String> {
        let q = self.take(rows * cols)?;
        let scales = self.vec_f32(rows)?;
        let mut out = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            let sc = scales[r];
            let base = r * cols;
            for c in 0..cols {
                out.push((q[base + c] as i8) as f32 * sc);
            }
        }
        Ok(out)
    }

    // Four little-endian two's-complement codes per three bytes. Both
    // fixed excitation layer widths are multiples of four. Decode once
    // at load so the existing SIMD projection path is unchanged.
    fn mat_q6(&mut self, rows: usize, cols: usize) -> Result<Vec<f32>, String> {
        debug_assert!(cols > 0 && cols % 4 == 0);
        let stride = cols / 4 * 3;
        let packed = self.take(rows * stride)?;
        let scales = self.vec_f32(rows)?;
        let mut out = Vec::with_capacity(rows * cols);
        for (row, scale) in packed.chunks_exact(stride).zip(scales) {
            for b in row.chunks_exact(3) {
                let mut bits = u32::from_le_bytes([b[0], b[1], b[2], 0]);
                for _ in 0..4 {
                    let q = ((bits as u8) << 2) as i8 >> 2;
                    out.push(f32::from(q) * scale);
                    bits >>= 6;
                }
            }
        }
        Ok(out)
    }
}

impl VoiceOverlay {
    /// The shared model learns from speech and should bypass songs and effects.
    pub(crate) fn speech_only(&self) -> bool {
        self.channels == TRACT_CHANNELS
    }

    /// Parses a `.ttso` binary overlay payload.
    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        let mut r = ByteReader { data, pos: 0 };
        if r.take(4)? != TTSO_MAGIC {
            return Err("invalid overlay header (expected TTSO)".into());
        }
        let version = r.u32()?;
        let (expected_dim, expected_layers, channels) = match version {
            1 => (96, 4, IN_CH),
            2..=6 => (TRACT_DIM, TRACT_LAYERS, TRACT_CHANNELS),
            _ => return Err(format!("unsupported overlay version {version}")),
        };
        let gender = OverlayGender::from_u8(r.u8()?)?;
        let layers = r.u8()? as usize;
        let dim = r.u16()? as usize;
        if dim != expected_dim
            || layers != expected_layers
            || (version >= 2 && gender != OverlayGender::Any)
        {
            return Err(format!("unsupported v{version} overlay architecture dim={dim} layers={layers}"));
        }
        let max_log = r.f32()?;
        let f0_log_ref = r.f32()?;
        let default_strength = r.f32()?.clamp(0.0, 1.0);

        // in_proj.weight stored row-wise as [dim, channels * 3]
        let in_raw = r.mat_q8(dim, channels * 3)?;
        let mut in_proj_taps: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.0f32; dim * channels]);
        for o in 0..dim {
            for c in 0..channels {
                for tap in 0..3 {
                    in_proj_taps[tap][o * channels + c] = in_raw[(o * channels + c) * 3 + tap];
                }
            }
        }
        let in_proj_b = r.vec_f32(dim)?;
        let norm0_w = r.vec_f32(dim)?;
        let norm0_b = r.vec_f32(dim)?;

        let blocks = r.blocks(dim, layers)?;
        let norm1_w = r.vec_f32(dim)?;
        let norm1_b = r.vec_f32(dim)?;
        let head_w = r.mat_q8(N_BARK, dim)?;
        let head_b = r.vec_f32(N_BARK)?;

        let excitation = if version >= 3 {
            Some(excitation::Head::read(&mut r, version >= 4)?)
        } else {
            None
        };
        // Each version since v4 appends a stage. Widths are fixed by
        // the format and never supplied by the file.
        let widths = &[224, 192][..version.saturating_sub(4) as usize];
        let mut refiners = Vec::with_capacity(widths.len());
        for &width in widths {
            refiners.push(refiner::Refiner::read(&mut r, width)?);
        }
        if version >= 2 && (r.pos != data.len() || !(0.0..=3.0).contains(&max_log)) {
            return Err(format!("invalid TTSO v{version} overlay length or gain"));
        }
        Ok(VoiceOverlay {
            channels,
            gender,
            dim,
            layers,
            max_log,
            f0_log_ref,
            default_strength,
            in_proj_taps,
            in_proj_b,
            norm0_w,
            norm0_b,
            blocks,
            norm1_w,
            norm1_b,
            head_w,
            head_b,
            excitation,
            refiners,
        })
    }
}

struct BarkDsp {
    bit_rev: [u16; N_FFT],
    tw_re: [f32; HALF_FFT],
    tw_im: [f32; HALF_FFT],
    win: [f32; N_FFT],
    /// Sparse analysis weights `[N_BARK]`: `(bin_start, weights)` mapping `257` mag^2 -> `48` Bark energies.
    ana_ranges: [(usize, Vec<f32>); N_BARK],
    /// Sparse synthesis weights `[N_BINS]`: `(bark_start, weights)` mapping `48` Bark gains -> `257` FFT bins.
    syn_ranges: [(usize, Vec<f32>); N_BINS],
}

fn bark_dsp() -> &'static BarkDsp {
    static DSP: OnceLock<BarkDsp> = OnceLock::new();
    DSP.get_or_init(|| {
        let mut bit_rev = [0u16; N_FFT];
        for i in 0..N_FFT {
            let mut x = i;
            let mut r = 0usize;
            for _ in 0..9 {
                r = (r << 1) | (x & 1);
                x >>= 1;
            }
            bit_rev[i] = r as u16;
        }
        let mut tw_re = [0.0f32; HALF_FFT];
        let mut tw_im = [0.0f32; HALF_FFT];
        for k in 0..HALF_FFT {
            let a = -TAU * (k as f32) / (N_FFT as f32);
            tw_re[k] = a.cos();
            tw_im[k] = a.sin();
        }
        // Periodic Hann(480) centered in [16..496] of 512 -> exact 4x COLA at hop=120
        let mut win = [0.0f32; N_FFT];
        let off = (N_FFT - WIN_LEN) / 2;
        for i in 0..WIN_LEN {
            win[off + i] = 0.5 * (1.0 - (TAU * (i as f32) / (WIN_LEN as f32)).cos());
        }

        // Exact Bark/Mel filterbank matching training `make_bark_basis(512, 48, 24000)`
        let mut mel = [0.0f32; N_BINS];
        for b in 0..N_BINS {
            let f = (b as f32) * (SR_F32 * 0.5 / ((N_BINS - 1) as f32));
            mel[b] = 2595.0 * (1.0 + f / 700.0).log10();
        }
        let mut centers = [0.0f32; N_BARK];
        let m0 = mel[0];
        let m1 = mel[N_BINS - 1];
        for j in 0..N_BARK {
            centers[j] = m0 + (m1 - m0) * (j as f32) / ((N_BARK - 1) as f32);
        }
        let bw = (centers[1] - centers[0]) * 1.15;
        let mut basis = vec![0.0f32; N_BARK * N_BINS];
        for j in 0..N_BARK {
            for b in 0..N_BINS {
                let d = (mel[b] - centers[j]).abs() / bw;
                basis[j * N_BINS + b] = (1.0 - d).max(0.0);
            }
        }

        let ana_ranges: [(usize, Vec<f32>); N_BARK] = std::array::from_fn(|j| {
            let row = &basis[j * N_BINS..(j + 1) * N_BINS];
            let sum: f32 = row.iter().sum::<f32>() + 1e-6;
            let mut s = 0;
            while s < N_BINS && row[s] == 0.0 {
                s += 1;
            }
            let mut e = N_BINS;
            while e > s && row[e - 1] == 0.0 {
                e -= 1;
            }
            (s, row[s..e].iter().map(|&v| v / sum).collect())
        });

        let syn_ranges: [(usize, Vec<f32>); N_BINS] = std::array::from_fn(|b| {
            let mut col_sum = 1e-6f32;
            for j in 0..N_BARK {
                col_sum += basis[j * N_BINS + b];
            }
            let mut s = 0;
            while s < N_BARK && basis[s * N_BINS + b] == 0.0 {
                s += 1;
            }
            let mut e = N_BARK;
            while e > s && basis[(e - 1) * N_BINS + b] == 0.0 {
                e -= 1;
            }
            let weights = (s..e).map(|j| basis[j * N_BINS + b] / col_sum).collect();
            (s, weights)
        });

        BarkDsp {
            bit_rev,
            tw_re,
            tw_im,
            win,
            ana_ranges,
            syn_ranges,
        }
    })
}

fn fft_512(dsp: &BarkDsp, re: &mut [f32; N_FFT], im: &mut [f32; N_FFT]) {
    for i in 0..N_FFT {
        let j = dsp.bit_rev[i] as usize;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut half = 1usize;
    let mut step = HALF_FFT;
    while half < N_FFT {
        let size = half * 2;
        for start in (0..N_FFT).step_by(size) {
            for k in 0..half {
                let tw = k * step;
                let wr = dsp.tw_re[tw];
                let wi = dsp.tw_im[tw];
                let i0 = start + k;
                let i1 = i0 + half;
                let tr = wr * re[i1] - wi * im[i1];
                let ti = wr * im[i1] + wi * re[i1];
                re[i1] = re[i0] - tr;
                im[i1] = im[i0] - ti;
                re[i0] += tr;
                im[i0] += ti;
            }
        }
        half = size;
        step >>= 1;
    }
}

#[inline]
fn gelu_f32(x: f32) -> f32 {
    // Abramowitz & Stegun 7.1.26 erf(x / sqrt(2)) -> exact PyTorch nn.GELU within 1.5e-7.
    let z = x * std::f32::consts::FRAC_1_SQRT_2;
    let sign = if z < 0.0 { -1.0 } else { 1.0 };
    let ax = z.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t)
            * (-ax * ax).exp();
    0.5 * x * (1.0 + sign * y)
}

#[inline]
fn layer_norm(x: &mut [f32], w: &[f32], b: &[f32]) {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let mut var = 0.0f32;
    for &v in x.iter() {
        let d = v - mean;
        var += d * d;
    }
    let inv_std = 1.0 / (var / n + 1e-6).sqrt();
    for i in 0..x.len() {
        x[i] = (x[i] - mean) * inv_std * w[i] + b[i];
    }
}

#[inline]
fn matvec(w: &[f32], b: &[f32], x: &[f32], out: &mut [f32]) {
    let cols = x.len();
    for (r, dst) in out.iter_mut().enumerate() {
        let row = &w[r * cols..(r + 1) * cols];
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        let mut c = 0usize;
        while c + 4 <= cols {
            s0 += row[c] * x[c];
            s1 += row[c + 1] * x[c + 1];
            s2 += row[c + 2] * x[c + 2];
            s3 += row[c + 3] * x[c + 3];
            c += 4;
        }
        let mut sum = (s0 + s1) + (s2 + s3);
        while c < cols {
            sum += row[c] * x[c];
            c += 1;
        }
        *dst = sum + b[r];
    }
}

fn project(w: &[f32], bias: &[f32], x: &[f32], out: &mut [f32], tiled: bool) {
    let cols = w.len() / bias.len();
    let rows = bias.len();
    if tiled && x.len() == 4 * cols {
        for i in (0..rows).step_by(2) {
            let dots = crate::neural::dot_tile(&w[i * cols..], x, cols, cols);
            for j in 0..4 {
                out[j * rows + i] = dots[0][j] + bias[i];
                out[j * rows + i + 1] = dots[1][j] + bias[i + 1];
            }
        }
    } else {
        // Keep the original accumulation order for v1 overlays.
        for (input, output) in x.chunks_exact(cols).zip(out.chunks_exact_mut(rows)) {
            matvec(w, bias, input, output);
        }
    }
}

fn process_blocks(h: &mut Vec<f32>, dim: usize, blocks: &[ConvBlock], detail: bool, dilations: &[usize]) {
    let t_f = h.len() / dim;
    let mut next_h = vec![0.0f32; t_f * dim];
    // Work in tiles of four time steps to share the two large projections
    // across frames. Only the residual buffers grow with utterance length.
    let mut filtered = vec![0.0; 4 * dim];
    let mut mid = vec![0.0; 4 * dim * 2];
    for (layer, blk) in blocks.iter().enumerate() {
        let dilation = dilations[layer % dilations.len()];
        for start in (0..t_f).step_by(4) {
            let n = (t_f - start).min(4);
            let inputs = &mut filtered[..n * dim];
            for (j, row) in inputs.chunks_exact_mut(dim).enumerate() {
                let t = start + j;
                for c in 0..dim {
                    let mut v = blk.dw_b[c];
                    let wb = c * 3;
                    if t >= dilation {
                        v += h[(t - dilation) * dim + c] * blk.dw_w[wb];
                    }
                    v += h[t * dim + c] * blk.dw_w[wb + 1];
                    if t + dilation < t_f {
                        v += h[(t + dilation) * dim + c] * blk.dw_w[wb + 2];
                    }
                    row[c] = v;
                }
                layer_norm(row, &blk.norm_w, &blk.norm_b);
            }
            let hidden = &mut mid[..n * dim * 2];
            let range = start * dim..(start + n) * dim;
            let dst = &mut next_h[range.clone()];
            project(&blk.pw1_w, &blk.pw1_b, inputs, hidden, detail);
            for v in hidden.iter_mut() {
                *v = gelu_f32(*v);
            }
            project(&blk.pw2_w, &blk.pw2_b, hidden, dst, detail);
            for (row, skip) in dst.chunks_exact_mut(dim).zip(h[range].chunks_exact(dim)) {
                for c in 0..dim {
                    row[c] = skip[c] + row[c] * blk.gamma[c];
                }
            }
        }
        std::mem::swap(h, &mut next_h);
    }
}

/// Applies the overlay in-place to 24 kHz mono `samples`, using pitch & voicing from `frames`.
pub fn apply(overlay: &VoiceOverlay, samples: &mut [f32], frames: &[Frame], strength_override: Option<f32>) {
    if samples.len() < 120 || frames.is_empty() {
        return;
    }
    let strength = strength_override.unwrap_or(overlay.default_strength).clamp(0.0, 1.0);
    if strength <= 1e-4 {
        return;
    }

    let detail = overlay.speech_only();
    // A whisper has no voiced drive, even in a mixed dialogue.
    if detail && !frames.iter().any(|f| f.av + f.avb > 0.01) {
        return;
    }
    let channels = overlay.channels;
    let rms_in = (samples.iter().map(|&v| v * v).sum::<f32>() / samples.len() as f32).sqrt();
    if rms_in < 1e-5 {
        return;
    }

    let dsp = bark_dsp();
    let orig_len = samples.len();
    let pad_tail = (HOP - (orig_len % HOP)) % HOP;
    let l_pad = orig_len + pad_tail;
    let t_f = l_pad / HOP;
    let n_stft = t_f + 1;

    // 1. Reflect-padded buffer matching `torch.stft(..., center=True)`
    let sig = refiner::pad(samples);

    // 2. STFT analysis -> complex spectrum `[n_stft, 257]` + 200 Hz Bark+F0+voicing features `[t_f, channels]`
    let mut spec_re = vec![0.0f32; n_stft * N_BINS];
    let mut spec_im = vec![0.0f32; n_stft * N_BINS];
    let mut feats = vec![0.0f32; t_f * channels];
    let mut re = [0.0f32; N_FFT];
    let mut im = [0.0f32; N_FFT];

    for t in 0..n_stft {
        refiner::spectrum(dsp, &sig[t * HOP..], &mut re, &mut im);
        let base = t * N_BINS;
        spec_re[base..base + N_BINS].copy_from_slice(&re[..N_BINS]);
        spec_im[base..base + N_BINS].copy_from_slice(&im[..N_BINS]);

        if t < t_f {
            let f_base = t * channels;
            let mut mag2 = [0.0f32; N_BINS];
            for b in 0..N_BINS {
                let r = re[b];
                let imv = im[b];
                mag2[b] = (r * r + imv * imv).max(1e-12);
            }
            for j in 0..N_BARK {
                let (bs, ref bw) = dsp.ana_ranges[j];
                let mut sum = 0.0f32;
                for (k, &w) in bw.iter().enumerate() {
                    sum += w * mag2[bs + k];
                }
                feats[f_base + j] = 0.5 * sum.max(1e-10).ln() + 4.0;
            }
            let fr = &frames[t.min(frames.len() - 1)];
            let voicing = if (fr.av + 0.7 * fr.avb) > 0.2 { 1.0 } else { 0.0 };
            feats[f_base + N_BARK] = (fr.f0 as f32).max(50.0).ln() - overlay.f0_log_ref;
            feats[f_base + N_BARK + 1] = voicing;
            if detail {
                // Matches features() and controls() in tools/fit_tract_overlay.py.
                let row = &mut feats[f_base..f_base + channels];
                for v in &mut row[..N_BARK] {
                    *v /= 3.0;
                }
                row[N_BARK + 1] = (fr.av + fr.avb * 0.7).clamp(0., 1.) as f32;
                row[N_BARK + 2] = (fr.af * 2.2 + fr.ah * 1.8).clamp(0., 1.) as f32;
                row[N_BARK + 3] = ((fr.f1 as f32 - 550.) / 320.).clamp(-2., 2.);
                row[N_BARK + 4] = ((fr.f2 as f32 - 1650.) / 800.).clamp(-2., 2.);
                row[N_BARK + 5] = ((fr.f3 as f32 - 2600.) / 600.).clamp(-2., 2.);
                row[N_BARK + 6] = fr.jaw as f32;
                row[N_BARK + 7 + fr.phone as usize] = 1.;
            }
        }
    }

    // 3. ConvNeXt 1D forward pass at 200 Hz
    let dim = overlay.dim;
    let mut h = vec![0.0f32; t_f * dim];
    for t in 0..t_f {
        let dst = &mut h[t * dim..(t + 1) * dim];
        dst.copy_from_slice(&overlay.in_proj_b);
        for tap in 0..3isize {
            let ti = t as isize + tap - 1;
            if ti < 0 || ti >= t_f as isize {
                continue;
            }
            let x_slice = &feats[ti as usize * channels..(ti as usize + 1) * channels];
            let w_tap = &overlay.in_proj_taps[tap as usize];
            for o in 0..dim {
                let row = &w_tap[o * channels..(o + 1) * channels];
                let mut acc0 = 0.0f32;
                let mut acc1 = 0.0f32;
                let mut c = 0usize;
                while c + 2 <= channels {
                    acc0 += row[c] * x_slice[c];
                    acc1 += row[c + 1] * x_slice[c + 1];
                    c += 2;
                }
                while c < channels {
                    acc0 += row[c] * x_slice[c];
                    c += 1;
                }
                dst[o] += acc0 + acc1;
            }
        }
        layer_norm(dst, &overlay.norm0_w, &overlay.norm0_b);
    }

    let dilations: &[usize] = if detail { &[1, 2, 4, 8] } else { &[1] };
    process_blocks(&mut h, dim, &overlay.blocks, detail, dilations);

    let mut env = vec![0.0f32; n_stft * N_BARK];
    let mut env_row = [0.0f32; N_BARK];
    for t in 0..t_f {
        let frame_h = &mut h[t * dim..(t + 1) * dim];
        layer_norm(frame_h, &overlay.norm1_w, &overlay.norm1_b);
        matvec(&overlay.head_w, &overlay.head_b, frame_h, &mut env_row);
        let dst = &mut env[t * N_BARK..(t + 1) * N_BARK];
        for j in 0..N_BARK {
            let correction = overlay.max_log * env_row[j].tanh() * strength;
            // Leave more of the physical vowel resonance intact. Moderate
            // the correction around F2/F3 to keep transitions intelligible.
            dst[j] = if detail {
                let fr = &frames[t.min(frames.len() - 1)];
                let band_gain = match j {
                    0..=14 => 1.0,
                    15..=31 => 0.72,
                    _ => 0.85,
                };
                let phone_gain = if fr.phone.is_vowel() { 0.6 } else { 1.0 };
                correction * band_gain * phone_gain
            } else {
                correction
            };
        }
    }
    let pulses = overlay.excitation.as_ref().map(|head| {
        let mix = overlay.refiners.first().map_or(0., |r| r.mix * (strength / 0.38).min(1.));
        let mut pulses = head.predict(&h, &feats, strength, mix);
        // Centre the harmonic masks on the folds, not just the planned
        // note. The network itself was fitted against the unmodified f0.
        for (pulse, frame) in pulses.iter_mut().zip(frames) {
            pulse.follow_pitch(frame);
        }
        excitation::connect(frames, &spec_re, &spec_im, &mut env[..t_f * N_BARK], strength);
        excitation::balance(&mut pulses, frames, &spec_re, &spec_im, strength);
        if mix > 0. {
            excitation::preserve(&mut pulses, frames, mix);
        }
        excitation::replace(dsp, &pulses, &mut spec_re, &mut spec_im);
        pulses
    });
    // Replicate the complete final correction onto the trailing STFT frame.
    let (head_env, tail_env) = env.split_at_mut(t_f * N_BARK);
    tail_env.copy_from_slice(&head_env[(t_f - 1) * N_BARK..]);

    // 4. Spectral Bark shaping + iSTFT overlap-add
    let total_ola = (n_stft - 1) * HOP + N_FFT;
    let mut ola_num = vec![0.0f32; total_ola];
    let mut ola_den = vec![0.0f32; total_ola];

    for t in 0..n_stft {
        let sb = t * N_BINS;
        let eb = &env[t * N_BARK..(t + 1) * N_BARK];

        for b in 0..N_BINS {
            let (bs, ref sw) = dsp.syn_ranges[b];
            let mut log_g = 0.0f32;
            for (k, &w) in sw.iter().enumerate() {
                log_g += w * eb[bs + k];
            }
            let g = log_g.exp();
            re[b] = spec_re[sb + b] * g;
            // Conjugate X for iFFT = conj(fft(conj(X))) / N
            im[b] = -spec_im[sb + b] * g;
        }
        refiner::overlap_add(dsp, &mut re, &mut im, &mut ola_num[t * HOP..], &mut ola_den[t * HOP..]);
    }

    // 5. Crop back to original sample span + gentle RMS normalization
    for i in 0..orig_len {
        let den = ola_den[HALF_FFT + i].max(1e-11);
        let v = ola_num[HALF_FFT + i] / den;
        samples[i] = v;
    }
    if let Some(pulses) = pulses {
        excitation::retime(&pulses, samples);
    }
    normalize(samples, rms_in, false);
    // Each refiner sees the normalised, peak-limited output of its
    // predecessor, using the same physical controls. Only v5 adds emphasis.
    drop((h, sig, env, spec_re, spec_im, ola_num, ola_den));
    for (stage, refiner) in overlay.refiners.iter().enumerate() {
        let mix = refiner.mix * (strength / 0.38).min(1.4);
        if mix > 0.0 {
            refiner::apply(dsp, samples, &feats, refiner, mix, stage != 0);
            if stage == 0 {
                refiner::emphasis(samples, frames, mix);
            } else {
                refiner::steady(samples, frames, mix);
            }
            normalize(samples, rms_in, stage != 0);
        }
    }
}

fn normalize(samples: &mut [f32], rms_in: f32, final_refiner: bool) {
    let orig_len = samples.len();
    let sum2 = samples.iter().map(|v| v * v).sum::<f32>();
    let rms_out = (sum2 / orig_len as f32).sqrt();
    if rms_out > 1e-5 {
        let scale = rms_in / rms_out;
        for s in samples.iter_mut() {
            let x = *s * scale;
            // Keep the exact inputs the two refiners were trained on. At
            // the v6 output, round peaks so adjacent samples above the
            // ceiling don't all turn into the same value.
            *s = if final_refiner && x.abs() > 0.9 {
                let over = x.abs() - 0.9;
                (0.9 + over / (1.0 + over / 0.08)).copysign(x)
            } else {
                x.clamp(-0.98, 0.98)
            };
        }
    }
}

/// Helper for multi-segment scripts (`[male] ... [female] ...`): applies the matching overlay
/// per continuous segment slice while preserving the exact sample count and smooth joins.
pub fn apply_segments(
    male: Option<&VoiceOverlay>,
    female: Option<&VoiceOverlay>,
    strength: Option<f32>,
    samples: &mut [f32],
    frames: &[Frame],
    segments: &[(f64, f64, Gender)],
) {
    if samples.is_empty() || frames.is_empty() || segments.is_empty() {
        return;
    }
    for &(start_sec, end_sec, gender) in segments {
        let ov = match gender {
            Gender::Male => male,
            Gender::Female => female,
        };
        let Some(ov) = ov else { continue };
        let f0 = ((start_sec * 200.0).floor() as usize).min(frames.len().saturating_sub(1));
        let f1 = ((end_sec * 200.0).ceil() as usize).min(frames.len());
        let s0 = (f0 * HOP).min(samples.len());
        let s1 = (f1 * HOP).min(samples.len());
        if s1 > s0 + HOP && f1 > f0 {
            apply(ov, &mut samples[s0..s1], &frames[f0..f1], strength);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{TTS, VoiceConfig};

    #[test]
    fn test_fft_512_roundtrip() {
        let dsp = bark_dsp();
        let mut re = [0.0f32; N_FFT];
        let mut im = [0.0f32; N_FFT];
        let mut orig = [0.0f32; N_FFT];
        for i in 0..N_FFT {
            let v = (0.13 * i as f32).sin() + 0.4 * (0.71 * i as f32).cos();
            re[i] = v;
            orig[i] = v;
        }
        fft_512(dsp, &mut re, &mut im);
        for v in im.iter_mut() {
            *v = -*v;
        }
        fft_512(dsp, &mut re, &mut im);
        for i in 0..N_FFT {
            assert!((re[i] / (N_FFT as f32) - orig[i]).abs() < 1e-4, "bin {i}");
        }
    }

    #[test]
    fn connected_speech_uses_only_local_dips_and_keeps_pauses_quiet() {
        use crate::phone::Ph;
        let mut frames = TTS::new(VoiceConfig::female()).speak("No.").frames;
        frames.resize(15, frames[0].clone());
        for frame in &mut frames {
            frame.phone = Ph::S;
        }
        frames[0].phone = Ph::SIL;
        frames[13].phone = Ph::N;
        frames[14].phone = Ph::UW;
        let mut real = vec![1.; frames.len() * N_BINS];
        real[..N_BINS].fill(0.001);
        real[6 * N_BINS..7 * N_BINS].fill(0.01);
        let imag = vec![0.; real.len()];
        let mut data = vec![0.; frames.len() * N_BARK];
        excitation::connect(&frames, &real, &imag, &mut data, 0.);
        assert!(data.iter().all(|&x| x == 0.));
        excitation::connect(&frames, &real, &imag, &mut data, 0.38);
        let row = |i: usize| &data[i * N_BARK..(i + 1) * N_BARK];
        assert!(row(0).iter().chain(row(5)).all(|&x| x == 0.));
        assert!(row(6).iter().all(|&x| x > 0. && x <= 0.375));
        assert_eq!(row(13)[0], 0.);
        assert!(row(13)[47] > row(14)[47] && row(14)[47] > 0.);
    }

    #[test]
    fn six_bit_pulse_rows_decode_signed_limits_and_independent_scales() {
        let mut data = vec![0xc0, 0x07, 0xfe, 0x81, 0x3f, 0xf0];
        data.extend(0.5_f32.to_le_bytes());
        data.extend(2_f32.to_le_bytes());
        for end in 0..data.len() {
            let mut r = ByteReader { data: &data[..end], pos: 0 };
            assert!(r.mat_q6(2, 4).is_err());
        }
        let mut r = ByteReader { data: &data, pos: 0 };
        assert_eq!(r.mat_q6(2, 4).unwrap(), [0., 15.5, -16., -0.5, 2., -4., 6., -8.]);
        assert_eq!(r.pos, data.len());
    }

    #[test]
    fn shared_overlay_versions_select_their_own_excitation_format() {
        let trunk = &include_bytes!("../overlays/tract.ttso")[..943_768];
        for (version, extra) in [(2_u32, 0), (3, 48_512), (4, 36_848)] {
            let mut data = trunk.to_vec();
            data[4..8].copy_from_slice(&version.to_le_bytes());
            data.resize(trunk.len() + extra, 0);
            let model = VoiceOverlay::from_bytes(&data).unwrap();
            assert_eq!(model.excitation.is_some(), version >= 3);
            assert!(VoiceOverlay::from_bytes(&data[..data.len() - 1]).is_err());
            data.push(0);
            assert!(VoiceOverlay::from_bytes(&data).is_err());
        }
    }

    const V4_SIZE: usize = 980_616;
    const V5_SIZE: usize = 2_454_412;
    const V6_SIZE: usize = 3_570_832;

    fn v5_prefix() -> Vec<u8> {
        let mut data = include_bytes!("../overlays/tract.ttso")[..V5_SIZE].to_vec();
        data[4..8].copy_from_slice(&5_u32.to_le_bytes());
        data
    }

    #[test]
    fn refiners_reject_invalid_lengths_and_calibration() {
        let mut data = v5_prefix();
        for (version, offset, size) in [(5_u32, V4_SIZE, V5_SIZE), (6, V5_SIZE, V6_SIZE)] {
            data[4..8].copy_from_slice(&version.to_le_bytes());
            data.resize(size, 0);
            assert!(VoiceOverlay::from_bytes(&data[..size - 1]).is_err());
            data.push(0);
            assert!(VoiceOverlay::from_bytes(&data).is_err());
            data.pop();
            for mix in [f32::NAN, -0.1, 1.1] {
                data[offset..offset + 4].copy_from_slice(&mix.to_le_bytes());
                assert!(VoiceOverlay::from_bytes(&data).is_err());
            }
            data[offset..offset + 4].copy_from_slice(&0.5_f32.to_le_bytes());
        }
    }

    #[test]
    fn final_refiner_rounds_peaks_without_changing_quieter_samples() {
        let mut samples = [-1.2, -1., -0.9, 0., 0.9, 1., 1.2];
        let mut earlier = samples;
        let rms = (samples.iter().map(|x| x * x).sum::<f32>() / samples.len() as f32).sqrt();
        normalize(&mut earlier, rms, false);
        normalize(&mut samples, rms, true);
        assert_eq!(earlier[5..], [0.98, 0.98]);
        assert_eq!(samples[2..5], [-0.9, 0., 0.9]);
        assert!(samples.windows(2).all(|w| w[0] < w[1]));
        assert!(samples[6] < 0.98);
        assert_eq!(samples[0], -samples[6]);
        assert_eq!(samples[1], -samples[5]);
    }

    #[test]
    fn zero_second_mix_recovers_v5_exactly() {
        let speech = TTS::new(VoiceConfig::female()).speak("No.");
        let start = speech.frames.iter().position(|f| f.av > 0.2).unwrap();
        let frames = &speech.frames[start..start + 9];
        let render = |data: &[u8]| {
            let overlay = VoiceOverlay::from_bytes(data).unwrap();
            let mut samples = speech.samples[start * HOP..(start + frames.len()) * HOP].to_vec();
            apply(&overlay, &mut samples, frames, Some(0.38));
            samples
        };
        let mut data = v5_prefix();
        let baseline = render(&data);
        data[4..8].copy_from_slice(&6_u32.to_le_bytes());
        data.resize(V6_SIZE, 0);
        assert_eq!(render(&data), baseline);
        // A zero output logit opens the breath gate halfway.
        data[V5_SIZE..V5_SIZE + 4].copy_from_slice(&0.5_f32.to_le_bytes());
        let changed = render(&data);
        assert_ne!(changed, baseline);
        assert!(changed.iter().all(|x| x.is_finite() && x.abs() <= 0.98));
    }

    #[test]
    fn shared_model_preserves_the_physical_signal_path() {
        let bytes = include_bytes!("../overlays/tract.ttso");
        assert!(bytes.len() + include_bytes!("render/tract_filter.bin").len()
            + include_bytes!("render/sustain.bin").len()
            + include_bytes!("render/delivery.bin").len()
            + include_bytes!("render/conversation.bin").len()
            + include_bytes!("render/expression.bin").len()
            + include_bytes!("render/glide.bin").len()
            + include_bytes!("render/drive.bin").len()
            + include_bytes!("render/phonation.bin").len()
            + include_bytes!("render/intonation.bin").len()
            + include_bytes!("render/vibration.bin").len()
            + include_bytes!("render/fold_context.bin").len()
            + include_bytes!("render/cycles.bin").len()
            + include_bytes!("render/texture.bin").len()
            + include_bytes!("polish/harmonics.bin").len() < 5_000_000);
        assert!(VoiceOverlay::from_bytes(&bytes[..bytes.len() - 1]).is_err());
        let mut invalid = bytes.to_vec();
        invalid[8] = 0; // Shared overlays always support both speakers
        assert!(VoiceOverlay::from_bytes(&invalid).is_err());

        let mut voice = TTS::new(VoiceConfig::male());
        assert_eq!(voice.load_overlay(bytes).unwrap(), OverlayGender::Any);
        for mut cfg in [VoiceConfig::male(), VoiceConfig::female()] {
            for folds in [false, true] {
                cfg.folds = folds;
                cfg.tract_detail = 0.35;
                voice.config = cfg.clone();
                let line = "Are we early?";
                let plain = TTS::new(cfg.clone()).speak(line);
                voice.set_overlay_strength(None);
                let speech = voice.speak(line);
                assert_eq!(speech.samples.len(), plain.samples.len());
                assert_ne!(speech.samples, plain.samples);
                assert!(speech.samples.iter().all(|x| x.is_finite() && x.abs() <= 1.0));
                voice.set_overlay_strength(Some(0.));
                assert_eq!(voice.speak(line).samples, plain.samples);
            }
        }
    }

    #[test]
    fn tiled_projection_matches_reference() {
        let w: Vec<_> = (0..160*8).map(|i| (i as f32 / 13.0).sin()).collect();
        let x: Vec<_> = (0..160*4).map(|i| (i as f32 / 9.0).cos()).collect();
        let mut expected = [0.; 32];
        let mut actual = [0.; 32];
        for n in 1..=4 {
            project(&w, &[0.1; 8], &x[..n*160], &mut expected[..n*8], false);
            project(&w, &[0.1; 8], &x[..n*160], &mut actual[..n*8], true);
            assert!(actual.iter().zip(expected).all(|(a,b)| (*a-b).abs() < 1e-5));
        }
    }

    #[test]
    fn test_load_and_apply_overlays() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        for (file, cfg, expected_gender) in [
            ("overlays/male.ttso", VoiceConfig::male(), OverlayGender::Male),
            ("overlays/female.ttso", VoiceConfig::female(), OverlayGender::Female),
        ] {
            let bytes = std::fs::read(root.join(file)).expect("overlay file missing");
            let ov = VoiceOverlay::from_bytes(&bytes).expect("parse ttso");
            assert_eq!(ov.gender, expected_gender);

            // A small DC offset below the silence gate must remain untouched.
            let mut quiet = [0.000003; 480];
            apply(&ov, &mut quiet, &[], None);
            assert_eq!(quiet, [0.000003; 480]);
            let tts = TTS::new(cfg);
            let speech = tts.speak("Author of the danger trail, Philip Steels.");
            let mut polished = speech.samples.clone();
            apply(&ov, &mut polished, &speech.frames, None);
            assert_eq!(polished.len(), speech.samples.len());
            assert!(polished.iter().all(|v| v.is_finite()));

            // Must actually modify the signal while staying strongly correlated & RMS-matched.
            let diff_rms = (polished
                .iter()
                .zip(&speech.samples)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                / polished.len() as f32)
                .sqrt();
            assert!(diff_rms > 0.005 && diff_rms < 0.25, "diff_rms={diff_rms}");
        }
    }
}
