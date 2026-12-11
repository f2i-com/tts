//! Optional lightweight client-CPU spectral polish overlay (`DynamicBarkF0Net`).
//!
//! Zero external crates or imports: unpacks quantized INT8 `.ttso` overlay weights
//! (~185 KB per voice) and applies a frame-synchronous 200 Hz (5 ms hop) dynamic
//! 48-Bark spectral envelope refinement conditioned on the audio + pitch/voicing.
//! When no overlay is loaded, the synthesizer remains 100% pure vocal-tract DSP.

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
const EXP_DIM: usize = 96;
const EXP_LAYERS: usize = 4;
const EXP_MLP: usize = EXP_DIM * 2; // 192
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
}

impl VoiceOverlay {
    /// Parses a `.ttso` binary overlay payload.
    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        let mut r = ByteReader { data, pos: 0 };
        if r.take(4)? != TTSO_MAGIC {
            return Err("invalid overlay header (expected TTSO)".into());
        }
        let version = r.u32()?;
        if version != 1 {
            return Err(format!("unsupported overlay version {version}"));
        }
        let gender = OverlayGender::from_u8(r.u8()?)?;
        let layers = r.u8()? as usize;
        let dim = r.u16()? as usize;
        if dim != EXP_DIM || layers != EXP_LAYERS {
            return Err(format!(
                "unsupported overlay architecture dim={dim} layers={layers} (expected {EXP_DIM}x{EXP_LAYERS})"
            ));
        }
        let max_log = r.f32()?;
        let f0_log_ref = r.f32()?;
        let default_strength = r.f32()?.clamp(0.0, 1.0);

        // in_proj.weight stored row-wise as [dim, IN_CH * 3]
        let in_raw = r.mat_q8(dim, IN_CH * 3)?;
        let mut in_proj_taps = [
            vec![0.0f32; dim * IN_CH],
            vec![0.0f32; dim * IN_CH],
            vec![0.0f32; dim * IN_CH],
        ];
        for o in 0..dim {
            for c in 0..IN_CH {
                for tap in 0..3 {
                    in_proj_taps[tap][o * IN_CH + c] = in_raw[(o * IN_CH + c) * 3 + tap];
                }
            }
        }
        let in_proj_b = r.vec_f32(dim)?;
        let norm0_w = r.vec_f32(dim)?;
        let norm0_b = r.vec_f32(dim)?;

        let mut blocks = Vec::with_capacity(layers);
        for _ in 0..layers {
            blocks.push(ConvBlock {
                dw_w: r.vec_f32(dim * 3)?,
                dw_b: r.vec_f32(dim)?,
                norm_w: r.vec_f32(dim)?,
                norm_b: r.vec_f32(dim)?,
                pw1_w: r.mat_q8(EXP_MLP, dim)?,
                pw1_b: r.vec_f32(EXP_MLP)?,
                pw2_w: r.mat_q8(dim, EXP_MLP)?,
                pw2_b: r.vec_f32(dim)?,
                gamma: r.vec_f32(dim)?,
            });
        }
        let norm1_w = r.vec_f32(dim)?;
        let norm1_b = r.vec_f32(dim)?;
        let head_w = r.mat_q8(N_BARK, dim)?;
        let head_b = r.vec_f32(N_BARK)?;

        Ok(VoiceOverlay {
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

/// Applies the overlay in-place to 24 kHz mono `samples`, using pitch & voicing from `frames`.
pub fn apply(overlay: &VoiceOverlay, samples: &mut [f32], frames: &[Frame], strength_override: Option<f32>) {
    if samples.len() < 120 || frames.is_empty() {
        return;
    }
    let strength = strength_override.unwrap_or(overlay.default_strength).clamp(0.0, 1.0);
    if strength <= 1e-4 {
        return;
    }

    let rms_in = (samples.iter().map(|&v| v * v).sum::<f32>() / samples.len() as f32 + 1e-9).sqrt();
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
    let mut sig = Vec::with_capacity(l_pad + N_FFT);
    let reflect_idx = |idx: isize, len: usize| -> usize {
        if len <= 1 {
            return 0;
        }
        let mut p = idx;
        let span = (len as isize) - 1;
        while p < 0 || p > span {
            if p < 0 {
                p = -p;
            }
            if p > span {
                p = 2 * span - p;
            }
        }
        p as usize
    };
    let sample_padded = |i: usize| -> f32 { if i < orig_len { samples[i] } else { 0.0 } };
    for i in 0..HALF_FFT {
        let ri = reflect_idx((HALF_FFT - i) as isize, l_pad);
        sig.push(sample_padded(ri));
    }
    for i in 0..l_pad {
        sig.push(sample_padded(i));
    }
    for i in 0..HALF_FFT {
        let ri = reflect_idx((l_pad as isize) - 2 - (i as isize), l_pad);
        sig.push(sample_padded(ri));
    }

    // 2. STFT analysis -> complex spectrum `[n_stft, 257]` + 200 Hz Bark+F0+voicing features `[t_f, 50]`
    let mut spec_re = vec![0.0f32; n_stft * N_BINS];
    let mut spec_im = vec![0.0f32; n_stft * N_BINS];
    let mut feats = vec![0.0f32; t_f * IN_CH];
    let mut re = [0.0f32; N_FFT];
    let mut im = [0.0f32; N_FFT];

    for t in 0..n_stft {
        let off = t * HOP;
        for i in 0..N_FFT {
            re[i] = sig[off + i] * dsp.win[i];
            im[i] = 0.0;
        }
        fft_512(dsp, &mut re, &mut im);
        let base = t * N_BINS;
        spec_re[base..base + N_BINS].copy_from_slice(&re[..N_BINS]);
        spec_im[base..base + N_BINS].copy_from_slice(&im[..N_BINS]);

        if t < t_f {
            let f_base = t * IN_CH;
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
        }
    }

    // 3. ConvNeXt 1D forward pass at 200 Hz
    let dim = overlay.dim;
    let mut h = vec![0.0f32; t_f * dim];
    let mut tmp_dim = vec![0.0f32; dim];
    for t in 0..t_f {
        let dst = &mut h[t * dim..(t + 1) * dim];
        dst.copy_from_slice(&overlay.in_proj_b);
        for tap in 0..3isize {
            let ti = t as isize + tap - 1;
            if ti < 0 || ti >= t_f as isize {
                continue;
            }
            let x_slice = &feats[ti as usize * IN_CH..(ti as usize + 1) * IN_CH];
            let w_tap = &overlay.in_proj_taps[tap as usize];
            for o in 0..dim {
                let row = &w_tap[o * IN_CH..(o + 1) * IN_CH];
                let mut acc0 = 0.0f32;
                let mut acc1 = 0.0f32;
                let mut c = 0usize;
                while c + 2 <= IN_CH {
                    acc0 += row[c] * x_slice[c];
                    acc1 += row[c + 1] * x_slice[c + 1];
                    c += 2;
                }
                while c < IN_CH {
                    acc0 += row[c] * x_slice[c];
                    c += 1;
                }
                dst[o] += acc0 + acc1;
            }
        }
        layer_norm(dst, &overlay.norm0_w, &overlay.norm0_b);
    }

    let mut next_h = vec![0.0f32; t_f * dim];
    let mut mid = vec![0.0f32; EXP_MLP];
    for blk in &overlay.blocks {
        for t in 0..t_f {
            // Depthwise k=3, pad=1
            for c in 0..dim {
                let mut v = blk.dw_b[c];
                let wb = c * 3;
                if t > 0 {
                    v += h[(t - 1) * dim + c] * blk.dw_w[wb];
                }
                v += h[t * dim + c] * blk.dw_w[wb + 1];
                if t + 1 < t_f {
                    v += h[(t + 1) * dim + c] * blk.dw_w[wb + 2];
                }
                tmp_dim[c] = v;
            }
            layer_norm(&mut tmp_dim, &blk.norm_w, &blk.norm_b);
            matvec(&blk.pw1_w, &blk.pw1_b, &tmp_dim, &mut mid);
            for v in &mut mid {
                *v = gelu_f32(*v);
            }
            let res_in = &h[t * dim..(t + 1) * dim];
            let dst = &mut next_h[t * dim..(t + 1) * dim];
            matvec(&blk.pw2_w, &blk.pw2_b, &mid, dst);
            for c in 0..dim {
                dst[c] = res_in[c] + dst[c] * blk.gamma[c];
            }
        }
        std::mem::swap(&mut h, &mut next_h);
    }

    let mut env = vec![0.0f32; n_stft * N_BARK];
    let mut env_row = [0.0f32; N_BARK];
    for t in 0..t_f {
        let frame_h = &mut h[t * dim..(t + 1) * dim];
        layer_norm(frame_h, &overlay.norm1_w, &overlay.norm1_b);
        matvec(&overlay.head_w, &overlay.head_b, frame_h, &mut env_row);
        let dst = &mut env[t * N_BARK..(t + 1) * N_BARK];
        for j in 0..N_BARK {
            dst[j] = overlay.max_log * env_row[j].tanh() * strength;
        }
    }
    // Replicate final frame onto trailing STFT frame T_f
    let (head_env, tail_env) = env.split_at_mut(t_f * N_BARK);
    tail_env.copy_from_slice(&head_env[(t_f - 1) * N_BARK..]);

    // 4. Spectral Bark shaping + iSTFT overlap-add
    let total_ola = (n_stft - 1) * HOP + N_FFT;
    let mut ola_num = vec![0.0f32; total_ola];
    let mut ola_den = vec![0.0f32; total_ola];
    let inv_nfft = 1.0 / (N_FFT as f32);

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
        im[0] = 0.0;
        im[N_BINS - 1] = 0.0;
        for b in 1..HALF_FFT {
            re[N_FFT - b] = re[b];
            im[N_FFT - b] = -im[b];
        }
        fft_512(dsp, &mut re, &mut im);

        let ob = t * HOP;
        for i in 0..N_FFT {
            let w = dsp.win[i];
            let s = re[i] * inv_nfft;
            ola_num[ob + i] += s * w;
            ola_den[ob + i] += w * w;
        }
    }

    // 5. Crop back to original sample span + gentle RMS normalization
    let mut sum2 = 0.0f32;
    for i in 0..orig_len {
        let den = ola_den[HALF_FFT + i].max(1e-11);
        let v = ola_num[HALF_FFT + i] / den;
        samples[i] = v;
        sum2 += v * v;
    }
    let rms_out = (sum2 / orig_len as f32 + 1e-9).sqrt();
    if rms_out > 1e-5 {
        let scale = rms_in / rms_out;
        for s in samples.iter_mut() {
            *s = (*s * scale).clamp(-0.98, 0.98);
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
    fn test_load_and_apply_overlays() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        for (file, cfg, expected_gender) in [
            ("overlays/male.ttso", VoiceConfig::male(), OverlayGender::Male),
            ("overlays/female.ttso", VoiceConfig::female(), OverlayGender::Female),
        ] {
            let bytes = std::fs::read(root.join(file)).expect("overlay file missing");
            let ov = VoiceOverlay::from_bytes(&bytes).expect("parse ttso");
            assert_eq!(ov.gender, expected_gender);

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
