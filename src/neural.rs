//! Pure-Rust, zero-dependency neural voice overlay runtime (`TTSN` versions 1–4).
//!
//! Combines a compact multi-speaker `FastPitch-ConvNeXt` phoneme-to-Mel acoustic model
//! (with smooth intra-phone pitch/energy glides and 4-layer PostNet), a quantized
//! `Vocos-24kHz` ConvNeXt + 1024-pt iSTFT neural vocoder, and an embedded voice-matched
//! neural vocal sound bank (laughter, chuckles, giggles, sighs, gasps, coughs, reactions).
//!
//! Runs 100% client-side on CPU (including `wasm32` with `simd128` acceleration)
//! using cache-friendly L1 row unpacking and 4-frame batched matrix multiplication.

use crate::config::{Gender, VoiceConfig};
use crate::frames::{Frame, FRAME_MS};
use crate::phone::Ph;
use crate::plan::Plan;
use crate::render::SAMPLES_PER_FRAME;
use crate::tables;
use crate::vocal::{self, VocalSound};
use crate::{word_timings, Speech};
use std::f32::consts::PI;

pub(crate) mod delivery;
mod flow;
mod packed;
mod prosody;
mod tract;
#[cfg(all(target_arch = "wasm32", not(feature = "compact-player")))]
pub(crate) mod webgpu;
#[cfg(feature = "dev-hooks")]
mod training;

const MAGIC: &[u8; 4] = b"TTSN";
const VERSION: u32 = 4;
const HOP: usize = 256;
const N_FFT: usize = 1024;
const N_BINS: usize = N_FFT / 2 + 1; // 513

// ---------------- Binary Reader & Dequantization ----------------

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
    version: u32,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0, version: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).ok_or("neural overlay overflow")?;
        if end > self.data.len() {
            return Err("unexpected end of neural voice overlay".to_string());
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn f32(&mut self) -> Result<f32, String> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn vec_f32(&mut self, n: usize) -> Result<Vec<f32>, String> {
        let b = self.take(n * 4)?;
        let mut out = Vec::with_capacity(n);
        for c in b.chunks_exact(4) {
            out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        Ok(out)
    }

    fn vec_u16(&mut self, n: usize) -> Result<Vec<u16>, String> {
        let b = self.take(n * 2)?;
        let mut out = Vec::with_capacity(n);
        for c in b.chunks_exact(2) {
            out.push(u16::from_le_bytes([c[0], c[1]]));
        }
        Ok(out)
    }

    fn floats(&mut self, n: usize) -> Result<Vec<f32>, String> {
        if self.version < 3 {
            return self.vec_f32(n);
        }
        Ok(self
            .take(n * 2)?
            .chunks_exact(2)
            .map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]])))
            .collect())
    }

    fn codes(&mut self, n: usize) -> Result<Vec<u8>, String> {
        if self.version >= 3 {
            self.decode(n, 256)
        } else {
            Ok(self.take(n)?.to_vec())
        }
    }

    fn read_1d(&mut self, expected: usize) -> Result<Vec<f32>, String> {
        let tag = self.u8()?;
        let rows = self.u32()? as usize;
        let cols = self.u32()? as usize;
        if tag != 0 || rows != 1 || cols != expected {
            return Err(format!("expected float[1,{expected}], got tag={tag} [{rows},{cols}]"));
        }
        self.floats(expected)
    }

    fn read_mat(&mut self, exp_rows: usize, exp_cols: usize) -> Result<WeightMat, String> {
        let tag = self.u8()?;
        let rows = self.u32()? as usize;
        let cols = self.u32()? as usize;
        if rows != exp_rows || cols != exp_cols {
            return Err(format!("weight shape mismatch: expected [{exp_rows},{exp_cols}], got [{rows},{cols}]"));
        }
        match tag {
            0 => Ok(WeightMat::F32 {
                rows,
                cols,
                data: self.floats(rows * cols)?,
            }),
            1 => {
                let scales = self.vec_f32(rows)?;
                let data = self.codes(rows * cols)?;
                Ok(WeightMat::Int8 { rows, cols, scales, data })
            }
            2 => {
                if !cols.is_multiple_of(32) {
                    return Err(format!("INT4_g32 cols={cols} not divisible by 32"));
                }
                let groups_per_row = cols / 32;
                let n_groups = rows * groups_per_row;
                let scales = if self.version >= 3 {
                    GroupScales::Indexed {
                        table: self.floats(256)?,
                        indices: self.scale_indices(n_groups)?,
                    }
                } else {
                    GroupScales::Half(self.vec_u16(n_groups)?)
                };
                let data = self.codes(n_groups * 16)?;
                Ok(WeightMat::Int4G32 {
                    rows,
                    cols,
                    groups_per_row,
                    scales,
                    data,
                })
            }
            _ => Err(format!("unsupported tensor tag {tag}")),
        }
    }
}

/// IEEE-754 binary16 -> binary32 decoder (zero external crates).
#[inline]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    let f_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(f_bits)
}

enum GroupScales {
    Half(Vec<u16>),
    Indexed { table: Vec<f32>, indices: Vec<u8> },
}

enum WeightMat {
    F32 {
        rows: usize,
        cols: usize,
        data: Vec<f32>,
    },
    Int8 {
        rows: usize,
        cols: usize,
        scales: Vec<f32>,
        data: Vec<u8>,
    },
    Int4G32 {
        rows: usize,
        cols: usize,
        groups_per_row: usize,
        scales: GroupScales,
        data: Vec<u8>,
    },
}

impl WeightMat {
    #[inline]
    fn rows(&self) -> usize {
        match self {
            Self::F32 { rows, .. } | Self::Int8 { rows, .. } | Self::Int4G32 { rows, .. } => *rows,
        }
    }

    #[inline]
    fn cols(&self) -> usize {
        match self {
            Self::F32 { cols, .. } | Self::Int8 { cols, .. } | Self::Int4G32 { cols, .. } => *cols,
        }
    }

    #[inline]
    fn unpack_row(&self, r: usize, dst: &mut [f32]) {
        match self {
            Self::F32 { cols, data, .. } => {
                let off = r * *cols;
                dst[..*cols].copy_from_slice(&data[off..off + *cols]);
            }
            Self::Int8 { cols, scales, data, .. } => {
                let s = scales[r];
                let row = &data[r * *cols..(r + 1) * *cols];
                for (d, &q) in dst[..*cols].iter_mut().zip(row.iter()) {
                    *d = (q as i8 as f32) * s;
                }
            }
            Self::Int4G32 {
                groups_per_row,
                scales,
                data,
                ..
            } => {
                let g0 = r * *groups_per_row;
                for g in 0..*groups_per_row {
                    let s = match scales {
                        GroupScales::Half(values) => f16_to_f32(values[g0 + g]),
                        GroupScales::Indexed { table, indices } => table[indices[g0 + g] as usize],
                    };
                    let bytes = &data[(g0 + g) * 16..(g0 + g + 1) * 16];
                    let out = &mut dst[g * 32..(g + 1) * 32];
                    for i in 0..16 {
                        let b = bytes[i];
                        out[2 * i] = (((b & 0x0F) as i32) - 8) as f32 * s;
                        out[2 * i + 1] = (((b >> 4) as i32) - 8) as f32 * s;
                    }
                }
            }
        }
    }

    fn unpack_all(&self) -> Vec<f32> {
        let (rows, cols) = (self.rows(), self.cols());
        let mut out = vec![0.0f32; rows * cols];
        for r in 0..rows {
            self.unpack_row(r, &mut out[r * cols..(r + 1) * cols]);
        }
        out
    }
}

// ---------------- SIMD dot products and batched pointwise / temporal convolution ----------------

// Use the same four-lane summation on the major SIMD targets, without requiring
// aligned input or target-specific memory accesses.
#[inline(always)]
fn accumulate(sum: [f32; 4], a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    use core::arch::aarch64::{float32x4_t as V, vaddq_f32 as add, vmulq_f32 as mul};
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    use core::arch::wasm32::{f32x4_add as add, f32x4_mul as mul, v128 as V};
    #[cfg(all(target_arch = "x86_64", target_feature = "sse"))]
    use core::arch::x86_64::{__m128 as V, _mm_add_ps as add, _mm_mul_ps as mul};
    #[cfg(any(
        all(target_arch = "wasm32", target_feature = "simd128"),
        all(target_arch = "x86_64", target_feature = "sse"),
        all(target_arch = "aarch64", target_feature = "neon")
    ))]
    // SAFETY: these 128-bit SIMD types and [f32; 4] accept all bit patterns.
    // The target features above guarantee support for the selected instructions.
    unsafe {
        use std::mem::transmute;
        let vector = |x| transmute::<[f32; 4], V>(x);
        transmute::<V, [f32; 4]>(add(vector(sum), mul(vector(a), vector(b))))
    }
    #[cfg(not(any(
        all(target_arch = "wasm32", target_feature = "simd128"),
        all(target_arch = "x86_64", target_feature = "sse"),
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    std::array::from_fn(|i| sum[i] + a[i] * b[i])
}

#[inline]
fn dot1_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut sum = [0.0f32; 4];
    let (a, ta) = a.as_chunks::<4>();
    let (b, tb) = b.as_chunks::<4>();
    for (u, v) in a.iter().zip(b) {
        sum = accumulate(sum, *u, *v);
    }
    let mut s = sum[0] + sum[1] + sum[2] + sum[3];
    for (&u, &v) in ta.iter().zip(tb) {
        s += u * v;
    }
    s
}

// Two output channels share four consecutive input frames. Eight independent
// accumulators fit in SIMD registers, while weights stay in the row scratch.
const TILE_ROWS: usize = 2;

#[inline]
pub(crate) fn dot_tile(w: &[f32], x: &[f32], c: usize, stride: usize) -> [[f32; 4]; TILE_ROWS] {
    let mut acc = [[[0.0f32; 4]; 4]; TILE_ROWS];
    let input: [&[[f32; 4]]; 4] = std::array::from_fn(|i| x[i * c..(i + 1) * c].as_chunks::<4>().0);
    let rows: [&[[f32; 4]]; TILE_ROWS] =
        std::array::from_fn(|i| w[i * stride..i * stride + c].as_chunks::<4>().0);
    for i in 0..c / 4 {
        for j in 0..TILE_ROWS {
            let vw = rows[j][i];
            for k in 0..4 {
                let vx = input[k][i];
                acc[j][k] = accumulate(acc[j][k], vw, vx);
            }
        }
    }
    let mut out = acc.map(|row| row.map(|v| v[0] + v[1] + v[2] + v[3]));
    for i in c / 4 * 4..c {
        for j in 0..TILE_ROWS {
            for k in 0..4 {
                out[j][k] += w[j * stride + i] * x[k * c + i];
            }
        }
    }
    out
}

#[inline]
fn erf_f32(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0f32 } else { 1.0f32 };
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * z);
    let y = 1.0
        - (((((1.0614054 * t - 1.453152) * t) + 1.4214137) * t - 0.28449674) * t + 0.2548296)
            * t
            * (-z * z).exp();
    sign * y
}

#[inline]
fn gelu_exact(x: f32) -> f32 {
    0.5 * x * (1.0 + erf_f32(x * std::f32::consts::FRAC_1_SQRT_2))
}

// A linear projection is a one-tap convolution. For longer kernels, keep tap
// order and trim each tap to its overlap with the input (implicit zero padding).
fn linear_conv(
    w: &WeightMat,
    bias: &[f32],
    kernel: usize,
    x: &[f32],
    t_len: usize,
    out: &mut [f32],
    row_buf: &mut Vec<f32>,
) {
    let out_dim = w.rows();
    let stride = w.cols();
    let c = stride / kernel;
    if row_buf.len() < TILE_ROWS * stride {
        row_buf.resize(TILE_ROWS * stride, 0.0);
    }
    for dst in out[..t_len * out_dim].chunks_exact_mut(out_dim) {
        dst.copy_from_slice(bias);
    }
    for o in (0..out_dim).step_by(TILE_ROWS) {
        let n = (out_dim - o).min(TILE_ROWS);
        for j in 0..n {
            w.unpack_row(o + j, &mut row_buf[j * stride..(j + 1) * stride]);
        }
        for tap in 0..kernel {
            let offset = tap * c;
            let x0 = tap.saturating_sub(kernel / 2);
            let y0 = (kernel / 2).saturating_sub(tap);
            let limit = t_len.saturating_sub(x0 + y0);
            let mut t = 0;
            if n == TILE_ROWS {
                while t + 4 <= limit {
                    let tile = dot_tile(&row_buf[offset..], &x[(t + x0) * c..], c, stride);
                    for u in 0..4 {
                        for j in 0..TILE_ROWS {
                            out[(t + y0 + u) * out_dim + o + j] += tile[j][u];
                        }
                    }
                    t += 4;
                }
            }
            // Also handles odd output counts and sequences shorter than a tile.
            while t < limit {
                let xt = &x[(t + x0) * c..(t + x0 + 1) * c];
                for j in 0..n {
                    let start = j * stride + offset;
                    out[(t + y0) * out_dim + o + j] += dot1_f32(&row_buf[start..start + c], xt);
                }
                t += 1;
            }
        }
    }
}

#[test]
fn batched_projection_matches_scalar_with_padding_and_tails() {
    let mut scratch = Vec::new();
    for (frames, channels, taps) in [(9, 7, 1), (12, 8, 5), (2, 3, 7)] {
        let cols = channels * taps;
        let rows = 3;
        let data: Vec<f32> = (0..rows * cols).map(|i| (i % 13) as f32 - 6.0).collect();
        let x: Vec<f32> = (0..frames * channels)
            .map(|i| (i % 11) as f32 - 5.0)
            .collect();
        let bias = [3.0, -2.0, 1.0];
        let mut out = vec![f32::NAN; frames * rows];
        let mut expected = bias.repeat(frames);
        for t in 0..frames {
            for k in 0..taps {
                let ti = (t + k).wrapping_sub(taps / 2);
                if ti < frames {
                    for o in 0..rows {
                        for c in 0..channels {
                            expected[t * rows + o] +=
                                data[o * cols + k * channels + c] * x[ti * channels + c];
                        }
                    }
                }
            }
        }
        let w = WeightMat::F32 { rows, cols, data };
        linear_conv(&w, &bias, taps, &x, frames, &mut out, &mut scratch);
        assert_eq!(out, expected);
    }
}

struct LinearLayer {
    w: WeightMat,
    b: Vec<f32>,
}

impl LinearLayer {
    fn read(r: &mut Reader, out_dim: usize, in_dim: usize) -> Result<Self, String> {
        let w = r.read_mat(out_dim, in_dim)?;
        let b = r.read_1d(out_dim)?;
        Ok(Self { w, b })
    }

    fn forward(&self, x: &[f32], t_len: usize, out: &mut [f32], row_buf: &mut Vec<f32>) {
        linear_conv(&self.w, &self.b, 1, x, t_len, out, row_buf);
    }

    fn forward_gelu(&self, x: &[f32], t_len: usize, out: &mut [f32], row_buf: &mut Vec<f32>) {
        self.forward(x, t_len, out, row_buf);
        for v in out[..t_len * self.w.rows()].iter_mut() {
            *v = gelu_exact(*v);
        }
    }
}

struct LayerNorm {
    w: Vec<f32>,
    b: Vec<f32>,
}

impl LayerNorm {
    fn read(r: &mut Reader, dim: usize) -> Result<Self, String> {
        let w = r.read_1d(dim)?;
        let b = r.read_1d(dim)?;
        Ok(Self { w, b })
    }

    fn forward_inplace(&self, x: &mut [f32], t_len: usize) {
        let c = self.w.len();
        let inv_c = 1.0 / c as f32;
        for t in 0..t_len {
            let row = &mut x[t * c..(t + 1) * c];
            let mut mean = 0.0f32;
            for &v in row.iter() {
                mean += v;
            }
            mean *= inv_c;
            let mut var = 0.0f32;
            for &v in row.iter() {
                let d = v - mean;
                var += d * d;
            }
            let inv_std = 1.0 / (var * inv_c + 1e-6).sqrt();
            for i in 0..c {
                row[i] = (row[i] - mean) * inv_std * self.w[i] + self.b[i];
            }
        }
    }

    fn forward_copy(&self, x: &[f32], t_len: usize, out: &mut [f32]) {
        let n = t_len * self.w.len();
        out[..n].copy_from_slice(&x[..n]);
        self.forward_inplace(&mut out[..n], t_len);
    }
}

struct Conv1dLayer {
    w: WeightMat,
    b: Vec<f32>,
    out_ch: usize,
    k: usize,
}

impl Conv1dLayer {
    fn read(r: &mut Reader, out_ch: usize, in_ch: usize, k: usize) -> Result<Self, String> {
        let w = r.read_mat(out_ch, in_ch * k)?;
        let b = r.read_1d(out_ch)?;
        Ok(Self { w, b, out_ch, k })
    }

    fn forward(&self, x: &[f32], t_len: usize, out: &mut [f32], row_buf: &mut Vec<f32>) {
        linear_conv(&self.w, &self.b, self.k, x, t_len, out, row_buf);
    }
}

struct DwConv1d {
    w: Vec<f32>,
    b: Vec<f32>,
    c: usize,
    k: usize,
}

impl DwConv1d {
    fn read(r: &mut Reader, c: usize, k: usize) -> Result<Self, String> {
        let wm = r.read_mat(k, c)?;
        let b = r.read_1d(c)?;
        Ok(Self {
            w: wm.unpack_all(),
            b,
            c,
            k,
        })
    }

    fn forward(&self, x: &[f32], t_len: usize, out: &mut [f32]) {
        let pad = (self.k / 2) as isize;
        let c = self.c;
        for t in 0..t_len {
            let dst = &mut out[t * c..(t + 1) * c];
            dst.copy_from_slice(&self.b);
            for ki in 0..self.k {
                let ti = t as isize + ki as isize - pad;
                if ti >= 0 && (ti as usize) < t_len {
                    let wk = &self.w[ki * c..(ki + 1) * c];
                    let xt = &x[ti as usize * c..(ti as usize + 1) * c];
                    for i in 0..c {
                        dst[i] += wk[i] * xt[i];
                    }
                }
            }
        }
    }
}

struct ConvNeXtBlock {
    dw: DwConv1d,
    norm: LayerNorm,
    pw1: LinearLayer,
    pw2: LinearLayer,
    gamma: Vec<f32>,
}

impl ConvNeXtBlock {
    fn read(r: &mut Reader, dim: usize, mlp: usize, k: usize) -> Result<Self, String> {
        let dw = DwConv1d::read(r, dim, k)?;
        let norm = LayerNorm::read(r, dim)?;
        let pw1 = LinearLayer::read(r, mlp, dim)?;
        let pw2 = LinearLayer::read(r, dim, mlp)?;
        let gamma = r.read_1d(dim)?;
        Ok(Self { dw, norm, pw1, pw2, gamma })
    }

    fn forward_inplace(
        &self,
        x: &mut [f32],
        t_len: usize,
        buf_a: &mut Vec<f32>,
        buf_b: &mut Vec<f32>,
        row_buf: &mut Vec<f32>,
    ) {
        let dim = self.gamma.len();
        let mlp = self.pw1.w.rows();
        if buf_a.len() < t_len * dim {
            buf_a.resize(t_len * dim, 0.0);
        }
        if buf_b.len() < t_len * mlp {
            buf_b.resize(t_len * mlp, 0.0);
        }
        self.dw.forward(x, t_len, &mut buf_a[..t_len * dim]);
        self.norm.forward_inplace(&mut buf_a[..t_len * dim], t_len);
        self.pw1.forward_gelu(&buf_a[..t_len * dim], t_len, &mut buf_b[..t_len * mlp], row_buf);
        self.pw2.forward(&buf_b[..t_len * mlp], t_len, &mut buf_a[..t_len * dim], row_buf);
        for t in 0..t_len {
            let xr = &mut x[t * dim..(t + 1) * dim];
            let hr = &buf_a[t * dim..(t + 1) * dim];
            for i in 0..dim {
                xr[i] += hr[i] * self.gamma[i];
            }
        }
    }
}

struct SelfAttnBlock {
    norm: LayerNorm,
    qkv: LinearLayer,
    proj: LinearLayer,
    gamma: Vec<f32>,
    heads: usize,
}

impl SelfAttnBlock {
    fn read(r: &mut Reader, dim: usize, heads: usize) -> Result<Self, String> {
        let norm = LayerNorm::read(r, dim)?;
        let qkv = LinearLayer::read(r, dim * 3, dim)?;
        let proj = LinearLayer::read(r, dim, dim)?;
        let gamma = r.read_1d(dim)?;
        Ok(Self { norm, qkv, proj, gamma, heads })
    }

    fn forward_inplace(&self, x: &mut [f32], n_len: usize, row_buf: &mut Vec<f32>) {
        let dim = self.gamma.len();
        let hd = dim / self.heads;
        let scale = (hd as f32).powf(-0.5);
        let mut h = vec![0.0f32; n_len * dim];
        self.norm.forward_copy(x, n_len, &mut h);
        let mut qkv = vec![0.0f32; n_len * dim * 3];
        self.qkv.forward(&h, n_len, &mut qkv, row_buf);

        let mut ctx = vec![0.0f32; n_len * dim];
        let mut scores = vec![0.0f32; n_len];
        for hd_i in 0..self.heads {
            let h_off = hd_i * hd;
            for i in 0..n_len {
                let q = &qkv[i * 3 * dim + h_off..i * 3 * dim + h_off + hd];
                let mut mx = f32::NEG_INFINITY;
                for j in 0..n_len {
                    let k = &qkv[j * 3 * dim + dim + h_off..j * 3 * dim + dim + h_off + hd];
                    let s = dot1_f32(q, k) * scale;
                    scores[j] = s;
                    if s > mx {
                        mx = s;
                    }
                }
                let mut denom = 0.0f32;
                for j in 0..n_len {
                    let e = (scores[j] - mx).exp();
                    scores[j] = e;
                    denom += e;
                }
                let inv_d = 1.0 / denom.max(1e-12);
                let out_i = &mut ctx[i * dim + h_off..i * dim + h_off + hd];
                for j in 0..n_len {
                    let w = scores[j] * inv_d;
                    let v = &qkv[j * 3 * dim + 2 * dim + h_off..j * 3 * dim + 2 * dim + h_off + hd];
                    for d in 0..hd {
                        out_i[d] += w * v[d];
                    }
                }
            }
        }
        self.proj.forward(&ctx, n_len, &mut h, row_buf);
        for i in 0..n_len {
            let xr = &mut x[i * dim..(i + 1) * dim];
            let hr = &h[i * dim..(i + 1) * dim];
            for c in 0..dim {
                xr[c] += hr[c] * self.gamma[c];
            }
        }
    }
}

struct VarPredictor {
    c1: Conv1dLayer,
    n1: LayerNorm,
    c2: Conv1dLayer,
    n2: LayerNorm,
    out: LinearLayer,
    #[cfg(feature = "dev-hooks")]
    head_offset: usize,
}

impl VarPredictor {
    fn read(r: &mut Reader, dim: usize, out_ch: usize) -> Result<Self, String> {
        let c1 = Conv1dLayer::read(r, dim, dim, 3)?;
        let n1 = LayerNorm::read(r, dim)?;
        let c2 = Conv1dLayer::read(r, dim, dim, 3)?;
        let n2 = LayerNorm::read(r, dim)?;
        #[cfg(feature = "dev-hooks")]
        let head_offset = r.pos;
        let out = LinearLayer::read(r, out_ch, dim)?;
        Ok(Self {
            c1, n1, c2, n2, out,
            #[cfg(feature = "dev-hooks")]
            head_offset,
        })
    }

    fn forward(&self, x: &[f32], tokens: &[TokMeta], row_buf: &mut Vec<f32>, head: flow::Head, strength: f32) -> Vec<f32> {
        let n_len = tokens.len();
        let dim = self.c1.out_ch;
        let out_ch = self.out.w.rows();
        let mut h1 = vec![0.0f32; n_len * dim];
        let mut h2 = vec![0.0f32; n_len * dim];
        self.c1.forward(x, n_len, &mut h1, row_buf);
        self.n1.forward_inplace(&mut h1, n_len);
        for v in h1.iter_mut() {
            *v = gelu_exact(*v);
        }
        self.c2.forward(&h1, n_len, &mut h2, row_buf);
        self.n2.forward_inplace(&mut h2, n_len);
        for v in h2.iter_mut() {
            *v = gelu_exact(*v);
        }
        let mut y = vec![0.0f32; n_len * out_ch];
        self.out.forward(&h2, n_len, &mut y, row_buf);
        head.adapt(strength, tokens, &h2, &mut y);
        #[cfg(feature = "dev-hooks")]
        training::hidden(self.head_offset, &h2);
        y
    }
}

// ---------------- 1024-pt Radix-2 IFFT & Center-Padded Hann iSTFT ----------------

fn fft_radix2_inplace(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let ang = -2.0 * PI / len as f32;
        let wlen_r = ang.cos();
        let wlen_i = ang.sin();
        let mut i = 0;
        while i < n {
            let mut wr = 1.0f32;
            let mut wi = 0.0f32;
            for k in 0..half {
                let u_r = re[i + k];
                let u_i = im[i + k];
                let v_r = re[i + k + half] * wr - im[i + k + half] * wi;
                let v_i = re[i + k + half] * wi + im[i + k + half] * wr;
                re[i + k] = u_r + v_r;
                im[i + k] = u_i + v_i;
                re[i + k + half] = u_r - v_r;
                im[i + k + half] = u_i - v_i;
                let next_wr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = next_wr;
            }
            i += len;
        }
        len <<= 1;
    }
}

fn istft_1024_center(spec_out: &[f32], t_len: usize) -> Vec<f32> {
    if t_len < 2 {
        return Vec::new();
    }
    let mut win = [0.0f32; N_FFT];
    for (i, w) in win.iter_mut().enumerate() {
        *w = 0.5 * (1.0 - (2.0 * PI * i as f32 / N_FFT as f32).cos());
    }
    let full_len = (t_len - 1) * HOP + N_FFT;
    let mut y = vec![0.0f32; full_len];
    let mut env = vec![0.0f32; full_len];
    let mut re = [0.0f32; N_FFT];
    let mut im = [0.0f32; N_FFT];
    let inv_n = 1.0 / N_FFT as f32;

    for t in 0..t_len {
        let row = &spec_out[t * (2 * N_BINS)..(t + 1) * (2 * N_BINS)];
        for k in 0..N_BINS {
            let mag = row[k].clamp(-12.0, 4.60517).exp().min(100.0);
            let p = row[N_BINS + k];
            let sr = mag * p.cos();
            let si = mag * p.sin();
            re[k] = sr;
            im[k] = -si;
            if k > 0 && k < N_BINS - 1 {
                re[N_FFT - k] = sr;
                im[N_FFT - k] = si;
            }
        }
        im[0] = 0.0;
        im[N_BINS - 1] = 0.0;

        fft_radix2_inplace(&mut re, &mut im);

        let base = t * HOP;
        for i in 0..N_FFT {
            let w = win[i];
            y[base + i] += re[i] * inv_n * w;
            env[base + i] += w * w;
        }
    }

    let pad = N_FFT / 2;
    let out_len = full_len.saturating_sub(2 * pad);
    // Remove the center padding while normalizing, reusing the overlap-add buffer.
    for i in 0..out_len {
        let e = env[pad + i];
        y[i] = if e > 1e-8 { y[pad + i] / e } else { 0.0 };
    }
    y.truncate(out_len);
    y
}

// ---------------- Embedded Compact Neural Vocal Sound Blueprint ----------------

struct NeuralSound {
    id: String,
    gender: u8, // 0 = male, 1 = female
    n_frames: usize,
    mel_min: f32,
    mel_scale: f32,
    data: Vec<u8>, // [n_frames * 100]
}

struct TokMeta {
    feats: [usize; 5],
    ph: Ph,
    word_idx: i32,
    clause_idx: i32,
    stress: u8,
    focus: bool,
    punc: char,
}

#[derive(Clone, Copy)]
struct MelFrameMeta {
    ph: Ph,
    word_idx: i32,
    clause_idx: i32,
    stress: u8,
    u: f32,
    f0_hz: f32,
    voicing: f32,
}

fn smoothstep64(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn silent_rest_frame(t_sec: f64, base_f0: f64) -> Frame {
    let s = &tables::SPEC_SIL;
    Frame {
        t_sec,
        clause_idx: -1,
        micro_f0: 0.0,
        source_pitch_offset_hz: 0.,
        f0: base_f0,
        f1: s.f1,
        f2: s.f2,
        f3: s.f3,
        b1: s.b1,
        b2: s.b2,
        b3: s.b3,
        av: 0.0,
        ah: 0.0,
        af: 0.0,
        avb: 0.0,
        nasal: 0.0,
        oral_seal: 0.0,
        fnz: s.fnz,
        lax: 0.0,
        creak: 0.0,
        fric_f1: s.fric_f1,
        fric_b1: s.fric_b1,
        fric_f2: s.fric_f2,
        fric_b2: s.fric_b2,
        fric_g1: 0.0,
        fric_g2: 0.0,
        fric_hp: 0.0,
        fric_lp: 0.0,
        tone_hz: 1500.0,
        tone: 0.0,
        is_closure: true,
        is_burst: false,
        stress: 0,
        jaw: 0.04,
        t_h: 0.45,
        t_f: 0.50,
        t_tip: 0.15,
        lip_r: 0.04,
        lip_s: 0.0,
        lip_c: 0.62,
        velum: 0.0,
        phone: Ph::SIL,
        word: -1,
        rms: 0.0,
    }
}

fn smooth_articulation_zerophase(frames: &mut [Frame], a_mouth: f64) {
    let n = frames.len();
    if n < 2 {
        return;
    }
    let a_tip = (a_mouth * 1.35).min(0.65);
    let a_lipc = (a_mouth * 1.45).min(0.70);
    for i in 1..n {
        let (head, tail) = frames.split_at_mut(i);
        let p = &head[i - 1];
        let c = &mut tail[0];
        c.jaw = p.jaw + (c.jaw - p.jaw) * a_mouth;
        c.t_h = p.t_h + (c.t_h - p.t_h) * a_mouth;
        c.t_f = p.t_f + (c.t_f - p.t_f) * a_mouth;
        c.t_tip = p.t_tip + (c.t_tip - p.t_tip) * a_tip;
        c.lip_r = p.lip_r + (c.lip_r - p.lip_r) * a_mouth;
        c.lip_s = p.lip_s + (c.lip_s - p.lip_s) * a_mouth;
        c.lip_c = p.lip_c + (c.lip_c - p.lip_c) * a_lipc;
        c.velum = p.velum + (c.velum - p.velum) * a_mouth;
        c.f1 = p.f1 + (c.f1 - p.f1) * 0.42;
        c.f2 = p.f2 + (c.f2 - p.f2) * 0.42;
        c.f3 = p.f3 + (c.f3 - p.f3) * 0.42;
        c.f0 = p.f0 + (c.f0 - p.f0) * 0.45;
        c.av = p.av + (c.av - p.av) * 0.55;
        c.ah = p.ah + (c.ah - p.ah) * 0.55;
        c.af = p.af + (c.af - p.af) * 0.65;
    }
    for i in (0..n - 1).rev() {
        let (head, tail) = frames.split_at_mut(i + 1);
        let c = &mut head[i];
        let nx = &tail[0];
        c.jaw += (nx.jaw - c.jaw) * a_mouth;
        c.t_h += (nx.t_h - c.t_h) * a_mouth;
        c.t_f += (nx.t_f - c.t_f) * a_mouth;
        c.t_tip += (nx.t_tip - c.t_tip) * a_tip;
        c.lip_r += (nx.lip_r - c.lip_r) * a_mouth;
        c.lip_s += (nx.lip_s - c.lip_s) * a_mouth;
        c.lip_c += (nx.lip_c - c.lip_c) * a_mouth;
        c.velum += (nx.velum - c.velum) * a_mouth;
        c.f1 += (nx.f1 - c.f1) * 0.42;
        c.f2 += (nx.f2 - c.f2) * 0.42;
        c.f3 += (nx.f3 - c.f3) * 0.42;
        c.f0 += (nx.f0 - c.f0) * 0.45;
    }
}

fn pad_pcm_to_frame_multiple(pcm: &mut Vec<f32>) {
    let rem = pcm.len() % SAMPLES_PER_FRAME;
    if rem != 0 {
        pcm.resize(pcm.len() + (SAMPLES_PER_FRAME - rem), 0.0);
    }
}

fn is_repeatable_sound(id: &str) -> bool {
    matches!(
        id,
        "laugh" | "guffaw" | "cackle" | "chuckle" | "giggle" | "hehe" | "hoho" | "evil" | "pant" | "cough" | "sob" | "hum"
    )
}

fn resample_sound_mel(chosen: &NeuralSound, n_mels: usize, t_out: usize, bin_shift: f32) -> Vec<f32> {
    let mut mel = vec![0.0f32; t_out * n_mels];
    let src_t_max = (chosen.n_frames - 1) as f32;
    let sample_u8 = |ti: usize, mi: usize| -> f32 {
        chosen.mel_min + chosen.data[ti * n_mels + mi] as f32 * chosen.mel_scale
    };
    for t in 0..t_out {
        let tf = if t_out <= 1 {
            0.0
        } else {
            (t as f32 / (t_out - 1) as f32) * src_t_max
        };
        let t0 = (tf.floor() as usize).min(chosen.n_frames - 1);
        let t1 = (t0 + 1).min(chosen.n_frames - 1);
        let ft = tf - t0 as f32;
        for m in 0..n_mels {
            let mf = (m as f32 - bin_shift).clamp(0.0, (n_mels - 1) as f32);
            let m0 = (mf.floor() as usize).min(n_mels - 1);
            let m1 = (m0 + 1).min(n_mels - 1);
            let fm = mf - m0 as f32;
            let v00 = sample_u8(t0, m0);
            let v01 = sample_u8(t0, m1);
            let v10 = sample_u8(t1, m0);
            let v11 = sample_u8(t1, m1);
            let v0 = v00 + (v01 - v00) * fm;
            let v1 = v10 + (v11 - v10) * fm;
            mel[t * n_mels + m] = v0 + (v1 - v0) * ft;
        }
    }
    mel
}

// ---------------- Complete Pure-Rust Neural Voice Model ----------------

pub struct NeuralVoice {
    version: u32,
    long_form: bool,
    dim: usize,
    n_mels: usize,
    voc_dim: usize,
    spk_f0_mean: [f32; 2],
    spk_f0_std: [f32; 2],

    tok_emb: Vec<f32>,
    stress_emb: Vec<f32>,
    weight_emb: Vec<f32>,
    clause_emb: Vec<f32>,
    ws_emb: Vec<f32>,
    spk_emb: Vec<f32>,

    enc_attn: Vec<SelfAttnBlock>,
    enc_conv: Vec<ConvNeXtBlock>,
    enc_norm: LayerNorm,

    dur_pred: VarPredictor,
    pitch_pred: VarPredictor,
    energy_pred: VarPredictor,
    pitch_emb: LinearLayer,
    energy_emb: LinearLayer,
    frame_emb: LinearLayer, // v1: 4 ch phase_emb, v2: 7 ch [f0(u), v, e(u), u, 1-u, sin, cos]

    dec_blocks: Vec<ConvNeXtBlock>,
    dec_norm: LayerNorm,
    mel_out: LinearLayer,
    #[cfg(feature = "dev-hooks")]
    mel_offset: usize,

    post_convs: Vec<Conv1dLayer>,
    post_norms: Vec<LayerNorm>,

    voc_embed: Conv1dLayer,
    voc_norm: LayerNorm,
    voc_blocks: Vec<ConvNeXtBlock>,
    voc_final_norm: LayerNorm,
    voc_head: LinearLayer,

    sounds: Vec<NeuralSound>,
}

impl NeuralVoice {
    pub fn is_neural_magic(bytes: &[u8]) -> bool {
        bytes.len() >= 4 && &bytes[0..4] == MAGIC
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut r = Reader::new(bytes);
        if r.take(4)? != MAGIC {
            return Err("invalid neural voice magic (expected TTSN)".to_string());
        }
        let ver = r.u32()?;
        if !(1..=VERSION).contains(&ver) {
            return Err(format!("unsupported TTSN version {ver}"));
        }
        r.version = ver;
        let dim = r.u32()? as usize;
        let enc_layers = r.u32()? as usize;
        let dec_layers = r.u32()? as usize;
        let vocab = r.u32()? as usize;
        let n_mels = r.u32()? as usize;
        let (post_dim, post_layers) = if ver >= 2 {
            (r.u32()? as usize, r.u32()? as usize)
        } else {
            (128, 3)
        };
        let voc_dim = r.u32()? as usize;
        let voc_mlp = r.u32()? as usize;
        let voc_layers = r.u32()? as usize;
        let voc_k = r.u32()? as usize;
        let n_fft = r.u32()? as usize;
        let hop = r.u32()? as usize;
        if n_fft != N_FFT || hop != HOP || n_mels != 100 || vocab != 46 || post_layers < 2 {
            return Err(format!("unsupported TTSN geometry: n_fft={n_fft} hop={hop} mels={n_mels} vocab={vocab}"));
        }
        // Bound allocations before reading compressed sizes, also on wasm32.
        if !dim.is_multiple_of(4)
            || [dim, post_dim, voc_dim].iter().any(|&n| !(1..=1024).contains(&n))
            || !(1..=4096).contains(&voc_mlp) || !(1..=63).contains(&voc_k)
            || [enc_layers, dec_layers, post_layers, voc_layers].iter().any(|&n| n > 64)
        {
            return Err("unsupported TTSN network dimensions".into());
        }
        let spk_f0_mean = [r.f32()?, r.f32()?];
        let spk_f0_std = [r.f32()?.max(0.15), r.f32()?.max(0.15)];
        let _e_mean = r.f32()?;
        let _e_std = r.f32()?;
        let bank_offset = if ver >= 3 { r.u32()? as usize } else { 0 };

        let encoder_start = r.pos;
        let tok_emb = r.read_mat(vocab, dim)?.unpack_all();
        let stress_emb = r.read_mat(3, dim)?.unpack_all();
        let weight_emb = r.read_mat(3, dim)?.unpack_all();
        let clause_emb = r.read_mat(5, dim)?.unpack_all();
        let ws_emb = r.read_mat(2, dim)?.unpack_all();
        let spk_emb = r.read_mat(2, dim)?.unpack_all();

        let mut enc_attn = Vec::with_capacity(enc_layers);
        let mut enc_conv = Vec::with_capacity(enc_layers);
        for _ in 0..enc_layers {
            enc_attn.push(SelfAttnBlock::read(&mut r, dim, 4)?);
            enc_conv.push(ConvNeXtBlock::read(&mut r, dim, dim * 2, 5)?);
        }
        let enc_norm = LayerNorm::read(&mut r, dim)?;

        let p_ch = if ver >= 2 { 3 } else { 2 };
        let e_ch = if ver >= 2 { 2 } else { 1 };
        let f_ch = if ver >= 2 { 7 } else { 4 };
        let dur_pred = VarPredictor::read(&mut r, dim, 1)?;
        let pitch_pred = VarPredictor::read(&mut r, dim, p_ch)?;
        let energy_pred = VarPredictor::read(&mut r, dim, e_ch)?;
        let long_form = flow::matches(ver, dim, &bytes[encoder_start..r.pos]);
        let pitch_emb = LinearLayer::read(&mut r, dim, p_ch)?;
        let energy_emb = LinearLayer::read(&mut r, dim, e_ch)?;
        let frame_emb = LinearLayer::read(&mut r, dim, f_ch)?;

        let mut dec_blocks = Vec::with_capacity(dec_layers);
        for _ in 0..dec_layers {
            dec_blocks.push(ConvNeXtBlock::read(&mut r, dim, dim * 2, 7)?);
        }
        let dec_norm = LayerNorm::read(&mut r, dim)?;
        #[cfg(feature = "dev-hooks")]
        let mel_offset = r.pos;
        let mel_out = LinearLayer::read(&mut r, n_mels, dim)?;

        let mut post_convs = Vec::with_capacity(post_layers);
        let mut post_norms = Vec::with_capacity(post_layers - 1);
        for li in 0..post_layers {
            let in_c = if li == 0 { n_mels } else { post_dim };
            let out_c = if li == post_layers - 1 { n_mels } else { post_dim };
            post_convs.push(Conv1dLayer::read(&mut r, out_c, in_c, 5)?);
            if li + 1 < post_layers {
                post_norms.push(LayerNorm::read(&mut r, post_dim)?);
            }
        }

        // Vocos-24kHz
        let voc_embed = Conv1dLayer::read(&mut r, voc_dim, n_mels, 7)?;
        let voc_norm = LayerNorm::read(&mut r, voc_dim)?;
        let mut voc_blocks = Vec::with_capacity(voc_layers);
        for _ in 0..voc_layers {
            voc_blocks.push(ConvNeXtBlock::read(&mut r, voc_dim, voc_mlp, voc_k)?);
        }
        let voc_final_norm = LayerNorm::read(&mut r, voc_dim)?;
        let voc_head = LinearLayer::read(&mut r, N_BINS * 2, voc_dim)?;

        // A v3/v4 speech-only file has an explicit zero count. A v2 file may
        // end immediately after the vocoder.
        let mut sounds = Vec::new();
        if ver >= 3 && bank_offset != r.pos {
            return Err("incorrect TTSN sound bank offset".into());
        }
        if ver >= 2 && (ver >= 3 || r.pos < bytes.len()) {
            let n_sounds = r.u32()? as usize;
            for _ in 0..n_sounds {
                let id_len = r.u8()? as usize;
                let id_bytes = r.take(id_len)?;
                let id = String::from_utf8(id_bytes.to_vec())
                    .map_err(|_| "invalid utf-8 sound id in TTSN".to_string())?;
                let gender = r.u8()?;
                let _take = r.u8()?;
                let n_frames = r.u32()? as usize;
                let mel_min = r.f32()?;
                let mel_scale = r.f32()?;
                if !(4..=4096).contains(&n_frames) {
                    return Err("invalid TTSN sound length".into());
                }
                let data = if ver >= 3 {
                    r.sound_mel(n_frames, n_mels)?
                } else {
                    r.take(n_frames * n_mels)?.to_vec()
                };
                sounds.push(NeuralSound {
                    id,
                    gender,
                    n_frames,
                    mel_min,
                    mel_scale,
                    data,
                });
            }
        }
        if ver >= 3 && r.pos != bytes.len() {
            return Err("trailing data in TTSN overlay".into());
        }

        Ok(Self {
            version: ver,
            long_form,
            dim,
            n_mels,
            voc_dim,
            spk_f0_mean,
            spk_f0_std,
            tok_emb,
            stress_emb,
            weight_emb,
            clause_emb,
            ws_emb,
            spk_emb,
            enc_attn,
            enc_conv,
            enc_norm,
            dur_pred,
            pitch_pred,
            energy_pred,
            pitch_emb,
            energy_emb,
            frame_emb,
            dec_blocks,
            dec_norm,
            mel_out,
            #[cfg(feature = "dev-hooks")]
            mel_offset,
            post_convs,
            post_norms,
            voc_embed,
            voc_norm,
            voc_blocks,
            voc_final_norm,
            voc_head,
            sounds,
        })
    }

    pub fn sound_count(&self) -> usize {
        self.sounds.len()
    }

    fn vocode_mel(
        &self, mel: &[f32], t_len: usize, speech: Option<(&[MelFrameMeta], &VoiceConfig)>,
    ) -> Vec<f32> {
        #[cfg(feature = "dev-hooks")]
        training::vocoder(mel);
        let vdim = self.voc_dim;
        let mut row_buf = Vec::with_capacity(vdim * 4);
        let mut buf_a = Vec::new();
        let mut buf_b = Vec::new();
        let mut vh = vec![0.0f32; t_len * vdim];
        self.voc_embed.forward(mel, t_len, &mut vh, &mut row_buf);
        self.voc_norm.forward_inplace(&mut vh, t_len);
        for blk in &self.voc_blocks {
            blk.forward_inplace(&mut vh, t_len, &mut buf_a, &mut buf_b, &mut row_buf);
        }
        self.voc_final_norm.forward_inplace(&mut vh, t_len);
        // The expanded MLP scratch is large enough for the entire spectrum in Vocos.
        drop(buf_a);
        let mut spec = buf_b;
        spec.resize(t_len * (2 * N_BINS), 0.0);
        self.voc_head.forward(&vh, t_len, &mut spec, &mut row_buf);
        drop(vh);
        if let Some((frames, cfg)) = speech {
            tract::shape_spectrum(&mut spec, frames, cfg);
        }
        istft_1024_center(&spec, t_len)
    }

    /// Synthesizes a vocal sound effect (laughter, sigh, gasp, cough, reaction, etc.) via
    /// the embedded voice-matched Mel bank + Vocos-24kHz, with natural duration control
    /// (crossfade-stitching extra takes rather than slow-motion stretching on long requests),
    /// subtle pitch matching, intensity scaling, and millisecond-exact audio-driven lip-sync
    /// frames. Returns `None` if the sound is not in the neural bank.
    pub fn synthesize_sound(
        &self,
        sound: &VocalSound,
        cfg: &VoiceConfig,
        intensity: f64,
        length: f64,
        duration_ms: Option<f64>,
        take: u32,
    ) -> Option<(Vec<f32>, Vec<Frame>)> {
        let spk = u8::from(cfg.gender == Gender::Female);
        let matches: Vec<&NeuralSound> = self
            .sounds
            .iter()
            .filter(|s| s.id == sound.id && s.gender == spk)
            .collect();
        if matches.is_empty() {
            return None;
        }
        let pick_idx = (take as usize).wrapping_add(cfg.seed as usize) % matches.len();
        let chosen = matches[pick_idx];
        if chosen.n_frames < 4 {
            return None;
        }

        let length = if length.is_finite() { length.clamp(0.3, 3.5) } else { 1.0 };
        let intensity = if intensity.is_finite() { intensity.clamp(0.0, 1.0) } else { 0.6 };

        // Subtle deterministic pitch/rate micro-variation so consecutive laughs never sound identical
        let mut h_seed = 0x9E37_79B9u32 ^ cfg.seed.wrapping_mul(0x85EB_CA6B) ^ take.wrapping_mul(0xC2B2_AE35);
        h_seed ^= h_seed << 13;
        h_seed ^= h_seed >> 17;
        h_seed ^= h_seed << 5;
        let u_take = (h_seed as f32 / u32::MAX as f32) * 2.0 - 1.0; // -1..+1
        let rate_jit = if take > 0 || cfg.seed != 0 { 1.0 + u_take as f64 * 0.05 } else { 1.0 };
        let pitch_jit_bins = if take > 0 || cfg.seed != 0 { u_take * 0.55 } else { 0.0 };

        let want_t = match duration_ms {
            Some(ms) if ms.is_finite() && ms > 0.0 => {
                ((ms / 1000.0) * (crate::SAMPLE_RATE as f64 / HOP as f64)).round().clamp(14.0, 560.0) as usize
            }
            _ => (chosen.n_frames as f64 * length * rate_jit).round().clamp(14.0, 560.0) as usize,
        };

        // Gentle frequency-axis Mel shift for user pitch_hz slider relative to VoiceConfig default
        let default_pitch = if spk == 1 { 190.5f64 } else { 98.0f64 };
        let pitch_ratio = (cfg.pitch_hz.clamp(55.0, 480.0) / default_pitch) as f32;
        let bin_shift = (pitch_ratio.ln() * 8.5).clamp(-4.2, 4.2) + pitch_jit_bins;

        let nm = self.n_mels;
        // Build Mel trajectory: clamp single-take stretch to natural human bounds; for long
        // repeatable sounds (laughter, coughs, panting), crossfade-stitch takes instead of slow-mo!
        let (mel, t_out) = if is_repeatable_sound(sound.id) && want_t > ((chosen.n_frames as f64) * 1.40).round() as usize {
            let mut stitched: Vec<f32> = Vec::new();
            let mut total_t = 0usize;
            let mut seg_i = 0usize;
            while total_t < want_t && seg_i < 5 {
                let s_take = matches[(pick_idx + seg_i) % matches.len()];
                let rem = want_t.saturating_sub(total_t);
                let xf = if total_t > 0 { 6usize.min(s_take.n_frames / 3) } else { 0 };
                let seg_t = if rem + xf <= ((s_take.n_frames as f64) * 1.35) as usize {
                    (rem + xf).clamp(((s_take.n_frames as f64) * 0.72) as usize, ((s_take.n_frames as f64) * 1.38) as usize).max(12)
                } else {
                    s_take.n_frames
                };
                let seg_shift = bin_shift + if seg_i % 2 == 1 { -0.35 } else { 0.0 };
                let seg_mel = resample_sound_mel(s_take, nm, seg_t, seg_shift);
                if xf > 0 && total_t >= xf {
                    for k in 0..xf {
                        let a = (k + 1) as f32 / (xf + 1) as f32;
                        let dst_t = total_t - xf + k;
                        for m in 0..nm {
                            stitched[dst_t * nm + m] =
                                stitched[dst_t * nm + m] * (1.0 - a) + seg_mel[k * nm + m] * a;
                        }
                    }
                    stitched.extend_from_slice(&seg_mel[xf * nm..]);
                    total_t += seg_t - xf;
                } else {
                    stitched.extend_from_slice(&seg_mel);
                    total_t += seg_t;
                }
                seg_i += 1;
            }
            (stitched, total_t)
        } else {
            let min_t = ((chosen.n_frames as f64) * 0.65).round().max(14.0) as usize;
            let max_t = ((chosen.n_frames as f64) * 1.55).round().min(560.0) as usize;
            let clamped_t = want_t.clamp(min_t, max_t.max(min_t));
            (resample_sound_mel(chosen, nm, clamped_t, bin_shift), clamped_t)
        };

        let mut pcm = self.vocode_mel(&mel, t_out, None);
        if pcm.is_empty() {
            return None;
        }

        // Smooth edges + intensity scaling (1.0x at default intensity=0.6) + peak guard
        let fade = 140.min(pcm.len() / 3);
        for i in 0..fade {
            let g = i as f32 / fade.max(1) as f32;
            pcm[i] *= g;
            let e = pcm.len() - 1 - i;
            pcm[e] *= g;
        }
        let gain = (0.40 + 1.00 * intensity).clamp(0.32, 1.38) as f32;
        let mut peak = 0.0f32;
        for s in pcm.iter_mut() {
            *s *= gain;
            peak = peak.max(s.abs());
        }
        if peak > 0.90 {
            let sc = 0.90 / peak;
            for s in pcm.iter_mut() {
                *s *= sc;
            }
        }
        pad_pcm_to_frame_multiple(&mut pcm);

        // Build millisecond-exact audio- & Mel-driven lip-sync frames locked 1:1 to `pcm`!
        let n_frames = (pcm.len() / SAMPLES_PER_FRAME).max(1);
        let mut raw_rms = Vec::with_capacity(n_frames);
        let mut max_rms = 0.001f64;
        for fi in 0..n_frames {
            let s0 = fi * SAMPLES_PER_FRAME;
            let s1 = (s0 + SAMPLES_PER_FRAME).min(pcm.len());
            let mut sq = 0.0f64;
            for &v in &pcm[s0..s1] {
                sq += (v as f64) * (v as f64);
            }
            let r = (sq / (s1 - s0).max(1) as f64).sqrt();
            max_rms = max_rms.max(r);
            raw_rms.push(r);
        }

        let base_f0 = cfg.pitch_hz.clamp(55.0, 480.0);
        let tract_scale = 17.5 / cfg.tract_length_cm.clamp(12.2, 21.5);
        let sid = sound.id;
        let is_big_laugh = matches!(sid, "laugh" | "guffaw" | "cackle" | "hoho" | "evil");
        let is_light_laugh = matches!(sid, "chuckle" | "giggle" | "snicker" | "hehe" | "nervous");
        let is_closed_hum = matches!(sid, "hmm" | "mm" | "mhm" | "hum");
        let is_rounded = matches!(sid, "oh" | "ooh" | "uh-oh" | "aww" | "kiss" | "phew");
        let is_breath = matches!(sid, "sigh" | "gasp" | "inhale" | "exhale" | "pant" | "sniff");
        let is_hiss = matches!(sid, "shh" | "psst");
        let is_yawn = sid == "yawn";

        let mut synced = Vec::with_capacity(n_frames);
        for fi in 0..n_frames {
            let t_sec = fi as f64 * (FRAME_MS / 1000.0);
            let center_s = fi * SAMPLES_PER_FRAME + SAMPLES_PER_FRAME / 2;
            let mt = ((center_s as f64 / HOP as f64).round() as usize).min(t_out.saturating_sub(1));
            let row = &mel[mt * nm..(mt + 1) * nm];
            let low_e: f64 = row[2..26].iter().map(|&v| v as f64).sum::<f64>() / 24.0;
            let hi_e: f64 = row[48..92].iter().map(|&v| v as f64).sum::<f64>() / 44.0;
            let voiced_ratio = ((low_e - hi_e + 0.4) / 3.4).clamp(0.0, 1.0);
            let e = (raw_rms[fi] / max_rms).clamp(0.0, 1.0);
            let active = (raw_rms[fi] / max_rms.max(0.04)).clamp(0.0, 1.0);

            let mut f = silent_rest_frame(t_sec, base_f0);
            f.rms = active;
            f.is_closure = active < 0.08;

            if is_big_laugh {
                f.lip_s = (0.52 + 0.36 * e).clamp(0.0, 1.0);
                f.jaw = (0.10 + 0.72 * e).clamp(0.0, 1.0);
                f.lip_c = ((1.0 - e * 3.5) * 0.45).clamp(0.0, 0.55);
                f.lip_r = 0.05;
                f.t_h = 0.25 + 0.25 * (1.0 - e);
                f.t_f = 0.42;
                f.av = (e * (0.25 + 0.75 * voiced_ratio)).clamp(0.0, 1.0);
                f.ah = (e * (0.65 - 0.35 * voiced_ratio)).clamp(0.0, 1.0);
                f.f0 = (base_f0 * (1.12 + 0.35 * e)).clamp(60.0, 500.0);
                f.f1 = 720.0 * tract_scale;
                f.f2 = 1380.0 * tract_scale;
                f.f3 = 2580.0 * tract_scale;
                f.phone = if e > 0.20 { Ph::AA } else if e > 0.07 { Ph::HH } else { Ph::SIL };
            } else if is_light_laugh {
                f.lip_s = (0.60 + 0.30 * e).clamp(0.0, 1.0);
                f.jaw = (0.08 + 0.46 * e).clamp(0.0, 1.0);
                f.lip_c = ((0.55 - e * 1.1)).clamp(0.0, 0.55);
                f.lip_r = 0.02;
                f.t_h = 0.48 + 0.20 * e;
                f.t_f = 0.62;
                f.av = (e * (0.20 + 0.80 * voiced_ratio)).clamp(0.0, 1.0);
                f.ah = (e * 0.52).clamp(0.0, 1.0);
                f.f0 = (base_f0 * (1.18 + 0.30 * e)).clamp(60.0, 500.0);
                f.f1 = 560.0 * tract_scale;
                f.f2 = 1780.0 * tract_scale;
                f.f3 = 2660.0 * tract_scale;
                f.phone = if e > 0.20 { Ph::EH } else if e > 0.07 { Ph::HH } else { Ph::SIL };
            } else if is_yawn {
                f.jaw = (0.12 + 0.82 * e).clamp(0.0, 1.0);
                f.lip_r = (0.22 + 0.38 * e).clamp(0.0, 1.0);
                f.lip_c = ((1.0 - e * 3.0) * 0.45).clamp(0.0, 0.55);
                f.t_h = 0.22;
                f.t_f = 0.25;
                f.av = (e * voiced_ratio * 0.72).clamp(0.0, 1.0);
                f.ah = (e * 0.65).clamp(0.0, 1.0);
                f.f0 = (base_f0 * (1.05 - 0.18 * (fi as f64 / n_frames.max(1) as f64))).clamp(55.0, 480.0);
                f.f1 = 760.0 * tract_scale;
                f.f2 = 1120.0 * tract_scale;
                f.phone = if e > 0.12 { Ph::AA } else { Ph::SIL };
            } else if is_closed_hum {
                f.lip_c = 0.96;
                f.jaw = 0.06 + 0.05 * e;
                f.velum = 0.92 * e.max(0.3);
                f.nasal = 0.92;
                f.av = (e * 0.92).clamp(0.0, 1.0);
                f.f0 = (base_f0 * (0.96 + 0.16 * e)).clamp(55.0, 480.0);
                f.phone = if e > 0.10 { Ph::M } else { Ph::SIL };
            } else if is_rounded {
                f.lip_r = (0.48 + 0.44 * e).clamp(0.0, 1.0);
                f.jaw = (0.10 + 0.48 * e).clamp(0.0, 1.0);
                f.lip_c = ((1.0 - e * 3.0) * 0.40).clamp(0.0, 0.55);
                f.t_h = 0.42;
                f.t_f = 0.22;
                f.av = (e * voiced_ratio).clamp(0.0, 1.0);
                f.ah = (e * (1.0 - voiced_ratio) * 0.55).clamp(0.0, 1.0);
                f.f0 = (base_f0 * (1.0 + 0.22 * e)).clamp(55.0, 480.0);
                f.phone = if e > 0.12 { Ph::OW } else { Ph::SIL };
            } else if is_hiss {
                f.lip_r = 0.62;
                f.jaw = 0.10 + 0.08 * e;
                f.lip_c = 0.12;
                f.t_tip = 0.78;
                f.av = 0.0;
                f.af = (e * 0.85).clamp(0.0, 1.0);
                f.ah = (e * 0.35).clamp(0.0, 1.0);
                f.phone = if e > 0.10 { Ph::SH } else { Ph::SIL };
            } else if is_breath {
                f.jaw = (0.08 + 0.42 * e).clamp(0.0, 1.0);
                f.lip_r = 0.14 * e;
                f.lip_c = ((1.0 - e * 2.5) * 0.50).clamp(0.0, 0.58);
                f.av = (e * voiced_ratio * 0.35).clamp(0.0, 1.0);
                f.ah = (e * 0.85).clamp(0.0, 1.0);
                f.phone = if e > 0.10 { Ph::HH } else { Ph::SIL };
            } else {
                // Cough, ahem, sneeze, groan, scream, sob, whimper, vocal reactions
                f.jaw = (0.08 + 0.64 * e).clamp(0.0, 1.0);
                f.lip_c = ((1.0 - e * 3.0) * 0.50).clamp(0.0, 0.55);
                f.av = (e * voiced_ratio).clamp(0.0, 1.0);
                f.ah = (e * (1.0 - voiced_ratio) * 0.70).clamp(0.0, 1.0);
                if matches!(sid, "cough" | "sneeze" | "ahem") {
                    f.af = (e * 0.50).clamp(0.0, 1.0);
                }
                f.f0 = (base_f0 * (1.0 + 0.25 * e)).clamp(55.0, 500.0);
                f.phone = if e > 0.14 { Ph::AH } else { Ph::SIL };
            }
            synced.push(f);
        }
        smooth_articulation_zerophase(&mut synced, 0.42);
        Some((pcm, synced))
    }

    fn encode_chunk(
        &self,
        toks: &[TokMeta],
        spk: usize,
        cfg: &VoiceConfig,
        rng: &mut crate::timeline::Rng,
        delivery: &prosody::Delivery,
    ) -> (Vec<f32>, Vec<MelFrameMeta>) {
        let n_len = toks.len();
        if n_len < 3 {
            return (Vec::new(), Vec::new());
        }
        let dim = self.dim;
        let mut row_buf = Vec::with_capacity(self.voc_dim * 4);
        let mut buf_a = Vec::new();
        let mut buf_b = Vec::new();

        // 1. Token + prosody + speaker + sinusoidal positional embedding
        let mut h = vec![0.0f32; n_len * dim];
        // Mix the two trained embeddings before the encoder and duration
        // predictor. Every character shares one decoder and one vocoder.
        // Near the midpoint the decoder can switch registers within a
        // word. Stay on the selected speaker's side and use that speaker's
        // original F0 normalization throughout, independent of the mix.
        let blend = cfg.neural_blend.clamp(0.0, 1.0) as f32 * 0.32;
        let mut spk_row = &self.spk_emb[spk * dim..(spk + 1) * dim];
        let blended: Vec<f32>;
        if blend != 0.0 {
            let other = &self.spk_emb[(1 - spk) * dim..(2 - spk) * dim];
            blended = spk_row.iter().zip(other).map(|(&a, &b)| a + blend * (b - a)).collect();
            spk_row = &blended;
        }
        let mut inv_freq = vec![0.0f32; dim / 2];
        for i in 0..dim / 2 {
            inv_freq[i] = (-((2 * i) as f32) * (10000.0f32.ln() / dim as f32)).exp();
        }
        for (pos, tm) in toks.iter().enumerate() {
            let tok = tm.feats;
            let dst = &mut h[pos * dim..(pos + 1) * dim];
            let r0 = &self.tok_emb[tok[0] * dim..(tok[0] + 1) * dim];
            let r1 = &self.stress_emb[tok[1] * dim..(tok[1] + 1) * dim];
            let r2 = &self.weight_emb[tok[2] * dim..(tok[2] + 1) * dim];
            let r3 = &self.clause_emb[tok[3] * dim..(tok[3] + 1) * dim];
            let r4 = &self.ws_emb[tok[4] * dim..(tok[4] + 1) * dim];
            for c in 0..dim {
                dst[c] = r0[c] + r1[c] + r2[c] + r3[c] + r4[c] + spk_row[c];
            }
            let p = pos as f32;
            for i in 0..dim / 2 {
                let ang = p * inv_freq[i];
                dst[2 * i] += ang.sin();
                dst[2 * i + 1] += ang.cos();
            }
        }

        // 2. Phoneme Encoder
        for (attn, conv) in self.enc_attn.iter().zip(self.enc_conv.iter()) {
            attn.forward_inplace(&mut h, n_len, &mut row_buf);
            conv.forward_inplace(&mut h, n_len, &mut buf_a, &mut buf_b, &mut row_buf);
        }
        self.enc_norm.forward_inplace(&mut h, n_len);

        // 3. Variance Adaptors (Duration, Pitch, Energy)
        let strength = flow::strength(self.long_form, toks);
        let log_dur = self.dur_pred.forward(&h, toks, &mut row_buf, flow::Head::Duration, strength);
        let mut p_hat = self.pitch_pred.forward(&h, toks, &mut row_buf, flow::Head::Pitch, strength);
        let mut e_hat = self.energy_pred.forward(&h, toks, &mut row_buf, flow::Head::Energy, strength);

        let laugh = (cfg.laughter as f32).clamp(0.0, 1.0);
        let default_pitch = if spk == 1 { 190.5f64 } else { 98.0f64 };
        let default_expr = if spk == 1 { 1.17f32 } else { 1.21f32 };
        let laugh_pitch_lift = (2.0f64.powf(2.0 * laugh as f64 / 12.0)) * cfg.pitch_hz.clamp(55.0, 480.0);
        // Offset the studio voices relative to the pitch control. At the
        // default settings the female speaker measured ~207 Hz vs 190.5,
        // and the male speaker had very wide excursions on emphatic lines.
        let pitch_ratio = laugh_pitch_lift / default_pitch * if spk == 1 { 0.92 } else { 0.96 };
        let pitch_shift = ((pitch_ratio.ln() as f32) / self.spk_f0_std[spk]).clamp(-2.5, 2.5);
        // Calibrate after phrase shaping. Wider raw female contours reduce
        // the stress correction in female_contour, cancelling much of a
        // range increase applied at the predictor.
        let range = if spk == 1 { 1.09 } else { 0.95 };
        let pitch_scale = (cfg.expressiveness as f32 / default_expr * range * (1.0 + 0.35 * laugh)).clamp(0.0, 2.2);
        let speed = (cfg.speed as f32 * (1.0 + 0.04 * laugh + delivery.rate)).clamp(0.45, 2.2);
        let semitone = std::f32::consts::LN_2 / (12.0 * self.spk_f0_std[spk]);
        let register = delivery.pitch * semitone;

        // Pitch and tempo drift across words. Keep both ends of each
        // predicted pitch glide together, including with the default seed.
        let variation = cfg.variation.clamp(0.0, 1.0) as f32 + laugh;
        let mut accent = 0.0;
        let mut tempo = 0.0;
        let timing = prosody::rhythm(toks, spk == 1);
        let p_ch = if self.version >= 2 { 3 } else { 2 };
        let e_ch = if self.version >= 2 { 2 } else { 1 };
        let mut durs = Vec::with_capacity(n_len);
        for (i, tm) in toks.iter().enumerate() {
            if tm.feats[4] == 1 {
                accent = 0.35 * accent + 0.065 * (rng.uniform() as f32 * 2.0 - 1.0) * variation;
                tempo = 0.55 * tempo + 0.025 * (rng.uniform() as f32 * 2.0 - 1.0) * variation;
            }
            // A small lift and a little extra time on the stressed vowel
            // distinguish contrasting words without changing their phones.
            let focus = if tm.focus { 1.0 } else { 0.0 };
            for p in &mut p_hat[i * p_ch..(i + 1) * p_ch - 1] {
                *p += accent + focus * semitone;
            }
            let energy = tm.energy_accent(spk == 1) * pitch_scale.min(1.25);
            for e in &mut e_hat[i * e_ch..(i + 1) * e_ch] {
                *e += energy;
            }

            let predicted = log_dur[i].clamp(-2.0, 4.5).exp_m1().max(0.0);
            let hops = if i == 0 {
                (predicted / speed).max(3.0)
            } else if i + 1 == n_len {
                // Preserve the tail used by the vocoder, even at high speed.
                (predicted / speed).max(6.0)
            } else if tm.ph == Ph::SIL {
                let scale = if tm.punc == ',' {
                    prosody::comma_scale(toks, i, spk == 1)
                } else {
                    1.0
                };
                prosody::pause_hops(predicted, tm.punc, scale) * cfg.pauses as f32 / speed
            } else {
                let rhythm = timing[i] * pitch_scale;
                (predicted * (1.0 + tempo + rhythm) / speed).max(1.0)
            };
            durs.push(hops.round().clamp(0.0, 75.0) as usize);
        }
        prosody::shape_phrases(toks, &durs, &mut p_hat, p_ch, speed, spk == 1);
        #[cfg(feature = "dev-hooks")]
        training::durations(&durs);
        for phone in p_hat.chunks_exact_mut(p_ch) {
            for p in &mut phone[..p_ch - 1] {
                // Soften unusually deep falls and strained high falsetto peaks in
                // the lower voice without compressing the rest of its pitch range.
                if spk == 0 {
                    if *p < -1.12 {
                        *p += 0.46 * (-1.12 - *p);
                    } else if *p > 1.05 {
                        *p -= 0.50 * (*p - 1.05);
                    }
                }
                *p = (*p + register) * pitch_scale + pitch_shift;
            }
        }

        // Reuse encoder scratch for the pitch and energy projections.
        buf_a.resize(n_len * dim, 0.0);
        buf_b.resize(n_len * dim, 0.0);
        self.pitch_emb.forward(&p_hat, n_len, &mut buf_a, &mut row_buf);
        self.energy_emb.forward(&e_hat, n_len, &mut buf_b, &mut row_buf);
        for i in 0..n_len * dim {
            h[i] += buf_a[i] + buf_b[i];
        }

        // 4. Length Regulator + Intra-Phone Relative Phase (& exact Mel-frame alignment metadata!)
        let t_len = durs.iter().sum::<usize>();

        let f_ch = if self.version >= 2 { 7 } else { 4 };
        let mut h_up = vec![0.0f32; t_len * dim];
        let mut fr_feat = vec![0.0f32; t_len * f_ch];
        let mut mel_meta: Vec<MelFrameMeta> = Vec::with_capacity(t_len);
        let f0_mean = self.spk_f0_mean[spk];
        let f0_std = self.spk_f0_std[spk];
        let mut cur = 0usize;
        for (n, &d) in durs.iter().enumerate() {
            if d == 0 {
                continue;
            }
            let tm = &toks[n];
            let src = &h[n * dim..(n + 1) * dim];
            let (f0_s, f0_e, v_val) = if p_ch == 3 {
                (p_hat[n * 3], p_hat[n * 3 + 1], p_hat[n * 3 + 2])
            } else {
                (p_hat[n * 2], p_hat[n * 2], p_hat[n * 2 + 1])
            };
            let (e_s, e_e) = if e_ch == 2 {
                (e_hat[n * 2], e_hat[n * 2 + 1])
            } else {
                (e_hat[n], e_hat[n])
            };
            for k in 0..d {
                let u = if d == 1 { 0.5 } else { k as f32 / (d - 1) as f32 };
                let om_u = 1.0 - u;
                let f0_norm = om_u * f0_s + u * f0_e;
                let f0_hz = (f0_mean + f0_norm * f0_std).exp().clamp(55.0, 520.0);
                h_up[(cur + k) * dim..(cur + k + 1) * dim].copy_from_slice(src);
                let pf = &mut fr_feat[(cur + k) * f_ch..(cur + k + 1) * f_ch];
                if f_ch == 7 {
                    pf[0] = f0_norm;
                    pf[1] = v_val;
                    pf[2] = om_u * e_s + u * e_e;
                    pf[3] = u;
                    pf[4] = om_u;
                    pf[5] = (PI * u).sin();
                    pf[6] = (PI * u).cos();
                } else {
                    pf[0] = u;
                    pf[1] = om_u;
                    pf[2] = (PI * u).sin();
                    pf[3] = (PI * u).cos();
                }
                mel_meta.push(MelFrameMeta {
                    ph: tm.ph,
                    word_idx: tm.word_idx,
                    clause_idx: tm.clause_idx,
                    stress: tm.stress,
                    u,
                    f0_hz,
                    voicing: v_val.clamp(0.0, 1.0),
                });
            }
            cur += d;
        }
        drop(h);
        buf_a.resize(t_len * dim, 0.0);
        self.frame_emb.forward(&fr_feat, t_len, &mut buf_a, &mut row_buf);
        for i in 0..t_len * dim {
            h_up[i] += buf_a[i];
        }
        drop(fr_feat);

        (h_up, mel_meta)
    }

    fn decode_chunk(&self, mut h_up: Vec<f32>, meta: &[MelFrameMeta], cfg: &VoiceConfig) -> Vec<f32> {
        let t_len = meta.len();
        let mut buf_a = Vec::new();
        let mut buf_b = Vec::new();
        let mut row_buf = Vec::new();

        // 5. Mel Decoder + Multi-Layer PostNet
        for blk in &self.dec_blocks {
            blk.forward_inplace(&mut h_up, t_len, &mut buf_a, &mut buf_b, &mut row_buf);
        }
        self.dec_norm.forward_inplace(&mut h_up, t_len);
        #[cfg(feature = "dev-hooks")]
        if training::export_decoder() {
            training::hidden(self.mel_offset, &h_up);
        }
        let mut mel = vec![0.0f32; t_len * self.n_mels];
        self.mel_out.forward(&h_up, t_len, &mut mel, &mut row_buf);

        drop(h_up);
        // Alternate the two decoder buffers through PostNet. Keep only the resulting
        // Mel features and timing metadata alive when the larger vocoder runs.
        for (li, conv) in self.post_convs.iter().enumerate() {
            let input = if li == 0 { &mel } else { &buf_a };
            buf_b.resize(t_len * conv.out_ch, 0.0);
            conv.forward(input, t_len, &mut buf_b, &mut row_buf);
            if let Some(norm) = self.post_norms.get(li) {
                norm.forward_inplace(&mut buf_b, t_len);
                for v in buf_b.iter_mut() {
                    *v = gelu_exact(*v);
                }
            }
            std::mem::swap(&mut buf_a, &mut buf_b);
        }
        for i in 0..mel.len() {
            mel[i] += buf_a[i];
        }
        drop((buf_a, buf_b));

        // 6. Vocos-24kHz Vocoder
        self.vocode_mel(&mel, t_len, Some((meta, cfg)))
    }

    fn build_chunk_frames(
        chunk_pcm: &[f32],
        mel_meta: &[MelFrameMeta],
        cfg: &VoiceConfig,
        start_frame_idx: usize,
    ) -> Vec<Frame> {
        let n_frames = chunk_pcm.len() / SAMPLES_PER_FRAME;
        if n_frames == 0 || mel_meta.is_empty() {
            return Vec::new();
        }
        let [f1_scale, f2_scale, f3_scale] = cfg.formant_scales();
        let laugh = cfg.laughter.clamp(0.0, 1.0);
        let base_f0 = cfg.pitch_hz.clamp(55.0, 480.0);

        let mut raw_rms = Vec::with_capacity(n_frames);
        let mut max_rms = 0.001f64;
        for fi in 0..n_frames {
            let s0 = fi * SAMPLES_PER_FRAME;
            let s1 = (s0 + SAMPLES_PER_FRAME).min(chunk_pcm.len());
            let mut sq = 0.0f64;
            for &v in &chunk_pcm[s0..s1] {
                sq += (v as f64) * (v as f64);
            }
            let r = (sq / (s1 - s0).max(1) as f64).sqrt();
            max_rms = max_rms.max(r);
            raw_rms.push(r);
        }

        let t_max = mel_meta.len() - 1;
        let mut frames = Vec::with_capacity(n_frames);
        for fi in 0..n_frames {
            let t_sec = (start_frame_idx + fi) as f64 * (FRAME_MS / 1000.0);
            // Mel frame `t` is centered at sample `t * HOP` in `istft_1024_center`.
            let center_s = fi * SAMPLES_PER_FRAME + SAMPLES_PER_FRAME / 2;
            let mt = ((center_s as f64 / HOP as f64).round() as usize).min(t_max);
            let m = mel_meta[mt];
            let rms_norm = (raw_rms[fi] / max_rms.max(0.035)).clamp(0.0, 1.0);
            let mut f = silent_rest_frame(t_sec, m.f0_hz as f64);
            f.clause_idx = m.clause_idx;
            f.stress = m.stress;
            f.phone = m.ph;
            f.word = m.word_idx;
            f.rms = rms_norm;

            if m.ph == Ph::SIL {
                f.f0 = base_f0;
                f.is_closure = true;
                // Keep quiet mouth closure during pauses; slight openness if residual tail energy
                f.lip_c = (0.64 - rms_norm * 0.40).clamp(0.18, 0.68);
                f.jaw = 0.04 + rms_norm * 0.08;
            } else if let Some(diph) = tables::diph(m.ph) {
                let sa = tables::spec(diph.a).unwrap_or(&tables::SPEC_AA);
                let sb = tables::spec(diph.b).unwrap_or(&tables::SPEC_IH);
                let g = crate::frames::diphthong_glide(m.ph, m.u as f64);
                let mix = |a: f64, b: f64| a + (b - a) * g;
                f.jaw = (mix(sa.jaw, sb.jaw) * (0.76 + 0.34 * rms_norm)).clamp(0.0, 1.0);
                f.t_h = mix(sa.t_h, sb.t_h);
                f.t_f = mix(sa.t_f, sb.t_f);
                f.t_tip = mix(sa.t_tip, sb.t_tip);
                f.lip_r = mix(sa.lip_r, sb.lip_r);
                f.lip_s = mix(sa.lip_s, sb.lip_s);
                f.lip_c = mix(sa.lip_c, sb.lip_c);
                f.velum = mix(sa.velum, sb.velum);
                f.av = (mix(sa.av, sb.av) * (0.25 + 0.75 * rms_norm) * m.voicing.max(0.55) as f64).clamp(0.0, 1.0);
                f.ah = mix(sa.ah, sb.ah);
                f.is_closure = false;
            } else if let Some(st) = tables::stop(m.ph) {
                let u = m.u as f64;
                f.f1 = (st.f1 * f1_scale).clamp(200.0, 1180.0);
                f.f2 = (st.f2 * f2_scale).clamp(540.0, 3250.0);
                f.f3 = (st.f3 * f3_scale).clamp(1380.0, 4150.0);
                f.t_h = st.t_h;
                f.t_f = st.t_f;
                f.t_tip = st.t_tip;
                f.lip_r = st.lip_r;
                f.lip_s = 0.0;
                f.velum = 0.0;
                if u < 0.55 {
                    f.is_closure = true;
                    f.is_burst = false;
                    f.jaw = st.jaw;
                    f.lip_c = st.lip_c;
                    f.av = 0.0;
                    f.avb = if st.voiced { 0.45 * (0.3 + 0.7 * rms_norm) } else { 0.0 };
                    f.af = 0.0;
                    f.ah = 0.0;
                } else {
                    f.is_closure = false;
                    f.is_burst = u < 0.78;
                    f.jaw = (st.jaw + 0.14 * rms_norm.max(0.35)).min(0.45);
                    f.lip_c = st.lip_c * (1.0 - smoothstep64((u - 0.55) / 0.25)) * 0.4;
                    f.af = st.burst_af * (0.4 + 0.8 * rms_norm);
                    f.ah = st.vot_ah * (0.4 + 0.8 * rms_norm);
                    f.av = if st.voiced { 0.55 * rms_norm } else { 0.0 };
                }
            } else if let Some(s) = tables::spec(m.ph) {
                let jaw_mod = if m.ph.is_vowel() { 0.76 + 0.34 * rms_norm } else { 1.0 };
                f.jaw = (s.jaw * jaw_mod).clamp(0.0, 1.0);
                f.t_h = s.t_h;
                f.t_f = s.t_f;
                f.t_tip = s.t_tip;
                f.lip_r = s.lip_r;
                f.lip_s = s.lip_s;
                f.lip_c = s.lip_c;
                f.velum = s.velum;
                f.nasal = s.nasal;
                f.oral_seal = s.oral_seal;
                let v_gate = if m.ph.is_vowel() {
                    m.voicing.max(0.50) as f64
                } else {
                    m.voicing.max(0.25) as f64
                };
                f.av = (s.av * v_gate * (0.25 + 0.75 * rms_norm)).clamp(0.0, 1.0);
                f.avb = s.avb * (0.3 + 0.7 * rms_norm);
                f.af = s.af * (0.35 + 0.85 * rms_norm);
                f.ah = s.ah * (0.35 + 0.85 * rms_norm);
                f.is_closure = false;
            }

            if let Some(pose) = tract::Pose::at(m) {
                [f.f1, f.f2, f.f3] = pose.frequencies(cfg);
            }
            if laugh > 0.05 && m.ph != Ph::SIL {
                f.lip_s = f.lip_s.max(0.50 * laugh).min(1.0);
                f.lip_r *= 1.0 - 0.45 * laugh;
            }
            frames.push(f);
        }
        smooth_articulation_zerophase(&mut frames, 0.26);
        frames
    }

    /// Synthesizes a full [`Plan`] into 24 kHz mono audio with exact neural-duration-locked
    /// lip-sync [`Frame`]s and [`crate::WordTiming`]s.
    pub fn synthesize(&self, plan: &Plan, cfg: &VoiceConfig) -> Speech {
        let mut run = Utterance::new(plan, cfg);
        while let Some(input) = run.next(self, cfg) {
            let pcm = self.decode_chunk(input, &run.meta, cfg);
            run.append(pcm, cfg);
        }
        self.finish(run, plan, cfg)
    }

    fn finish(&self, run: Utterance, plan: &Plan, cfg: &VoiceConfig) -> Speech {
        let Utterance { mut samples, mut synced_frames, groups, .. } = run;
        let base_f0 = cfg.pitch_hz.clamp(55.0, 480.0);

        // Level active speech RMS consistently across male/female (~0.105) so neural speech
        // sits comfortably beside physical voices and neural SFX without clipping.
        let mut act_sq = 0.0f64;
        let mut act_cnt = 0usize;
        let mut peak = 0.0f32;
        for &s in &samples {
            let a = s.abs();
            peak = peak.max(a);
            if a > 0.015 {
                act_sq += (s as f64) * (s as f64);
                act_cnt += 1;
            }
        }
        if act_cnt > 120 {
            let act_rms = (act_sq / act_cnt as f64).sqrt();
            let target_act_rms = 0.108;
            let mut gain = (target_act_rms / act_rms.max(1e-4)).clamp(0.75, 1.95) as f32;
            if peak * gain > 0.88 {
                gain = 0.88 / peak.max(1e-5);
            }
            for s in samples.iter_mut() {
                *s *= gain;
            }
        } else if peak > 0.88 {
            let sc = 0.88 / peak;
            for s in samples.iter_mut() {
                *s *= sc;
            }
        }

        // If laughing while speaking (`[laughing]` / `[giggling]`), append a brief natural
        // breath beat + voice-matched chuckle/giggle WITH ITS OWN lip-sync frames (`word = -1`)
        // so spoken word timings stay 100% locked!
        if cfg.laughter >= 0.35 && !samples.is_empty() {
            let snd_name = if cfg.laughter >= 0.80 { "giggle" } else { "chuckle" };
            if let Some(snd) = vocal::find(snd_name) {
                if let Some((chk_pcm, mut chk_frames)) = self.synthesize_sound(
                    snd,
                    cfg,
                    (0.45 + 0.40 * cfg.laughter).clamp(0.35, 0.85),
                    0.90,
                    None,
                    groups.len() as u32,
                ) {
                    let beat_frames = 12usize; // 60 ms breath transition
                    let f0_idx = synced_frames.len();
                    for k in 0..beat_frames {
                        synced_frames.push(silent_rest_frame((f0_idx + k) as f64 * (FRAME_MS / 1000.0), base_f0));
                    }
                    samples.resize(samples.len() + beat_frames * SAMPLES_PER_FRAME, 0.0);

                    let start_t = synced_frames.len() as f64 * (FRAME_MS / 1000.0);
                    for f in &mut chk_frames {
                        f.t_sec += start_t;
                        f.word = -1;
                        f.clause_idx = -1;
                    }
                    synced_frames.extend(chk_frames);
                    samples.extend_from_slice(&chk_pcm);
                }
            }
        }

        // Normalize `f.rms` cleanly across the full utterance (matching physical `Renderer`)
        let max_f_rms = synced_frames.iter().map(|f| f.rms).fold(0.001f64, f64::max);
        for f in &mut synced_frames {
            f.rms = (f.rms / max_f_rms).clamp(0.0, 1.0);
        }
        let words = word_timings(plan, &synced_frames);

        Speech {
            samples,
            sample_rate: crate::SAMPLE_RATE,
            text: plan.normalized.clone(),
            ipa: plan.ipa.clone(),
            words,
            frames: synced_frames,
        }
    }
}

// One phrase in flight. Both renderers use exactly the same duration rounding,
// seeded delivery, inter-phrase pauses, lip sync and final loudness adjustment.
// The asynchronous host can hold this state while WebGPU decodes one phrase.
struct Utterance {
    groups: Vec<Vec<TokMeta>>,
    index: usize,
    rng: crate::timeline::Rng,
    phrase_rng: crate::timeline::Rng,
    delivery: prosody::Delivery,
    meta: Vec<MelFrameMeta>,
    samples: Vec<f32>,
    synced_frames: Vec<Frame>,
    spoken_seconds: f64,
}

impl Utterance {
    fn new(plan: &Plan, cfg: &VoiceConfig) -> Self {
        Self {
            groups: prosody::chunks(plan),
            index: 0,
            rng: crate::timeline::Rng::new(cfg.seed, &plan.normalized),
            phrase_rng: crate::timeline::Rng::new(cfg.seed ^ 0xB526_EC81, &plan.normalized),
            delivery: prosody::Delivery::default(),
            meta: Vec::new(),
            samples: Vec::new(),
            synced_frames: Vec::new(),
            spoken_seconds: 0.0,
        }
    }

    fn next(&mut self, voice: &NeuralVoice, cfg: &VoiceConfig) -> Option<Vec<f32>> {
        let spk = usize::from(cfg.gender == Gender::Female);
        #[cfg(feature = "dev-hooks")]
        if self.index == 0 {
            training::utterance(spk, self.groups.len(), voice.dim);
        }
        while let Some(toks) = self.groups.get(self.index) {
            self.index += 1;
            #[cfg(feature = "dev-hooks")]
            training::chunk(self.synced_frames.len(), toks);
            let (input, meta) = voice.encode_chunk(toks, spk, cfg, &mut self.rng, &self.delivery);
            if !input.is_empty() {
                self.meta = meta;
                return Some(input);
            }
        }
        None
    }

    fn append(&mut self, mut chunk: Vec<f32>, cfg: &VoiceConfig) {
        if chunk.is_empty() {
            return;
        }
        let female = cfg.gender == Gender::Female;
        let toks = &self.groups[self.index - 1];
        pad_pcm_to_frame_multiple(&mut chunk);
        delivery::balance_accents(&mut chunk, &self.meta, female);
        if female && toks.last().is_some_and(|t| prosody::falling(t.feats[0])) {
            delivery::support_ending(&mut chunk, &self.meta);
        }
        delivery::finish_chunk(&mut chunk, cfg);
        let fade = 120.min(chunk.len() / 2);
        for i in 0..fade {
            let g = i as f32 / fade.max(1) as f32;
            chunk[i] *= g;
            let e = chunk.len() - 1 - i;
            chunk[e] *= g;
        }

        let frames = NeuralVoice::build_chunk_frames(&chunk, &self.meta, cfg, self.synced_frames.len());
        self.synced_frames.extend(frames);
        self.samples.extend_from_slice(&chunk);

        self.spoken_seconds += chunk.len() as f64 * cfg.speed / crate::SAMPLE_RATE as f64;
        if let Some(next) = self.groups.get(self.index) {
            self.delivery.advance(&mut self.phrase_rng, cfg, toks, next);
            let punc = toks.last().unwrap().punc;
            delivery::append_gap(
                &mut self.samples, &mut self.synced_frames, cfg, punc,
                self.spoken_seconds, self.delivery.pause,
            );
            if !crate::plan::is_continuation_mark(punc) {
                self.spoken_seconds = 0.0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{VoiceConfig, TTS};

    #[test]
    fn neural_lipsync_and_script_frame_lock() {
        let path = std::path::Path::new("overlays/neural.ttsn");
        if !path.exists() {
            return;
        }
        let bytes = std::fs::read(path).expect("read overlays/neural.ttsn");
        let mut tts = TTS::new(VoiceConfig::female());
        tts.load_overlay(&bytes).expect("load TTSN overlay");

        // 1. Multi-sentence speech: exact 1:1 sample-to-frame lock + silent inter-sentence gap
        let sp = tts.speak("Hello there! How are you today?");
        assert_eq!(sp.samples.len(), sp.frames.len() * SAMPLES_PER_FRAME);
        assert_eq!(sp.words.len(), 6);
        for (i, f) in sp.frames.iter().enumerate() {
            let expected_t = i as f64 * (FRAME_MS / 1000.0);
            assert!((f.t_sec - expected_t).abs() < 1e-9);
        }
        // Check gap between "there" (word 1) and "How" (word 2) has word == -1 and low RMS
        let w1_end = sp.words[1].end;
        let w2_start = sp.words[2].start;
        assert!(w2_start > w1_end + 0.08, "expected sentence gap between words 1 and 2: {w1_end:.3} -> {w2_start:.3}");
        let mid_idx = (((w1_end + w2_start) * 0.5) * crate::FRAME_RATE as f64).round() as usize;
        assert_eq!(sp.frames[mid_idx].word, -1);
        assert!(sp.frames[mid_idx].rms < 0.20, "gap frame RMS should be quiet, got {}", sp.frames[mid_idx].rms);

        // 2. Laughing-while-speaking: chuckle appended AFTER words, never stretching word timings!
        tts.config.laughter = 0.6;
        let sp_l = tts.speak("And then he dropped it again!");
        assert_eq!(sp_l.samples.len(), sp_l.frames.len() * SAMPLES_PER_FRAME);
        assert_eq!(sp_l.words.len(), 6);
        let last_word_end = sp_l.words.last().unwrap().end;
        assert!(
            sp_l.duration() > last_word_end + 0.25,
            "trailing chuckle should follow last word without stretching word timing (dur={:.2}s, last_word_end={:.2}s)",
            sp_l.duration(),
            last_word_end
        );

        // 3. Multi-cue dialogue script with SFX: zero cumulative sample-to-frame drift!
        tts.config.laughter = 0.0;
        let sc = tts.speak_script(
            "[female] Hello! [laugh]\n[male] [chuckle] Good to hear you. [sigh=1.1s]",
        );
        assert_eq!(sc.speech.samples.len(), sc.speech.frames.len() * SAMPLES_PER_FRAME);
        // Verify SFX frames have real audio-driven jaw modulation
        let laugh_seg = sc.segments.iter().find(|s| s.sound == Some("laugh")).expect("laugh segment");
        let i0 = (laugh_seg.start * crate::FRAME_RATE as f64).round() as usize;
        let i1 = ((laugh_seg.end * crate::FRAME_RATE as f64).round() as usize).min(sc.speech.frames.len());
        let max_jaw = sc.speech.frames[i0..i1].iter().map(|f| f.jaw).fold(0.0f64, f64::max);
        let min_jaw = sc.speech.frames[i0..i1].iter().map(|f| f.jaw).fold(1.0f64, f64::min);
        assert!(max_jaw > 0.45 && (max_jaw - min_jaw) > 0.20, "laugh jaw should animate with audio pulses: min={min_jaw:.2} max={max_jaw:.2}");
    }
}
