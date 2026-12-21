//! The vocal-tract synthesizer: turns control frames into audio.
//!
//! Signal path per sample:
//!  1. Glottal source — solved Liljencrants-Fant (LF) flow-derivative wavetables
//!     (modal / warm / lax closures) blended by an open-quotient control, with flutter,
//!     vibrato, jitter, shimmer and optional sub-harmonic creak. Detailed speech
//!     blends in a learned closure-aligned derivative and its integrated flow.
//!  2. Turbulence — warm aspiration (/h/, voice-onset time) and pitch-synchronous
//!     glottal-chink air (harmonic + noise model).
//!  3. Nasal coupling — a pole-zero pair ahead of the oral formants and a parallel
//!     radiation path for /m n ng/ when the mouth closes.
//!  4. Oral tract — F1..F5 cascade with open-phase F1/F2 damping, a piriform-fossa notch,
//!     lip radiation and a parallel F2/F3 presence tap, then a soft tissue roll-off.
//!  5. Chest body resonator, voice bar, and frication / burst noise shaped at the lips.

pub(crate) mod cadence;
pub(crate) mod conversation;
mod cycles;
mod delivery;
mod drive;
mod fold_context;
mod phonation;
mod source;
mod sustain;
mod tract_filter;
mod vibration;
mod vowel;

use crate::config::{Gender, VoiceConfig, TONE_BANDS, TONE_BANDS_HZ};
use crate::folds::{Drive, Folds, Larynx, Voicing};
use crate::frames::Frame;
use crate::phone::Ph;
use crate::timeline::clamp;
use std::f64::consts::{PI, TAU};
use std::sync::{Arc, Mutex, OnceLock};

pub const SAMPLE_RATE: u32 = 24_000;
/// Samples per 5 ms control frame.
pub const SAMPLES_PER_FRAME: usize = 120;
/// Filter coefficients are refreshed 8 times per frame (every 0.625 ms).
const SUBSTEP_SAMPLES: usize = 15;

/// Q of the plain second-order high-passes: 1/sqrt(2) as it was first typed in, kept to
/// the digit because every coefficient - and so the sound - hangs on it.
#[allow(clippy::approx_constant)]
const HIGH_PASS_Q: f64 = 0.7071;
const UG_SIZE: usize = 4096;
/// The widths of the second and third resonances as multiples of what the frames ask for
/// (see where the renderer applies them). Sung frames are made wider by the same factors, so
/// that singing keeps the resonances it was tuned with.
pub(crate) fn formant_sharpness(female: bool) -> (f64, f64) {
    (crate::tune("bw2", if female { 0.82 } else { 0.64 }), crate::tune("bw3", if female { 0.6 } else { 0.5 }))
}

/// The frequency and bandwidth of F4 and F5 before articulation.
pub(crate) fn upper_formants(cfg: &VoiceConfig) -> [(f64, f64); 2] {
    let female = cfg.gender == Gender::Female;
    let formant_scale = cfg.tract_scale();
    // Higher laryngeal formants: F4 (coarticulated per frame) and F5 (fixed).
    // A man's voice has a cluster of three resonances between about 3.3 and 4.5 kHz (it
    // is what gives a real voice its "presence"); measured against a real speaker this
    // cut the mismatch of the voiced spectrum from 8 dB to 3 dB. Women's upper formants
    // are spread wider and the third one falls above the band that matters.
    let f4_base = clamp(
        if female { 3960.0 } else { 3451.0 } * (1.0 + (formant_scale - 1.0) * 0.78) * cfg.formants[3],
        2600.0,
        5150.0,
    );
    let b4_hz = if female { 310.0 } else { 200.0 } * formant_scale;
    let f5_hz = clamp(
        if female { 5060.0 } else { 3941.0 } * (1.0 + (formant_scale - 1.0) * 0.72) * cfg.formants[4],
        3450.0,
        6400.0,
    );
    let b5_hz = if female { 450.0 } else { 260.0 } * formant_scale;
    [(f4_base, b4_hz), (f5_hz, b5_hz)]
}

/// Shift the fourth resonance with tongue position and pitch excursion.
pub(crate) fn fourth_formant(base: f64, f2: f64, pitch_excursion: f64) -> f64 {
    clamp(
        base * (1.0 + 0.035 * ((f2 - 1450.0) * 0.001) + 0.020 * pitch_excursion),
        2550.0,
        5050.0,
    )
}

/// Tongue constriction dissipates energy in front vowels. Follow the
/// moving resonances so the loss eases off as F3 falls into an /r/.
fn front_loss(f2: f64, f3: f64) -> f64 {
    clamp((f2 - 1450.) / 650., 0., 1.) * clamp((f3 - 2100.) / 500., 0., 1.)
}

#[test]
fn front_loss_follows_the_two_resonances() {
    assert_eq!(front_loss(1100., 2600.), 0.);
    assert_eq!(front_loss(2000., 1900.), 0.);
    assert_eq!(front_loss(2400., 3200.), 1.);
    assert!((front_loss(1775., 2350.) - 0.25).abs() < 1e-12);
}

/// Level of the voice bar (voicing heard through a closed mouth), about 17 dB below vowels.
const VOICE_BAR_MIX: f64 = 0.06;
const UG_MASK: usize = UG_SIZE - 1;

/// Harmonic counts of the band-limited copies of each glottal pulse. At render time the
/// richest copy whose top harmonic stays below Nyquist is used, so the source never aliases.
/// Singing and pitch bends can take the oscillator up to 980 Hz.
const MIP_HARMONICS: [usize; 13] = [161, 128, 102, 81, 64, 51, 40, 32, 25, 20, 16, 13, 11];
const MIP_LEVELS: usize = MIP_HARMONICS.len();

struct GlottalTables {
    /// `MIP_LEVELS` consecutive tables of `UG_SIZE` samples each.
    eg_warm: Vec<f32>,
    eg_lax: Vec<f32>,
    warm_flow: Vec<f32>,
    lax_flow: Vec<f32>,
    ug_body: Vec<f32>,
}

/// The main ("modal") glottal pulse of a voice: its flow derivative, band-limited for every
/// pitch range, and how far the glottis is open through the cycle.
struct ModalTable {
    /// `MIP_LEVELS` consecutive tables of `UG_SIZE` samples each.
    eg_modal: Vec<f32>,
    ug_env: Vec<f32>,
}

/// Open quotients of the pulse bank: 0.50, 0.51 ... 0.80.
const OQ_MIN: f64 = 0.50;
const OQ_STEPS: usize = 31;

/// Steps of the `closure` setting (0, 0.05 ... 1).
const CLOSURE_STEPS: usize = 21;

/// Return phase of the modal pulse for a `closure` setting: how long the folds take to shut,
/// as a share of the cycle. The shorter, the more abruptly the airflow stops and the further
/// up the harmonics reach (the spectrum bends down above about f0 / (2 pi return)).
fn closure_return(step: usize) -> f64 {
    0.030 - 0.024 * step as f64 / (CLOSURE_STEPS - 1) as f64
}

/// How many closing sharpnesses are kept ready at once (14 arrays of 4096 floats per
/// open quotient, built lazily).
const ROWS_KEPT: usize = 3;

/// The modal pulses for one closing sharpness: one per open quotient, built on first use. A
/// voice does not have one fixed pulse: like a larynx, the renderer moves through
/// neighbouring pulses from cycle to cycle as pitch and effort change.
struct PulseRow {
    closure: usize,
    tables: [OnceLock<ModalTable>; OQ_STEPS],
}

impl PulseRow {
    fn table(&self, index: usize) -> &ModalTable {
        let index = index.min(OQ_STEPS - 1);
        self.tables[index].get_or_init(|| {
            let mut eg_modal = vec![0.0f32; UG_SIZE];
            let mut ug_env = vec![0.0f32; UG_SIZE];
            let te = OQ_MIN + index as f64 * 0.01;
            let tp_r = crate::tune("tp_ratio", 0.68);
            let tp = if tp_r > 0.5 { tp_r * te } else { 0.43 };
            build_solved_lf_tables(&mut eg_modal, Some(&mut ug_env), tp, te, closure_return(self.closure));
            ModalTable { eg_modal: mip_chain(&eg_modal), ug_env }
        })
    }
}

/// The pulses for a `closure` setting. Voices with the same setting share them; only the
/// rows asked for most recently are kept, so that trying every value of the setting does not
/// leave every row in memory (an older row goes with the last voice that uses it).
fn pulse_row(closure: usize) -> Arc<PulseRow> {
    static RECENT: Mutex<Vec<Arc<PulseRow>>> = Mutex::new(Vec::new());
    let closure = closure.min(CLOSURE_STEPS - 1);
    let mut recent = RECENT.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(i) = recent.iter().position(|r| r.closure == closure) {
        let row = recent.remove(i);
        recent.push(row.clone());
        return row;
    }
    if recent.len() >= ROWS_KEPT {
        recent.remove(0);
    }
    let row = Arc::new(PulseRow { closure, tables: [const { OnceLock::new() }; OQ_STEPS] });
    recent.push(row.clone());
    row
}

/// Bank index of an open quotient.
fn oq_index(open_quotient: f64) -> usize {
    (((open_quotient - OQ_MIN) * 100.0).round().max(0.0) as usize).min(OQ_STEPS - 1)
}

/// Resonators above the articulated formants (the `air` setting).
const UPPER_MAX: usize = 6;

/// In-place radix-2 FFT (`inverse` leaves the result unscaled).
fn fft(re: &mut [f64], im: &mut [f64], inverse: bool) {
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
    let mut len = 2;
    while len <= n {
        let ang = if inverse { TAU } else { -TAU } / len as f64;
        let (w_re, w_im) = (ang.cos(), ang.sin());
        let mut start = 0;
        while start < n {
            let (mut c_re, mut c_im) = (1.0f64, 0.0f64);
            for k in 0..len / 2 {
                let (a, b) = (start + k, start + k + len / 2);
                let t_re = re[b] * c_re - im[b] * c_im;
                let t_im = re[b] * c_im + im[b] * c_re;
                re[b] = re[a] - t_re;
                im[b] = im[a] - t_im;
                re[a] += t_re;
                im[a] += t_im;
                let n_re = c_re * w_re - c_im * w_im;
                c_im = c_re * w_im + c_im * w_re;
                c_re = n_re;
            }
            start += len;
        }
        len <<= 1;
    }
}

/// Returns the band-limited copies of a table (see `MIP_HARMONICS`), one after another.
fn mip_chain(table: &[f32]) -> Vec<f32> {
    let n = table.len();
    let mut spec_re: Vec<f64> = table.iter().map(|&v| v as f64).collect();
    let mut spec_im = vec![0.0f64; n];
    fft(&mut spec_re, &mut spec_im, false);

    let mut out = Vec::with_capacity(n * MIP_LEVELS);
    for &harmonics in MIP_HARMONICS.iter() {
        let mut re = vec![0.0f64; n];
        let mut im = vec![0.0f64; n];
        // Raised-cosine taper over the top 15% of the kept harmonics avoids Gibbs ringing.
        let taper_start = harmonics as f64 * 0.85;
        for k in 1..=harmonics.min(n / 2 - 1) {
            let g = if (k as f64) <= taper_start {
                1.0
            } else {
                0.5 * (1.0 + (PI * (k as f64 - taper_start) / (harmonics as f64 - taper_start)).cos())
            };
            re[k] = spec_re[k] * g;
            im[k] = spec_im[k] * g;
            re[n - k] = spec_re[n - k] * g;
            im[n - k] = spec_im[n - k] * g;
        }
        fft(&mut re, &mut im, true);
        out.extend(re.iter().map(|&v| (v / n as f64) as f32));
    }
    out
}

/// One period of the equation pulse (the rate of change of the flow) for an open quotient
/// and a `closure` setting, as the default voices mix it with the warm pulse: for
/// comparing the two kinds of source (development tooling).
#[doc(hidden)]
pub fn equation_pulse(open_quotient: f64, closure: f64, warm: f64) -> Vec<f32> {
    let mut modal = vec![0.0f32; UG_SIZE];
    let step = (clamp(closure, 0.0, 1.0) * (CLOSURE_STEPS - 1) as f64).round() as usize;
    build_solved_lf_tables(&mut modal, None, 0.43, open_quotient, closure_return(step));
    let mut soft = vec![0.0f32; UG_SIZE];
    build_solved_lf_tables(&mut soft, None, 0.46, 0.64, 0.044);
    let rms = |x: &[f32]| (x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / x.len() as f64).sqrt().max(1e-9);
    let (rm, rs) = (rms(&modal), rms(&soft));
    modal.iter().zip(&soft).map(|(&m, &w)| ((1.0 - warm) * m as f64 / rm + warm * w as f64 / rs) as f32).collect()
}

/// Fills `deriv` with one period of the LF glottal flow derivative E(u) and, optionally,
/// `flow` with the normalized glottal flow envelope.
///
/// The growth parameter is solved by bisection so the period integrates to zero (no DC
/// drift), and the closure corner is smoothed the way the vocal-fold mucosa closes
/// progressively rather than snapping shut — which removes the harsh "buzz" of a naive pulse.
fn build_solved_lf_tables(deriv: &mut [f32], mut flow: Option<&mut [f32]>, tp: f64, te: f64, ta: f64) {
    let eps = 1.0 / ta.max(0.006);
    let span_ret = (1.0 - te).max(0.01);
    let ret_exp = (-eps * span_ret).exp();
    let ret_denom = (1.0 - ret_exp).max(1e-6);
    let mut ret_area = (1.0 / eps) * (1.0 - ret_exp) - span_ret * ret_exp;
    ret_area /= ret_denom;

    let omega_g = PI / tp;
    let sin_te = (omega_g * te).sin();
    let cos_te = (omega_g * te).cos();
    let mut lo = -12.0f64;
    let mut hi = 28.0f64;
    for _ in 0..22 {
        let mid = 0.5 * (lo + hi);
        let e0 = -1.0 / ((mid * te).exp() * sin_te);
        let open_area = e0
            * (((mid * te).exp() * (mid * sin_te - omega_g * cos_te) + omega_g)
                / (mid * mid + omega_g * omega_g));
        if open_area > ret_area {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let alpha = 0.5 * (lo + hi);
    let e0_final = -1.0 / ((alpha * te).exp() * sin_te);

    let mut mean_e = 0.0f64;
    let mut flow_acc = 0.0f64;
    let mut max_flow = 1e-6f64;
    let du = 1.0 / UG_SIZE as f64;

    for i in 0..UG_SIZE {
        let u = (i as f64 + 0.5) * du;
        let e_val = if u < te {
            e0_final * (alpha * u).exp() * (omega_g * u).sin()
        } else {
            -((-eps * (u - te)).exp() - ret_exp) / ret_denom
        };
        deriv[i] = e_val as f32;
        mean_e += e_val;
        if let Some(f) = flow.as_deref_mut() {
            flow_acc = (flow_acc + e_val * du).max(0.0);
            f[i] = flow_acc as f32;
            if flow_acc > max_flow {
                max_flow = flow_acc;
            }
        }
    }

    mean_e /= UG_SIZE as f64;
    for d in deriv.iter_mut() {
        *d = (*d as f64 - mean_e) as f32;
    }

    // Raised-cosine smoothing over ±16 table points (~0.4% of the period).
    let k_rad = (crate::tune("k_rad", 16.0).round() as usize).clamp(2, 96);
    let mut weights = [0.0f64; 97];
    let mut w_sum = 1.0f64;
    weights[0] = 1.0;
    let inv_kp1 = PI / (k_rad + 1) as f64;
    for d in 1..=k_rad {
        let w = 0.5 * (1.0 + (inv_kp1 * d as f64).cos());
        weights[d] = w;
        w_sum += 2.0 * w;
    }
    let inv_w_sum = 1.0 / w_sum;
    let mut smooth = vec![0.0f32; UG_SIZE];
    for (i, out) in smooth.iter_mut().enumerate() {
        let mut acc = deriv[i] as f64;
        for d in 1..=k_rad {
            let w = weights[d];
            let a = deriv[(i + d) & UG_MASK] as f64;
            let b = deriv[i.wrapping_sub(d) & UG_MASK] as f64;
            acc += (a + b) * w;
        }
        *out = (acc * inv_w_sum) as f32;
    }

    let mut sq_sum = 0.0f64;
    for i in 0..UG_SIZE {
        let d = smooth[i] as f64;
        deriv[i] = smooth[i];
        sq_sum += d * d;
    }
    let inv_rms = 1.0 / (sq_sum / UG_SIZE as f64).sqrt().max(1e-6);
    for d in deriv.iter_mut() {
        *d = (*d as f64 * inv_rms) as f32;
    }

    if let Some(f) = flow.as_deref_mut() {
        let inv_max = 1.0 / max_flow;
        for v in f.iter_mut() {
            *v = (*v as f64 * inv_max) as f32;
        }
    }

    // Optional closure-instant alignment to a safe late point (e.g. u = 0.78) that never wraps
    // the open phase across u = 0, eliminating modal/warm/lax comb cancellation.
    let gci_lock = crate::tune("gci_lock", 0.78);
    if gci_lock > 0.5 && te < gci_lock {
        let right = (((gci_lock - te) * UG_SIZE as f64).round() as usize) & UG_MASK;
        deriv.rotate_right(right);
        if let Some(f) = flow {
            f.rotate_right(right);
        }
    }
}

fn pitch_semitones(hz: f64, inv_base: f64) -> f64 {
    clamp(12.0 * (hz * inv_base).log2(), -8.0, 8.0)
}

fn glottal_tables() -> &'static GlottalTables {
    static TABLES: OnceLock<GlottalTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut eg_warm = vec![0.0f32; UG_SIZE];
        let mut eg_lax = vec![0.0f32; UG_SIZE];
        let mut warm_flow = vec![0.0f32; UG_SIZE];
        let mut lax_flow = vec![0.0f32; UG_SIZE];

        // Warm conversational closure / soft breathy closure (the clear modal pulse depends
        // on the voice: see `modal_table`).
        let tp_r = crate::tune("tp_ratio", 0.68);
        let warm_te = crate::tune("warm_te", 0.64);
        let lax_te = crate::tune("lax_te", 0.71);
        build_solved_lf_tables(
            &mut eg_warm,
            Some(&mut warm_flow),
            if tp_r > 0.5 { (tp_r + 0.02).min(0.88) * warm_te } else { 0.46 },
            warm_te,
            crate::tune("warm_return", 0.032),
        );
        build_solved_lf_tables(
            &mut eg_lax,
            Some(&mut lax_flow),
            if tp_r > 0.5 { (tp_r + 0.03).min(0.89) * lax_te } else { 0.49 },
            lax_te,
            crate::tune("lax_return", 0.110),
        );

        // Demeaned, RMS-normalized flow pulse that drives the chest resonator.
        let mean_body = warm_flow.iter().map(|&v| v as f64).sum::<f64>() / UG_SIZE as f64;
        let mut ug_body = vec![0.0f32; UG_SIZE];
        let mut body_sq = 0.0f64;
        for i in 0..UG_SIZE {
            let b = warm_flow[i] as f64 - mean_body;
            ug_body[i] = b as f32;
            body_sq += b * b;
        }
        let inv_body_rms = 1.0 / (body_sq / UG_SIZE as f64).sqrt().max(1e-6);
        for v in ug_body.iter_mut() {
            *v = (*v as f64 * inv_body_rms) as f32;
        }

        GlottalTables {
            eg_warm: mip_chain(&eg_warm),
            eg_lax: mip_chain(&eg_lax),
            warm_flow,
            lax_flow,
            ug_body,
        }
    })
}

/// Length of the room's memory in half-rate samples (0.34 s at 12 kHz).
const ROOM_LEN: usize = 4096;
/// Number of half-rate samples processed per blocked room pass (divides `SAMPLES_PER_FRAME / 2 = 60`).
const ROOM_BLOCK: usize = 6;

/// The room's echo pattern: sparse, randomly signed reflections under an exponential decay
/// ("velvet noise"), as (delay in half-rate samples, gain). The same for every voice.
fn room_taps() -> &'static [(u16, f32)] {
    static TAPS: OnceLock<Vec<(u16, f32)>> = OnceLock::new();
    TAPS.get_or_init(|| {
        let rate = SAMPLE_RATE as f64 / 2.0;
        let rt60 = crate::tune("room_rt60", 0.25);
        let spacing = crate::tune("room_spacing", 20.0); // one reflection per 20 half-rate samples: 600 a second
        let mut rng = 0x2545_f491u32;
        let mut taps = Vec::new();
        let mut energy = 0.0f64;
        let mut k = 0.004 * rate; // nothing in the first 4 ms
        while k + spacing < (0.30 * rate).min((ROOM_LEN - 2) as f64) {
            rng = xorshift(rng);
            let delay = k + (rng & 0xffff) as f64 / 65536.0 * spacing;
            rng = xorshift(rng);
            let sign = if rng & 0x8000 == 0 { 1.0 } else { -1.0 };
            let gain = sign * (-6.91 * delay / rate / rt60).exp();
            energy += gain * gain;
            taps.push((delay as u16, gain as f32));
            k += spacing;
        }
        let norm = 1.0 / energy.sqrt().max(1e-9);
        for t in taps.iter_mut() {
            t.1 = (t.1 as f64 * norm) as f32;
        }
        taps
    })
}

/// A small room. Every real recording carries a faint, diffuse tail of what was just said;
/// without it synthetic speech is bone-dry and its pauses are digital silence. Measured on
/// sentences never used for tuning, a quarter-second tail well below the voice raises the
/// predicted naturalness and leaves the phoneme error rate where it was. (A network of
/// feedback delay lines was tried first and measured worse than no room at all: the tail has
/// to be as featureless as noise.) The tail is computed at half the sample rate - walls absorb
/// the top end anyway - which keeps it cheap.
pub(crate) struct Room {
    /// Ring buffer plus `ROOM_BLOCK` guard slots mirroring `buf[0..ROOM_BLOCK]` so 4-sample
    /// blocked reads never wrap mid-block while keeping the buffer in 16 KB (L1-resident).
    buf: Box<[f32; ROOM_LEN + ROOM_BLOCK]>,
    taps: &'static [(u16, f32)],
    pos: usize,
    wet: f64,
    damp: f64,
    lp: f64,
    prev: f64,
    /// Running level of the tail (to know when it has died away).
    level: f64,
}

impl Room {
    /// `amount`: 0 = dry, 0.25 = the default (tail 24 dB below the voice), 0.5 = 18 dB
    /// below, 1 = 12 dB below.
    pub(crate) fn new(amount: f64) -> Room {
        Room {
            buf: Box::new([0.0; ROOM_LEN + ROOM_BLOCK]),
            taps: room_taps(),
            pos: 0,
            wet: amount * 2.0 * 10f64.powf(-18.0 / 20.0),
            damp: crate::tune("room_damp", 0.0),
            lp: 0.0,
            prev: 0.0,
            level: 0.0,
        }
    }

    /// Adds the room's tail onto one full 120-sample control frame in-place, processing 4
    /// half-rate samples per tap pass (4x fewer tap reads and random lookups, bit-exact).
    #[inline(never)]
    pub(crate) fn add_frame(&mut self, frame: &mut [f64; SAMPLES_PER_FRAME]) {
        const HALF_FRAME: usize = SAMPLES_PER_FRAME / 2; // 60 = 15 * ROOM_BLOCK
        let buf = &mut *self.buf;
        let taps = self.taps;
        let wet = self.wet;
        let damp = self.damp;
        let mut lp = self.lp;
        let mut prev = self.prev;
        let mut level = self.level;
        let mut pos = self.pos;

        let mut h = 0usize;
        while h < HALF_FRAME {
            // Downsample 8 full-rate samples into 4 half-rate samples and write to ring.
            let p0 = (pos + 1) & (ROOM_LEN - 1);
            for j in 0..ROOM_BLOCK {
                let s_idx = 2 * (h + j);
                let x_half = (frame[s_idx] + frame[s_idx + 1]) * 0.5;
                let x_in = if damp > 0.0 {
                    lp += damp * (x_half - lp);
                    lp
                } else {
                    x_half
                };
                let dst = (p0 + j) & (ROOM_LEN - 1);
                let xf = x_in as f32;
                buf[dst] = xf;
                if dst < ROOM_BLOCK {
                    buf[dst + ROOM_LEN] = xf;
                }
            }
            pos = (pos + ROOM_BLOCK) & (ROOM_LEN - 1);

            // Convolve 6 consecutive half-rate outputs per tap in explicit scalar locals (delay >= 48 > 6).
            let (mut y0, mut y1, mut y2, mut y3, mut y4, mut y5) =
                (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for &(delay, gain) in taps {
                let base = (p0 + ROOM_LEN - delay as usize) & (ROOM_LEN - 1);
                let s = &buf[base..base + ROOM_BLOCK];
                y0 += s[0] * gain;
                y1 += s[1] * gain;
                y2 += s[2] * gain;
                y3 += s[3] * gain;
                y4 += s[4] * gain;
                y5 += s[5] * gain;
            }

            let tails = [y0 as f64, y1 as f64, y2 as f64, y3 as f64, y4 as f64, y5 as f64];
            for (j, &tail) in tails.iter().enumerate() {
                let s_idx = 2 * (h + j);
                frame[s_idx] += prev * wet;
                frame[s_idx + 1] += (prev + tail) * 0.5 * wet;
                prev = tail;
                level = level * 0.998 + tail.abs() * 0.002;
            }
            h += ROOM_BLOCK;
        }

        self.pos = pos;
        self.lp = lp;
        self.prev = prev;
        self.level = level;
    }
}

/// Running filter / oscillator state, carried across calls so audio can be streamed gaplessly.
#[derive(Clone, Copy)]
struct State {
    glot_phase: f64,
    sub_harm_toggle: f64,
    /// This glottal cycle's own deviation in length, strength, and pulse warmth (drawn anew every cycle).
    cyc_jit: f64,
    cyc_shim: f64,
    cyc_shape: f64,
    /// Memory of the closing-edge shelf on the voiced source (x1, x2, y1, y2).
    edge: [f64; 4],
    /// One-pole/one-zero spectral tilt state on the voiced glottal source.
    tilt_x: f64,
    tilt_y: f64,
    /// Harmonic softening and glottal air bandpass histories.
    soften: [f64; 2],
    leak: [f64; 2],
    /// Smoothed cycle gain.
    cur_cyc_gain: f64,
    /// The simulated folds (the `folds` setting) and the running mean of their flow.
    fold: Voicing,
    fold_flow_mean: f64,
    flt_phase1: f64,
    flt_phase2: f64,
    flt_phase3: f64,
    vib_phase: f64,
    jitter_walk: f64,
    shimmer_walk: f64,
    rng: u32,
    nm1_1: f64,
    nm1_2: f64,
    nz_x1: f64,
    nz_x2: f64,
    y1_1: f64,
    y1_2: f64,
    y2_1: f64,
    y2_2: f64,
    y3_1: f64,
    y3_2: f64,
    y4_1: f64,
    y4_2: f64,
    y5_1: f64,
    y5_2: f64,
    y6_1: f64,
    /// The resonators above the articulated formants.
    up_y1: [f64; UPPER_MAX],
    up_y2: [f64; UPPER_MAX],
    /// High-pass (four transposed direct-form-II biquads) keeping only the top of upper resonators.
    up_hp: [[f64; 2]; 4],
    /// High-pass state of the breath noise in the top octave.
    top_x1: f64,
    top_x2: f64,
    top_y1: f64,
    top_y2: f64,
    y6_2: f64,
    p2_1: f64,
    p2_2: f64,
    p3_1: f64,
    p3_2: f64,
    pir_x1: f64,
    pir_x2: f64,
    pir_y1: f64,
    pir_y2: f64,
    muc1: f64,
    muc2: f64,
    vb1: f64,
    vb2: f64,
    ch1: f64,
    ch2: f64,
    fr1_x1: f64,
    fr1_x2: f64,
    fr1_y1: f64,
    fr1_y2: f64,
    fr2_x1: f64,
    fr2_x2: f64,
    fr2_y1: f64,
    fr2_y2: f64,
    asp_lp: f64,
    asp_lp2: f64,
    /// Two-section frication high-pass state: [x1, x2, y1, y2] per section.
    hp: [[f64; 4]; 2],
    /// Memory of the ceiling on the frication noise (two transposed direct-form-II sections).
    flp: [[f64; 2]; 2],
    /// Phase of the whistled tone, and the slow wander of its level.
    tone_phase: f64,
    tone_drift: f64,
    hnm_prev: f64,
    hnm_lp: f64,
    prev_par_in: f64,
    prev_oral: f64,
    eq_z: [[f64; 2]; TONE_BANDS],
    ap_z: [[f64; 2]; 4],
    /// Whether the previous frame was a stop burst (to find the instant of release).
    prev_burst: bool,
    /// True once the entire voiced-tract filter chain has decayed to zero with no voiced drive.
    voiced_quiet: bool,
    /// Which pulse of the open-quotient bank the current glottal cycle uses.
    oq_idx: usize,
    /// Subglottal (windpipe) pole-zero pair.
    tr_x1: f64,
    tr_x2: f64,
    tr_y1: f64,
    tr_y2: f64,
    dc_x1: f64,
    dc_y1: f64,
}

impl State {
    fn new() -> State {
        State {
            glot_phase: 0.0,
            sub_harm_toggle: 1.0,
            cyc_jit: 0.0,
            cyc_shim: 0.0,
            cyc_shape: 0.0,
            edge: [0.0; 4],
            tilt_x: 0.0,
            tilt_y: 0.0,
            soften: [0.0; 2],
            leak: [0.0; 2],
            cur_cyc_gain: 1.0,
            fold: Voicing::default(),
            fold_flow_mean: 0.0,
            flt_phase1: 0.0,
            flt_phase2: 0.27,
            flt_phase3: 0.61,
            vib_phase: 0.0,
            jitter_walk: 0.0,
            shimmer_walk: 0.0,
            rng: 0x564F_4943,
            nm1_1: 0.0,
            nm1_2: 0.0,
            nz_x1: 0.0,
            nz_x2: 0.0,
            y1_1: 0.0,
            y1_2: 0.0,
            y2_1: 0.0,
            y2_2: 0.0,
            y3_1: 0.0,
            y3_2: 0.0,
            y4_1: 0.0,
            y4_2: 0.0,
            y5_1: 0.0,
            y5_2: 0.0,
            y6_1: 0.0,
            up_y1: [0.0; UPPER_MAX],
            up_y2: [0.0; UPPER_MAX],
            up_hp: [[0.0; 2]; 4],
            top_x1: 0.0,
            top_x2: 0.0,
            top_y1: 0.0,
            top_y2: 0.0,
            y6_2: 0.0,
            p2_1: 0.0,
            p2_2: 0.0,
            p3_1: 0.0,
            p3_2: 0.0,
            pir_x1: 0.0,
            pir_x2: 0.0,
            pir_y1: 0.0,
            pir_y2: 0.0,
            muc1: 0.0,
            muc2: 0.0,
            vb1: 0.0,
            vb2: 0.0,
            ch1: 0.0,
            ch2: 0.0,
            fr1_x1: 0.0,
            fr1_x2: 0.0,
            fr1_y1: 0.0,
            fr1_y2: 0.0,
            fr2_x1: 0.0,
            fr2_x2: 0.0,
            fr2_y1: 0.0,
            fr2_y2: 0.0,
            asp_lp: 0.0,
            asp_lp2: 0.0,
            hp: [[0.0; 4]; 2],
            flp: [[0.0; 2]; 2],
            tone_phase: 0.0,
            tone_drift: 0.0,
            hnm_prev: 0.0,
            hnm_lp: 0.0,
            prev_par_in: 0.0,
            prev_oral: 0.0,
            eq_z: [[0.0; 2]; TONE_BANDS],
            ap_z: [[0.0; 2]; 4],
            prev_burst: false,
            voiced_quiet: true,
            oq_idx: 16,
            tr_x1: 0.0,
            tr_x2: 0.0,
            tr_y1: 0.0,
            tr_y2: 0.0,
            dc_x1: 0.0,
            dc_y1: 0.0,
        }
    }

    fn clear_frication(&mut self) {
        self.fr1_x1 = 0.;
        self.fr1_x2 = 0.;
        self.fr2_x1 = 0.;
        self.fr2_x2 = 0.;
        self.fr1_y1 = 0.;
        self.fr1_y2 = 0.;
        self.fr2_y1 = 0.;
        self.fr2_y2 = 0.;
        self.hp = [[0.; 4]; 2];
        self.flp = [[0.; 2]; 2];
    }

    #[inline]
    fn voiced_is_silent(&self, tone_eq_n: usize) -> bool {
        let e = self.tilt_y.abs()
            + self.soften[0].abs() + self.soften[1].abs()
            + self.edge[2].abs()
            + self.edge[3].abs()
            + self.nm1_1.abs()
            + self.nm1_2.abs()
            + self.tr_y1.abs()
            + self.tr_y2.abs()
            + self.y1_1.abs()
            + self.y1_2.abs()
            + self.y2_1.abs()
            + self.y2_2.abs()
            + self.y3_1.abs()
            + self.y3_2.abs()
            + self.y4_1.abs()
            + self.y4_2.abs()
            + self.y5_1.abs()
            + self.y5_2.abs()
            + self.y6_1.abs()
            + self.y6_2.abs()
            + self.pir_y1.abs()
            + self.pir_y2.abs()
            + self.p2_1.abs()
            + self.p2_2.abs()
            + self.p3_1.abs()
            + self.p3_2.abs()
            + self.muc1.abs()
            + self.muc2.abs()
            + self.ch1.abs()
            + self.ch2.abs()
            + self.vb1.abs()
            + self.vb2.abs()
            + self.top_y1.abs()
            + self.top_y2.abs();
        if e >= 1e-12 {
            return false;
        }
        for h in &self.up_hp {
            if h[0].abs() + h[1].abs() >= 1e-12 {
                return false;
            }
        }
        for z in &self.eq_z[..tone_eq_n] {
            if z[0].abs() + z[1].abs() >= 1e-12 {
                return false;
            }
        }
        for z in &self.ap_z {
            if z[0].abs() + z[1].abs() >= 1e-12 {
                return false;
            }
        }
        true
    }

    #[inline]
    fn clear_voiced(&mut self) {
        self.tilt_x = 0.0;
        self.tilt_y = 0.0;
        self.soften = [0.0; 2];
        self.leak = [0.0; 2];
        self.edge = [0.0; 4];
        self.nm1_1 = 0.0;
        self.nm1_2 = 0.0;
        self.nz_x1 = 0.0;
        self.nz_x2 = 0.0;
        self.tr_x1 = 0.0;
        self.tr_x2 = 0.0;
        self.tr_y1 = 0.0;
        self.tr_y2 = 0.0;
        self.y1_1 = 0.0;
        self.y1_2 = 0.0;
        self.y2_1 = 0.0;
        self.y2_2 = 0.0;
        self.y3_1 = 0.0;
        self.y3_2 = 0.0;
        self.y4_1 = 0.0;
        self.y4_2 = 0.0;
        self.y5_1 = 0.0;
        self.y5_2 = 0.0;
        self.y6_1 = 0.0;
        self.y6_2 = 0.0;
        self.up_y1 = [0.0; UPPER_MAX];
        self.up_y2 = [0.0; UPPER_MAX];
        self.up_hp = [[0.0; 2]; 4];
        self.top_x1 = 0.0;
        self.top_x2 = 0.0;
        self.top_y1 = 0.0;
        self.top_y2 = 0.0;
        self.pir_x1 = 0.0;
        self.pir_x2 = 0.0;
        self.pir_y1 = 0.0;
        self.pir_y2 = 0.0;
        self.prev_oral = 0.0;
        self.prev_par_in = 0.0;
        self.p2_1 = 0.0;
        self.p2_2 = 0.0;
        self.p3_1 = 0.0;
        self.p3_2 = 0.0;
        self.muc1 = 0.0;
        self.muc2 = 0.0;
        self.ch1 = 0.0;
        self.ch2 = 0.0;
        self.vb1 = 0.0;
        self.vb2 = 0.0;
        self.eq_z = [[0.0; 2]; TONE_BANDS];
        self.ap_z = [[0.0; 2]; 4];
        self.voiced_quiet = true;
    }
}

/// One band of the tone equalizer (RBJ cookbook shelf / peaking filter), as
/// `[b0, b1, b2, a1, a2]` normalised by a0.
fn tone_band(index: usize, gain_db: f64) -> [f64; 5] {
    let fs = SAMPLE_RATE as f64;
    let a = 10f64.powf(gain_db / 40.0);
    let last = TONE_BANDS - 1;
    // shelves at the ends, bells sized to reach their neighbours in between
    let (f, q) = if index == 0 {
        (180.0, 0.707)
    } else if index == last {
        (6800.0, 0.707)
    } else {
        let width = (TONE_BANDS_HZ[index + 1] - TONE_BANDS_HZ[index - 1]) / 2.0;
        (TONE_BANDS_HZ[index], (TONE_BANDS_HZ[index] / width * 0.75).max(0.7))
    };
    let w0 = TAU * f / fs;
    let (sin_w, cos_w) = (w0.sin(), w0.cos());
    let alpha = sin_w / (2.0 * q);
    let (b0, b1, b2, a0, a1, a2);
    if index == 0 || index == last {
        let s = if index == 0 { 1.0 } else { -1.0 }; // low shelf / high shelf
        let k = 2.0 * a.sqrt() * alpha;
        b0 = a * ((a + 1.0) - s * (a - 1.0) * cos_w + k);
        b1 = s * 2.0 * a * ((a - 1.0) - s * (a + 1.0) * cos_w);
        b2 = a * ((a + 1.0) - s * (a - 1.0) * cos_w - k);
        a0 = (a + 1.0) + s * (a - 1.0) * cos_w + k;
        a1 = -s * 2.0 * ((a - 1.0) + s * (a + 1.0) * cos_w);
        a2 = (a + 1.0) + s * (a - 1.0) * cos_w - k;
    } else {
        b0 = 1.0 + alpha * a;
        b1 = -2.0 * cos_w;
        b2 = 1.0 - alpha * a;
        a0 = 1.0 + alpha / a;
        a1 = -2.0 * cos_w;
        a2 = 1.0 - alpha / a;
    }
    [b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0]
}

/// The simulated folds for a voice: its settings turned into what a speaker does with a
/// larynx. The open quotient becomes how far apart the folds are held, `closure` and
/// `warmth` how much they close like a zip instead of all at once, breathiness a gap that
/// stays open. The larynxes asked for most recently are kept (calibrating one takes a
/// couple of milliseconds).
fn larynx_for(cfg: &VoiceConfig) -> Arc<Larynx> {
    /// A calibrated larynx and what it was calibrated for: drive, gender, pitch.
    type Kept = (Drive, Gender, u64, Arc<Larynx>);
    static RECENT: Mutex<Vec<Kept>> = Mutex::new(Vec::new());
    let female = cfg.gender == Gender::Female;
    // The usual drive of each voice: lung pressure (Pa), half the gap at rest, the zip and
    // the peel (m). Starting from the values at which the simulated source has the spectrum
    // of the equation pulse (examples/folds.rs spectrum), a search kept what the naturalness
    // predictor and the phoneme recognizer liked best on 14 sentences. The female folds
    // close all at once at their usual setting - any zip at all measured worse; lowering
    // `closure` or raising `warmth` adds some - and both voices peel apart over nearly half
    // a millimetre: without that the pulse has two sharp edges, and loses 0.2 on the
    // predictor.
    let (pressure, gap, zip, softer, peel, closure, warmth) = if female {
        (800.0, 0.118e-3, 0.0, 0.04e-3, 0.40e-3, crate::config::FEMALE_CLOSURE, 0.62)
    } else {
        (750.0, 0.099e-3, 0.065e-3, 0.12e-3, 0.54e-3, crate::config::MALE_CLOSURE, 0.56)
    };
    let usual = Drive {
        tension: 1.0,
        pressure: crate::tune("fold_ps", pressure),
        // (held closer than this the folds stay shut, further apart they only flutter)
        gap: clamp(crate::tune("fold_gap", gap) + crate::tune("fold_gap_oq", 1.5e-3) * (clamp(cfg.open_quotient, 0.5, 0.74) - 0.66), -0.05e-3, 0.35e-3),
        zip: {
            let sharper = clamp((cfg.closure - closure) / (1.0 - closure), 0.0, 1.0);
            crate::tune("fold_zip", zip) * (1.0 - sharper)
                + softer * (clamp(closure - cfg.closure, 0.0, 1.0) + 0.5 * clamp(cfg.warmth - warmth, 0.0, 1.0))
        },
        peel: crate::tune("fold_peel", peel),
        leak: crate::tune("fold_leak", if female { 6.0e-6 } else { 4.2e-6 }) * clamp(cfg.breathiness, 0.0, 0.85),
    };
    let pitch = clamp(cfg.pitch_hz * if female { 1.0 } else { 0.94 }, 60.0, 350.0);
    let mut recent = RECENT.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(i) = recent.iter().position(|(d, g, f, _)| *d == usual && *g == cfg.gender && *f == pitch.to_bits()) {
        let entry = recent.remove(i);
        let larynx = entry.3.clone();
        recent.push(entry);
        return larynx;
    }
    if recent.len() >= 4 {
        recent.remove(0);
    }
    let mut folds = if female { Folds::FEMALE } else { Folds::MALE };
    folds.inertance = crate::tune("fold_inertance", folds.inertance);
    let damp = crate::tune("fold_damp", 1.0);
    folds.r1 *= damp;
    folds.r2 *= damp;
    folds.collision = crate::tune("fold_collision", folds.collision);
    folds.kc *= crate::tune("fold_coupling", 1.0);
    folds.d1 *= crate::tune("fold_thick", 1.0);
    let standard = Drive { tension: 1.0, pressure, gap, zip, peel, leak: 1.0e-6 };
    let larynx = Arc::new(Larynx::new(folds, usual, standard, SAMPLE_RATE as f64, pitch));
    recent.push((usual, cfg.gender, pitch.to_bits(), larynx.clone()));
    larynx
}

/// A second-order high-pass at `w0` (radians per sample) with quality `q`, as
/// `y = b0 (x - 2 x1 + x2) - a1 y1 - a2 y2`: returns (b0, a1, a2).
fn high_pass(w0: f64, q: f64) -> (f64, f64, f64) {
    let (sin_w, cos_w) = (w0.sin(), w0.cos());
    let alpha = sin_w / (2.0 * q);
    let a0 = 1.0 + alpha;
    ((1.0 + cos_w) * 0.5 / a0, -2.0 * cos_w / a0, (1.0 - alpha) / a0)
}

/// A second-order low-pass at `w0` (radians per sample) with quality `q`, as
/// `y = b0 (x + 2 x1 + x2) - a1 y1 - a2 y2`: returns (b0, a1, a2).
fn low_pass(w0: f64, q: f64) -> (f64, f64, f64) {
    let (sin_w, cos_w) = (w0.sin(), w0.cos());
    let alpha = sin_w / (2.0 * q);
    let a0 = 1.0 + alpha;
    ((1.0 - cos_w) * 0.5 / a0, -2.0 * cos_w / a0, (1.0 - alpha) / a0)
}

/// Gain that brings a signal with the given absolute peak to 0.86 full scale, limited so
/// quiet passages are not blown up (max ×3.2) and loud ones not crushed (min ×0.65).
pub fn normalization_gain(peak_abs: f64) -> f64 {
    if peak_abs > 0.001 {
        clamp(0.86 / peak_abs, 0.65, 3.2)
    } else {
        1.0
    }
}

#[inline(always)]
fn xorshift(mut x: u32) -> u32 {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    x
}

/// Stateful renderer for one utterance. Owns the control frames; rendering writes the
/// measured loudness of every frame back into `Frame::rms` (useful for lip-sync).
pub struct Renderer {
    frames: Vec<Frame>,
    motion: Vec<source::Motion>,
    source_mix: f64,
    detail: Option<tract_filter::Filter>,
    phonation: Option<Box<phonation::Source>>,
    frame_idx: usize,
    tail_frames_left: u32,
    done: bool,
    is_female: bool,
    base_ref_f0: f64,
    f4_base: f64,
    b4_hz: f64,
    a5c: f64,
    b5c: f64,
    c5c: f64,
    f6: Option<(f64, f64, f64)>,
    /// (a, b, c) of the resonators above the articulated formants, and how many are in use.
    upper: [(f64, f64, f64); UPPER_MAX],
    upper_n: usize,
    /// How much of their output above 5.2 kHz is mixed in, and the high-pass that selects it.
    upper_gain: f64,
    upper_hp: [(f64, f64, f64); 4],
    /// The pulses for this voice's closing sharpness (`closure`).
    pulses: Arc<PulseRow>,
    /// Gain of the parallel F2/F3 tap (see `render`).
    presence_tap: f64,
    /// Cycle-to-cycle variation of the pulses' length and strength (standard deviations).
    cyc_jit_sd: f64,
    cyc_shim_sd: f64,
    /// High shelf on the voiced source alone (b0, b1, b2, a1, a2), if any: see `new`.
    edge: Option<[f64; 5]>,
    /// The simulated vocal folds, if the voice uses them instead of the pulse tables.
    larynx: Option<Arc<Larynx>>,
    /// Breath noise of the top octave: gain and its high-pass.
    top_gain: f64,
    top_hp: (f64, f64, f64),
    pir_b1: f64,
    pir_b2: f64,
    pir_a1: f64,
    pir_a2: f64,
    pir_norm: f64,
    muc_pole: f64,
    muc_gain: f64,
    fnp: f64,
    r_np: f64,
    np_a1: f64,
    np_a2: f64,
    avb_c: f64,
    bvb: f64,
    cvb: f64,
    a_ch: f64,
    b_ch: f64,
    c_ch: f64,
    warmth: f64,
    hnm_air_gain: f64,
    /// The voice's own open quotient; the cycle-by-cycle value moves around it.
    oq_base: f64,
    /// Open quotient gained per semitone above the base pitch.
    pitch_oq: f64,
    /// Coupling of the airway below the glottis (0..1).
    subglottal: f64,
    chest_mix: f64,
    roughness: f64,
    vibrato_depth: f64,
    out_gain: f64,
    /// Scale of the per-frame loudness written back into the frames (see `set_energy_scale`).
    energy_scale: f64,
    /// Whether the man's voice gets the speech source tilt (off for vocal sounds).
    speech_tilt: bool,
    /// Compacted active bands of the tone equalizer for the voiced sound, and how many are active.
    tone_eq: [[f64; 5]; TONE_BANDS],
    tone_eq_n: usize,
    st: State,
    room: Room,
    room_on: bool,
    silent_tail: Frame,
}

fn silent_tail_frame(base_ref_f0: f64) -> Frame {
    Frame {
        t_sec: 0.0,
        clause_idx: -1,
        micro_f0: 0.0,
        source_pitch_offset_hz: 0.,
        f0: base_ref_f0 * 0.92,
        f1: 500.0,
        f2: 1480.0,
        f3: 2480.0,
        b1: 110.0,
        b2: 130.0,
        b3: 185.0,
        av: 0.0,
        ah: 0.0,
        af: 0.0,
        avb: 0.0,
        nasal: 0.0,
        oral_seal: 0.0,
        fnz: 500.0,
        lax: 0.5,
        creak: 0.0,
        fric_f1: 2000.0,
        fric_b1: 1000.0,
        fric_f2: 4500.0,
        fric_b2: 1500.0,
        fric_g1: 0.0,
        fric_g2: 0.0,
        fric_hp: 0.0,
        fric_lp: 0.0,
        tone_hz: 1500.0,
        tone: 0.0,
        is_closure: false,
        is_burst: false,
        stress: 0,
        jaw: 0.04,
        t_h: 0.45,
        t_f: 0.50,
        t_tip: 0.15,
        lip_r: 0.04,
        lip_s: 0.0,
        lip_c: 0.16,
        velum: 0.0,
        phone: Ph::SIL,
        word: -1,
        rms: 0.0,
    }
}

impl Renderer {
    /// Only physical speech gets the learnt drive. Songs and vocal effects
    /// supply their own source envelopes to the general frame renderer.
    pub(crate) fn speech(frames: Vec<Frame>, cfg: &VoiceConfig) -> Renderer {
        let mut renderer = Self::new(frames, cfg);
        renderer.motion = source::contour(&mut renderer.frames, cfg);
        if !renderer.motion.is_empty() {
            renderer.source_mix = cfg.expressiveness.clamp(0.0, 1.0);
            if cfg.tract_detail > 0.0 {
                sustain::apply(&renderer.frames, &mut renderer.motion, cfg);
                delivery::apply(&renderer.frames, &mut renderer.motion, cfg);
                drive::apply(&mut renderer.frames, &mut renderer.motion, cfg);
                vibration::apply(&renderer.frames, &mut renderer.motion, cfg);
                renderer.detail = Some(tract_filter::Filter::new(cfg));
                // Carry the actual pitch gesture through scripts and into
                // harmonic processing. Keep the neural inputs as trained.
                for (f, m) in renderer.frames.iter_mut().zip(&renderer.motion) {
                    f.source_pitch_offset_hz = m.pitch_offset_hz;
                }
                if !cfg.folds {
                    renderer.phonation = Some(Box::new(phonation::Source::new(cfg, &renderer)));
                }
            }
        }
        renderer
    }

    pub fn new(frames: Vec<Frame>, cfg: &VoiceConfig) -> Renderer {
        let fs = SAMPLE_RATE as f64;
        let inv_fs = 1.0 / fs;
        let female = cfg.gender == Gender::Female;
        let formant_scale = cfg.tract_scale();
        let f1_scale = 1.0 + (formant_scale - 1.0) * if female { 0.88 } else { 0.75 };

        let breathiness = clamp(cfg.breathiness, 0.0, 0.85);
        let warmth = clamp(cfg.warmth, 0.0, 1.0);
        let chest_resonance = clamp(cfg.chest_resonance, 0.0, 1.0);
        let roughness = clamp(cfg.roughness, 0.0, 0.75);
        let vibrato = clamp(cfg.vibrato, 0.0, 1.0);
        let base_ref_f0 = cfg.pitch_hz;

        let [(f4_base, b4_hz), (f5_hz, b5_hz)] = upper_formants(cfg);
        let f6_hz = if female { 0.0 } else { 4489.0 } * (1.0 + (formant_scale - 1.0) * 0.72) * cfg.formants[4];
        let r6 = (-PI * 380.0 * formant_scale * inv_fs).exp();
        let b6c = 2.0 * r6 * (TAU * f6_hz * inv_fs).cos();
        let c6c = -r6 * r6;
        let a6c = 1.0 - b6c - c6c;
        let has_f6 = f6_hz > 100.0;

        // Air: the resonances above the articulated formants (`air`). A vocal tract resonates
        // about every 1000 Hz (a 17.5 cm tract) all the way up; a cascade that stops at F5/F6
        // has nothing above them, so its vowels are 30 dB short of a real voice's above 5 kHz
        // (tools/vowel_bands.py). Six more resonators continue the series, as a side branch:
        // only what they add above 5.2 kHz is mixed in, so the spectrum below, which
        // everything else is balanced against, stays as it is. Because the branch hangs off
        // the tract, the top band moves with the articulation as a real voice's does.
        let air = clamp(cfg.air, 0.0, 1.0);
        let mut upper = [(1.0, 0.0, 0.0); UPPER_MAX];
        let mut upper_n = 0usize;
        if air > 0.0 {
            let spacing = 1000.0 * (1.0 + (formant_scale - 1.0) * 0.72);
            let first = if has_f6 { f6_hz } else { f5_hz } + spacing;
            for k in 0..UPPER_MAX {
                let f = first + spacing * k as f64;
                if f > 0.47 * fs {
                    break; // past the top of the band: leave it out
                }
                let r = (-PI * (700.0 + 0.08 * (f - 5000.0).max(0.0)) * inv_fs).exp();
                let b = 2.0 * r * (TAU * f * inv_fs).cos();
                let c = -r * r;
                upper[upper_n] = (1.0 - b - c, b, c);
                upper_n += 1;
            }
        }
        // 1 = the level measured in real speakers; the scale is squared so that the lower
        // half of the control stays subtle.
        let upper_gain = crate::tune("air_gain", if female { 0.3 } else { 0.2 }) * air * air;
        // Above about 7 kHz a voice is breath noise, not harmonics (tools/harmonicity.py):
        // a shelf of noise that follows the voicing, heard past the tract.
        let top_gain = crate::tune("top_gain", if female { 0.006 } else { 0.003 }) * air * air;
        let top_hp = high_pass(TAU * crate::tune("top_cut", if female { 9500.0 } else { 7500.0 }) * inv_fs, HIGH_PASS_Q);
        // (eighth order: what leaks through below the cut-off would add to, or cancel, the
        // formants there)
        let upper_hp: [(f64, f64, f64); 4] = {
            let w0 = TAU * crate::tune("upper_cut", 4400.0) * inv_fs;
            [0.5098, 0.6013, 0.9000, 2.5629].map(|q| high_pass(w0, q))
        };

        let r5 = (-PI * b5_hz * inv_fs).exp();
        let b5c = 2.0 * r5 * (TAU * f5_hz * inv_fs).cos();
        let c5c = -r5 * r5;
        let a5c = 1.0 - b5c - c5c;

        // Piriform-fossa side-branch anti-resonance (~4.4 kHz male / ~4.8 kHz female).
        let f_pir_hz = clamp(
            if female { 4780.0 } else { 4420.0 } * (1.0 + (formant_scale - 1.0) * 0.50),
            3800.0,
            5600.0,
        );
        let cos_pir = (TAU * f_pir_hz * inv_fs).cos();
        let r_pir_z = crate::tune("pir_z", if female { 0.82 } else { 0.86 });
        let r_pir_p = 0.79;
        let pir_b1 = -2.0 * r_pir_z * cos_pir;
        let pir_b2 = r_pir_z * r_pir_z;
        let pir_a1 = -2.0 * r_pir_p * cos_pir;
        let pir_a2 = r_pir_p * r_pir_p;
        let pir_norm = (1.0 + pir_a1 + pir_a2) / (1.0 + pir_b1 + pir_b2).max(0.15);

        // Soft-tissue roll-off (~5 kHz two-pole low-pass on the voiced path).
        // (This and the notch above leave the vowels 6-20 dB short of two 24 kHz reference
        // voices between 3.3 and 6 kHz. Opening them up matched the references and scored
        // lower: the synthesizer's own top end is noise where a voice has harmonics.)
        let muc_cut_hz = crate::tune("muc_cut", if female { 5750.0 } else { 5150.0 });
        let muc_pole = (-TAU * muc_cut_hz * inv_fs).exp();
        let muc_gain = 1.0 - muc_pole;

        // Nasal pole (the low "murmur" resonance of the nose) and its companion zero.
        let fnp = 270.0 * f1_scale;
        let r_np = (-PI * 100.0 * inv_fs).exp();
        let np_a1 = -2.0 * r_np * (TAU * fnp * inv_fs).cos();
        let np_a2 = r_np * r_np;

        // Voice bar (~175 Hz) heard through the cheeks during voiced closures.
        let fvb_hz = 175.0 * f1_scale;
        let rvb = (-PI * 72.0 * inv_fs).exp();
        let bvb = 2.0 * rvb * (TAU * fvb_hz * inv_fs).cos();
        let cvb = -rvb * rvb;
        let avb_c = 1.0 - bvb - cvb;

        // Sub-glottal chest resonator tuned just above the fundamental.
        let f_chest = clamp(base_ref_f0 * 1.04, 86.0, 255.0);
        let b_chest = clamp(base_ref_f0 * 0.62, 62.0, 155.0);
        let r_ch = (-PI * b_chest * inv_fs).exp();
        let b_ch = 2.0 * r_ch * (TAU * f_chest * inv_fs).cos();
        let c_ch = -r_ch * r_ch;
        let a_ch = 1.0 - b_ch - c_ch;

        let done = frames.is_empty();
        // (a breathy man's voice holds the glottis open for longer; in a woman's that
        // only cost naturalness, on top of what her higher open quotient already gives;
        // the male LF table also closes slightly crisper than the nominal setting)
        let oq_base = clamp(
            cfg.open_quotient
                + if female { 0.0 } else { -0.03 }
                + crate::tune("breathy_oq", if female { 0.0 } else { 0.05 }) * crate::config::breathy_excess(breathiness),
            0.5,
            0.8,
        );
        let (tone_eq, tone_eq_n) = {
            let mut tone = cfg.effective_tone();
            let nat_eq = crate::tune("nat_eq", 1.0);
            if nat_eq != 0.0 {
                // Per-gender voiced-path spectral calibration compensating cascade F1-skirt
                // excess (1-2.2 kHz) and matching natural chest warmth and upper presence.
                const MALE_BASE_EQ: [f64; TONE_BANDS] =
                    [4.02, 2.27, 0.28, -1.79, -2.35, -1.32, -0.27, -0.19, -0.59, -1.08];
                const FEMALE_BASE_EQ: [f64; TONE_BANDS] =
                    [0.15, 1.80, 1.14, -1.31, -2.04, -0.60, 1.48, 1.86, 2.38, 3.17];
                let base = if female { &FEMALE_BASE_EQ } else { &MALE_BASE_EQ };
                for (t, &b) in tone.iter_mut().zip(base.iter()) {
                    *t += b * nat_eq;
                }
            }
            let mut bands = [[1.0, 0.0, 0.0, 0.0, 0.0]; TONE_BANDS];
            let mut count = 0usize;
            for (i, &g) in tone.iter().enumerate() {
                if g.abs() > 0.05 {
                    bands[count] = tone_band(i, g);
                    count += 1;
                }
            }
            (bands, count)
        };

        Renderer {
            frames,
            motion: Vec::new(),
            source_mix: 0.0,
            detail: None,
            phonation: None,
            frame_idx: 0,
            tail_frames_left: 2,
            done,
            is_female: female,
            base_ref_f0,
            f4_base,
            b4_hz,
            a5c,
            b5c,
            c5c,
            f6: if has_f6 { Some((a6c, b6c, c6c)) } else { None },
            upper,
            upper_n,
            upper_gain,
            upper_hp,
            pulses: pulse_row((clamp(cfg.closure, 0.0, 1.0) * (CLOSURE_STEPS - 1) as f64).round() as usize),
            // The tap was put in to brighten the second and third formants under a soft
            // pulse. The female voice is better without it on both scores, and its balance
            // then matches the reference voice (H1-A3); the male voice keeps it.
            presence_tap: crate::tune("par_tap", if female { 0.0 } else { 1.0 }),
            // No two cycles of a real voice are alike: each is a little longer or shorter
            // and a little stronger or weaker than the last (0.4% and 3% in the male voice).
            // The slow drift that was there before is not the same thing: it leaves every
            // harmonic razor-sharp. The female voice has none: its harmonics already stand
            // no further above the noise between them than a real voice's
            // (tools/harmonicity.py), and there the variation only cost clarity.
            cyc_jit_sd: crate::tune("cyc_jit", 0.0),
            cyc_shim_sd: crate::tune("cyc_shim", 0.0),
            larynx: cfg.folds.then(|| larynx_for(cfg)),
            edge: {
                // The closing edge of a real pulse is sharper than its return phase alone
                // gives: harmonics, not only breath, reach the top band. Applied with the
                // `air` setting, which is what lets that band through.
                let db = crate::tune("edge_db", 10.0) * air;
                (db.abs() > 0.01).then(|| {
                    let a = 10f64.powf(db / 40.0);
                    let w0 = TAU * crate::tune("edge_hz", 5500.0) * inv_fs;
                    let (sin_w, cos_w) = (w0.sin(), w0.cos());
                    let alpha = sin_w * 0.5 * 2f64.sqrt();
                    let k = 2.0 * a.sqrt() * alpha;
                    let a0 = (a + 1.0) - (a - 1.0) * cos_w + k;
                    [
                        a * ((a + 1.0) + (a - 1.0) * cos_w + k) / a0,
                        -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w) / a0,
                        a * ((a + 1.0) + (a - 1.0) * cos_w - k) / a0,
                        2.0 * ((a - 1.0) - (a + 1.0) * cos_w) / a0,
                        ((a + 1.0) - (a - 1.0) * cos_w - k) / a0,
                    ]
                })
            },
            top_gain,
            top_hp,
            pir_b1,
            pir_b2,
            pir_a1,
            pir_a2,
            pir_norm,
            muc_pole,
            muc_gain,
            fnp,
            r_np,
            np_a1,
            np_a2,
            avb_c,
            bvb,
            cvb,
            a_ch,
            b_ch,
            c_ch,
            warmth,
            // Breath noise that leaks through the glottis on every cycle; a voice without
            // it sounds like a buzzer.
            hnm_air_gain: if female { 0.11 } else { 0.15 }
                + breathiness * 0.22
                + crate::tune("breathy_hnm", 0.75) * crate::config::breathy_excess(breathiness),
            oq_base,
            pitch_oq: 0.015 * clamp(cfg.pitch_coupling, 0.0, 1.0),
            subglottal: clamp(cfg.subglottal, 0.0, 1.0),
            // (the male factor was 0.22: that put the fundamental 6 dB above the second
            // harmonic, where two real male speakers have it 2-3 dB below; tools/model_gaps.py)
            // ... and the female one 0.52: 9 dB between the first two harmonics where the
            // reference voice has 4)
            chest_mix: chest_resonance * if female { crate::tune("chest_f", 0.38) } else { crate::tune("chest_m", 0.035) },
            roughness,
            vibrato_depth: vibrato * 0.014,
            // Calibrated so conversational speech peaks around 0.55 without clipping.
            // (the simulated folds are a little quieter than the equation pulse for the same
            // settings; the whole is brought up so that both sources come out equally loud)
            out_gain: if female { 0.20 } else { 0.19 } * if cfg.folds { crate::tune("fold_level", 1.2) } else { 1.0 },
            energy_scale: 1.0,
            speech_tilt: true,
            tone_eq,
            tone_eq_n,
            st: {
                let mut st = State::new();
                st.oq_idx = oq_index(oq_base.min(0.74));
                st
            },
            room: Room::new(clamp(cfg.room, 0.0, 1.0)),
            room_on: cfg.room > 0.001,
            silent_tail: silent_tail_frame(base_ref_f0),
        }
    }

    pub fn frames(&self) -> &[Frame] {
        &self.frames
    }

    pub(crate) fn frames_mut(&mut self) -> &mut [Frame] {
        &mut self.frames
    }

    pub fn into_frames(self) -> Vec<Frame> {
        self.frames
    }

    pub fn is_done(&self) -> bool {
        self.done
    }

    /// Number of control frames rendered so far.
    pub fn frame_position(&self) -> usize {
        self.frame_idx
    }

    /// Synthesizes up to `frame_count` frames into `out` (120 samples each) and returns the
    /// number of samples written. After the last real frame two silent frames let the
    /// resonators ring out; then the renderer reports `is_done()`.
    pub fn render(&mut self, frame_count: usize, out: &mut [f32]) -> usize {
        let tables = glottal_tables();
        let oq_base = self.oq_base;
        // How the open quotient follows the pitch (per semitone above the base pitch).
        let pitch_oq = self.pitch_oq;
        let ug_body = &tables.ug_body[..];

        let total_frames = self.frames.len();
        let inv_fs = 1.0 / SAMPLE_RATE as f64;
        let n_substeps = SAMPLES_PER_FRAME / SUBSTEP_SAMPLES;
        let room_on = self.room_on;
        // The airway below the glottis (`subglottal`): while the folds are open it loads the
        // tract, damping the first resonance and raising it a little for part of every cycle.
        let mix = self.source_mix;
        let calibrated = mix > 0.0;
        // Keep a small leak between openings and concentrate the extra
        // high-frequency air near peak flow. Fade with the tract filter.
        let leak_mix = self.detail.as_ref().map_or(0., |filter| {
            (f64::from(filter.mix) * if self.is_female { 2.8 } else { 1.8 }).min(1.)
        });
        // Blend only part of the change into F1 and the subglottal
        // filters so the pulse still has a clear low-frequency core.
        let coupling = 0.30 * leak_mix * mix;
        let leak_floor = if self.is_female { 0.31 } else { 0.25 };
        let leak_scale = if self.is_female { 1.08 } else { 1.16 };
        // Change the correlation of pitch and level smoothly while
        // keeping the variance of each walk constant.
        let jitter_share = (1.0 - mix * mix).sqrt();
        let subglottal = self.subglottal;
        // Scaling both feedback terms also shifts F1 up on each pulse.
        // Move most of that damping into the open-phase bandwidth, where
        // it can dissipate energy with much less pitch-dependent colour.
        let legacy_damp = if self.is_female { 0.012 } else { 0.008 };
        let (loss, extra_bw) = if self.is_female { (0.016, 65.0) } else { (0.009, 75.0) };
        let open_trach_damp = (1.0 - mix) * legacy_damp + mix * (loss * subglottal).min(legacy_damp);
        let sti_bw = (400.0 + mix * extra_bw) * subglottal;
        let sti_f1 = 0.08 * subglottal;
        // A stop release: the noise starts at once (not as a 5 ms ramp) behind a short
        // pressure pulse.
        // Breath noise at the glottis (/h/, aspiration): how dull it is, how loud, and how
        // much of its top end reaches the lips past the tract's own roll-off.
        // Stretched higher-pitch vocal folds close more gently (warmer return phase, slightly
        // softer/more open closure), also compensating the LF wavetable's constant-fraction
        // return phase whose cutoff otherwise rises with F0.
        let pitch_lax = crate::tune("pitch_lax", if self.is_female { 0.025 } else { 0.015 });
        let pitch_warm = crate::tune("pitch_warm", 0.025);
        let stress_warm = crate::tune("stress_warm", 1.0);
        // How sharply the tract rings: the widths of the first three resonances, as multiples
        // of what the phone tables give. The second and third are narrower than the tables'
        // textbook values - in every sound, not only the vowels - and more so in a man's
        // longer tract: with them the upper formants stand out of the spectrum as far as a
        // real voice's do (the measure is tools/eval.py; a narrower first one only hurts).
        let (bw2, bw3) = formant_sharpness(self.is_female);
        let asp_a1 = crate::tune("asp_a1", 0.62);
        let asp_a2 = crate::tune("asp_a2", 0.52);
        let asp_gain = crate::tune(
            "asp_gain",
            if self.is_female { 1.85 } else if self.speech_tilt { 1.30 } else { 1.55 },
        );
        let asp_hf = crate::tune("asp_hf", 0.0);
        let par_tap = self.presence_tap;
        let pulses = self.pulses.clone();
        let (cyc_jit_sd, cyc_shim_sd) = (self.cyc_jit_sd, self.cyc_shim_sd);
        let edge = self.edge;
        let larynx = self.larynx.clone();
        // How much harder the lungs push per octave of pitch, how far the folds part in lax
        // voice (m), the level of the simulated source against the equation pulse (set so
        // that hiss and bursts stand against the voice as they do in recordings of people:
        // tools/eval.py levels), how long the folds run before the voice is heard (s), and
        // their share in the chest sound.
        let fold_effort = crate::tune("fold_effort", if self.is_female { 0.12 } else { 0.10 });
        let fold_lax_gap = crate::tune("fold_lax_gap", if self.is_female { 0.12e-3 } else { 0.14e-3 });
        let fold_gain = crate::tune("fold_gain", if self.is_female { 0.68 } else { 0.77 });
        let fold_preroll = crate::tune("fold_preroll", 0.02);
        let fold_chest = crate::tune("fold_chest", if self.is_female { 2.6 } else { 3.4 });
        let fold_lax_quiet = crate::tune("fold_lax_quiet", 0.1);
        let creak_am = crate::tune("creak_am", 0.44);
        let creak_fm = crate::tune("creak_fm", 0.14);
        let burst_sharp = crate::tune("burst_sharp", 6.0);
        let transient = crate::tune(
            "transient",
            if !self.is_female && self.speech_tilt { 1.6 } else { 4.0 },
        );
        let m_fric_nsib = crate::tune("m_fric_nsib", 1.0);
        let m_fric_sib = crate::tune("m_fric_sib", 1.0);
        let air_after_muc = crate::tune("air_after_muc", 0.35);
        // One-pole spectral tilt on the pulse source. The woman's is gentle, softening excess
        // 1.5-3.5 kHz cascade energy from her higher open-vowel F1 resonances. The man's falls
        // away above about 850 Hz: measured vowel by vowel, his second formant stood 10 dB
        // further above the first than his reader's (the source is the flow's derivative and the
        // lips differentiate again, which lifts the top 6 dB an octave); with this his vowels
        // move toward the reader's balance, and both judges agree on nine sets of sentences.
        // (The woman's voice is marked down by the predictor with any such tilt.)
        let glot_tilt = if self.is_female {
            if self.speech_tilt { crate::tune("glot_tilt", 0.34) } else { 0.22 }
        } else if self.speech_tilt {
            crate::tune("glot_tilt_m", 0.77)
        } else {
            0.04
        };
        let glot_shelf_z = if self.is_female {
            crate::tune("glot_zero_f", 0.0)
        } else if self.speech_tilt {
            crate::tune("glot_zero_m", 0.42)
        } else {
            0.0
        };
        let hnm_scale = crate::tune(if self.is_female { "hnm_f" } else { "hnm_m" }, if self.is_female { 1.0 } else { 0.76 });
        let hnm_lp_a = crate::tune("hnm_lp_a", 0.44);
        let flutter_scale = crate::tune("flutter", 0.28);
        let oq_mod_scale = crate::tune("oq_mod", 1.0);
        let effort_tilt = crate::tune("effort_tilt", -0.010);
        // Trade some steady hiss for periodic pressure at closure. Fade
        // both the air change and LF shape variation with tract detail.
        let texture_mix = if self.phonation.is_some() { (1.5 * leak_mix).min(1.) } else { 0. };
        let jet_gain = 0.18 - 0.029 * texture_mix;
        let cyc_shape_sd = crate::tune("cyc_shape", 0.02 + 0.025 * texture_mix);
        let seal_lp = crate::tune("seal_lp", 1.0);
        let fric_mix = crate::tune(
            "fric_mix",
            if self.is_female {
                crate::tune("fric_mix_f", 1.08)
            } else {
                crate::tune("fric_mix_m", 1.22)
            },
        );
        let mk_ap = |f_hz: f64, q: f64| {
            let w0 = TAU * f_hz * inv_fs;
            let alpha = w0.sin() / (2.0 * q);
            let a0 = 1.0 + alpha;
            ((1.0 - alpha) / a0, -2.0 * w0.cos() / a0)
        };
        // 4-section causal voiced-path phase dispersion (~1 ms round-trip vocal-tract group delay),
        // relaxing zero-phase wavetable peakiness while leaving fricative/burst transients untouched.
        let ap_voiced: Option<[(f64, f64); 4]> = (crate::tune("ap_disp", 1.0) > 0.5).then(|| {
            if self.is_female {
                [mk_ap(898.0, 2.156), mk_ap(2224.0, 2.153), mk_ap(2343.7, 2.105), mk_ap(2843.1, 2.225)]
            } else {
                [mk_ap(584.5, 1.484), mk_ap(1230.9, 0.719), mk_ap(1694.2, 2.350), mk_ap(3621.3, 2.476)]
            }
        });
        // The `subglottal` setting: while the glottis is open the windpipe is part of the
        // tube, and its second resonance (about 1.4 kHz in a man, 1.6 kHz in a woman) puts a
        // dip and a small peak into the spectrum.
        let trach = subglottal;
        let (tr_b1, tr_b2, tr_a1, tr_a2, tr_norm) = {
            let fz = if self.is_female { 1620.0 } else { 1400.0 };
            let rz = (-PI * 180.0 * inv_fs).exp();
            let rp = (-PI * 220.0 * inv_fs).exp();
            let b1 = -2.0 * rz * (TAU * fz * inv_fs).cos();
            let b2 = rz * rz;
            let a1 = -2.0 * rp * (TAU * fz * 1.09 * inv_fs).cos();
            let a2 = rp * rp;
            (b1, b2, a1, a2, (1.0 + a1 + a2) / (1.0 + b1 + b2))
        };
        let inv_substeps = 1.0 / n_substeps as f64;
        let sub_sec = SUBSTEP_SAMPLES as f64 * inv_fs;

        let mut s = self.st;
        let (a5c, b5c, c5c) = (self.a5c, self.b5c, self.c5c);
        let f6 = self.f6;
        let upper = self.upper;
        let upper_n = self.upper_n;
        let upper_gain = self.upper_gain;
        let upper_hp = self.upper_hp;
        let top_gain = self.top_gain;
        // Unity-peak bandpass centred on the excess harmonics (Q = 1.25).
        let (sin, cos) = (TAU * 2450.0 * inv_fs).sin_cos();
        let alpha = sin / (2.0 * 1.25);
        let soft_b = alpha / (1.0 + alpha);
        let soft_a1 = -2.0 * cos / (1.0 + alpha);
        let soft_a2 = (1.0 - alpha) / (1.0 + alpha);
        let (top_b0, top_a1, top_a2) = self.top_hp;
        let (pir_b1, pir_b2, pir_a1, pir_a2, pir_norm) =
            (self.pir_b1, self.pir_b2, self.pir_a1, self.pir_a2, self.pir_norm);
        let (muc_pole, muc_gain) = (self.muc_pole, self.muc_gain);
        let (fnp, r_np, np_a1, np_a2) = (self.fnp, self.r_np, self.np_a1, self.np_a2);
        let (avb_c, bvb, cvb) = (self.avb_c, self.bvb, self.cvb);
        let (a_ch, b_ch, c_ch) = (self.a_ch, self.b_ch, self.c_ch);
        let warmth = self.warmth;
        let hnm_air_gain = self.hnm_air_gain;
        let chest_mix = self.chest_mix;
        let roughness = self.roughness;
        let vibrato_depth = self.vibrato_depth;
        let out_gain = self.out_gain;
        let tone_eq = &self.tone_eq[..self.tone_eq_n];
        let tone_eq_n = self.tone_eq_n;
        let ug_body: &[f32; UG_SIZE] = ug_body.try_into().unwrap();
        let warm_flow: &[f32; UG_SIZE] = tables.warm_flow.as_slice().try_into().unwrap();
        let lax_flow: &[f32; UG_SIZE] = tables.lax_flow.as_slice().try_into().unwrap();
        let f4_base = self.f4_base;
        // Anchor the two narrow closure bands to vocal tract length.
        let contact_width = (11.35 - 0.00062 * (f4_base - 3600.)).clamp(10.5, 12.);
        let r4 = (-PI * self.b4_hz * inv_fs).exp();
        let c4c = -r4 * r4;
        let base_ref_f0 = self.base_ref_f0;
        let inv_base_ref_f0 = 1.0 / base_ref_f0;
        let is_female = self.is_female;
        let has_larynx = larynx.is_some();

        let max_frames = frame_count.min(out.len() / SAMPLES_PER_FRAME);
        let mut write_idx = 0usize;

        for _ in 0..max_frames {
            let fi = self.frame_idx;
            let is_real_frame = fi < total_frames;
            let (f_cur, f_next): (&Frame, &Frame) = if is_real_frame {
                self.frame_idx = fi + 1;
                (
                    &self.frames[fi],
                    if fi + 1 < total_frames {
                        &self.frames[fi + 1]
                    } else {
                        &self.silent_tail
                    },
                )
            } else if self.tail_frames_left > 0 {
                self.tail_frames_left -= 1;
                (&self.silent_tail, &self.silent_tail)
            } else {
                self.done = true;
                break;
            };

            let drive = self.motion.get(fi).copied().unwrap_or_default();
            let next_drive = self.motion.get(fi + 1).copied().unwrap_or_default();
            let [cur_av, cur_avb, cur_ah, cur_af] = drive.levels(f_cur);
            let [next_av, next_avb, next_ah, next_af] = next_drive.levels(f_next);
            let [excite, next_excite] = self.phonation.as_mut().map_or([[0.; 6]; 2], |source| {
                source.advance(&self.frames, &self.motion, fi)
            });
            let burst_onset = f_cur.is_burst && !s.prev_burst;
            s.prev_burst = f_cur.is_burst;
            let is_sib = matches!(f_cur.phone, Ph::S | Ph::Z | Ph::SH | Ph::ZH | Ph::CH | Ph::JH);
            let fric_voice_scale = if self.speech_tilt && !has_larynx && !is_female {
                if is_sib { m_fric_sib } else { m_fric_nsib }
            } else {
                1.0
            };
            let click_place = if matches!(f_cur.phone, Ph::P | Ph::B) { crate::tune("pb_click", 1.0) } else { 1.0 };
            let mut release_click = if burst_onset { transient * click_place * cur_af.max(next_af) } else { 0.0 };
            let into_burst = f_next.is_burst && !f_cur.is_burst;
            let room_quiet = !room_on || self.room.level * self.room.wet < 2e-6;
            let voice_off = cur_av < 0.0004 && next_av < 0.0004 && cur_avb < 0.0004 && next_avb < 0.0004;
            if voice_off {
                // A voiceless consonant still gives the next pulse one
                // frame of lead-in, even while room reflections decay.
                s.glot_phase = 0.;
                if let Some(source) = &mut self.phonation {
                    source.cycle.clear();
                }
            }
            let is_silent_frame = room_quiet
                && voice_off
                && cur_ah < 0.0004
                && next_ah < 0.0004
                && cur_af < 0.0004
                && next_af < 0.0004
                && f_cur.tone < 0.0004
                && f_next.tone < 0.0004
                && s.y1_1.abs() < 0.0001
                && s.y1_2.abs() < 0.0001
                && s.y2_1.abs() < 0.0001
                && s.y2_2.abs() < 0.0001
                && s.muc2.abs() < 0.0001
                && s.nm1_1.abs() < 0.0001
                && s.dc_y1.abs() < 0.0001;
            if is_silent_frame {
                // The silent fast path bypasses the filters. Drain the old
                // histories here so a later vowel cannot revive their tails.
                s.clear_frication();
                s.clear_voiced();
                s.dc_x1 = 0.;
                s.dc_y1 = 0.;
                s.asp_lp = 0.;
                s.asp_lp2 = 0.;
                s.hnm_lp = 0.;
                s.hnm_prev = 0.;
                s.fold = Voicing::default();
                s.fold_flow_mean = 0.;
                if let Some(detail) = &mut self.detail {
                    detail.reset();
                }
                out[write_idx..write_idx + SAMPLES_PER_FRAME].fill(0.0);
                write_idx += SAMPLES_PER_FRAME;
                if is_real_frame {
                    self.frames[fi].rms = 0.0;
                }
                continue;
            }

            let stress_offset = |f: &Frame| if f.stress == 1 { -0.08 } else { 0.09 };
            // A vowel has placeholder noise poles. Use the neighbouring
            // constriction's frequencies while its jet builds or subsides.
            let noise = |f: &Frame| f.fric_g1 != 0.0 || f.fric_g2 != 0.0;
            let fr_from = if noise(f_cur) { f_cur } else { f_next };
            let fr_to = if noise(f_next) { f_next } else { f_cur };

            // Keep the small learned movement private to the resonators.
            // Apply it before checking whether coefficients can be reused.
            let resonances = |f: &Frame, m: source::Motion| {
                let [a, b, c] = m.formant_offset_hz;
                [f.f1 + f64::from(a), f.f2 + f64::from(b), f.f3 + f64::from(c)]
            };
            let cur_hz = resonances(f_cur, drive);
            let next_hz = resonances(f_next, next_drive);

            // Track whether formant/frication parameters vary across substeps of this frame
            // so steady plateaus reuse exp()/cos() coefficients across substeps 1..n_substeps.
            let same_f1 = cur_hz[0] == next_hz[0] && f_cur.b1 == f_next.b1;
            let same_f2 = same_f1 && cur_hz[1] == next_hz[1] && f_cur.b2 == f_next.b2;
            let same_f3 = same_f2 && cur_hz[2] == next_hz[2] && f_cur.b3 == f_next.b3;
            let same_f4 = same_f2 && f_cur.f0 == f_next.f0
                && drive.pitch_offset_hz == next_drive.pitch_offset_hz;
            let same_nas = f_cur.nasal == f_next.nasal && f_cur.fnz == f_next.fnz;
            let same_fric_f = f_cur.fric_g1 == f_next.fric_g1
                && f_cur.fric_g2 == f_next.fric_g2
                && f_cur.fric_f1 == f_next.fric_f1
                && f_cur.fric_b1 == f_next.fric_b1
                && f_cur.fric_f2 == f_next.fric_f2
                && f_cur.fric_b2 == f_next.fric_b2
                && f_cur.fric_hp == f_next.fric_hp
                && f_cur.fric_lp == f_next.fric_lp;

            let mut voiced_coeff_valid = false;
            let (mut a1c, mut b1c, mut c1c) = (0.0, 0.0, 0.0);
            let (mut b1o, mut c1o) = (0.0, 0.0);
            let mut b1o_valid = false;
            let (mut a2c, mut b2c, mut c2c) = (0.0, 0.0, 0.0);
            let (mut a3c, mut b3c, mut c3c) = (0.0, 0.0, 0.0);
            let (mut a4c, mut b4c) = (0.0, 0.0);
            let (mut nz_b1, mut nz_b2, mut nz_norm) = (0.0, 0.0, 0.0);

            let mut fric_coeff_valid = false;
            let (mut rf1, mut bf1, mut cf1, mut gf1) = (0.0, 0.0, 0.0, 0.0);
            let (mut rf2, mut bf2, mut cf2, mut gf2) = (0.0, 0.0, 0.0, 0.0);
            let (mut hp_on, mut hp_b0, mut hp_a1, mut hp_a2) = (false, 0.0, 0.0, 0.0);
            let mut lp: Option<[(f64, f64, f64); 2]> = None;

            // Per-frame L1-resident scratch buffers for 3-pass block rendering:
            // Pass 1 computes time-varying source + F1..F4 + parallel tap + frication.
            // Pass 2 runs each static vocal-tract filter (F5, F6, upper, upper_hp, piriform,
            //   mucosa, tone_eq, ap_voiced) one biquad at a time across the frame so every
            //   stage stays register-resident with zero stack spills.
            // Pass 3 applies 4-sample blocked Room, DC blocker, and soft limiter.
            let mut y_buf = [0.0f64; SAMPLES_PER_FRAME];
            let mut par_buf = [0.0f64; SAMPLES_PER_FRAME];
            let mut aux_buf = [0.0f64; SAMPLES_PER_FRAME];
            let mut dry_buf = [0.0f64; SAMPLES_PER_FRAME];
            let mut oral_open_sub = [1.0f64; 8];
            let mut air_open_sub = [1.0f64; 8];
            let mut muc_sub = [(muc_pole, muc_gain); 8];
            let mut first_voiced_sub = n_substeps;
            let mut frame_had_voiced_drive = false;

            for sub in 0..n_substeps {
                let s_base = sub * SUBSTEP_SAMPLES;
                let alpha = sub as f64 * inv_substeps;
                let lerp = |a: f64, b: f64| a + (b - a) * alpha;
                let excitation = |k: usize| leak_mix * lerp(f64::from(excite[k]), f64::from(next_excite[k]));
                let softness = lerp(f64::from(drive.softness), f64::from(next_drive.softness));
                let leak_amount = lerp(f64::from(drive.air), f64::from(next_drive.air));
                let pressure = lerp(f64::from(drive.pressure), f64::from(next_drive.pressure));
                let firmness = lerp(f64::from(drive.firmness), f64::from(next_drive.firmness));
                let pitch_offset = lerp(f64::from(drive.pitch_offset_hz), f64::from(next_drive.pitch_offset_hz));
                let av = lerp(cur_av, next_av);
                let ah = lerp(cur_ah, next_ah);
                let avb = lerp(cur_avb, next_avb);
                // A stop release is an explosion: its noise starts at once, not as a ramp.
                let af = if into_burst {
                    cur_af + (next_af - cur_af) * alpha.powf(burst_sharp)
                } else {
                    lerp(cur_af, next_af)
                };
                // A whistle is not made by the folds or by turbulence but by the air in the
                // mouth ringing behind the lips: a nearly pure tone.
                let tone = lerp(f_cur.tone, f_next.tone);
                let tone_inc = lerp(f_cur.tone_hz, f_next.tone_hz).clamp(100.0, 6000.0) * inv_fs;

                let has_fric = af > 0.0005
                    || s.fr1_y1.abs() > 0.0001
                    || s.fr1_y2.abs() > 0.0001
                    || s.fr2_y1.abs() > 0.0001
                    || s.fr2_y2.abs() > 0.0001;
                if has_fric && (!fric_coeff_valid || !same_fric_f) {
                    let fr_f1 = lerp(fr_from.fric_f1, fr_to.fric_f1);
                    let fr_b1 = lerp(fr_from.fric_b1, fr_to.fric_b1);
                    let fr_f2 = lerp(fr_from.fric_f2, fr_to.fric_f2);
                    let fr_b2 = lerp(fr_from.fric_b2, fr_to.fric_b2);

                    rf1 = (-PI * fr_b1 * inv_fs).exp();
                    bf1 = 2.0 * rf1 * (TAU * fr_f1 * inv_fs).cos();
                    cf1 = -rf1 * rf1;
                    gf1 = (1.0 - rf1) * lerp(f_cur.fric_g1, f_next.fric_g1);

                    rf2 = (-PI * fr_b2 * inv_fs).exp();
                    bf2 = 2.0 * rf2 * (TAU * fr_f2 * inv_fs).cos();
                    cf2 = -rf2 * rf2;
                    gf2 = (1.0 - rf2) * lerp(f_cur.fric_g2, f_next.fric_g2);

                    // 4th-order low cut (two Butterworth-style sections) for the noise.
                    let hp_hz = lerp(fr_from.fric_hp, fr_to.fric_hp);
                    hp_on = hp_hz > 150.0;
                    if hp_on {
                        (hp_b0, hp_a1, hp_a2) = high_pass(TAU * hp_hz.min(9000.0) * inv_fs, HIGH_PASS_Q);
                    }
                    // ... and a 4th-order ceiling where the noise has one (the compact burst
                    // of /k g/, the dull one of /p b/). A frame without one has no say in
                    // where its neighbour's lies.
                    let lp_hz = match (f_cur.fric_lp > 0.0, f_next.fric_lp > 0.0) {
                        (true, true) => lerp(f_cur.fric_lp, f_next.fric_lp),
                        (true, false) => f_cur.fric_lp,
                        (false, true) => f_next.fric_lp,
                        (false, false) => 0.0,
                    };
                    lp = if lp_hz > 0.0 {
                        let w0 = TAU * clamp(lp_hz, 300.0, 10500.0) * inv_fs;
                        Some([low_pass(w0, 0.5412), low_pass(w0, 1.3066)])
                    } else {
                        None
                    };
                    if !hp_on {
                        s.hp = [[0.; 4]; 2];
                    }
                    if lp.is_none() {
                        s.flp = [[0.; 2]; 2];
                    }
                    fric_coeff_valid = true;
                } else if !has_fric {
                    // Never replay a preceding consonant's delayed samples.
                    s.clear_frication();
                    fric_coeff_valid = false;
                }

                // Laryngeal micro-flutter, vibrato, jitter and shimmer.
                s.flt_phase1 += 4.3 * sub_sec;
                if s.flt_phase1 >= 1.0 {
                    s.flt_phase1 -= 1.0;
                }
                s.flt_phase2 += 7.1 * sub_sec;
                if s.flt_phase2 >= 1.0 {
                    s.flt_phase2 -= 1.0;
                }
                s.flt_phase3 += 12.7 * sub_sec;
                if s.flt_phase3 >= 1.0 {
                    s.flt_phase3 -= 1.0;
                }
                s.vib_phase += 5.2 * sub_sec;
                if s.vib_phase >= 1.0 {
                    s.vib_phase -= 1.0;
                }
                s.rng = xorshift(s.rng);
                let r_norm = (s.rng & 0x7fff_ffff) as f64 * 4.65661287e-10 - 0.5;
                s.jitter_walk = s.jitter_walk * 0.9487 + r_norm * 0.7071 * (0.0035 + roughness * 0.032);
                // Use the low bits for shimmer so cycle loudness no longer
                // follows pitch jitter in lockstep. Keep the same RNG sequence.
                let shimmer = (s.rng & 0xffff) as f64 * (1.0 / 65536.0) - 0.5;
                let r_amp = jitter_share * r_norm + mix * shimmer;
                s.shimmer_walk = s.shimmer_walk * 0.9487 + r_amp * 0.7071 * (0.015 + roughness * 0.14);

                let voiced_drive = av > 1e-6 || ah > 1e-6 || avb > 1e-6;
                if voiced_drive {
                    s.voiced_quiet = false;
                    frame_had_voiced_drive = true;
                }

                // Fast path for pure voiceless obstruents and pauses once the vocal tract has decayed.
                if s.voiced_quiet && !has_larynx {
                    let f0 = lerp(f_cur.f0, f_next.f0);
                    let sin_flt1 = (TAU * s.flt_phase1).sin();
                    let sin_flt2 = (TAU * s.flt_phase2).sin();
                    let flutter = (0.0052 * sin_flt1
                        + 0.0034 * sin_flt2
                        + 0.0020 * (TAU * s.flt_phase3).sin())
                        * flutter_scale;
                    let vib_mod = if vibrato_depth > 0.0 {
                        vibrato_depth * (TAU * s.vib_phase).sin()
                    } else {
                        0.0
                    };
                    let inst_f0 = clamp((f0 + pitch_offset) * (1.0 + flutter + vib_mod + s.jitter_walk), 50.0, 980.0);
                    let phase_inc = inst_f0 * inv_fs;
                    let creak = lerp(f_cur.creak, f_next.creak);
                    let oq_target = if pitch_oq != 0.0 {
                        let pitch_st = pitch_semitones(f0 + pitch_offset, inv_base_ref_f0);
                        oq_index(oq_base + pitch_oq * pitch_st)
                    } else {
                        oq_index(oq_base)
                    };
                    for i in 0..SUBSTEP_SAMPLES {
                        s.glot_phase += phase_inc * (1.0 - s.sub_harm_toggle * creak * creak_fm) * (1.0 + s.cyc_jit);
                        if s.glot_phase >= 1.0 {
                            s.glot_phase -= 1.0;
                            s.sub_harm_toggle = -s.sub_harm_toggle;
                            if let Some(source) = &mut self.phonation {
                                source.begin_cycle(s_base + i);
                            }
                            if cyc_jit_sd > 0.0 || cyc_shim_sd > 0.0 || cyc_shape_sd > 0.0 {
                                let mut draw = || {
                                    let mut g = 0.0;
                                    for _ in 0..3 {
                                        s.rng = xorshift(s.rng);
                                        g += (s.rng & 0xffff) as f64 * 0.000030517578125 - 1.0;
                                    }
                                    g
                                };
                                if cyc_jit_sd > 0.0 || cyc_shim_sd > 0.0 {
                                    s.cyc_jit = draw() * cyc_jit_sd;
                                    s.cyc_shim = draw() * cyc_shim_sd;
                                }
                                if cyc_shape_sd > 0.0 {
                                    s.cyc_shape = draw() * cyc_shape_sd;
                                }
                            }
                            if s.oq_idx != oq_target {
                                s.oq_idx = if s.oq_idx < oq_target { s.oq_idx + 1 } else { s.oq_idx - 1 };
                            }
                        }
                        let sub_rough = (roughness - 0.14).max(0.0) * 0.34;
                        let target_cyc_gain = (1.0 + s.sub_harm_toggle * (sub_rough + creak * creak_am)) * (1.0 + s.cyc_shim);
                        s.cur_cyc_gain += (target_cyc_gain - s.cur_cyc_gain) * 0.08;

                        let mut fric_out = 0.0;
                        if has_fric {
                            s.rng = xorshift(s.rng);
                            let n1 = (s.rng & 0xffff) as f64 * 0.000030517578125 - 1.0;
                            s.rng = xorshift(s.rng);
                            let n2 = (s.rng & 0xffff) as f64 * 0.000030517578125 - 1.0;
                            let white = (n1 + n2) * 0.5;
                            let fr_in = white * af + release_click;
                            release_click = 0.0;

                            let y_fr1 = gf1 * (fr_in - rf1 * s.fr1_x2) + bf1 * s.fr1_y1 + cf1 * s.fr1_y2;
                            s.fr1_x2 = s.fr1_x1;
                            s.fr1_x1 = fr_in;
                            s.fr1_y2 = s.fr1_y1;
                            s.fr1_y1 = y_fr1;

                            let y_fr2 = gf2 * (fr_in - rf2 * s.fr2_x2) + bf2 * s.fr2_y1 + cf2 * s.fr2_y2;
                            s.fr2_x2 = s.fr2_x1;
                            s.fr2_x1 = fr_in;
                            s.fr2_y2 = s.fr2_y1;
                            s.fr2_y1 = y_fr2;

                            fric_out = (y_fr1 + y_fr2) * 2.10 * fric_voice_scale;
                            if hp_on {
                                for h in &mut s.hp {
                                    let y = hp_b0 * (fric_out - 2.0 * h[0] + h[1]) - hp_a1 * h[2] - hp_a2 * h[3];
                                    h[1] = h[0];
                                    h[0] = fric_out;
                                    h[3] = h[2];
                                    h[2] = y;
                                    fric_out = y;
                                }
                            }
                            if let Some(sections) = &lp {
                                for (z, &(b0, a1, a2)) in s.flp.iter_mut().zip(sections.iter()) {
                                    let y = b0 * fric_out + z[0];
                                    z[0] = 2.0 * b0 * fric_out - a1 * y + z[1];
                                    z[1] = b0 * fric_out - a2 * y;
                                    fric_out = y;
                                }
                            }
                        }

                        let mut dry = fric_mix * fric_out;
                        if tone > 0.0004 {
                            s.tone_phase += tone_inc;
                            if s.tone_phase >= 1.0 {
                                s.tone_phase -= 1.0;
                            }
                            s.rng = xorshift(s.rng);
                            let n = (s.rng & 0xffff) as f64 * 0.000030517578125 - 1.0;
                            s.tone_drift += (n - s.tone_drift) * 0.0015;
                            dry += (TAU * s.tone_phase).sin() * tone * 1.6 * (1.0 + 2.5 * s.tone_drift);
                        }
                        dry_buf[s_base + i] = dry;
                    }
                    continue;
                }

                if first_voiced_sub > sub {
                    first_voiced_sub = sub;
                }

                let f0 = lerp(f_cur.f0, f_next.f0);
                let f1 = lerp(cur_hz[0], next_hz[0]);
                let mut f2 = lerp(cur_hz[1], next_hz[1]);
                let mut f3 = lerp(cur_hz[2], next_hz[2]);
                if f2 < f1 + 170.0 {
                    f2 = f1 + 170.0;
                }
                if f3 < f2 + 210.0 {
                    f3 = f2 + 210.0;
                }

                // Pressure and fold tension affect the losses when the
                // glottis opens. Keep the closed-phase formants unchanged.
                let effort = (pressure * 2.0 + firmness * 0.32).clamp(-0.8, 0.8);
                let closure = leak_mix * mix * effort;
                let sti_w = if sti_bw > 0.0 || sti_f1 > 0.0 { clamp(av / 0.3, 0.0, 1.0) } else { 0.0 };
                if !voiced_coeff_valid || !same_f1 {
                    let b1 = lerp(f_cur.b1, f_next.b1);
                    let r1 = (-PI * b1 * inv_fs).exp();
                    b1c = 2.0 * r1 * (TAU * f1 * inv_fs).cos();
                    c1c = -r1 * r1;
                    a1c = 1.0 - b1c - c1c;
                    b1o_valid = false;
                }
                if sti_w > 0.0 && (!b1o_valid || leak_mix > 0.0) {
                    let b1 = lerp(f_cur.b1, f_next.b1);
                    let r1o = (-PI * (b1 + sti_bw * (1. - 0.25 * closure)) * inv_fs).exp();
                    b1o = 2.0 * r1o * (TAU * f1 * (1.0 + sti_f1) * inv_fs).cos();
                    c1o = -r1o * r1o;
                    b1o_valid = true;
                }
                // The front cavity loses more energy with a firmer jet.
                // Recalculate both widths when pressure or either pole changes.
                if !voiced_coeff_valid || !same_f3 || leak_mix > 0.0 {
                    let loading = leak_mix * mix * front_loss(f2, f3) * (1.0 + 0.5 * effort);
                    let b2 = lerp(f_cur.b2, f_next.b2) * bw2 * (1.0 + 0.03 * loading);
                    let r2 = (-PI * b2 * inv_fs).exp();
                    b2c = 2.0 * r2 * (TAU * f2 * inv_fs).cos();
                    c2c = -r2 * r2;
                    a2c = 1.0 - b2c - c2c;
                    let b3 = lerp(f_cur.b3, f_next.b3) * bw3 * (1.0 + 0.025 * loading);
                    let r3 = (-PI * b3 * inv_fs).exp();
                    b3c = 2.0 * r3 * (TAU * f3 * inv_fs).cos();
                    c3c = -r3 * r3;
                    a3c = 1.0 - b3c - c3c;
                }
                if !voiced_coeff_valid || !same_f4 {
                    // F4 follows tongue frontness and pitch smoothly at substep rate.
                    let f4_dyn = fourth_formant(f4_base, f2, (f0 + pitch_offset - base_ref_f0) * inv_base_ref_f0);
                    b4c = 2.0 * r4 * (TAU * f4_dyn * inv_fs).cos();
                    a4c = 1.0 - b4c - c4c;
                }
                if !voiced_coeff_valid || !same_nas {
                    // Nasal coupling: a pole at ~270 Hz (the nasal murmur) paired with a zero. With
                    // the velum closed the zero sits on the pole and cancels it; as the velum opens
                    // the zero slides up toward F1, hollowing it out.
                    let nasal = lerp(f_cur.nasal, f_next.nasal);
                    let fnz = lerp(f_cur.fnz, f_next.fnz);
                    let nas = clamp(nasal, 0.0, 1.0);
                    let f_zero = fnp + nas * (clamp(fnz, fnp, 1200.0) - fnp);
                    nz_b1 = -2.0 * r_np * (TAU * f_zero * inv_fs).cos();
                    nz_b2 = r_np * r_np;
                    nz_norm = (1.0 + np_a1 + np_a2) / (1.0 + nz_b1 + nz_b2);
                }
                voiced_coeff_valid = true;

                let oral_seal = lerp(f_cur.oral_seal, f_next.oral_seal);
                let lax = lerp(f_cur.lax + f64::from(drive.laxity), f_next.lax + f64::from(next_drive.laxity));
                let creak = lerp(f_cur.creak, f_next.creak);

                let sin_flt1 = (TAU * s.flt_phase1).sin();
                let sin_flt2 = (TAU * s.flt_phase2).sin();
                let flutter = (0.0052 * sin_flt1
                    + 0.0034 * sin_flt2
                    + 0.0020 * (TAU * s.flt_phase3).sin())
                    * flutter_scale;
                let vib_mod = if vibrato_depth > 0.0 {
                    vibrato_depth * (TAU * s.vib_phase).sin()
                } else {
                    0.0
                };

                let inst_f0 = clamp((f0 + pitch_offset) * (1.0 + flutter + vib_mod + s.jitter_walk), 50.0, 980.0);
                let phase_inc = inst_f0 * inv_fs;

                // Richest pulse table whose harmonics all stay below Nyquist at this pitch.
                let max_h = SAMPLE_RATE as f64 * 0.46 / inst_f0;
                let level = MIP_HARMONICS
                    .iter()
                    .position(|&h| h as f64 <= max_h)
                    .unwrap_or(MIP_HARMONICS.len() - 1);
                // Follow the intended pitch glide, excluding cycle jitter and flutter.
                let pitch_st = pitch_semitones(f0 + pitch_offset, inv_base_ref_f0);
                let oq_target = oq_index(oq_base + pitch_oq * pitch_st);
                let mut modal = pulses.table(s.oq_idx);
                let mut eg_modal: &[f32; UG_SIZE] = (&modal.eg_modal[level * UG_SIZE..(level + 1) * UG_SIZE]).try_into().unwrap();
                let mut ug_env: &[f32; UG_SIZE] = (&modal.ug_env[..UG_SIZE]).try_into().unwrap();
                let eg_warm: &[f32; UG_SIZE] = (&tables.eg_warm[level * UG_SIZE..(level + 1) * UG_SIZE]).try_into().unwrap();
                let eg_lax: &[f32; UG_SIZE] = (&tables.eg_lax[level * UG_SIZE..(level + 1) * UG_SIZE]).try_into().unwrap();

                // Open-quotient blend: modal <-> warm <-> lax, breathing slowly at 4–7 Hz.
                let oq_mod = (0.08 * sin_flt1 + 0.05 * sin_flt2) * oq_mod_scale;
                // The voice box: raising the pitch stretches the folds thinner, so they stay
                // open longer and close more gently (development hooks, per semitone above
                // the voice's base pitch; see tools/voice_quality.py).
                let lax_weight = clamp(
                    lax + (1.0 - av) * 0.35 + pitch_lax * pitch_st + 0.22 * seal_lp * oral_seal
                        - 0.065 * firmness,
                    0.0, 0.92,
                );
                let rem_weight = 1.0 - lax_weight;
                let base_warm_frac = warmth * if is_female { 0.76 } else { 0.64 }
                    + lerp(stress_offset(f_cur), stress_offset(f_next)) * stress_warm
                    + pitch_warm * pitch_st - 0.08 * firmness
                    + oq_mod;
                let dyn_glot_tilt = if glot_tilt > 0.0 || effort_tilt != 0.0 {
                    clamp(glot_tilt - effort_tilt * pitch_st - 0.02 * firmness, 0.0, 0.93)
                } else {
                    0.0
                };
                let tilt_dc_norm = if dyn_glot_tilt > 0.0 && !has_larynx {
                    (1.0 - dyn_glot_tilt) / (1.0 - glot_shelf_z).max(0.05)
                } else {
                    0.0
                };
                let warm_frac = clamp(base_warm_frac, 0.05, 0.95);
                let w_warm = rem_weight * warm_frac;
                let w_modal = rem_weight * (1.0 - warm_frac);

                // Pressure drives the physical solver directly. LF pulses
                // have fixed RMS, so give them the corresponding change in
                // excitation instead. Preserve the original voicing gates.
                let pulse_gain = if has_larynx { 1.0 } else { (1.0 + pressure) * (1.0 + excitation(0)) };
                let voiced_gain = av * (1.0 + s.shimmer_walk) * pulse_gain;
                let leak_gain = pulse_gain * (1.0 - 0.12 * firmness);
                // Firm contact leaves a smaller gap for turbulent air.
                // Preserve the speaker's breath control on soft releases.
                let chink = hnm_air_gain * (1. - 0.18 * closure) * (1. + excitation(3));
                // A firmly closing pulse supplies more upper harmonics.
                // Vary the existing shelf with effort, upstream of the tract
                // and aspiration, without changing the manual air control.
                let brilliance = leak_mix * (0.6 + 0.86 * effort + 0.20 * mix * (1.0 + effort))
                    * if self.is_female { 1.7 } else { 1.0 };
                let brilliance = brilliance * (1. + excitation(1));
                // Match closure sharpness on the periodic signal alone. Use
                // the previous tilted sample before the tract or aspiration.
                let sharpness = 0.21 * excitation(1);
                let top_leak = leak_gain * (1. + excitation(2));
                let contact_scale = (150. / inst_f0).sqrt() * clamp((365. - inst_f0) / 85., 0., 1.);
                let contact = [0.141 * excitation(4) * contact_scale, 0.142 * excitation(5) * contact_scale];

                // The simulated folds: what the speaker does with them in this stretch. The
                // lungs push harder for a higher pitch; the folds are held less firmly in
                // lax voice and more firmly, with less air, in creak; and none of it is
                // quite steady.
                // (they vibrate whenever there is voice: also behind the closed lips of a /b/)
                let fold_voiced = av > 0.02 || avb > 0.02;
                let (fold_pressure, fold_gap) = match larynx.as_deref() {
                    Some(l) if fold_voiced => (
                        l.usual.pressure * 2f64.powf(fold_effort * pitch_st / 12.0)
                            * (1.0 - 0.25 * creak) * (1.0 + 0.45 * pressure),
                        l.usual.gap + fold_lax_gap * (lax + fold_lax_quiet * (1.0 - av))
                            + 0.25e-3 * oq_mod - 0.15e-3 * creak - 0.018e-3 * firmness,
                    ),
                    Some(l) => (0.0, l.usual.gap + fold_lax_gap),
                    None => (0.0, 0.0),
                };

                // The mouth output fades as lips/tongue seal it during /m n ng/.
                // A nasal murmur radiates from the nose only, which makes it quieter than a vowel.
                let oral_open_factor = 1.0 - 0.5 * oral_seal;
                let par2_gain = a2c * 0.085 * oral_open_factor * par_tap;
                let par3_gain = a3c * 0.075 * oral_open_factor * par_tap;
                // Closing the mouth during a nasal leaves a second outlet
                // through the open velum. Keep oral radiation attenuated,
                // but let part of the upper spectrum escape through the nose.
                let vent = leak_mix * clamp(lerp(f_cur.nasal, f_next.nasal), 0., 1.);
                // Parallel sound radiated through the nose. The open velum
                // still couples to the oral tract, but closing the mouth does
                // not remove this outlet. Lip closure damps /m/ more than /n/.
                let nasal_radiation = 0.10 * vent * oral_seal * (1. - 0.52 * lerp(f_cur.lip_c, f_next.lip_c));
                let obstruction = (seal_lp * oral_seal).min(1.0) * (1.0 - 0.46 * vent);
                let air_open = 1.0 - obstruction;
                let (cur_muc_p, cur_muc_g) = if seal_lp > 0.0 && oral_seal > 0.02 {
                    let p = muc_pole + (0.58 - muc_pole) * obstruction;
                    (p, 1.0 - p)
                } else {
                    (muc_pole, muc_gain)
                };
                oral_open_sub[sub] = oral_open_factor;
                air_open_sub[sub] = air_open;
                muc_sub[sub] = (cur_muc_p, cur_muc_g);

                // As the folds adduct, flow gradually becomes pulsatile.
                // Couple both the turbulent jet and tracheal load to that
                // transition instead of switching at a single AV threshold.
                let u = clamp((av - 0.05) * 4., 0., 1.);
                let pulsed = u * u * (3. - 2. * u);
                let need_noise = ah > 0.0003 || av > 0.12 || has_fric;
                // Taper before the 32nd harmonic can reach Nyquist. Above
                // that range use only the band-limited LF mip chain.
                let pulse_mix = leak_mix * pulsed * (if is_female { 0.24 } else { 0.21 })
                    * clamp((365. - inst_f0) / 85., 0., 1.);
                // An open glottis also draws energy from the second resonance.
                // Use the first-order change in pole radius for the extra
                // bandwidth (about 19 Hz at 24 kHz). A firm seal reduces
                // this loss on either source.
                let f2_loss = 0.0025 * leak_mix * pulsed * (1. - 0.25 * closure);

                for i in 0..SUBSTEP_SAMPLES {
                    // 1. Glottal source
                    let (glot_excite, flow_env, chest_in);
                    if let Some(larynx) = larynx.as_deref() {
                        // the folds themselves (in creak every other cycle is slacker)
                        if fold_voiced && larynx.at_rest(&s.fold) {
                            larynx.start(&mut s.fold, inst_f0, fold_pressure, fold_gap, fold_preroll);
                        }
                        let (rate, flow, began) = larynx.tick(&mut s.fold, inst_f0, fold_pressure, fold_gap, 1.0 - s.sub_harm_toggle * creak * creak_fm);
                        if began {
                            s.sub_harm_toggle = -s.sub_harm_toggle;
                        }
                        let creak_scale = 1.0 + s.sub_harm_toggle * (roughness * 0.28 + creak * creak_am);
                        glot_excite = rate * fold_gain * creak_scale;
                        flow_env = flow.min(1.0);
                        s.fold_flow_mean += (flow - s.fold_flow_mean) * 0.002;
                        chest_in = (flow - s.fold_flow_mean) * fold_chest * av * creak_scale * 0.50;
                    } else {
                        // pulse tables (in creak every other cycle is late and weak)
                        s.glot_phase += phase_inc * (1.0 - s.sub_harm_toggle * creak * creak_fm) * (1.0 + s.cyc_jit);
                        if s.glot_phase >= 1.0 {
                            s.glot_phase -= 1.0;
                            s.sub_harm_toggle = -s.sub_harm_toggle;
                            if let Some(source) = &mut self.phonation {
                                source.begin_cycle(s_base + i);
                            }
                            if cyc_jit_sd > 0.0 || cyc_shim_sd > 0.0 || cyc_shape_sd > 0.0 {
                                // (the sum of three uniform numbers is close enough to a bell curve)
                                let mut draw = || {
                                    let mut g = 0.0;
                                    for _ in 0..3 {
                                        s.rng = xorshift(s.rng);
                                        g += (s.rng & 0xffff) as f64 * 0.000030517578125 - 1.0;
                                    }
                                    g
                                };
                                if cyc_jit_sd > 0.0 || cyc_shim_sd > 0.0 {
                                    s.cyc_jit = draw() * cyc_jit_sd;
                                    s.cyc_shim = draw() * cyc_shim_sd;
                                }
                                if cyc_shape_sd > 0.0 {
                                    s.cyc_shape = draw() * cyc_shape_sd;
                                }
                            }
                            // A new cycle may open a little longer or shorter than the last one.
                            if s.oq_idx != oq_target {
                                s.oq_idx = if s.oq_idx < oq_target { s.oq_idx + 1 } else { s.oq_idx - 1 };
                                modal = pulses.table(s.oq_idx);
                                eg_modal = (&modal.eg_modal[level * UG_SIZE..(level + 1) * UG_SIZE]).try_into().unwrap();
                                ug_env = (&modal.ug_env[..UG_SIZE]).try_into().unwrap();
                            }
                        }

                        let f_idx = s.glot_phase * UG_SIZE as f64;
                        let idx0 = (f_idx as usize) & UG_MASK;
                        let frac = f_idx - idx0 as f64;
                        let idx1 = (idx0 + 1) & UG_MASK;

                        let e_mod = eg_modal[idx0] as f64 + (eg_modal[idx1] as f64 - eg_modal[idx0] as f64) * frac;
                        let e_wrm = eg_warm[idx0] as f64 + (eg_warm[idx1] as f64 - eg_warm[idx0] as f64) * frac;
                        let e_lx = eg_lax[idx0] as f64 + (eg_lax[idx1] as f64 - eg_lax[idx0] as f64) * frac;

                        let sub_rough = (roughness - 0.14).max(0.0) * 0.34;
                        let target_cyc_gain = (1.0 + s.sub_harm_toggle * (sub_rough + creak * creak_am)) * (1.0 + s.cyc_shim);
                        s.cur_cyc_gain += (target_cyc_gain - s.cur_cyc_gain) * 0.08;
                        let (wm, ww) = if cyc_shape_sd > 0.0 {
                            let wf = clamp(base_warm_frac + s.cyc_shape, 0.03, 0.97);
                            (rem_weight * (1.0 - wf), rem_weight * wf)
                        } else {
                            (w_modal, w_warm)
                        };
                        let rate = e_mod * wm + e_wrm * ww + e_lx * lax_weight;
                        // Air leakage and open-phase loading follow the same
                        // closure mix as the glottal excitation on this cycle.
                        let flow = |table: &[f32; UG_SIZE]| {
                            let a = table[idx0] as f64;
                            a + (table[idx1] as f64 - a) * frac
                        };
                        let opening = flow(ug_env);
                        let blended = wm * opening + ww * flow(warm_flow) + lax_weight * flow(lax_flow);
                        let flow = opening + coupling * (blended - opening);
                        let (rate, flow) = match &self.phonation {
                            Some(net) if pulse_mix > 0. => net.blend(s.glot_phase, s_base + i, pulse_mix, rate, flow),
                            _ => (rate, flow),
                        };
                        glot_excite = rate * s.cur_cyc_gain;
                        flow_env = flow;
                        chest_in = ug_body[idx0] as f64 * av * s.cur_cyc_gain * 0.50 * pulse_gain;
                    }
                    let mut voiced_src = glot_excite * voiced_gain;
                    if dyn_glot_tilt > 0.0 && !has_larynx {
                        // Pole-zero source shelf: warms F2 while preserving upper-formant harmonics when glot_shelf_z > 0.
                        let y = dyn_glot_tilt * s.tilt_y + tilt_dc_norm * (voiced_src - glot_shelf_z * s.tilt_x);
                        s.tilt_x = voiced_src;
                        voiced_src = y + sharpness * (y - s.tilt_y);
                        s.tilt_y = y;
                    }
                    if let Some([b0, b1, b2, a1, a2]) = edge {
                        let y = b0 * voiced_src + b1 * s.edge[0] + b2 * s.edge[1] - a1 * s.edge[2] - a2 * s.edge[3];
                        s.edge = [voiced_src, s.edge[0], y, s.edge[2]];
                        voiced_src = y + brilliance * (y - voiced_src);
                    }

                    // Soften periodic energy before adding unvoiced noise.
                    if calibrated {
                        let y = soft_b * voiced_src + s.soften[0];
                        s.soften[0] = s.soften[1] - soft_a1 * y;
                        s.soften[1] = -soft_b * voiced_src - soft_a2 * y;
                        voiced_src -= softness * y;
                    }
                    // 2. Turbulence
                    let mut white = 0.0;
                    let mut asp_src = 0.0;
                    let mut asp_air = 0.0;
                    let mut hnm_src = 0.0;
                    if need_noise {
                        s.rng = xorshift(s.rng);
                        let n1 = (s.rng & 0xffff) as f64 * 0.000030517578125 - 1.0;
                        s.rng = xorshift(s.rng);
                        let n2 = (s.rng & 0xffff) as f64 * 0.000030517578125 - 1.0;
                        white = (n1 + n2) * 0.5;

                        // Two-stage low-passed breath: /h/ and aspiration never click like /k t/.
                        if ah > 0.0003 {
                            s.asp_lp = s.asp_lp * asp_a1 + white * (1.0 - asp_a1);
                            s.asp_lp2 = s.asp_lp2 * asp_a2 + s.asp_lp * (1.0 - asp_a2);
                            asp_air = (white - s.asp_lp) * ah * asp_hf;
                            let glot_mod = 1. - 0.62 * pulsed * (1. - flow_env);
                            asp_src = s.asp_lp2 * ah * glot_mod * asp_gain * leak_gain;
                        }

                        // Band-limited glottal-chink air, gated by the open phase of each cycle.
                        if av > 0.12 {
                            let hi_air = white - s.hnm_prev * 0.84;
                            s.hnm_prev = white;
                            s.hnm_lp = s.hnm_lp * hnm_lp_a + hi_air * (1.0 - hnm_lp_a);
                            hnm_src = s.hnm_lp * flow_env * av * chink * hnm_scale * leak_gain;
                        }
                    }

                    let mut top_out = 0.0;
                    if top_gain > 0.0 {
                        // A narrow air component at fs/4 (6 kHz), through
                        // the same fold opening as the voiced excitation.
                        if calibrated {
                            let air = jet_gain * (white - s.top_x2) - 0.64 * s.leak[1];
                            s.leak = [air, s.leak[0]];
                            let opening = 0.20 + 0.80 * flow_env;
                            let jet = leak_scale * (leak_floor + (1. - leak_floor) * flow_env.powi(3));
                            let leak = opening + leak_mix * (jet - opening);
                            // A short, tapered pressure transient at LF closure.
                            // Use the actual oscillator phase, including jitter,
                            // so upper partials follow pitch through every glide.
                            let mut jet_output = air * leak;
                            if contact[0] + contact[1] > 0. && leak_amount > 0. {
                                let u = (s.glot_phase - 0.78) / (phase_inc * contact_width);
                                jet_output += phonation::contact_pulse(u, contact);
                            }
                            top_out += jet_output * leak_amount * av * top_leak;
                        }
                        let y = top_b0 * (white - 2.0 * s.top_x1 + s.top_x2) - top_a1 * s.top_y1 - top_a2 * s.top_y2;
                        s.top_x2 = s.top_x1;
                        s.top_x1 = white;
                        s.top_y2 = s.top_y1;
                        s.top_y1 = y;
                        top_out += y * av * (0.35 + 0.65 * flow_env) * top_gain * top_leak;
                    }

                    let glot_total = voiced_src + asp_src + hnm_src;

                    // 3. Nasal pole-zero pair
                    let glot_total = {
                        let y = nz_norm * (glot_total + nz_b1 * s.nz_x1 + nz_b2 * s.nz_x2)
                            - np_a1 * s.nm1_1
                            - np_a2 * s.nm1_2;
                        s.nz_x2 = s.nz_x1;
                        s.nz_x1 = glot_total;
                        s.nm1_2 = s.nm1_1;
                        s.nm1_1 = y;
                        y
                    };

                    // 3b. Subglottal coupling, open phase only
                    let glot_total = if trach > 0.0 {
                        let y = tr_norm * (glot_total + tr_b1 * s.tr_x1 + tr_b2 * s.tr_x2) - tr_a1 * s.tr_y1 - tr_a2 * s.tr_y2;
                        s.tr_x2 = s.tr_x1;
                        s.tr_x1 = glot_total;
                        s.tr_y2 = s.tr_y1;
                        s.tr_y1 = y;
                        let open = 1. - pulsed * (1. - flow_env);
                        glot_total + (y - glot_total) * (trach * open).min(1.0)
                    } else {
                        glot_total
                    };

                    // 4. Time-varying oral cascade F1 -> F4 + parallel F2/F3 tap
                    let (a1x, b1x, c1x) = if sti_w > 0.0 {
                        let w = flow_env * sti_w;
                        let (b, c) = (b1c + (b1o - b1c) * w, c1c + (c1o - c1c) * w);
                        (1.0 - b - c, b, c)
                    } else {
                        (a1c, b1c, c1c)
                    };
                    let y1 = (a1x * glot_total + b1x * s.y1_1 + c1x * s.y1_2) * (1.0 - flow_env * open_trach_damp);
                    s.y1_2 = s.y1_1;
                    s.y1_1 = y1;

                    // Move the conjugate poles together, preserving DC gain
                    // and using the same damping in the parallel F2 path.
                    let r = 1. - f2_loss * flow_env;
                    let (b2x, c2x) = (b2c * r, c2c * r * r);
                    let a2x = 1. - b2x - c2x;
                    let y2 = a2x * y1 + b2x * s.y2_1 + c2x * s.y2_2;
                    s.y2_2 = s.y2_1;
                    s.y2_1 = y2;

                    let y3 = a3c * y2 + b3c * s.y3_1 + c3c * s.y3_2;
                    // Couple the lower tract resonances to the nasal
                    // outlet, upstream of the lips and their tissue loss.
                    let nasal_out = nasal_radiation * (y3 - s.y3_1);
                    s.y3_2 = s.y3_1;
                    s.y3_1 = y3;

                    let y4 = a4c * y3 + b4c * s.y4_1 + c4c * s.y4_2;
                    s.y4_2 = s.y4_1;
                    s.y4_1 = y4;
                    y_buf[s_base + i] = y4;

                    let par_diff = glot_total - s.prev_par_in;
                    s.prev_par_in = glot_total;
                    let yp2 = par2_gain * par_diff + b2x * s.p2_1 + c2x * s.p2_2;
                    s.p2_2 = s.p2_1;
                    s.p2_1 = yp2;
                    let yp3 = par3_gain * par_diff + b3c * s.p3_1 + c3c * s.p3_2;
                    s.p3_2 = s.p3_1;
                    s.p3_1 = yp3;
                    par_buf[s_base + i] = yp2 - yp3;

                    // Chest body + voice bar
                    let y_ch = a_ch * chest_in + b_ch * s.ch1 + c_ch * s.ch2;
                    s.ch2 = s.ch1;
                    s.ch1 = y_ch;

                    let y_vb = avb_c * (glot_excite * avb) + bvb * s.vb1 + cvb * s.vb2;
                    s.vb2 = s.vb1;
                    s.vb1 = y_vb;
                    aux_buf[s_base + i] = y_ch * chest_mix + y_vb * VOICE_BAR_MIX + nasal_out;

                    // 5. Frication and bursts (generated at the lips/teeth, bypassing the tissue low-pass)
                    let mut fric_out = 0.0;
                    if has_fric {
                        let fric_mod = 1. - 0.44 * pulsed * (1. - flow_env);
                        // the pressure pulse of a stop release, ahead of its noise
                        let fr_in = white * af * fric_mod + release_click;
                        release_click = 0.0;

                        let y_fr1 = gf1 * (fr_in - rf1 * s.fr1_x2) + bf1 * s.fr1_y1 + cf1 * s.fr1_y2;
                        s.fr1_x2 = s.fr1_x1;
                        s.fr1_x1 = fr_in;
                        s.fr1_y2 = s.fr1_y1;
                        s.fr1_y1 = y_fr1;

                        let y_fr2 = gf2 * (fr_in - rf2 * s.fr2_x2) + bf2 * s.fr2_y1 + cf2 * s.fr2_y2;
                        s.fr2_x2 = s.fr2_x1;
                        s.fr2_x1 = fr_in;
                        s.fr2_y2 = s.fr2_y1;
                        s.fr2_y1 = y_fr2;

                        fric_out = (y_fr1 + y_fr2) * 2.10 * fric_voice_scale;
                        if hp_on {
                            for h in &mut s.hp {
                                let y = hp_b0 * (fric_out - 2.0 * h[0] + h[1]) - hp_a1 * h[2] - hp_a2 * h[3];
                                h[1] = h[0];
                                h[0] = fric_out;
                                h[3] = h[2];
                                h[2] = y;
                                fric_out = y;
                            }
                        }
                        if let Some(sections) = &lp {
                            for (z, &(b0, a1, a2)) in s.flp.iter_mut().zip(sections.iter()) {
                                let y = b0 * fric_out + z[0];
                                z[0] = 2.0 * b0 * fric_out - a1 * y + z[1];
                                z[1] = b0 * fric_out - a2 * y;
                                fric_out = y;
                            }
                        }
                    }

                    let mut dry = fric_mix * (fric_out + asp_air + top_out * air_open);
                    if tone > 0.0004 {
                        s.tone_phase += tone_inc;
                        if s.tone_phase >= 1.0 {
                            s.tone_phase -= 1.0;
                        }
                        // (the breath that drives it is never quite steady)
                        s.rng = xorshift(s.rng);
                        let n = (s.rng & 0xffff) as f64 * 0.000030517578125 - 1.0;
                        s.tone_drift += (n - s.tone_drift) * 0.0015;
                        dry += (TAU * s.tone_phase).sin() * tone * 1.6 * (1.0 + 2.5 * s.tone_drift);
                    }
                    dry_buf[s_base + i] = dry;
                }
            }

            // Pass 2: Static vocal-tract tail (F5 -> F6 -> air -> piriform -> lip rad -> mucosa
            // -> tone_eq -> ap_voiced), processed one filter at a time across the active voiced span.
            if first_voiced_sub < n_substeps {
                let v_start = first_voiced_sub * SUBSTEP_SAMPLES;
                let y_slice = &mut y_buf[v_start..];

                // F5 (+ F6 fused when present)
                if let Some((a6c, b6c, c6c)) = f6 {
                    let (mut z51, mut z52) = (s.y5_1, s.y5_2);
                    let (mut z61, mut z62) = (s.y6_1, s.y6_2);
                    for x in y_slice.iter_mut() {
                        let y5 = a5c * *x + b5c * z51 + c5c * z52;
                        z52 = z51;
                        z51 = y5;
                        let y6 = a6c * y5 + b6c * z61 + c6c * z62;
                        z62 = z61;
                        z61 = y6;
                        *x = y6;
                    }
                    s.y5_1 = z51;
                    s.y5_2 = z52;
                    s.y6_1 = z61;
                    s.y6_2 = z62;
                } else {
                    let (mut z1, mut z2) = (s.y5_1, s.y5_2);
                    for x in y_slice.iter_mut() {
                        let y = a5c * *x + b5c * z1 + c5c * z2;
                        z2 = z1;
                        z1 = y;
                        *x = y;
                    }
                    s.y5_1 = z1;
                    s.y5_2 = z2;
                }
                // Air: upper resonators (fused 2-stage) + 4-stage DF2T high-pass (fused 2-stage)
                if upper_n > 0 {
                    let mut up_buf = [0.0f64; SAMPLES_PER_FRAME];
                    let up_slice = &mut up_buf[v_start..];
                    up_slice.copy_from_slice(y_slice);
                    let mut k = 0usize;
                    while k + 1 < upper_n {
                        let (a0, b0, c0) = upper[k];
                        let (a1, b1, c1) = upper[k + 1];
                        let (mut z01, mut z02) = (s.up_y1[k], s.up_y2[k]);
                        let (mut z11, mut z12) = (s.up_y1[k + 1], s.up_y2[k + 1]);
                        for x in up_slice.iter_mut() {
                            let y0 = a0 * *x + b0 * z01 + c0 * z02;
                            z02 = z01;
                            z01 = y0;
                            let y1 = a1 * y0 + b1 * z11 + c1 * z12;
                            z12 = z11;
                            z11 = y1;
                            *x = y1;
                        }
                        s.up_y1[k] = z01;
                        s.up_y2[k] = z02;
                        s.up_y1[k + 1] = z11;
                        s.up_y2[k + 1] = z12;
                        k += 2;
                    }
                    if k < upper_n {
                        let (a, b, c) = upper[k];
                        let (mut z1, mut z2) = (s.up_y1[k], s.up_y2[k]);
                        for x in up_slice.iter_mut() {
                            let y = a * *x + b * z1 + c * z2;
                            z2 = z1;
                            z1 = y;
                            *x = y;
                        }
                        s.up_y1[k] = z1;
                        s.up_y2[k] = z2;
                    }
                    for pair in 0..2 {
                        let h0 = pair * 2;
                        let h1 = h0 + 1;
                        let (b00, a01, a02) = upper_hp[h0];
                        let (b10, a11, a12) = upper_hp[h1];
                        let b01 = -2.0 * b00;
                        let b11 = -2.0 * b10;
                        let (mut s00, mut s01) = (s.up_hp[h0][0], s.up_hp[h0][1]);
                        let (mut s10, mut s11) = (s.up_hp[h1][0], s.up_hp[h1][1]);
                        for x in up_slice.iter_mut() {
                            let inp = *x;
                            let y0 = b00 * inp + s00;
                            s00 = b01 * inp - a01 * y0 + s01;
                            s01 = b00 * inp - a02 * y0;
                            let y1 = b10 * y0 + s10;
                            s10 = b11 * y0 - a11 * y1 + s11;
                            s11 = b10 * y0 - a12 * y1;
                            *x = y1;
                        }
                        s.up_hp[h0] = [s00, s01];
                        s.up_hp[h1] = [s10, s11];
                    }
                    let in_base = upper_gain * (1.0 - air_after_muc);
                    let out_base = upper_gain * air_after_muc;
                    for sub in first_voiced_sub..n_substeps {
                        let sb = sub * SUBSTEP_SAMPLES;
                        let air_open = air_open_sub[sub];
                        let g_in = in_base * air_open;
                        let g_out = out_base * air_open;
                        for idx in sb..sb + SUBSTEP_SAMPLES {
                            let u = up_buf[idx];
                            y_buf[idx] += u * g_in;
                            aux_buf[idx] += u * g_out;
                        }
                    }
                }
                // Piriform-fossa notch
                {
                    let (mut x1, mut x2, mut y1, mut y2) = (s.pir_x1, s.pir_x2, s.pir_y1, s.pir_y2);
                    for x in y_buf[v_start..].iter_mut() {
                        let inp = *x;
                        let y = pir_norm * (inp + pir_b1 * x1 + pir_b2 * x2) - pir_a1 * y1 - pir_a2 * y2;
                        x2 = x1;
                        x1 = inp;
                        y2 = y1;
                        y1 = y;
                        *x = y;
                    }
                    s.pir_x1 = x1;
                    s.pir_x2 = x2;
                    s.pir_y1 = y1;
                    s.pir_y2 = y2;
                }
                // Lip radiation (+6 dB/oct) + parallel tap + mucosa two-pole low-pass + chest/vb/air_bypass
                {
                    let mut prev_oral = s.prev_oral;
                    let (mut m1, mut m2) = (s.muc1, s.muc2);
                    for sub in first_voiced_sub..n_substeps {
                        let sb = sub * SUBSTEP_SAMPLES;
                        let rad_g = 1.58 * oral_open_sub[sub];
                        let (mp, mg) = muc_sub[sub];
                        for idx in sb..sb + SUBSTEP_SAMPLES {
                            let y_pir = y_buf[idx];
                            let oral_raw = (y_pir - prev_oral) * rad_g + par_buf[idx];
                            prev_oral = y_pir;
                            m1 = mp * m1 + mg * oral_raw;
                            m2 = mp * m2 + mg * m1;
                            y_buf[idx] = m2 + aux_buf[idx];
                        }
                    }
                    s.prev_oral = prev_oral;
                    s.muc1 = m1;
                    s.muc2 = m2;
                }
                // Tone equalizer (fused 2 biquads per pass over active voiced span)
                if tone_eq_n > 0 {
                    let v_slice = &mut y_buf[v_start..];
                    let mut k = 0usize;
                    while k + 1 < tone_eq_n {
                        let c0 = tone_eq[k];
                        let c1 = tone_eq[k + 1];
                        let (mut z00, mut z01) = (s.eq_z[k][0], s.eq_z[k][1]);
                        let (mut z10, mut z11) = (s.eq_z[k + 1][0], s.eq_z[k + 1][1]);
                        for x in v_slice.iter_mut() {
                            let inp = *x;
                            let y0 = c0[0] * inp + z00;
                            z00 = c0[1] * inp - c0[3] * y0 + z01;
                            z01 = c0[2] * inp - c0[4] * y0;
                            let y1 = c1[0] * y0 + z10;
                            z10 = c1[1] * y0 - c1[3] * y1 + z11;
                            z11 = c1[2] * y0 - c1[4] * y1;
                            *x = y1;
                        }
                        s.eq_z[k] = [z00, z01];
                        s.eq_z[k + 1] = [z10, z11];
                        k += 2;
                    }
                    if k < tone_eq_n {
                        let c = tone_eq[k];
                        let (mut z0, mut z1) = (s.eq_z[k][0], s.eq_z[k][1]);
                        for x in v_slice.iter_mut() {
                            let inp = *x;
                            let y = c[0] * inp + z0;
                            z0 = c[1] * inp - c[3] * y + z1;
                            z1 = c[2] * inp - c[4] * y;
                            *x = y;
                        }
                        s.eq_z[k] = [z0, z1];
                    }
                }
                // Phase-dispersion all-pass chain (fused 2 stages per pass)
                if let Some(secs) = &ap_voiced {
                    let v_slice = &mut y_buf[v_start..];
                    let mut k = 0usize;
                    while k + 1 < secs.len() {
                        let (b00, b01) = secs[k];
                        let (b10, b11) = secs[k + 1];
                        let (mut z00, mut z01) = (s.ap_z[k][0], s.ap_z[k][1]);
                        let (mut z10, mut z11) = (s.ap_z[k + 1][0], s.ap_z[k + 1][1]);
                        for x in v_slice.iter_mut() {
                            let inp = *x;
                            let y0 = b00 * inp + z00;
                            z00 = b01 * (inp - y0) + z01;
                            z01 = inp - b00 * y0;
                            let y1 = b10 * y0 + z10;
                            z10 = b11 * (y0 - y1) + z11;
                            z11 = y0 - b10 * y1;
                            *x = y1;
                        }
                        s.ap_z[k] = [z00, z01];
                        s.ap_z[k + 1] = [z10, z11];
                        k += 2;
                    }
                    if k < secs.len() {
                        let (b0, b1) = secs[k];
                        let (mut z0, mut z1) = (s.ap_z[k][0], s.ap_z[k][1]);
                        for x in v_slice.iter_mut() {
                            let inp = *x;
                            let y = b0 * inp + z0;
                            z0 = b1 * (inp - y) + z1;
                            z1 = inp - b0 * y;
                            *x = y;
                        }
                        s.ap_z[k] = [z0, z1];
                    }
                }
                for idx in v_start..SAMPLES_PER_FRAME {
                    dry_buf[idx] += y_buf[idx];
                }
                if !frame_had_voiced_drive && !has_larynx && s.voiced_is_silent(tone_eq_n) {
                    s.clear_voiced();
                }
            }

            // Refine the tract output before room reflections, limiting and RMS measurement.
            if let Some(detail) = &mut self.detail {
                detail.process(&self.frames, fi, drive.vowel, &mut dry_buf);
            }
            // Pass 3: Blocked room tail + DC blocker + soft limiter
            if room_on {
                self.room.add_frame(&mut dry_buf);
            }
            let mut frame_sq_sum = 0.0f64;
            {
                let (mut dc_x1, mut dc_y1) = (s.dc_x1, s.dc_y1);
                let out_slice = &mut out[write_idx..write_idx + SAMPLES_PER_FRAME];
                for (dst, &studio_sig) in out_slice.iter_mut().zip(dry_buf.iter()) {
                    let clean = studio_sig - dc_x1 + 0.993 * dc_y1;
                    dc_x1 = studio_sig;
                    dc_y1 = clean;

                    let mut v = clean * out_gain;
                    if v > 0.72 {
                        let ex = v - 0.72;
                        v = 0.72 + 0.24 * (ex / (0.28 + ex));
                    } else if v < -0.72 {
                        let ex = -v - 0.72;
                        v = -0.72 - 0.24 * (ex / (0.28 + ex));
                    }
                    *dst = v as f32;
                    frame_sq_sum += v * v;
                }
                s.dc_x1 = dc_x1;
                s.dc_y1 = dc_y1;
            }
            write_idx += SAMPLES_PER_FRAME;

            if is_real_frame {
                let raw_rms = (frame_sq_sum / SAMPLES_PER_FRAME as f64).sqrt();
                self.frames[fi].rms = clamp(clamp(raw_rms * 3.1, 0.0, 1.0) * self.energy_scale, 0.0, 1.0);
            }
        }

        if self.frame_idx >= total_frames && self.tail_frames_left == 0 {
            self.done = true;
        }
        self.st = s;
        write_idx
    }

    /// A stream cannot rescale the loudness of its frames to 0..1 afterwards as `render_all`
    /// does: it sets the scale beforehand, from a test render (1 / the loudest frame).
    pub fn set_energy_scale(&mut self, scale: f64) {
        self.energy_scale = scale;
    }

    /// For singing, laughs, sighs and the other vocal sounds: they keep the brighter source
    /// they were shaped with (the sounds judged by a sound tagger, not a speech model),
    /// without the man's speech tilt, which made his laugh and giggle 2 dB quieter and duller.
    pub fn set_bright_source(&mut self) {
        self.speech_tilt = false;
    }

    /// Renders the whole utterance offline: peak-normalized to 0.86 with short fades,
    /// and per-frame loudness rescaled to 0..1. Consumes the renderer's frames once.
    pub fn render_all(&mut self) -> Vec<f32> {
        let n_frames = self.frames.len();
        let total = n_frames * SAMPLES_PER_FRAME;
        let mut pcm = vec![0.0f32; total];
        if total == 0 {
            return pcm;
        }
        self.render(n_frames, &mut pcm);

        let mut peak_abs = 0.001f64;
        for &v in &pcm {
            let a = (v as f64).abs();
            if a > peak_abs {
                peak_abs = a;
            }
        }
        let gain = normalization_gain(peak_abs);
        let fade = if total > 576 {
            144
        } else {
            (total as f64 * 0.25).floor() as usize
        };
        let tail_start = total - fade;
        let inv_fade = if fade > 0 { 1.0 / fade as f64 } else { 1.0 };

        for (i, sample) in pcm.iter_mut().enumerate() {
            let mut g = gain;
            if i < fade {
                g = gain * (i as f64 * inv_fade);
            } else if i > tail_start {
                g = gain * ((total - i) as f64 * inv_fade);
            }
            let v = clamp(*sample as f64 * g, -0.96, 0.96);
            *sample = v as f32;
        }

        let max_rms = self.frames.iter().map(|f| f.rms).fold(0.001f64, f64::max);
        let inv_max_rms = 1.0 / max_rms;
        for f in self.frames.iter_mut() {
            f.rms = clamp(f.rms * inv_max_rms, 0.0, 1.0);
        }
        pcm
    }
}

#[cfg(test)]
mod tract_tests {
    use super::*;

    #[test]
    fn frication_starts_during_the_airflow_ramp_even_at_fixed_frequencies() {
        let mut cfg = VoiceConfig::male();
        cfg.room = 0.;
        let mut frames = vec![silent_tail_frame(cfg.pitch_hz); 2];
        frames[1].phone = Ph::S;
        frames[1].af = 0.3;
        frames[1].fric_g1 = 0.7;
        let mut renderer = Renderer::new(frames, &cfg);
        let mut pcm = [0.; SAMPLES_PER_FRAME];
        renderer.render(1, &mut pcm);
        assert!(pcm[..SUBSTEP_SAMPLES].iter().all(|&x| x == 0.));
        assert!(pcm[SUBSTEP_SAMPLES..].iter().any(|&x| x.abs() > 1e-4));
    }

    #[test]
    fn skipped_silence_does_not_replay_filter_state() {
        let mut cfg = VoiceConfig::female();
        cfg.room = 0.;
        let mut frames = vec![silent_tail_frame(cfg.pitch_hz); 5];
        for f in &mut frames[2..] {
            f.phone = Ph::S;
            f.af = 0.3;
            f.fric_g1 = 0.7;
            f.fric_hp = 3500.;
        }
        let mut reference = Renderer::new(frames.clone(), &cfg);
        let mut prior = Renderer::new(frames, &cfg);
        prior.st.hp[0][0] = 0.01;
        prior.st.fr1_x2 = 0.002;
        prior.st.y3_2 = 0.00001;
        prior.st.dc_x1 = 0.00001;
        let mut a = [0.; 4 * SAMPLES_PER_FRAME];
        let mut b = a;
        reference.render(4, &mut a);
        prior.render(1, &mut b[..SAMPLES_PER_FRAME]);
        prior.render(3, &mut b[SAMPLES_PER_FRAME..]);
        assert_eq!(a, b);
    }

    #[test]
    fn highest_notes_have_a_band_limited_pulse() {
        assert!(MIP_HARMONICS.windows(2).all(|h| h[0] > h[1]));
        assert!(*MIP_HARMONICS.last().unwrap() * 980 < SAMPLE_RATE as usize / 2);
    }
}
