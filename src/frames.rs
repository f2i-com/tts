//! Rasterizes the segmental timeline into 5 ms control frames: voice-source levels,
//! formant targets, the intonation contour and articulator positions, then shapes the
//! formant transitions between neighbouring sounds.

use crate::config::{Gender, VoiceConfig};
use crate::phone::Ph;
use crate::tables;
use crate::timeline::{clamp, ClauseMeta, Seg, Shape, Timeline};
use crate::tune;

pub const FRAME_MS: f64 = 5.0;
const FRAME_SEC: f64 = FRAME_MS / 1000.0;
const PI: f64 = std::f64::consts::PI;

/// One 5 ms control frame.
#[derive(Clone, Debug)]
pub struct Frame {
    pub t_sec: f64,
    pub clause_idx: i32,
    pub micro_f0: f64,
    /// Extra fold motion in Hz, before jitter. The planned f0 remains
    /// independent of tract detail for animation and voice editing.
    pub source_pitch_offset_hz: f32,
    pub f0: f64,
    pub f1: f64,
    pub f2: f64,
    pub f3: f64,
    pub b1: f64,
    pub b2: f64,
    pub b3: f64,
    /// Voicing amplitude.
    pub av: f64,
    /// Aspiration (breath noise at the glottis).
    pub ah: f64,
    /// Frication (noise at the mouth constriction).
    pub af: f64,
    /// Voice bar during voiced closures.
    pub avb: f64,
    pub nasal: f64,
    pub oral_seal: f64,
    pub fnz: f64,
    pub lax: f64,
    /// Creak: 0 = regular pulses, 1 = every other pulse weak and late (the irregular voice
    /// that real speakers fall into at the end of a phrase).
    pub creak: f64,
    pub fric_f1: f64,
    pub fric_b1: f64,
    pub fric_f2: f64,
    pub fric_b2: f64,
    pub fric_g1: f64,
    pub fric_g2: f64,
    /// Low cut-off of the frication noise, Hz.
    pub fric_hp: f64,
    /// High cut-off of the frication noise, Hz (0 = none).
    pub fric_lp: f64,
    /// A whistled tone: its pitch in Hz and its level (0 = none). Speech has none; see
    /// `vocal`.
    pub tone_hz: f64,
    pub tone: f64,
    pub is_closure: bool,
    pub is_burst: bool,
    pub stress: u8,
    // Articulators (0..1), for lip-sync / mouth animation.
    pub jaw: f64,
    pub t_h: f64,
    pub t_f: f64,
    pub t_tip: f64,
    pub lip_r: f64,
    pub lip_s: f64,
    pub lip_c: f64,
    pub velum: f64,
    pub phone: Ph,
    pub word: i32,
    /// Estimated loudness before rendering, measured loudness after.
    pub rms: f64,
}

// Signed sixteenths of a semitone at 40 ms intervals from the two
// voiced edges, fitted on accepted pairs by tools/fit_intonation.py.
fn sentence_edges(frames: &mut [Frame], kind: usize, female: bool, amount: f64, register: f64) {
    let data: &[u8; 108] = std::hint::black_box(include_bytes!("render/intonation.bin"));
    let voiced = |f: &Frame| f.av > 0.25 && f.clause_idx >= 0;
    let Some(first) = frames.iter().position(voiced) else {
        return;
    };
    let last = frames.iter().rposition(voiced).unwrap();
    let len = last - first;
    // A very short reply has no stable middle to anchor the correction.
    let strength = amount * ((len as f64 - 40.) / 96.).clamp(0., 1.);
    if strength == 0. {
        return;
    }
    let base = (kind * 2 + usize::from(female)) * 18;
    let value = |side: usize, distance: usize| {
        if distance >= 80 {
            return 0.;
        }
        let at = |i: usize| {
            if i >= 9 {
                0.
            } else {
                data[base + side * 9 + i] as i8 as f64 / 16.
            }
        };
        let i = distance / 8;
        let t = (distance % 8) as f64 / 8.;
        at(i) * (1. - t) + at(i + 1) * t
    };
    let onset = match kind {
        1 => 0.92,
        2 => 0.65,
        _ if female => 0.56,
        _ => 0.45,
    };
    // Only soften a deep statement fall. Measure it at the last
    // clearly voiced frame, before the folds fade into breath. Reserve
    // a four-semitone descent before smoothing and the learned release.
    let lift = if kind == 0 {
        let edge = frames[first..=last].iter().rev().find(|f| f.av > 0.4).unwrap_or(&frames[last]);
        let drop = 12. * (register / edge.f0.max(50.)).log2();
        (drop - 4.).clamp(0., if female { 1.25 } else { 1.7 })
    } else {
        0.
    };
    for (i, f) in frames[first..=last].iter_mut().enumerate() {
        let u = ((len - i) as f64 / 40.).min(1.);
        let tail = lift * (1. - u * u).powi(2);
        let st = onset * value(0, i) + 0.38 * value(1, len - i) + tail;
        if st != 0. {
            f.f0 = clamp(f.f0 * 2f64.powf(st * strength / 12.), 55., 520.);
        }
    }
}

struct Accent {
    t_peak: f64,
    amp: f64,
    sigma: f64,
}

struct ClauseSpan {
    start_sec: f64,
    end_sec: f64,
    accents: Vec<Accent>,
    meta: ClauseMeta,
}

/// Articulatory class of a segment; decides how its formants move into its neighbours.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Class {
    Pause,
    /// Silent (or voice-bar) closure of a stop: formants sit at the consonant's locus.
    Closure,
    /// Burst / aspiration after a stop closure.
    Release,
    Vowel,
    Glide,
    Liquid,
    Nasal,
    Fricative,
    Aspirate,
}

fn class_of(seg: &Seg) -> Class {
    let ph = seg.phone;
    if ph == Ph::SIL {
        Class::Pause
    } else if tables::stop(ph).is_some() {
        if seg.is_closure {
            Class::Closure
        } else {
            Class::Release
        }
    } else if ph.is_vowel() {
        Class::Vowel
    } else {
        match ph {
            Ph::W | Ph::Y => Class::Glide,
            Ph::L | Ph::R => Class::Liquid,
            Ph::M | Ph::N | Ph::NG => Class::Nasal,
            Ph::HH => Class::Aspirate,
            _ => Class::Fricative,
        }
    }
}

/// How the formants cross the boundary between segment classes `a` and `b`:
/// (ms of transition inside `a`, ms inside `b`, weight of `b`'s target at the boundary).
///
/// Consonants dominate the boundary value (their constriction sets the resonances), the
/// audible movement happens inside the neighbouring vowel, and glides move slowly.
fn transition_rule(a: Class, b: Class) -> (f64, f64, f64) {
    use Class::*;
    match (a, b) {
        (Pause, _) | (_, Pause) => (0.0, 0.0, 0.5),
        (Vowel, Closure) => (50.0, 10.0, 0.78),
        (Closure, Release) => (0.0, 5.0, 0.0),
        (Release, Vowel) => (5.0, 40.0, 0.35),
        (Closure, Vowel) => (0.0, 45.0, 0.15),
        (Vowel, Vowel) => (35.0, 35.0, 0.5),
        (Vowel, Glide) => (55.0, 30.0, 0.62),
        (Glide, Vowel) => (30.0, 60.0, 0.38),
        (Vowel, Liquid) => (45.0, 25.0, 0.58),
        (Liquid, Vowel) => (25.0, 50.0, 0.42),
        (Vowel, Nasal) => (45.0, 10.0, 0.72),
        (Nasal, Vowel) => (10.0, 45.0, 0.28),
        (Vowel, Fricative) => (40.0, 15.0, 0.66),
        (Fricative, Vowel) => (15.0, 40.0, 0.34),
        (Fricative, Glide) => (15.0, 8.0, 0.78),
        (Vowel, Aspirate) | (Aspirate, Vowel) => (15.0, 15.0, 0.5),
        (Release, Liquid) | (Release, Glide) => (5.0, 35.0, 0.35),
        (Liquid, Closure) => (18.0, 10.0, 0.52),
        (Closure, _) => (0.0, 20.0, 0.2),
        (_, Closure) => (25.0, 10.0, 0.75),
        (Vowel, Release) | (Release, _) => (10.0, 15.0, 0.5),
        _ => (15.0, 15.0, 0.5),
    }
}

fn smoothstep(t: f64) -> f64 {
    let t = clamp(t, 0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Hold the nucleus briefly, then glide toward the offglide. In /oy/
/// a longer rounded start and full glide keep “joy” distinct from “jaw”.
pub(crate) fn diphthong_glide(ph: Ph, u: f64) -> f64 {
    let (hold, reach) = if ph == Ph::OY {
        (0.4, 1.0)
    } else {
        (tune("dip_hold", 0.22), tune("dip_reach", 0.94))
    };
    smoothstep((u - hold) / (1.0 - hold)) * reach
}

// Vowel-side span as a percentage of the class rule. Each pair contains
// [F1, F2, F3] on entry and exit, respectively. Fitted to paired Qwen
// readings with tools/fit_coarticulation.py. No audio or decoder at runtime.
type Timing = [[[u8; 3]; 2]; 5];
const MALE_TIMING: Timing = [
    [[127, 169, 147], [109, 122, 107]], // stops
    [[125, 161, 125], [110, 138, 126]], // fricatives
    [[136, 136, 137], [116, 117, 97]],  // nasals
    [[142, 129, 133], [158, 140, 153]], // liquids
    [[126, 118, 130], [107, 105, 111]], // glides
];
const FEMALE_TIMING: Timing = [
    [[132, 148, 155], [113, 122, 133]],
    [[140, 158, 127], [110, 130, 144]],
    [[141, 121, 156], [119, 108, 114]],
    [[138, 128, 122], [146, 130, 140]],
    [[113, 113, 148], [98, 101, 106]],
];

fn vowel_timing(a: Class, b: Class, timing: &Timing, fit: f64) -> [f64; 3] {
    use Class::*;
    let (neighbour, side) = match (a, b) {
        (c, Vowel) => (c, 0),
        (Vowel, c) => (c, 1),
        _ => return [1.0; 3],
    };
    let group = match neighbour {
        Closure | Release => 0,
        Fricative => 1,
        Nasal => 2,
        Liquid => 3,
        Glide => 4,
        _ => return [1.0; 3],
    };
    timing[group][side].map(|p| 1.0 + fit * (f64::from(p) - 100.0) * 0.01)
}

#[derive(Clone, Copy, Default)]
struct Transition {
    span: [f64; 3],
    target: [f64; 3],
}

/// Find V-C-V once per consonant token. A stop can occupy one, two or
/// three segments (closure, burst and aspiration), even between vowels.
fn across_consonant(segs: &[Seg], vowel: usize) -> Option<usize> {
    let first = &segs[vowel];
    let consonant = segs.get(vowel + 1)?;
    if !first.phone.is_vowel()
        || consonant.token < 0
        || consonant.phone.is_vowel()
        || first.clause_idx < 0
        || consonant.clause_idx != first.clause_idx
    {
        return None;
    }
    let mut next = vowel + 2;
    while segs.get(next)?.token == consonant.token {
        next += 1;
    }
    (segs[next].phone.is_vowel() && segs[next].clause_idx == first.clause_idx).then_some(next)
}

/// Replaces the stepwise formant targets with class-specific transitions.
fn shape_transitions(
    frames: &mut [Frame],
    segs: &[Seg],
    bounds: &[(usize, usize)],
    cfg: &VoiceConfig,
    crisp_speed: f64,
) {
    let female = cfg.gender == Gender::Female;
    let timing = if female { &FEMALE_TIMING } else { &MALE_TIMING };
    let fit = tune("coart_fit", 1.0);
    let scale = tune("tr_scale", 0.55) / crisp_speed;
    let formant_scale = cfg.formant_scales();
    let undershoot_ms = tune("undershoot", 30.0);
    let xword_tr = tune("xword_tr", if female { 1.0 } else { 0.95 });
    let raw: Vec<[f64; 3]> = frames.iter().map(|f| [f.f1, f.f2, f.f3]).collect();
    let n_seg = bounds.len();
    let loci: Vec<Option<[f64; 3]>> = segs[..n_seg]
        .iter()
        .map(|s| {
            s.locus
                .map(|l| [l[0] * formant_scale[0], l[1] * formant_scale[1], l[2] * formant_scale[2]])
        })
        .collect();
    let classes: Vec<Class> = segs[..n_seg].iter().map(class_of).collect();
    let mut left = vec![None; n_seg];
    let mut right = vec![None; n_seg];

    for k in 0..n_seg.saturating_sub(1) {
        let (ms_a, ms_b, w) = transition_rule(classes[k], classes[k + 1]);
        if ms_a == 0.0 && ms_b == 0.0 {
            continue;
        }
        let w_scale = if segs[k].word >= 0 && segs[k + 1].word >= 0 && segs[k].word != segs[k + 1].word {
            xword_tr
        } else {
            1.0
        };
        // Nasals pull their neighbours toward the closure's locus but keep their own
        // murmur resonances, so the spectrum switches abruptly at the closure, as in speech.
        let ta = loci[k].unwrap_or(raw[bounds[k].1 - 1]);
        let tb = loci[k + 1].unwrap_or(raw[bounds[k + 1].0]);
        let stretch = vowel_timing(classes[k], classes[k + 1], timing, fit);
        // A longer gesture should not drag the whole vowel towards the
        // consonant. Trade depth for width at their common boundary.
        // Liquids and glides are voiced throughout. Preserve their locus
        // so the change is gradual on the consonant side too.
        let neighbour = if classes[k] == Class::Vowel { classes[k + 1] } else { classes[k] };
        let compensate = if matches!(neighbour, Class::Liquid | Class::Glide) { 0.35 } else { 1.0 };
        let mut target = [0.0; 3];
        for j in 0..3 {
            let pull = compensate * (1.0 - 1.0 / stretch[j]);
            let weight = if classes[k] == Class::Vowel {
                w * (1.0 - pull)
            } else {
                w + (1.0 - w) * pull
            };
            target[j] = ta[j] + (tb[j] - ta[j]) * weight;
        }
        let transition = |ms: f64, own: Class| {
            let width = ms * scale * w_scale / FRAME_MS;
            let span = if own == Class::Vowel {
                stretch.map(|s| width * s)
            } else {
                [width.round(); 3]
            };
            Transition { span, target }
        };
        if loci[k].is_none() {
            right[k] = Some(transition(ms_a, classes[k]));
        }
        if loci[k + 1].is_none() {
            left[k + 1] = Some(transition(ms_b, classes[k + 1]));
        }
    }

    // Öhman (1966) vowel-to-vowel coarticulation across a single intervening consonant:
    // the tongue body anticipates V2 at the end of V1 and carries V1 into the start of V2.
    let vv_coart = tune("vv_coart", 0.10);
    if vv_coart > 0.0 {
        for prev_v in 0..n_seg {
            let Some(next_v) = across_consonant(&segs[..n_seg], prev_v) else {
                continue;
            };
            // Labials allow the tongue body to move most freely; velars constrain it most.
            let c_w = match segs[prev_v + 1].phone {
                Ph::P | Ph::B | Ph::M | Ph::F | Ph::V => 1.0,
                Ph::T | Ph::D | Ph::N | Ph::S | Ph::Z | Ph::TH | Ph::DH => 0.7,
                _ => 0.4,
            } * vv_coart;
            // A diphthong leaves from its offglide and enters at its nucleus.
            let v1 = raw[bounds[prev_v].1 - 1];
            let v2 = raw[bounds[next_v].0];
            if let Some(Transition { target: vb, .. }) = &mut right[prev_v] {
                for j in 0..3 {
                    vb[j] += (v2[j] - vb[j]) * c_w;
                }
            }
            if let Some(Transition { target: vb, .. }) = &mut left[next_v] {
                for j in 0..3 {
                    vb[j] += (v1[j] - vb[j]) * c_w;
                }
            }
        }
    }

    // Undershoot: a vowel that is over quickly never gets all the way to its target - the
    // tongue is still on its way from the previous sound and already leaving for the next.
    let mut raw = raw;
    if undershoot_ms > 0.0 {
        for k in 0..n_seg {
            if classes[k] != Class::Vowel {
                continue;
            }
            let (s, e) = bounds[k];
            let (Some(l), Some(r)) = (left[k], right[k]) else {
                continue;
            };
            let pull = (-((e - s) as f64 * FRAME_MS) / undershoot_ms).exp();
            for frame in raw.iter_mut().take(e).skip(s) {
                for j in 0..3 {
                    let context = 0.5 * (l.target[j] + r.target[j]);
                    frame[j] += (context - frame[j]) * pull;
                }
            }
        }
    }

    for k in 0..n_seg {
        let (s, e) = bounds[k];
        let len = (e - s) as f64;
        let mut l = left[k].unwrap_or_default();
        let mut r = right[k].unwrap_or_default();
        // Fit each pair of gestures into the segment without rounding either
        // side to a whole frame. Even a very short vowel keeps its nucleus.
        for j in 0..3 {
            let total = l.span[j] + r.span[j];
            if total > len {
                l.span[j] *= len / total;
                r.span[j] *= len / total;
            }
        }
        for i in s..e {
            let mut v = raw[i];
            let x = (i - s) as f64 + 0.5;
            for j in 0..3 {
                if x < l.span[j] {
                    v[j] += (l.target[j] - v[j]) * smoothstep(1.0 - x / l.span[j]);
                } else if len - x < r.span[j] {
                    v[j] += (r.target[j] - v[j]) * smoothstep(1.0 - (len - x) / r.span[j]);
                }
            }
            frames[i].f1 = v[0];
            frames[i].f2 = v[1];
            frames[i].f3 = v[2];
        }
    }

    // Round the corners within each spoken phrase (zero-phase, ~6 ms).
    // A silent gap can already carry the following phrase's formants.
    let connected = |a: &Frame, b: &Frame| a.clause_idx >= 0 && a.clause_idx == b.clause_idx;
    let a = 0.55;
    let n = frames.len();
    for i in 1..n {
        if !connected(&frames[i - 1], &frames[i]) {
            continue;
        }
        let (p1, p2, p3) = (frames[i - 1].f1, frames[i - 1].f2, frames[i - 1].f3);
        let c = &mut frames[i];
        c.f1 = p1 + (c.f1 - p1) * a;
        c.f2 = p2 + (c.f2 - p2) * a;
        c.f3 = p3 + (c.f3 - p3) * a;
    }
    for i in (0..n.saturating_sub(1)).rev() {
        if !connected(&frames[i], &frames[i + 1]) {
            continue;
        }
        let (n1, n2, n3) = (frames[i + 1].f1, frames[i + 1].f2, frames[i + 1].f3);
        let c = &mut frames[i];
        c.f1 = n1 + (c.f1 - n1) * a;
        c.f2 = n2 + (c.f2 - n2) * a;
        c.f3 = n3 + (c.f3 - n3) * a;
    }

    // Hold the outgoing tract while voicing decays. Move to the next
    // sound in the silent middle of the gap, leaving inhalations intact.
    for (k, &(s, e)) in bounds.iter().enumerate() {
        if classes[k] != Class::Pause
            || segs[k].s.ah > 0.0
            || s == 0
            || e == n
            || frames[s - 1].phone == Ph::SIL
            || frames[e].phone == Ph::SIL
        {
            continue;
        }
        let a = &frames[s - 1];
        let b = &frames[e];
        let (from, to) = ([a.f1, a.f2, a.f3], [b.f1, b.f2, b.f3]);
        for (i, f) in frames[s..e].iter_mut().enumerate() {
            let t = smoothstep(2.0 * (i as f64 + 0.5) / (e - s) as f64 - 0.5);
            f.f1 = from[0] + t * (to[0] - from[0]);
            f.f2 = from[1] + t * (to[1] - from[1]);
            f.f3 = from[2] + t * (to[2] - from[2]);
        }
    }
}

pub fn rasterize(timeline: &Timeline, cfg: &VoiceConfig) -> Vec<Frame> {
    let female = cfg.gender == Gender::Female;
    let h_noise = tune("h_noise", 0.95);
    let zv_bar = tune("zv_bar", 1.0);
    // How breathy the very end of a phrase gets.
    let tail_lax = tune("tail_lax", 0.42);
    let tail_drop = tune("tail_drop", 0.16);
    // Creak at the end of a phrase (development hooks: how strong, and from which point of
    // the last vowel).
    // Vocal fry as a phrase runs out (the `creak` setting: 0.5 is the plain voices' amount;
    // more also starts it earlier in the last vowel).
    let creak_amount = clamp(cfg.creak, 0.0, 1.0);
    let tail_creak = (tune("tail_creak", 0.22) * creak_amount / 0.5).min(1.0);
    let creak_from = tune("creak_from", 0.6) - 0.3 * ((creak_amount - 0.5) / 0.5).max(0.0);
    let base_f0 = cfg.pitch_hz;
    let formant_scale = cfg.tract_scale();
    let [f1_scale, f2_scale, f3_scale] = cfg.formant_scales();

    let breathiness = clamp(cfg.breathiness, 0.0, 0.85);
    // A breathy voice: the folds part along their length and never quite close, so the pulse
    // is slack, breath streams through, and the first resonance is damped (all only above the
    // plain voices' own breathiness, which they were tuned with). Without this the setting
    // hardly changed the voice: at its most the harmonics stood 1 dB less above the noise;
    // now 6 dB (male) and 7 dB (female) less, as in a really breathy voice.
    let breathy = crate::config::breathy_excess(breathiness);
    let breathy_lax = tune("breathy_lax", 0.3) * breathy;
    let breathy_ah = tune("breathy_ah", 0.2) * breathy;
    let breathy_b1 = tune("breathy_b1", 40.0) * breathy;
    let base_nasality = clamp(cfg.nasality, 0.0, 0.80);
    let crispness = clamp(cfg.crispness, 0.45, 1.6);
    let expressiveness = clamp(cfg.expressiveness, 0.0, 3.0);
    let whisper = cfg.whisper;
    let female_glottal_damp = if female { 36.0 } else { 0.0 };
    let female_b2_damp = if female { 18.0 } else { 0.0 };
    let female_b3_damp = if female { 10.8 } else { 0.0 };
    let b1_wall = if female { 0.0 } else { tune("b1_wall_m", 14.0) };

    let acc_peak = tune("acc_peak", 0.30);
    let fric_edge = tune("fric_edge", 0.22);
    let fric_pow = tune("fric_pow", 0.75);
    let fric_peak = tune("fric_peak", 1.18);
    let nasal_ramp = tune("nasal_ramp", 0.85);
    let v_onset_lift = if cfg.folds { 0.0 } else { tune("v_onset_lift", if female { 1.0 } else { 0.75 }) };

    // Pass 1: frames + per-clause timing and accent centres.
    let mut clause_spans: Vec<ClauseSpan> = timeline
        .clauses
        .iter()
        .map(|m| ClauseSpan {
            start_sec: -1.0,
            end_sec: 0.0,
            accents: Vec::new(),
            meta: *m,
        })
        .collect();

    let mut frames: Vec<Frame> = Vec::new();
    let mut bounds: Vec<(usize, usize)> = Vec::with_capacity(timeline.segments.len());
    let mut seg_cursor = 0.0f64;

    for (index, seg) in timeline.segments.iter().enumerate() {
        let s = &seg.s;
        let n_f = ((s.dur / FRAME_MS + 0.5).floor() as i64).max(1) as usize;
        let seg_dur_sec = n_f as f64 * FRAME_SEC;
        let c_idx = seg.clause_idx;
        let first_frame = frames.len();

        // A tongue groove can be held while the lips move independently.
        // Track the extra lip protrusion at both ends of the sibilant.
        // Stop the gesture at a pause, even if the next vowel is close.
        let (mut carry, mut anticipate) = (0., 0.);
        if seg.phone.is_sibilant() {
            if let Some(prev) = timeline.segments[..index].last() {
                if prev.phone.is_vowel() {
                    carry = (prev.glide.as_ref().unwrap_or(&prev.s).lip_r - s.lip_r).max(0.);
                }
            }
            let mut lead = 1.;
            for next in &timeline.segments[index + 1..] {
                if next.phone == Ph::SIL || lead <= 0. {
                    break;
                }
                if next.phone.is_vowel() || matches!(next.phone, Ph::W | Ph::R) {
                    anticipate = lead * (next.s.lip_r - s.lip_r).max(0.);
                    break;
                }
                lead -= next.s.dur / 120.;
            }
        }

        if c_idx >= 0 && (c_idx as usize) < clause_spans.len() {
            let cs = &mut clause_spans[c_idx as usize];
            if cs.start_sec < 0.0 {
                cs.start_sec = seg_cursor;
            }
            cs.end_sec = seg_cursor + seg_dur_sec;
            if seg.accent_boost.abs() > 0.004 {
                // Let a strong accent build a little longer before it
                // falls. Keep weak syllables and question dips in place.
                let peak_at = if seg.glide.is_some() { acc_peak * 0.8 } else { acc_peak };
                let delay = if seg.stress == 1 && !whisper {
                    0.075 * (seg.accent_boost / 0.35).clamp(0.0, 1.0)
                } else { 0.0 };
                cs.accents.push(Accent {
                    t_peak: seg_cursor + seg_dur_sec * (peak_at + delay + seg.peak_delay),
                    amp: seg.accent_boost,
                    sigma: (seg_dur_sec * 0.72).clamp(0.068, 0.105),
                });
            }
        }

        for fi in 0..n_f {
            let u = if n_f > 1 {
                fi as f64 / (n_f - 1) as f64
            } else {
                0.5
            };
            // The short cavity in front of the teeth lengthens as the
            // lips round. Its two noise peaks move together throughout /s/.
            let rounding = (carry * (1. - u).powi(2) + anticipate * (0.25 + 0.75 * u))
                .min(carry.max(anticipate));
            let front = 1. - 0.16 * rounding;
            let g = match seg.glide {
                Some(_) => diphthong_glide(seg.phone, u),
                None => 0.0,
            };
            let mix = |a: f64, pick: fn(&tables::Spec) -> f64| match &seg.glide {
                Some(end) => a + (pick(end) - a) * g,
                None => a,
            };
            let f1 = clamp(mix(s.f1, |e| e.f1) * f1_scale, 200.0, 1180.0);
            let f2 = clamp(mix(s.f2, |e| e.f2) * f2_scale, 540.0, 3250.0);
            let f3 = clamp(mix(s.f3, |e| e.f3) * f3_scale, 1380.0, 4150.0);

            let open_damp = ((f1 - 460.0) * 0.07).max(0.0);
            let prox_damp = ((460.0 - (f2 - f1)) * 0.12).max(0.0);
            let wall_damp = if b1_wall > 0.0 { b1_wall * (450.0 / f1).powi(2) } else { 0.0 };
            let mut devoice_damp = 0.0;

            let mut seg_av = s.av;
            let mut seg_ah = s.ah;
            let mut seg_af = s.af;
            let mut seg_avb = s.avb;
            let mut lax_extra = 0.0;
            let mut creak = 0.0;

            if seg.onset_devoice {
                // Aspirated, devoiced sonorant onset after a voiceless stop.
                let hold = if cfg.folds { 0.22 } else { tune("devoice_hold", 0.22) };
                let span = if cfg.folds { 0.48 } else { tune("devoice_span", 0.40) };
                let v_ramp = clamp((u - hold) / span.max(0.15), 0.0, 1.0);
                seg_av = s.av * (0.06 + 0.94 * v_ramp);
                seg_ah = s.ah.max((1.0 - v_ramp) * 0.30 * crispness);
                lax_extra = (1.0 - v_ramp) * (0.50 - 0.18 * v_onset_lift);
                devoice_damp = (1.0 - v_ramp) * (150.0 - 65.0 * v_onset_lift);
            } else if seg.phone == Ph::HH {
                let h_env = (PI * clamp(u * 0.90 + 0.05, 0.0, 1.0)).sin();
                seg_ah = s.ah * h_env * h_noise;
                // Between voiced sounds an /h/ is a breathy stretch of voice, not a gap in it.
                let voiced_level = s.av + (0.8 - s.av) * seg.breathy_h;
                seg_av = voiced_level * (seg.breathy_h + (1.0 - seg.breathy_h) * u * u);
                lax_extra = 0.42;
            } else if seg.shape == Shape::Vowel {
                let base_arch = 0.92 + 0.07 * v_onset_lift;
                let amp_arch = 0.10 - 0.05 * v_onset_lift;
                let arch = base_arch + amp_arch * (PI * clamp(u * 0.92 + 0.05, 0.0, 1.0)).sin();
                seg_av *= arch * (1.0 - 0.05 * g);
                // Rising questions and comma continuations keep regular voicing rather than
                // dropping into phrase-final creak.
                let non_falling_tail = c_idx >= 0
                    && (c_idx as usize) < clause_spans.len()
                    && (clause_spans[c_idx as usize].meta.is_yes_no_question
                        || crate::plan::is_continuation_mark(clause_spans[c_idx as usize].meta.punc));
                if seg.is_phrase_tail && u > 0.55 {
                    let tail_frac = (u - 0.55) / 0.45;
                    if non_falling_tail {
                        seg_av *= 1.0 - tail_frac * 0.10;
                        lax_extra = tail_frac * tail_lax * 0.35;
                    } else {
                        seg_av *= 1.0 - tail_frac * tail_drop;
                        lax_extra = tail_frac * tail_lax;
                    }
                }
                if seg.is_phrase_tail && u > creak_from && !non_falling_tail {
                    creak = tail_creak * clamp((u - creak_from) / 0.15, 0.0, 1.0);
                }
            } else if seg.shape == Shape::Fric {
                let s_u = (PI * u).sin().max(0.0);
                let f_env = fric_edge + (fric_peak - fric_edge) * if fric_pow == 1.0 { s_u } else { s_u.powf(fric_pow) };
                // Keep one air jet through a continuous /s/ or /z/ pair
                // such as "is still". Retain both outer edges.
                let adjacent = if u < 0.5 { index.wrapping_sub(1) } else { index + 1 };
                let shared = matches!(seg.phone, Ph::S | Ph::Z)
                    && crate::render::cadence::enabled(cfg)
                    && timeline.segments.get(adjacent).is_some_and(|other|
                        other.word != seg.word && other.clause_idx == seg.clause_idx
                        && matches!(other.phone, Ph::S | Ph::Z));
                seg_af *= if shared { f_env.max(0.82) } else { f_env };
                if seg.voiced_part < 1.0 {
                    // the voice dies away over 30% of the sound around the given point
                    let fade = clamp((seg.voiced_part + 0.15 - u) / 0.30, 0.0, 1.0);
                    seg_av *= fade;
                    if matches!(seg.phone, Ph::V | Ph::DH) {
                        // A little more air at the constriction as voicing subsides.
                        seg_af *= 1. + 0.65 * (1. - fade);
                    }
                    // (... and with it what of the voice comes through the closed-off mouth)
                    seg_avb *= 1.0 - zv_bar * (1.0 - fade);
                }
            } else if seg.phone == Ph::SIL && s.ah > 0.01 {
                seg_ah = s.ah * (PI * u).sin();
            }

            if seg.late_voice > 0.0 {
                let on = clamp((u - seg.late_voice) / (1.0 - seg.late_voice).max(0.05) * 1.6, 0.0, 1.0);
                seg_av *= on;
                seg_avb *= on;
                seg_af *= on;
                seg_ah *= on;
            }
            let t_ms = fi as f64 * FRAME_MS;
            let soft_ms = if seg.phone == Ph::R {
                42.0
            } else if seg.shape == Shape::Vowel {
                (s.dur * 0.32).clamp(10.0, 28.0)
            } else {
                tune("soft_onset_ms", 30.0)
            };
            if seg.soft_onset && t_ms < soft_ms + 4.0 && tune("soft_onset", 1.0) > 0.5 {
                // Smooth vocal-fold adduction out of silence (avoids plosive [b]/[ð] step edges).
                let on = smoothstep(t_ms / soft_ms);
                seg_av *= 0.04 + 0.96 * on;
                lax_extra = lax_extra.max(0.55 * (1.0 - on));
            } else if seg.hiatus_onset && t_ms < 18.0 && tune("hiatus_dip", 0.0) > 0.5 {
                let on = smoothstep(t_ms / 16.0);
                seg_av *= 0.65 + 0.35 * on;
            } else if seg.word_onset && t_ms < 15.0 {
                let dip = tune("xword_dip", if female { 0.16 } else { tune("xword_dip_m", 0.18) });
                if dip > 0.0 {
                    let on = smoothstep(t_ms / 14.0);
                    seg_av *= (1.0 - dip) + dip * on;
                }
            }

            let mut seg_nasal = s.nasal;
            let mut seg_velum = s.velum;
            if nasal_ramp > 0.0 && seg.shape == Shape::Vowel && seg_nasal > 0.10 && seg_nasal < 0.50 {
                // Anticipatory velar lowering: keep vowel onset crisp, ramp nasality smoothly
                // into the following nasal consonant rather than flat across the entire vowel.
                let ramp = (0.20 + 1.45 * u * u).min(1.85);
                seg_nasal = (seg_nasal * (1.0 - nasal_ramp + nasal_ramp * ramp)).min(0.45);
            }
            if seg_av > 0.4 && seg_nasal < base_nasality {
                seg_nasal = base_nasality;
                seg_velum = seg_velum.max(base_nasality * 0.85);
            }

            let micro_decay = seg.micro_f0 * (-u * 2.6).exp();
            let est_energy = clamp(
                seg_av * 0.88 + seg_af * 0.58 + seg_ah * 0.42 + seg_avb * 0.35,
                0.0,
                1.0,
            );

            frames.push(Frame {
                t_sec: seg_cursor,
                clause_idx: c_idx,
                micro_f0: micro_decay + seg.intrinsic_f0,
                source_pitch_offset_hz: 0.,
                f0: base_f0,
                f1,
                f2,
                f3,
                b1: mix(s.b1, |e| e.b1) * (1.0 + breathiness * 0.20)
                    + breathy_b1
                    + wall_damp
                    + open_damp
                    + prox_damp
                    + female_glottal_damp
                    + devoice_damp,
                b2: mix(s.b2, |e| e.b2) * (1.0 + breathiness * 0.16) + prox_damp * 0.75 + female_b2_damp,
                b3: mix(s.b3, |e| e.b3) * (1.0 + breathiness * 0.12) + female_b3_damp,
                av: if whisper { 0.0 } else { seg_av },
                ah: if whisper {
                    seg_ah.max(seg_av * 0.65)
                } else {
                    seg_ah + seg_av * (breathiness * 0.16 + breathy_ah)
                },
                af: seg_af,
                avb: if whisper { 0.0 } else { seg_avb },
                nasal: if whisper { 0.0 } else { seg_nasal },
                oral_seal: s.oral_seal,
                fnz: s.fnz * f1_scale,
                lax: lax_extra + if seg.stress == 0 { 0.14 } else { 0.0 } + breathy_lax,
                creak,
                fric_f1: {
                    let fs_mult = if matches!(seg.phone, Ph::K | Ph::G) && s.fric_f1 < 1950.0 {
                        f2_scale
                    } else {
                        1.0 + (formant_scale - 1.0) * 0.65
                    };
                    clamp(s.fric_f1 * fs_mult * front, 600.0, 9500.0)
                },
                fric_b1: s.fric_b1 * formant_scale,
                fric_f2: clamp(s.fric_f2 * (1.0 + (formant_scale - 1.0) * 0.60) * front, 1200.0, 10200.0),
                fric_b2: s.fric_b2 * formant_scale,
                fric_g1: s.fric_g1,
                fric_g2: s.fric_g2,
                fric_hp: s.fric_hp * (1.0 + (formant_scale - 1.0) * 0.60),
                fric_lp: {
                    let lp_mult = if matches!(seg.phone, Ph::K | Ph::G) && s.fric_f1 < 1950.0 {
                        f2_scale
                    } else {
                        1.0 + (formant_scale - 1.0) * 0.60
                    };
                    s.fric_lp * lp_mult
                },
                tone_hz: 1500.0,
                tone: 0.0,
                is_closure: seg.is_closure,
                is_burst: seg.shape == Shape::Burst,
                stress: seg.stress,
                jaw: mix(s.jaw, |e| e.jaw),
                t_h: mix(s.t_h, |e| e.t_h),
                t_f: mix(s.t_f, |e| e.t_f),
                t_tip: mix(s.t_tip, |e| e.t_tip),
                lip_r: (mix(s.lip_r, |e| e.lip_r) + rounding).min(1.),
                lip_s: mix(s.lip_s, |e| e.lip_s),
                lip_c: s.lip_c,
                velum: seg_velum,
                phone: seg.phone,
                word: seg.word,
                rms: est_energy,
            });
            seg_cursor += FRAME_SEC;
        }
        bounds.push((first_frame, frames.len()));
    }

    let n = frames.len();
    if n == 0 {
        return frames;
    }

    // per clause: the first accent still in reach, the widest accent, whether they are in time order
    let mut accent_walk: Vec<(usize, f64, bool)> = clause_spans
        .iter()
        .map(|cs| {
            let widest = cs.accents.iter().map(|a| a.sigma).fold(0.0, f64::max);
            (0, widest, cs.accents.windows(2).all(|w| w[0].t_peak <= w[1].t_peak))
        })
        .collect();

    // Pass 2: phrase contour + Gaussian syllable accents, mean-centred per clause so the
    // voice stays anchored on the speaker's pitch instead of drifting upward.
    // The shapes below are set from the average pitch contours of two lively reference
    // voices, sentence type by sentence type (tools/fit_style.py --shape): a sentence starts
    // three to four semitones high and comes down within its first third, runs level through
    // its middle and falls at the end; a clause after a comma starts a little high again; a
    // yes/no question jumps on its last word only; exclamations and wh-questions carry their
    // weight early. (Earlier the rules were fitted by least squares to flat read speech,
    // which shrinks every movement whose place cannot be predicted: half the pitch spread
    // of a real voice, and the monotone that goes with it.)
    let t_first = tune("f0_first", 0.058);
    let t_comma = tune("comma_tone", -0.08);
    let t_decl = tune("decl", 0.50);
    let t_fall = tune("fall", if female { 1.0 } else { 1.35 });
    let t_rise = tune("rise", 0.95);
    let t_on_first = tune("on_first", 0.33);
    let t_on_reset = tune("on_reset", 0.14);
    let t_on_tau = tune("on_tau", 0.5);
    let t_fall_from = tune(if female { "fall_from_f" } else { "fall_from_m" }, tune("fall_from", if female { 0.76 } else { 0.80 }));
    let t_q_from = tune("q_from", 0.77);
    let t_wh_fall = tune("wh_fall", 0.22);
    let t_excl_lift = tune("excl_lift", 0.22);
    let t_excl_fall = tune("excl_fall", 0.45);
    let t_decl_shape = tune("decl_shape", 0.63);
    let mut voiced_end = vec![0.0f64; clause_spans.len()];
    for fr in frames.iter() {
        if fr.clause_idx >= 0 && (fr.clause_idx as usize) < clause_spans.len() && fr.av > 0.35 {
            voiced_end[fr.clause_idx as usize] = fr.t_sec;
        }
    }
    let mut raw_log_f0 = vec![0.0f32; n];
    let mut phrase_pos = vec![0.0f32; n];
    let mut clause_log_sum = vec![0.0f64; clause_spans.len()];
    let mut clause_voiced_cnt = vec![0u32; clause_spans.len()];
    // Sentence group for each clause (clauses up to '.', '?' or '!'), so short comma clauses
    // ("Lord,", "rained,", "Phil.") share one coherent sentence pitch range and onset arch.
    let sent_of: Vec<(usize, usize)> = (0..clause_spans.len())
        .map(|c| {
            let start = (0..c)
                .rev()
                .find(|&j| matches!(clause_spans[j].meta.punc, '.' | '?' | '!'))
                .map_or(0, |j| j + 1);
            let end = (c..clause_spans.len())
                .find(|&j| matches!(clause_spans[j].meta.punc, '.' | '?' | '!'))
                .unwrap_or(clause_spans.len().saturating_sub(1));
            (start, end)
        })
        .collect();

    for i in 0..n {
        let fr = &frames[i];
        let ci = fr.clause_idx;
        if ci < 0 || ci as usize >= clause_spans.len() {
            continue;
        }
        let cs = &clause_spans[ci as usize];
        if cs.end_sec <= cs.start_sec {
            continue;
        }
        let meta = &cs.meta;
        let dur = (cs.end_sec - cs.start_sec).max(0.18);
        let t_rel = clamp(fr.t_sec - cs.start_sec, 0.0, dur);
        let pos_frac = t_rel / dur;
        // position for the boundary tones: 1 where the voice ends
        let voiced_dur = (voiced_end[ci as usize] - cs.start_sec).max(0.18).min(dur);
        let pos_b = (t_rel / voiced_dur).min(1.0);

        // Phrase onset arch + declination (longer phrases drift further down in total)
        let (s_start, _) = sent_of[ci as usize];
        let sentence_start = ci as usize == s_start;
        let prev_is_minor = ci > 0 && clause_spans[ci as usize - 1].meta.punc == crate::plan::MINOR_BREAK;
        let mut on_amp = if sentence_start {
            t_on_first
        } else if prev_is_minor {
            t_on_reset * 0.65
        } else {
            t_on_reset
        };
        if meta.is_yes_no_question {
            on_amp *= 0.25;
        } else if meta.is_exclaim {
            on_amp *= 0.45;
        } else if meta.is_question {
            on_amp *= tune("wh_on_scale", 0.45);
        }
        let onset_rise_tau = if meta.is_exclaim { 0.11 } else { 0.05 };
        let onset_arch = if t_on_tau > 0.0 {
            let tau = clamp(t_on_tau * dur, 0.3, 1.2);
            on_amp * (1.0 - (-t_rel / onset_rise_tau).exp()) * (-(t_rel / tau) * (t_rel / tau)).exp()
        } else {
            on_amp * (1.0 - (-t_rel / 0.090).exp()) * (-t_rel / (dur * 0.75).max(0.45)).exp()
        };
        let first_boost = if meta.is_first && !(meta.is_yes_no_question || meta.is_exclaim) {
            t_first
        } else {
            0.0
        };
        // Declination: gentle at first, steeper toward the end; longer phrases fall further.
        let decline = clamp(0.12 + 0.054 * dur, 0.144, 0.288) * t_decl;
        let drift = (1.0 - t_decl_shape) * pos_frac + t_decl_shape * pos_frac * pos_frac;
        let mut phrase_log = (first_boost + onset_arch - decline * drift) * expressiveness;

        // Boundary tones (anchored in time on long clauses so the final phrase fall/rise
        // stays on the nuclear foot instead of dragging 3-4 words early).
        let fall_max_sec = 0.65;
        if meta.is_yes_no_question {
            // Clean ToBI L* H-H%: gentle pre-nuclear dip, then a monotonic rise over the final
            // ~0.44 s peaking at the end of the utterance.
            let rise_start = t_q_from.max(1.0 - 0.44 / voiced_dur).min(0.90);
            let dip_end = (rise_start + 0.04).min(0.94);
            let dip_start = (rise_start - 0.24).max(0.45);
            if pos_b > dip_start && pos_b <= dip_end {
                let dip = ((pos_b - dip_start) / (dip_end - dip_start).max(0.05) * PI).sin();
                phrase_log -= 0.08 * dip * expressiveness;
            }
            if pos_b > rise_start {
                let q = (pos_b - rise_start) / (1.0 - rise_start).max(0.05);
                phrase_log += 0.32 * t_rise * q.powf(1.15) * expressiveness;
            }
        } else if meta.is_question {
            // wh-question: early peak on the wh-word, then a gentle fall (less deep than a statement)
            let wh_from = 0.72f64.max(1.0 - fall_max_sec / voiced_dur).min(0.92);
            if pos_b > wh_from {
                let qw = (pos_b - wh_from) / (1.0 - wh_from).max(0.05);
                phrase_log -= t_wh_fall * t_fall * qw * qw * expressiveness;
            }
        } else if meta.is_exclaim {
            let lead = (1.0 - (-t_rel / 0.12).exp()) * (1.0 - 0.65 * pos_frac);
            phrase_log += t_excl_lift * lead * expressiveness;
            let ex_from = 0.75f64.max(1.0 - fall_max_sec / voiced_dur).min(0.92);
            if pos_b > ex_from {
                let sf = (pos_b - ex_from) / (1.0 - ex_from).max(0.05);
                phrase_log -= t_excl_fall * t_fall * sf * sf * expressiveness;
            }
        } else if crate::plan::is_continuation_mark(meta.punc) {
            // continuation: a gentle continuation rise at commas (and a lighter one at minor
            // phrase breaks inside long comma-less clauses).
            if meta.punc == ',' || meta.punc == crate::plan::MINOR_BREAK {
                let scale = if meta.punc == crate::plan::MINOR_BREAK { 0.55 } else { 1.0 };
                let comma_dip = tune("comma_dip", 0.0);
                if comma_dip != 0.0 && pos_b > 0.55 && pos_b <= 0.84 {
                    let dip = ((pos_b - 0.55) / 0.29 * PI).sin();
                    phrase_log -= comma_dip * scale * dip * expressiveness;
                }
                if pos_b > 0.80 {
                    let cr = (pos_b - 0.80) / 0.20;
                    phrase_log += tune("comma_rise", 0.065) * scale * cr * cr * expressiveness;
                }
            } else if pos_b > 0.72 {
                let cr = (pos_b - 0.72) / 0.28;
                phrase_log += t_comma * cr * cr * expressiveness;
            }
        } else {
            let fall_from = t_fall_from.max(1.0 - fall_max_sec / voiced_dur).min(0.92);
            if pos_b > fall_from {
                // statement: fall to the bottom of the speaker's range on the last phrase
                let sf = (pos_b - fall_from) / (1.0 - fall_from).max(0.05);
                let depth = if meta.is_last { 0.24 } else { 0.17 };
                phrase_log -= depth * t_fall * sf.powf(1.5) * expressiveness;
            }
        }

        // Only the accents within reach of this frame are visited (a clause of thousands of
        // words would otherwise cost a second): those wholly behind it are dropped for good,
        // and the walk stops at the first one too far ahead for even the widest.
        let (first, widest, in_order) = &mut accent_walk[ci as usize];
        while *first < cs.accents.len() && (fr.t_sec - cs.accents[*first].t_peak) / cs.accents[*first].sigma >= 2.8 {
            *first += 1;
        }
        let mut acc_log = 0.0;
        for ac in &cs.accents[*first..] {
            let dz = (fr.t_sec - ac.t_peak) / ac.sigma;
            if dz > -2.8 && dz < 2.8 {
                acc_log += ac.amp * (-0.5 * dz * dz).exp();
            } else if *in_order && (fr.t_sec - ac.t_peak) / *widest <= -2.8 {
                break;
            }
        }

        let tot_log = phrase_log + acc_log + fr.micro_f0;
        raw_log_f0[i] = tot_log as f32;
        phrase_pos[i] = pos_frac as f32;
        if fr.av > 0.35 && !(meta.is_yes_no_question && pos_b > 0.83) {
            clause_log_sum[ci as usize] += tot_log;
            clause_voiced_cnt[ci as usize] += 1;
        }
    }

    // Loudness declination: like pitch, vocal effort drifts down through a phrase (real
    // speakers lose about 3 dB from the first vowel to the last; the simulated folds already
    // lose part of that through pitch-coupled lung pressure).
    let fade_db = tune("fade_db", if cfg.folds { 1.2 } else { 2.6 });
    for i in 0..n {
        let g = 10f64.powf(-fade_db * phrase_pos[i] as f64 / 20.0);
        frames[i].av *= g;
    }

    // Register: a lively speaker says a question or an exclamation in a higher part of the
    // voice than a statement - the whole sentence, not only its last clause. The reference
    // voices sit 2-4 semitones higher in yes/no questions, 3.5 in wh-questions and 3-5.5 in
    // exclamations (tools/style.py).
    let st = std::f64::consts::LN_2 / 12.0;
    let (reg_yn, reg_wh, reg_excl) = (
        tune("reg_yn", 0.70) * st,
        tune("reg_wh", 1.15) * st,
        tune("reg_excl", 2.4) * st,
    );
    let register: Vec<f64> = (0..clause_spans.len())
        .map(|c| {
            let end = (c..clause_spans.len())
                .find(|&j| matches!(clause_spans[j].meta.punc, '.' | '?' | '!'))
                .unwrap_or(clause_spans.len() - 1);
            let m = &clause_spans[end].meta;
            let shift = if m.is_yes_no_question {
                reg_yn
            } else if m.is_question {
                reg_wh
            } else if m.is_exclaim {
                reg_excl
            } else {
                0.0
            };
            shift * expressiveness.min(1.5)
        })
        .collect();

    let f0_gain = tune("f0_gain", if female { 0.4 } else { 0.30 });
    // The lowest pitch the voice settles on, in semitones under its own pitch, and how far
    // above it a fall starts to level out. Without it a final fall ran on down to 9
    // semitones under; real speakers end 3-4 under (tools/model_gaps.py).
    let floor_depth = tune("f0_floor_knee", 2.5) * st;
    let floor_knee = floor_depth - tune("f0_floor", if female { 5.5 } else { 5.0 }) * st;
    let sent_center = tune("sent_center", 0.0);
    let short_scent = tune("short_scent", 1.0);
    let mut last_valid_f0 = base_f0;
    for i in 0..n {
        let ci = frames[i].clause_idx;
        if ci >= 0
            && (ci as usize) < clause_spans.len()
            && clause_spans[ci as usize].end_sec > clause_spans[ci as usize].start_sec
        {
            let cu = ci as usize;
            let clause_mean = if clause_voiced_cnt[cu] > 0 {
                clause_log_sum[cu] / clause_voiced_cnt[cu] as f64
            } else {
                0.0
            };
            let sc_w = sent_center.max(
                short_scent * clamp((90.0 - clause_voiced_cnt[cu] as f64) / 55.0, 0.0, 0.72),
            );
            let mean_clause_log = if sc_w > 0.0 {
                let (s_start, s_end) = sent_of[cu];
                let sum: f64 = clause_log_sum[s_start..=s_end].iter().sum();
                let cnt: u32 = clause_voiced_cnt[s_start..=s_end].iter().sum();
                let sent_mean = if cnt > 0 { sum / cnt as f64 } else { clause_mean };
                clause_mean + (sent_mean - clause_mean) * sc_w
            } else {
                clause_mean
            };
            let mut centered_log = raw_log_f0[i] as f64 - mean_clause_log * 0.96 + register[cu];
            // The bottom of the voice: a fall does not go on down, it settles on the lowest
            // pitch the speaker uses.
            if floor_depth > 0.0 && centered_log < floor_knee {
                centered_log = floor_knee - floor_depth * (1.0 - ((centered_log - floor_knee) / floor_depth).exp());
            }
            last_valid_f0 = clamp(base_f0 * centered_log.exp(), 62.0, 520.0);
            // Effort: a syllable that is lifted in pitch is also spoken louder. The same
            // vowel is 0.7 (male) to 0.9 dB (female) louder per semitone in two reference
            // voices (tools/effort_tilt.py); the amounts here bring the synthesizer's own
            // figure, which the harmonics passing the first formant already give in part, to
            // theirs.
            if f0_gain != 0.0 {
                let st_up = clamp(centered_log / st, -6.0, 8.0);
                frames[i].av *= 10f64.powf(f0_gain * st_up / 20.0);
            }
        }
        frames[i].f0 = last_valid_f0;
    }

    // Pass 3: coarticulation. Formants get explicit transitions; the articulator tracks
    // (used for lip-sync) and the source levels are smoothed.
    let crisp_speed = clamp(0.85 + crispness * 0.15, 0.75, 1.18);
    let a_mouth = 0.24;
    let release_attack = tune("release_attack", 0.8);
    // How fast the nasal passage and voicing switch between frames (1 = at once). Real
    // speech changes abruptly where the mouth seals or opens and where voicing stops; with
    // the earlier, gentler values the largest spectral jumps were 1-2 dB smaller than a real
    // speaker's (tools/dynamics.py). These values match them, and cut the phoneme error rate
    // by 1.3 (male) and 1.8 (female) points on 146 sentences.
    let sm_nasal = tune("sm_nasal", 0.8);
    let sm_av_on = tune("sm_av_on", if cfg.folds { 0.60 } else { 0.74 });
    let sm_av_off = tune("sm_av_off", 0.52);
    let abduct_lax = tune("abduct_lax", 0.45);

    shape_transitions(&mut frames, &timeline.segments, &bounds, cfg, crisp_speed);

    for i in 1..n {
        let (head, tail) = frames.split_at_mut(i);
        let p = &head[i - 1];
        let c = &mut tail[0];
        c.fnz = p.fnz + (c.fnz - p.fnz) * 0.35;
        c.jaw = p.jaw + (c.jaw - p.jaw) * a_mouth;
        c.t_h = p.t_h + (c.t_h - p.t_h) * a_mouth;
        c.t_f = p.t_f + (c.t_f - p.t_f) * a_mouth;
        c.t_tip = p.t_tip + (c.t_tip - p.t_tip) * 0.34;
        c.lip_r = p.lip_r + (c.lip_r - p.lip_r) * a_mouth;
        c.lip_s = p.lip_s + (c.lip_s - p.lip_s) * a_mouth;
        c.lip_c = p.lip_c + (c.lip_c - p.lip_c) * 0.38;
        c.velum = p.velum + (c.velum - p.velum) * a_mouth;

        // Soft vocal-fold adduction at voice onset and abduction at offset — except after a
        // stop, where voicing starts abruptly at the release, and into a stop closure or a
        // voiceless fricative, where the oral tract seals or the folds abduct promptly so
        // open-mouth vowel formants do not bleed through /b p/ ("garvidge") or voice /s/ ("Gregzon").
        let into_seal_or_voiceless = c.av < 0.02 && (c.is_closure || c.af > 0.04);
        let a_av = if c.av > p.av {
            if p.is_closure || p.is_burst || c.is_burst {
                release_attack
            } else {
                sm_av_on
            }
        } else if into_seal_or_voiceless {
            tune("seal_av_off", 0.88)
        } else {
            sm_av_off
        };
        if c.av > p.av + 0.08 {
            c.lax = (c.lax + (c.av - p.av) * (0.55 - 0.27 * v_onset_lift)).min(0.85);
        } else if p.av > c.av + 0.08 && abduct_lax > 0.0 {
            c.lax = (c.lax + (p.av - c.av) * abduct_lax).min(0.85);
        }
        c.av = p.av + (c.av - p.av) * a_av;
        c.ah = p.ah + (c.ah - p.ah) * 0.52;
        c.lax = p.lax + (c.lax - p.lax) * 0.35;

        if c.af < 0.002 && p.af > 0.015 && c.fric_g1 < 0.01 {
            c.fric_f1 = p.fric_f1;
            c.fric_b1 = p.fric_b1;
            c.fric_f2 = p.fric_f2;
            c.fric_b2 = p.fric_b2;
            c.fric_g1 = p.fric_g1;
            c.fric_g2 = p.fric_g2;
            c.fric_hp = p.fric_hp;
            c.fric_lp = p.fric_lp;
        }
        // Bursts stay crisp at onset and decay smoothly into the following vowel.
        c.af = if c.is_burst {
            c.af
        } else if c.af > p.af {
            p.af + (c.af - p.af) * 0.85
        } else {
            p.af + (c.af - p.af) * 0.55
        };
        c.avb = p.avb + (c.avb - p.avb) * 0.55;
        // Leaving a nasal into a vowel, the mouth opens right away while the velum closes
        // promptly so nasality does not linger into the following vowel without popping.
        let a_nasal = if c.nasal < p.nasal { tune("sm_nasal_off", 0.68) } else { sm_nasal };
        let a_seal = if c.oral_seal < p.oral_seal { tune("sm_seal_off", 0.55) } else { sm_nasal };
        c.nasal = p.nasal + (c.nasal - p.nasal) * a_nasal;
        c.oral_seal = p.oral_seal + (c.oral_seal - p.oral_seal) * a_seal;
        c.rms = p.rms + (c.rms - p.rms) * 0.36;
    }

    for i in (0..n - 1).rev() {
        let (head, tail) = frames.split_at_mut(i + 1);
        let c = &mut head[i];
        let nx = &tail[0];
        c.jaw += (nx.jaw - c.jaw) * a_mouth;
        c.t_h += (nx.t_h - c.t_h) * a_mouth;
        c.t_f += (nx.t_f - c.t_f) * a_mouth;
        c.t_tip += (nx.t_tip - c.t_tip) * 0.32;
        c.lip_r += (nx.lip_r - c.lip_r) * a_mouth;
        c.lip_s += (nx.lip_s - c.lip_s) * a_mouth;
        c.lip_c += (nx.lip_c - c.lip_c) * a_mouth;
        c.velum += (nx.velum - c.velum) * a_mouth;
    }

    crate::render::conversation::shape(&mut frames, &timeline.word_contours);

    // Learn only the edges of a sentence. Keep the interior accents,
    // register, and phoneme timing of the authored performance.
    // Tract detail changes timbre without moving the pitch contour.
    if !whisper && expressiveness > 0. {
        let amount = expressiveness.min(1.);
        let mut start = 0;
        while start < n {
            let ci = frames[start].clause_idx as usize;
            let Some(&(_, last)) = sent_of.get(ci) else {
                start += 1;
                continue;
            };
            let mut end = start + 1;
            while end < n && (frames[end].clause_idx < 0 || frames[end].clause_idx as usize <= last)
            {
                end += 1;
            }
            let meta = &clause_spans[last].meta;
            let kind = if meta.is_exclaim {
                2
            } else if meta.is_question || meta.is_yes_no_question {
                1
            } else {
                0
            };
            sentence_edges(&mut frames[start..end], kind, female, amount, base_f0);
            start = end;
        }
    }

    // Light smoothing so microprosody blends into the phrase contour.
    for i in 1..n {
        frames[i].f0 = frames[i - 1].f0 + (frames[i].f0 - frames[i - 1].f0) * 0.35;
    }

    if crate::render::cadence::enabled(cfg) {
        crate::render::cadence::shape(&mut frames, &timeline.segments, &bounds, cfg);
    }

    let v_junc = tune("v_junc", 0.0);
    if v_junc > 0.0 {
        for (k, seg) in timeline.segments.iter().enumerate() {
            if k > 0
                && seg.word_onset
                && seg.phone.is_vowel()
                && !timeline.segments[k - 1].phone.is_vowel()
                && timeline.segments[k - 1].phone != Ph::SIL
            {
                let (s0, e0) = bounds[k];
                let span = (e0 - s0).min(4);
                for j in 0..span {
                    let w = smoothstep((j as f64 + 0.3) / span.max(1) as f64);
                    frames[s0 + j].av *= (1.0 - v_junc) + v_junc * w;
                    frames[s0 + j].lax = (frames[s0 + j].lax + 0.35 * v_junc * (1.0 - w)).min(0.85);
                }
            }
        }
    }

    // Development hook: `VS_F0_FILE` names a text file with one pitch value (Hz) per frame
    // that replaces the model's contour (0 keeps the model value).
    #[cfg(feature = "dev-hooks")]
    if let Ok(path) = std::env::var("VS_F0_FILE") {
        if let Ok(text) = std::fs::read_to_string(path) {
            for (i, line) in text.lines().enumerate().take(n) {
                if let Ok(v) = line.trim().parse::<f64>() {
                    if v > 0.0 {
                        frames[i].f0 = v;
                    }
                }
            }
        }
    }

    // Development hook: `VS_FORMANT_FILE` names a text file with one line per frame,
    // `f1 f2 f3 [level]` in Hz, that replaces the model's formant movement with a measured
    // one (copy synthesis; 0 keeps the model value). The measured track is faded in and out
    // over three frames where it starts and stops. `level` scales the voicing amplitude.
    #[cfg(feature = "dev-hooks")]
    if let Ok(path) = std::env::var("VS_FORMANT_FILE") {
        if let Ok(text) = std::fs::read_to_string(path) {
            let rows: Vec<Vec<f64>> = text
                .lines()
                .take(n)
                .map(|l| l.split_whitespace().filter_map(|t| t.parse().ok()).collect())
                .collect();
            let has = |i: usize| rows.get(i).is_some_and(|r| r.len() >= 3 && r[0] > 0.0 && r[1] > 0.0 && r[2] > 0.0);
            // distance (in frames) to the nearest frame without a measurement
            let mut dist = vec![0usize; n];
            let mut run = 0usize;
            for (i, d) in dist.iter_mut().enumerate() {
                run = if has(i) { run + 1 } else { 0 };
                *d = run;
            }
            run = 0;
            for i in (0..n).rev() {
                run = if has(i) { run + 1 } else { 0 };
                dist[i] = dist[i].min(run);
            }
            for i in 0..n {
                if has(i) {
                    let w = (dist[i] as f64 / 3.0).min(1.0);
                    let r = &rows[i];
                    frames[i].f1 += (r[0] - frames[i].f1) * w;
                    frames[i].f2 += (r[1] - frames[i].f2) * w;
                    frames[i].f3 += (r[2] - frames[i].f3) * w;
                }
                if let Some(level) = rows.get(i).and_then(|r| r.get(3)) {
                    if *level > 0.0 {
                        frames[i].av *= *level;
                    }
                }
            }
        }
    }

    // Development hook: `VS_FRAMES_DUMP` writes `f1 f2 f3 av f0` for every frame, so tools can
    // compare the formant movement the rules produce with a measured one.
    #[cfg(feature = "dev-hooks")]
    if let Ok(path) = std::env::var("VS_FRAMES_DUMP") {
        let text: String = frames
            .iter()
            .map(|f| format!("{:.1} {:.1} {:.1} {:.3} {:.1}\n", f.f1, f.f2, f.f3, f.av, f.f0))
            .collect();
        let _ = std::fs::write(path, text);
    }

    if cfg.laughter > 0.01 && !whisper {
        let sentence_end: Vec<bool> = clause_spans.iter().map(|c| matches!(c.meta.punc, '.' | '!' | '?')).collect();
        frames = laugh_while_speaking(frames, &sentence_end, cfg);
    }

    frames
}


/// Laughing while speaking (the `laughter` setting). People do not stop talking to laugh:
/// the laugh comes through the words. What is known of such speech (Nwokah et al. 1999;
/// Trouvain 2001; Menezes & Igarashi 2006):
///
/// - the lips are spread, which shortens the tube and lifts its upper resonances (a smile is
///   audible), the voice sits higher and has more breath in it;
/// - in some stressed vowels the laugh itself breaks through: the vowel is interrupted by a
///   puff of breath and said again, higher, once or twice - "I can't belie-(h)ie-(h)ieve it";
/// - and where a sentence ends, the laugh that was held in comes out.
///
/// The words stay words: everything a listener needs to recognise them is left where it was,
/// and the calls are added between. (A first version shook the vowels with a tremor instead:
/// a phoneme recogniser lost a third of the sounds, and a sound tagger heard no laughter.)
fn laugh_while_speaking(mut frames: Vec<Frame>, sentence_end: &[bool], cfg: &VoiceConfig) -> Vec<Frame> {
    let amount = clamp(cfg.laughter, 0.0, 1.0);
    // the smile, the lift and the breath come first; the laugh itself with more of it
    let depth = clamp((amount - 0.15) / 0.85, 0.0, 1.0);
    let lift = 2f64.powf(tune("laugh_lift", 2.5) * amount / 12.0);
    let smile = tune("laugh_smile", 1.0) * amount;
    let breath = tune("laugh_breath", 0.05) * amount;
    for f in frames.iter_mut() {
        f.f0 = clamp(f.f0 * lift, 55.0, 520.0);
        f.f1 *= 1.0 + 0.03 * smile;
        f.f2 *= 1.0 + 0.06 * smile;
        f.f3 *= 1.0 + 0.04 * smile;
        f.lip_s = f.lip_s.max(0.55 * amount).min(1.0);
        f.lip_r *= 1.0 - 0.5 * amount;
        if f.av > 0.1 {
            f.ah += breath * f.av;
            f.lax = (f.lax + 0.15 * amount).min(0.85);
        }
    }
    if depth <= 0.0 {
        return frames;
    }

    let word_cnt = frames.last().map_or(0, |f| (f.word.max(0) as u32).wrapping_add(1));
    let mut rng = 0x1a09_4e21u32
        ^ cfg.seed.wrapping_mul(0x9e37_79b9)
        ^ word_cnt.wrapping_mul(0x85eb_ca6b)
        ^ (sentence_end.len() as u32).wrapping_mul(0xc2b2_ae35);
    let mut uniform = move || {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        rng as f64 / u32::MAX as f64
    };
    let _ = (uniform(), uniform());
    // (more than a third of the stressed vowels, and the words themselves are lost)
    let in_word = tune("laugh_in_word", 0.35) * depth + 0.10;
    let after_sentence = tune("laugh_after", 0.8) * depth + 0.2;
    let jump = tune("laugh_jump", 4.0) * (0.6 + 0.4 * depth);
    let gap_ms = tune("laugh_gap_ms", 70.0);
    let call_ms = tune("laugh_call_ms", 75.0);

    let n = frames.len();
    let mut out: Vec<Frame> = Vec::with_capacity(n + n / 3);
    let mut takes = 0u32;
    let mut held_laugh = 0.20 * depth;
    let mut i = 0;
    while i < n {
        // a stressed vowel: the laugh may break into it (held-in laughter builds between breaks)
        let stressed_vowel = |f: &Frame| f.phone.is_vowel() && f.stress == 1 && f.av > 0.45;
        if stressed_vowel(&frames[i]) {
            let start = i;
            while i < n && frames[i].phone == frames[start].phone && frames[i].word == frames[start].word && frames[i].av > 0.3 {
                i += 1;
            }
            let run = i - start;
            if run >= 10 {
                if uniform() < (in_word + held_laugh).clamp(0.05, 0.88) {
                    held_laugh = -0.10 * depth;
                    // the vowel begins as itself, is cut off by a puff of breath, and said again
                    let cut = start + (run * 3 / 5).max(8);
                    out.extend_from_slice(&frames[start..cut]);
                    let base = frames[cut - 1].clone();
                    let calls = if uniform() < 0.5 * depth { 2 } else { 1 };
                    for c in 0..calls {
                        let n_gap = (gap_ms / FRAME_MS).round() as usize;
                    for k in 0..n_gap {
                        let w = (PI * (k as f64 + 0.5) / n_gap as f64).sin();
                        let mut f = base.clone();
                        f.av = base.av * (1.0 - 0.93 * w);
                        f.ah = base.ah + (0.22 + 0.25 * depth) * w;
                        f.lax = (base.lax + 0.45 * w).min(0.9);
                        f.b1 += 150.0 * w;
                        f.jaw *= 1.0 - 0.25 * w;
                        out.push(f);
                    }
                    let n_call = (call_ms / FRAME_MS).round() as usize;
                    let up = jump * if c == 0 { 1.0 } else { 0.7 };
                    for k in 0..n_call {
                        let u = k as f64 / (n_call - 1).max(1) as f64;
                        let mut f = base.clone();
                        f.av = base.av * (0.95 - 0.2 * u);
                        f.f0 = clamp(base.f0 * 2f64.powf((up - 3.0 * u) / 12.0), 55.0, 520.0);
                        f.lax = (base.lax + 0.1).min(0.9);
                        f.jaw = (base.jaw * 1.1).min(1.0);
                        out.push(f);
                    }
                    }
                    out.extend_from_slice(&frames[cut..i]);
                } else {
                    held_laugh = (held_laugh + 0.22 * depth).min(0.45);
                    out.extend_from_slice(&frames[start..i]);
                }
            } else {
                out.extend_from_slice(&frames[start..i]);
            }
            continue;
        }
        out.push(frames[i].clone());
        // where a sentence ends (or the utterance), the laugh that was held in comes out
        let clause = frames[i].clause_idx;
        let ends_clause = clause >= 0 && (i + 1 == n || frames[i + 1].clause_idx != clause);
        // (at the very end it always does, once the speaker is laughing at all)
        let last_word = i + 1 == n || frames[i + 1..].iter().all(|f| f.clause_idx < 0);
        if ends_clause
            && sentence_end.get(clause as usize).copied().unwrap_or(false)
            && (uniform() < after_sentence || (last_word && depth > 0.3))
        {
            let name = if amount < 0.45 { "chuckle" } else { "laugh" };
            if let Some(sound) = crate::vocal::find(name) {
                let length = 0.5 + 0.5 * depth * (0.6 + 0.4 * uniform());
                let (mut laugh, _) = crate::vocal::perform(sound, cfg, 0.3 + 0.45 * depth, length, takes);
                takes += 1;
                // a moment for the last sound to finish
                let pause = frames[i].clone();
                for _ in 0..8 {
                    let mut f = pause.clone();
                    f.av = 0.0;
                    f.ah = 0.0;
                    f.af = 0.0;
                    f.avb = 0.0;
                    f.clause_idx = -1;
                    f.word = -1;
                    f.phone = crate::phone::Ph::SIL;
                    out.push(f);
                }
                for f in laugh.iter_mut() {
                    f.clause_idx = -1;
                    f.word = -1;
                }
                out.append(&mut laugh);
            }
        }
        i += 1;
    }
    for (k, f) in out.iter_mut().enumerate() {
        f.t_sec = k as f64 * FRAME_SEC;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{timeline::build_timeline, TTS};

    #[test]
    fn quiet_fricatives_trade_voicing_for_air_before_pauses_and_voiceless_sounds() {
        for cfg in [VoiceConfig::male(), VoiceConfig::female()] {
            let tts = TTS::new(cfg.clone());
            for (text, phone) in [
                ("Leave.", Ph::V),
                ("Leave town.", Ph::V),
                ("Breathe.", Ph::DH),
                ("Breathe slowly.", Ph::DH),
            ] {
                let mut timeline = build_timeline(&tts.plan(text), &cfg);
                let release = |t: &Timeline| {
                    rasterize(t, &cfg).into_iter().rfind(|f| f.phone == phone).unwrap()
                };
                let faded = release(&timeline);
                // Keep the same noise envelope and timing, disabling just the fade.
                let seg = timeline.segments.iter_mut().find(|s| s.phone == phone).unwrap();
                assert!(seg.s.af < 0.02 && seg.voiced_part < 1., "{text}");
                seg.voiced_part = 1.;
                let held = release(&timeline);
                assert!(faded.av < 0.5 * held.av && faded.avb < 0.5 * held.avb, "{text}");
                assert!(held.af > 0. && faded.af > 1.2 * held.af, "{text}");
            }
        }
    }

    #[test]
    fn quiet_fricatives_allow_delayed_th_to_open_before_a_voiceless_sound() {
        let cfg = VoiceConfig::female();
        let mut plan = TTS::new(cfg.clone()).plan("The cat.");
        // Elide the schwa so /ð/ has both a delayed onset and a following /k/.
        plan.clauses[0].words[0].phones.truncate(1);
        let timeline = build_timeline(&plan, &cfg);
        let th = timeline.segments.iter().find(|s| s.phone == Ph::DH).unwrap();
        assert!(th.late_voice > 0. && th.voiced_part < 1.);
        let frames = rasterize(&timeline, &cfg);
        let mut onset = frames.iter().filter(|f| f.phone == Ph::DH);
        let first = onset.next().unwrap();
        let last = onset.next_back().unwrap();
        assert_eq!((first.av, first.af), (0., 0.));
        assert!(last.av > 0.1 && last.af > 0.);
    }

    #[test]
    fn sibilant_peaks_follow_lip_motion_and_stop_at_a_pause() {
        for cfg in [VoiceConfig::male(), VoiceConfig::female()] {
            let tts = TTS::new(cfg);
            let peaks = |text| {
                let speech = tts.speak(text);
                let mut hiss = speech.frames.iter().filter(|f| f.phone == Ph::S);
                let first = hiss.next().unwrap();
                let last = hiss.last().unwrap();
                [[first.fric_f1, first.fric_f2], [last.fric_f1, last.fric_f2]]
            };
            let see = peaks("See.");
            let sue = peaks("Sue.");
            let goose = peaks("Goose.");
            for band in 0..2 {
                assert!(sue[1][band] < 0.95 * sue[0][band]);
                assert!(sue[1][band] < see[1][band]);
                assert!(goose[0][band] < goose[1][band]);
            }
            assert_eq!(peaks("Yes. Ooh!"), peaks("Yes. Eat!"));
        }
    }

    #[test]
    fn sentence_fit_stays_at_the_voiced_edges() {
        let seed = TTS::new(VoiceConfig::male()).speak("Hello.").frames;
        let mut f = seed[0].clone();
        f.clause_idx = 0;
        f.av = 0.9;
        f.f0 = 150.;
        let mut base = vec![f; 230];
        base[0].av = 0.;
        base[229].av = 0.;
        let mut question = base.clone();
        sentence_edges(&mut question, 1, false, 1., 150.);
        assert!(question[41].f0 > base[41].f0);
        for i in [0, 88, 115, 142, 229] {
            assert_eq!(question[i].f0, base[i].f0);
        }
        for (a, b) in question.iter().zip(&base) {
            assert!((12. * (a.f0 / b.f0).log2()).abs() < 3.);
            assert_eq!((a.av, a.t_sec, a.phone), (b.av, b.t_sec, b.phone));
        }
        sentence_edges(&mut base, 2, false, 0., 150.);
        sentence_edges(&mut base[..29], 0, true, 1., 150.);
        let mut shallow = base.clone();
        let mut deep = base.clone();
        sentence_edges(&mut shallow, 0, false, 1., 150.);
        sentence_edges(&mut deep, 0, false, 1., 220.);
        assert_eq!(deep[175].f0, shallow[175].f0);
        assert!(deep[224].f0 > shallow[224].f0);
        assert_eq!(deep[229].f0, shallow[229].f0);
        assert!(base.iter().all(|f| f.f0 == 150.));
    }

    #[test]
    fn stop_segments_count_as_one_intervening_sound() {
        let cfg = VoiceConfig::male();
        let plan = TTS::new(cfg.clone()).plan("a top");
        let segs = build_timeline(&plan, &cfg).segments;
        let start = segs.iter().position(|s| s.phone.is_vowel()).unwrap();
        let vcv = &segs[start..=start + 4];
        assert!(vcv[1..4].iter().all(|s| s.phone == Ph::T));
        assert_eq!(across_consonant(vcv, 0), Some(4));
        assert_eq!(across_consonant(vcv, 1), None);

        let mut shorter = vcv.to_vec();
        shorter.remove(3); // no aspiration
        assert_eq!(across_consonant(&shorter, 0), Some(3));
        shorter[2].token += 1; // two distinct consonants
        assert_eq!(across_consonant(&shorter, 0), None);
        shorter.remove(2);
        assert_eq!(across_consonant(&shorter, 0), Some(2));
        shorter[2].clause_idx += 1;
        assert_eq!(across_consonant(&shorter, 0), None);
    }

    #[test]
    fn pause_isolates_the_previous_vowel_and_its_release() {
        for mut cfg in [VoiceConfig::male(), VoiceConfig::female()] {
            cfg.variation = 0.0;
            let synth = TTS::new(cfg);
            let ending = |text| {
                let speech = synth.speak(text);
                let i = speech.frames.iter().rposition(|f| f.phone == Ph::AY).unwrap();
                let last = &speech.frames[i];
                let next = &speech.frames[i + 1];
                assert_eq!(next.phone, Ph::SIL);
                assert_eq!([last.f1, last.f2, last.f3], [next.f1, next.f2, next.f3]);
                [last.f1, last.f2, last.f3]
            };
            assert_eq!(ending("I, who."), ending("I, you."));
        }
    }

    #[test]
    fn formant_timing_is_directional_and_vowel_specific() {
        use Class::*;
        for table in [&MALE_TIMING, &FEMALE_TIMING] {
            let onset = vowel_timing(Release, Vowel, table, 1.0);
            assert!(onset[1] > onset[0]);
            assert_ne!(onset, vowel_timing(Vowel, Closure, table, 1.0));
            assert_eq!(vowel_timing(Closure, Release, table, 1.0), [1.0; 3]);
            assert_eq!(vowel_timing(Nasal, Vowel, table, 0.0), [1.0; 3]);
        }
    }
}
