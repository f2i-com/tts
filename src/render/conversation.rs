//! One prediction per word, shared by both physical sound sources.
//! See tools/fit_conversation.py and the text features in plan/cues.rs.
use super::tract_filter::Layer;
use super::{Frame, Gender, OnceLock, VoiceConfig};
use crate::plan::Plan;
use crate::timeline::Seg;

struct Model {
    first: Layer<56, 40>,
    second: Layer<40, 24>,
    output: Layer<24, 12>,
}

fn model() -> &'static Model {
    static MODEL: OnceLock<Model> = OnceLock::new();
    MODEL.get_or_init(|| {
        let data: &[u8; 4096] = include_bytes!("conversation.bin");
        let mut bytes = std::hint::black_box(&data[..]);
        let first = Layer::read(&mut bytes);
        let second = Layer::read(&mut bytes);
        let output = Layer::read(&mut bytes);
        assert!(bytes.is_empty());
        Model {
            first,
            second,
            output,
        }
    })
}

/// Learn the remaining difference from the neural reading at a word level.
/// See tools/fit_phrasing.py. Follow the two speakers' different comma habits.
fn phrasing(row: &[f32; 52], cfg: &VoiceConfig, amount: f32) -> [f32; 7] {
    // Fade in for 7..12 words. A continued sentence has a separate
    // contour on each side of the boundary, even for a brief first clause.
    let strength = row[34].max(row[31]).max(row[32]).max(0.) * amount;
    if strength == 0. || cfg.articulation.is_empty() {
        return [0.; 7];
    }
    let data: &[u8; 2 * 7 * 56] = include_bytes!("phrasing.bin");
    let offset = if cfg.gender == Gender::Female { 7 * 56 } else { 0 };
    let mut x = [0.; 56];
    x[..52].copy_from_slice(row);
    let arch = 1. - row[35] * row[35];
    x[52] = arch * row[32];
    x[53] = arch * row[31];
    x[54] = row[27] * row[32];
    x[55] = row[25] * row[31];
    let mut result = [0.; 7];
    for (i, out) in result.iter_mut().enumerate() {
        let start = offset + i * 56;
        let mut dot = 0.;
        for j in 0..56 {
            dot += x[j] * data[start + j] as i8 as f32;
        }
        let scale = [0.004, 0.004, 0.008, 0.02, 0.02, 0.02, 0.02][i];
        let bound = [0.12, 0.15, 0.76, 1.6, 1.6, 1.6, 1.4][i];
        *out = (scale * dot).clamp(-bound, bound) * strength;
    }
    result
}

/// Schedule the changes before rasterization. Word, phone, mouth and audio
/// clocks therefore agree, including when the caller streams small chunks.
pub(crate) fn schedule(plan: &Plan, segments: &mut [Seg], cfg: &VoiceConfig) -> Vec<[f32; 8]> {
    if cfg.whisper || cfg.expressiveness <= 0. || segments.is_empty() {
        return Vec::new();
    }
    let net = model();
    let amount = cfg.expressiveness.min(1.0) as f32;
    let mut x = [0f32; 56];
    x[52..].copy_from_slice(&[
        if cfg.gender == Gender::Female {
            1.
        } else {
            -1.
        },
        ((cfg.expressiveness - 1.5) * 5.).clamp(-1.5, 1.5) as f32,
        ((cfg.speed - 0.98) * 12.).clamp(-1.5, 1.5) as f32,
        ((cfg.crispness - 1.1) * 18.).clamp(-1.5, 1.5) as f32,
    ]);
    let count = plan.word_count();
    let mut curves = Vec::with_capacity(count);
    let mut pos = 0;
    for (index, row) in plan.cues().iter().enumerate() {
        x[..52].copy_from_slice(row);
        let h = net.first.forward(&x).map(f32::tanh);
        let h = net.second.forward(&h).map(f32::tanh);
        let y = net.output.forward(&h);
        let phrase = phrasing(row, cfg, amount);
        let duration = (0.038 * y[0] + 0.033 * y[10] + 0.018).clamp(-0.15, 0.20) * amount;
        while pos < segments.len() && segments[pos].word < index as i32 {
            pos += 1;
        }
        let start = pos;
        while pos < segments.len() && segments[pos].word == index as i32 {
            let s = &mut segments[pos];
            // Let vowels carry most of the change. Protect the burst and
            // aspiration intervals of short stop consonants.
            if s.shape != crate::timeline::Shape::Burst {
                let weight = if s.phone.is_vowel() { 1.15 } else { 0.65 };
                let shift = if s.phone.is_vowel() { phrase[0] } else { phrase[1] };
                s.s.dur *= f64::from(duration * weight + shift).exp();
            }
            pos += 1;
        }
        if super::cadence::enabled(cfg) {
            super::cadence::schedule(segments, start, pos, row, cfg);
        }
        // Only the pause after a real, non-terminal comma. Leave script
        // pauses, ellipses, breath intakes and the final tail untouched.
        if row[27] == 1. && row[41] == 1. && index + 1 < count && cfg.pauses > 0. {
            if let Some(s) = segments.get_mut(pos).filter(|s| s.word == -1) {
                let pause = (1.02 * y[1]).clamp(-0.4, 1.20) * amount + phrase[2];
                s.s.dur *= f64::from(pause.clamp(-0.4, 1.20)).exp();
            }
        }
        let mut curve = [0.; 8];
        for k in 0..3 {
            curve[k] = ((0.62 * y[k + 2]).clamp(-2.7, 2.7) * amount + phrase[3 + k]).clamp(-3., 3.);
            curve[k + 3] = ((0.62 * y[k + 5]).clamp(-1.9, 1.9) * amount + phrase[6]).clamp(-2.5, 2.5);
        }
        // Matching point estimates alone flattens the vowels. Separately
        // fit pitch span, movement over 50 ms and the final release.
        curve[6] = (0.288 * y[8] + 0.172 * y[9] + 0.25).clamp(-0.16, 0.62) * amount;
        if row[27] == 1. && row[32] == 0. {
            // The phrase rules already impose a large fall on WH questions.
            // Let the learned release start from a gentler slope.
            let statement = row[37..=39] == [0.; 3];
            let lift = if statement { 0.52 } else { 2.65 };
            curve[7] = (2.42 * y[11] + 2.59 * row[38]).clamp(-1.8, lift) * amount;
        }
        curves.push(curve);
    }
    curves
}

pub(crate) fn shape(frames: &mut [Frame], curves: &[[f32; 8]]) {
    if curves.is_empty() {
        return;
    }
    let mut controls = vec![[0f32; 3]; frames.len()];
    let mut start = 0;
    while start < frames.len() {
        let word = frames[start].word;
        let mut end = start + 1;
        while end < frames.len() && frames[end].word == word {
            end += 1;
        }
        if let Some(y) = curves.get(word as usize) {
            let tail = frames[start..end]
                .iter()
                .rposition(|f| f.av > 0.25)
                .map_or(end - start, |at| at + 1);
            for (i, pair) in controls[start..end].iter_mut().enumerate() {
                let u = (i as f32 + 0.5) / (end - start) as f32;
                // Three learned targets at 20%, 50% and 80% of the word.
                let v = ((u - 0.2) / 0.3).clamp(0., 2.);
                let k = (v as usize).min(1);
                for j in 0..2 {
                    let a = k + j * 3;
                    pair[j] = y[a] + (y[a + 1] - y[a]) * (v - k as f32);
                }
                let release = (1. - tail.saturating_sub(i + 1) as f32 / 37.).max(0.);
                pair[0] += y[7] * release;
                // Leave terminal movement to the release target rather
                // than also amplifying it as a local pitch accent.
                pair[2] = y[6] * if y[7] != 0. { 1. - release } else { 1. };
            }
        }
        start = end;
    }
    // Smooth in both directions so an accent can lead into the next
    // word without shifting its peak or leaking across a breath.
    for reverse in [false, true] {
        let mut last = None;
        for t in 0..frames.len() {
            let i = if reverse { frames.len() - t - 1 } else { t };
            if frames[i].word < 0 {
                last = None;
                continue;
            }
            let row = &mut controls[i];
            let previous = last.unwrap_or(*row);
            for j in 0..3 {
                row[j] = previous[j] + 0.17 * (row[j] - previous[j]);
            }
            last = Some(*row);
        }
    }
    // Scale accents relative to a slower pitch contour. Carry the
    // direction of a spoken question through the final word, without
    // stretching the whole utterance around a fixed absolute frequency.
    let mut trend: Vec<_> = frames
        .iter()
        .map(|f| f.f0.max(50.).log2() as f32 * 12.)
        .collect();
    for reverse in [false, true] {
        let mut last = None;
        for j in 0..frames.len() {
            let i = if reverse { frames.len() - j - 1 } else { j };
            if frames[i].word < 0 {
                last = None;
            } else {
                let prev = last.unwrap_or(trend[i]);
                trend[i] = prev + 0.032 * (trend[i] - prev);
                last = Some(trend[i]);
            }
        }
    }
    for ((fr, [pitch, db, gain]), centre) in frames.iter_mut().zip(controls).zip(trend) {
        if fr.word < 0 {
            continue;
        }
        let accent = 12. * fr.f0.max(50.).log2() as f32 - centre;
        let shift = (pitch + (accent * gain).clamp(-2.25, 2.25)).clamp(-3., 3.);
        fr.f0 = (fr.f0 * (f64::from(shift) / 12.).exp2()).clamp(55., 520.);
        let level = 10f64.powf(f64::from(db) / 20.);
        fr.av *= level;
        fr.avb *= level;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{timeline::build_timeline, TTS};

    #[test]
    fn phrasing_follows_the_sentence_and_preserves_manual_controls() {
        let mut cfg = VoiceConfig::female();
        let tts = TTS::new(cfg.clone());
        let line = tts.plan("By noon, we could see the boats. We waved.");
        let rows = line.cues();
        assert!(rows.iter().all(|r| phrasing(r, &cfg, 1.) == [0.; 7]));
        cfg.articulation.insert("AE".into(), [0; 4]);
        // The brief opening clause still needs a pause before the main one.
        let comma = phrasing(&rows[1], &cfg, 1.);
        assert!(comma[2] < 0.);
        assert_eq!(phrasing(&rows[1], &cfg, 0.5), comma.map(|x| x * 0.5));
        assert_eq!(phrasing(rows.last().unwrap(), &cfg, 1.), [0.; 7]);
        let long = tts.plan("She could hear the music from the other side of the river.");
        let long_rows = long.cues();
        for row in &long_rows {
            assert_eq!(phrasing(row, &cfg, 0.), [0.; 7]);
            let y = phrasing(row, &cfg, 1.);
            assert!(y.iter().all(|x| x.is_finite()));
            assert!(y[0].abs() <= 0.12 && y[1].abs() <= 0.15);
            assert!(y[3..6].iter().any(|x| *x != 0.));
        }
        cfg.pauses = 0.;
        let time = build_timeline(&line, &cfg);
        let start = time.segments.iter().rposition(|s| s.word == 1).unwrap();
        // The timeline retains the 20 ms minimum closure with pauses off.
        assert_eq!(time.segments[start + 1].s.dur, 20.);
        assert_eq!(time.segments[start + 2].word, 2);
    }

    #[test]
    fn changes_timing_and_tone_without_binding_them_to_the_shape_of_the_folds() {
        for mut cfg in [VoiceConfig::female(), VoiceConfig::male()] {
            let plan = TTS::new(cfg.clone()).plan("Well, can you believe it? We did it!");
            let normal = build_timeline(&plan, &cfg);
            assert_eq!(normal.word_contours.len(), plan.word_count());
            assert!(normal.word_contours.iter().flatten().all(|x| x.is_finite()));
            assert!(normal.word_contours.iter().any(|row| row[6].abs() > 0.001));
            assert_eq!(normal.word_contours[0][7], 0.);
            assert!(normal.word_contours[4][7].abs() > 0.001);
            let durations = |c: &VoiceConfig| {
                build_timeline(&plan, c)
                    .segments
                    .into_iter()
                    .map(|seg| seg.s.dur)
                    .collect::<Vec<_>>()
            };
            let base = durations(&cfg);
            cfg.open_quotient = 0.57;
            cfg.breathiness = 0.32;
            cfg.warmth = 0.3;
            cfg.tract_detail = 0.8;
            assert_eq!(base, durations(&cfg));
            cfg.whisper = true;
            assert!(build_timeline(&plan, &cfg).word_contours.is_empty());
            cfg.whisper = false;
            cfg.expressiveness = 0.;
            assert!(build_timeline(&plan, &cfg).word_contours.is_empty());
        }
    }

    #[test]
    fn pauses_separate_accents_and_the_manual_pauses_setting_is_respected() {
        let mut cfg = VoiceConfig::male();
        let plan = TTS::new(cfg.clone()).plan("Well, maybe we can try again.");
        let pause = |cfg: &VoiceConfig| {
            build_timeline(&plan, cfg)
                .segments
                .into_iter()
                .skip_while(|s| s.word < 0)
                .find(|s| s.word < 0)
                .unwrap()
                .s
                .dur
        };
        cfg.pauses = 1.;
        let ms = pause(&cfg);
        cfg.pauses = 2.;
        assert!((pause(&cfg) - 2. * ms).abs() < 0.001);
        let mut a = crate::frames::rasterize(&build_timeline(&plan, &cfg), &cfg);
        let mut b = a.clone();
        let mut curves = vec![[0.; 8]; plan.word_count()];
        curves[0][..6].fill(1.);
        shape(&mut a, &curves);
        shape(&mut b, &vec![[0.; 8]; plan.word_count()]);
        assert!(a.iter().zip(&b).any(|(a, b)| a.word == 0 && a.f0 != b.f0));
        for (x, y) in a.iter().zip(b).filter(|(x, _)| x.word != 0) {
            assert_eq!((x.f0, x.av), (y.f0, y.av));
        }
    }
}
