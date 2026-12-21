use super::TokMeta;
use crate::phone::Ph;
use crate::plan::{Clause, Plan, Weight, MINOR_BREAK};
use crate::timeline::Rng;
use crate::VoiceConfig;

const MAX_WORDS: usize = 32;
const CONTINUATION: usize = 41;
const STATEMENT: usize = 42;
const WH_QUESTION: usize = 43;
const YES_NO_QUESTION: usize = 44;
const EXCLAMATION: usize = 45;

/// Keep the model's learned distribution of short breaks, gently limiting
/// long ones. Units are Mel hops (10.67 ms), before speech rate scaling.
pub(super) fn pause_hops(predicted: f32, punc: char, comma_scale: f32) -> f32 {
    // The network frequently predicts a full stop's worth of silence at
    // commas. Compress long predictions gradually so adjacent breaks can
    // still differ even near the upper limit.
    if punc == ',' {
        // A substantial clause can lengthen a short break. Keep the same
        // ceiling as other commas, before user pause and speed controls.
        return (comma_scale * (predicted * 20.0 / (20.0 + predicted))).min(20.0);
    }
    let limit = match punc {
        MINOR_BREAK => 4.0,
        _ => 24.0,
    };
    let extra = match punc {
        ':' => 8.0,
        ';' => 5.0,
        _ => 0.0,
    };
    extra + limit * (predicted / limit).tanh()
}

/// A brief confirmation ("isn't it?", "right?") is spoken in the same
/// breath. Detect a short rising question immediately after a comma.
pub(super) fn before_tag(tokens: &[TokMeta], comma: usize) -> bool {
    let Some((end, rest)) = tokens[comma + 1..].split_last() else {
        return false;
    };
    end.feats[0] == YES_NO_QUESTION
        && rest.iter().all(|t| t.ph != Ph::SIL)
        && rest.iter().filter(|t| t.feats[4] == 1).count() <= 2
}

/// In the paired readings a comma between longer groups of words has a
/// more distinct break than a list item, opening interjection or short tag.
pub(super) fn comma_scale(tokens: &[TokMeta], comma: usize, female: bool) -> f32 {
    if before_tag(tokens, comma) {
        return 0.68;
    }
    let words = |part: &[TokMeta]| part.iter().filter(|t| t.feats[4] == 1).count();
    if tokens.iter().filter(|t| t.punc == ',').count() != 1
        || words(&tokens[..comma]) < 2
        || words(&tokens[comma + 1..]) < 3
    {
        return 1.0;
    }
    if female {
        1.65
    } else {
        1.45
    }
}

pub(super) fn falling(boundary: usize) -> bool {
    matches!(boundary, STATEMENT | WH_QUESTION | EXCLAMATION)
}

/// Relative duration per phone, before rounding to whole decoder hops.
/// The paired readings show small timing differences at phrase edges even
/// after normalising each sentence for pace. Leave short replies alone.
pub(super) fn rhythm(tokens: &[TokMeta], female: bool) -> Vec<f32> {
    let mut accents: Vec<_> = tokens.iter().map(|t| t.duration_accent(female)).collect();
    let mut start = 1; // skip BOS
    for (end, boundary) in tokens.iter().enumerate().skip(1) {
        if boundary.ph != Ph::SIL {
            continue;
        }
        let phrase = start..end;
        start = end + 1;
        let mut vowels = phrase.clone().rev().filter(|&i| tokens[i].ph.is_vowel());
        let (Some(last), Some(prev)) = (vowels.next(), vowels.next()) else {
            continue;
        };
        if vowels.take(2).count() < 2 {
            continue;
        }
        if boundary.punc == ',' && !tokens[last].focus && !before_tag(tokens, end) {
            accents[last] += 0.05;
        }
        // Avoid drawing out two consecutive beats approaching a pause.
        if female && tokens[prev].accented() {
            accents[prev] = 0.0;
        }
    }
    accents
}

/// The female model often gives several successive words almost the same
/// note. Expand small movements around the phrase's own voiced center.
/// Return the strength so the ending can also spare wide glides and silence.
/// The final channel is the probability of voicing, never a pitch value.
fn female_contour(
    tokens: &[TokMeta],
    durations: &[usize],
    pitch: &mut [f32],
    channels: usize,
    boundary: usize,
) -> f32 {
    let (mut weight, mut sum, mut squares) = (0.0, 0.0, 0.0);
    for (&duration, phone) in durations.iter().zip(pitch.chunks_exact(channels)) {
        let w = duration as f32 * phone[channels - 1].clamp(0.0, 1.0);
        for &p in &phone[..channels - 1] {
            weight += w;
            sum += w * p;
            squares += w * p * p;
        }
    }
    if weight < 1.0 {
        return 0.0;
    }
    let center = sum / weight;
    let spread = (squares / weight - center * center).max(0.0).sqrt();
    // One unit of normalized log pitch is about 2.6 semitones here.
    // Preserve the contours of passages that are already very expressive.
    let strength = (2.05 - 1.90 * spread).clamp(0.0, 1.0);
    // Let the accent on a stressed content vowel extend to its neighbors
    // so the pitch glide stays connected across phone boundaries.
    let last = tokens.iter().rposition(TokMeta::accented);
    let peak = |i| {
        if last == Some(i) && boundary == EXCLAMATION {
            0.90
        } else {
            0.40
        }
    };
    // Let a falling phrase hold its last accent for a beat. Begin the
    // release on the final vowel, carrying it through any voiced coda.
    let release = if falling(boundary) && last.is_some() && !tokens.iter().any(|t| t.focus) {
        tokens.iter().rposition(|t| t.ph.is_vowel())
    } else {
        None
    };
    let mut left = if tokens[0].accented() { peak(0) } else { -0.14 };
    for (i, phone) in pitch.chunks_exact_mut(channels).enumerate() {
        let mut right = if tokens.get(i + 1).is_some_and(TokMeta::accented) {
            peak(i + 1)
        } else if tokens[i].accented() {
            0.60 * peak(i)
        } else {
            -0.14
        };
        if let Some(end) = release {
            if i >= end {
                right = -0.86;
            } else if last == Some(i + 1) {
                // Leave headroom for the stronger exclamation accent.
                right += 0.30;
            } else if i + 1 == end {
                right += 0.60;
            }
        }
        for (end, p) in phone[..channels - 1].iter_mut().enumerate() {
            let stress = if channels == 2 {
                0.5 * (left + right)
            } else if end == 0 {
                left
            } else {
                right
            };
            // Taper toward both limits. Already high or low notes stay put.
            let change = (strength * (0.80 * (*p - center) + stress)).clamp(-0.95, 0.95);
            *p += (2.25 - p.abs()).clamp(0.0, 1.0) * change;
        }
        left = right;
    }
    strength
}

// Durations are in Mel hops at the original speaking rate. A rise pulls
// low notes toward a target. The two falling contours keep the model's
// final accent or soften a drop that goes unusually far.
enum Ending {
    HoldAccent(f32),
    SoftenFall,
    Rise {
        target: f32,
        strength: f32,
        limit: f32,
    },
}

impl Ending {
    fn adjustment(&self, pitch: f32, distance: f32, window: f32) -> f32 {
        let ease = |width: f32| {
            let u = (1.0 - distance / width).max(0.0);
            u * u * (3.0 - 2.0 * u)
        };
        let weight = ease(window);
        match *self {
            // In the female reference readings the pitch stays up until
            // the last syllable. Fade the lift over the last 30% of the
            // window, shortening the gesture for brief replies.
            Self::HoldAccent(strength) => {
                let hold = 0.58 * (weight - ease(0.30 * window));
                let stretch = 0.10 * pitch * weight;
                strength * (hold + stretch) * (2.5 - pitch.abs()).clamp(0.0, 1.0)
            }
            // Only the bottom of the male register needs support.
            Self::SoftenFall => (0.38 * (-1.5 - pitch)).clamp(0.0, 0.32) * weight,
            Self::Rise {
                target,
                strength,
                limit,
            } => ((target - pitch) * strength).clamp(0.0, limit) * weight,
        }
    }
}

/// A stressed vowel can peak on its first frame and fall away too soon.
/// Ease into interior accents and carry the change through both joins.
/// Leave the opening and the phrase-ending melody to their own contours.
fn delay_accents(tokens: &[TokMeta], pitch: &mut [f32], female: bool) {
    let mut vowels = tokens.iter().enumerate().filter(|(_, t)| t.ph.is_vowel());
    vowels.next();
    vowels.next_back();
    for (i, vowel) in vowels {
        if !vowel.accented() {
            continue;
        }
        let k = i * 3;
        let glide = pitch[k + 1] - pitch[k];
        // Ease only a falling accent. Taper the correction on shallow
        // glides so the vowel never reverses direction.
        let mix = (-4.0 * glide).clamp(0.0, 1.0) * pitch[k + 2].clamp(0.0, 1.0);
        let (start, end) = if female {
            (-0.045, 0.075)
        } else {
            (-0.055, 0.025)
        };
        for j in [k - 2, k] {
            pitch[j] += mix * start;
        }
        for j in [k + 1, k + 3] {
            pitch[j] += mix * end;
        }
    }
}

/// Shape each phrase in speaker-normalized log pitch before applying
/// the user's pitch and expressiveness controls.
pub(super) fn shape_phrases(
    tokens: &[TokMeta],
    durations: &[usize],
    pitch: &mut [f32],
    channels: usize,
    speed: f32,
    female: bool,
) {
    let list = tokens.iter().filter(|t| t.punc == ',').count() >= 2;
    let mut start = 1; // skip BOS
    for (end, boundary) in tokens.iter().enumerate().skip(1) {
        if boundary.ph != Ph::SIL {
            continue;
        }
        let phrase = start..end;
        start = end + 1;
        let strength = if female {
            female_contour(
                &tokens[phrase.clone()],
                &durations[phrase.clone()],
                &mut pitch[phrase.start * channels..end * channels],
                channels,
                boundary.feats[0],
            )
        } else {
            0.0
        };
        if channels == 3 {
            delay_accents(
                &tokens[phrase.clone()],
                &mut pitch[phrase.start * channels..end * channels],
                female,
            );
        }
        if boundary.feats[0] == EXCLAMATION {
            // Compared with statements, both reference voices sustain a
            // higher register into the second half of an exclamation.
            // Follow elapsed time so the glide stays joined across phones.
            let total = durations[phrase.clone()].iter().sum::<usize>().max(1) as f32;
            let mut elapsed = 0.0;
            for i in phrase {
                let span = durations[i] as f32;
                for j in 0..channels - 1 {
                    let t = if channels == 2 { 0.5 } else { j as f32 };
                    let lift = 0.14 + 0.28 * (elapsed + t * span) / total;
                    let p = &mut pitch[i * channels + j];
                    *p += lift * (2.0 - *p).clamp(0.0, 1.0);
                }
                elapsed += span;
            }
            continue;
        }
        let words = tokens[phrase.clone()]
            .iter()
            .filter(|t| t.feats[4] == 1)
            .count();
        let Some(last) = phrase.clone().rfind(|&i| {
            tokens[i].ph.is_vowel()
                || matches!(
                    tokens[i].ph,
                    Ph::M | Ph::N | Ph::NG | Ph::L | Ph::R | Ph::W | Ph::Y
                )
        }) else {
            continue;
        };
        let rise = |target, strength| {
            (
                Ending::Rise {
                    target,
                    strength,
                    limit: 1.2,
                },
                21.0,
            )
        };
        let (ending, window) = match boundary.feats[0] {
            STATEMENT | WH_QUESTION if female => {
                // Keep the start of a short phrase at its original pitch.
                let duration = durations[phrase.start..=last].iter().sum::<usize>() as f32;
                (
                    Ending::HoldAccent((2.0 * strength).min(1.0)),
                    (duration * speed).clamp(1.0, 88.0),
                )
            }
            STATEMENT | WH_QUESTION => (Ending::SoftenFall, 16.0),
            CONTINUATION if list => rise(0.25, 0.62),
            // A single opening interjection ("No, thanks") can stand
            // alone. Keep its independent contour.
            CONTINUATION if words > 1 => rise(0.0, 0.40),
            YES_NO_QUESTION if female => rise(1.35, 0.65),
            // A low yes/no question needs more movement than a short
            // confirmation, which already carries the preceding rise.
            YES_NO_QUESTION if phrase.start > 1 && before_tag(tokens, phrase.start - 1) => {
                rise(0.80, 0.50)
            }
            YES_NO_QUESTION => {
                // Start earlier for the lower voice. Use the onset of
                // the last sonorant to set one target for the whole glide.
                let low = (1.0 - pitch[last * channels]).clamp(0.0, 1.0);
                (
                    Ending::Rise {
                        target: 1.0 + 0.80 * low,
                        strength: 0.97,
                        limit: 2.0,
                    },
                    27.0,
                )
            }
            _ => continue,
        };
        // Count backwards in unscaled Mel hops, excluding trailing frication.
        // Use the same distance at the common endpoint of adjacent phones.
        let mut distance = 0.0;
        for i in (phrase.start..=last).rev() {
            let span = durations[i] as f32 * speed;
            for endpoint in (0..channels - 1).rev() {
                let d = distance
                    + if channels == 2 {
                        span * 0.5
                    } else if endpoint == 0 {
                        span
                    } else {
                        0.0
                    };
                let p = &mut pitch[i * channels + endpoint];
                *p += ending.adjustment(*p, d, window);
            }
            distance += span;
            if distance >= window {
                break;
            }
        }
    }
}

/// Correlated pitch and pace changes across a reading. A separate random
/// stream keeps these independent of the number of words in each phrase.
#[derive(Default)]
pub(super) struct Delivery {
    pub pitch: f32,
    pub rate: f32,
    pub pause: f64,
}

impl Delivery {
    pub fn advance(&mut self, rng: &mut Rng, cfg: &VoiceConfig, from: &[TokMeta], to: &[TokMeta]) {
        let mut draw = || (2.0 * rng.uniform() - 1.0) * cfg.variation;
        let previous = self.pitch;
        self.pitch = 0.30 * self.pitch + 1.2 * draw() as f32; // semitones
        // A repeated phrase has almost the same learned contour. If the
        // next register would land very close, give it a small contrast
        // directed back through the centre so repeated calls cannot drift.
        let separation = 1.1 * cfg.variation as f32;
        if (self.pitch - previous).abs() < separation
            && from.len() == to.len()
            && from.iter().zip(to).all(|(a, b)| a.feats == b.feats && a.punc == b.punc)
        {
            self.pitch = if previous > 0.0 { previous - separation } else { previous + separation };
        }
        self.rate = 0.25 * self.rate + 0.040 * draw() as f32 + 0.012 * self.pitch;
        self.pause = 0.32 * draw();
    }
}

/// In a short correction, stress the words that change. Walk past a shared
/// ending so "the blue one, not the red one" accents "blue" and "red".
fn correction(left: &Clause, right: &Clause) -> Option<(usize, usize)> {
    let a = &left.words;
    let b = &right.words;
    if left.punc != ',' || !(2..=5).contains(&b.len()) || b[0].text != "not" {
        return None;
    }
    let shared = a
        .iter()
        .rev()
        .zip(b[1..].iter().rev())
        .take_while(|(x, y)| x.text == y.text)
        .count();
    let i = a.len().checked_sub(shared + 1)?;
    let j = b.len() - 1 - shared;
    // Require a single new content word, with optional function words.
    if j == 0
        || a[i].weight != Weight::Content
        || b[j].weight != Weight::Content
        || b[1..j].iter().any(|w| w.weight == Weight::Content)
    {
        return None;
    }
    Some((i, j))
}

/// Keep continuations in the same attention window whenever possible. A
/// single clause without a natural break can itself exceed the window.
/// Split those clauses evenly at word boundaries, keeping global indices.
pub(super) fn chunks(plan: &Plan) -> Vec<Vec<TokMeta>> {
    let mut groups = Vec::new();
    let mut tokens = Vec::new();
    let mut focus = vec![None; plan.clauses.len()];
    for (ci, pair) in plan.clauses.windows(2).enumerate() {
        if let Some((a, b)) = correction(&pair[0], &pair[1]) {
            focus[ci] = Some(a);
            focus[ci + 1] = Some(b);
        }
    }
    let mut word_idx = 0;
    let mut group_words = 0;
    for (ci, clause) in plan.clauses.iter().enumerate() {
        let len = clause.words.len();
        if len == 0 {
            continue;
        }
        // A window boundary adds a vocoder tail and a fresh onset. If the
        // next stretch of speech won't fit, put that extra time at the
        // written comma/semicolon, not at a weak internal phrase break.
        if group_words > 0 && plan.clauses[ci - 1].punc != MINOR_BREAK {
            let mut needed = group_words;
            for next in &plan.clauses[ci..] {
                needed += next.words.len();
                if needed > MAX_WORDS {
                    groups.push(std::mem::take(&mut tokens));
                    group_words = 0;
                    break;
                }
                if next.punc != MINOR_BREAK {
                    break;
                }
            }
        }
        let width = len.div_ceil(len.div_ceil(MAX_WORDS));
        for (part, words) in clause.words.chunks(width).enumerate() {
            if group_words + words.len() > MAX_WORDS {
                groups.push(std::mem::take(&mut tokens));
                group_words = 0;
            }
            if tokens.is_empty() {
                tokens.push(TokMeta::boundary(0, 0, -1, '\0')); // BOS
            }
            let split = (part + 1) * width < len;
            let punc = if split { MINOR_BREAK } else { clause.punc };
            let continues = split || clause.is_continuation();
            let (ctype, end_token) = if continues {
                (1, CONTINUATION)
            } else if clause.is_yes_no_question {
                (3, YES_NO_QUESTION)
            } else if clause.is_question {
                (2, WH_QUESTION)
            } else if clause.is_exclaim {
                (4, EXCLAMATION)
            } else {
                (0, STATEMENT)
            };
            for (wi, word) in words.iter().enumerate() {
                let weight = match word.weight {
                    Weight::Weak => 0,
                    Weight::Light => 1,
                    Weight::Content => 2,
                };
                for (pi, phone) in word.phones.iter().filter(|p| p.ph != Ph::SIL).enumerate() {
                    let stress = phone.stress.min(2);
                    tokens.push(TokMeta {
                        feats: [
                            phone.ph as usize,
                            stress as usize,
                            weight,
                            ctype,
                            usize::from(pi == 0),
                        ],
                        ph: phone.ph,
                        word_idx,
                        clause_idx: ci as i32,
                        stress,
                        focus: stress == 1 && focus[ci] == Some(part * width + wi),
                        punc: '\0',
                    });
                }
                word_idx += 1;
            }
            tokens.push(TokMeta::boundary(end_token, ctype, ci as i32, punc));
            group_words += words.len();
            // Leave the pitch unfinished at an ellipsis but start a fresh
            // chunk. Insert the hesitation as silence, without asking the
            // decoder to synthesize hundreds of milliseconds of dead air.
            if !continues || punc == '…' {
                groups.push(std::mem::take(&mut tokens));
                group_words = 0;
            }
        }
    }
    if !tokens.is_empty() {
        groups.push(tokens);
    }
    groups
}

impl TokMeta {
    // Corrections already receive a separate pitch and timing accent.
    fn accented(&self) -> bool {
        self.feats[2] == 2 && self.stress == 1 && !self.focus
    }

    /// A small change to log energy makes prominent syllables stand out
    /// against weak forms without turning up the adjacent consonants.
    pub(super) fn energy_accent(&self, female: bool) -> f32 {
        if !self.ph.is_vowel() {
            0.0
        } else if self.focus {
            0.09
        } else if female {
            // Ordinary female accents already get a pitch glide and extra time.
            0.0
        } else if self.accented() {
            0.045
        } else if self.feats[2] == 0 {
            -0.035
        } else {
            0.0
        }
    }

    /// Give stressed vowels room to move while linking weak words more quickly.
    fn duration_accent(&self, female: bool) -> f32 {
        if self.focus {
            0.08
        } else if female && self.accented() {
            0.05
        } else if female && self.feats[2] == 0 {
            -0.04
        } else {
            0.0
        }
    }

    fn boundary(token: usize, ctype: usize, clause_idx: i32, punc: char) -> Self {
        Self {
            feats: [token, 0, 0, ctype, 0],
            ph: Ph::SIL,
            word_idx: -1,
            clause_idx,
            stress: 0,
            focus: false,
            punc,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{plan::build_plan, Lexicon};

    #[test]
    fn repeated_phrases_have_bounded_register_contrast_unless_variation_is_off() {
        let groups = chunks(&build_plan("Wait here. Wait here.", &Lexicon::new()));
        let mut cfg = VoiceConfig::female();
        let mut rng = Rng::new(37, "Wait here.");
        for variation in [0., 0.5, 1.] {
            cfg.variation = variation;
            let mut delivery = Delivery::default();
            for _ in 0..30 {
                let before = delivery.pitch;
                delivery.advance(&mut rng, &cfg, &groups[0], &groups[1]);
                assert!(delivery.pitch.abs() <= 1.72 * variation as f32);
                assert!((delivery.pitch - before).abs() >= variation as f32);
            }
        }
    }

    #[test]
    fn short_confirmations_stay_close_but_choices_keep_their_break() {
        let plan = build_plan(
            "You're ready, aren't you? Would you prefer coffee, or tea? Well, how did it go?",
            &Lexicon::new(),
        );
        let groups = chunks(&plan);
        let tag: Vec<_> = groups
            .iter()
            .map(|tokens| {
                let comma = tokens.iter().position(|t| t.punc == ',').unwrap();
                before_tag(tokens, comma)
            })
            .collect();
        assert_eq!(tag, [true, false, false]);
        let pause = |c| pause_hops(14.0, c, 1.0);
        assert!(pause(',') < pause(';') && pause(';') < pause(':'));
    }

    #[test]
    fn clause_breaks_leave_lists_interjections_and_short_tags_alone() {
        assert!(pause_hops(14.0, ',', 1.65) > pause_hops(14.0, ',', 1.0));
        assert_eq!(pause_hops(60.0, ',', 1.65), 20.0);
        let lexicon = Lexicon::new();
        for (line, male, female) in [
            ("If it rains, we can take the bus.", 1.45, 1.65),
            ("Well, we can take the bus.", 1.0, 1.0),
            ("We found pears, plums, and a few apples.", 1.0, 1.0),
            ("You're ready, aren't you?", 0.68, 0.68),
            ("We can take the bus, or walk.", 1.0, 1.0),
        ] {
            let groups = chunks(&build_plan(line, &lexicon));
            let tokens = &groups[0];
            let comma = tokens.iter().position(|t| t.punc == ',').unwrap();
            assert_eq!(comma_scale(tokens, comma, false), male, "{line}");
            assert_eq!(comma_scale(tokens, comma, true), female, "{line}");
        }
    }

    #[test]
    fn exclamation_lift_follows_duration_and_spares_high_notes() {
        let groups = chunks(&build_plan("We made it! We made it.", &Lexicon::new()));
        for (i, tokens) in groups.iter().enumerate() {
            let mut duration = vec![3; tokens.len()];
            duration[1] = 10;
            let mut pitch = [0.0, 0.0, 0.85].repeat(tokens.len());
            let last = tokens.len() - 2;
            pitch[3 * last + 1] = 2.1;
            shape_phrases(tokens, &duration, &mut pitch, 3, 1.0, false);
            assert!(pitch.chunks_exact(3).all(|p| p[2] == 0.85));
            assert_eq!(pitch[3 * last + 1], 2.1);
            if i == 0 {
                assert!(pitch[3] > 0.0 && pitch[4] > pitch[3]);
                assert_eq!(pitch[4], pitch[6]);
                assert!(pitch[4] - pitch[3] > pitch[7] - pitch[6]);
            } else {
                assert_eq!(pitch[3 * last], 0.0);
            }
        }
    }

    #[test]
    fn phrase_endings_stay_connected_and_follow_speaking_rate() {
        let groups = chunks(&build_plan(
            "The sun has gone down. Where have you been? Have you been home?",
            &Lexicon::new(),
        ));
        assert_eq!(groups.len(), 3);
        for (index, tokens) in groups.iter().enumerate() {
            for female in [false, true] {
                let render = |duration, speed| {
                    let note = if female { 0.0 } else { -1.8 };
                    let mut pitch = [note, note, 0.9].repeat(tokens.len());
                    shape_phrases(
                        tokens,
                        &vec![duration; tokens.len()],
                        &mut pitch,
                        3,
                        speed,
                        female,
                    );
                    assert!(pitch.chunks_exact(3).all(|phone| phone[2] == 0.9));
                    // Exclude the silence at each end.
                    let spoken = &pitch[3..pitch.len() - 3];
                    for pair in spoken.windows(6).step_by(3) {
                        assert_eq!(pair[1], pair[3]);
                    }
                    pitch
                };
                let normal = render(8, 1.0);
                assert_eq!(normal, render(4, 2.0));
                if !female && index < 2 {
                    let last = 3 * (tokens.len() - 2);
                    assert_eq!(normal[3], -1.8);
                    assert!(normal[last] < normal[last + 1]);
                    assert!(normal[last + 1] < -1.0);
                }
            }
        }
    }

    #[test]
    fn male_questions_have_more_lift_than_confirmation_tags() {
        let groups = chunks(&build_plan(
            "Are you ready? You're ready, aren't you?",
            &Lexicon::new(),
        ));
        let lift = |tokens: &[TokMeta]| {
            let mut pitch = [0.0, 0.0, 1.0].repeat(tokens.len());
            shape_phrases(tokens, &vec![6; tokens.len()], &mut pitch, 3, 1.0, false);
            pitch.chunks_exact(3).map(|p| p[1]).fold(0.0, f32::max)
        };
        assert_eq!(groups.len(), 2);
        let question = lift(&groups[0]);
        let tag = lift(&groups[1]);
        assert!(tag > 0.0 && tag < question);
    }

    #[test]
    fn rhythm_targets_the_vowel_and_respects_short_phrases_and_tags() {
        let lex = Lexicon::new();
        let groups = chunks(&build_plan("The long blue road, it leads us home.", &lex));
        let tokens = &groups[0];
        let comma = tokens.iter().position(|t| t.punc == ',').unwrap();
        let vowels: Vec<_> = (1..comma).filter(|&i| tokens[i].ph.is_vowel()).collect();
        assert_eq!(vowels.len(), 4);
        let male = rhythm(tokens, false);
        let female = rhythm(tokens, true);
        assert_eq!(male[vowels[0]], 0.0);
        assert!(female[vowels[1]] > 0.0);
        assert!(female[vowels[2]] < female[vowels[1]]);
        assert!(female[vowels[3]] > female[vowels[1]]);
        assert!(male[vowels[3]] > male[vowels[2]]);
        assert_eq!(male[comma - 1], 0.0); // final /d/
        assert_eq!(male[comma], 0.0);
        for line in ["Oh, I see.", "You saw the blue road, right?"] {
            let groups = chunks(&build_plan(line, &lex));
            let tokens = &groups[0];
            let comma = tokens.iter().position(|t| t.punc == ',').unwrap();
            let last = tokens[..comma]
                .iter()
                .rposition(|t| t.ph.is_vowel())
                .unwrap();
            assert_eq!(rhythm(tokens, false)[last], 0.0);
        }
    }

    #[test]
    fn prominence_only_steers_vowel_energy() {
        let groups = chunks(&build_plan(
            "The blue one, not the red one.",
            &Lexicon::new(),
        ));
        let tokens = &groups[0];
        assert!(tokens.iter().any(|t| t.energy_accent(false) < 0.0));
        for t in tokens {
            if !t.ph.is_vowel() {
                assert_eq!(t.energy_accent(false), 0.0);
            } else if t.focus {
                assert!(t.energy_accent(false) > 0.0 && t.energy_accent(true) > 0.0);
            } else {
                assert_eq!(t.energy_accent(true), 0.0);
            }
        }
    }

    #[test]
    fn falling_accents_ease_across_voiced_interior_vowels() {
        let groups = chunks(&build_plan("The bright blue sky.", &Lexicon::new()));
        let tokens = &groups[0][1..groups[0].len() - 1];
        let vowels: Vec<_> = (0..tokens.len())
            .filter(|&i| tokens[i].ph.is_vowel())
            .collect();
        assert_eq!(vowels.len(), 4);
        for female in [false, true] {
            let mut pitch = [0.0, 0.0, 0.9].repeat(tokens.len());
            for &i in &vowels[1..3] {
                pitch[i * 3 - 2] = 0.2;
                pitch[i * 3] = 0.2;
            }
            delay_accents(tokens, &mut pitch, female);
            for &i in &vowels[1..3] {
                assert!(pitch[i * 3] < 0.2 && pitch[i * 3 + 1] > 0.0);
                assert!(pitch[i * 3] > pitch[i * 3 + 1]);
            }
            for i in [vowels[0], vowels[3]] {
                assert_eq!(&pitch[i * 3..i * 3 + 3], &[0.0, 0.0, 0.9]);
            }
            assert!(pitch.chunks_exact(3).all(|p| p[2] == 0.9));
            assert!(pitch.windows(6).step_by(3).all(|pair| pair[1] == pair[3]));
            for phone in [[0.2, 0.0, 0.0], [0.0, 0.0, 1.0], [-0.6, 0.6, 1.0]] {
                let before = phone.repeat(tokens.len());
                let mut pitch = before.clone();
                delay_accents(tokens, &mut pitch, female);
                assert_eq!(pitch, before);
            }
        }
    }

    #[test]
    fn female_contour_leaves_wide_glides_and_unvoiced_phrases_alone() {
        let groups = chunks(&build_plan("The blue sky.", &Lexicon::new()));
        let tokens = &groups[0];
        let durations = vec![8; tokens.len()];
        for phone in [[-1.2, 1.2, 0.85], [0.0, 0.0, 0.0]] {
            let before = phone.repeat(tokens.len());
            let mut pitch = before.clone();
            shape_phrases(tokens, &durations, &mut pitch, 3, 1.0, true);
            assert_eq!(pitch, before);
        }
    }

    #[test]
    fn falling_accent_releases_on_the_last_vowel_and_stays_connected() {
        let groups = chunks(&build_plan("The blue sky.", &Lexicon::new()));
        let tokens = &groups[0][1..groups[0].len() - 1];
        let last = tokens.iter().rposition(TokMeta::accented).unwrap();
        let shape = |boundary| {
            let mut pitch = [0.0, 0.0, 0.9].repeat(tokens.len());
            female_contour(tokens, &vec![7; tokens.len()], &mut pitch, 3, boundary);
            for pair in pitch.windows(6).step_by(3) {
                assert_eq!(pair[1], pair[3]);
            }
            pitch
        };
        let statement = shape(STATEMENT);
        let rising = shape(YES_NO_QUESTION);
        assert_eq!(shape(WH_QUESTION), statement);
        assert_eq!(shape(CONTINUATION), rising);
        assert!(statement[last * 3] > rising[last * 3]);
        assert!(statement[last * 3 + 1] < rising[last * 3 + 1]);
        assert!(statement[last * 3 + 1] < 0.0);
    }

    #[test]
    fn female_accents_follow_stress_and_leave_voicing_alone() {
        let groups = chunks(&build_plan("The blue sky. The blue sky!", &Lexicon::new()));
        for channels in [2, 3] {
            let render = |tokens: &[TokMeta], female, note| {
                let durations = vec![5; tokens.len()];
                let mut pitch = vec![note; tokens.len() * channels];
                for phone in pitch.chunks_exact_mut(channels) {
                    phone[channels - 1] = 0.85;
                }
                shape_phrases(tokens, &durations, &mut pitch, channels, 1.0, female);
                assert!(pitch
                    .chunks_exact(channels)
                    .all(|p| p[channels - 1] == 0.85));
                pitch
                    .chunks_exact(channels)
                    .map(|p| p[0])
                    .collect::<Vec<_>>()
            };
            let tokens = &groups[0];
            let sky = tokens.iter().rposition(TokMeta::accented).unwrap();
            let statement = render(tokens, true, 0.0);
            let exclamation = render(&groups[1], true, 0.0);
            assert!(statement[sky] > statement[1]);
            assert!(exclamation[sky] > statement[sky]);
            assert!(tokens[sky].duration_accent(true) > 0.0);
            assert!(tokens[1].duration_accent(true) < 0.0);
            assert!(tokens.iter().all(|t| t.duration_accent(false) == 0.0));
            assert_eq!(render(tokens, false, 0.0), vec![0.0; tokens.len()]);
            for extreme in [-2.5, 2.5] {
                assert_eq!(render(tokens, true, extreme), vec![extreme; tokens.len()]);
            }
        }
    }

    #[test]
    fn corrections_emphasize_the_difference_only() {
        let plan = build_plan(
            "The blue one, not the red one. Friday, not Thursday. No, thanks.",
            &Lexicon::new(),
        );
        let groups = chunks(&plan);
        let focused: Vec<_> = groups.iter().flatten().filter(|t| t.focus).collect();
        assert!(focused.iter().all(|t| t.ph.is_vowel() && t.stress == 1));
        let indices: Vec<_> = focused.iter().map(|t| t.word_idx).collect();
        assert_eq!(indices, [1, 5, 7, 9]);
    }

    #[test]
    fn only_lift_low_continuations_and_yes_no_endings() {
        let plan = build_plan(
            "No, thanks. Red, blue, green. Are you ready? Where are you going?",
            &Lexicon::new(),
        );
        let groups = chunks(&plan);
        assert_eq!(groups.len(), 4);
        for channels in [2, 3] {
            for (i, tokens) in groups.iter().enumerate() {
                let durations = vec![6; tokens.len()];
                for baseline in [-1.0, 1.0] {
                    let mut pitch = vec![baseline; tokens.len() * channels];
                    for phone in pitch.chunks_exact_mut(channels) {
                        phone[channels - 1] = 0.85;
                    }
                    let before = pitch.clone();
                    shape_phrases(tokens, &durations, &mut pitch, channels, 1.0, false);
                    if baseline > 0.0 || i == 0 || i == 3 {
                        assert_eq!(pitch, before);
                        continue;
                    }
                    for (k, t) in tokens.iter().enumerate() {
                        let end = (k + 1) * channels;
                        assert_eq!(pitch[end - 1], 0.85, "voicing must be unchanged");
                        if t.ph == Ph::SIL {
                            assert_eq!(pitch[end - 2], baseline);
                            if matches!(t.feats[0], 41 | 44) {
                                // The /d/ in "red" follows the pitch-bearing vowel.
                                let vowel =
                                    tokens[..k].iter().rposition(|t| t.ph.is_vowel()).unwrap();
                                assert!(pitch[(vowel + 1) * channels - 2] > baseline);
                                if tokens[k - 1].ph == Ph::D {
                                    assert_eq!(pitch[end - channels - 2], baseline);
                                }
                            } else if t.feats[0] == 42 {
                                assert_eq!(pitch[end - channels - 2], baseline);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn automatic_breaks_continue_the_sentence() {
        let plan = build_plan(
            "The woman who lives next door told me that her garden has never looked better than it does this spring.",
            &Lexicon::new(),
        );
        let groups = chunks(&plan);
        assert_eq!(groups.len(), 1);
        let minor = groups[0].iter().find(|t| t.punc == MINOR_BREAK).unwrap();
        assert_eq!(minor.feats, [41, 0, 0, 1, 0]);
        assert_eq!(groups[0].last().unwrap().feats[0], 42);
        let brief = pause_hops(40.0, MINOR_BREAK, 1.0);
        let comma = pause_hops(40.0, ',', 1.0);
        assert!(brief <= 4.0 && brief < comma && comma < pause_hops(40.0, ';', 1.0));
    }

    #[test]
    fn keep_unpunctuated_joins_in_one_window() {
        let sentence = "You walked all the way to the station in the pouring rain, found out the trains weren't running and then walked back again without even thinking to call me?";
        let lex = Lexicon::new();
        let groups = chunks(&build_plan(sentence, &lex));
        assert_eq!(groups.len(), 1);
        assert!(groups[0].iter().any(|t| t.punc == MINOR_BREAK));
        let longer = format!("I want to make sure I understand this, {sentence}");
        let groups = chunks(&build_plan(&longer, &lex));
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].last().unwrap().punc, ',');
        assert_eq!(groups[1].last().unwrap().punc, '?');
    }

    #[test]
    fn long_single_clause_keeps_indices_and_final_question() {
        let count = 2 * MAX_WORDS + 2;
        let plan = build_plan(&("red ".repeat(count - 1) + "blue?"), &Lexicon::new());
        let groups = chunks(&plan);
        assert_eq!(groups.len(), 3);
        let mut indices = Vec::new();
        for g in &groups {
            let words: Vec<_> = g.iter().filter(|t| t.feats[4] == 1).collect();
            assert!(words.len() <= MAX_WORDS);
            assert!(words.iter().all(|t| t.clause_idx == 0));
            indices.extend(words.iter().map(|t| t.word_idx));
        }
        assert_eq!(indices, (0..count as i32).collect::<Vec<_>>());
        assert_eq!(groups[0].last().unwrap().punc, MINOR_BREAK);
        assert_eq!(groups[2].last().unwrap().feats[0], 44);
    }
}
