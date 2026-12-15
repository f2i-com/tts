//! Shared planner inputs for the conversational timing and intonation fit.
//! Keep sentence boundaries intact even when a comma splits a sentence.
use super::{Plan, PlanWord, Weight};

fn b(flag: bool) -> f32 {
    u8::from(flag) as f32
}

fn reaction(w: &str) -> bool {
    matches!(
        w,
        "oh" | "ah"
            | "well"
            | "hey"
            | "wow"
            | "hmm"
            | "yeah"
            | "wait"
            | "look"
            | "actually"
            | "okay"
            | "yes"
            | "no"
            | "really"
            | "please"
            | "sorry"
    )
}

fn contrast(w: &str) -> bool {
    matches!(
        w,
        "but"
            | "even"
            | "only"
            | "not"
            | "never"
            | "just"
            | "still"
            | "so"
            | "really"
            | "very"
            | "too"
            | "always"
            | "again"
            | "exactly"
    ) || w.ends_with("n't")
}

fn describe(word: &PlanWord) -> [f32; 5] {
    let syllables = word.phones.iter().filter(|p| p.ph.is_vowel()).count();
    [
        1.,
        b(word.weight == Weight::Weak),
        b(word.weight == Weight::Content),
        (word.phones.len().min(8) as f32 - 3.) / 3.,
        syllables.min(3) as f32 - 1.,
    ]
}

impl Plan {
    pub(crate) fn cues(&self) -> Vec<[f32; 52]> {
        let mut rows = Vec::with_capacity(self.word_count());
        let mut start = 0;
        while start < self.clauses.len() {
            let mut end = start;
            while end + 1 < self.clauses.len() && self.clauses[end].is_continuation() {
                end += 1;
            }
            let tail = &self.clauses[end];
            let sentence = &self.clauses[start..=end];
            let count = sentence.iter().map(|c| c.words.len()).sum::<usize>();
            let mut position = 0;
            for (ci, clause) in sentence.iter().enumerate() {
                let words = &clause.words;
                let n = words.len();
                let nuclear = words
                    .iter()
                    .rposition(|w| w.weight == Weight::Content)
                    .unwrap_or(n.saturating_sub(1));
                for (i, w) in words.iter().enumerate() {
                    let mut x = [0.; 52];
                    for (j, row) in x[..25].chunks_exact_mut(5).enumerate() {
                        if let Some(other) = (i + j).checked_sub(2).and_then(|k| words.get(k)) {
                            row.copy_from_slice(&describe(other));
                        }
                    }
                    let left = n - i - 1;
                    let text = w.text.as_str();
                    x[25..].copy_from_slice(&[
                        b(i == 0),
                        b(i == 1),
                        b(left == 0),
                        b(left == 1),
                        b(nuclear == i),
                        b(i > nuclear),
                        b(ci != 0),
                        b(clause.is_continuation()),
                        b(n <= 2),
                        (n.min(12) as f32 - 6.) / 6.,
                        2. * (i as f32 + 0.5) / n as f32 - 1.,
                        2. * (position as f32 + 0.5) / count as f32 - 1.,
                        b(tail.is_yes_no_question),
                        b(tail.is_question && !tail.is_yes_no_question),
                        b(tail.is_exclaim),
                        b(tail.punc == '…'),
                        b(clause.punc == ','),
                        b(clause.punc == super::MINOR_BREAK),
                        b(reaction(text)),
                        b(contrast(text)),
                        b(reaction(&words[0].text)),
                        b(i > 0 && contrast(&words[i - 1].text)),
                        b(w.phones.iter().any(|p| p.stress == 1)),
                        b(w.phones.first().is_some_and(|p| p.ph.is_voiced())),
                        b(w.phones.last().is_some_and(|p| p.ph.is_voiced())),
                        b(w.phones.last().is_some_and(|p| p.ph.is_vowel())),
                        b(w.phones.first().is_some_and(|p| p.ph.is_vowel())),
                    ]);
                    rows.push(x);
                    position += 1;
                }
            }
            start = end + 1;
        }
        rows
    }

    /// Export the same input rows that are used at inference.
    #[cfg(feature = "dev-hooks")]
    pub fn conversation_features(&self) -> Vec<[f32; 52]> {
        self.cues()
    }
}
