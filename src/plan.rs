//! Utterance planning: normalized text -> clauses -> words -> stressed phones.

mod cues;

use crate::lexicon::Lexicon;
use crate::phone::{Ph, Phone};
use crate::text::normalize;

/// How much weight a word carries in its phrase. People do not give every word the same
/// attention: the words that carry the meaning are said in full and marked with the voice,
/// the grammar between them is hurried through.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Weight {
    /// Nouns, verbs, adjectives, adverbs: the full form, and a pitch accent on the stressed
    /// syllable.
    Content,
    /// Closed-class words that keep their full form and word stress but carry no accent of
    /// their own: longer prepositions, conjunctions, relative words ("about", "because",
    /// "which"), and a pronoun at the very end of a phrase ("I saw *him*.").
    Light,
    /// The little words that are rushed and reduced: articles, short prepositions,
    /// pronouns, auxiliaries ("the", "of", "he", "would").
    Weak,
}

#[derive(Clone, Debug)]
pub struct PlanWord {
    pub text: String,
    pub phones: Vec<Phone>,
    pub ipa: String,
    /// False for the [`Weight::Weak`] words, which are destressed and timed as function words.
    pub is_content: bool,
    pub weight: Weight,
    pub is_clause_final: bool,
}

#[derive(Clone, Debug)]
pub struct Clause {
    pub words: Vec<PlanWord>,
    pub punc: char,
    pub is_question: bool,
    pub is_yes_no_question: bool,
    pub is_exclaim: bool,
}

impl Clause {
    /// The following phrase belongs to the same sentence, including when
    /// the planner inserted a light break in a long unpunctuated sentence.
    pub fn is_continuation(&self) -> bool {
        is_continuation_mark(self.punc)
    }
}

#[derive(Clone, Debug, Default)]
pub struct Plan {
    pub normalized: String,
    pub clauses: Vec<Clause>,
    pub ipa: String,
}

impl Plan {
    pub fn word_count(&self) -> usize {
        self.clauses.iter().map(|c| c.words.len()).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.word_count() == 0
    }

    /// ARPAbet transcription, words separated by " | ".
    pub fn arpabet(&self) -> String {
        let mut parts = Vec::new();
        for c in &self.clauses {
            for w in &c.words {
                parts.push(
                    w.phones
                        .iter()
                        .map(|p| p.arpabet())
                        .collect::<Vec<_>>()
                        .join(" "),
                );
            }
        }
        parts.join(" | ")
    }
}

/// The weak words: articles, short prepositions and conjunctions, forms of "be", personal
/// pronouns, auxiliaries and modals, and the contractions made of them. Measured on two
/// readers (tools/fit_durations.py), the vowels of the pronouns and auxiliaries are as short
/// as those of "the" and "of" - 0.71 of a content word's - and none of them is normally
/// accented: "*he* would *have* gone" with a pitch movement on every word is what a machine
/// reading a word list sounds like. (Negatives - "not", "don't", "can't" - are not weak.)
const FUNCTION_WORDS: [&str; 101] = [
    "a", "an", "the", "to", "of", "in", "on", "at", "for", "by", "with", "and", "or", "but", "if",
    "as", "is", "am", "are", "was", "were", "be", "it", "its", "my", "your", "his", "her", "our",
    "their", "that", "from", "than", "them", "can",
    // personal pronouns (and the casual "ya" and "'em")
    "i", "he", "she", "we", "you", "they", "me", "him", "us", "ya", "'em",
    // auxiliaries and modals
    "have", "has", "had", "do", "does", "did", "will", "would", "could", "should", "shall", "may",
    "might", "must", "been", "being",
    // contractions of a pronoun and an auxiliary
    "i'm", "i'll", "i've", "i'd", "you're", "you'll", "you've", "you'd", "he's", "he'll", "he'd",
    "she's", "she'll", "she'd", "we're", "we'll", "we've", "we'd", "they're", "they'll",
    "they've", "they'd", "it's", "it'll", "that's", "there's", "who's", "what's", "here's",
    "it'd", "that'd", "that'll", "there'd", "there'll",
    "could've", "should've", "would've", "might've", "must've",
];

/// Words said in full but without a pitch accent of their own ([`Weight::Light`]): the longer
/// prepositions, the conjunctions that open a clause, and reflexive pronouns. (As adverbs -
/// "come over", "look around" - they mostly stand before a pause, where every word counts
/// as content.)
const LIGHT_WORDS: [&str; 44] = [
    "about", "above", "across", "after", "against", "along", "among", "around", "before", "behind",
    "below", "beneath", "beside", "between", "beyond", "during", "into", "onto", "over", "through",
    "toward", "towards", "under", "until", "upon", "within", "without", "because", "although",
    "though", "while", "whether", "unless", "since", "myself", "yourself", "himself", "herself",
    "itself", "ourselves", "themselves", "whom", "whose", "nor",
];

/// Personal pronouns: at the very end of a phrase they keep their full form but do not take
/// the phrase's main accent ("I *saw* him.", "*Look* at it.").
const PRONOUNS: [&str; 15] = ["i", "he", "she", "we", "you", "they", "me", "him", "her", "us", "them", "it", "one", "ya", "'em"];

/// After "there", these make it the empty subject of "there is" rather than a place.
const BE_AND_MODALS: [&str; 16] = [
    "is", "are", "was", "were", "will", "would", "has", "have", "had", "must", "can", "could", "should", "may",
    "might", "seems",
];

/// The weight of the word `w` at position `wi` of a clause of `count` words (see [`Weight`]).
fn word_weight(w: &str, wi: usize, count: usize, next: Option<&str>, is_question: bool, has_earlier_content: bool) -> Weight {
    let is_final = wi + 1 == count;
    if is_final {
        // Before a pause every word is said in full; a pronoun there still leaves the main
        // accent to the last word that means something.
        return if has_earlier_content && PRONOUNS.contains(&w) && w != "one" { Weight::Light } else { Weight::Content };
    }
    // A contracted question word can carry the same accent as "what is" or
    // "who is". Keep the weak form when it introduces a subordinate clause.
    if is_question && wi < 2 && is_wh_word(w) {
        return Weight::Content;
    }
    if FUNCTION_WORDS.contains(&w) {
        return Weight::Weak;
    }
    if LIGHT_WORDS.contains(&w) {
        return Weight::Light;
    }
    // "who", "what", "when" ... open a question with an accent ("*Where* did you go?"), and
    // join clauses without one ("the day when it rained").
    if is_wh_word(w) {
        return Weight::Light;
    }
    if w == "there" && next.is_some_and(|n| BE_AND_MODALS.contains(&n)) {
        return Weight::Light;
    }
    Weight::Content
}

/// Weak forms: in running speech these little words are not pronounced the way a dictionary
/// lists them - their vowel shrinks to a schwa ("and" -> "'nd", "for" -> "fer", "can" -> "c'n").
/// Saying the full form every time is one of the things that makes a voice sound like it is
/// reading a word list. Only used when the word is not the last one before a pause.
fn weak_form(word: &str, next_starts_vowel: bool, is_clause_initial: bool) -> Option<Vec<Phone>> {
    let p = |list: &[Ph]| Some(list.iter().map(|&x| ph(x)).collect());
    match word {
        "the" => p(&[Ph::DH, if next_starts_vowel { Ph::IY } else { Ph::AX }]),
        "a" => p(&[Ph::AX]),
        "an" => p(&[Ph::AX, Ph::N]),
        "to" => p(&[Ph::T, if next_starts_vowel { Ph::UW } else { Ph::AX }]),
        "of" => p(&[Ph::AX, Ph::V]),
        "and" => p(&[Ph::AX, Ph::N, Ph::D]),
        "for" => p(&[Ph::F, Ph::AO, Ph::R]),
        "at" => p(&[Ph::AX, Ph::T]),
        "from" => p(&[Ph::F, Ph::R, Ph::AX, Ph::M]),
        "as" => p(&[Ph::AX, Ph::Z]),
        "or" => p(&[Ph::ER]),
        "are" => p(if is_clause_initial { &[Ph::AA, Ph::R] } else { &[Ph::ER] }),
        "was" => p(&[Ph::W, Ph::AX, Ph::Z]),
        "were" => p(&[Ph::W, Ph::ER]),
        "can" => p(if is_clause_initial { &[Ph::K, Ph::AE, Ph::N] } else { &[Ph::K, Ph::AX, Ph::N] }),
        "your" | "you're" => p(&[Ph::Y, Ph::ER]),
        "but" => p(&[Ph::B, Ph::AX, Ph::T]),
        "than" => p(&[Ph::DH, Ph::AX, Ph::N]),
        "them" => p(&[Ph::DH, Ph::AX, Ph::M]),
        _ => None,
    }
}

/// Interrogative words that mark a falling wh-question rather than a rising yes/no or echo question.
fn is_wh_word(w: &str) -> bool {
    let base = w.split('\'').next().unwrap_or(w);
    matches!(base, "who" | "whom" | "whose" | "what" | "which" | "where" | "when" | "why" | "how")
}

fn is_punct(c: char) -> bool {
    matches!(c, '.' | '!' | '?' | ',' | ';' | ':' | '…')
}

pub(crate) fn is_continuation_mark(c: char) -> bool {
    matches!(c, ',' | ';' | ':' | '…' | MINOR_BREAK)
}

fn is_tok_char(c: char) -> bool {
    c.is_ascii_lowercase() || c.is_ascii_digit() || c == '\''
}

fn ph(p: Ph) -> Phone {
    Phone::new(p, 0)
}

/// Pronounces a piece that may contain apostrophes ("we'd", "dog's", "would've").
/// Known contractions are single lexicon entries; otherwise the clitic is attached
/// to its host so the result stays one fluid phonological word.
fn pronounce_apostrophe(piece: &str, lex: &Lexicon) -> Option<Vec<Phone>> {
    if let Some(p) = lex.get(piece) {
        return Some(p.to_vec());
    }
    let cut = piece.rfind('\'')?;
    let (base, suffix) = (&piece[..cut], &piece[cut + 1..]);
    if base.is_empty() {
        return None;
    }
    // O'Brien, O'Neil: the O belongs to the name
    if base == "o" && suffix.len() >= 3 {
        let mut p = vec![Phone::new(Ph::OW, 0)];
        p.extend(lex.pronounce(suffix));
        return Some(p);
    }
    let host = |b: &str| -> Vec<Phone> {
        // (one level per apostrophe: a long chain of them is not a word)
        if b.contains('\'') && b.matches('\'').count() <= 3 {
            pronounce_apostrophe(b, lex).unwrap_or_else(|| lex.pronounce(&b.replace('\'', "")))
        } else {
            lex.pronounce(b)
        }
    };
    let mut p;
    match suffix {
        "s" => {
            p = host(base);
            let last = p.last()?.ph;
            if last.is_sibilant() {
                p.push(ph(Ph::IH));
                p.push(ph(Ph::Z));
            } else {
                p.push(ph(if last.is_voiced() { Ph::Z } else { Ph::S }));
            }
        }
        "d" => {
            p = host(base);
            let last = p.last()?.ph;
            if last == Ph::T || last == Ph::D {
                p.push(ph(Ph::IH));
            }
            p.push(ph(Ph::D));
        }
        "ll" => {
            p = host(base);
            if !p.last()?.ph.is_vowel() {
                p.push(ph(Ph::AX));
            }
            p.push(ph(Ph::L));
        }
        "ve" => {
            p = host(base);
            if !p.last()?.ph.is_vowel() {
                p.push(ph(Ph::AX));
            }
            p.push(ph(Ph::V));
        }
        "re" => {
            p = host(base);
            p.push(ph(Ph::ER));
        }
        "m" => {
            p = host(base);
            p.push(ph(Ph::M));
        }
        "t" if base.len() > 1 && base.ends_with('n') => {
            p = host(&base[..base.len() - 1]);
            p.extend([ph(Ph::AX), ph(Ph::N), ph(Ph::T)]);
        }
        _ => return None,
    }
    Some(p)
}

/// Words before which the next word is most likely a verb ("to record", "they present").
const VERB_CUES: [&str; 36] = [
    "to", "will", "would", "can", "could", "shall", "should", "may", "might", "must", "i", "you", "we", "they",
    "not", "don't", "doesn't", "didn't", "won't", "wouldn't", "can't", "couldn't", "cannot", "shouldn't", "i'll",
    "you'll", "we'll", "they'll", "he'll", "she'll", "it'll", "let's", "please", "never", "always", "who",
];

/// Words before which the next word is most likely a noun or an adjective ("the record").
const NOUN_CUES: [&str; 46] = [
    "the", "a", "an", "this", "these", "those", "my", "your", "his", "its", "our", "their", "some", "any", "no",
    "each", "every", "of", "in", "on", "for", "with", "at", "by", "from", "about", "new", "old", "first", "last",
    "same", "world", "big", "great", "good", "bad", "own", "main", "whole", "another", "such", "what", "which",
    "whose", "one", "two",
];

/// Noun / verb pairs told apart by where the stress falls: (word, as a verb, as a noun or adjective).
const STRESS_PAIRS: [(&str, &str, &str); 25] = [
    ("record", "R IH K AO1 R D", "R EH1 K ER D"),
    ("records", "R IH K AO1 R D Z", "R EH1 K ER D Z"),
    ("present", "P R IY Z EH1 N T", "P R EH1 Z AX N T"),
    ("presents", "P R IY Z EH1 N T S", "P R EH1 Z AX N T S"),
    ("object", "AX B JH EH1 K T", "AA1 B JH EH K T"),
    ("project", "P R AX JH EH1 K T", "P R AA1 JH EH K T"),
    ("produce", "P R AX D UW1 S", "P R OW1 D UW S"),
    ("conduct", "K AX N D AH1 K T", "K AA1 N D AH K T"),
    ("contract", "K AX N T R AE1 K T", "K AA1 N T R AE K T"),
    ("permit", "P ER M IH1 T", "P ER1 M IH T"),
    ("increase", "IH N K R IY1 S", "IH1 N K R IY S"),
    ("decrease", "D IH K R IY1 S", "D IY1 K R IY S"),
    ("import", "IH M P AO1 R T", "IH1 M P AO R T"),
    ("export", "IH K S P AO1 R T", "EH1 K S P AO R T"),
    ("insult", "IH N S AH1 L T", "IH1 N S AH L T"),
    ("protest", "P R AX T EH1 S T", "P R OW1 T EH S T"),
    ("rebel", "R IH B EH1 L", "R EH1 B AX L"),
    ("subject", "S AX B JH EH1 K T", "S AH1 B JH IH K T"),
    ("suspect", "S AX S P EH1 K T", "S AH1 S P EH K T"),
    ("conflict", "K AX N F L IH1 K T", "K AA1 N F L IH K T"),
    ("contest", "K AX N T EH1 S T", "K AA1 N T EH S T"),
    ("convert", "K AX N V ER1 T", "K AA1 N V ER T"),
    ("progress", "P R AX G R EH1 S", "P R AA1 G R EH S"),
    ("content", "K AX N T EH1 N T", "K AA1 N T EH N T"),
    ("desert", "D IH Z ER1 T", "D EH1 Z ER T"),
];

/// Words in -ate that end in "ate" as a verb and in a weak "it" as a noun or adjective.
const ATE_PAIRS: [&str; 16] = [
    "separate", "estimate", "graduate", "duplicate", "moderate", "alternate", "associate", "advocate",
    "delegate", "deliberate", "elaborate", "approximate", "appropriate", "articulate", "coordinate", "aggregate",
];

/// "Have you ever read it?" and "Did she just read it?" need the auxiliary
/// before the subject. Keep the search local to the verb group.
fn past_read(before: &[PlanWord], after: &[(String, Vec<Phone>)]) -> bool {
    let mut back = before.iter().rev().take(4).map(|w| w.text.as_str());
    let prev = back.next().unwrap_or("");
    // As a standalone reply this idiom acknowledges a completed guess.
    if prev == "you" && before.len() == 1
        && matches!(after, [(a, _), (b, _)] if a == "my" && b == "mind")
    {
        return true;
    }
    let mut cue = prev;
    while matches!(cue, "ever" | "never" | "already" | "just" | "really" | "recently" | "also" | "not") {
        cue = back.next().unwrap_or("");
    }
    if matches!(cue, "i" | "you" | "we" | "they" | "he" | "she" | "it" | "anyone" | "anybody" | "everyone") {
        cue = back.next().unwrap_or("");
    }
    match cue {
        "do" | "does" | "did" => false,
        _ if VERB_CUES.contains(&cue) => false,
        "have" | "has" | "had" | "having" | "haven't" | "hasn't" | "hadn't" | "he's" | "she's" | "it's" | "who's"
        | "was" | "were" | "been" | "being" | "is" | "are" | "be" => true,
        _ if cue.ends_with("'ve") => true,
        _ if matches!(prev, "i" | "you" | "we" | "they") => {
            // "I read it last night", but leave "I read the last page" alone.
            let mut next = after.iter().map(|(word, _)| word.as_str());
            let mut time = next.next();
            if matches!(time, Some("it" | "this" | "that" | "them")) {
                time = next.next();
            }
            cue == "yesterday" || time == Some("yesterday")
                || (time == Some("last") && matches!(next.next(), Some("night" | "week" | "month" | "year")))
        }
        _ => matches!(prev, "already" | "just" | "he" | "she" | "it" | "widely" | "well"),
    }
}

/// Words whose pronunciation depends on their role in the sentence.
/// `None` keeps the lexicon's reading when the context says nothing.
fn heteronym(word: &str, before: &[PlanWord], after: &[(String, Vec<Phone>)], lex: &Lexicon) -> Option<Vec<Phone>> {
    let prev = before.last().map_or("", |w| w.text.as_str());
    let next = after.first().map_or("", |(w, _)| w.as_str());
    let prior = before.iter().rev().nth(1).map_or("", |w| w.text.as_str());
    let verb_cue = VERB_CUES.contains(&prev)
        || (matches!(prev, "he" | "she" | "it") && (VERB_CUES.contains(&prior) || matches!(prior, "does" | "did")));
    let noun_cue = NOUN_CUES.contains(&prev);
    let say = |text: &str| crate::phone::parse_phones(text);
    if let Some(&(_, verb, noun)) = STRESS_PAIRS.iter().find(|p| p.0 == word) {
        let extra_verb = (word == "object" && next == "to")
            || (word == "present"
                && !noun_cue
                && matches!(next, "a" | "an" | "the" | "my" | "our" | "your" | "his" | "her" | "their" | "this" | "these"));
        let extra_noun = word == "produce"
            && matches!(prev, "fresh" | "local" | "organic" | "farm" | "seasonal" | "raw");
        return if verb_cue || extra_verb {
            say(verb)
        } else if noun_cue || extra_noun {
            say(noun)
        } else {
            None
        };
    }
    if ATE_PAIRS.contains(&word) && (verb_cue || noun_cue) {
        let mut phones = lex.get(word)?.to_vec();
        let last = phones.iter().rposition(|p| p.ph.is_vowel())?;
        phones[last] = if verb_cue { Phone::new(Ph::EY, 2) } else { Phone::new(Ph::AX, 0) };
        return Some(phones);
    }
    match word {
        "read" if past_read(before, after) => say("R EH1 D"),
        // Devoicing before /t/ in "I have to", "she has to", "supposed to".
        "have" if next == "to" => say("HH AE1 F"),
        "has" if next == "to" => say("HH AE1 S"),
        "supposed" if next == "to" => say("S AX0 P OW1 S"),
        // "used to go" - but "is used to cut"
        "used" if next == "to" && !matches!(prev, "is" | "are" | "was" | "were" | "be" | "been" | "being" | "it's") => say("Y UW1 S T"),
        "use" if noun_cue || matches!(prev, "make" | "makes" | "made" | "making") => say("Y UW1 S"),
        "use" if verb_cue => say("Y UW1 Z"),
        "close" if next == "to" || matches!(prev, "very" | "so" | "too" | "as" | "quite" | "a" | "how" | "that's") => say("K L OW1 S"),
        "close" if verb_cue || (!noun_cue && matches!(next, "the" | "your" | "my" | "his" | "her" | "their" | "our" | "this" | "that" | "these" | "those" | "it" | "them" | "up" | "down" | "out")) => say("K L OW1 Z"),
        "excuse" if (verb_cue && !noun_cue) || matches!(next, "me" | "us" | "him" | "her" | "them" | "yourself" | "myself") => say("IH0 K S K Y UW1 Z"),
        "tear" if matches!(prev, "a" | "one" | "single" | "shed" | "sheds" | "shedding" | "every" | "tiny" | "lone" | "first" | "last")
            && !matches!(next, "in" | "across" | "along" | "down" | "up" | "out" | "off" | "away" | "through" | "into") =>
        {
            say("T IH1 R")
        }
        "bow" if matches!(next, "and" | "tie" | "ties" | "string" | "strings" | "legged")
            || matches!(prev, "violin" | "cello" | "fiddle" | "hair" | "ribbon" | "silk" | "satin" | "red" | "pink" | "blue" | "pretty" | "long" | "cross" | "rain") =>
        {
            say("B OW1")
        }
        "minute" if matches!(prev, "very" | "so" | "extremely" | "incredibly" | "most")
            || matches!(next, "detail" | "details" | "amount" | "amounts" | "particle" | "particles" | "trace" | "traces" | "difference" | "differences" | "change" | "changes" | "quantity" | "quantities" | "fraction" | "fractions" | "scale" | "organism" | "organisms" | "crack" | "cracks" | "error" | "errors") =>
        {
            say("M AY0 N Y UW1 T")
        }
        "resume" if !verb_cue
            && matches!(prev, "my" | "your" | "his" | "her" | "their" | "our" | "a" | "the" | "this" | "that" | "updated" | "new" | "good" | "strong" | "submit" | "send" | "upload" | "attach" | "attached") =>
        {
            say("R EH1 Z AX M EY2")
        }
        "live" if noun_cue
            || matches!(prev, "am" | "is" | "are" | "was" | "were" | "be" | "we're" | "you're" | "they're" | "i'm" | "it's" | "he's" | "she's")
            || (matches!(prior, "am" | "is" | "are" | "was" | "were") && matches!(prev, "i" | "you" | "we" | "they" | "it" | "this" | "that"))
            || (matches!(prev, "go" | "goes" | "went" | "going") && matches!(next, "" | "now" | "at" | "today" | "tomorrow" | "yesterday"))
            || matches!(next, "music" | "show" | "shows" | "performance" | "broadcast" | "stream" | "audience" | "coverage" | "event" | "events" | "concert" | "television" | "wire" | "demo" | "band" | "feed" | "video" | "album") =>
        {
            say("L AY1 V")
        }
        "live" if verb_cue => say("L IH1 V"),
        "lives" if matches!(prev, "their" | "our" | "your" | "my" | "many" | "of" | "two" | "save" | "saved" | "saving" | "the" | "these" | "those" | "whose" | "both" | "all" | "own" | "lost" | "new" | "people's") => say("L AY1 V Z"),
        "wind" if verb_cue || (matches!(next, "up" | "down") && !noun_cue) => say("W AY1 N D"),
        "lead" if matches!(next, "pipe" | "pipes" | "paint" | "poisoning" | "bullet" | "bullets" | "pencil" | "pencils")
            || matches!(prev, "heavy" | "molten" | "toxic" | "solid" | "pure" | "melted" | "pencil") =>
        {
            say("L EH1 D")
        }
        _ => None,
    }
}

/// Splits one whitespace-delimited token into pronounceable words.
fn expand_token(tok: &str, lex: &Lexicon, out: &mut Vec<(String, Vec<Phone>)>) {
    if tok.contains('\'') {
        if let Some(p) = lex.get(tok) {
            out.push((tok.to_string(), p.to_vec()));
            return;
        }
    }
    if tok == "cannot" {
        out.push(("can".to_string(), lex.pronounce("can")));
        out.push(("not".to_string(), lex.pronounce("not")));
        return;
    }
    for piece in tok.split(|c: char| !is_tok_char(c)) {
        let piece = piece.trim_matches('\'');
        if piece.is_empty() {
            continue;
        }
        if !piece.contains('\'') {
            out.push((piece.to_string(), lex.pronounce(piece)));
        } else if let Some(p) = pronounce_apostrophe(piece, lex) {
            out.push((piece.to_string(), p));
        } else {
            for part in piece.split('\'') {
                if !part.is_empty() {
                    out.push((part.to_string(), lex.pronounce(part)));
                }
            }
        }
    }
}

/// Minor prosodic phrase break inserted inside long comma-less clauses (>= 13 words).
pub(crate) const MINOR_BREAK: char = '·';

/// Syntactic boundary words where a speaker naturally takes a subtle phrase break inside
/// a long comma-less clause.
const MINOR_BREAK_TIER1: [&str; 25] = [
    "that", "which", "who", "where", "when", "while", "because", "although", "though",
    "unless", "until", "before", "after", "since", "than", "whether", "with", "without",
    "between", "behind", "beside", "through", "across", "toward", "towards",
];
const MINOR_BREAK_TIER2: [&str; 3] = ["and", "but", "or"];

/// Splits an overly long comma-less clause (>= 13 words) at the cleanest syntactic boundary
/// near its middle so declination resets naturally instead of running out of pitch range.
fn split_long_clause(
    mut words: Vec<PlanWord>,
    punc: char,
    is_question: bool,
    is_yes_no_question: bool,
    is_exclaim: bool,
    out: &mut Vec<Clause>,
) {
    let min_words = crate::tune("long_phrase_min", 13.0).round() as usize;
    if min_words > 0 && words.len() >= min_words {
        let n = words.len();
        let mid = n as f64 * 0.5;
        let pick = |candidates: &[&str], min_left: usize, min_right: usize| -> Option<usize> {
            (min_left..=n.saturating_sub(min_right))
                .filter(|&i| candidates.contains(&words[i].text.as_str()))
                .min_by(|&a, &b| {
                    (a as f64 - mid)
                        .abs()
                        .partial_cmp(&(b as f64 - mid).abs())
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
        };
        if let Some(split_at) = pick(&MINOR_BREAK_TIER1, 4, 4).or_else(|| pick(&MINOR_BREAK_TIER2, 5, 4)) {
            let right = words.split_off(split_at);
            if let Some(last) = words.last_mut() {
                last.is_clause_final = true;
            }
            out.push(Clause {
                words,
                punc: MINOR_BREAK,
                is_question: false,
                is_yes_no_question: false,
                is_exclaim: false,
            });
            split_long_clause(right, punc, is_question, is_yes_no_question, is_exclaim, out);
            return;
        }
    }
    out.push(Clause {
        words,
        punc,
        is_question,
        is_yes_no_question,
        is_exclaim,
    });
}

/// Tokenizes text into a clause-aware word & phoneme plan.
pub fn build_plan(raw_text: &str, lex: &Lexicon) -> Plan {
    let normalized = normalize(raw_text, lex);
    if normalized.is_empty() {
        return Plan::default();
    }

    // Split into prosodic clauses, keeping the punctuation that closed each one.
    let mut raw_clauses: Vec<(String, char)> = Vec::new();
    {
        let mut body = String::new();
        let mut punc: Option<char> = None;
        for c in normalized.chars() {
            if is_punct(c) {
                if body.is_empty() && punc.is_none() {
                    continue; // leading punctuation
                }
                // In "Really...?" and "You did!?" the question mark
                // carries the intonation, regardless of character order.
                if punc.is_none() || c == '?' || (c == '!' && punc != Some('?')) {
                    punc = Some(c);
                }
            } else {
                if let Some(p) = punc.take() {
                    raw_clauses.push((std::mem::take(&mut body), p));
                }
                body.push(c);
            }
        }
        if !body.is_empty() {
            raw_clauses.push((body, punc.unwrap_or('.')));
        }
    }

    let mut clauses = Vec::new();
    let mut ipa_parts: Vec<String> = Vec::new();

    for (body, punc) in raw_clauses {
        let lowered = body.to_lowercase().replace(['\u{2018}', '\u{2019}'], "'");
        let mut expanded: Vec<(String, Vec<Phone>)> = Vec::new();
        for raw_tok in lowered.split_whitespace() {
            let tok = raw_tok.trim_matches(|c: char| !is_tok_char(c));
            if !tok.is_empty() {
                expand_token(tok, lex, &mut expanded);
            }
        }
        if expanded.is_empty() {
            continue;
        }

        // Wh-questions ("Where did you go?", "At what time?") and choice questions ("tea or coffee?")
        // fall at the end; yes/no questions, negative questions ("Isn't that interesting?"), tag
        // questions (", isn't it?") and short echo questions ("Really?", "What?") rise.
        let follows_comma = clauses.last().is_some_and(|c: &Clause| c.punc == ',');
        let is_yes_no = punc == '?'
            && (expanded.len() == 1 || !expanded.iter().take(3).any(|(w, _)| is_wh_word(w)))
            && !expanded
                .iter()
                .enumerate()
                .any(|(i, (w, _))| (i > 0 || follows_comma) && i + 1 < expanded.len() && w == "or");
        let count = expanded.len();
        let mut words = Vec::with_capacity(count);

        for wi in 0..count {
            let w = expanded[wi].0.as_str();
            let mut phones = expanded[wi].1.clone();
            if phones.is_empty() {
                continue;
            }

            let prev = (wi > 0).then(|| expanded[wi - 1].0.as_str());
            let next_word = (wi + 1 < count).then(|| expanded[wi + 1].0.as_str());
            // "to record" / "the record", "have read", "used to"
            if !lex.is_user_word(w) {
                if let Some(p) = heteronym(w, &words, &expanded[wi + 1..], lex) {
                    phones = p;
                }
            }

            // Connected-speech weak forms for function words that are not clause-final.
            // "You can open a can of soup": only the auxiliary reduces to /kən/.
            let is_container = w == "can" && matches!(prev, Some("a" | "the" | "another"));
            // Clause-final or coordinated "a" ("Plan A.", "Option A, B, or C.", "Plan A or Plan B")
            // is the letter A (/eɪ/), not the weak indefinite article /ə/.
            let is_letter_a = w == "a"
                && !lex.is_user_word(w)
                && (next_word.is_none() || matches!(next_word, Some("and" | "or")));
            if is_letter_a {
                phones = vec![Phone::new(Ph::EY, 1)];
            } else if next_word.is_some() && !is_container {
                let next_starts_vowel = expanded[wi + 1].1.first().is_some_and(|p| p.ph.is_vowel());
                // Use the dictionary vowel after a pause or an r-coloured
                // vowel so "hour or two" doesn't run two /ɚ/ sounds together.
                let full_or = w == "or" && words.last().and_then(|w| w.phones.last()).is_none_or(|p| p.ph == Ph::ER);
                if !lex.is_user_word(w) && !full_or {
                    if let Some(weak) = weak_form(w, next_starts_vowel, wi == 0) {
                        phones = weak;
                    }
                }
            }

            let has_earlier_content = words.iter().any(|x: &PlanWord| x.weight == Weight::Content);
            let weight = if is_letter_a || is_container {
                Weight::Content
            } else {
                word_weight(w, wi, count, next_word, punc == '?', has_earlier_content)
            };
            let is_func = weight == Weight::Weak;
            if is_func {
                for p in phones.iter_mut() {
                    if p.stress == 1 {
                        p.stress = 0;
                    }
                }
            }

            let ipa: String = phones.iter().map(|p| p.ph.ipa()).collect();
            ipa_parts.push(ipa.clone());
            words.push(PlanWord {
                text: w.to_string(),
                phones,
                ipa,
                is_content: !is_func,
                weight,
                is_clause_final: wi == count - 1,
            });
        }

        if !words.is_empty() {
            split_long_clause(
                words,
                punc,
                punc == '?',
                is_yes_no,
                punc == '!',
                &mut clauses,
            );
        }
    }

    Plan {
        normalized,
        clauses,
        ipa: format!("/{}/", ipa_parts.join(" ")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arpabet(text: &str) -> String {
        build_plan(text, &Lexicon::new()).arpabet()
    }

    #[test]
    fn words_that_depend_on_their_role() {
        assert_eq!(arpabet("to record a record"), "T AX0 | R IH0 K AO1 R D | AX0 | R EH1 K ER0 D");
        assert_eq!(arpabet("they present the present"), "DH EY0 | P R IY0 Z EH1 N T | DH AX0 | P R EH1 Z AX0 N T");
        assert!(arpabet("I have read it").contains("R EH1 D"));
        assert!(arpabet("I will read it").contains("R IY1 D"));
        assert!(arpabet("we used to go").contains("Y UW1 S T"));
        assert!(arpabet("it is used to cut").contains("Y UW1 Z D"));
        assert!(arpabet("the use of it").contains("Y UW1 S"));
        assert!(arpabet("to use it").contains("Y UW1 Z"));
        assert!(arpabet("close to home").contains("K L OW1 S"));
        assert!(arpabet("please close it").contains("K L OW1 Z"));
        assert!(arpabet("Close the door, it is very close.").starts_with("K L OW1 Z | DH AX0 | D AO1 R"));
        assert!(arpabet("Close the door, it is very close.").ends_with("V EH1 R IY0 | K L OW1 S"));
        assert!(arpabet("Excuse me").starts_with("IH0 K S K Y UW1 Z"));
        assert!(arpabet("an excuse").ends_with("IH0 K S K Y UW1 S"));
        assert!(arpabet("A tear rolled down as she began to tear the paper.").starts_with("AX0 | T IH1 R"));
        assert!(arpabet("A tear rolled down as she began to tear the paper.").contains("T AX0 | T EH1 R"));
        assert!(arpabet("He took a bow with a bow and arrow.").contains("T UH1 K | AX0 | B AW1"));
        assert!(arpabet("He took a bow with a bow and arrow.").contains("B OW1 | AX0 N D"));
        assert!(arpabet("Wait a minute for the minute details.").contains("AX0 | M IH1 N AX0 T"));
        assert!(arpabet("Wait a minute for the minute details.").contains("M AY0 N Y UW1 T | D IH0 T EY1 L Z"));
        assert!(arpabet("Please resume reading my resume.").contains("P L IY1 Z | R IH0 Z UW1 M"));
        assert!(arpabet("Please resume reading my resume.").ends_with("M AY0 | R EH1 Z AX0 M EY2"));
        assert!(arpabet("OpenAI and PostgreSQL").contains("OW1 P AX0 N | EY1 | AY1"));
        assert!(arpabet("OpenAI and PostgreSQL").contains("P OW1 S T G R EH2 S K Y UW2 EH1 L"));
        assert!(arpabet("a live show").contains("L AY1 V"));
        assert!(arpabet("we live here").contains("L IH1 V"));
        assert!(arpabet("to separate them").ends_with("EY2 T | DH EH1 M"), "{}", arpabet("to separate them"));
        assert!(arpabet("a separate room").contains("AX0 T | R UW1 M"), "{}", arpabet("a separate room"));
        assert!(arpabet("heavy lead").ends_with("L EH1 D"), "{}", arpabet("heavy lead"));
        assert!(arpabet("fresh produce").ends_with("P R OW1 D UW0 S"), "{}", arpabet("fresh produce"));
        assert!(arpabet("object to it").starts_with("AX0 B JH EH1 K T"), "{}", arpabet("object to it"));
        assert!(arpabet("present a gift").starts_with("P R IY0 Z EH1 N T"), "{}", arpabet("present a gift"));
        assert!(arpabet("I just read it").contains("R EH1 D"), "{}", arpabet("I just read it"));
        assert!(arpabet("PyTorch Kubernetes SQLite").contains("P AY1 T AO2 R CH"));
    }

    #[test]
    fn verb_groups_and_broadcasts() {
        for text in [
            "Have you read it?", "Have they ever read it?", "Has anyone read this?",
            "I read it yesterday.", "We read this last night.", "She has never read it.",
            "You read my mind!",
        ] {
            assert!(arpabet(text).contains("R EH1 D"), "{text}");
        }
        for text in [
            "Can she read?", "Did he read it yesterday?", "Did she just read it?",
            "I'll just read it.", "I read the last page first.",
            "Can you read my mind?", "You read my mind every day.",
        ] {
            assert!(arpabet(text).contains("R IY1 D"), "{text}");
        }
        for text in ["We're live!", "Is it live?", "Are we live?", "They go live tomorrow."] {
            assert!(arpabet(text).contains("L AY1 V"), "{text}");
        }
        assert!(arpabet("Do you live here?").contains("L IH1 V"));
        assert!(arpabet("Go live your life.").contains("L IH1 V"));
        assert!(arpabet("Can she wind it up?").contains("W AY1 N D"));
        let mut lex = Lexicon::new();
        lex.add_word("live", "L IH1 V").unwrap();
        assert!(build_plan("We're live!", &lex).arpabet().ends_with("L IH1 V"));
    }

    #[test]
    fn conversational_auxiliaries() {
        assert!(arpabet("I have to go.").contains("HH AE0 F | T AX0"));
        assert!(arpabet("She has to go.").contains("HH AE0 S | T AX0"));
        assert!(arpabet("You're supposed to know.").contains("S AX0 P OW1 S | T AX0"));
        assert!(arpabet("I have time.").contains("HH AE0 V"));
        assert!(arpabet("She has time.").contains("HH AE0 Z"));
        assert!(arpabet("I could've done it.").contains("K UH0 D AX0 V"));
        assert!(arpabet("I could've.").ends_with("K UH1 D AX0 V"));
        assert!(arpabet("That'll do.").starts_with("DH AE0 T AX0 L"));
    }

    #[test]
    fn adjective_stems_keep_their_sounds() {
        assert_eq!(arpabet("amateurish"), "AE1 M AX0 T ER2 IH0 SH");
        assert_eq!(arpabet("sinews"), "S IH1 N Y UW0 Z");
        assert_eq!(arpabet("sinewy"), "S IH1 N Y UW0 IY0");
        assert_eq!(arpabet("sinuous"), "S IH1 N Y UW0 AX0 S");
        assert_eq!(arpabet("springy"), "S P R IH1 NG IY0");
        assert_eq!(arpabet("tangier"), "T AE1 NG IY0 ER0");
        assert_eq!(arpabet("clinginess"), "K L IH1 NG IY0 N AX0 S");
        // A blanket -ngy spelling rule would break these.
        assert_eq!(arpabet("stingy"), "S T IH1 N JH IY0");
        assert_eq!(arpabet("spongy"), "S P AH1 N JH IY0");
    }

    #[test]
    fn casual_words_and_drawn_out_spellings() {
        // greetings and talk that the dictionary lacks
        assert_eq!(arpabet("hiya"), "HH AY1 Y AX0");
        assert_eq!(arpabet("mmhmm"), arpabet("mhm"));
        assert_eq!(arpabet("mmhm"), arpabet("mhm"));
        assert_eq!(arpabet("lemme see"), "L EH1 M IY0 | S IY1");
        assert_eq!(arpabet("kinda nice"), "K AY1 N D AX0 | N AY1 S");
        assert_eq!(arpabet("G'day mate"), "G AX0 D EY1 | M EY1 T");
        assert_eq!(arpabet("let's get outta here"), "L EH1 T S | G EH1 T | AW1 T AX0 | HH IH1 R");
        assert!(arpabet("c'mon y'know").starts_with("K AX0 M AA1 N | Y AX0 N OW1"), "{}", arpabet("c'mon y'know"));
        // a letter drawn out in writing is the same word
        for (drawn, word) in [("sooo", "so"), ("yeahhh", "yeah"), ("goood", "good"), ("pleeease", "please"), ("okayyy", "okay"), ("lolll", "lol")] {
            assert_eq!(arpabet(drawn), arpabet(word), "{drawn}");
        }
        // ... but "www" is still three letters
        assert_eq!(arpabet("www").matches("D AH").count(), 3);
        // "see ya": the accent goes to "see", as with "see you"
        let lex = Lexicon::new();
        let plan = build_plan("See ya.", &lex);
        let words = &plan.clauses[0].words;
        assert_eq!(words[1].text, "ya");
        assert!(words[0].weight == Weight::Content && words[1].weight != Weight::Content);
    }

    #[test]
    fn clauses_and_questions() {
        let lex = Lexicon::new();
        let plan = build_plan("Hello there, how are you? Fine!", &lex);
        let puncs: Vec<char> = plan.clauses.iter().map(|c| c.punc).collect();
        assert_eq!(puncs, vec![',', '?', '!']);
        assert!(plan.clauses[1].is_question && !plan.clauses[1].is_yes_no_question);
        assert!(build_plan("Can you hear me?", &lex).clauses[0].is_yes_no_question);
        assert!(build_plan("Isn't that interesting?", &lex).clauses[0].is_yes_no_question);
        assert!(build_plan("It is cold, isn't it?", &lex).clauses[1].is_yes_no_question);
        assert!(build_plan("Really?", &lex).clauses[0].is_yes_no_question);
        let echo = build_plan("What? What did you say?", &lex);
        assert!(echo.clauses[0].is_yes_no_question);
        assert!(!echo.clauses[1].is_yes_no_question);
        assert!(!build_plan("At what time does it start?", &lex).clauses[0].is_yes_no_question);
        assert!(!build_plan("Do you want tea or coffee?", &lex).clauses[0].is_yes_no_question);
        for text in ["Would you prefer tea, juice, or coffee?", "Will you walk, or should I call a cab?"] {
            let plan = build_plan(text, &lex);
            let end = plan.clauses.last().unwrap();
            assert!(end.is_question && !end.is_yes_no_question, "{text}");
        }
        for text in ["You did!?", "Really...?", "You did?!", "You came, didn't you?"] {
            let plan = build_plan(text, &lex);
            assert!(plan.clauses.last().unwrap().is_yes_no_question, "{text}");
        }
        let pause = build_plan("Wait... I remember.", &lex);
        assert_eq!(pause.clauses[0].punc, '…');
        assert!(pause.clauses[0].is_continuation());
        assert!(build_plan("...", &lex).is_empty());

        // Long comma-less clauses split at a natural syntactic boundary; shorter ones stay whole.
        let short = build_plan("The two men shook hands before walking out the door.", &lex);
        assert_eq!(short.clauses.len(), 1);
        let long = build_plan(
            "The woman who lives next door told me that her garden has never looked better than it does this spring.",
            &lex,
        );
        assert!(long.clauses.len() >= 2);
        assert_eq!(long.clauses[0].punc, MINOR_BREAK);
        assert_eq!(long.clauses.last().unwrap().punc, '.');
    }

    #[test]
    fn weak_forms_and_destressing() {
        assert_eq!(arpabet("the apple"), "DH IY0 | AE1 P AX0 L");
        assert_eq!(arpabet("cats and dogs"), "K AE1 T S | AX0 N D | D AO1 G Z");
        assert_eq!(arpabet("go to bed"), "G OW1 | T AX0 | B EH1 D");
        assert_eq!(arpabet("go to it"), "G OW1 | T UW0 | IH1 T");
        // ... but not before a pause, where the full form is used
        assert_eq!(arpabet("what for"), "W AA1 T | F AO0 R");
        assert_eq!(arpabet("the dog"), "DH AX0 | D AO1 G");
        // clause-final function words keep their stress
        assert_eq!(arpabet("what is it"), "W AA1 T | IH0 Z | IH1 T");
    }

    #[test]
    fn or_keeps_a_distinct_vowel_after_a_pause_or_r_coloured_vowel() {
        assert_eq!(arpabet("hour or two"), "AW1 ER0 | AO0 R | T UW1");
        assert!(arpabet("Or should we?").starts_with("AO0 R |"));
        assert!(arpabet("Tea, or coffee?").contains("| AO0 R |"));
        assert!(arpabet("Tea or coffee?").contains("| ER0 |"));

        let mut lex = Lexicon::new();
        lex.add_word("or", "OW0 R").unwrap();
        lex.add_word("sinew", "S AY1 N UW").unwrap();
        assert_eq!(build_plan("sinew or two", &lex).arpabet(), "S AY1 N UW0 | OW0 R | T UW1");
        assert!(build_plan("hour or two", &lex).arpabet().contains("| OW0 R |"));
    }

    #[test]
    fn little_words_carry_little_weight() {
        let lex = Lexicon::new();
        let weights = |text: &str| -> Vec<(String, Weight)> {
            build_plan(text, &lex).clauses.iter().flat_map(|c| c.words.iter()).map(|w| (w.text.clone(), w.weight)).collect()
        };
        let of = |text: &str, word: &str| weights(text).into_iter().find(|(w, _)| w == word).unwrap().1;
        // pronouns, auxiliaries and their contractions are rushed like "the" and "of"
        for word in ["he", "would", "have", "the"] {
            assert_eq!(of("He would have seen the dog.", word), Weight::Weak, "{word}");
        }
        assert_eq!(of("I'll go there.", "i'll"), Weight::Weak);
        assert_eq!(arpabet("he would go"), "HH IY0 | W UH0 D | G OW1");
        // ... but not negatives, and not the words that carry the meaning
        assert_eq!(of("He would not have seen the dog.", "not"), Weight::Content);
        assert_eq!(of("He would have seen the dog.", "seen"), Weight::Content);
        // longer prepositions and conjunctions keep their stress and lose their accent
        assert_eq!(of("We walked about the town because it rained.", "about"), Weight::Light);
        assert_eq!(of("We walked about the town because it rained.", "because"), Weight::Light);
        assert!(arpabet("about the town").starts_with("AX0 B AW1 T"));
        // a question word opens a question with an accent and joins clauses without one
        assert_eq!(of("Where did you go?", "where"), Weight::Content);
        assert_eq!(of("This is the town where it rained.", "where"), Weight::Light);
        assert_eq!(of("There is a dog over there.", "there"), Weight::Light);
        // before a pause every word is said in full, but a pronoun leaves the accent to the verb
        assert_eq!(of("I saw him.", "him"), Weight::Light);
        assert_eq!(arpabet("I saw him"), "AY0 | S AO1 | HH IH1 M");
        assert_eq!(of("What is it for?", "for"), Weight::Content);
        assert_eq!(of("Yes, I can.", "can"), Weight::Content);
        assert_eq!(of("It is.", "is"), Weight::Content);
    }

    #[test]
    fn contractions_and_clitics() {
        assert_eq!(arpabet("don't"), "D OW1 N T");
        assert_eq!(arpabet("we'd"), "W IY1 D");
        assert_eq!(arpabet("it'll"), "IH1 T AX0 L");
        assert_eq!(arpabet("the dog's"), "DH AX0 | D AO1 G Z");
        assert_eq!(arpabet("voice's"), "V OY1 S IH0 Z");
    }

    #[test]
    fn conversations_preserve_stress_and_contracted_readings() {
        let mut lex = Lexicon::new();
        for text in ["He's read it.", "She's read to each night.", "Could've read it.", "Who’s read this?"] {
            assert!(build_plan(text, &lex).arpabet().contains("R EH1 D"), "{text}");
        }
        assert!(arpabet("I'd read it tomorrow.").contains("R IY1 D"));
        assert_eq!(
            arpabet("You can open a can of soup."),
            "Y UW0 | K AX0 N | OW1 P AX0 N | AX0 | K AE1 N | AX0 V | S UW1 P"
        );
        assert!(arpabet("What's goin’ on?").starts_with("W AH1 T S | G OW1 IH0 N"));
        assert!(arpabet("How are you doin'?").ends_with("D UW1 IH0 N"));
        assert!(arpabet("Who's singin'?").starts_with("HH UW1 Z | S IH1 NG IH0 N"));
        assert!(arpabet("I know who's here.").contains("HH UW0 Z"));
        lex.add_word("read", "R IY1 D").unwrap();
        lex.add_word("goin'", "G OY1 N").unwrap();
        assert!(build_plan("He's read it.", &lex).arpabet().contains("R IY1 D"));
        assert_eq!(build_plan("Goin'", &lex).arpabet(), "G OY1 N");
    }

    #[test]
    fn spelling_and_morphology() {
        // vowel-less tokens no dictionary knows are read letter by letter
        assert_eq!(arpabet("zq"), "Z IY2 K Y UW1");
        assert_eq!(arpabet("plan a"), "P L AE1 N | EY1");
        assert_eq!(arpabet("option a or b"), "AA1 P SH AX0 N | EY1 | ER0 | B IY1");
        assert_eq!(arpabet("plan b"), "P L AE1 N | B IY1");
        assert_eq!(arpabet("voices"), "V OY1 S IH0 Z");
        assert_eq!(arpabet("jumped"), "JH AH1 M P T");
    }
}
