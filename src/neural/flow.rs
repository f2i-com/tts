//! Long-form residual predictors, trained by tools/fit_neural_flow.py.
//! Reuse the last hidden layer of each variance predictor. One duration
//! and two glide pairs share the same layout, with the bias in the last column.
use super::{Ph, TokMeta};

const DIM: usize = 192;
const ROW: usize = (DIM + 1) * 4;
const DATA: &[u8; 4 + 5 * ROW] = include_bytes!("flow.bin");

/// Match the encoder and predictors, independent of the decoder and SFX bank.
/// Other TTSN models can have the same width but different hidden features.
pub(super) fn matches(version: u32, dim: usize, encoded: &[u8]) -> bool {
    version == 4
        && dim == DIM
        && encoded
            .iter()
            .fold(0u32, |c, &b| c.rotate_left(5) ^ b as u32)
            .to_le_bytes()
            == DATA[..4]
}

pub(super) fn strength(enabled: bool, tokens: &[TokMeta]) -> f32 {
    if !enabled {
        return 0.0;
    }
    #[cfg(feature = "dev-hooks")]
    if std::env::var_os("VS_BASE_PROSODY").is_some() {
        return 0.0;
    }
    let words = tokens.iter().filter(|t| t.feats[4] != 0).count();
    (words.saturating_sub(7) as f32 * 0.2).min(1.0)
}

#[derive(Clone, Copy)]
pub(super) enum Head {
    Duration,
    Pitch,
    Energy,
}

impl Head {
    pub(super) fn adapt(self, strength: f32, tokens: &[TokMeta], hidden: &[f32], out: &mut [f32]) {
        if strength == 0.0 {
            return;
        }
        // The last pitch channel predicts voicing and must be left alone.
        let (first, channels, limit) = match self {
            Self::Duration => (0, 1, 0.18),
            Self::Pitch => (1, 3, 0.38),
            Self::Energy => (3, 2, 0.23),
        };
        let rows = DATA[4 + first * ROW..].chunks_exact(ROW);
        for (i, row) in rows.take(channels.min(2)).enumerate() {
            let mut coeff = [0.0; DIM + 1];
            for (w, bytes) in coeff.iter_mut().zip(row.chunks_exact(4)) {
                *w = f32::from_le_bytes(bytes.try_into().unwrap());
            }
            for ((t, x), y) in tokens
                .iter()
                .zip(hidden.chunks_exact(DIM))
                .zip(out.chunks_exact_mut(channels))
            {
                if t.ph != Ph::SIL {
                    let delta = x.iter().zip(&coeff).fold(coeff[DIM], |s, (a, b)| s + a * b);
                    y[i] += strength * delta.clamp(-limit, limit);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{neural::prosody, plan::build_plan, Lexicon};

    #[test]
    fn adapt_only_the_matching_model() {
        let path = std::path::Path::new("overlays/neural.ttsn");
        if !path.is_file() {
            return;
        }
        let mut bytes = std::fs::read(path).unwrap();
        let load = |data: &[u8]| {
            super::super::NeuralVoice::from_bytes(data)
                .unwrap()
                .long_form
        };
        assert!(load(&bytes));
        // Change a mantissa bit in the first embedding, keeping the layout.
        bytes[88 + 9] ^= 1;
        assert!(!load(&bytes));
    }

    #[test]
    fn long_form_leaves_short_replies_pauses_and_voicing_alone() {
        let lex = Lexicon::new();
        for (count, expected) in [(7, 0.0), (9, 0.4), (12, 1.0), (18, 1.0)] {
            let groups = prosody::chunks(&build_plan(&"red ".repeat(count), &lex));
            let tokens = &groups[0];
            assert_eq!(strength(false, tokens), 0.0);
            let mix = strength(true, tokens);
            assert_eq!(mix, expected);
            let hidden = vec![1.0; tokens.len() * DIM];
            for (head, channels, limit) in [
                (Head::Duration, 1, 0.18),
                (Head::Pitch, 3, 0.38),
                (Head::Energy, 2, 0.23),
            ] {
                let mut y = vec![0.0; tokens.len() * channels];
                head.adapt(mix, tokens, &hidden, &mut y);
                assert_eq!(y.iter().any(|&v| v != 0.0), expected > 0.0);
                for (token, row) in tokens.iter().zip(y.chunks_exact(channels)) {
                    assert!(row.iter().all(|v| v.abs() <= limit));
                    if token.ph == Ph::SIL {
                        assert!(row.iter().all(|&v| v == 0.0));
                    }
                    if channels == 3 {
                        assert_eq!(row[2], 0.0);
                    }
                }
            }
        }
    }
}
