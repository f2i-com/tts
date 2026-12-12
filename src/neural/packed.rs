//! Compact TTSN stores each matrix's integer codes and each sound's Mel deltas
//! as a separate rANS stream. Decode directly to the inference buffer on
//! load. See tools/pack_neural.py for the matching encoder.

use super::Reader;

const SLOTS: usize = 4096;
const INITIAL: u32 = 1 << 16;

// In v4 only large scale-index arrays justify a separate rANS table.
// Also used in tools/pack_neural.py.
const SCALE_THRESHOLD: usize = 4096;

impl Reader<'_> {
    pub(super) fn scale_indices(&mut self, count: usize) -> Result<Vec<u8>, String> {
        if self.version >= 4 && count >= SCALE_THRESHOLD {
            self.decode(count, 256)
        } else {
            Ok(self.take(count)?.to_vec())
        }
    }

    pub(super) fn sound_mel(&mut self, frames: usize, width: usize) -> Result<Vec<u8>, String> {
        let mut mel = self.decode(frames * width, 64)?;
        if self.version == 3 {
            for i in width..mel.len() {
                mel[i] = (mel[i] + mel[i - width]) & 63;
            }
        } else {
            // v4 predicts each six-bit value from adjacent time and frequency
            // bins. Clamp the planar estimate to avoid overshooting an edge.
            for start in (0..mel.len()).step_by(width) {
                let (done, rest) = mel.split_at_mut(start);
                let (mut left, mut diagonal) = (0u8, 0u8);
                for (column, sample) in rest[..width].iter_mut().enumerate() {
                    let above = if start == 0 {
                        0
                    } else {
                        done[start - width + column]
                    };
                    let predicted = (left + above)
                        .saturating_sub(diagonal)
                        .clamp(left.min(above), left.max(above));
                    *sample = (*sample + predicted) & 63;
                    left = *sample;
                    diagonal = above;
                }
            }
        }
        Ok(mel)
    }

    pub(super) fn decode(&mut self, len: usize, alphabet: usize) -> Result<Vec<u8>, String> {
        // One lookup returns the symbol, frequency minus one and slot within
        // the symbol. Packing these together keeps the table at 16 KiB.
        let mut table = [0u32; SLOTS];
        let mut start = 0;
        for symbol in 0..alphabet {
            // v3 uses little-endian u16. In v4 the 0..4096 frequencies
            // fit in one or two bytes of unsigned LEB128.
            let first = self.u8()? as usize;
            let freq = if self.version < 4 {
                first | ((self.u8()? as usize) << 8)
            } else if first < 128 {
                first
            } else {
                let high = self.u8()? as usize;
                if high == 0 {
                    return Err("noncanonical TTSN frequency".into());
                }
                (first & 127) | (high << 7)
            };
            let end = start + freq;
            if end > SLOTS {
                return Err("invalid TTSN frequency table".into());
            }
            for (offset, slot) in table[start..end].iter_mut().enumerate() {
                *slot = (offset as u32) << 20 | ((freq - 1) as u32) << 8 | symbol as u32;
            }
            start = end;
        }
        if start != SLOTS {
            return Err("incomplete TTSN frequency table".into());
        }
        let mut states = [self.u32()?, self.u32()?, self.u32()?, self.u32()?];
        if states.iter().any(|&s| s < INITIAL) {
            return Err("invalid TTSN coder state".into());
        }
        let mut out = vec![0; len];
        let input = &self.data[self.pos..];
        let mut pos = 0;
        for (i, byte) in out.iter_mut().enumerate() {
            let state = &mut states[i & 3];
            let entry = table[*state as usize & (SLOTS - 1)];
            *byte = entry as u8;
            let freq = 1 + ((entry >> 8) & 0xfff);
            *state = (*state >> 12) * freq + (entry >> 20);
            if *state < INITIAL {
                let word = input
                    .get(pos..pos + 2)
                    .ok_or("truncated TTSN code stream")?;
                *state = (*state << 16) | u16::from_le_bytes([word[0], word[1]]) as u32;
                pos += 2;
            }
        }
        if states != [INITIAL; 4] {
            return Err("corrupt TTSN code stream".into());
        }
        self.pos += pos;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_sound_predictors_recover_the_same_six_bit_mels() {
        // Streams made with tools/pack_neural.py. Include the first row
        // and column, both clipping directions and a wrap through zero.
        let expected = [63, 3, 45, 1, 1, 49, 17, 33, 27, 62, 4, 10, 7, 52, 32, 28];
        let check = |version, residuals: [u8; 16], stream: &[u8]| {
            let mut counts = [0u8; 64];
            for value in residuals {
                counts[value as usize] += 1;
            }
            let mut data = Vec::new();
            for count in counts {
                // Each occurrence gets 256 slots.
                if version == 3 {
                    data.extend_from_slice(&[0, count]);
                } else if count == 0 {
                    data.push(0);
                } else {
                    data.extend_from_slice(&[128, 2 * count]);
                }
            }
            data.extend_from_slice(stream);
            let mut reader = Reader::new(&data);
            reader.version = version;
            assert_eq!(reader.sound_mel(4, 4).unwrap(), expected);
            assert_eq!(reader.pos, data.len());
            let mut short = Reader::new(&data[..data.len() - 1]);
            short.version = version;
            assert!(short.sound_mel(4, 4).is_err());
        };
        check(
            3,
            [63, 3, 45, 1, 2, 46, 36, 32, 26, 13, 51, 41, 44, 54, 28, 18],
            &[
                10, 15, 1, 0, 14, 2, 1, 0, 6, 11, 1, 0, 4, 0, 1, 0, 0, 81, 0, 60, 0, 216, 0, 151,
            ],
        );
        check(
            4,
            [63, 4, 42, 20, 2, 48, 32, 32, 26, 13, 38, 54, 44, 10, 28, 60],
            &[
                11, 15, 1, 0, 2, 1, 1, 0, 0, 138, 52, 128, 0, 132, 118, 128, 0, 80, 0, 60,
            ],
        );
    }

    #[test]
    fn only_large_v4_scale_streams_use_rans() {
        let raw = vec![47; SCALE_THRESHOLD];
        let mut reader = Reader::new(&raw);
        reader.version = 3;
        assert_eq!(reader.scale_indices(raw.len()).unwrap(), raw);
        let mut reader = Reader::new(&raw);
        reader.version = 4;
        assert_eq!(
            reader.scale_indices(raw.len() - 1).unwrap(),
            raw[..raw.len() - 1]
        );

        // One symbol uses every slot, leaving all four states unchanged.
        let mut packed = vec![0; 257];
        packed[47..49].copy_from_slice(&[128, 32]);
        packed.extend_from_slice(&INITIAL.to_le_bytes().repeat(4));
        let mut reader = Reader::new(&packed);
        reader.version = 4;
        assert_eq!(reader.scale_indices(SCALE_THRESHOLD).unwrap(), raw);
        assert_eq!(reader.pos, packed.len());
        let mut short = Reader::new(&packed[..packed.len() - 1]);
        short.version = 4;
        assert!(short.scale_indices(SCALE_THRESHOLD).is_err());
    }

    #[test]
    fn v4_mixed_frequency_widths_and_errors() {
        // pack_neural.encode(bytes([0, 1, 1] + [2] * 30), 3)
        let mut data = [
            125, 249, 1, 138, 29, 79, 112, 71, 0, 4, 145, 32, 0, 4, 145, 32, 0, 106, 46, 2, 0,
        ];
        let decode = |input: &[u8]| {
            let mut reader = Reader::new(input);
            reader.version = 4;
            reader.decode(33, 3)
        };
        let mut expected = [2; 33];
        expected[..3].copy_from_slice(&[0, 1, 1]);
        assert_eq!(decode(&data).unwrap(), expected);
        for end in 0..data.len() {
            assert!(decode(&data[..end]).is_err());
        }
        for invalid in [0, 2, 128] {
            data[2] = invalid;
            assert!(decode(&data).is_err());
        }
    }

    #[test]
    fn interleaved_stream_round_trip_and_errors() {
        // v3 stream for bytes([0,1,2,3,2,3,0,0,1,1,3,2] * 4).
        let mut data = [
            0, 4, 0, 4, 0, 4, 0, 4, 0x61, 0x60, 8, 1, 0x75, 0x74, 13, 1, 0xcb, 0xc8, 2, 1, 0x8e,
            0x8c, 3, 1, 0, 0x84, 0, 0xd4, 0, 0x2c, 0, 0x38,
        ];
        let mut reader = Reader::new(&data);
        assert_eq!(
            reader.decode(48, 4).unwrap(),
            [0, 1, 2, 3, 2, 3, 0, 0, 1, 1, 3, 2].repeat(4)
        );
        assert_eq!(reader.pos, data.len());
        for end in 0..data.len() {
            assert!(Reader::new(&data[..end]).decode(48, 4).is_err());
        }
        assert!(Reader::new(&data).decode(47, 4).is_err());
        for invalid in [3, 5, 255] {
            data[1] = invalid;
            assert!(Reader::new(&data).decode(48, 4).is_err());
        }
    }
}
