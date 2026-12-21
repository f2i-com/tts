//! Minimal ABI for the offline speech player. No JS glue, overlay or score parser
//! is reachable from these entry points. The normal WASM API is built separately.
use super::{apply_json_options, parse_options_payload};
use crate::{apply_volume, Renderer, VoiceConfig, TTS};
use std::cell::RefCell;

thread_local! {
    static INPUT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static OUTPUT: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// Reserve a UTF-8 buffer for the one-line JSON voice settings, newline and text.
#[no_mangle]
pub extern "C" fn input(len: usize) -> *mut u8 {
    INPUT.with_borrow_mut(|buf| {
        buf.resize(len, 0);
        buf.as_mut_ptr()
    })
}

/// The last rendered 24 kHz mono samples, valid until the next call to speak().
#[no_mangle]
pub extern "C" fn samples() -> *const f32 {
    OUTPUT.with_borrow(|buf| buf.as_ptr())
}

/// Render through the same physical speech pipeline as TTS::speak, returning
/// the sample count. A zero count signals invalid input or no spoken words.
#[no_mangle]
pub extern "C" fn speak() -> usize {
    INPUT.with_borrow(|buf| {
        let Ok(input) = std::str::from_utf8(buf) else {
            return 0;
        };
        let Some((json, text)) = input.split_once('\n') else {
            return 0;
        };
        let Ok(opts) = parse_options_payload(json) else {
            return 0;
        };
        let mut cfg = VoiceConfig::male();
        if apply_json_options(&mut cfg, &opts, None).is_err() {
            return 0;
        }
        let (_, frames, cfg) = TTS::new(cfg).prepare(text);
        let mut pcm = Renderer::speech(frames, &cfg).render_all();
        apply_volume(&mut pcm, cfg.volume);
        let count = pcm.len();
        OUTPUT.with_borrow_mut(|out| *out = pcm);
        count
    })
}
