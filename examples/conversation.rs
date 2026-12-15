//! Export one array of word features per line for tools/fit_conversation.py.
use std::io::{self, BufRead};
use tts::{VoiceConfig, TTS};

fn main() {
    let voice = TTS::new(VoiceConfig::male());
    for line in io::stdin().lock().lines() {
        let plan = voice.plan(&line.expect("read input sentence"));
        println!("{:?}", plan.conversation_features());
    }
}
