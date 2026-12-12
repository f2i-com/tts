//! Offline feature export for tools/fit_prosody.py. Appends one record per
//! utterance in the order of the native say --batch input. No client hooks.
use super::TokMeta;
use std::fs::OpenOptions;
use std::io::{self, BufWriter, Write};

fn emit(write: impl FnOnce(&mut BufWriter<std::fs::File>) -> io::Result<()>) {
    let Some(path) = std::env::var_os("VS_PROSODY_FILE").filter(|p| !p.is_empty()) else {
        return;
    };
    let file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .expect("open prosody features");
    let mut out = BufWriter::new(file);
    write(&mut out)
        .and_then(|()| out.flush())
        .expect("write prosody features");
}

pub(super) fn utterance(speaker: usize, chunks: usize, dim: usize) {
    emit(|out| {
        out.write_all(b"TSP1")?;
        for value in [speaker, chunks, dim] {
            out.write_all(&(value as u32).to_le_bytes())?;
        }
        Ok(())
    });
}

pub(super) fn chunk(first_frame: usize, tokens: &[TokMeta]) {
    emit(|out| {
        out.write_all(&(first_frame as u32).to_le_bytes())?;
        out.write_all(&(tokens.len() as u32).to_le_bytes())?;
        for t in tokens {
            out.write_all(&[t.ph as u8])?;
        }
        Ok(())
    });
}

pub(super) fn hidden(offset: usize, features: &[f32]) {
    emit(|out| {
        out.write_all(&(offset as u32).to_le_bytes())?;
        for x in features {
            out.write_all(&x.to_le_bytes())?;
        }
        Ok(())
    });
}

pub(super) fn durations(hops: &[usize]) {
    emit(|out| {
        for &n in hops {
            out.write_all(&[n as u8])?;
        }
        Ok(())
    });
}
