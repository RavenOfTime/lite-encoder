//! Decode a native FLAC file: `decode_flac FILE [--raw OUT]`.
//!
//! Prints one summary line. With `--raw`, writes every sample, interleaved,
//! as little-endian signed 32-bit with the sample in the top bits (a 16-bit
//! sample `s` becomes `s << 16`). Stops at the first error.

use std::io::{BufWriter, Write};

use lite_encoder::codec::flac::FlacReader;

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (input, raw) = match &args[..] {
        [input] => (input, None),
        [input, flag, out] if flag == "--raw" => (input, Some(out)),
        _ => return Err("usage: decode_flac FILE [--raw OUT]".into()),
    };
    let data = std::fs::read(input).map_err(|e| format!("{input}: {e}"))?;
    let mut reader = FlacReader::new(&data).map_err(|e| e.to_string())?;
    let info = reader.stream_info().clone();
    let mut out = match raw {
        Some(path) => Some(BufWriter::new(
            std::fs::File::create(path).map_err(|e| format!("{path}: {e}"))?,
        )),
        None => None,
    };
    let shift = 32 - u32::from(info.bits_per_sample);
    while let Some(block) = reader.next_block().map_err(|e| e.to_string())? {
        if let Some(out) = out.as_mut() {
            let mut bytes = Vec::with_capacity(block.samples.len() * 4);
            for s in &block.samples {
                bytes.extend_from_slice(&(s << shift).to_le_bytes());
            }
            out.write_all(&bytes).map_err(|e| e.to_string())?;
        }
    }
    if let Some(mut out) = out {
        out.flush().map_err(|e| e.to_string())?;
    }
    println!(
        "frames {} channels {} rate {} bits {} samples {}",
        reader.frames(),
        info.channels,
        info.sample_rate,
        info.bits_per_sample,
        reader.samples()
    );
    Ok(())
}

fn main() {
    if let Err(message) = run() {
        eprintln!("error: {message}");
        std::process::exit(1);
    }
}
