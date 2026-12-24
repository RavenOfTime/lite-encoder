//! Read a WAV file: `decode_wav FILE [--raw OUT]`.
//!
//! Prints one summary line. With `--raw`, writes every sample, interleaved:
//! integer samples as little-endian signed 32-bit with the sample in the top
//! bits (8-bit `u` becomes `(u - 128) << 24`), float samples as
//! little-endian 64-bit float. Stops at the first error.

use std::io::{BufReader, BufWriter, Write};

use lite_encoder::demux::wav::{WavBlock, WavReader};

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (input, raw) = match &args[..] {
        [input] => (input, None),
        [input, flag, out] if flag == "--raw" => (input, Some(out)),
        _ => return Err("usage: decode_wav FILE [--raw OUT]".into()),
    };
    let file = std::fs::File::open(input).map_err(|e| format!("{input}: {e}"))?;
    let mut reader = WavReader::new(BufReader::new(file)).map_err(|e| e.to_string())?;
    let format = reader.format().clone();
    let mut out = match raw {
        Some(path) => Some(BufWriter::new(
            std::fs::File::create(path).map_err(|e| format!("{path}: {e}"))?,
        )),
        None => None,
    };
    let mut blocks = 0u64;
    let mut samples = 0u64;
    while let Some(block) = reader.read_block().map_err(|e| e.to_string())? {
        let mut bytes = Vec::new();
        match &block {
            WavBlock::Int(b) => {
                samples += b.frames() as u64;
                let shift = 32 - u32::from(b.bits_per_sample);
                for s in &b.samples {
                    bytes.extend_from_slice(&(s << shift).to_le_bytes());
                }
            }
            WavBlock::Float(b) => {
                samples += (b.samples.len() / usize::from(b.channels)) as u64;
                for s in &b.samples {
                    bytes.extend_from_slice(&s.to_le_bytes());
                }
            }
        }
        blocks += 1;
        if let Some(out) = out.as_mut() {
            out.write_all(&bytes).map_err(|e| e.to_string())?;
        }
    }
    if let Some(mut out) = out {
        out.flush().map_err(|e| e.to_string())?;
    }
    println!(
        "blocks {blocks} channels {} rate {} bits {}{} samples {samples}",
        format.channels,
        format.sample_rate,
        format.bits_per_sample,
        if format.float { " float" } else { "" },
    );
    Ok(())
}

fn main() {
    if let Err(message) = run() {
        eprintln!("error: {message}");
        std::process::exit(1);
    }
}
