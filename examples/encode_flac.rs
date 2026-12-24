//! Encode a WAV file as FLAC: `encode_flac IN.wav OUT.flac`.
//!
//! Takes 8-, 16- and 24-bit integer WAV; refuses 32-bit and float WAV,
//! which FLAC at those depths does not cover here. Prints one summary line.

use std::io::BufReader;

use lite_encoder::codec::flac::FlacEncoder;
use lite_encoder::demux::wav::{WavBlock, WavReader};

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [input, output] = &args[..] else {
        return Err("usage: encode_flac IN.wav OUT.flac".into());
    };
    let file = std::fs::File::open(input).map_err(|e| format!("{input}: {e}"))?;
    let mut reader = WavReader::new(BufReader::new(file)).map_err(|e| e.to_string())?;
    let format = reader.format().clone();
    if format.float {
        return Err(format!(
            "{}-bit float WAV cannot be stored as FLAC, which holds integer samples",
            format.bits_per_sample
        ));
    }
    if format.bits_per_sample == 32 {
        return Err("32-bit WAV is not supported by this FLAC encoder (8, 16 and 24 bits only)".into());
    }
    let mut encoder = FlacEncoder::new(
        format.channels,
        format.sample_rate,
        format.bits_per_sample as u8,
    )
    .map_err(|e| e.to_string())?;
    let mut samples = 0u64;
    while let Some(block) = reader.read_block().map_err(|e| e.to_string())? {
        let WavBlock::Int(block) = block else {
            return Err("float samples in an integer WAV".into());
        };
        samples += block.frames() as u64;
        encoder.push(&block).map_err(|e| e.to_string())?;
    }
    let bytes = encoder.finish().map_err(|e| e.to_string())?;
    std::fs::write(output, &bytes).map_err(|e| format!("{output}: {e}"))?;
    println!(
        "channels {} rate {} bits {} samples {samples} bytes {}",
        format.channels,
        format.sample_rate,
        format.bits_per_sample,
        bytes.len()
    );
    Ok(())
}

fn main() {
    if let Err(message) = run() {
        eprintln!("error: {message}");
        std::process::exit(1);
    }
}
