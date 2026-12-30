//! Encode a WAV file as AC-3:
//! `encode_ac3 IN.wav OUT.ac3 [--bitrate N] [--dialogue-level N]`.
//!
//! `--bitrate` is in bits per second for all channels together, by default
//! 96,000 per channel. `--dialogue-level` tells receivers how many dB below full
//! scale speech is, from 1 to 31, the default, at which they leave the sound as
//! it is. Prints `delay N`: the samples per channel at the start of the decoded
//! sound that are not part of it, which a bare stream can't tell players.

use std::fs::File;
use std::io::{BufReader, BufWriter, Write};

use lite_encoder::audio::ChannelLayout;
use lite_encoder::codec::ac3::encoder::{bit_rates, Ac3Encoder, Ac3Settings};
use lite_encoder::demux::wav::{WavBlock, WavReader};

const USAGE: &str = "usage: encode_ac3 IN.wav OUT.ac3 [--bitrate N] [--dialogue-level N]";

struct Options {
    files: [String; 2],
    bit_rate: Option<u32>,
    dialogue_level: u8,
}

fn options() -> Result<Options, String> {
    let (mut files, mut bit_rate, mut dialogue_level) = (Vec::new(), None, 31);
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if !arg.starts_with("--") {
            files.push(arg);
            continue;
        }
        let text = args.next().ok_or(format!("{arg} needs a value\n{USAGE}"))?;
        let wrong = |e| format!("{arg} {text}: {e}");
        match arg.as_str() {
            "--bitrate" => bit_rate = Some(text.parse().map_err(wrong)?),
            "--dialogue-level" => dialogue_level = text.parse().map_err(wrong)?,
            _ => return Err(format!("unknown option {arg}\n{USAGE}")),
        }
    }
    let files = files.try_into().map_err(|_| USAGE)?;
    Ok(Options { files, bit_rate, dialogue_level })
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let Options { files: [input, output], bit_rate, dialogue_level } = options()?;
    let file = File::open(&input).map_err(|e| format!("{input}: {e}"))?;
    let mut reader = WavReader::new(BufReader::new(file))?;
    let format = reader.format().clone();
    let layout = match format.channel_mask {
        Some(mask) => ChannelLayout::from_mask(mask),
        None => ChannelLayout::for_channels(format.channels),
    };
    let layout = layout.ok_or(format!("{input}: unknown layout of {} channels", format.channels))?;
    // The least that has this much for every channel.
    let usual = 96_000 * u32::from(format.channels);
    let bit_rate = bit_rate.or(bit_rates().find(|&rate| rate >= usual)).unwrap_or(640_000);
    let sample_rate = format.sample_rate;
    let mut encoder = Ac3Encoder::new(Ac3Settings { sample_rate, layout, bit_rate, dialogue_level })?;
    let mut out = BufWriter::new(File::create(&output).map_err(|e| format!("{output}: {e}"))?);
    let mut samples: Vec<f32> = Vec::new();
    while let Some(block) = reader.read_block()? {
        samples.clear();
        match block {
            WavBlock::Int(block) => {
                let scale = 1.0 / (1u64 << (block.bits_per_sample - 1)) as f32;
                samples.extend(block.samples.iter().map(|&x| x as f32 * scale));
            }
            WavBlock::Float(block) => samples.extend(block.samples.iter().map(|&x| x as f32)),
        }
        for frame in encoder.encode(&samples)? {
            out.write_all(&frame)?;
        }
    }
    for frame in encoder.finish()? {
        out.write_all(&frame)?;
    }
    out.flush()?;
    println!("delay {}", encoder.delay());
    Ok(())
}

fn main() {
    if let Err(message) = run() {
        eprintln!("error: {message}");
        std::process::exit(1);
    }
}
