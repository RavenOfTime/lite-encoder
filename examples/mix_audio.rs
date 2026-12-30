//! Change the speaker layout, sample rate and sample format of a WAV file:
//! `mix_audio IN.wav OUT.wav --layout NAME [--rate R] [--bits 16|24|32f]
//! [--dither]`.
//!
//! NAME is one of ffmpeg's layout names, such as `stereo` or `5.1`. Without
//! `--rate` the sample rate stays the same, and without `--bits` the output
//! has 16-bit samples.

use std::fs::File;
use std::io::{BufReader, BufWriter};

use lite_encoder::audio::format::{Dither, Quantizer};
use lite_encoder::audio::{AudioBuffer, ChannelLayout, Mixer, Resampler};
use lite_encoder::demux::wav::{FloatBlock, WavFormat, WavReader};
use lite_encoder::mux::wav::WavWriter;

const USAGE: &str =
    "usage: mix_audio IN.wav OUT.wav --layout NAME [--rate R] [--bits 16|24|32f] [--dither]";

struct Options {
    input: String,
    output: String,
    layout: ChannelLayout,
    rate: Option<u32>,
    /// Bits of the output's integers, or `None` for floats.
    bits: Option<u32>,
    dither: Dither,
}

fn options() -> Result<Options, String> {
    let mut paths = Vec::new();
    let mut layout = None;
    let mut rate = None;
    let mut bits = Some(16);
    let mut dither = Dither::None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} needs a value"));
        match arg.as_str() {
            "--layout" => {
                let name = value()?;
                let known = ChannelLayout::ALL.map(ChannelLayout::name).join(", ");
                layout = Some(
                    ChannelLayout::from_name(&name)
                        .ok_or(format!("unknown layout {name}, expected one of {known}"))?,
                );
            }
            "--rate" => {
                let text = value()?;
                rate = Some(text.parse().map_err(|_| format!("bad rate {text}"))?);
            }
            "--bits" => {
                bits = match value()?.as_str() {
                    "16" => Some(16),
                    "24" => Some(24),
                    "32f" => None,
                    other => return Err(format!("bad sample size {other}")),
                }
            }
            "--dither" => dither = Dither::Triangular { seed: 1 },
            _ if arg.starts_with("--") => return Err(format!("unknown option {arg}\n{USAGE}")),
            _ => paths.push(arg),
        }
    }
    let ([input, output], Some(layout)) = (&paths[..], layout) else {
        return Err(USAGE.into());
    };
    Ok(Options {
        input: input.clone(),
        output: output.clone(),
        layout,
        rate,
        bits,
        dither,
    })
}

/// The layout a WAV file's header states, or the usual one for its number of
/// channels if it states none.
fn input_layout(format: &WavFormat) -> Result<ChannelLayout, String> {
    match format.channel_mask {
        None | Some(0) => ChannelLayout::for_channels(format.channels),
        Some(mask) => ChannelLayout::from_mask(mask),
    }
    .filter(|layout| layout.channels() == usize::from(format.channels))
    .ok_or(format!(
        "no layout is known for {} channels with speaker mask {:#x}",
        format.channels,
        format.channel_mask.unwrap_or(0)
    ))
}

fn run() -> Result<(), String> {
    let options = options()?;
    let text = |e: lite_encoder::Error| e.to_string();
    let file = File::open(&options.input).map_err(|e| format!("{}: {e}", options.input))?;
    let mut reader = WavReader::new(BufReader::new(file)).map_err(text)?;
    let format = reader.format().clone();
    let layout = input_layout(&format)?;
    let rate = options.rate.unwrap_or(format.sample_rate);
    let channels = options.layout.channels() as u16;

    let mixer = Mixer::new(layout, options.layout);
    let mut resampler = if rate == format.sample_rate {
        None
    } else {
        Some(Resampler::new(channels, format.sample_rate, rate).map_err(text)?)
    };
    let mut quantizer = Quantizer::new(options.bits.unwrap_or(24), options.dither).map_err(text)?;

    let file = File::create(&options.output).map_err(|e| format!("{}: {e}", options.output))?;
    let bits_per_sample = options.bits.unwrap_or(32) as u16;
    let format = WavFormat {
        channels,
        sample_rate: rate,
        bits_per_sample,
        valid_bits: bits_per_sample,
        float: options.bits.is_none(),
        channel_mask: Some(options.layout.mask()),
        law: None,
    };
    let mut writer = WavWriter::new(BufWriter::new(file), format).map_err(text)?;

    let mut mixed = Vec::new();
    let mut result = AudioBuffer::empty(options.layout, rate);
    loop {
        let block = reader.read_block().map_err(text)?;
        mixed.clear();
        if let Some(block) = &block {
            let input = AudioBuffer::try_from(block).map_err(text)?;
            mixer.process(&input.samples, &mut mixed).map_err(text)?;
        }
        result.samples.clear();
        match &mut resampler {
            None => result.samples.extend_from_slice(&mixed),
            Some(resampler) if block.is_some() => resampler.process(&mixed, &mut result.samples),
            Some(resampler) => resampler.flush(&mut result.samples),
        }
        if options.bits.is_some() {
            writer.write_block(&result.to_pcm(&mut quantizer)).map_err(text)?;
        } else {
            let samples = FloatBlock {
                samples: result.samples.iter().map(|&s| f64::from(s)).collect(),
                channels,
                sample_rate: rate,
                bits_per_sample: 32,
            };
            writer.write_float(&samples).map_err(text)?;
        }
        if block.is_none() {
            writer.finish().map_err(text)?;
            return Ok(());
        }
    }
}

fn main() {
    if let Err(message) = run() {
        eprintln!("error: {message}");
        std::process::exit(1);
    }
}
