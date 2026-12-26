//! Encode a WAV file as MP3:
//! `encode_mp3 IN.wav OUT.mp3 [--bitrate N | --average N | --quality Q]`.
//!
//! `--bitrate` and `--average` are in bits per second, `--quality` runs from
//! 0.0 (best) to 9.0. The default is a constant 64,000 per channel. The file
//! starts with an Info frame, which tells players how long the sound is and what
//! to leave out at both ends. Prints `delay N`: the samples per channel at the
//! start of the decoded sound that are not part of it, for players that don't
//! read that.

use std::fs::File;
use std::io::{BufReader, BufWriter};

use lite_encoder::audio::frames_to_time;
use lite_encoder::codec::mp3::encoder::{Mp3Encoder, Mp3Rate, Mp3Settings};
use lite_encoder::demux::wav::{WavBlock, WavReader};
use lite_encoder::media::{Codec, Packet, Track, TrackId, TrackKind};
use lite_encoder::mux::{Mp3Muxer, Trim};

const USAGE: &str = "usage: encode_mp3 IN.wav OUT.mp3 [--bitrate N | --average N | --quality Q]";
const TRACK: TrackId = TrackId(1);

fn options() -> Result<([String; 2], Option<Mp3Rate>), String> {
    let mut rate = None;
    let mut files = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if !arg.starts_with("--") {
            files.push(arg);
            continue;
        }
        let text = args.next().ok_or(format!("{arg} needs a value\n{USAGE}"))?;
        let wrong = |e: &dyn std::fmt::Display| format!("{arg} {text}: {e}");
        let given = match arg.as_str() {
            "--bitrate" => Mp3Rate::Constant(text.parse().map_err(|e| wrong(&e))?),
            "--average" => Mp3Rate::Average(text.parse().map_err(|e| wrong(&e))?),
            "--quality" => Mp3Rate::Quality(text.parse().map_err(|e| wrong(&e))?),
            _ => return Err(format!("unknown option {arg}\n{USAGE}")),
        };
        if rate.replace(given).is_some() {
            return Err("--bitrate, --average and --quality exclude each other".into());
        }
    }
    Ok((files.try_into().map_err(|_| USAGE)?, rate))
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let ([input, output], rate) = options()?;
    let file = File::open(&input).map_err(|e| format!("{input}: {e}"))?;
    let mut reader = WavReader::new(BufReader::new(file))?;
    let format = reader.format().clone();
    let (sample_rate, channels) = (format.sample_rate, format.channels);
    let rate = rate.unwrap_or(Mp3Rate::Constant(64_000 * u32::from(channels)));
    let mut encoder = Mp3Encoder::new(Mp3Settings { sample_rate, channels, rate })?;
    let mut frames = Vec::new();
    // Samples per channel.
    let mut given = 0;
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
        given += samples.len() as u64 / u64::from(channels);
        frames.extend(encoder.encode(&samples)?);
    }
    frames.extend(encoder.finish()?);

    // The frames hold more samples than there were, at both ends.
    let length = u64::from(encoder.frame_samples());
    let start = encoder.delay();
    let end = (frames.len() as u64 * length - u64::from(start) - given) as u32;
    let track = Track {
        id: TRACK,
        codec: Codec::Mp3,
        kind: TrackKind::Audio { sample_rate, channels: channels as u8 },
        extra_data: Vec::new(),
    };
    let file = BufWriter::new(File::create(&output).map_err(|e| format!("{output}: {e}"))?);
    let mut muxer = Mp3Muxer::new(file, vec![track], Trim { start, end })?;
    for (n, frame) in frames.into_iter().enumerate() {
        let pts = frames_to_time(n as u64 * length, sample_rate);
        muxer.write_packet(&Packet { track: TRACK, pts, keyframe: true, data: frame.into() })?;
    }
    muxer.finalize()?;
    println!("delay {start}");
    Ok(())
}

fn main() {
    if let Err(message) = run() {
        eprintln!("error: {message}");
        std::process::exit(1);
    }
}
