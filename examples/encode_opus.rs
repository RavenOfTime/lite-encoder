//! Encode a WAV file as Opus in WebM, or in Matroska if the output's name ends in
//! `.mka` or `.mkv`:
//! `encode_opus IN.wav OUT.webm [--bitrate N] [--constant] [--frame MS]
//! [--complexity fast|normal|slow] [--check]`.
//!
//! `--bitrate` is in bits per second and defaults to 48,000 per channel; it is an
//! average unless `--constant` is given. `--frame` is 2.5, 5, 10, 20 (the default),
//! 40 or 60. Other sample rates than 48 kHz are
//! resampled. `--check` decodes every packet and compares the state the decoder
//! ends in. An output name that ends in `.bit` writes the format of the RFC's test
//! vectors, which has that state after every packet's size.
//!
//! Prints the number of packets, their rate and their largest size.

use std::fs::File;
use std::io::{BufReader, BufWriter, Write};

use lite_encoder::audio::{frames_to_time, Resampler};
use lite_encoder::codec::opus::encoder::{
    OpusComplexity, OpusEncoder, OpusFrame, OpusMode, OpusPacket, OpusSettings,
};
use lite_encoder::codec::opus::OpusDecoder;
use lite_encoder::demux::wav::{WavBlock, WavReader};
use lite_encoder::media::{Codec, Packet, Track, TrackId, TrackKind};
use lite_encoder::mux::{MkvMuxer, WebmMuxer};

const USAGE: &str = "usage: encode_opus IN.wav OUT.webm [--bitrate N] [--constant] [--frame MS] \
    [--complexity fast|normal|slow] [--check]";
const TRACK: TrackId = TrackId(1);

struct Options {
    input: String,
    output: String,
    bitrate: Option<u32>,
    mode: OpusMode,
    frame: OpusFrame,
    complexity: OpusComplexity,
    check: bool,
}

fn options() -> Result<Options, String> {
    let mut bitrate = None;
    let mut mode = OpusMode::Variable;
    let mut frame = OpusFrame::default();
    let mut complexity = OpusComplexity::default();
    let mut check = false;
    let mut files = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} needs a value\n{USAGE}"));
        match arg.as_str() {
            "--bitrate" => {
                let text = value()?;
                bitrate = Some(text.parse().map_err(|e| format!("--bitrate {text}: {e}"))?);
            }
            "--frame" => {
                frame = match value()?.as_str() {
                    "2.5" => OpusFrame::Ms2_5,
                    "5" => OpusFrame::Ms5,
                    "10" => OpusFrame::Ms10,
                    "20" => OpusFrame::Ms20,
                    "40" => OpusFrame::Ms40,
                    "60" => OpusFrame::Ms60,
                    other => return Err(format!("no frames of {other} ms\n{USAGE}")),
                }
            }
            "--constant" => mode = OpusMode::Constant,
            "--complexity" => {
                complexity = match value()?.as_str() {
                    "fast" => OpusComplexity::Fast,
                    "normal" => OpusComplexity::Normal,
                    "slow" => OpusComplexity::Slow,
                    other => return Err(format!("no complexity {other}\n{USAGE}")),
                }
            }
            "--check" => check = true,
            _ if arg.starts_with("--") => return Err(format!("unknown option {arg}\n{USAGE}")),
            _ => files.push(arg),
        }
    }
    let Ok([input, output]) = <[String; 2]>::try_from(files) else {
        return Err(USAGE.into());
    };
    Ok(Options { input, output, bitrate, mode, frame, complexity, check })
}

/// Where the packets go.
enum Output {
    Webm(WebmMuxer<BufWriter<File>>),
    Matroska(MkvMuxer<BufWriter<File>>),
    Vector(BufWriter<File>),
}

impl Output {
    fn new(name: &str, encoder: &OpusEncoder) -> Result<Output, Box<dyn std::error::Error>> {
        let file = BufWriter::new(File::create(name)?);
        let head = encoder.head();
        let track = Track {
            id: TRACK,
            codec: Codec::Opus,
            kind: TrackKind::Audio { sample_rate: 48_000, channels: head.channels },
            extra_data: head.to_bytes(),
        };
        let delays = vec![(TRACK, u32::from(head.pre_skip))];
        Ok(if name.ends_with(".bit") {
            Output::Vector(file)
        } else if name.ends_with(".mka") || name.ends_with(".mkv") {
            Output::Matroska(MkvMuxer::with_delays(file, vec![track], delays)?)
        } else {
            Output::Webm(WebmMuxer::with_delays(file, vec![track], delays)?)
        })
    }

    /// Writes the packet that starts at `start` samples, and ends with `padding`.
    fn write(
        &mut self,
        packet: OpusPacket,
        start: u64,
        padding: u32,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let pts = frames_to_time(start, 48_000);
        let state = packet.final_range;
        let packet = Packet { track: TRACK, pts, keyframe: true, data: packet.data.into() };
        match self {
            Output::Webm(muxer) => muxer.write_last_packet(&packet, padding)?,
            Output::Matroska(muxer) => muxer.write_last_packet(&packet, padding)?,
            Output::Vector(file) => {
                file.write_all(&(packet.data.len() as u32).to_be_bytes())?;
                file.write_all(&state.to_be_bytes())?;
                file.write_all(&packet.data)?;
            }
        }
        Ok(())
    }

    fn finish(self) -> Result<(), Box<dyn std::error::Error>> {
        match self {
            Output::Webm(muxer) => _ = muxer.finalize()?,
            Output::Matroska(muxer) => _ = muxer.finalize()?,
            Output::Vector(mut file) => file.flush()?,
        }
        Ok(())
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let options = options()?;
    let file = File::open(&options.input).map_err(|e| format!("{}: {e}", options.input))?;
    let mut reader = WavReader::new(BufReader::new(file))?;
    let format = reader.format().clone();
    let channels = format.channels;
    let mut resampler = Resampler::new(channels, format.sample_rate, 48_000)?;
    let mut encoder = OpusEncoder::new(OpusSettings {
        channels: channels as u8,
        bitrate: options.bitrate.unwrap_or(48_000 * u32::from(channels)),
        mode: options.mode,
        frame: options.frame,
        complexity: options.complexity,
    })?;

    let mut packets = Vec::new();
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
        let mut resampled = Vec::new();
        resampler.process(&samples, &mut resampled);
        packets.extend(encoder.encode(&resampled)?);
    }
    let mut resampled = Vec::new();
    resampler.flush(&mut resampled);
    packets.extend(encoder.encode(&resampled)?);
    packets.extend(encoder.finish()?);

    if options.check {
        let mut decoder = OpusDecoder::new(&encoder.head().to_bytes())?;
        for (number, packet) in packets.iter().enumerate() {
            decoder.decode(&packet.data)?;
            if decoder.final_range() != packet.final_range {
                return Err(format!("packet {number} ends in another state").into());
            }
        }
    }

    let count = packets.len();
    let bytes: usize = packets.iter().map(|packet| packet.data.len()).sum();
    let largest = packets.iter().map(|packet| packet.data.len()).max().unwrap_or(0);
    let mut output = Output::new(&options.output, &encoder)?;
    let mut start = 0;
    for (number, packet) in packets.into_iter().enumerate() {
        let samples = u64::from(packet.samples);
        let padding = if number + 1 == count { encoder.padding() as u32 } else { 0 };
        output.write(packet, start, padding)?;
        start += samples;
    }
    output.finish()?;
    println!(
        "packets {count} rate {:.0} largest {largest}",
        bytes as f64 * 8.0 * 48_000.0 / start.max(1) as f64
    );
    Ok(())
}

fn main() {
    if let Err(message) = run() {
        eprintln!("error: {message}");
        std::process::exit(1);
    }
}
