//! Encode a WAV file as AAC-LC, in MP4 when the output's name ends in
//! `.mp4` or `.m4a` and in ADTS otherwise:
//! `encode_aac IN.wav OUT.aac [--bitrate N | --quality Q] [--bandwidth HZ] [--stats]`.
//!
//! `--bitrate` is in bits per second and defaults to 64,000 per channel. For
//! ADTS it includes that format's headers. `--quality` runs from 0.0 to 1.0.
//! Prints `delay N`: the samples per channel to drop at the start of the
//! decoded sound. An MP4 file tells players itself, and also how much to drop
//! at the end.
//!
//! For comparing the format's tools: `--no-tns`, `--no-intensity` and
//! `--noise` switch them away from the default.

use std::fs::File;
use std::io::{BufReader, BufWriter, Write};

use lite_encoder::audio::frames_to_time;
use lite_encoder::codec::aac::encoder::{AacEncoder, AacRate, AacSettings, AacTools, AdtsHeaders};
use lite_encoder::demux::wav::{WavBlock, WavReader};
use lite_encoder::media::{Codec, Packet, Track, TrackId, TrackKind};
use lite_encoder::mux::{Mp4Muxer, Trim};

const USAGE: &str = "usage: encode_aac IN.wav OUT.aac [--bitrate N | --quality Q] [--bandwidth HZ] [--stats]";

struct Options {
    input: String,
    output: String,
    bitrate: Option<u32>,
    quality: Option<f32>,
    bandwidth: Option<u32>,
    tools: AacTools,
    stats: bool,
}

fn options() -> Result<Options, String> {
    let (mut bitrate, mut quality, mut bandwidth, mut stats) = (None, None, None, false);
    let mut tools = AacTools::default();
    let mut files = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} needs a value\n{USAGE}"));
        let number = |text: String| text.parse::<u32>().map_err(|e| format!("{arg} {text}: {e}"));
        match arg.as_str() {
            "--bitrate" => bitrate = Some(number(value()?)?),
            "--bandwidth" => bandwidth = Some(number(value()?)?),
            "--quality" => {
                let text = value()?;
                quality = Some(text.parse().map_err(|e| format!("--quality {text}: {e}"))?);
            }
            "--stats" => stats = true,
            "--no-tns" => tools.noise_shaping = false,
            "--no-intensity" => tools.intensity = false,
            "--noise" => tools.noise_substitution = true,
            _ if arg.starts_with("--") => return Err(format!("unknown option {arg}\n{USAGE}")),
            _ => files.push(arg),
        }
    }
    let Ok([input, output]) = <[String; 2]>::try_from(files) else {
        return Err(USAGE.into());
    };
    if bitrate.is_some() && quality.is_some() {
        return Err("--bitrate and --quality exclude each other".into());
    }
    Ok(Options { input, output, bitrate, quality, bandwidth, tools, stats })
}

/// Where the blocks go.
enum Output {
    Adts(BufWriter<File>, AdtsHeaders),
    Mp4(Mp4Muxer<BufWriter<File>>),
}

const TRACK: TrackId = TrackId(1);
/// Samples per channel in a block.
const FRAME: u64 = 1024;

impl Output {
    fn new(name: &str, settings: &AacSettings, encoder: &AacEncoder) -> Result<Output, String> {
        let file = BufWriter::new(File::create(name).map_err(|e| format!("{name}: {e}"))?);
        if !is_mp4(name) {
            return Ok(Output::Adts(file, AdtsHeaders::new(settings).map_err(|e| e.to_string())?));
        }
        let track = Track {
            id: TRACK,
            codec: Codec::Aac,
            kind: TrackKind::Audio { sample_rate: settings.sample_rate, channels: settings.channels as u8 },
            extra_data: encoder.audio_specific_config(),
        };
        Ok(Output::Mp4(Mp4Muxer::new_seekable(file, vec![track]).map_err(|e| e.to_string())?))
    }

    /// Write block number `n`.
    fn write(&mut self, n: u64, block: Vec<u8>, sample_rate: u32) -> Result<(), String> {
        match self {
            Output::Adts(file, headers) => {
                file.write_all(&headers.next(block.len())).and_then(|()| file.write_all(&block)).map_err(|e| e.to_string())
            }
            Output::Mp4(muxer) => {
                let pts = frames_to_time(n * FRAME, sample_rate);
                muxer.write_packet(&Packet { track: TRACK, pts, keyframe: true, data: block.into() }).map_err(|e| e.to_string())
            }
        }
    }

    fn finish(self, trim: Trim) -> Result<(), String> {
        match self {
            Output::Adts(mut file, _) => file.flush().map_err(|e| e.to_string()),
            Output::Mp4(mut muxer) => {
                muxer.set_trim(TRACK, trim).and_then(|()| muxer.finalize()).map(|_| ()).map_err(|e| e.to_string())
            }
        }
    }
}

fn is_mp4(name: &str) -> bool {
    name.ends_with(".mp4") || name.ends_with(".m4a")
}

fn run() -> Result<(), String> {
    let options = options()?;
    let file = File::open(&options.input).map_err(|e| format!("{}: {e}", options.input))?;
    let mut reader = WavReader::new(BufReader::new(file)).map_err(|e| e.to_string())?;
    let format = reader.format().clone();
    // The encoder's rate leaves out the ADTS headers, 7 bytes a frame.
    let headers = if is_mp4(&options.output) { 0 } else { 56 * format.sample_rate / 1024 };
    let rate = match options.quality {
        Some(quality) => AacRate::Quality(quality),
        None => {
            let bitrate = options.bitrate.unwrap_or(64_000 * u32::from(format.channels));
            AacRate::Constant(bitrate.saturating_sub(headers))
        }
    };
    let settings = AacSettings {
        sample_rate: format.sample_rate,
        channels: format.channels,
        rate,
        bandwidth: options.bandwidth,
    };
    let mut encoder = AacEncoder::with_tools(settings, options.tools).map_err(|e| e.to_string())?;
    let mut output = Output::new(&options.output, &settings, &encoder)?;
    let mut sizes: Vec<usize> = Vec::new();
    let mut write = |blocks: Vec<Vec<u8>>| -> Result<(), String> {
        for block in blocks {
            sizes.push(8 * block.len());
            output.write(sizes.len() as u64 - 1, block, format.sample_rate)?;
        }
        Ok(())
    };
    // Samples per channel.
    let mut given = 0;
    let mut samples: Vec<f32> = Vec::new();
    while let Some(block) = reader.read_block().map_err(|e| e.to_string())? {
        samples.clear();
        match block {
            WavBlock::Int(block) => {
                let scale = 1.0 / (1u64 << (block.bits_per_sample - 1)) as f32;
                samples.extend(block.samples.iter().map(|&x| x as f32 * scale));
            }
            WavBlock::Float(block) => samples.extend(block.samples.iter().map(|&x| x as f32)),
        }
        given += samples.len() as u64 / u64::from(format.channels);
        write(encoder.encode(&samples).map_err(|e| e.to_string())?)?;
    }
    write(encoder.finish().map_err(|e| e.to_string())?)?;
    // The blocks hold more samples than there were, at both ends.
    let start = encoder.delay();
    let end = (sizes.len() as u64 * FRAME - u64::from(start) - given) as u32;
    output.finish(Trim { start, end })?;

    println!("delay {}", encoder.delay());
    if options.stats {
        let s = encoder.stats();
        let share = |part: u64, whole: u64| 100.0 * part as f64 / whole.max(1) as f64;
        println!("windows: {} long, {} start, {} short, {} stop", s.long, s.start, s.short, s.stop);
        println!(
            "TNS in {:.1} % of them; of {} bands, {:.1} % M/S, {:.1} % intensity, {:.1} % noise",
            share(s.noise_shaped, s.long + s.start + s.short + s.stop),
            s.bands,
            share(s.mid_side, s.bands),
            share(s.intensity, s.bands),
            share(s.noise, s.bands)
        );
        let total: usize = sizes.iter().sum();
        println!(
            "bits per frame: {} to {}, {:.0} on average",
            sizes.iter().min().unwrap_or(&0),
            sizes.iter().max().unwrap_or(&0),
            total as f64 / sizes.len().max(1) as f64
        );
    }
    Ok(())
}

fn main() {
    if let Err(message) = run() {
        eprintln!("error: {message}");
        std::process::exit(1);
    }
}
