//! Encode a WAV file as Vorbis: `encode_vorbis IN.wav OUT.ogg [--quality Q | --bitrate N]`.
//!
//! `--quality` goes from -1 (smallest) to 10 (best) and is 3 by default.
//! `--bitrate` is an average in bits per second for all channels together.

use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::time::Duration;

use lite_encoder::audio::ChannelLayout;
use lite_encoder::codec::vorbis::encoder::{VorbisEncoder, VorbisRate, VorbisSettings};
use lite_encoder::codec::vorbis::join_headers;
use lite_encoder::demux::wav::{WavBlock, WavReader};
use lite_encoder::media::{Codec, Packet, Track, TrackId, TrackKind};
use lite_encoder::mux::OggMuxer;

const USAGE: &str = "usage: encode_vorbis IN.wav OUT.ogg [--quality Q | --bitrate N]";

struct Options {
    files: [String; 2],
    rate: VorbisRate,
}

fn options() -> Result<Options, String> {
    let (mut files, mut rate) = (Vec::new(), VorbisRate::Quality(3.0));
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if !arg.starts_with("--") {
            files.push(arg);
            continue;
        }
        let text = args.next().ok_or(format!("{arg} needs a value\n{USAGE}"))?;
        rate = match arg.as_str() {
            "--quality" => VorbisRate::Quality(text.parse().map_err(|e| format!("{arg} {text}: {e}"))?),
            "--bitrate" => VorbisRate::Average(text.parse().map_err(|e| format!("{arg} {text}: {e}"))?),
            _ => return Err(format!("unknown option {arg}\n{USAGE}")),
        };
    }
    let files = files.try_into().map_err(|_| USAGE)?;
    Ok(Options { files, rate })
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let Options { files: [input, output], rate } = options()?;
    let file = File::open(&input).map_err(|e| format!("{input}: {e}"))?;
    let mut reader = WavReader::new(BufReader::new(file))?;
    let format = reader.format().clone();
    let layout = match format.channel_mask {
        Some(mask) => ChannelLayout::from_mask(mask),
        None => ChannelLayout::for_channels(format.channels),
    };
    let layout = layout.ok_or(format!("{input}: unknown layout of {} channels", format.channels))?;
    let sample_rate = format.sample_rate;
    let mut encoder = VorbisEncoder::new(VorbisSettings { sample_rate, layout, rate })?;

    let id = TrackId(1);
    let kind = TrackKind::Audio { sample_rate, channels: format.channels as u8 };
    let track = Track { id, codec: Codec::Vorbis, kind, extra_data: join_headers(encoder.headers()) };
    let out = BufWriter::new(File::create(&output).map_err(|e| format!("{output}: {e}"))?);
    let mut muxer = OggMuxer::new(out, vec![track])?;
    let (mut packets, mut samples) = (Vec::new(), Vec::new());
    let (mut written, mut count) = (0, 0u64);
    loop {
        let block = reader.read_block()?;
        let is_end = block.is_none();
        samples.clear();
        match block {
            Some(WavBlock::Int(block)) => {
                let scale = 1.0 / (1u64 << (block.bits_per_sample - 1)) as f32;
                samples.extend(block.samples.iter().map(|&x| x as f32 * scale));
            }
            Some(WavBlock::Float(block)) => samples.extend(block.samples.iter().map(|&x| x as f32)),
            None => {}
        }
        packets.extend(encoder.encode(&samples)?);
        if is_end {
            packets.extend(encoder.finish()?);
        }
        // The last one is held back, as it has to say how much of it is heard.
        let ready = if is_end { packets.len() } else { packets.len().saturating_sub(1) };
        for (n, packet) in packets.drain(..ready).enumerate() {
            let pts = Duration::from_secs_f64(count as f64 / f64::from(sample_rate));
            count += u64::from(packet.samples);
            written += packet.data.len();
            let padding = if is_end && n + 1 == ready { encoder.padding() } else { 0 };
            muxer.write_last_packet(&Packet { track: id, pts, keyframe: true, data: packet.data.into() }, padding)?;
        }
        if is_end {
            break;
        }
    }
    muxer.finalize()?;
    let heard = count.saturating_sub((encoder.delay() + encoder.padding()).into());
    println!("{:.1} kb/s", 8.0 * written as f64 * f64::from(sample_rate) / heard.max(1) as f64 / 1000.0);
    Ok(())
}

fn main() {
    if let Err(message) = run() {
        eprintln!("error: {message}");
        std::process::exit(1);
    }
}
