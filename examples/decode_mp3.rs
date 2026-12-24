//! Decode MPEG audio (MP3, MP2, MP1) to float samples.
//!
//! usage: decode_mp3 FILE [--f32 OUT] [--info]
//!
//! FILE is a raw stream, with or without tags. OUT receives every decoded
//! sample, interleaved, as 32-bit float little-endian, with nothing trimmed.
//! Prints `frames N samples S`, where S counts samples per channel. `--info`
//! prints each distinct frame header, what the file says about itself, and
//! how many frames were lost, had a wrong CRC, or could not be decoded.

use std::io::Write;

use lite_encoder::codec::mp3::{FrameHeader, FrameReader, Mp3Decoder};
use lite_encoder::Error;

fn describe(h: &FrameHeader) -> String {
    let bitrate = match h.bitrate {
        Some(bitrate) => format!("{} kbit/s", bitrate / 1000),
        None => "free format".into(),
    };
    format!(
        "{:?} Layer {:?}, {bitrate}, {} Hz, {:?}, {} channels, {} samples{}",
        h.version,
        h.layer,
        h.sample_rate,
        h.mode,
        h.channels,
        h.samples,
        if h.protected { ", CRC" } else { "" }
    )
}

fn run(path: &str, out_path: Option<&str>, info: bool) -> Result<(), Error> {
    let data = std::fs::read(path)?;
    let mut out = match out_path {
        Some(p) => Some(std::io::BufWriter::new(std::fs::File::create(p)?)),
        None => None,
    };

    let mut reader = FrameReader::new(&data);
    let mut decoder = Mp3Decoder::new();
    let (mut frames, mut samples, mut undecodable) = (0u64, 0u64, 0u64);
    let mut headers: Vec<String> = Vec::new();
    while let Some(frame) = reader.next() {
        frames += 1;
        if info {
            if let Some(line) = FrameHeader::parse(frame).map(|h| describe(&h)) {
                if !headers.contains(&line) {
                    headers.push(line);
                }
            }
        }
        if reader.gap_before() {
            decoder.note_gap();
        }
        let channels = match decoder.decode(frame) {
            Ok(channels) => channels,
            Err(e) => {
                eprintln!("frame {frames}: {e}");
                undecodable += 1;
                continue;
            }
        };
        let length = channels.first().map_or(0, Vec::len);
        samples += length as u64;
        if let Some(out) = &mut out {
            for i in 0..length {
                for channel in &channels {
                    out.write_all(&channel[i].to_le_bytes())?;
                }
            }
        }
    }
    if let Some(out) = &mut out {
        out.flush()?;
    }

    println!("frames {frames} samples {samples}");
    if info {
        for line in &headers {
            println!("header: {line}");
        }
        println!("{:?}", reader.info());
        println!(
            "lost {} bad CRC {} undecodable {undecodable}",
            decoder.lost_frames(),
            decoder.crc_mismatches()
        );
    }
    Ok(())
}

fn main() {
    let mut path = None;
    let mut out = None;
    let mut info = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--info" => info = true,
            "--f32" => out = args.next(),
            _ if path.is_none() => path = Some(arg),
            _ => {
                path = None;
                break;
            }
        }
    }
    let Some(path) = path else {
        eprintln!("usage: decode_mp3 FILE [--f32 OUT] [--info]");
        std::process::exit(2);
    };
    if let Err(e) = run(&path, out.as_deref(), info) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
