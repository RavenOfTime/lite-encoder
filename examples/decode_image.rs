//! Decode a JPEG, PNG, GIF or BMP file: `decode_image IN [OUT] [--repeat N]`.
//!
//! OUT gets the samples as RGB or RGBA, eight bits each, without a header. Of
//! a moving GIF or PNG file it gets all pictures, one after another, and their
//! times are printed. `--repeat` decodes N times, to measure the speed.

use std::time::{Duration, Instant};

use lite_encoder::codec::gif::GifReader;
use lite_encoder::codec::png::PngReader;
use lite_encoder::demux::images::{ImageFormat, StillImage};
use lite_encoder::filter::Picture;
use lite_encoder::Result;

const USAGE: &str = "usage: decode_image IN [OUT] [--repeat N]";

/// A picture, and when and how long it is shown.
type Timed = (Picture, Duration, Duration);

fn decode(data: &[u8]) -> Result<Vec<Timed>> {
    let mut pictures = Vec::new();
    match ImageFormat::from_bytes(data) {
        Some(ImageFormat::Gif) => {
            let mut reader = GifReader::new(data)?;
            while let Some(frame) = reader.next_frame()? {
                pictures.push((frame.picture, frame.start, frame.delay));
            }
        }
        Some(ImageFormat::Png) if PngReader::new(data)?.animation().is_some() => {
            let mut reader = PngReader::new(data)?;
            while let Some(frame) = reader.next_frame()? {
                pictures.push((frame.picture.into_picture()?, frame.start, frame.delay));
            }
        }
        _ => pictures.push((StillImage::decode(data)?.to_rgb()?, Duration::ZERO, Duration::ZERO)),
    }
    Ok(pictures)
}

fn run() -> std::result::Result<(), String> {
    let mut files = Vec::new();
    let mut repeat = 1;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--repeat" {
            repeat = args.next().and_then(|n| n.parse().ok()).filter(|&n| n > 0).ok_or(USAGE)?;
        } else {
            files.push(arg);
        }
    }
    let (input, output) = match &files[..] {
        [input] => (input, None),
        [input, output] => (input, Some(output)),
        _ => return Err(USAGE.into()),
    };
    let data = std::fs::read(input).map_err(|e| format!("{input}: {e}"))?;
    let start = Instant::now();
    let mut pictures = Vec::new();
    for _ in 0..repeat {
        pictures = decode(&data).map_err(|e| format!("{input}: {e}"))?;
    }
    let time = start.elapsed().as_secs_f64() * 1000.0 / f64::from(repeat);
    for (picture, start, delay) in &pictures {
        let Picture { width, height, format, .. } = picture;
        print!("{width}x{height} {format:?}");
        if !delay.is_zero() {
            print!(" at {:.3} s for {:.3} s", start.as_secs_f64(), delay.as_secs_f64());
        }
        println!();
    }
    println!("{time:.2} ms");
    if let Some(output) = output {
        let samples: Vec<u8> = pictures.into_iter().flat_map(|(p, ..)| p.planes.concat()).collect();
        std::fs::write(output, samples).map_err(|e| format!("{output}: {e}"))?;
    }
    Ok(())
}

fn main() {
    if let Err(message) = run() {
        eprintln!("{message}");
        std::process::exit(1);
    }
}
