//! Encode a picture file as another one: `encode_image IN OUT
//! [--quality 1..100 | --scale 1..31] [--effort fast|normal|slow]
//! [--repeat N]`.
//!
//! IN is a JPEG, PNG, GIF or BMP file, and the ending of OUT says what to
//! make. `--quality` and `--scale` are for JPEG: the first counts up as in most
//! programs, the second down as `-q:v` of ffmpeg does. `--repeat` encodes N
//! times, to measure the speed.

use std::path::Path;
use std::time::Instant;

use lite_encoder::codec::deflate::Effort;
use lite_encoder::codec::jpeg::{Quality, YuvKind};
use lite_encoder::demux::images::{ImageFormat, StillImage};
use lite_encoder::mux::images::{encode_image, ImageOptions};

const USAGE: &str = "usage: encode_image IN OUT [--quality 1..100 | --scale 1..31] \
                     [--effort fast|normal|slow] [--repeat N]";

fn run() -> Result<(), String> {
    let mut files = Vec::new();
    let mut options = ImageOptions::default();
    let mut repeat = 1;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{arg} needs a value"));
        let number = |text: String, most: u32| match text.parse::<u32>() {
            Ok(number) if (1..=most).contains(&number) => Ok(number),
            _ => Err(format!("{text} is not a number from 1 to {most}")),
        };
        match &arg[..] {
            "--quality" => {
                let percent = number(value()?, 100)? as u8;
                options.quality = Quality::Percent(percent);
                options.webp_quality = Some(percent.into());
            }
            "--scale" => options.quality = Quality::Scale(number(value()?, 31)? as u8),
            "--repeat" => repeat = number(value()?, 1_000_000)?,
            "--effort" => {
                options.effort = match &value()?[..] {
                    "fast" => Effort::Fast,
                    "normal" => Effort::Normal,
                    "slow" => Effort::Slow,
                    other => return Err(format!("no effort is called {other}")),
                }
            }
            _ => files.push(arg),
        }
    }
    let [input, output] = &files[..] else { return Err(USAGE.into()) };
    let format = ImageFormat::from_path(Path::new(output))
        .ok_or_else(|| format!("the ending of {output} is not that of a picture file"))?;
    let data = std::fs::read(input).map_err(|e| format!("{input}: {e}"))?;
    let image = StillImage::decode(&data).map_err(|e| format!("{input}: {e}"))?;
    options.pixel_aspect = image.pixel_aspect;
    let picture = image.into_picture().map_err(|e| e.to_string())?;
    let start = Instant::now();
    let mut file = Vec::new();
    for _ in 0..repeat {
        file = encode_image(&picture, YuvKind::JPEG, format, &options).map_err(|e| e.to_string())?;
    }
    let time = start.elapsed().as_secs_f64() * 1000.0 / f64::from(repeat);
    println!("{}x{} {} bytes {time:.2} ms", picture.width, picture.height, file.len());
    std::fs::write(output, file).map_err(|e| format!("{output}: {e}"))
}

fn main() {
    if let Err(message) = run() {
        eprintln!("{message}");
        std::process::exit(1);
    }
}
