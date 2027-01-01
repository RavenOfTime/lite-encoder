//! Encode Y4M video as MPEG-2 or MPEG-1 video with our own encoder:
//! `encode_mpeg2 IN.y4m OUT.m2v [--q 1..31 | --kbits N [--limit KBITS,KBITS [--constant]] [--even]] [--fields top|bottom] [--keyint N] [--bframes N]
//! [--closed] [--mpeg1] [--dc 0..2] [--threads N] [--frames N] [--recon OUT.yuv]`.
//!
//! Takes 8-bit Y4M, 4:2:0 or 4:2:2. The output is a bare stream. `--recon` writes what a
//! decoder must show, with the same planes and in the order it is shown. Ends with one
//! summary line.

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::time::{Duration, Instant};

use lite_encoder::codec::h264::scan::Scan;
use lite_encoder::codec::mpeg2_encode::{Limit, Mpeg2Encoder, Mpeg2Settings, Rate};
use lite_encoder::media::{Encoder, Frame};

const USAGE: &str = "usage: encode_mpeg2 IN.y4m OUT.m2v [--q 1..31 | --kbits N [--limit KBITS,KBITS [--constant]] [--even]] [--fields top|bottom] [--keyint N] [--bframes N] \
                     [--closed] [--mpeg1] [--dc 0..2] [--threads N] [--frames N] [--recon OUT.yuv]";

fn main() {
    if let Err(message) = run() {
        eprintln!("{message}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let mut files = Vec::new();
    let mut settings = Mpeg2Settings::default();
    let (mut recon, mut most) = (None, u64::MAX);
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{arg} needs a value"));
        let number = |text: String| text.parse::<u32>().map_err(|_| format!("not a number: {text}"));
        match arg.as_str() {
            "--q" => settings.rate = Rate::Scale(number(value()?)?.min(255) as u8),
            "--kbits" => {
                let bits = u64::from(number(value()?)?) * 1000;
                settings.rate = Rate::Average { bits, limit: None };
            }
            // The highest rate, and the size of the buffer.
            "--limit" => {
                let text = value()?;
                let (rate, buffer) = text.split_once(',').ok_or("--limit needs two numbers")?;
                let [max_rate, buffer] = [number(rate.into())?, number(buffer.into())?].map(|n| u64::from(n) * 1000);
                if let Rate::Average { limit, .. } = &mut settings.rate {
                    *limit = Some(Limit { max_rate, buffer });
                }
            }
            "--keyint" => settings.keyframe_interval = number(value()?)?,
            "--bframes" => settings.b_pictures = number(value()?)?.min(255) as u8,
            "--threads" => settings.threads = number(value()?)? as usize,
            "--frames" => most = number(value()?)?.into(),
            "--closed" => settings.has_closed_groups = true,
            "--mpeg1" => settings.is_mpeg1 = true,
            "--fields" => {
                settings.scan = match value()?.as_str() {
                    "top" => Scan::TopFieldFirst,
                    "bottom" => Scan::BottomFieldFirst,
                    _ => return Err("--fields is top or bottom".into()),
                };
            }
            "--even" => settings.has_even_scale = true,
            "--constant" => settings.has_constant_rate = true,
            "--dc" => settings.dc_precision = Some(number(value()?)?.min(255) as u8),
            "--recon" => recon = Some(value()?),
            _ if arg.starts_with("--") => return Err(format!("unknown option {arg}\n{USAGE}")),
            _ => files.push(arg),
        }
    }
    let [input, output] = files.as_slice() else { return Err(USAGE.into()) };
    settings.keeps_pictures = recon.is_some();
    let file = |error: std::io::Error| error.to_string();
    let mut input = BufReader::with_capacity(1 << 20, File::open(input).map_err(file)?);
    let mut output = BufWriter::new(File::create(output).map_err(file)?);
    let mut line = String::new();
    input.read_line(&mut line).map_err(file)?;
    let field = |key: char| line.split_whitespace().skip(1).find_map(|part| part.strip_prefix(key));
    let size = |key| field(key).and_then(|text| text.parse::<u32>().ok()).ok_or("no size in the file");
    let (width, height) = (size('W')?, size('H')?);
    let rate = field('F').and_then(|text| text.split_once(':'));
    let rate = rate.and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?))).unwrap_or((25, 1));
    settings.is_422 = field('C').is_some_and(|kind| kind.starts_with("422"));
    let chroma = if settings.is_422 { height } else { height / 2 };

    let mut encoder = Mpeg2Encoder::new(width, height, rate, settings).map_err(|e| e.to_string())?;
    let (mut pictures, mut size, mut count) = (Vec::new(), 0, 0u64);
    let mut time = Duration::ZERO;
    loop {
        line.clear();
        let has_more = count < most && input.read_line(&mut line).map_err(file)? > 0;
        let packets = if has_more {
            let mut read = |width: u32, height: u32| -> Result<Vec<u8>, String> {
                let mut plane = vec![0; (width * height) as usize];
                input.read_exact(&mut plane).map_err(file)?;
                Ok(plane)
            };
            let planes = [read(width, height)?, read(width / 2, chroma)?, read(width / 2, chroma)?];
            let strides = [width as usize, width as usize / 2, width as usize / 2];
            let pts = Duration::from_millis(count);
            let frame = Frame { pts, width, height, planes, strides, concealed_macroblocks: 0 };
            count += 1;
            let start = Instant::now();
            let packets = encoder.encode(&frame);
            time += start.elapsed();
            packets
        } else {
            let start = Instant::now();
            let packets = encoder.flush();
            time += start.elapsed();
            packets
        };
        for packet in packets.map_err(|e| e.to_string())? {
            size += packet.data.len();
            output.write_all(&packet.data).map_err(file)?;
        }
        pictures.extend(encoder.take_pictures());
        if !has_more {
            break;
        }
    }
    output.flush().map_err(file)?;
    if let Some(recon) = recon {
        let mut out = BufWriter::new(File::create(recon).map_err(file)?);
        pictures.sort_by_key(|picture| picture.pts);
        for plane in pictures.iter().flat_map(|picture| &picture.planes) {
            out.write_all(plane).map_err(file)?;
        }
        out.flush().map_err(file)?;
    }
    println!("{count} pictures, {size} bytes, {:.3} s", time.as_secs_f64());
    Ok(())
}
