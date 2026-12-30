//! Decode a bare MPEG-4 Part 2 video stream and print a line per frame.
//!
//! usage: decode_mpeg4 FILE [--yuv OUT] [--threads N] [--quiet]
//!
//! The lines have the number of the frame, its size, what it was predicted
//! from, its scan, how many macroblocks were missing, and a checksum (CRC-32)
//! of its samples. `--threads N` decodes up to N pictures at once (1 without
//! it, 0 for as many as keep all processors busy) and prints the same.
//! `--quiet` only prints how many frames there were and the time it took.

use std::io::{BufWriter, Write};
use std::time::{Duration, Instant};

use lite_encoder::codec::mpeg4::decoder::{Frontend, Shown};
use lite_encoder::codec::mpeg4::units::access_units;

fn crc32(state: u32, bytes: &[u8]) -> u32 {
    bytes.iter().fold(state, |crc, &byte| {
        (0..8).fold(crc ^ u32::from(byte), |crc, _| {
            if crc & 1 == 1 { crc >> 1 ^ 0xedb8_8320 } else { crc >> 1 }
        })
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let (mut file, mut yuv, mut threads, mut quiet) = (None, None, 1, false);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--yuv" => yuv = args.next(),
            "--threads" => threads = args.next().ok_or("--threads needs a number")?.parse()?,
            "--quiet" => quiet = true,
            _ => file = Some(arg),
        }
    }
    let data = std::fs::read(file.ok_or("usage: decode_mpeg4 FILE [--yuv OUT] [--threads N]")?)?;
    let mut out = yuv.map(std::fs::File::create).transpose()?.map(BufWriter::new);

    let mut decoder = Frontend::with_threads(threads);
    let mut count = 0;
    let mut put = |shown: Vec<Shown>| -> std::io::Result<()> {
        for Shown { frame, scan, kind } in shown {
            if let Some(out) = &mut out {
                for plane in &frame.planes {
                    out.write_all(plane)?;
                }
            }
            if !quiet {
                let crc = !frame.planes.iter().fold(!0, |crc, plane| crc32(crc, plane));
                let (width, height) = (frame.width, frame.height);
                let missing = frame.concealed_macroblocks;
                println!("{count} {width}x{height} {kind:?} {scan:?} {missing} {crc:08x}");
            }
            count += 1;
        }
        Ok(())
    };
    let units = access_units(&data);
    let start = Instant::now();
    for unit in units {
        match decoder.decode_shown(unit, Duration::ZERO) {
            Ok(frames) => put(frames)?,
            Err(error) => eprintln!("{error}"),
        }
    }
    put(decoder.flush_shown()?)?;
    if quiet {
        println!("{count} frames in {:.3} s", start.elapsed().as_secs_f64());
    }
    Ok(())
}
