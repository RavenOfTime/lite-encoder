//! Decode AC-3 or E-AC-3 to float samples.
//!
//! usage: decode_ac3 FILE [--f32 OUT] [--info] [--quiet] [--range full|line|heavy]
//!        [--dialogue LEVEL]
//!
//! FILE is a raw stream. OUT receives the samples as 32-bit float
//! little-endian, interleaved in the order of the speakers that are printed.
//! A packet that cannot be decoded gives silence. `--quiet` leaves out the
//! noise that takes the place of what the encoder did not send, `--range`
//! chooses the gains for the dynamic range, and `--dialogue` brings dialogue
//! to that many dB below full scale.

use std::io::Write;

use lite_encoder::codec::ac3::{Ac3Decoder, DynamicRange, FrameHeader, PacketReader};
use lite_encoder::Error;

struct Options {
    path: String,
    out: Option<String>,
    info: bool,
    decoder: Ac3Decoder,
}

fn options() -> Option<Options> {
    let mut path = None;
    let mut out = None;
    let mut info = false;
    let mut decoder = Ac3Decoder::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--f32" => out = Some(args.next()?),
            "--info" => info = true,
            "--quiet" => decoder.set_noise(false),
            "--range" => decoder.set_dynamic_range(match args.next()?.as_str() {
                "full" => DynamicRange::Full,
                "line" => DynamicRange::Line,
                "heavy" => DynamicRange::Heavy,
                _ => return None,
            }),
            "--dialogue" => decoder.set_dialogue_level(Some(args.next()?.parse().ok()?)),
            _ if path.is_none() => path = Some(arg),
            _ => return None,
        }
    }
    Some(Options { path: path?, out, info, decoder })
}

fn run(options: Options) -> Result<(), Error> {
    let Options { path, out, info, mut decoder } = options;
    let data = std::fs::read(path)?;
    let mut out = match out {
        Some(path) => Some(std::io::BufWriter::new(std::fs::File::create(path)?)),
        None => None,
    };
    let (mut packets, mut samples, mut lost) = (0u64, 0u64, 0u64);
    let mut speakers = Vec::new();
    let mut length = 0;
    for packet in PacketReader::new(&data) {
        packets += 1;
        let header = FrameHeader::parse(packet).filter(|_| info);
        if let Some(header) = header.filter(|_| packets == 1) {
            println!("{header:?}");
        }
        match decoder.decode(packet) {
            Ok(block) => {
                if speakers != block.speakers {
                    println!("{} Hz {:?}", block.sample_rate, block.speakers);
                    speakers = block.speakers;
                }
                length = block.planes[0].len();
                if let Some(out) = &mut out {
                    for i in 0..length {
                        for plane in &block.planes {
                            out.write_all(&plane[i].to_le_bytes())?;
                        }
                    }
                }
            }
            Err(e) => {
                eprintln!("packet {packets}: {e}");
                lost += 1;
                if let Some(out) = &mut out {
                    out.write_all(&vec![0; 4 * length * speakers.len()])?;
                }
            }
        }
        samples += length as u64;
    }
    if let Some(out) = &mut out {
        out.flush()?;
    }
    println!("packets {packets} samples {samples} lost {lost}");
    println!("damaged frames {}", decoder.damaged_frames());
    Ok(())
}

fn main() {
    let Some(options) = options() else {
        eprintln!(
            "usage: decode_ac3 FILE [--f32 OUT] [--info] [--quiet] \
             [--range full|line|heavy] [--dialogue LEVEL]"
        );
        std::process::exit(2);
    };
    if let Err(e) = run(options) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
