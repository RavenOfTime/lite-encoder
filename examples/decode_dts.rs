//! Decode DTS to float samples.
//!
//! usage: decode_dts FILE [--f32 OUT] [--info] [--exact]
//!
//! FILE is a raw stream; bytes that belong to no frame are stepped over. OUT
//! receives the samples as 32-bit float little-endian, interleaved in the
//! order of the speakers that are printed. A packet that cannot be decoded
//! gives silence. `--exact` calculates in integers, as lossless sound needs it.

use std::io::Write;

use lite_encoder::codec::dts::{DtsDecoder, PacketInfo, PacketReader};
use lite_encoder::Error;

struct Options {
    path: String,
    out: Option<String>,
    info: bool,
    exact: bool,
}

fn options() -> Option<Options> {
    let (mut path, mut out, mut info, mut exact) = (None, None, false, false);
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--f32" => out = Some(args.next()?),
            "--info" => info = true,
            "--exact" => exact = true,
            _ if path.is_none() => path = Some(arg),
            _ => return None,
        }
    }
    Some(Options { path: path?, out, info, exact })
}

fn run(options: Options) -> Result<(), Error> {
    let data = std::fs::read(options.path)?;
    let mut decoder = DtsDecoder::new();
    decoder.set_exact(options.exact);
    let mut out = match options.out {
        Some(path) => Some(std::io::BufWriter::new(std::fs::File::create(path)?)),
        None => None,
    };
    let (mut packets, mut samples, mut lost) = (0u64, 0u64, 0u64);
    let mut speakers = Vec::new();
    let mut length = 0;
    let mut row = Vec::new();
    for packet in PacketReader::new(&data) {
        packets += 1;
        if options.info && packets == 1 {
            println!("{:?}", PacketInfo::read(packet));
        }
        match decoder.decode(packet) {
            Ok(block) => {
                if speakers != block.speakers {
                    println!("{} Hz {:?}", block.sample_rate, block.speakers);
                    speakers = block.speakers;
                }
                length = block.planes[0].len();
                if let Some(out) = &mut out {
                    row.clear();
                    for i in 0..length {
                        row.extend(block.planes.iter().flat_map(|plane| plane[i].to_le_bytes()));
                    }
                    out.write_all(&row)?;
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
        eprintln!("usage: decode_dts FILE [--f32 OUT] [--info] [--exact]");
        std::process::exit(2);
    };
    if let Err(e) = run(options) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
