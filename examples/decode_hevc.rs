//! Decode Annex B H.265 pictures and print a checksum per picture.
//!
//! usage: decode_hevc STREAM [--yuv FILE] [--threads N] [--no-loop-filters] [--parse-only]
//!
//! Samples of more than 8 bits are written, and go into the checksum, as two
//! bytes each, the low one first.
//!
//! `--threads` decodes that many pictures at once, 0 for as many as there are
//! processors to keep busy. It prints the same.
//!
//! `--parse-only` parses every slice but reconstructs nothing; its
//! checksums mean nothing, and it ends with `complete` when the whole
//! stream parsed.

use std::io::Write;

use lite_encoder::codec::h265::annexb::{self, UnitPlacement};
use lite_encoder::codec::h265::decoder::{
    Outcome, PictureDecoder,
};
use lite_encoder::codec::h265::nal::{is_vcl, NalHeader};

fn md5(data: &[u8]) -> [u8; 16] {
    const S: [u32; 64] = [
        7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14,
        20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11,
        16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10, 15, 21, 6, 10, 15, 21, 6,
        10, 15, 21, 6, 10, 15, 21,
    ];
    const K: [u32; 64] = [
        0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a,
        0xa8304613, 0xfd469501, 0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be,
        0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821, 0xf61e2562, 0xc040b340,
        0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
        0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8,
        0x676f02d9, 0x8d2a4c8a, 0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c,
        0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70, 0x289b7ec6, 0xeaa127fa,
        0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
        0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92,
        0xffeff47d, 0x85845dd1, 0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1,
        0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391,
    ];
    let mut a0 = 0x67452301u32;
    let mut b0 = 0xefcdab89u32;
    let mut c0 = 0x98badcfeu32;
    let mut d0 = 0x10325476u32;
    let mut message = data.to_vec();
    let bit_len = (data.len() as u64).wrapping_mul(8);
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&bit_len.to_le_bytes());
    for chunk in message.as_chunks::<64>().0 {
        let mut m = [0u32; 16];
        for (i, word) in chunk.as_chunks::<4>().0.iter().enumerate() {
            m[i] = u32::from_le_bytes(*word);
        }
        let (mut a, mut b, mut c, mut d) = (a0, b0, c0, d0);
        for i in 0..64 {
            let (f, g) = if i < 16 {
                ((b & c) | (!b & d), i)
            } else if i < 32 {
                ((d & b) | (!d & c), (5 * i + 1) % 16)
            } else if i < 48 {
                (b ^ c ^ d, (3 * i + 5) % 16)
            } else {
                (c ^ (b | !d), (7 * i) % 16)
            };
            let f = f
                .wrapping_add(a)
                .wrapping_add(K[i])
                .wrapping_add(m[g]);
            a = d;
            d = c;
            c = b;
            b = b.wrapping_add(f.rotate_left(S[i]));
        }
        a0 = a0.wrapping_add(a);
        b0 = b0.wrapping_add(b);
        c0 = c0.wrapping_add(c);
        d0 = d0.wrapping_add(d);
    }
    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&a0.to_le_bytes());
    out[4..8].copy_from_slice(&b0.to_le_bytes());
    out[8..12].copy_from_slice(&c0.to_le_bytes());
    out[12..16].copy_from_slice(&d0.to_le_bytes());
    out
}

fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

/// The bytes of a picture, one plane after the other. The decoder leaves no space
/// between the rows.
fn picture_bytes<S, const N: usize>(planes: &[Vec<S>], bytes: impl Fn(&S) -> [u8; N]) -> Vec<u8> {
    planes.iter().flatten().flat_map(bytes).collect()
}

fn is_picture_unit(unit: &[u8]) -> bool {
    annexb::nal_units(unit).any(|nal| {
        NalHeader::parse(nal).is_some_and(|h| h.nuh_layer_id == 0 && is_vcl(h.nal_unit_type))
    })
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("usage: decode_hevc STREAM [--yuv FILE] [--threads N] [--no-loop-filters] [--parse-only]");
        std::process::exit(1);
    }
    let stream_path = &args[0];
    let mut yuv_path: Option<String> = None;
    let mut loop_filters = true;
    let mut parse_only = false;
    let mut threads = 1usize;
    let mut index = 1usize;
    while index < args.len() {
        match args[index].as_str() {
            "--yuv" => {
                index += 1;
                if index >= args.len() {
                    eprintln!("error: --yuv needs a file name");
                    std::process::exit(1);
                }
                yuv_path = Some(args[index].clone());
            }
            "--threads" => {
                index += 1;
                threads = args.get(index).and_then(|value| value.parse().ok()).unwrap_or_else(|| {
                    eprintln!("error: --threads needs a number");
                    std::process::exit(1);
                });
            }
            "--no-loop-filters" => loop_filters = false,
            "--parse-only" => parse_only = true,
            other => {
                eprintln!("error: unknown argument {other}");
                std::process::exit(1);
            }
        }
        index += 1;
    }

    let data = match std::fs::read(stream_path) {
        Ok(data) => data,
        Err(error) => {
            eprintln!("error: {error}");
            std::process::exit(1);
        }
    };
    let units_owned = annexb::access_units(&data);
    let units: Vec<&[u8]> = units_owned.iter().map(|unit| unit.as_slice()).collect();
    let placements: Vec<UnitPlacement> = match annexb::placements(&units) {
        Ok(placements) => placements,
        Err(error) => {
            eprintln!("error: {error}");
            std::process::exit(1);
        }
    };
    let picture_units: Vec<bool> = units.iter().map(|unit| is_picture_unit(unit)).collect();

    let output_index = |unit_index: usize| -> usize {
        let position = placements[unit_index].position;
        (0..units.len())
            .filter(|&j| {
                picture_units[j]
                    && placements[j].output
                    && placements[j].position < position
            })
            .count()
    };

    let mut decoder = PictureDecoder::with_threads(threads);
    decoder.set_loop_filters(loop_filters);
    decoder.set_parse_only(parse_only);
    let mut pictures = 0usize;
    let mut outputs: Vec<(usize, Vec<u8>)> = Vec::new();
    let mut failed: Option<String> = None;

    // Outcomes come in the order of the access units, but with several threads
    // some calls later.
    let mut unit_index = 0;
    let mut waiting = units.iter();
    loop {
        let outcome = match decoder.take_finished() {
            Some(outcome) => outcome,
            None => match waiting.next() {
                Some(unit) => {
                    decoder.start(&annexb::nal_units(unit).collect::<Vec<_>>());
                    continue;
                }
                None => match decoder.wait() {
                    Some(outcome) => outcome,
                    None => break,
                },
            },
        };
        match outcome {
            Ok(Outcome::NoPicture) => {}
            Ok(Outcome::SkippedRasl) => {
                if placements[unit_index].output {
                    failed = Some(
                        "decoder output does not match part 1's placement".into(),
                    );
                    break;
                }
                println!("picture {pictures} not output");
                pictures += 1;
            }
            Ok(outcome) => {
                let (pic_output_flag, bytes) = match outcome {
                    Outcome::DeepPicture(picture) => {
                        (picture.pic_output_flag, picture_bytes(&picture.frame.planes, |s| s.to_le_bytes()))
                    }
                    Outcome::Picture(picture) => {
                        (picture.pic_output_flag, picture_bytes(&picture.frame.planes, |&s| [s]))
                    }
                    Outcome::PlanarPicture(picture) if picture.frame.bits == 8 => {
                        (picture.pic_output_flag, picture_bytes(&picture.frame.planes, |&s| [s as u8]))
                    }
                    Outcome::PlanarPicture(picture) => {
                        (picture.pic_output_flag, picture_bytes(&picture.frame.planes, |s| s.to_le_bytes()))
                    }
                    Outcome::NoPicture | Outcome::SkippedRasl => unreachable!("matched above"),
                };
                // A picture the decoder outputs may still be dropped by the
                // output process, at an IRAP picture with
                // NoOutputOfPriorPicsFlag 1; one it does not output must
                // never be placed for output.
                if !pic_output_flag && placements[unit_index].output {
                    failed = Some(
                        "decoder output does not match part 1's placement".into(),
                    );
                    break;
                }
                if placements[unit_index].output {
                    let o = output_index(unit_index);
                    println!(
                        "picture {pictures} output {o} md5 {}",
                        hex(&md5(&bytes))
                    );
                    if yuv_path.is_some() {
                        outputs.push((o, bytes));
                    }
                } else {
                    println!("picture {pictures} not output");
                }
                pictures += 1;
            }
            Err(error) => {
                failed = Some(error.to_string());
                break;
            }
        }
        unit_index += 1;
    }

    if let Some(message) = failed {
        eprintln!("error: {message}");
        std::process::exit(1);
    }
    if let Some(path) = yuv_path {
        outputs.sort_by_key(|(o, _)| *o);
        match std::fs::File::create(&path) {
            Ok(mut file) => {
                for (_, bytes) in outputs {
                    if let Err(error) = file.write_all(&bytes) {
                        eprintln!("error: {error}");
                        std::process::exit(1);
                    }
                }
            }
            Err(error) => {
                eprintln!("error: {error}");
                std::process::exit(1);
            }
        }
    }
    println!("complete");
}
