//! Decode a VP8 stream from an IVF or WebM file and print a checksum per
//! picture, in the protocol `decode_vp9` uses.
//!
//! usage: decode_vp8 FILE [--yuv OUT] [--headers] [--threads N] [--go-on]
//!
//! WebM is read through its first VP8 track. Hidden frames are `not output`.
//! `--threads N` decodes up to N frames at once (1 without it, 0 for as many as
//! keep all processors busy) and prints the same. The first damaged frame ends
//! it, unless `--go-on` is there: then it is `not decoded` and the next one is
//! looked at.

use std::io::Write;

use lite_encoder::codec::vp8::header::FrameHeader;
use lite_encoder::codec::vp8::Vp8Decoder;
use lite_encoder::demux::ivf::IvfReader;
use lite_encoder::demux::mkv::MkvDemuxer;
use lite_encoder::demux::Demuxer;
use lite_encoder::media::{Codec, Frame};

/// Mixes one 64-byte chunk into the MD5 state.
fn md5_chunk(state: &mut [u32; 4], chunk: &[u8; 64]) {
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
    let mut m = [0u32; 16];
    for (value, word) in m.iter_mut().zip(chunk.as_chunks::<4>().0) {
        *value = u32::from_le_bytes(*word);
    }
    let mut v = *state;
    // Four rounds of 16 steps, each with its own function and word order.
    // `f` is given B, C and D.
    let round = |v: &mut [u32; 4], first: usize, f: fn(u32, u32, u32) -> u32, times: usize, add: usize| {
        for i in 0..16 {
            let [a, b, c, d] = *v;
            let word = m[(times * i + add) % 16];
            let sum = f(b, c, d).wrapping_add(a).wrapping_add(K[first + i]).wrapping_add(word);
            *v = [d, b.wrapping_add(sum.rotate_left(S[first + i])), b, c];
        }
    };
    round(&mut v, 0, |b, c, d| (b & c) | (!b & d), 1, 0);
    round(&mut v, 16, |b, c, d| (d & b) | (!d & c), 5, 1);
    round(&mut v, 32, |b, c, d| b ^ c ^ d, 3, 5);
    round(&mut v, 48, |b, c, d| c ^ (b | !d), 7, 0);
    for (sum, value) in state.iter_mut().zip(v) {
        *sum = sum.wrapping_add(value);
    }
}

/// The MD5 of the parts one after the other.
fn md5<'a>(parts: impl Iterator<Item = &'a [u8]>) -> [u8; 16] {
    let mut state = [0x67452301u32, 0xefcdab89, 0x98badcfe, 0x10325476];
    // Bytes of a chunk that is not full yet.
    let mut pending = [0u8; 64];
    let mut filled = 0usize;
    let mut length = 0u64;
    for mut part in parts {
        length += part.len() as u64;
        if filled > 0 {
            let take = part.len().min(64 - filled);
            pending[filled..filled + take].copy_from_slice(&part[..take]);
            filled += take;
            part = &part[take..];
            if filled < 64 {
                continue;
            }
            md5_chunk(&mut state, &pending);
        }
        let (chunks, rest) = part.as_chunks::<64>();
        for chunk in chunks {
            md5_chunk(&mut state, chunk);
        }
        pending[..rest.len()].copy_from_slice(rest);
        filled = rest.len();
    }
    pending[filled] = 0x80;
    pending[filled + 1..].fill(0);
    if filled >= 56 {
        md5_chunk(&mut state, &pending);
        pending.fill(0);
    }
    pending[56..].copy_from_slice(&length.wrapping_mul(8).to_le_bytes());
    md5_chunk(&mut state, &pending);
    let mut out = [0u8; 16];
    for (bytes, value) in out.as_chunks_mut::<4>().0.iter_mut().zip(state) {
        *bytes = value.to_le_bytes();
    }
    out
}

fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

/// The Y, U and V rows, without stride padding.
fn frame_rows(frame: &Frame) -> impl Iterator<Item = &[u8]> {
    let (width, height) = (frame.width as usize, frame.height as usize);
    let sizes = [
        (width, height),
        (width.div_ceil(2), height.div_ceil(2)),
        (width.div_ceil(2), height.div_ceil(2)),
    ];
    (0..3).flat_map(move |p| {
        let (width, height) = sizes[p];
        frame.planes[p]
            .chunks(frame.strides[p])
            .take(height)
            .map(move |row| &row[..width])
    })
}

fn print_header(index: usize, header: &FrameHeader) {
    println!(
        "header {index}: {} version {} show_frame {} size {}x{} upscaling {:?} {:?} golden {:?} altref {:?} \
         sign_bias {:?} refresh_last {} keep_probabilities {} partitions {}",
        if header.is_key { "key" } else { "inter" },
        header.version,
        u8::from(header.shown),
        header.size.width,
        header.size.height,
        header.size.upscaling[0],
        header.size.upscaling[1],
        header.golden,
        header.altref,
        header.sign_bias[1..].iter().map(|&bias| u8::from(bias)).collect::<Vec<_>>(),
        u8::from(header.refreshes_last),
        u8::from(header.keeps_probabilities),
        header.partitions.len(),
    );
    println!("header {index}: {:?} {:?} {:?}", header.filter, header.quantizer, header.segmentation);
    println!(
        "header {index}: not_skipped {:?} intra {} last {} golden {} first partition {} bytes, the others {:?}",
        header.not_skipped,
        header.intra,
        header.last,
        header.golden_not_altref,
        header.first_partition.len(),
        header.partitions.iter().map(|place| place.len()).collect::<Vec<_>>(),
    );
}

/// Opens an IVF or WebM file by its first bytes. Returns the reader and the
/// number of the track to decode.
fn open(data: Vec<u8>) -> Result<(Box<dyn Demuxer>, u32), lite_encoder::Error> {
    let reader: Box<dyn Demuxer> = if data.starts_with(b"DKIF") {
        Box::new(IvfReader::from_bytes(data.into())?)
    } else {
        Box::new(MkvDemuxer::from_bytes(data.into())?)
    };
    let track = reader.tracks().iter().find(|track| track.codec == Codec::Vp8).map(|track| track.id.0);
    match track {
        Some(track) => Ok((reader, track)),
        None => Err(lite_encoder::Error::Demux("no VP8 track".into())),
    }
}

fn fail(message: impl std::fmt::Display) -> ! {
    eprintln!("error: {message}");
    std::process::exit(1);
}

fn main() {
    let mut args = std::env::args().skip(1);
    let Some(path) = args.next() else {
        fail("usage: decode_vp8 FILE [--yuv OUT] [--headers] [--threads N] [--go-on]");
    };
    let mut yuv: Option<String> = None;
    let (mut headers, mut goes_on) = (false, false);
    let mut threads = 1usize;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--yuv" => match args.next() {
                Some(name) => yuv = Some(name),
                None => fail("--yuv needs a file name"),
            },
            "--threads" => match args.next().and_then(|count| count.parse().ok()) {
                Some(count) => threads = count,
                None => fail("--threads needs a number"),
            },
            "--headers" => headers = true,
            "--go-on" => goes_on = true,
            other => fail(format!("unknown argument {other}")),
        }
    }

    let data = std::fs::read(path).unwrap_or_else(|error| fail(error));
    let (mut reader, track) = open(data).unwrap_or_else(|error| fail(error));
    let mut yuv = yuv.map(|name| {
        let file = std::fs::File::create(name).unwrap_or_else(|error| fail(error));
        std::io::BufWriter::new(file)
    });
    let mut decoder = Vp8Decoder::with_threads(threads);
    let (mut pictures, mut outputs) = (0usize, 0usize);
    // Why the file ends early. What was read before that comes out first.
    let mut end = Ok(());
    let mut ended = false;
    loop {
        // Hands in packets until the oldest one is done.
        let finished = loop {
            if let Some(finished) = decoder.take_finished() {
                break Some(finished);
            }
            if ended {
                break decoder.wait();
            }
            match reader.read_packet() {
                Ok(Some(packet)) if packet.track.0 == track => decoder.start(&packet.data),
                Ok(Some(_)) => {}
                Ok(None) => ended = true,
                Err(error) => {
                    ended = true;
                    end = Err(error);
                }
            }
        };
        let Some(result) = finished else {
            break;
        };
        if let Some(header) = decoder.header().filter(|_| headers) {
            print_header(pictures, header);
        }
        match result {
            Ok(None) => println!("picture {pictures} not output"),
            Ok(Some(frame)) => {
                println!("picture {pictures} output {outputs} md5 {}", hex(&md5(frame_rows(&frame))));
                if let Some(file) = yuv.as_mut() {
                    let written = frame_rows(&frame).try_for_each(|row| file.write_all(row));
                    if let Err(error) = written.and_then(|()| file.flush()) {
                        fail(error);
                    }
                }
                outputs += 1;
            }
            Err(error) if goes_on => println!("picture {pictures} not decoded: {error}"),
            Err(error) => fail(error),
        }
        pictures += 1;
    }
    if let Err(error) = end {
        fail(error);
    }
    println!("complete");
}
