//! Decode an AV1 stream from an IVF, Matroska, WebM or MP4 file and print a
//! checksum per frame.
//!
//! usage: decode_av1 FILE [--yuv OUT] [--headers] [--no-grain] [--threads N]
//!
//! Each frame gives `frame O WxH FORMAT md5 HEX`. FORMAT is ffmpeg's name of
//! the pixel format, and HEX the MD5 of the visible rows of Y, U and V, with
//! samples above 8 bits as 16-bit little-endian. The last line is
//! `complete`. `--headers` prints every frame header first. `--threads N`
//! decodes up to N frames at once (1 without it, 0 for as many as keep all
//! processors busy) and prints the same.

use std::io::Write;

use lite_encoder::codec::av1_decode::header::HeaderOutcome;
use lite_encoder::codec::av1_decode::{Av1Decoder, Av1Frame, ChromaFormat, HeaderWalker, Planes};
use lite_encoder::demux::mkv::MkvDemuxer;
use lite_encoder::demux::mp4::Mp4Demuxer;
use lite_encoder::demux::Demuxer;
use lite_encoder::media::Codec;
use lite_encoder::Error;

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
    type Mix = fn(u32, u32, u32) -> u32;
    let round = |v: &mut [u32; 4], first: usize, f: Mix, times: usize, add: usize| {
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

/// The size of a plane.
fn plane_size(frame: &Av1Frame, plane: usize) -> (usize, usize) {
    let (width, height) = (frame.width as usize, frame.height as usize);
    match (plane, frame.format) {
        (0, _) | (_, ChromaFormat::Yuv444) => (width, height),
        (_, ChromaFormat::Yuv422) => (width.div_ceil(2), height),
        (_, ChromaFormat::Yuv420) => (width.div_ceil(2), height.div_ceil(2)),
        (_, ChromaFormat::Monochrome) => (0, 0),
    }
}

/// ffmpeg's name of the pixel format.
fn format_name(frame: &Av1Frame) -> String {
    let name = match frame.format {
        ChromaFormat::Monochrome => "gray",
        ChromaFormat::Yuv420 => "yuv420p",
        ChromaFormat::Yuv422 => "yuv422p",
        ChromaFormat::Yuv444 => "yuv444p",
    };
    match frame.bit_depth {
        8 => name.to_string(),
        depth => format!("{name}{depth}le"),
    }
}

/// The visible samples as bytes: Y, then U, then V.
fn frame_bytes(frame: &Av1Frame) -> Vec<u8> {
    let mut out = Vec::new();
    for plane in 0..3 {
        let (width, height) = plane_size(frame, plane);
        if width == 0 {
            continue;
        }
        let stride = frame.strides[plane];
        match &frame.planes {
            Planes::Eight(planes) => {
                for row in planes[plane].chunks(stride).take(height) {
                    out.extend_from_slice(&row[..width]);
                }
            }
            Planes::Deep(planes) => {
                for row in planes[plane].chunks(stride).take(height) {
                    out.extend(row[..width].iter().flat_map(|sample| sample.to_le_bytes()));
                }
            }
        }
    }
    out
}

/// The frames of an IVF file: a header that holds its own length, then for
/// each frame its size, eight bytes of time and its data.
fn read_ivf(data: &[u8]) -> Result<Vec<Vec<u8>>, Error> {
    let damaged = |what: &str| Error::Demux(format!("IVF {what}"));
    if data.len() < 32 {
        return Err(damaged("header is cut off"));
    }
    if &data[8..12] != b"AV01" {
        return Err(damaged("file does not hold AV1"));
    }
    let start = usize::from(u16::from_le_bytes([data[6], data[7]]));
    let mut rest = data.get(start..).ok_or_else(|| damaged("header is cut off"))?;
    let mut units = Vec::new();
    while let Some((header, after)) = rest.split_first_chunk::<12>() {
        let size = u32::from_le_bytes([header[0], header[1], header[2], header[3]]) as usize;
        if size > after.len() {
            return Err(damaged("frame is cut off"));
        }
        let (unit, after) = after.split_at(size);
        units.push(unit.to_vec());
        rest = after;
    }
    Ok(units)
}

/// The temporal units of a file, and the configuration of its AV1 track. An
/// IVF file has none.
fn open(data: Vec<u8>) -> Result<(Vec<u8>, Vec<Vec<u8>>), Error> {
    if data.starts_with(b"DKIF") {
        return Ok((Vec::new(), read_ivf(&data)?));
    }
    let mut reader: Box<dyn Demuxer> = if data.starts_with(&[0x1a, 0x45, 0xdf, 0xa3]) {
        Box::new(MkvDemuxer::from_bytes(data.into())?)
    } else {
        Box::new(Mp4Demuxer::from_bytes(data.into())?)
    };
    let Some(track) = reader.tracks().iter().find(|track| track.codec == Codec::Av1) else {
        return Err(Error::Demux("no AV1 track".into()));
    };
    let (id, config) = (track.id, track.extra_data.clone());
    let mut units = Vec::new();
    while let Some(packet) = reader.read_packet()? {
        if packet.track == id {
            units.push(packet.data.to_vec());
        }
    }
    Ok((config, units))
}

/// Prints every frame header of the stream.
fn print_headers(units: &[Vec<u8>]) -> Result<(), Error> {
    let mut walker = HeaderWalker::new();
    let mut index = 0;
    for unit in units {
        for header in walker.read(unit)? {
            match header {
                HeaderOutcome::ShowExisting { slot, .. } => {
                    println!("header {index}: shows slot {slot}");
                }
                HeaderOutcome::Frame(header) => println!("header {index}: {header:?}"),
            }
            index += 1;
        }
    }
    Ok(())
}

fn fail(message: impl std::fmt::Display) -> ! {
    eprintln!("error: {message}");
    std::process::exit(1);
}

fn main() {
    let mut path = None;
    let mut yuv = None;
    let (mut headers, mut film_grain) = (false, true);
    let mut threads = 1;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--yuv" => {
                let Some(name) = args.next() else {
                    fail("--yuv needs a file name");
                };
                yuv = Some(std::fs::File::create(name).unwrap_or_else(|error| fail(error)));
            }
            "--headers" => headers = true,
            "--no-grain" => film_grain = false,
            "--threads" => match args.next().and_then(|count| count.parse().ok()) {
                Some(count) => threads = count,
                None => fail("--threads needs a number"),
            },
            other if other.starts_with("--") || path.is_some() => {
                fail(format!("unknown argument {other}"));
            }
            _ => path = Some(arg),
        }
    }
    let Some(path) = path else {
        fail("usage: decode_av1 FILE [--yuv OUT] [--headers] [--no-grain] [--threads N]");
    };
    let data = std::fs::read(path).unwrap_or_else(|error| fail(error));
    let (config, units) = open(data).unwrap_or_else(|error| fail(error));
    if headers {
        print_headers(&units).unwrap_or_else(|error| fail(error));
    }
    let mut decoder = Av1Decoder::with_threads(threads);
    if !config.is_empty() {
        decoder.configure(&config).unwrap_or_else(|error| fail(error));
    }
    decoder.set_film_grain(film_grain);
    let mut outputs = 0usize;
    let mut units = units.iter();
    loop {
        // With threads, frames come later than their unit, and the last ones
        // only when the decoder is asked for them.
        let (frames, is_end) = match units.next() {
            Some(unit) => (decoder.decode(unit), false),
            None => (decoder.flush(), true),
        };
        let frames = frames.unwrap_or_else(|error| fail(error));
        if is_end && frames.is_empty() {
            break;
        }
        for frame in &frames {
            let bytes = frame_bytes(frame);
            let sum = hex(&md5(std::iter::once(&bytes[..])));
            let (width, height) = (frame.width, frame.height);
            println!("frame {outputs} {width}x{height} {} md5 {sum}", format_name(frame));
            if let Some(Err(error)) = yuv.as_mut().map(|file| file.write_all(&bytes)) {
                fail(error);
            }
            outputs += 1;
        }
    }
    println!("complete");
}
