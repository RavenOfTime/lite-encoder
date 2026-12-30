//! AV1 decoding tests.
//!
//! Fixtures are documented in `tests/fixtures/README.md`. The expected MD5s
//! are those of libdav1d's pictures (ffmpeg 8.1), Y then U then V, with
//! samples above 8 bits as 16-bit little-endian. Changes to the streams
//! below follow the syntax of the AV1 specification, sections 5.3 to 5.9.

use lite_encoder::codec::av1_decode::header::{FrameType, HeaderOutcome};
use lite_encoder::codec::av1_decode::{Av1Decoder, Av1Frame, ChromaFormat, HeaderWalker, Planes};
use lite_encoder::demux::mp4::Mp4Demuxer;
use lite_encoder::demux::Demuxer;
use lite_encoder::media::Codec;
use lite_encoder::Error;

const DEFAULT: &[u8] = include_bytes!("fixtures/av1-default-176x144.ivf");
const TEN_BIT: &[u8] = include_bytes!("fixtures/av1-10bit-272x176.ivf");
const GRAIN: &[u8] = include_bytes!("fixtures/av1-grain-176x144.ivf");
const LOSSLESS: &[u8] = include_bytes!("fixtures/av1-lossless-77x59.ivf");
const SCREEN: &[u8] = include_bytes!("fixtures/av1-screen-208x144.ivf");
const SUPERRES: &[u8] = include_bytes!("fixtures/av1-superres-240x136.ivf");
const MP4: &[u8] = include_bytes!("fixtures/mp4-av1-opus.mp4");

const DEFAULT_MD5S: [&str; 3] = [
    "82ca78d814da0e5c65d65c041ff9d34b",
    "7100bf7f9ee5c39ad23a10c53a88606c",
    "1a5690cdb4b2bd9588ee0ac165d23a80",
];

/// The MD5 of `data` (RFC 1321).
fn md5(mut data: Vec<u8>) -> String {
    const SHIFTS: [[u32; 4]; 4] =
        [[7, 12, 17, 22], [5, 9, 14, 20], [4, 11, 16, 23], [6, 10, 15, 21]];
    let bits = data.len() as u64 * 8;
    data.push(0x80);
    data.resize(data.len().next_multiple_of(64), 0);
    if data.len() as u64 * 8 < bits + 72 {
        data.resize(data.len() + 64, 0);
    }
    let end = data.len() - 8;
    data[end..].copy_from_slice(&bits.to_le_bytes());
    let mut state = [0x67452301u32, 0xefcdab89, 0x98badcfe, 0x10325476];
    for chunk in data.as_chunks::<64>().0 {
        let words = chunk.as_chunks::<4>().0;
        let [mut a, mut b, mut c, mut d] = state;
        for i in 0..64 {
            let (mix, word) = match i / 16 {
                0 => (b & c | !b & d, i),
                1 => (d & b | !d & c, 5 * i + 1),
                2 => (b ^ c ^ d, 3 * i + 5),
                _ => (c ^ (b | !d), 7 * i),
            };
            // The constants are the sines of 1, 2, 3 and so on.
            let sine = (((i + 1) as f64).sin().abs() * 4294967296.0) as u32;
            let word = u32::from_le_bytes(words[word % 16]);
            let sum = a.wrapping_add(mix).wrapping_add(sine).wrapping_add(word);
            let next = b.wrapping_add(sum.rotate_left(SHIFTS[i / 16][i % 4]));
            (a, d, c, b) = (d, c, b, next);
        }
        for (total, value) in state.iter_mut().zip([a, b, c, d]) {
            *total = total.wrapping_add(value);
        }
    }
    state.iter().flat_map(|word| word.to_le_bytes()).map(|byte| format!("{byte:02x}")).collect()
}

fn frame_md5(frame: &Av1Frame) -> String {
    let (width, height) = (frame.width as usize, frame.height as usize);
    // Each plane as bytes, with how many there are for a sample.
    let (planes, size) = match &frame.planes {
        Planes::Eight(planes) => (planes.clone(), 1),
        Planes::Deep(planes) => {
            let bytes = |plane: &Vec<u16>| plane.iter().flat_map(|s| s.to_le_bytes()).collect();
            (planes.each_ref().map(bytes), 2)
        }
    };
    assert_eq!(size, if frame.bit_depth > 8 { 2 } else { 1 });
    let mut bytes = Vec::new();
    for (plane, samples) in planes.iter().enumerate() {
        let (x_step, y_step) = match (plane, frame.format) {
            (0, _) | (_, ChromaFormat::Yuv444) => (1, 1),
            (_, ChromaFormat::Yuv422) => (2, 1),
            (_, ChromaFormat::Yuv420) => (2, 2),
            (_, ChromaFormat::Monochrome) => continue,
        };
        let (width, height) = (width.div_ceil(x_step), height.div_ceil(y_step));
        for row in samples.chunks(frame.strides[plane] * size).take(height) {
            bytes.extend_from_slice(&row[..width * size]);
        }
    }
    md5(bytes)
}

/// The temporal units of an IVF file.
fn units(file: &[u8]) -> Vec<Vec<u8>> {
    let mut rest = &file[32..];
    let mut units = Vec::new();
    while let Some((header, after)) = rest.split_first_chunk::<12>() {
        let size = u32::from_le_bytes([header[0], header[1], header[2], header[3]]);
        let (unit, after) = after.split_at(size as usize);
        units.push(unit.to_vec());
        rest = after;
    }
    units
}

/// Decodes a temporal unit that shows one picture.
fn decode_one(decoder: &mut Av1Decoder, unit: &[u8]) -> Av1Frame {
    let mut frames = decoder.decode(unit).unwrap();
    assert_eq!(frames.len(), 1);
    frames.remove(0)
}

fn decode_error(decoder: &mut Av1Decoder, unit: &[u8]) -> String {
    match decoder.decode(unit) {
        Err(Error::Decode(message)) => message,
        other => panic!("expected a decode error, got {other:?}"),
    }
}

fn check(file: &[u8], (width, height): (u32, u32), bit_depth: u8, expected: &[&str]) {
    let mut decoder = Av1Decoder::new();
    let units = units(file);
    assert_eq!(units.len(), expected.len());
    for (i, (unit, want)) in units.iter().zip(expected).enumerate() {
        let frame = decode_one(&mut decoder, unit);
        assert_eq!((frame.width, frame.height, frame.bit_depth), (width, height, bit_depth));
        assert_eq!(frame.format, ChromaFormat::Yuv420);
        assert_eq!(frame_md5(&frame), *want, "frame {i}");
    }
}

/// The name ffmpeg has for the format of a picture.
fn format_name(frame: &Av1Frame) -> String {
    let format = match frame.format {
        ChromaFormat::Monochrome => "gray",
        ChromaFormat::Yuv420 => "yuv420p",
        ChromaFormat::Yuv422 => "yuv422p",
        ChromaFormat::Yuv444 => "yuv444p",
    };
    match frame.bit_depth {
        8 => format.to_string(),
        depth => format!("{format}{depth}le"),
    }
}

/// Decodes fixtures with inter frames and compares every picture with the
/// list of what libdav1d makes of them: a line `FILE SIZE FORMAT MD5` for
/// each. Returns how many lines the list has for these files.
fn check_listed(is_wanted: impl Fn(&str) -> bool) -> usize {
    let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
    let list = std::fs::read_to_string(format!("{folder}/av1-inter-md5s.txt")).unwrap();
    let name = |line: &&str| line.split(' ').next().unwrap().to_string();
    let lines: Vec<&str> = list.lines().filter(|line| is_wanted(&name(line))).collect();
    for expected in lines.chunk_by(|a, b| name(a) == name(b)) {
        let file = name(&expected[0]);
        let mut decoder = Av1Decoder::new();
        let mut shown = Vec::new();
        for unit in units(&std::fs::read(format!("{folder}/{file}")).unwrap()) {
            for frame in decoder.decode(&unit).unwrap_or_else(|error| panic!("{file}: {error}")) {
                let (size, format) = ((frame.width, frame.height), format_name(&frame));
                shown.push(format!("{file} {}x{} {format} {}", size.0, size.1, frame_md5(&frame)));
            }
        }
        let wrong = shown.iter().zip(expected).position(|(shown, expected)| shown != expected);
        assert_eq!(wrong, None, "the first wrong picture of {file}");
        assert_eq!(shown.len(), expected.len(), "{file}");
    }
    lines.len()
}

/// The OBUs of a temporal unit: type, extension byte and payload. All have a
/// size field, as libaom writes them.
fn obus(unit: &[u8]) -> Vec<(u8, Option<u8>, Vec<u8>)> {
    let mut rest = unit;
    let mut obus = Vec::new();
    while let [header, after @ ..] = rest {
        assert_eq!(header & 2, 2, "no size field");
        let (extension, mut after) = match header & 4 {
            0 => (None, after),
            _ => (Some(after[0]), &after[1..]),
        };
        let (mut size, mut shift) = (0usize, 0);
        loop {
            size |= usize::from(after[0] & 127) << shift;
            shift += 7;
            let more = after[0] & 128 != 0;
            after = &after[1..];
            if !more {
                break;
            }
        }
        obus.push((header >> 3 & 15, extension, after[..size].to_vec()));
        rest = &after[size..];
    }
    obus
}

/// An OBU with a size field of two bytes.
fn obu(obu_type: u8, extension: Option<u8>, payload: &[u8]) -> Vec<u8> {
    let mut out = vec![obu_type << 3 | 2 | if extension.is_some() { 4 } else { 0 }];
    out.extend(extension);
    out.extend([(payload.len() & 127) as u8 | 128, (payload.len() >> 7) as u8]);
    out.extend_from_slice(payload);
    out
}

/// Puts a temporal unit together again after a change to its OBUs.
fn changed(unit: &[u8], change: impl Fn(u8, Option<u8>, Vec<u8>) -> Vec<u8>) -> Vec<u8> {
    obus(unit).into_iter().flat_map(|(t, ext, payload)| change(t, ext, payload)).collect()
}

/// Overwrites `count` bits from bit `at` on.
fn set_bits(data: &mut [u8], at: usize, count: usize, value: u32) {
    for i in 0..count {
        let (byte, bit) = ((at + i) / 8, 7 - (at + i) % 8);
        data[byte] = data[byte] & !(1 << bit) | ((value >> (count - 1 - i) & 1) as u8) << bit;
    }
}

const SEQUENCE_HEADER: u8 = 1;
const FRAME: u8 = 6;

#[test]
fn default_tools_match_libdav1d() {
    check(DEFAULT, (176, 144), 8, &DEFAULT_MD5S);
}

#[test]
fn ten_bits_with_large_superblocks_and_deltas_match_libdav1d() {
    let expected = ["a0bc9e4ebde27ce4ea655fff60017d60", "9f087fcb6cbd610345d361ac59238977"];
    check(TEN_BIT, (272, 176), 10, &expected);
}

#[test]
fn film_grain_matches_libdav1d() {
    let expected = ["5538b0b462a647889168df3105dba1bc", "ef277b5667fbea4beb4efe5b33b7e527"];
    check(GRAIN, (176, 144), 8, &expected);
}

#[test]
fn film_grain_can_be_left_out() {
    let expected = ["d8b01659eeb5a3ed83cb30ad7433b79a", "efafc24ca4ff5f6f364d0899a3d954d5"];
    let mut decoder = Av1Decoder::new();
    decoder.set_film_grain(false);
    for (unit, want) in units(GRAIN).iter().zip(expected) {
        assert_eq!(frame_md5(&decode_one(&mut decoder, unit)), want);
    }
}

#[test]
fn lossless_frames_of_an_odd_size_match_libdav1d() {
    let expected = ["9e1783c7b550bba39085a732aae78b42", "02bd83416ed0e8f05d49db3a7d9ab521"];
    check(LOSSLESS, (77, 59), 8, &expected);
}

#[test]
fn screen_content_tools_match_libdav1d() {
    check(SCREEN, (208, 144), 8, &["14e7d6e4273e9ab67481e6017e35ddab"]);
}

#[test]
fn super_resolution_and_restoration_match_libdav1d() {
    let expected = ["63abd02bd6ad2689c61f6ab28183ceba", "87636f72005e37fee27f63e896b57e08"];
    check(SUPERRES, (240, 136), 8, &expected);
}

#[test]
fn inter_frames_match_libdav1d() {
    assert_eq!(check_listed(|file| !file.starts_with("av1-random/")), 94);
}

#[test]
fn random_streams_match_libdav1d() {
    assert_eq!(check_listed(|file| file.starts_with("av1-random/")), 200);
}

#[test]
fn an_mp4_track_matches_libdav1d() {
    let mut reader = Mp4Demuxer::from_bytes(MP4.to_vec().into()).unwrap();
    let track = reader.tracks().iter().find(|track| track.codec == Codec::Av1).unwrap();
    let (id, config) = (track.id, track.extra_data.clone());
    let mut packets = Vec::new();
    while let Some(packet) = reader.read_packet().unwrap() {
        if packet.track == id {
            packets.push(packet.data.to_vec());
        }
    }
    let mut decoder = Av1Decoder::with_config(&config).unwrap();
    let first = decode_one(&mut decoder, &packets[0]);
    assert_eq!((first.width, first.height), (128, 96));
    let mut md5s = vec![frame_md5(&first)];
    md5s.extend(packets[1..].iter().map(|packet| frame_md5(&decode_one(&mut decoder, packet))));
    assert_eq!(md5s[..2], ["6bae6402e483695932e65d575c387ec1", "30d964981373c9da93a8456c4e476d9d"]);
    // All 40 frames: the MD5 of the list of their MD5s, one on each line.
    let list: String = md5s.iter().map(|md5| format!("{md5}\n")).collect();
    assert_eq!((md5s.len(), md5(list.into_bytes()).as_str()), (40, "c4854bb9a9919d1496122c141c15adcb"));
    // An inter frame without the key frame before it is an error, and a key
    // frame gets the decoder going again.
    let mut decoder = Av1Decoder::with_config(&config).unwrap();
    let error = decode_error(&mut decoder, &packets[1]);
    assert!(error.contains("empty"), "{error}");
    assert_eq!(decode_one(&mut decoder, &packets[0]), first);
    // The headers can be read without decoding anything.
    let mut walker = HeaderWalker::new();
    let mut types = Vec::new();
    for packet in &packets {
        for header in walker.read(packet).unwrap() {
            if let HeaderOutcome::Frame(header) = header {
                types.push(header.frame_type);
            }
        }
    }
    assert_eq!(types[0], FrameType::Key);
    assert!(types.contains(&FrameType::Inter));
}

#[test]
fn damage_gives_an_error_and_the_next_unit_decodes() {
    let units = units(DEFAULT);
    let mut decoder = Av1Decoder::new();
    // The first two bytes are the temporal delimiter.
    for cut in [3, 5, 20, 100, units[0].len() - 1] {
        assert!(decoder.decode(&units[0][..cut]).is_err(), "cut at {cut}");
        assert_eq!(frame_md5(&decode_one(&mut decoder, &units[1])), DEFAULT_MD5S[1]);
    }
    // One wrong byte in the middle of the tile shifts everything after it.
    let mut damaged = units[0].clone();
    let middle = damaged.len() / 2;
    damaged[middle] ^= 0x55;
    let intact = decode_one(&mut decoder, &units[0]);
    assert!(decoder.decode(&damaged).map_or(true, |frames| frames[0] != intact));
    assert_eq!(decode_one(&mut decoder, &units[0]), intact);
}

#[test]
fn a_frame_needs_a_sequence_header() {
    let unit = &units(DEFAULT)[0];
    let without = changed(unit, |t, extension, payload| match t {
        SEQUENCE_HEADER => Vec::new(),
        _ => obu(t, extension, &payload),
    });
    let error = decode_error(&mut Av1Decoder::new(), &without);
    assert!(error.contains("sequence header"), "{error}");
}

#[test]
fn obus_that_are_not_needed_are_skipped() {
    let unit = &units(DEFAULT)[0];
    let more = changed(unit, |t, extension, payload| {
        // Metadata, padding and a reserved type before every OBU.
        let others = [obu(5, None, &[1, 2, 3, 128]), obu(15, None, &[0; 9]), obu(9, None, &[7])];
        [others.concat(), obu(t, extension, &payload)].concat()
    });
    assert_eq!(frame_md5(&decode_one(&mut Av1Decoder::new(), &more)), DEFAULT_MD5S[0]);
    // The last OBU may leave its size out.
    let mut without_size = changed(unit, |t, extension, payload| match t {
        FRAME => [&[FRAME << 3][..], &payload].concat(),
        _ => obu(t, extension, &payload),
    });
    assert_eq!(frame_md5(&decode_one(&mut Av1Decoder::new(), &without_size)), DEFAULT_MD5S[0]);
    // A forbidden bit, and a tile list.
    without_size[0] |= 0x80;
    decode_error(&mut Av1Decoder::new(), &without_size);
    let tile_list = [obu(8, None, &[0; 8]), unit.clone()].concat();
    decode_error(&mut Av1Decoder::new(), &tile_list);
}

#[test]
fn only_the_highest_spatial_layer_is_shown() {
    // Two key frames of one temporal unit, as layers 0 and 1.
    let units = units(DEFAULT);
    let layers = |ids: [u8; 2]| {
        let mut out = Vec::new();
        for (unit, id) in units.iter().zip(ids) {
            for (t, _, payload) in obus(unit) {
                // One temporal delimiter is enough.
                if t != 2 || out.is_empty() {
                    let extension = (t == FRAME).then_some(id << 3);
                    out.extend(obu(t, extension, &payload));
                }
            }
        }
        out
    };
    let mut decoder = Av1Decoder::new();
    assert_eq!(frame_md5(&decode_one(&mut decoder, &layers([0, 1]))), DEFAULT_MD5S[1]);
    assert_eq!(frame_md5(&decode_one(&mut decoder, &layers([1, 0]))), DEFAULT_MD5S[0]);
}

#[test]
fn layers_outside_the_operating_point_are_dropped() {
    let unit = &units(DEFAULT)[0];
    // Operating point 0 with temporal layer 0 and spatial layer 0 only.
    let with_layer = |id: u8| {
        changed(unit, |t, _, mut payload| match t {
            SEQUENCE_HEADER => {
                // seq_profile, still_picture, reduced header, timing info,
                // display delay and the number of operating points: 12 bits.
                set_bits(&mut payload, 12, 12, 0x101);
                obu(t, None, &payload)
            }
            FRAME => obu(t, Some(id), &payload),
            _ => obu(t, None, &payload),
        })
    };
    let mut decoder = Av1Decoder::new();
    assert_eq!(frame_md5(&decode_one(&mut decoder, &with_layer(0))), DEFAULT_MD5S[0]);
    assert_eq!(decoder.decode(&with_layer(1 << 3)).unwrap(), []);
    assert_eq!(decoder.decode(&with_layer(1 << 5)).unwrap(), []);
}

#[test]
fn an_oversized_frame_is_refused_before_it_takes_memory() {
    let unit = &units(DEFAULT)[0];
    let with_size = |side: u32| {
        changed(unit, |t, extension, payload| {
            if t != SEQUENCE_HEADER {
                return obu(t, extension, &payload);
            }
            let mut bits: Vec<bool> =
                payload.iter().flat_map(|b| (0..8).rev().map(move |i| b >> i & 1 == 1)).collect();
            // After 29 bits of profile and operating point come the lengths
            // of width and height, less one, and then those two, less one.
            // Both become 16 bits long.
            let length =
                |at: usize| 1 + bits[at..at + 4].iter().fold(0, |n, &b| 2 * n + usize::from(b));
            let old_size = length(29) + length(33);
            let size = || (0..16).rev().map(|i| (side - 1) >> i & 1 == 1);
            let new: Vec<bool> = [true; 8].into_iter().chain(size()).chain(size()).collect();
            bits.splice(29..37 + old_size, new);
            // The zeros after the trailing one go up to a whole byte.
            bits.truncate(bits.iter().rposition(|bit| *bit).unwrap() + 1);
            bits.resize(bits.len().next_multiple_of(8), false);
            let byte = |bits: &[bool; 8]| bits.iter().fold(0, |n, &b| n << 1 | u8::from(b));
            let bytes: Vec<u8> = bits.as_chunks::<8>().0.iter().map(byte).collect();
            obu(t, extension, &bytes)
        })
    };
    // The frames take their size from the sequence header.
    for side in [65536, 16384] {
        let error = decode_error(&mut Av1Decoder::new(), &with_size(side));
        assert!(error.contains(&side.to_string()), "{error}");
    }
}
