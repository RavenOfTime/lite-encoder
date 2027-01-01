//! MPEG-1 and MPEG-2 video against what ffmpeg makes of the same streams, and
//! what becomes of streams that are cut, joined or damaged. How the streams
//! were made and compared: `fixtures/README.md`.

use std::time::Duration;

use lite_encoder::codec::h264::scan::Scan;
use lite_encoder::codec::mpeg2::decoder::Frontend;
use lite_encoder::codec::mpeg2::header::{start, PictureKind};
use lite_encoder::codec::mpeg2::output::Shown;
use lite_encoder::codec::mpeg2::units::{access_units, units};
use lite_encoder::media::Frame;

/// Fields in frames, with everything ffmpeg can switch on.
const TV: &[u8] = include_bytes!("fixtures/mpeg2-tv.m2v");
/// Random macroblocks: pictures that are fields, of every kind.
const FIELDS: &[u8] = include_bytes!("fixtures/mpeg2-fields.m2v");
/// The same without B pictures, but with dual prime prediction.
const DUAL: &[u8] = include_bytes!("fixtures/mpeg2-dual.m2v");
/// The same in 4:2:2, with matrices that change.
const C422: &[u8] = include_bytes!("fixtures/mpeg2-422.m2v");
/// The same in MPEG-1.
const MPEG1: &[u8] = include_bytes!("fixtures/mpeg1.m1v");
/// MPEG-1 pictures of nothing but means.
const MEANS: &[u8] = include_bytes!("fixtures/mpeg1-dc.m1v");

const ALL: [(&str, &[u8]); 6] = [
    ("tv", TV),
    ("fields", FIELDS),
    ("dual", DUAL),
    ("422", C422),
    ("mpeg1", MPEG1),
    ("means", MEANS),
];

fn crc32(frame: &Frame) -> u32 {
    !frame.planes.iter().flatten().fold(!0, |crc, &byte| {
        (0..8).fold(crc ^ u32::from(byte), |crc: u32, _| {
            if crc & 1 == 1 { crc >> 1 ^ 0xedb8_8320 } else { crc >> 1 }
        })
    })
}

/// Decodes access units; the time of each is its number in milliseconds.
fn decode(mut decoder: Frontend, units: &[&[u8]]) -> Vec<Shown> {
    let mut frames = Vec::new();
    for (number, unit) in units.iter().enumerate() {
        frames.extend(decoder.decode_shown(unit, Duration::from_millis(number as u64)).unwrap());
    }
    frames.extend(decoder.flush_shown().unwrap());
    frames
}

fn decode_stored(stream: &[u8]) -> Vec<Shown> {
    decode(Frontend::new().keep_chroma(), &access_units(stream))
}

fn checksums(frames: &[Shown]) -> Vec<u32> {
    frames.iter().map(|shown| crc32(&shown.frame)).collect()
}

fn times(frames: &[Shown]) -> Vec<u128> {
    frames.iter().map(|shown| shown.frame.pts.as_millis()).collect()
}

/// A stream without the units that `is_lost` picks by their number and code.
fn without(stream: &[u8], is_lost: impl Fn(usize, u8) -> bool) -> Vec<u8> {
    let kept = units(stream).enumerate().filter(|(number, unit)| !is_lost(*number, unit.code));
    kept.flat_map(|(_, unit)| stream[unit.at..unit.end].iter().copied()).collect()
}

#[test]
fn every_picture_is_as_ffmpeg_has_it() {
    #[rustfmt::skip]
    let expected: [&[u32]; 6] = [
        &[
            0xe4af_7099, 0x9282_1727, 0xf311_74e6, 0x8463_4b05, 0x8b5d_7e2a, 0x0fc9_5f82, 0x3263_3b7a,
            0x00e6_06d0, 0x9351_13dd, 0xd5b6_4b93, 0x33cf_4e8e, 0xa836_3fea, 0x5f11_77fb, 0xda4a_cd07,
        ],
        &[
            0x462f_de7b, 0x9b98_7417, 0x28b4_ad87, 0x592a_2ed8, 0xff58_3aa6, 0xa9b7_787d, 0xe9a3_6728,
        ],
        &[
            0x8e63_0159, 0x1a02_d103, 0x32b0_37a5, 0xe46b_abbd, 0xcdf6_279e, 0x47ee_fdfb,
        ],
        &[
            0x3a0b_98c5, 0xd132_d645, 0x8700_a14e, 0xa91b_f3a4, 0xde4d_4987, 0x1e8e_89c1,
        ],
        &[
            0xa7d2_e1dc, 0x4c83_9fd6, 0x08c4_2165, 0x6910_1343, 0xa057_9c63, 0x916c_3f72, 0x2e05_052a,
        ],
        &[
            0x7420_8072, 0x3afc_03c7,
        ],
    ];
    for ((name, stream), expected) in ALL.into_iter().zip(expected) {
        let frames = decode_stored(stream);
        assert_eq!(checksums(&frames), *expected, "{name}");
        assert!(frames.iter().all(|shown| shown.frame.concealed_macroblocks == 0), "{name}");
    }
}

#[test]
fn several_threads_change_nothing() {
    let joined: Vec<u8> = ALL.iter().flat_map(|(_, stream)| stream.iter().copied()).collect();
    for stream in ALL.map(|(_, stream)| stream).into_iter().chain([&joined[..]]) {
        let units = access_units(stream);
        let expected = decode(Frontend::new(), &units);
        for threads in [2, 3, 8, 0] {
            let frames = decode(Frontend::with_threads(threads), &units);
            assert_eq!(checksums(&frames), checksums(&expected), "{threads} threads");
            assert_eq!(times(&frames), times(&expected), "{threads} threads");
        }
    }
}

#[test]
fn frames_come_in_the_order_they_are_shown_with_their_times_and_scans() {
    // Sent as I P B B P B B and so on.
    let frames = decode_stored(TV);
    assert_eq!(times(&frames), [0, 2, 3, 1, 5, 6, 4, 8, 9, 7, 11, 12, 10, 13]);
    assert!(frames.iter().all(|shown| shown.scan == Scan::TopFieldFirst));

    // Of two fields, the first one says what the frame is.
    let frames = decode_stored(FIELDS);
    assert_eq!(times(&frames), [0, 2, 3, 4, 1, 5, 6]);
    assert!(frames.iter().all(|shown| shown.scan == Scan::BottomFieldFirst));
    assert_eq!(frames[0].kind, PictureKind::Intra);
    assert_eq!(frames[1].kind, PictureKind::Bidirectional);

    let frames = decode_stored(MPEG1);
    assert!(frames.iter().all(|shown| shown.scan == Scan::Progressive));
}

#[test]
fn the_two_fields_of_a_frame_can_come_apart() {
    let units: Vec<&[u8]> = access_units(FIELDS);
    let mut parts = Vec::new();
    for unit in &units {
        let pictures: Vec<usize> = self::units(unit)
            .filter(|unit| unit.code == start::PICTURE)
            .map(|unit| unit.at)
            .skip(1)
            .collect();
        let middle = pictures.first().copied().unwrap_or(unit.len());
        parts.extend([&unit[..middle], &unit[middle..]]);
    }
    parts.retain(|part| !part.is_empty());
    assert!(parts.len() > units.len());
    let frames = decode(Frontend::new(), &parts);
    assert_eq!(checksums(&frames), checksums(&decode(Frontend::new(), &units)));
}

#[test]
fn a_frame_without_its_second_field_has_the_lines_of_the_first_twice() {
    let units = access_units(FIELDS);
    let second = self::units(units[0]).filter(|unit| unit.code == start::PICTURE).nth(1).unwrap();
    // Alone, and with something after it that is not the other field.
    for count in [1, units.len()] {
        let mut units = units[..count].to_vec();
        units[0] = &units[0][..second.at];
        let whole = decode_stored(FIELDS);
        let frames = decode(Frontend::new(), &units);
        let (got, expected) = (&frames[0].frame, &whole[0].frame);
        // The bottom field came first.
        for (y, line) in got.planes[0].chunks(got.strides[0]).enumerate() {
            let kept = (y | 1) * expected.strides[0];
            assert_eq!(line, &expected.planes[0][kept..][..line.len()], "line {y}");
        }
        assert_eq!(frames.len(), if count == 1 { 1 } else { whole.len() });
    }
}

#[test]
fn a_stream_can_begin_anywhere() {
    let units = access_units(TV);
    let whole = decode(Frontend::new(), &units);
    // The second intra picture is the tenth to be shown. The two B pictures
    // sent behind it need the picture before it.
    let frames = decode(Frontend::new(), &units[1..]);
    let first = frames[0].frame.pts.as_millis() as usize + 1;
    assert_eq!(frames[0].kind, PictureKind::Intra);
    let expected: Vec<&Shown> =
        whole.iter().skip_while(|shown| shown.frame.pts.as_millis() as usize != first).collect();
    assert!(expected.len() > 2 && expected.len() < whole.len());
    assert_eq!(frames.len(), expected.len());
    for (got, expected) in frames.iter().zip(expected) {
        assert_eq!(crc32(&got.frame), crc32(&expected.frame));
    }
}

#[test]
fn another_size_in_the_middle_loses_no_frame() {
    let joined = [MPEG1, C422, TV].concat();
    let frames = decode(Frontend::new(), &access_units(&joined));
    let parts = [MPEG1, C422, TV].map(|stream| decode(Frontend::new(), &access_units(stream)));
    let expected: Vec<u32> = parts.iter().flat_map(|part| checksums(part)).collect();
    assert_eq!(checksums(&frames), expected);
}

#[test]
fn a_lost_slice_is_filled_from_the_picture_before() {
    let whole = decode_stored(TV);
    // The third row of the second picture sent, which is the fourth shown.
    let mut pictures = 0;
    let lost: Vec<usize> = units(TV)
        .enumerate()
        .filter(|(_, unit)| {
            pictures += usize::from(unit.code == start::PICTURE);
            pictures == 2 && unit.code == 3
        })
        .map(|(number, _)| number)
        .collect();
    assert_eq!(lost.len(), 1);
    let damaged = without(TV, |number, _| number == lost[0]);
    for threads in [1, 4] {
        let decoder = Frontend::with_threads(threads);
        let frames = decode(decoder, &access_units(&damaged));
        assert_eq!(frames.len(), whole.len());
        let frame = &frames[3].frame;
        // 98 samples are seven macroblocks.
        assert_eq!(frame.concealed_macroblocks, 7);
        let row = |frame: &Frame, row: usize| frame.planes[0][row * 16 * 98..][..16 * 98].to_vec();
        assert_eq!(row(frame, 2), row(&whole[0].frame, 2));
        assert_eq!(row(frame, 1), row(&whole[3].frame, 1));
        assert_eq!(row(frame, 3), row(&whole[3].frame, 3));
        // From the next intra picture on all is well again.
        assert_eq!(checksums(&frames)[9..], checksums(&whole)[9..]);
    }
}

/// A macroblock that turns out to be damaged may have left some of its
/// coefficients behind. None of them may show up in the next slice.
#[test]
fn a_damaged_slice_harms_no_other() {
    let picture = access_units(TV)[0];
    let whole = decode(Frontend::new(), &[picture]).remove(0).frame;
    let slices: Vec<_> = units(picture)
        .filter(|unit| (start::FIRST_SLICE..=start::LAST_SLICE).contains(&unit.code))
        .collect();
    let mut damaged = 0;
    for (row, slice) in slices.iter().enumerate().take(slices.len() - 1) {
        assert_eq!(usize::from(slice.code), row + 1);
        for at in (slice.start + 20..slice.end - 20).step_by(37) {
            let mut stream = picture.to_vec();
            stream[at..at + 4].copy_from_slice(&[0x81, 0x02, 0x04, 0x08]);
            let frame = decode(Frontend::new(), &[&stream]).remove(0).frame;
            damaged += u32::from(frame.concealed_macroblocks > 0);
            for (plane, height) in [(0, 16), (1, 8), (2, 8)] {
                let bytes = height * if plane == 0 { frame.width } else { frame.width.div_ceil(2) } as usize;
                let rows = frame.planes[plane].chunks(bytes).zip(whole.planes[plane].chunks(bytes));
                for (other, (ours, expected)) in rows.enumerate().filter(|(other, _)| *other != row) {
                    assert!(ours == expected, "row {other} with damage at {at} in row {row}");
                }
            }
        }
    }
    assert!(damaged > 20, "{damaged}");
}

#[test]
fn a_first_picture_with_holes_is_grey_there() {
    let damaged = without(TV, |_, code| code == 2);
    let frames = decode(Frontend::new(), &access_units(&damaged));
    assert_eq!(frames[0].frame.concealed_macroblocks, 7);
    assert!(frames[0].frame.planes[0][16 * 98..32 * 98].iter().all(|&sample| sample == 128));
}

#[test]
fn chroma_of_two_lines_becomes_one_within_each_field() {
    let stored = decode_stored(C422);
    let halved = decode(Frontend::new(), &access_units(C422));
    let mut scans = Vec::new();
    for (stored, halved) in stored.iter().zip(&halved) {
        assert_eq!(stored.frame.planes[0], halved.frame.planes[0]);
        assert_eq!(halved.frame.planes[1].len(), 23 * 30);
        for plane in [1, 2] {
            let sample = |x: usize, y: usize| u32::from(stored.frame.planes[plane][23 * y + x]);
            for (i, &got) in halved.frame.planes[plane].iter().enumerate() {
                let (x, y) = (i % 23, i / 23);
                // Lines 0 and 2 make line 0, lines 1 and 3 line 1.
                let expected = match y % 2 {
                    0 => 3 * sample(x, 2 * y) + sample(x, 2 * y + 2),
                    _ => sample(x, 2 * y - 1) + 3 * sample(x, 2 * y + 1),
                };
                assert_eq!(u32::from(got), (expected + 2) / 4, "{x} {y}");
            }
        }
        scans.push(stored.scan);
    }
    assert!(scans.iter().all(|scan| *scan != Scan::Progressive));
}

#[test]
fn pictures_of_means_have_one_value_for_each_block() {
    for shown in decode_stored(MEANS) {
        assert_eq!(shown.kind, PictureKind::DcOnly);
        let frame = &shown.frame;
        for plane in 0..3 {
            let stride = frame.strides[plane];
            for (i, sample) in frame.planes[plane].iter().enumerate() {
                let (x, y) = (i % stride, i / stride);
                assert_eq!(*sample, frame.planes[plane][(y & !7) * stride + (x & !7)]);
            }
        }
    }
}

#[test]
fn headers_can_come_from_the_container() {
    let units = access_units(MPEG1);
    let picture = self::units(units[0]).find(|unit| unit.code == start::PICTURE).unwrap();
    let headers = &units[0][..picture.at];
    let mut bare = units.clone();
    bare[0] = &units[0][picture.at..];
    assert!(decode(Frontend::new(), &bare).is_empty());
    let mut decoder = Frontend::new();
    decoder.configure(headers);
    assert_eq!(checksums(&decode(decoder, &bare)), checksums(&decode(Frontend::new(), &units)));
}

/// Damage of any kind gives other pictures, or none, and nothing worse.
#[test]
fn damaged_streams_do_no_harm() {
    let mut state = 1u32;
    let mut random = move |below: usize| {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as usize % below
    };
    for (_, stream) in ALL {
        for round in 0..60 {
            let mut damaged = stream.to_vec();
            for _ in 0..1 + round % 5 {
                let at = random(damaged.len());
                match random(3) {
                    0 => damaged[at] = random(256) as u8,
                    1 => {
                        let end = (at + 1 + random(40)).min(damaged.len());
                        damaged.drain(at..end);
                    }
                    _ => damaged[at] ^= 1 << random(8),
                }
            }
            let mut decoder = Frontend::with_threads(1 + round % 3);
            let mut count = 0;
            for unit in access_units(&damaged) {
                count += decoder.decode_packet(unit, Duration::ZERO).map_or(0, |frames| frames.len());
            }
            while let Ok(more @ 1..) = decoder.flush_shown().map(|frames| frames.len()) {
                count += more;
            }
            assert!(count <= 30);
        }
    }
}

#[test]
fn a_progressive_sequence_has_no_fields() {
    // One row of macroblocks, which cannot be split between two fields.
    let sequence = [0, 0, 1, 0xb3, 0x01, 0x00, 0x10, 0x13, 0xff, 0xff, 0xe0, 0x18];
    let extension = [0, 0, 1, 0xb5, 0x14, 0x8a, 0x00, 0x01, 0x00, 0x00];
    let picture = [0, 0, 1, 0x00, 0x00, 0x0f, 0xff, 0xf8];
    let top_field = [0, 0, 1, 0xb5, 0x8f, 0xff, 0xf1, 0x00, 0x00];
    let slice = [0, 0, 1, 1, 0x12, 0x12];
    let stream = [&sequence[..], &extension, &picture, &top_field, &slice].concat();
    let frames = decode_stored(&stream);
    assert_eq!(frames.len(), 1);
    assert_eq!((frames[0].frame.height, frames[0].frame.concealed_macroblocks), (16, 1));
}
