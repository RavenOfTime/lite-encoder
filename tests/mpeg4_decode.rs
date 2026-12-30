//! MPEG-4 Part 2 and baseline H.263 video against what ffmpeg makes of the same
//! streams, and what becomes of streams that are cut, joined or damaged. How
//! the streams were made and compared: `fixtures/README.md`.

use std::time::Duration;

use lite_encoder::codec::h264::scan::Scan;
use lite_encoder::codec::mpeg2::units::units;
use lite_encoder::codec::mpeg4::decoder::{Frontend, Shown};
use lite_encoder::codec::mpeg4::header::{start, PictureKind};
use lite_encoder::codec::mpeg4::stream::presentation_order;
use lite_encoder::codec::mpeg4::units::access_units;
use lite_encoder::media::Frame;

/// Fields in frames, quarter samples, four vectors and B pictures.
const TV: &[u8] = include_bytes!("fixtures/mpeg4-tv.m4v");
/// The bottom field first, matrices and the alternate scan.
const BOTTOM: &[u8] = include_bytes!("fixtures/mpeg4-bottom.m4v");
/// Data partitions in video packets.
const PARTS: &[u8] = include_bytes!("fixtures/mpeg4-parts.m4v");
/// Video packets with B pictures.
const PACKETS: &[u8] = include_bytes!("fixtures/mpeg4-packets.m4v");
/// Global motion compensation, with quarter samples and B pictures.
const WARP: &[u8] = include_bytes!("fixtures/mpeg4-warp.m4v");
/// The same with half samples and matrices.
const WARP2: &[u8] = include_bytes!("fixtures/mpeg4-warp2.m4v");
/// Short headers.
const SHORT: &[u8] = include_bytes!("fixtures/mpeg4-short.h263");

const ALL: [(&str, &[u8]); 7] = [
    ("tv", TV),
    ("bottom", BOTTOM),
    ("parts", PARTS),
    ("packets", PACKETS),
    ("warp", WARP),
    ("warp2", WARP2),
    ("short", SHORT),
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
    decode(Frontend::new(), &access_units(stream))
}

fn checksums(frames: &[Shown]) -> Vec<u32> {
    frames.iter().map(|shown| crc32(&shown.frame)).collect()
}

fn times(frames: &[Shown]) -> Vec<u128> {
    frames.iter().map(|shown| shown.frame.pts.as_millis()).collect()
}

fn kinds(frames: &[Shown]) -> String {
    let letter = |shown: &Shown| match shown.kind {
        PictureKind::Intra => 'I',
        PictureKind::Predicted => 'P',
        PictureKind::Bidirectional => 'B',
        PictureKind::Sprite => 'S',
    };
    frames.iter().map(letter).collect()
}

/// Where the first picture of a stream begins.
fn first_picture(stream: &[u8]) -> usize {
    units(stream).find(|unit| unit.code == start::PICTURE).unwrap().at
}

/// A stream with a note about the program that made it.
fn made_by(maker: &str, stream: &[u8]) -> Vec<u8> {
    let (headers, pictures) = stream.split_at(first_picture(stream));
    [headers, &[0, 0, 1, start::USER_DATA], maker.as_bytes(), pictures].concat()
}

#[test]
fn every_picture_is_as_ffmpeg_has_it() {
    #[rustfmt::skip]
    let expected: [&[u32]; 7] = [
        &[
            0x2b56_5a39, 0x80d4_bda6, 0xf8a5_f03d, 0xf06f_98be, 0xbd48_d31a, 0x424e_476c, 0x5e13_f032,
            0xc98d_21ab, 0x309b_eeed,
        ],
        &[
            0x024d_0fc3, 0x7a7c_1c9f, 0x0dec_7283, 0x513d_ad05, 0x282c_d05c, 0x78e9_5b5d, 0xeae0_5d10,
        ],
        &[
            0x4b0b_9fb2, 0xef90_7e50, 0x2da4_ece6, 0x6cf4_5196, 0xacd1_1b94, 0xf3b6_066a, 0x745b_1876,
        ],
        &[
            0xf1e5_a124, 0xaa58_9e7a, 0xc19b_b699, 0xc9a8_6bcc, 0x3da0_e2ed, 0x5930_1e3c, 0x9eb2_6799,
        ],
        &[
            0x0a3d_ad15, 0xa5fb_ba11, 0x93ca_df33, 0x4966_deb6, 0xdc66_c14e, 0x6e2d_0829, 0xf38d_5500,
        ],
        &[
            0x1664_8616, 0x2125_6c02, 0x7122_3255, 0xd472_a7fd, 0x7197_2f8b, 0xdc4e_0413,
        ],
        &[
            0xc122_0183, 0x4ee3_9859, 0x105c_3481, 0x121b_aef4,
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
    let joined: Vec<u8> = ALL[..6].iter().flat_map(|(_, stream)| stream.iter().copied()).collect();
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
    let frames = decode_stored(TV);
    assert_eq!(kinds(&frames), "IBBPBBIBP");
    assert_eq!(times(&frames), [0, 1, 2, 3, 4, 5, 6, 7, 8]);
    assert!(frames.iter().all(|shown| shown.scan == Scan::TopFieldFirst));

    let frames = decode_stored(BOTTOM);
    assert_eq!(kinds(&frames), "IBPBPBP");
    assert!(frames.iter().all(|shown| shown.scan == Scan::BottomFieldFirst));

    let frames = decode_stored(WARP);
    assert_eq!(kinds(&frames), "IBBPBBS");
    // The fifth picture sent says that nothing has changed.
    assert_eq!(times(&frames), [0, 1, 2, 3, 5, 6, 7]);
    assert!(frames.iter().all(|shown| shown.scan == Scan::Progressive));

    assert_eq!(times(&decode_stored(SHORT)), [0, 1, 2, 3]);
}

/// Up to here the times were in the order of sending, which is wrong. These are
/// right, and stay as they are.
#[test]
fn right_times_are_kept() {
    for (stream, threads) in [(TV, 1), (TV, 4), (WARP, 1), (WARP, 4)] {
        let units = access_units(stream);
        let order = presentation_order(&units);
        let mut decoder = Frontend::with_threads(threads);
        let mut frames = Vec::new();
        for (unit, &place) in units.iter().zip(&order) {
            let pts = Duration::from_millis(10 * place as u64);
            frames.extend(decoder.decode_shown(unit, pts).unwrap());
        }
        frames.extend(decoder.flush_shown().unwrap());
        let expected = if stream == TV { 0..90 } else { 0..80 };
        let expected = expected.step_by(10).filter(|&time| stream == TV || time != 40);
        assert_eq!(times(&frames), expected.collect::<Vec<_>>());
    }
}

/// Several programs got something wrong and later put it right. Their files are
/// decoded the way that their encoder took for right.
#[test]
fn what_old_encoders_got_wrong_is_followed() {
    let of = |maker: &str, stream: &[u8]| checksums(&decode_stored(&made_by(maker, stream)));
    let [tv, packets] = [TV, PACKETS].map(|stream| checksums(&decode_stored(stream)));
    // Vectors for chroma. Another wrong way has a test of its own next to it.
    let early = of("DivX501b481", TV);
    #[rustfmt::skip]
    assert_eq!(early, [
        0x2b56_5a39, 0x36e8_6c86, 0x6f70_9864, 0x5dac_c69c, 0xac76_6a82, 0x359b_5132, 0x5e13_f032,
        0x3f1a_6cd4, 0xd932_3d8a,
    ]);
    // The picture ends where the part of it that is shown ends.
    let narrow = of("XviD0012", PACKETS);
    #[rustfmt::skip]
    assert_eq!(narrow, [
        0xf1e5_a124, 0xaa58_9e7a, 0x84e9_d378, 0xc9a8_6bcc, 0x3da0_e2ed, 0x5930_1e3c, 0x9eb2_6799,
    ]);
    assert_eq!(of("DivX412b20", PACKETS), narrow);
    assert_eq!(of("FFmpeg0.4.7b4669", PACKETS), narrow);
    // Both.
    #[rustfmt::skip]
    assert_eq!(of("XviD0001", TV), [
        0x2b56_5a39, 0x7862_a365, 0xd81e_08b1, 0xdd25_7b9c, 0x6ba9_cf17, 0x8de2_d185, 0x5e13_f032,
        0x23ef_1aa9, 0xd932_3d8a,
    ]);
    // And those that have it right.
    for maker in ["XviD0013", "DivX503b1814", "FFmpeg0.4.8b4676", "Lavc52.1.0", "something"] {
        assert_eq!(of(maker, TV), tv, "{maker}");
        assert_eq!(of(maker, PACKETS), packets, "{maker}");
    }
}

/// AVI files have a B picture in the packet of the picture sent before it, and
/// then a picture without anything in it, so that no packet gives two frames.
#[test]
fn pictures_packed_together_come_out_the_same() {
    let units = access_units(TV);
    let whole = decode(Frontend::new(), &units);
    let is_b = |unit: &[u8]| unit[first_picture(unit) + 4] >> 6 == 2;
    let nothing = [0, 0, 1, start::PICTURE, 0x50, 0x81, 0xff];
    let mut packed: Vec<Vec<u8>> = Vec::new();
    let mut count = 0;
    for unit in &units {
        if !is_b(unit) {
            if count > 1 {
                packed.push(nothing.to_vec());
            }
            count = 0;
        }
        count += usize::from(is_b(unit));
        match packed.last_mut() {
            Some(last) if count == 1 => last.extend_from_slice(unit),
            _ => packed.push(unit.to_vec()),
        }
    }
    let packed: Vec<&[u8]> = packed.iter().map(|packet| &packet[..]).collect();
    let frames = decode(Frontend::new(), &packed);
    assert_eq!(checksums(&frames), checksums(&whole));
}

#[test]
fn a_stream_can_begin_anywhere() {
    let units = access_units(TV);
    let whole = decode(Frontend::new(), &units);
    let headers = &TV[..first_picture(TV)];
    let mut decoder = Frontend::new();
    decoder.configure(headers);
    let frames = decode(decoder, &units[1..]);
    // The second intra picture is the seventh to be shown. The two B pictures
    // sent behind it need the picture before it.
    assert_eq!(kinds(&whole).rfind('I'), Some(6));
    assert_eq!(checksums(&frames), checksums(&whole)[6..]);
}

#[test]
fn another_size_in_the_middle_loses_no_frame() {
    let streams = [SHORT, TV, WARP];
    let packets: Vec<&[u8]> = streams.iter().flat_map(|stream| access_units(stream)).collect();
    let frames = decode(Frontend::new(), &packets);
    let expected: Vec<u32> =
        streams.iter().flat_map(|stream| checksums(&decode_stored(stream))).collect();
    assert_eq!(checksums(&frames), expected);
    assert_eq!(frames[0].frame.width, 128);
    assert_eq!(frames[4].frame.width, 70);
}

#[test]
fn headers_can_come_from_the_container() {
    for (name, stream) in &ALL[..6] {
        let units = access_units(stream);
        let at = first_picture(units[0]);
        let mut bare = units.clone();
        bare[0] = &units[0][at..];
        assert!(decode(Frontend::new(), &bare[..1]).is_empty(), "{name}");
        let mut decoder = Frontend::new();
        decoder.configure(&units[0][..at]);
        assert_eq!(checksums(&decode(decoder, &bare)), checksums(&decode_stored(stream)), "{name}");
    }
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

/// Where the packets of a picture after its first one begin, and where the last
/// one ends.
fn packet_starts(unit: &[u8]) -> Vec<usize> {
    let picture = units(unit).find(|unit| unit.code == start::PICTURE).unwrap().at;
    let is_marker = |&at: &usize| unit[at..].starts_with(&[0, 0]) && unit[at + 2] > 0x1f;
    (picture + 4..unit.len() - 2).filter(is_marker).chain([unit.len()]).collect()
}

/// How many macroblocks of two pictures differ, and the PSNR of their luma.
fn difference(one: &Frame, other: &Frame) -> (usize, f64) {
    let (width, height) = (one.width as usize, one.height as usize);
    let mut differ = vec![false; width.div_ceil(16) * height.div_ceil(16)];
    let mut sum = 0;
    for y in 0..height {
        for x in 0..width {
            let at = |frame: &Frame| frame.planes[0][y * frame.strides[0] + x];
            let error = u64::from(at(one).abs_diff(at(other)));
            differ[y / 16 * width.div_ceil(16) + x / 16] |= error > 0;
            sum += error * error;
        }
    }
    let count = differ.iter().filter(|&&differs| differs).count();
    (count, 10.0 * (255.0 * 255.0 * (width * height) as f64 / sum as f64).log10())
}

/// The picture of the access unit `number`, if that has these bytes instead.
fn with_unit(units: &[&[u8]], number: usize, unit: &[u8], threads: usize) -> Shown {
    let place = presentation_order(units)[number];
    let mut units = units.to_vec();
    units[number] = unit;
    decode(Frontend::with_threads(threads), &units).swap_remove(place)
}

/// What takes the place of a packet comes from the picture before, or from the
/// sides of the gap, and nothing outside of the gap changes. A wrong bit costs no
/// more than the packet it is in.
#[test]
fn damage_ends_at_the_next_packet() {
    let mut predicted = Vec::new();
    for (name, stream) in [("parts", PARTS), ("packets", PACKETS)] {
        let units = access_units(stream);
        for (number, unit) in units.iter().enumerate() {
            let right = with_unit(&units, number, unit, 1).frame;
            for packet in packet_starts(unit).windows(2) {
                let what = format!("{name}, unit {number}, bytes {packet:?}");
                let rest = [&unit[..packet[0]], &unit[packet[1]..]].concat();
                let shown = with_unit(&units, number, &rest, 1);
                let lost = shown.frame.concealed_macroblocks as usize;
                let (count, psnr) = difference(&shown.frame, &right);
                assert!((1..=5).contains(&lost) && count <= lost, "{what}: {count} of {lost}");
                assert!(psnr > 22.0, "{what}: {psnr:.1} dB");
                if shown.kind != PictureKind::Intra {
                    predicted.push(psnr.min(60.0));
                }
                let other = with_unit(&units, number, &rest, 3);
                assert_eq!(crc32(&other.frame), crc32(&shown.frame), "{what}");
                for at in (packet[0] + 6..packet[1]).step_by(9) {
                    let mut damaged = unit.to_vec();
                    damaged[at] ^= 1 << (at % 8);
                    let shown = with_unit(&units, number, &damaged, 1);
                    let (count, _) = difference(&shown.frame, &right);
                    assert!(count <= lost, "{what}, bit in {at}: {count} of {lost}");
                }
            }
        }
    }
    let mean = predicted.iter().sum::<f64>() / predicted.len() as f64;
    assert!(mean > 52.0, "{mean:.1} dB");
}
