//! B-frame regression for the pure-Rust H.264 decoder.
//!
//! The fixtures are documented in `tests/fixtures/README.md`. Their B
//! pictures predict from earlier and later references across both lists,
//! including B pictures used as references, split partitions, direct
//! prediction (spatial and temporal), skipped B macroblocks and implicit
//! weights.

use std::time::Duration;

use lite_encoder::codec::h264::annexb;
use lite_encoder::codec::h264::avcc::{
    access_unit_to_annexb, annexb_parameter_sets, nal_length_size,
};
use lite_encoder::codec::h264::decoder::Frontend;
use lite_encoder::codec::h264::parallel::decode_parallel;
use lite_encoder::demux::{Demuxer, Mp4Demuxer};
use lite_encoder::media::{Decoder, Frame};

const B_FIXTURE: &[u8] = include_bytes!("fixtures/x264-352x288-bcoded-cabac.h264");
const DIRECT_FIXTURE: &[u8] = include_bytes!("fixtures/x264-352x288-bdirect-cabac.h264");
const BFRAME_MP4: &[u8] = include_bytes!("fixtures/x264-352x288-bframes.mp4");

const EXPECTED_PICTURES: usize = 12;

/// Display position of each access unit in decode order, from ffprobe's frame
/// positions.
const DISPLAY_POSITION: [u64; EXPECTED_PICTURES] =
    [0, 4, 2, 1, 3, 8, 6, 5, 7, 11, 9, 10];

/// CRC-32 of each picture in display order, from ffmpeg.
const EXPECTED_CRCS: [u32; EXPECTED_PICTURES] = [
    0xb56f_f35a,
    0xf09f_5e41,
    0x03e3_6b1c,
    0x5311_e22f,
    0x829b_f3ac,
    0xb7a8_6e85,
    0x1fdc_1499,
    0xdc7f_74c6,
    0x6088_ccaa,
    0x47ba_9f82,
    0x4163_a956,
    0xa009_d7ac,
];

const DIRECT_PICTURES: usize = 20;

/// CRC-32 of each picture in display order, from ffmpeg. The fixture is two
/// ten-picture clips: spatial direct then temporal direct.
const DIRECT_CRCS: [u32; DIRECT_PICTURES] = [
    0xcf55_1dc1,
    0xe8f3_fdcc,
    0x8c6a_e629,
    0x9d25_5c5c,
    0x42fd_a848,
    0x5649_c800,
    0x93e8_2969,
    0x69a1_408d,
    0x559f_676a,
    0xbdd4_f8f8,
    0xcf55_1dc1,
    0x160d_a4e0,
    0xe57b_0f27,
    0x7d64_64a7,
    0x42fd_a848,
    0x1d8e_75c6,
    0xa73c_9ccd,
    0x0bdf_439d,
    0x559f_676a,
    0xbdd4_f8f8,
];

/// CRC-32 of each picture in display order, from ffmpeg's framehash.
const MP4_CRCS: [u32; 16] = [
    0x58bd_775e,
    0xa2fb_4033,
    0x9c8f_4dda,
    0x69da_99d7,
    0x1927_252b,
    0xcb35_466d,
    0x0c6a_a330,
    0x9d76_3b55,
    0x0060_715f,
    0xbbb3_7587,
    0xb6ba_6918,
    0xdbaf_8ed9,
    0x02d0_62c0,
    0x866f_73ac,
    0xe033_d024,
    0xaca3_7427,
];

fn crc(frame: &Frame) -> u32 {
    let mut c = !0u32;
    for (p, plane) in frame.planes.iter().enumerate() {
        let (width, height) = if p == 0 {
            (frame.width as usize, frame.height as usize)
        } else {
            (
                (frame.width as usize).div_ceil(2),
                (frame.height as usize).div_ceil(2),
            )
        };
        for y in 0..height {
            for &byte in &plane[y * frame.strides[p]..][..width] {
                c ^= u32::from(byte);
                for _ in 0..8 {
                    c = if c & 1 == 1 {
                        (c >> 1) ^ 0xEDB8_8320
                    } else {
                        c >> 1
                    };
                }
            }
        }
    }
    !c
}

fn decode_fixture() -> Vec<Frame> {
    let access_units = annexb::access_units(B_FIXTURE);
    assert_eq!(access_units.len(), EXPECTED_PICTURES);

    let mut decoder = Frontend::new();
    let mut frames = Vec::new();
    for (index, access_unit) in access_units.into_iter().enumerate() {
        let pts = Duration::from_millis(DISPLAY_POSITION[index] * 40);
        let decoded = decoder
            .decode_access_unit(access_unit, pts)
            .unwrap_or_else(|error| panic!("picture {index} failed to decode: {error}"));
        frames.extend(decoded);
    }
    frames.extend(decoder.flush().expect("flush"));
    frames
}

#[test]
fn bcoded_fixture_matches_ffmpeg_in_display_order() {
    let frames = decode_fixture();
    assert_eq!(frames.len(), EXPECTED_PICTURES);
    for (index, frame) in frames.iter().enumerate() {
        assert_eq!((frame.width, frame.height), (352, 288), "picture {index}");
        assert_eq!(
            frame.concealed_macroblocks, 0,
            "picture {index} concealed macroblocks"
        );
        // Each access unit was given the time of its display position, so the
        // pictures come out with strictly rising timestamps in display order.
        assert_eq!(
            frame.pts,
            Duration::from_millis(index as u64 * 40),
            "picture {index}"
        );
    }
    let crcs: Vec<u32> = frames.iter().map(crc).collect();
    assert_eq!(crcs, EXPECTED_CRCS, "decoded pixels changed");
}

#[test]
fn parallel_decode_gives_the_same_b_pictures() {
    let frames = decode_fixture();
    let parallel = decode_parallel(B_FIXTURE, 2).expect("parallel decode");
    assert_eq!(parallel.len(), frames.len());
    let expected_crcs: Vec<u32> = frames.iter().map(crc).collect();
    let got_crcs: Vec<u32> = parallel.iter().map(crc).collect();
    assert_eq!(got_crcs, expected_crcs);
    let expected_pts: Vec<Duration> = frames.iter().map(|frame| frame.pts).collect();
    let got_pts: Vec<Duration> = parallel.iter().map(|frame| frame.pts).collect();
    assert_eq!(got_pts, expected_pts);
}

/// Decodes an Annex B stream whose display order matches the frame index
/// assigned to each access unit.
fn decode_annex(data: &[u8]) -> Vec<Frame> {
    let access_units = annexb::access_units(data);
    let mut decoder = Frontend::new();
    let mut frames = Vec::new();
    for (index, access_unit) in access_units.into_iter().enumerate() {
        let pts = Duration::from_millis(index as u64 * 40);
        let decoded = decoder
            .decode_access_unit(access_unit, pts)
            .unwrap_or_else(|error| panic!("picture {index} failed to decode: {error}"));
        frames.extend(decoded);
    }
    frames.extend(decoder.flush().expect("flush"));
    frames
}

#[test]
fn direct_fixture_matches_ffmpeg() {
    let frames = decode_annex(DIRECT_FIXTURE);
    assert_eq!(frames.len(), DIRECT_PICTURES);
    for (index, frame) in frames.iter().enumerate() {
        assert_eq!((frame.width, frame.height), (352, 288), "picture {index}");
        assert_eq!(
            frame.concealed_macroblocks, 0,
            "picture {index} concealed macroblocks"
        );
    }
    let crcs: Vec<u32> = frames.iter().map(crc).collect();
    assert_eq!(crcs, DIRECT_CRCS, "decoded pixels changed");
}

#[test]
fn parallel_decode_gives_the_same_direct_pictures() {
    let parallel = decode_parallel(DIRECT_FIXTURE, 2).expect("parallel decode");
    assert_eq!(parallel.len(), DIRECT_PICTURES);
    let crcs: Vec<u32> = parallel.iter().map(crc).collect();
    assert_eq!(crcs, DIRECT_CRCS);
}

#[test]
fn mp4_b_frames_decode_in_display_order() {
    let mut demux = Mp4Demuxer::new(BFRAME_MP4).expect("demux b-frame fixture");
    let parameter_sets = annexb_parameter_sets(&demux.tracks()[0].extra_data).expect("avcc");
    let length_size = nal_length_size(&demux.tracks()[0].extra_data).expect("length size");
    let mut frontend = Frontend::new();
    let mut frames = Vec::new();
    while let Some(pkt) = demux.read_packet().expect("read packet") {
        let mut unit = Vec::new();
        if pkt.keyframe {
            unit.extend_from_slice(&parameter_sets);
        }
        unit.extend_from_slice(
            &access_unit_to_annexb(&pkt.data, length_size).expect("annex b"),
        );
        frames.extend(
            frontend
                .decode_access_unit(&unit, pkt.pts)
                .unwrap_or_else(|error| panic!("packet failed to decode: {error}")),
        );
    }
    frames.extend(frontend.flush().expect("flush"));
    assert_eq!(frames.len(), 16);
    for index in 1..frames.len() {
        assert!(
            frames[index].pts > frames[index - 1].pts,
            "picture {index} timestamp did not rise"
        );
    }
    let crcs: Vec<u32> = frames.iter().map(crc).collect();
    assert_eq!(crcs, MP4_CRCS, "decoded pixels changed");
}
