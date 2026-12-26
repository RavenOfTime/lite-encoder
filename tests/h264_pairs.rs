//! Interlaced video whose frames choose between field and frame coding for
//! every pair of macroblocks (MBAFF), as x264 makes it.
//!
//! The fixtures are documented in `tests/fixtures/README.md`. Between them they
//! have CABAC and CAVLC, both kinds of direct prediction, weights, all block
//! sizes, several slices and either field first. The expected checksums are
//! those of ffmpeg's pictures.

use std::time::Duration;

use lite_encoder::codec::h264::scan::Scan;
use lite_encoder::codec::h264::{annexb, decoder::Frontend};
use lite_encoder::media::{Decoder, Frame};

const CABAC_FIXTURE: &[u8] = include_bytes!("fixtures/x264-96x96-pairs-cabac.h264");
const CAVLC_FIXTURE: &[u8] = include_bytes!("fixtures/x264-96x96-pairs-cavlc.h264");

const CABAC_CRCS: [u32; 8] = [
    0x945b_d099, 0x22dd_978b, 0x23af_6a0f, 0xc94c_57df,
    0x3770_06fe, 0x51a0_e251, 0xe054_758a, 0x2d0c_ef80,
];
const CAVLC_CRCS: [u32; 8] = [
    0x9b1b_efc1, 0xe5ae_6680, 0x561b_0456, 0x40af_df8e,
    0x7cd0_5e6c, 0xa31c_4af7, 0xb02a_d69a, 0xe021_b2c9,
];

fn crc(frame: &Frame) -> u32 {
    let mut c = !0u32;
    for (p, plane) in frame.planes.iter().enumerate() {
        let size = if p == 0 { 96 } else { 48 };
        for y in 0..size {
            for &byte in &plane[y * frame.strides[p]..][..size] {
                c ^= u32::from(byte);
                for _ in 0..8 {
                    c = if c & 1 == 1 { (c >> 1) ^ 0xEDB8_8320 } else { c >> 1 };
                }
            }
        }
    }
    !c
}

fn check(data: &[u8], scan: Scan, expected: &[u32]) {
    for threads in [1, 4] {
        let mut decoder = Frontend::with_threads(threads);
        let mut frames = Vec::new();
        let mut take = |decoder: &Frontend, new: Vec<Frame>| {
            assert!(decoder.scans().iter().all(|&found| found == scan));
            let more = !new.is_empty();
            frames.extend(new);
            more
        };
        for (index, unit) in annexb::access_units(data).into_iter().enumerate() {
            let pts = Duration::from_millis(40 * index as u64);
            let new = decoder.decode_access_unit(unit, pts).unwrap();
            take(&decoder, new);
        }
        loop {
            let new = decoder.flush().unwrap();
            if !take(&decoder, new) {
                break;
            }
        }
        for frame in &frames {
            assert_eq!((frame.width, frame.height, frame.concealed_macroblocks), (96, 96, 0));
        }
        let crcs: Vec<u32> = frames.iter().map(crc).collect();
        assert_eq!(crcs, expected, "{threads} threads");
    }
}

#[test]
fn pairs_in_cabac_are_exact() {
    check(CABAC_FIXTURE, Scan::TopFieldFirst, &CABAC_CRCS);
}

#[test]
fn pairs_in_cavlc_are_exact() {
    check(CAVLC_FIXTURE, Scan::BottomFieldFirst, &CAVLC_CRCS);
}
