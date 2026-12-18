//! CAVLC and raw-block regression for the pure-Rust H.264 decoder.
//!
//! The fixtures are documented in `tests/fixtures/README.md`. They cover
//! CAVLC I, P and B pictures, the 8x8 transform, low quantisers and raw
//! `I_PCM` macroblocks in both CAVLC and CABAC.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::Duration;

use lite_encoder::codec::h264::{annexb, decoder::Frontend};
use lite_encoder::codec::h264::parallel::decode_parallel;
use lite_encoder::media::{Decoder, Frame};

const CAVLC_FIXTURE: &[u8] = include_bytes!("fixtures/x264-352x288-cavlc.h264");
const LOW_QP_FIXTURE: &[u8] = include_bytes!("fixtures/x264-64x64-cavlc-low-qp.h264");
const PCM_CAVLC_FIXTURE: &[u8] = include_bytes!("fixtures/x264-96x80-pcm-cavlc.h264");
const PCM_CABAC_FIXTURE: &[u8] = include_bytes!("fixtures/x264-96x80-pcm-cabac.h264");

const CAVLC_CRCS: [u32; 20] = [
    0xcf55_1dc1, 0xdcca_ce30, 0xdcc0_8d29, 0x94e1_6f21, 0xa290_5d8f,
    0xef68_e3ee, 0xb4e1_e1a7, 0x6e72_02de, 0xabc2_674e, 0x6820_4338,
    0x20fe_af58, 0x0b6e_43bc, 0x6020_9abe, 0x5a7a_0eee, 0x35cb_be08,
    0x8d7d_8e13, 0xf233_e507, 0xf10a_a785, 0x0e2e_9af7, 0x90ea_23b5,
];
const LOW_QP_CRCS: [u32; 4] = [0x9c81_b44d, 0xdaa6_40ad, 0xc19e_0616, 0x7dcf_32a1];
const PCM_CAVLC_CRCS: [u32; 5] = [
    0x4a34_c6cf, 0xac27_7fa8, 0x8d65_615f, 0xa00d_bce8, 0x7da1_9808,
];
const PCM_CABAC_CRCS: [u32; 5] = [
    0xe228_4441, 0x4908_258e, 0x2b19_7e1a, 0xc483_f26d, 0x668d_47bb,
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

fn decode(data: &[u8]) -> Result<Vec<Frame>, lite_encoder::Error> {
    let mut decoder = Frontend::new();
    let mut frames = Vec::new();
    for (index, access_unit) in annexb::access_units(data).into_iter().enumerate() {
        frames.extend(decoder.decode_access_unit(
            access_unit,
            Duration::from_millis(index as u64 * 40),
        )?);
    }
    frames.extend(decoder.flush()?);
    Ok(frames)
}

fn check_fixture(name: &str, data: &[u8], size: (u32, u32), expected: &[u32]) {
    let frames = decode(data).unwrap_or_else(|e| panic!("{name}: decode failed: {e}"));
    assert_eq!(frames.len(), expected.len(), "{name} picture count");
    for (index, frame) in frames.iter().enumerate() {
        assert_eq!((frame.width, frame.height), size, "{name} picture {index}");
        assert_eq!(
            frame.concealed_macroblocks, 0,
            "{name} picture {index} concealed macroblocks"
        );
    }
    let got: Vec<u32> = frames.iter().map(crc).collect();
    assert_eq!(got, expected, "{name} CRC mismatch");

    let parallel = decode_parallel(data, 2).unwrap_or_else(|e| panic!("{name}: parallel failed: {e}"));
    assert_eq!(parallel.len(), expected.len(), "{name} parallel picture count");
    let got: Vec<u32> = parallel.iter().map(crc).collect();
    assert_eq!(got, expected, "{name} parallel CRC mismatch");
}

#[test]
fn cavlc_stream_matches_ffmpeg_crcs() {
    check_fixture("x264-352x288-cavlc", CAVLC_FIXTURE, (352, 288), &CAVLC_CRCS);
}

#[test]
fn cavlc_low_qp_stream_matches_ffmpeg_crcs() {
    check_fixture("x264-64x64-cavlc-low-qp", LOW_QP_FIXTURE, (64, 64), &LOW_QP_CRCS);
}

#[test]
fn cavlc_pcm_stream_matches_ffmpeg_crcs() {
    check_fixture("x264-96x80-pcm-cavlc", PCM_CAVLC_FIXTURE, (96, 80), &PCM_CAVLC_CRCS);
}

#[test]
fn cabac_pcm_stream_matches_ffmpeg_crcs() {
    check_fixture("x264-96x80-pcm-cabac", PCM_CABAC_FIXTURE, (96, 80), &PCM_CABAC_CRCS);
}

fn fixtures() -> [(&'static str, &'static [u8]); 4] {
    [
        ("cavlc", CAVLC_FIXTURE),
        ("low-qp", LOW_QP_FIXTURE),
        ("pcm-cavlc", PCM_CAVLC_FIXTURE),
        ("pcm-cabac", PCM_CABAC_FIXTURE),
    ]
}

/// Cutting a CAVLC stream short must give an error or the pictures decoded
/// before the cut, never a panic.
#[test]
fn truncated_cavlc_streams_fail_without_panicking() {
    for (name, data) in fixtures() {
        for step in 1..=20 {
            let cut = data.len() * step / 21;
            let truncated = &data[..cut];
            let outcome = catch_unwind(AssertUnwindSafe(|| decode(truncated)));
            assert!(outcome.is_ok(), "{name} panicked when cut to {cut} bytes");
        }
        // Each of these pictures loses its last bytes after the whole ones
        // before it, so its slice data is reached and then runs out.
        let mut before = Vec::new();
        for (index, access_unit) in annexb::access_units(data).into_iter().take(6).enumerate() {
            let kept = before.len();
            before.extend_from_slice(access_unit);
            for removed in [1, 4, 16, 64] {
                if access_unit.len() <= removed {
                    continue;
                }
                let truncated = &before[..kept + access_unit.len() - removed];
                let outcome = catch_unwind(AssertUnwindSafe(|| decode(truncated)));
                assert!(
                    outcome.is_ok(),
                    "{name} panicked on access unit {index} short by {removed} bytes"
                );
            }
        }
    }
}

/// Flipping bits in a CAVLC stream must give an error or wrong pictures,
/// never a panic.
#[test]
fn flipped_bits_in_cavlc_streams_never_panic() {
    for (name, data) in fixtures() {
        for step in 0..40 {
            let position = (step * data.len() / 40 + 1).min(data.len() - 1);
            let bit = step % 8;
            let mut corrupted = data.to_vec();
            corrupted[position] ^= 1 << bit;
            let outcome = catch_unwind(AssertUnwindSafe(|| decode(&corrupted)));
            assert!(
                outcome.is_ok(),
                "{name} panicked with bit {bit} flipped at byte {position}"
            );
        }
        // A few multi-bit corruptions as well.
        let mut state = 0x1234_5678u64;
        for _ in 0..12 {
            let mut corrupted = data.to_vec();
            for _ in 0..4 {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let position = ((state >> 33) as usize) % corrupted.len();
                corrupted[position] ^= 1 << ((state >> 7) % 8);
            }
            let outcome = catch_unwind(AssertUnwindSafe(|| decode(&corrupted)));
            assert!(outcome.is_ok(), "{name} panicked on a multi-bit flip");
        }
    }
}
