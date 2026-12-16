//! Split P-block regression for the pure-Rust H.264 decoder.
//!
//! The fixture is documented in `tests/fixtures/README.md`. Its P pictures
//! carry sub-8x8 partitions, so motion data and chroma prediction are
//! indexed per 4x4 luma block.

use std::time::Duration;

use lite_encoder::codec::h264::decoder::Frontend;

const SMALL_BLOCK_FIXTURE: &[u8] =
    include_bytes!("fixtures/x264-352x288-p4x4-cabac.h264");

const EXPECTED_PICTURES: usize = 8;

fn decode_pictures() -> Vec<lite_encoder::media::Frame> {
    let access_units =
        lite_encoder::codec::h264::annexb::access_units(SMALL_BLOCK_FIXTURE);
    assert_eq!(access_units.len(), EXPECTED_PICTURES);

    let mut decoder = Frontend::new();
    let mut frames = Vec::new();
    for (index, access_unit) in access_units.into_iter().enumerate() {
        let decoded = decoder
            .decode_access_unit(access_unit, Duration::from_millis(index as u64 * 33))
            .unwrap_or_else(|error| panic!("picture {index} failed to decode: {error}"));
        frames.extend(decoded);
    }
    frames
}

/// Pure-Rust decode of the split-block fixture: runs on every `cargo test`.
#[test]
fn small_block_fixture_decodes_eight_pictures() {
    let frames = decode_pictures();

    assert_eq!(frames.len(), EXPECTED_PICTURES);
    for (index, frame) in frames.iter().enumerate() {
        assert_eq!((frame.width, frame.height), (352, 288), "picture {index}");
        assert_eq!(
            frame.concealed_macroblocks, 0,
            "picture {index} concealed macroblocks"
        );
        assert_eq!(frame.pts, Duration::from_millis(index as u64 * 33));
    }
    let fingerprints: Vec<[u64; 3]> = frames
        .iter()
        .map(|frame| frame.planes.each_ref().map(|plane| fingerprint(plane)))
        .collect();
    assert_eq!(
        fingerprints,
        [
            [
                0x300d_d5fd_834d_76ce,
                0x2028_d9a7_1fa5_7088,
                0xcb84_ee46_3906_e0f9,
            ],
            [
                0x0353_7586_b927_cf4b,
                0xb62d_a674_9eb0_532e,
                0xcf1f_1dac_fbc8_1f7e,
            ],
            [
                0x491c_f283_0bd3_8b85,
                0x3234_5afa_cfe2_b1f3,
                0x1196_3e92_67e1_8d41,
            ],
            [
                0xbf3a_0c08_f8fc_f5c8,
                0xb5c6_9ea0_7143_9f96,
                0xa49b_60d2_f693_55c3,
            ],
            [
                0xdac8_0f28_4c6a_f3e5,
                0x3594_1f95_3fa7_24ea,
                0xb6a9_d984_13f4_7c40,
            ],
            [
                0x9083_76e2_e40c_16e3,
                0xc9ab_2159_cf1a_c26c,
                0x9eda_04c0_984c_7d92,
            ],
            [
                0x5ea9_8329_4581_7860,
                0x4b5b_f633_7e7b_f10b,
                0xacdc_27e5_3599_0e16,
            ],
            [
                0x529e_5a16_5ca3_e6e6,
                0x09c2_3cea_de9a_a23c,
                0x80c5_b8e2_aea6_f304,
            ],
        ],
        "decoded pixels changed"
    );
}

fn fingerprint(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// Bit-exact lock against OpenH264 for the split-block fixture.
#[cfg(feature = "reference-decoder")]
#[test]
fn small_block_fixture_matches_openh264_bit_exactly() {
    use lite_encoder::codec::h264::differential;

    let report = differential::compare(SMALL_BLOCK_FIXTURE, &mut Frontend::new())
        .expect("compare small-block fixture");
    assert_eq!(report.reference_frames, EXPECTED_PICTURES);
    assert_eq!(report.subject_frames, EXPECTED_PICTURES);
    assert!(
        report.matches(),
        "small-block fixture diverged: {report}"
    );
}
