//! Weighted P-slice regression for the pure-Rust H.264 decoder.
//!
//! The fixture is documented in `tests/fixtures/README.md`. Its P pictures
//! carry explicit weight tables, and x264 lists the same reference picture
//! more than once in list 0 under different weights, choosing between the
//! entries by `ref_idx_l0`.

use std::time::Duration;

use lite_encoder::codec::h264::annexb;
use lite_encoder::codec::h264::decoder::Frontend;
use lite_encoder::codec::h264::slice::SliceKind;

const WEIGHTED_FIXTURE: &[u8] = include_bytes!("fixtures/x264-352x288-weightp-cabac.h264");

const EXPECTED_PICTURES: usize = 12;

fn fingerprint(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// Header contract: the P slices carry a weight table and at least one slice
/// modifies the default list 0 so repeated references can be addressed.
#[test]
fn weighted_fixture_carries_weights_and_repeated_references() {
    let mut frontend = Frontend::new();
    let access_units = annexb::access_units(WEIGHTED_FIXTURE);
    assert_eq!(access_units.len(), EXPECTED_PICTURES);

    let mut saw_weights = false;
    let mut saw_list_mod = false;
    for (index, access_unit) in access_units.into_iter().enumerate() {
        let slices = frontend
            .parse_access_unit(access_unit)
            .expect("fixture must parse");
        assert_eq!(slices.len(), 1, "picture {index} slice count");
        let slice = &slices[0];
        assert_eq!(slice.info.first_mb, 0);
        if slice.info.kind == SliceKind::P && slice.weights.is_some() {
            saw_weights = true;
        }
        if !slice.list_mods[0].is_empty() {
            saw_list_mod = true;
        }
    }
    assert!(saw_weights, "at least one P slice must carry a weight table");
    assert!(
        saw_list_mod,
        "at least one slice must modify the default list 0"
    );
}

/// Pure-Rust decode of the weighted fixture: runs on every `cargo test`.
#[test]
fn weighted_fixture_decodes_twelve_pictures() {
    let access_units = annexb::access_units(WEIGHTED_FIXTURE);
    let mut decoder = Frontend::new();
    let mut frames = Vec::new();
    for (index, access_unit) in access_units.into_iter().enumerate() {
        let decoded = decoder
            .decode_access_unit(access_unit, Duration::from_millis(index as u64 * 33))
            .unwrap_or_else(|error| panic!("picture {index} failed to decode: {error}"));
        frames.extend(decoded);
    }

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
                0x742b_1077_e717_1325,
                0xb7ee_4418_1126_5f25,
                0xb7ee_4418_1126_5f25,
            ],
            [
                0x7328_a22d_d643_0500,
                0x82eb_9890_c253_11d9,
                0x369b_458e_1eee_d59b,
            ],
            [
                0x6395_d4a6_2c7b_3d8e,
                0x0a3b_81a8_086f_b585,
                0x82b6_adc4_104b_cbb6,
            ],
            [
                0xf587_ab21_2c75_eef8,
                0xcd83_9b88_0e3a_ea03,
                0x9062_5fc6_af81_2176,
            ],
            [
                0xde1a_0eed_4641_753b,
                0xbe68_402c_be5d_c437,
                0x57ed_f8a6_d3bf_8ab4,
            ],
            [
                0x09a4_67c0_51fe_3406,
                0x4400_e21a_a046_b6ef,
                0xe7a9_a97d_4403_633c,
            ],
            [
                0x1de5_0100_679c_8dcd,
                0x4389_3a06_a1b5_7445,
                0x039b_19a8_6fdb_614b,
            ],
            [
                0xa60c_2962_d4fe_2556,
                0x09bc_de68_5c40_28c7,
                0x4832_8ebf_a643_29bb,
            ],
            [
                0x85c5_7f11_3f97_c744,
                0xd93e_6e72_a153_479c,
                0xfc2e_7e6d_5822_7af3,
            ],
            [
                0x5706_d8a6_930a_68d6,
                0xc5dd_0314_bcec_07fe,
                0x3f2d_5bc1_761a_6e57,
            ],
            [
                0x2362_3850_c6e7_d974,
                0x019a_ffb1_af0a_f9a0,
                0x1cc7_f771_f6e7_e833,
            ],
            [
                0x6c80_70d8_862e_5d4c,
                0xdc32_2061_b835_d7d5,
                0x1349_80d6_92c9_1b1d,
            ],
        ],
        "decoded pixels changed"
    );
}

/// Bit-exact lock against OpenH264: proves the fingerprints above describe
/// the reference decoder's output and that weighting and picture-based
/// deblocking agree with it.
#[cfg(feature = "reference-decoder")]
#[test]
fn weighted_fixture_matches_openh264_bit_exactly() {
    use lite_encoder::codec::h264::differential;

    let report = differential::compare(WEIGHTED_FIXTURE, &mut Frontend::new())
        .expect("compare weighted fixture");
    assert_eq!(report.reference_frames, EXPECTED_PICTURES);
    assert_eq!(report.subject_frames, EXPECTED_PICTURES);
    assert!(report.matches(), "weighted fixture diverged: {report}");
}
