//! Multi-reference P-slice regression for the pure-Rust H.264 decoder.
//!
//! The fixture is documented in `tests/fixtures/README.md`. Its P pictures
//! code `ref_idx_l0` over up to three active references and exercise motion
//! prediction against neighbours that reference different pictures, including
//! intra-coded neighbours beside inter ones.

use std::time::Duration;

use lite_encoder::codec::h264::annexb;
use lite_encoder::codec::h264::decoder::Frontend;
use lite_encoder::codec::h264::picture::RefMarking;

const REF3_FIXTURE: &[u8] = include_bytes!("fixtures/x264-352x288-ref3-cabac.h264");

const EXPECTED_PICTURES: usize = 8;
/// Active reference count of each P picture after the IDR.
const EXPECTED_P_REF_COUNTS: [usize; EXPECTED_PICTURES - 1] = [1, 2, 3, 3, 3, 3, 3];

fn fingerprint(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// Header contract: multi-reference P slices with the PPS default active
/// count, no list modification and sliding-window marking.
#[test]
fn ref3_fixture_uses_multi_reference_slice_headers() {
    let mut frontend = Frontend::new();
    let access_units = annexb::access_units(REF3_FIXTURE);
    assert_eq!(access_units.len(), EXPECTED_PICTURES);

    for (index, access_unit) in access_units.into_iter().enumerate() {
        let slices = frontend
            .parse_access_unit(access_unit)
            .expect("fixture must parse");
        assert_eq!(slices.len(), 1, "picture {index} slice count");
        let slice = &slices[0];
        assert_eq!(slice.info.first_mb, 0);
        assert_eq!(slice.info.frame_num as usize, index);
        assert!(slice.info.nal_ref_idc > 0, "picture {index} is a reference");
        assert_eq!(slice.info.picture.max_refs, 3);
        assert!(
            slice.list_mods[0].is_empty() && slice.list_mods[1].is_empty(),
            "picture {index} modifies the default list"
        );
        if index == 0 {
            assert!(slice.info.idr);
        } else {
            assert_eq!(
                slice.info.num_ref_idx_l0,
                EXPECTED_P_REF_COUNTS[index - 1],
                "picture {index} active reference count"
            );
            assert_eq!(
                slice.marking,
                RefMarking::SlidingWindow,
                "picture {index} marking"
            );
        }
    }
}

/// SPS VUI timing declares the stream frame rate; a stream without timing
/// info returns `None`, and the Tapo capture's timing info declares 15 fps.
#[test]
fn sps_vui_timing_declares_frame_rate() {
    const TAPO_FIXTURE: &[u8] = include_bytes!("fixtures/tapo-1080p-cabac-8x8.h264");
    const TIMINGLESS_FIXTURE: &[u8] =
        include_bytes!("fixtures/openh264-256x128-cabac-2slice.h264");

    assert_eq!(annexb::sps_frame_rate(REF3_FIXTURE), Some(30));
    assert_eq!(annexb::sps_frame_rate(TAPO_FIXTURE), Some(15));
    assert_eq!(annexb::sps_frame_rate(TIMINGLESS_FIXTURE), None);
}

/// Pure-Rust decode of the ref3 fixture: runs on every `cargo test`.
#[test]
fn ref3_fixture_decodes_eight_352x288_pictures() {
    let access_units = annexb::access_units(REF3_FIXTURE);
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
                0xd0f3_92a5_2b0d_25b5,
                0x44c5_a9c9_4b4b_7797,
                0x5954_0f0d_2c88_e302,
            ],
            [
                0x9af1_e83b_bdc4_8c76,
                0xeed4_8310_5612_0abd,
                0x6c4c_02cd_e80f_9bce,
            ],
            [
                0xa164_d859_f83d_79eb,
                0xa768_76b7_1843_1e7e,
                0x5630_dfd5_5e41_bc61,
            ],
            [
                0xc2ae_dde9_f0a3_26bf,
                0x1243_6b34_6eef_8e5b,
                0x47c6_6ad8_c478_d219,
            ],
            [
                0x14f5_8749_a38c_0237,
                0xc7f4_cd40_feb0_d83b,
                0x1eeb_704a_5bd8_c6d6,
            ],
            [
                0x5e50_15fe_38f9_e8cb,
                0x28e4_0569_6dda_d902,
                0x256a_fa7c_b15b_a63f,
            ],
            [
                0x2604_44b7_8755_dbff,
                0xdcc4_58bc_4b39_43ac,
                0xfe24_ebf1_c955_909b,
            ],
            [
                0xb9c7_b074_fae4_ba25,
                0xb906_d4f1_854c_83c0,
                0x2c98_e373_5acc_4e02,
            ],
        ],
        "decoded pixels changed"
    );
}

/// Bit-exact lock against OpenH264: proves the fingerprints above describe
/// the reference decoder's output and that all three references, list
/// construction and `ref_idx` decoding agree.
#[cfg(feature = "reference-decoder")]
#[test]
fn ref3_fixture_matches_openh264_bit_exactly() {
    use lite_encoder::codec::h264::differential;

    let report = differential::compare(REF3_FIXTURE, &mut Frontend::new())
        .expect("compare ref3 fixture");
    assert_eq!(report.reference_frames, EXPECTED_PICTURES);
    assert_eq!(report.subject_frames, EXPECTED_PICTURES);
    assert!(report.matches(), "ref3 fixture diverged: {report}");
}
