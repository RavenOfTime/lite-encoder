//! B-frame regression for the pure-Rust H.264 decoder.
//!
//! The fixture is documented in `tests/fixtures/README.md`. Its B pictures
//! predict from earlier and later references across both lists, including B
//! pictures used as references, and split partitions.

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

/// The MP4 fixture's access units as Annex B, with `parameter_sets` before
/// each keyframe.
fn mp4_units(parameter_sets: &[u8]) -> Vec<Vec<u8>> {
    let mut demux = Mp4Demuxer::new(BFRAME_MP4).expect("demux b-frame fixture");
    let length_size = nal_length_size(&demux.tracks()[0].extra_data).expect("length size");
    let mut units = Vec::new();
    while let Some(pkt) = demux.read_packet().expect("read packet") {
        let mut unit = Vec::new();
        if pkt.keyframe {
            unit.extend_from_slice(parameter_sets);
        }
        unit.extend_from_slice(&access_unit_to_annexb(&pkt.data, length_size).expect("annex b"));
        units.push(unit);
    }
    units
}

/// Clears `weighted_bipred_idc` in the fixture's PPS so B slices reach the
/// macroblock layer, where direct prediction is refused.
fn without_weighted_bipred(parameter_sets: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    for nal in annexb::nal_units(parameter_sets) {
        if nal.first().is_some_and(|header| header & 0x1f == 8) {
            let mut pps = nal.to_vec();
            let rbsp = &mut pps[1..];
            let mut bit = 0usize;
            let read_bit = |bit: &mut usize| {
                let value = (rbsp[*bit / 8] >> (7 - *bit % 8)) & 1;
                *bit += 1;
                value
            };
            let read_ue = |bit: &mut usize| -> u32 {
                let mut zeros = 0u32;
                while read_bit(bit) == 0 {
                    zeros += 1;
                }
                let mut value = 0u32;
                for _ in 0..zeros {
                    value = (value << 1) | u32::from(read_bit(bit));
                }
                (1 << zeros) - 1 + value
            };
            let _ = read_ue(&mut bit); // pic_parameter_set_id
            let _ = read_ue(&mut bit); // seq_parameter_set_id
            let _ = read_bit(&mut bit); // entropy_coding_mode_flag
            let _ = read_bit(&mut bit); // bottom_field_pic_order_in_frame_present_flag
            let groups = read_ue(&mut bit);
            assert_eq!(groups, 0, "fixture PPS carries no slice groups");
            let _ = read_ue(&mut bit); // num_ref_idx_l0_default_active_minus1
            let _ = read_ue(&mut bit); // num_ref_idx_l1_default_active_minus1
            let _ = read_bit(&mut bit); // weighted_pred_flag
            for offset in [bit, bit + 1] {
                rbsp[offset / 8] &= !(0x80 >> (offset % 8));
            }
            out.extend_from_slice(&[0, 0, 0, 1]);
            out.extend_from_slice(&pps);
        } else {
            out.extend_from_slice(&[0, 0, 0, 1]);
            out.extend_from_slice(nal);
        }
    }
    out
}

#[test]
fn implicit_b_weights_are_rejected() {
    let demux = Mp4Demuxer::new(BFRAME_MP4).expect("demux b-frame fixture");
    let parameter_sets = annexb_parameter_sets(&demux.tracks()[0].extra_data).expect("avcc");
    let units = mp4_units(&parameter_sets);
    let mut frontend = Frontend::new();
    let mut error = None;
    for unit in &units {
        if let Err(problem) = frontend.parse_access_unit(unit) {
            error = Some(problem);
            break;
        }
    }
    let error = error.expect("the fixture must contain a B slice");
    assert!(
        error
            .to_string()
            .contains("implicit B weights are not supported yet"),
        "{error}"
    );
}

#[test]
fn b_direct_prediction_is_rejected() {
    let demux = Mp4Demuxer::new(BFRAME_MP4).expect("demux b-frame fixture");
    let parameter_sets = annexb_parameter_sets(&demux.tracks()[0].extra_data).expect("avcc");
    let patched = without_weighted_bipred(&parameter_sets);
    let units = mp4_units(&patched);
    let mut frontend = Frontend::new();
    let mut error = None;
    for (index, unit) in units.iter().enumerate() {
        if let Err(problem) =
            frontend.decode_access_unit(unit, Duration::from_millis(index as u64 * 40))
        {
            error = Some(problem);
            break;
        }
    }
    let error = error.expect("the fixture must contain a B direct macroblock");
    assert!(
        error
            .to_string()
            .contains("B direct prediction is not supported yet"),
        "{error}"
    );
}
