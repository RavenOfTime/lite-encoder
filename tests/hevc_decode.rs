//! H.265 picture decoding tests: I, P and B pictures.
//!
//! Fixtures are documented in `tests/fixtures/README.md`. Expected CRCs are
//! ffmpeg 8.1's CRC-32 over each cropped picture, Y rows then Cb then Cr.

#[cfg(feature = "av1")]
use std::process::Command;
#[cfg(feature = "av1")]
use std::sync::atomic::{AtomicUsize, Ordering};

use lite_encoder::Error;
use lite_encoder::codec::h265::annexb;
use lite_encoder::codec::h265::decoder::{Outcome, PictureDecoder};
use lite_encoder::codec::h265::info::check_decodable;
use lite_encoder::codec::h265::hvcc;
use lite_encoder::codec::h265::nal::{is_bla, is_idr, NalHeader};
use lite_encoder::demux::{Demuxer, MkvDemuxer, Mp4Demuxer};
#[cfg(feature = "av1")]
use lite_encoder::media::Codec;
use lite_encoder::media::Frame;

const FIXTURE_174: &[u8] = include_bytes!("fixtures/x265-hevc-intra-174x142.hevc");
const FIXTURE_TILES: &[u8] =
    include_bytes!("fixtures/kvazaar-hevc-intra-tiles-176x144.hevc");
const FIXTURE_SCALING: &[u8] =
    include_bytes!("fixtures/x265-hevc-intra-scaling-slices-176x144.hevc");
const FIXTURE_LOSSLESS: &[u8] =
    include_bytes!("fixtures/x265-hevc-lossless-64x64.hevc");
const FIXTURE_352: &[u8] = include_bytes!("fixtures/x265-hevc-352x288.hevc");
const FIXTURE_MAIN10: &[u8] =
    include_bytes!("fixtures/x265-hevc-main10-sar16x11.mkv");
const FIXTURE_MP4: &[u8] = include_bytes!("fixtures/x265-hevc-aac-352x288.mp4");
const FIXTURE_PB: &[u8] = include_bytes!("fixtures/x265-hevc-pb-176x144.hevc");
const FIXTURE_WEIGHTED: &[u8] = include_bytes!("fixtures/x265-hevc-weighted-176x144.hevc");
const FIXTURE_AMP: &[u8] = include_bytes!("fixtures/kvazaar-hevc-pb-amp-176x144.hevc");
const FIXTURE_CROP: &[u8] = include_bytes!("fixtures/x265-hevc-pb-crop-170x138.hevc");
const FIXTURE_CRA: &[u8] = include_bytes!("fixtures/x265-hevc-cra-rasl-176x144.hevc");

fn crc(frame: &Frame) -> u32 {
    let size = (frame.width as usize, frame.height as usize);
    let half = (size.0.div_ceil(2), size.1.div_ceil(2));
    let rows = [size, half, half].into_iter().enumerate().flat_map(|(p, (width, height))| {
        (0..height).flat_map(move |y| &frame.planes[p][y * frame.strides[p]..][..width])
    });
    crc_of_bytes(rows.copied())
}

fn crc_of_bytes(bytes: impl Iterator<Item = u8>) -> u32 {
    let mut c = !0u32;
    for byte in bytes {
        c ^= u32::from(byte);
        for _ in 0..8 {
            c = if c & 1 == 1 {
                (c >> 1) ^ 0xEDB8_8320
            } else {
                c >> 1
            };
        }
    }
    !c
}

/// Collects the output pictures of a stream, then puts them in output
/// order: by coded video sequence (a new one at each IDR or BLA picture,
/// none of the fixtures has an end of sequence), then by order count.
#[derive(Default)]
struct OutputOrder {
    sequence: u32,
    pictures: Vec<(u32, i32, Frame)>,
}

impl OutputOrder {
    fn add(&mut self, outcome: Outcome) {
        if let Outcome::Picture(picture) = outcome {
            if is_idr(picture.nal_unit_type) || is_bla(picture.nal_unit_type) {
                self.sequence += 1;
            }
            if picture.pic_output_flag {
                self.pictures.push((self.sequence, picture.pic_order_cnt, picture.frame));
            }
        }
    }

    fn frames(mut self) -> Vec<Frame> {
        self.pictures.sort_by_key(|(sequence, poc, _)| (*sequence, *poc));
        self.pictures.into_iter().map(|(_, _, frame)| frame).collect()
    }
}

fn decode_stream(stream: &[u8], loop_filters: bool) -> Result<Vec<Frame>, Error> {
    let units = annexb::access_units(stream);
    let mut decoder = PictureDecoder::new();
    decoder.set_loop_filters(loop_filters);
    let mut order = OutputOrder::default();
    for unit in &units {
        let nals: Vec<&[u8]> = annexb::nal_units(unit).collect();
        order.add(decoder.decode(&nals)?);
    }
    Ok(order.frames())
}

fn check_fixture(
    name: &str,
    stream: &[u8],
    size: (u32, u32),
    loop_filters: bool,
    expected: &[u32],
) {
    let frames = decode_stream(stream, loop_filters)
        .unwrap_or_else(|e| panic!("{name}: decode failed: {e}"));
    assert_eq!(frames.len(), expected.len(), "{name}: picture count");
    for (i, frame) in frames.iter().enumerate() {
        assert_eq!(
            (frame.width, frame.height),
            size,
            "{name}: picture {i} size"
        );
        assert_eq!(frame.strides[0], size.0 as usize, "{name}: picture {i} stride");
        assert_eq!(frame.concealed_macroblocks, 0);
        assert_eq!(crc(frame), expected[i], "{name}: picture {i} CRC");
    }
}

#[test]
fn x265_intra_fixture_crcs_with_loop_filters() {
    check_fixture(
        "x265-hevc-intra-174x142",
        FIXTURE_174,
        (174, 142),
        true,
        &[0xee0c_cb46, 0x1ca5_8685, 0xd501_8249],
    );
}

#[test]
fn x265_intra_fixture_crcs_without_loop_filters() {
    check_fixture(
        "x265-hevc-intra-174x142",
        FIXTURE_174,
        (174, 142),
        false,
        &[0xdd6b_f374, 0x912f_9706, 0x1ab9_6357],
    );
}

#[test]
fn kvazaar_tiles_fixture_crcs_with_loop_filters() {
    check_fixture(
        "kvazaar-hevc-intra-tiles-176x144",
        FIXTURE_TILES,
        (176, 144),
        true,
        &[0xecf8_2685, 0xafb7_99d3],
    );
}

#[test]
fn kvazaar_tiles_fixture_crcs_without_loop_filters() {
    check_fixture(
        "kvazaar-hevc-intra-tiles-176x144",
        FIXTURE_TILES,
        (176, 144),
        false,
        &[0x294f_992f, 0x7b8f_70ec],
    );
}

#[test]
fn x265_scaling_slices_fixture_crcs() {
    check_fixture(
        "x265-hevc-intra-scaling-slices-176x144",
        FIXTURE_SCALING,
        (176, 144),
        true,
        &[0x5b6e_8cfd, 0x6240_f59b],
    );
}

#[test]
fn x265_lossless_fixture_crc() {
    check_fixture(
        "x265-hevc-lossless-64x64",
        FIXTURE_LOSSLESS,
        (64, 64),
        true,
        &[0xf94d_3681],
    );
}

const CRCS_352: [u32; 25] = [
    0xc5d7_88ed, 0x0c03_87bf, 0xe112_75b0, 0xacea_7215, 0x263c_623a, 0x3026_da37,
    0x1359_009e, 0x81a0_6143, 0x193a_34a8, 0x06e3_4002, 0x7b55_cc1f, 0x2c36_5592,
    0xd4e6_041f, 0x0f1a_7a49, 0xee20_a973, 0xdf44_236e, 0xd27c_5a43, 0x11b8_b3d9,
    0x729b_09a3, 0xce2b_5924, 0x4f59_d8cd, 0xf241_1b2d, 0x08e1_3fa6, 0x5f5c_fe00,
    0x9889_6abd,
];

#[test]
fn existing_352x288_fixture_all_pictures() {
    check_fixture("x265-hevc-352x288", FIXTURE_352, (352, 288), true, &CRCS_352);
}

#[test]
fn x265_pb_fixture_crcs_with_loop_filters() {
    check_fixture(
        "x265-hevc-pb-176x144",
        FIXTURE_PB,
        (176, 144),
        true,
        &[
            0x389d_553f, 0x4a19_1a1c, 0x7332_d8b7, 0xcb8c_4713, 0x0b86_1844, 0xa2ac_ac05,
            0x7fca_994b, 0x39f2_805e, 0xe101_f964, 0xd1c8_9352, 0x3162_6f95, 0x0e23_3ae6,
        ],
    );
}

#[test]
fn x265_pb_fixture_crcs_without_loop_filters() {
    check_fixture(
        "x265-hevc-pb-176x144",
        FIXTURE_PB,
        (176, 144),
        false,
        &[
            0x1b2c_978b, 0x42d1_ab66, 0x0273_2982, 0x1428_44a2, 0x2b8d_d201, 0x71ad_5963,
            0x567b_9795, 0x2919_865f, 0xcadc_6831, 0x65d2_e748, 0xe427_eb89, 0xdddd_e8e9,
        ],
    );
}

#[test]
fn x265_weighted_fixture_crcs() {
    check_fixture(
        "x265-hevc-weighted-176x144",
        FIXTURE_WEIGHTED,
        (176, 144),
        true,
        &[
            0xc451_9db4, 0x19b7_a9d1, 0x2b27_250b, 0xc0bf_60d6, 0x57c7_e0cb, 0xe54a_2369,
            0x6ea6_665d, 0x0d58_ca18, 0x4b92_1253, 0xf390_14c7, 0x6e0c_62dd, 0x3cf1_be71,
        ],
    );
}

#[test]
fn kvazaar_amp_fixture_crcs() {
    check_fixture(
        "kvazaar-hevc-pb-amp-176x144",
        FIXTURE_AMP,
        (176, 144),
        true,
        &[
            0x50f7_345f, 0x99b5_e307, 0x8109_1ee1, 0x7202_07dc, 0x81e9_4cd7, 0xf12e_c02b,
            0xf813_c7b0, 0xf067_dced, 0x0838_5f9c, 0x6254_02a7,
        ],
    );
}

#[test]
fn x265_crop_fixture_crcs() {
    check_fixture(
        "x265-hevc-pb-crop-170x138",
        FIXTURE_CROP,
        (170, 138),
        true,
        &[
            0x0083_668f, 0x2650_7971, 0x5066_dcaf, 0x3782_df73, 0x7b32_b50b, 0x275a_a53f,
            0xf7ac_49c4, 0xbc61_dd64, 0x9b83_3ab9, 0x82d1_a635,
        ],
    );
}

#[test]
fn cra_fixture_skips_its_rasl_picture_and_orders_by_order_count() {
    let units = annexb::access_units(FIXTURE_CRA);
    let mut decoder = PictureDecoder::new();
    let mut skipped = 0;
    let mut decoded: Vec<(i32, u8)> = Vec::new();
    let mut order = OutputOrder::default();
    for unit in &units {
        let nals: Vec<&[u8]> = annexb::nal_units(unit).collect();
        let outcome = decoder.decode(&nals).unwrap();
        match &outcome {
            Outcome::SkippedRasl => skipped += 1,
            Outcome::Picture(picture) => {
                decoded.push((picture.pic_order_cnt, picture.nal_unit_type));
            }
            Outcome::NoPicture => {}
            Outcome::DeepPicture(_) | Outcome::PlanarPicture(_) => panic!("a picture of 4:2:0 with 8 bits"),
        }
        order.add(outcome);
    }
    assert_eq!(skipped, 1);
    // The CRA starts the coded video sequence, so its order count is its
    // LSB, 16; the pictures after it follow in decoding order.
    assert_eq!(decoded.first(), Some(&(16, 21)));
    assert_eq!(decoded.len(), 4);
    let frames = order.frames();
    let crcs: Vec<u32> = frames.iter().map(crc).collect();
    assert_eq!(crcs, [0x98de_f0fa, 0x2e57_46aa, 0x26f7_e5de, 0x3c4e_a483]);
    let mut pocs: Vec<i32> = decoded.iter().map(|(poc, _)| *poc).collect();
    pocs.sort_unstable();
    assert_eq!(pocs[0], 16, "nothing before the CRA is output");
}

/// The first slice segment of an access unit, cut to half its length.
fn cut_first_slice(unit: &[u8]) -> Vec<Vec<u8>> {
    let mut nals: Vec<Vec<u8>> = annexb::nal_units(unit).map(<[u8]>::to_vec).collect();
    let slice = vcl_indices(&nals)[0];
    let half = (nals[slice].len() / 2).max(3);
    nals[slice].truncate(half);
    nals
}

#[test]
fn a_damaged_p_picture_is_an_error_and_decoding_recovers_at_an_irap() {
    let units = annexb::access_units(FIXTURE_352);
    let mut decoder = PictureDecoder::new();
    let first: Vec<&[u8]> = annexb::nal_units(&units[0]).collect();
    let Outcome::Picture(picture) = decoder.decode(&first).unwrap() else {
        panic!("first access unit must decode to a picture");
    };
    assert_eq!(crc(&picture.frame), CRCS_352[0]);

    // The second access unit holds a P or B slice; cut in half it is an
    // error, and the picture is not kept.
    let damaged = cut_first_slice(&units[1]);
    let refs: Vec<&[u8]> = damaged.iter().map(Vec::as_slice).collect();
    assert!(decoder.decode(&refs).is_err());

    // The IDR decodes again to its checksum.
    let Outcome::Picture(again) = decoder.decode(&first).unwrap() else {
        panic!("recovery access unit must decode to a picture");
    };
    assert_eq!(crc(&again.frame), CRCS_352[0]);

    // Damage a later picture before the CRA in the middle of the stream:
    // the CRA and every trailing picture after it decode to the clean
    // stream's checksums.
    let clean = decode_with_order_counts(&units, None);
    let damaged = decode_with_order_counts(&units, Some(3));
    let cra = units
        .iter()
        .position(|unit| {
            annexb::nal_units(unit).any(|nal| NalHeader::parse(nal).is_some_and(|h| h.nal_unit_type == 21))
        })
        .unwrap();
    assert!(cra > 3);
    let mut checked = 0;
    for (index, (result, kind)) in damaged.iter().enumerate() {
        if index == 3 {
            assert!(result.is_none(), "the damaged picture is an error");
            continue;
        }
        let rasl = *kind == 8 || *kind == 9;
        if index >= cra && !rasl {
            assert_eq!(result, &clean[index].0, "access unit {index}");
            checked += 1;
        }
    }
    assert!(checked >= 10, "trailing pictures checked: {checked}");
}

/// Decode every access unit, cutting `damage`'s first slice in half; give
/// each unit's (order count, CRC) or `None` on error, with its NAL type.
fn decode_with_order_counts(units: &[Vec<u8>], damage: Option<usize>) -> Vec<(Option<(i32, u32)>, u8)> {
    let mut decoder = PictureDecoder::new();
    let mut out = Vec::new();
    for (index, unit) in units.iter().enumerate() {
        let nals = if Some(index) == damage {
            cut_first_slice(unit)
        } else {
            annexb::nal_units(unit).map(<[u8]>::to_vec).collect()
        };
        let kind = nals
            .iter()
            .filter_map(|nal| NalHeader::parse(nal))
            .find(|h| h.nal_unit_type <= 31)
            .map_or(255, |h| h.nal_unit_type);
        let refs: Vec<&[u8]> = nals.iter().map(Vec::as_slice).collect();
        let result = match decoder.decode(&refs) {
            Ok(Outcome::Picture(picture)) => Some((picture.pic_order_cnt, crc(&picture.frame))),
            Ok(_) | Err(_) => None,
        };
        out.push((result, kind));
    }
    out
}

#[test]
fn a_missing_reference_picture_is_replaced_without_an_error() {
    // Decoding order of the fixture: order counts 0, 3, 2, 1, 8, 6, 4, 5,
    // 7, 10, 9, 11. Access unit 4 is the P picture with order count 8,
    // which later pictures refer to.
    let units = annexb::access_units(FIXTURE_PB);
    let clean = decode_with_order_counts(&units, None);
    assert_eq!(clean[4].0.map(|(poc, _)| poc), Some(8));
    let mut decoder = PictureDecoder::new();
    let mut results = Vec::new();
    for (index, unit) in units.iter().enumerate() {
        if index == 4 {
            continue;
        }
        let nals: Vec<&[u8]> = annexb::nal_units(unit).collect();
        match decoder.decode(&nals).unwrap() {
            Outcome::Picture(picture) => results.push((index, picture.pic_order_cnt, crc(&picture.frame))),
            _ => panic!("access unit {index} must decode to a picture"),
        }
    }
    assert_eq!(results.len(), units.len() - 1);
    // The pictures before the gap keep their checksums.
    for &(index, poc, value) in &results[..4] {
        assert_eq!(Some((poc, value)), clean[index].0, "access unit {index}");
    }
}

#[test]
fn mp4_packets_decode_to_the_same_pictures() {
    let mut demux = Mp4Demuxer::new(FIXTURE_MP4).unwrap();
    let track = demux.tracks()[0].clone();
    let record = hvcc::parse_record(&track.extra_data).unwrap();
    let length_size = usize::from(record.length_size_minus_one) + 1;
    let mut decoder = PictureDecoder::new();
    let mut parameter_sets: Vec<&[u8]> = Vec::new();
    for array in &record.arrays {
        for nal in &array.nals {
            parameter_sets.push(nal.as_slice());
        }
    }
    assert!(matches!(decoder.decode(&parameter_sets).unwrap(), Outcome::NoPicture));
    let mut order = OutputOrder::default();
    while let Some(packet) = demux.read_packet().unwrap() {
        if packet.track != track.id {
            continue;
        }
        let nals = split_length_prefixed(&packet.data, length_size);
        order.add(decoder.decode(&nals).unwrap());
    }
    let crcs: Vec<u32> = order.frames().iter().map(crc).collect();
    assert_eq!(crcs, CRCS_352);
}

/// The NAL units of an MP4 sample: each behind a big-endian length of
/// `length_size` bytes.
fn split_length_prefixed(data: &[u8], length_size: usize) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut rest = data;
    while rest.len() >= length_size {
        let (prefix, tail) = rest.split_at(length_size);
        let len = prefix.iter().fold(0usize, |len, &byte| (len << 8) | usize::from(byte));
        assert!(len <= tail.len(), "NAL unit length runs past the sample");
        out.push(&tail[..len]);
        rest = &tail[len..];
    }
    assert!(rest.is_empty(), "sample ends inside a length prefix");
    out
}

/// The pictures of ffmpeg in output order. Samples of more than 8 bits count as
/// two bytes, the low one first.
#[test]
fn main10_mkv_packets_decode_to_the_expected_pictures() {
    let mut demux = MkvDemuxer::new(FIXTURE_MAIN10).unwrap();
    let track = demux.tracks()[0].clone();
    let record = hvcc::parse_record(&track.extra_data).unwrap();
    let length_size = usize::from(record.length_size_minus_one) + 1;
    let parameter_sets: Vec<&[u8]> =
        record.arrays.iter().flat_map(|array| &array.nals).map(Vec::as_slice).collect();
    let mut decoder = PictureDecoder::new();
    assert!(matches!(decoder.decode(&parameter_sets).unwrap(), Outcome::NoPicture));
    let mut pictures = Vec::new();
    while let Some(packet) = demux.read_packet().unwrap() {
        match decoder.decode(&split_length_prefixed(&packet.data, length_size)).unwrap() {
            Outcome::DeepPicture(picture) => {
                let frame = &picture.frame;
                assert_eq!((frame.width, frame.height, frame.bit_depths), (352, 288, [10, 10]));
                let bytes = frame.planes.iter().flatten().flat_map(|sample| sample.to_le_bytes());
                pictures.push((picture.pic_order_cnt, crc_of_bytes(bytes)));
            }
            other => panic!("not a picture of 10 bits: {other:?}"),
        }
    }
    pictures.sort_unstable();
    let crcs: Vec<u32> = pictures.into_iter().map(|(_, crc)| crc).collect();
    assert_eq!(
        crcs,
        [
            0xd384_ef90, 0x93bb_b0e9, 0x9901_3e09, 0x805c_0758, 0x05e7_8c02, 0xd6f9_87cb,
            0x9217_5f1e, 0x07f8_d006, 0x2629_a893, 0xf00b_918e, 0xb577_3ad9, 0x000c_5743,
            0x5669_bac5, 0x84ea_aeb2, 0x5cb8_1c1a, 0x187e_cf2b, 0x956f_0c42, 0xdd5a_be9e,
            0xa600_0aea, 0x4473_7c61, 0x8304_085b, 0x0523_932e, 0x1f0a_c0ec, 0x1c90_5060,
            0x3b67_aa1c,
        ]
    );
}

// ---------------------------------------------------------- synthetic SPS --

struct BitWriter {
    bytes: Vec<u8>,
    bit: usize,
}

impl BitWriter {
    fn new() -> Self {
        BitWriter {
            bytes: Vec::new(),
            bit: 0,
        }
    }
    fn bit(&mut self, value: bool) {
        if self.bit.is_multiple_of(8) {
            self.bytes.push(0);
        }
        if value {
            let last = self.bytes.len() - 1;
            self.bytes[last] |= 1 << (7 - self.bit % 8);
        }
        self.bit += 1;
    }
    fn u(&mut self, width: u32, value: u32) {
        for i in (0..width).rev() {
            self.bit((value >> i) & 1 != 0);
        }
    }
    fn ue(&mut self, value: u32) {
        let code = u64::from(value) + 1;
        let width = 64 - code.leading_zeros();
        for _ in 0..width - 1 {
            self.bit(false);
        }
        for i in (0..width).rev() {
            self.bit((code >> i) & 1 != 0);
        }
    }
    fn trailing(&mut self) {
        self.bit(true);
        while !self.bit.is_multiple_of(8) {
            self.bit(false);
        }
    }
    fn finish(self) -> Vec<u8> {
        self.bytes
    }
}

fn escape_nal(header: [u8; 2], rbsp: &[u8]) -> Vec<u8> {
    let mut raw = Vec::with_capacity(2 + rbsp.len());
    raw.extend_from_slice(&header);
    raw.extend_from_slice(rbsp);
    let mut out = Vec::with_capacity(raw.len() + 8);
    let mut zeros = 0usize;
    for b in raw {
        if zeros >= 2 && b <= 3 {
            out.push(3);
            zeros = 0;
        }
        out.push(b);
        if b == 0 {
            zeros += 1;
        } else {
            zeros = 0;
        }
    }
    out
}

fn write_fixture_ptl(w: &mut BitWriter) {
    w.u(2, 0); // general_profile_space
    w.bit(false); // general_tier_flag
    w.u(5, 1); // general_profile_idc
    w.u(32, 0x6000_0000); // compatibility flags 1 and 2
    w.bit(true); // progressive_source
    w.bit(false); // interlaced_source
    w.bit(false); // non_packed_constraint
    w.bit(true); // frame_only_constraint
    w.u(7, 0);
    w.bit(false);
    w.u(24, 0);
    w.u(11, 0);
    w.bit(false); // general_inbld_flag
    w.u(8, 60); // general_level_idc
}

fn synthetic_sps(chroma_format_idc: u32, separate_planes: bool, range_extension: bool) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.u(4, 0); // sps_video_parameter_set_id
    w.u(3, 0); // sps_max_sub_layers_minus1
    w.bit(true); // sps_temporal_id_nesting_flag
    write_fixture_ptl(&mut w);
    w.ue(0); // sps_seq_parameter_set_id
    w.ue(chroma_format_idc);
    if chroma_format_idc == 3 {
        w.bit(separate_planes); // separate_colour_plane_flag
    }
    w.ue(352);
    w.ue(288);
    w.bit(false); // conformance_window_flag
    w.ue(0); // bit_depth_luma_minus8
    w.ue(0); // bit_depth_chroma_minus8
    w.ue(4); // log2_max_pic_order_cnt_lsb_minus4
    w.bit(true); // sps_sub_layer_ordering_info_present_flag
    w.ue(4); // sps_max_dec_pic_buffering_minus1[0]
    w.ue(2); // sps_max_num_reorder_pics[0]
    w.ue(4); // sps_max_latency_increase_plus1[0]
    w.ue(0); // log2_min_luma_coding_block_size_minus3
    w.ue(3); // log2_diff_max_min_luma_coding_block_size
    w.ue(0); // log2_min_luma_transform_block_size_minus2
    w.ue(3); // log2_diff_max_min_luma_transform_block_size
    w.ue(0); // max_transform_hierarchy_depth_inter
    w.ue(0); // max_transform_hierarchy_depth_intra
    w.bit(false); // scaling_list_enabled_flag
    w.bit(false); // amp_enabled_flag
    w.bit(true); // sample_adaptive_offset_enabled_flag
    w.bit(false); // pcm_enabled_flag
    w.ue(0); // num_short_term_ref_pic_sets
    w.bit(false); // long_term_ref_pics_present_flag
    w.bit(true); // sps_temporal_mvp_enabled_flag
    w.bit(true); // strong_intra_smoothing_enabled_flag
    w.bit(false); // vui_parameters_present_flag
    if range_extension {
        w.bit(true); // sps_extension_present_flag
        w.bit(true); // sps_range_extension_flag
        w.bit(false); // sps_multilayer_extension_flag
        w.bit(false); // sps_3d_extension_flag
        w.bit(false); // sps_scc_extension_flag
        w.u(4, 0); // sps_extension_4bits
        for _ in 0..9 {
            w.bit(false); // range extension flags
        }
    } else {
        w.bit(false); // sps_extension_present_flag
    }
    w.trailing();
    escape_nal([0x42, 0x01], &w.finish())
}

fn first_unit_with_synthetic_sps(sps: &[u8]) -> Vec<Vec<u8>> {
    let units = annexb::access_units(FIXTURE_352);
    let mut nals: Vec<Vec<u8>> =
        annexb::nal_units(&units[0]).map(|n| n.to_vec()).collect();
    let mut replaced = false;
    for nal in &mut nals {
        if NalHeader::parse(nal)
            .is_some_and(|h| h.nuh_layer_id == 0 && h.nal_unit_type == 33)
        {
            *nal = sps.to_vec();
            replaced = true;
        }
    }
    assert!(replaced, "fixture access unit has an SPS");
    nals
}

#[test]
fn separate_colour_planes_are_refused_with_their_own_message() {
    let nals = first_unit_with_synthetic_sps(&synthetic_sps(3, true, false));
    let stream: Vec<u8> = nals.iter().flat_map(|nal| [&[0, 0, 0, 1], &nal[..]].concat()).collect();
    match check_decodable(&annexb::parameter_sets(&stream)) {
        Err(Error::Decode(message)) => assert_eq!(
            message,
            "H.265 colour planes that are coded apart are not decoded yet"
        ),
        other => panic!("not refused: {other:?}"),
    }
}

#[test]
fn a_range_extension_that_switches_nothing_on_changes_nothing() {
    let picture = |range_extension: bool| {
        let sps = synthetic_sps(1, false, range_extension);
        let nals = first_unit_with_synthetic_sps(&sps);
        let refs: Vec<&[u8]> = nals.iter().map(|n| n.as_slice()).collect();
        match PictureDecoder::new().decode(&refs) {
            Ok(Outcome::Picture(picture)) => crc(&picture.frame),
            Ok(_) => panic!("not an 8-bit 4:2:0 picture"),
            Err(error) => panic!("{error}"),
        }
    };
    assert_eq!(picture(true), picture(false));
}

// ---------------------------------------------------------------- damage --

fn first_unit_owned(stream: &[u8]) -> Vec<Vec<u8>> {
    let units = annexb::access_units(stream);
    annexb::nal_units(&units[0]).map(|n| n.to_vec()).collect()
}

fn vcl_indices(nals: &[Vec<u8>]) -> Vec<usize> {
    nals.iter()
        .enumerate()
        .filter_map(|(i, nal)| {
            NalHeader::parse(nal).and_then(|h| {
                if h.nuh_layer_id == 0 && h.nal_unit_type <= 31 {
                    Some(i)
                } else {
                    None
                }
            })
        })
        .collect()
}

fn decode_nals(nals: &[Vec<u8>]) -> Result<Outcome, Error> {
    let refs: Vec<&[u8]> = nals.iter().map(|n| n.as_slice()).collect();
    PictureDecoder::new().decode(&refs)
}

#[test]
fn last_slice_cut_in_half_is_an_error() {
    let mut nals = first_unit_owned(FIXTURE_174);
    let slices = vcl_indices(&nals);
    assert_eq!(slices.len(), 1, "174x142 fixture has one slice per picture");
    let last = slices[0];
    let half = (nals[last].len() / 2).max(2);
    nals[last].truncate(half);
    assert!(decode_nals(&nals).is_err());
}

#[test]
fn removing_one_of_three_slices_reports_missing_ctbs() {
    let mut nals = first_unit_owned(FIXTURE_SCALING);
    let slices = vcl_indices(&nals);
    assert_eq!(slices.len(), 3, "scaling fixture has three slices");
    nals.remove(slices[1]);
    match decode_nals(&nals) {
        Err(Error::Decode(message)) => {
            assert!(message.contains("missing"), "missing-CTB error: {message}")
        }
        Err(other) => panic!("unexpected error: {other}"),
        Ok(_) => panic!("missing slice was not reported"),
    }
}

#[test]
fn removing_first_slice_is_an_error() {
    let mut nals = first_unit_owned(FIXTURE_SCALING);
    let slices = vcl_indices(&nals);
    assert_eq!(slices.len(), 3, "scaling fixture has three slices");
    nals.remove(slices[0]);
    assert!(decode_nals(&nals).is_err());
}

#[cfg(feature = "av1")]
#[test]
fn liteenc_transcodes_hevc_to_av1() {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "liteenc-hevc-av1-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("in.hevc");
    let output = dir.join("out.mkv");
    std::fs::write(&input, FIXTURE_352).unwrap();
    let run = Command::new(env!("CARGO_BIN_EXE_liteenc"))
        .arg("-i")
        .arg(&input)
        .args(["-c:v", "av1"])
        .arg(&output)
        .output()
        .expect("run liteenc");
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "stderr: {stderr}");
    let bytes = std::fs::read(&output).expect("read output");
    let mut converted = MkvDemuxer::new(&bytes).expect("output MKV");
    assert_eq!(converted.tracks()[0].codec, Codec::Av1);
    let mut pictures = 0;
    while converted.read_packet().expect("read packet").is_some() {
        pictures += 1;
    }
    assert_eq!(pictures, 25);
    drop(std::fs::remove_dir_all(&dir));
}
