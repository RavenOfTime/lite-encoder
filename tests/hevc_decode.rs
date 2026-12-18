//! H.265 I-picture decoding tests.
//!
//! Fixtures are documented in `tests/fixtures/README.md`. Expected CRCs are
//! ffmpeg 8.1's CRC-32 over each cropped picture, Y rows then Cb then Cr.

#[cfg(feature = "av1")]
use std::process::Command;
#[cfg(feature = "av1")]
use std::sync::atomic::{AtomicUsize, Ordering};

use lite_encoder::Error;
use lite_encoder::codec::h265::annexb;
use lite_encoder::codec::h265::decoder::{
    Outcome, PictureDecoder, INTER_NOT_DECODED,
};
use lite_encoder::codec::h265::hvcc;
use lite_encoder::codec::h265::nal::NalHeader;
use lite_encoder::demux::{Demuxer, MkvDemuxer};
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

fn decode_stream(stream: &[u8], loop_filters: bool) -> Result<Vec<Frame>, Error> {
    let units = annexb::access_units(stream);
    let mut decoder = PictureDecoder::new();
    decoder.set_loop_filters(loop_filters);
    let mut frames = Vec::new();
    for unit in &units {
        let nals: Vec<&[u8]> = annexb::nal_units(unit).collect();
        match decoder.decode(&nals)? {
            Outcome::NoPicture | Outcome::SkippedRasl => {}
            Outcome::Picture(picture) => {
                if picture.pic_output_flag {
                    frames.push(picture.frame);
                }
            }
        }
    }
    Ok(frames)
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

#[test]
fn existing_352x288_fixture_first_picture_then_p_slice_error_then_recovery() {
    let units = annexb::access_units(FIXTURE_352);
    assert!(units.len() >= 2, "fixture needs at least two access units");
    let nals0: Vec<&[u8]> = annexb::nal_units(&units[0]).collect();
    let nals1: Vec<&[u8]> = annexb::nal_units(&units[1]).collect();
    let mut decoder = PictureDecoder::new();

    let first = match decoder.decode(&nals0).unwrap() {
        Outcome::Picture(picture) => {
            assert!(picture.pic_output_flag);
            picture.frame
        }
        _ => panic!("first access unit must decode to a picture"),
    };
    assert_eq!((first.width, first.height), (352, 288));
    assert_eq!(crc(&first), 0xc5d7_88ed);

    match decoder.decode(&nals1) {
        Err(Error::Decode(message)) => assert_eq!(message, INTER_NOT_DECODED),
        Ok(Outcome::NoPicture) => panic!("second unit must be refused"),
        Ok(Outcome::SkippedRasl) => panic!("second unit must be refused"),
        Ok(Outcome::Picture(_)) => panic!("second unit must be refused"),
        Err(other) => panic!("second unit: {other}"),
    }

    let again = match decoder.decode(&nals0).unwrap() {
        Outcome::Picture(picture) => picture.frame,
        _ => panic!("recovery access unit must decode to a picture"),
    };
    assert_eq!(crc(&again), 0xc5d7_88ed);
}

fn split_sample_nals(data: &[u8], length_size: usize) -> Vec<&[u8]> {
    if data.starts_with(&[0, 0, 0, 1]) || data.starts_with(&[0, 0, 1]) {
        return annexb::nal_units(data).collect();
    }
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos + length_size <= data.len() {
        let mut len = 0usize;
        for &byte in &data[pos..pos + length_size] {
            len = (len << 8) | usize::from(byte);
        }
        pos += length_size;
        if pos + len > data.len() {
            break;
        }
        if len > 0 {
            out.push(&data[pos..pos + len]);
        }
        pos += len;
    }
    out
}

#[test]
fn main10_mkv_record_is_refused_before_decoding() {
    let mut demux = MkvDemuxer::new(FIXTURE_MAIN10).unwrap();
    let track = demux.tracks()[0].clone();
    let record = hvcc::parse_record(&track.extra_data).unwrap();
    let sample = demux.read_packet().unwrap().unwrap();
    let length_size = 4usize;
    let mut nals: Vec<&[u8]> = Vec::new();
    for array in &record.arrays {
        for nal in &array.nals {
            nals.push(nal.as_slice());
        }
    }
    let sample_nals = split_sample_nals(&sample.data, length_size);
    nals.extend(sample_nals);

    let mut decoder = PictureDecoder::new();
    match decoder.decode(&nals) {
        Err(Error::Decode(message)) => {
            assert!(
                message.contains("10-bit"),
                "10-bit error names the format: {message}"
            );
        }
        Err(other) => panic!("unexpected error: {other}"),
        Ok(_) => panic!("Main 10 picture was not refused"),
    }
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

fn synthetic_sps(chroma_format_idc: u32, range_extension: bool) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.u(4, 0); // sps_video_parameter_set_id
    w.u(3, 0); // sps_max_sub_layers_minus1
    w.bit(true); // sps_temporal_id_nesting_flag
    write_fixture_ptl(&mut w);
    w.ue(0); // sps_seq_parameter_set_id
    w.ue(chroma_format_idc);
    if chroma_format_idc == 3 {
        w.bit(false); // separate_colour_plane_flag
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
fn synthetic_422_sps_is_refused_with_its_own_message() {
    let sps = synthetic_sps(2, false);
    let nals = first_unit_with_synthetic_sps(&sps);
    let refs: Vec<&[u8]> = nals.iter().map(|n| n.as_slice()).collect();
    match PictureDecoder::new().decode(&refs) {
        Err(Error::Decode(message)) => assert_eq!(
            message,
            "H.265 4:2:2 pictures are not decoded yet"
        ),
        Err(other) => panic!("unexpected error: {other}"),
        Ok(_) => panic!("4:2:2 SPS was not refused"),
    }
}

#[test]
fn synthetic_range_extension_sps_is_refused_with_its_own_message() {
    let sps = synthetic_sps(1, true);
    let nals = first_unit_with_synthetic_sps(&sps);
    let refs: Vec<&[u8]> = nals.iter().map(|n| n.as_slice()).collect();
    match PictureDecoder::new().decode(&refs) {
        Err(Error::Decode(message)) => assert_eq!(
            message,
            "H.265 range extension is not decoded yet"
        ),
        Err(other) => panic!("unexpected error: {other}"),
        Ok(_) => panic!("range-extension SPS was not refused"),
    }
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
fn liteenc_still_refuses_to_transcode_hevc_to_av1() {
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
    assert!(!run.status.success());
    assert!(
        stderr.contains("cannot decode hevc; this build decodes h264 only"),
        "stderr: {stderr}"
    );
    drop(std::fs::remove_dir_all(&dir));
}
