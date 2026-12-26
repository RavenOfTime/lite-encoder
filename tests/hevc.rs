//! H.265 read, parse, probe and copy tests.
//!
//! The checked-in fixtures are documented in `tests/fixtures/README.md`.
//! Expected header values, POC order and the `hvcC` record come from
//! ffmpeg 8.1: its `trace_headers` output, its display order and the
//! `hvcC` record its MP4 muxer writes.

use std::cell::RefCell;
use std::io::Write;
use std::path::PathBuf;
use std::process::Command;
use std::rc::Rc;
use std::time::Duration;

use lite_encoder::codec::h265::{
    annexb as hevc_annexb,
    bits::{Bits, Field},
    hvcc, info,
    nal::{is_rasl, NalHeader},
    params::{
        parse_sps, parse_st_ref_pic_set, parse_vps, ParameterSets, Sps,
    },
    poc::{self, OutputInfo, Picture},
    slice::parse_slice_header,
};
use lite_encoder::demux::{
    AnnexBDemuxer, Demuxer, MkvDemuxer, Mp4Demuxer, TsDemuxer,
};
use lite_encoder::media::{
    Codec, Display, Packet, PixelAspect, Rotation, Track, TrackKind,
};
use lite_encoder::mux::ebml::{self, id};
use lite_encoder::mux::{MkvMuxer, Mp4Muxer};

const FIXTURE_HEVC: &[u8] = include_bytes!("fixtures/x265-hevc-352x288.hevc");
const FIXTURE_TS: &[u8] = include_bytes!("fixtures/x265-hevc-352x288.ts");
const FIXTURE_MP4: &[u8] = include_bytes!("fixtures/x265-hevc-aac-352x288.mp4");
const FIXTURE_MKV: &[u8] = include_bytes!("fixtures/x265-hevc-main10-sar16x11.mkv");

/// Display position of each access unit in decode order. The MP4 fixture's
/// packet times divided by its 40 ms frame period give the same list.
const DISPLAY_POSITIONS: [usize; 25] = [
    0, 2, 1, 5, 4, 3, 6, 9, 8, 7, 12, 11, 10, 16, 14, 13, 15, 19, 18, 17, 20,
    23, 22, 21, 24,
];

/// `hvcC` record ffmpeg writes for:
/// `ffmpeg -fflags +genpts -framerate 25 -i x265-hevc-352x288.hevc -c copy -tag:v hvc1 out.mp4`
/// Dumped with `hvcc_dump.py --hex`.
const FFMPEG_RECORD_HEX: &str = "0101600000009000000000003cf000fcfdf8f800000f03a00001001840010c01ffff01600000030090000003000003003c959409a10001002942010101600000030090000003000003003ca00b08048596565924caf0168080000003008000000c84a2000100084401c172b4624000";

#[derive(Clone)]
struct SharedBuf(Rc<RefCell<Vec<u8>>>);

impl SharedBuf {
    fn new() -> Self {
        SharedBuf(Rc::new(RefCell::new(Vec::new())))
    }
    fn bytes(&self) -> Vec<u8> {
        self.0.borrow().clone()
    }
}

impl Write for SharedBuf {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.borrow_mut().write(buf)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.0.borrow_mut().flush()
    }
}

fn from_hex(text: &str) -> Vec<u8> {
    assert_eq!(text.len() % 2, 0, "hex string must have even length");
    (0..text.len() / 2)
        .map(|i| u8::from_str_radix(&text[i * 2..i * 2 + 2], 16).unwrap())
        .collect()
}

fn demux_all<D: Demuxer>(mut demux: D) -> (Vec<Track>, Vec<Packet>) {
    let tracks = demux.tracks().to_vec();
    let mut packets = Vec::new();
    while let Some(pkt) = demux.read_packet().unwrap() {
        packets.push(pkt);
    }
    (tracks, packets)
}

fn fixture_sets() -> ParameterSets {
    let mut sets = ParameterSets::new();
    for nal in hevc_annexb::nal_units(FIXTURE_HEVC) {
        sets.parse_nal(nal).unwrap();
    }
    sets
}

fn fixture_vps_nal() -> Vec<u8> {
    hevc_annexb::nal_units(FIXTURE_HEVC)
        .find(|nal| {
            NalHeader::parse(nal)
                .is_some_and(|h| h.nuh_layer_id == 0 && h.nal_unit_type == 32)
        })
        .expect("fixture VPS")
        .to_vec()
}

fn unit_types(unit: &[u8]) -> Vec<u8> {
    hevc_annexb::nal_units(unit)
        .filter_map(NalHeader::parse)
        .filter(|h| h.nuh_layer_id == 0)
        .map(|h| h.nal_unit_type)
        .collect()
}

fn first_vcl(unit: &[u8]) -> &[u8] {
    hevc_annexb::nal_units(unit)
        .find(|nal| {
            NalHeader::parse(nal).is_some_and(|h| {
                h.nuh_layer_id == 0 && h.nal_unit_type <= 31
            })
        })
        .expect("unit has a layer-0 VCL NAL unit")
}

fn unit_picture_type(unit: &[u8]) -> u8 {
    NalHeader::parse(first_vcl(unit)).unwrap().nal_unit_type
}

fn build_stream(nals: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    for nal in nals {
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(nal);
    }
    out
}

fn nal_header(nal_type: u8, layer: u8, temporal_id_plus1: u8) -> [u8; 2] {
    [
        ((layer >> 5) & 1) | ((nal_type & 0x3f) << 1),
        ((layer & 0x1f) << 3) | (temporal_id_plus1 & 7),
    ]
}

fn non_vcl(nal_type: u8) -> Vec<u8> {
    nal_header(nal_type, 0, 1).to_vec()
}

fn vcl(nal_type: u8, first_slice: bool) -> Vec<u8> {
    let h = nal_header(nal_type, 0, 1);
    vec![h[0], h[1], if first_slice { 0x80 } else { 0x40 }]
}

/// Bit writer for small synthetic NAL units in these tests.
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

/// Profile/tier/level fields copied from the fixture's SPS trace: Main
/// profile, compatibility bits 1 and 2 set, progressive, frame-only, in-band
/// flag 0, level 60, no sub-layers.
fn write_fixture_ptl(w: &mut BitWriter) {
    w.u(2, 0); // general_profile_space
    w.bit(false); // general_tier_flag
    w.u(5, 1); // general_profile_idc
    w.u(32, 0x6000_0000); // compatibility flags 1 and 2
    w.bit(true); // progressive_source
    w.bit(false); // interlaced_source
    w.bit(false); // non_packed_constraint
    w.bit(true); // frame_only_constraint
    // profile_compatible(2): 7 reserved bits, one-picture-only, 35 reserved.
    w.u(7, 0);
    w.bit(false);
    w.u(24, 0);
    w.u(11, 0);
    w.bit(false); // general_inbld_flag (profile 1 is compatible)
    w.u(8, 60); // general_level_idc
}

/// A minimal Main-profile SPS with the fields these tests vary.
fn synthetic_sps(
    width: u16,
    height: u16,
    conformance: Option<[u16; 4]>,
    timing: Option<(u32, u32)>,
    num_short_term_ref_pic_sets: u32,
) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.u(4, 0); // sps_video_parameter_set_id
    w.u(3, 0); // sps_max_sub_layers_minus1
    w.bit(true); // sps_temporal_id_nesting_flag
    write_fixture_ptl(&mut w);
    w.ue(0); // sps_seq_parameter_set_id
    w.ue(1); // chroma_format_idc = 4:2:0
    w.ue(u32::from(width));
    w.ue(u32::from(height));
    match conformance {
        Some(offsets) => {
            w.bit(true);
            for offset in offsets {
                w.ue(u32::from(offset));
            }
        }
        None => w.bit(false),
    }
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
    w.ue(num_short_term_ref_pic_sets);
    if num_short_term_ref_pic_sets == 0 {
        w.bit(false); // long_term_ref_pics_present_flag
        w.bit(true); // sps_temporal_mvp_enabled_flag
        w.bit(true); // strong_intra_smoothing_enabled_flag
        match timing {
            Some((num_units, time_scale)) => {
                w.bit(true); // vui_parameters_present_flag
                w.bit(false); // aspect_ratio_info_present_flag
                w.bit(false); // overscan_info_present_flag
                w.bit(false); // video_signal_type_present_flag
                w.bit(false); // chroma_loc_info_present_flag
                w.bit(false); // neutral_chroma_indication_flag
                w.bit(false); // field_seq_flag
                w.bit(false); // frame_field_info_present_flag
                w.bit(false); // default_display_window_flag
                w.bit(true); // vui_timing_info_present_flag
                w.u(32, num_units);
                w.u(32, time_scale);
                w.bit(false); // vui_poc_proportional_to_timing_flag
                w.bit(false); // vui_hrd_parameters_present_flag
                w.bit(false); // bitstream_restriction_flag
            }
            None => w.bit(false),
        }
        w.bit(false); // sps_extension_present_flag
    }
    w.trailing();
    escape_nal([0x42, 0x01], &w.finish())
}

fn parse_synthetic_sps(nal: &[u8]) -> Result<Sps, lite_encoder::Error> {
    let sets = fixture_sets();
    let vps = sets.vps[0].as_ref().expect("fixture VPS");
    parse_sps(nal, Some(vps), false).map(|(sps, _)| sps)
}

fn first_stsd_fourcc(mp4: &[u8]) -> [u8; 4] {
    let pos = mp4
        .windows(4)
        .position(|w| w == b"stsd")
        .expect("stsd box");
    // pos points at the box type; entry_count follows version+flags, then the
    // first entry's size and fourcc.
    let entry = pos + 12;
    mp4[entry + 4..entry + 8].try_into().unwrap()
}

fn find_pasp(mp4: &[u8]) -> Option<(u32, u32)> {
    let pos = mp4.windows(4).position(|w| w == b"pasp")?;
    Some((
        u32::from_be_bytes(mp4[pos + 4..pos + 8].try_into().unwrap()),
        u32::from_be_bytes(mp4[pos + 8..pos + 12].try_into().unwrap()),
    ))
}

fn length_prefixed_types(sample: &[u8], length_size: usize) -> Vec<u8> {
    let mut types = Vec::new();
    let mut pos = 0usize;
    while pos < sample.len() {
        assert!(pos + length_size <= sample.len());
        let mut len = 0usize;
        for &b in &sample[pos..pos + length_size] {
            len = (len << 8) | usize::from(b);
        }
        pos += length_size;
        assert!(pos + len <= sample.len());
        let nal = &sample[pos..pos + len];
        if let Some(header) = NalHeader::parse(nal) {
            if header.nuh_layer_id == 0 {
                types.push(header.nal_unit_type);
            }
        }
        pos += len;
    }
    types
}

fn mux_mp4(track: &Track, packets: &[Packet]) -> Vec<u8> {
    let buf = SharedBuf::new();
    let mut mux = Mp4Muxer::new(buf.clone(), vec![track.clone()]).unwrap();
    for pkt in packets {
        mux.write_packet(pkt).unwrap();
    }
    mux.finalize().unwrap();
    buf.bytes()
}

fn mux_mkv(track: &Track, packets: &[Packet]) -> Vec<u8> {
    let buf = SharedBuf::new();
    let mut mux = MkvMuxer::new(buf.clone(), vec![track.clone()]).unwrap();
    for pkt in packets {
        mux.write_packet(pkt).unwrap();
    }
    mux.finalize().unwrap();
    buf.bytes()
}

/// The Annex B fixture's packets and an H.265 track carrying the ffmpeg
/// record (no SEI arrays) rather than the raw Annex B parameter sets.
fn annexb_packets_and_track() -> (Vec<Packet>, Track) {
    let mut demux = AnnexBDemuxer::new(FIXTURE_HEVC, 25).unwrap();
    let mut track = demux.tracks()[0].clone();
    let record = hvcc::parameter_set_record(&track.extra_data).unwrap();
    track.extra_data = record;
    let mut packets = Vec::new();
    while let Some(pkt) = demux.read_packet().unwrap() {
        packets.push(pkt);
    }
    (packets, track)
}

fn reframed_packets(packets: &[Packet], complete: bool) -> Vec<Packet> {
    packets
        .iter()
        .map(|pkt| Packet {
            data: hvcc::reframe_access_unit(&pkt.data, complete).into(),
            ..pkt.clone()
        })
        .collect()
}

// ---------------------------------------------------------- parameter sets --

#[test]
fn annexb_sps_matches_the_trace_and_block_derivations() {
    let sets = fixture_sets();
    let sps = sets.sps[0].as_ref().expect("fixture SPS");
    assert_eq!(sps.sps_seq_parameter_set_id, 0);
    assert_eq!(sps.chroma_format_idc, 1);
    assert_eq!(sps.pic_width_in_luma_samples, 352);
    assert_eq!(sps.pic_height_in_luma_samples, 288);
    assert_eq!(sps.conformance_window_flag, 0);
    assert_eq!(sps.cropped_size(), (352, 288));
    assert_eq!(sps.bit_depth_luma_minus8, 0);
    assert_eq!(sps.bit_depth_chroma_minus8, 0);
    assert_eq!(sps.log2_max_pic_order_cnt_lsb_minus4, 4);
    assert_eq!(sps.sps_max_dec_pic_buffering_minus1[0], 4);
    assert_eq!(sps.sps_max_num_reorder_pics[0], 2);
    assert_eq!(sps.sps_max_latency_increase_plus1[0], 4);

    // The trace gives log2_min_luma_coding_block_size_minus3 = 0 and
    // log2_diff_max_min_luma_coding_block_size = 3, so MinCbLog2SizeY is 3
    // (8 samples) and CtbLog2SizeY is 6 (64 samples). The transform block
    // fields are 0 (MinTbLog2SizeY 2) and 3 (MaxTbLog2SizeY 5).
    assert_eq!(sps.log2_min_luma_coding_block_size_minus3, 0);
    assert_eq!(sps.log2_diff_max_min_luma_coding_block_size, 3);
    assert_eq!(sps.min_cb_log2_size_y(), 3);
    assert_eq!(sps.ctb_log2_size_y(), 6);
    assert_eq!(sps.ctb_size_y(), 64);
    assert_eq!(sps.log2_min_luma_transform_block_size_minus2, 0);
    assert_eq!(sps.log2_diff_max_min_luma_transform_block_size, 3);
    assert_eq!(sps.max_transform_hierarchy_depth_inter, 0);
    assert_eq!(sps.max_transform_hierarchy_depth_intra, 0);

    // The trace's num_short_term_ref_pic_sets is 0: the fixture's SPS has
    // no SPS short-term sets, so there are no derived delta arrays here.
    assert_eq!(sps.num_short_term_ref_pic_sets, 0);
    assert!(sps.st_ref_pic_set.is_empty());

    // The VUI trace gives timing 1 / 25 and aspect_ratio_idc 1 (square).
    assert_eq!(sps.vui.aspect_ratio_idc, 1);
    assert_eq!(sps.vui.vui_num_units_in_tick, 1);
    assert_eq!(sps.vui.vui_time_scale, 25);
}

#[test]
fn explicit_and_inter_short_term_sets_derive_their_deltas() {
    // Explicit set: the trace-style fields are num_negative_pics = 2, then
    // delta_poc_s0_minus1 = [1, 0] with used flags [1, 0], and one positive
    // picture delta_poc_s1_minus1 = [1] with used flag 1. Each negative step
    // subtracts minus1 + 1 from the previous delta, so the derived order
    // deltas are -2 and -3; the positive step adds 1 + 1, giving +2.
    let mut w = BitWriter::new();
    w.ue(2);
    w.ue(1);
    w.ue(1);
    w.bit(true);
    w.ue(0);
    w.bit(false);
    w.ue(1);
    w.bit(true);
    let data = w.finish();
    let mut bits = Bits::new(&data, false);
    let reference = parse_st_ref_pic_set(&mut bits, 0, 0, &[], 4).unwrap();
    assert_eq!(reference.num_negative_pics, 2);
    assert_eq!(reference.num_positive_pics, 1);
    assert_eq!(reference.delta_poc_s0, vec![-2, -3]);
    assert_eq!(reference.used_by_curr_pic_s0, vec![true, false]);
    assert_eq!(reference.delta_poc_s1, vec![2]);
    assert_eq!(reference.used_by_curr_pic_s1, vec![true]);

    // A simpler reference set for inter prediction: one negative picture
    // with delta -1 and one positive picture with delta +1, both used.
    let mut w = BitWriter::new();
    w.ue(1);
    w.ue(1);
    w.ue(0);
    w.bit(true);
    w.ue(0);
    w.bit(true);
    let data = w.finish();
    let mut bits = Bits::new(&data, false);
    let reference = parse_st_ref_pic_set(&mut bits, 0, 0, &[], 4).unwrap();
    assert_eq!(reference.delta_poc_s0, vec![-1]);
    assert_eq!(reference.delta_poc_s1, vec![1]);

    // Inter prediction from that reference set: delta_rps_sign = 0 and
    // abs_delta_rps_minus1 = 1 give deltaRps = +2. Applying +2 to -1, +1
    // and deltaRps itself gives +1, +3 and +2; the used flags [1, 0, 1]
    // therefore produce positive deltas [1, 2, 3] with used flags
    // [true, true, false] and no negative ones.
    let mut w = BitWriter::new();
    w.bit(true); // inter_ref_pic_set_prediction_flag
    w.bit(false); // delta_rps_sign
    w.ue(1); // abs_delta_rps_minus1
    for used in [true, false, true] {
        w.bit(used);
        if !used {
            w.bit(true); // use_delta_flag
        }
    }
    let data = w.finish();
    let mut bits = Bits::new(&data, false);
    let predicted =
        parse_st_ref_pic_set(&mut bits, 1, 2, std::slice::from_ref(&reference), 4)
            .unwrap();
    assert_eq!(predicted.num_negative_pics, 0);
    assert_eq!(predicted.num_positive_pics, 3);
    assert!(predicted.delta_poc_s0.is_empty());
    assert_eq!(predicted.delta_poc_s1, vec![1, 2, 3]);
    assert_eq!(
        predicted.used_by_curr_pic_s1,
        vec![true, true, false]
    );
    assert_eq!(predicted.delta_poc_s1_minus1, vec![0, 0, 0]);
}

#[test]
fn mkv_fixture_sps_is_main10_with_16_11_shape() {
    let demux = MkvDemuxer::new(FIXTURE_MKV).unwrap();
    let track = &demux.tracks()[0];
    let info = info::from_extra_data(&track.extra_data).expect("SPS in MKV record");
    assert_eq!(info.profile, "Main 10");
    assert_eq!(info.pixel_format, "yuv420p10le");
    assert_eq!((info.width, info.height), (352, 288));
    assert_eq!(info.pixel_aspect, PixelAspect::new(16, 11));

    let record = hvcc::parse_record(&track.extra_data).unwrap();
    let vps_nal = &record
        .arrays
        .iter()
        .find(|a| a.nal_unit_type == 32)
        .unwrap()
        .nals[0];
    let vps = parse_vps(vps_nal, false).unwrap().0;
    let sps_nal = &record
        .arrays
        .iter()
        .find(|a| a.nal_unit_type == 33)
        .unwrap()
        .nals[0];
    let (sps, _) = parse_sps(sps_nal, Some(&vps), false).unwrap();
    assert_eq!(sps.bit_depth_luma_minus8, 2);
    assert_eq!(sps.bit_depth_chroma_minus8, 2);
    assert_eq!(sps.vui.aspect_ratio_idc, 4); // 16:11 in the aspect table
    assert_eq!(sps.cropped_size(), (352, 288));
}

#[test]
fn synthetic_sps_conformance_window_and_vui_timing() {
    let cropped = synthetic_sps(352, 288, Some([0, 4, 0, 4]), None, 0);
    let sps = parse_synthetic_sps(&cropped).unwrap();
    assert_eq!(sps.conformance_window_flag, 1);
    assert_eq!(sps.conf_win_left_offset, 0);
    assert_eq!(sps.conf_win_right_offset, 4);
    assert_eq!(sps.conf_win_top_offset, 0);
    assert_eq!(sps.conf_win_bottom_offset, 4);
    assert_eq!(sps.sub_width_c(), 2);
    assert_eq!(sps.sub_height_c(), 2);
    assert_eq!(sps.cropped_size(), (344, 280));

    let timed = synthetic_sps(352, 288, None, Some((1001, 30_000)), 0);
    let sps = parse_synthetic_sps(&timed).unwrap();
    assert_eq!(sps.vui_parameters_present_flag, 1);
    assert_eq!(sps.vui.vui_timing_info_present_flag, 1);
    assert_eq!(sps.vui.vui_num_units_in_tick, 1001);
    assert_eq!(sps.vui.vui_time_scale, 30_000);
    let mut stream = Vec::new();
    stream.extend_from_slice(&[0, 0, 0, 1]);
    stream.extend_from_slice(&fixture_vps_nal());
    stream.extend_from_slice(&[0, 0, 0, 1]);
    stream.extend_from_slice(&timed);
    assert_eq!(info::stream_frame_rate(&stream), Some(30));
}

#[test]
fn sps_rejects_an_out_of_range_short_term_set_count() {
    let bad = synthetic_sps(352, 288, None, None, 65);
    let error = parse_synthetic_sps(&bad).unwrap_err();
    assert!(
        error.to_string().contains("num_short_term_ref_pic_sets"),
        "unexpected error: {error}"
    );
}

// ------------------------------------------------------------ slices/units --

#[test]
fn first_slice_headers_match_the_ffmpeg_trace() {
    let sets = fixture_sets();
    let units = hevc_annexb::access_units(FIXTURE_HEVC);
    assert_eq!(units.len(), 25);

    let (first, fields) =
        parse_slice_header(first_vcl(&units[0]), &sets, true).unwrap();
    assert_eq!(first.nal_unit_header.nal_unit_type, 20);
    assert_eq!(first.first_slice_segment_in_pic_flag, 1);
    assert_eq!(first.no_output_of_prior_pics_flag, 0);
    assert_eq!(first.slice_pic_parameter_set_id, 0);
    assert_eq!(first.slice_type, 2);
    assert_eq!(first.pic_output_flag, 1);
    assert_eq!(first.slice_pic_order_cnt_lsb, 0);
    assert_eq!(first.slice_sao_luma_flag, 1);
    assert_eq!(first.slice_sao_chroma_flag, 1);
    assert_eq!(first.slice_qp_delta, 13);
    assert_eq!(first.slice_loop_filter_across_slices_enabled_flag, 1);
    assert_eq!(first.num_entry_point_offsets, 4);
    assert_eq!(first.offset_len_minus1, 10);
    assert_eq!(first.entry_point_offset_minus1, vec![1047, 595, 492, 668]);
    assert_eq!(
        fields,
        vec![
            Field { position: 0, name: "forbidden_zero_bit".into(), value: 0 },
            Field { position: 1, name: "nal_unit_type".into(), value: 20 },
            Field { position: 7, name: "nuh_layer_id".into(), value: 0 },
            Field { position: 13, name: "nuh_temporal_id_plus1".into(), value: 1 },
            Field { position: 16, name: "first_slice_segment_in_pic_flag".into(), value: 1 },
            Field { position: 17, name: "no_output_of_prior_pics_flag".into(), value: 0 },
            Field { position: 18, name: "slice_pic_parameter_set_id".into(), value: 0 },
            Field { position: 19, name: "slice_type".into(), value: 2 },
            Field { position: 22, name: "slice_sao_luma_flag".into(), value: 1 },
            Field { position: 23, name: "slice_sao_chroma_flag".into(), value: 1 },
            Field { position: 24, name: "slice_qp_delta".into(), value: 13 },
            Field { position: 33, name: "slice_loop_filter_across_slices_enabled_flag".into(), value: 1 },
            Field { position: 34, name: "num_entry_point_offsets".into(), value: 4 },
            Field { position: 39, name: "offset_len_minus1".into(), value: 10 },
            Field { position: 46, name: "entry_point_offset_minus1[0]".into(), value: 1047 },
            Field { position: 57, name: "entry_point_offset_minus1[1]".into(), value: 595 },
            Field { position: 68, name: "entry_point_offset_minus1[2]".into(), value: 492 },
            Field { position: 79, name: "entry_point_offset_minus1[3]".into(), value: 668 },
            Field { position: 90, name: "alignment_bit_equal_to_one".into(), value: 1 },
            Field { position: 91, name: "alignment_bit_equal_to_zero".into(), value: 0 },
            Field { position: 92, name: "alignment_bit_equal_to_zero".into(), value: 0 },
            Field { position: 93, name: "alignment_bit_equal_to_zero".into(), value: 0 },
            Field { position: 94, name: "alignment_bit_equal_to_zero".into(), value: 0 },
            Field { position: 95, name: "alignment_bit_equal_to_zero".into(), value: 0 },
        ]
    );

    let (second, second_fields) =
        parse_slice_header(first_vcl(&units[1]), &sets, true).unwrap();
    assert_eq!(second.nal_unit_header.nal_unit_type, 1);
    assert_eq!(second.slice_type, 1);
    assert_eq!(second.slice_pic_order_cnt_lsb, 2);
    assert_eq!(second.short_term_ref_pic_set_sps_flag, 0);
    assert_eq!(second.short_term_ref_pic_set.num_negative_pics, 1);
    assert_eq!(second.short_term_ref_pic_set.num_positive_pics, 0);
    assert_eq!(second.short_term_ref_pic_set.delta_poc_s0_minus1, vec![1]);
    assert_eq!(
        second.short_term_ref_pic_set.used_by_curr_pic_s0_flag,
        vec![1]
    );
    assert_eq!(second.luma_log2_weight_denom, 7);
    assert_eq!(second.delta_chroma_log2_weight_denom, -1);
    assert_eq!(second.slice_qp_delta, 13);
    assert_eq!(second.num_entry_point_offsets, 4);
    assert_eq!(second.offset_len_minus1, 8);
    assert_eq!(second.entry_point_offset_minus1, vec![388, 98, 159, 363]);
    assert!(second_fields.contains(&Field {
        position: 34,
        name: "delta_poc_s0_minus1[0]".into(),
        value: 1,
    }));
    assert!(second_fields.contains(&Field {
        position: 115,
        name: "alignment_bit_equal_to_one".into(),
        value: 1,
    }));

    let (third, _) = parse_slice_header(first_vcl(&units[2]), &sets, true).unwrap();
    assert_eq!(third.nal_unit_header.nal_unit_type, 0);
    assert_eq!(third.slice_type, 0);
    assert_eq!(third.slice_pic_order_cnt_lsb, 1);
    assert_eq!(third.short_term_ref_pic_set.num_negative_pics, 1);
    assert_eq!(third.short_term_ref_pic_set.num_positive_pics, 1);
    assert_eq!(third.short_term_ref_pic_set.delta_poc_s0_minus1, vec![0]);
    assert_eq!(third.short_term_ref_pic_set.delta_poc_s1_minus1, vec![0]);
    assert_eq!(third.mvd_l1_zero_flag, 0);
    assert_eq!(third.collocated_from_l0_flag, 0);
    assert_eq!(third.slice_qp_delta, 16);
    assert_eq!(third.num_entry_point_offsets, 4);
    assert_eq!(third.offset_len_minus1, 6);
    assert_eq!(third.entry_point_offset_minus1, vec![106, 7, 9, 84]);
}

#[test]
fn access_units_follow_the_decoder_boundaries() {
    let units = hevc_annexb::access_units(FIXTURE_HEVC);
    assert_eq!(units.len(), 25);
    assert_eq!(unit_types(&units[0]), vec![32, 33, 34, 39, 20]);
    assert_eq!(unit_types(&units[10]), vec![32, 33, 34, 39, 21]);
    assert_eq!(unit_types(&units[11]), vec![9]);
    assert_eq!(unit_types(&units[12]), vec![8]);
    assert_eq!(unit_types(&units[24]), vec![32, 33, 34, 39, 21]);
    let keyframes: Vec<usize> = units
        .iter()
        .enumerate()
        .filter(|(_, unit)| hevc_annexb::is_keyframe(unit))
        .map(|(i, _)| i)
        .collect();
    assert_eq!(keyframes, vec![0, 10, 24]);

    // A suffix SEI and an end of sequence stay with the picture before them;
    // an AUD and a prefix SEI start a new one; a second slice segment
    // (first_slice_segment_in_pic_flag = 0) does not.
    let stream = build_stream(&[
        non_vcl(32),
        non_vcl(33),
        non_vcl(34),
        non_vcl(39),
        vcl(0, true),
        non_vcl(40),
        non_vcl(36),
        non_vcl(35),
        vcl(1, true),
        vcl(1, false),
        non_vcl(39),
        vcl(2, true),
    ]);
    let units = hevc_annexb::access_units(&stream);
    let shapes: Vec<Vec<u8>> = units.iter().map(|u| unit_types(u)).collect();
    assert_eq!(
        shapes,
        vec![
            vec![32, 33, 34, 39, 0, 40, 36],
            vec![35, 1, 1],
            vec![39, 2],
        ]
    );
}

// ------------------------------------------------------------------- order --

#[test]
fn annexb_display_positions_match_the_mp4_packet_times() {
    let units = hevc_annexb::access_units(FIXTURE_HEVC);
    let refs: Vec<&[u8]> = units.iter().map(Vec::as_slice).collect();
    let order = hevc_annexb::presentation_order(&refs).unwrap();
    assert_eq!(order, DISPLAY_POSITIONS);

    let mut demux = Mp4Demuxer::new(FIXTURE_MP4).unwrap();
    let video_id = demux.tracks()[0].id;
    let mut video = Vec::new();
    while let Some(pkt) = demux.read_packet().unwrap() {
        if pkt.track == video_id {
            video.push(pkt);
        }
    }
    assert_eq!(video.len(), 25);
    let mut indices: Vec<usize> = (0..video.len()).collect();
    indices.sort_by_key(|&i| video[i].pts);
    let mut ranks = vec![0usize; video.len()];
    for (place, index) in indices.into_iter().enumerate() {
        ranks[index] = place;
    }
    assert_eq!(order, ranks);
}

#[test]
fn cutting_at_the_second_irap_keeps_rasl_unoutput_and_sorted() {
    let units = hevc_annexb::access_units(FIXTURE_HEVC);
    let cut = &units[10..];
    assert_eq!(cut.len(), 15);
    assert!(is_rasl(unit_picture_type(&cut[1])));
    assert!(is_rasl(unit_picture_type(&cut[2])));
    let refs: Vec<&[u8]> = cut.iter().map(Vec::as_slice).collect();
    let placements = hevc_annexb::placements(&refs).unwrap();
    assert_eq!(
        placements.iter().map(|p| p.position).collect::<Vec<_>>(),
        vec![2, 1, 0, 6, 4, 3, 5, 9, 8, 7, 10, 13, 12, 11, 14]
    );
    assert_eq!(
        placements.iter().map(|p| p.output).collect::<Vec<_>>(),
        vec![
            true, false, false, true, true, true, true, true, true, true,
            true, true, true, true, true,
        ]
    );
}

#[test]
fn non_tid0_pictures_do_not_drive_the_next_order_count() {
    // The temporal-id 1 picture has lsb 130 (order count 130 with msb 0),
    // but prevTid0Pic stays at lsb 10. The next tid-0 picture with lsb 2
    // therefore gets order count 2, not 258 from wrapping around 130.
    let picture = |kind: u8, temporal_id: u8, lsb: u16, first: bool| Picture {
        nal_unit_type: kind,
        temporal_id,
        slice_pic_order_cnt_lsb: lsb,
        pic_output_flag: true,
        first_after_eos: false,
        log2_max_pic_order_cnt_lsb_minus4: 4,
        first_in_stream: first,
    };
    let placements = poc::display_order(&[
        picture(1, 0, 10, true),
        picture(1, 1, 130, false),
        picture(1, 0, 2, false),
    ])
    .unwrap();
    assert_eq!(
        placements.iter().map(|p| p.order_count).collect::<Vec<_>>(),
        vec![10, 130, 2]
    );
}

#[test]
fn a_cra_in_the_middle_does_not_hide_rasl_output() {
    // The CRA is neither first nor after an end of sequence, so its
    // NoRaslOutputFlag is 0: the following RASL picture is output and the
    // sequence number does not change.
    let picture = |kind: u8, lsb: u16, first: bool| Picture {
        nal_unit_type: kind,
        temporal_id: 0,
        slice_pic_order_cnt_lsb: lsb,
        pic_output_flag: true,
        first_after_eos: false,
        log2_max_pic_order_cnt_lsb_minus4: 4,
        first_in_stream: first,
    };
    let placements = poc::display_order(&[
        picture(19, 0, true),
        picture(1, 10, false),
        picture(21, 20, false),
        picture(9, 16, false),
    ])
    .unwrap();
    assert_eq!(
        placements.iter().map(|p| p.sequence).collect::<Vec<_>>(),
        vec![1, 1, 1, 1]
    );
    assert!(placements[3].output);
}

#[test]
fn duplicate_order_counts_are_an_error() {
    let picture = |kind: u8, lsb: u16, first: bool| Picture {
        nal_unit_type: kind,
        temporal_id: 0,
        slice_pic_order_cnt_lsb: lsb,
        pic_output_flag: true,
        first_after_eos: false,
        log2_max_pic_order_cnt_lsb_minus4: 4,
        first_in_stream: first,
    };
    let error = poc::display_order(&[
        picture(1, 2, true),
        picture(1, 2, false),
    ])
    .unwrap_err();
    assert!(
        error.to_string().contains("two pictures share sequence"),
        "unexpected error: {error}"
    );
}

#[test]
fn order_count_wraps_when_the_lsb_falls_by_exactly_half_its_range() {
    // MaxPicOrderCntLsb is 16. Going from lsb 8 down to lsb 0 is a fall of
    // exactly half the range, which spec 8.3.1 counts as a wrap: the third
    // picture's order count is 16, not 0 (which would clash with the IDR).
    let picture = |kind: u8, lsb: u16, first: bool| Picture {
        nal_unit_type: kind,
        temporal_id: 0,
        slice_pic_order_cnt_lsb: lsb,
        pic_output_flag: true,
        first_after_eos: false,
        log2_max_pic_order_cnt_lsb_minus4: 0,
        first_in_stream: first,
    };
    let placements = poc::display_order(&[
        picture(19, 0, true),
        picture(1, 8, false),
        picture(1, 0, false),
    ])
    .unwrap();
    assert_eq!(
        placements.iter().map(|p| p.order_count).collect::<Vec<_>>(),
        vec![0, 8, 16]
    );
}

#[test]
fn a_cra_after_an_end_of_sequence_hides_its_rasl_pictures_and_waiting_pictures() {
    // An end of sequence NAL unit at the end of packet 10 makes the CRA at
    // packet 11 the first picture after it, so its NoRaslOutputFlag is 1 and
    // its two RASL pictures are not output. A CRA picture with
    // NoRaslOutputFlag 1 also has NoOutputOfPriorPicsFlag 1 (spec C.5.2.2),
    // so pictures 7 and 8, still waiting for output when it arrives, are
    // dropped too; ffmpeg 8.1 outputs the same 21 pictures. Without the end
    // of sequence, every picture is output.
    let units = hevc_annexb::access_units(FIXTURE_HEVC);
    let refs: Vec<&[u8]> = units.iter().map(Vec::as_slice).collect();
    assert!(hevc_annexb::placements(&refs)
        .unwrap()
        .iter()
        .all(|p| p.output));

    let mut stream = Vec::new();
    for (index, unit) in units.iter().enumerate() {
        if index == 10 {
            stream.extend_from_slice(&[0, 0, 0, 1, 36 << 1, 1]);
        }
        stream.extend_from_slice(unit);
    }
    let with_eos = hevc_annexb::access_units(&stream);
    assert_eq!(with_eos.len(), units.len());
    assert_eq!(unit_types(&with_eos[9]).last(), Some(&36));
    assert_eq!(unit_picture_type(&with_eos[10]), 21);
    let rasl: Vec<usize> = (0..with_eos.len())
        .filter(|&index| is_rasl(unit_picture_type(&with_eos[index])))
        .collect();
    assert_eq!(rasl, vec![11, 12]);
    let refs: Vec<&[u8]> = with_eos.iter().map(Vec::as_slice).collect();
    let placements = hevc_annexb::placements(&refs).unwrap();
    let not_output = [7, 8, 11, 12];
    for (index, placement) in placements.iter().enumerate() {
        assert_eq!(placement.output, !not_output.contains(&index), "unit {index}");
    }
}

/// Pictures for the output process tests: an IDR, then trailing pictures
/// with the given LSBs, then a second IDR; every picture refers to the one
/// before it.
fn output_process_case(
    lsbs: &[u16],
    no_output_of_prior_pics_flag: bool,
    reorder: u32,
    buffering: u32,
) -> Vec<bool> {
    let picture = |kind: u8, lsb: u16, first: bool| Picture {
        nal_unit_type: kind,
        temporal_id: 0,
        slice_pic_order_cnt_lsb: lsb,
        pic_output_flag: true,
        first_after_eos: false,
        log2_max_pic_order_cnt_lsb_minus4: 4,
        first_in_stream: first,
    };
    let info = |deltas: Vec<i64>, flag: bool| OutputInfo {
        no_output_of_prior_pics_flag: flag,
        max_dec_pic_buffering: buffering,
        max_num_reorder_pics: reorder,
        short_term_deltas: deltas,
        long_term: Vec::new(),
    };
    let mut pictures = vec![picture(19, 0, true)];
    let mut infos = vec![info(Vec::new(), false)];
    let mut previous = 0i64;
    for &lsb in lsbs {
        pictures.push(picture(1, lsb, false));
        infos.push(info(vec![previous - i64::from(lsb)], false));
        previous = i64::from(lsb);
    }
    pictures.push(picture(19, 0, false));
    infos.push(info(Vec::new(), no_output_of_prior_pics_flag));
    let mut placements = poc::display_order(&pictures).unwrap();
    poc::apply_output_process(&pictures, &mut placements, &infos);
    placements.iter().map(|p| p.output).collect()
}

#[test]
fn an_idr_with_no_output_of_prior_pics_drops_only_the_waiting_pictures() {
    // Decoding order 0, 4, 2, 1, 3 with one picture of reordering: after 3
    // is decoded, 3 and 4 wait (two waiting pictures bump the smaller,
    // which leaves 4), so only order count 4 is dropped by the IDR.
    assert_eq!(
        output_process_case(&[4, 2, 1, 3], true, 1, 6),
        [true, false, true, true, true, true]
    );
    // With no_output_of_prior_pics_flag 0 every picture is output.
    assert!(output_process_case(&[4, 2, 1, 3], false, 1, 6).iter().all(|&o| o));
    // With no reordering every picture is output as soon as it is decoded.
    assert!(output_process_case(&[1, 2, 3], true, 0, 6).iter().all(|&o| o));
    // Reordering up to 4 pictures leaves 1 to 4 waiting at the IDR.
    assert_eq!(
        output_process_case(&[1, 2, 3, 4], true, 4, 6),
        [true, false, false, false, false, true]
    );
    // A full buffer bumps too: with room for two pictures, 1 and 2 are
    // output to make room, and only 3 and 4 are dropped.
    assert_eq!(
        output_process_case(&[1, 2, 3, 4], true, 4, 2),
        [true, true, true, false, false, true]
    );
}

// -------------------------------------------------------------------- hvcC --

#[test]
fn reframing_drops_access_unit_delimiters_and_filler() {
    let unit = build_stream(&[non_vcl(35), vcl(19, true), non_vcl(38)]);
    let reframed = hvcc::reframe_access_unit(&unit, true);
    assert_eq!(length_prefixed_types(&reframed, 4), vec![19]);
}

#[test]
fn badly_framed_samples_count_as_carrying_parameter_sets() {
    // One slice, framed correctly: no parameter sets.
    assert!(!hvcc::sample_has_parameter_sets(&[0, 0, 0, 2, 0x02, 0x01], 4));
    // A length running past the end, a zero length, and a length prefix cut
    // short: the writer cannot see what the sample holds, so it says hev1.
    assert!(hvcc::sample_has_parameter_sets(&[0, 0, 0, 9, 0x02, 0x01], 4));
    assert!(hvcc::sample_has_parameter_sets(
        &[0, 0, 0, 0, 0, 0, 0, 2, 0x02, 0x01],
        4
    ));
    assert!(hvcc::sample_has_parameter_sets(
        &[0, 0, 0, 2, 0x02, 0x01, 0, 0],
        4
    ));
}

#[test]
fn hvcc_record_matches_ffmpeg_and_round_trips() {
    let parameter_sets = hevc_annexb::parameter_sets(FIXTURE_HEVC);
    assert!(!hvcc::is_redefined(&parameter_sets).unwrap());
    let record = hvcc::parameter_set_record(&parameter_sets).unwrap();
    let expected = from_hex(FFMPEG_RECORD_HEX);
    assert_eq!(expected.len(), 111);
    assert_eq!(record, expected);

    let parsed = hvcc::parse_record(&record).unwrap();
    assert_eq!(
        parsed
            .arrays
            .iter()
            .map(|a| a.nal_unit_type)
            .collect::<Vec<_>>(),
        vec![32, 33, 34]
    );
    assert!(parsed.arrays.iter().all(|a| a.completeness));
    assert!(hvcc::is_complete(&record).unwrap());
    // The ffmpeg record keeps the fixture PPS's trailing zero byte, so its
    // PPS NAL is 8 bytes long.
    let pps = parsed
        .arrays
        .iter()
        .find(|a| a.nal_unit_type == 34)
        .unwrap()
        .nals[0]
        .clone();
    assert_eq!(pps.len(), 8);

    let annexb = hvcc::annexb_parameter_sets(&record).unwrap();
    assert_eq!(hvcc::parameter_set_record(&annexb).unwrap(), record);

    // PPS 0 twice with different bytes: the first PPS has cabac_init_present
    // = 0 in byte 3; setting that flag to 1 changes its bytes without
    // changing its id. The record then has completeness 0 and reframing keeps
    // the parameter sets.
    let mut changed = pps.clone();
    changed[3] |= 0x80;
    let mut redefined = annexb;
    redefined.extend_from_slice(&[0, 0, 0, 1]);
    redefined.extend_from_slice(&changed);
    assert!(hvcc::is_redefined(&redefined).unwrap());
    let incomplete = hvcc::parameter_set_record(&redefined).unwrap();
    assert!(!hvcc::is_complete(&incomplete).unwrap());
    let parsed = hvcc::parse_record(&incomplete).unwrap();
    assert!(parsed.arrays.iter().all(|a| !a.completeness));
    assert_eq!(
        parsed
            .arrays
            .iter()
            .map(|a| a.nal_unit_type)
            .collect::<Vec<_>>(),
        vec![32, 33, 34]
    );
    let pps_out = parsed
        .arrays
        .iter()
        .find(|a| a.nal_unit_type == 34)
        .unwrap()
        .nals[0]
        .clone();
    assert_eq!(pps_out, pps, "record must keep the first PPS for id 0");

    let units = hevc_annexb::access_units(FIXTURE_HEVC);
    let kept = hvcc::reframe_access_unit(&units[0], false);
    let kept_types = length_prefixed_types(&kept, 4);
    for kind in [32, 33, 34] {
        assert!(
            kept_types.contains(&kind),
            "reframing with an incomplete record dropped NAL type {kind}"
        );
    }
    assert!(hvcc::sample_has_parameter_sets(&kept, 4));
    let dropped = hvcc::reframe_access_unit(&units[0], true);
    let dropped_types = length_prefixed_types(&dropped, 4);
    for kind in [32, 33, 34] {
        assert!(!dropped_types.contains(&kind));
    }
    assert!(!hvcc::sample_has_parameter_sets(&dropped, 4));
}

// ----------------------------------------------------------------- readers --

fn track_display(track: &Track) -> Display {
    match track.kind {
        TrackKind::Video { display, .. } => display,
        _ => panic!("not a video track"),
    }
}

#[test]
fn annexb_reader_reads_h265_fixture() {
    let mut demux = AnnexBDemuxer::new(FIXTURE_HEVC, 25).unwrap();
    assert_eq!(demux.tracks().len(), 1);
    let track = &demux.tracks()[0];
    assert_eq!(track.codec, Codec::H265);
    assert!(matches!(
        track.kind,
        TrackKind::Video {
            width: 352,
            height: 288,
            ..
        }
    ));
    assert_eq!(track_display(track).rotation, Rotation::None);
    assert_eq!(track_display(track).pixel_aspect, PixelAspect::SQUARE);
    assert_eq!(
        track.extra_data,
        hevc_annexb::parameter_sets(FIXTURE_HEVC)
    );
    let info = info::from_extra_data(&track.extra_data).unwrap();
    assert_eq!(info.profile, "Main");
    assert_eq!(info.pixel_format, "yuv420p");
    assert_eq!(info.frame_rate, Some(25));

    let units = hevc_annexb::access_units(FIXTURE_HEVC);
    let mut packets = Vec::new();
    while let Some(pkt) = demux.read_packet().unwrap() {
        packets.push(pkt);
    }
    assert_eq!(packets.len(), 25);
    for (index, pkt) in packets.iter().enumerate() {
        assert_eq!(&pkt.data[..], &units[index][..], "packet {index}");
        assert_eq!(
            pkt.pts,
            Duration::from_millis(DISPLAY_POSITIONS[index] as u64 * 40),
            "packet {index} pts"
        );
        assert_eq!(
            pkt.keyframe,
            matches!(index, 0 | 10 | 24),
            "packet {index} keyframe"
        );
    }
}

#[test]
fn ts_reader_reads_h265_fixture_with_pes_times() {
    let mut demux = TsDemuxer::new(FIXTURE_TS).unwrap();
    assert_eq!(demux.tracks().len(), 1);
    let track = &demux.tracks()[0];
    assert_eq!(track.codec, Codec::H265);
    assert!(matches!(
        track.kind,
        TrackKind::Video {
            width: 352,
            height: 288,
            ..
        }
    ));
    assert_eq!(track_display(track).pixel_aspect, PixelAspect::SQUARE);
    let info = info::from_extra_data(&track.extra_data).unwrap();
    assert_eq!(info.profile, "Main");
    assert_eq!(info.pixel_format, "yuv420p");

    let units = hevc_annexb::access_units(FIXTURE_HEVC);
    let mut packets = Vec::new();
    while let Some(pkt) = demux.read_packet().unwrap() {
        packets.push(pkt);
    }
    assert_eq!(packets.len(), 25);
    for (index, pkt) in packets.iter().enumerate() {
        // ffmpeg's TS muxer puts a 7-byte access unit delimiter ahead of
        // each PES payload, followed by the same access unit bytes.
        assert_eq!(&pkt.data[..7], &[0, 0, 0, 1, 0x46, 0x01, 0x50]);
        assert_eq!(
            &pkt.data[7..],
            &units[index][..],
            "packet {index} payload"
        );
        assert_eq!(
            pkt.pts,
            Duration::from_millis(DISPLAY_POSITIONS[index] as u64 * 40),
            "packet {index} pts"
        );
        assert_eq!(
            pkt.keyframe,
            matches!(index, 0 | 10 | 24),
            "packet {index} keyframe"
        );
    }
}

#[test]
fn mp4_reader_reads_hvc1_record_video_and_aac_sound() {
    let mut demux = Mp4Demuxer::new(FIXTURE_MP4).unwrap();
    let tracks = demux.tracks().to_vec();
    assert_eq!(tracks.len(), 2);
    assert_eq!(tracks[0].codec, Codec::H265);
    assert!(matches!(
        tracks[0].kind,
        TrackKind::Video {
            width: 352,
            height: 288,
            ..
        }
    ));
    assert_eq!(
        track_display(&tracks[0]).pixel_aspect,
        PixelAspect::SQUARE
    );

    // The MP4 fixture's hvcC record is the x265 record with its SEI array
    // (type 39) after VPS, SPS and PPS; the first three arrays are complete.
    assert_eq!(tracks[0].extra_data.len(), 2469);
    let record = hvcc::parse_record(&tracks[0].extra_data).unwrap();
    assert_eq!(
        record
            .arrays
            .iter()
            .map(|a| a.nal_unit_type)
            .collect::<Vec<_>>(),
        vec![32, 33, 34, 39]
    );
    assert_eq!(
        record
            .arrays
            .iter()
            .map(|a| a.completeness)
            .collect::<Vec<_>>(),
        vec![true, true, true, false]
    );

    assert_eq!(tracks[1].codec, Codec::Aac);
    assert!(matches!(
        tracks[1].kind,
        TrackKind::Audio {
            sample_rate: 44_100,
            channels: 1,
        }
    ));

    let video_id = tracks[0].id;
    let audio_id = tracks[1].id;
    let mut video = Vec::new();
    let mut audio = Vec::new();
    while let Some(pkt) = demux.read_packet().unwrap() {
        if pkt.track == video_id {
            video.push(pkt);
        } else if pkt.track == audio_id {
            audio.push(pkt);
        }
    }
    assert_eq!(video.len(), 25);
    for (index, pkt) in video.iter().enumerate() {
        assert_eq!(
            pkt.keyframe,
            matches!(index, 0 | 10 | 24),
            "video packet {index} sync"
        );
    }
    let mut indices: Vec<usize> = (0..video.len()).collect();
    indices.sort_by_key(|&i| video[i].pts);
    let mut ranks = vec![0usize; video.len()];
    for (place, index) in indices.into_iter().enumerate() {
        ranks[index] = place;
    }
    assert_eq!(ranks, DISPLAY_POSITIONS);
    assert_eq!(audio.len(), 45);
}

#[test]
fn mkv_reader_uses_display_size_and_is_square_without_one() {
    let mut demux = MkvDemuxer::new(FIXTURE_MKV).unwrap();
    assert_eq!(demux.tracks().len(), 1);
    let track = demux.tracks()[0].clone();
    assert_eq!(track.codec, Codec::H265);
    assert!(matches!(
        track.kind,
        TrackKind::Video {
            width: 352,
            height: 288,
            ..
        }
    ));
    assert_eq!(
        track_display(&track).pixel_aspect,
        PixelAspect::new(16, 11).unwrap()
    );
    assert_eq!(track.extra_data.len(), 2461);
    let record = hvcc::parse_record(&track.extra_data).unwrap();
    assert_eq!(
        record
            .arrays
            .iter()
            .map(|a| a.nal_unit_type)
            .collect::<Vec<_>>(),
        vec![32, 33, 34, 39]
    );
    assert!(record.arrays.iter().all(|a| !a.completeness));
    assert_eq!(
        info::pixel_aspect_from_extra_data(&track.extra_data),
        PixelAspect::new(16, 11)
    );
    let mut count = 0;
    while demux.read_packet().unwrap().is_some() {
        count += 1;
    }
    assert_eq!(count, 25);

    // The same SPS and record in a Matroska track with no display size at
    // all: Matroska without a display size is square.
    let mut video = Vec::new();
    ebml::write_uint(&mut video, id::PIXEL_WIDTH, 352);
    ebml::write_uint(&mut video, id::PIXEL_HEIGHT, 288);
    let mut entry = Vec::new();
    ebml::write_uint(&mut entry, id::TRACK_NUMBER, 1);
    ebml::write_uint(&mut entry, id::TRACK_UID, 1);
    ebml::write_uint(&mut entry, id::TRACK_TYPE, 1);
    ebml::write_string(&mut entry, id::CODEC_ID, "V_MPEGH/ISO/HEVC");
    ebml::write_bytes(&mut entry, id::CODEC_PRIVATE, &track.extra_data);
    ebml::write_master(&mut entry, id::VIDEO, &video);
    let mut tracks = Vec::new();
    ebml::write_master(&mut tracks, id::TRACK_ENTRY, &entry);
    let mut segment = Vec::new();
    ebml::write_master(&mut segment, id::TRACKS, &tracks);
    let mut bytes = Vec::new();
    ebml::write_master(&mut bytes, id::EBML, &[]);
    ebml::write_master(&mut bytes, id::SEGMENT, &segment);

    let synthetic = MkvDemuxer::new(&bytes).unwrap();
    assert_eq!(synthetic.tracks().len(), 1);
    assert_eq!(
        track_display(&synthetic.tracks()[0]).pixel_aspect,
        PixelAspect::SQUARE
    );
    assert_eq!(
        info::pixel_aspect_from_extra_data(&synthetic.tracks()[0].extra_data),
        PixelAspect::new(16, 11)
    );

    // A display size in a unit the reader does not know (4) says nothing
    // about the shape, so the SPS's 16:11 is used.
    ebml::write_uint(&mut video, id::DISPLAY_WIDTH, 16);
    ebml::write_uint(&mut video, id::DISPLAY_HEIGHT, 9);
    ebml::write_uint(&mut video, id::DISPLAY_UNIT, 4);
    let mut entry = Vec::new();
    ebml::write_uint(&mut entry, id::TRACK_NUMBER, 1);
    ebml::write_uint(&mut entry, id::TRACK_UID, 1);
    ebml::write_uint(&mut entry, id::TRACK_TYPE, 1);
    ebml::write_string(&mut entry, id::CODEC_ID, "V_MPEGH/ISO/HEVC");
    ebml::write_bytes(&mut entry, id::CODEC_PRIVATE, &track.extra_data);
    ebml::write_master(&mut entry, id::VIDEO, &video);
    let mut tracks = Vec::new();
    ebml::write_master(&mut tracks, id::TRACK_ENTRY, &entry);
    let mut segment = Vec::new();
    ebml::write_master(&mut segment, id::TRACKS, &tracks);
    let mut bytes = Vec::new();
    ebml::write_master(&mut bytes, id::EBML, &[]);
    ebml::write_master(&mut bytes, id::SEGMENT, &segment);
    let unknown_unit = MkvDemuxer::new(&bytes).unwrap();
    assert_eq!(
        track_display(&unknown_unit.tracks()[0]).pixel_aspect,
        PixelAspect::new(16, 11).unwrap()
    );
}

#[test]
fn h264_annexb_is_still_read_as_h264() {
    const H264: &[u8] = include_bytes!("fixtures/tapo-1080p-cabac-8x8.h264");
    let demux = AnnexBDemuxer::new(H264, 22).unwrap();
    assert_eq!(demux.tracks().len(), 1);
    assert_eq!(demux.tracks()[0].codec, Codec::H264);
}

// ----------------------------------------------------------------- writers --

#[test]
fn mp4_writer_chooses_hvc1_for_clean_samples_and_hev1_with_sps_in_sample() {
    let (packets, track) = annexb_packets_and_track();
    assert_eq!(from_hex(FFMPEG_RECORD_HEX), track.extra_data);
    let clean = reframed_packets(&packets, true);

    let mp4 = mux_mp4(&track, &clean);
    assert_eq!(first_stsd_fourcc(&mp4), *b"hvc1");
    let (tracks, out_packets) = demux_all(Mp4Demuxer::new(&mp4).unwrap());
    assert_eq!(tracks.len(), 1);
    assert_eq!(tracks[0].codec, Codec::H265);
    assert!(hvcc::is_complete(&tracks[0].extra_data).unwrap());
    let parsed = hvcc::parse_record(&tracks[0].extra_data).unwrap();
    assert!(parsed
        .arrays
        .iter()
        .filter(|a| matches!(a.nal_unit_type, 32..=34))
        .all(|a| a.completeness));
    assert_eq!(out_packets.len(), 25);
    for (index, pkt) in out_packets.iter().enumerate() {
        assert!(
            !hvcc::sample_has_parameter_sets(&pkt.data, 4),
            "sample {index} holds parameter sets"
        );
    }

    let mut dirty = clean.clone();
    dirty[0].data = hvcc::reframe_access_unit(&packets[0].data, false).into();
    assert!(hvcc::sample_has_parameter_sets(&dirty[0].data, 4));
    let mp4 = mux_mp4(&track, &dirty);
    assert_eq!(first_stsd_fourcc(&mp4), *b"hev1");
    let demux = Mp4Demuxer::new(&mp4).unwrap();
    let tracks = demux.tracks().to_vec();
    assert_eq!(tracks.len(), 1);
    assert_eq!(tracks[0].codec, Codec::H265);
    assert!(!hvcc::is_complete(&tracks[0].extra_data).unwrap());
    let parsed = hvcc::parse_record(&tracks[0].extra_data).unwrap();
    assert!(parsed
        .arrays
        .iter()
        .filter(|a| matches!(a.nal_unit_type, 32..=34))
        .all(|a| !a.completeness));
}

#[test]
fn mkv_writer_passes_the_record_through_and_writes_a_square_shape() {
    let demux = MkvDemuxer::new(FIXTURE_MKV).unwrap();
    let track = demux.tracks()[0].clone();
    let record = track.extra_data.clone();
    assert_eq!(
        info::pixel_aspect_from_extra_data(&record),
        PixelAspect::new(16, 11)
    );

    let sample = Packet {
        track: track.id,
        pts: Duration::ZERO,
        keyframe: true,
        data: bytes::Bytes::from_static(&[0, 0, 0, 2, 0x02, 0x01]),
    };
    let out = mux_mkv(&track, std::slice::from_ref(&sample));
    let (tracks, _) = demux_all(MkvDemuxer::new(&out).unwrap());
    assert_eq!(tracks.len(), 1);
    assert_eq!(tracks[0].extra_data, record);

    // A square track whose SPS says 16:11: the Matroska writer writes the
    // display size, so the square shape wins when it is read back.
    let mut square = track.clone();
    if let TrackKind::Video { display, .. } = &mut square.kind {
        display.pixel_aspect = PixelAspect::SQUARE;
    }
    let out = mux_mkv(&square, std::slice::from_ref(&sample));
    // Reading back cannot show this, as Matroska with no display size is
    // square too; but other readers then take the SPS's 16:11, so the
    // display size (here 11:9 in DisplayUnit 3) has to be in the file.
    for element in [
        [0x54, 0xB0, 0x81, 11],
        [0x54, 0xBA, 0x81, 9],
        [0x54, 0xB2, 0x81, 3],
    ] {
        assert!(
            out.windows(4).any(|w| w == element),
            "display size element {element:02x?} missing"
        );
    }
    let demux = MkvDemuxer::new(&out).unwrap();
    assert_eq!(
        track_display(&demux.tracks()[0]).pixel_aspect,
        PixelAspect::SQUARE
    );

    // The MP4 writer writes `pasp` 1:1 for the same square track whose
    // record's SPS still says 16:11.
    let out = mux_mp4(&square, &[sample]);
    assert_eq!(find_pasp(&out), Some((1, 1)));
    let demux = Mp4Demuxer::new(&out).unwrap();
    assert_eq!(
        track_display(&demux.tracks()[0]).pixel_aspect,
        PixelAspect::SQUARE
    );
}

// ---------------------------------------------------------- command line --

struct TempDir(PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn copy_with_liteenc(
    test: &str,
    input: &[u8],
    extension: &str,
    output_name: &str,
) -> (i32, String, Option<Vec<u8>>) {
    let dir = TempDir(
        std::env::temp_dir().join(format!("liteenc-hevc-{test}-{}", std::process::id())),
    );
    std::fs::create_dir_all(&dir.0).unwrap();
    let input_path = dir.0.join(format!("in.{extension}"));
    let output_path = dir.0.join(output_name);
    std::fs::write(&input_path, input).unwrap();
    let run = Command::new(env!("CARGO_BIN_EXE_liteenc"))
        .arg("-i")
        .arg(&input_path)
        .args(["-c", "copy"])
        .arg(&output_path)
        .output()
        .expect("run liteenc");
    let written = std::fs::read(&output_path).ok();
    let code = run.status.code().expect("exit code");
    let stderr = String::from_utf8_lossy(&run.stderr).into_owned();
    drop(dir);
    (code, stderr, written)
}

fn probe_fixture(path: &str) -> String {
    let run = Command::new(env!("CARGO_BIN_EXE_liteenc"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .args(["probe", path])
        .output()
        .expect("run liteenc probe");
    assert!(
        run.status.success(),
        "probe {path} failed: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    String::from_utf8_lossy(&run.stdout).into_owned()
}

#[test]
fn command_line_copies_annexb_h265_to_hvc1_mp4_and_mkv_in_display_order() {
    let (code, stderr, mp4) = copy_with_liteenc(
        "mp4",
        FIXTURE_HEVC,
        "hevc",
        "out.mp4",
    );
    assert_eq!(code, 0, "{stderr}");
    let mp4 = mp4.expect("MP4 output");
    assert_eq!(first_stsd_fourcc(&mp4), *b"hvc1");
    let mut demux = Mp4Demuxer::new(&mp4).unwrap();
    let tracks = demux.tracks().to_vec();
    assert_eq!(tracks.len(), 1);
    assert_eq!(tracks[0].codec, Codec::H265);
    assert!(hvcc::is_complete(&tracks[0].extra_data).unwrap());
    let mut video = Vec::new();
    while let Some(pkt) = demux.read_packet().unwrap() {
        video.push(pkt);
    }
    assert_eq!(video.len(), 25);
    for (index, pkt) in video.iter().enumerate() {
        assert!(
            !hvcc::sample_has_parameter_sets(&pkt.data, 4),
            "MP4 sample {index} holds parameter sets"
        );
        assert_eq!(
            pkt.pts,
            Duration::from_millis(DISPLAY_POSITIONS[index] as u64 * 40),
            "MP4 packet {index} pts"
        );
        assert_eq!(
            pkt.keyframe,
            matches!(index, 0 | 10 | 24),
            "MP4 packet {index} keyframe"
        );
    }

    let (code, stderr, mkv) = copy_with_liteenc(
        "mkv",
        FIXTURE_HEVC,
        "hevc",
        "out.mkv",
    );
    assert_eq!(code, 0, "{stderr}");
    let mkv = mkv.expect("MKV output");
    let (tracks, packets) = demux_all(MkvDemuxer::new(&mkv).unwrap());
    assert_eq!(tracks.len(), 1);
    assert_eq!(tracks[0].codec, Codec::H265);
    assert!(hvcc::is_complete(&tracks[0].extra_data).unwrap());
    assert_eq!(packets.len(), 25);
    for (index, pkt) in packets.iter().enumerate() {
        assert!(
            !hvcc::sample_has_parameter_sets(&pkt.data, 4),
            "MKV sample {index} holds parameter sets"
        );
        assert_eq!(
            pkt.pts,
            Duration::from_millis(DISPLAY_POSITIONS[index] as u64 * 40),
            "MKV packet {index} pts"
        );
        assert_eq!(
            pkt.keyframe,
            matches!(index, 0 | 10 | 24),
            "MKV packet {index} keyframe"
        );
    }
}

#[test]
fn command_line_keeps_parameter_sets_in_band_when_an_id_is_redefined() {
    // Ahead of the fixture's own PPS 0 before the CRA at packet 11 comes a
    // different PPS 0 (cabac_init_present_flag set). The slices still use
    // the fixture's PPS, but id 0 now has two bodies, so the record is not
    // complete: MP4 gets hev1, and both copies keep every parameter set in
    // the samples.
    let units = hevc_annexb::access_units(FIXTURE_HEVC);
    let mut stream = Vec::new();
    for (index, unit) in units.iter().enumerate() {
        if index != 10 {
            stream.extend_from_slice(unit);
            continue;
        }
        for nal in hevc_annexb::nal_units(unit) {
            if NalHeader::parse(nal).is_some_and(|h| h.nal_unit_type == 34) {
                let mut changed = nal.to_vec();
                assert_eq!(changed[3] & 0x80, 0);
                changed[3] |= 0x80;
                stream.extend_from_slice(&[0, 0, 0, 1]);
                stream.extend_from_slice(&changed);
            }
            stream.extend_from_slice(&[0, 0, 0, 1]);
            stream.extend_from_slice(nal);
        }
    }
    assert!(hvcc::is_redefined(&hevc_annexb::parameter_sets(&stream)).unwrap());

    for (name, mp4) in [("out.mp4", true), ("out.mkv", false)] {
        let (code, stderr, written) =
            copy_with_liteenc("redefined", &stream, "hevc", name);
        assert_eq!(code, 0, "{name}: {stderr}");
        let written = written.expect("output written");
        let (tracks, packets) = if mp4 {
            assert_eq!(first_stsd_fourcc(&written), *b"hev1");
            demux_all(Mp4Demuxer::new(&written).unwrap())
        } else {
            demux_all(MkvDemuxer::new(&written).unwrap())
        };
        assert!(!hvcc::is_complete(&tracks[0].extra_data).unwrap(), "{name}");
        assert_eq!(packets.len(), 25, "{name}");
        let types = |index: usize| length_prefixed_types(&packets[index].data, 4);
        for kind in [32, 33, 34] {
            assert!(types(0).contains(&kind), "{name}: packet 1 lost type {kind}");
        }
        assert_eq!(
            types(10).iter().filter(|&&kind| kind == 34).count(),
            2,
            "{name}: packet 11 must keep both PPS bodies"
        );
    }
}

#[test]
fn command_line_probe_prints_the_fixture_lines() {
    let cases = [
        (
            "tests/fixtures/x265-hevc-352x288.hevc",
            "Input #0, annexb, from 'tests/fixtures/x265-hevc-352x288.hevc':\n  Duration: 00:00:00.960, streams: 1, packets: 25, size: 26.9 KiB\n    Stream #0:0(track 1): Video: hevc (Main, yuv420p), 352x288, 25 packets, 26.9 KiB, avg 25.00 fps\n",
        ),
        (
            "tests/fixtures/x265-hevc-352x288.ts",
            "Input #0, mpegts, from 'tests/fixtures/x265-hevc-352x288.ts':\n  Duration: 00:00:00.960, streams: 1, packets: 25, size: 34.3 KiB\n    Stream #0:0(track 1): Video: hevc (Main, yuv420p), 352x288, 25 packets, 27.1 KiB, avg 25.00 fps\n",
        ),
        (
            "tests/fixtures/x265-hevc-aac-352x288.mp4",
            "Input #0, mp4, from 'tests/fixtures/x265-hevc-aac-352x288.mp4':\n  Duration: 00:00:01.021, streams: 2, packets: 70, size: 28.4 KiB\n    Stream #0:0(track 1): Video: hevc (Main, yuv420p), 352x288, 25 packets, 19.7 KiB, avg 24.41 fps, default\n    Stream #0:1(track 2): Audio: aac, 44100 Hz, 1 ch, 45 packets, 4.0 KiB, avg 43.07 fps, default\n",
        ),
        (
            "tests/fixtures/x265-hevc-main10-sar16x11.mkv",
            "Input #0, matroska, from 'tests/fixtures/x265-hevc-main10-sar16x11.mkv':\n  Duration: 00:00:00.960, streams: 1, packets: 25, size: 17.9 KiB\n    Stream #0:0(track 1): Video: hevc (Main 10, yuv420p10le), 352x288, SAR 16:11 DAR 16:9, 25 packets, 14.8 KiB, avg 25.00 fps\n",
        ),
    ];
    for (path, expected) in cases {
        assert_eq!(probe_fixture(path), expected, "{path}");
    }
}
