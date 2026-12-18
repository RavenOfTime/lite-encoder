//! H.265 picture decoder for 8-bit 4:2:0 I pictures.
//!
//! Part 2 of the H.265 work. One call to [`PictureDecoder::decode`] takes a
//! whole access unit (its NAL units in order, without start codes or length
//! prefixes) and returns the decoded picture when it holds one. P and B
//! slices, 10-bit and other formats are refused with `Error::Decode`.

pub mod contexts;
pub mod deblock;
pub mod intra;
pub mod picture;
pub mod sao;
pub mod syntax;
pub mod tables;
pub mod transform;

use crate::Error;
use crate::codec::h265::nal::{
    is_bla, is_cra, is_idr, is_irap, is_rasl, NalHeader,
};
use crate::codec::h265::params::{ParameterSets, Pps, Sps};
use crate::codec::h265::slice::{
    parse_slice_header_with_data, SliceHeader, SLICE_I,
};
use crate::media::Frame;

use super::annexb;
use super::params::ParameterSets as GlobalSets;

/// Apply deblocking and SAO in ffmpeg's staggered per-CTB schedule
/// (`ff_hevc_hls_filters`/`ff_hevc_hls_filter`), which interleaves the two
/// filters so SAO sees the same partially deblocked neighbours as ffmpeg.
fn run_loop_filters(pic: &mut picture::PictureState) {
    let mut sao_filter = sao::SaoFilter::new(pic);
    let ctb = pic.ctb_size;
    let width = pic.width;
    let height = pic.height;
    let ctb_count = pic.ctb_count;
    let mut last = (0usize, 0usize);
    for ts in 0..ctb_count {
        let rs = match pic.tiles.ts_to_rs(ts) {
            Some(rs) => rs,
            None => continue,
        };
        let x = (rs % pic.ctb_width) * ctb;
        let y = (rs / pic.ctb_width) * ctb;
        last = (x, y);
        let x_end = x >= width.saturating_sub(ctb);
        let y_end = y >= height.saturating_sub(ctb);
        if y > 0 && x > 0 {
            hls_filter(pic, &mut sao_filter, x - ctb, y - ctb);
        }
        if y > 0 && x_end {
            hls_filter(pic, &mut sao_filter, x, y - ctb);
        }
        if x > 0 && y_end {
            hls_filter(pic, &mut sao_filter, x - ctb, y);
        }
    }
    if last.0 + ctb >= width && last.1 + ctb >= height {
        hls_filter(pic, &mut sao_filter, last.0, last.1);
    }
}

fn hls_filter(
    pic: &mut picture::PictureState,
    sao_filter: &mut sao::SaoFilter,
    x: usize,
    y: usize,
) {
    deblock::deblock_ctb(pic, x, y);
    if pic.sps.sample_adaptive_offset_enabled_flag == 0 {
        return;
    }
    let ctb = pic.ctb_size;
    let x_end = x >= pic.width.saturating_sub(ctb);
    let y_end = y >= pic.height.saturating_sub(ctb);
    let rx = x / ctb;
    let ry = y / ctb;
    if y > 0 && x > 0 {
        sao_filter.filter_ctb(pic, rx - 1, ry - 1);
    }
    if x > 0 && y_end {
        sao_filter.filter_ctb(pic, rx - 1, ry);
    }
    if y > 0 && x_end {
        sao_filter.filter_ctb(pic, rx, ry - 1);
    }
    if x_end && y_end {
        sao_filter.filter_ctb(pic, rx, ry);
    }
}

/// Returned as `Error::Decode` when a picture has a P or B slice.
pub const INTER_NOT_DECODED: &str = "H.265 P and B slices are not decoded yet";

/// A decoded and cropped picture.
pub struct DecodedPicture {
    /// Cropped to the conformance window; 8-bit 4:2:0; strides equal to
    /// the plane widths; `pts` zero; `concealed_macroblocks` zero.
    pub frame: Frame,
    pub nal_unit_type: u8,
    /// The slice header's `pic_output_flag` (true when absent).
    pub pic_output_flag: bool,
}

/// What one access unit produced.
pub enum Outcome {
    /// No picture in this access unit (parameter sets or SEI only).
    NoPicture,
    /// A RASL picture of an IRAP picture with NoRaslOutputFlag 1: not
    /// decoded, never output.
    SkippedRasl,
    Picture(DecodedPicture),
}

pub struct PictureDecoder {
    sets: ParameterSets,
    loop_filters: bool,
    /// Whether no picture has been seen yet in this stream.
    first_picture: bool,
    /// An end of sequence NAL unit appeared in an earlier access unit.
    eos_pending: bool,
    /// The NoRaslOutputFlag of the most recent IRAP picture.
    rasl_not_output: bool,
}

struct ParsedSegment {
    header: SliceHeader,
    rbsp: Vec<u8>,
    data_offset: usize,
    start_ts: usize,
}

impl Default for PictureDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl PictureDecoder {
    pub fn new() -> Self {
        PictureDecoder {
            sets: GlobalSets::new(),
            loop_filters: true,
            first_picture: true,
            eos_pending: false,
            rasl_not_output: false,
        }
    }

    /// Turns the loop filters (deblocking and SAO) off, to check what comes
    /// before them.
    pub fn set_loop_filters(&mut self, on: bool) {
        self.loop_filters = on;
    }

    /// Check the active SPS/PPS for features this decoder does not decode
    /// (decision 1) and for a PPS that no longer fits the SPS (decision 4).
    fn check_active(sps: &Sps, pps: &Pps) -> Result<tables::TileLayout, Error> {
        if sps.separate_colour_plane_flag != 0 || sps.chroma_format_idc != 1 {
            let format = match sps.chroma_format_idc {
                0 => "monochrome",
                2 => "4:2:2",
                3 => "4:4:4",
                _ => "4:4:4",
            };
            return Err(Error::Decode(format!(
                "H.265 {format} pictures are not decoded yet"
            )));
        }
        let luma_bits = u32::from(sps.bit_depth_luma_minus8) + 8;
        let chroma_bits = u32::from(sps.bit_depth_chroma_minus8) + 8;
        if luma_bits != 8 || chroma_bits != 8 {
            let bits = luma_bits.max(chroma_bits);
            return Err(Error::Decode(format!(
                "H.265 {bits}-bit pictures are not decoded yet"
            )));
        }
        if sps.sps_range_extension_flag != 0 {
            return Err(Error::Decode(
                "H.265 range extension is not decoded yet".into(),
            ));
        }
        if pps.pps_extension_present_flag != 0 && pps.pps_range_extension_flag != 0 {
            let nonzero = pps.cross_component_prediction_enabled_flag != 0
                || pps.chroma_qp_offset_list_enabled_flag != 0
                || pps.log2_max_transform_skip_block_size_minus2 != 0
                || pps.log2_sao_offset_scale_luma != 0
                || pps.log2_sao_offset_scale_chroma != 0;
            if nonzero {
                return Err(Error::Decode(
                    "H.265 PPS range extension fields are not decoded yet".into(),
                ));
            }
        }
        let log2_ctb = sps.ctb_log2_size_y();
        let log2_min_cb = sps.min_cb_log2_size_y();
        let ctb_depth = log2_ctb.saturating_sub(log2_min_cb);
        if u32::from(pps.diff_cu_qp_delta_depth) > ctb_depth {
            return Err(Error::Decode(
                "H.265 PPS diff_cu_qp_delta_depth does not fit the active SPS"
                    .into(),
            ));
        }
        if u32::from(pps.diff_cu_chroma_qp_offset_depth) > ctb_depth {
            return Err(Error::Decode(
                "H.265 PPS diff_cu_chroma_qp_offset_depth does not fit the active SPS"
                    .into(),
            ));
        }
        if u32::from(pps.log2_parallel_merge_level_minus2) + 2 > log2_ctb {
            return Err(Error::Decode(
                "H.265 PPS log2_parallel_merge_level_minus2 does not fit the active SPS"
                    .into(),
            ));
        }
        tables::TileLayout::new(sps, pps)
    }

    /// Decode one access unit: its NAL units in order, each without start
    /// code or length prefix.
    pub fn decode(&mut self, nal_units: &[&[u8]]) -> Result<Outcome, Error> {
        let mut active_sps: Option<Sps> = None;
        let mut active_pps: Option<Pps> = None;
        let mut active_pps_id: Option<u8> = None;
        let mut active_sets: Option<ParameterSets> = None;
        let mut tiles: Option<tables::TileLayout> = None;
        let mut segments: Vec<ParsedSegment> = Vec::new();
        let mut last_independent: Option<SliceHeader> = None;
        let mut last_start_ts: Option<usize> = None;
        let mut first_nal_type: u8 = 0;
        let mut first_output_flag = true;
        let mut unit_has_eos = false;

        for nal in nal_units {
            let Some(header) = NalHeader::parse(nal) else {
                continue;
            };
            if header.nuh_layer_id != 0 {
                continue;
            }
            match header.nal_unit_type {
                32..=34 => {
                    self.sets.parse_nal(nal)?;
                }
                36 => {
                    unit_has_eos = true;
                }
                0..=31 => {
                    let parsed = if segments.is_empty() {
                        // The picture's first slice segment activates its
                        // PPS and that PPS's SPS for the whole picture.
                        let (mut h, _, rbsp, offset) =
                            parse_slice_header_with_data(nal, &self.sets, false)?;
                        if h.first_slice_segment_in_pic_flag != 1 {
                            return Err(Error::Decode(
                                "H.265 first slice segment of a picture does not have first_slice_segment_in_pic_flag 1"
                                    .into(),
                            ));
                        }
                        let pps_id = h.slice_pic_parameter_set_id;
                        let pps = self
                            .sets
                            .pps
                            .get(usize::from(pps_id))
                            .and_then(|p| p.as_ref())
                            .cloned()
                            .ok_or_else(|| {
                                Error::Demux(format!(
                                    "PPS id {pps_id} not available"
                                ))
                            })?;
                        let sps_id = pps.pps_seq_parameter_set_id;
                        let sps = self
                            .sets
                            .sps
                            .get(usize::from(sps_id))
                            .and_then(|s| s.as_ref())
                            .cloned()
                            .ok_or_else(|| {
                                Error::Demux(format!(
                                    "SPS id {sps_id} not available"
                                ))
                            })?;
                        let layout = Self::check_active(&sps, &pps)?;
                        if u64::from(sps.pic_width_in_luma_samples)
                            * u64::from(sps.pic_height_in_luma_samples)
                            > picture::MAX_LUMA_SAMPLES
                            || u32::from(sps.pic_width_in_luma_samples)
                                > picture::MAX_SIDE
                            || u32::from(sps.pic_height_in_luma_samples)
                                > picture::MAX_SIDE
                        {
                            return Err(Error::Decode(
                                "H.265 picture is larger than this decoder allows"
                                    .into(),
                            ));
                        }
                        let mut snapshot = ParameterSets::new();
                        snapshot.pps[usize::from(pps_id)] = Some(pps.clone());
                        snapshot.sps[usize::from(sps_id)] = Some(sps.clone());
                        active_pps_id = Some(pps_id);
                        active_sps = Some(sps);
                        active_pps = Some(pps);
                        active_sets = Some(snapshot);
                        tiles = Some(layout);
                        first_nal_type = header.nal_unit_type;
                        first_output_flag = h.pic_output_flag != 0;
                        if h.slice_type != SLICE_I {
                            return Err(Error::Decode(INTER_NOT_DECODED.into()));
                        }
                        h.slice_addr = h.slice_segment_address;
                        last_independent = Some(h.clone());
                        (h, rbsp, offset)
                    } else {
                        let sets = active_sets.as_ref().ok_or_else(|| {
                            Error::Decode("H.265 slice without active parameter sets".into())
                        })?;
                        let (mut h, _, rbsp, offset) =
                            parse_slice_header_with_data(nal, sets, false)?;
                        if h.first_slice_segment_in_pic_flag != 0 {
                            return Err(Error::Decode(
                                "H.265 access unit contains more than one picture"
                                    .into(),
                            ));
                        }
                        if Some(h.slice_pic_parameter_set_id) != active_pps_id {
                            return Err(Error::Decode(format!(
                                "H.265 slice segment names PPS {} instead of the picture's PPS {}",
                                h.slice_pic_parameter_set_id,
                                active_pps_id.unwrap_or(0)
                            )));
                        }
                        if h.dependent_slice_segment_flag != 0 {
                            let indep = last_independent.as_ref().ok_or_else(|| {
                                Error::Decode(
                                    "H.265 dependent slice segment has no independent slice segment before it"
                                        .into(),
                                )
                            })?;
                            h.inherit_dependent(indep);
                        } else {
                            h.slice_addr = h.slice_segment_address;
                            last_independent = Some(h.clone());
                        }
                        if h.slice_type != SLICE_I {
                            return Err(Error::Decode(INTER_NOT_DECODED.into()));
                        }
                        (h, rbsp, offset)
                    };
                    let (h, rbsp, data_offset) = parsed;
                    let layout = tiles.as_ref().ok_or_else(|| {
                        Error::Decode("H.265 picture has no tile layout".into())
                    })?;
                    let address = h.slice_segment_address as usize;
                    let start_ts = layout.rs_to_ts(address).ok_or_else(|| {
                        Error::Decode(
                            "H.265 slice segment address is outside the picture"
                                .into(),
                        )
                    })?;
                    if let Some(prev) = last_start_ts {
                        if start_ts <= prev {
                            return Err(Error::Decode(
                                "H.265 slice segment addresses do not rise in tile-scan order"
                                    .into(),
                            ));
                        }
                    }
                    last_start_ts = Some(start_ts);
                    segments.push(ParsedSegment {
                        header: h,
                        rbsp,
                        data_offset,
                        start_ts,
                    });
                }
                _ => {}
            }
        }

        if segments.is_empty() {
            if unit_has_eos {
                self.eos_pending = true;
            }
            return Ok(Outcome::NoPicture);
        }

        let sps = active_sps
            .as_ref()
            .ok_or_else(|| Error::Decode("H.265 picture has no active SPS".into()))?;
        let pps = active_pps
            .as_ref()
            .ok_or_else(|| Error::Decode("H.265 picture has no active PPS".into()))?;
        let kind = first_nal_type;
        let idr = is_idr(kind);
        let bla = is_bla(kind);
        let cra = is_cra(kind);
        let irap = is_irap(kind);
        let rasl = is_rasl(kind);
        let no_rasl_output = if idr || bla {
            true
        } else if cra {
            self.first_picture || self.eos_pending
        } else {
            false
        };

        if rasl && self.rasl_not_output {
            self.first_picture = false;
            self.eos_pending = unit_has_eos;
            return Ok(Outcome::SkippedRasl);
        }

        let mut pic = picture::PictureState::new(sps.clone(), pps.clone())?;
        let mut syn = syntax::PictureSyntax::new(pic.ctb_count);
        let mut next_expected_ts = 0usize;
        let mut decoded_count = 0usize;

        for segment in &segments {
            if segment.start_ts < next_expected_ts {
                return Err(Error::Decode(
                    "H.265 slice segments overlap in the picture".into(),
                ));
            }
            let slice_qp = 26
                + i32::from(pps.init_qp_minus26)
                + i32::from(segment.header.slice_qp_delta);
            pic.begin_slice_segment(segment.header.clone(), slice_qp);
            let end_ts = syntax::decode_slice_segment(
                &mut pic,
                &mut syn,
                segment.start_ts,
                &segment.rbsp,
                segment.data_offset,
            )?;
            decoded_count += end_ts - segment.start_ts + 1;
            next_expected_ts = end_ts + 1;
            syn.previous_end = syn.contexts;
        }

        if decoded_count < pic.ctb_count {
            let missing = pic.ctb_count - decoded_count;
            return Err(Error::Decode(format!(
                "H.265 picture is missing {missing} CTBs"
            )));
        }

        if self.loop_filters {
            run_loop_filters(&mut pic);
        }
        let frame = pic.cropped_frame();

        self.first_picture = false;
        self.eos_pending = unit_has_eos;
        if irap {
            self.rasl_not_output = no_rasl_output;
        }

        Ok(Outcome::Picture(DecodedPicture {
            frame,
            nal_unit_type: kind,
            pic_output_flag: first_output_flag,
        }))
    }
}

/// Re-export so callers can list access units with part 1's splitter.
pub use annexb::access_units;
