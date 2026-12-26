//! H.265 picture decoder for 8-bit 4:2:0 I, P and B pictures.
//!
//! One call to [`PictureDecoder::decode`] takes a whole access unit (its
//! NAL units in order, without start codes or length prefixes) and returns
//! the decoded picture when it holds one, in decoding order. The decoder
//! derives each picture's order count (spec 8.3.1), applies its reference
//! picture set to the pictures it keeps (8.3.2, 8.3.3), builds each slice's
//! reference picture lists (8.3.4) and then decodes the slice data (7.3.8,
//! 8.4 to 8.7). 10-bit pictures, other chroma formats and the range
//! extension are refused with `Error::Decode`.

mod availability;
mod coding_unit;
mod contexts;
pub mod dpb;
mod edges;
pub mod filter_map;
mod inter;
mod inter_syntax;
pub mod intra;
mod intra_mode;
pub mod loop_filter;
mod motion;
pub mod motion_data;
#[cfg(test)]
mod noise;
mod picture;
mod residual;
mod scaling;
mod scan;
mod slice_data;
#[cfg(test)]
mod slice_writer;
mod strips;
mod tiles;
pub mod transform;

use std::sync::Arc;
use std::time::Duration;

use crate::Error;

use crate::codec::h265::nal::{
    is_bla, is_cra, is_idr, is_irap, is_radl, is_rasl, is_slnr, NalHeader,
};
use crate::codec::h265::params::{ParameterSets, Pps, Sps};
use crate::codec::h265::poc::{pic_order_cnt_msb, OutputInfo};
use crate::codec::h265::slice::{
    parse_slice_header_with_data, SliceHeader, SLICE_B, SLICE_I, SLICE_P,
};
use crate::media::Frame;

use loop_filter::LoopFilter;
use picture::{Picture, MAX_LUMA_SAMPLES, MAX_SIDE};
use slice_data::{decode_slice_segment, Segment, Settings, Workspace};
use tiles::TileLayout;

use super::annexb;
use super::params::ParameterSets as GlobalSets;

/// A decoded and cropped picture.
pub struct DecodedPicture {
    /// Cropped to the conformance window; 8-bit 4:2:0; strides equal to
    /// the plane widths; `pts` zero; `concealed_macroblocks` zero.
    pub frame: Frame,
    pub nal_unit_type: u8,
    /// The slice header's `pic_output_flag` (true when absent).
    pub pic_output_flag: bool,
    /// `PicOrderCntVal` (spec 8.3.1): output order within the coded video
    /// sequence.
    pub pic_order_cnt: i32,
    /// `MaxPicOrderCntLsb` of the picture's SPS.
    pub max_pic_order_cnt_lsb: i32,
    /// `NoRaslOutputFlag`: an IRAP picture that starts a coded video
    /// sequence.
    pub no_rasl_output_flag: bool,
    /// What the output process (spec C.5.2) needs besides.
    pub output_info: OutputInfo,
}

/// What one access unit produced.
pub enum Outcome {
    /// No picture in this access unit (parameter sets or SEI only).
    NoPicture,
    /// A RASL picture of an IRAP picture with NoRaslOutputFlag 1: not
    /// decoded, never output.
    SkippedRasl,
    Picture(Box<DecodedPicture>),
}

pub struct PictureDecoder {
    sets: GlobalSets,
    /// Whether to run the loop filters.
    loop_filters: bool,
    /// No picture has been decoded yet.
    first_picture: bool,
    /// An end of sequence NAL unit appeared in an earlier access unit.
    eos_pending: bool,
    /// The NoRaslOutputFlag of the most recent IRAP picture.
    rasl_not_output: bool,
    /// Reference pictures kept for later pictures (spec 8.3.2).
    dpb: Vec<dpb::DpbEntry>,
    /// `PicOrderCntVal` of the previous picture with TemporalId 0 that is
    /// not a RASL, RADL or sub-layer non-reference picture.
    prev_tid0_poc: i64,
    /// Parse the syntax only: no sample is predicted, reconstructed or
    /// filtered.
    parse_only: bool,
    /// The picture being decoded, and the memory that goes with it. All of
    /// it is used again for the next picture.
    picture: Picture,
    workspace: Workspace,
    loop_filter: LoopFilter,
    /// Pictures that are no longer needed for reference, for their memory.
    spare: Vec<dpb::RefPicture>,
}

/// At most this many pictures are kept for their memory alone.
const MAX_SPARE: usize = 2;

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
            dpb: Vec::new(),
            prev_tid0_poc: 0,
            parse_only: false,
            picture: Picture::default(),
            workspace: Workspace::default(),
            loop_filter: LoopFilter::default(),
            spare: Vec::new(),
        }
    }

    /// Parse every syntax element but reconstruct no samples. The pictures
    /// returned are not the decoded pictures; this is for checking the
    /// parser alone.
    pub fn set_parse_only(&mut self, on: bool) {
        self.parse_only = on;
    }

    /// Turns the loop filters (deblocking and SAO) off, to check what comes
    /// before them.
    pub fn set_loop_filters(&mut self, on: bool) {
        self.loop_filters = on;
    }

    /// Check an SPS for a picture format this decoder does not decode.
    pub(crate) fn check_format(sps: &Sps) -> Result<(), Error> {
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
        Ok(())
    }

    /// Check a PPS for range extension tools this decoder does not decode.
    pub(crate) fn check_range_extension(pps: &Pps) -> Result<(), Error> {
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
        Ok(())
    }

    /// Check the active SPS/PPS for features this decoder does not decode,
    /// and for a PPS that no longer fits the SPS.
    fn check_active(sps: &Sps, pps: &Pps) -> Result<TileLayout, Error> {
        Self::check_format(sps)?;
        Self::check_range_extension(pps)?;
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
        TileLayout::new(sps, pps)
    }

    /// Decode one access unit: its NAL units in order, each without start
    /// code or length prefix.
    pub fn decode(&mut self, nal_units: &[&[u8]]) -> Result<Outcome, Error> {
        let mut active_sps: Option<Sps> = None;
        let mut active_pps: Option<Pps> = None;
        let mut active_pps_id: Option<u8> = None;
        let mut active_sets: Option<ParameterSets> = None;
        let mut tiles: Option<TileLayout> = None;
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
                            > MAX_LUMA_SAMPLES
                            || u32::from(sps.pic_width_in_luma_samples)
                                > MAX_SIDE
                            || u32::from(sps.pic_height_in_luma_samples)
                                > MAX_SIDE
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
                        (h, rbsp, offset)
                    };
                    let (h, rbsp, data_offset) = parsed;
                    let layout = tiles.as_ref().ok_or_else(|| {
                        Error::Decode("H.265 picture has no tile layout".into())
                    })?;
                    let address = h.slice_segment_address as usize;
                    let &start_ts = layout.rs_to_ts.get(address).ok_or_else(|| {
                        Error::Decode(
                            "H.265 slice segment address is outside the picture"
                                .into(),
                        )
                    })?;
                    let start_ts = start_ts as usize;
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

        // Picture order count (spec 8.3.1).
        let first = &segments[0].header;
        let max_lsb = 1i64 << (u32::from(sps.log2_max_pic_order_cnt_lsb_minus4) + 4);
        let lsb = i64::from(first.slice_pic_order_cnt_lsb);
        let msb = if irap && no_rasl_output {
            0
        } else {
            let prev_lsb = self.prev_tid0_poc & (max_lsb - 1);
            let prev_msb = self.prev_tid0_poc - prev_lsb;
            pic_order_cnt_msb(lsb, prev_lsb, prev_msb, max_lsb)
        };
        let poc = i32::try_from(msb + lsb).map_err(|_| {
            Error::Decode("H.265 picture order count is out of range".into())
        })?;
        let temporal_id = first.nal_unit_header.nuh_temporal_id_plus1.saturating_sub(1);
        let updates_prev_tid0 = temporal_id == 0 && !rasl && !is_radl(kind) && !is_slnr(kind);

        // Reference picture set (spec 8.3.2): applied to a copy of the
        // buffer, which replaces the buffer only when the picture decodes.
        let width = usize::from(sps.pic_width_in_luma_samples);
        let height = usize::from(sps.pic_height_in_luma_samples);
        let rps = dpb::RpsPocs::from_header(first, sps, poc, idr)?;
        let previous: &[dpb::DpbEntry] = if irap && no_rasl_output { &[] } else { &self.dpb };
        let output_info = annexb::output_info(first, sps);
        let applied = dpb::apply_rps(previous, &rps, max_lsb as i32, width, height)?;
        if !applied.generated.is_empty() {
            tracing::warn!(
                "H.265 picture {poc} names reference pictures that are missing: {:?}; using grey pictures in their place",
                applied.generated
            );
        }

        let layout =
            tiles.ok_or_else(|| Error::Decode("H.265 picture has no tile layout".into()))?;
        let ctb_count = layout.ctb_count();
        let settings = Settings::new(sps, pps, layout);
        self.picture.begin(sps, pps, poc, self.spare.pop());
        self.workspace.begin_picture(&settings);
        let mut next_expected_ts = 0usize;
        let mut decoded_count = 0usize;

        for segment in &segments {
            if segment.start_ts < next_expected_ts {
                return Err(Error::Decode(
                    "H.265 slice segments overlap in the picture".into(),
                ));
            }
            let sh = &segment.header;
            if sh.slice_type != SLICE_I && sh.slice_type != SLICE_P && sh.slice_type != SLICE_B {
                return Err(Error::Decode(format!(
                    "H.265 slice_type {} is not a known slice type",
                    sh.slice_type
                )));
            }
            if sh.slice_type != SLICE_I && irap {
                return Err(Error::Decode(
                    "H.265 IRAP picture has a P or B slice".into(),
                ));
            }
            let inter = inter_slice(sh, pps, &applied.refs, poc)?;
            let end_ts = decode_slice_segment(
                &mut self.picture,
                &mut self.workspace,
                &settings,
                &Segment {
                    header: sh,
                    data: segment.rbsp.get(segment.data_offset..).unwrap_or(&[]),
                    start: segment.start_ts,
                    inter: &inter,
                },
                !self.parse_only,
            )?;
            decoded_count += end_ts - segment.start_ts;
            next_expected_ts = end_ts;
        }

        if decoded_count < ctb_count {
            let missing = ctb_count - decoded_count;
            return Err(Error::Decode(format!(
                "H.265 picture is missing {missing} CTBs"
            )));
        }

        let picture = &mut self.picture;
        if self.loop_filters && !self.parse_only {
            self.loop_filter.filter(&mut picture.planes, picture.strides, &picture.filter);
        }
        let frame = cropped_frame(picture, sps);

        // The decoded picture joins the buffer as a short-term reference.
        // What it replaces gives its memory to the next pictures.
        let dpb::AppliedRps { mut entries, refs, .. } = applied;
        entries.push(dpb::DpbEntry { pic: Arc::new(picture.finish()), long_term: false });
        drop(refs);
        let before = std::mem::replace(&mut self.dpb, entries);
        self.spare.extend(before.into_iter().filter_map(|entry| Arc::into_inner(entry.pic)));
        self.spare.truncate(MAX_SPARE);
        if updates_prev_tid0 {
            self.prev_tid0_poc = i64::from(poc);
        }

        self.first_picture = false;
        self.eos_pending = unit_has_eos;
        if irap {
            self.rasl_not_output = no_rasl_output;
        }

        Ok(Outcome::Picture(Box::new(DecodedPicture {
            frame,
            nal_unit_type: kind,
            pic_output_flag: first_output_flag,
            pic_order_cnt: poc,
            max_pic_order_cnt_lsb: max_lsb as i32,
            no_rasl_output_flag: irap && no_rasl_output,
            output_info,
        })))
    }
}

/// The picture inside the conformance window of its SPS (7.4.3.2.1), with
/// no padding between the rows.
fn cropped_frame(picture: &Picture, sps: &Sps) -> Frame {
    let (width, height) = sps.cropped_size();
    // The offsets are in units of chroma samples, which are 2x2 luma ones.
    let left = usize::from(sps.conf_win_left_offset);
    let top = usize::from(sps.conf_win_top_offset);
    let plane = |component: usize| {
        let sub = if component == 0 { 1 } else { 2 };
        let (width, height) = (width as usize / sub, height as usize / sub);
        let stride = picture.strides[component];
        let first = (2 * top / sub) * stride + 2 * left / sub;
        let mut out = Vec::with_capacity(width * height);
        for row in picture.planes[component][first..].chunks(stride).take(height) {
            out.extend_from_slice(&row[..width]);
        }
        out
    };
    Frame {
        pts: Duration::ZERO,
        width,
        height,
        planes: [plane(0), plane(1), plane(2)],
        strides: [width as usize, width as usize / 2, width as usize / 2],
        concealed_macroblocks: 0,
    }
}

/// The inter prediction settings of one slice segment: its reference
/// picture lists (spec 8.3.4), merge settings, collocated picture and
/// weights.
fn inter_slice(
    sh: &SliceHeader,
    pps: &Pps,
    refs: &dpb::CurrentRefs,
    poc: i32,
) -> Result<motion::InterSlice, Error> {
    let lists = dpb::ref_pic_lists(sh, refs)?;
    if sh.slice_type == SLICE_I {
        return Ok(motion::InterSlice {
            slice_type: sh.slice_type,
            lists,
            ..motion::InterSlice::default()
        });
    }
    let temporal_mvp = sh.slice_temporal_mvp_enabled_flag != 0;
    let collocated_from_l0 = sh.slice_type != SLICE_B || sh.collocated_from_l0_flag != 0;
    let col_pic = if temporal_mvp {
        let list = if collocated_from_l0 { 0 } else { 1 };
        let entry = lists[list]
            .get(usize::from(sh.collocated_ref_idx))
            .ok_or_else(|| {
                Error::Decode("H.265 collocated_ref_idx is outside its list".into())
            })?;
        Some(entry.pic.clone())
    } else {
        None
    };
    let no_backward_pred = lists.iter().flatten().all(|entry| entry.poc <= poc);
    let weighted = (sh.slice_type == SLICE_P && pps.weighted_pred_flag != 0)
        || (sh.slice_type == SLICE_B && pps.weighted_bipred_flag != 0);
    let weights = if weighted {
        Some(inter::PredWeights::from_header(sh)?)
    } else {
        None
    };
    let five_minus = usize::from(sh.five_minus_max_num_merge_cand).min(4);
    Ok(motion::InterSlice {
        slice_type: sh.slice_type,
        lists,
        max_num_merge_cand: 5 - five_minus,
        log2_par_mrg_level: u32::from(pps.log2_parallel_merge_level_minus2) + 2,
        temporal_mvp,
        col_pic,
        collocated_from_l0,
        no_backward_pred,
        weights,
    })
}

/// Re-export so callers can list access units with part 1's splitter.
pub use annexb::access_units;

#[cfg(test)]
mod tests {
    use super::*;

    fn refs() -> dpb::CurrentRefs {
        let entry = |poc: i32| dpb::RefEntry {
            pic: Arc::new(dpb::RefPicture::generated(poc, 16, 16)),
            poc,
            long_term: false,
        };
        dpb::CurrentRefs {
            st_curr_before: vec![entry(4)],
            st_curr_after: vec![entry(12)],
            lt_curr: Vec::new(),
        }
    }

    /// The window is in chroma samples, two luma ones each way, and may
    /// leave something out on all four sides.
    #[test]
    fn frames_are_cut_out_of_the_picture() {
        let sps = Sps {
            chroma_format_idc: 1,
            pic_width_in_luma_samples: 32,
            pic_height_in_luma_samples: 24,
            conf_win_left_offset: 3,
            conf_win_right_offset: 1,
            conf_win_top_offset: 2,
            conf_win_bottom_offset: 5,
            ..Sps::default()
        };
        let mut picture = Picture::default();
        picture.begin(&sps, &Pps::default(), 0, None);
        // Each sample says where it is.
        let place = |i: usize, stride: usize| (i / stride * 8 + i % stride) as u8;
        for (plane, stride) in picture.planes.iter_mut().zip(picture.strides) {
            plane.iter_mut().enumerate().for_each(|(i, sample)| *sample = place(i, stride));
        }
        let frame = cropped_frame(&picture, &sps);
        assert_eq!((frame.width, frame.height, frame.strides), (24, 10, [24, 12, 12]));
        let window = |left: usize, top: usize, width: usize, height: usize| -> Vec<u8> {
            let at = |i: usize| (i / width + top) * 8 + i % width + left;
            (0..width * height).map(|i| at(i) as u8).collect()
        };
        assert_eq!(frame.planes[0], window(6, 4, 24, 10));
        assert_eq!(frame.planes[1], window(3, 2, 12, 5));
        assert_eq!(frame.planes[2], window(3, 2, 12, 5));
    }

    #[test]
    fn slice_settings_come_from_the_header_and_pps() {
        let pps = Pps {
            log2_parallel_merge_level_minus2: 2,
            weighted_bipred_flag: 1,
            ..Pps::default()
        };
        let sh = SliceHeader {
            slice_type: SLICE_B,
            five_minus_max_num_merge_cand: 2,
            slice_temporal_mvp_enabled_flag: 1,
            collocated_from_l0_flag: 0,
            ..SliceHeader::default()
        };
        let inter = inter_slice(&sh, &pps, &refs(), 8).unwrap();
        assert_eq!(inter.log2_par_mrg_level, 4);
        assert_eq!(inter.max_num_merge_cand, 3);
        assert!(inter.weights.is_some(), "weighted_bipred_flag applies to B slices");
        assert!(!inter.collocated_from_l0);
        assert_eq!(inter.col_pic.as_ref().map(|pic| pic.poc), Some(12));
        assert!(!inter.no_backward_pred, "picture 12 follows picture 8");
        // weighted_bipred_flag does not apply to P slices.
        let sh = SliceHeader {
            slice_type: SLICE_P,
            ..sh
        };
        let inter = inter_slice(&sh, &pps, &refs(), 8).unwrap();
        assert!(inter.weights.is_none());
        assert!(inter.collocated_from_l0);
    }
}
