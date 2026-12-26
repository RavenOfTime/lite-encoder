//! The slice segment header.
//!
//! Written from ITU-T H.265 (09/2023), clauses 7.3.6 (syntax) and 7.4.7
//! (semantics), up to and including `byte_alignment()`. The active SPS and
//! PPS are found by id in the [`ParameterSets`] passed in.

use super::bits::{Bits, Field};
use super::nal::{is_idr, is_irap, NalHeader};
use super::params::{parse_nal_header, parse_st_ref_pic_set, ParameterSets, Pps, Sps, StRefPicSet};
use crate::Error;

/// `slice_type` (table 7-7).
pub const SLICE_B: u8 = 0;
pub const SLICE_P: u8 = 1;
pub const SLICE_I: u8 = 2;

#[derive(Debug, Clone, Default)]
pub struct SliceHeader {
    pub nal_unit_header: NalHeader,
    pub first_slice_segment_in_pic_flag: u8,
    pub no_output_of_prior_pics_flag: u8,
    pub slice_pic_parameter_set_id: u8,
    pub dependent_slice_segment_flag: u8,
    pub slice_segment_address: u32,
    /// `SliceAddrRs`: the address of the independent slice segment this one
    /// belongs to. A dependent segment gets it from
    /// [`SliceHeader::inherit_dependent`].
    pub slice_addr: u32,
    pub slice_reserved_flag: Vec<u8>,
    pub slice_type: u8,
    pub pic_output_flag: u8,
    pub colour_plane_id: u8,
    pub slice_pic_order_cnt_lsb: u16,
    pub short_term_ref_pic_set_sps_flag: u8,
    /// The set coded in this header, when `short_term_ref_pic_set_sps_flag`
    /// is 0.
    pub short_term_ref_pic_set: StRefPicSet,
    pub short_term_ref_pic_set_idx: u8,
    pub num_long_term_sps: u8,
    pub num_long_term_pics: u8,
    /// The five below are indexed by `i` as in the syntax. Entries of
    /// `lt_idx_sps` past `num_long_term_sps`, and those of `poc_lsb_lt` and
    /// `used_by_curr_pic_lt_flag` before it, are 0.
    pub lt_idx_sps: Vec<u8>,
    pub poc_lsb_lt: Vec<u16>,
    pub used_by_curr_pic_lt_flag: Vec<u8>,
    pub delta_poc_msb_present_flag: Vec<u8>,
    /// As coded, not added up as in equation 7-52.
    pub delta_poc_msb_cycle_lt: Vec<u32>,
    pub slice_temporal_mvp_enabled_flag: u8,
    pub slice_sao_luma_flag: u8,
    pub slice_sao_chroma_flag: u8,
    pub num_ref_idx_active_override_flag: u8,
    pub num_ref_idx_l0_active_minus1: u8,
    pub num_ref_idx_l1_active_minus1: u8,
    pub ref_pic_list_modification_flag_l0: u8,
    pub list_entry_l0: Vec<u16>,
    pub ref_pic_list_modification_flag_l1: u8,
    pub list_entry_l1: Vec<u16>,
    pub mvd_l1_zero_flag: u8,
    pub cabac_init_flag: u8,
    pub collocated_from_l0_flag: u8,
    pub collocated_ref_idx: u8,
    pub luma_log2_weight_denom: u8,
    pub delta_chroma_log2_weight_denom: i8,
    /// The weight tables have one entry per active reference index, or none
    /// when the header has no `pred_weight_table()`.
    pub luma_weight_l0_flag: Vec<u8>,
    pub chroma_weight_l0_flag: Vec<u8>,
    pub delta_luma_weight_l0: Vec<i8>,
    pub luma_offset_l0: Vec<i32>,
    pub delta_chroma_weight_l0: Vec<[i8; 2]>,
    /// `delta_chroma_offset_l0`, before equation 7-58.
    pub chroma_offset_l0: Vec<[i32; 2]>,
    pub luma_weight_l1_flag: Vec<u8>,
    pub chroma_weight_l1_flag: Vec<u8>,
    pub delta_luma_weight_l1: Vec<i8>,
    pub luma_offset_l1: Vec<i32>,
    pub delta_chroma_weight_l1: Vec<[i8; 2]>,
    /// `delta_chroma_offset_l1`.
    pub chroma_offset_l1: Vec<[i32; 2]>,
    pub five_minus_max_num_merge_cand: u8,
    pub use_integer_mv_flag: u8,
    pub slice_qp_delta: i8,
    pub slice_cb_qp_offset: i8,
    pub slice_cr_qp_offset: i8,
    pub slice_act_y_qp_offset: i8,
    pub slice_act_cb_qp_offset: i8,
    pub slice_act_cr_qp_offset: i8,
    pub cu_chroma_qp_offset_enabled_flag: u8,
    pub deblocking_filter_override_flag: u8,
    pub slice_deblocking_filter_disabled_flag: u8,
    pub slice_beta_offset_div2: i8,
    pub slice_tc_offset_div2: i8,
    pub slice_loop_filter_across_slices_enabled_flag: u8,
    pub num_entry_point_offsets: u16,
    pub offset_len_minus1: u8,
    /// These count the bytes of the NAL unit, so also the emulation
    /// prevention bytes in the slice data.
    pub entry_point_offset_minus1: Vec<u32>,
    pub slice_segment_header_extension_length: u16,
    pub slice_segment_header_extension_data_byte: Vec<u8>,
}

/// Parse one slice segment header. The PPS and SPS are found by id in
/// `sets`; a missing parameter set is an error.
pub fn parse_slice_header(
    nal: &[u8],
    sets: &ParameterSets,
    trace: bool,
) -> Result<(SliceHeader, Vec<Field>), Error> {
    let (header, fields, _, _) = parse_slice_header_with_data(nal, sets, trace)?;
    Ok((header, fields))
}

/// Parse one slice segment header and return the slice data with it: the
/// whole NAL unit without its emulation prevention bytes, and the byte in it
/// where `slice_segment_data()` starts.
pub fn parse_slice_header_with_data(
    nal: &[u8],
    sets: &ParameterSets,
    trace: bool,
) -> Result<(SliceHeader, Vec<Field>, Vec<u8>, usize), Error> {
    let mut bits = Bits::new(nal, trace);
    let header = parse_segment_header(&mut bits, sets)?;
    let data_start = bits.position() / 8;
    let fields = bits.take_trace();
    Ok((header, fields, bits.into_rbsp(), data_start))
}

/// `Ceil( Log2( count ) )`: the bits that tell `count` things apart.
fn ceil_log2(count: u32) -> usize {
    count.max(1).next_power_of_two().ilog2() as usize
}

/// An index into `count` things, coded in `Ceil( Log2( count ) )` bits, so
/// in none when there is only one.
fn index_of(
    bits: &mut Bits,
    count: u32,
    name: &'static str,
    subs: &[usize],
) -> Result<u32, Error> {
    match ceil_log2(count) {
        0 => Ok(0),
        width => bits.u_in(width, name, subs, 0..=count - 1),
    }
}

/// `slice_segment_header()` (7.3.6.1), with the NAL unit header before it.
fn parse_segment_header(bits: &mut Bits, sets: &ParameterSets) -> Result<SliceHeader, Error> {
    let mut sh = SliceHeader { nal_unit_header: parse_nal_header(bits, None)?, ..Default::default() };
    let nal_unit_type = sh.nal_unit_header.nal_unit_type;
    sh.first_slice_segment_in_pic_flag = bits.flag("first_slice_segment_in_pic_flag")?;
    if is_irap(nal_unit_type) {
        sh.no_output_of_prior_pics_flag = bits.flag("no_output_of_prior_pics_flag")?;
    }
    let pps_id = bits.ue_in("slice_pic_parameter_set_id", &[], 0..=63)?;
    sh.slice_pic_parameter_set_id = pps_id as u8;
    let pps = sets.pps[pps_id as usize]
        .as_ref()
        .ok_or_else(|| Error::Demux(format!("PPS id {pps_id} not available")))?;
    let sps_id = pps.pps_seq_parameter_set_id;
    let sps = sets.sps[usize::from(sps_id)]
        .as_ref()
        .ok_or_else(|| Error::Demux(format!("SPS id {sps_id} not available")))?;
    pps.check_fits(sps)?;

    if sh.first_slice_segment_in_pic_flag == 0 {
        if pps.dependent_slice_segments_enabled_flag != 0 {
            sh.dependent_slice_segment_flag = bits.flag("dependent_slice_segment_flag")?;
        }
        let ctbs = sps.pic_width_in_ctbs_y() * sps.pic_height_in_ctbs_y();
        sh.slice_segment_address = index_of(bits, ctbs, "slice_segment_address", &[])?;
    }
    sh.slice_addr = sh.slice_segment_address;
    if sh.dependent_slice_segment_flag == 0 {
        parse_independent_part(bits, sps, pps, &mut sh)?;
    }

    if pps.tiles_enabled_flag != 0 || pps.entropy_coding_sync_enabled_flag != 0 {
        parse_entry_points(bits, sps, pps, &mut sh)?;
    }
    if pps.slice_segment_header_extension_present_flag != 0 {
        let length = bits.ue_in("slice_segment_header_extension_length", &[], 0..=256)?;
        sh.slice_segment_header_extension_length = length as u16;
        for i in 0..length as usize {
            let byte = bits.u_subs(8, "slice_segment_header_extension_data_byte", &[i])?;
            sh.slice_segment_header_extension_data_byte.push(byte as u8);
        }
    }
    bits.byte_alignment()?;
    Ok(sh)
}

/// The elements under `if( !dependent_slice_segment_flag )`.
fn parse_independent_part(
    bits: &mut Bits,
    sps: &Sps,
    pps: &Pps,
    sh: &mut SliceHeader,
) -> Result<(), Error> {
    for i in 0..usize::from(pps.num_extra_slice_header_bits) {
        sh.slice_reserved_flag.push(bits.flag_subs("slice_reserved_flag", &[i])?);
    }
    sh.slice_type = bits.ue_in("slice_type", &[], 0..=2)? as u8;
    sh.pic_output_flag = match pps.output_flag_present_flag {
        0 => 1,
        _ => bits.flag("pic_output_flag")?,
    };
    if sps.separate_colour_plane_flag != 0 {
        sh.colour_plane_id = bits.u_in(2, "colour_plane_id", &[], 0..=2)? as u8;
    }
    if !is_idr(sh.nal_unit_header.nal_unit_type) {
        parse_reference_sets(bits, sps, pps, sh)?;
    }
    if sps.sample_adaptive_offset_enabled_flag != 0 {
        sh.slice_sao_luma_flag = bits.flag("slice_sao_luma_flag")?;
        if sps.chroma_array_type() != 0 {
            sh.slice_sao_chroma_flag = bits.flag("slice_sao_chroma_flag")?;
        }
    }

    sh.collocated_from_l0_flag = 1;
    if sh.slice_type != SLICE_I {
        parse_inter_part(bits, sps, pps, sh)?;
    }

    // SliceQpY (7-54) is within -QpBdOffsetY..=51.
    let init_qp = 26 + i32::from(pps.init_qp_minus26);
    let qp_bd_offset_y = 6 * i32::from(sps.bit_depth_luma_minus8);
    sh.slice_qp_delta =
        bits.se_in("slice_qp_delta", &[], -qp_bd_offset_y - init_qp..=51 - init_qp)? as i8;
    // These add up with the offset of the PPS, and the sum has the same
    // range as either.
    let mut qp_offset = |name: &'static str, of_pps: i32| {
        bits.se_in(name, &[], (-12).max(-12 - of_pps)..=12.min(12 - of_pps)).map(|v| v as i8)
    };
    if pps.pps_slice_chroma_qp_offsets_present_flag != 0 {
        sh.slice_cb_qp_offset = qp_offset("slice_cb_qp_offset", pps.pps_cb_qp_offset.into())?;
        sh.slice_cr_qp_offset = qp_offset("slice_cr_qp_offset", pps.pps_cr_qp_offset.into())?;
    }
    if pps.pps_slice_act_qp_offsets_present_flag != 0 {
        // PpsActQpOffsetY, Cb and Cr.
        let y = i32::from(pps.pps_act_y_qp_offset_plus5) - 5;
        let cb = i32::from(pps.pps_act_cb_qp_offset_plus5) - 5;
        let cr = i32::from(pps.pps_act_cr_qp_offset_plus3) - 3;
        sh.slice_act_y_qp_offset = qp_offset("slice_act_y_qp_offset", y)?;
        sh.slice_act_cb_qp_offset = qp_offset("slice_act_cb_qp_offset", cb)?;
        sh.slice_act_cr_qp_offset = qp_offset("slice_act_cr_qp_offset", cr)?;
    }
    if pps.chroma_qp_offset_list_enabled_flag != 0 {
        sh.cu_chroma_qp_offset_enabled_flag = bits.flag("cu_chroma_qp_offset_enabled_flag")?;
    }

    sh.slice_deblocking_filter_disabled_flag = pps.pps_deblocking_filter_disabled_flag;
    sh.slice_beta_offset_div2 = pps.pps_beta_offset_div2;
    sh.slice_tc_offset_div2 = pps.pps_tc_offset_div2;
    if pps.deblocking_filter_override_enabled_flag != 0 {
        sh.deblocking_filter_override_flag = bits.flag("deblocking_filter_override_flag")?;
    }
    if sh.deblocking_filter_override_flag != 0 {
        sh.slice_deblocking_filter_disabled_flag =
            bits.flag("slice_deblocking_filter_disabled_flag")?;
        if sh.slice_deblocking_filter_disabled_flag == 0 {
            sh.slice_beta_offset_div2 = bits.se_in("slice_beta_offset_div2", &[], -6..=6)? as i8;
            sh.slice_tc_offset_div2 = bits.se_in("slice_tc_offset_div2", &[], -6..=6)? as i8;
        }
    }
    sh.slice_loop_filter_across_slices_enabled_flag =
        pps.pps_loop_filter_across_slices_enabled_flag;
    let filtered = sh.slice_sao_luma_flag != 0
        || sh.slice_sao_chroma_flag != 0
        || sh.slice_deblocking_filter_disabled_flag == 0;
    if pps.pps_loop_filter_across_slices_enabled_flag != 0 && filtered {
        sh.slice_loop_filter_across_slices_enabled_flag =
            bits.flag("slice_loop_filter_across_slices_enabled_flag")?;
    }
    Ok(())
}

/// Picture order count and reference picture sets: the elements an IDR
/// picture does without.
fn parse_reference_sets(
    bits: &mut Bits,
    sps: &Sps,
    pps: &Pps,
    sh: &mut SliceHeader,
) -> Result<(), Error> {
    let lsb_bits = usize::from(sps.log2_max_pic_order_cnt_lsb_minus4) + 4;
    sh.slice_pic_order_cnt_lsb = bits.u(lsb_bits, "slice_pic_order_cnt_lsb")? as u16;
    let sets = u32::from(sps.num_short_term_ref_pic_sets);
    sh.short_term_ref_pic_set_sps_flag =
        bits.u_in(1, "short_term_ref_pic_set_sps_flag", &[], 0..=sets.min(1))? as u8;
    if sh.short_term_ref_pic_set_sps_flag == 0 {
        sh.short_term_ref_pic_set = parse_st_ref_pic_set(
            bits,
            sets as usize,
            sets as usize,
            &sps.st_ref_pic_set,
            sps.max_dec_pic_buffering_minus1(),
        )?;
    } else {
        sh.short_term_ref_pic_set_idx =
            index_of(bits, sets, "short_term_ref_pic_set_idx", &[])? as u8;
    }

    if sps.long_term_ref_pics_present_flag != 0 {
        let candidates = u32::from(sps.num_long_term_ref_pics_sps);
        if candidates > 0 {
            sh.num_long_term_sps = bits.ue_in("num_long_term_sps", &[], 0..=candidates)? as u8;
        }
        let room = long_term_room(sps, pps, sh);
        sh.num_long_term_pics = bits.ue_in("num_long_term_pics", &[], 0..=room)? as u8;
        // delta_poc_msb_cycle_lt counts steps of MaxPicOrderCntLsb.
        let most_cycles = 1 << (32 - lsb_bits);
        for i in 0..usize::from(sh.num_long_term_sps) + usize::from(sh.num_long_term_pics) {
            let (mut idx, mut lsb, mut used) = (0, 0, 0);
            if i < usize::from(sh.num_long_term_sps) {
                idx = index_of(bits, candidates, "lt_idx_sps", &[i])?;
            } else {
                lsb = bits.u_subs(lsb_bits, "poc_lsb_lt", &[i])?;
                used = bits.flag_subs("used_by_curr_pic_lt_flag", &[i])?;
            }
            sh.lt_idx_sps.push(idx as u8);
            sh.poc_lsb_lt.push(lsb as u16);
            sh.used_by_curr_pic_lt_flag.push(used);
            let msb_present = bits.flag_subs("delta_poc_msb_present_flag", &[i])?;
            sh.delta_poc_msb_present_flag.push(msb_present);
            sh.delta_poc_msb_cycle_lt.push(match msb_present {
                0 => 0,
                _ => bits.ue_in("delta_poc_msb_cycle_lt", &[i], 0..=most_cycles)?,
            });
        }
    }
    if sps.sps_temporal_mvp_enabled_flag != 0 {
        sh.slice_temporal_mvp_enabled_flag = bits.flag("slice_temporal_mvp_enabled_flag")?;
    }
    Ok(())
}

/// The short-term set `CurrRpsIdx` names.
fn current_short_term_set<'a>(sps: &'a Sps, sh: &'a SliceHeader) -> &'a StRefPicSet {
    match sh.short_term_ref_pic_set_sps_flag {
        0 => &sh.short_term_ref_pic_set,
        _ => &sps.st_ref_pic_set[usize::from(sh.short_term_ref_pic_set_idx)],
    }
}

/// The most `num_long_term_pics` can be: what the short-term set and the
/// long-term pictures out of the SPS leave of the picture buffer.
fn long_term_room(sps: &Sps, pps: &Pps, sh: &SliceHeader) -> u32 {
    let sub_layer = sh.nal_unit_header.temporal_id().min(sps.sps_max_sub_layers_minus1);
    let buffer = sps.sps_max_dec_pic_buffering_minus1[usize::from(sub_layer)];
    let short_term = current_short_term_set(sps, sh);
    // TwoVersionsOfCurrDecPicFlag (7-40): the picture as it is before the
    // in-loop filters needs a place of its own when it refers to itself.
    let two_versions = pps.pps_curr_pic_ref_enabled_flag != 0
        && (sps.sample_adaptive_offset_enabled_flag != 0
            || pps.pps_deblocking_filter_disabled_flag == 0
            || pps.deblocking_filter_override_enabled_flag != 0);
    buffer.saturating_sub(
        u32::from(short_term.num_negative_pics)
            + u32::from(short_term.num_positive_pics)
            + u32::from(sh.num_long_term_sps)
            + u32::from(two_versions),
    )
}

/// `NumPicTotalCurr` (7-57): the pictures this one may refer to.
fn num_pic_total_curr(sps: &Sps, pps: &Pps, sh: &SliceHeader) -> u32 {
    let short_term = current_short_term_set(sps, sh);
    let mut count = short_term.used_by_curr_pic_s0.iter().filter(|&&used| used).count()
        + short_term.used_by_curr_pic_s1.iter().filter(|&&used| used).count();
    for i in 0..sh.lt_idx_sps.len() {
        // UsedByCurrPicLt.
        let used = if i < usize::from(sh.num_long_term_sps) {
            sps.used_by_curr_pic_lt_sps_flag[usize::from(sh.lt_idx_sps[i])]
        } else {
            sh.used_by_curr_pic_lt_flag[i]
        };
        count += usize::from(used);
    }
    count as u32 + u32::from(pps.pps_curr_pic_ref_enabled_flag)
}

/// The elements under `if( slice_type = = P | | slice_type = = B )`.
fn parse_inter_part(
    bits: &mut Bits,
    sps: &Sps,
    pps: &Pps,
    sh: &mut SliceHeader,
) -> Result<(), Error> {
    let is_b = sh.slice_type == SLICE_B;
    sh.num_ref_idx_l0_active_minus1 = pps.num_ref_idx_l0_default_active_minus1;
    sh.num_ref_idx_l1_active_minus1 = if is_b { pps.num_ref_idx_l1_default_active_minus1 } else { 0 };
    sh.num_ref_idx_active_override_flag = bits.flag("num_ref_idx_active_override_flag")?;
    if sh.num_ref_idx_active_override_flag != 0 {
        sh.num_ref_idx_l0_active_minus1 =
            bits.ue_in("num_ref_idx_l0_active_minus1", &[], 0..=14)? as u8;
        if is_b {
            sh.num_ref_idx_l1_active_minus1 =
                bits.ue_in("num_ref_idx_l1_active_minus1", &[], 0..=14)? as u8;
        }
    }
    let total = num_pic_total_curr(sps, pps, sh);
    if total == 0 {
        return Err(Error::Demux("H.265 P or B slice without a reference picture".into()));
    }
    let l0 = usize::from(sh.num_ref_idx_l0_active_minus1) + 1;
    let l1 = usize::from(sh.num_ref_idx_l1_active_minus1) + 1;
    if pps.lists_modification_present_flag != 0 && total > 1 {
        // ref_pic_lists_modification() (7.3.6.2).
        sh.ref_pic_list_modification_flag_l0 = bits.flag("ref_pic_list_modification_flag_l0")?;
        if sh.ref_pic_list_modification_flag_l0 != 0 {
            sh.list_entry_l0 = parse_list_entries(bits, "list_entry_l0", l0, total)?;
        }
        if is_b {
            sh.ref_pic_list_modification_flag_l1 =
                bits.flag("ref_pic_list_modification_flag_l1")?;
            if sh.ref_pic_list_modification_flag_l1 != 0 {
                sh.list_entry_l1 = parse_list_entries(bits, "list_entry_l1", l1, total)?;
            }
        }
    }
    if is_b {
        sh.mvd_l1_zero_flag = bits.flag("mvd_l1_zero_flag")?;
    }
    if pps.cabac_init_present_flag != 0 {
        sh.cabac_init_flag = bits.flag("cabac_init_flag")?;
    }
    if sh.slice_temporal_mvp_enabled_flag != 0 {
        if is_b {
            sh.collocated_from_l0_flag = bits.flag("collocated_from_l0_flag")?;
        }
        let last = match sh.collocated_from_l0_flag {
            0 => sh.num_ref_idx_l1_active_minus1,
            _ => sh.num_ref_idx_l0_active_minus1,
        };
        if last > 0 {
            sh.collocated_ref_idx =
                bits.ue_in("collocated_ref_idx", &[], 0..=u32::from(last))? as u8;
        }
    }
    if (pps.weighted_pred_flag != 0 && !is_b) || (pps.weighted_bipred_flag != 0 && is_b) {
        parse_pred_weight_table(bits, sps, pps, total, sh)?;
    }
    sh.five_minus_max_num_merge_cand =
        bits.ue_in("five_minus_max_num_merge_cand", &[], 0..=4)? as u8;
    sh.use_integer_mv_flag = match sps.motion_vector_resolution_control_idc {
        2 => bits.flag("use_integer_mv_flag")?,
        idc => idc,
    };
    Ok(())
}

fn parse_list_entries(
    bits: &mut Bits,
    name: &'static str,
    active: usize,
    num_pic_total_curr: u32,
) -> Result<Vec<u16>, Error> {
    (0..active)
        .map(|i| Ok(index_of(bits, num_pic_total_curr, name, &[i])? as u16))
        .collect()
}

/// The names `pred_weight_table()` gives the elements of one list.
struct WeightNames {
    luma_weight_flag: &'static str,
    chroma_weight_flag: &'static str,
    delta_luma_weight: &'static str,
    luma_offset: &'static str,
    delta_chroma_weight: &'static str,
    chroma_offset: &'static str,
}

const WEIGHTS_L0: WeightNames = WeightNames {
    luma_weight_flag: "luma_weight_l0_flag",
    chroma_weight_flag: "chroma_weight_l0_flag",
    delta_luma_weight: "delta_luma_weight_l0",
    luma_offset: "luma_offset_l0",
    delta_chroma_weight: "delta_chroma_weight_l0",
    chroma_offset: "chroma_offset_l0",
};

const WEIGHTS_L1: WeightNames = WeightNames {
    luma_weight_flag: "luma_weight_l1_flag",
    chroma_weight_flag: "chroma_weight_l1_flag",
    delta_luma_weight: "delta_luma_weight_l1",
    luma_offset: "luma_offset_l1",
    delta_chroma_weight: "delta_chroma_weight_l1",
    chroma_offset: "chroma_offset_l1",
};

/// What `pred_weight_table()` says about one list, by reference index. A
/// weight or offset that is not coded is 0.
struct ListWeights {
    luma_weight_flag: Vec<u8>,
    chroma_weight_flag: Vec<u8>,
    delta_luma_weight: Vec<i8>,
    luma_offset: Vec<i32>,
    delta_chroma_weight: Vec<[i8; 2]>,
    chroma_offset: Vec<[i32; 2]>,
}

/// `pred_weight_table()` (7.3.6.3).
fn parse_pred_weight_table(
    bits: &mut Bits,
    sps: &Sps,
    pps: &Pps,
    num_pic_total_curr: u32,
    sh: &mut SliceHeader,
) -> Result<(), Error> {
    let luma_denom = bits.ue_in("luma_log2_weight_denom", &[], 0..=7)?;
    sh.luma_log2_weight_denom = luma_denom as u8;
    if sps.chroma_array_type() != 0 {
        // ChromaLog2WeightDenom is within 0..=7 too.
        let luma_denom = luma_denom as i32;
        sh.delta_chroma_log2_weight_denom =
            bits.se_in("delta_chroma_log2_weight_denom", &[], -luma_denom..=7 - luma_denom)? as i8;
    }

    // There are no flags for the current picture itself. In the initial
    // lists of 8.3.4 it is the last of every NumPicTotalCurr pictures.
    let refers_to_itself = |entries: &[u16], active: usize, l0: bool| -> Vec<bool> {
        let last = num_pic_total_curr as usize - 1;
        (0..active)
            .map(|i| {
                let initial = entries.get(i).map_or(i % (last + 1), |&entry| entry.into());
                // Equation 8-9: list 0 ends in it when it would be cut off.
                let moved_up = l0 && entries.is_empty() && i + 1 == active && last + 1 > active;
                pps.pps_curr_pic_ref_enabled_flag != 0 && (initial == last || moved_up)
            })
            .collect()
    };
    let active = usize::from(sh.num_ref_idx_l0_active_minus1) + 1;
    let itself = refers_to_itself(&sh.list_entry_l0, active, true);
    let l0 = parse_list_weights(bits, sps, &itself, &WEIGHTS_L0)?;
    let mut flags = weight_flags(&l0);
    sh.luma_weight_l0_flag = l0.luma_weight_flag;
    sh.chroma_weight_l0_flag = l0.chroma_weight_flag;
    sh.delta_luma_weight_l0 = l0.delta_luma_weight;
    sh.luma_offset_l0 = l0.luma_offset;
    sh.delta_chroma_weight_l0 = l0.delta_chroma_weight;
    sh.chroma_offset_l0 = l0.chroma_offset;
    if sh.slice_type == SLICE_B {
        let active = usize::from(sh.num_ref_idx_l1_active_minus1) + 1;
        let itself = refers_to_itself(&sh.list_entry_l1, active, false);
        let l1 = parse_list_weights(bits, sps, &itself, &WEIGHTS_L1)?;
        flags += weight_flags(&l1);
        sh.luma_weight_l1_flag = l1.luma_weight_flag;
        sh.chroma_weight_l1_flag = l1.chroma_weight_flag;
        sh.delta_luma_weight_l1 = l1.delta_luma_weight;
        sh.luma_offset_l1 = l1.luma_offset;
        sh.delta_chroma_weight_l1 = l1.delta_chroma_weight;
        sh.chroma_offset_l1 = l1.chroma_offset;
    }
    if flags > 24 {
        return Err(Error::Demux(format!(
            "H.265 pred_weight_table() has weights for {flags} components, 24 are allowed"
        )));
    }
    Ok(())
}

/// `sumWeightL0Flags` or `sumWeightL1Flags` (7.4.7.3).
fn weight_flags(weights: &ListWeights) -> u32 {
    let sum = |flags: &[u8]| flags.iter().map(|&flag| u32::from(flag)).sum::<u32>();
    sum(&weights.luma_weight_flag) + 2 * sum(&weights.chroma_weight_flag)
}

/// The part of `pred_weight_table()` for one list. `itself` has an entry per
/// active reference index: whether it is the current picture.
fn parse_list_weights(
    bits: &mut Bits,
    sps: &Sps,
    itself: &[bool],
    names: &WeightNames,
) -> Result<ListWeights, Error> {
    let active = itself.len();
    let mut flags = |name: &str, coded: bool| -> Result<Vec<u8>, Error> {
        (0..active)
            .map(|i| if coded && !itself[i] { bits.flag_subs(name, &[i]) } else { Ok(0) })
            .collect()
    };
    let mut weights = ListWeights {
        luma_weight_flag: flags(names.luma_weight_flag, true)?,
        chroma_weight_flag: flags(names.chroma_weight_flag, sps.chroma_array_type() != 0)?,
        delta_luma_weight: vec![0; active],
        luma_offset: vec![0; active],
        delta_chroma_weight: vec![[0; 2]; active],
        chroma_offset: vec![[0; 2]; active],
    };
    // WpOffsetHalfRangeY and WpOffsetHalfRangeC (7-33, 7-34).
    let half_range = |bit_depth_minus8: u8| match sps.high_precision_offsets_enabled_flag {
        0 => 1 << 7,
        _ => 1 << (bit_depth_minus8 + 7),
    };
    let luma = half_range(sps.bit_depth_luma_minus8);
    let chroma = 4 * half_range(sps.bit_depth_chroma_minus8);
    for i in 0..active {
        if weights.luma_weight_flag[i] != 0 {
            weights.delta_luma_weight[i] =
                bits.se_in(names.delta_luma_weight, &[i], -128..=127)? as i8;
            weights.luma_offset[i] = bits.se_in(names.luma_offset, &[i], -luma..=luma - 1)?;
        }
        if weights.chroma_weight_flag[i] != 0 {
            for j in 0..2 {
                weights.delta_chroma_weight[i][j] =
                    bits.se_in(names.delta_chroma_weight, &[i, j], -128..=127)? as i8;
                weights.chroma_offset[i][j] =
                    bits.se_in(names.chroma_offset, &[i, j], -chroma..=chroma - 1)?;
            }
        }
    }
    Ok(weights)
}

/// The elements under `if( tiles_enabled_flag | |
/// entropy_coding_sync_enabled_flag )`.
fn parse_entry_points(
    bits: &mut Bits,
    sps: &Sps,
    pps: &Pps,
    sh: &mut SliceHeader,
) -> Result<(), Error> {
    let columns = u32::from(pps.num_tile_columns_minus1) + 1;
    let rows = match pps.entropy_coding_sync_enabled_flag {
        0 => u32::from(pps.num_tile_rows_minus1) + 1,
        _ => sps.pic_height_in_ctbs_y(),
    };
    let most = (columns * rows - 1).min(u32::from(u16::MAX));
    let count = bits.ue_in("num_entry_point_offsets", &[], 0..=most)?;
    sh.num_entry_point_offsets = count as u16;
    if count > 0 {
        sh.offset_len_minus1 = bits.ue_in("offset_len_minus1", &[], 0..=31)? as u8;
        let width = usize::from(sh.offset_len_minus1) + 1;
        for i in 0..count as usize {
            let offset = bits.u_subs(width, "entry_point_offset_minus1", &[i])?;
            sh.entry_point_offset_minus1.push(offset);
        }
    }
    Ok(())
}

impl SliceHeader {
    /// Fill in what a dependent slice segment does not code: the values of
    /// the independent slice segment before it in the same picture (the
    /// semantics of `dependent_slice_segment_flag`, 7.4.7.1). What every
    /// slice segment codes for itself stays.
    pub fn inherit_dependent(&mut self, independent: &SliceHeader) {
        let own = std::mem::replace(self, independent.clone());
        self.nal_unit_header = own.nal_unit_header;
        self.first_slice_segment_in_pic_flag = own.first_slice_segment_in_pic_flag;
        self.no_output_of_prior_pics_flag = own.no_output_of_prior_pics_flag;
        self.slice_pic_parameter_set_id = own.slice_pic_parameter_set_id;
        self.dependent_slice_segment_flag = own.dependent_slice_segment_flag;
        self.slice_segment_address = own.slice_segment_address;
        self.num_entry_point_offsets = own.num_entry_point_offsets;
        self.offset_len_minus1 = own.offset_len_minus1;
        self.entry_point_offset_minus1 = own.entry_point_offset_minus1;
        self.slice_segment_header_extension_length = own.slice_segment_header_extension_length;
        self.slice_segment_header_extension_data_byte =
            own.slice_segment_header_extension_data_byte;
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_bits::BitWriter;
    use super::*;

    /// 640x384 in coding tree blocks of 64x64 (10 by 6), 8 bits of order
    /// count, two short-term sets with one and two pictures to refer to.
    fn sps() -> Sps {
        let set = |delta_poc_s0: &[i32], used: &[bool]| StRefPicSet {
            num_negative_pics: delta_poc_s0.len() as u8,
            delta_poc_s0: delta_poc_s0.to_vec(),
            used_by_curr_pic_s0: used.to_vec(),
            ..StRefPicSet::default()
        };
        Sps {
            chroma_format_idc: 1,
            pic_width_in_luma_samples: 640,
            pic_height_in_luma_samples: 384,
            log2_max_pic_order_cnt_lsb_minus4: 4,
            sps_max_dec_pic_buffering_minus1: [5, 0, 0, 0, 0, 0, 0],
            log2_diff_max_min_luma_coding_block_size: 3,
            num_short_term_ref_pic_sets: 2,
            st_ref_pic_set: vec![set(&[-1, -2], &[true, false]), set(&[-1, -4], &[true, true])],
            ..Sps::default()
        }
    }

    fn sets(sps: Sps, pps: Pps) -> ParameterSets {
        let mut sets = ParameterSets::new();
        sets.sps[0] = Some(sps);
        sets.pps[0] = Some(pps);
        sets
    }

    /// The first slice segment of a trailing picture up to `slice_type`,
    /// then an order count of 77 and one of the sets of the SPS.
    fn slice(slice_type: u8, set: u32) -> BitWriter {
        let mut w = BitWriter::new();
        w.bit(1).ue(0).ue(slice_type.into()).u(8, 77).bit(1).bit(set);
        w
    }

    fn parse(w: &mut BitWriter, sets: &ParameterSets) -> Result<SliceHeader, Error> {
        parse_slice_header(&w.trailing().nal(1), sets, false).map(|(sh, _)| sh)
    }

    #[test]
    fn the_data_starts_behind_the_alignment() {
        // An IDR picture; the bytes that follow hold an emulation prevention
        // byte, which is not in what comes back.
        let mut w = BitWriter::new();
        w.bit(1).bit(0).ue(0).ue(SLICE_I.into()).se(3).trailing();
        let nal = [&w.nal(19)[..], &[0xab, 0, 0, 3, 1]].concat();
        let sets = sets(sps(), Pps::default());
        let (sh, _, bytes, start) = parse_slice_header_with_data(&nal, &sets, false).unwrap();
        assert_eq!((sh.slice_type, sh.slice_qp_delta, sh.pic_output_flag), (SLICE_I, 3, 1));
        assert_eq!(&bytes[start..], [0xab, 0, 0, 1]);
    }

    #[test]
    fn absent_elements_come_from_the_pps() {
        let pps = Pps {
            num_ref_idx_l0_default_active_minus1: 2,
            num_ref_idx_l1_default_active_minus1: 3,
            pps_beta_offset_div2: -3,
            pps_tc_offset_div2: 4,
            pps_loop_filter_across_slices_enabled_flag: 1,
            deblocking_filter_override_enabled_flag: 1,
            ..Pps::default()
        };
        let sets = sets(sps(), pps);
        let b = parse(slice(SLICE_B, 1).bit(0).bit(1).ue(2).se(0).bit(0).bit(0), &sets).unwrap();
        assert_eq!((b.num_ref_idx_l0_active_minus1, b.num_ref_idx_l1_active_minus1), (2, 3));
        assert_eq!((b.slice_beta_offset_div2, b.slice_tc_offset_div2), (-3, 4));
        assert_eq!((b.mvd_l1_zero_flag, b.collocated_from_l0_flag), (1, 1));
        assert_eq!(b.slice_loop_filter_across_slices_enabled_flag, 0);
        // Overridden, and with the filter off there is no flag for it.
        let mut w = slice(SLICE_P, 1);
        w.bit(1).ue(14).ue(2).se(0).bit(1).bit(1);
        let p = parse(&mut w, &sets).unwrap();
        assert_eq!((p.num_ref_idx_l0_active_minus1, p.num_ref_idx_l1_active_minus1), (14, 0));
        assert_eq!(p.slice_deblocking_filter_disabled_flag, 1);
        assert_eq!(p.slice_loop_filter_across_slices_enabled_flag, 1);
    }

    #[test]
    fn list_entries_have_the_bits_the_pictures_need() {
        let sets = sets(sps(), Pps { lists_modification_present_flag: 1, ..Pps::default() });
        // Set 0 has one picture to refer to: nothing to reorder.
        let p = parse(slice(SLICE_P, 0).bit(0).ue(0).se(0), &sets).unwrap();
        assert_eq!(p.ref_pic_list_modification_flag_l0, 0);
        // Set 1 has two, so entries of one bit.
        let mut w = slice(SLICE_B, 1);
        w.bit(1).ue(2).ue(0).bit(1).u(3, 0b110).bit(1).bit(1).bit(0).ue(0).se(0);
        let b = parse(&mut w, &sets).unwrap();
        assert_eq!((b.list_entry_l0, b.list_entry_l1), (vec![1, 1, 0], vec![1]));
    }

    #[test]
    fn a_slice_that_predicts_needs_a_picture() {
        let mut none = sps();
        none.st_ref_pic_set[0].used_by_curr_pic_s0 = vec![false, false];
        let sets = sets(none, Pps::default());
        assert!(parse(slice(SLICE_P, 0).bit(0).ue(0).se(0), &sets).is_err());
        assert!(parse(slice(SLICE_I, 0).se(0), &sets).is_ok());
    }

    #[test]
    fn long_term_pictures() {
        let sps = Sps {
            long_term_ref_pics_present_flag: 1,
            num_long_term_ref_pics_sps: 3,
            lt_ref_pic_poc_lsb_sps: vec![9, 8, 7],
            used_by_curr_pic_lt_sps_flag: vec![0, 0, 1],
            sps_temporal_mvp_enabled_flag: 1,
            ..sps()
        };
        let pps = Pps { lists_modification_present_flag: 1, ..Pps::default() };
        let sets = sets(sps, pps);
        let mut w = slice(SLICE_P, 0);
        // One of the SPS, two of its own.
        w.ue(1).ue(2).u(2, 2).bit(0).u(8, 200).bit(1).bit(1).ue(5).u(8, 1).bit(0).bit(0);
        // Three pictures to refer to, so entries of two bits.
        w.bit(1).bit(1).ue(1).bit(1).u(2, 2).u(2, 1).ue(1).ue(0).se(0);
        let sh = parse(&mut w, &sets).unwrap();
        assert_eq!((sh.num_long_term_sps, sh.num_long_term_pics), (1, 2));
        assert_eq!((sh.lt_idx_sps, sh.poc_lsb_lt), (vec![2, 0, 0], vec![0, 200, 1]));
        assert_eq!(sh.used_by_curr_pic_lt_flag, [0, 1, 0]);
        assert_eq!(sh.delta_poc_msb_present_flag, [0, 1, 0]);
        assert_eq!(sh.delta_poc_msb_cycle_lt, [0, 5, 0]);
        assert_eq!((sh.slice_temporal_mvp_enabled_flag, sh.list_entry_l0), (1, vec![2, 1]));
        assert_eq!(sh.collocated_ref_idx, 1);
        // The buffer has room for five pictures: two short-term ones and
        // three of these, not four. Nor is there a fourth in the SPS.
        let with = |of_sps: u32, own: u32| {
            let mut w = slice(SLICE_I, 0);
            w.ue(of_sps).ue(own);
            (0..of_sps).for_each(|_| {
                w.u(2, 0).bit(0);
            });
            (0..own).for_each(|_| {
                w.u(8, 0).bit(0).bit(0);
            });
            parse(w.bit(0).se(0), &sets).is_ok()
        };
        assert!(with(1, 2) && with(3, 0) && with(0, 3));
        assert!(!with(1, 3) && !with(4, 0));
    }

    #[test]
    fn weights_by_reference_index() {
        let sets = sets(sps(), Pps { weighted_bipred_flag: 1, ..Pps::default() });
        let mut w = slice(SLICE_B, 1);
        w.bit(1).ue(1).ue(0).bit(0);
        w.ue(5).se(-2);
        // List 0: luma for index 1, chroma for index 0.
        w.u(2, 0b01).u(2, 0b10).se(-128).se(-512).se(127).se(511).se(7).se(-128);
        // List 1: both.
        w.bit(1).bit(1).se(1).se(2).se(3).se(4).se(5).se(6);
        let sh = parse(w.ue(0).se(0), &sets).unwrap();
        assert_eq!((sh.luma_log2_weight_denom, sh.delta_chroma_log2_weight_denom), (5, -2));
        assert_eq!((sh.luma_weight_l0_flag, sh.chroma_weight_l0_flag), (vec![0, 1], vec![1, 0]));
        assert_eq!((sh.delta_luma_weight_l0, sh.luma_offset_l0), (vec![0, 7], vec![0, -128]));
        assert_eq!(sh.delta_chroma_weight_l0, [[-128, 127], [0, 0]]);
        assert_eq!(sh.chroma_offset_l0, [[-512, 511], [0, 0]]);
        assert_eq!((sh.delta_luma_weight_l1, sh.luma_offset_l1), (vec![1], vec![2]));
        assert_eq!((sh.delta_chroma_weight_l1, sh.chroma_offset_l1), (vec![[3, 5]], vec![[4, 6]]));
        // A P slice of the same PPS has no table.
        let p = parse(slice(SLICE_P, 1).bit(0).ue(0).se(0), &sets).unwrap();
        assert!(p.luma_weight_l0_flag.is_empty());
    }

    #[test]
    fn weights_out_of_range_are_refused() {
        let with = |high_precision: u8, denoms: (u32, i32), offset: i32, delta_offset: i32| {
            let sps = Sps {
                high_precision_offsets_enabled_flag: high_precision,
                bit_depth_luma_minus8: 2,
                bit_depth_chroma_minus8: 2,
                ..sps()
            };
            let sets = sets(sps, Pps { weighted_pred_flag: 1, ..Pps::default() });
            let mut w = slice(SLICE_P, 0);
            w.bit(0).ue(denoms.0).se(denoms.1).bit(1).bit(1);
            w.se(0).se(offset).se(0).se(delta_offset).se(0).se(0).ue(0).se(0);
            parse(&mut w, &sets).is_ok()
        };
        assert!(with(0, (7, -7), 127, 511) && with(0, (0, 7), -128, -512));
        assert!(!with(0, (8, 0), 0, 0) && !with(0, (7, 1), 0, 0) && !with(0, (3, -4), 0, 0));
        assert!(!with(0, (0, 0), 128, 0) && !with(0, (0, 0), 0, 512));
        assert!(with(1, (0, 0), 511, 2047) && with(1, (0, 0), -512, -2048));
        assert!(!with(1, (0, 0), 512, 0) && !with(1, (0, 0), 0, -2049));
    }

    #[test]
    fn no_more_than_24_components_have_weights() {
        let sets = sets(sps(), Pps { weighted_pred_flag: 1, ..Pps::default() });
        let with = |luma: u32, chroma: u32| {
            let mut w = slice(SLICE_P, 1);
            w.bit(1).ue(14).ue(0).se(0);
            (0..15).for_each(|i| {
                w.bit(u32::from(i < luma));
            });
            (0..15).for_each(|i| {
                w.bit(u32::from(i < chroma));
            });
            (0..2 * luma + 4 * chroma).for_each(|_| {
                w.se(0);
            });
            parse(w.ue(0).se(0), &sets).is_ok()
        };
        assert!(with(15, 4) && with(4, 10) && with(0, 12));
        assert!(!with(15, 5) && !with(0, 13));
    }

    #[test]
    fn a_picture_has_no_weights_for_itself() {
        let sps = Sps { sps_curr_pic_ref_enabled_flag: 1, ..sps() };
        let pps = Pps {
            weighted_pred_flag: 1,
            pps_curr_pic_ref_enabled_flag: 1,
            lists_modification_present_flag: 1,
            ..Pps::default()
        };
        let sets = sets(sps, pps);
        // Set 1 has two pictures, and the current one is the third.
        let flags = |active: u32, entries: Option<&[u32]>, flags: usize| {
            let mut w = slice(SLICE_P, 1);
            w.bit(1).ue(active - 1).bit(entries.is_some().into());
            entries.into_iter().flatten().for_each(|&entry| {
                w.u(2, entry);
            });
            w.ue(0).se(0).u(flags, (1 << flags) - 1).u(flags, 0);
            (0..flags).for_each(|_| {
                w.se(1).se(1);
            });
            parse(w.ue(0).se(0), &sets).unwrap().luma_weight_l0_flag
        };
        // 0 1 itself 0 1 itself 0.
        assert_eq!(flags(7, None, 5), [1, 1, 0, 1, 1, 0, 1]);
        // It takes the last place when it would not be in the list.
        assert_eq!(flags(2, None, 1), [1, 0]);
        assert_eq!(flags(3, Some(&[2, 0, 2]), 1), [0, 1, 0]);
    }

    #[test]
    fn quantization_offsets_add_up() {
        let pps = Pps {
            init_qp_minus26: 10,
            pps_cb_qp_offset: 5,
            pps_cr_qp_offset: -5,
            pps_slice_chroma_qp_offsets_present_flag: 1,
            pps_slice_act_qp_offsets_present_flag: 1,
            pps_act_y_qp_offset_plus5: 7,
            pps_act_cb_qp_offset_plus5: 0,
            pps_act_cr_qp_offset_plus3: 3,
            chroma_qp_offset_list_enabled_flag: 1,
            ..Pps::default()
        };
        let sets = sets(Sps { bit_depth_luma_minus8: 1, ..sps() }, pps);
        let with = |values: [i32; 6]| {
            let mut w = slice(SLICE_I, 0);
            values.iter().for_each(|&value| {
                w.se(value);
            });
            parse(w.bit(1), &sets)
        };
        let sh = with([15, 7, -7, 10, -7, 12]).unwrap();
        assert_eq!((sh.slice_qp_delta, sh.slice_cb_qp_offset, sh.slice_cr_qp_offset), (15, 7, -7));
        assert_eq!((sh.slice_act_y_qp_offset, sh.slice_act_cb_qp_offset), (10, -7));
        assert_eq!((sh.slice_act_cr_qp_offset, sh.cu_chroma_qp_offset_enabled_flag), (12, 1));
        assert!(with([-42, -12, 12, -12, 12, -12]).is_ok());
        for (place, value) in
            [(0, 16), (0, -43), (1, 8), (1, -13), (2, -8), (3, 11), (4, -8), (4, 13), (5, 13)]
        {
            let mut values = [0; 6];
            values[place] = value;
            assert!(with(values).is_err(), "{value} at {place}");
        }
    }

    #[test]
    fn entry_points_and_extension() {
        let entries = |pps: Pps, count: u32| {
            let pps = Pps { slice_segment_header_extension_present_flag: 1, ..pps };
            let mut w = slice(SLICE_I, 0);
            w.se(0).ue(count);
            if count > 0 {
                w.ue(31);
                (0..count).for_each(|i| {
                    w.u(32, u32::MAX - i);
                });
            }
            parse(w.ue(2).u(8, 5).u(8, 6), &sets(sps(), pps))
        };
        let tiles = Pps {
            tiles_enabled_flag: 1,
            num_tile_columns_minus1: 3,
            num_tile_rows_minus1: 1,
            ..Pps::default()
        };
        let sync = Pps { entropy_coding_sync_enabled_flag: 1, ..Pps::default() };
        let both = Pps { entropy_coding_sync_enabled_flag: 1, ..tiles.clone() };
        // 4x2 tiles, 6 rows, and 6 rows in each of 4 columns.
        for (pps, most) in [(tiles, 7), (sync, 5), (both, 23)] {
            let sh = entries(pps.clone(), most).unwrap();
            assert_eq!(sh.entry_point_offset_minus1.len(), most as usize);
            assert_eq!(sh.entry_point_offset_minus1[1], u32::MAX - 1);
            assert_eq!(sh.slice_segment_header_extension_data_byte, [5, 6]);
            assert!(entries(pps.clone(), 0).unwrap().entry_point_offset_minus1.is_empty());
            assert!(entries(pps, most + 1).is_err());
        }
    }

    #[test]
    fn a_dependent_segment_has_the_values_of_the_slice() {
        let pps = Pps {
            dependent_slice_segments_enabled_flag: 1,
            entropy_coding_sync_enabled_flag: 1,
            ..Pps::default()
        };
        let sets = sets(sps(), pps);
        // Six bits for 60 coding tree blocks.
        let mut w = BitWriter::new();
        w.bit(0).ue(0).bit(0).u(6, 20).ue(SLICE_P.into()).u(8, 7).bit(1).bit(1).bit(0).ue(3).se(-9);
        let slice = parse(w.ue(1).ue(7).u(8, 99), &sets).unwrap();
        assert_eq!((slice.slice_segment_address, slice.slice_addr), (20, 20));
        let mut w = BitWriter::new();
        let mut segment = parse(w.bit(0).ue(0).bit(1).u(6, 59).ue(0), &sets).unwrap();
        assert_eq!(segment.dependent_slice_segment_flag, 1);
        segment.inherit_dependent(&slice);
        assert_eq!((segment.slice_segment_address, segment.slice_addr), (59, 20));
        assert_eq!((segment.slice_type, segment.slice_qp_delta), (SLICE_P, -9));
        assert_eq!((segment.short_term_ref_pic_set_idx, segment.slice_pic_order_cnt_lsb), (1, 7));
        assert_eq!(segment.five_minus_max_num_merge_cand, 3);
        assert_eq!(segment.dependent_slice_segment_flag, 1);
        assert!(segment.entry_point_offset_minus1.is_empty());
        // Address 60 is outside the picture.
        let mut w = BitWriter::new();
        assert!(parse(w.bit(0).ue(0).bit(1).u(6, 60).ue(0), &sets).is_err());
    }

    #[test]
    fn missing_sets_are_named() {
        let mut sets = sets(sps(), Pps::default());
        let mut w = BitWriter::new();
        let error = parse(w.bit(1).ue(63).ue(2), &sets).unwrap_err().to_string();
        assert!(error.contains("PPS id 63 not available"), "{error}");
        sets.sps[0] = None;
        let error = parse(slice(SLICE_I, 0).se(0), &sets).unwrap_err().to_string();
        assert!(error.contains("SPS id 0 not available"), "{error}");
    }
}
