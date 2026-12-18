//! H.265 slice segment header parsing.
//!
//! The syntax follows ffmpeg's `cbs_h265_syntax_template.c` up to and
//! including `byte_alignment()`. The active SPS and PPS are found by id in
//! the [`ParameterSets`] passed in.

use super::bits::{Bits, Field};
use super::nal::{is_idr, NalHeader};
use super::params::{
    parse_nal_header, parse_st_ref_pic_set, ParameterSets, Sps, StRefPicSet,
    MAX_DPB_SIZE, MAX_ENTRY_POINT_OFFSETS,
};
use crate::Error;

/// `HEVC_SLICE_B` is 0, `HEVC_SLICE_P` is 1, `HEVC_SLICE_I` is 2.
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
    /// The slice address (first CTB of the independent slice segment) used
    /// for slice identity; a dependent segment inherits it.
    pub slice_addr: u32,
    pub slice_reserved_flag: Vec<u8>,
    pub slice_type: u8,
    pub pic_output_flag: u8,
    pub colour_plane_id: u8,
    pub slice_pic_order_cnt_lsb: u16,
    pub short_term_ref_pic_set_sps_flag: u8,
    pub short_term_ref_pic_set: StRefPicSet,
    pub short_term_ref_pic_set_idx: u8,
    pub num_long_term_sps: u8,
    pub num_long_term_pics: u8,
    pub lt_idx_sps: Vec<u8>,
    pub poc_lsb_lt: Vec<u16>,
    pub used_by_curr_pic_lt_flag: Vec<u8>,
    pub delta_poc_msb_present_flag: Vec<u8>,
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
    pub luma_weight_l0_flag: Vec<u8>,
    pub chroma_weight_l0_flag: Vec<u8>,
    pub delta_luma_weight_l0: Vec<i8>,
    pub luma_offset_l0: Vec<i32>,
    pub delta_chroma_weight_l0: Vec<[i8; 2]>,
    pub chroma_offset_l0: Vec<[i32; 2]>,
    pub luma_weight_l1_flag: Vec<u8>,
    pub chroma_weight_l1_flag: Vec<u8>,
    pub delta_luma_weight_l1: Vec<i8>,
    pub luma_offset_l1: Vec<i32>,
    pub delta_chroma_weight_l1: Vec<[i8; 2]>,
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
    pub entry_point_offset_minus1: Vec<u32>,
    pub slice_segment_header_extension_length: u16,
    pub slice_segment_header_extension_data_byte: Vec<u8>,
}

fn u_range(
    bits: &mut Bits,
    width: usize,
    name: &str,
    subs: &[usize],
    min: u32,
    max: u32,
) -> Result<u32, Error> {
    let value = bits.u_subs(width, name, subs)?;
    if value < min || value > max {
        return Err(Error::Demux(format!(
            "{name} out of range: {value}, expected {min}..={max}"
        )));
    }
    Ok(value)
}

fn ue_range(
    bits: &mut Bits,
    name: &str,
    subs: &[usize],
    min: u32,
    max: u32,
) -> Result<u32, Error> {
    let value = bits.ue_subs(name, subs)?;
    if value < min || value > max {
        return Err(Error::Demux(format!(
            "{name} out of range: {value}, expected {min}..={max}"
        )));
    }
    Ok(value)
}

fn se_range(
    bits: &mut Bits,
    name: &str,
    subs: &[usize],
    min: i32,
    max: i32,
) -> Result<i32, Error> {
    let value = bits.se_subs(name, subs)?;
    if value < min || value > max {
        return Err(Error::Demux(format!(
            "{name} out of range: {value}, expected {min}..={max}"
        )));
    }
    Ok(value)
}

fn bit_size(value: u32) -> usize {
    if value == 0 {
        1
    } else {
        (u32::BITS - value.leading_zeros()) as usize
    }
}

fn parse_pred_weight_table(
    bits: &mut Bits,
    header: &mut SliceHeader,
    sps: &Sps,
) -> Result<(), Error> {
    let chroma = sps.separate_colour_plane_flag == 0 && sps.chroma_format_idc != 0;
    header.luma_log2_weight_denom =
        ue_range(bits, "luma_log2_weight_denom", &[], 0, 7)? as u8;
    if chroma {
        header.delta_chroma_log2_weight_denom =
            se_range(bits, "delta_chroma_log2_weight_denom", &[], -7, 7)? as i8;
    } else {
        header.delta_chroma_log2_weight_denom = 0;
    }

    let l0 = usize::from(header.num_ref_idx_l0_active_minus1) + 1;
    header.luma_weight_l0_flag = vec![0; l0];
    header.chroma_weight_l0_flag = vec![0; l0];
    for i in 0..l0 {
        header.luma_weight_l0_flag[i] =
            bits.flag_subs("luma_weight_l0_flag", &[i])?;
    }
    if chroma {
        for i in 0..l0 {
            header.chroma_weight_l0_flag[i] =
                bits.flag_subs("chroma_weight_l0_flag", &[i])?;
        }
    }

    let luma_bd = i32::from(sps.bit_depth_luma_minus8) + 8;
    let chroma_bd = i32::from(sps.bit_depth_chroma_minus8) + 8;
    let luma_range = 1i32 << (luma_bd - 1);
    let chroma_range = 4i32 << (chroma_bd - 1);
    header.delta_luma_weight_l0 = vec![0; l0];
    header.luma_offset_l0 = vec![0; l0];
    header.delta_chroma_weight_l0 = vec![[0; 2]; l0];
    header.chroma_offset_l0 = vec![[0; 2]; l0];
    for i in 0..l0 {
        if header.luma_weight_l0_flag[i] != 0 {
            header.delta_luma_weight_l0[i] =
                se_range(bits, "delta_luma_weight_l0", &[i], -128, 127)? as i8;
            header.luma_offset_l0[i] = se_range(
                bits,
                "luma_offset_l0",
                &[i],
                -luma_range,
                luma_range - 1,
            )?;
        }
        if header.chroma_weight_l0_flag[i] != 0 {
            for j in 0..2 {
                header.delta_chroma_weight_l0[i][j] = se_range(
                    bits,
                    "delta_chroma_weight_l0",
                    &[i, j],
                    -128,
                    127,
                )? as i8;
                header.chroma_offset_l0[i][j] = se_range(
                    bits,
                    "chroma_offset_l0",
                    &[i, j],
                    -chroma_range,
                    chroma_range - 1,
                )?;
            }
        }
    }

    if header.slice_type == SLICE_B {
        let l1 = usize::from(header.num_ref_idx_l1_active_minus1) + 1;
        header.luma_weight_l1_flag = vec![0; l1];
        header.chroma_weight_l1_flag = vec![0; l1];
        for i in 0..l1 {
            header.luma_weight_l1_flag[i] =
                bits.flag_subs("luma_weight_l1_flag", &[i])?;
        }
        if chroma {
            for i in 0..l1 {
                header.chroma_weight_l1_flag[i] =
                    bits.flag_subs("chroma_weight_l1_flag", &[i])?;
            }
        }
        header.delta_luma_weight_l1 = vec![0; l1];
        header.luma_offset_l1 = vec![0; l1];
        header.delta_chroma_weight_l1 = vec![[0; 2]; l1];
        header.chroma_offset_l1 = vec![[0; 2]; l1];
        for i in 0..l1 {
            if header.luma_weight_l1_flag[i] != 0 {
                header.delta_luma_weight_l1[i] =
                    se_range(bits, "delta_luma_weight_l1", &[i], -128, 127)? as i8;
                header.luma_offset_l1[i] = se_range(
                    bits,
                    "luma_offset_l1",
                    &[i],
                    -luma_range,
                    luma_range - 1,
                )?;
            }
            if header.chroma_weight_l1_flag[i] != 0 {
                for j in 0..2 {
                    header.delta_chroma_weight_l1[i][j] = se_range(
                        bits,
                        "delta_chroma_weight_l1",
                        &[i, j],
                        -128,
                        127,
                    )? as i8;
                    header.chroma_offset_l1[i][j] = se_range(
                        bits,
                        "chroma_offset_l1",
                        &[i, j],
                        -chroma_range,
                        chroma_range - 1,
                    )?;
                }
            }
        }
    }
    Ok(())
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

/// Parse one slice segment header and return the slice data with it.
///
/// The last two values are the RBSP bytes and the byte offset of the slice
/// data after the header's `byte_alignment()`, so the caller can hand the
/// emulation-prevention-free slice data to the arithmetic decoder.
pub fn parse_slice_header_with_data(
    nal: &[u8],
    sets: &ParameterSets,
    trace: bool,
) -> Result<(SliceHeader, Vec<Field>, Vec<u8>, usize), Error> {
    let mut bits = Bits::new(nal, trace);
    let header_nal = parse_nal_header(&mut bits, None)?;
    let mut header = SliceHeader {
        nal_unit_header: header_nal,
        ..SliceHeader::default()
    };

    header.first_slice_segment_in_pic_flag =
        bits.flag("first_slice_segment_in_pic_flag")?;
    if (16..=23).contains(&header_nal.nal_unit_type) {
        header.no_output_of_prior_pics_flag =
            bits.flag("no_output_of_prior_pics_flag")?;
    }
    header.slice_pic_parameter_set_id =
        ue_range(&mut bits, "slice_pic_parameter_set_id", &[], 0, 63)? as u8;
    let pps = sets
        .pps
        .get(usize::from(header.slice_pic_parameter_set_id))
        .and_then(|p| p.as_ref())
        .ok_or_else(|| {
            Error::Demux(format!(
                "PPS id {} not available",
                header.slice_pic_parameter_set_id
            ))
        })?;
    let sps = sets
        .sps
        .get(usize::from(pps.pps_seq_parameter_set_id))
        .and_then(|s| s.as_ref())
        .ok_or_else(|| {
            Error::Demux(format!(
                "SPS id {} not available",
                pps.pps_seq_parameter_set_id
            ))
        })?;

    let min_cb_log2 = sps.min_cb_log2_size_y();
    let ctb_log2 = min_cb_log2 + u32::from(sps.log2_diff_max_min_luma_coding_block_size);
    let ctb_size = 1u32 << ctb_log2;
    let pic_width_in_ctbs_y =
        u32::from(sps.pic_width_in_luma_samples).div_ceil(ctb_size);
    let pic_height_in_ctbs_y =
        u32::from(sps.pic_height_in_luma_samples).div_ceil(ctb_size);
    let pic_size_in_ctbs_y = u64::from(pic_width_in_ctbs_y) * u64::from(pic_height_in_ctbs_y);

    if header.first_slice_segment_in_pic_flag == 0 {
        let address_size = bit_size((pic_size_in_ctbs_y - 1).min(u64::from(u32::MAX)) as u32);
        if pps.dependent_slice_segments_enabled_flag != 0 {
            header.dependent_slice_segment_flag =
                bits.flag("dependent_slice_segment_flag")?;
        } else {
            header.dependent_slice_segment_flag = 0;
        }
        header.slice_segment_address = u_range(
            &mut bits,
            address_size,
            "slice_segment_address",
            &[],
            0,
            u32::try_from(pic_size_in_ctbs_y - 1).map_err(|_| {
                Error::Demux("picture has too many CTBs for slice_segment_address".into())
            })?,
        )?;
    } else {
        header.dependent_slice_segment_flag = 0;
        header.slice_segment_address = 0;
    }
    header.slice_addr = header.slice_segment_address;

    if header.dependent_slice_segment_flag == 0 {
        for i in 0..usize::from(pps.num_extra_slice_header_bits) {
            header
                .slice_reserved_flag
                .push(bits.flag_subs("slice_reserved_flag", &[i])?);
        }
        header.slice_type =
            ue_range(&mut bits, "slice_type", &[], 0, 2)? as u8;
        if pps.output_flag_present_flag != 0 {
            header.pic_output_flag = bits.flag("pic_output_flag")?;
        } else {
            header.pic_output_flag = 1;
        }
        if sps.separate_colour_plane_flag != 0 {
            header.colour_plane_id =
                u_range(&mut bits, 2, "colour_plane_id", &[], 0, 2)? as u8;
        }

        let lsb_bits = u32::from(sps.log2_max_pic_order_cnt_lsb_minus4) + 4;
        let mut num_pic_total_curr = 0u32;
        if !is_idr(header_nal.nal_unit_type) {
            header.slice_pic_order_cnt_lsb =
                u_range(&mut bits, lsb_bits as usize, "slice_pic_order_cnt_lsb", &[], 0, u32::MAX)?
                    as u16;

            header.short_term_ref_pic_set_sps_flag =
                bits.flag("short_term_ref_pic_set_sps_flag")?;
            let rps: StRefPicSet = if header.short_term_ref_pic_set_sps_flag == 0 {
                let set = parse_st_ref_pic_set(
                    &mut bits,
                    usize::from(sps.num_short_term_ref_pic_sets),
                    usize::from(sps.num_short_term_ref_pic_sets),
                    &sps.st_ref_pic_set,
                    sps.max_dec_pic_buffering_minus1(),
                )?;
                header.short_term_ref_pic_set = set.clone();
                set
            } else if sps.num_short_term_ref_pic_sets > 1 {
                let idx_bits = bit_size(u32::from(sps.num_short_term_ref_pic_sets) - 1);
                header.short_term_ref_pic_set_idx = u_range(
                    &mut bits,
                    idx_bits,
                    "short_term_ref_pic_set_idx",
                    &[],
                    0,
                    u32::from(sps.num_short_term_ref_pic_sets) - 1,
                )? as u8;
                sps.st_ref_pic_set
                    .get(usize::from(header.short_term_ref_pic_set_idx))
                    .cloned()
                    .ok_or_else(|| Error::Demux("short_term_ref_pic_set_idx out of range".into()))?
            } else {
                header.short_term_ref_pic_set_idx = 0;
                sps.st_ref_pic_set.first().cloned().unwrap_or_default()
            };

            let mut dpb_slots_remaining = MAX_DPB_SIZE as i32
                - 1
                - i32::from(rps.num_negative_pics)
                - i32::from(rps.num_positive_pics);
            if pps.pps_curr_pic_ref_enabled_flag != 0
                && (sps.sample_adaptive_offset_enabled_flag != 0
                    || pps.pps_deblocking_filter_disabled_flag == 0
                    || pps.deblocking_filter_override_enabled_flag != 0)
            {
                if dpb_slots_remaining == 0 {
                    return Err(Error::Demux(
                        "short-term ref pic set has too many pictures for current picture reference"
                            .into(),
                    ));
                }
                dpb_slots_remaining -= 1;
            }

            for used in &rps.used_by_curr_pic_s0 {
                if *used {
                    num_pic_total_curr += 1;
                }
            }
            for used in &rps.used_by_curr_pic_s1 {
                if *used {
                    num_pic_total_curr += 1;
                }
            }

            if sps.long_term_ref_pics_present_flag != 0 {
                let idx_size;
                if sps.num_long_term_ref_pics_sps > 0 {
                    let max = u32::from(sps.num_long_term_ref_pics_sps)
                        .min(dpb_slots_remaining.max(0) as u32);
                    header.num_long_term_sps =
                        ue_range(&mut bits, "num_long_term_sps", &[], 0, max)? as u8;
                    idx_size = if sps.num_long_term_ref_pics_sps > 1 {
                        bit_size(u32::from(sps.num_long_term_ref_pics_sps) - 1)
                    } else {
                        0
                    };
                    dpb_slots_remaining -= i32::from(header.num_long_term_sps);
                } else {
                    header.num_long_term_sps = 0;
                    idx_size = 0;
                }
                if dpb_slots_remaining < 0 {
                    return Err(Error::Demux(
                        "long-term reference pictures exceed DPB slots".into(),
                    ));
                }
                header.num_long_term_pics = ue_range(
                    &mut bits,
                    "num_long_term_pics",
                    &[],
                    0,
                    dpb_slots_remaining as u32,
                )? as u8;
                let total = usize::from(header.num_long_term_sps)
                    + usize::from(header.num_long_term_pics);
                if total > super::params::MAX_REFS {
                    return Err(Error::Demux(
                        "too many long-term reference pictures".into(),
                    ));
                }
                header.lt_idx_sps = vec![0; total];
                header.poc_lsb_lt = vec![0; total];
                header.used_by_curr_pic_lt_flag = vec![0; total];
                header.delta_poc_msb_present_flag = vec![0; total];
                header.delta_poc_msb_cycle_lt = vec![0; total];
                for i in 0..total {
                    if i < usize::from(header.num_long_term_sps) {
                        if sps.num_long_term_ref_pics_sps > 1 {
                            header.lt_idx_sps[i] = u_range(
                                &mut bits,
                                idx_size,
                                "lt_idx_sps",
                                &[i],
                                0,
                                u32::from(sps.num_long_term_ref_pics_sps) - 1,
                            )? as u8;
                        }
                        let idx = usize::from(header.lt_idx_sps[i]);
                        if sps
                            .used_by_curr_pic_lt_sps_flag
                            .get(idx)
                            .copied()
                            .unwrap_or(0)
                            != 0
                        {
                            num_pic_total_curr += 1;
                        }
                    } else {
                        header.poc_lsb_lt[i] = u_range(
                            &mut bits,
                            lsb_bits as usize,
                            "poc_lsb_lt",
                            &[i],
                            0,
                            u32::MAX,
                        )? as u16;
                        header.used_by_curr_pic_lt_flag[i] =
                            bits.flag_subs("used_by_curr_pic_lt_flag", &[i])?;
                        if header.used_by_curr_pic_lt_flag[i] != 0 {
                            num_pic_total_curr += 1;
                        }
                    }
                    header.delta_poc_msb_present_flag[i] =
                        bits.flag_subs("delta_poc_msb_present_flag", &[i])?;
                    if header.delta_poc_msb_present_flag[i] != 0 {
                        header.delta_poc_msb_cycle_lt[i] = ue_range(
                            &mut bits,
                            "delta_poc_msb_cycle_lt",
                            &[i],
                            0,
                            u32::MAX - 1,
                        )?;
                    }
                }
            }

            if sps.sps_temporal_mvp_enabled_flag != 0 {
                header.slice_temporal_mvp_enabled_flag =
                    bits.flag("slice_temporal_mvp_enabled_flag")?;
            } else {
                header.slice_temporal_mvp_enabled_flag = 0;
            }
            if pps.pps_curr_pic_ref_enabled_flag != 0 {
                num_pic_total_curr += 1;
            }
        }

        if sps.sample_adaptive_offset_enabled_flag != 0 {
                header.slice_sao_luma_flag = bits.flag("slice_sao_luma_flag")?;
                if sps.separate_colour_plane_flag == 0 && sps.chroma_format_idc != 0 {
                    header.slice_sao_chroma_flag =
                        bits.flag("slice_sao_chroma_flag")?;
                } else {
                    header.slice_sao_chroma_flag = 0;
                }
            } else {
                header.slice_sao_luma_flag = 0;
                header.slice_sao_chroma_flag = 0;
            }

            if header.slice_type == SLICE_P || header.slice_type == SLICE_B {
                header.num_ref_idx_active_override_flag =
                    bits.flag("num_ref_idx_active_override_flag")?;
                if header.num_ref_idx_active_override_flag != 0 {
                    header.num_ref_idx_l0_active_minus1 =
                        ue_range(&mut bits, "num_ref_idx_l0_active_minus1", &[], 0, 14)?
                            as u8;
                    if header.slice_type == SLICE_B {
                        header.num_ref_idx_l1_active_minus1 = ue_range(
                            &mut bits,
                            "num_ref_idx_l1_active_minus1",
                            &[],
                            0,
                            14,
                        )? as u8;
                    } else {
                        header.num_ref_idx_l1_active_minus1 =
                            pps.num_ref_idx_l1_default_active_minus1;
                    }
                } else {
                    header.num_ref_idx_l0_active_minus1 =
                        pps.num_ref_idx_l0_default_active_minus1;
                    header.num_ref_idx_l1_active_minus1 =
                        pps.num_ref_idx_l1_default_active_minus1;
                }

                if pps.lists_modification_present_flag != 0 && num_pic_total_curr > 1 {
                    let entry_size = bit_size(num_pic_total_curr - 1);
                    header.ref_pic_list_modification_flag_l0 =
                        bits.flag("ref_pic_list_modification_flag_l0")?;
                    if header.ref_pic_list_modification_flag_l0 != 0 {
                        let count =
                            usize::from(header.num_ref_idx_l0_active_minus1) + 1;
                        header.list_entry_l0 = Vec::with_capacity(count);
                        for i in 0..count {
                            header.list_entry_l0.push(u_range(
                                &mut bits,
                                entry_size,
                                "list_entry_l0",
                                &[i],
                                0,
                                num_pic_total_curr - 1,
                            )? as u16);
                        }
                    }
                    if header.slice_type == SLICE_B {
                        header.ref_pic_list_modification_flag_l1 =
                            bits.flag("ref_pic_list_modification_flag_l1")?;
                        if header.ref_pic_list_modification_flag_l1 != 0 {
                            let count =
                                usize::from(header.num_ref_idx_l1_active_minus1) + 1;
                            header.list_entry_l1 = Vec::with_capacity(count);
                            for i in 0..count {
                                header.list_entry_l1.push(u_range(
                                    &mut bits,
                                    entry_size,
                                    "list_entry_l1",
                                    &[i],
                                    0,
                                    num_pic_total_curr - 1,
                                )? as u16);
                            }
                        }
                    }
                }

                if header.slice_type == SLICE_B {
                    header.mvd_l1_zero_flag = bits.flag("mvd_l1_zero_flag")?;
                }
                if pps.cabac_init_present_flag != 0 {
                    header.cabac_init_flag = bits.flag("cabac_init_flag")?;
                } else {
                    header.cabac_init_flag = 0;
                }
                if header.slice_temporal_mvp_enabled_flag != 0 {
                    if header.slice_type == SLICE_B {
                        header.collocated_from_l0_flag =
                            bits.flag("collocated_from_l0_flag")?;
                    } else {
                        header.collocated_from_l0_flag = 1;
                    }
                    if header.collocated_from_l0_flag != 0 {
                        if header.num_ref_idx_l0_active_minus1 > 0 {
                            header.collocated_ref_idx = ue_range(
                                &mut bits,
                                "collocated_ref_idx",
                                &[],
                                0,
                                u32::from(header.num_ref_idx_l0_active_minus1),
                            )? as u8;
                        } else {
                            header.collocated_ref_idx = 0;
                        }
                    } else if header.num_ref_idx_l1_active_minus1 > 0 {
                        header.collocated_ref_idx = ue_range(
                            &mut bits,
                            "collocated_ref_idx",
                            &[],
                            0,
                            u32::from(header.num_ref_idx_l1_active_minus1),
                        )? as u8;
                    } else {
                        header.collocated_ref_idx = 0;
                    }
                }

                if (pps.weighted_pred_flag != 0 && header.slice_type == SLICE_P)
                    || (pps.weighted_bipred_flag != 0 && header.slice_type == SLICE_B)
                {
                    parse_pred_weight_table(&mut bits, &mut header, sps)?;
                }

                header.five_minus_max_num_merge_cand =
                    ue_range(&mut bits, "five_minus_max_num_merge_cand", &[], 0, 4)?
                        as u8;
                if sps.motion_vector_resolution_control_idc == 2 {
                    header.use_integer_mv_flag = bits.flag("use_integer_mv_flag")?;
                } else {
                    header.use_integer_mv_flag = sps.motion_vector_resolution_control_idc;
                }
            }

        let min_qp = -(6 * i32::from(sps.bit_depth_luma_minus8)
            + (i32::from(pps.init_qp_minus26) + 26));
        let max_qp = 51 - (i32::from(pps.init_qp_minus26) + 26);
        header.slice_qp_delta =
            se_range(&mut bits, "slice_qp_delta", &[], min_qp, max_qp)? as i8;
        if pps.pps_slice_chroma_qp_offsets_present_flag != 0 {
            header.slice_cb_qp_offset =
                se_range(&mut bits, "slice_cb_qp_offset", &[], -12, 12)? as i8;
            header.slice_cr_qp_offset =
                se_range(&mut bits, "slice_cr_qp_offset", &[], -12, 12)? as i8;
        } else {
            header.slice_cb_qp_offset = 0;
            header.slice_cr_qp_offset = 0;
        }
        if pps.pps_slice_act_qp_offsets_present_flag != 0 {
            header.slice_act_y_qp_offset = se_range(
                &mut bits,
                "slice_act_y_qp_offset",
                &[],
                -12 - (i32::from(pps.pps_act_y_qp_offset_plus5) - 5),
                12 - (i32::from(pps.pps_act_y_qp_offset_plus5) - 5),
            )? as i8;
            header.slice_act_cb_qp_offset = se_range(
                &mut bits,
                "slice_act_cb_qp_offset",
                &[],
                -12 - (i32::from(pps.pps_act_cb_qp_offset_plus5) - 5),
                12 - (i32::from(pps.pps_act_cb_qp_offset_plus5) - 5),
            )? as i8;
            header.slice_act_cr_qp_offset = se_range(
                &mut bits,
                "slice_act_cr_qp_offset",
                &[],
                -12 - (i32::from(pps.pps_act_cr_qp_offset_plus3) - 3),
                12 - (i32::from(pps.pps_act_cr_qp_offset_plus3) - 3),
            )? as i8;
        } else {
            header.slice_act_y_qp_offset = 0;
            header.slice_act_cb_qp_offset = 0;
            header.slice_act_cr_qp_offset = 0;
        }
        if pps.chroma_qp_offset_list_enabled_flag != 0 {
            header.cu_chroma_qp_offset_enabled_flag =
                bits.flag("cu_chroma_qp_offset_enabled_flag")?;
        } else {
            header.cu_chroma_qp_offset_enabled_flag = 0;
        }
        if pps.deblocking_filter_override_enabled_flag != 0 {
            header.deblocking_filter_override_flag =
                bits.flag("deblocking_filter_override_flag")?;
        } else {
            header.deblocking_filter_override_flag = 0;
        }
        if header.deblocking_filter_override_flag != 0 {
            header.slice_deblocking_filter_disabled_flag =
                bits.flag("slice_deblocking_filter_disabled_flag")?;
            if header.slice_deblocking_filter_disabled_flag == 0 {
                header.slice_beta_offset_div2 =
                    se_range(&mut bits, "slice_beta_offset_div2", &[], -6, 6)? as i8;
                header.slice_tc_offset_div2 =
                    se_range(&mut bits, "slice_tc_offset_div2", &[], -6, 6)? as i8;
            } else {
                header.slice_beta_offset_div2 = pps.pps_beta_offset_div2;
                header.slice_tc_offset_div2 = pps.pps_tc_offset_div2;
            }
        } else {
            header.slice_deblocking_filter_disabled_flag =
                pps.pps_deblocking_filter_disabled_flag;
            header.slice_beta_offset_div2 = pps.pps_beta_offset_div2;
            header.slice_tc_offset_div2 = pps.pps_tc_offset_div2;
        }
        if pps.pps_loop_filter_across_slices_enabled_flag != 0
            && (header.slice_sao_luma_flag != 0
                || header.slice_sao_chroma_flag != 0
                || header.slice_deblocking_filter_disabled_flag == 0)
        {
            header.slice_loop_filter_across_slices_enabled_flag =
                bits.flag("slice_loop_filter_across_slices_enabled_flag")?;
        } else {
            header.slice_loop_filter_across_slices_enabled_flag =
                pps.pps_loop_filter_across_slices_enabled_flag;
        }
    }

    if pps.tiles_enabled_flag != 0 || pps.entropy_coding_sync_enabled_flag != 0 {
        let limit = if pps.tiles_enabled_flag == 0
            && pps.entropy_coding_sync_enabled_flag != 0
        {
            pic_height_in_ctbs_y - 1
        } else if pps.tiles_enabled_flag != 0
            && pps.entropy_coding_sync_enabled_flag == 0
        {
            (u32::from(pps.num_tile_columns_minus1) + 1)
                * (u32::from(pps.num_tile_rows_minus1) + 1)
        } else {
            (u32::from(pps.num_tile_columns_minus1) + 1) * pic_height_in_ctbs_y - 1
        };
        header.num_entry_point_offsets =
            ue_range(&mut bits, "num_entry_point_offsets", &[], 0, limit)? as u16;
        if usize::from(header.num_entry_point_offsets) > MAX_ENTRY_POINT_OFFSETS {
            return Err(Error::Demux(format!(
                "too many entry points: {}",
                header.num_entry_point_offsets
            )));
        }
        if header.num_entry_point_offsets > 0 {
            header.offset_len_minus1 =
                ue_range(&mut bits, "offset_len_minus1", &[], 0, 31)? as u8;
            let count = usize::from(header.num_entry_point_offsets);
            header.entry_point_offset_minus1 = Vec::with_capacity(count);
            for i in 0..count {
                header.entry_point_offset_minus1.push(bits.u_subs(
                    usize::from(header.offset_len_minus1) + 1,
                    "entry_point_offset_minus1",
                    &[i],
                )?);
            }
        }
    }

    if pps.slice_segment_header_extension_present_flag != 0 {
        header.slice_segment_header_extension_length = ue_range(
            &mut bits,
            "slice_segment_header_extension_length",
            &[],
            0,
            256,
        )? as u16;
        let count = usize::from(header.slice_segment_header_extension_length);
        header.slice_segment_header_extension_data_byte = Vec::with_capacity(count);
        for i in 0..count {
            header.slice_segment_header_extension_data_byte.push(u_range(
                &mut bits,
                8,
                "slice_segment_header_extension_data_byte",
                &[i],
                0,
                255,
            )? as u8);
        }
    }

    bits.fixed(1, "alignment_bit_equal_to_one", 1)?;
    while !bits.position().is_multiple_of(8) {
        bits.fixed(1, "alignment_bit_equal_to_zero", 0)?;
    }

    let fields = bits.take_trace();
    let data_offset = bits.position() / 8;
    let rbsp = bits.into_rbsp();
    Ok((header, fields, rbsp, data_offset))
}

impl SliceHeader {
    /// Fill the fields a dependent slice segment does not code from the
    /// independent slice segment before it in the same picture (spec
    /// 7.4.7.1). The dependent header's own header, address and entry
    /// point fields stay as parsed.
    pub fn inherit_dependent(&mut self, independent: &SliceHeader) {
        self.slice_addr = independent.slice_addr;
        self.slice_type = independent.slice_type;
        self.pic_output_flag = independent.pic_output_flag;
        self.colour_plane_id = independent.colour_plane_id;
        self.slice_pic_order_cnt_lsb = independent.slice_pic_order_cnt_lsb;
        self.short_term_ref_pic_set_sps_flag =
            independent.short_term_ref_pic_set_sps_flag;
        self.short_term_ref_pic_set = independent.short_term_ref_pic_set.clone();
        self.short_term_ref_pic_set_idx = independent.short_term_ref_pic_set_idx;
        self.num_long_term_sps = independent.num_long_term_sps;
        self.num_long_term_pics = independent.num_long_term_pics;
        self.lt_idx_sps = independent.lt_idx_sps.clone();
        self.poc_lsb_lt = independent.poc_lsb_lt.clone();
        self.used_by_curr_pic_lt_flag =
            independent.used_by_curr_pic_lt_flag.clone();
        self.delta_poc_msb_present_flag =
            independent.delta_poc_msb_present_flag.clone();
        self.delta_poc_msb_cycle_lt =
            independent.delta_poc_msb_cycle_lt.clone();
        self.slice_temporal_mvp_enabled_flag =
            independent.slice_temporal_mvp_enabled_flag;
        self.slice_sao_luma_flag = independent.slice_sao_luma_flag;
        self.slice_sao_chroma_flag = independent.slice_sao_chroma_flag;
        self.num_ref_idx_active_override_flag =
            independent.num_ref_idx_active_override_flag;
        self.num_ref_idx_l0_active_minus1 =
            independent.num_ref_idx_l0_active_minus1;
        self.num_ref_idx_l1_active_minus1 =
            independent.num_ref_idx_l1_active_minus1;
        self.ref_pic_list_modification_flag_l0 =
            independent.ref_pic_list_modification_flag_l0;
        self.list_entry_l0 = independent.list_entry_l0.clone();
        self.ref_pic_list_modification_flag_l1 =
            independent.ref_pic_list_modification_flag_l1;
        self.list_entry_l1 = independent.list_entry_l1.clone();
        self.mvd_l1_zero_flag = independent.mvd_l1_zero_flag;
        self.cabac_init_flag = independent.cabac_init_flag;
        self.collocated_from_l0_flag = independent.collocated_from_l0_flag;
        self.collocated_ref_idx = independent.collocated_ref_idx;
        self.luma_log2_weight_denom = independent.luma_log2_weight_denom;
        self.delta_chroma_log2_weight_denom =
            independent.delta_chroma_log2_weight_denom;
        self.luma_weight_l0_flag = independent.luma_weight_l0_flag.clone();
        self.chroma_weight_l0_flag = independent.chroma_weight_l0_flag.clone();
        self.delta_luma_weight_l0 = independent.delta_luma_weight_l0.clone();
        self.luma_offset_l0 = independent.luma_offset_l0.clone();
        self.delta_chroma_weight_l0 =
            independent.delta_chroma_weight_l0.clone();
        self.chroma_offset_l0 = independent.chroma_offset_l0.clone();
        self.luma_weight_l1_flag = independent.luma_weight_l1_flag.clone();
        self.chroma_weight_l1_flag = independent.chroma_weight_l1_flag.clone();
        self.delta_luma_weight_l1 = independent.delta_luma_weight_l1.clone();
        self.luma_offset_l1 = independent.luma_offset_l1.clone();
        self.delta_chroma_weight_l1 =
            independent.delta_chroma_weight_l1.clone();
        self.chroma_offset_l1 = independent.chroma_offset_l1.clone();
        self.five_minus_max_num_merge_cand =
            independent.five_minus_max_num_merge_cand;
        self.use_integer_mv_flag = independent.use_integer_mv_flag;
        self.slice_qp_delta = independent.slice_qp_delta;
        self.slice_cb_qp_offset = independent.slice_cb_qp_offset;
        self.slice_cr_qp_offset = independent.slice_cr_qp_offset;
        self.slice_act_y_qp_offset = independent.slice_act_y_qp_offset;
        self.slice_act_cb_qp_offset = independent.slice_act_cb_qp_offset;
        self.slice_act_cr_qp_offset = independent.slice_act_cr_qp_offset;
        self.cu_chroma_qp_offset_enabled_flag =
            independent.cu_chroma_qp_offset_enabled_flag;
        self.deblocking_filter_override_flag =
            independent.deblocking_filter_override_flag;
        self.slice_deblocking_filter_disabled_flag =
            independent.slice_deblocking_filter_disabled_flag;
        self.slice_beta_offset_div2 = independent.slice_beta_offset_div2;
        self.slice_tc_offset_div2 = independent.slice_tc_offset_div2;
        self.slice_loop_filter_across_slices_enabled_flag =
            independent.slice_loop_filter_across_slices_enabled_flag;
    }
}
