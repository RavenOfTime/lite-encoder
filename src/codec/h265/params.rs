//! H.265 VPS, SPS and PPS parsing.
//!
//! The field order, trace names and inferred values follow ffmpeg's
//! `cbs_h265_syntax_template.c`, so the header dump can be checked against
//! `trace_headers` field by field. Every count and size is range-checked
//! before anything is allocated or indexed with it.

use super::bits::Bits;
use super::nal::NalHeader;
use crate::Error;

pub const MAX_SUB_LAYERS: usize = 7;
pub const MAX_LAYERS: usize = 63;
pub const MAX_LAYER_SETS: usize = 1024;
pub const MAX_VPS_COUNT: usize = 16;
pub const MAX_SPS_COUNT: usize = 16;
pub const MAX_PPS_COUNT: usize = 64;
pub const MAX_DPB_SIZE: usize = 16;
pub const MAX_REFS: usize = 16;
pub const MAX_ST_RPS: usize = 64;
pub const MAX_LT_REF_PICS: usize = 32;
pub const MAX_CPB_CNT: usize = 32;
pub const MAX_WIDTH: u32 = 16888;
pub const MAX_HEIGHT: u32 = 16888;
pub const MAX_TILE_ROWS: usize = 22;
pub const MAX_TILE_COLUMNS: usize = 20;
pub const MAX_ENTRY_POINT_OFFSETS: usize = MAX_TILE_COLUMNS * 135;

fn check_range_u(name: &str, value: u32, min: u32, max: u32) -> Result<u32, Error> {
    if value < min || value > max {
        return Err(Error::Demux(format!(
            "{name} out of range: {value}, expected {min}..={max}"
        )));
    }
    Ok(value)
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
    check_range_u(name, value, min, max)
}

fn ue_range(
    bits: &mut Bits,
    name: &str,
    subs: &[usize],
    min: u32,
    max: u32,
) -> Result<u32, Error> {
    let value = bits.ue_subs(name, subs)?;
    check_range_u(name, value, min, max)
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

/// Whether profile `idc` is compatible: its idc equals `profile_idc` or its
/// compatibility flag is set. `compat` holds flag 0 at bit 31.
fn profile_compatible(profile_idc: u8, compat: u32, idc: u8) -> bool {
    profile_idc == idc || (compat >> (31 - idc)) & 1 != 0
}

fn cflag(
    bits: &mut Bits,
    name: &str,
    field: &mut u8,
    constraint: &mut u64,
) -> Result<(), Error> {
    let v = bits.flag(name)?;
    *field = v;
    *constraint = (*constraint << 1) | u64::from(v);
    Ok(())
}

/// `profile_tier_level()`, as in the syntax template.
pub fn parse_profile_tier_level(
    bits: &mut Bits,
    profile_present_flag: bool,
    max_num_sub_layers_minus1: u8,
) -> Result<ProfileTierLevel, Error> {
    let mut ptl = ProfileTierLevel::default();
    let max_sub = usize::from(max_num_sub_layers_minus1).min(MAX_SUB_LAYERS - 1);

    if profile_present_flag {
        ptl.general_profile_space =
            u_range(bits, 2, "general_profile_space", &[], 0, 0)? as u8;
        ptl.general_tier_flag = bits.flag("general_tier_flag")?;
        ptl.general_profile_idc = bits.u_subs(5, "general_profile_idc", &[])? as u8;

        let mut compat = 0u32;
        for j in 0..32 {
            let v = bits.flag_subs("general_profile_compatibility_flag", &[j])?;
            ptl.general_profile_compatibility_flag[j] = v;
            compat = (compat << 1) | u32::from(v);
        }
        ptl.general_profile_compatibility = compat;

        let mut constraint = 0u64;
        cflag(
            bits,
            "general_progressive_source_flag",
            &mut ptl.general_progressive_source_flag,
            &mut constraint,
        )?;
        cflag(
            bits,
            "general_interlaced_source_flag",
            &mut ptl.general_interlaced_source_flag,
            &mut constraint,
        )?;
        cflag(
            bits,
            "general_non_packed_constraint_flag",
            &mut ptl.general_non_packed_constraint_flag,
            &mut constraint,
        )?;
        cflag(
            bits,
            "general_frame_only_constraint_flag",
            &mut ptl.general_frame_only_constraint_flag,
            &mut constraint,
        )?;

        let idc = ptl.general_profile_idc;
        let compat_value = compat;
        let is = |x: u8| profile_compatible(idc, compat_value, x);
        if is(4)
            || is(5)
            || is(6)
            || is(7)
            || is(8)
            || is(9)
            || is(10)
            || is(11)
        {
            cflag(
                bits,
                "general_max_12bit_constraint_flag",
                &mut ptl.general_max_12bit_constraint_flag,
                &mut constraint,
            )?;
            cflag(
                bits,
                "general_max_10bit_constraint_flag",
                &mut ptl.general_max_10bit_constraint_flag,
                &mut constraint,
            )?;
            cflag(
                bits,
                "general_max_8bit_constraint_flag",
                &mut ptl.general_max_8bit_constraint_flag,
                &mut constraint,
            )?;
            cflag(
                bits,
                "general_max_422chroma_constraint_flag",
                &mut ptl.general_max_422chroma_constraint_flag,
                &mut constraint,
            )?;
            cflag(
                bits,
                "general_max_420chroma_constraint_flag",
                &mut ptl.general_max_420chroma_constraint_flag,
                &mut constraint,
            )?;
            cflag(
                bits,
                "general_max_monochrome_constraint_flag",
                &mut ptl.general_max_monochrome_constraint_flag,
                &mut constraint,
            )?;
            cflag(
                bits,
                "general_intra_constraint_flag",
                &mut ptl.general_intra_constraint_flag,
                &mut constraint,
            )?;
            cflag(
                bits,
                "general_one_picture_only_constraint_flag",
                &mut ptl.general_one_picture_only_constraint_flag,
                &mut constraint,
            )?;
            cflag(
                bits,
                "general_lower_bit_rate_constraint_flag",
                &mut ptl.general_lower_bit_rate_constraint_flag,
                &mut constraint,
            )?;

            if is(5) || is(9) || is(10) || is(11) {
                cflag(
                    bits,
                    "general_max_14bit_constraint_flag",
                    &mut ptl.general_max_14bit_constraint_flag,
                    &mut constraint,
                )?;
                bits.fixed(24, "general_reserved_zero_33bits", 0)?;
                constraint <<= 24;
                bits.fixed(9, "general_reserved_zero_33bits", 0)?;
                constraint <<= 9;
            } else {
                bits.fixed(24, "general_reserved_zero_34bits", 0)?;
                constraint <<= 24;
                bits.fixed(10, "general_reserved_zero_34bits", 0)?;
                constraint <<= 10;
            }
        } else if is(2) {
            bits.fixed(7, "general_reserved_zero_7bits", 0)?;
            constraint <<= 7;
            cflag(
                bits,
                "general_one_picture_only_constraint_flag",
                &mut ptl.general_one_picture_only_constraint_flag,
                &mut constraint,
            )?;
            bits.fixed(24, "general_reserved_zero_35bits", 0)?;
            constraint <<= 24;
            bits.fixed(11, "general_reserved_zero_35bits", 0)?;
            constraint <<= 11;
        } else {
            bits.fixed(24, "general_reserved_zero_43bits", 0)?;
            constraint <<= 24;
            bits.fixed(19, "general_reserved_zero_43bits", 0)?;
            constraint <<= 19;
        }

        if is(1) || is(2) || is(3) || is(4) || is(5) || is(9) || is(11) {
            cflag(bits, "general_inbld_flag", &mut ptl.general_inbld_flag, &mut constraint)?;
        } else {
            bits.fixed(1, "general_reserved_zero_bit", 0)?;
            constraint <<= 1;
        }
        ptl.general_constraint_indicator = constraint;
    }

    ptl.general_level_idc = bits.u_subs(8, "general_level_idc", &[])? as u8;

    for i in 0..max_sub {
        ptl.sub_layer_profile_present_flag[i] =
            bits.flag_subs("sub_layer_profile_present_flag", &[i])?;
        ptl.sub_layer_level_present_flag[i] =
            bits.flag_subs("sub_layer_level_present_flag", &[i])?;
    }

    if max_sub > 0 {
        for _ in max_sub..8 {
            bits.fixed(2, "reserved_zero_2bits", 0)?;
        }
    }

    for i in 0..max_sub {
        if ptl.sub_layer_profile_present_flag[i] != 0 {
            ptl.sub_layer_profile_space[i] =
                u_range(bits, 2, "sub_layer_profile_space", &[i], 0, 0)? as u8;
            ptl.sub_layer_tier_flag[i] =
                bits.flag_subs("sub_layer_tier_flag", &[i])?;
            ptl.sub_layer_profile_idc[i] =
                bits.u_subs(5, "sub_layer_profile_idc", &[i])? as u8;

            let mut sub_compat = 0u32;
            for j in 0..32 {
                let v = bits.flag_subs(
                    "sub_layer_profile_compatibility_flag",
                    &[i, j],
                )?;
                ptl.sub_layer_profile_compatibility_flag[i][j] = v;
                sub_compat = (sub_compat << 1) | u32::from(v);
            }
            ptl.sub_layer_profile_compatibility[i] = sub_compat;

            let idc = ptl.sub_layer_profile_idc[i];
            let is = |x: u8| profile_compatible(idc, sub_compat, x);

            macro_rules! sub_flag {
                ($name:expr, $field:ident) => {{
                    let v = bits.flag_subs($name, &[i])?;
                    ptl.$field[i] = v;
                }};
            }
            sub_flag!("sub_layer_progressive_source_flag", sub_layer_progressive_source_flag);
            sub_flag!("sub_layer_interlaced_source_flag", sub_layer_interlaced_source_flag);
            sub_flag!("sub_layer_non_packed_constraint_flag", sub_layer_non_packed_constraint_flag);
            sub_flag!("sub_layer_frame_only_constraint_flag", sub_layer_frame_only_constraint_flag);

            if is(4)
                || is(5)
                || is(6)
                || is(7)
                || is(8)
                || is(9)
                || is(10)
                || is(11)
            {
                sub_flag!("sub_layer_max_12bit_constraint_flag", sub_layer_max_12bit_constraint_flag);
                sub_flag!("sub_layer_max_10bit_constraint_flag", sub_layer_max_10bit_constraint_flag);
                sub_flag!("sub_layer_max_8bit_constraint_flag", sub_layer_max_8bit_constraint_flag);
                sub_flag!("sub_layer_max_422chroma_constraint_flag", sub_layer_max_422chroma_constraint_flag);
                sub_flag!("sub_layer_max_420chroma_constraint_flag", sub_layer_max_420chroma_constraint_flag);
                sub_flag!("sub_layer_max_monochrome_constraint_flag", sub_layer_max_monochrome_constraint_flag);
                sub_flag!("sub_layer_intra_constraint_flag", sub_layer_intra_constraint_flag);
                sub_flag!("sub_layer_one_picture_only_constraint_flag", sub_layer_one_picture_only_constraint_flag);
                sub_flag!("sub_layer_lower_bit_rate_constraint_flag", sub_layer_lower_bit_rate_constraint_flag);

                if is(5) || is(9) || is(10) || is(11) {
                    sub_flag!("sub_layer_max_14bit_constraint_flag", sub_layer_max_14bit_constraint_flag);
                    bits.fixed(24, "sub_layer_reserved_zero_33bits", 0)?;
                    bits.fixed(9, "sub_layer_reserved_zero_33bits", 0)?;
                } else {
                    bits.fixed(24, "sub_layer_reserved_zero_34bits", 0)?;
                    bits.fixed(10, "sub_layer_reserved_zero_34bits", 0)?;
                }
            } else if is(2) {
                bits.fixed(7, "sub_layer_reserved_zero_7bits", 0)?;
                sub_flag!("sub_layer_one_picture_only_constraint_flag", sub_layer_one_picture_only_constraint_flag);
                bits.fixed(24, "sub_layer_reserved_zero_43bits", 0)?;
                bits.fixed(11, "sub_layer_reserved_zero_43bits", 0)?;
            } else {
                bits.fixed(24, "sub_layer_reserved_zero_43bits", 0)?;
                bits.fixed(19, "sub_layer_reserved_zero_43bits", 0)?;
            }

            if is(1) || is(2) || is(3) || is(4) || is(5) || is(9) || is(11) {
                sub_flag!("sub_layer_inbld_flag", sub_layer_inbld_flag);
            } else {
                bits.fixed(1, "sub_layer_reserved_zero_bit", 0)?;
            }
        }

        if ptl.sub_layer_level_present_flag[i] != 0 {
            ptl.sub_layer_level_idc[i] =
                bits.u_subs(8, "sub_layer_level_idc", &[i])? as u8;
        }
    }

    Ok(ptl)
}

#[derive(Debug, Clone)]
pub struct ProfileTierLevel {
    pub general_profile_space: u8,
    pub general_tier_flag: u8,
    pub general_profile_idc: u8,
    pub general_profile_compatibility_flag: [u8; 32],
    /// The 32 compatibility flags in bitstream order, first flag at the top bit.
    pub general_profile_compatibility: u32,
    pub general_progressive_source_flag: u8,
    pub general_interlaced_source_flag: u8,
    pub general_non_packed_constraint_flag: u8,
    pub general_frame_only_constraint_flag: u8,
    pub general_max_12bit_constraint_flag: u8,
    pub general_max_10bit_constraint_flag: u8,
    pub general_max_8bit_constraint_flag: u8,
    pub general_max_422chroma_constraint_flag: u8,
    pub general_max_420chroma_constraint_flag: u8,
    pub general_max_monochrome_constraint_flag: u8,
    pub general_intra_constraint_flag: u8,
    pub general_one_picture_only_constraint_flag: u8,
    pub general_lower_bit_rate_constraint_flag: u8,
    pub general_max_14bit_constraint_flag: u8,
    pub general_inbld_flag: u8,
    /// The 48 bits that follow the compatibility flags, in bitstream order.
    pub general_constraint_indicator: u64,
    pub general_level_idc: u8,
    pub sub_layer_profile_present_flag: [u8; MAX_SUB_LAYERS],
    pub sub_layer_level_present_flag: [u8; MAX_SUB_LAYERS],
    pub sub_layer_profile_space: [u8; MAX_SUB_LAYERS],
    pub sub_layer_tier_flag: [u8; MAX_SUB_LAYERS],
    pub sub_layer_profile_idc: [u8; MAX_SUB_LAYERS],
    pub sub_layer_profile_compatibility_flag: [[u8; 32]; MAX_SUB_LAYERS],
    pub sub_layer_profile_compatibility: [u32; MAX_SUB_LAYERS],
    pub sub_layer_progressive_source_flag: [u8; MAX_SUB_LAYERS],
    pub sub_layer_interlaced_source_flag: [u8; MAX_SUB_LAYERS],
    pub sub_layer_non_packed_constraint_flag: [u8; MAX_SUB_LAYERS],
    pub sub_layer_frame_only_constraint_flag: [u8; MAX_SUB_LAYERS],
    pub sub_layer_max_12bit_constraint_flag: [u8; MAX_SUB_LAYERS],
    pub sub_layer_max_10bit_constraint_flag: [u8; MAX_SUB_LAYERS],
    pub sub_layer_max_8bit_constraint_flag: [u8; MAX_SUB_LAYERS],
    pub sub_layer_max_422chroma_constraint_flag: [u8; MAX_SUB_LAYERS],
    pub sub_layer_max_420chroma_constraint_flag: [u8; MAX_SUB_LAYERS],
    pub sub_layer_max_monochrome_constraint_flag: [u8; MAX_SUB_LAYERS],
    pub sub_layer_intra_constraint_flag: [u8; MAX_SUB_LAYERS],
    pub sub_layer_one_picture_only_constraint_flag: [u8; MAX_SUB_LAYERS],
    pub sub_layer_lower_bit_rate_constraint_flag: [u8; MAX_SUB_LAYERS],
    pub sub_layer_max_14bit_constraint_flag: [u8; MAX_SUB_LAYERS],
    pub sub_layer_inbld_flag: [u8; MAX_SUB_LAYERS],
    pub sub_layer_level_idc: [u8; MAX_SUB_LAYERS],
}

impl Default for ProfileTierLevel {
    fn default() -> Self {
        ProfileTierLevel {
            general_profile_space: 0,
            general_tier_flag: 0,
            general_profile_idc: 0,
            general_profile_compatibility_flag: [0; 32],
            general_profile_compatibility: 0,
            general_progressive_source_flag: 0,
            general_interlaced_source_flag: 0,
            general_non_packed_constraint_flag: 0,
            general_frame_only_constraint_flag: 0,
            general_max_12bit_constraint_flag: 0,
            general_max_10bit_constraint_flag: 0,
            general_max_8bit_constraint_flag: 0,
            general_max_422chroma_constraint_flag: 0,
            general_max_420chroma_constraint_flag: 0,
            general_max_monochrome_constraint_flag: 0,
            general_intra_constraint_flag: 0,
            general_one_picture_only_constraint_flag: 0,
            general_lower_bit_rate_constraint_flag: 0,
            general_max_14bit_constraint_flag: 0,
            general_inbld_flag: 0,
            general_constraint_indicator: 0,
            general_level_idc: 0,
            sub_layer_profile_present_flag: [0; MAX_SUB_LAYERS],
            sub_layer_level_present_flag: [0; MAX_SUB_LAYERS],
            sub_layer_profile_space: [0; MAX_SUB_LAYERS],
            sub_layer_tier_flag: [0; MAX_SUB_LAYERS],
            sub_layer_profile_idc: [0; MAX_SUB_LAYERS],
            sub_layer_profile_compatibility_flag: [[0; 32]; MAX_SUB_LAYERS],
            sub_layer_profile_compatibility: [0; MAX_SUB_LAYERS],
            sub_layer_progressive_source_flag: [0; MAX_SUB_LAYERS],
            sub_layer_interlaced_source_flag: [0; MAX_SUB_LAYERS],
            sub_layer_non_packed_constraint_flag: [0; MAX_SUB_LAYERS],
            sub_layer_frame_only_constraint_flag: [0; MAX_SUB_LAYERS],
            sub_layer_max_12bit_constraint_flag: [0; MAX_SUB_LAYERS],
            sub_layer_max_10bit_constraint_flag: [0; MAX_SUB_LAYERS],
            sub_layer_max_8bit_constraint_flag: [0; MAX_SUB_LAYERS],
            sub_layer_max_422chroma_constraint_flag: [0; MAX_SUB_LAYERS],
            sub_layer_max_420chroma_constraint_flag: [0; MAX_SUB_LAYERS],
            sub_layer_max_monochrome_constraint_flag: [0; MAX_SUB_LAYERS],
            sub_layer_intra_constraint_flag: [0; MAX_SUB_LAYERS],
            sub_layer_one_picture_only_constraint_flag: [0; MAX_SUB_LAYERS],
            sub_layer_lower_bit_rate_constraint_flag: [0; MAX_SUB_LAYERS],
            sub_layer_max_14bit_constraint_flag: [0; MAX_SUB_LAYERS],
            sub_layer_inbld_flag: [0; MAX_SUB_LAYERS],
            sub_layer_level_idc: [0; MAX_SUB_LAYERS],
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct SubLayerHrdParameters {
    pub bit_rate_value_minus1: Vec<u32>,
    pub cpb_size_value_minus1: Vec<u32>,
    pub cpb_size_du_value_minus1: Vec<u32>,
    pub bit_rate_du_value_minus1: Vec<u32>,
    pub cbr_flag: Vec<u8>,
}

#[derive(Debug, Clone, Default)]
pub struct HrdParameters {
    pub nal_hrd_parameters_present_flag: u8,
    pub vcl_hrd_parameters_present_flag: u8,
    pub sub_pic_hrd_params_present_flag: u8,
    pub tick_divisor_minus2: u8,
    pub du_cpb_removal_delay_increment_length_minus1: u8,
    pub sub_pic_cpb_params_in_pic_timing_sei_flag: u8,
    pub dpb_output_delay_du_length_minus1: u8,
    pub bit_rate_scale: u8,
    pub cpb_size_scale: u8,
    pub cpb_size_du_scale: u8,
    pub initial_cpb_removal_delay_length_minus1: u8,
    pub au_cpb_removal_delay_length_minus1: u8,
    pub dpb_output_delay_length_minus1: u8,
    pub fixed_pic_rate_general_flag: [u8; MAX_SUB_LAYERS],
    pub fixed_pic_rate_within_cvs_flag: [u8; MAX_SUB_LAYERS],
    pub elemental_duration_in_tc_minus1: [u16; MAX_SUB_LAYERS],
    pub low_delay_hrd_flag: [u8; MAX_SUB_LAYERS],
    pub cpb_cnt_minus1: [u8; MAX_SUB_LAYERS],
    pub nal_sub_layer_hrd_parameters: Vec<SubLayerHrdParameters>,
    pub vcl_sub_layer_hrd_parameters: Vec<SubLayerHrdParameters>,
}

fn parse_sub_layer_hrd(
    bits: &mut Bits,
    cpb_cnt_minus1: u8,
    sub_pic_hrd_params_present_flag: u8,
) -> Result<SubLayerHrdParameters, Error> {
    let mut out = SubLayerHrdParameters::default();
    for i in 0..=usize::from(cpb_cnt_minus1) {
        out.bit_rate_value_minus1
            .push(ue_range(bits, "bit_rate_value_minus1", &[i], 0, u32::MAX - 1)?);
        out.cpb_size_value_minus1
            .push(ue_range(bits, "cpb_size_value_minus1", &[i], 0, u32::MAX - 1)?);
        if sub_pic_hrd_params_present_flag != 0 {
            out.cpb_size_du_value_minus1.push(ue_range(
                bits,
                "cpb_size_du_value_minus1",
                &[i],
                0,
                u32::MAX - 1,
            )?);
            out.bit_rate_du_value_minus1.push(ue_range(
                bits,
                "bit_rate_du_value_minus1",
                &[i],
                0,
                u32::MAX - 1,
            )?);
        }
        out.cbr_flag.push(bits.flag_subs("cbr_flag", &[i])?);
    }
    Ok(out)
}

fn parse_hrd_parameters(
    bits: &mut Bits,
    common_inf_present_flag: bool,
    max_num_sub_layers_minus1: u8,
) -> Result<HrdParameters, Error> {
    let mut hrd = HrdParameters::default();
    if common_inf_present_flag {
        hrd.nal_hrd_parameters_present_flag = bits.flag("nal_hrd_parameters_present_flag")?;
        hrd.vcl_hrd_parameters_present_flag = bits.flag("vcl_hrd_parameters_present_flag")?;
        if hrd.nal_hrd_parameters_present_flag != 0
            || hrd.vcl_hrd_parameters_present_flag != 0
        {
            hrd.sub_pic_hrd_params_present_flag =
                bits.flag("sub_pic_hrd_params_present_flag")?;
            if hrd.sub_pic_hrd_params_present_flag != 0 {
                hrd.tick_divisor_minus2 = bits.u_subs(8, "tick_divisor_minus2", &[])? as u8;
                hrd.du_cpb_removal_delay_increment_length_minus1 =
                    bits.u_subs(5, "du_cpb_removal_delay_increment_length_minus1", &[])?
                        as u8;
                hrd.sub_pic_cpb_params_in_pic_timing_sei_flag =
                    bits.flag("sub_pic_cpb_params_in_pic_timing_sei_flag")?;
                hrd.dpb_output_delay_du_length_minus1 =
                    bits.u_subs(5, "dpb_output_delay_du_length_minus1", &[])? as u8;
            }
            hrd.bit_rate_scale = bits.u_subs(4, "bit_rate_scale", &[])? as u8;
            hrd.cpb_size_scale = bits.u_subs(4, "cpb_size_scale", &[])? as u8;
            if hrd.sub_pic_hrd_params_present_flag != 0 {
                hrd.cpb_size_du_scale = bits.u_subs(4, "cpb_size_du_scale", &[])? as u8;
            }
            hrd.initial_cpb_removal_delay_length_minus1 =
                bits.u_subs(5, "initial_cpb_removal_delay_length_minus1", &[])? as u8;
            hrd.au_cpb_removal_delay_length_minus1 =
                bits.u_subs(5, "au_cpb_removal_delay_length_minus1", &[])? as u8;
            hrd.dpb_output_delay_length_minus1 =
                bits.u_subs(5, "dpb_output_delay_length_minus1", &[])? as u8;
        } else {
            hrd.sub_pic_hrd_params_present_flag = 0;
            hrd.initial_cpb_removal_delay_length_minus1 = 23;
            hrd.au_cpb_removal_delay_length_minus1 = 23;
            hrd.dpb_output_delay_length_minus1 = 23;
        }
    }

    let max_sub = usize::from(max_num_sub_layers_minus1).min(MAX_SUB_LAYERS - 1);
    hrd.nal_sub_layer_hrd_parameters = vec![SubLayerHrdParameters::default(); max_sub + 1];
    hrd.vcl_sub_layer_hrd_parameters = vec![SubLayerHrdParameters::default(); max_sub + 1];
    for i in 0..=max_sub {
        hrd.fixed_pic_rate_general_flag[i] =
            bits.flag_subs("fixed_pic_rate_general_flag", &[i])?;
        if hrd.fixed_pic_rate_general_flag[i] == 0 {
            hrd.fixed_pic_rate_within_cvs_flag[i] =
                bits.flag_subs("fixed_pic_rate_within_cvs_flag", &[i])?;
        } else {
            hrd.fixed_pic_rate_within_cvs_flag[i] = 1;
        }
        if hrd.fixed_pic_rate_within_cvs_flag[i] != 0 {
            hrd.elemental_duration_in_tc_minus1[i] = ue_range(
                bits,
                "elemental_duration_in_tc_minus1",
                &[i],
                0,
                2047,
            )? as u16;
            hrd.low_delay_hrd_flag[i] = 0;
        } else {
            hrd.low_delay_hrd_flag[i] = bits.flag_subs("low_delay_hrd_flag", &[i])?;
        }
        if hrd.low_delay_hrd_flag[i] == 0 {
            hrd.cpb_cnt_minus1[i] =
                ue_range(bits, "cpb_cnt_minus1", &[i], 0, 31)? as u8;
        } else {
            hrd.cpb_cnt_minus1[i] = 0;
        }
        if hrd.nal_hrd_parameters_present_flag != 0 {
            hrd.nal_sub_layer_hrd_parameters[i] = parse_sub_layer_hrd(
                bits,
                hrd.cpb_cnt_minus1[i],
                hrd.sub_pic_hrd_params_present_flag,
            )?;
        }
        if hrd.vcl_hrd_parameters_present_flag != 0 {
            hrd.vcl_sub_layer_hrd_parameters[i] = parse_sub_layer_hrd(
                bits,
                hrd.cpb_cnt_minus1[i],
                hrd.sub_pic_hrd_params_present_flag,
            )?;
        }
    }
    Ok(hrd)
}

#[derive(Debug, Clone, Default)]
pub struct Vui {
    pub aspect_ratio_info_present_flag: u8,
    pub aspect_ratio_idc: u8,
    pub sar_width: u16,
    pub sar_height: u16,
    pub overscan_info_present_flag: u8,
    pub overscan_appropriate_flag: u8,
    pub video_signal_type_present_flag: u8,
    pub video_format: u8,
    pub video_full_range_flag: u8,
    pub colour_description_present_flag: u8,
    pub colour_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,
    pub chroma_loc_info_present_flag: u8,
    pub chroma_sample_loc_type_top_field: u8,
    pub chroma_sample_loc_type_bottom_field: u8,
    pub neutral_chroma_indication_flag: u8,
    pub field_seq_flag: u8,
    pub frame_field_info_present_flag: u8,
    pub default_display_window_flag: u8,
    pub def_disp_win_left_offset: u16,
    pub def_disp_win_right_offset: u16,
    pub def_disp_win_top_offset: u16,
    pub def_disp_win_bottom_offset: u16,
    pub vui_timing_info_present_flag: u8,
    pub vui_num_units_in_tick: u32,
    pub vui_time_scale: u32,
    pub vui_poc_proportional_to_timing_flag: u8,
    pub vui_num_ticks_poc_diff_one_minus1: u32,
    pub vui_hrd_parameters_present_flag: u8,
    pub hrd_parameters: HrdParameters,
    pub bitstream_restriction_flag: u8,
    pub tiles_fixed_structure_flag: u8,
    pub motion_vectors_over_pic_boundaries_flag: u8,
    pub restricted_ref_pic_lists_flag: u8,
    pub min_spatial_segmentation_idc: u16,
    pub max_bytes_per_pic_denom: u8,
    pub max_bits_per_min_cu_denom: u8,
    pub log2_max_mv_length_horizontal: u8,
    pub log2_max_mv_length_vertical: u8,
}

fn vui_defaults() -> Vui {
    Vui {
        aspect_ratio_idc: 0,
        video_format: 5,
        video_full_range_flag: 0,
        colour_primaries: 2,
        transfer_characteristics: 2,
        matrix_coefficients: 2,
        chroma_sample_loc_type_top_field: 0,
        chroma_sample_loc_type_bottom_field: 0,
        tiles_fixed_structure_flag: 0,
        motion_vectors_over_pic_boundaries_flag: 1,
        min_spatial_segmentation_idc: 0,
        max_bytes_per_pic_denom: 2,
        max_bits_per_min_cu_denom: 1,
        log2_max_mv_length_horizontal: 15,
        log2_max_mv_length_vertical: 15,
        ..Vui::default()
    }
}

fn parse_vui(
    bits: &mut Bits,
    max_num_sub_layers_minus1: u8,
) -> Result<Vui, Error> {
    let mut vui = Vui {
        aspect_ratio_info_present_flag: bits.flag("aspect_ratio_info_present_flag")?,
        ..Vui::default()
    };
    if vui.aspect_ratio_info_present_flag != 0 {
        vui.aspect_ratio_idc = bits.u_subs(8, "aspect_ratio_idc", &[])? as u8;
        if vui.aspect_ratio_idc == 255 {
            vui.sar_width = bits.u_subs(16, "sar_width", &[])? as u16;
            vui.sar_height = bits.u_subs(16, "sar_height", &[])? as u16;
        }
    } else {
        vui.aspect_ratio_idc = 0;
    }

    vui.overscan_info_present_flag = bits.flag("overscan_info_present_flag")?;
    if vui.overscan_info_present_flag != 0 {
        vui.overscan_appropriate_flag = bits.flag("overscan_appropriate_flag")?;
    }

    vui.video_signal_type_present_flag = bits.flag("video_signal_type_present_flag")?;
    if vui.video_signal_type_present_flag != 0 {
        vui.video_format = bits.u_subs(3, "video_format", &[])? as u8;
        vui.video_full_range_flag = bits.flag("video_full_range_flag")?;
        vui.colour_description_present_flag =
            bits.flag("colour_description_present_flag")?;
        if vui.colour_description_present_flag != 0 {
            vui.colour_primaries = bits.u_subs(8, "colour_primaries", &[])? as u8;
            vui.transfer_characteristics =
                bits.u_subs(8, "transfer_characteristics", &[])? as u8;
            vui.matrix_coefficients = bits.u_subs(8, "matrix_coefficients", &[])? as u8;
        } else {
            vui.colour_primaries = 2;
            vui.transfer_characteristics = 2;
            vui.matrix_coefficients = 2;
        }
    } else {
        vui.video_format = 5;
        vui.video_full_range_flag = 0;
        vui.colour_primaries = 2;
        vui.transfer_characteristics = 2;
        vui.matrix_coefficients = 2;
    }

    vui.chroma_loc_info_present_flag = bits.flag("chroma_loc_info_present_flag")?;
    if vui.chroma_loc_info_present_flag != 0 {
        vui.chroma_sample_loc_type_top_field =
            ue_range(bits, "chroma_sample_loc_type_top_field", &[], 0, 5)? as u8;
        vui.chroma_sample_loc_type_bottom_field =
            ue_range(bits, "chroma_sample_loc_type_bottom_field", &[], 0, 5)? as u8;
    } else {
        vui.chroma_sample_loc_type_top_field = 0;
        vui.chroma_sample_loc_type_bottom_field = 0;
    }

    vui.neutral_chroma_indication_flag =
        bits.flag("neutral_chroma_indication_flag")?;
    vui.field_seq_flag = bits.flag("field_seq_flag")?;
    vui.frame_field_info_present_flag = bits.flag("frame_field_info_present_flag")?;

    vui.default_display_window_flag = bits.flag("default_display_window_flag")?;
    if vui.default_display_window_flag != 0 {
        vui.def_disp_win_left_offset =
            ue_range(bits, "def_disp_win_left_offset", &[], 0, 16384)? as u16;
        vui.def_disp_win_right_offset =
            ue_range(bits, "def_disp_win_right_offset", &[], 0, 16384)? as u16;
        vui.def_disp_win_top_offset =
            ue_range(bits, "def_disp_win_top_offset", &[], 0, 16384)? as u16;
        vui.def_disp_win_bottom_offset =
            ue_range(bits, "def_disp_win_bottom_offset", &[], 0, 16384)? as u16;
    }

    vui.vui_timing_info_present_flag = bits.flag("vui_timing_info_present_flag")?;
    if vui.vui_timing_info_present_flag != 0 {
        vui.vui_num_units_in_tick =
            u_range(bits, 32, "vui_num_units_in_tick", &[], 1, u32::MAX)?;
        vui.vui_time_scale = u_range(bits, 32, "vui_time_scale", &[], 1, u32::MAX)?;
        vui.vui_poc_proportional_to_timing_flag =
            bits.flag("vui_poc_proportional_to_timing_flag")?;
        if vui.vui_poc_proportional_to_timing_flag != 0 {
            vui.vui_num_ticks_poc_diff_one_minus1 = ue_range(
                bits,
                "vui_num_ticks_poc_diff_one_minus1",
                &[],
                0,
                u32::MAX - 1,
            )?;
        }
        vui.vui_hrd_parameters_present_flag =
            bits.flag("vui_hrd_parameters_present_flag")?;
        if vui.vui_hrd_parameters_present_flag != 0 {
            vui.hrd_parameters =
                parse_hrd_parameters(bits, true, max_num_sub_layers_minus1)?;
        }
    }

    vui.bitstream_restriction_flag = bits.flag("bitstream_restriction_flag")?;
    if vui.bitstream_restriction_flag != 0 {
        vui.tiles_fixed_structure_flag = bits.flag("tiles_fixed_structure_flag")?;
        vui.motion_vectors_over_pic_boundaries_flag =
            bits.flag("motion_vectors_over_pic_boundaries_flag")?;
        vui.restricted_ref_pic_lists_flag =
            bits.flag("restricted_ref_pic_lists_flag")?;
        vui.min_spatial_segmentation_idc =
            ue_range(bits, "min_spatial_segmentation_idc", &[], 0, 4095)? as u16;
        vui.max_bytes_per_pic_denom =
            ue_range(bits, "max_bytes_per_pic_denom", &[], 0, 16)? as u8;
        vui.max_bits_per_min_cu_denom =
            ue_range(bits, "max_bits_per_min_cu_denom", &[], 0, 16)? as u8;
        vui.log2_max_mv_length_horizontal =
            ue_range(bits, "log2_max_mv_length_horizontal", &[], 0, 16)? as u8;
        vui.log2_max_mv_length_vertical =
            ue_range(bits, "log2_max_mv_length_vertical", &[], 0, 16)? as u8;
    } else {
        vui.tiles_fixed_structure_flag = 0;
        vui.motion_vectors_over_pic_boundaries_flag = 1;
        vui.min_spatial_segmentation_idc = 0;
        vui.max_bytes_per_pic_denom = 2;
        vui.max_bits_per_min_cu_denom = 1;
        vui.log2_max_mv_length_horizontal = 15;
        vui.log2_max_mv_length_vertical = 15;
    }

    Ok(vui)
}

#[derive(Debug, Clone, Default)]
pub struct Vps {
    pub nal_unit_header: NalHeader,
    pub vps_video_parameter_set_id: u8,
    pub vps_base_layer_internal_flag: u8,
    pub vps_base_layer_available_flag: u8,
    pub vps_max_layers_minus1: u8,
    pub vps_max_sub_layers_minus1: u8,
    pub vps_temporal_id_nesting_flag: u8,
    pub profile_tier_level: ProfileTierLevel,
    pub vps_sub_layer_ordering_info_present_flag: u8,
    pub vps_max_dec_pic_buffering_minus1: [u32; MAX_SUB_LAYERS],
    pub vps_max_num_reorder_pics: [u32; MAX_SUB_LAYERS],
    pub vps_max_latency_increase_plus1: [u32; MAX_SUB_LAYERS],
    pub vps_max_layer_id: u8,
    pub vps_num_layer_sets_minus1: u16,
    pub layer_id_included_flag: Vec<Vec<u8>>,
    pub vps_timing_info_present_flag: u8,
    pub vps_num_units_in_tick: u32,
    pub vps_time_scale: u32,
    pub vps_poc_proportional_to_timing_flag: u8,
    pub vps_num_ticks_poc_diff_one_minus1: u32,
    pub vps_num_hrd_parameters: u16,
    pub hrd_layer_set_idx: Vec<u16>,
    pub cprms_present_flag: Vec<u8>,
    pub hrd_parameters: Vec<HrdParameters>,
    pub vps_extension_flag: u8,
}

pub fn parse_vps(nal: &[u8], trace: bool) -> Result<(Vps, Vec<super::bits::Field>), Error> {
    let mut bits = Bits::new(nal, trace);
    let header = parse_nal_header(&mut bits, Some(32))?;
    let mut vps = Vps {
        nal_unit_header: header,
        ..Vps::default()
    };

    vps.vps_video_parameter_set_id = bits.u_subs(4, "vps_video_parameter_set_id", &[])? as u8;
    vps.vps_base_layer_internal_flag = bits.flag("vps_base_layer_internal_flag")?;
    vps.vps_base_layer_available_flag = bits.flag("vps_base_layer_available_flag")?;
    vps.vps_max_layers_minus1 = u_range(
        &mut bits,
        6,
        "vps_max_layers_minus1",
        &[],
        0,
        (MAX_LAYERS - 1) as u32,
    )? as u8;
    vps.vps_max_sub_layers_minus1 = u_range(
        &mut bits,
        3,
        "vps_max_sub_layers_minus1",
        &[],
        0,
        (MAX_SUB_LAYERS - 1) as u32,
    )? as u8;
    vps.vps_temporal_id_nesting_flag = bits.flag("vps_temporal_id_nesting_flag")?;
    if vps.vps_max_sub_layers_minus1 == 0 && vps.vps_temporal_id_nesting_flag != 1 {
        return Err(Error::Demux(
            "vps_temporal_id_nesting_flag must be 1 when vps_max_sub_layers_minus1 is 0"
                .into(),
        ));
    }
    bits.fixed(16, "vps_reserved_0xffff_16bits", 0xffff)?;
    vps.profile_tier_level = parse_profile_tier_level(
        &mut bits,
        true,
        vps.vps_max_sub_layers_minus1,
    )?;

    vps.vps_sub_layer_ordering_info_present_flag =
        bits.flag("vps_sub_layer_ordering_info_present_flag")?;
    let max_sub = usize::from(vps.vps_max_sub_layers_minus1);
    let start = if vps.vps_sub_layer_ordering_info_present_flag != 0 {
        0
    } else {
        max_sub
    };
    for i in start..=max_sub {
        let max_dec = ue_range(
            &mut bits,
            "vps_max_dec_pic_buffering_minus1",
            &[i],
            0,
            (MAX_DPB_SIZE - 1) as u32,
        )?;
        vps.vps_max_dec_pic_buffering_minus1[i] = max_dec;
        vps.vps_max_num_reorder_pics[i] = ue_range(
            &mut bits,
            "vps_max_num_reorder_pics",
            &[i],
            0,
            max_dec,
        )?;
        vps.vps_max_latency_increase_plus1[i] = ue_range(
            &mut bits,
            "vps_max_latency_increase_plus1",
            &[i],
            0,
            u32::MAX - 1,
        )?;
    }
    if vps.vps_sub_layer_ordering_info_present_flag == 0 {
        for i in 0..max_sub {
            vps.vps_max_dec_pic_buffering_minus1[i] =
                vps.vps_max_dec_pic_buffering_minus1[max_sub];
            vps.vps_max_num_reorder_pics[i] =
                vps.vps_max_num_reorder_pics[max_sub];
            vps.vps_max_latency_increase_plus1[i] =
                vps.vps_max_latency_increase_plus1[max_sub];
        }
    }

    vps.vps_max_layer_id = u_range(
        &mut bits,
        6,
        "vps_max_layer_id",
        &[],
        0,
        (MAX_LAYERS - 1) as u32,
    )? as u8;
    vps.vps_num_layer_sets_minus1 = ue_range(
        &mut bits,
        "vps_num_layer_sets_minus1",
        &[],
        0,
        (MAX_LAYER_SETS - 1) as u32,
    )? as u16;
    let sets = usize::from(vps.vps_num_layer_sets_minus1);
    let layers = usize::from(vps.vps_max_layer_id) + 1;
    vps.layer_id_included_flag = vec![vec![0u8; layers]; sets + 1];
    for i in 1..=sets {
        for j in 0..layers {
            vps.layer_id_included_flag[i][j] =
                bits.flag_subs("layer_id_included_flag", &[i, j])?;
        }
    }
    for j in 0..layers {
        vps.layer_id_included_flag[0][j] = u8::from(j == 0);
    }

    vps.vps_timing_info_present_flag = bits.flag("vps_timing_info_present_flag")?;
    if vps.vps_timing_info_present_flag != 0 {
        vps.vps_num_units_in_tick =
            u_range(&mut bits, 32, "vps_num_units_in_tick", &[], 1, u32::MAX)?;
        vps.vps_time_scale =
            u_range(&mut bits, 32, "vps_time_scale", &[], 1, u32::MAX)?;
        vps.vps_poc_proportional_to_timing_flag =
            bits.flag("vps_poc_proportional_to_timing_flag")?;
        if vps.vps_poc_proportional_to_timing_flag != 0 {
            vps.vps_num_ticks_poc_diff_one_minus1 = ue_range(
                &mut bits,
                "vps_num_ticks_poc_diff_one_minus1",
                &[],
                0,
                u32::MAX - 1,
            )?;
        }
        vps.vps_num_hrd_parameters = ue_range(
            &mut bits,
            "vps_num_hrd_parameters",
            &[],
            0,
            u32::from(vps.vps_num_layer_sets_minus1) + 1,
        )? as u16;
        let count = usize::from(vps.vps_num_hrd_parameters);
        vps.hrd_layer_set_idx = Vec::with_capacity(count);
        vps.cprms_present_flag = Vec::with_capacity(count);
        vps.hrd_parameters = Vec::with_capacity(count);
        for i in 0..count {
            let min = if vps.vps_base_layer_internal_flag != 0 { 0 } else { 1 };
            vps.hrd_layer_set_idx.push(ue_range(
                &mut bits,
                "hrd_layer_set_idx",
                &[i],
                min,
                u32::from(vps.vps_num_layer_sets_minus1),
            )? as u16);
            let cprms = if i > 0 {
                bits.flag_subs("cprms_present_flag", &[i])?
            } else {
                1
            };
            vps.cprms_present_flag.push(cprms);
            vps.hrd_parameters.push(parse_hrd_parameters(
                &mut bits,
                cprms != 0,
                vps.vps_max_sub_layers_minus1,
            )?);
        }
    }

    vps.vps_extension_flag = bits.flag("vps_extension_flag")?;
    if vps.vps_extension_flag != 0 {
        bits.extension_data()?;
    }

    rbsp_trailing_bits(&mut bits)?;
    let fields = bits.take_trace();
    Ok((vps, fields))
}

pub(crate) fn parse_nal_header(bits: &mut Bits, expected: Option<u8>) -> Result<NalHeader, Error> {
    bits.fixed(1, "forbidden_zero_bit", 0)?;
    let kind = bits.u_subs(6, "nal_unit_type", &[])? as u8;
    if let Some(expected) = expected {
        if kind != expected {
            return Err(Error::Demux(format!(
                "nal_unit_type is {kind}, expected {expected}"
            )));
        }
    }
    let layer = u_range(bits, 6, "nuh_layer_id", &[], 0, 62)? as u8;
    let temporal = u_range(bits, 3, "nuh_temporal_id_plus1", &[], 1, 7)? as u8;
    Ok(NalHeader {
        forbidden_zero_bit: 0,
        nal_unit_type: kind,
        nuh_layer_id: layer,
        nuh_temporal_id_plus1: temporal,
    })
}

fn rbsp_trailing_bits(bits: &mut Bits) -> Result<(), Error> {
    bits.fixed(1, "rbsp_stop_one_bit", 1)?;
    while !bits.position().is_multiple_of(8) {
        bits.fixed(1, "rbsp_alignment_zero_bit", 0)?;
    }
    Ok(())
}

#[derive(Debug, Clone, Default)]
pub struct ScalingList {
    pub scaling_list_pred_mode_flag: [[u8; 6]; 4],
    pub scaling_list_pred_matrix_id_delta: [[u8; 6]; 4],
    pub scaling_list_dc_coef_minus8: [[i16; 6]; 4],
    pub scaling_list_delta_coeff: Vec<Vec<Vec<i8>>>,
}

fn parse_scaling_list(bits: &mut Bits) -> Result<ScalingList, Error> {
    let mut list = ScalingList {
        scaling_list_delta_coeff: vec![vec![Vec::new(); 6]; 4],
        ..ScalingList::default()
    };
    for size_id in 0..4usize {
        let step = if size_id == 3 { 3 } else { 1 };
        let mut matrix_id = 0usize;
        while matrix_id < 6 {
            let mode = bits.flag_subs(
                "scaling_list_pred_mode_flag",
                &[size_id, matrix_id],
            )?;
            list.scaling_list_pred_mode_flag[size_id][matrix_id] = mode;
            if mode == 0 {
                let max = if size_id == 3 {
                    matrix_id / 3
                } else {
                    matrix_id
                };
                list.scaling_list_pred_matrix_id_delta[size_id][matrix_id] =
                    ue_range(
                        bits,
                        "scaling_list_pred_matrix_id_delta",
                        &[size_id, matrix_id],
                        0,
                        max as u32,
                    )? as u8;
            } else {
                let n = 64usize.min(1usize << (4 + (size_id << 1)));
                if size_id > 1 {
                    list.scaling_list_dc_coef_minus8[size_id - 2][matrix_id] =
                        se_range(
                            bits,
                            "scaling_list_dc_coef_minus8",
                            &[size_id - 2, matrix_id],
                            -7,
                            247,
                        )? as i16;
                }
                let mut coeffs = Vec::with_capacity(n);
                for i in 0..n {
                    coeffs.push(se_range(
                        bits,
                        "scaling_list_delta_coeff",
                        &[size_id, matrix_id, i],
                        -128,
                        127,
                    )? as i8);
                }
                list.scaling_list_delta_coeff[size_id][matrix_id] = coeffs;
            }
            matrix_id += step;
        }
    }
    Ok(list)
}

#[derive(Debug, Clone, Default)]
pub struct StRefPicSet {
    pub inter_ref_pic_set_prediction_flag: u8,
    pub delta_idx_minus1: u8,
    pub delta_rps_sign: u8,
    pub abs_delta_rps_minus1: u16,
    pub used_by_curr_pic_flag: Vec<u8>,
    pub use_delta_flag: Vec<u8>,
    pub num_negative_pics: u8,
    pub num_positive_pics: u8,
    pub delta_poc_s0_minus1: Vec<u16>,
    pub used_by_curr_pic_s0_flag: Vec<u8>,
    pub delta_poc_s1_minus1: Vec<u16>,
    pub used_by_curr_pic_s1_flag: Vec<u8>,
    /// Derived signed delta order counts, negative side, in the order the
    /// spec's loop produces them (largest, that is closest to zero, first).
    pub delta_poc_s0: Vec<i32>,
    pub delta_poc_s1: Vec<i32>,
    pub used_by_curr_pic_s0: Vec<bool>,
    pub used_by_curr_pic_s1: Vec<bool>,
}

/// Parse `st_ref_pic_set(st_rps_idx)`.
///
/// `previous` holds the short-term sets already parsed in the SPS. For an
/// inline set in a slice header, pass `sps.num_short_term_ref_pic_sets` as
/// `st_rps_idx` and the SPS's sets as `previous`.
pub fn parse_st_ref_pic_set(
    bits: &mut Bits,
    st_rps_idx: usize,
    num_short_term_ref_pic_sets: usize,
    previous: &[StRefPicSet],
    max_dec_pic_buffering_minus1: u8,
) -> Result<StRefPicSet, Error> {
    let mut set = StRefPicSet::default();
    if st_rps_idx != 0 {
        set.inter_ref_pic_set_prediction_flag =
            bits.flag("inter_ref_pic_set_prediction_flag")?;
    } else {
        set.inter_ref_pic_set_prediction_flag = 0;
    }

    if set.inter_ref_pic_set_prediction_flag != 0 {
        if st_rps_idx == num_short_term_ref_pic_sets {
            let max = st_rps_idx.checked_sub(1).ok_or_else(|| {
                Error::Demux("delta_idx_minus1 has no earlier set".into())
            })?;
            set.delta_idx_minus1 = ue_range(
                bits,
                "delta_idx_minus1",
                &[],
                0,
                max as u32,
            )? as u8;
        } else {
            set.delta_idx_minus1 = 0;
        }
        let ref_index = st_rps_idx
            .checked_sub(usize::from(set.delta_idx_minus1) + 1)
            .ok_or_else(|| Error::Demux("delta_idx_minus1 points before set 0".into()))?;
        let reference = previous.get(ref_index).ok_or_else(|| {
            Error::Demux("short-term reference set index out of range".into())
        })?;
        let num_delta_pocs =
            usize::from(reference.num_negative_pics) + usize::from(reference.num_positive_pics);
        if num_delta_pocs >= MAX_DPB_SIZE {
            return Err(Error::Demux(
                "short-term reference set has too many pictures".into(),
            ));
        }

        set.delta_rps_sign = bits.flag("delta_rps_sign")?;
        set.abs_delta_rps_minus1 =
            ue_range(bits, "abs_delta_rps_minus1", &[], 0, 32767)? as u16;
        let delta_rps = (1 - 2 * i32::from(set.delta_rps_sign))
            * (i32::from(set.abs_delta_rps_minus1) + 1);

        let mut num_ref_pics = 0usize;
        set.used_by_curr_pic_flag = Vec::with_capacity(num_delta_pocs + 1);
        set.use_delta_flag = Vec::with_capacity(num_delta_pocs + 1);
        for j in 0..=num_delta_pocs {
            let used = bits.flag_subs("used_by_curr_pic_flag", &[j])?;
            set.used_by_curr_pic_flag.push(used);
            let use_delta = if used == 0 {
                bits.flag_subs("use_delta_flag", &[j])?
            } else {
                1
            };
            set.use_delta_flag.push(use_delta);
            if use_delta != 0 {
                num_ref_pics += 1;
            }
        }
        if num_ref_pics >= MAX_DPB_SIZE {
            return Err(Error::Demux(
                "short-term reference set contains too many pictures".into(),
            ));
        }

        // Rebuild the delta-array form of the reference set, apply the
        // prediction process of spec 7.4.8, then convert back.
        let mut ref_delta_s0 = Vec::with_capacity(usize::from(reference.num_negative_pics));
        let mut d_poc = 0i32;
        for &minus1 in &reference.delta_poc_s0_minus1 {
            d_poc -= i32::from(minus1) + 1;
            ref_delta_s0.push(d_poc);
        }
        let mut ref_delta_s1 = Vec::with_capacity(usize::from(reference.num_positive_pics));
        d_poc = 0;
        for &minus1 in &reference.delta_poc_s1_minus1 {
            d_poc += i32::from(minus1) + 1;
            ref_delta_s1.push(d_poc);
        }

        let positive = usize::from(reference.num_positive_pics);
        let negative = usize::from(reference.num_negative_pics);
        let mut delta_poc_s0 = Vec::new();
        let mut used_by_curr_pic_s0 = Vec::new();
        for j in (0..positive).rev() {
            let d_poc = ref_delta_s1[j] + delta_rps;
            if d_poc < 0 && set.use_delta_flag[negative + j] != 0 {
                delta_poc_s0.push(d_poc);
                used_by_curr_pic_s0.push(set.used_by_curr_pic_flag[negative + j] != 0);
            }
        }
        if delta_rps < 0 && set.use_delta_flag[num_delta_pocs] != 0 {
            delta_poc_s0.push(delta_rps);
            used_by_curr_pic_s0
                .push(set.used_by_curr_pic_flag[num_delta_pocs] != 0);
        }
        for (j, &delta) in ref_delta_s0.iter().take(negative).enumerate() {
            let d_poc = delta + delta_rps;
            if d_poc < 0 && set.use_delta_flag[j] != 0 {
                delta_poc_s0.push(d_poc);
                used_by_curr_pic_s0.push(set.used_by_curr_pic_flag[j] != 0);
            }
        }

        set.num_negative_pics = delta_poc_s0.len() as u8;
        set.delta_poc_s0_minus1 = Vec::with_capacity(delta_poc_s0.len());
        set.used_by_curr_pic_s0_flag = Vec::with_capacity(delta_poc_s0.len());
        for i in 0..delta_poc_s0.len() {
            let previous_poc = if i == 0 { 0 } else { delta_poc_s0[i - 1] };
            let minus1 = -(delta_poc_s0[i] - previous_poc) - 1;
            set.delta_poc_s0_minus1.push(minus1 as u16);
            set.used_by_curr_pic_s0_flag
                .push(u8::from(used_by_curr_pic_s0[i]));
        }

        let negative = usize::from(reference.num_negative_pics);
        let positive = usize::from(reference.num_positive_pics);
        let mut delta_poc_s1 = Vec::new();
        let mut used_by_curr_pic_s1 = Vec::new();
        for j in (0..negative).rev() {
            let d_poc = ref_delta_s0[j] + delta_rps;
            if d_poc > 0 && set.use_delta_flag[j] != 0 {
                delta_poc_s1.push(d_poc);
                used_by_curr_pic_s1.push(set.used_by_curr_pic_flag[j] != 0);
            }
        }
        if delta_rps > 0 && set.use_delta_flag[num_delta_pocs] != 0 {
            delta_poc_s1.push(delta_rps);
            used_by_curr_pic_s1.push(set.used_by_curr_pic_flag[num_delta_pocs] != 0);
        }
        for (j, &delta) in ref_delta_s1.iter().take(positive).enumerate() {
            let d_poc = delta + delta_rps;
            if d_poc > 0 && set.use_delta_flag[negative + j] != 0 {
                delta_poc_s1.push(d_poc);
                used_by_curr_pic_s1
                    .push(set.used_by_curr_pic_flag[negative + j] != 0);
            }
        }

        set.num_positive_pics = delta_poc_s1.len() as u8;
        set.delta_poc_s1_minus1 = Vec::with_capacity(delta_poc_s1.len());
        set.used_by_curr_pic_s1_flag = Vec::with_capacity(delta_poc_s1.len());
        for i in 0..delta_poc_s1.len() {
            let previous_poc = if i == 0 { 0 } else { delta_poc_s1[i - 1] };
            let minus1 = delta_poc_s1[i] - previous_poc - 1;
            set.delta_poc_s1_minus1.push(minus1 as u16);
            set.used_by_curr_pic_s1_flag
                .push(u8::from(used_by_curr_pic_s1[i]));
        }
        set.delta_poc_s0 = delta_poc_s0;
        set.delta_poc_s1 = delta_poc_s1;
        set.used_by_curr_pic_s0 = used_by_curr_pic_s0;
        set.used_by_curr_pic_s1 = used_by_curr_pic_s1;
    } else {
        let max_neg = u32::from(max_dec_pic_buffering_minus1).min(15);
        let neg = ue_range(bits, "num_negative_pics", &[], 0, max_neg)? as u8;
        set.num_negative_pics = neg;
        let max_pos = max_neg.saturating_sub(u32::from(neg));
        let pos = ue_range(bits, "num_positive_pics", &[], 0, max_pos)? as u8;
        set.num_positive_pics = pos;

        let mut prev = 0i32;
        let mut delta_s0 = Vec::with_capacity(usize::from(neg));
        let mut used_s0 = Vec::with_capacity(usize::from(neg));
        for i in 0..usize::from(neg) {
            let minus1 = ue_range(bits, "delta_poc_s0_minus1", &[i], 0, 32767)? as u16;
            set.delta_poc_s0_minus1.push(minus1);
            let used = bits.flag_subs("used_by_curr_pic_s0_flag", &[i])?;
            set.used_by_curr_pic_s0_flag.push(used);
            prev -= i32::from(minus1) + 1;
            delta_s0.push(prev);
            used_s0.push(used != 0);
        }
        prev = 0;
        let mut delta_s1 = Vec::with_capacity(usize::from(pos));
        let mut used_s1 = Vec::with_capacity(usize::from(pos));
        for i in 0..usize::from(pos) {
            let minus1 = ue_range(bits, "delta_poc_s1_minus1", &[i], 0, 32767)? as u16;
            set.delta_poc_s1_minus1.push(minus1);
            let used = bits.flag_subs("used_by_curr_pic_s1_flag", &[i])?;
            set.used_by_curr_pic_s1_flag.push(used);
            prev += i32::from(minus1) + 1;
            delta_s1.push(prev);
            used_s1.push(used != 0);
        }
        set.delta_poc_s0 = delta_s0;
        set.delta_poc_s1 = delta_s1;
        set.used_by_curr_pic_s0 = used_s0;
        set.used_by_curr_pic_s1 = used_s1;
    }

    Ok(set)
}

#[derive(Debug, Clone, Default)]
pub struct Sps {
    pub nal_unit_header: NalHeader,
    pub sps_video_parameter_set_id: u8,
    pub sps_max_sub_layers_minus1: u8,
    pub sps_ext_or_max_sub_layers_minus1: u8,
    pub sps_temporal_id_nesting_flag: u8,
    pub profile_tier_level: ProfileTierLevel,
    pub sps_seq_parameter_set_id: u8,
    pub update_rep_format_flag: u8,
    pub sps_rep_format_idx: u8,
    pub chroma_format_idc: u8,
    pub separate_colour_plane_flag: u8,
    pub pic_width_in_luma_samples: u16,
    pub pic_height_in_luma_samples: u16,
    pub conformance_window_flag: u8,
    pub conf_win_left_offset: u16,
    pub conf_win_right_offset: u16,
    pub conf_win_top_offset: u16,
    pub conf_win_bottom_offset: u16,
    pub bit_depth_luma_minus8: u8,
    pub bit_depth_chroma_minus8: u8,
    pub log2_max_pic_order_cnt_lsb_minus4: u8,
    pub sps_sub_layer_ordering_info_present_flag: u8,
    pub sps_max_dec_pic_buffering_minus1: [u32; MAX_SUB_LAYERS],
    pub sps_max_num_reorder_pics: [u32; MAX_SUB_LAYERS],
    pub sps_max_latency_increase_plus1: [u32; MAX_SUB_LAYERS],
    pub log2_min_luma_coding_block_size_minus3: u8,
    pub log2_diff_max_min_luma_coding_block_size: u8,
    pub log2_min_luma_transform_block_size_minus2: u8,
    pub log2_diff_max_min_luma_transform_block_size: u8,
    pub max_transform_hierarchy_depth_inter: u8,
    pub max_transform_hierarchy_depth_intra: u8,
    pub scaling_list_enabled_flag: u8,
    pub sps_infer_scaling_list_flag: u8,
    pub sps_scaling_list_ref_layer_id: u8,
    pub sps_scaling_list_data_present_flag: u8,
    pub scaling_list: ScalingList,
    pub amp_enabled_flag: u8,
    pub sample_adaptive_offset_enabled_flag: u8,
    pub pcm_enabled_flag: u8,
    pub pcm_sample_bit_depth_luma_minus1: u8,
    pub pcm_sample_bit_depth_chroma_minus1: u8,
    pub log2_min_pcm_luma_coding_block_size_minus3: u8,
    pub log2_diff_max_min_pcm_luma_coding_block_size: u8,
    pub pcm_loop_filter_disabled_flag: u8,
    pub num_short_term_ref_pic_sets: u8,
    pub st_ref_pic_set: Vec<StRefPicSet>,
    pub long_term_ref_pics_present_flag: u8,
    pub num_long_term_ref_pics_sps: u8,
    pub lt_ref_pic_poc_lsb_sps: Vec<u16>,
    pub used_by_curr_pic_lt_sps_flag: Vec<u8>,
    pub sps_temporal_mvp_enabled_flag: u8,
    pub strong_intra_smoothing_enabled_flag: u8,
    pub vui_parameters_present_flag: u8,
    pub vui: Vui,
    pub sps_extension_present_flag: u8,
    pub sps_range_extension_flag: u8,
    pub sps_multilayer_extension_flag: u8,
    pub sps_3d_extension_flag: u8,
    pub sps_scc_extension_flag: u8,
    pub sps_extension_4bits: u8,
    pub transform_skip_rotation_enabled_flag: u8,
    pub transform_skip_context_enabled_flag: u8,
    pub implicit_rdpcm_enabled_flag: u8,
    pub explicit_rdpcm_enabled_flag: u8,
    pub extended_precision_processing_flag: u8,
    pub intra_smoothing_disabled_flag: u8,
    pub high_precision_offsets_enabled_flag: u8,
    pub persistent_rice_adaptation_enabled_flag: u8,
    pub cabac_bypass_alignment_enabled_flag: u8,
    pub motion_vector_resolution_control_idc: u8,
    pub intra_boundary_filtering_disable_flag: u8,
}

impl Sps {
    /// `SubWidthC` from the chroma format.
    pub fn sub_width_c(&self) -> u32 {
        match self.chroma_format_idc {
            1 | 2 => 2,
            _ => 1,
        }
    }

    /// `SubHeightC` from the chroma format.
    pub fn sub_height_c(&self) -> u32 {
        if self.chroma_format_idc == 1 {
            2
        } else {
            1
        }
    }

    /// Cropped picture size (decision 9).
    pub fn cropped_size(&self) -> (u32, u32) {
        let width = u32::from(self.pic_width_in_luma_samples);
        let height = u32::from(self.pic_height_in_luma_samples);
        let crop_w = self.sub_width_c()
            * (u32::from(self.conf_win_left_offset)
                + u32::from(self.conf_win_right_offset));
        let crop_h = self.sub_height_c()
            * (u32::from(self.conf_win_top_offset)
                + u32::from(self.conf_win_bottom_offset));
        (width.saturating_sub(crop_w), height.saturating_sub(crop_h))
    }

    pub fn min_cb_log2_size_y(&self) -> u32 {
        u32::from(self.log2_min_luma_coding_block_size_minus3) + 3
    }

    pub fn ctb_log2_size_y(&self) -> u32 {
        self.min_cb_log2_size_y()
            + u32::from(self.log2_diff_max_min_luma_coding_block_size)
    }

    pub fn ctb_size_y(&self) -> u32 {
        1u32 << self.ctb_log2_size_y()
    }

    pub fn pic_width_in_ctbs_y(&self) -> u32 {
        let ctb = self.ctb_size_y();
        u32::from(self.pic_width_in_luma_samples).div_ceil(ctb)
    }

    pub fn pic_height_in_ctbs_y(&self) -> u32 {
        let ctb = self.ctb_size_y();
        u32::from(self.pic_height_in_luma_samples).div_ceil(ctb)
    }

    pub fn max_dec_pic_buffering_minus1(&self) -> u8 {
        self.sps_max_dec_pic_buffering_minus1
            [usize::from(self.sps_max_sub_layers_minus1).min(MAX_SUB_LAYERS - 1)]
            as u8
    }
}

pub fn parse_sps(
    nal: &[u8],
    vps: Option<&Vps>,
    trace: bool,
) -> Result<(Sps, Vec<super::bits::Field>), Error> {
    let mut bits = Bits::new(nal, trace);
    let header = parse_nal_header(&mut bits, Some(33))?;
    let mut sps = Sps {
        nal_unit_header: header,
        ..Sps::default()
    };

    sps.sps_video_parameter_set_id = bits.u_subs(4, "sps_video_parameter_set_id", &[])? as u8;
    let vps = vps.ok_or_else(|| {
        Error::Demux(format!(
            "VPS id {} not available",
            sps.sps_video_parameter_set_id
        ))
    })?;

    if header.nuh_layer_id == 0 {
        sps.sps_max_sub_layers_minus1 = u_range(
            &mut bits,
            3,
            "sps_max_sub_layers_minus1",
            &[],
            0,
            u32::from(vps.vps_max_sub_layers_minus1),
        )? as u8;
    } else {
        sps.sps_ext_or_max_sub_layers_minus1 = u_range(
            &mut bits,
            3,
            "sps_ext_or_max_sub_layers_minus1",
            &[],
            0,
            MAX_SUB_LAYERS as u32,
        )? as u8;
        sps.sps_max_sub_layers_minus1 =
            if sps.sps_ext_or_max_sub_layers_minus1 as usize == MAX_SUB_LAYERS {
                vps.vps_max_sub_layers_minus1
            } else {
                sps.sps_ext_or_max_sub_layers_minus1
            };
    }
    let multi_layer_ext_sps_flag = header.nuh_layer_id != 0
        && sps.sps_ext_or_max_sub_layers_minus1 as usize == MAX_SUB_LAYERS;
    if multi_layer_ext_sps_flag {
        return Err(Error::Demux("multi-layer SPS is not supported".into()));
    }
    sps.sps_temporal_id_nesting_flag = bits.flag("sps_temporal_id_nesting_flag")?;
    if vps.vps_temporal_id_nesting_flag != 0 && sps.sps_temporal_id_nesting_flag == 0 {
        return Err(Error::Demux(
            "sps_temporal_id_nesting_flag must be 1 if vps_temporal_id_nesting_flag is 1"
                .into(),
        ));
    }
    if sps.sps_max_sub_layers_minus1 == 0 && sps.sps_temporal_id_nesting_flag != 1 {
        return Err(Error::Demux(
            "sps_temporal_id_nesting_flag must be 1 if sps_max_sub_layers_minus1 is 0"
                .into(),
        ));
    }
    sps.profile_tier_level = parse_profile_tier_level(
        &mut bits,
        true,
        sps.sps_max_sub_layers_minus1,
    )?;

    sps.sps_seq_parameter_set_id =
        ue_range(&mut bits, "sps_seq_parameter_set_id", &[], 0, 15)? as u8;

    sps.chroma_format_idc = ue_range(&mut bits, "chroma_format_idc", &[], 0, 3)? as u8;
    if sps.chroma_format_idc == 3 {
        sps.separate_colour_plane_flag = bits.flag("separate_colour_plane_flag")?;
    } else {
        sps.separate_colour_plane_flag = 0;
    }

    sps.pic_width_in_luma_samples =
        ue_range(&mut bits, "pic_width_in_luma_samples", &[], 1, MAX_WIDTH)? as u16;
    sps.pic_height_in_luma_samples =
        ue_range(&mut bits, "pic_height_in_luma_samples", &[], 1, MAX_HEIGHT)? as u16;

    sps.conformance_window_flag = bits.flag("conformance_window_flag")?;
    if sps.conformance_window_flag != 0 {
        let width = u32::from(sps.pic_width_in_luma_samples);
        let height = u32::from(sps.pic_height_in_luma_samples);
        sps.conf_win_left_offset =
            ue_range(&mut bits, "conf_win_left_offset", &[], 0, width)? as u16;
        sps.conf_win_right_offset =
            ue_range(&mut bits, "conf_win_right_offset", &[], 0, width)? as u16;
        sps.conf_win_top_offset =
            ue_range(&mut bits, "conf_win_top_offset", &[], 0, height)? as u16;
        sps.conf_win_bottom_offset =
            ue_range(&mut bits, "conf_win_bottom_offset", &[], 0, height)? as u16;
    } else {
        sps.conf_win_left_offset = 0;
        sps.conf_win_right_offset = 0;
        sps.conf_win_top_offset = 0;
        sps.conf_win_bottom_offset = 0;
    }

    sps.bit_depth_luma_minus8 =
        ue_range(&mut bits, "bit_depth_luma_minus8", &[], 0, 8)? as u8;
    sps.bit_depth_chroma_minus8 =
        ue_range(&mut bits, "bit_depth_chroma_minus8", &[], 0, 8)? as u8;
    sps.log2_max_pic_order_cnt_lsb_minus4 =
        ue_range(&mut bits, "log2_max_pic_order_cnt_lsb_minus4", &[], 0, 12)? as u8;

    sps.sps_sub_layer_ordering_info_present_flag =
        bits.flag("sps_sub_layer_ordering_info_present_flag")?;
    let max_sub = usize::from(sps.sps_max_sub_layers_minus1);
    let start = if sps.sps_sub_layer_ordering_info_present_flag != 0 {
        0
    } else {
        max_sub
    };
    for i in start..=max_sub {
        let max_dec = ue_range(
            &mut bits,
            "sps_max_dec_pic_buffering_minus1",
            &[i],
            0,
            (MAX_DPB_SIZE - 1) as u32,
        )?;
        sps.sps_max_dec_pic_buffering_minus1[i] = max_dec;
        sps.sps_max_num_reorder_pics[i] = ue_range(
            &mut bits,
            "sps_max_num_reorder_pics",
            &[i],
            0,
            max_dec,
        )?;
        sps.sps_max_latency_increase_plus1[i] = ue_range(
            &mut bits,
            "sps_max_latency_increase_plus1",
            &[i],
            0,
            u32::MAX - 1,
        )?;
    }
    if sps.sps_sub_layer_ordering_info_present_flag == 0 {
        for i in 0..max_sub {
            sps.sps_max_dec_pic_buffering_minus1[i] =
                sps.sps_max_dec_pic_buffering_minus1[max_sub];
            sps.sps_max_num_reorder_pics[i] = sps.sps_max_num_reorder_pics[max_sub];
            sps.sps_max_latency_increase_plus1[i] =
                sps.sps_max_latency_increase_plus1[max_sub];
        }
    }

    sps.log2_min_luma_coding_block_size_minus3 = ue_range(
        &mut bits,
        "log2_min_luma_coding_block_size_minus3",
        &[],
        0,
        3,
    )? as u8;
    let min_cb_log2 = sps.min_cb_log2_size_y();
    sps.log2_diff_max_min_luma_coding_block_size = ue_range(
        &mut bits,
        "log2_diff_max_min_luma_coding_block_size",
        &[],
        0,
        3,
    )? as u8;
    let ctb_log2 = sps.ctb_log2_size_y();
    let min_cb_size = 1u32 << min_cb_log2;
    if u32::from(sps.pic_width_in_luma_samples) % min_cb_size != 0
        || u32::from(sps.pic_height_in_luma_samples) % min_cb_size != 0
    {
        return Err(Error::Demux(format!(
            "picture size {}x{} is not a multiple of MinCbSizeY {}",
            sps.pic_width_in_luma_samples, sps.pic_height_in_luma_samples, min_cb_size
        )));
    }

    sps.log2_min_luma_transform_block_size_minus2 = ue_range(
        &mut bits,
        "log2_min_luma_transform_block_size_minus2",
        &[],
        0,
        min_cb_log2 - 3,
    )? as u8;
    let min_tb_log2 = u32::from(sps.log2_min_luma_transform_block_size_minus2) + 2;
    let max_tb_diff = ctb_log2.min(5).checked_sub(min_tb_log2).ok_or_else(|| {
        Error::Demux("log2_min_luma_transform_block_size_minus2 is too large".into())
    })?;
    sps.log2_diff_max_min_luma_transform_block_size = ue_range(
        &mut bits,
        "log2_diff_max_min_luma_transform_block_size",
        &[],
        0,
        max_tb_diff,
    )? as u8;
    let max_depth = ctb_log2.checked_sub(min_tb_log2).ok_or_else(|| {
        Error::Demux("transform block size exceeds coding block size".into())
    })?;
    sps.max_transform_hierarchy_depth_inter = ue_range(
        &mut bits,
        "max_transform_hierarchy_depth_inter",
        &[],
        0,
        max_depth,
    )? as u8;
    sps.max_transform_hierarchy_depth_intra = ue_range(
        &mut bits,
        "max_transform_hierarchy_depth_intra",
        &[],
        0,
        max_depth,
    )? as u8;

    sps.scaling_list_enabled_flag = bits.flag("scaling_list_enabled_flag")?;
    if sps.scaling_list_enabled_flag != 0 {
        sps.sps_infer_scaling_list_flag = 0;
        sps.sps_scaling_list_data_present_flag =
            bits.flag("sps_scaling_list_data_present_flag")?;
        if sps.sps_scaling_list_data_present_flag != 0 {
            sps.scaling_list = parse_scaling_list(&mut bits)?;
        }
    } else {
        sps.sps_scaling_list_data_present_flag = 0;
    }

    sps.amp_enabled_flag = bits.flag("amp_enabled_flag")?;
    sps.sample_adaptive_offset_enabled_flag =
        bits.flag("sample_adaptive_offset_enabled_flag")?;

    sps.pcm_enabled_flag = bits.flag("pcm_enabled_flag")?;
    if sps.pcm_enabled_flag != 0 {
        sps.pcm_sample_bit_depth_luma_minus1 = u_range(
            &mut bits,
            4,
            "pcm_sample_bit_depth_luma_minus1",
            &[],
            0,
            u32::from(sps.bit_depth_luma_minus8) + 7,
        )? as u8;
        sps.pcm_sample_bit_depth_chroma_minus1 = u_range(
            &mut bits,
            4,
            "pcm_sample_bit_depth_chroma_minus1",
            &[],
            0,
            u32::from(sps.bit_depth_chroma_minus8) + 7,
        )? as u8;
        let max_pcm_min = min_cb_log2.min(5);
        let max_pcm_max = ctb_log2.min(5);
        sps.log2_min_pcm_luma_coding_block_size_minus3 = ue_range(
            &mut bits,
            "log2_min_pcm_luma_coding_block_size_minus3",
            &[],
            max_pcm_min - 3,
            max_pcm_max - 3,
        )? as u8;
        sps.log2_diff_max_min_pcm_luma_coding_block_size = ue_range(
            &mut bits,
            "log2_diff_max_min_pcm_luma_coding_block_size",
            &[],
            0,
            max_pcm_max
                - (u32::from(sps.log2_min_pcm_luma_coding_block_size_minus3) + 3),
        )? as u8;
        sps.pcm_loop_filter_disabled_flag =
            bits.flag("pcm_loop_filter_disabled_flag")?;
    }

    sps.num_short_term_ref_pic_sets =
        ue_range(&mut bits, "num_short_term_ref_pic_sets", &[], 0, 64)? as u8;
    let max_dec = sps.max_dec_pic_buffering_minus1();
    let mut sets = Vec::with_capacity(usize::from(sps.num_short_term_ref_pic_sets));
    for i in 0..usize::from(sps.num_short_term_ref_pic_sets) {
        let set = parse_st_ref_pic_set(
            &mut bits,
            i,
            usize::from(sps.num_short_term_ref_pic_sets),
            &sets,
            max_dec,
        )?;
        sets.push(set);
    }
    sps.st_ref_pic_set = sets;

    sps.long_term_ref_pics_present_flag =
        bits.flag("long_term_ref_pics_present_flag")?;
    if sps.long_term_ref_pics_present_flag != 0 {
        sps.num_long_term_ref_pics_sps = ue_range(
            &mut bits,
            "num_long_term_ref_pics_sps",
            &[],
            0,
            MAX_LT_REF_PICS as u32,
        )? as u8;
        let bits_len = u32::from(sps.log2_max_pic_order_cnt_lsb_minus4) + 4;
        for i in 0..usize::from(sps.num_long_term_ref_pics_sps) {
            let poc_lsb = bits.u_subs(
                bits_len as usize,
                "lt_ref_pic_poc_lsb_sps",
                &[i],
            )?;
            sps.lt_ref_pic_poc_lsb_sps.push(poc_lsb as u16);
            sps.used_by_curr_pic_lt_sps_flag
                .push(bits.flag_subs("used_by_curr_pic_lt_sps_flag", &[i])?);
        }
    }

    sps.sps_temporal_mvp_enabled_flag = bits.flag("sps_temporal_mvp_enabled_flag")?;
    sps.strong_intra_smoothing_enabled_flag =
        bits.flag("strong_intra_smoothing_enabled_flag")?;

    sps.vui_parameters_present_flag = bits.flag("vui_parameters_present_flag")?;
    if sps.vui_parameters_present_flag != 0 {
        sps.vui = parse_vui(&mut bits, sps.sps_max_sub_layers_minus1)?;
    } else {
        sps.vui = vui_defaults();
    }

    sps.sps_extension_present_flag = bits.flag("sps_extension_present_flag")?;
    if sps.sps_extension_present_flag != 0 {
        sps.sps_range_extension_flag = bits.flag("sps_range_extension_flag")?;
        sps.sps_multilayer_extension_flag = bits.flag("sps_multilayer_extension_flag")?;
        sps.sps_3d_extension_flag = bits.flag("sps_3d_extension_flag")?;
        sps.sps_scc_extension_flag = bits.flag("sps_scc_extension_flag")?;
        sps.sps_extension_4bits = bits.u_subs(4, "sps_extension_4bits", &[])? as u8;
    }
    if sps.sps_range_extension_flag != 0 {
        sps.transform_skip_rotation_enabled_flag =
            bits.flag("transform_skip_rotation_enabled_flag")?;
        sps.transform_skip_context_enabled_flag =
            bits.flag("transform_skip_context_enabled_flag")?;
        sps.implicit_rdpcm_enabled_flag = bits.flag("implicit_rdpcm_enabled_flag")?;
        sps.explicit_rdpcm_enabled_flag = bits.flag("explicit_rdpcm_enabled_flag")?;
        sps.extended_precision_processing_flag =
            bits.flag("extended_precision_processing_flag")?;
        sps.intra_smoothing_disabled_flag =
            bits.flag("intra_smoothing_disabled_flag")?;
        sps.high_precision_offsets_enabled_flag =
            bits.flag("high_precision_offsets_enabled_flag")?;
        sps.persistent_rice_adaptation_enabled_flag =
            bits.flag("persistent_rice_adaptation_enabled_flag")?;
        sps.cabac_bypass_alignment_enabled_flag =
            bits.flag("cabac_bypass_alignment_enabled_flag")?;
    }
    if sps.sps_multilayer_extension_flag != 0 {
        return Err(Error::Demux("SPS multilayer extension is not supported".into()));
    }
    if sps.sps_3d_extension_flag != 0 {
        return Err(Error::Demux("SPS 3D extension is not supported".into()));
    }
    if sps.sps_scc_extension_flag != 0 {
        return Err(Error::Demux("SPS SCC extension is not supported".into()));
    }
    if sps.sps_extension_4bits != 0 {
        bits.extension_data()?;
    }

    rbsp_trailing_bits(&mut bits)?;
    let fields = bits.take_trace();
    Ok((sps, fields))
}

#[derive(Debug, Clone, Default)]
pub struct Pps {
    pub nal_unit_header: NalHeader,
    pub pps_pic_parameter_set_id: u8,
    pub pps_seq_parameter_set_id: u8,
    pub dependent_slice_segments_enabled_flag: u8,
    pub output_flag_present_flag: u8,
    pub num_extra_slice_header_bits: u8,
    pub sign_data_hiding_enabled_flag: u8,
    pub cabac_init_present_flag: u8,
    pub num_ref_idx_l0_default_active_minus1: u8,
    pub num_ref_idx_l1_default_active_minus1: u8,
    pub init_qp_minus26: i8,
    pub constrained_intra_pred_flag: u8,
    pub transform_skip_enabled_flag: u8,
    pub cu_qp_delta_enabled_flag: u8,
    pub diff_cu_qp_delta_depth: u8,
    pub pps_cb_qp_offset: i8,
    pub pps_cr_qp_offset: i8,
    pub pps_slice_chroma_qp_offsets_present_flag: u8,
    pub weighted_pred_flag: u8,
    pub weighted_bipred_flag: u8,
    pub transquant_bypass_enabled_flag: u8,
    pub tiles_enabled_flag: u8,
    pub entropy_coding_sync_enabled_flag: u8,
    pub num_tile_columns_minus1: u8,
    pub num_tile_rows_minus1: u8,
    pub uniform_spacing_flag: u8,
    pub column_width_minus1: Vec<u16>,
    pub row_height_minus1: Vec<u16>,
    pub loop_filter_across_tiles_enabled_flag: u8,
    pub pps_loop_filter_across_slices_enabled_flag: u8,
    pub deblocking_filter_control_present_flag: u8,
    pub deblocking_filter_override_enabled_flag: u8,
    pub pps_deblocking_filter_disabled_flag: u8,
    pub pps_beta_offset_div2: i8,
    pub pps_tc_offset_div2: i8,
    pub pps_scaling_list_data_present_flag: u8,
    pub scaling_list: ScalingList,
    pub lists_modification_present_flag: u8,
    pub log2_parallel_merge_level_minus2: u8,
    pub slice_segment_header_extension_present_flag: u8,
    pub pps_extension_present_flag: u8,
    pub pps_range_extension_flag: u8,
    pub pps_multilayer_extension_flag: u8,
    pub pps_3d_extension_flag: u8,
    pub pps_scc_extension_flag: u8,
    pub pps_extension_4bits: u8,
    pub log2_max_transform_skip_block_size_minus2: u8,
    pub cross_component_prediction_enabled_flag: u8,
    pub chroma_qp_offset_list_enabled_flag: u8,
    pub diff_cu_chroma_qp_offset_depth: u8,
    pub chroma_qp_offset_list_len_minus1: u8,
    pub cb_qp_offset_list: Vec<i8>,
    pub cr_qp_offset_list: Vec<i8>,
    pub log2_sao_offset_scale_luma: u8,
    pub log2_sao_offset_scale_chroma: u8,
    pub pps_curr_pic_ref_enabled_flag: u8,
    pub residual_adaptive_colour_transform_enabled_flag: u8,
    pub pps_slice_act_qp_offsets_present_flag: u8,
    pub pps_act_y_qp_offset_plus5: i8,
    pub pps_act_cb_qp_offset_plus5: i8,
    pub pps_act_cr_qp_offset_plus3: i8,
}

impl Pps {
    pub fn parallelism_type(&self) -> u8 {
        if self.entropy_coding_sync_enabled_flag != 0 && self.tiles_enabled_flag != 0 {
            0
        } else if self.entropy_coding_sync_enabled_flag != 0 {
            3
        } else if self.tiles_enabled_flag != 0 {
            2
        } else {
            1
        }
    }
}

pub fn parse_pps(
    nal: &[u8],
    sps: Option<&Sps>,
    trace: bool,
) -> Result<(Pps, Vec<super::bits::Field>), Error> {
    let mut bits = Bits::new(nal, trace);
    let header = parse_nal_header(&mut bits, Some(34))?;
    let mut pps = Pps {
        nal_unit_header: header,
        ..Pps::default()
    };

    pps.pps_pic_parameter_set_id =
        ue_range(&mut bits, "pps_pic_parameter_set_id", &[], 0, 63)? as u8;
    pps.pps_seq_parameter_set_id =
        ue_range(&mut bits, "pps_seq_parameter_set_id", &[], 0, 15)? as u8;
    let sps = sps.ok_or_else(|| {
        Error::Demux(format!(
            "SPS id {} not available",
            pps.pps_seq_parameter_set_id
        ))
    })?;

    pps.dependent_slice_segments_enabled_flag =
        bits.flag("dependent_slice_segments_enabled_flag")?;
    pps.output_flag_present_flag = bits.flag("output_flag_present_flag")?;
    pps.num_extra_slice_header_bits =
        bits.u_subs(3, "num_extra_slice_header_bits", &[])? as u8;
    pps.sign_data_hiding_enabled_flag = bits.flag("sign_data_hiding_enabled_flag")?;
    pps.cabac_init_present_flag = bits.flag("cabac_init_present_flag")?;

    pps.num_ref_idx_l0_default_active_minus1 = ue_range(
        &mut bits,
        "num_ref_idx_l0_default_active_minus1",
        &[],
        0,
        14,
    )? as u8;
    pps.num_ref_idx_l1_default_active_minus1 = ue_range(
        &mut bits,
        "num_ref_idx_l1_default_active_minus1",
        &[],
        0,
        14,
    )? as u8;

    pps.init_qp_minus26 = se_range(
        &mut bits,
        "init_qp_minus26",
        &[],
        -(26 + 6 * i32::from(sps.bit_depth_luma_minus8)),
        25,
    )? as i8;

    pps.constrained_intra_pred_flag = bits.flag("constrained_intra_pred_flag")?;
    pps.transform_skip_enabled_flag = bits.flag("transform_skip_enabled_flag")?;
    pps.cu_qp_delta_enabled_flag = bits.flag("cu_qp_delta_enabled_flag")?;
    if pps.cu_qp_delta_enabled_flag != 0 {
        pps.diff_cu_qp_delta_depth = ue_range(
            &mut bits,
            "diff_cu_qp_delta_depth",
            &[],
            0,
            u32::from(sps.log2_diff_max_min_luma_coding_block_size),
        )? as u8;
    } else {
        pps.diff_cu_qp_delta_depth = 0;
    }

    pps.pps_cb_qp_offset = se_range(&mut bits, "pps_cb_qp_offset", &[], -12, 12)? as i8;
    pps.pps_cr_qp_offset = se_range(&mut bits, "pps_cr_qp_offset", &[], -12, 12)? as i8;
    pps.pps_slice_chroma_qp_offsets_present_flag =
        bits.flag("pps_slice_chroma_qp_offsets_present_flag")?;

    pps.weighted_pred_flag = bits.flag("weighted_pred_flag")?;
    pps.weighted_bipred_flag = bits.flag("weighted_bipred_flag")?;

    pps.transquant_bypass_enabled_flag = bits.flag("transquant_bypass_enabled_flag")?;
    pps.tiles_enabled_flag = bits.flag("tiles_enabled_flag")?;
    pps.entropy_coding_sync_enabled_flag =
        bits.flag("entropy_coding_sync_enabled_flag")?;

    if pps.tiles_enabled_flag != 0 {
        let pic_w_ctbs = sps.pic_width_in_ctbs_y().max(1);
        let pic_h_ctbs = sps.pic_height_in_ctbs_y().max(1);
        let max_cols = (MAX_TILE_COLUMNS as u32).min(pic_w_ctbs - 1);
        let max_rows = (MAX_TILE_ROWS as u32).min(pic_h_ctbs - 1);
        pps.num_tile_columns_minus1 =
            ue_range(&mut bits, "num_tile_columns_minus1", &[], 0, max_cols)? as u8;
        pps.num_tile_rows_minus1 =
            ue_range(&mut bits, "num_tile_rows_minus1", &[], 0, max_rows)? as u8;
        pps.uniform_spacing_flag = bits.flag("uniform_spacing_flag")?;
        if pps.uniform_spacing_flag == 0 {
            for i in 0..usize::from(pps.num_tile_columns_minus1) {
                pps.column_width_minus1.push(ue_range(
                    &mut bits,
                    "column_width_minus1",
                    &[i],
                    0,
                    u32::from(sps.pic_width_in_luma_samples),
                )? as u16);
            }
            for i in 0..usize::from(pps.num_tile_rows_minus1) {
                pps.row_height_minus1.push(ue_range(
                    &mut bits,
                    "row_height_minus1",
                    &[i],
                    0,
                    u32::from(sps.pic_height_in_luma_samples),
                )? as u16);
            }
        }
        pps.loop_filter_across_tiles_enabled_flag =
            bits.flag("loop_filter_across_tiles_enabled_flag")?;
    } else {
        pps.num_tile_columns_minus1 = 0;
        pps.num_tile_rows_minus1 = 0;
    }

    pps.pps_loop_filter_across_slices_enabled_flag =
        bits.flag("pps_loop_filter_across_slices_enabled_flag")?;
    pps.deblocking_filter_control_present_flag =
        bits.flag("deblocking_filter_control_present_flag")?;
    if pps.deblocking_filter_control_present_flag != 0 {
        pps.deblocking_filter_override_enabled_flag =
            bits.flag("deblocking_filter_override_enabled_flag")?;
        pps.pps_deblocking_filter_disabled_flag =
            bits.flag("pps_deblocking_filter_disabled_flag")?;
        if pps.pps_deblocking_filter_disabled_flag == 0 {
            pps.pps_beta_offset_div2 =
                se_range(&mut bits, "pps_beta_offset_div2", &[], -6, 6)? as i8;
            pps.pps_tc_offset_div2 =
                se_range(&mut bits, "pps_tc_offset_div2", &[], -6, 6)? as i8;
        } else {
            pps.pps_beta_offset_div2 = 0;
            pps.pps_tc_offset_div2 = 0;
        }
    } else {
        pps.deblocking_filter_override_enabled_flag = 0;
        pps.pps_deblocking_filter_disabled_flag = 0;
        pps.pps_beta_offset_div2 = 0;
        pps.pps_tc_offset_div2 = 0;
    }

    pps.pps_scaling_list_data_present_flag =
        bits.flag("pps_scaling_list_data_present_flag")?;
    if pps.pps_scaling_list_data_present_flag != 0 {
        pps.scaling_list = parse_scaling_list(&mut bits)?;
    }

    pps.lists_modification_present_flag = bits.flag("lists_modification_present_flag")?;

    pps.log2_parallel_merge_level_minus2 = ue_range(
        &mut bits,
        "log2_parallel_merge_level_minus2",
        &[],
        0,
        sps.min_cb_log2_size_y() + u32::from(sps.log2_diff_max_min_luma_coding_block_size) - 2,
    )? as u8;

    pps.slice_segment_header_extension_present_flag =
        bits.flag("slice_segment_header_extension_present_flag")?;

    pps.pps_extension_present_flag = bits.flag("pps_extension_present_flag")?;
    if pps.pps_extension_present_flag != 0 {
        pps.pps_range_extension_flag = bits.flag("pps_range_extension_flag")?;
        pps.pps_multilayer_extension_flag = bits.flag("pps_multilayer_extension_flag")?;
        pps.pps_3d_extension_flag = bits.flag("pps_3d_extension_flag")?;
        pps.pps_scc_extension_flag = bits.flag("pps_scc_extension_flag")?;
        pps.pps_extension_4bits = bits.u_subs(4, "pps_extension_4bits", &[])? as u8;
    }
    if pps.pps_range_extension_flag != 0 {
        if pps.transform_skip_enabled_flag != 0 {
            pps.log2_max_transform_skip_block_size_minus2 =
                ue_range(&mut bits, "log2_max_transform_skip_block_size_minus2", &[], 0, 3)?
                    as u8;
        }
        pps.cross_component_prediction_enabled_flag =
            bits.flag("cross_component_prediction_enabled_flag")?;
        pps.chroma_qp_offset_list_enabled_flag =
            bits.flag("chroma_qp_offset_list_enabled_flag")?;
        if pps.chroma_qp_offset_list_enabled_flag != 0 {
            pps.diff_cu_chroma_qp_offset_depth = ue_range(
                &mut bits,
                "diff_cu_chroma_qp_offset_depth",
                &[],
                0,
                u32::from(sps.log2_diff_max_min_luma_coding_block_size),
            )? as u8;
            pps.chroma_qp_offset_list_len_minus1 =
                ue_range(&mut bits, "chroma_qp_offset_list_len_minus1", &[], 0, 5)? as u8;
            for i in 0..=usize::from(pps.chroma_qp_offset_list_len_minus1) {
                pps.cb_qp_offset_list
                    .push(se_range(&mut bits, "cb_qp_offset_list", &[i], -12, 12)? as i8);
                pps.cr_qp_offset_list
                    .push(se_range(&mut bits, "cr_qp_offset_list", &[i], -12, 12)? as i8);
            }
        }
        let max_luma = u32::from(sps.bit_depth_luma_minus8).saturating_sub(2);
        pps.log2_sao_offset_scale_luma =
            ue_range(&mut bits, "log2_sao_offset_scale_luma", &[], 0, max_luma)? as u8;
        let max_chroma = u32::from(sps.bit_depth_chroma_minus8).saturating_sub(2);
        pps.log2_sao_offset_scale_chroma =
            ue_range(&mut bits, "log2_sao_offset_scale_chroma", &[], 0, max_chroma)? as u8;
    }
    if pps.pps_multilayer_extension_flag != 0 {
        return Err(Error::Demux(
            "PPS multilayer extension is not supported".into(),
        ));
    }
    if pps.pps_3d_extension_flag != 0 {
        return Err(Error::Demux("PPS 3D extension is not supported".into()));
    }
    if pps.pps_scc_extension_flag != 0 {
        return Err(Error::Demux("PPS SCC extension is not supported".into()));
    }
    if pps.pps_extension_4bits != 0 {
        bits.extension_data()?;
    }

    rbsp_trailing_bits(&mut bits)?;
    let fields = bits.take_trace();
    Ok((pps, fields))
}

/// Parameter sets seen so far, replaced by id as a decoder does.
pub struct ParameterSets {
    pub vps: Vec<Option<Vps>>,
    pub sps: Vec<Option<Sps>>,
    pub pps: Vec<Option<Pps>>,
    // SPS NAL units seen before their VPS, and PPS NAL units seen before
    // their SPS. Parsing checks each against the set it refers to, so they
    // wait here until that set arrives.
    pending_sps: Vec<Vec<u8>>,
    pending_pps: Vec<Vec<u8>>,
}

impl Default for ParameterSets {
    fn default() -> Self {
        ParameterSets {
            vps: vec![None; MAX_VPS_COUNT],
            sps: vec![None; MAX_SPS_COUNT],
            pps: vec![None; MAX_PPS_COUNT],
            pending_sps: Vec::new(),
            pending_pps: Vec::new(),
        }
    }
}

impl ParameterSets {
    pub fn new() -> Self {
        ParameterSets::default()
    }

    /// Parse one layer-0 VPS, SPS or PPS and replace the stored set with the
    /// same id. Other NAL unit types are ignored.
    pub fn parse_nal(&mut self, nal: &[u8]) -> Result<(), Error> {
        let Some(header) = NalHeader::parse(nal) else {
            return Ok(());
        };
        if header.nuh_layer_id != 0 {
            return Ok(());
        }
        match header.nal_unit_type {
            32 => {
                let (vps, _) = parse_vps(nal, false)?;
                let id = usize::from(vps.vps_video_parameter_set_id);
                if id < self.vps.len() {
                    self.vps[id] = Some(vps);
                }
                self.resolve_pending_sps(id as u8)?;
            }
            33 => {
                // SPS parsing needs its VPS, whose id is the 4 bits right
                // after the NAL header.
                let vps_id = vps_id_from_sps_nal(nal)?;
                let vps = self
                    .vps
                    .get(usize::from(vps_id))
                    .and_then(|v| v.as_ref());
                if let Some(vps) = vps {
                    let (sps, _) = parse_sps(nal, Some(vps), false)?;
                    self.add_sps(sps)?;
                } else {
                    self.pending_sps.push(nal.to_vec());
                }
            }
            34 => {
                // PPS parsing needs its SPS, whose id is the second ue.
                let (_, sps_id) = pps_ids_from_nal(nal)?;
                let sps = self
                    .sps
                    .get(usize::from(sps_id))
                    .and_then(|s| s.as_ref());
                if let Some(sps) = sps {
                    let (pps, _) = parse_pps(nal, Some(sps), false)?;
                    let id = usize::from(pps.pps_pic_parameter_set_id);
                    if id < self.pps.len() {
                        self.pps[id] = Some(pps);
                    }
                } else {
                    self.pending_pps.push(nal.to_vec());
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn add_sps(&mut self, sps: Sps) -> Result<(), Error> {
        let id = usize::from(sps.sps_seq_parameter_set_id);
        if id < self.sps.len() {
            self.sps[id] = Some(sps);
            self.resolve_pending_pps(id as u8)?;
        }
        Ok(())
    }

    fn resolve_pending_sps(&mut self, vps_id: u8) -> Result<(), Error> {
        let mut i = 0;
        while i < self.pending_sps.len() {
            let pending_vps_id = vps_id_from_sps_nal(&self.pending_sps[i])?;
            if pending_vps_id == vps_id {
                let nal = self.pending_sps.remove(i);
                let vps = self
                    .vps
                    .get(usize::from(vps_id))
                    .and_then(|v| v.as_ref())
                    .cloned();
                let (sps, _) = parse_sps(&nal, vps.as_ref(), false)?;
                self.add_sps(sps)?;
            } else {
                i += 1;
            }
        }
        Ok(())
    }

    fn resolve_pending_pps(&mut self, sps_id: u8) -> Result<(), Error> {
        let mut i = 0;
        while i < self.pending_pps.len() {
            let (_, pending_sps_id) = pps_ids_from_nal(&self.pending_pps[i])?;
            if pending_sps_id == sps_id {
                let nal = self.pending_pps.remove(i);
                let sps = self
                    .sps
                    .get(usize::from(sps_id))
                    .and_then(|s| s.as_ref())
                    .cloned();
                let (pps, _) = parse_pps(&nal, sps.as_ref(), false)?;
                let pps_id = usize::from(pps.pps_pic_parameter_set_id);
                if pps_id < self.pps.len() {
                    self.pps[pps_id] = Some(pps);
                }
            } else {
                i += 1;
            }
        }
        Ok(())
    }
}

fn nal_rbsp(nal: &[u8]) -> Bits {
    Bits::new(nal, false)
}

/// The `sps_video_parameter_set_id` of an SPS NAL unit.
fn vps_id_from_sps_nal(nal: &[u8]) -> Result<u8, Error> {
    let mut bits = nal_rbsp(nal);
    parse_nal_header(&mut bits, Some(33))?;
    Ok(bits.u_subs(4, "sps_video_parameter_set_id", &[])? as u8)
}

/// The PPS id and SPS id of a PPS NAL unit.
fn pps_ids_from_nal(nal: &[u8]) -> Result<(u8, u8), Error> {
    let mut bits = nal_rbsp(nal);
    parse_nal_header(&mut bits, Some(34))?;
    let pps_id = ue_range(&mut bits, "pps_pic_parameter_set_id", &[], 0, 63)? as u8;
    let sps_id = ue_range(&mut bits, "pps_seq_parameter_set_id", &[], 0, 15)? as u8;
    Ok((pps_id, sps_id))
}

/// The `sps_video_parameter_set_id` of an SPS NAL unit.
pub fn sps_vps_id(nal: &[u8]) -> Result<u8, Error> {
    let mut bits = Bits::new(nal, false);
    parse_nal_header(&mut bits, Some(33))?;
    Ok(bits.u_subs(4, "sps_video_parameter_set_id", &[])? as u8)
}

/// The PPS id and SPS id of a PPS NAL unit.
pub fn pps_ids(nal: &[u8]) -> Result<(u8, u8), Error> {
    let mut bits = Bits::new(nal, false);
    parse_nal_header(&mut bits, Some(34))?;
    let pps_id = ue_range(&mut bits, "pps_pic_parameter_set_id", &[], 0, 63)? as u8;
    let sps_id = ue_range(&mut bits, "pps_seq_parameter_set_id", &[], 0, 15)? as u8;
    Ok((pps_id, sps_id))
}

/// Parse one layer-0 VPS, SPS or PPS with tracing, updating `sets` on
/// success. Returns the header title and path's fields, or `None` for
/// another NAL unit type or another layer.
pub fn dump_parameter_set(
    nal: &[u8],
    sets: &mut ParameterSets,
) -> Result<Option<(&'static str, Vec<super::bits::Field>)>, Error> {
    let Some(header) = NalHeader::parse(nal) else {
        return Ok(None);
    };
    if header.nuh_layer_id != 0 {
        return Ok(None);
    }
    match header.nal_unit_type {
        32 => {
            let (vps, fields) = parse_vps(nal, true)?;
            let id = usize::from(vps.vps_video_parameter_set_id);
            if id < sets.vps.len() {
                sets.vps[id] = Some(vps);
            }
            Ok(Some(("Video Parameter Set", fields)))
        }
        33 => {
            let vps_id = sps_vps_id(nal)?;
            let vps = sets
                .vps
                .get(usize::from(vps_id))
                .and_then(|v| v.as_ref());
            let (sps, fields) = parse_sps(nal, vps, true)?;
            let id = usize::from(sps.sps_seq_parameter_set_id);
            if id < sets.sps.len() {
                sets.sps[id] = Some(sps);
            }
            Ok(Some(("Sequence Parameter Set", fields)))
        }
        34 => {
            let (_, sps_id) = pps_ids(nal)?;
            let sps = sets
                .sps
                .get(usize::from(sps_id))
                .and_then(|s| s.as_ref());
            let (pps, fields) = parse_pps(nal, sps, true)?;
            let id = usize::from(pps.pps_pic_parameter_set_id);
            if id < sets.pps.len() {
                sets.pps[id] = Some(pps);
            }
            Ok(Some(("Picture Parameter Set", fields)))
        }
        _ => Ok(None),
    }
}
