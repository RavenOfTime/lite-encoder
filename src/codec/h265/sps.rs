//! The sequence parameter set.
//!
//! Written from ITU-T H.265 (09/2023), clauses 7.3.2.2 (syntax) and 7.4.3.2
//! (semantics), with the largest picture of table A.8.

use super::bits::{Bits, Field};
use super::nal::NalHeader;
use super::params::{parse_nal_header, MAX_SPS_COUNT, MAX_SUB_LAYERS};
use super::profile_tier_level::{parse_profile_tier_level, ProfileTierLevel};
use super::ref_pic_set::{parse_st_ref_pic_set, StRefPicSet};
use super::scaling_list::{parse_scaling_list_data, ScalingList};
use super::vps::{parse_sub_layer_ordering, SubLayerOrderingNames, Vps};
use super::vui::{parse_vui_parameters, Vui};
use crate::Error;

/// The largest `MaxLumaPs` of table A.8.
const MAX_LUMA_PS: u32 = 142_606_336;
/// `Sqrt( MaxLumaPs * 8 )`: the longest side of a picture (A.4.1).
const MAX_SIDE: u32 = 33_776;
/// `palette_max_size` and `PaletteMaxPredictorSize` (A.3.7).
const MAX_PALETTE_SIZE: u32 = 64;
const MAX_PALETTE_PREDICTOR_SIZE: u32 = 128;

#[derive(Debug, Clone, Default)]
pub struct Sps {
    pub nal_unit_header: NalHeader,
    pub sps_video_parameter_set_id: u8,
    pub sps_max_sub_layers_minus1: u8,
    pub sps_temporal_id_nesting_flag: u8,
    pub profile_tier_level: ProfileTierLevel,
    pub sps_seq_parameter_set_id: u8,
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
    pub sps_scaling_list_data_present_flag: u8,
    /// The lists pictures use unless their PPS has its own. The default
    /// lists when the SPS codes none.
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
    pub sps_curr_pic_ref_enabled_flag: u8,
    pub palette_mode_enabled_flag: u8,
    pub palette_max_size: u8,
    pub delta_palette_max_predictor_size: u8,
    /// `sps_palette_predictor_initializer[comp][i]`.
    pub sps_palette_predictor_initializer: [Vec<u16>; 3],
    pub motion_vector_resolution_control_idc: u8,
    pub intra_boundary_filtering_disabled_flag: u8,
}

impl Sps {
    /// `SubWidthC` (table 6-1).
    pub fn sub_width_c(&self) -> u32 {
        match self.chroma_format_idc {
            1 | 2 => 2,
            _ => 1,
        }
    }

    /// `SubHeightC` (table 6-1).
    pub fn sub_height_c(&self) -> u32 {
        match self.chroma_format_idc {
            1 => 2,
            _ => 1,
        }
    }

    /// `BitDepthY` and `BitDepthC`.
    pub fn bit_depths(&self) -> [u32; 2] {
        [self.bit_depth_luma_minus8, self.bit_depth_chroma_minus8].map(|bits| u32::from(bits) + 8)
    }

    /// Width and height of the conformance cropping window.
    pub fn cropped_size(&self) -> (u32, u32) {
        let left = |size: u16, unit: u32, before: u16, after: u16| {
            u32::from(size).saturating_sub(unit * (u32::from(before) + u32::from(after)))
        };
        let width = left(
            self.pic_width_in_luma_samples,
            self.sub_width_c(),
            self.conf_win_left_offset,
            self.conf_win_right_offset,
        );
        let height = left(
            self.pic_height_in_luma_samples,
            self.sub_height_c(),
            self.conf_win_top_offset,
            self.conf_win_bottom_offset,
        );
        (width, height)
    }

    /// `MinCbLog2SizeY` (7-10).
    pub fn min_cb_log2_size_y(&self) -> u32 {
        u32::from(self.log2_min_luma_coding_block_size_minus3) + 3
    }

    /// `CtbLog2SizeY` (7-11).
    pub fn ctb_log2_size_y(&self) -> u32 {
        self.min_cb_log2_size_y() + u32::from(self.log2_diff_max_min_luma_coding_block_size)
    }

    /// `CtbSizeY` (7-13).
    pub fn ctb_size_y(&self) -> u32 {
        1 << self.ctb_log2_size_y()
    }

    /// `PicWidthInCtbsY` (7-15).
    pub fn pic_width_in_ctbs_y(&self) -> u32 {
        u32::from(self.pic_width_in_luma_samples).div_ceil(self.ctb_size_y())
    }

    /// `PicHeightInCtbsY` (7-17).
    pub fn pic_height_in_ctbs_y(&self) -> u32 {
        u32::from(self.pic_height_in_luma_samples).div_ceil(self.ctb_size_y())
    }

    /// `sps_max_dec_pic_buffering_minus1` of the highest sub-layer.
    pub fn max_dec_pic_buffering_minus1(&self) -> u8 {
        let highest = usize::from(self.sps_max_sub_layers_minus1).min(MAX_SUB_LAYERS - 1);
        self.sps_max_dec_pic_buffering_minus1[highest] as u8
    }

    /// `ChromaArrayType` (7.4.3.2.1).
    pub fn chroma_array_type(&self) -> u8 {
        match self.separate_colour_plane_flag {
            0 => self.chroma_format_idc,
            _ => 0,
        }
    }
}

/// `seq_parameter_set_rbsp()` (7.3.2.2.1), with its NAL unit header. `vps`
/// is the set `sps_video_parameter_set_id` names, if it has come.
pub fn parse_sps(
    nal: &[u8],
    vps: Option<&Vps>,
    trace: bool,
) -> Result<(Sps, Vec<Field>), Error> {
    let mut bits = Bits::new(nal, trace);
    let bits = &mut bits;
    let mut sps = Sps { nal_unit_header: parse_nal_header(bits, Some(33))?, ..Sps::default() };
    sps.sps_video_parameter_set_id = bits.u(4, "sps_video_parameter_set_id")? as u8;
    let vps = vps.ok_or_else(|| {
        Error::Demux(format!("VPS id {} not available", sps.sps_video_parameter_set_id))
    })?;
    let most_sub_layers_minus1 = u32::from(vps.vps_max_sub_layers_minus1);
    sps.sps_max_sub_layers_minus1 =
        bits.u_in(3, "sps_max_sub_layers_minus1", &[], 0..=most_sub_layers_minus1)? as u8;
    sps.sps_temporal_id_nesting_flag = bits.flag("sps_temporal_id_nesting_flag")?;
    sps.profile_tier_level = parse_profile_tier_level(bits, true, sps.sps_max_sub_layers_minus1)?;
    sps.sps_seq_parameter_set_id =
        bits.ue_in("sps_seq_parameter_set_id", &[], 0..=MAX_SPS_COUNT as u32 - 1)? as u8;

    parse_picture_format(bits, &mut sps)?;
    sps.log2_max_pic_order_cnt_lsb_minus4 =
        bits.ue_in("log2_max_pic_order_cnt_lsb_minus4", &[], 0..=12)? as u8;
    sps.sps_sub_layer_ordering_info_present_flag =
        bits.flag("sps_sub_layer_ordering_info_present_flag")?;
    let ordering = parse_sub_layer_ordering(
        bits,
        &SubLayerOrderingNames {
            max_dec_pic_buffering_minus1: "sps_max_dec_pic_buffering_minus1",
            max_num_reorder_pics: "sps_max_num_reorder_pics",
            max_latency_increase_plus1: "sps_max_latency_increase_plus1",
        },
        sps.sps_sub_layer_ordering_info_present_flag != 0,
        sps.sps_max_sub_layers_minus1,
    )?;
    sps.sps_max_dec_pic_buffering_minus1 = ordering.max_dec_pic_buffering_minus1;
    sps.sps_max_num_reorder_pics = ordering.max_num_reorder_pics;
    sps.sps_max_latency_increase_plus1 = ordering.max_latency_increase_plus1;
    parse_block_sizes(bits, &mut sps)?;

    sps.scaling_list_enabled_flag = bits.flag("scaling_list_enabled_flag")?;
    if sps.scaling_list_enabled_flag != 0 {
        sps.sps_scaling_list_data_present_flag = bits.flag("sps_scaling_list_data_present_flag")?;
        if sps.sps_scaling_list_data_present_flag != 0 {
            sps.scaling_list = parse_scaling_list_data(bits)?;
        }
    }
    sps.amp_enabled_flag = bits.flag("amp_enabled_flag")?;
    sps.sample_adaptive_offset_enabled_flag = bits.flag("sample_adaptive_offset_enabled_flag")?;
    sps.pcm_enabled_flag = bits.flag("pcm_enabled_flag")?;
    if sps.pcm_enabled_flag != 0 {
        parse_pcm(bits, &mut sps)?;
    }

    parse_reference_pictures(bits, &mut sps)?;
    sps.sps_temporal_mvp_enabled_flag = bits.flag("sps_temporal_mvp_enabled_flag")?;
    sps.strong_intra_smoothing_enabled_flag = bits.flag("strong_intra_smoothing_enabled_flag")?;
    sps.vui_parameters_present_flag = bits.flag("vui_parameters_present_flag")?;
    if sps.vui_parameters_present_flag != 0 {
        sps.vui = parse_vui_parameters(bits, &sps)?;
    }

    sps.sps_extension_present_flag = bits.flag("sps_extension_present_flag")?;
    if sps.sps_extension_present_flag != 0 {
        parse_extensions(bits, &mut sps)?;
    }
    bits.rbsp_trailing_bits()?;
    Ok((sps, bits.take_trace()))
}

/// Chroma format, size, conformance window and bit depths.
fn parse_picture_format(bits: &mut Bits, sps: &mut Sps) -> Result<(), Error> {
    sps.chroma_format_idc = bits.ue_in("chroma_format_idc", &[], 0..=3)? as u8;
    if sps.chroma_format_idc == 3 {
        sps.separate_colour_plane_flag = bits.flag("separate_colour_plane_flag")?;
    }
    let width = bits.ue_in("pic_width_in_luma_samples", &[], 1..=MAX_SIDE)?;
    let height = bits.ue_in("pic_height_in_luma_samples", &[], 1..=MAX_SIDE)?;
    if width * height > MAX_LUMA_PS {
        return Err(Error::Demux(format!(
            "H.265 pictures of {width}x{height} are larger than any level allows"
        )));
    }
    sps.pic_width_in_luma_samples = width as u16;
    sps.pic_height_in_luma_samples = height as u16;

    sps.conformance_window_flag = bits.flag("conformance_window_flag")?;
    if sps.conformance_window_flag != 0 {
        // At least one sample stays in each direction.
        let columns = (width - 1) / sps.sub_width_c();
        let rows = (height - 1) / sps.sub_height_c();
        let left = bits.ue_in("conf_win_left_offset", &[], 0..=columns)?;
        let right = bits.ue_in("conf_win_right_offset", &[], 0..=columns - left)?;
        let top = bits.ue_in("conf_win_top_offset", &[], 0..=rows)?;
        let bottom = bits.ue_in("conf_win_bottom_offset", &[], 0..=rows - top)?;
        sps.conf_win_left_offset = left as u16;
        sps.conf_win_right_offset = right as u16;
        sps.conf_win_top_offset = top as u16;
        sps.conf_win_bottom_offset = bottom as u16;
    }
    sps.bit_depth_luma_minus8 = bits.ue_in("bit_depth_luma_minus8", &[], 0..=8)? as u8;
    sps.bit_depth_chroma_minus8 = bits.ue_in("bit_depth_chroma_minus8", &[], 0..=8)? as u8;
    Ok(())
}

/// Coding and transform block sizes. Coding tree blocks are 16x16 to 64x64
/// (A.3) and transform blocks at most 32x32.
fn parse_block_sizes(bits: &mut Bits, sps: &mut Sps) -> Result<(), Error> {
    let min_cb_minus3 = bits.ue_in("log2_min_luma_coding_block_size_minus3", &[], 0..=3)?;
    let min_cb = min_cb_minus3 + 3;
    let ctb = min_cb
        + bits.ue_in(
            "log2_diff_max_min_luma_coding_block_size",
            &[],
            4u32.saturating_sub(min_cb)..=6 - min_cb,
        )?;
    sps.log2_min_luma_coding_block_size_minus3 = min_cb_minus3 as u8;
    sps.log2_diff_max_min_luma_coding_block_size = (ctb - min_cb) as u8;
    let (width, height) = (sps.pic_width_in_luma_samples, sps.pic_height_in_luma_samples);
    if (width | height) & ((1 << min_cb) - 1) != 0 {
        return Err(Error::Demux(format!(
            "H.265 pictures of {width}x{height} are not made of {0}x{0} blocks",
            1 << min_cb
        )));
    }

    // Smaller than a coding block, so a coding block can always be split.
    let min_tb_minus2 =
        bits.ue_in("log2_min_luma_transform_block_size_minus2", &[], 0..=min_cb - 3)?;
    let min_tb = min_tb_minus2 + 2;
    sps.log2_min_luma_transform_block_size_minus2 = min_tb_minus2 as u8;
    sps.log2_diff_max_min_luma_transform_block_size = bits.ue_in(
        "log2_diff_max_min_luma_transform_block_size",
        &[],
        0..=ctb.min(5) - min_tb,
    )? as u8;
    sps.max_transform_hierarchy_depth_inter =
        bits.ue_in("max_transform_hierarchy_depth_inter", &[], 0..=ctb - min_tb)? as u8;
    sps.max_transform_hierarchy_depth_intra =
        bits.ue_in("max_transform_hierarchy_depth_intra", &[], 0..=ctb - min_tb)? as u8;
    Ok(())
}

/// The elements under `if( pcm_enabled_flag )`.
fn parse_pcm(bits: &mut Bits, sps: &mut Sps) -> Result<(), Error> {
    let luma = bits.u(4, "pcm_sample_bit_depth_luma_minus1")? as u8;
    let chroma = bits.u(4, "pcm_sample_bit_depth_chroma_minus1")? as u8;
    if luma + 1 > sps.bit_depth_luma_minus8 + 8
        || (sps.chroma_array_type() != 0 && chroma + 1 > sps.bit_depth_chroma_minus8 + 8)
    {
        return Err(Error::Demux(format!(
            "H.265 PCM samples of {} and {} bits are deeper than the pictures",
            luma + 1,
            chroma + 1
        )));
    }
    sps.pcm_sample_bit_depth_luma_minus1 = luma;
    sps.pcm_sample_bit_depth_chroma_minus1 = chroma;
    let largest = sps.ctb_log2_size_y().min(5);
    let smallest = sps.min_cb_log2_size_y().min(5);
    let min_minus3 = bits.ue_in(
        "log2_min_pcm_luma_coding_block_size_minus3",
        &[],
        smallest - 3..=largest - 3,
    )?;
    sps.log2_min_pcm_luma_coding_block_size_minus3 = min_minus3 as u8;
    sps.log2_diff_max_min_pcm_luma_coding_block_size = bits.ue_in(
        "log2_diff_max_min_pcm_luma_coding_block_size",
        &[],
        0..=largest - 3 - min_minus3,
    )? as u8;
    sps.pcm_loop_filter_disabled_flag = bits.flag("pcm_loop_filter_disabled_flag")?;
    Ok(())
}

/// The reference picture sets slice headers can choose from.
fn parse_reference_pictures(bits: &mut Bits, sps: &mut Sps) -> Result<(), Error> {
    let sets = bits.ue_in("num_short_term_ref_pic_sets", &[], 0..=64)?;
    sps.num_short_term_ref_pic_sets = sets as u8;
    for i in 0..sets as usize {
        let most = sps.max_dec_pic_buffering_minus1();
        let set = parse_st_ref_pic_set(bits, i, sets as usize, &sps.st_ref_pic_set, most)?;
        sps.st_ref_pic_set.push(set);
    }
    sps.long_term_ref_pics_present_flag = bits.flag("long_term_ref_pics_present_flag")?;
    if sps.long_term_ref_pics_present_flag != 0 {
        sps.num_long_term_ref_pics_sps =
            bits.ue_in("num_long_term_ref_pics_sps", &[], 0..=32)? as u8;
        let lsb_bits = usize::from(sps.log2_max_pic_order_cnt_lsb_minus4) + 4;
        for i in 0..usize::from(sps.num_long_term_ref_pics_sps) {
            let lsb = bits.u_subs(lsb_bits, "lt_ref_pic_poc_lsb_sps", &[i])?;
            sps.lt_ref_pic_poc_lsb_sps.push(lsb as u16);
            let used = bits.flag_subs("used_by_curr_pic_lt_sps_flag", &[i])?;
            sps.used_by_curr_pic_lt_sps_flag.push(used);
        }
    }
    Ok(())
}

/// The elements under `if( sps_extension_present_flag )` and the extensions
/// they announce.
fn parse_extensions(bits: &mut Bits, sps: &mut Sps) -> Result<(), Error> {
    sps.sps_range_extension_flag = bits.flag("sps_range_extension_flag")?;
    sps.sps_multilayer_extension_flag = bits.flag("sps_multilayer_extension_flag")?;
    sps.sps_3d_extension_flag = bits.flag("sps_3d_extension_flag")?;
    sps.sps_scc_extension_flag = bits.flag("sps_scc_extension_flag")?;
    sps.sps_extension_4bits = bits.u(4, "sps_extension_4bits")? as u8;
    if sps.sps_range_extension_flag != 0 {
        parse_range_extension(bits, sps)?;
    }
    if sps.sps_multilayer_extension_flag != 0 {
        // F.7.3.2.2.4; it says something about other layers only.
        bits.flag("inter_view_mv_vert_constraint_flag")?;
    }
    if sps.sps_3d_extension_flag != 0 {
        parse_3d_extension(bits)?;
    }
    if sps.sps_scc_extension_flag != 0 {
        parse_scc_extension(bits, sps)?;
    }
    if sps.sps_extension_4bits != 0 {
        bits.extension_data()?;
    }
    Ok(())
}

/// `sps_range_extension()` (7.3.2.2.2).
fn parse_range_extension(bits: &mut Bits, sps: &mut Sps) -> Result<(), Error> {
    sps.transform_skip_rotation_enabled_flag = bits.flag("transform_skip_rotation_enabled_flag")?;
    sps.transform_skip_context_enabled_flag = bits.flag("transform_skip_context_enabled_flag")?;
    sps.implicit_rdpcm_enabled_flag = bits.flag("implicit_rdpcm_enabled_flag")?;
    sps.explicit_rdpcm_enabled_flag = bits.flag("explicit_rdpcm_enabled_flag")?;
    sps.extended_precision_processing_flag = bits.flag("extended_precision_processing_flag")?;
    sps.intra_smoothing_disabled_flag = bits.flag("intra_smoothing_disabled_flag")?;
    sps.high_precision_offsets_enabled_flag = bits.flag("high_precision_offsets_enabled_flag")?;
    sps.persistent_rice_adaptation_enabled_flag =
        bits.flag("persistent_rice_adaptation_enabled_flag")?;
    sps.cabac_bypass_alignment_enabled_flag = bits.flag("cabac_bypass_alignment_enabled_flag")?;
    Ok(())
}

/// `sps_3d_extension()` (I.7.3.2.2.5). The base layer uses none of it, but
/// another extension can follow.
fn parse_3d_extension(bits: &mut Bits) -> Result<(), Error> {
    bits.flag_subs("iv_di_mc_enabled_flag", &[0])?;
    bits.flag_subs("iv_mv_scal_enabled_flag", &[0])?;
    bits.ue_subs("log2_ivmc_sub_pb_size_minus3", &[0])?;
    bits.flag_subs("iv_res_pred_enabled_flag", &[0])?;
    bits.flag_subs("depth_ref_enabled_flag", &[0])?;
    bits.flag_subs("vsp_mc_enabled_flag", &[0])?;
    bits.flag_subs("dbbp_enabled_flag", &[0])?;
    bits.flag_subs("iv_di_mc_enabled_flag", &[1])?;
    bits.flag_subs("iv_mv_scal_enabled_flag", &[1])?;
    bits.flag_subs("tex_mc_enabled_flag", &[1])?;
    bits.ue_subs("log2_texmc_sub_pb_size_minus3", &[1])?;
    bits.flag_subs("intra_contour_enabled_flag", &[1])?;
    bits.flag_subs("intra_dc_only_wedge_enabled_flag", &[1])?;
    bits.flag_subs("cqt_cu_part_pred_enabled_flag", &[1])?;
    bits.flag_subs("inter_dc_only_enabled_flag", &[1])?;
    bits.flag_subs("skip_intra_enabled_flag", &[1])?;
    Ok(())
}

/// `sps_scc_extension()` (7.3.2.2.3).
fn parse_scc_extension(bits: &mut Bits, sps: &mut Sps) -> Result<(), Error> {
    sps.sps_curr_pic_ref_enabled_flag = bits.flag("sps_curr_pic_ref_enabled_flag")?;
    sps.palette_mode_enabled_flag = bits.flag("palette_mode_enabled_flag")?;
    if sps.palette_mode_enabled_flag != 0 {
        let size = bits.ue_in("palette_max_size", &[], 0..=MAX_PALETTE_SIZE)?;
        // Without a palette there is nothing to predict.
        let most = if size == 0 { 0 } else { MAX_PALETTE_PREDICTOR_SIZE - size };
        let delta = bits.ue_in("delta_palette_max_predictor_size", &[], 0..=most)?;
        sps.palette_max_size = size as u8;
        sps.delta_palette_max_predictor_size = delta as u8;
        if bits.flag("sps_palette_predictor_initializers_present_flag")? != 0 {
            if size == 0 {
                return Err(Error::Demux("H.265 palette predictor without a palette".into()));
            }
            let entries = bits.ue_in(
                "sps_num_palette_predictor_initializers_minus1",
                &[],
                0..=size + delta - 1,
            )? + 1;
            let comps = if sps.chroma_format_idc == 0 { 1 } else { 3 };
            for comp in 0..comps {
                let depth = match comp {
                    0 => usize::from(sps.bit_depth_luma_minus8) + 8,
                    _ => usize::from(sps.bit_depth_chroma_minus8) + 8,
                };
                for i in 0..entries as usize {
                    let value =
                        bits.u_subs(depth, "sps_palette_predictor_initializer", &[comp, i])?;
                    sps.sps_palette_predictor_initializer[comp].push(value as u16);
                }
            }
        }
    }
    sps.motion_vector_resolution_control_idc =
        bits.u_in(2, "motion_vector_resolution_control_idc", &[], 0..=2)? as u8;
    sps.intra_boundary_filtering_disabled_flag =
        bits.flag("intra_boundary_filtering_disabled_flag")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::test_bits::BitWriter;
    use super::*;

    /// The numbers an SPS is written from; the rest is off or 0.
    #[derive(Clone, Copy)]
    struct Format {
        chroma_format_idc: u32,
        size: (u32, u32),
        depths: (u32, u32),
        /// log2_min_cb_minus3, log2_diff_cb, log2_min_tb_minus2,
        /// log2_diff_tb and the two hierarchy depths.
        blocks: [u32; 6],
    }

    const FORMAT: Format =
        Format { chroma_format_idc: 1, size: (72, 40), depths: (0, 0), blocks: [0, 3, 0, 3, 4, 4] };

    fn parse_nal(w: &mut BitWriter) -> Result<Sps, Error> {
        parse_sps(&w.trailing().nal(33), Some(&Vps::default()), false).map(|(sps, _)| sps)
    }

    fn up_to_bit_depths(f: Format) -> BitWriter {
        let mut w = BitWriter::new();
        w.u(4, 0).u(3, 0).bit(1).u(8, 1).u(32, 0x6000_0000).u(32, 0).u(16, 0).u(8, 93).ue(0);
        w.ue(f.chroma_format_idc);
        if f.chroma_format_idc == 3 {
            w.bit(0);
        }
        w.ue(f.size.0).ue(f.size.1).bit(0).ue(f.depths.0).ue(f.depths.1);
        w
    }

    /// An SPS up to `scaling_list_enabled_flag`, five pictures in the buffer
    /// and an order count of 8 bits.
    fn up_to_tools(f: Format) -> BitWriter {
        let mut w = up_to_bit_depths(f);
        w.ue(4).bit(1).ue(4).ue(2).ue(0);
        f.blocks.iter().for_each(|&value| {
            w.ue(value);
        });
        w
    }

    /// No tools, no reference picture sets, no VUI.
    fn plain_tools(w: &mut BitWriter) {
        w.u(4, 0).ue(0).u(4, 0);
    }

    fn plain(f: Format) -> Result<Sps, Error> {
        let mut w = up_to_tools(f);
        plain_tools(&mut w);
        parse_nal(w.bit(0))
    }

    #[test]
    fn sizes_in_blocks() {
        let sps = plain(FORMAT).unwrap();
        assert_eq!((sps.min_cb_log2_size_y(), sps.ctb_log2_size_y()), (3, 6));
        assert_eq!((sps.pic_width_in_ctbs_y(), sps.pic_height_in_ctbs_y()), (2, 1));
        assert_eq!(sps.max_dec_pic_buffering_minus1(), 4);
        assert_eq!(sps.scaling_list, ScalingList::default());
    }

    #[test]
    fn pictures_no_level_allows_are_refused() {
        let size = |width, height| plain(Format { size: (width, height), ..FORMAT }).is_ok();
        assert!(size(8, 8) && size(33_776, 8) && size(16_384, 8_704));
        assert!(!size(33_784, 8) && !size(8, 33_784) && !size(16_384, 8_712));
        // Not made of whole coding blocks.
        assert!(!size(76, 40) && !size(72, 36) && !size(0, 8));
    }

    #[test]
    fn block_sizes_stay_in_range() {
        let blocks = |blocks| plain(Format { size: (64, 64), blocks, ..FORMAT }).is_ok();
        assert!(blocks([0, 1, 0, 2, 2, 2]));
        // Coding tree blocks of 8x8 and 128x128.
        assert!(!blocks([0, 0, 0, 1, 1, 1]));
        assert!(!blocks([1, 3, 0, 3, 4, 4]));
        // The smallest transform block is smaller than the coding block.
        assert!(blocks([3, 0, 3, 0, 1, 1]));
        assert!(!blocks([1, 2, 2, 1, 2, 2]));
        // Transform blocks of 64x64, or larger than the coding tree block.
        assert!(!blocks([0, 3, 0, 4, 4, 4]));
        assert!(!blocks([0, 1, 0, 3, 2, 2]));
        // More splits than there are sizes.
        assert!(!blocks([0, 1, 0, 2, 3, 2]));
        assert!(!blocks([0, 1, 0, 2, 2, 3]));
    }

    #[test]
    fn the_conformance_window_keeps_a_sample() {
        let window = |offsets: [u32; 4]| {
            let mut w = BitWriter::new();
            w.u(4, 0).u(3, 0).bit(1).u(8, 1).u(32, 0x6000_0000).u(32, 0).u(16, 0).u(8, 93).ue(0);
            w.ue(1).ue(72).ue(40).bit(1);
            offsets.iter().for_each(|&offset| {
                w.ue(offset);
            });
            w.ue(0).ue(0).ue(4).bit(1).ue(4).ue(2).ue(0);
            w.ue(0).ue(3).ue(0).ue(3).ue(4).ue(4);
            plain_tools(&mut w);
            parse_nal(w.bit(0))
        };
        assert_eq!(window([1, 34, 2, 17]).unwrap().cropped_size(), (2, 2));
        assert!(window([1, 35, 2, 17]).is_err());
        assert!(window([1, 34, 2, 18]).is_err());
    }

    #[test]
    fn pcm_blocks_and_depths_stay_in_range() {
        let pcm = |depth_minus1: (u32, u32), min_minus3, diff| {
            let mut w = up_to_tools(FORMAT);
            w.u(3, 0).bit(1).u(4, depth_minus1.0).u(4, depth_minus1.1).ue(min_minus3).ue(diff);
            w.bit(1).ue(0).u(4, 0);
            parse_nal(w.bit(0))
        };
        let sps = pcm((7, 4), 0, 2).unwrap();
        assert_eq!((sps.pcm_sample_bit_depth_luma_minus1, sps.pcm_loop_filter_disabled_flag), (7, 1));
        assert!(pcm((8, 7), 0, 0).is_err());
        assert!(pcm((7, 8), 0, 0).is_err());
        assert!(pcm((7, 7), 0, 3).is_err());
        assert!(pcm((7, 7), 2, 0).is_ok());
        assert!(pcm((7, 7), 3, 0).is_err());
    }

    #[test]
    fn candidate_long_term_pictures() {
        let mut w = up_to_tools(FORMAT);
        w.u(4, 0).ue(0).bit(1).ue(2).u(8, 200).bit(1).u(8, 3).bit(0).bit(1).bit(1).bit(0);
        let sps = parse_nal(w.bit(0)).unwrap();
        assert_eq!(sps.lt_ref_pic_poc_lsb_sps, [200, 3]);
        assert_eq!(sps.used_by_curr_pic_lt_sps_flag, [1, 0]);
        assert_eq!((sps.sps_temporal_mvp_enabled_flag, sps.strong_intra_smoothing_enabled_flag), (1, 1));
    }

    /// 4:4:4 in 9 and 10 bits with all four extensions.
    fn extended(edit_palette: impl Fn(&mut BitWriter)) -> Result<Sps, Error> {
        let mut w = up_to_tools(Format { chroma_format_idc: 3, depths: (1, 2), ..FORMAT });
        plain_tools(&mut w);
        w.bit(1).u(4, 0b1111).u(4, 0b0001);
        // Range extension, then the multilayer one.
        w.u(9, 0b1_0110_1001).bit(1);
        // 3D extension.
        w.u(2, 3).ue(2).u(4, 5).u(3, 6).ue(1).u(5, 9);
        w.bit(1).bit(1);
        edit_palette(&mut w);
        w.u(2, 2).bit(1);
        // sps_extension_data_flag.
        w.u(4, 0b1010);
        parse_nal(&mut w)
    }

    #[test]
    fn every_extension_element_lands_in_its_field() {
        let sps = extended(|w| {
            w.ue(31).ue(33).bit(1).ue(1).u(9, 511).u(9, 2).u(10, 3).u(10, 1023).u(10, 5).u(10, 6);
        })
        .unwrap();
        let range = [
            sps.transform_skip_rotation_enabled_flag,
            sps.transform_skip_context_enabled_flag,
            sps.implicit_rdpcm_enabled_flag,
            sps.explicit_rdpcm_enabled_flag,
            sps.extended_precision_processing_flag,
            sps.intra_smoothing_disabled_flag,
            sps.high_precision_offsets_enabled_flag,
            sps.persistent_rice_adaptation_enabled_flag,
            sps.cabac_bypass_alignment_enabled_flag,
        ];
        assert_eq!(range, [1, 0, 1, 1, 0, 1, 0, 0, 1]);
        assert_eq!((sps.sps_curr_pic_ref_enabled_flag, sps.palette_mode_enabled_flag), (1, 1));
        assert_eq!((sps.palette_max_size, sps.delta_palette_max_predictor_size), (31, 33));
        let palette = [vec![511, 2], vec![3, 1023], vec![5, 6]];
        assert_eq!(sps.sps_palette_predictor_initializer, palette);
        assert_eq!(sps.motion_vector_resolution_control_idc, 2);
        assert_eq!(sps.intra_boundary_filtering_disabled_flag, 1);
    }

    #[test]
    fn palettes_stay_in_range() {
        let palette = |size: u32, delta: u32| {
            extended(|w| {
                w.ue(size).ue(delta).bit(0);
            })
            .is_ok()
        };
        assert!(palette(64, 64) && palette(0, 0));
        assert!(!palette(65, 0) && !palette(64, 65) && !palette(0, 1));
        // An initial predictor larger than the predictor, or for no palette.
        let predictor = |size: u32, entries_minus1: u32| {
            extended(|w| {
                w.ue(size).ue(0).bit(1).ue(entries_minus1);
                (0..=entries_minus1).for_each(|_| {
                    w.u(29, 0);
                });
            })
            .is_ok()
        };
        assert!(predictor(2, 1));
        assert!(!predictor(2, 2) && !predictor(0, 0));
    }

    #[test]
    fn a_missing_vps_is_named() {
        let mut w = BitWriter::new();
        w.u(4, 9).u(12, 0);
        let error = parse_sps(&w.nal(33), None, false).unwrap_err();
        assert!(error.to_string().contains("VPS id 9 not available"), "{error}");
    }
}
