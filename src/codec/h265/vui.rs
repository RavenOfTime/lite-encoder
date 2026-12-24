//! `vui_parameters()`: how to show the pictures, and limits an encoder says
//! it kept.
//!
//! Written from ITU-T H.265 (09/2023), clauses E.2.1 (syntax) and E.3.1
//! (semantics).

use super::bits::Bits;
use super::hrd::{parse_hrd_parameters, HrdParameters};
use super::sps::Sps;
use crate::Error;

/// `aspect_ratio_idc` EXTENDED_SAR (table E.1): the ratio itself follows.
const EXTENDED_SAR: u8 = 255;

/// `Unspecified` in tables E.3, E.4 and E.5.
const UNSPECIFIED: u8 = 2;

#[derive(Debug, Clone)]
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
    /// `matrix_coeffs`.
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

impl Default for Vui {
    /// The values of E.3.1 for syntax elements that are not present.
    fn default() -> Self {
        Vui {
            aspect_ratio_info_present_flag: 0,
            aspect_ratio_idc: 0,
            sar_width: 0,
            sar_height: 0,
            overscan_info_present_flag: 0,
            overscan_appropriate_flag: 0,
            video_signal_type_present_flag: 0,
            video_format: 5,
            video_full_range_flag: 0,
            colour_description_present_flag: 0,
            colour_primaries: UNSPECIFIED,
            transfer_characteristics: UNSPECIFIED,
            matrix_coefficients: UNSPECIFIED,
            chroma_loc_info_present_flag: 0,
            chroma_sample_loc_type_top_field: 0,
            chroma_sample_loc_type_bottom_field: 0,
            neutral_chroma_indication_flag: 0,
            field_seq_flag: 0,
            frame_field_info_present_flag: 0,
            default_display_window_flag: 0,
            def_disp_win_left_offset: 0,
            def_disp_win_right_offset: 0,
            def_disp_win_top_offset: 0,
            def_disp_win_bottom_offset: 0,
            vui_timing_info_present_flag: 0,
            vui_num_units_in_tick: 0,
            vui_time_scale: 0,
            vui_poc_proportional_to_timing_flag: 0,
            vui_num_ticks_poc_diff_one_minus1: 0,
            vui_hrd_parameters_present_flag: 0,
            hrd_parameters: HrdParameters::default(),
            bitstream_restriction_flag: 0,
            tiles_fixed_structure_flag: 0,
            motion_vectors_over_pic_boundaries_flag: 1,
            restricted_ref_pic_lists_flag: 0,
            min_spatial_segmentation_idc: 0,
            max_bytes_per_pic_denom: 2,
            max_bits_per_min_cu_denom: 1,
            log2_max_mv_length_horizontal: 15,
            log2_max_mv_length_vertical: 15,
        }
    }
}

/// `vui_parameters()` (E.2.1). `sps` holds what the SPS has said so far: its
/// picture size, conformance window and number of sub-layers.
pub fn parse_vui_parameters(bits: &mut Bits, sps: &Sps) -> Result<Vui, Error> {
    let mut vui = Vui {
        aspect_ratio_info_present_flag: bits.flag("aspect_ratio_info_present_flag")?,
        ..Vui::default()
    };
    if vui.aspect_ratio_info_present_flag != 0 {
        vui.aspect_ratio_idc = bits.u(8, "aspect_ratio_idc")? as u8;
        if vui.aspect_ratio_idc == EXTENDED_SAR {
            vui.sar_width = bits.u(16, "sar_width")? as u16;
            vui.sar_height = bits.u(16, "sar_height")? as u16;
        }
    }

    vui.overscan_info_present_flag = bits.flag("overscan_info_present_flag")?;
    if vui.overscan_info_present_flag != 0 {
        vui.overscan_appropriate_flag = bits.flag("overscan_appropriate_flag")?;
    }

    vui.video_signal_type_present_flag = bits.flag("video_signal_type_present_flag")?;
    if vui.video_signal_type_present_flag != 0 {
        vui.video_format = bits.u(3, "video_format")? as u8;
        vui.video_full_range_flag = bits.flag("video_full_range_flag")?;
        vui.colour_description_present_flag = bits.flag("colour_description_present_flag")?;
        if vui.colour_description_present_flag != 0 {
            vui.colour_primaries = bits.u(8, "colour_primaries")? as u8;
            vui.transfer_characteristics = bits.u(8, "transfer_characteristics")? as u8;
            vui.matrix_coefficients = bits.u(8, "matrix_coeffs")? as u8;
        }
    }

    vui.chroma_loc_info_present_flag = bits.flag("chroma_loc_info_present_flag")?;
    if vui.chroma_loc_info_present_flag != 0 {
        vui.chroma_sample_loc_type_top_field =
            bits.ue_in("chroma_sample_loc_type_top_field", &[], 0..=5)? as u8;
        vui.chroma_sample_loc_type_bottom_field =
            bits.ue_in("chroma_sample_loc_type_bottom_field", &[], 0..=5)? as u8;
    }

    vui.neutral_chroma_indication_flag = bits.flag("neutral_chroma_indication_flag")?;
    vui.field_seq_flag = bits.flag("field_seq_flag")?;
    vui.frame_field_info_present_flag = bits.flag("frame_field_info_present_flag")?;

    vui.default_display_window_flag = bits.flag("default_display_window_flag")?;
    if vui.default_display_window_flag != 0 {
        parse_default_display_window(bits, sps, &mut vui)?;
    }

    vui.vui_timing_info_present_flag = bits.flag("vui_timing_info_present_flag")?;
    if vui.vui_timing_info_present_flag != 0 {
        // Both have to be above 0. Streams with a 0 here still decode, so
        // whoever wants a frame rate checks them.
        vui.vui_num_units_in_tick = bits.u(32, "vui_num_units_in_tick")?;
        vui.vui_time_scale = bits.u(32, "vui_time_scale")?;
        vui.vui_poc_proportional_to_timing_flag =
            bits.flag("vui_poc_proportional_to_timing_flag")?;
        if vui.vui_poc_proportional_to_timing_flag != 0 {
            vui.vui_num_ticks_poc_diff_one_minus1 =
                bits.ue("vui_num_ticks_poc_diff_one_minus1")?;
        }
        vui.vui_hrd_parameters_present_flag = bits.flag("vui_hrd_parameters_present_flag")?;
        if vui.vui_hrd_parameters_present_flag != 0 {
            vui.hrd_parameters = parse_hrd_parameters(bits, None, sps.sps_max_sub_layers_minus1)?;
        }
    }

    vui.bitstream_restriction_flag = bits.flag("bitstream_restriction_flag")?;
    if vui.bitstream_restriction_flag != 0 {
        vui.tiles_fixed_structure_flag = bits.flag("tiles_fixed_structure_flag")?;
        vui.motion_vectors_over_pic_boundaries_flag =
            bits.flag("motion_vectors_over_pic_boundaries_flag")?;
        vui.restricted_ref_pic_lists_flag = bits.flag("restricted_ref_pic_lists_flag")?;
        vui.min_spatial_segmentation_idc =
            bits.ue_in("min_spatial_segmentation_idc", &[], 0..=4095)? as u16;
        vui.max_bytes_per_pic_denom = bits.ue_in("max_bytes_per_pic_denom", &[], 0..=16)? as u8;
        vui.max_bits_per_min_cu_denom =
            bits.ue_in("max_bits_per_min_cu_denom", &[], 0..=16)? as u8;
        vui.log2_max_mv_length_horizontal =
            bits.ue_in("log2_max_mv_length_horizontal", &[], 0..=15)? as u8;
        vui.log2_max_mv_length_vertical =
            bits.ue_in("log2_max_mv_length_vertical", &[], 0..=15)? as u8;
    }
    Ok(vui)
}

/// The default display window, which lies inside the conformance window and
/// has at least one sample (equations E-68 to E-71 and the text after them).
fn parse_default_display_window(bits: &mut Bits, sps: &Sps, vui: &mut Vui) -> Result<(), Error> {
    let (cropped_width, cropped_height) = sps.cropped_size();
    let columns = (cropped_width - 1) / sps.sub_width_c();
    let rows = (cropped_height - 1) / sps.sub_height_c();
    let left = bits.ue_in("def_disp_win_left_offset", &[], 0..=columns)?;
    let right = bits.ue_in("def_disp_win_right_offset", &[], 0..=columns - left)?;
    let top = bits.ue_in("def_disp_win_top_offset", &[], 0..=rows)?;
    let bottom = bits.ue_in("def_disp_win_bottom_offset", &[], 0..=rows - top)?;
    vui.def_disp_win_left_offset = left as u16;
    vui.def_disp_win_right_offset = right as u16;
    vui.def_disp_win_top_offset = top as u16;
    vui.def_disp_win_bottom_offset = bottom as u16;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::test_bits::BitWriter;
    use super::*;

    /// 64x48 in 4:2:0 with four columns cropped on the right.
    fn sps() -> Sps {
        Sps {
            chroma_format_idc: 1,
            pic_width_in_luma_samples: 64,
            pic_height_in_luma_samples: 48,
            conf_win_right_offset: 2,
            ..Sps::default()
        }
    }

    fn parse(w: &BitWriter) -> Result<Vui, Error> {
        let mut bits = Bits::new(&w.finish(), false);
        parse_vui_parameters(&mut bits, &sps())
    }

    #[test]
    fn every_element_lands_in_its_field() {
        let mut w = BitWriter::new();
        w.bit(1).u(8, 255).u(16, 40).u(16, 33);
        w.bit(1).bit(1);
        w.bit(1).u(3, 2).bit(1).bit(1).u(8, 9).u(8, 16).u(8, 10);
        w.bit(1).ue(2).ue(3);
        w.bit(1).bit(0).bit(1);
        w.bit(1).ue(1).ue(2).ue(3).ue(4);
        w.bit(1).u(32, 1001).u(32, 60000).bit(1).ue(5).bit(0);
        w.bit(1).bit(1).bit(0).bit(1).ue(4095).ue(6).ue(7).ue(8).ue(9);
        let vui = parse(&w).unwrap();
        assert_eq!((vui.sar_width, vui.sar_height), (40, 33));
        assert_eq!((vui.overscan_appropriate_flag, vui.video_format), (1, 2));
        assert_eq!(vui.video_full_range_flag, 1);
        assert_eq!(
            (vui.colour_primaries, vui.transfer_characteristics, vui.matrix_coefficients),
            (9, 16, 10)
        );
        assert_eq!(vui.chroma_sample_loc_type_top_field, 2);
        assert_eq!(vui.chroma_sample_loc_type_bottom_field, 3);
        assert_eq!((vui.neutral_chroma_indication_flag, vui.field_seq_flag), (1, 0));
        assert_eq!((vui.def_disp_win_left_offset, vui.def_disp_win_right_offset), (1, 2));
        assert_eq!((vui.def_disp_win_top_offset, vui.def_disp_win_bottom_offset), (3, 4));
        assert_eq!((vui.vui_num_units_in_tick, vui.vui_time_scale), (1001, 60000));
        assert_eq!(vui.vui_num_ticks_poc_diff_one_minus1, 5);
        assert_eq!(vui.motion_vectors_over_pic_boundaries_flag, 0);
        assert_eq!(vui.min_spatial_segmentation_idc, 4095);
        assert_eq!((vui.max_bytes_per_pic_denom, vui.max_bits_per_min_cu_denom), (6, 7));
        assert_eq!(vui.log2_max_mv_length_horizontal, 8);
        assert_eq!(vui.log2_max_mv_length_vertical, 9);
    }

    #[test]
    fn absent_elements_have_the_inferred_values() {
        let vui = parse(BitWriter::new().u(16, 0)).unwrap();
        assert_eq!((vui.video_format, vui.matrix_coefficients), (5, 2));
        assert_eq!(vui.motion_vectors_over_pic_boundaries_flag, 1);
        assert_eq!(vui.log2_max_mv_length_vertical, 15);
    }

    #[test]
    fn the_display_window_keeps_a_sample() {
        // 60 columns are left, in pairs: 29 pairs can go, not 30.
        let window = |left: u32, right: u32| {
            let mut w = BitWriter::new();
            w.u(7, 0).bit(1).ue(left).ue(right).ue(0).ue(23).u(2, 0);
            parse(&w).is_ok()
        };
        assert!(window(20, 9));
        assert!(!window(20, 10));
        assert!(!window(30, 0));
    }
}
