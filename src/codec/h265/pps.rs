//! The picture parameter set.
//!
//! Written from ITU-T H.265 (09/2023), clauses 7.3.2.3 (syntax) and 7.4.3.3
//! (semantics), with the most tiles of table A.8.

use super::bits::{Bits, Field};
use super::nal::NalHeader;
use super::params::{parse_nal_header, MAX_PPS_COUNT, MAX_SPS_COUNT};
use super::scaling_list::{parse_scaling_list_data, ScalingList};
use super::sps::Sps;
use crate::Error;

/// The largest `MaxTileCols` and `MaxTileRows` of table A.8.
const MAX_TILE_COLS: u32 = 40;
const MAX_TILE_ROWS: u32 = 44;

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
    /// All columns but the last, when `uniform_spacing_flag` is 0.
    pub column_width_minus1: Vec<u16>,
    /// All rows but the last, when `uniform_spacing_flag` is 0.
    pub row_height_minus1: Vec<u16>,
    pub loop_filter_across_tiles_enabled_flag: u8,
    pub pps_loop_filter_across_slices_enabled_flag: u8,
    pub deblocking_filter_control_present_flag: u8,
    pub deblocking_filter_override_enabled_flag: u8,
    pub pps_deblocking_filter_disabled_flag: u8,
    pub pps_beta_offset_div2: i8,
    pub pps_tc_offset_div2: i8,
    /// When this is 0, pictures use the lists of the SPS.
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
    pub pps_palette_predictor_initializers_present_flag: u8,
    /// `pps_palette_predictor_initializer[comp][i]`.
    pub pps_palette_predictor_initializer: [Vec<u16>; 3],
}

impl Pps {
    /// `parallelismType` of a decoder configuration record (ISO/IEC
    /// 14496-15, 8.3.3.1): 1 for slices, 2 for tiles, 3 for entropy coding
    /// synchronization, and 0 when more than one of them is in use.
    pub fn parallelism_type(&self) -> u8 {
        match (self.tiles_enabled_flag != 0, self.entropy_coding_sync_enabled_flag != 0) {
            (false, false) => 1,
            (true, false) => 2,
            (false, true) => 3,
            (true, true) => 0,
        }
    }

    /// Check that the picture of `sps` has room for what this set says about
    /// blocks and tiles. [`parse_pps`] did so for the SPS of that time; an
    /// SPS that comes later can take its place and leave the PPS in use.
    pub(super) fn check_fits(&self, sps: &Sps) -> Result<(), Error> {
        let cb_depths = sps.log2_diff_max_min_luma_coding_block_size;
        let max_tb_log2_minus2 = sps.log2_min_luma_transform_block_size_minus2
            + sps.log2_diff_max_min_luma_transform_block_size;
        // CTBs all tiles take, with 1 for a size that is not coded.
        let taken = |count_minus1: u8, sizes_minus1: &[u16]| -> u32 {
            u32::from(count_minus1) + 1 + sizes_minus1.iter().map(|&s| u32::from(s)).sum::<u32>()
        };
        let fits = self.diff_cu_qp_delta_depth <= cb_depths
            && self.diff_cu_chroma_qp_offset_depth <= cb_depths
            && u32::from(self.log2_parallel_merge_level_minus2) + 2 <= sps.ctb_log2_size_y()
            && self.log2_max_transform_skip_block_size_minus2 <= max_tb_log2_minus2
            && (self.cross_component_prediction_enabled_flag == 0 || sps.chroma_array_type() == 3)
            && taken(self.num_tile_columns_minus1, &self.column_width_minus1)
                <= sps.pic_width_in_ctbs_y()
            && taken(self.num_tile_rows_minus1, &self.row_height_minus1)
                <= sps.pic_height_in_ctbs_y();
        if !fits {
            return Err(Error::Demux(format!(
                "H.265 PPS id {} does not fit SPS id {}",
                self.pps_pic_parameter_set_id, sps.sps_seq_parameter_set_id
            )));
        }
        Ok(())
    }
}

/// `pic_parameter_set_rbsp()` (7.3.2.3.1), with its NAL unit header. `sps`
/// is the set `pps_seq_parameter_set_id` names, if it has come.
pub fn parse_pps(
    nal: &[u8],
    sps: Option<&Sps>,
    trace: bool,
) -> Result<(Pps, Vec<Field>), Error> {
    let mut bits = Bits::new(nal, trace);
    let bits = &mut bits;
    let mut pps = Pps { nal_unit_header: parse_nal_header(bits, Some(34))?, ..Pps::default() };
    pps.pps_pic_parameter_set_id =
        bits.ue_in("pps_pic_parameter_set_id", &[], 0..=MAX_PPS_COUNT as u32 - 1)? as u8;
    pps.pps_seq_parameter_set_id =
        bits.ue_in("pps_seq_parameter_set_id", &[], 0..=MAX_SPS_COUNT as u32 - 1)? as u8;
    let sps = sps.ok_or_else(|| {
        Error::Demux(format!("SPS id {} not available", pps.pps_seq_parameter_set_id))
    })?;

    pps.dependent_slice_segments_enabled_flag =
        bits.flag("dependent_slice_segments_enabled_flag")?;
    pps.output_flag_present_flag = bits.flag("output_flag_present_flag")?;
    pps.num_extra_slice_header_bits = bits.u(3, "num_extra_slice_header_bits")? as u8;
    pps.sign_data_hiding_enabled_flag = bits.flag("sign_data_hiding_enabled_flag")?;
    pps.cabac_init_present_flag = bits.flag("cabac_init_present_flag")?;
    pps.num_ref_idx_l0_default_active_minus1 =
        bits.ue_in("num_ref_idx_l0_default_active_minus1", &[], 0..=14)? as u8;
    pps.num_ref_idx_l1_default_active_minus1 =
        bits.ue_in("num_ref_idx_l1_default_active_minus1", &[], 0..=14)? as u8;
    let qp_bd_offset_y = 6 * i32::from(sps.bit_depth_luma_minus8);
    pps.init_qp_minus26 =
        bits.se_in("init_qp_minus26", &[], -(26 + qp_bd_offset_y)..=25)? as i8;
    pps.constrained_intra_pred_flag = bits.flag("constrained_intra_pred_flag")?;
    pps.transform_skip_enabled_flag = bits.flag("transform_skip_enabled_flag")?;
    pps.cu_qp_delta_enabled_flag = bits.flag("cu_qp_delta_enabled_flag")?;
    let cb_depths = u32::from(sps.log2_diff_max_min_luma_coding_block_size);
    if pps.cu_qp_delta_enabled_flag != 0 {
        pps.diff_cu_qp_delta_depth =
            bits.ue_in("diff_cu_qp_delta_depth", &[], 0..=cb_depths)? as u8;
    }
    if sps.chroma_array_type() != 0 {
        pps.pps_cb_qp_offset = bits.se_in("pps_cb_qp_offset", &[], -12..=12)? as i8;
        pps.pps_cr_qp_offset = bits.se_in("pps_cr_qp_offset", &[], -12..=12)? as i8;
    } else {
        // Whatever they are, a decoder shall ignore them.
        bits.se("pps_cb_qp_offset")?;
        bits.se("pps_cr_qp_offset")?;
    }
    pps.pps_slice_chroma_qp_offsets_present_flag =
        bits.flag("pps_slice_chroma_qp_offsets_present_flag")?;
    pps.weighted_pred_flag = bits.flag("weighted_pred_flag")?;
    pps.weighted_bipred_flag = bits.flag("weighted_bipred_flag")?;
    pps.transquant_bypass_enabled_flag = bits.flag("transquant_bypass_enabled_flag")?;
    pps.tiles_enabled_flag = bits.flag("tiles_enabled_flag")?;
    pps.entropy_coding_sync_enabled_flag = bits.flag("entropy_coding_sync_enabled_flag")?;
    // Both inferred to be 1.
    pps.uniform_spacing_flag = 1;
    pps.loop_filter_across_tiles_enabled_flag = 1;
    if pps.tiles_enabled_flag != 0 {
        parse_tiles(bits, sps, &mut pps)?;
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
            pps.pps_beta_offset_div2 = bits.se_in("pps_beta_offset_div2", &[], -6..=6)? as i8;
            pps.pps_tc_offset_div2 = bits.se_in("pps_tc_offset_div2", &[], -6..=6)? as i8;
        }
    }
    pps.pps_scaling_list_data_present_flag = bits.flag("pps_scaling_list_data_present_flag")?;
    if pps.pps_scaling_list_data_present_flag != 0 {
        pps.scaling_list = parse_scaling_list_data(bits)?;
    }
    pps.lists_modification_present_flag = bits.flag("lists_modification_present_flag")?;
    pps.log2_parallel_merge_level_minus2 = bits.ue_in(
        "log2_parallel_merge_level_minus2",
        &[],
        0..=sps.ctb_log2_size_y() - 2,
    )? as u8;
    pps.slice_segment_header_extension_present_flag =
        bits.flag("slice_segment_header_extension_present_flag")?;

    pps.pps_extension_present_flag = bits.flag("pps_extension_present_flag")?;
    if pps.pps_extension_present_flag != 0 {
        parse_extensions(bits, sps, &mut pps)?;
    }
    bits.rbsp_trailing_bits()?;
    Ok((pps, bits.take_trace()))
}

/// The elements under `if( tiles_enabled_flag )`.
fn parse_tiles(bits: &mut Bits, sps: &Sps, pps: &mut Pps) -> Result<(), Error> {
    let (width, height) = (sps.pic_width_in_ctbs_y(), sps.pic_height_in_ctbs_y());
    let columns_minus1 =
        bits.ue_in("num_tile_columns_minus1", &[], 0..=width.min(MAX_TILE_COLS) - 1)?;
    let rows_minus1 =
        bits.ue_in("num_tile_rows_minus1", &[], 0..=height.min(MAX_TILE_ROWS) - 1)?;
    if columns_minus1 == 0 && rows_minus1 == 0 {
        return Err(Error::Demux("H.265 tiles are enabled for a single tile".into()));
    }
    pps.num_tile_columns_minus1 = columns_minus1 as u8;
    pps.num_tile_rows_minus1 = rows_minus1 as u8;
    pps.uniform_spacing_flag = bits.flag("uniform_spacing_flag")?;
    if pps.uniform_spacing_flag == 0 {
        pps.column_width_minus1 = tile_sizes(bits, "column_width_minus1", columns_minus1, width)?;
        pps.row_height_minus1 = tile_sizes(bits, "row_height_minus1", rows_minus1, height)?;
    }
    pps.loop_filter_across_tiles_enabled_flag =
        bits.flag("loop_filter_across_tiles_enabled_flag")?;
    Ok(())
}

/// The widths or heights, less 1, of the first `count` tiles out of
/// `count + 1` that share `total` coding tree blocks. Every tile has at
/// least one (equations 7-37 and 7-38 and the text after them).
fn tile_sizes(
    bits: &mut Bits,
    name: &'static str,
    count: u32,
    total: u32,
) -> Result<Vec<u16>, Error> {
    let mut left = total;
    (0..count)
        .map(|i| {
            // One for this tile, and one for each of the tiles after it.
            let most = left - 1 - (count - i);
            let size_minus1 = bits.ue_in(name, &[i as usize], 0..=most)?;
            left -= size_minus1 + 1;
            Ok(size_minus1 as u16)
        })
        .collect()
}

/// The elements under `if( pps_extension_present_flag )` and the extensions
/// they announce.
fn parse_extensions(bits: &mut Bits, sps: &Sps, pps: &mut Pps) -> Result<(), Error> {
    pps.pps_range_extension_flag = bits.flag("pps_range_extension_flag")?;
    pps.pps_multilayer_extension_flag = bits.flag("pps_multilayer_extension_flag")?;
    pps.pps_3d_extension_flag = bits.flag("pps_3d_extension_flag")?;
    pps.pps_scc_extension_flag = bits.flag("pps_scc_extension_flag")?;
    pps.pps_extension_4bits = bits.u(4, "pps_extension_4bits")? as u8;
    if pps.pps_range_extension_flag != 0 {
        parse_range_extension(bits, sps, pps)?;
    }
    if pps.pps_multilayer_extension_flag != 0 || pps.pps_3d_extension_flag != 0 {
        // Annexes F and I: nothing in them is for the base layer, so they
        // are skipped unread. What could follow them is then lost, which
        // matters for the screen content extension only.
        if pps.pps_scc_extension_flag != 0 {
            return Err(Error::Demux(
                "H.265 PPS has a screen content extension behind one for more layers".into(),
            ));
        }
        return bits.extension_data();
    }
    if pps.pps_scc_extension_flag != 0 {
        parse_scc_extension(bits, sps, pps)?;
    }
    if pps.pps_extension_4bits != 0 {
        bits.extension_data()?;
    }
    Ok(())
}

/// `pps_range_extension()` (7.3.2.3.2).
fn parse_range_extension(bits: &mut Bits, sps: &Sps, pps: &mut Pps) -> Result<(), Error> {
    let chroma_4_4_4 = u32::from(sps.chroma_array_type() == 3);
    let has_chroma = u32::from(sps.chroma_array_type() != 0);
    if pps.transform_skip_enabled_flag != 0 {
        let max_tb_log2_minus2 = u32::from(
            sps.log2_min_luma_transform_block_size_minus2
                + sps.log2_diff_max_min_luma_transform_block_size,
        );
        pps.log2_max_transform_skip_block_size_minus2 =
            bits.ue_in("log2_max_transform_skip_block_size_minus2", &[], 0..=max_tb_log2_minus2)?
                as u8;
    }
    pps.cross_component_prediction_enabled_flag =
        bits.u_in(1, "cross_component_prediction_enabled_flag", &[], 0..=chroma_4_4_4)? as u8;
    pps.chroma_qp_offset_list_enabled_flag =
        bits.u_in(1, "chroma_qp_offset_list_enabled_flag", &[], 0..=has_chroma)? as u8;
    if pps.chroma_qp_offset_list_enabled_flag != 0 {
        let cb_depths = u32::from(sps.log2_diff_max_min_luma_coding_block_size);
        pps.diff_cu_chroma_qp_offset_depth =
            bits.ue_in("diff_cu_chroma_qp_offset_depth", &[], 0..=cb_depths)? as u8;
        pps.chroma_qp_offset_list_len_minus1 =
            bits.ue_in("chroma_qp_offset_list_len_minus1", &[], 0..=5)? as u8;
        for i in 0..=usize::from(pps.chroma_qp_offset_list_len_minus1) {
            pps.cb_qp_offset_list.push(bits.se_in("cb_qp_offset_list", &[i], -12..=12)? as i8);
            pps.cr_qp_offset_list.push(bits.se_in("cr_qp_offset_list", &[i], -12..=12)? as i8);
        }
    }
    // Max( 0, BitDepth - 10 ).
    let luma = u32::from(sps.bit_depth_luma_minus8.saturating_sub(2));
    let chroma = u32::from(sps.bit_depth_chroma_minus8.saturating_sub(2));
    pps.log2_sao_offset_scale_luma =
        bits.ue_in("log2_sao_offset_scale_luma", &[], 0..=luma)? as u8;
    pps.log2_sao_offset_scale_chroma =
        bits.ue_in("log2_sao_offset_scale_chroma", &[], 0..=chroma)? as u8;
    Ok(())
}

/// `pps_scc_extension()` (7.3.2.3.3).
fn parse_scc_extension(bits: &mut Bits, sps: &Sps, pps: &mut Pps) -> Result<(), Error> {
    let curr_pic_ref = u32::from(sps.sps_curr_pic_ref_enabled_flag);
    pps.pps_curr_pic_ref_enabled_flag =
        bits.u_in(1, "pps_curr_pic_ref_enabled_flag", &[], 0..=curr_pic_ref)? as u8;
    let chroma_4_4_4 = u32::from(sps.chroma_array_type() == 3);
    pps.residual_adaptive_colour_transform_enabled_flag = bits.u_in(
        1,
        "residual_adaptive_colour_transform_enabled_flag",
        &[],
        0..=chroma_4_4_4,
    )? as u8;
    if pps.residual_adaptive_colour_transform_enabled_flag != 0 {
        pps.pps_slice_act_qp_offsets_present_flag =
            bits.flag("pps_slice_act_qp_offsets_present_flag")?;
        // The offsets themselves, less 5 and 3, are within -12..=12.
        pps.pps_act_y_qp_offset_plus5 =
            bits.se_in("pps_act_y_qp_offset_plus5", &[], -7..=17)? as i8;
        pps.pps_act_cb_qp_offset_plus5 =
            bits.se_in("pps_act_cb_qp_offset_plus5", &[], -7..=17)? as i8;
        pps.pps_act_cr_qp_offset_plus3 =
            bits.se_in("pps_act_cr_qp_offset_plus3", &[], -9..=15)? as i8;
    }
    pps.pps_palette_predictor_initializers_present_flag =
        bits.flag("pps_palette_predictor_initializers_present_flag")?;
    if pps.pps_palette_predictor_initializers_present_flag != 0 {
        // PaletteMaxPredictorSize, 0 when there are no palettes.
        let most = u32::from(sps.palette_max_size) + u32::from(sps.delta_palette_max_predictor_size);
        let entries = bits.ue_in("pps_num_palette_predictor_initializers", &[], 0..=most)?;
        if entries > 0 {
            let monochrome = bits.flag("monochrome_palette_flag")? != 0;
            if monochrome != (sps.chroma_format_idc == 0) {
                return Err(Error::Demux("H.265 palette and picture differ in chroma".into()));
            }
            let luma = u32::from(sps.bit_depth_luma_minus8);
            let chroma = u32::from(sps.bit_depth_chroma_minus8);
            bits.ue_in("luma_bit_depth_entry_minus8", &[], luma..=luma)?;
            if !monochrome {
                bits.ue_in("chroma_bit_depth_entry_minus8", &[], chroma..=chroma)?;
            }
            for comp in 0..if monochrome { 1 } else { 3 } {
                let depth = 8 + if comp == 0 { luma } else { chroma } as usize;
                for i in 0..entries as usize {
                    let value =
                        bits.u_subs(depth, "pps_palette_predictor_initializer", &[comp, i])?;
                    pps.pps_palette_predictor_initializer[comp].push(value as u16);
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::test_bits::BitWriter;
    use super::*;

    /// 4:4:4 in 8 and 12 bits, 640x384 in coding tree blocks of 64x64, with
    /// the screen content tools a PPS can switch on.
    fn sps() -> Sps {
        Sps {
            chroma_format_idc: 3,
            pic_width_in_luma_samples: 640,
            pic_height_in_luma_samples: 384,
            bit_depth_chroma_minus8: 4,
            log2_diff_max_min_luma_coding_block_size: 3,
            log2_diff_max_min_luma_transform_block_size: 3,
            sps_curr_pic_ref_enabled_flag: 1,
            palette_mode_enabled_flag: 1,
            palette_max_size: 2,
            delta_palette_max_predictor_size: 1,
            ..Sps::default()
        }
    }

    /// A PPS in three parts: `tools` writes from `transform_skip_enabled_flag`
    /// to `entropy_coding_sync_enabled_flag` and the tiles.
    fn parse(tools: &dyn Fn(&mut BitWriter), end: &dyn Fn(&mut BitWriter)) -> Result<Pps, Error> {
        let mut w = BitWriter::new();
        w.ue(3).ue(0).bit(1).bit(1).u(3, 5).bit(1).bit(1).ue(2).ue(14).se(-4).bit(1);
        tools(&mut w);
        w.bit(1).bit(1).bit(1).bit(0).se(-6).se(5).bit(0).bit(1).ue(4).bit(1);
        end(&mut w);
        parse_pps(&w.trailing().nal(34), Some(&sps()), false).map(|(pps, _)| pps)
    }

    fn no_tools(w: &mut BitWriter) {
        w.bit(1).bit(1).ue(3).se(-12).se(12).bit(1).bit(1).bit(0).bit(1).bit(0).bit(0);
    }

    fn no_extension(w: &mut BitWriter) {
        w.bit(0);
    }

    #[test]
    fn every_element_lands_in_its_field() {
        let pps = parse(&no_tools, &no_extension).unwrap();
        assert_eq!((pps.pps_pic_parameter_set_id, pps.num_extra_slice_header_bits), (3, 5));
        assert_eq!(pps.num_ref_idx_l0_default_active_minus1, 2);
        assert_eq!(pps.num_ref_idx_l1_default_active_minus1, 14);
        assert_eq!((pps.init_qp_minus26, pps.diff_cu_qp_delta_depth), (-4, 3));
        assert_eq!((pps.pps_cb_qp_offset, pps.pps_cr_qp_offset), (-12, 12));
        assert_eq!((pps.weighted_pred_flag, pps.weighted_bipred_flag), (1, 0));
        assert_eq!((pps.uniform_spacing_flag, pps.loop_filter_across_tiles_enabled_flag), (1, 1));
        assert_eq!((pps.pps_beta_offset_div2, pps.pps_tc_offset_div2), (-6, 5));
        assert_eq!(pps.deblocking_filter_override_enabled_flag, 1);
        assert_eq!((pps.lists_modification_present_flag, pps.log2_parallel_merge_level_minus2), (1, 4));
        assert_eq!(pps.slice_segment_header_extension_present_flag, 1);
    }

    /// Columns out of 10 and rows out of 6 coding tree blocks.
    fn tiles(columns: &[u32], rows: &[u32]) -> Result<Pps, Error> {
        parse(
            &|w| {
                w.bit(0).bit(0).se(0).se(0).u(4, 0).bit(1).bit(0);
                w.ue(columns.len() as u32).ue(rows.len() as u32).bit(0);
                columns.iter().chain(rows).for_each(|&size| {
                    w.ue(size - 1);
                });
                w.bit(0);
            },
            &no_extension,
        )
    }

    #[test]
    fn every_tile_has_a_coding_tree_block() {
        let pps = tiles(&[3, 6], &[5]).unwrap();
        assert_eq!((pps.num_tile_columns_minus1, pps.num_tile_rows_minus1), (2, 1));
        assert_eq!((&pps.column_width_minus1[..], &pps.row_height_minus1[..]), (&[2, 5][..], &[4][..]));
        assert_eq!(pps.loop_filter_across_tiles_enabled_flag, 0);
        assert!(tiles(&[3, 7], &[]).is_err());
        assert!(tiles(&[8, 1], &[]).is_ok());
        assert!(tiles(&[9, 1], &[]).is_err());
        assert!(tiles(&[1; 9], &[1; 5]).is_ok());
        assert!(tiles(&[1; 10], &[]).is_err());
        assert!(tiles(&[], &[1; 6]).is_err());
        // One tile is not a use of tiles.
        assert!(tiles(&[], &[]).is_err());
    }

    #[test]
    fn a_pps_does_not_fit_every_sps() {
        let pps = tiles(&[3, 6], &[5]).unwrap();
        let sized = |width, height| Sps {
            pic_width_in_luma_samples: width,
            pic_height_in_luma_samples: height,
            ..sps()
        };
        assert!(pps.check_fits(&sized(640, 384)).is_ok());
        assert!(pps.check_fits(&sized(577, 321)).is_ok());
        assert!(pps.check_fits(&sized(576, 384)).is_err());
        assert!(pps.check_fits(&sized(640, 320)).is_err());
        let pps = parse(&no_tools, &no_extension).unwrap();
        let small_blocks = Sps { log2_diff_max_min_luma_coding_block_size: 2, ..sps() };
        assert!(pps.check_fits(&sps()).is_ok());
        assert!(pps.check_fits(&small_blocks).is_err());
    }

    fn extension(edit: &dyn Fn(&mut BitWriter)) -> Result<Pps, Error> {
        parse(&no_tools, &|w| {
            w.bit(1);
            edit(w);
        })
    }

    #[test]
    fn range_extension_elements() {
        let range = |skip: u32, offsets: &[(i32, i32)], sao: (u32, u32)| {
            extension(&|w| {
                w.u(8, 0b1000_0000).ue(skip).bit(1).bit(1).ue(2).ue(offsets.len() as u32 - 1);
                offsets.iter().for_each(|&(cb, cr)| {
                    w.se(cb).se(cr);
                });
                w.ue(sao.0).ue(sao.1);
            })
        };
        let pps = range(3, &[(-12, 1), (2, 12)], (0, 2)).unwrap();
        assert_eq!(pps.log2_max_transform_skip_block_size_minus2, 3);
        assert_eq!(pps.cross_component_prediction_enabled_flag, 1);
        assert_eq!(pps.diff_cu_chroma_qp_offset_depth, 2);
        assert_eq!((pps.cb_qp_offset_list, pps.cr_qp_offset_list), (vec![-12, 2], vec![1, 12]));
        assert_eq!((pps.log2_sao_offset_scale_luma, pps.log2_sao_offset_scale_chroma), (0, 2));
        assert!(range(4, &[(0, 0)], (0, 0)).is_err());
        assert!(range(0, &[(13, 0)], (0, 0)).is_err());
        assert!(range(0, &[(0, 0); 6], (0, 0)).is_ok());
        assert!(range(0, &[(0, 0); 7], (0, 0)).is_err());
        // Samples of 8 bits have no scale, those of 12 up to 2.
        assert!(range(0, &[(0, 0)], (1, 0)).is_err());
        assert!(range(0, &[(0, 0)], (0, 3)).is_err());
    }

    #[test]
    fn screen_content_extension_elements() {
        let pps = extension(&|w| {
            w.u(8, 0b0001_0000).bit(1).bit(1).bit(1).se(-7).se(17).se(15);
            w.bit(1).ue(2).bit(0).ue(0).ue(4);
            w.u(8, 9).u(8, 255).u(12, 4095).u(12, 1).u(12, 2).u(12, 3);
        })
        .unwrap();
        assert_eq!(pps.pps_curr_pic_ref_enabled_flag, 1);
        assert_eq!(pps.pps_slice_act_qp_offsets_present_flag, 1);
        assert_eq!((pps.pps_act_y_qp_offset_plus5, pps.pps_act_cb_qp_offset_plus5), (-7, 17));
        assert_eq!(pps.pps_act_cr_qp_offset_plus3, 15);
        let palette = [vec![9, 255], vec![4095, 1], vec![2, 3]];
        assert_eq!(pps.pps_palette_predictor_initializer, palette);
        // Four entries, where the SPS allows three.
        assert!(extension(&|w| {
            w.u(8, 0b0001_0000).bit(0).bit(0).bit(1).ue(4).bit(0).ue(0).ue(4).u(32, 0).u(32, 0);
        })
        .is_err());
        // Bit depths other than those of the pictures.
        assert!(extension(&|w| {
            w.u(8, 0b0001_0000).bit(0).bit(0).bit(1).ue(1).bit(0).ue(0).ue(3).u(32, 0);
        })
        .is_err());
    }

    #[test]
    fn extensions_for_other_layers_are_skipped() {
        for flags in [0b0100_0000, 0b0010_0000, 0b0110_1111, 0b0000_0001] {
            let pps = extension(&|w| {
                w.u(8, flags).u(17, 0x1_2345);
            })
            .unwrap();
            assert_eq!(pps.pps_curr_pic_ref_enabled_flag, 0);
        }
        assert!(extension(&|w| {
            w.u(8, 0b0101_0000).u(17, 0);
        })
        .is_err());
    }
}
