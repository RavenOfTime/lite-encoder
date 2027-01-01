//! Writes whole streams for the tests, with any mix of tools in them. Encoders
//! that can be had use hardly any of the range extension.
//!
//! Written from ITU-T H.265 (09/2023), clauses 7.3.1 to 7.3.6. What is in the
//! slices comes from `slice_writer.rs`.

use super::noise::Noise;
use super::slice_data::Settings;
use super::slice_writer::{Expected, PictureWriter, Written};
use super::tiles::TileLayout;
use crate::codec::h265::params::{ParameterSets, Pps, Sps};
use crate::codec::h265::slice::{SliceHeader, SLICE_I, SLICE_P};
use crate::codec::h265::test_bits::BitWriter;

/// What a stream is like.
#[derive(Clone, Copy, Debug)]
pub struct Kind {
    pub chroma_format_idc: u8,
    pub bit_depths: [u32; 2],
    /// Has any mix of the tools of the range extension.
    pub extended: bool,
    /// Has only what ffmpeg knows and takes as the standard has it, see
    /// [`make_comparable`].
    pub comparable: bool,
}

impl Kind {
    /// 4:2:0 as in the Main and Main 10 profiles.
    pub fn plain(bit_depths: [u32; 2]) -> Kind {
        Kind { chroma_format_idc: 1, bit_depths, extended: false, comparable: false }
    }
}

/// Takes out what ffmpeg does not know: extended precision and aligned bypass
/// bins are never there to begin with. And what it takes in another way than
/// the standard, version 8.1 at least:
///
/// * Wavefronts within tiles, where it takes over contexts by the width of the
///   picture and not of the tile (9.3.1).
/// * Constrained intra prediction, which changes even pictures without inter
///   prediction there.
/// * Sample adaptive offset of chroma in lossless blocks, some of which it does
///   not leave alone (8.7.3.2).
/// * The filter for the edges of luma blocks predicted straight across or down,
///   which lossless blocks do without when they can have differences of samples
///   implicitly (8.4.4.2.6).
/// * The rotation of lossless blocks (equation 8-297).
/// * Residual samples that need more than 16 bits, which wrap around. There are
///   none in streams that make sense, see [`PictureWriter::moderate`]. With
///   cross-component prediction any block of more than 8 bits can have them.
/// * Offsets of weighted prediction with high precision. It says so itself.
/// * `cu_chroma_qp_offset_idx`, which it reads as if there were always six
///   entries to choose from (table 9-43).
/// * Sample adaptive offset of 4:2:0 chroma with coding tree blocks of 16x16.
///   Now and then it compares with a sample of the next block to the right that
///   is still to be deblocked.
/// * Slices of a picture that differ in
///   `slice_loop_filter_across_slices_enabled_flag`. 8.7.3.2 asks for that of
///   the later slice, which can be the one of the neighbour.
///
/// Offset, levels and slices are up to [`write_picture`].
fn make_comparable(sps: &mut Sps, pps: &mut Pps) {
    pps.constrained_intra_pred_flag = 0;
    if pps.entropy_coding_sync_enabled_flag != 0 {
        pps.tiles_enabled_flag = 0;
        pps.num_tile_columns_minus1 = 0;
        pps.num_tile_rows_minus1 = 0;
    }
    if pps.transquant_bypass_enabled_flag != 0 {
        sps.implicit_rdpcm_enabled_flag = 0;
        sps.transform_skip_rotation_enabled_flag = 0;
    }
    if sps.bit_depth_luma_minus8 != 0 {
        pps.cross_component_prediction_enabled_flag = 0;
    }
    if sps.log2_min_luma_coding_block_size_minus3 + sps.log2_diff_max_min_luma_coding_block_size == 1
        && sps.chroma_format_idc == 1
    {
        sps.sample_adaptive_offset_enabled_flag = 0;
    }
    sps.high_precision_offsets_enabled_flag = 0;
    if pps.chroma_qp_offset_list_len_minus1 < 5 {
        pps.chroma_qp_offset_list_len_minus1 = 0;
        pps.cb_qp_offset_list.truncate(1);
        pps.cr_qp_offset_list.truncate(1);
    }
}

/// Parameter sets with any mix of the tools of I and P slices.
pub fn parameter_sets(noise: &mut Noise, kind: Kind) -> (Sps, Pps) {
    let bit_depths = kind.bit_depths;
    let mut flag = || noise.between(0, 1) as u8;
    let mut pps = Pps {
        sign_data_hiding_enabled_flag: flag(),
        constrained_intra_pred_flag: flag(),
        transform_skip_enabled_flag: flag(),
        cu_qp_delta_enabled_flag: flag(),
        transquant_bypass_enabled_flag: flag(),
        entropy_coding_sync_enabled_flag: flag(),
        loop_filter_across_tiles_enabled_flag: flag(),
        cabac_init_present_flag: flag(),
        weighted_pred_flag: flag(),
        uniform_spacing_flag: 1,
        ..Pps::default()
    };
    let wants_tiles = flag() != 0;
    let mut sps = Sps {
        chroma_format_idc: kind.chroma_format_idc,
        bit_depth_luma_minus8: bit_depths[0] as u8 - 8,
        bit_depth_chroma_minus8: bit_depths[1] as u8 - 8,
        scaling_list_enabled_flag: flag(),
        sps_scaling_list_data_present_flag: flag(),
        amp_enabled_flag: flag(),
        sample_adaptive_offset_enabled_flag: flag(),
        pcm_enabled_flag: flag(),
        pcm_loop_filter_disabled_flag: flag(),
        sps_temporal_mvp_enabled_flag: flag(),
        strong_intra_smoothing_enabled_flag: flag(),
        ..Sps::default()
    };
    if kind.extended {
        sps.transform_skip_rotation_enabled_flag = flag();
        sps.transform_skip_context_enabled_flag = flag();
        sps.implicit_rdpcm_enabled_flag = flag();
        sps.explicit_rdpcm_enabled_flag = flag();
        sps.intra_smoothing_disabled_flag = flag();
        sps.high_precision_offsets_enabled_flag = flag();
        sps.persistent_rice_adaptation_enabled_flag = flag();
        if kind.chroma_format_idc == 3 {
            pps.cross_component_prediction_enabled_flag = flag();
        }
        if kind.chroma_format_idc != 0 {
            pps.chroma_qp_offset_list_enabled_flag = flag();
        }
    }
    if kind.extended && !kind.comparable {
        sps.extended_precision_processing_flag = flag();
        sps.cabac_bypass_alignment_enabled_flag = flag();
    }
    let log2_ctb = noise.between(4, 6) as u8;
    let log2_min_cb = noise.between(3, i32::from(log2_ctb)) as u8;
    let log2_min_tb = noise.between(2, i32::from(log2_min_cb - 1)) as u8;
    // Transform blocks are at most as large as coding tree blocks and
    // at least a quarter of 64.
    let log2_max_tb =
        noise.between(i32::from(log2_min_tb.max(log2_ctb - 2)), i32::from(log2_ctb.min(5))) as u8;
    sps.log2_min_luma_coding_block_size_minus3 = log2_min_cb - 3;
    sps.log2_diff_max_min_luma_coding_block_size = log2_ctb - log2_min_cb;
    sps.log2_min_luma_transform_block_size_minus2 = log2_min_tb - 2;
    sps.log2_diff_max_min_luma_transform_block_size = log2_max_tb - log2_min_tb;
    let most_depth = i32::from(log2_ctb - log2_min_tb);
    sps.max_transform_hierarchy_depth_intra = noise.between(0, most_depth) as u8;
    sps.max_transform_hierarchy_depth_inter = noise.between(0, most_depth) as u8;
    let log2_min_pcm = noise.between(i32::from(log2_min_cb.min(5)), i32::from(log2_ctb.min(5))) as u8;
    sps.log2_min_pcm_luma_coding_block_size_minus3 = log2_min_pcm - 3;
    sps.log2_diff_max_min_pcm_luma_coding_block_size =
        noise.between(0, i32::from(log2_ctb.min(5) - log2_min_pcm)) as u8;
    sps.pcm_sample_bit_depth_luma_minus1 = noise.between(0, bit_depths[0] as i32 - 1) as u8;
    sps.pcm_sample_bit_depth_chroma_minus1 = noise.between(0, bit_depths[1] as i32 - 1) as u8;
    let mut side = || noise.between(1, 160 >> log2_min_cb) as u16 * (1 << log2_min_cb);
    sps.pic_width_in_luma_samples = side();
    sps.pic_height_in_luma_samples = side();
    let cb_depths = i32::from(log2_ctb - log2_min_cb);
    if pps.cu_qp_delta_enabled_flag != 0 {
        pps.diff_cu_qp_delta_depth = noise.between(0, cb_depths) as u8;
    }
    if wants_tiles {
        let most = |ctbs: u32| ctbs.min(3) as i32 - 1;
        pps.num_tile_columns_minus1 = noise.between(0, most(sps.pic_width_in_ctbs_y())) as u8;
        pps.num_tile_rows_minus1 = noise.between(0, most(sps.pic_height_in_ctbs_y())) as u8;
        pps.tiles_enabled_flag = u8::from(pps.num_tile_columns_minus1 + pps.num_tile_rows_minus1 > 0);
    }
    // From `-QpBdOffsetY` on (7.4.3.3.1).
    pps.init_qp_minus26 = noise.between(-26 - 6 * (bit_depths[0] as i32 - 8), 25) as i8;
    if kind.chroma_format_idc != 0 {
        pps.pps_cb_qp_offset = noise.between(-6, 6) as i8;
        pps.pps_cr_qp_offset = noise.between(-6, 6) as i8;
    }
    if kind.extended {
        if pps.transform_skip_enabled_flag != 0 {
            pps.log2_max_transform_skip_block_size_minus2 =
                noise.between(0, i32::from(log2_max_tb) - 2) as u8;
        }
        if pps.chroma_qp_offset_list_enabled_flag != 0 {
            pps.diff_cu_chroma_qp_offset_depth = noise.between(0, cb_depths) as u8;
            pps.chroma_qp_offset_list_len_minus1 = noise.between(0, 5) as u8;
            for _ in 0..=pps.chroma_qp_offset_list_len_minus1 {
                pps.cb_qp_offset_list.push(noise.between(-12, 12) as i8);
                pps.cr_qp_offset_list.push(noise.between(-12, 12) as i8);
            }
        }
        let mut sao_scale = |bits: u32| noise.between(0, bits.saturating_sub(10) as i32) as u8;
        pps.log2_sao_offset_scale_luma = sao_scale(bit_depths[0]);
        pps.log2_sao_offset_scale_chroma = sao_scale(bit_depths[1]);
    }
    if kind.comparable {
        make_comparable(&mut sps, &mut pps);
    }
    (sps, pps)
}

/// Cuts the picture up into slices and slice segments, within the limits of
/// 7.4.7.1, and writes them. With `inter` there are P slices among them. `set`
/// is what `sps` and `pps` make.
pub fn write_picture(
    noise: &mut Noise,
    kind: Kind,
    (sps, pps): (&Sps, &Pps),
    set: &Settings,
    inter: bool,
) -> (Vec<Written>, Expected) {
    let count = set.tiles.ctb_count();
    let starts_row = |rs: usize| set.tiles.tile_start[rs % set.tiles.width] as usize == rs % set.tiles.width;
    let new_tile = |ts: usize| {
        let tile = |ts: usize| set.tiles.tile_id[set.tiles.ts_to_rs[ts] as usize];
        ts == 0 || ts == count || tile(ts) != tile(ts - 1)
    };
    let new_row =
        |ts: usize| new_tile(ts) || (set.entropy_coding_sync && starts_row(set.tiles.ts_to_rs[ts] as usize));
    // Either all tiles belong to one slice, or every slice to one tile.
    let one_slice = noise.between(0, 2) == 0;
    let cut_one_in = [1, 3, 10, 100][noise.between(0, 3) as usize];
    let temporal = noise.between(0, 1) as u8;
    let across_slices = noise.between(0, 1) as u8;
    let mut headers = Vec::new();
    let mut start = 0;
    let mut header = SliceHeader::default();
    // Whether the slice started inside a row, which it must not leave.
    let mut slice_starts_inside = false;
    while start < count {
        let next_after = |is_limit: &dyn Fn(usize) -> bool| (start + 1..=count).find(|&ts| is_limit(ts)).unwrap();
        let mut limit = next_after(if new_row(start) { &new_tile } else { &new_row });
        if one_slice && new_tile(start) && noise.between(0, 1) == 0 {
            // Whole tiles.
            limit = count;
        }
        let end = (start + 1..limit).find(|_| noise.between(1, cut_one_in) == 1).unwrap_or(limit);
        let end = if one_slice && end > next_after(&new_tile) {
            (end..=count).find(|&ts| new_tile(ts)).unwrap()
        } else {
            end
        };
        let dependent = start > 0
            && (one_slice
                || !(new_tile(start) || (slice_starts_inside && new_row(start)))
                    && noise.between(0, 1) == 0);
        if dependent {
            header.dependent_slice_segment_flag = 1;
        } else {
            let has_chroma = set.format.chroma.planes > 1;
            let mut flag = || noise.between(0, 1) as u8;
            let sao = sps.sample_adaptive_offset_enabled_flag;
            let lossless = pps.transquant_bypass_enabled_flag
                | (sps.pcm_enabled_flag & sps.pcm_loop_filter_disabled_flag);
            let chroma_sao = has_chroma && !(kind.comparable && lossless != 0);
            header = SliceHeader {
                slice_type: SLICE_I,
                slice_addr: set.tiles.ts_to_rs[start],
                slice_sao_luma_flag: sao & flag(),
                slice_sao_chroma_flag: sao & flag() & u8::from(chroma_sao),
                slice_deblocking_filter_disabled_flag: flag(),
                slice_loop_filter_across_slices_enabled_flag: flag(),
                slice_beta_offset_div2: noise.between(-6, 6) as i8,
                slice_tc_offset_div2: noise.between(-6, 6) as i8,
                slice_qp_delta: (noise.between(-6 * (set.format.bit_depths[0] as i32 - 8), 51) - set.init_qp) as _,
                ..SliceHeader::default()
            };
            if kind.comparable {
                header.slice_loop_filter_across_slices_enabled_flag = across_slices;
                // A slice without filters does not code the flag, and it is 1.
                if header.slice_sao_luma_flag | header.slice_sao_chroma_flag | across_slices == 0 {
                    header.slice_deblocking_filter_disabled_flag = 0;
                }
            }
            if has_chroma {
                header.slice_cb_qp_offset = noise.between(-6, 6) as i8;
                header.slice_cr_qp_offset = noise.between(-6, 6) as i8;
            }
            if !set.tools.chroma_qp_offsets.is_empty() {
                header.cu_chroma_qp_offset_enabled_flag = noise.between(0, 1) as u8;
            }
            if inter {
                header.slice_temporal_mvp_enabled_flag = temporal & sps.sps_temporal_mvp_enabled_flag;
                if noise.between(0, 3) > 0 {
                    header.slice_type = SLICE_P;
                    header.five_minus_max_num_merge_cand = noise.between(0, 4) as u8;
                    header.cabac_init_flag = noise.between(0, 1) as u8 & pps.cabac_init_present_flag;
                    if pps.weighted_pred_flag != 0 {
                        weights(noise, set, &mut header);
                    }
                }
            }
            slice_starts_inside = !new_row(start);
        }
        headers.push((header.clone(), start, end));
        start = end;
    }
    let mut writer = PictureWriter::new(noise, set);
    writer.moderate = kind.comparable;
    let written =
        headers.into_iter().map(|(header, start, end)| writer.slice_segment(header, start, end)).collect();
    (written, writer.expected)
}

/// The elements of `pred_weight_table()` for one reference picture.
fn weights(noise: &mut Noise, set: &Settings, header: &mut SliceHeader) {
    let denominator = noise.between(0, 7);
    header.luma_log2_weight_denom = denominator as u8;
    header.luma_weight_l0_flag = vec![noise.between(0, 1) as u8];
    // As coded, so relative to a weight of 1.
    header.delta_luma_weight_l0 = vec![noise.between(-20, 20) as i8];
    let half_range = set.format.bit_depths.map(|bits| if set.tools.precise_offsets { 1 << (bits - 1) } else { 128 });
    header.luma_offset_l0 = vec![noise.between(-half_range[0], half_range[0] - 1)];
    header.chroma_weight_l0_flag = vec![0];
    if set.format.chroma.planes > 1 {
        header.delta_chroma_log2_weight_denom = noise.between(-denominator, 7 - denominator) as i8;
        header.chroma_weight_l0_flag = vec![noise.between(0, 1) as u8];
        header.delta_chroma_weight_l0 = vec![[0; 2].map(|_: i8| noise.between(-20, 20) as i8)];
        let most = 4 * half_range[1];
        header.chroma_offset_l0 = vec![[0; 2].map(|_: i32| noise.between(-most, most - 1))];
    }
}

/// `profile_tier_level( 1, 0 )`: format range extensions, level 6.2.
fn profile_tier_level(w: &mut BitWriter) {
    w.u(2, 0).bit(0).u(5, 4).u(32, 1 << (31 - 4)).u(4, 0b1001).u(32, 0).u(12, 0).u(8, 186);
}

/// `video_parameter_set_rbsp()` for two pictures, one of which is for
/// reference.
fn vps_nal() -> Vec<u8> {
    let mut w = BitWriter::new();
    w.u(4, 0).bit(1).bit(1).u(6, 0).u(3, 0).bit(1).u(16, 0xffff);
    profile_tier_level(&mut w);
    w.bit(1).ue(1).ue(0).ue(0).u(6, 0).ue(0).bit(0).bit(0);
    w.trailing().nal(32)
}

/// `scaling_list_data()` with any values.
fn scaling_list_data(w: &mut BitWriter, noise: &mut Noise) {
    for size_id in 0..4 {
        for _ in (0..6).step_by(if size_id == 3 { 3 } else { 1 }) {
            if noise.between(0, 3) == 0 {
                // The default list.
                w.bit(0).ue(0);
                continue;
            }
            w.bit(1);
            let mut before = 8;
            let mut difference = |value: i32| {
                let difference = (value - before + 128).rem_euclid(256) - 128;
                before = value;
                difference
            };
            if size_id > 1 {
                let dc = noise.between(1, 255);
                w.se(dc - 8);
                difference(dc);
            }
            for _ in 0..if size_id == 0 { 16 } else { 64 } {
                w.se(difference(noise.between(1, 255)));
            }
        }
    }
}

/// `seq_parameter_set_rbsp()`.
fn sps_nal(noise: &mut Noise, sps: &Sps) -> Vec<u8> {
    let mut bits = BitWriter::new();
    let w = &mut bits;
    let bit = |w: &mut BitWriter, flag: u8| {
        w.bit(flag.into());
    };
    w.u(4, 0).u(3, 0).bit(1);
    profile_tier_level(w);
    w.ue(0).ue(sps.chroma_format_idc.into());
    if sps.chroma_format_idc == 3 {
        w.bit(0);
    }
    w.ue(sps.pic_width_in_luma_samples.into()).ue(sps.pic_height_in_luma_samples.into()).bit(0);
    w.ue(sps.bit_depth_luma_minus8.into()).ue(sps.bit_depth_chroma_minus8.into());
    // A picture order count of 4 bits, and as many pictures as in the VPS.
    w.ue(0).bit(1).ue(1).ue(0).ue(0);
    for size in [
        sps.log2_min_luma_coding_block_size_minus3,
        sps.log2_diff_max_min_luma_coding_block_size,
        sps.log2_min_luma_transform_block_size_minus2,
        sps.log2_diff_max_min_luma_transform_block_size,
        sps.max_transform_hierarchy_depth_inter,
        sps.max_transform_hierarchy_depth_intra,
    ] {
        w.ue(size.into());
    }
    bit(w, sps.scaling_list_enabled_flag);
    if sps.scaling_list_enabled_flag != 0 {
        bit(w, sps.sps_scaling_list_data_present_flag);
        if sps.sps_scaling_list_data_present_flag != 0 {
            scaling_list_data(w, noise);
        }
    }
    bit(w, sps.amp_enabled_flag);
    bit(w, sps.sample_adaptive_offset_enabled_flag);
    bit(w, sps.pcm_enabled_flag);
    if sps.pcm_enabled_flag != 0 {
        w.u(4, sps.pcm_sample_bit_depth_luma_minus1.into());
        w.u(4, sps.pcm_sample_bit_depth_chroma_minus1.into());
        w.ue(sps.log2_min_pcm_luma_coding_block_size_minus3.into());
        w.ue(sps.log2_diff_max_min_pcm_luma_coding_block_size.into());
        bit(w, sps.pcm_loop_filter_disabled_flag);
    }
    // One short-term set, with the picture before.
    w.ue(1).ue(1).ue(0).ue(0).bit(1).bit(0);
    bit(w, sps.sps_temporal_mvp_enabled_flag);
    bit(w, sps.strong_intra_smoothing_enabled_flag);
    // No VUI; then the range extension and no other.
    w.bit(0).bit(1).bit(1).u(7, 0);
    for flag in [
        sps.transform_skip_rotation_enabled_flag,
        sps.transform_skip_context_enabled_flag,
        sps.implicit_rdpcm_enabled_flag,
        sps.explicit_rdpcm_enabled_flag,
        sps.extended_precision_processing_flag,
        sps.intra_smoothing_disabled_flag,
        sps.high_precision_offsets_enabled_flag,
        sps.persistent_rice_adaptation_enabled_flag,
        sps.cabac_bypass_alignment_enabled_flag,
    ] {
        bit(w, flag);
    }
    w.trailing().nal(33)
}

/// `pic_parameter_set_rbsp()`, with dependent slice segments, and offsets of
/// chroma and of the deblocking filter in the slices.
fn pps_nal(sps: &Sps, pps: &Pps) -> Vec<u8> {
    let mut bits = BitWriter::new();
    let w = &mut bits;
    let bit = |w: &mut BitWriter, flag: u8| {
        w.bit(flag.into());
    };
    w.ue(0).ue(0).bit(1).bit(0).u(3, 0);
    bit(w, pps.sign_data_hiding_enabled_flag);
    bit(w, pps.cabac_init_present_flag);
    w.ue(0).ue(0).se(pps.init_qp_minus26.into());
    bit(w, pps.constrained_intra_pred_flag);
    bit(w, pps.transform_skip_enabled_flag);
    bit(w, pps.cu_qp_delta_enabled_flag);
    if pps.cu_qp_delta_enabled_flag != 0 {
        w.ue(pps.diff_cu_qp_delta_depth.into());
    }
    w.se(pps.pps_cb_qp_offset.into()).se(pps.pps_cr_qp_offset.into());
    // pps_slice_chroma_qp_offsets_present_flag
    w.bit(1);
    bit(w, pps.weighted_pred_flag);
    w.bit(0);
    bit(w, pps.transquant_bypass_enabled_flag);
    bit(w, pps.tiles_enabled_flag);
    bit(w, pps.entropy_coding_sync_enabled_flag);
    if pps.tiles_enabled_flag != 0 {
        w.ue(pps.num_tile_columns_minus1.into()).ue(pps.num_tile_rows_minus1.into());
        w.bit(1);
        bit(w, pps.loop_filter_across_tiles_enabled_flag);
    }
    // pps_loop_filter_across_slices_enabled_flag, then
    // deblocking_filter_control_present_flag to pps_tc_offset_div2.
    w.bit(1);
    w.bit(1).bit(1).bit(0).se(0).se(0);
    // No scaling lists, modified reference lists, merge level and header
    // extension; then the range extension and no other.
    w.bit(0).bit(0).ue(0).bit(0);
    w.bit(1).bit(1).u(7, 0);
    if pps.transform_skip_enabled_flag != 0 {
        w.ue(pps.log2_max_transform_skip_block_size_minus2.into());
    }
    assert!(sps.chroma_format_idc == 3 || pps.cross_component_prediction_enabled_flag == 0);
    bit(w, pps.cross_component_prediction_enabled_flag);
    bit(w, pps.chroma_qp_offset_list_enabled_flag);
    if pps.chroma_qp_offset_list_enabled_flag != 0 {
        w.ue(pps.diff_cu_chroma_qp_offset_depth.into()).ue(pps.chroma_qp_offset_list_len_minus1.into());
        for (&cb, &cr) in pps.cb_qp_offset_list.iter().zip(&pps.cr_qp_offset_list) {
            w.se(cb.into()).se(cr.into());
        }
    }
    w.ue(pps.log2_sao_offset_scale_luma.into()).ue(pps.log2_sao_offset_scale_chroma.into());
    w.trailing().nal(34)
}

/// How many bytes each substream takes up in the NAL unit, with its emulation
/// prevention bytes, but for the last one.
fn entry_points(written: &Written) -> Vec<u32> {
    let mut sizes = vec![0];
    let mut zeros = 0;
    for (i, &byte) in written.data.iter().enumerate() {
        if written.substreams.contains(&i) {
            sizes.push(0);
        }
        // A substream never ends in a 0, so it is clear which one the
        // additional byte belongs to.
        let prevented = zeros == 2 && byte <= 3;
        if prevented {
            zeros = 0;
        }
        zeros = if byte == 0 { zeros + 1 } else { 0 };
        *sizes.last_mut().unwrap() += 1 + u32::from(prevented);
    }
    sizes.pop();
    sizes
}

/// `slice_segment_layer_rbsp()` of picture number `poc`, which is an IDR
/// picture when that is 0.
fn slice_nal(sps: &Sps, pps: &Pps, set: &Settings, written: &Written, poc: u32) -> Vec<u8> {
    let sh = &written.header;
    let mut bits = BitWriter::new();
    let w = &mut bits;
    let bit = |w: &mut BitWriter, flag: u8| {
        w.bit(flag.into());
    };
    w.bit(u32::from(written.start == 0));
    if poc == 0 {
        w.bit(0);
    }
    w.ue(0);
    if written.start > 0 {
        bit(w, sh.dependent_slice_segment_flag);
        let count = set.tiles.ctb_count();
        w.u(count.next_power_of_two().ilog2() as usize, set.tiles.ts_to_rs[written.start]);
    }
    if sh.dependent_slice_segment_flag == 0 {
        w.ue(sh.slice_type.into());
        if poc != 0 {
            // The low bits of the picture order count, and the only set of
            // the SPS.
            w.u(4, poc % 16).bit(1);
            if sps.sps_temporal_mvp_enabled_flag != 0 {
                bit(w, sh.slice_temporal_mvp_enabled_flag);
            }
        }
        if sps.sample_adaptive_offset_enabled_flag != 0 {
            bit(w, sh.slice_sao_luma_flag);
            if sps.chroma_format_idc != 0 {
                bit(w, sh.slice_sao_chroma_flag);
            }
        }
        if sh.slice_type == SLICE_P {
            w.bit(0);
            if pps.cabac_init_present_flag != 0 {
                bit(w, sh.cabac_init_flag);
            }
            if pps.weighted_pred_flag != 0 {
                pred_weight_table(w, sps, sh);
            }
            w.ue(sh.five_minus_max_num_merge_cand.into());
        }
        w.se(sh.slice_qp_delta.into());
        w.se(sh.slice_cb_qp_offset.into()).se(sh.slice_cr_qp_offset.into());
        if pps.chroma_qp_offset_list_enabled_flag != 0 {
            bit(w, sh.cu_chroma_qp_offset_enabled_flag);
        }
        w.bit(1);
        bit(w, sh.slice_deblocking_filter_disabled_flag);
        if sh.slice_deblocking_filter_disabled_flag == 0 {
            w.se(sh.slice_beta_offset_div2.into()).se(sh.slice_tc_offset_div2.into());
        }
        if sh.slice_sao_luma_flag | sh.slice_sao_chroma_flag != 0 || sh.slice_deblocking_filter_disabled_flag == 0 {
            bit(w, sh.slice_loop_filter_across_slices_enabled_flag);
        }
    }
    if pps.tiles_enabled_flag | pps.entropy_coding_sync_enabled_flag != 0 {
        let sizes = entry_points(written);
        w.ue(sizes.len() as u32);
        if !sizes.is_empty() {
            w.ue(23);
            for size in sizes {
                w.u(24, size - 1);
            }
        }
    }
    w.trailing();
    for &byte in &written.data {
        w.u(8, byte.into());
    }
    w.nal(if poc == 0 { 19 } else { 1 })
}

/// `pred_weight_table()` for one reference picture.
fn pred_weight_table(w: &mut BitWriter, sps: &Sps, sh: &SliceHeader) {
    w.ue(sh.luma_log2_weight_denom.into());
    if sps.chroma_format_idc != 0 {
        w.se(sh.delta_chroma_log2_weight_denom.into());
    }
    w.bit(sh.luma_weight_l0_flag[0].into());
    if sps.chroma_format_idc != 0 {
        w.bit(sh.chroma_weight_l0_flag[0].into());
    }
    if sh.luma_weight_l0_flag[0] != 0 {
        w.se(sh.delta_luma_weight_l0[0].into()).se(sh.luma_offset_l0[0]);
    }
    if sh.chroma_weight_l0_flag[0] != 0 {
        for (&weight, &offset) in sh.delta_chroma_weight_l0[0].iter().zip(&sh.chroma_offset_l0[0]) {
            w.se(weight.into()).se(offset);
        }
    }
}

/// An IDR picture and others that predict from the one before, as the NAL units
/// of each access unit.
pub fn stream(noise: &mut Noise, kind: Kind, pictures: u32) -> Vec<Vec<Vec<u8>>> {
    let (sps, pps) = parameter_sets(noise, kind);
    let heads = vec![vps_nal(), sps_nal(noise, &sps), pps_nal(&sps, &pps)];
    // From here on as a decoder understands them.
    let mut sets = ParameterSets::new();
    for nal in &heads {
        sets.parse_nal(nal).unwrap();
    }
    let (sps, pps) = (sets.sps[0].as_ref().unwrap(), sets.pps[0].as_ref().unwrap());
    let set = Settings::new(sps, pps, TileLayout::new(sps, pps).unwrap());
    let mut units = Vec::new();
    for poc in 0..pictures {
        let (segments, _) = write_picture(noise, kind, (sps, pps), &set, poc > 0);
        let mut unit = if poc == 0 { heads.clone() } else { Vec::new() };
        unit.extend(segments.iter().map(|written| slice_nal(sps, pps, &set, written, poc)));
        units.push(unit);
    }
    units
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    use super::*;
    use crate::codec::flac::md5::Md5;
    use crate::codec::h265::decoder::{Outcome, PictureDecoder};

    const fn range(chroma_format_idc: u8, bits: u32) -> Kind {
        Kind { chroma_format_idc, bit_depths: [bits; 2], extended: true, comparable: true }
    }

    const fn all(chroma_format_idc: u8, bit_depths: [u32; 2]) -> Kind {
        Kind { chroma_format_idc, bit_depths, extended: true, comparable: false }
    }

    /// The samples of all pictures of a stream, plane after plane, with two
    /// bytes for those of more than 8 bits, the low one first.
    fn decoded(units: &[Vec<Vec<u8>>], threads: usize) -> Result<Vec<u8>, String> {
        let mut out = Vec::new();
        let mut note = |outcome: Result<Outcome, crate::Error>| {
            let two = |planes: &[Vec<u16>]| planes.iter().flatten().flat_map(|s| s.to_le_bytes()).collect();
            let bytes: Vec<u8> = match outcome.map_err(|error| error.to_string())? {
                Outcome::Picture(picture) => picture.frame.planes.concat(),
                Outcome::DeepPicture(picture) => two(&picture.frame.planes),
                Outcome::PlanarPicture(picture) if picture.frame.bits > 8 => two(&picture.frame.planes),
                Outcome::PlanarPicture(picture) => {
                    picture.frame.planes.iter().flatten().map(|&s| s as u8).collect()
                }
                Outcome::NoPicture | Outcome::SkippedRasl => return Err("no picture".to_string()),
            };
            out.extend(bytes);
            Ok(())
        };
        let mut decoder = PictureDecoder::with_threads(threads);
        for unit in units {
            decoder.start(&unit.iter().map(|nal| &nal[..]).collect::<Vec<_>>());
            while let Some(outcome) = decoder.take_finished() {
                note(outcome)?;
            }
        }
        while let Some(outcome) = decoder.wait() {
            note(outcome)?;
        }
        Ok(out)
    }

    /// Streams of three pictures of up to 160x160 samples with every tool of
    /// the range extension and most of the others, by kind, and the MD5 of all
    /// samples of the streams of a kind.
    ///
    /// The checksums of the first ones are those of what ffmpeg makes of the
    /// same streams. To compare them again, set `LITEENC_TEST_STREAMS` to a
    /// folder: the test writes them there. ffmpeg knows no chroma that is
    /// deeper than luma, extended precision and aligned bypass bins; the last
    /// checksums are those of this decoder at a time when it decoded all 49
    /// conformance streams of the range extension to the bit.
    #[test]
    fn streams_with_every_tool_decode_as_elsewhere() {
        let kinds = [
            (Kind { comparable: true, ..Kind::plain([8, 8]) }, "0a025aad79ec3b0f463a0ddde14efc90"),
            (Kind { comparable: true, ..Kind::plain([10, 10]) }, "bd70a770fdc8638d601b2bd4ea7bab58"),
            (range(0, 8), "7c58884f051b8669b005e7f29fc52399"),
            (range(0, 12), "c5632e00acf9ed65246e5616953e8306"),
            (range(1, 8), "77e8f86202cd0e90a45dc43f8eafa3d8"),
            (range(1, 10), "a32ea76f63d877bc973b367527104a48"),
            (range(1, 12), "10aa66c25906f5e0beb432708aa08d3b"),
            (range(2, 8), "b8d02204f8528322691f64f5031070f2"),
            (range(2, 10), "ce66e9df57269abc08ce2a45950ef081"),
            (range(2, 12), "716e2035fa2ab8c0bf449ec6d15ad018"),
            (range(3, 8), "8ad02dd1618e45b5980a422ada604cda"),
            (range(3, 10), "a2bb1da9be158f58c0ae4240eb4edf20"),
            (range(3, 12), "4c20bb934c66931068d6ee18e96c3e52"),
            (all(0, [16, 16]), "75fd2ac45d851a72659a630c08a528e7"),
            (all(1, [8, 11]), "f8a5df41fdb815831569dd6979239cfe"),
            (all(2, [12, 9]), "1421496cc1b0d4546060a33df515f7e5"),
            (all(2, [16, 16]), "10b2e9b447d3606fc8a4c6e7fda60907"),
            (all(3, [8, 8]), "1e7b059f7c7203575b2a6246ecb25ac4"),
            (all(3, [10, 14]), "8f2404ab39be6b31bc18392db1b7861b"),
            (all(3, [16, 16]), "6d1e153565a25fb84d5f7d0bc06b6eca"),
        ];
        let next = AtomicUsize::new(0);
        let wrong = Mutex::new(Vec::new());
        let work = || {
            loop {
                let number = next.fetch_add(1, Ordering::Relaxed);
                let Some(&(kind, expected)) = kinds.get(number) else { break };
                let found = checksum(kind, number);
                if found != expected {
                    wrong.lock().unwrap().push(format!("{number}, {kind:?}: {found}"));
                }
            }
        };
        std::thread::scope(|scope| (0..4).for_each(|_| drop(scope.spawn(work))));
        let wrong = wrong.into_inner().unwrap();
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// The MD5 of all samples of some streams of a kind.
    fn checksum(kind: Kind, number: usize) -> String {
        let folder = std::env::var_os("LITEENC_TEST_STREAMS").map(std::path::PathBuf::from);
        let mut noise = Noise::new(100 + number as u64);
        let mut md5 = Md5::new();
        for i in 0..6 {
            let units = stream(&mut noise, kind, 3);
            if let Some(folder) = &folder {
                let start_codes = units.iter().flatten().flat_map(|nal| [&[0, 0, 0, 1], &nal[..]].concat());
                let name = format!("{number:02}-{i:02}.265");
                std::fs::write(folder.join(name), start_codes.collect::<Vec<_>>()).unwrap();
            }
            let one = decoded(&units, 1).unwrap_or_else(|error| panic!("{kind:?}, {i}: {error}"));
            assert!(decoded(&units, 3) == Ok(one.clone()), "{kind:?}, {i}: 3 threads");
            md5.update(&one);
        }
        md5.finish().iter().map(|byte| format!("{byte:02x}")).collect()
    }
}
