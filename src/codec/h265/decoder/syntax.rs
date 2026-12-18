//! H.265 slice segment data parsing and reconstruction for I pictures.
//!
//! The syntax follows ffmpeg's `hevcdec.c` and `cabac.c` from
//! `slice_segment_data` down to `residual_coding`. The arithmetic engine is
//! H.264's [`ArithDecoder`], used unchanged; this module supplies H.265's
//! context bases and binarisations.

use crate::Error;
use crate::codec::h264::cabac::ArithDecoder;

use super::contexts::{self, Contexts};
use super::intra;
use super::picture::{
    PictureState, SaoParams, INTRA_ANGULAR_26, INTRA_DC, INTRA_PLANAR,
    SAO_BAND, SAO_EDGE, SAO_NOT_APPLIED, SCAN_DIAG, SCAN_HORIZ, SCAN_VERT,
};
use super::tables;
use super::transform;

/// Map `qp_i` for a chroma component to `QpC` (spec 8.6.1, table 8-10).
fn chroma_qp_mapping(chroma_format_idc: u8, qp_i: i32) -> i32 {
    if chroma_format_idc == 1 {
        if qp_i < 30 {
            qp_i
        } else if qp_i > 43 {
            qp_i - 6
        } else {
            const QP_C: [i32; 14] = [
                29, 30, 31, 32, 33, 33, 34, 34, 35, 35, 36, 36, 37, 37,
            ];
            QP_C[(qp_i - 30) as usize]
        }
    } else if qp_i > 51 {
        51
    } else {
        qp_i
    }
}

/// DC scaling factor for a transform block: 16 unless a 16x16 or 32x32
/// scaling list supplies a DC value (spec 8.6.2).
fn scaling_dc_scale(
    log2_trafo_size: u32,
    matrix_id: usize,
    scaling: &tables::ScalingFactors,
) -> i64 {
    if log2_trafo_size >= 4 {
        let dc_id = (log2_trafo_size as usize).saturating_sub(4);
        if let Some(row) = scaling.dc.get(dc_id) {
            if let Some(&value) = row.get(matrix_id) {
                return i64::from(value);
            }
        }
    }
    16
}

/// Mark a transquant-bypass CU's samples so loop filters (and the
/// deblocking filter) skip them.
fn mark_transquant_bypass(
    pic: &mut PictureState,
    x0: usize,
    y0: usize,
    log2_cb_size: u32,
    bypass: bool,
) {
    if bypass {
        pic.mark_filter_bypass(x0, y0, log2_cb_size);
    }
}

/// The three most probable intra luma modes from the left and above
/// neighbouring modes (spec 8.4.2).
fn mpm_candidates(cand_left: u8, cand_up: u8) -> [u8; 3] {
    let mut candidate = [0u8; 3];
    if cand_left == cand_up {
        if cand_left < 2 {
            candidate[0] = INTRA_PLANAR;
            candidate[1] = INTRA_DC;
            candidate[2] = INTRA_ANGULAR_26;
        } else {
            candidate[0] = cand_left;
            candidate[1] = 2 + ((i32::from(cand_left) - 2 - 1 + 32) & 31) as u8;
            candidate[2] = 2 + ((i32::from(cand_left) - 2 + 1) & 31) as u8;
        }
    } else {
        candidate[0] = cand_left;
        candidate[1] = cand_up;
        if candidate[0] != INTRA_PLANAR && candidate[1] != INTRA_PLANAR {
            candidate[2] = INTRA_PLANAR;
        } else if candidate[0] != INTRA_DC && candidate[1] != INTRA_DC {
            candidate[2] = INTRA_DC;
        } else {
            candidate[2] = INTRA_ANGULAR_26;
        }
    }
    candidate
}

/// Expand a `rem_intra_luma_pred_mode` past the sorted candidate modes
/// (spec 8.4.2).
fn mpm_rem_mode(mut candidate: [u8; 3], mut mode: u8) -> u8 {
    candidate.sort_unstable();
    for &c in &candidate {
        if mode >= c {
            mode += 1;
        }
    }
    mode
}

/// Base value and suffix bit count of `coeff_abs_level_remaining` from its
/// unary prefix (spec 9.3.3.3 and ffmpeg's `cabac.c`).
fn coeff_abs_level_remaining_base(
    prefix: u32,
    rc_rice_param: u32,
) -> Result<(u32, usize), Error> {
    if prefix < 3 {
        Ok((prefix << rc_rice_param, rc_rice_param as usize))
    } else {
        let prefix_minus3 = prefix - 3;
        if prefix == 31 || prefix_minus3 + rc_rice_param > 16 + 6 {
            return Err(Error::Decode(
                "H.265 CABAC_MAX_BIN in coeff_abs_level_remaining".into(),
            ));
        }
        let base = ((1u32 << prefix_minus3) + 2) << rc_rice_param;
        Ok((base, (prefix_minus3 + rc_rice_param) as usize))
    }
}

/// Rice parameter update after a coefficient level (spec 9.3.3.3).
fn rice_param_update(level: i64, rice: u32) -> u32 {
    if level > (3i64 << rice) {
        (rice + 1).min(4)
    } else {
        rice
    }
}

/// Context models and WPP checkpoints that outlive one slice segment but
/// not the picture.
pub struct PictureSyntax {
    pub contexts: Contexts,
    /// Contexts as they were at the end of the previous slice segment.
    pub previous_end: Contexts,
    /// WPP contexts saved after decoding the second CTB of a row, indexed
    /// by the raster address of that CTB.
    pub wpp_saved: Vec<Option<Contexts>>,
}

impl PictureSyntax {
    pub fn new(ctb_count: usize) -> Self {
        PictureSyntax {
            contexts: Contexts::new_intra(26),
            previous_end: Contexts::new_intra(26),
            wpp_saved: vec![None; ctb_count],
        }
    }
}

/// One slice segment's arithmetic decoder and context state.
pub struct SliceDecoder<'a> {
    pub pic: &'a mut PictureState,
    pub syn: &'a mut PictureSyntax,
    pub data: &'a [u8],
    pub dec: ArithDecoder<'a>,
}

impl<'a> SliceDecoder<'a> {
    fn decision(&mut self, index: usize) -> u8 {
        let syn = &mut *self.syn;
        self.dec.decode_decision(syn.contexts.ctx(index))
    }

    fn bypass(&mut self) -> u8 {
        self.dec.decode_bypass()
    }

    fn terminate(&mut self) -> u8 {
        self.dec.decode_terminate()
    }

    /// `DecodeTerminate` followed by the byte-aligned restart of the next
    /// substream (the rule H.264's `raw_block` uses).
    fn restart_substream(&mut self) -> Result<(), Error> {
        let bit = self.dec.bits_read();
        let byte = bit.div_ceil(8);
        let data = self.data;
        self.dec = ArithDecoder::new_at_bit(data, byte * 8).ok_or_else(|| {
            Error::Decode("H.265 slice data ended before its next substream".into())
        })?;
        Ok(())
    }

    // -- Slim syntax elements --------------------------------------------

    fn cu_transquant_bypass_flag(&mut self) -> u8 {
        self.decision(contexts::CU_TRANSQUANT_BYPASS_FLAG)
    }

    fn split_coding_unit_flag(
        &mut self,
        ct_depth: u8,
        x0: usize,
        y0: usize,
    ) -> u8 {
        let ctb_size = self.pic.ctb_size;
        let x0b = x0 & (ctb_size - 1);
        let y0b = y0 & (ctb_size - 1);
        let x_cb = x0 >> self.pic.log2_min_cb;
        let y_cb = y0 >> self.pic.log2_min_cb;
        let min_cb_width = self.pic.min_cb_width;
        let mut depth_left = 0u8;
        let mut depth_top = 0u8;
        if (self.pic.ctb_left_flag || x0b != 0)
            && x_cb > 0
            && y_cb < self.pic.min_cb_height
        {
            depth_left = self.pic.tab_ct_depth[y_cb * min_cb_width + x_cb - 1];
        }
        if (self.pic.ctb_up_flag || y0b != 0)
            && y_cb > 0
            && x_cb < min_cb_width
        {
            depth_top = self.pic.tab_ct_depth[(y_cb - 1) * min_cb_width + x_cb];
        }
        let inc = usize::from(depth_left > ct_depth) + usize::from(depth_top > ct_depth);
        self.decision(contexts::SPLIT_CODING_UNIT_FLAG + inc)
    }

    fn part_mode_intra_min_cb(&mut self) -> bool {
        // 1 is PART_2Nx2N, 0 is PART_NxN for an intra coding unit at
        // minimum size.
        self.decision(contexts::PART_MODE) == 0
    }

    fn split_transform_flag(&mut self, log2_trafo_size: u32) -> u8 {
        let offset = 5usize.saturating_sub(log2_trafo_size as usize);
        self.decision(contexts::SPLIT_TRANSFORM_FLAG + offset)
    }

    fn cbf_luma_flag(&mut self, trafo_depth: u32) -> u8 {
        let inc = if trafo_depth == 0 { 1 } else { 0 };
        self.decision(contexts::CBF_LUMA + inc)
    }

    fn cbf_cb_cr(&mut self, trafo_depth: u32) -> u8 {
        self.decision(contexts::CBF_CB_CR + (trafo_depth as usize).min(4))
    }

    fn transform_skip_flag(&mut self, c_idx: usize) -> u8 {
        self.decision(contexts::TRANSFORM_SKIP_FLAG + usize::from(c_idx != 0))
    }

    fn prev_intra_luma_pred_flag(&mut self) -> u8 {
        self.decision(contexts::PREV_INTRA_LUMA_PRED_FLAG)
    }

    fn mpm_idx(&mut self) -> u8 {
        let mut i = 0u8;
        while i < 2 && self.bypass() != 0 {
            i += 1;
        }
        i
    }

    fn rem_intra_luma_pred_mode(&mut self) -> u8 {
        // Five bypass bits, most significant first.
        self.dec.decode_fixed_bypass(5) as u8
    }

    fn intra_chroma_pred_mode(&mut self) -> u8 {
        if self.decision(contexts::INTRA_CHROMA_PRED_MODE) == 0 {
            return 4;
        }
        let mut ret = self.bypass() << 1;
        ret |= self.bypass();
        ret
    }

    fn cu_qp_delta_abs(&mut self) -> Result<u32, Error> {
        let mut prefix = 0u32;
        let mut inc = 0usize;
        while prefix < 5 && self.decision(contexts::CU_QP_DELTA + inc) != 0 {
            prefix += 1;
            inc = 1;
        }
        let mut suffix = 0u32;
        if prefix >= 5 {
            let mut k = 0u32;
            while k < 7 && self.bypass() != 0 {
                suffix += 1 << k;
                k += 1;
            }
            if k == 7 {
                return Err(Error::Decode("H.265 CABAC_MAX_BIN in cu_qp_delta".into()));
            }
            while k > 0 {
                k -= 1;
                suffix += u32::from(self.bypass()) << k;
            }
        }
        Ok(prefix + suffix)
    }

    fn cu_chroma_qp_offset_idx(&mut self, len_minus1: u8) -> u8 {
        let c_max = 5u8.max(len_minus1);
        let mut i = 0u8;
        while i < c_max && self.decision(contexts::CU_CHROMA_QP_OFFSET_IDX) != 0 {
            i += 1;
        }
        i
    }

    // -- SAO parameters --------------------------------------------------

    fn hls_sao_param(&mut self, x_ctb: usize, y_ctb: usize) -> Result<(), Error> {
        let rx = x_ctb >> self.pic.log2_ctb;
        let ry = y_ctb >> self.pic.log2_ctb;
        let ctb_idx = ry * self.pic.ctb_width + rx;
        let sao_luma = self.pic.sh.slice_sao_luma_flag != 0;
        let sao_chroma = self.pic.sh.slice_sao_chroma_flag != 0;
        let mut merge_left = false;
        let mut merge_up = false;
        if sao_luma || sao_chroma {
            if rx > 0 && self.pic.ctb_left_flag {
                merge_left = self.decision(contexts::SAO_MERGE_FLAG) != 0;
            }
            if ry > 0 && !merge_left && self.pic.ctb_up_flag {
                merge_up = self.decision(contexts::SAO_MERGE_FLAG) != 0;
            }
        }
        if merge_left || merge_up {
            let source_idx = if merge_left {
                ry * self.pic.ctb_width + rx - 1
            } else {
                (ry - 1) * self.pic.ctb_width + rx
            };
            let copied = self.pic.sao[source_idx];
            self.pic.sao[ctb_idx] = copied;
            return Ok(());
        }

        let mut sao = SaoParams::default();
        let plane_count = if self.pic.sps.chroma_format_idc != 0 { 3 } else { 1 };
        for c_idx in 0..plane_count {
            let log2_scale = if c_idx == 0 {
                self.pic.pps.log2_sao_offset_scale_luma
            } else {
                self.pic.pps.log2_sao_offset_scale_chroma
            };
            let enabled = if c_idx == 0 {
                self.pic.sh.slice_sao_luma_flag != 0
            } else {
                self.pic.sh.slice_sao_chroma_flag != 0
            };
            if !enabled {
                sao.type_idx[c_idx] = SAO_NOT_APPLIED;
                continue;
            }
            if c_idx == 2 {
                sao.type_idx[2] = sao.type_idx[1];
                sao.eo_class[2] = sao.eo_class[1];
            } else {
                sao.type_idx[c_idx] = self.sao_type_idx();
            }
            if sao.type_idx[c_idx] == SAO_NOT_APPLIED {
                continue;
            }
            let mut offset_abs = [0u8; 4];
            let max = (1u32 << (self.pic.sps.bit_depth_luma_minus8 + 8).min(10).saturating_sub(5)) - 1;
            for slot in &mut offset_abs {
                let mut val = 0u32;
                while val < max && self.bypass() != 0 {
                    val += 1;
                }
                *slot = val as u8;
            }
            let mut offset_sign = [0u8; 4];
            if sao.type_idx[c_idx] == SAO_BAND {
                for i in 0..4 {
                    if offset_abs[i] != 0 {
                        offset_sign[i] = self.bypass();
                    }
                }
                sao.band_position[c_idx] = self.dec.decode_fixed_bypass(5) as u8;
            } else if c_idx != 2 {
                sao.eo_class[c_idx] = self.dec.decode_fixed_bypass(2) as u8;
            }
            sao.offset_val[c_idx][0] = 0;
            for i in 0..4 {
                let mut val = i32::from(offset_abs[i]);
                if sao.type_idx[c_idx] == SAO_EDGE {
                    if i > 1 {
                        val = -val;
                    }
                } else if offset_sign[i] != 0 {
                    val = -val;
                }
                val = val.wrapping_mul(1i32 << (log2_scale.min(15)));
                sao.offset_val[c_idx][i + 1] = val.clamp(-32768, 32767) as i16;
            }
        }
        self.pic.sao[ctb_idx] = sao;
        Ok(())
    }

    fn sao_type_idx(&mut self) -> u8 {
        if self.decision(contexts::SAO_TYPE_IDX) == 0 {
            return SAO_NOT_APPLIED;
        }
        if self.bypass() == 0 {
            SAO_BAND
        } else {
            SAO_EDGE
        }
    }

    // -- QP derivation ---------------------------------------------------

    fn get_qpy_pred(&mut self, x_base: usize, y_base: usize) -> i32 {
        let log2_ctb = self.pic.log2_ctb;
        let ctb_size_mask = self.pic.ctb_size - 1;
        let diff_depth = u32::from(self.pic.pps.diff_cu_qp_delta_depth);
        let min_cu_mask = (1usize << (log2_ctb.saturating_sub(diff_depth))) - 1;
        let x_qg_base = x_base - (x_base & min_cu_mask);
        let y_qg_base = y_base - (y_base & min_cu_mask);
        let x_cb = x_qg_base >> self.pic.log2_min_cb;
        let y_cb = y_qg_base >> self.pic.log2_min_cb;
        let available_a = (x_base & ctb_size_mask) != 0
            && (x_qg_base & ctb_size_mask) != 0;
        let available_b = (y_base & ctb_size_mask) != 0
            && (y_qg_base & ctb_size_mask) != 0;

        let qpy_pred = if self.pic.first_qp_group || (x_qg_base == 0 && y_qg_base == 0) {
            self.pic.first_qp_group = !self.pic.tu.is_cu_qp_delta_coded;
            self.pic.slice_qp
        } else {
            self.pic.q_py_pred
        };

        let qpy_a = if !available_a || x_cb == 0 {
            qpy_pred
        } else {
            let idx = (y_cb.min(self.pic.min_cb_height - 1))
                * self.pic.min_cb_width
                + (x_cb - 1).min(self.pic.min_cb_width - 1);
            i32::from(self.pic.qp_y_tab[idx])
        };
        let qpy_b = if !available_b || y_cb == 0 {
            qpy_pred
        } else {
            let idx = ((y_cb - 1).min(self.pic.min_cb_height - 1))
                * self.pic.min_cb_width
                + x_cb.min(self.pic.min_cb_width - 1);
            i32::from(self.pic.qp_y_tab[idx])
        };
        (qpy_a + qpy_b + 1) >> 1
    }

    fn set_qpy(
        &mut self,
        x_base: usize,
        y_base: usize,
        _log2_cb_size: u32,
    ) {
        let qp_y_pred = self.get_qpy_pred(x_base, y_base);
        if self.pic.tu.cu_qp_delta != 0 {
            let off = self.pic.qp_bd_offset();
            let modulus = 52 + off;
            let value = qp_y_pred + self.pic.tu.cu_qp_delta + 52 + 2 * off;
            self.pic.qp_y = value.rem_euclid(modulus) - off;
        } else {
            self.pic.qp_y = qp_y_pred;
        }
    }

    // -- Slice segment and CTU loop --------------------------------------

    fn coding_quadtree(
        &mut self,
        x0: usize,
        y0: usize,
        log2_cb_size: u32,
        cb_depth: u8,
    ) -> Result<bool, Error> {
        let cb_size = 1usize << log2_cb_size;
        self.pic.ct_depth = cb_depth;
        let width = self.pic.width;
        let height = self.pic.height;
        let split_cu = if x0 + cb_size <= width
            && y0 + cb_size <= height
            && log2_cb_size > self.pic.log2_min_cb
        {
            self.split_coding_unit_flag(cb_depth, x0, y0) != 0
        } else {
            log2_cb_size > self.pic.log2_min_cb
        };
        let diff_depth = u32::from(self.pic.pps.diff_cu_qp_delta_depth);
        if self.pic.pps.cu_qp_delta_enabled_flag != 0
            && log2_cb_size >= self.pic.log2_ctb.saturating_sub(diff_depth)
        {
            self.pic.tu.is_cu_qp_delta_coded = false;
            self.pic.tu.cu_qp_delta = 0;
        }
        if self.pic.sh.cu_chroma_qp_offset_enabled_flag != 0
            && log2_cb_size
                >= self.pic.log2_ctb.saturating_sub(u32::from(
                    self.pic.pps.diff_cu_chroma_qp_offset_depth,
                ))
        {
            self.pic.tu.is_cu_chroma_qp_offset_coded = false;
        }
        if split_cu {
            let qp_block_mask =
                (1usize << (self.pic.log2_ctb.saturating_sub(diff_depth))) - 1;
            let cb_size_split = cb_size >> 1;
            let x1 = x0 + cb_size_split;
            let y1 = y0 + cb_size_split;

            let mut more = self.coding_quadtree(
                x0,
                y0,
                log2_cb_size - 1,
                cb_depth + 1,
            )?;
            if more && x1 < width {
                more = self.coding_quadtree(
                    x1,
                    y0,
                    log2_cb_size - 1,
                    cb_depth + 1,
                )?;
            }
            if more && y1 < height {
                more = self.coding_quadtree(
                    x0,
                    y1,
                    log2_cb_size - 1,
                    cb_depth + 1,
                )?;
            }
            if more && x1 < width && y1 < height {
                more = self.coding_quadtree(
                    x1,
                    y1,
                    log2_cb_size - 1,
                    cb_depth + 1,
                )?;
            }
            if ((x0 + cb_size) & qp_block_mask) == 0
                && ((y0 + cb_size) & qp_block_mask) == 0
            {
                self.pic.q_py_pred = self.pic.qp_y;
            }
            if more {
                Ok((x1 + cb_size_split) < width
                    || (y1 + cb_size_split) < height)
            } else {
                Ok(false)
            }
        } else {
            self.coding_unit(x0, y0, log2_cb_size, cb_depth)?;
            let ctb_size = self.pic.ctb_size;
            if ((x0 + cb_size).is_multiple_of(ctb_size)
                || (x0 + cb_size >= width))
                && ((y0 + cb_size).is_multiple_of(ctb_size)
                    || (y0 + cb_size >= height))
            {
                let end_of_slice_flag = self.terminate();
                Ok(end_of_slice_flag == 0)
            } else {
                Ok(true)
            }
        }
    }

    fn coding_unit(
        &mut self,
        x0: usize,
        y0: usize,
        log2_cb_size: u32,
        ct_depth: u8,
    ) -> Result<(), Error> {
        let cb_size = 1usize << log2_cb_size;
        self.pic.cu = super::picture::CuState {
            x: x0,
            y: y0,
            log2_cb_size,
            intra_split_flag: false,
            cu_transquant_bypass_flag: false,
            max_trafo_depth: 0,
        };
        self.pic.pu.intra_pred_mode = [INTRA_DC; 4];
        if self.pic.pps.transquant_bypass_enabled_flag != 0 {
            let bypass = self.cu_transquant_bypass_flag() != 0;
            self.pic.cu.cu_transquant_bypass_flag = bypass;
            mark_transquant_bypass(self.pic, x0, y0, log2_cb_size, bypass);
        }
        // I slice: skip_flag is inferred 0. pred_mode is MODE_INTRA.
        if log2_cb_size == self.pic.log2_min_cb {
            self.pic.cu.intra_split_flag = self.part_mode_intra_min_cb();
        } else {
            self.pic.cu.intra_split_flag = false;
        }

        let mut pcm_flag = false;
        if !self.pic.cu.intra_split_flag
            && self.pic.sps.pcm_enabled_flag != 0
            && log2_cb_size >= self.pic.pcm_log2_min()
            && log2_cb_size <= self.pic.pcm_log2_max()
        {
            pcm_flag = self.terminate() != 0;
        }
        if pcm_flag {
            self.intra_prediction_unit_default_value(x0, y0, log2_cb_size);
            self.pcm_sample(x0, y0, log2_cb_size)?;
            if self.pic.sh.slice_deblocking_filter_disabled_flag == 0 {
                self.pic.deblocking_boundary_strengths(x0, y0, log2_cb_size);
            }
            if self.pic.sps.pcm_loop_filter_disabled_flag != 0 {
                self.pic.mark_filter_bypass(x0, y0, log2_cb_size);
            }
        } else {
            self.intra_prediction_unit(x0, y0, log2_cb_size)?;
            let max_depth = self.pic.sps.max_transform_hierarchy_depth_intra as u32
                + u32::from(self.pic.cu.intra_split_flag);
            self.pic.cu.max_trafo_depth = max_depth.min(255) as u8;
            self.transform_tree(
                x0,
                y0,
                x0,
                y0,
                x0,
                y0,
                log2_cb_size,
                log2_cb_size,
                0,
                0,
                [0u8; 2],
                [0u8; 2],
            )?;
        }

        if self.pic.pps.cu_qp_delta_enabled_flag != 0
            && !self.pic.tu.is_cu_qp_delta_coded
        {
            self.set_qpy(x0, y0, log2_cb_size);
        }
        let x_cb = x0 >> self.pic.log2_min_cb;
        let y_cb = y0 >> self.pic.log2_min_cb;
        let length = 1usize << (log2_cb_size - self.pic.log2_min_cb);
        let qp = self.pic.qp_y.clamp(-128, 127) as i8;
        for y in 0..length {
            if y_cb + y >= self.pic.min_cb_height {
                break;
            }
            for x in 0..length {
                if x_cb + x >= self.pic.min_cb_width {
                    break;
                }
                self.pic.qp_y_tab
                    [(y_cb + y) * self.pic.min_cb_width + x_cb + x] = qp;
            }
        }
        let diff_depth = u32::from(self.pic.pps.diff_cu_qp_delta_depth);
        let qp_block_mask =
            (1usize << (self.pic.log2_ctb.saturating_sub(diff_depth))) - 1;
        if ((x0 + cb_size) & qp_block_mask) == 0
            && ((y0 + cb_size) & qp_block_mask) == 0
        {
            self.pic.q_py_pred = self.pic.qp_y;
        }
        self.pic.set_ct_depth(x0, y0, log2_cb_size, ct_depth);
        Ok(())
    }

    fn intra_prediction_unit_default_value(
        &mut self,
        x0: usize,
        y0: usize,
        log2_cb_size: u32,
    ) {
        let pb_size = 1usize << log2_cb_size;
        let mut size_in_pus = pb_size >> self.pic.log2_min_pu;
        if size_in_pus == 0 {
            size_in_pus = 1;
        }
        let x_pu = x0 >> self.pic.log2_min_pu;
        let y_pu = y0 >> self.pic.log2_min_pu;
        for j in 0..size_in_pus {
            if y_pu + j >= self.pic.min_pu_height {
                break;
            }
            for k in 0..size_in_pus {
                if x_pu + k >= self.pic.min_pu_width {
                    break;
                }
                self.pic.tab_ipm[(y_pu + j) * self.pic.min_pu_width + x_pu + k] =
                    INTRA_DC;
            }
        }
    }

    fn intra_prediction_unit(
        &mut self,
        x0: usize,
        y0: usize,
        log2_cb_size: u32,
    ) -> Result<(), Error> {
        let split = self.pic.cu.intra_split_flag;
        let pb_size = (1usize << log2_cb_size) >> u32::from(split);
        let side = if split { 2usize } else { 1usize };
        let mut prev = [0u8; 4];
        for i in 0..side {
            for j in 0..side {
                let idx = 2 * i + j;
                prev[idx] = self.prev_intra_luma_pred_flag();
            }
        }
        for i in 0..side {
            for j in 0..side {
                let idx = 2 * i + j;
                if prev[idx] != 0 {
                    self.pic.pu.mpm_idx = self.mpm_idx();
                } else {
                    self.pic.pu.rem_intra_luma_pred_mode =
                        self.rem_intra_luma_pred_mode();
                }
                let mode = self.luma_intra_pred_mode(
                    x0 + pb_size * j,
                    y0 + pb_size * i,
                    pb_size,
                    prev[idx] != 0,
                )?;
                self.pic.pu.intra_pred_mode[idx] = mode;
            }
        }

        if self.pic.sps.chroma_format_idc == 3 {
            for i in 0..side {
                for j in 0..side {
                    let idx = 2 * i + j;
                    let chroma_mode = self.intra_chroma_pred_mode();
                    self.pic.pu.chroma_mode_c[idx] = chroma_mode;
                    let table = [0u8, 26, 10, 1];
                    self.pic.pu.intra_pred_mode_c[idx] = if chroma_mode != 4 {
                        let mapped = table[chroma_mode as usize];
                        if self.pic.pu.intra_pred_mode[idx] == mapped {
                            34
                        } else {
                            mapped
                        }
                    } else {
                        self.pic.pu.intra_pred_mode[idx]
                    };
                }
            }
        } else if self.pic.sps.chroma_format_idc == 2 {
            let chroma_mode = self.intra_chroma_pred_mode();
            self.pic.pu.chroma_mode_c[0] = chroma_mode;
            let table = [0u8, 26, 10, 1];
            let mode_idx = if chroma_mode != 4 {
                let mapped = table[chroma_mode as usize];
                if self.pic.pu.intra_pred_mode[0] == mapped {
                    34
                } else {
                    mapped
                }
            } else {
                self.pic.pu.intra_pred_mode[0]
            };
            let tab_mode_idx: [u8; 35] = [
                0, 1, 2, 2, 2, 2, 3, 5, 7, 8, 10, 12, 13, 15, 17, 18, 19, 20,
                21, 22, 23, 23, 24, 24, 25, 25, 26, 27, 27, 28, 28, 29, 29, 30,
                31,
            ];
            self.pic.pu.intra_pred_mode_c[0] =
                tab_mode_idx.get(mode_idx as usize).copied().unwrap_or(mode_idx);
        } else if self.pic.sps.chroma_format_idc != 0 {
            let chroma_mode = self.intra_chroma_pred_mode();
            self.pic.pu.chroma_mode_c[0] = chroma_mode;
            let table = [0u8, 26, 10, 1];
            self.pic.pu.intra_pred_mode_c[0] = if chroma_mode != 4 {
                let mapped = table[chroma_mode as usize];
                if self.pic.pu.intra_pred_mode[0] == mapped {
                    34
                } else {
                    mapped
                }
            } else {
                self.pic.pu.intra_pred_mode[0]
            };
        }
        Ok(())
    }

    fn luma_intra_pred_mode(
        &mut self,
        x0: usize,
        y0: usize,
        pu_size: usize,
        prev_flag: bool,
    ) -> Result<u8, Error> {
        let x_pu = x0 >> self.pic.log2_min_pu;
        let y_pu = y0 >> self.pic.log2_min_pu;
        let mut size_in_pus = pu_size >> self.pic.log2_min_pu;
        if size_in_pus == 0 {
            size_in_pus = 1;
        }
        let ctb_size = self.pic.ctb_size;
        let x0b = x0 & (ctb_size - 1);
        let y0b = y0 & (ctb_size - 1);
        let min_pu_width = self.pic.min_pu_width;
        let mut cand_up = if (self.pic.ctb_up_flag || y0b != 0) && y_pu > 0 {
            self.pic.tab_ipm
                [(y_pu - 1) * min_pu_width + x_pu.min(min_pu_width - 1)]
        } else {
            INTRA_DC
        };
        let cand_left = if (self.pic.ctb_left_flag || x0b != 0) && x_pu > 0 {
            self.pic.tab_ipm[y_pu.min(self.pic.min_pu_height - 1) * min_pu_width + x_pu - 1]
        } else {
            INTRA_DC
        };
        let y_ctb = (y0 >> self.pic.log2_ctb) << self.pic.log2_ctb;
        if y0 == y_ctb {
            cand_up = INTRA_DC;
        }
        let candidate = mpm_candidates(cand_left, cand_up);
        let intra_pred_mode = if prev_flag {
            let idx = usize::from(self.pic.pu.mpm_idx).min(2);
            candidate[idx]
        } else {
            mpm_rem_mode(candidate, self.pic.pu.rem_intra_luma_pred_mode)
        };

        for i in 0..size_in_pus {
            if y_pu + i >= self.pic.min_pu_height {
                break;
            }
            for j in 0..size_in_pus {
                if x_pu + j >= min_pu_width {
                    break;
                }
                self.pic.tab_ipm[(y_pu + i) * min_pu_width + x_pu + j] =
                    intra_pred_mode;
            }
        }
        Ok(intra_pred_mode)
    }

    #[allow(clippy::too_many_arguments)]
    fn transform_tree(
        &mut self,
        x0: usize,
        y0: usize,
        x_base: usize,
        y_base: usize,
        cb_x_base: usize,
        cb_y_base: usize,
        log2_cb_size: u32,
        log2_trafo_size: u32,
        trafo_depth: u32,
        blk_idx: usize,
        base_cbf_cb: [u8; 2],
        base_cbf_cr: [u8; 2],
    ) -> Result<(), Error> {
        let mut cbf_cb = base_cbf_cb;
        let mut cbf_cr = base_cbf_cr;
        if self.pic.cu.intra_split_flag {
            if trafo_depth == 1 {
                let idx = blk_idx.min(3);
                self.pic.tu.intra_pred_mode = self.pic.pu.intra_pred_mode[idx];
                if self.pic.sps.chroma_format_idc == 3 {
                    self.pic.tu.intra_pred_mode_c =
                        self.pic.pu.intra_pred_mode_c[idx];
                    self.pic.tu.chroma_mode_c = self.pic.pu.chroma_mode_c[idx];
                } else {
                    self.pic.tu.intra_pred_mode_c =
                        self.pic.pu.intra_pred_mode_c[0];
                    self.pic.tu.chroma_mode_c = self.pic.pu.chroma_mode_c[0];
                }
            }
        } else {
            self.pic.tu.intra_pred_mode = self.pic.pu.intra_pred_mode[0];
            self.pic.tu.intra_pred_mode_c = self.pic.pu.intra_pred_mode_c[0];
            self.pic.tu.chroma_mode_c = self.pic.pu.chroma_mode_c[0];
        }

        let split_transform_flag = if log2_trafo_size <= self.pic.log2_max_tb
            && log2_trafo_size > self.pic.log2_min_tb
            && trafo_depth < u32::from(self.pic.cu.max_trafo_depth)
            && !(self.pic.cu.intra_split_flag && trafo_depth == 0)
        {
            self.split_transform_flag(log2_trafo_size) != 0
        } else {
            log2_trafo_size > self.pic.log2_max_tb
                || (self.pic.cu.intra_split_flag && trafo_depth == 0)
        };

        if self.pic.sps.chroma_format_idc != 0
            && (log2_trafo_size > 2 || self.pic.sps.chroma_format_idc == 3)
        {
            if trafo_depth == 0 || cbf_cb[0] != 0 {
                cbf_cb[0] = self.cbf_cb_cr(trafo_depth);
                if self.pic.sps.chroma_format_idc == 2
                    && (!split_transform_flag || log2_trafo_size == 3)
                {
                    cbf_cb[1] = self.cbf_cb_cr(trafo_depth);
                }
            }
            if trafo_depth == 0 || cbf_cr[0] != 0 {
                cbf_cr[0] = self.cbf_cb_cr(trafo_depth);
                if self.pic.sps.chroma_format_idc == 2
                    && (!split_transform_flag || log2_trafo_size == 3)
                {
                    cbf_cr[1] = self.cbf_cb_cr(trafo_depth);
                }
            }
        }

        if split_transform_flag {
            let split = 1usize << (log2_trafo_size - 1);
            let x1 = x0 + split;
            let y1 = y0 + split;
            for (x, y, idx) in [
                (x0, y0, 0usize),
                (x1, y0, 1),
                (x0, y1, 2),
                (x1, y1, 3),
            ] {
                self.transform_tree(
                    x,
                    y,
                    x0,
                    y0,
                    cb_x_base,
                    cb_y_base,
                    log2_cb_size,
                    log2_trafo_size - 1,
                    trafo_depth + 1,
                    idx,
                    cbf_cb,
                    cbf_cr,
                )?;
            }
        } else {
            // Every transform unit of an intra picture codes cbf_luma.
            let cbf_luma = self.cbf_luma_flag(trafo_depth);
            self.transform_unit(
                x0,
                y0,
                x_base,
                y_base,
                cb_x_base,
                cb_y_base,
                log2_cb_size,
                log2_trafo_size,
                blk_idx,
                cbf_luma,
                cbf_cb,
                cbf_cr,
            )?;
            if cbf_luma != 0 {
                self.pic.set_cbf_luma(x0, y0, log2_trafo_size);
            }
            if self.pic.sh.slice_deblocking_filter_disabled_flag == 0 {
                self.pic.deblocking_boundary_strengths(
                    x0,
                    y0,
                    log2_trafo_size,
                );
                if self.pic.pps.transquant_bypass_enabled_flag != 0
                    && self.pic.cu.cu_transquant_bypass_flag
                {
                    mark_transquant_bypass(self.pic, x0, y0, log2_trafo_size, true);
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn transform_unit(
        &mut self,
        x0: usize,
        y0: usize,
        x_base: usize,
        y_base: usize,
        cb_x_base: usize,
        cb_y_base: usize,
        log2_cb_size: u32,
        log2_trafo_size: u32,
        blk_idx: usize,
        cbf_luma: u8,
        cbf_cb: [u8; 2],
        cbf_cr: [u8; 2],
    ) -> Result<(), Error> {
        let log2_trafo_size_c =
            log2_trafo_size.saturating_sub(self.pic.hshift(1));
        // Luma prediction is always performed for an intra transform unit,
        // also when cu_transquant_bypass_flag is 1.
        let trafo_size = 1usize << log2_trafo_size;
        self.pic.set_neighbour_available(
            x0,
            y0,
            trafo_size,
            trafo_size,
        );
        intra::predict(
            self.pic,
            x0,
            y0,
            log2_trafo_size,
            0,
        );

        let has_residual = cbf_luma != 0
            || cbf_cb[0] != 0
            || cbf_cr[0] != 0
            || (self.pic.sps.chroma_format_idc == 2
                && (cbf_cb[1] != 0 || cbf_cr[1] != 0));
        if has_residual {
            let mut scan_idx = SCAN_DIAG;
            let mut scan_idx_c = SCAN_DIAG;
            let cbf_chroma = cbf_cb[0] != 0
                || cbf_cr[0] != 0
                || (self.pic.sps.chroma_format_idc == 2
                    && (cbf_cb[1] != 0 || cbf_cr[1] != 0));

            if self.pic.pps.cu_qp_delta_enabled_flag != 0
                && !self.pic.tu.is_cu_qp_delta_coded
            {
                let mut delta = self.cu_qp_delta_abs()? as i32;
                if delta != 0 && self.bypass() == 1 {
                    delta = -delta;
                }
                self.pic.tu.cu_qp_delta = delta;
                self.pic.tu.is_cu_qp_delta_coded = true;
                let off = self.pic.qp_bd_offset();
                if delta < -(26 + off / 2) || delta > 25 + off / 2 {
                    return Err(Error::Decode(format!(
                        "H.265 cu_qp_delta {delta} is outside the valid range"
                    )));
                }
                self.set_qpy(cb_x_base, cb_y_base, log2_cb_size);
            }

            if self.pic.sh.cu_chroma_qp_offset_enabled_flag != 0
                && cbf_chroma
                && !self.pic.cu.cu_transquant_bypass_flag
                && !self.pic.tu.is_cu_chroma_qp_offset_coded
            {
                if self.decision(contexts::CU_CHROMA_QP_OFFSET_FLAG) != 0 {
                    let mut idx = 0usize;
                    if self.pic.pps.chroma_qp_offset_list_len_minus1 > 0 {
                        idx = usize::from(self.cu_chroma_qp_offset_idx(
                            self.pic.pps.chroma_qp_offset_list_len_minus1,
                        ));
                    }
                    self.pic.tu.cu_qp_offset_cb = self
                        .pic
                        .pps
                        .cb_qp_offset_list
                        .get(idx)
                        .copied()
                        .unwrap_or(0) as i32;
                    self.pic.tu.cu_qp_offset_cr = self
                        .pic
                        .pps
                        .cr_qp_offset_list
                        .get(idx)
                        .copied()
                        .unwrap_or(0) as i32;
                } else {
                    self.pic.tu.cu_qp_offset_cb = 0;
                    self.pic.tu.cu_qp_offset_cr = 0;
                }
                self.pic.tu.is_cu_chroma_qp_offset_coded = true;
            }

            if log2_trafo_size < 4 {
                let mode = self.pic.tu.intra_pred_mode;
                if (6..=14).contains(&mode) {
                    scan_idx = SCAN_VERT;
                } else if (22..=30).contains(&mode) {
                    scan_idx = SCAN_HORIZ;
                }
                let mode_c = self.pic.tu.intra_pred_mode_c;
                if (6..=14).contains(&mode_c) {
                    scan_idx_c = SCAN_VERT;
                } else if (22..=30).contains(&mode_c) {
                    scan_idx_c = SCAN_HORIZ;
                }
            }

            if cbf_luma != 0 {
                self.residual_coding(
                    x0,
                    y0,
                    log2_trafo_size,
                    scan_idx,
                    0,
                )?;
            }
            if self.pic.sps.chroma_format_idc != 0
                && (log2_trafo_size > 2 || self.pic.sps.chroma_format_idc == 3)
            {
                let trafo_size_h =
                    1usize << (log2_trafo_size_c + self.pic.hshift(1));
                let trafo_size_v =
                    1usize << (log2_trafo_size_c + self.pic.vshift(1));
                for c_idx in 1..=2 {
                    self.pic.set_neighbour_available(
                        x0,
                        y0,
                        trafo_size_h,
                        trafo_size_v,
                    );
                    intra::predict(self.pic, x0, y0, log2_trafo_size_c, c_idx);
                    let cbf = if c_idx == 1 { cbf_cb[0] } else { cbf_cr[0] };
                    if cbf != 0 {
                        self.residual_coding(
                            x0,
                            y0,
                            log2_trafo_size_c,
                            scan_idx_c,
                            c_idx,
                        )?;
                    }
                }
            } else if self.pic.sps.chroma_format_idc != 0 && blk_idx == 3 {
                let trafo_size_h = 1usize << (log2_trafo_size + 1);
                let trafo_size_v =
                    1usize << (log2_trafo_size + self.pic.vshift(1));
                for c_idx in 1..=2 {
                    self.pic.set_neighbour_available(
                        x_base,
                        y_base,
                        trafo_size_h,
                        trafo_size_v,
                    );
                    intra::predict(
                        self.pic,
                        x_base,
                        y_base,
                        log2_trafo_size,
                        c_idx,
                    );
                    let cbf = if c_idx == 1 { cbf_cb[0] } else { cbf_cr[0] };
                    if cbf != 0 {
                        self.residual_coding(
                            x_base,
                            y_base,
                            log2_trafo_size,
                            scan_idx_c,
                            c_idx,
                        )?;
                    }
                }
            }
        } else if self.pic.sps.chroma_format_idc != 0 {
            if log2_trafo_size > 2 || self.pic.sps.chroma_format_idc == 3 {
                let trafo_size_h =
                    1usize << (log2_trafo_size_c + self.pic.hshift(1));
                let trafo_size_v =
                    1usize << (log2_trafo_size_c + self.pic.vshift(1));
                self.pic.set_neighbour_available(
                    x0,
                    y0,
                    trafo_size_h,
                    trafo_size_v,
                );
                intra::predict(self.pic, x0, y0, log2_trafo_size_c, 1);
                intra::predict(self.pic, x0, y0, log2_trafo_size_c, 2);
            } else if blk_idx == 3 {
                let trafo_size_h = 1usize << (log2_trafo_size + 1);
                let trafo_size_v =
                    1usize << (log2_trafo_size + self.pic.vshift(1));
                self.pic.set_neighbour_available(
                    x_base,
                    y_base,
                    trafo_size_h,
                    trafo_size_v,
                );
                intra::predict(self.pic, x_base, y_base, log2_trafo_size, 1);
                intra::predict(self.pic, x_base, y_base, log2_trafo_size, 2);
            }
        }
        Ok(())
    }

    fn pcm_sample(
        &mut self,
        x0: usize,
        y0: usize,
        log2_cb_size: u32,
    ) -> Result<(), Error> {
        let cb_size = 1usize << log2_cb_size;
        let bit_depth = u32::from(self.pic.sps.bit_depth_luma_minus8) + 8;
        let pcm_depth_luma =
            u32::from(self.pic.sps.pcm_sample_bit_depth_luma_minus1) + 1;
        let pcm_depth_chroma =
            u32::from(self.pic.sps.pcm_sample_bit_depth_chroma_minus1) + 1;
        let bw = cb_size >> self.pic.hshift(1);
        let bh = cb_size >> self.pic.vshift(1);
        let mut length = cb_size * cb_size * pcm_depth_luma as usize;
        if self.pic.sps.chroma_format_idc != 0 {
            length += 2 * bw * bh * pcm_depth_chroma as usize;
        }
        let read_bits = self.dec.bits_read();
        let start_byte = read_bits.div_ceil(8);
        let bytes = length.div_ceil(8);
        if start_byte + bytes > self.data.len() {
            return Err(Error::Decode("H.265 PCM samples ended early".into()));
        }
        let pcm = &self.data[start_byte..start_byte + bytes];
        let mut reader = PcmBits::new(pcm);
        let luma_shift = bit_depth - pcm_depth_luma;
        for row in 0..cb_size {
            let dst_y = y0 + row;
            if dst_y >= self.pic.height {
                break;
            }
            for col in 0..cb_size {
                let x = x0 + col;
                let sample = reader.read(pcm_depth_luma)?;
                if x < self.pic.width {
                    self.pic.planes[0][dst_y * self.pic.strides[0] + x] =
                        ((sample << luma_shift) & 0xff) as u8;
                }
            }
        }
        if self.pic.sps.chroma_format_idc != 0 {
            let chroma_shift = bit_depth - pcm_depth_chroma;
            for c_idx in 1..=2 {
                let (cx0, cy0) = (x0 >> self.pic.hshift(c_idx),
                                  y0 >> self.pic.vshift(c_idx));
                for row in 0..bh {
                    let dst_y = cy0 + row;
                    for col in 0..bw {
                        let sample = reader.read(pcm_depth_chroma)?;
                        let x = cx0 + col;
                        if dst_y < self.pic.height / 2
                            && x < self.pic.width / 2
                            && dst_y * self.pic.strides[c_idx] + x
                                < self.pic.planes[c_idx].len()
                        {
                            self.pic.planes[c_idx]
                                [dst_y * self.pic.strides[c_idx] + x] =
                                ((sample << chroma_shift) & 0xff) as u8;
                        }
                    }
                }
            }
        }
        let next_bit = (start_byte + bytes) * 8;
        let data = self.data;
        self.dec = ArithDecoder::new_at_bit(data, next_bit).ok_or_else(|| {
            Error::Decode("H.265 slice data ended after PCM samples".into())
        })?;
        Ok(())
    }
}

/// Bit reader for raw PCM sample bits.
struct PcmBits<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> PcmBits<'a> {
    fn new(data: &'a [u8]) -> Self {
        PcmBits { data, pos: 0 }
    }

    fn read(&mut self, width: u32) -> Result<u32, Error> {
        if width == 0 || width > 16 {
            return Ok(0);
        }
        let mut value = 0u32;
        for _ in 0..width {
            let byte = self.pos >> 3;
            let bit = 7 - (self.pos & 7);
            let b = self.data.get(byte).copied().ok_or_else(|| {
                Error::Decode("H.265 PCM samples ended early".into())
            })?;
            value = (value << 1) | u32::from((b >> bit) & 1);
            self.pos += 1;
        }
        Ok(value)
    }
}

/// Decode one slice segment's CTBs, returning the tile-scan address of its
/// last CTB. `data` is the slice's RBSP and `data_offset` the byte where
/// the slice data starts.
pub fn decode_slice_segment(
    pic: &mut PictureState,
    syn: &mut PictureSyntax,
    seg_start_ts: usize,
    data: &[u8],
    data_offset: usize,
) -> Result<usize, Error> {
    let dec = ArithDecoder::new_at_bit(data, data_offset * 8).ok_or_else(|| {
        Error::Decode("H.265 slice data is too short for a CABAC stream".into())
    })?;
    let mut decoder = SliceDecoder {
        pic,
        syn,
        data,
        dec,
    };
    let mut ctb_ts = seg_start_ts;
    loop {
        let rs = decoder
            .pic
            .tiles
            .ts_to_rs(ctb_ts)
            .ok_or_else(|| Error::Decode("H.265 slice segment address is outside the picture".into()))?;
        let ctb_width = decoder.pic.ctb_width;
        let log2_ctb = decoder.pic.log2_ctb;
        let x_ctb = (rs % ctb_width) << log2_ctb;
        let y_ctb = (rs / ctb_width) << log2_ctb;
        decoder.pic.ctb_ts = ctb_ts;
        decoder.pic.ctb_rs = rs;
        decoder.pic.ctb_x = x_ctb;
        decoder.pic.ctb_y = y_ctb;

        let tile_x_now = decoder.pic.tiles.col_idx_x[x_ctb >> log2_ctb];
        let tile_y_now = decoder.pic.tiles.row_idx_y[y_ctb >> log2_ctb];
        let local_x = (x_ctb >> log2_ctb) - decoder.pic.tiles.col_bd[tile_x_now];
        let local_y = (y_ctb >> log2_ctb) - decoder.pic.tiles.row_bd[tile_y_now];

        if ctb_ts != seg_start_ts {
            let prev_ts = ctb_ts - 1;
            let new_tile = decoder.pic.tiles.tile_id[ctb_ts]
                != decoder.pic.tiles.tile_id[prev_ts];
            let wpp = decoder.pic.pps.entropy_coding_sync_enabled_flag != 0;
            if new_tile || (wpp && local_x == 0) {
                if decoder.terminate() != 1 {
                    return Err(Error::Decode(
                        "H.265 end_of_subset_one_bit is 0".into(),
                    ));
                }
                decoder.restart_substream()?;
            }
        }

        decoder.pic.decode_neighbour(x_ctb, y_ctb);
        let ctb_rs = rs;
        decoder.pic.deblock_beta[ctb_rs] =
            decoder.pic.sh.slice_beta_offset_div2.saturating_mul(2);
        decoder.pic.deblock_tc[ctb_rs] =
            decoder.pic.sh.slice_tc_offset_div2.saturating_mul(2);
        decoder.pic.filter_slice_edges[ctb_rs] = if decoder
            .pic
            .sh
            .slice_loop_filter_across_slices_enabled_flag
            != 0
        {
            1
        } else {
            0
        };

        let is_tile_start = local_x == 0 && local_y == 0;
        let is_seg_start = ctb_ts == seg_start_ts;
        let wpp = decoder.pic.pps.entropy_coding_sync_enabled_flag != 0;
        if is_tile_start {
            decoder.syn.contexts = Contexts::new_intra(decoder.pic.slice_qp);
        } else if wpp && local_x == 0 {
            let mut loaded = false;
            let tile_width = decoder.pic.tiles.column_width[tile_x_now];
            if tile_width > 1 && local_y > 0 {
                let x_ctb_idx = x_ctb >> log2_ctb;
                let y_ctb_idx = y_ctb >> log2_ctb;
                let ar_x = x_ctb_idx + 1;
                let ar_y = y_ctb_idx - 1;
                if ar_x < decoder.pic.tiles.col_bd[tile_x_now + 1]
                    && ar_y >= decoder.pic.tiles.row_bd[tile_y_now]
                {
                    let ar_rs = ar_y * ctb_width + ar_x;
                    if decoder.pic.tab_slice_address[ar_rs]
                        == decoder.pic.sh.slice_addr as i32
                    {
                        if let Some(saved) = decoder.syn.wpp_saved[ar_rs] {
                            decoder.syn.contexts = saved;
                            loaded = true;
                        }
                    }
                }
            }
            if !loaded {
                decoder.syn.contexts = Contexts::new_intra(decoder.pic.slice_qp);
            }
        } else if is_seg_start
            && decoder.pic.sh.dependent_slice_segment_flag != 0
        {
            decoder.syn.contexts = decoder.syn.previous_end;
        } else if is_seg_start
            && decoder.pic.sh.dependent_slice_segment_flag == 0
        {
            decoder.syn.contexts = Contexts::new_intra(decoder.pic.slice_qp);
        }

        decoder.hls_sao_param(x_ctb, y_ctb)?;
        let more = decoder.coding_quadtree(x_ctb, y_ctb, log2_ctb, 0)?;

        if wpp && local_x == 1 {
            decoder.syn.wpp_saved[rs] = Some(decoder.syn.contexts);
        }
        if !more {
            return Ok(ctb_ts);
        }
        if ctb_ts + 1 >= decoder.pic.ctb_count {
            return Err(Error::Decode(
                "H.265 end_of_slice_segment_flag is 0 at the picture's last CTB"
                    .into(),
            ));
        }
        ctb_ts += 1;
    }
}

impl<'a> SliceDecoder<'a> {
    fn last_significant_coeff_xy_prefix(
        &mut self,
        c_idx: usize,
        log2_size: u32,
    ) -> (usize, usize) {
        let max = (log2_size as usize) * 2 - 1;
        let (ctx_offset, ctx_shift) = if c_idx == 0 {
            (
                3 * (log2_size as usize - 2)
                    + ((log2_size as usize - 1) >> 2),
                (log2_size as usize + 1) >> 2,
            )
        } else {
            (15usize, log2_size as usize - 2)
        };
        let mut x = 0usize;
        while x < max
            && self.decision(
                contexts::LAST_SIGNIFICANT_COEFF_X_PREFIX
                    + (x >> ctx_shift)
                    + ctx_offset,
            ) != 0
        {
            x += 1;
        }
        let mut y = 0usize;
        while y < max
            && self.decision(
                contexts::LAST_SIGNIFICANT_COEFF_Y_PREFIX
                    + (y >> ctx_shift)
                    + ctx_offset,
            ) != 0
        {
            y += 1;
        }
        (x, y)
    }

    fn last_significant_coeff_suffix(&mut self, prefix: usize) -> usize {
        let length = (prefix >> 1) - 1;
        let mut value = usize::from(self.bypass());
        for _ in 1..length {
            value = (value << 1) | usize::from(self.bypass());
        }
        value
    }

    fn significant_coeff_group_flag(&mut self, c_idx: usize, ctx_cg: usize) -> u8 {
        let inc = ctx_cg.min(1) + if c_idx > 0 { 2 } else { 0 };
        self.decision(contexts::SIGNIFICANT_COEFF_GROUP_FLAG + inc)
    }

    fn significant_coeff_flag(
        &mut self,
        x_c: usize,
        y_c: usize,
        offset: usize,
        ctx_idx_map: &[u8; 16],
    ) -> u8 {
        let index = (y_c << 2) + x_c;
        let inc = usize::from(ctx_idx_map[index.min(15)]) + offset;
        self.decision(contexts::SIGNIFICANT_COEFF_FLAG + inc.min(43))
    }

    fn significant_coeff_flag_offset(&mut self, offset: usize) -> u8 {
        self.decision(contexts::SIGNIFICANT_COEFF_FLAG + offset.min(43))
    }

    fn coeff_abs_level_greater1_flag(&mut self, c_idx: usize, inc: usize) -> u8 {
        let inc = inc + if c_idx > 0 { 16 } else { 0 };
        self.decision(contexts::COEFF_ABS_LEVEL_GREATER1_FLAG + inc.min(23))
    }

    fn coeff_abs_level_greater2_flag(&mut self, c_idx: usize, inc: usize) -> u8 {
        let inc = inc + if c_idx > 0 { 4 } else { 0 };
        self.decision(contexts::COEFF_ABS_LEVEL_GREATER2_FLAG + inc.min(5))
    }

    fn coeff_sign_flag_decode(&mut self, nb: u32) -> u32 {
        let mut ret = 0u32;
        for _ in 0..nb {
            ret = (ret << 1) | u32::from(self.bypass());
        }
        ret
    }

    fn coeff_abs_level_remaining_decode(
        &mut self,
        rc_rice_param: u32,
    ) -> Result<u32, Error> {
        let mut prefix = 0u32;
        while prefix < 31 && self.bypass() != 0 {
            prefix += 1;
        }
        let (base, suffix_bits) =
            coeff_abs_level_remaining_base(prefix, rc_rice_param)?;
        let mut suffix = 0u32;
        for _ in 0..suffix_bits {
            suffix = (suffix << 1) | u32::from(self.bypass());
        }
        Ok(base + suffix)
    }

    fn transform_skip_flag_allowed(&self, log2_trafo_size: u32) -> bool {
        self.pic.pps.transform_skip_enabled_flag != 0
            && log2_trafo_size <= self.pic.transform_skip_max_log2()
    }

    fn add_residual(
        &mut self,
        c_idx: usize,
        x0: usize,
        y0: usize,
        log2_trafo_size: u32,
        coeffs: &[i16],
    ) {
        let size = 1usize << log2_trafo_size;
        let x_off = x0 >> self.pic.hshift(c_idx);
        let y_off = y0 >> self.pic.vshift(c_idx);
        let stride = self.pic.strides[c_idx];
        let plane_w = self.pic.width >> self.pic.hshift(c_idx);
        let plane_h = self.pic.height >> self.pic.vshift(c_idx);
        let plane = &mut self.pic.planes[c_idx];
        for y in 0..size {
            let dy = y_off + y;
            if dy >= plane_h {
                break;
            }
            for x in 0..size {
                let dx = x_off + x;
                if dx >= plane_w {
                    break;
                }
                let value = i32::from(plane[dy * stride + dx])
                    + i32::from(coeffs[y * size + x]);
                plane[dy * stride + dx] = value.clamp(0, 255) as u8;
            }
        }
    }

    fn residual_coding(
        &mut self,
        x0: usize,
        y0: usize,
        log2_trafo_size: u32,
        scan_idx: u8,
        c_idx: usize,
    ) -> Result<(), Error> {
        let trafo_size = 1usize << log2_trafo_size;
        let mut coeffs = vec![0i16; trafo_size * trafo_size];
        let pred_mode_intra = if c_idx == 0 {
            self.pic.tu.intra_pred_mode
        } else {
            self.pic.tu.intra_pred_mode_c
        };

        let mut transform_skip_flag = 0u32;
        let mut shift = 0i32;
        let mut add = 0i64;
        let mut scale = 0i64;
        let mut dc_scale = 0i64;
        let mut scale_matrix = [16u8; 64];
        let bypass = self.pic.cu.cu_transquant_bypass_flag;

        if !bypass {
            if self.transform_skip_flag_allowed(log2_trafo_size) {
                transform_skip_flag =
                    self.transform_skip_flag(c_idx) as u32;
            }
            let qp_bd_offset = self.pic.qp_bd_offset();
            let qp_y = self.pic.qp_y;
            let qp = if c_idx == 0 {
                qp_y + qp_bd_offset
            } else {
                let offset = if c_idx == 1 {
                    i32::from(self.pic.pps.pps_cb_qp_offset)
                        + i32::from(self.pic.sh.slice_cb_qp_offset)
                        + self.pic.tu.cu_qp_offset_cb
                } else {
                    i32::from(self.pic.pps.pps_cr_qp_offset)
                        + i32::from(self.pic.sh.slice_cr_qp_offset)
                        + self.pic.tu.cu_qp_offset_cr
                };
                let qp_i = (qp_y + offset).clamp(-qp_bd_offset, 57);
                chroma_qp_mapping(self.pic.sps.chroma_format_idc, qp_i)
                    + qp_bd_offset
            };
            let bit_depth = i32::from(self.pic.sps.bit_depth_luma_minus8) + 8;
            shift = bit_depth + log2_trafo_size as i32 - 5;
            add = 1i64 << (shift - 1);
            const LEVEL_SCALE: [i64; 6] = [40, 45, 51, 57, 64, 72];
            let rem6 = qp.rem_euclid(6) as usize;
            let div6 = qp.div_euclid(6).clamp(0, 15) as u32;
            scale = LEVEL_SCALE[rem6] << div6;
            dc_scale = 16;
            let scaling_enabled = self.pic.sps.scaling_list_enabled_flag != 0
                && !(transform_skip_flag != 0 && log2_trafo_size > 2);
            if scaling_enabled {
                let size_id = (log2_trafo_size as usize).saturating_sub(2);
                let matrix_id = c_idx;
                if let Some(row) = self.pic.scaling.sl.get(size_id) {
                    if let Some(matrix) = row.get(matrix_id) {
                        scale_matrix.copy_from_slice(matrix);
                    }
                }
                dc_scale =
                    scaling_dc_scale(log2_trafo_size, matrix_id, &self.pic.scaling);
            }
        }
        let scaling_numeric_enabled = self.pic.sps.scaling_list_enabled_flag != 0
            && !(transform_skip_flag != 0 && log2_trafo_size > 2);

        let (mut last_x, mut last_y) = self.last_significant_coeff_xy_prefix(c_idx, log2_trafo_size);
        if last_x > 3 {
            let suffix = self.last_significant_coeff_suffix(last_x);
            last_x = (1usize << ((last_x >> 1) - 1))
                * (2 + (last_x & 1))
                + suffix;
        }
        if last_y > 3 {
            let suffix = self.last_significant_coeff_suffix(last_y);
            last_y = (1usize << ((last_y >> 1) - 1))
                * (2 + (last_y & 1))
                + suffix;
        }
        if scan_idx == SCAN_VERT {
            std::mem::swap(&mut last_x, &mut last_y);
        }
        let x_cg_last = last_x >> 2;
        let y_cg_last = last_y >> 2;

        let gsize = trafo_size >> 2;
        let num_coeff: usize;
        let scan_offsets: ScanOffsets;
        match scan_idx {
            SCAN_HORIZ => {
                let group_inv = (last_y >> 2) * gsize + (last_x >> 2);
                let within = (last_y & 3) * 4 + (last_x & 3);
                num_coeff = (group_inv << 4) + within + 1;
                scan_offsets = ScanOffsets::Horiz;
            }
            SCAN_VERT => {
                let group_inv = (last_x >> 2) * gsize + (last_y >> 2);
                let within = (last_x & 3) * 4 + (last_y & 3);
                num_coeff = (group_inv << 4) + within + 1;
                scan_offsets = ScanOffsets::Vert;
            }
            _ => {
                let within = diag_within_inv(last_x & 3, last_y & 3);
                let group_inv = if gsize <= 1 {
                    0
                } else {
                    diag_group_inv(gsize, x_cg_last, y_cg_last)
                };
                num_coeff = (group_inv << 4) + within + 1;
                scan_offsets = ScanOffsets::Diag;
            }
        }
        let num_last_subset = (num_coeff - 1) >> 4;

        let mut sig_group_flag = [[0u8; 8]; 8];
        let mut greater1_ctx = 1u32;

        for i in (0..=num_last_subset).rev() {
            let (x_cg, y_cg) = match scan_offsets {
                ScanOffsets::Diag => diag_group_coord(gsize, i),
                ScanOffsets::Horiz => {
                    let gx = i % gsize;
                    let gy = i / gsize;
                    (gx, gy)
                }
                ScanOffsets::Vert => {
                    let gy = i % gsize;
                    let gx = i / gsize;
                    (gx, gy)
                }
            };
            let mut implicit_non_zero = 0u8;
            let mut sig_idx = [0u8; 16];
            let mut nb_sig: usize = 0;
            let offset = i << 4;

            if i < num_last_subset && i > 0 {
                let mut ctx_cg = 0usize;
                if x_cg + 1 < gsize {
                    ctx_cg += usize::from(sig_group_flag[x_cg + 1][y_cg]);
                }
                if y_cg + 1 < gsize {
                    ctx_cg += usize::from(sig_group_flag[x_cg][y_cg + 1]);
                }
                sig_group_flag[x_cg][y_cg] =
                    self.significant_coeff_group_flag(c_idx, ctx_cg);
                implicit_non_zero = 1;
            } else {
                sig_group_flag[x_cg][y_cg] = u8::from(
                    (x_cg == x_cg_last && y_cg == y_cg_last)
                        || (x_cg == 0 && y_cg == 0),
                );
            }

            let last_scan_pos = num_coeff as isize - offset as isize - 1;
            let n_end = if i == num_last_subset {
                sig_idx[0] = last_scan_pos.clamp(0, 15) as u8;
                nb_sig = 1;
                last_scan_pos - 1
            } else {
                15
            };

            let mut prev_sig = 0usize;
            if x_cg + 1 < gsize {
                prev_sig = usize::from(sig_group_flag[x_cg + 1][y_cg]);
            }
            if y_cg + 1 < gsize {
                prev_sig += usize::from(sig_group_flag[x_cg][y_cg + 1]) << 1;
            }

            if sig_group_flag[x_cg][y_cg] != 0 && n_end >= 0 {
                const CTX_IDX_MAP: [u8; 80] = [
                    0, 1, 4, 5, 2, 3, 4, 5, 6, 6, 8, 8, 7, 7, 8, 8,
                    1, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0,
                    2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0,
                    2, 1, 0, 0, 2, 1, 0, 0, 2, 1, 0, 0, 2, 1, 0, 0,
                    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
                ];
                let mut ctx_idx_map: [u8; 16] = [0; 16];
                let transform_skip_ctx = self.pic.sps.transform_skip_context_enabled_flag != 0
                    && (transform_skip_flag != 0 || bypass);
                let mut scf_offset = 0usize;
                if transform_skip_ctx {
                    ctx_idx_map.copy_from_slice(&CTX_IDX_MAP[64..80]);
                    if c_idx == 0 {
                        scf_offset = 40;
                    } else {
                        scf_offset = 14 + 27;
                    }
                } else {
                    if c_idx != 0 {
                        scf_offset = 27;
                    }
                    if log2_trafo_size == 2 {
                        ctx_idx_map.copy_from_slice(&CTX_IDX_MAP[0..16]);
                    } else {
                        let base = (prev_sig.min(3) + 1) << 4;
                        ctx_idx_map.copy_from_slice(&CTX_IDX_MAP[base..base + 16]);
                        if c_idx == 0 {
                            if x_cg > 0 || y_cg > 0 {
                                scf_offset += 3;
                            }
                            if log2_trafo_size == 3 {
                                scf_offset += if scan_idx == SCAN_DIAG { 9 } else { 15 };
                            } else {
                                scf_offset += 21;
                            }
                        } else if log2_trafo_size == 3 {
                            scf_offset += 9;
                        } else {
                            scf_offset += 12;
                        }
                    }
                }
                for n in (1..=(n_end as usize)).rev() {
                    let (x_c, y_c) = scan_offsets.within(n);
                    if self.significant_coeff_flag(
                        x_c,
                        y_c,
                        scf_offset,
                        &ctx_idx_map,
                    ) != 0
                    {
                        sig_idx[nb_sig] = n as u8;
                        nb_sig += 1;
                        implicit_non_zero = 0;
                    }
                }
                if implicit_non_zero == 0 {
                    if transform_skip_ctx {
                        if c_idx == 0 {
                            scf_offset = 42;
                        } else {
                            scf_offset = 16 + 27;
                        }
                    } else if i == 0 {
                        scf_offset = if c_idx == 0 { 0 } else { 27 };
                    } else {
                        scf_offset += 2;
                    }
                    if self.significant_coeff_flag_offset(scf_offset) != 0 {
                        sig_idx[nb_sig] = 0;
                        nb_sig += 1;
                    }
                } else {
                    sig_idx[nb_sig] = 0;
                    nb_sig += 1;
                }
            }

            if nb_sig > 0 {
                let mut ctx_set = if i > 0 && c_idx == 0 { 2usize } else { 0 };
                let mut c_rice_param = 0u32;
                let mut first_greater1_coeff_idx: isize = -1;
                let mut coeff_abs_level_greater1_flag = [0u8; 8];
                let mut sum_abs = 0i64;

                if i < num_last_subset && greater1_ctx == 0 {
                    ctx_set += 1;
                }
                greater1_ctx = 1;
                let last_nz_pos_in_cg = i32::from(sig_idx[0]);
                for (m, flag) in coeff_abs_level_greater1_flag
                    .iter_mut()
                    .enumerate()
                    .take(nb_sig.min(8))
                {
                    let inc = (ctx_set << 2) + greater1_ctx as usize;
                    *flag = self.coeff_abs_level_greater1_flag(c_idx, inc);
                    if *flag != 0 {
                        greater1_ctx = 0;
                        if first_greater1_coeff_idx == -1 {
                            first_greater1_coeff_idx = m as isize;
                        }
                    } else if greater1_ctx > 0 && greater1_ctx < 3 {
                        greater1_ctx += 1;
                    }
                }
                let first_nz_pos_in_cg =
                    i32::from(sig_idx[nb_sig - 1]);
                let sign_hidden = !(bypass
                    || (self.pic.sps.implicit_rdpcm_enabled_flag != 0
                        && self.pic.cu.pred_mode_intra()
                        && transform_skip_flag != 0
                        && (pred_mode_intra == 10 || pred_mode_intra == 26)))
                    && (last_nz_pos_in_cg - first_nz_pos_in_cg >= 4);
                if first_greater1_coeff_idx != -1 {
                    let idx = first_greater1_coeff_idx as usize;
                    coeff_abs_level_greater1_flag[idx] +=
                        self.coeff_abs_level_greater2_flag(c_idx, ctx_set);
                }
                let sign_hidden = sign_hidden
                    && self.pic.pps.sign_data_hiding_enabled_flag != 0;
                let mut coeff_sign_flag: u32 =
                    if self.pic.pps.sign_data_hiding_enabled_flag == 0 || !sign_hidden {
                        let bits = nb_sig as u32;
                        self.coeff_sign_flag_decode(bits) << (16 - bits)
                    } else {
                        let bits = nb_sig as u32 - 1;
                        self.coeff_sign_flag_decode(bits) << (16 - bits)
                    };

                for (m, &sig) in sig_idx.iter().enumerate().take(nb_sig) {
                    let n = usize::from(sig);
                    let (x_c, y_c) = scan_offsets.within(n);
                    let x_full = (x_cg << 2) + x_c;
                    let y_full = (y_cg << 2) + y_c;
                    let mut trans_coeff_level: i64;
                    if m < 8 {
                        trans_coeff_level =
                            1 + i64::from(coeff_abs_level_greater1_flag[m]);
                        let target = if m as isize == first_greater1_coeff_idx {
                            3
                        } else {
                            2
                        };
                        if trans_coeff_level == target {
                            let remaining = i64::from(
                                self.coeff_abs_level_remaining_decode(c_rice_param)?,
                            );
                            trans_coeff_level += remaining;
                            c_rice_param =
                                rice_param_update(trans_coeff_level, c_rice_param);
                        }
                    } else {
                        let remaining = i64::from(
                            self.coeff_abs_level_remaining_decode(c_rice_param)?,
                        );
                        trans_coeff_level = 1 + remaining;
                        c_rice_param =
                            rice_param_update(trans_coeff_level, c_rice_param);
                    }
                    if self.pic.pps.sign_data_hiding_enabled_flag != 0 && sign_hidden {
                        sum_abs += trans_coeff_level;
                        if n as i32 == first_nz_pos_in_cg && (sum_abs & 1) != 0 {
                            trans_coeff_level = -trans_coeff_level;
                        }
                    }
                    if (coeff_sign_flag & 0x8000) != 0 {
                        trans_coeff_level = -trans_coeff_level;
                    }
                    coeff_sign_flag <<= 1;
                    if !bypass {
                        let mut scale_m = 16i64;
                        if scaling_numeric_enabled {
                            if y_full != 0 || x_full != 0 || log2_trafo_size < 4 {
                                let pos = match log2_trafo_size {
                                    3 => ((y_full & 7) << 3) + (x_full & 7),
                                    4 => (((y_full >> 1) & 7) << 3)
                                        + ((x_full >> 1) & 7),
                                    5 => (((y_full >> 2) & 7) << 3)
                                        + ((x_full >> 2) & 7),
                                    _ => ((y_full & 3) << 2) + (x_full & 3),
                                };
                                scale_m = i64::from(scale_matrix[pos.min(63)]);
                            } else {
                                scale_m = dc_scale;
                            }
                        }
                        trans_coeff_level =
                            (trans_coeff_level * scale * scale_m + add) >> shift;
                        trans_coeff_level = trans_coeff_level.clamp(-32768, 32767);
                    }
                    if y_full < trafo_size && x_full < trafo_size {
                        coeffs[y_full * trafo_size + x_full] =
                            trans_coeff_level as i16;
                    }
                }
            }
        }

        if !bypass {
            if transform_skip_flag != 0 {
                transform::dequant_skip(&mut coeffs, log2_trafo_size);
            } else if self.pic.cu.pred_mode_intra() && c_idx == 0 && log2_trafo_size == 2 {
                transform::transform_4x4_luma(&mut coeffs);
            } else {
                let max_xy = last_x.max(last_y);
                if max_xy == 0 {
                    transform::idct_dc(&mut coeffs, log2_trafo_size);
                } else {
                    let mut col_limit = last_x + last_y + 4;
                    if max_xy < 4 {
                        col_limit = col_limit.min(4);
                    } else if max_xy < 8 {
                        col_limit = col_limit.min(8);
                    } else if max_xy < 12 {
                        col_limit = col_limit.min(24);
                    }
                    transform::idct(&mut coeffs, log2_trafo_size, col_limit);
                }
            }
        }
        self.add_residual(c_idx, x0, y0, log2_trafo_size, &coeffs);
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum ScanOffsets {
    Diag,
    Horiz,
    Vert,
}

impl ScanOffsets {
    fn within(self, n: usize) -> (usize, usize) {
        match self {
            ScanOffsets::Diag => {
                let (x, y) = tables::DIAG_SCAN4X4[n.min(15)];
                (usize::from(x), usize::from(y))
            }
            ScanOffsets::Horiz => (n & 3, n >> 2),
            ScanOffsets::Vert => (n >> 2, n & 3),
        }
    }
}

fn diag_within_inv(x: usize, y: usize) -> usize {
    tables::DIAG_SCAN4X4
        .iter()
        .position(|&(sx, sy)| usize::from(sx) == x && usize::from(sy) == y)
        .unwrap_or(0)
}

fn diag_group_coord(gsize: usize, index: usize) -> (usize, usize) {
    match gsize {
        1 => (0, 0),
        2 => {
            let table = [(0usize, 0usize), (0, 1), (1, 0), (1, 1)];
            table[index.min(3)]
        }
        4 => {
            let (x, y) = tables::DIAG_SCAN4X4[index.min(15)];
            (usize::from(x), usize::from(y))
        }
        _ => {
            let (x, y) = tables::DIAG_SCAN8X8[index.min(63)];
            (usize::from(x), usize::from(y))
        }
    }
}

fn diag_group_inv(gsize: usize, x: usize, y: usize) -> usize {
    for i in 0..gsize * gsize {
        if diag_group_coord(gsize, i) == (x, y) {
            return i;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::h265::params::{Pps, Sps};

    #[test]
    fn chroma_qp_table_at_boundaries() {
        assert_eq!(chroma_qp_mapping(1, 29), 29);
        assert_eq!(chroma_qp_mapping(1, 30), 29);
        assert_eq!(chroma_qp_mapping(1, 43), 37);
        assert_eq!(chroma_qp_mapping(1, 44), 38);
    }

    #[test]
    fn most_probable_mode_candidates_and_remainders() {
        assert_eq!(mpm_candidates(INTRA_DC, INTRA_DC), [0, 1, 26]);
        assert_eq!(mpm_candidates(INTRA_PLANAR, INTRA_PLANAR), [0, 1, 26]);
        assert_eq!(mpm_candidates(10, 10), [10, 9, 11]);
        assert_eq!(mpm_candidates(2, 10), [2, 10, 0]);
        assert_eq!(mpm_candidates(INTRA_PLANAR, INTRA_DC), [0, 1, 26]);
        assert_eq!(mpm_candidates(INTRA_PLANAR, 10), [0, 10, 1]);

        assert_eq!(mpm_rem_mode([2, 10, 0], 0), 1);
        assert_eq!(mpm_rem_mode([0, 1, 2], 0), 3);
        assert_eq!(mpm_rem_mode([0, 1, 2], 1), 4);
    }

    fn mpm_decoder(width: u16, height: u16) -> (PictureState, PictureSyntax, [u8; 16]) {
        let sps = Sps {
            chroma_format_idc: 1,
            pic_width_in_luma_samples: width,
            pic_height_in_luma_samples: height,
            log2_diff_max_min_luma_coding_block_size: 3,
            ..Sps::default()
        };
        let pps = Pps::default();
        let pic = PictureState::new(sps, pps).unwrap();
        let syn = PictureSyntax::new(pic.ctb_count);
        let data = [0u8; 16];
        (pic, syn, data)
    }

    #[test]
    fn most_probable_mode_uses_same_ctb_above_neighbour() {
        let (mut pic, mut syn, data) = mpm_decoder(64, 128);
        let width = pic.min_pu_width;
        pic.ctb_up_flag = true;
        pic.ctb_left_flag = true;
        pic.tab_ipm[3 * width + 4] = 10;
        pic.tab_ipm[4 * width + 3] = 2;
        pic.pu.mpm_idx = 1;
        let dec = ArithDecoder::new(&data).unwrap();
        let mut slice = SliceDecoder {
            pic: &mut pic,
            syn: &mut syn,
            data: &data,
            dec,
        };
        assert_eq!(slice.luma_intra_pred_mode(16, 16, 4, true).unwrap(), 10);
    }

    #[test]
    fn most_probable_mode_ignores_above_neighbour_in_the_ctb_above() {
        let (mut pic, mut syn, data) = mpm_decoder(64, 128);
        let width = pic.min_pu_width;
        pic.ctb_up_flag = true;
        pic.ctb_left_flag = true;
        pic.tab_ipm[15 * width + 4] = 10;
        pic.tab_ipm[16 * width + 3] = 2;
        pic.pu.mpm_idx = 1;
        let dec = ArithDecoder::new(&data).unwrap();
        let mut slice = SliceDecoder {
            pic: &mut pic,
            syn: &mut syn,
            data: &data,
            dec,
        };
        assert_eq!(slice.luma_intra_pred_mode(16, 64, 4, true).unwrap(), INTRA_DC);
    }

    #[test]
    fn scaling_dc_is_used_for_16_and_32_transforms() {
        let mut scaling = tables::ScalingFactors {
            sl: [[[0u8; 64]; 6]; 4],
            dc: [[16u8; 6]; 2],
        };
        scaling.dc[0][1] = 32;
        scaling.dc[1][1] = 24;
        assert_eq!(scaling_dc_scale(4, 1, &scaling), 32);
        assert_eq!(scaling_dc_scale(5, 1, &scaling), 24);
        assert_eq!(scaling_dc_scale(3, 1, &scaling), 16);
    }

    #[test]
    fn transquant_bypass_marks_samples_for_deblocking_skip() {
        let (mut pic, _syn, _data) = mpm_decoder(64, 64);
        mark_transquant_bypass(&mut pic, 8, 8, 3, true);
        assert!(pic.filter_bypass_at(8, 8));
        assert!(!pic.filter_bypass_at(0, 0));
        mark_transquant_bypass(&mut pic, 16, 16, 3, false);
        assert!(!pic.filter_bypass_at(16, 16));
    }

    #[test]
    fn coeff_abs_level_remaining_binarisation() {
        assert_eq!(coeff_abs_level_remaining_base(0, 0).unwrap(), (0, 0));
        assert_eq!(coeff_abs_level_remaining_base(0, 2).unwrap(), (0, 2));
        assert_eq!(coeff_abs_level_remaining_base(2, 4).unwrap(), (32, 4));
        assert_eq!(coeff_abs_level_remaining_base(3, 2).unwrap(), (12, 2));
        assert_eq!(coeff_abs_level_remaining_base(4, 0).unwrap(), (4, 1));
        assert_eq!(
            coeff_abs_level_remaining_base(20, 4).unwrap(),
            (((1u32 << 17) + 2) << 4, 21)
        );
        assert!(coeff_abs_level_remaining_base(20, 5).is_ok());
        assert!(coeff_abs_level_remaining_base(20, 6).is_err());
        assert!(coeff_abs_level_remaining_base(31, 0).is_err());
    }

    #[test]
    fn rice_parameter_update() {
        assert_eq!(rice_param_update(3, 0), 0);
        assert_eq!(rice_param_update(4, 0), 1);
        assert_eq!(rice_param_update(24, 3), 3);
        assert_eq!(rice_param_update(25, 3), 4);
        assert_eq!(rice_param_update(48, 4), 4);
        assert_eq!(rice_param_update(1000, 4), 4);
    }
}
