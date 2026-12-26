//! H.265 inter syntax of a coding unit: `cu_skip_flag`, `pred_mode_flag`
//! and `part_mode` (spec 7.3.8.5), `prediction_unit` (7.3.8.6) and
//! `mvd_coding` (7.3.8.9), with their binarisations (9.3.3) and context
//! increments (9.3.4.2). Each prediction unit's motion is derived (8.5.3.2),
//! stored and predicted (8.5.3.3) as soon as it is parsed, so the next
//! prediction unit sees it.

use crate::Error;
use crate::codec::h265::slice::SLICE_B;

use super::coding_unit::CodingUnit;
use super::inter;
use super::motion::{self, CodingBlock, Motion, PredBlock, PRED_BI, PRED_L0, PRED_L1};
use super::sample::Sample;
use super::slice_data::SliceDecoder;

/// The longest `abs_mvd_minus2` prefix read before the value is refused.
const MAX_MVD_PREFIX: u32 = 31;

/// `PartMode`, with the names of table 7-10.
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartMode {
    PART_2Nx2N,
    PART_2NxN,
    PART_Nx2N,
    PART_NxN,
    PART_2NxnU,
    PART_2NxnD,
    PART_nLx2N,
    PART_nRx2N,
}
use PartMode::*;

/// The prediction blocks of a coding block, in `partIdx` order.
pub struct PredBlocks {
    blocks: [PredBlock; 4],
    count: usize,
}

impl std::ops::Deref for PredBlocks {
    type Target = [PredBlock];

    fn deref(&self) -> &[PredBlock] {
        &self.blocks[..self.count]
    }
}

/// The prediction blocks of a coding block of side `size` at `(x0, y0)`
/// for each `PartMode` (spec 7.3.8.5).
pub fn prediction_blocks(x0: usize, y0: usize, size: usize, part_mode: PartMode) -> PredBlocks {
    let half = size / 2;
    let quarter = size / 4;
    // Where the second part starts, to the right and below. The first
    // reaches up to there, or to the end of the coding block.
    let (right, below) = match part_mode {
        PART_2Nx2N => (0, 0),
        PART_2NxN => (0, half),
        PART_Nx2N => (half, 0),
        PART_NxN => (half, half),
        PART_2NxnU => (0, quarter),
        PART_2NxnD => (0, size - quarter),
        PART_nLx2N => (quarter, 0),
        PART_nRx2N => (size - quarter, 0),
    };
    let mut out = PredBlocks { blocks: [PredBlock::default(); 4], count: 0 };
    let split = |at: usize| if at == 0 { [(0, size), (0, 0)] } else { [(0, at), (at, size - at)] };
    for (y, h) in split(below) {
        for (x, w) in split(right) {
            if w != 0 && h != 0 {
                let part_idx = out.count;
                out.blocks[part_idx] = PredBlock { x: x0 + x, y: y0 + y, w, h, part_idx };
                out.count += 1;
            }
        }
    }
    out
}

/// What a prediction unit codes outside merge mode: per list, whether it
/// is used, `ref_idx_lX`, `MvdLX` and `mvp_lX_flag`.
#[derive(Clone, Copy, Default)]
struct AmvpSyntax {
    used: [bool; 2],
    ref_idx: [usize; 2],
    mvd: [[i32; 2]; 2],
    mvp_flag: [usize; 2],
}

impl<S: Sample> SliceDecoder<'_, S> {
    /// `cu_skip_flag`; its context counts the left and above coding units
    /// that are available and skipped (spec 9.3.4.2.2).
    pub(super) fn cu_skip_flag(&mut self, cu: &CodingUnit) -> bool {
        let left = self.work.units_left[(cu.y - self.ctb.y) / 8];
        let above = self.work.units_above[cu.x / 8];
        let ctx_inc = usize::from(left.skipped) + usize::from(above.skipped);
        self.cabac.decode_decision(&mut self.contexts.cu_skip_flag[ctx_inc]) != 0
    }

    /// `pred_mode_flag`: 1 is `MODE_INTRA`.
    pub(super) fn pred_mode_is_intra(&mut self) -> bool {
        self.cabac.decode_decision(&mut self.contexts.pred_mode_flag[0]) != 0
    }

    /// One context coded bin of `part_mode`.
    fn part_mode_bin(&mut self, ctx_inc: usize) -> bool {
        self.cabac.decode_decision(&mut self.contexts.part_mode[ctx_inc]) != 0
    }

    /// `part_mode` of an intra coding unit (table 9-45), which only codes it
    /// at the minimum size.
    pub(super) fn intra_part_mode(&mut self) -> PartMode {
        if self.part_mode_bin(0) { PART_2Nx2N } else { PART_NxN }
    }

    /// `part_mode` of an inter coding unit (table 9-45). At the minimum
    /// size it chooses among 2NxN, Nx2N and (above 8x8) NxN; a larger one
    /// with AMP enabled codes a third context bin and a bypass bin for the
    /// asymmetric modes.
    fn inter_part_mode(&mut self, log2_cb_size: u32) -> PartMode {
        if self.part_mode_bin(0) {
            return PART_2Nx2N;
        }
        let horizontal = self.part_mode_bin(1);
        if log2_cb_size == self.set.log2_min_cb {
            if horizontal {
                PART_2NxN
            } else if log2_cb_size == 3 || self.part_mode_bin(2) {
                PART_Nx2N
            } else {
                PART_NxN
            }
        } else if !self.set.amp || self.part_mode_bin(3) {
            if horizontal { PART_2NxN } else { PART_Nx2N }
        } else {
            match (horizontal, self.bypass()) {
                (true, false) => PART_2NxnU,
                (true, true) => PART_2NxnD,
                (false, false) => PART_nLx2N,
                (false, true) => PART_nRx2N,
            }
        }
    }

    /// `rqt_root_cbf`.
    pub(super) fn rqt_root_cbf(&mut self) -> bool {
        self.cabac.decode_decision(&mut self.contexts.rqt_root_cbf[0]) != 0
    }

    /// `part_mode` and the prediction units of an inter coding unit.
    /// Returns whether it is one merged block, whose `rqt_root_cbf` is not
    /// coded.
    pub(super) fn inter_prediction(
        &mut self,
        cu: &mut CodingUnit,
        skipped: bool,
    ) -> Result<bool, Error> {
        if !skipped {
            cu.part_mode = self.inter_part_mode(cu.log2_size);
        }
        let mut merged = false;
        for pb in prediction_blocks(cu.x, cu.y, cu.size(), cu.part_mode).iter() {
            merged = self.prediction_unit(cu, pb, skipped)?;
        }
        Ok(merged && cu.part_mode == PART_2Nx2N)
    }

    /// Marks the edges between the prediction blocks of a coding unit for
    /// deblocking (8.7.2.3).
    pub(super) fn prediction_edges(&mut self, cu: &CodingUnit) {
        if cu.part_mode == PART_2Nx2N {
            return;
        }
        let size = cu.size();
        let blocks = prediction_blocks(cu.x, cu.y, size, cu.part_mode);
        // The last block starts where the edges are.
        let last = blocks[blocks.len() - 1];
        if last.x > cu.x {
            self.work.edges.vertical_prediction_edge(self.pic, last.x, cu.y, size);
        }
        if last.y > cu.y {
            self.work.edges.horizontal_prediction_edge(self.pic, cu.x, last.y, size);
        }
    }

    /// `merge_idx`: truncated rice with `cMax` `MaxNumMergeCand - 1`, the
    /// first bin context coded and the rest bypass.
    fn merge_idx(&mut self, max_num_merge_cand: usize) -> usize {
        if self.cabac.decode_decision(&mut self.contexts.merge_idx[0]) == 0 {
            return 0;
        }
        let mut value = 1usize;
        while value < max_num_merge_cand - 1 && self.bypass() {
            value += 1;
        }
        value
    }

    /// `inter_pred_idc` as prediction flags. A block with `nPbW + nPbH`
    /// 12 codes only the second bin and cannot be bi-predictive; the first
    /// bin's context is the coding quadtree depth.
    fn inter_pred_idc(&mut self, ct_depth: u8, w: usize, h: usize) -> u8 {
        let contexts = &mut self.contexts.inter_pred_idc;
        if w + h != 12 {
            let depth = usize::from(ct_depth).min(3);
            if self.cabac.decode_decision(&mut contexts[depth]) != 0 {
                return PRED_BI;
            }
        }
        if self.cabac.decode_decision(&mut contexts[4]) != 0 {
            PRED_L1
        } else {
            PRED_L0
        }
    }

    /// `ref_idx_l0` or `ref_idx_l1`: truncated rice with `cMax`
    /// `num_ref_idx_active - 1`; the first two bins use the two contexts
    /// both lists share, the rest are bypass.
    fn ref_idx(&mut self, num_active: usize) -> usize {
        let max = num_active - 1;
        let mut value = 0usize;
        while value < max.min(2)
            && self.cabac.decode_decision(&mut self.contexts.ref_idx[value]) != 0
        {
            value += 1;
        }
        if value == 2 {
            while value < max && self.bypass() {
                value += 1;
            }
        }
        value
    }

    /// `mvd_coding()`: both greater-0 flags, both greater-1 flags, then per
    /// component `abs_mvd_minus2` (Exp-Golomb order 1, bypass) and the sign.
    fn mvd_coding(&mut self) -> Result<[i32; 2], Error> {
        let mut greater0 = [false; 2];
        for flag in &mut greater0 {
            let context = &mut self.contexts.abs_mvd_greater0_flag[0];
            *flag = self.cabac.decode_decision(context) != 0;
        }
        let mut greater1 = [false; 2];
        for c in 0..2 {
            if greater0[c] {
                let context = &mut self.contexts.abs_mvd_greater1_flag[0];
                greater1[c] = self.cabac.decode_decision(context) != 0;
            }
        }
        let mut mvd = [0i32; 2];
        for c in 0..2 {
            if !greater0[c] {
                continue;
            }
            let magnitude = if greater1[c] {
                self.exp_golomb_bypass(1)? + 2
            } else {
                1
            };
            let negative = self.bypass();
            if magnitude > (1 << 15) || (!negative && magnitude == 1 << 15) {
                return Err(Error::Decode(format!(
                    "H.265 motion vector difference {}{magnitude} is outside -32768..32767",
                    if negative { "-" } else { "" }
                )));
            }
            mvd[c] = if negative {
                -(magnitude as i32)
            } else {
                magnitude as i32
            };
        }
        Ok(mvd)
    }

    /// A k-th order Exp-Golomb value from bypass bins (spec 9.3.3.3).
    fn exp_golomb_bypass(&mut self, mut k: u32) -> Result<u64, Error> {
        let mut value = 0u64;
        while self.bypass() {
            value += 1u64 << k;
            k += 1;
            if k > MAX_MVD_PREFIX {
                return Err(Error::Decode(
                    "H.265 abs_mvd_minus2 prefix is too long".into(),
                ));
            }
        }
        while k > 0 {
            k -= 1;
            value += u64::from(self.bypass()) << k;
        }
        Ok(value)
    }

    /// Parse one `prediction_unit()`, then derive, store and predict its
    /// motion. Returns `merge_flag`.
    fn prediction_unit(
        &mut self,
        cu: &CodingUnit,
        pb: &PredBlock,
        skipped: bool,
    ) -> Result<bool, Error> {
        let sh = self.header;
        let max_num_merge_cand = self.inter.max_num_merge_cand;
        let active = [
            usize::from(sh.num_ref_idx_l0_active_minus1) + 1,
            usize::from(sh.num_ref_idx_l1_active_minus1) + 1,
        ];

        let merge =
            skipped || self.cabac.decode_decision(&mut self.contexts.merge_flag[0]) != 0;
        let mut merge_idx = 0usize;
        let mut amvp = AmvpSyntax::default();
        if merge {
            if max_num_merge_cand > 1 {
                merge_idx = self.merge_idx(max_num_merge_cand);
            }
        } else {
            let pred = if sh.slice_type == SLICE_B {
                self.inter_pred_idc(cu.ct_depth, pb.w, pb.h)
            } else {
                PRED_L0
            };
            for (list, &num_active) in active.iter().enumerate() {
                if pred & (1 << list) == 0 {
                    continue;
                }
                amvp.used[list] = true;
                if num_active > 1 {
                    amvp.ref_idx[list] = self.ref_idx(num_active);
                }
                if list == 1 && sh.mvd_l1_zero_flag != 0 && pred == PRED_BI {
                    amvp.mvd[1] = [0, 0];
                } else {
                    amvp.mvd[list] = self.mvd_coding()?;
                }
                let context = &mut self.contexts.mvp_flag[0];
                amvp.mvp_flag[list] = usize::from(self.cabac.decode_decision(context));
            }
        }
        if !self.reconstruct {
            return Ok(merge);
        }

        let cb = CodingBlock { x: cu.x, y: cu.y, size: cu.size(), part_mode: cu.part_mode };
        let around = motion::Surroundings { pic: self.pic, ctb: &self.ctb, inter: self.inter };
        let motion = if merge {
            motion::merge_motion(&around, &cb, pb, merge_idx)
        } else {
            let mut motion = Motion { pred: 0, ref_idx: [-1, -1], mv: [[0, 0]; 2] };
            for list in 0..2 {
                if amvp.used[list] {
                    let (ref_idx, mvp_flag) = (amvp.ref_idx[list], amvp.mvp_flag[list]);
                    let mvp = motion::amvp_predictor(&around, pb, list, ref_idx, mvp_flag);
                    motion.pred |= 1 << list;
                    motion.ref_idx[list] = ref_idx.min(15) as i8;
                    motion.mv[list] = motion::add_mvd(mvp, amvp.mvd[list]);
                }
            }
            motion
        };
        let stored = self.inter.resolve(motion);
        self.pic.motion.store(pb.x, pb.y, pb.w, pb.h, stored);
        inter::predict_block(self.pic, self.inter, &mut self.work.scratch, pb, &stored);
        Ok(merge)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn asymmetric_partitions_split_at_a_quarter() {
        let blocks = prediction_blocks(32, 16, 16, PART_2NxnU);
        assert_eq!(
            blocks.iter().map(|b| (b.x, b.y, b.w, b.h, b.part_idx)).collect::<Vec<_>>(),
            [(32, 16, 16, 4, 0), (32, 20, 16, 12, 1)]
        );
        let blocks = prediction_blocks(0, 0, 32, PART_nRx2N);
        assert_eq!(
            blocks.iter().map(|b| (b.x, b.y, b.w, b.h)).collect::<Vec<_>>(),
            [(0, 0, 24, 32), (24, 0, 8, 32)]
        );
        assert_eq!(prediction_blocks(0, 0, 16, PART_NxN).len(), 4);
        assert_eq!(prediction_blocks(0, 0, 16, PART_2Nx2N).len(), 1);
        let corners = |mode| {
            let blocks = prediction_blocks(8, 24, 8, mode);
            blocks.iter().map(|b| (b.x, b.y, b.w, b.h, b.part_idx)).collect::<Vec<_>>()
        };
        let quarters = [(8, 24, 4, 4, 0), (12, 24, 4, 4, 1), (8, 28, 4, 4, 2), (12, 28, 4, 4, 3)];
        assert_eq!(corners(PART_NxN), quarters);
        assert_eq!(corners(PART_2NxN), [(8, 24, 8, 4, 0), (8, 28, 8, 4, 1)]);
        assert_eq!(corners(PART_Nx2N), [(8, 24, 4, 8, 0), (12, 24, 4, 8, 1)]);
        assert_eq!(corners(PART_2NxnD), [(8, 24, 8, 6, 0), (8, 30, 8, 2, 1)]);
        assert_eq!(corners(PART_nLx2N), [(8, 24, 2, 8, 0), (10, 24, 6, 8, 1)]);
    }
}
