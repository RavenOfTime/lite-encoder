//! VP9 mode info (spec 6.4.5 to 6.4.20): what is kept of each block, the
//! mode info of blocks in intra frames and in inter frames, the contexts
//! that choose their probabilities (9.3.2) and the counting of what was
//! read (9.3.4).

use super::bits::BoolDecoder;
use super::header::{CompoundRefs, ReferenceMode, Segmentation, SEG_LVL_REF_FRAME, SEG_LVL_SKIP, TX_MODE_SELECT};
use super::intra::DC_PRED;
use super::mvpred::{use_mv_hp, MvSearch};
use super::probs::{Counts, MvComponentCounts, ProbContext};
use super::tables::*;
use super::tile::TileDecoder;
use crate::Error;

/// A motion vector in 1/8 luma samples.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Mv {
    pub row: i16,
    pub col: i16,
}

impl Mv {
    pub fn negated(self) -> Mv {
        Mv {
            row: self.row.wrapping_neg(),
            col: self.col.wrapping_neg(),
        }
    }
}

/// `BlockMvs[ refList ][ block ]`, indexed by 4x4 block, then by reference
/// list. A block of 8x8 or more has the same vectors in all four.
pub type BlockMvs = [[Mv; 2]; 4];

/// What is kept of each block for its neighbours, the loop filter and the
/// next frame, apart from its motion vectors.
#[derive(Clone, Copy, Debug, Default)]
pub struct BlockInfo {
    pub mi_size: u8,
    pub tx_size: u8,
    pub skip: bool,
    pub segment_id: u8,
    /// An intra mode (0 to 9) or an inter mode (NEARESTMV to NEWMV).
    pub y_mode: u8,
    /// The intra modes of the four 4x4 blocks.
    pub sub_modes: [u8; 4],
    /// 0 is INTRA_FRAME in the first entry and NONE in the second.
    pub ref_frame: [u8; 2],
    pub interp_filter: u8,
}

impl BlockInfo {
    pub fn is_inter(&self) -> bool {
        self.ref_frame[0] > INTRA_FRAME
    }

    fn is_compound(&self) -> bool {
        self.ref_frame[1] > INTRA_FRAME
    }

    fn uses(&self, ref_frame: u8) -> bool {
        self.ref_frame.contains(&ref_frame)
    }
}

/// The blocks of one frame, and which block covers each 8x8 position.
#[derive(Clone, Debug, Default)]
pub struct ModeMap {
    pub rows: usize,
    pub cols: usize,
    /// Index into `blocks` and `mvs` for each position, row by row.
    grid: Vec<u32>,
    pub blocks: Vec<BlockInfo>,
    pub mvs: Vec<BlockMvs>,
}

impl ModeMap {
    /// A map with every position covered by an intra block that is never
    /// read in a well-formed frame.
    pub fn new(rows: usize, cols: usize) -> Self {
        ModeMap {
            rows,
            cols,
            grid: vec![0; rows * cols],
            blocks: vec![BlockInfo::default()],
            mvs: vec![BlockMvs::default()],
        }
    }

    /// The index in `blocks` and `mvs` of the block at a position.
    #[inline]
    pub fn index(&self, row: usize, col: usize) -> usize {
        self.grid[row * self.cols + col] as usize
    }

    #[inline]
    pub fn block(&self, row: usize, col: usize) -> &BlockInfo {
        &self.blocks[self.index(row, col)]
    }

    /// Stores a block over the part of its area that is inside the frame.
    pub fn store(&mut self, row: usize, col: usize, info: BlockInfo, mvs: BlockMvs) {
        let index = self.blocks.len() as u32;
        self.blocks.push(info);
        self.mvs.push(mvs);
        let high = usize::from(NUM_8X8_BLOCKS_HIGH_LOOKUP[usize::from(info.mi_size)]).min(self.rows - row);
        let wide = usize::from(NUM_8X8_BLOCKS_WIDE_LOOKUP[usize::from(info.mi_size)]).min(self.cols - col);
        for line in self.grid.chunks_exact_mut(self.cols).skip(row).take(high) {
            line[col..col + wide].fill(index);
        }
    }

    /// SegmentIds, row by row.
    pub fn segment_ids(&self) -> Vec<u8> {
        self.grid.iter().map(|&at| self.blocks[at as usize].segment_id).collect()
    }
}

/// The blocks above and to the left, where there are any (AvailU, AvailL).
#[derive(Clone, Copy, Debug, Default)]
pub struct Neighbours {
    pub above: Option<BlockInfo>,
    pub left: Option<BlockInfo>,
}

impl Neighbours {
    /// The context of `skip`.
    fn skip_ctx(&self) -> usize {
        let skip = |block: Option<BlockInfo>| usize::from(block.is_some_and(|block| block.skip));
        skip(self.above) + skip(self.left)
    }

    /// The context of `tx_size`.
    fn tx_size_ctx(&self, max_tx_size: u8) -> usize {
        // A skipped block says nothing about sizes, so it counts as the
        // largest one. A missing block counts as the other one.
        let size = |block: BlockInfo| if block.skip { max_tx_size } else { block.tx_size };
        let (above, left) = match (self.above.map(size), self.left.map(size)) {
            (Some(above), Some(left)) => (above, left),
            (Some(one), None) | (None, Some(one)) => (one, one),
            (None, None) => (max_tx_size, max_tx_size),
        };
        usize::from(above + left > max_tx_size)
    }

    /// The context of `is_inter`.
    fn is_inter_ctx(&self) -> usize {
        match (self.above, self.left) {
            (Some(above), Some(left)) => match (above.is_inter(), left.is_inter()) {
                (false, false) => 3,
                (true, true) => 0,
                _ => 1,
            },
            (Some(one), None) | (None, Some(one)) => 2 * usize::from(!one.is_inter()),
            (None, None) => 0,
        }
    }

    /// The context of `interp_filter`: 3 stands for a neighbour that has no
    /// filter.
    fn interp_filter_ctx(&self) -> usize {
        let filter = |block: Option<BlockInfo>| match block {
            Some(block) if block.is_inter() => usize::from(block.interp_filter),
            _ => 3,
        };
        match (filter(self.above), filter(self.left)) {
            (above, left) if above == left => above,
            (3, one) | (one, 3) => one,
            _ => 3,
        }
    }

    /// The context of `comp_mode`.
    fn comp_mode_ctx(&self, fixed_ref: u8) -> usize {
        let is_fixed = |block: &BlockInfo| block.ref_frame[0] == fixed_ref;
        match (&self.above, &self.left) {
            (Some(above), Some(left)) => match (above.is_compound(), left.is_compound()) {
                (false, false) => usize::from(is_fixed(above) != is_fixed(left)),
                (false, true) => 2 + usize::from(is_fixed(above) || !above.is_inter()),
                (true, false) => 2 + usize::from(is_fixed(left) || !left.is_inter()),
                (true, true) => 4,
            },
            (Some(one), None) | (None, Some(one)) => {
                if one.is_compound() {
                    3
                } else {
                    usize::from(is_fixed(one))
                }
            }
            (None, None) => 1,
        }
    }

    /// The context of `comp_ref`. `var_ref_idx` is VarRefIdx, the place of
    /// the variable reference in a compound block.
    fn comp_ref_ctx(&self, refs: &CompoundRefs, var_ref_idx: usize) -> usize {
        let var = |block: &BlockInfo| {
            if block.is_compound() {
                block.ref_frame[var_ref_idx]
            } else {
                block.ref_frame[0]
            }
        };
        let last = refs.var[1];
        match (&self.above, &self.left) {
            (Some(above), Some(left)) => match (above.is_inter(), left.is_inter()) {
                (false, false) => 2,
                (true, false) => 1 + 2 * usize::from(var(above) != last),
                (false, true) => 1 + 2 * usize::from(var(left) != last),
                (true, true) => {
                    let (a, l) = (var(above), var(left));
                    if a == l && a == last {
                        return 0;
                    }
                    match (above.is_compound(), left.is_compound()) {
                        (false, false) => {
                            let pair = [refs.fixed, refs.var[0]];
                            if [a, l] == pair || [l, a] == pair {
                                4
                            } else if a == l {
                                3
                            } else {
                                1
                            }
                        }
                        (true, true) => {
                            if a == l {
                                4
                            } else {
                                2
                            }
                        }
                        (above_compound, _) => {
                            let (compound, single) = if above_compound { (a, l) } else { (l, a) };
                            if compound == last && single != last {
                                1
                            } else if single == last && compound != last {
                                2
                            } else {
                                4
                            }
                        }
                    }
                }
            },
            (Some(one), None) | (None, Some(one)) => {
                if !one.is_inter() {
                    2
                } else if one.is_compound() {
                    4 * usize::from(var(one) != last)
                } else {
                    3 * usize::from(var(one) != last)
                }
            }
            (None, None) => 2,
        }
    }

    /// The context of `single_ref_p1`: LAST_FRAME or not.
    fn single_ref_p1_ctx(&self) -> usize {
        let last = |block: &BlockInfo| usize::from(block.uses(LAST_FRAME));
        let alone = |block: &BlockInfo| {
            if !block.is_inter() {
                2
            } else if block.is_compound() {
                1 + last(block)
            } else {
                4 * last(block)
            }
        };
        match (&self.above, &self.left) {
            (Some(above), Some(left)) => match (above.is_inter(), left.is_inter()) {
                (false, false) => 2,
                (true, false) => alone(above),
                (false, true) => alone(left),
                (true, true) => match (above.is_compound(), left.is_compound()) {
                    (false, false) => 2 * last(above) + 2 * last(left),
                    (true, true) => 1 + (last(above) | last(left)),
                    (above_compound, _) => {
                        let (compound, single) = if above_compound { (above, left) } else { (left, above) };
                        3 * last(single) + last(compound)
                    }
                },
            },
            (Some(one), None) | (None, Some(one)) => alone(one),
            (None, None) => 2,
        }
    }

    /// The context of `single_ref_p2`: GOLDEN_FRAME or ALTREF_FRAME.
    fn single_ref_p2_ctx(&self) -> usize {
        let golden = |block: &BlockInfo| usize::from(block.uses(GOLDEN_FRAME));
        let is_last = |block: &BlockInfo| block.ref_frame[0] == LAST_FRAME;
        match (&self.above, &self.left) {
            (Some(above), Some(left)) => match (above.is_inter(), left.is_inter()) {
                (false, false) => 2,
                (true, false) | (false, true) => {
                    let one = if above.is_inter() { above } else { left };
                    if one.is_compound() {
                        1 + 2 * golden(one)
                    } else if is_last(one) {
                        3
                    } else {
                        4 * golden(one)
                    }
                }
                (true, true) => match (above.is_compound(), left.is_compound()) {
                    (false, false) => match (is_last(above), is_last(left)) {
                        (true, true) => 3,
                        (true, false) => 4 * golden(left),
                        (false, true) => 4 * golden(above),
                        (false, false) => 2 * golden(above) + 2 * golden(left),
                    },
                    (true, true) => {
                        if above.ref_frame == left.ref_frame {
                            3 * golden(above)
                        } else {
                            2
                        }
                    }
                    (above_compound, _) => {
                        let (compound, single) = if above_compound { (above, left) } else { (left, above) };
                        match single.ref_frame[0] {
                            GOLDEN_FRAME => 3 + golden(compound),
                            ALTREF_FRAME => golden(compound),
                            _ => 1 + 2 * golden(compound),
                        }
                    }
                },
            },
            (Some(one), None) | (None, Some(one)) => {
                if !one.is_inter() || (is_last(one) && !one.is_compound()) {
                    2
                } else if one.is_compound() {
                    3 * golden(one)
                } else {
                    4 * golden(one)
                }
            }
            (None, None) => 2,
        }
    }
}

/// The mode info of the block being decoded.
pub struct Block {
    pub mi_row: usize,
    pub mi_col: usize,
    pub neighbours: Neighbours,
    pub info: BlockInfo,
    pub uv_mode: u8,
    pub mvs: BlockMvs,
}

/// Reads one bool and counts it.
fn read_counted(bd: &mut BoolDecoder, probability: u8, counts: &mut [u32; 2]) -> bool {
    let value = bd.read_bool(probability);
    counts[usize::from(value)] += 1;
    value
}

/// Reads one tree-coded value and counts it.
fn read_tree_counted(bd: &mut BoolDecoder, tree: &[i8], probs: &[u8], counts: &mut [u32]) -> u8 {
    let value = bd.read_tree(tree, |node| probs[node]);
    counts[usize::from(value)] += 1;
    value
}

/// segment_id: a tree with the probabilities of the frame header.
fn read_segment_id(bd: &mut BoolDecoder, segmentation: &Segmentation) -> u8 {
    bd.read_tree(&SEGMENT_TREE, |node| segmentation.tree_probs[node])
}

/// intra_segment_id( ) (6.4.7). Intra frames read the segment id with
/// the tree probabilities only; the prediction probabilities are for inter
/// frames.
fn intra_segment_id(bd: &mut BoolDecoder, segmentation: &Segmentation) -> u8 {
    if segmentation.enabled && segmentation.update_map {
        read_segment_id(bd, segmentation)
    } else {
        0
    }
}

/// read_mv_component( comp ) (6.4.20). Without `use_hp` the last bit is not
/// read; it is then 1, and still counted as such.
fn read_mv_component(
    bd: &mut BoolDecoder,
    probs: &ProbContext,
    comp: usize,
    use_hp: bool,
    counts: &mut MvComponentCounts,
) -> i32 {
    let negative = read_counted(bd, probs.mv_sign[comp], &mut counts.sign);
    let class = read_tree_counted(bd, &MV_CLASS_TREE, &probs.mv_class[comp], &mut counts.class);
    let read_hp = |bd: &mut BoolDecoder, probability: u8, counts: &mut [u32; 2]| {
        let bit = !use_hp || bd.read_bool(probability);
        counts[usize::from(bit)] += 1;
        i32::from(bit)
    };
    let magnitude = if class == 0 {
        let bit = usize::from(read_counted(bd, probs.mv_class0_bit[comp], &mut counts.class0_bit));
        let fr = read_tree_counted(bd, &MV_FR_TREE, &probs.mv_class0_fr[comp][bit], &mut counts.class0_fr[bit]);
        let hp = read_hp(bd, probs.mv_class0_hp[comp], &mut counts.class0_hp);
        ((bit as i32) << 3 | i32::from(fr) << 1 | hp) + 1
    } else {
        let mut d = 0;
        for i in 0..usize::from(class) {
            d |= i32::from(read_counted(bd, probs.mv_bits[comp][i], &mut counts.bits[i])) << i;
        }
        let fr = read_tree_counted(bd, &MV_FR_TREE, &probs.mv_fr[comp], &mut counts.fr);
        let hp = read_hp(bd, probs.mv_hp[comp], &mut counts.hp);
        // CLASS0_SIZE is 2.
        (2 << (class + 2)) + (d << 3 | i32::from(fr) << 1 | hp) + 1
    };
    if negative {
        -magnitude
    } else {
        magnitude
    }
}

/// read_mv( ref ) (6.4.19): `best` plus the difference read. A vector out of
/// the range 7.4.13 allows is an error.
fn read_mv(
    bd: &mut BoolDecoder,
    probs: &ProbContext,
    counts: &mut Counts,
    best: Mv,
    allow_high_precision_mv: bool,
) -> Result<Mv, Error> {
    let use_hp = allow_high_precision_mv && use_mv_hp(best);
    let joint = read_tree_counted(bd, &MV_JOINT_TREE, &probs.mv_joint, &mut counts.mv_joint);
    let mut diff = [0i32; 2];
    // MV_JOINT_HNZVZ (1) changes the column only, MV_JOINT_HZVNZ (2) the
    // row only, MV_JOINT_HNZVNZ (3) both.
    if joint & 2 != 0 {
        diff[0] = read_mv_component(bd, probs, 0, use_hp, &mut counts.mv[0]);
    }
    if joint & 1 != 0 {
        diff[1] = read_mv_component(bd, probs, 1, use_hp, &mut counts.mv[1]);
    }
    let row = i32::from(best.row) + diff[0];
    let col = i32::from(best.col) + diff[1];
    let valid = -(1 << 14) + 1..(1 << 14) - 1;
    if !valid.contains(&row) || !valid.contains(&col) {
        return Err(Error::Decode(format!("VP9 motion vector ({row}, {col}) is out of range")));
    }
    Ok(Mv {
        row: row as i16,
        col: col as i16,
    })
}

impl TileDecoder<'_> {
    /// read_skip( ) (6.4.8).
    fn read_skip(&mut self, bd: &mut BoolDecoder, block: &Block) -> bool {
        if self.header.segmentation.feature_active(block.info.segment_id, SEG_LVL_SKIP) {
            return true;
        }
        let ctx = block.neighbours.skip_ctx();
        read_counted(bd, self.probs.skip[ctx], &mut self.counts.skip[ctx])
    }

    /// read_tx_size( allowSelect ) (6.4.10).
    fn read_tx_size(&mut self, bd: &mut BoolDecoder, block: &Block, allow_select: bool) -> u8 {
        let mi_size = block.info.mi_size;
        let max_tx_size = MAX_TXSIZE_LOOKUP[usize::from(mi_size)];
        if !allow_select || self.tx_mode != TX_MODE_SELECT || mi_size < BLOCK_8X8 {
            return max_tx_size.min(TX_MODE_TO_BIGGEST_TX_SIZE[usize::from(self.tx_mode)]);
        }
        let ctx = block.neighbours.tx_size_ctx(max_tx_size);
        let tree: &[i8] = match max_tx_size {
            3 => &TX_SIZE_32_TREE,
            2 => &TX_SIZE_16_TREE,
            _ => &TX_SIZE_8_TREE,
        };
        let max = usize::from(max_tx_size);
        read_tree_counted(bd, tree, &self.probs.tx[max][ctx], &mut self.counts.tx[max][ctx])
    }

    /// intra_frame_mode_info( ) (6.4.6). Its modes have fixed probabilities
    /// chosen by the neighbours' modes, and are not counted.
    pub(super) fn intra_frame_mode_info(&mut self, bd: &mut BoolDecoder, block: &mut Block) {
        block.info.segment_id = intra_segment_id(bd, &self.header.segmentation);
        block.info.skip = self.read_skip(bd, block);
        block.info.tx_size = self.read_tx_size(bd, block, true);

        // The above and left contexts of default_intra_mode (9.3.2).
        let mi_size = block.info.mi_size;
        let above = block.neighbours.above.map_or([DC_PRED; 4], |block| block.sub_modes);
        let left = block.neighbours.left.map_or([DC_PRED; 4], |block| block.sub_modes);
        let mut read_mode = |above_mode: u8, left_mode: u8| {
            let probs = &KF_Y_MODE_PROBS[usize::from(above_mode)][usize::from(left_mode)];
            bd.read_tree(&INTRA_MODE_TREE, |node| probs[node])
        };
        let sub_modes = &mut block.info.sub_modes;
        if mi_size >= BLOCK_8X8 {
            *sub_modes = [read_mode(above[2], left[1]); 4];
        } else {
            let num4x4w = usize::from(NUM_4X4_BLOCKS_WIDE_LOOKUP[usize::from(mi_size)]);
            let num4x4h = usize::from(NUM_4X4_BLOCKS_HIGH_LOOKUP[usize::from(mi_size)]);
            for idy in (0..2).step_by(num4x4h) {
                for idx in (0..2).step_by(num4x4w) {
                    let above_mode = if idy > 0 { sub_modes[idx] } else { above[2 + idx] };
                    let left_mode = if idx > 0 { sub_modes[idy * 2] } else { left[1 + idy * 2] };
                    fill_sub_blocks(sub_modes, idy * 2 + idx, num4x4w, num4x4h, read_mode(above_mode, left_mode));
                }
            }
        }
        // y_mode is the last mode read.
        block.info.y_mode = sub_modes[3];
        let probs = &KF_UV_MODE_PROBS[usize::from(block.info.y_mode)];
        block.uv_mode = bd.read_tree(&INTRA_MODE_TREE, |node| probs[node]);
    }

    /// inter_frame_mode_info( ) (6.4.11).
    pub(super) fn inter_frame_mode_info(&mut self, bd: &mut BoolDecoder, block: &mut Block) -> Result<(), Error> {
        block.info.segment_id = self.inter_segment_id(bd, block);
        block.info.skip = self.read_skip(bd, block);
        // read_is_inter( ) (6.4.13).
        let segmentation = &self.header.segmentation;
        let segment = usize::from(block.info.segment_id);
        let is_inter = if segmentation.feature_active(block.info.segment_id, SEG_LVL_REF_FRAME) {
            segmentation.feature_data[segment][SEG_LVL_REF_FRAME] != i16::from(INTRA_FRAME)
        } else {
            let ctx = block.neighbours.is_inter_ctx();
            read_counted(bd, self.probs.is_inter[ctx], &mut self.counts.is_inter[ctx])
        };
        block.info.tx_size = self.read_tx_size(bd, block, !block.info.skip || !is_inter);
        if is_inter {
            self.inter_block_mode_info(bd, block)
        } else {
            self.intra_block_mode_info(bd, block);
            Ok(())
        }
    }

    /// inter_segment_id( ) (6.4.12).
    fn inter_segment_id(&mut self, bd: &mut BoolDecoder, block: &Block) -> u8 {
        let segmentation = &self.header.segmentation;
        if !segmentation.enabled {
            return 0;
        }
        if segmentation.update_map && !segmentation.temporal_update {
            return read_segment_id(bd, segmentation);
        }
        let predicted = self.predicted_segment_id(block);
        if !segmentation.update_map {
            return predicted;
        }
        let (row, col) = (block.mi_row, block.mi_col);
        let ctx = self.left_seg_pred[row & 7] + self.above_seg_pred[col];
        let seg_id_predicted = bd.read_bool(segmentation.pred_probs[usize::from(ctx)]);
        let wide = usize::from(NUM_8X8_BLOCKS_WIDE_LOOKUP[usize::from(block.info.mi_size)]);
        let high = usize::from(NUM_8X8_BLOCKS_HIGH_LOOKUP[usize::from(block.info.mi_size)]);
        self.above_seg_pred[col..col + wide].fill(u8::from(seg_id_predicted));
        self.left_seg_pred[row & 7..(row & 7) + high].fill(u8::from(seg_id_predicted));
        if seg_id_predicted {
            predicted
        } else {
            read_segment_id(bd, segmentation)
        }
    }

    /// get_segment_id( ) (6.4.14): the smallest id the previous map has in
    /// the block's area.
    fn predicted_segment_id(&self, block: &Block) -> u8 {
        if self.prev_segment_ids.is_empty() {
            return 0;
        }
        let wide = usize::from(NUM_8X8_BLOCKS_WIDE_LOOKUP[usize::from(block.info.mi_size)]);
        let high = usize::from(NUM_8X8_BLOCKS_HIGH_LOOKUP[usize::from(block.info.mi_size)]);
        let end = (block.mi_col + wide).min(self.mi_cols);
        self.prev_segment_ids
            .chunks_exact(self.mi_cols)
            .skip(block.mi_row)
            .take(high)
            .flat_map(|row| &row[block.mi_col..end])
            .fold(7, |least, &id| least.min(id))
    }

    /// intra_block_mode_info( ) (6.4.15): an intra block in an inter frame.
    /// Its modes have adaptive probabilities that do not depend on the
    /// neighbours.
    fn intra_block_mode_info(&mut self, bd: &mut BoolDecoder, block: &mut Block) {
        let mi_size = block.info.mi_size;
        let ctx = if mi_size >= BLOCK_8X8 {
            usize::from(SIZE_GROUP_LOOKUP[usize::from(mi_size)])
        } else {
            0
        };
        let probs = &self.probs.y_mode[ctx];
        let counts = &mut self.counts.y_mode[ctx];
        let mut read_mode = || read_tree_counted(bd, &INTRA_MODE_TREE, probs, counts);
        let sub_modes = &mut block.info.sub_modes;
        if mi_size >= BLOCK_8X8 {
            *sub_modes = [read_mode(); 4];
        } else {
            let num4x4w = usize::from(NUM_4X4_BLOCKS_WIDE_LOOKUP[usize::from(mi_size)]);
            let num4x4h = usize::from(NUM_4X4_BLOCKS_HIGH_LOOKUP[usize::from(mi_size)]);
            for idy in (0..2).step_by(num4x4h) {
                for idx in (0..2).step_by(num4x4w) {
                    fill_sub_blocks(sub_modes, idy * 2 + idx, num4x4w, num4x4h, read_mode());
                }
            }
        }
        block.info.y_mode = sub_modes[3];
        let y_mode = usize::from(block.info.y_mode);
        block.uv_mode = read_tree_counted(
            bd,
            &INTRA_MODE_TREE,
            &self.probs.uv_mode[y_mode],
            &mut self.counts.uv_mode[y_mode],
        );
    }

    /// read_ref_frames( ) (6.4.17).
    fn read_ref_frames(&mut self, bd: &mut BoolDecoder, block: &Block) -> [u8; 2] {
        let segmentation = &self.header.segmentation;
        let segment = block.info.segment_id;
        if segmentation.feature_active(segment, SEG_LVL_REF_FRAME) {
            // Two bits, and not 0 here.
            return [segmentation.feature_data[usize::from(segment)][SEG_LVL_REF_FRAME] as u8, 0];
        }
        let neighbours = &block.neighbours;
        let compound = match self.reference_mode {
            ReferenceMode::Single => false,
            ReferenceMode::Compound => true,
            ReferenceMode::Select => {
                let ctx = neighbours.comp_mode_ctx(self.compound_refs.fixed);
                read_counted(bd, self.probs.comp_mode[ctx], &mut self.counts.comp_mode[ctx])
            }
        };
        if compound {
            // The reference with sign bias 1 comes second.
            let fixed_idx = usize::from(self.header.ref_frame_sign_bias[usize::from(self.compound_refs.fixed)]);
            let var_idx = 1 - fixed_idx;
            let ctx = neighbours.comp_ref_ctx(&self.compound_refs, var_idx);
            let comp_ref = read_counted(bd, self.probs.comp_ref[ctx], &mut self.counts.comp_ref[ctx]);
            let mut refs = [0; 2];
            refs[fixed_idx] = self.compound_refs.fixed;
            refs[var_idx] = self.compound_refs.var[usize::from(comp_ref)];
            return refs;
        }
        let ctx = neighbours.single_ref_p1_ctx();
        if !read_counted(bd, self.probs.single_ref[ctx][0], &mut self.counts.single_ref[ctx][0]) {
            return [LAST_FRAME, 0];
        }
        let ctx = neighbours.single_ref_p2_ctx();
        if read_counted(bd, self.probs.single_ref[ctx][1], &mut self.counts.single_ref[ctx][1]) {
            [ALTREF_FRAME, 0]
        } else {
            [GOLDEN_FRAME, 0]
        }
    }

    /// inter_block_mode_info( ) (6.4.16) with assign_mv( ) (6.4.18).
    ///
    /// The candidates a mode does not need are not searched for: only the
    /// mode context is needed to read the mode.
    fn inter_block_mode_info(&mut self, bd: &mut BoolDecoder, block: &mut Block) -> Result<(), Error> {
        let mi_size = block.info.mi_size;
        block.info.ref_frame = self.read_ref_frames(bd, block);
        let refs = block.info.ref_frame;
        let lists = 1 + usize::from(refs[1] > INTRA_FRAME);
        for &ref_frame in &refs[..lists] {
            // Checked before any use, and once for each block that uses it.
            if self.references[usize::from(ref_frame) - 1].scale.is_none() {
                return Err(Error::Decode(
                    "VP9 block uses a reference frame whose size is out of range".into(),
                ));
            }
        }
        let search = MvSearch {
            map: &self.modes,
            prev: self.prev_modes,
            sign_bias: self.header.ref_frame_sign_bias,
            mi_row: block.mi_row,
            mi_col: block.mi_col,
            mi_size,
            mi_col_start: self.mi_col_start,
            mi_col_end: self.mi_col_end,
        };
        let allow_hp = self.header.allow_high_precision_mv;
        let mode_ctx = search.mode_context();
        let mode_probs = &self.probs.inter_mode[mode_ctx];
        let mode_counts = &mut self.counts.inter_mode[mode_ctx];
        let mut read_mode =
            |bd: &mut BoolDecoder| NEARESTMV + read_tree_counted(bd, &INTER_MODE_TREE, mode_probs, mode_counts);

        let mut y_mode = ZEROMV;
        if self.header.segmentation.feature_active(block.info.segment_id, SEG_LVL_SKIP) {
            if mi_size < BLOCK_8X8 {
                return Err(Error::Decode(
                    "VP9 block smaller than 8x8 in a segment coded as skipped".into(),
                ));
            }
        } else if mi_size >= BLOCK_8X8 {
            y_mode = read_mode(bd);
        }
        block.info.interp_filter = if self.header.interpolation_filter == SWITCHABLE {
            let ctx = block.neighbours.interp_filter_ctx();
            read_tree_counted(
                bd,
                &INTERP_FILTER_TREE,
                &self.probs.interp_filter[ctx],
                &mut self.counts.interp_filter[ctx],
            )
        } else {
            self.header.interpolation_filter
        };

        if mi_size >= BLOCK_8X8 {
            let mut mvs = [Mv::default(); 2];
            for (mv, &ref_frame) in mvs.iter_mut().zip(&refs[..lists]) {
                *mv = match y_mode {
                    NEARESTMV => search.best_ref_mvs(ref_frame, allow_hp, 1)[0],
                    NEARMV => search.best_ref_mvs(ref_frame, allow_hp, 2)[1],
                    NEWMV => {
                        let best = search.best_ref_mvs(ref_frame, allow_hp, 1)[0];
                        read_mv(bd, self.probs, self.counts, best, allow_hp)?
                    }
                    _ => Mv::default(),
                };
            }
            block.mvs = [mvs; 4];
        } else {
            let mut best = [Mv::default(); 2];
            for (mv, &ref_frame) in best.iter_mut().zip(&refs[..lists]) {
                *mv = search.best_ref_mvs(ref_frame, allow_hp, 1)[0];
            }
            let num4x4w = usize::from(NUM_4X4_BLOCKS_WIDE_LOOKUP[usize::from(mi_size)]);
            let num4x4h = usize::from(NUM_4X4_BLOCKS_HIGH_LOOKUP[usize::from(mi_size)]);
            for idy in (0..2).step_by(num4x4h) {
                for idx in (0..2).step_by(num4x4w) {
                    let sub_block = idy * 2 + idx;
                    let mode_counts = &mut self.counts.inter_mode[mode_ctx];
                    y_mode = NEARESTMV + read_tree_counted(bd, &INTER_MODE_TREE, mode_probs, mode_counts);
                    let mut mvs = [Mv::default(); 2];
                    for (list, mv) in mvs.iter_mut().enumerate().take(lists) {
                        *mv = match y_mode {
                            NEARESTMV | NEARMV => {
                                let done = block.mvs.map(|mvs| mvs[list]);
                                search.sub8x8_mvs(refs[list], sub_block, done)[usize::from(y_mode - NEARESTMV)]
                            }
                            NEWMV => read_mv(bd, self.probs, self.counts, best[list], allow_hp)?,
                            _ => Mv::default(),
                        };
                    }
                    fill_sub_blocks(&mut block.mvs, sub_block, num4x4w, num4x4h, mvs);
                }
            }
        }
        block.info.y_mode = y_mode;
        Ok(())
    }
}

/// Copies one value to the 4x4 blocks that share it: `wide` by `high` of
/// them, starting at `first`.
fn fill_sub_blocks<T: Copy>(values: &mut [T; 4], first: usize, wide: usize, high: usize, value: T) {
    for y in 0..high {
        for x in 0..wide {
            values[first + 2 * y + x] = value;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::vp9::bits::encode_bools;

    /// The (bit, node) path to `value` in a tree in the 9.3.1 layout.
    fn tree_path(tree: &[i8], value: u8) -> Vec<(bool, usize)> {
        fn search(tree: &[i8], n: usize, value: u8, path: &mut Vec<(bool, usize)>) -> bool {
            for bit in [false, true] {
                path.push((bit, n >> 1));
                let next = tree[n + usize::from(bit)];
                let found = if next <= 0 {
                    (-next) as u8 == value
                } else {
                    search(tree, next as usize, value, path)
                };
                if found {
                    return true;
                }
                path.pop();
            }
            false
        }
        let mut path = Vec::new();
        assert!(search(tree, 0, value, &mut path));
        path
    }

    #[test]
    fn intra_segment_ids_use_the_tree_probabilities() {
        let segmentation = Segmentation {
            enabled: true,
            update_map: true,
            tree_probs: [200, 30, 100, 220, 40, 150, 90],
            pred_probs: [10, 20, 30],
            ..Segmentation::default()
        };
        let ids = [5u8, 0, 7, 3, 1, 6, 2, 4, 5, 5];
        let symbols: Vec<(bool, u8)> = ids
            .iter()
            .flat_map(|&id| tree_path(&SEGMENT_TREE, id))
            .map(|(bit, node)| (bit, segmentation.tree_probs[node]))
            .collect();
        let data = encode_bools(&symbols);
        let mut bd = BoolDecoder::new(&data).unwrap();
        for &id in &ids {
            assert_eq!(intra_segment_id(&mut bd, &segmentation), id);
        }

        // Without update_map nothing is read and the id is 0.
        let mut bd = BoolDecoder::new(&data).unwrap();
        let off = Segmentation { update_map: false, ..segmentation };
        assert_eq!(intra_segment_id(&mut bd, &off), 0);
    }

    /// The symbols of one tree-coded value.
    fn tree_symbols(tree: &[i8], probs: &[u8], value: u8) -> Vec<(bool, u8)> {
        tree_path(tree, value).into_iter().map(|(bit, node)| (bit, probs[node])).collect()
    }

    /// The symbols of one vector component. `hp` is `None` where it is not
    /// coded.
    fn component(probs: &ProbContext, comp: usize, negative: bool, class: u8, d: usize, fr: u8, hp: Option<bool>) -> Vec<(bool, u8)> {
        let mut out = vec![(negative, probs.mv_sign[comp])];
        out.extend(tree_symbols(&MV_CLASS_TREE, &probs.mv_class[comp], class));
        if class == 0 {
            out.push((d == 1, probs.mv_class0_bit[comp]));
            out.extend(tree_symbols(&MV_FR_TREE, &probs.mv_class0_fr[comp][d], fr));
            out.extend(hp.map(|hp| (hp, probs.mv_class0_hp[comp])));
        } else {
            out.extend((0..usize::from(class)).map(|i| ((d >> i) & 1 == 1, probs.mv_bits[comp][i])));
            out.extend(tree_symbols(&MV_FR_TREE, &probs.mv_fr[comp], fr));
            out.extend(hp.map(|hp| (hp, probs.mv_hp[comp])));
        }
        out
    }

    /// Eight bits that show that exactly the right symbols were read.
    const TAIL: [(bool, u8); 8] = [
        (true, 128), (false, 128), (true, 128), (true, 128), (false, 128), (false, 128), (true, 128), (false, 128),
    ];

    #[test]
    fn vector_of_class_0_and_of_class_3_with_high_precision() {
        let probs = ProbContext::default();
        // Joint 3: both components.
        let mut symbols = tree_symbols(&MV_JOINT_TREE, &probs.mv_joint, 3);
        // Row: class 0, whole sample 1, fraction 2, eighth 0:
        // -((1 << 3 | 2 << 1 | 0) + 1) = -13.
        symbols.extend(component(&probs, 0, true, 0, 1, 2, Some(false)));
        // Column: class 3 starts at 2 << 5 = 64, d = 5, fraction 3, eighth
        // 1: 64 + (5 << 3 | 3 << 1 | 1) + 1 = 112.
        symbols.extend(component(&probs, 1, false, 3, 5, 3, Some(true)));
        symbols.extend(TAIL);
        let data = encode_bools(&symbols);
        let mut bd = BoolDecoder::new(&data).unwrap();
        let mut counts = Counts::new();
        let mv = read_mv(&mut bd, &probs, &mut counts, Mv { row: 8, col: -16 }, true).unwrap();
        assert_eq!(mv, Mv { row: 8 - 13, col: -16 + 112 });
        assert_eq!(bd.read_literal(8), 0b1011_0010);

        assert_eq!(counts.mv_joint, [0, 0, 0, 1]);
        let row = MvComponentCounts {
            sign: [0, 1],
            class: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            class0_bit: [0, 1],
            class0_fr: [[0; 4], [0, 0, 1, 0]],
            class0_hp: [1, 0],
            ..MvComponentCounts::default()
        };
        assert_eq!(counts.mv[0], row);
        let mut col = MvComponentCounts {
            sign: [1, 0],
            fr: [0, 0, 0, 1],
            hp: [0, 1],
            ..MvComponentCounts::default()
        };
        col.class[3] = 1;
        col.bits[0] = [0, 1];
        col.bits[1] = [1, 0];
        col.bits[2] = [0, 1];
        assert_eq!(counts.mv[1], col);
    }

    #[test]
    fn vector_without_high_precision_has_its_last_bit_set() {
        let probs = ProbContext::default();
        let mut symbols = tree_symbols(&MV_JOINT_TREE, &probs.mv_joint, 3);
        symbols.extend(component(&probs, 0, true, 0, 1, 2, None));
        symbols.extend(component(&probs, 1, false, 3, 5, 0, None));
        symbols.extend(TAIL);
        let data = encode_bools(&symbols);
        // Either the frame has no high precision, or the prediction is 8
        // samples long or more.
        for (best, allowed) in [(Mv { row: 8, col: -16 }, false), (Mv { row: 64, col: 0 }, true)] {
            let mut bd = BoolDecoder::new(&data).unwrap();
            let mut counts = Counts::new();
            let mv = read_mv(&mut bd, &probs, &mut counts, best, allowed).unwrap();
            // -((1 << 3 | 2 << 1 | 1) + 1) and 64 + (5 << 3 | 0 | 1) + 1.
            assert_eq!(mv, Mv { row: best.row - 14, col: best.col + 106 });
            assert_eq!(bd.read_literal(8), 0b1011_0010);
            // The bit that was not read is counted as 1 all the same.
            assert_eq!(counts.mv[0].class0_hp, [0, 1]);
            assert_eq!(counts.mv[1].hp, [0, 1]);
        }
    }

    #[test]
    fn joints_choose_the_components() {
        let probs = ProbContext::default();
        for (joint, expected) in [(0u8, (0, 0)), (1, (0, 1)), (2, (1, 0))] {
            let mut symbols = tree_symbols(&MV_JOINT_TREE, &probs.mv_joint, joint);
            if joint > 0 {
                let comp = usize::from(joint == 1);
                symbols.extend(component(&probs, comp, false, 0, 0, 0, Some(false)));
            }
            symbols.extend(TAIL);
            let data = encode_bools(&symbols);
            let mut bd = BoolDecoder::new(&data).unwrap();
            let mv = read_mv(&mut bd, &probs, &mut Counts::new(), Mv::default(), true).unwrap();
            assert_eq!((mv.row, mv.col), expected, "joint {joint}");
            assert_eq!(bd.read_literal(8), 0b1011_0010);
        }
    }

    #[test]
    fn vector_out_of_range_is_an_error() {
        let probs = ProbContext::default();
        // Class 10, everything at its largest: 8192 + 8184 + 7 + 1 = 16384.
        let mut symbols = tree_symbols(&MV_JOINT_TREE, &probs.mv_joint, 1);
        symbols.extend(component(&probs, 1, false, 10, 1023, 3, None));
        let data = encode_bools(&symbols);
        let read = |col| {
            let mut bd = BoolDecoder::new(&data).unwrap();
            read_mv(&mut bd, &probs, &mut Counts::new(), Mv { row: 0, col }, false)
        };
        assert!(read(0).is_err());
        assert!(read(-1).is_err());
        assert_eq!(read(-2).unwrap(), Mv { row: 0, col: 16382 });
    }

    fn intra() -> BlockInfo {
        BlockInfo::default()
    }

    fn single(ref_frame: u8) -> BlockInfo {
        BlockInfo {
            ref_frame: [ref_frame, 0],
            ..BlockInfo::default()
        }
    }

    fn compound(first: u8, second: u8) -> BlockInfo {
        BlockInfo {
            ref_frame: [first, second],
            ..BlockInfo::default()
        }
    }

    fn near(above: Option<BlockInfo>, left: Option<BlockInfo>) -> Neighbours {
        Neighbours { above, left }
    }

    #[test]
    fn intra_neighbours_have_no_filter() {
        let sharp = BlockInfo { interp_filter: 2, ..single(LAST_FRAME) };
        let smooth = BlockInfo { interp_filter: 1, ..single(LAST_FRAME) };
        // An intra block's filter field says nothing.
        let odd = BlockInfo { interp_filter: 1, ..intra() };
        assert_eq!(near(Some(sharp), Some(sharp)).interp_filter_ctx(), 2);
        assert_eq!(near(Some(sharp), Some(smooth)).interp_filter_ctx(), 3);
        assert_eq!(near(Some(sharp), Some(odd)).interp_filter_ctx(), 2);
        assert_eq!(near(Some(odd), Some(sharp)).interp_filter_ctx(), 2);
        assert_eq!(near(Some(odd), Some(odd)).interp_filter_ctx(), 3);
        assert_eq!(near(None, Some(smooth)).interp_filter_ctx(), 1);
        assert_eq!(near(None, None).interp_filter_ctx(), 3);
    }

    #[test]
    fn is_inter_contexts() {
        let (i, s) = (Some(intra()), Some(single(LAST_FRAME)));
        assert_eq!(near(i, i).is_inter_ctx(), 3);
        assert_eq!(near(i, s).is_inter_ctx(), 1);
        assert_eq!(near(s, i).is_inter_ctx(), 1);
        assert_eq!(near(s, s).is_inter_ctx(), 0);
        assert_eq!(near(i, None).is_inter_ctx(), 2);
        assert_eq!(near(None, s).is_inter_ctx(), 0);
        assert_eq!(near(None, None).is_inter_ctx(), 0);
    }

    /// The reference contexts of 9.3.2 for each kind of neighbours, with
    /// ALTREF_FRAME as the fixed compound reference: comp_mode, comp_ref,
    /// single_ref_p1 and single_ref_p2.
    #[test]
    fn reference_contexts() {
        const L: u8 = LAST_FRAME;
        const G: u8 = GOLDEN_FRAME;
        const A: u8 = ALTREF_FRAME;
        let refs = CompoundRefs { fixed: A, var: [L, G] };
        let i = Some(intra());
        let s = |frame| Some(single(frame));
        let c = |frame| Some(compound(frame, A));
        let cases = [
            (None, None, [1, 2, 2, 2]),
            // One neighbour.
            (i, None, [0, 2, 2, 2]),
            (s(L), None, [0, 3, 4, 2]),
            (s(G), None, [0, 0, 0, 4]),
            (s(A), None, [1, 3, 0, 0]),
            (c(L), None, [3, 4, 2, 0]),
            (c(G), None, [3, 0, 1, 3]),
            // Intra and something else.
            (i, i, [0, 2, 2, 2]),
            (i, s(L), [0, 3, 4, 3]),
            (i, s(G), [0, 1, 0, 4]),
            (i, s(A), [1, 3, 0, 0]),
            (i, c(L), [3, 3, 2, 1]),
            (i, c(G), [3, 1, 1, 3]),
            // Two single references.
            (s(L), s(L), [0, 3, 4, 3]),
            (s(L), s(G), [0, 1, 2, 4]),
            (s(L), s(A), [1, 4, 2, 0]),
            (s(G), s(G), [0, 0, 0, 4]),
            (s(G), s(A), [1, 1, 0, 2]),
            (s(A), s(A), [0, 3, 0, 0]),
            // A single reference and a compound block.
            (s(L), c(L), [2, 4, 4, 1]),
            (s(L), c(G), [2, 1, 3, 3]),
            (s(G), c(L), [2, 2, 1, 3]),
            (s(G), c(G), [2, 0, 0, 4]),
            (s(A), c(L), [3, 4, 1, 0]),
            (s(A), c(G), [3, 1, 0, 1]),
            // Two compound blocks.
            (c(L), c(L), [4, 4, 2, 0]),
            (c(L), c(G), [4, 2, 2, 2]),
            (c(G), c(G), [4, 0, 1, 3]),
        ];
        for (above, left, expected) in cases {
            // Every rule treats the two neighbours alike.
            for neighbours in [near(above, left), near(left, above)] {
                let got = [
                    neighbours.comp_mode_ctx(refs.fixed),
                    neighbours.comp_ref_ctx(&refs, 0),
                    neighbours.single_ref_p1_ctx(),
                    neighbours.single_ref_p2_ctx(),
                ];
                assert_eq!(got, expected, "{neighbours:?}");
            }
        }
    }

    #[test]
    fn skipped_neighbours_count_as_the_largest_transform() {
        let block = |tx_size, skip| Some(BlockInfo { tx_size, skip, ..intra() });
        assert_eq!(near(block(1, false), block(2, false)).tx_size_ctx(3), 0);
        assert_eq!(near(block(1, false), block(2, true)).tx_size_ctx(3), 1);
        assert_eq!(near(block(2, false), None).tx_size_ctx(3), 1);
        assert_eq!(near(None, block(1, false)).tx_size_ctx(3), 0);
        assert_eq!(near(None, None).tx_size_ctx(3), 1);
    }
}
