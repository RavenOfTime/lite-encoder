//! Motion vector prediction (7.10.2): the stack of candidate vectors from
//! the blocks around, from the motion field and from the global motion, with
//! the contexts that come out of it, and the reading of a vector difference
//! (5.11.31, 5.11.32). Intra block copy uses the same with `INTRA_FRAME` as
//! its reference.

use super::frame::BlockInfo;
use super::header::{FrameHeader, WarpType};
use super::tables::*;
use super::tile::{Block, TileDecoder};

/// `MAX_REF_MV_STACK_SIZE`, `REF_CAT_LEVEL` and `MV_BORDER` (3).
const MAX_STACK: usize = 8;
const REF_CAT_LEVEL: u32 = 640;
const MV_BORDER: i32 = 128;
/// `WARPEDMODEL_PREC_BITS` (3).
const WARPEDMODEL_PREC_BITS: u32 = 16;

/// A vector as rows and columns in eighths of a luma sample.
pub type Mv = [i32; 2];

/// What the find MV stack process (7.10.2) gives.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MvStack {
    /// `RefStackMv`. With one reference the second vector stays 0. Up to
    /// two entries past `count` hold the global vector.
    pub mvs: [[Mv; 2]; MAX_STACK],
    /// `WeightStack`.
    weights: [u32; MAX_STACK],
    /// `NumMvFound`.
    pub count: usize,
    /// `GlobalMvs`.
    pub global: [Mv; 2],
    /// `NewMvContext`, `RefMvContext` and `ZeroMvContext`.
    pub new_mv_ctx: usize,
    pub ref_mv_ctx: usize,
    pub zero_mv_ctx: usize,
    /// `FoundMatch`, and whether `NewMvCount` is above 0.
    found: bool,
    found_new: bool,
}

/// The references whose vectors a search looks for.
struct Target {
    /// `RefFrame`.
    refs: [i8; 2],
    is_compound: bool,
    /// Whether `GmType` is above `TRANSLATION`, so that a block with global
    /// motion has no single vector of its own.
    warps: [bool; 2],
}

impl MvStack {
    /// The end of the search stack processes (7.10.2.8, 7.10.2.9).
    fn add(&mut self, mvs: [Mv; 2], weight: u32) {
        if let Some(at) = self.mvs[..self.count].iter().position(|m| *m == mvs) {
            self.weights[at] += weight;
        } else if self.count < MAX_STACK {
            self.mvs[self.count] = mvs;
            self.weights[self.count] = weight;
            self.count += 1;
        }
    }

    /// The add reference motion vector process (7.10.2.7). The vectors of
    /// this frame's blocks already have its precision (7.10.2.10).
    fn add_candidate(&mut self, target: &Target, block: &BlockInfo, weight: u32) {
        if !block.is_inter {
            return;
        }
        if target.is_compound {
            if block.ref_frame != target.refs {
                return;
            }
            let mut mvs = block.mvs.map(|mv| mv.map(i32::from));
            if block.y_mode == GLOBAL_GLOBALMV {
                for (list, mv) in mvs.iter_mut().enumerate() {
                    if target.warps[list] {
                        *mv = self.global[list];
                    }
                }
            }
            self.found = true;
            self.found_new |= has_newmv(block.y_mode);
            self.add(mvs, weight);
            return;
        }
        for list in 0..2 {
            if block.ref_frame[list] != target.refs[0] {
                continue;
            }
            let has_global_mode = matches!(block.y_mode, GLOBALMV | GLOBAL_GLOBALMV);
            let mv = if has_global_mode && target.warps[0] && is_large(usize::from(block.size)) {
                self.global[0]
            } else {
                block.mvs[list].map(i32::from)
            };
            self.found = true;
            self.found_new |= has_newmv(block.y_mode);
            self.add([mv, [0; 2]], weight);
        }
    }

    /// The sorting process (7.10.2.11): heavy entries first, equal ones in
    /// their order.
    fn sort(&mut self, start: usize, end: usize) {
        for i in start + 1..end {
            for j in (start + 1..=i).rev() {
                if self.weights[j - 1] >= self.weights[j] {
                    break;
                }
                self.weights.swap(j - 1, j);
                self.mvs.swap(j - 1, j);
            }
        }
    }

    /// `DrlCtxStack[ idx ]` (7.10.2.14).
    pub fn drl_ctx(&self, idx: usize) -> usize {
        if idx + 1 >= self.count {
            return 0;
        }
        match (self.weights[idx] >= REF_CAT_LEVEL, self.weights[idx + 1] >= REF_CAT_LEVEL) {
            (true, true) => 0,
            (true, false) => 1,
            (false, _) => 2,
        }
    }

    /// `FoundMatch`, which is 0 from here on.
    fn take_found(&mut self) -> bool {
        std::mem::take(&mut self.found)
    }
}

/// Whether both sides of a block have at least 8 luma samples.
pub fn is_large(size: usize) -> bool {
    MI_WIDTH_LOG2[size].min(MI_HEIGHT_LOG2[size]) >= 1
}

/// The lower precision process (7.10.2.10).
pub fn lower_precision(header: &FrameHeader, mv: Mv) -> Mv {
    if header.allow_high_precision_mv {
        mv
    } else if header.force_integer_mv {
        mv.map(|v| ((v.abs() + 3) >> 3 << 3) * v.signum())
    } else {
        // An odd value goes one towards 0.
        mv.map(|v| v - (v & 1) * v.signum())
    }
}

/// The setup global MV process (7.10.2.1): the global motion at the middle
/// of a block, for the reference frame named `reference`.
pub fn global_mv(header: &FrameHeader, b: &Block, reference: i8) -> Mv {
    if reference <= 0 {
        return [0; 2];
    }
    let (kind, params) = &header.global_motion[reference as usize];
    let mv = match kind {
        WarpType::Identity => return [0; 2],
        WarpType::Translation => {
            [0, 1].map(|i| params[i] >> (WARPEDMODEL_PREC_BITS - 3))
        }
        _ => {
            let x = (b.col * 4 + b.w4 * 2) as i64 - 1;
            let y = (b.row * 4 + b.h4 * 2) as i64 - 1;
            let p = params.map(i64::from);
            let one = 1 << WARPEDMODEL_PREC_BITS;
            let xc = (p[2] - one) * x + p[3] * y + p[0];
            let yc = p[4] * x + (p[5] - one) * y + p[1];
            // Round2Signed(), to an eighth or to a quarter of a sample.
            let coarse = u32::from(!header.allow_high_precision_mv);
            let shift = WARPEDMODEL_PREC_BITS - 3 + coarse;
            [yc, xc].map(|v| {
                let size = (v.abs() + (1 << (shift - 1))) >> shift << coarse;
                (size * v.signum()) as i32
            })
        }
    };
    lower_precision(header, mv)
}

impl TileDecoder<'_> {
    /// The find MV stack process (7.10.2) for the references of `b`.
    pub fn find_mv_stack(&self, b: &Block) -> MvStack {
        let is_compound = b.ref_frame[1] > 0;
        let warps = |list: usize| {
            let reference = b.ref_frame[list].max(0) as usize;
            self.header.global_motion[reference].0 > WarpType::Translation
        };
        let target = &Target {
            refs: b.ref_frame,
            is_compound,
            warps: [warps(0), is_compound && warps(1)],
        };
        let mut stack = MvStack::default();
        stack.global[0] = global_mv(self.header, b, b.ref_frame[0]);
        if is_compound {
            stack.global[1] = global_mv(self.header, b, b.ref_frame[1]);
        }

        self.scan_row(b, -1, target, &mut stack);
        let mut found_above = stack.take_found();
        self.scan_col(b, -1, target, &mut stack);
        let mut found_left = stack.take_found();
        if b.w4.max(b.h4) <= 16 {
            self.scan_point(b, -1, b.w4 as isize, target, &mut stack);
        }
        found_above |= stack.take_found();
        let close_matches = usize::from(found_above) + usize::from(found_left);
        let nearest = stack.count;
        let has_new = stack.found_new;
        for weight in &mut stack.weights[..nearest] {
            *weight += REF_CAT_LEVEL;
        }
        if self.header.use_ref_frame_mvs {
            self.scan_temporal(b, is_compound, &mut stack);
        }
        self.scan_point(b, -1, -1, target, &mut stack);
        self.scan_row(b, -3, target, &mut stack);
        found_above |= stack.take_found();
        self.scan_col(b, -3, target, &mut stack);
        found_left |= stack.take_found();
        if b.h4 > 1 {
            self.scan_row(b, -5, target, &mut stack);
        }
        found_above |= stack.take_found();
        if b.w4 > 1 {
            self.scan_col(b, -5, target, &mut stack);
        }
        found_left |= stack.take_found();
        let total_matches = usize::from(found_above) + usize::from(found_left);

        stack.sort(0, nearest);
        stack.sort(nearest, stack.count);
        if stack.count < 2 {
            self.extra_search(b, is_compound, &mut stack);
        }
        // The context and clamping process (7.10.2.14).
        for mvs in &mut stack.mvs[..stack.count] {
            for mv in &mut mvs[..1 + usize::from(is_compound)] {
                mv[0] = clamp_mv(mv[0], b.row, b.h4, self.frame.mi_rows);
                mv[1] = clamp_mv(mv[1], b.col, b.w4, self.frame.mi_cols);
            }
        }
        (stack.new_mv_ctx, stack.ref_mv_ctx) = match close_matches {
            0 => (total_matches.min(1), total_matches),
            1 => (3 - usize::from(has_new), 2 + total_matches),
            _ => (5 - usize::from(has_new), 5),
        };
        stack
    }

    /// The scan row process (7.10.2.2).
    fn scan_row(&self, b: &Block, mut delta_row: isize, target: &Target, stack: &mut MvStack) {
        let end4 = b.w4.min(self.frame.mi_cols - b.col).min(16);
        let far = delta_row < -1;
        let mut delta_col = 0;
        if far {
            delta_row += (b.row & 1) as isize;
            delta_col = 1 - (b.col & 1) as isize;
        }
        let mut i = 0;
        while i < end4 {
            let row = b.row as isize + delta_row;
            let col = (b.col + i) as isize + delta_col;
            if !self.is_inside(row, col) {
                break;
            }
            let block = self.frame.block(row as usize, col as usize);
            let length = step(b.w4, 1 << MI_WIDTH_LOG2[usize::from(block.size)], delta_row < -1);
            stack.add_candidate(target, block, length as u32 * 2);
            i += length;
        }
    }

    /// The scan col process (7.10.2.3).
    fn scan_col(&self, b: &Block, mut delta_col: isize, target: &Target, stack: &mut MvStack) {
        let end4 = b.h4.min(self.frame.mi_rows - b.row).min(16);
        let far = delta_col < -1;
        let mut delta_row = 0;
        if far {
            delta_row = 1 - (b.row & 1) as isize;
            delta_col += (b.col & 1) as isize;
        }
        let mut i = 0;
        while i < end4 {
            let row = (b.row + i) as isize + delta_row;
            let col = b.col as isize + delta_col;
            if !self.is_inside(row, col) {
                break;
            }
            let Some(block) = self.frame.decoded_block(row as usize, col as usize) else { break };
            let length = step(b.h4, 1 << MI_HEIGHT_LOG2[usize::from(block.size)], delta_col < -1);
            stack.add_candidate(target, block, length as u32 * 2);
            i += length;
        }
    }

    /// The scan point process (7.10.2.4). A block that isn't decoded yet
    /// adds nothing.
    fn scan_point(
        &self,
        b: &Block,
        delta_row: isize,
        delta_col: isize,
        target: &Target,
        stack: &mut MvStack,
    ) {
        let (row, col) = (b.row as isize + delta_row, b.col as isize + delta_col);
        if self.is_inside(row, col) {
            if let Some(block) = self.frame.decoded_block(row as usize, col as usize) {
                stack.add_candidate(target, block, 4);
            }
        }
    }

    /// The temporal scan process (7.10.2.5).
    fn scan_temporal(&self, b: &Block, is_compound: bool, stack: &mut MvStack) {
        let step_of = |size4: usize| if size4 >= 16 { 4 } else { 2 };
        for delta_row in (0..b.h4.min(16)).step_by(step_of(b.h4)) {
            for delta_col in (0..b.w4.min(16)).step_by(step_of(b.w4)) {
                self.add_temporal(b, delta_row, delta_col as isize, is_compound, stack);
            }
        }
        if (2..16).contains(&b.h4) && (2..16).contains(&b.w4) {
            let (w4, h4) = (b.w4 as isize, b.h4);
            for (delta_row, delta_col) in [(h4, -2), (h4, w4), (h4 - 2, w4)] {
                // check_sb_border(): only inside the same 64x64 block.
                let col = (b.col & 15) as isize + delta_col;
                if (b.row & 15) + delta_row < 16 && (0..16).contains(&col) {
                    self.add_temporal(b, delta_row, delta_col, is_compound, stack);
                }
            }
        }
    }

    /// The temporal sample process (7.10.2.6).
    fn add_temporal(
        &self,
        b: &Block,
        delta_row: usize,
        delta_col: isize,
        is_compound: bool,
        stack: &mut MvStack,
    ) {
        let row = (b.row + delta_row) as isize | 1;
        let col = (b.col as isize + delta_col) | 1;
        if !self.is_inside(row, col) {
            return;
        }
        let is_first = delta_row == 0 && delta_col == 0;
        if is_first {
            stack.zero_mv_ctx = 1;
        }
        let Some(sample) = self.refs.motion_field.at(row as usize >> 1, col as usize >> 1) else {
            return;
        };
        let mut mvs = [[0; 2]; 2];
        for (list, mv) in mvs.iter_mut().enumerate().take(1 + usize::from(is_compound)) {
            let projected = self.refs.motion_field.project(sample, b.ref_frame[list]);
            *mv = lower_precision(self.header, projected);
        }
        if is_first {
            let is_far = (0..2).any(|list| {
                (0..2).any(|i| (mvs[list][i] - stack.global[list][i]).abs() >= 16)
            });
            stack.zero_mv_ctx = usize::from(is_far);
        }
        stack.add(mvs, 2);
    }

    /// The extra search process (7.10.2.12, 7.10.2.13): vectors of the
    /// neighbours to other references, then the global ones.
    fn extra_search(&self, b: &Block, is_compound: bool, stack: &mut MvStack) {
        // RefIdMvs and RefDiffMvs with their counts, by list.
        let mut same = [Candidates::default(); 2];
        let mut other = [Candidates::default(); 2];
        let w4 = b.w4.min(16).min(self.frame.mi_cols - b.col);
        let h4 = b.h4.min(16).min(self.frame.mi_rows - b.row);
        let count4 = w4.min(h4);
        for above in [true, false] {
            if !(if above { b.avail_up } else { b.avail_left }) {
                continue;
            }
            let mut i = 0;
            while i < count4 && stack.count < 2 {
                let block = if above {
                    self.frame.block(b.row - 1, b.col + i)
                } else {
                    self.frame.block(b.row + i, b.col - 1)
                };
                let size = usize::from(block.size);
                i += 1 << if above { MI_WIDTH_LOG2[size] } else { MI_HEIGHT_LOG2[size] };
                for list in 0..2 {
                    let reference = block.ref_frame[list];
                    if reference <= 0 {
                        continue;
                    }
                    let mv = block.mvs[list].map(i32::from);
                    let turned = |wanted: i8| {
                        let bias = &self.header.sign_bias;
                        let differs = bias[reference as usize] != bias[wanted as usize];
                        if differs { mv.map(|v| -v) } else { mv }
                    };
                    if !is_compound {
                        let mvs = [turned(b.ref_frame[0]), [0; 2]];
                        if !stack.mvs[..stack.count].contains(&mvs) {
                            stack.add(mvs, 2);
                        }
                        continue;
                    }
                    for (wanted, (same, other)) in
                        b.ref_frame.iter().zip(same.iter_mut().zip(&mut other))
                    {
                        if reference == *wanted && same.count < 2 {
                            same.push(mv);
                        } else if other.count < 2 {
                            other.push(turned(*wanted));
                        }
                    }
                }
            }
        }
        if !is_compound {
            for mvs in &mut stack.mvs[stack.count.min(2)..2] {
                *mvs = [stack.global[0], [0; 2]];
            }
            return;
        }
        let mut combined = [[[0; 2]; 2]; 2];
        for list in 0..2 {
            let mut all = same[list];
            for &mv in &other[list].mvs[..other[list].count] {
                if all.count < 2 {
                    all.push(mv);
                }
            }
            while all.count < 2 {
                all.push(stack.global[list]);
            }
            for (combined, mv) in combined.iter_mut().zip(all.mvs) {
                combined[list] = mv;
            }
        }
        if stack.count == 1 {
            // The pair that isn't there yet.
            let second = usize::from(combined[0] == stack.mvs[0]);
            stack.mvs[1] = combined[second];
            stack.weights[1] = 2;
        } else {
            stack.mvs[..2].copy_from_slice(&combined);
            stack.weights[..2].fill(2);
        }
        stack.count = 2;
    }

    /// `read_mv()` (5.11.31) without the prediction: `diffMv`. `ctx` is
    /// `MvCtx`.
    pub fn read_mv_difference(&mut self, ctx: usize) -> Mv {
        let joint = self.symbols.symbol(&mut self.cdfs.mv_joint[ctx]);
        let mut difference = [0; 2];
        if joint == 2 || joint == 3 {
            difference[0] = self.read_mv_component(ctx, 0);
        }
        if joint == 1 || joint == 3 {
            difference[1] = self.read_mv_component(ctx, 1);
        }
        difference
    }

    /// `read_mv_component()` (5.11.32).
    fn read_mv_component(&mut self, ctx: usize, comp: usize) -> i32 {
        let cdfs = &mut *self.cdfs;
        let symbols = &mut self.symbols;
        let has_fraction = !self.header.force_integer_mv;
        let has_eighths = self.header.allow_high_precision_mv;
        let negative = symbols.flag(&mut cdfs.mv_sign[ctx][comp]);
        let class = symbols.symbol(&mut cdfs.mv_class[ctx][comp]);
        // Without a fraction it is 3 quarters and one eighth, plus the one
        // that every magnitude has.
        let (mut quarters, mut eighth) = (3, 1);
        let mut whole = 0;
        let mut base = 0;
        if class == 0 {
            whole = symbols.symbol(&mut cdfs.mv_class0_bit[ctx][comp]);
            if has_fraction {
                quarters = symbols.symbol(&mut cdfs.mv_class0_fr[ctx][comp][whole]);
            }
            if has_eighths {
                eighth = symbols.symbol(&mut cdfs.mv_class0_hp[ctx][comp]);
            }
        } else {
            for i in 0..class {
                whole |= symbols.symbol(&mut cdfs.mv_bit[ctx][comp][i]) << i;
            }
            base = 2 << (class + 2);
            if has_fraction {
                quarters = symbols.symbol(&mut cdfs.mv_fr[ctx][comp]);
            }
            if has_eighths {
                eighth = symbols.symbol(&mut cdfs.mv_hp[ctx][comp]);
            }
        }
        let magnitude = (base + (whole << 3 | quarters << 1 | eighth) + 1) as i32;
        if negative {
            -magnitude
        } else {
            magnitude
        }
    }
}

/// Up to two vectors of the extra search.
#[derive(Clone, Copy, Default)]
struct Candidates {
    mvs: [Mv; 2],
    count: usize,
}

impl Candidates {
    fn push(&mut self, mv: Mv) {
        self.mvs[self.count] = mv;
        self.count += 1;
    }
}

/// `clamp_mv_row()` and `clamp_mv_col()` (7.10.2.14) for a block of `size4`
/// 4x4 blocks at `at4` in a frame of `end4`: it may point outside the frame
/// by its own size and `MV_BORDER`.
fn clamp_mv(v: i32, at4: usize, size4: usize, end4: usize) -> i32 {
    let border = MV_BORDER + size4 as i32 * 4 * 8;
    let to_start = -(at4 as i32 * 4 * 8);
    let to_end = (end4 as i32 - size4 as i32 - at4 as i32) * 4 * 8;
    v.clamp(to_start - border, to_end + border)
}

/// How far a scan moves along the row or column (7.10.2.2, 7.10.2.3).
fn step(block4: usize, candidate4: usize, far: bool) -> usize {
    let mut length = block4.min(candidate4);
    if far {
        length = length.max(2);
    }
    if block4 >= 16 {
        length = length.max(4);
    }
    length
}

#[cfg(test)]
mod tests {
    use super::super::inter::References;
    use super::super::motion_field::MotionField;
    use super::super::testing::{self, always, block_info};
    use super::*;

    /// 4x4 blocks of the frame in the tests, 176x144 samples.
    const COLS: usize = 44;
    const ROWS: usize = 36;

    fn block_at(row: usize, col: usize, size: usize) -> Block {
        let (w4, h4) = block_size4(size);
        Block {
            row,
            col,
            size,
            w4,
            h4,
            avail_up: row > 0,
            avail_left: col > 0,
            ref_frame: [1, -1],
            ..Block::default()
        }
    }

    #[test]
    fn near_vectors_come_first_and_heavy_ones_before_light_ones() {
        let parts = testing::first_frame(testing::DEFAULT);
        let mut header = testing::inter_header(&parts);
        header.use_ref_frame_mvs = false;
        // Quarters of a sample.
        header.allow_high_precision_mv = false;
        let (a, b, c) = ([8, 16], [-24, 32], [40, -48]);
        testing::with_decoder(&parts.seq, &header, &[], |decoder| {
            // Intra blocks above and to the left, which add nothing.
            let intra = block_info(BLOCK_8X8, 0, [0; 2]);
            decoder.frame.add_block(0, 0, (COLS, 8), intra);
            decoder.frame.add_block(8, 0, (8, ROWS - 8), intra);
            let mut add = |row, col, size, mv, y_mode| {
                let block = BlockInfo { y_mode, ..block_info(size, 1, mv) };
                decoder.frame.add_block(row, col, block_size4(size), block);
            };
            // Two blocks above, one to the left, one at the corner.
            add(6, 8, BLOCK_8X8, a, NEWMV);
            add(6, 10, BLOCK_8X8, b, NEARESTMV);
            add(8, 4, BLOCK_16X16, b, NEARESTMV);
            add(6, 6, BLOCK_8X8, c, NEARESTMV);
            let stack = decoder.find_mv_stack(&block_at(8, 8, BLOCK_16X16));
            let single = |mv: [i16; 2]| [mv.map(i32::from), [0; 2]];
            assert_eq!(stack.count, 3);
            assert_eq!(stack.mvs[..3], [single(b), single(a), single(c)]);
            // Twice the length along the edge: 2 for each block above and 4
            // for the left one, which the third column meets once more. The
            // corner has 4. What touches the block has 640 more.
            assert_eq!(stack.weights[..3], [640 + 4 + 8 + 8, 640 + 4, 4]);
            // Both sides match, one with a new vector.
            assert_eq!((stack.new_mv_ctx, stack.ref_mv_ctx, stack.zero_mv_ctx), (4, 5, 0));
            assert_eq!([0, 1, 2].map(|i| stack.drl_ctx(i)), [0, 1, 0]);
            // Nothing refers to the second frame, but what refers to the
            // first one is searched for one more vector or two.
            let other = Block { ref_frame: [2, -1], ..block_at(8, 8, BLOCK_16X16) };
            let stack = decoder.find_mv_stack(&other);
            assert_eq!(stack.count, 2);
            assert_eq!(stack.mvs[..2], [single(a), single(b)]);
            assert_eq!(stack.weights[..2], [2, 2]);
            assert_eq!((stack.new_mv_ctx, stack.ref_mv_ctx), (0, 0));
        });
    }

    #[test]
    fn equal_weights_keep_their_order() {
        let mut stack = MvStack::default();
        let entry = |i: i32| [[i, 0], [0; 2]];
        for (i, weight) in [4, 8, 4, 8, 2].into_iter().enumerate() {
            stack.add(entry(i as i32), weight);
        }
        // The last three on their own, then all of them.
        stack.sort(2, 5);
        assert_eq!(stack.mvs[..5], [0, 1, 3, 2, 4].map(entry));
        stack.sort(0, 5);
        assert_eq!(stack.mvs[..5], [1, 3, 0, 2, 4].map(entry));
        assert_eq!(stack.weights[..5], [8, 8, 4, 4, 2]);
        // One that is there gets heavier. The stack takes eight.
        stack.add(entry(4), 7);
        assert_eq!((stack.count, stack.weights[4]), (5, 9));
        (10..20).for_each(|i| stack.add(entry(i), 1));
        assert_eq!((stack.count, stack.mvs[7]), (8, entry(12)));
    }

    #[test]
    fn samples_of_the_motion_field_stay_in_the_block_of_64_samples() {
        let parts = testing::first_frame(testing::DEFAULT);
        let mut header = testing::inter_header(&parts);
        header.use_ref_frame_mvs = true;
        header.allow_high_precision_mv = true;
        header.force_integer_mv = false;
        let mv = [16, -3];
        let mut refs = References::default();
        refs.motion_field = MotionField::uniform(COLS / 2, ROWS / 2, mv);
        testing::with_references(&parts.seq, &header, &refs, &[], |decoder| {
            decoder.frame.add_block(0, 0, (COLS, ROWS), block_info(BLOCK_8X8, 0, [0; 2]));
            let samples = |row, col, size| {
                let stack = decoder.find_mv_stack(&block_at(row, col, size));
                assert_eq!((stack.count, stack.mvs[0][0]), (1, mv.map(i32::from)));
                assert_eq!(stack.zero_mv_ctx, 1);
                // Each has a weight of 2.
                assert_eq!(stack.weights[0] % 2, 0);
                stack.weights[0] / 2
            };
            // One for every 8x8 block, and up to three beyond the block:
            // below on the left, below on the right, and on the right.
            assert_eq!(samples(8, 8, BLOCK_16X16), 4 + 3);
            assert_eq!(samples(8, 12, BLOCK_16X16), 4 + 1);
            assert_eq!(samples(12, 8, BLOCK_16X16), 4 + 1);
            assert_eq!(samples(12, 12, BLOCK_16X16), 4);
            assert_eq!(samples(8, 16, BLOCK_16X16), 4 + 2);
            assert_eq!(samples(8, 8, BLOCK_8X8), 1 + 3);
            // Blocks 4 samples wide or high have none beyond, and those of
            // 64 samples only every second row and column.
            assert_eq!(samples(8, 8, BLOCK_4X16), 2);
            assert_eq!(samples(8, 8, BLOCK_16X4), 2);
            assert_eq!(samples(0, 0, BLOCK_64X64), 16);
            assert_eq!(samples(0, 0, BLOCK_16X64), 8);
            // Below the last row of the frame, and right of the last column.
            assert_eq!(samples(32, 8, BLOCK_16X16), 4 + 1);
            assert_eq!(samples(8, 40, BLOCK_16X16), 4 + 1);
        });
        // Less than two whole samples from the global vector.
        refs.motion_field = MotionField::uniform(COLS / 2, ROWS / 2, [15, -15]);
        testing::with_references(&parts.seq, &header, &refs, &[], |decoder| {
            decoder.frame.add_block(0, 0, (COLS, ROWS), block_info(BLOCK_8X8, 0, [0; 2]));
            assert_eq!(decoder.find_mv_stack(&block_at(8, 8, BLOCK_8X8)).zero_mv_ctx, 0);
        });
    }

    #[test]
    fn vector_differences_of_every_joint_class_and_precision() {
        let parts = testing::first_frame(testing::DEFAULT);
        let mut header = testing::inter_header(&parts);
        // Codes the same component twice: sign, class, whole samples,
        // quarters and the last eighth.
        let mut read = |precision: (bool, bool), joint: usize, code: [usize; 5]| {
            (header.force_integer_mv, header.allow_high_precision_mv) = precision;
            let [sign, class, whole, quarters, eighth] = code;
            testing::with_decoder(&parts.seq, &header, &testing::MIDDLE, |decoder| {
                let cdfs = &mut *decoder.cdfs;
                always(&mut cdfs.mv_joint[0], joint);
                for comp in 0..2 {
                    always(&mut cdfs.mv_sign[0][comp], sign);
                    always(&mut cdfs.mv_class[0][comp], class);
                    always(&mut cdfs.mv_class0_bit[0][comp], whole & 1);
                    for i in 0..10 {
                        always(&mut cdfs.mv_bit[0][comp][i], whole >> i & 1);
                    }
                    // Class 0 has its own ones for each whole sample. The
                    // others must not be looked at.
                    let fr = &mut cdfs.mv_class0_fr[0][comp];
                    always(&mut fr[whole & 1], if class == 0 { quarters } else { 3 - quarters });
                    always(&mut fr[1 - (whole & 1)], 3 - quarters);
                    let other = if class == 0 { 3 - quarters } else { quarters };
                    always(&mut cdfs.mv_fr[0][comp], other);
                    let (hp0, hp) = if class == 0 { (0, 1) } else { (1, 0) };
                    always(&mut cdfs.mv_class0_hp[0][comp], eighth ^ hp0);
                    always(&mut cdfs.mv_hp[0][comp], eighth ^ hp);
                }
                decoder.read_mv_difference(0)
            })
        };
        const EIGHTHS: (bool, bool) = (false, true);
        const QUARTERS: (bool, bool) = (false, false);
        const WHOLE: (bool, bool) = (true, false);
        // The joint names the components: none, the column, the row, both.
        assert_eq!(read(EIGHTHS, 0, [0, 0, 1, 2, 0]), [0, 0]);
        assert_eq!(read(EIGHTHS, 1, [0, 0, 1, 2, 0]), [0, 13]);
        assert_eq!(read(EIGHTHS, 2, [1, 0, 1, 2, 0]), [-13, 0]);
        assert_eq!(read(EIGHTHS, 3, [0, 0, 0, 0, 0]), [1, 1]);
        // Class 0 takes 1 to 16 eighths, class n those above 8 << n.
        for class in 0..11 {
            let low = if class == 0 { 0 } else { 8 << class };
            let last = if class == 0 { 1 } else { (1 << class) - 1 };
            assert_eq!(read(EIGHTHS, 2, [0, class, 0, 0, 0]), [low + 1, 0], "class {class}");
            assert_eq!(read(EIGHTHS, 1, [1, class, last, 3, 1]), [0, -(low.max(8) * 2)]);
            // Without the eighth there are only even ones, and without a
            // fraction whole samples.
            assert_eq!(read(QUARTERS, 2, [0, class, 0, 0, 0]), [low + 2, 0]);
            assert_eq!(read(QUARTERS, 2, [1, class, 0, 2, 0]), [-(low + 6), 0]);
            assert_eq!(read(WHOLE, 2, [0, class, 0, 0, 0]), [low + 8, 0]);
            assert_eq!(read(WHOLE, 2, [1, class, last, 0, 0]), [-(low.max(8) * 2), 0]);
        }
        // The lowest bit comes first.
        assert_eq!(read(EIGHTHS, 2, [0, 5, 0b00110, 1, 1]), [256 + (6 << 3 | 1 << 1 | 1) + 1, 0]);
    }
}
