//! What an inter frame codes about a block (5.11.18 to 5.11.31) with the
//! contexts of 8.3.2: segment, references, modes, vectors, motion mode and
//! the way two predictions are combined.

use super::frame::BlockInfo;
use super::header::*;
use super::inter_tables::{HAS_WEDGES, SIZE_GROUP};
use super::mvpred::{is_large, MvStack};
use super::tables::*;
use super::tile::{err, Block, TileDecoder, SB};
use crate::Error;

/// Reference frame names as a block has them. 0 is `INTRA_FRAME`, -1 `NONE`.
const LAST: i8 = LAST_FRAME as i8;
const LAST2: i8 = LAST2_FRAME as i8;
const LAST3: i8 = LAST3_FRAME as i8;
const GOLDEN: i8 = GOLDEN_FRAME as i8;
const BWDREF: i8 = BWDREF_FRAME as i8;
const ALTREF2: i8 = ALTREF2_FRAME as i8;
const ALTREF: i8 = ALTREF_FRAME as i8;

/// `Compound_Mode_Ctx_Map` (8.3.2).
const COMPOUND_MODE_CTX_MAP: [[usize; 5]; 3] = [[0, 1, 1, 1, 1], [1, 2, 3, 4, 4], [4, 4, 5, 6, 7]];

/// `motion_mode` (6.10.26).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MotionMode {
    #[default]
    Simple,
    /// Overlapped block motion compensation.
    Obmc,
    LocalWarp,
}

/// One of the 16 wedge masks of a block size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Wedge {
    /// `wedge_index`.
    pub index: u8,
    /// `wedge_sign`.
    pub sign: bool,
}

/// `compound_type` (6.10.27) for a block with two references, with what
/// belongs to each type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Compound {
    #[default]
    Average,
    Distance,
    Wedge(Wedge),
    /// `mask_type`: whether the mask is the inverse one.
    Difference { inverse: bool },
}

/// `interintra_mode` as an intra prediction mode, and the wedge that
/// replaces the smooth mask.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InterIntra {
    pub mode: u8,
    pub wedge: Option<Wedge>,
}

/// The blocks above and to the left, as the contexts look at them.
struct Neighbours {
    above: Option<BlockInfo>,
    left: Option<BlockInfo>,
    /// `count_refs()` for each reference frame.
    counts: [u8; 8],
}

impl BlockInfo {
    /// `LeftIntra` or `AboveIntra`.
    fn is_intra(&self) -> bool {
        self.ref_frame[0] <= 0
    }

    /// `LeftSingle` or `AboveSingle`.
    fn is_single(&self) -> bool {
        self.ref_frame[1] <= 0
    }

    /// `aboveUniComp` or `leftUniComp`, for a block with two references.
    fn is_same_direction(&self) -> bool {
        same_direction(self.ref_frame[0], self.ref_frame[1])
    }
}

/// `is_samedir_ref_pair()` (8.3.2).
fn same_direction(a: i8, b: i8) -> bool {
    (a >= BWDREF) == (b >= BWDREF)
}

/// `check_backward()` (8.3.2).
fn is_backward(reference: i8) -> bool {
    reference >= BWDREF
}

impl Neighbours {
    fn new([above, left]: [Option<&BlockInfo>; 2]) -> Neighbours {
        let mut counts = [0; 8];
        for block in [above, left].into_iter().flatten() {
            for reference in block.ref_frame {
                if reference > 0 {
                    counts[reference as usize] += 1;
                }
            }
        }
        Neighbours { above: above.copied(), left: left.copied(), counts }
    }

    fn both(&self) -> impl Iterator<Item = &BlockInfo> {
        self.above.iter().chain(&self.left)
    }

    /// `ref_count_ctx()` for two groups of references.
    fn compare(&self, first: &[i8], second: &[i8]) -> usize {
        let count = |group: &[i8]| group.iter().map(|r| self.counts[*r as usize]).sum::<u8>();
        match count(first).cmp(&count(second)) {
            std::cmp::Ordering::Less => 0,
            std::cmp::Ordering::Equal => 1,
            std::cmp::Ordering::Greater => 2,
        }
    }

    fn is_inter_ctx(&self) -> usize {
        match (&self.above, &self.left) {
            (Some(above), Some(left)) => match (above.is_intra(), left.is_intra()) {
                (true, true) => 3,
                (false, false) => 0,
                _ => 1,
            },
            (Some(only), None) | (None, Some(only)) => 2 * usize::from(only.is_intra()),
            (None, None) => 0,
        }
    }

    fn comp_mode_ctx(&self) -> usize {
        match (&self.above, &self.left) {
            (Some(above), Some(left)) => {
                let backward = |n: &BlockInfo| is_backward(n.ref_frame[0]);
                match (above.is_single(), left.is_single()) {
                    (true, true) => usize::from(backward(above) != backward(left)),
                    (true, false) => 2 + usize::from(backward(above) || above.is_intra()),
                    (false, true) => 2 + usize::from(backward(left) || left.is_intra()),
                    (false, false) => 4,
                }
            }
            (Some(only), None) | (None, Some(only)) => {
                if only.is_single() {
                    usize::from(is_backward(only.ref_frame[0]))
                } else {
                    3
                }
            }
            (None, None) => 1,
        }
    }

    fn comp_ref_type_ctx(&self) -> usize {
        let is_compound = |n: &BlockInfo| !n.is_intra() && !n.is_single();
        match (&self.above, &self.left) {
            (Some(above), Some(left)) if !above.is_intra() && !left.is_intra() => {
                let (a, l) = (above.ref_frame[0], left.ref_frame[0]);
                let same = usize::from(same_direction(a, l));
                match (is_compound(above), is_compound(left)) {
                    (false, false) => 1 + 2 * same,
                    (false, true) if left.is_same_direction() => 3 + same,
                    (true, false) if above.is_same_direction() => 3 + same,
                    (false, true) | (true, false) => 1,
                    (true, true) => {
                        match (above.is_same_direction(), left.is_same_direction()) {
                            (false, false) => 0,
                            (true, true) => 3 + usize::from((a == BWDREF) == (l == BWDREF)),
                            _ => 2,
                        }
                    }
                }
            }
            (Some(above), Some(left)) => {
                if is_compound(above) {
                    1 + 2 * usize::from(above.is_same_direction())
                } else if is_compound(left) {
                    1 + 2 * usize::from(left.is_same_direction())
                } else {
                    2
                }
            }
            (Some(only), None) | (None, Some(only)) if is_compound(only) => {
                4 * usize::from(only.is_same_direction())
            }
            _ => 2,
        }
    }

    fn comp_group_idx_ctx(&self) -> usize {
        let of = |n: &BlockInfo| {
            if !n.is_single() {
                usize::from(n.comp_group_idx)
            } else {
                3 * usize::from(n.ref_frame[0] == ALTREF)
            }
        };
        self.both().map(of).sum::<usize>().min(5)
    }

    /// The part of the context of `compound_idx` that the neighbours give.
    fn compound_idx_ctx(&self) -> usize {
        let of = |n: &BlockInfo| {
            if !n.is_single() {
                usize::from(n.compound_idx)
            } else {
                usize::from(n.ref_frame[0] == ALTREF)
            }
        };
        self.both().map(of).sum()
    }

    /// The context of `interp_filter[ dir ]` for a block with these
    /// references.
    fn interp_filter_ctx(&self, refs: [i8; 2], dir: usize) -> usize {
        let of = |n: &Option<BlockInfo>| match n {
            Some(n) if n.ref_frame.contains(&refs[0]) => usize::from(n.interp_filter[dir]),
            _ => 3,
        };
        let kind = match (of(&self.left), of(&self.above)) {
            (left, above) if left == above => left,
            (3, above) => above,
            (left, 3) => left,
            _ => 3,
        };
        (dir * 2 + usize::from(refs[1] > 0)) * 4 + kind
    }
}

impl TileDecoder<'_> {
    /// `inter_frame_mode_info()` (5.11.18).
    pub fn inter_frame_mode_info(&mut self, b: &mut Block) -> Result<(), Error> {
        let near = Neighbours::new(self.neighbours(b));
        let pre_skip = self.header.segmentation.id_pre_skip;
        self.inter_segment_id(b, true)?;
        self.read_skip_mode(b, &near);
        if b.skip_mode {
            b.skip = true;
        } else {
            self.read_skip(b);
        }
        if !pre_skip {
            self.inter_segment_id(b, false)?;
        }
        self.read_block_parameters(b);
        self.read_is_inter(b, &near);
        if b.is_inter {
            self.inter_block_mode_info(b, &near)
        } else {
            // intra_block_mode_info() (5.11.22).
            let cdf = &mut self.cdfs.y_mode[usize::from(SIZE_GROUP[b.size])];
            b.y_mode = self.symbols.symbol(cdf) as u8;
            self.intra_modes(b);
            Ok(())
        }
    }

    /// `inter_segment_id()` (5.11.19).
    fn inter_segment_id(&mut self, b: &mut Block, pre_skip: bool) -> Result<(), Error> {
        let segmentation = &self.header.segmentation;
        if !segmentation.enabled {
            return Ok(());
        }
        if !segmentation.update_map {
            b.segment_id = self.predicted_segment_id(b);
            return Ok(());
        }
        if pre_skip && !segmentation.id_pre_skip {
            b.segment_id = 0;
            return Ok(());
        }
        let mut is_predicted = false;
        if !pre_skip && b.skip {
            self.read_segment_id(b)?;
        } else if segmentation.temporal_update {
            let ctx = self.work.left_seg_pred[b.row % SB] + self.work.above_seg_pred[b.col];
            is_predicted =
                self.symbols.flag(&mut self.cdfs.segment_id_predicted[usize::from(ctx)]);
            if is_predicted {
                b.segment_id = self.predicted_segment_id(b);
            } else {
                self.read_segment_id(b)?;
            }
        } else {
            return self.read_segment_id(b);
        }
        self.work.above_seg_pred[b.col..][..b.w4].fill(u8::from(is_predicted));
        self.work.left_seg_pred[b.row % SB..][..b.h4].fill(u8::from(is_predicted));
        Ok(())
    }

    /// `get_segment_id()` (5.11.21): the smallest id the frame before has in
    /// the area of the block.
    fn predicted_segment_id(&self, b: &Block) -> u8 {
        let previous = &self.refs.segment_ids;
        if previous.is_empty() {
            return 0;
        }
        let cols = b.col..(b.col + b.w4).min(self.frame.mi_cols);
        let rows = b.row..(b.row + b.h4).min(self.frame.mi_rows);
        rows.flat_map(|row| &previous[row * self.frame.mi_cols..][cols.clone()])
            .fold(7, |least, &id| least.min(id))
    }

    /// `read_skip_mode()` (5.11.10).
    fn read_skip_mode(&mut self, b: &mut Block, near: &Neighbours) {
        let has_feature = [SEG_LVL_SKIP, SEG_LVL_REF_FRAME, SEG_LVL_GLOBALMV]
            .iter()
            .any(|&f| self.header.segmentation.feature(b.segment_id, f).is_some());
        if self.header.skip_mode_frames.is_none() || has_feature || !is_large(b.size) {
            return;
        }
        let ctx = near.both().filter(|n| n.skip_mode).count();
        b.skip_mode = self.symbols.flag(&mut self.cdfs.skip_mode[ctx]);
    }

    /// `read_is_inter()` (5.11.20).
    fn read_is_inter(&mut self, b: &mut Block, near: &Neighbours) {
        let feature = |f| self.header.segmentation.feature(b.segment_id, f);
        b.is_inter = if b.skip_mode {
            true
        } else if let Some(reference) = feature(SEG_LVL_REF_FRAME) {
            reference != INTRA_FRAME as i32
        } else if feature(SEG_LVL_GLOBALMV).is_some() {
            true
        } else {
            self.symbols.flag(&mut self.cdfs.is_inter[near.is_inter_ctx()])
        };
    }

    /// `inter_block_mode_info()` (5.11.23).
    fn inter_block_mode_info(&mut self, b: &mut Block, near: &Neighbours) -> Result<(), Error> {
        self.read_ref_frames(b, near);
        let is_compound = b.ref_frame[1] > 0;
        let stack = self.find_mv_stack(b);
        b.y_mode = self.read_inter_mode(b, &stack, is_compound);
        self.assign_mvs(b, &stack, is_compound)?;
        self.read_inter_intra(b, is_compound);
        self.read_motion_mode(b, is_compound);
        self.read_compound_type(b, near, is_compound);
        self.read_interp_filters(b, near);
        Ok(())
    }

    /// `read_ref_frames()` (5.11.25).
    fn read_ref_frames(&mut self, b: &mut Block, near: &Neighbours) {
        let feature = |f| self.header.segmentation.feature(b.segment_id, f);
        if let Some(frames) = self.header.skip_mode_frames.filter(|_| b.skip_mode) {
            b.ref_frame = frames.map(|f| f as i8);
            return;
        }
        if let Some(reference) = feature(SEG_LVL_REF_FRAME) {
            b.ref_frame = [reference as i8, -1];
            return;
        }
        if feature(SEG_LVL_SKIP).is_some() || feature(SEG_LVL_GLOBALMV).is_some() {
            b.ref_frame = [LAST, -1];
            return;
        }
        let (cdfs, symbols) = (&mut *self.cdfs, &mut self.symbols);
        // The contexts that several elements share, by what they compare.
        let direction = || near.compare(&[LAST, LAST2, LAST3, GOLDEN], &[BWDREF, ALTREF2, ALTREF]);
        let last_pair = || near.compare(&[LAST, LAST2], &[LAST3, GOLDEN]);
        let last_or_last2 = || near.compare(&[LAST], &[LAST2]);
        let last3_or_golden = || near.compare(&[LAST3], &[GOLDEN]);
        let not_altref = || near.compare(&[BWDREF, ALTREF2], &[ALTREF]);
        let bwdref_or_altref2 = || near.compare(&[BWDREF], &[ALTREF2]);
        let is_compound = self.header.reference_select
            && is_large(b.size)
            && symbols.flag(&mut cdfs.comp_mode[near.comp_mode_ctx()]);
        if !is_compound {
            let single = &mut cdfs.single_ref;
            let reference = if symbols.flag(&mut single[direction()][0]) {
                if symbols.flag(&mut single[not_altref()][1]) {
                    ALTREF
                } else if symbols.flag(&mut single[bwdref_or_altref2()][5]) {
                    ALTREF2
                } else {
                    BWDREF
                }
            } else if symbols.flag(&mut single[last_pair()][2]) {
                if symbols.flag(&mut single[last3_or_golden()][4]) {
                    GOLDEN
                } else {
                    LAST3
                }
            } else if symbols.flag(&mut single[last_or_last2()][3]) {
                LAST2
            } else {
                LAST
            };
            b.ref_frame = [reference, -1];
            return;
        }
        // comp_ref_type: 0 is UNIDIR_COMP_REFERENCE.
        if !symbols.flag(&mut cdfs.comp_ref_type[near.comp_ref_type_ctx()]) {
            let uni = &mut cdfs.uni_comp_ref;
            b.ref_frame = if symbols.flag(&mut uni[direction()][0]) {
                [BWDREF, ALTREF]
            } else {
                let ctx = near.compare(&[LAST2], &[LAST3, GOLDEN]);
                if !symbols.flag(&mut uni[ctx][1]) {
                    [LAST, LAST2]
                } else if symbols.flag(&mut uni[last3_or_golden()][2]) {
                    [LAST, GOLDEN]
                } else {
                    [LAST, LAST3]
                }
            };
            return;
        }
        let forward = &mut cdfs.comp_ref;
        b.ref_frame[0] = if symbols.flag(&mut forward[last_pair()][0]) {
            if symbols.flag(&mut forward[last3_or_golden()][2]) {
                GOLDEN
            } else {
                LAST3
            }
        } else if symbols.flag(&mut forward[last_or_last2()][1]) {
            LAST2
        } else {
            LAST
        };
        let backward = &mut cdfs.comp_bwd_ref;
        b.ref_frame[1] = if symbols.flag(&mut backward[not_altref()][0]) {
            ALTREF
        } else if symbols.flag(&mut backward[bwdref_or_altref2()][1]) {
            ALTREF2
        } else {
            BWDREF
        };
    }

    /// The part of 5.11.23 that gives `YMode`.
    fn read_inter_mode(&mut self, b: &Block, stack: &MvStack, is_compound: bool) -> u8 {
        let feature = |f| self.header.segmentation.feature(b.segment_id, f);
        if b.skip_mode {
            return NEAREST_NEARESTMV;
        }
        if feature(SEG_LVL_SKIP).is_some() || feature(SEG_LVL_GLOBALMV).is_some() {
            return GLOBALMV;
        }
        let (cdfs, symbols) = (&mut *self.cdfs, &mut self.symbols);
        if is_compound {
            let ctx = COMPOUND_MODE_CTX_MAP[stack.ref_mv_ctx >> 1][stack.new_mv_ctx.min(4)];
            return NEAREST_NEARESTMV + symbols.symbol(&mut cdfs.compound_mode[ctx]) as u8;
        }
        // Each of the three is 0 for the mode it names.
        if !symbols.flag(&mut cdfs.new_mv[stack.new_mv_ctx]) {
            NEWMV
        } else if !symbols.flag(&mut cdfs.zero_mv[stack.zero_mv_ctx]) {
            GLOBALMV
        } else if !symbols.flag(&mut cdfs.ref_mv[stack.ref_mv_ctx]) {
            NEARESTMV
        } else {
            NEARMV
        }
    }

    /// `drl_mode` of 5.11.23 and `assign_mv()` (5.11.26).
    fn assign_mvs(
        &mut self,
        b: &mut Block,
        stack: &MvStack,
        is_compound: bool,
    ) -> Result<(), Error> {
        let lists = if is_compound { 2 } else { 1 };
        let has_near = (0..lists).any(|list| mode_of_list(b.y_mode, list) == NEARMV);
        // RefMvIdx.
        let mut index = usize::from(has_near);
        if has_near || matches!(b.y_mode, NEWMV | NEW_NEWMV) {
            while index < usize::from(has_near) + 2 && stack.count > index + 1 {
                if !self.symbols.flag(&mut self.cdfs.drl_mode[stack.drl_ctx(index)]) {
                    break;
                }
                index += 1;
            }
        }
        for list in 0..lists {
            let mode = mode_of_list(b.y_mode, list);
            let mut mv = match mode {
                GLOBALMV => stack.global[list],
                NEARESTMV => stack.mvs[0][list],
                NEWMV if stack.count <= 1 => stack.mvs[0][list],
                _ => stack.mvs[index][list],
            };
            if mode == NEWMV {
                let difference = self.read_mv_difference(0);
                mv = [mv[0] + difference[0], mv[1] + difference[1]];
            }
            // is_mv_valid() (6.10.25).
            if mv.iter().any(|v| v.abs() >= 1 << 14) {
                return err("AV1 motion vector is too long");
            }
            b.mvs[list] = mv;
        }
        Ok(())
    }

    /// `read_interintra_mode()` (5.11.28).
    fn read_inter_intra(&mut self, b: &mut Block, is_compound: bool) {
        if b.skip_mode
            || !self.seq.enable_interintra_compound
            || is_compound
            || !(BLOCK_8X8..=BLOCK_32X32).contains(&b.size)
        {
            return;
        }
        let ctx = usize::from(SIZE_GROUP[b.size]) - 1;
        let (cdfs, symbols) = (&mut *self.cdfs, &mut self.symbols);
        if !symbols.flag(&mut cdfs.inter_intra[ctx]) {
            return;
        }
        let mode = symbols.symbol(&mut cdfs.inter_intra_mode[ctx]);
        let has_wedge = symbols.flag(&mut cdfs.wedge_inter_intra[b.size]);
        let wedge = has_wedge.then(|| Wedge {
            index: symbols.symbol(&mut cdfs.wedge_index[b.size]) as u8,
            sign: false,
        });
        b.ref_frame[1] = INTRA_FRAME as i8;
        b.inter_intra =
            Some(InterIntra { mode: [DC_PRED, V_PRED, H_PRED, SMOOTH_PRED][mode & 3], wedge });
    }

    /// `read_motion_mode()` (5.11.27).
    fn read_motion_mode(&mut self, b: &mut Block, is_compound: bool) {
        let header = self.header;
        if b.skip_mode || !header.is_motion_mode_switchable || !is_large(b.size) {
            return;
        }
        let reference = b.ref_frame[0] as usize;
        if !header.force_integer_mv
            && matches!(b.y_mode, GLOBALMV | GLOBAL_GLOBALMV)
            && header.global_motion[reference].0 > WarpType::Translation
        {
            return;
        }
        if is_compound || b.inter_intra.is_some() || !self.has_overlappable_neighbours(b) {
            return;
        }
        self.find_warp_samples(b);
        b.motion_mode = if header.force_integer_mv
            || self.work.warp_samples.count == 0
            || !header.allow_warped_motion
            || self.refs.is_scaled(reference)
        {
            if self.symbols.flag(&mut self.cdfs.use_obmc[b.size]) {
                MotionMode::Obmc
            } else {
                MotionMode::Simple
            }
        } else {
            match self.symbols.symbol(&mut self.cdfs.motion_mode[b.size]) {
                0 => MotionMode::Simple,
                1 => MotionMode::Obmc,
                _ => MotionMode::LocalWarp,
            }
        };
    }

    /// The has overlappable candidates process (7.10.3).
    fn has_overlappable_neighbours(&self, b: &Block) -> bool {
        let is_inter = |row: usize, col: usize| self.frame.block(row, col).ref_frame[0] > 0;
        let mut cols = (b.col..(b.col + b.w4).min(self.frame.mi_cols)).step_by(2);
        let mut rows = (b.row..(b.row + b.h4).min(self.frame.mi_rows)).step_by(2);
        b.avail_up && cols.any(|col| is_inter(b.row - 1, col | 1))
            || b.avail_left && rows.any(|row| is_inter(row | 1, b.col - 1))
    }

    /// `read_compound_type()` (5.11.29).
    fn read_compound_type(&mut self, b: &mut Block, near: &Neighbours, is_compound: bool) {
        b.compound_idx = true;
        if b.skip_mode || !is_compound {
            return;
        }
        let (cdfs, symbols) = (&mut *self.cdfs, &mut self.symbols);
        if self.seq.enable_masked_compound {
            b.comp_group_idx = symbols.flag(&mut cdfs.comp_group_idx[near.comp_group_idx_ctx()]);
        }
        if !b.comp_group_idx {
            if self.seq.enable_jnt_comp {
                let [first, second] =
                    b.ref_frame.map(|r| self.refs.distances[r as usize].unsigned_abs());
                let ctx = near.compound_idx_ctx() + if first == second { 3 } else { 0 };
                b.compound_idx = symbols.flag(&mut cdfs.compound_idx[ctx]);
            }
            b.compound = if b.compound_idx { Compound::Average } else { Compound::Distance };
            return;
        }
        let is_difference =
            !HAS_WEDGES[b.size] || symbols.flag(&mut cdfs.compound_type[b.size]);
        b.compound = if is_difference {
            Compound::Difference { inverse: symbols.bit() == 1 }
        } else {
            let index = symbols.symbol(&mut cdfs.wedge_index[b.size]) as u8;
            Compound::Wedge(Wedge { index, sign: symbols.bit() == 1 })
        };
    }

    /// `interp_filter` of 5.11.23, with `needs_interp_filter()`.
    fn read_interp_filters(&mut self, b: &mut Block, near: &Neighbours) {
        let header = self.header;
        if header.interpolation_filter != SWITCHABLE {
            b.interp_filter = [header.interpolation_filter as u8; 2];
            return;
        }
        let is_translation = |list: usize| {
            header.global_motion[b.ref_frame[list] as usize].0 == WarpType::Translation
        };
        let is_needed = if b.skip_mode || b.motion_mode == MotionMode::LocalWarp {
            false
        } else if b.y_mode == GLOBALMV && is_large(b.size) {
            is_translation(0)
        } else if b.y_mode == GLOBAL_GLOBALMV && is_large(b.size) {
            is_translation(0) || is_translation(1)
        } else {
            true
        };
        if !is_needed {
            b.interp_filter = [EIGHTTAP; 2];
            return;
        }
        for dir in 0..if self.seq.enable_dual_filter { 2 } else { 1 } {
            let ctx = near.interp_filter_ctx(b.ref_frame, dir);
            b.interp_filter[dir] =
                self.symbols.symbol(&mut self.cdfs.interp_filter[ctx]) as u8;
        }
        if !self.seq.enable_dual_filter {
            b.interp_filter[1] = b.interp_filter[0];
        }
    }
}
