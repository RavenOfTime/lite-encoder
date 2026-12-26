//! H.265 luma motion vector prediction (spec 8.5.3.2): merge candidates
//! (8.5.3.2.2 to 8.5.3.2.5), AMVP candidates (8.5.3.2.6 and 8.5.3.2.7),
//! temporal candidates (8.5.3.2.8 and 8.5.3.2.9), and the availability of
//! neighbouring prediction blocks (6.4.2).

use std::sync::Arc;

use crate::codec::h265::slice::SLICE_B;

use super::availability::CtbNeighbours;
use super::dpb::RefEntry;
use super::reference::RefPicture;
use super::inter::PredWeights;
use super::inter_syntax::PartMode;
use super::picture::Picture;
use super::sample::Sample;

pub use super::motion_data::{Motion, Mv, StoredMotion, PRED_BI, PRED_L0, PRED_L1};

/// The coding block a prediction block belongs to.
#[derive(Clone, Copy, Debug)]
pub struct CodingBlock {
    pub x: usize,
    pub y: usize,
    pub size: usize,
    pub part_mode: PartMode,
}

/// One prediction block: its luma position and size, and `partIdx`.
#[derive(Clone, Copy, Debug, Default)]
pub struct PredBlock {
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
    pub part_idx: usize,
}

/// Per-slice values for inter prediction.
#[derive(Clone, Default)]
pub struct InterSlice<S> {
    pub slice_type: u8,
    pub lists: [Vec<RefEntry<S>>; 2],
    /// `MaxNumMergeCand`.
    pub max_num_merge_cand: usize,
    /// `Log2ParMrgLevel`.
    pub log2_par_mrg_level: u32,
    /// `slice_temporal_mvp_enabled_flag`.
    pub temporal_mvp: bool,
    /// The collocated picture, when temporal candidates are enabled.
    pub col_pic: Option<Arc<RefPicture<S>>>,
    pub collocated_from_l0: bool,
    /// `NoBackwardPredFlag`: no reference picture follows the current one
    /// in output order.
    pub no_backward_pred: bool,
    /// Explicit weighted prediction tables, when the slice uses them.
    pub weights: Option<PredWeights>,
}

impl<S: Sample> InterSlice<S> {
    /// The order count and long-term flag of `RefPicListX[ref_idx]`.
    fn reference(&self, list: usize, ref_idx: i8) -> Option<&RefEntry<S>> {
        usize::try_from(ref_idx)
            .ok()
            .and_then(|index| self.lists[list].get(index))
    }

    /// Attach the reference pictures' order counts and long-term flags.
    pub fn resolve(&self, motion: Motion) -> StoredMotion {
        let mut stored = StoredMotion {
            motion,
            ..StoredMotion::default()
        };
        for list in 0..2 {
            if motion.uses(list) {
                if let Some(entry) = self.reference(list, motion.ref_idx[list]) {
                    stored.ref_poc[list] = entry.poc;
                    stored.ref_lt[list] = entry.long_term;
                }
            }
        }
        stored
    }
}

/// Scale a vector by the ratio of two picture order count distances (spec
/// 8.5.3.2.8, equations 8-179 to 8-183): `td` is the distance the vector
/// covers, `tb` the one it should cover. Both are clipped to -128..127 and
/// `distScaleFactor` to -4096..4095. A zero `td` leaves the vector as it is.
pub fn scale_mv(mv: Mv, td: i64, tb: i64) -> Mv {
    let td = td.clamp(-128, 127) as i32;
    let tb = tb.clamp(-128, 127) as i32;
    if td == 0 {
        return mv;
    }
    let tx = (16384 + (td.abs() >> 1)) / td;
    let dist_scale_factor = ((tb * tx + 32) >> 6).clamp(-4096, 4095);
    let scale = |component: i16| -> i16 {
        let product = dist_scale_factor * i32::from(component);
        let magnitude = (product.abs() + 127) >> 8;
        (product.signum() * magnitude).clamp(-32768, 32767) as i16
    };
    [scale(mv[0]), scale(mv[1])]
}

/// `mvLX = mvpLX + mvdLX` wrapped to 16 bits (spec 8.5.3.2.1, equations
/// 8-94 to 8-97).
pub fn add_mvd(mvp: Mv, mvd: [i32; 2]) -> Mv {
    let wrap = |p: i16, d: i32| -> i16 {
        let sum = (i32::from(p) + d).rem_euclid(1 << 16);
        if sum >= 1 << 15 {
            (sum - (1 << 16)) as i16
        } else {
            sum as i16
        }
    };
    [wrap(mvp[0], mvd[0]), wrap(mvp[1], mvd[1])]
}

/// What the motion of a prediction block is predicted from.
pub struct Surroundings<'a, S> {
    pub pic: &'a Picture<S>,
    pub ctb: &'a CtbNeighbours,
    pub inter: &'a InterSlice<S>,
}

impl<'a, S: Sample> Surroundings<'a, S> {
    /// The motion of the prediction block that covers luma `(xn, yn)`, when
    /// it is available (spec 6.4.2): decoded, in the same slice and tile,
    /// and not intra.
    ///
    /// The motion of a prediction block is stored before the next one is
    /// parsed, so whether the picture has motion there answers for the
    /// blocks of the same coding block too: the second part of an NxN one
    /// does not find the third, which is the case 6.4.2 excepts.
    #[inline]
    fn neighbour(&self, xn: isize, yn: isize) -> Option<&'a StoredMotion> {
        if !self.ctb.covers(xn, yn) {
            return None;
        }
        // Only a coding tree block that is available counts from here on,
        // so neither is negative.
        let (xn, yn) = (xn as usize, yn as usize);
        if xn >= self.pic.width || yn >= self.pic.height {
            return None;
        }
        let number = self.pic.motion.block_at(xn, yn);
        (number != 0).then(|| self.pic.motion.block(number))
    }
}

/// The collocated vector for list `x` from the block at `(x_col, y_col)`
/// of the collocated picture (spec 8.5.3.2.9), aimed at `target`.
fn collocated_mv<S: Sample>(
    around: &Surroundings<S>,
    col: &RefPicture<S>,
    x_col: usize,
    y_col: usize,
    x: usize,
    target: &RefEntry<S>,
) -> Option<Mv> {
    let stored = col.col_motion_at(x_col, y_col);
    let motion = stored.motion;
    if motion.pred == 0 {
        return None;
    }
    let list_col = if !motion.uses(0) {
        1
    } else if motion.pred == PRED_L0 {
        0
    } else if around.inter.no_backward_pred {
        x
    } else {
        usize::from(around.inter.collocated_from_l0)
    };
    if stored.ref_lt[list_col] != target.long_term {
        return None;
    }
    let mv_col = motion.mv[list_col];
    let col_poc_diff = i64::from(col.poc) - i64::from(stored.ref_poc[list_col]);
    let curr_poc_diff = i64::from(around.pic.poc) - i64::from(target.poc);
    if target.long_term || col_poc_diff == curr_poc_diff {
        Some(mv_col)
    } else {
        Some(scale_mv(mv_col, col_poc_diff, curr_poc_diff))
    }
}

/// The temporal luma vector prediction for list `x` and `ref_idx` (spec
/// 8.5.3.2.8): the bottom-right collocated block when it lies in the same
/// CTB row and inside the picture, else the centre one. Collocated motion
/// is read on the 16x16 grid.
fn temporal_mv<S: Sample>(around: &Surroundings<S>, pb: &PredBlock, x: usize, ref_idx: usize) -> Option<Mv> {
    let &Surroundings { pic, ctb, inter } = around;
    if !inter.temporal_mvp {
        return None;
    }
    let col = inter.col_pic.as_ref()?;
    let target = inter.lists[x].get(ref_idx)?;
    let x_br = pb.x + pb.w;
    let y_br = pb.y + pb.h;
    if y_br < ctb.y + ctb.size && y_br < pic.height && x_br < pic.width {
        if let Some(mv) = collocated_mv(around, col, (x_br >> 4) << 4, (y_br >> 4) << 4, x, target) {
            return Some(mv);
        }
    }
    let x_ctr = pb.x + (pb.w >> 1);
    let y_ctr = pb.y + (pb.h >> 1);
    collocated_mv(around, col, (x_ctr >> 4) << 4, (y_ctr >> 4) << 4, x, target)
}

/// `l0CandIdx` and `l1CandIdx` of the combined bi-predictive merge
/// candidates, by `combIdx` (spec table 8-7).
const COMBINED_CANDIDATES: [(usize, usize); 12] = [
    (0, 1),
    (1, 0),
    (0, 2),
    (2, 0),
    (1, 2),
    (2, 1),
    (0, 3),
    (3, 0),
    (1, 3),
    (3, 1),
    (2, 3),
    (3, 2),
];

/// The motion a merge-mode prediction block takes (spec 8.5.3.2.2):
/// entry `merge_idx` of the merge candidate list.
pub fn merge_motion<S: Sample>(
    around: &Surroundings<S>,
    cb: &CodingBlock,
    pb_coded: &PredBlock,
    merge_idx: usize,
) -> Motion {
    let inter = around.inter;
    let level = inter.log2_par_mrg_level;
    // singleMCLFlag: an 8x8 coding block with Log2ParMrgLevel above 2 uses
    // one list, the 2Nx2N block's, for all its prediction blocks.
    let pb = if level > 2 && cb.size == 8 {
        PredBlock {
            x: cb.x,
            y: cb.y,
            w: cb.size,
            h: cb.size,
            part_idx: 0,
        }
    } else {
        *pb_coded
    };
    let same_merge_region = |xn: isize, yn: isize| -> bool {
        xn >= 0
            && yn >= 0
            && (pb.x >> level) == (xn as usize >> level)
            && (pb.y >> level) == (yn as usize >> level)
    };
    let candidate = |xn: isize, yn: isize| -> Option<&StoredMotion> {
        if same_merge_region(xn, yn) {
            None
        } else {
            around.neighbour(xn, yn)
        }
    };

    let mut list: [Motion; 5] = [Motion::default(); 5];
    let mut count = 0usize;

    let (x, y, w, h) = (pb.x as isize, pb.y as isize, pb.w as isize, pb.h as isize);
    let second_of_vertical = pb.part_idx == 1
        && matches!(cb.part_mode, PartMode::PART_Nx2N | PartMode::PART_nLx2N | PartMode::PART_nRx2N);
    let second_of_horizontal = pb.part_idx == 1
        && matches!(cb.part_mode, PartMode::PART_2NxN | PartMode::PART_2NxnU | PartMode::PART_2NxnD);

    // Spatial candidates (8.5.3.2.3) in the order A1, B1, B0, A0, B2, each
    // pruned against the pairs the spec names.
    let a1 = if second_of_vertical { None } else { candidate(x - 1, y + h - 1) };
    if let Some(a) = a1 {
        push(&mut list, &mut count, a.motion);
    }
    let b1 = if second_of_horizontal { None } else { candidate(x + w - 1, y - 1) };
    if let Some(b) = b1 {
        if !a1.is_some_and(|a| a.motion.same_as(&b.motion)) {
            push(&mut list, &mut count, b.motion);
        }
    }
    let b0 = candidate(x + w, y - 1);
    if let Some(b) = b0 {
        if !b1.is_some_and(|b1| b1.motion.same_as(&b.motion)) {
            push(&mut list, &mut count, b.motion);
        }
    }
    let a0 = candidate(x - 1, y + h);
    if let Some(a) = a0 {
        if !a1.is_some_and(|a1| a1.motion.same_as(&a.motion)) {
            push(&mut list, &mut count, a.motion);
        }
    }
    if count < 4 {
        if let Some(b) = candidate(x - 1, y - 1) {
            if !a1.is_some_and(|a1| a1.motion.same_as(&b.motion))
                && !b1.is_some_and(|b1| b1.motion.same_as(&b.motion))
            {
                push(&mut list, &mut count, b.motion);
            }
        }
    }

    let max = inter.max_num_merge_cand.clamp(1, 5);
    if merge_idx < count {
        return finish_merge(list[merge_idx], pb_coded);
    }

    // Temporal candidate (8.5.3.2.2 step 3), reference index 0.
    if count < max {
        let l0 = temporal_mv(around, &pb, 0, 0);
        let l1 = if inter.slice_type == SLICE_B {
            temporal_mv(around, &pb, 1, 0)
        } else {
            None
        };
        if l0.is_some() || l1.is_some() {
            let mut motion = Motion::default();
            if let Some(mv) = l0 {
                motion.pred |= PRED_L0;
                motion.mv[0] = mv;
            }
            if let Some(mv) = l1 {
                motion.pred |= PRED_L1;
                motion.mv[1] = mv;
            }
            push(&mut list, &mut count, motion);
        }
    }
    if merge_idx < count {
        return finish_merge(list[merge_idx], pb_coded);
    }

    // Combined bi-predictive candidates (8.5.3.2.4), B slices only.
    let orig = count;
    if inter.slice_type == SLICE_B && orig > 1 && orig < max {
        let poc_of = |list_x: usize, ref_idx: i8| -> Option<i32> {
            inter.reference(list_x, ref_idx).map(|e| e.poc)
        };
        for &(l0_idx, l1_idx) in COMBINED_CANDIDATES.iter().take(orig * (orig - 1)) {
            if count >= max {
                break;
            }
            let l0_cand = list[l0_idx];
            let l1_cand = list[l1_idx];
            if l0_cand.uses(0) && l1_cand.uses(1) {
                let different_pictures =
                    poc_of(0, l0_cand.ref_idx[0]) != poc_of(1, l1_cand.ref_idx[1]);
                if different_pictures || l0_cand.mv[0] != l1_cand.mv[1] {
                    let motion = Motion {
                        pred: PRED_BI,
                        ref_idx: [l0_cand.ref_idx[0], l1_cand.ref_idx[1]],
                        mv: [l0_cand.mv[0], l1_cand.mv[1]],
                    };
                    push(&mut list, &mut count, motion);
                }
            }
        }
    }
    if merge_idx < count {
        return finish_merge(list[merge_idx], pb_coded);
    }

    // Zero candidates (8.5.3.2.5).
    let num_ref_idx = if inter.slice_type == SLICE_B {
        inter.lists[0].len().min(inter.lists[1].len())
    } else {
        inter.lists[0].len()
    };
    let mut zero_idx = 0usize;
    let mut motion = Motion::default();
    while count <= merge_idx {
        let ref_idx = if zero_idx < num_ref_idx { zero_idx as i8 } else { 0 };
        motion = if inter.slice_type == SLICE_B {
            Motion {
                pred: PRED_BI,
                ref_idx: [ref_idx, ref_idx],
                mv: [[0, 0]; 2],
            }
        } else {
            Motion {
                pred: PRED_L0,
                ref_idx: [ref_idx, -1],
                mv: [[0, 0]; 2],
            }
        };
        count += 1;
        zero_idx += 1;
    }
    finish_merge(motion, pb_coded)
}

/// Append a merge candidate; the list never holds more than five.
fn push(list: &mut [Motion; 5], count: &mut usize, motion: Motion) {
    if *count < list.len() {
        list[*count] = motion;
        *count += 1;
    }
}

/// An 8x4 or 4x8 prediction block uses list 0 alone where its merge
/// candidate is bi-predictive (spec 8.5.3.2.2, equations 8-102 to 8-104).
/// Unused lists are cleared so equal motion compares equal.
fn finish_merge(mut motion: Motion, pb: &PredBlock) -> Motion {
    if motion.pred == PRED_BI && pb.w + pb.h == 12 {
        motion.pred = PRED_L0;
    }
    for list in 0..2 {
        if !motion.uses(list) {
            motion.ref_idx[list] = -1;
            motion.mv[list] = [0, 0];
        }
    }
    motion
}

/// The luma vector predictor `mvpLX` for list `x`, reference index
/// `ref_idx` and `mvp_lX_flag` (spec 8.5.3.2.6 and 8.5.3.2.7).
pub fn amvp_predictor<S: Sample>(
    around: &Surroundings<S>,
    pb: &PredBlock,
    x: usize,
    ref_idx: usize,
    mvp_flag: usize,
) -> Mv {
    let &Surroundings { pic, inter, .. } = around;
    let Some(target) = inter.lists[x].get(ref_idx) else {
        return [0, 0];
    };
    let y_list = 1 - x;
    let poc = i64::from(pic.poc);
    let (px, py, w, h) = (pb.x as isize, pb.y as isize, pb.w as isize, pb.h as isize);

    // The first pass takes a neighbour vector that points at the target
    // picture itself, from list X then list Y.
    let same_picture = |m: &StoredMotion| -> Option<Mv> {
        for list in [x, y_list] {
            if m.motion.uses(list) && m.ref_poc[list] == target.poc {
                return Some(m.motion.mv[list]);
            }
        }
        None
    };
    // The second pass takes one whose reference has the same long-term
    // marking, scaled by distance when both are short-term.
    let scaled = |m: &StoredMotion| -> Option<Mv> {
        for list in [x, y_list] {
            if m.motion.uses(list) && m.ref_lt[list] == target.long_term {
                let mv = m.motion.mv[list];
                if target.long_term {
                    return Some(mv);
                }
                let td = poc - i64::from(m.ref_poc[list]);
                let tb = poc - i64::from(target.poc);
                return Some(scale_mv(mv, td, tb));
            }
        }
        None
    };

    let a = [
        around.neighbour(px - 1, py + h),
        around.neighbour(px - 1, py + h - 1),
    ];
    let is_scaled = a.iter().any(|n| n.is_some());
    let mut mv_a = a.into_iter().flatten().find_map(same_picture);
    if mv_a.is_none() {
        mv_a = a.into_iter().flatten().find_map(scaled);
    }

    let b = [
        around.neighbour(px + w, py - 1),
        around.neighbour(px + w - 1, py - 1),
        around.neighbour(px - 1, py - 1),
    ];
    let mut mv_b = b.into_iter().flatten().find_map(same_picture);
    if !is_scaled {
        if mv_b.is_some() {
            mv_a = mv_b;
        }
        mv_b = b.into_iter().flatten().find_map(scaled);
    }

    let mut candidates: [Mv; 2] = [[0, 0]; 2];
    let mut count = 0usize;
    if let Some(mv) = mv_a {
        candidates[count] = mv;
        count += 1;
    }
    if let Some(mv) = mv_b {
        if mv_a != Some(mv) {
            candidates[count] = mv;
            count += 1;
        }
    }
    // The temporal candidate fills a list of fewer than two; it is only
    // derived when the flag selects it.
    if count < 2 && mvp_flag >= count {
        if let Some(mv) = temporal_mv(around, pb, x, ref_idx) {
            candidates[count] = mv;
        }
    }
    candidates[mvp_flag.min(1)]
}

#[cfg(test)]
mod tests {
    use super::super::reference::{tests::{eight, ready}, BandLayout};
    use super::*;
    use crate::codec::h265::params::{Pps, Sps};
    use crate::codec::h265::slice::SLICE_P;

    /// A picture being decoded, and the slice it is in.
    struct Fixture {
        pic: Picture<u8>,
        inter: InterSlice<u8>,
    }

    impl Fixture {
        /// What a block in the 32x32 coding tree block at `(x, y)` sees,
        /// with all its neighbours available.
        fn at(&self, ctb: &'static CtbNeighbours) -> Surroundings<'_, u8> {
            Surroundings { pic: &self.pic, ctb, inter: &self.inter }
        }
    }

    /// The bands of such a picture.
    fn layout() -> BandLayout {
        BandLayout::new(eight(64, 64), 5, &[1, 2])
    }

    /// The first coding tree block of the picture.
    static FIRST_CTB: CtbNeighbours = CtbNeighbours {
        x: 0,
        y: 0,
        size: 32,
        left: false,
        above_left: false,
        above: false,
        above_right: false,
    };

    /// A 64x64 picture with 32x32 CTBs, 8x8 minimum coding blocks and 4x4
    /// minimum transform blocks, at order count 8, in a P slice whose list
    /// 0 holds picture 4.
    fn picture() -> Fixture {
        let sps = Sps {
            chroma_format_idc: 1,
            pic_width_in_luma_samples: 64,
            pic_height_in_luma_samples: 64,
            log2_diff_max_min_luma_coding_block_size: 2,
            log2_diff_max_min_luma_transform_block_size: 3,
            ..Sps::default()
        };
        let mut pic = Picture::default();
        pic.begin_whole(&sps, &Pps::default(), 8);
        let reference = Arc::new(ready(4, layout(), |_, _, _| 128, |_, _| StoredMotion::default()));
        let inter = InterSlice {
            slice_type: SLICE_P,
            lists: [
                vec![RefEntry {
                    pic: reference,
                    poc: 4,
                    long_term: false,
                }],
                Vec::new(),
            ],
            max_num_merge_cand: 5,
            log2_par_mrg_level: 2,
            ..InterSlice::default()
        };
        Fixture { pic, inter }
    }

    fn uni(mv: Mv, ref_poc: i32) -> StoredMotion {
        StoredMotion {
            motion: Motion {
                pred: PRED_L0,
                ref_idx: [0, -1],
                mv: [mv, [0, 0]],
            },
            ref_poc: [ref_poc, 0],
            ref_lt: [false, false],
        }
    }

    #[test]
    fn temporal_bottom_right_in_the_next_ctb_row_falls_back_to_the_centre() {
        let mut fixture = picture();
        // The collocated picture is 4 and refers to 0: the same distance as
        // 8 to 4, so vectors are not scaled.
        let col = ready(4, layout(), |_, _, _| 128, |x, y| match (x, y) {
            (1, 1) => uni([1, 0], 0),
            (0, 1) => uni([2, 0], 0),
            (1, 2) => uni([3, 0], 0),
            _ => StoredMotion::default(),
        });
        fixture.inter.temporal_mvp = true;
        fixture.inter.collocated_from_l0 = true;
        fixture.inter.col_pic = Some(Arc::new(col));
        // The block at (0, 0) has its bottom-right neighbour (16, 16) in its
        // own CTB row.
        let top = PredBlock { x: 0, y: 0, w: 16, h: 16, part_idx: 0 };
        assert_eq!(temporal_mv(&fixture.at(&FIRST_CTB), &top, 0, 0), Some([1, 0]));
        // The block at (0, 16) has it at (16, 32), in the next CTB row: the
        // centre (8, 24), read at (0, 16), is used instead.
        let lower = PredBlock { x: 0, y: 16, w: 16, h: 16, part_idx: 0 };
        assert_eq!(temporal_mv(&fixture.at(&FIRST_CTB), &lower, 0, 0), Some([2, 0]));
    }

    #[test]
    fn parallel_merge_level_4_hides_neighbours_in_the_same_region() {
        let mut fixture = picture();
        // The left neighbour (16, 16) and the above neighbour (24, 8), both
        // decoded inter blocks.
        fixture.pic.motion.store(16, 16, 8, 8, uni([4, 0], 4));
        fixture.pic.motion.store(24, 8, 8, 8, uni([0, 4], 4));
        let cb = CodingBlock { x: 24, y: 16, size: 8, part_mode: PartMode::PART_2Nx2N };
        let pb = PredBlock { x: 24, y: 16, w: 8, h: 8, part_idx: 0 };
        // Log2ParMrgLevel 2: A1 at (23, 23) comes first.
        assert_eq!(merge_motion(&fixture.at(&FIRST_CTB), &cb, &pb, 0).mv[0], [4, 0]);
        // Log2ParMrgLevel 4: (23, 23) lies in the same 16x16 merge region
        // as (24, 16), so B1 at (31, 15) comes first.
        fixture.inter.log2_par_mrg_level = 4;
        assert_eq!(merge_motion(&fixture.at(&FIRST_CTB), &cb, &pb, 0).mv[0], [0, 4]);
    }

    /// The cases of 6.4.2: other slices, places not decoded yet, intra
    /// blocks, and the parts of one coding block.
    #[test]
    fn neighbours_count_when_they_are_available_and_inter() {
        let mut fixture = picture();
        static CTB: CtbNeighbours =
            CtbNeighbours { x: 32, y: 32, size: 32, left: true, above_right: false, above: true, above_left: false };
        fixture.pic.motion.store(0, 0, 64, 32, uni([1, 1], 4));
        fixture.pic.motion.store(0, 32, 32, 32, uni([2, 2], 4));
        let mv = |fixture: &Fixture, x, y| {
            fixture.at(&CTB).neighbour(x, y).map(|m| m.motion.mv[0])
        };
        assert_eq!(mv(&fixture, 31, 40), Some([2, 2]));
        assert_eq!(mv(&fixture, 40, 31), Some([1, 1]));
        assert_eq!(mv(&fixture, 31, 31), None, "in another slice");
        assert_eq!(mv(&fixture, 64, 31), None, "outside the picture");
        assert_eq!(mv(&fixture, 31, 64), None, "below the picture");
        assert_eq!(mv(&fixture, 40, 40), None, "not decoded, or intra");
        // An NxN coding block of 16x16 at (32, 32): its second part sees
        // the first and not the third.
        fixture.pic.motion.store(32, 32, 8, 8, uni([3, 3], 4));
        assert_eq!(mv(&fixture, 39, 39), Some([3, 3]));
        assert_eq!(mv(&fixture, 39, 40), None);
    }

    #[test]
    fn dist_scale_factor_is_clipped_at_both_ends() {
        // td 1, tb 127: tx 16384, (127 * 16384 + 32) >> 6 = 32512, clipped
        // to 4095: 16 * 4095 = 65520, (65520 + 127) >> 8 = 256.
        assert_eq!(scale_mv([16, -16], 1, 127), [256, -256]);
        // td 1, tb -128: clipped to -4096: 16 * -4096 → -256.
        assert_eq!(scale_mv([16, 0], 1, -128), [-256, 0]);
        // Without the clip, 32512 would give 2032.
        assert_ne!(scale_mv([16, 0], 1, 127)[0], 2032);
    }

    #[test]
    fn td_and_tb_are_clipped_to_signed_bytes() {
        // td 300 acts as 127 and tb 200 as 127: the same distance.
        assert_eq!(scale_mv([100, -100], 300, 200), [100, -100]);
        // td -300 acts as -128: tx = (16384 + 64) / -128 = -128,
        // distScaleFactor (64 * -128 + 32) >> 6 = -128.
        assert_eq!(scale_mv([256, 0], -300, 64), [-128, 0]);
        // A halved distance halves the vector.
        assert_eq!(scale_mv([64, -64], 4, 2), [32, -32]);
    }

    #[test]
    fn mvd_sums_wrap_to_16_bits() {
        assert_eq!(add_mvd([32767, -32768], [1, -1]), [-32768, 32767]);
        assert_eq!(add_mvd([30000, 0], [10000, 5]), [-25536, 5]);
        assert_eq!(add_mvd([-5, 7], [3, -9]), [-2, -2]);
    }

    #[test]
    fn eight_by_four_merge_candidates_lose_list_1() {
        let bi = Motion {
            pred: PRED_BI,
            ref_idx: [1, 0],
            mv: [[4, 4], [8, 8]],
        };
        let small = PredBlock { x: 0, y: 0, w: 8, h: 4, part_idx: 0 };
        let narrow = PredBlock { x: 0, y: 0, w: 4, h: 8, part_idx: 1 };
        let large = PredBlock { x: 0, y: 0, w: 8, h: 8, part_idx: 0 };
        let expected = Motion {
            pred: PRED_L0,
            ref_idx: [1, -1],
            mv: [[4, 4], [0, 0]],
        };
        assert_eq!(finish_merge(bi, &small), expected);
        assert_eq!(finish_merge(bi, &narrow), expected);
        assert_eq!(finish_merge(bi, &large), bi);
    }

    #[test]
    fn same_motion_ignores_unused_lists() {
        let a = Motion {
            pred: PRED_L0,
            ref_idx: [0, 3],
            mv: [[1, 2], [9, 9]],
        };
        let b = Motion {
            pred: PRED_L0,
            ref_idx: [0, -1],
            mv: [[1, 2], [0, 0]],
        };
        assert!(a.same_as(&b));
        let c = Motion { pred: PRED_BI, ..b };
        assert!(!a.same_as(&c));
    }
}
