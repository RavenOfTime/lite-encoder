//! Which block edges are deblocked, and how strongly.
//!
//! Written from ITU-T H.265 (09/2023), clauses 8.7.2.1 (edges at the
//! limits of pictures, tiles and slices), 8.7.2.2 (transform block edges),
//! 8.7.2.3 (prediction block edges) and 8.7.2.4 (`bS`).
//!
//! `bS` is worked out while the blocks are decoded, for the left and top
//! edges of each: the blocks on the other side come earlier in decoding
//! order, so everything it depends on is known by then.

use super::availability::CtbNeighbours;
use super::motion_data::{Mv, StoredMotion, PRED_BI};
use super::picture::Picture;
use super::sample::Sample;

/// What the edges of the current coding tree block need besides motion.
#[derive(Default)]
pub struct Edges {
    /// `cbf_luma` of the last transform block decoded in each column and
    /// each row of 4 luma samples: along the top and left edge of a block
    /// that is about to be decoded, those of the blocks next to it.
    coded_above: Vec<bool>,
    coded_left: Vec<bool>,
    /// The coding tree block's corner in luma samples.
    x: usize,
    y: usize,
    /// Whether any edge in the slice is filtered, and whether the left and
    /// top edges of the coding tree block are.
    inside: bool,
    left: bool,
    above: bool,
}

/// `|a - b| >= 4` for either component, in quarter samples.
fn apart(a: Mv, b: Mv) -> bool {
    a.iter().zip(b).any(|(&a, b)| (i32::from(a) - i32::from(b)).abs() >= 4)
}

/// The last condition for `bS` 1 in 8.7.2.4: whether two inter prediction
/// blocks move so differently that the edge between them may show.
/// Pictures are told apart by their order counts, which are unique among
/// the reference pictures.
fn motion_differs(p: &StoredMotion, q: &StoredMotion) -> bool {
    let bi = p.motion.pred == PRED_BI;
    if bi != (q.motion.pred == PRED_BI) {
        return true;
    }
    if !bi {
        let list = |m: &StoredMotion| usize::from(!m.motion.uses(0));
        let (lp, lq) = (list(p), list(q));
        return p.ref_poc[lp] != q.ref_poc[lq] || apart(p.motion.mv[lp], q.motion.mv[lq]);
    }
    let (rp, rq) = (p.ref_poc, q.ref_poc);
    let (mp, mq) = (p.motion.mv, q.motion.mv);
    let straight = || apart(mp[0], mq[0]) || apart(mp[1], mq[1]);
    let crossed = || apart(mp[0], mq[1]) || apart(mp[1], mq[0]);
    if rp[0] == rp[1] {
        rq != rp || (straight() && crossed())
    } else if rp == rq {
        straight()
    } else {
        rp != [rq[1], rq[0]] || crossed()
    }
}

/// `bS` on a transform block edge between the prediction blocks `p` and
/// `q`; `coded` says whether either transform block has coefficients.
#[inline]
fn transform_edge_strength<S: Sample>(pic: &Picture<S>, p: u32, q: u32, coded: bool) -> u8 {
    if p == 0 || q == 0 {
        2
    } else {
        u8::from(coded || (p != q && motion_differs(pic.motion.block(p), pic.motion.block(q))))
    }
}

impl Edges {
    pub fn begin_picture(&mut self, width: usize, height: usize) {
        self.coded_above.clear();
        self.coded_above.resize(width.div_ceil(4), false);
        self.coded_left.clear();
        self.coded_left.resize(height.div_ceil(4), false);
    }

    /// `inside`, `left` and `above` say whether the edges inside the coding
    /// tree block, its left edge and its top edge are filtered at all.
    pub fn begin_ctb(&mut self, ctb: &CtbNeighbours, inside: bool, left: bool, above: bool) {
        (self.x, self.y) = (ctb.x, ctb.y);
        (self.inside, self.left, self.above) = (inside, inside && left, inside && above);
    }

    /// The left and top edge of a transform block of `size` luma samples at
    /// luma `(x, y)`, or of a coding block without a transform tree. The
    /// motion of the coding unit has to be stored by now.
    pub fn transform_block<S: Sample>(
        &mut self,
        pic: &mut Picture<S>,
        x: usize,
        y: usize,
        size: usize,
        cbf_luma: bool,
    ) {
        let units = size / 4;
        let coded_above = &mut self.coded_above[x / 4..][..units];
        let coded_left = &mut self.coded_left[y / 4..][..units];
        // Only edges on the 8x8 grid are filtered.
        if x.is_multiple_of(8) && if x == self.x { self.left } else { self.inside } {
            for (i, &coded) in coded_left.iter().enumerate() {
                let row = y + 4 * i;
                let (p, q) = (pic.motion.block_at(x - 1, row), pic.motion.block_at(x, row));
                let strength = transform_edge_strength(pic, p, q, coded || cbf_luma);
                pic.filter.vertical[(row / 4) * pic.filter.vertical_stride + x / 8] = strength;
            }
        }
        if y.is_multiple_of(8) && if y == self.y { self.above } else { self.inside } {
            for (i, &coded) in coded_above.iter().enumerate() {
                let column = x + 4 * i;
                let (p, q) = (pic.motion.block_at(column, y - 1), pic.motion.block_at(column, y));
                let strength = transform_edge_strength(pic, p, q, coded || cbf_luma);
                pic.filter.horizontal[(y / 8) * pic.filter.horizontal_stride + column / 4] =
                    strength;
            }
        }
        coded_above.fill(cbf_luma);
        coded_left.fill(cbf_luma);
    }

    /// The vertical edge between two prediction blocks inside a coding
    /// block, `length` luma samples down from `(x, y)`. Called after
    /// [`Self::transform_block`] for the transform blocks there.
    pub fn vertical_prediction_edge<S: Sample>(&self, pic: &mut Picture<S>, x: usize, y: usize, length: usize) {
        if !x.is_multiple_of(8) || !self.inside {
            return;
        }
        for row in (y..y + length).step_by(4) {
            let (p, q) = (pic.motion.block_at(x - 1, row), pic.motion.block_at(x, row));
            let differs = motion_differs(pic.motion.block(p), pic.motion.block(q));
            pic.filter.vertical[(row / 4) * pic.filter.vertical_stride + x / 8] |=
                u8::from(differs);
        }
    }

    /// The horizontal edge, `length` luma samples to the right from
    /// `(x, y)`.
    pub fn horizontal_prediction_edge<S: Sample>(&self, pic: &mut Picture<S>, x: usize, y: usize, length: usize) {
        if !y.is_multiple_of(8) || !self.inside {
            return;
        }
        for column in (x..x + length).step_by(4) {
            let (p, q) = (pic.motion.block_at(column, y - 1), pic.motion.block_at(column, y));
            let differs = motion_differs(pic.motion.block(p), pic.motion.block(q));
            pic.filter.horizontal[(y / 8) * pic.filter.horizontal_stride + column / 4] |=
                u8::from(differs);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::motion_data::{Motion, PRED_L0, PRED_L1};
    use super::*;
    use crate::codec::h265::params::{Pps, Sps};

    fn one(list: usize, poc: i32, mv: Mv) -> StoredMotion {
        let mut out = StoredMotion::default();
        out.motion.pred = [PRED_L0, PRED_L1][list];
        out.motion.mv[list] = mv;
        out.ref_poc[list] = poc;
        // What an unused list holds must not matter.
        out.motion.mv[1 - list] = [99, 99];
        out.ref_poc[1 - list] = 77;
        out
    }

    fn two(ref_poc: [i32; 2], mv: [Mv; 2]) -> StoredMotion {
        let motion = Motion { pred: PRED_BI, ref_idx: [0, 0], mv };
        StoredMotion { motion, ref_poc, ..StoredMotion::default() }
    }

    #[test]
    fn motion_is_compared_by_picture_and_not_by_list() {
        let differs = |p: StoredMotion, q: StoredMotion| {
            assert_eq!(motion_differs(&p, &q), motion_differs(&q, &p));
            motion_differs(&p, &q)
        };
        assert!(!differs(one(0, 4, [10, 0]), one(1, 4, [13, 3])));
        assert!(differs(one(0, 4, [10, 0]), one(1, 4, [14, 0])));
        assert!(differs(one(0, 4, [0, -2]), one(0, 4, [0, 2])));
        assert!(differs(one(0, 4, [0, 0]), one(0, 5, [0, 0])));
        // A different number of vectors.
        assert!(differs(one(0, 4, [0, 0]), two([4, 4], [[0, 0]; 2])));
        // Two pictures, in either order.
        let (a, b) = ([0, 0], [20, 20]);
        assert!(!differs(two([4, 8], [a, b]), two([4, 8], [a, b])));
        assert!(!differs(two([4, 8], [a, b]), two([8, 4], [b, a])));
        assert!(differs(two([4, 8], [a, b]), two([8, 4], [a, b])));
        assert!(differs(two([4, 8], [a, b]), two([4, 9], [a, b])));
        assert!(differs(two([4, 8], [a, a]), two([4, 4], [a, a])));
        // The same picture twice: one of the pairings has to match.
        assert!(!differs(two([4, 4], [a, b]), two([4, 4], [a, b])));
        assert!(!differs(two([4, 4], [a, b]), two([4, 4], [b, a])));
        assert!(differs(two([4, 4], [a, b]), two([4, 4], [a, a])));
    }

    #[test]
    fn strengths_land_on_the_8x8_grid() {
        let sps = Sps {
            pic_width_in_luma_samples: 32,
            pic_height_in_luma_samples: 16,
            log2_diff_max_min_luma_coding_block_size: 1,
            ..Sps::default()
        };
        let mut pic = Picture::<u8>::default();
        pic.begin_whole(&sps, &Pps::default(), 0);
        let mut edges = Edges::default();
        edges.begin_picture(32, 16);
        let first = CtbNeighbours { size: 16, ..CtbNeighbours::default() };
        edges.begin_ctb(&first, true, false, false);
        // Two halves that move alike, one transform block with coefficients
        // in the lower left quarter.
        pic.motion.store(0, 0, 8, 16, one(0, 4, [0, 0]));
        pic.motion.store(8, 0, 8, 16, one(0, 4, [1, 0]));
        for (x, y, cbf) in [(0, 0, false), (8, 0, false), (0, 8, true), (8, 8, false)] {
            edges.transform_block(&mut pic, x, y, 8, cbf);
        }
        edges.vertical_prediction_edge(&mut pic, 8, 0, 16);
        // An intra block at (16, 0), of 4x4 transform blocks.
        let second = CtbNeighbours { x: 16, size: 16, ..CtbNeighbours::default() };
        edges.begin_ctb(&second, true, true, false);
        for (x, y) in [(16, 0), (20, 0), (16, 4), (20, 4)] {
            edges.transform_block(&mut pic, x, y, 4, true);
        }
        let columns = |row: usize| &pic.filter.vertical[row * 4..][..4];
        assert_eq!([columns(0), columns(1)], [[0, 0, 2, 0]; 2]);
        assert_eq!([columns(2), columns(3)], [[0, 1, 0, 0]; 2]);
        assert_eq!(pic.filter.horizontal[..8], [0; 8]);
        assert_eq!(pic.filter.horizontal[8..], [1, 1, 0, 0, 0, 0, 0, 0]);
    }

    #[test]
    fn nothing_is_marked_where_filtering_is_off() {
        let sps = Sps {
            pic_width_in_luma_samples: 32,
            pic_height_in_luma_samples: 16,
            log2_diff_max_min_luma_coding_block_size: 1,
            ..Sps::default()
        };
        let mut pic = Picture::<u8>::default();
        pic.begin_whole(&sps, &Pps::default(), 0);
        let mut edges = Edges::default();
        edges.begin_picture(32, 16);
        let ctb = CtbNeighbours { x: 16, size: 16, ..CtbNeighbours::default() };
        edges.begin_ctb(&ctb, false, true, true);
        edges.transform_block(&mut pic, 16, 0, 16, true);
        // Only the edge to the coding tree block on the left is left out.
        edges.begin_ctb(&ctb, true, false, false);
        edges.transform_block(&mut pic, 16, 0, 8, true);
        assert!(pic.filter.vertical.iter().all(|&strength| strength == 0));
        edges.transform_block(&mut pic, 24, 0, 8, true);
        assert_eq!(pic.filter.vertical[..8], [0, 0, 0, 2, 0, 0, 0, 2]);
    }
}
