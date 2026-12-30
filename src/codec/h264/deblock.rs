//! The in-loop deblocking filter. Spec 8.7.
//!
//! H.264 codes each macroblock independently enough that block edges show as
//! visible seams, especially at low bitrates. The deblocking filter smooths
//! those edges — and crucially it runs *in loop*, so its output becomes the
//! reference for the next frame. That is why it cannot be treated as an
//! optional post-process: skipping it, or getting the rounding wrong, makes
//! prediction drift and the picture visibly rot over the following seconds.
//!
//! # Structure
//!
//! Three stages, kept separate so each is testable:
//!
//! 1. [`boundary_strength`] — how hard to filter an edge, from the coding
//!    modes either side (8.7.2.1).
//! 2. [`Thresholds`] — the `alpha`/`beta`/`tC0` values for an edge, from the
//!    average QP and the slice's filter offsets (8.7.2.2).
//! 3. [`filter_luma_edge`] and [`filter_chroma_edges`] — the sample filters
//!    themselves (8.7.2.3 and 8.7.2.4).
//!
//! # What the caller owes us
//!
//! Edge *ordering* is the macroblock layer's job: the spec filters all
//! vertical edges of a macroblock left to right, then all horizontal edges top
//! to bottom, and each filter sees the output of the previous one. Getting
//! that order wrong produces subtly wrong output that still looks plausible.
//! This module filters one edge at a time and takes boundary strength as
//! given.
//!
//! The test camera sets `deblocking_filter_control_present_flag`, so slice
//! headers may disable the filter or shift the thresholds. Those offsets are
//! parameters here rather than assumed zero.

use super::deblock_tables::{ALPHA, BETA, TC0};
use super::state::NO_REF;

/// Filter thresholds for one edge. Spec 8.7.2.2.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Thresholds {
    pub alpha: i32,
    pub beta: i32,
    /// `tC0` by boundary strength, which varies per four-sample group along the
    /// edge. 0 for strength 0, which does not filter; strength 4 has none.
    tc0: [u8; 4],
}

impl Thresholds {
    /// Derive thresholds from the average QP across the edge.
    ///
    /// `qp_av` is the mean of the two macroblocks' QPs, rounded up — the
    /// caller computes it because it needs both macroblocks' state. The
    /// offsets come from the slice header, in units of 2.
    pub fn new(qp_av: i32, alpha_offset: i32, beta_offset: i32) -> Self {
        let index_a = (qp_av + alpha_offset).clamp(0, 51) as usize;
        let index_b = (qp_av + beta_offset).clamp(0, 51) as usize;
        let [weak, medium, hard] = TC0[index_a];
        Thresholds {
            alpha: ALPHA[index_a] as i32,
            beta: BETA[index_b] as i32,
            tc0: [0, weak, medium, hard],
        }
    }

    /// The same for [`super::two_edges`], with `tC0` for these two strengths.
    pub fn limits(&self, strengths: [u8; 2]) -> super::two_edges::Limits {
        let fours = |value: u8| u32::from_ne_bytes([value; 4]);
        super::two_edges::Limits {
            alpha: fours(self.alpha as u8),
            beta: fours(self.beta as u8),
            weak: fours(self.tc0[usize::from(strengths[0])]),
            coded: fours(self.tc0[usize::from(strengths[1])]),
        }
    }

    /// `tC0` for a given boundary strength. Only defined for `bs` 1..=3.
    #[inline]
    pub(super) fn tc0(&self, bs: u8) -> i32 {
        debug_assert!((1..=3).contains(&bs));
        i32::from(self.tc0[usize::from(bs)])
    }
}

/// How a block either side of an edge was coded, for strength derivation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EdgeBlock {
    /// Intra-coded blocks always attract the strongest filtering, because
    /// their errors do not come from a shared reference.
    pub intra: bool,
    /// Whether the block has any non-zero transform coefficients.
    pub has_coeffs: bool,
    /// Motion vectors per list, quarter-sample units. Ignored when `intra`.
    pub mv: [(i32, i32); 2],
    /// Reference picture positions in the buffer per list, or [`NO_REF`] when
    /// that list is unused or the block is intra. The comparison is between
    /// pictures, because two indices can name the same one. Spec 8.7.2.1.
    pub ref_pic: [i8; 2],
}

/// Whether either motion-vector component differs by a full sample or more.
#[inline]
fn far(a: (i32, i32), b: (i32, i32)) -> bool {
    (a.0 - b.0).abs() >= 4 || (a.1 - b.1).abs() >= 4
}

/// Derive the boundary strength for one edge. Spec 8.7.2.1.
///
/// `macroblock_edge` must be true when the edge lies on a macroblock boundary
/// rather than an internal transform block edge; intra macroblock edges filter
/// harder than intra block edges inside a macroblock.
///
/// Returns 0..=4, where 0 means do not filter and 4 selects the strong filter.
pub fn boundary_strength(p: EdgeBlock, q: EdgeBlock, macroblock_edge: bool) -> u8 {
    if p.intra || q.intra {
        // Intra content either side is always filtered, and hardest of all
        // across a macroblock boundary.
        return if macroblock_edge { 4 } else { 3 };
    }
    if p.has_coeffs || q.has_coeffs {
        return 2;
    }
    // Both sides are inter coded with no residual, so the only thing that can
    // create a seam is a motion discontinuity. One full sample of difference
    // is the spec's threshold, and motion vectors are in quarter samples.
    // The common P case: list 1 is unused on both sides, so this is the
    // single reference-and-vector comparison.
    if p.ref_pic[1] == NO_REF && q.ref_pic[1] == NO_REF {
        return u8::from(p.ref_pic[0] != q.ref_pic[0] || far(p.mv[0], q.mv[0]));
    }
    let same_pair = (p.ref_pic[0] == q.ref_pic[0] && p.ref_pic[1] == q.ref_pic[1])
        || (p.ref_pic[0] == q.ref_pic[1] && p.ref_pic[1] == q.ref_pic[0]);
    if !same_pair {
        return 1;
    }
    if p.ref_pic[0] != p.ref_pic[1] {
        // Each list of p is matched with the list of q that names the same
        // picture, since list numbering carries no meaning across a seam.
        let q_for_p0 = if q.ref_pic[0] == p.ref_pic[0] { 0 } else { 1 };
        let q_for_p1 = if q.ref_pic[0] == p.ref_pic[1] { 0 } else { 1 };
        if far(p.mv[0], q.mv[q_for_p0]) || far(p.mv[1], q.mv[q_for_p1]) {
            return 1;
        }
        return 0;
    }
    // Both vectors of p use the same picture. A swap of the two vectors
    // between the sides is still the same motion, so either pairing being
    // near is enough.
    let straight = !far(p.mv[0], q.mv[0]) && !far(p.mv[1], q.mv[1]);
    let crossed = !far(p.mv[0], q.mv[1]) && !far(p.mv[1], q.mv[0]);
    u8::from(!(straight || crossed))
}

#[inline]
fn clip1(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

#[inline]
fn should_filter_values(p0: i32, p1: i32, q0: i32, q1: i32, t: &Thresholds) -> bool {
    (p0 - q0).abs() < t.alpha && (p1 - p0).abs() < t.beta && (q1 - q0).abs() < t.beta
}

/// Filter one luma line given as the eight samples `p3 p2 p1 p0 q0 q1 q2 q3`.
///
/// A vertical edge gathers these eight contiguous bytes directly; a
/// horizontal edge gathers the same eight samples from consecutive rows.
/// Both axes share this arithmetic, and fixed-size window indexing removes
/// the per-sample bounds checks the generic line accessors needed.
#[inline]
fn filter_luma_window(w: &mut [u8; 8], bs: u8, t: &Thresholds) {
    if bs == 0 {
        return;
    }
    let (p0, p1, p2) = (i32::from(w[3]), i32::from(w[2]), i32::from(w[1]));
    let (q0, q1, q2) = (i32::from(w[4]), i32::from(w[5]), i32::from(w[6]));
    if !should_filter_values(p0, p1, q0, q1, t) {
        return;
    }

    let ap = (p2 - p0).abs();
    let aq = (q2 - q0).abs();
    if bs < 4 {
        // Normal filter, spec 8.7.2.3. `tC` widens by one for each side that
        // is flat enough to also adjust its second sample.
        let tc0 = t.tc0(bs);
        let mut tc = tc0;
        if ap < t.beta {
            tc += 1;
        }
        if aq < t.beta {
            tc += 1;
        }
        let delta = (((q0 - p0) * 4 + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
        w[3] = clip1(p0 + delta);
        w[4] = clip1(q0 - delta);
        if ap < t.beta {
            let d = ((p2 + ((p0 + q0 + 1) >> 1) - 2 * p1) >> 1).clamp(-tc0, tc0);
            w[2] = clip1(p1 + d);
        }
        if aq < t.beta {
            let d = ((q2 + ((p0 + q0 + 1) >> 1) - 2 * q1) >> 1).clamp(-tc0, tc0);
            w[5] = clip1(q1 + d);
        }
    } else {
        // Strong filter, spec 8.7.2.4. Reserved for intra macroblock edges,
        // where blocking is worst and there is no shared reference to
        // preserve.
        let p3 = i32::from(w[0]);
        let q3 = i32::from(w[7]);
        let strong_p = ap < t.beta && (p0 - q0).abs() < ((t.alpha >> 2) + 2);
        let strong_q = aq < t.beta && (p0 - q0).abs() < ((t.alpha >> 2) + 2);
        if strong_p {
            w[3] = clip1((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3);
            w[2] = clip1((p2 + p1 + p0 + q0 + 2) >> 2);
            w[1] = clip1((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3);
        } else {
            w[3] = clip1((2 * p1 + p0 + q1 + 2) >> 2);
        }
        if strong_q {
            w[4] = clip1((q2 + 2 * q1 + 2 * q0 + 2 * p0 + p1 + 4) >> 3);
            w[5] = clip1((q2 + q1 + q0 + p0 + 2) >> 2);
            w[6] = clip1((2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3);
        } else {
            w[4] = clip1((2 * q1 + q0 + p1 + 2) >> 2);
        }
    }
}

/// Filter one chroma line. Chroma never adjusts more than one sample either
/// side, because chroma blocks are smaller and the extra smoothing is not
/// worth the detail loss.
#[inline]
fn filter_chroma_window(w: &mut [u8; 8], bs: u8, t: &Thresholds) {
    if bs == 0 {
        return;
    }
    let (p0, p1) = (i32::from(w[3]), i32::from(w[2]));
    let (q0, q1) = (i32::from(w[4]), i32::from(w[5]));
    if !should_filter_values(p0, p1, q0, q1, t) {
        return;
    }
    if bs < 4 {
        // Chroma always gets the +1 that luma earns conditionally.
        let tc = t.tc0(bs) + 1;
        let delta = (((q0 - p0) * 4 + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
        w[3] = clip1(p0 + delta);
        w[4] = clip1(q0 - delta);
    } else {
        w[3] = clip1((2 * p1 + p0 + q1 + 2) >> 2);
        w[4] = clip1((2 * q1 + q0 + p1 + 2) >> 2);
    }
}

/// How an edge runs through the plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeKind {
    /// A vertical edge: samples cross it horizontally, lines run downward.
    Vertical,
    /// A horizontal edge: samples cross it vertically, lines run rightward.
    Horizontal,
}

/// One edge to filter, as geometry plus strengths.
///
/// Grouped rather than passed loose because the four fields are meaningless
/// apart: `bs` is indexed by position along the edge, so its length only makes
/// sense against `length`.
#[derive(Debug, Clone, Copy)]
pub struct Edge<'a> {
    pub kind: EdgeKind,
    /// The first sample on the `q` side of the edge.
    pub x: usize,
    pub y: usize,
    /// How many lines to filter: 16 for a full luma macroblock edge, 8 for
    /// chroma.
    pub length: usize,
    /// One boundary strength per equal group of lines, matching the
    /// four-sample granularity at which the spec derives it.
    pub bs: &'a [u8],
}

/// Walk a vertical edge, one contiguous eight-sample window per line.
#[inline]
fn filter_vertical_edge<F: Fn(&mut [u8; 8], u8, &Thresholds)>(
    plane: &mut [u8],
    stride: usize,
    edge: &Edge<'_>,
    t: &Thresholds,
    filter: F,
) {
    let origin = edge.y * stride + edge.x;
    let group = edge.length / edge.bs.len();
    for (g, &strength) in edge.bs.iter().enumerate() {
        if strength == 0 {
            continue;
        }
        for j in 0..group {
            let i = g * group + j;
            let q0 = origin + i * stride;
            let window: &mut [u8; 8] = (&mut plane[q0 - 4..q0 + 4])
                .try_into()
                .expect("vertical edge line is eight samples");
            filter(window, strength, t);
        }
    }
}

/// Walk a horizontal edge, gathering each line's eight strided samples.
#[inline]
fn filter_horizontal_edge<F: Fn(&mut [u8; 8], u8, &Thresholds)>(
    plane: &mut [u8],
    stride: usize,
    edge: &Edge<'_>,
    t: &Thresholds,
    filter: F,
) {
    let origin = edge.y * stride + edge.x;
    let group = edge.length / edge.bs.len();
    for (g, &strength) in edge.bs.iter().enumerate() {
        if strength == 0 {
            continue;
        }
        for j in 0..group {
            let i = g * group + j;
            let q0 = origin + i;
            let mut w = [
                plane[q0 - 4 * stride],
                plane[q0 - 3 * stride],
                plane[q0 - 2 * stride],
                plane[q0 - stride],
                plane[q0],
                plane[q0 + stride],
                plane[q0 + 2 * stride],
                plane[q0 + 3 * stride],
            ];
            let before = w;
            filter(&mut w, strength, t);
            if w != before {
                plane[q0 - 4 * stride] = w[0];
                plane[q0 - 3 * stride] = w[1];
                plane[q0 - 2 * stride] = w[2];
                plane[q0 - stride] = w[3];
                plane[q0] = w[4];
                plane[q0 + stride] = w[5];
                plane[q0 + 2 * stride] = w[6];
                plane[q0 + 3 * stride] = w[7];
            }
        }
    }
}

/// One sample from each of sixteen lines across an edge.
///
/// A whole edge is filtered as rows of these. Sixteen bytes are one vector
/// register, so the arithmetic below stays in bytes wherever it can, and every
/// choice is made by a mask so that all lines take the same path. The rows are
/// passed by reference and each step is a loop of its own over one width of
/// numbers: that is what the compiler turns into vector instructions.
type Row = [u8; 16];

/// All ones where `condition` holds, for selecting without branching.
#[inline(always)]
fn mask(condition: bool) -> u8 {
    0u8.wrapping_sub(u8::from(condition))
}

/// Which lines the filter applies to, 0xff or 0 for each: those of `lines`
/// whose samples `p1 p0 q0 q1` differ by less than the thresholds. `None` if
/// that is none of them. Spec 8-460.
#[inline(always)]
fn lines_to_filter(s: [&Row; 4], alpha: &Row, beta: &Row, lines: &Row) -> Option<Row> {
    let [p1, p0, q0, q1] = s;
    let mut on = [0; 16];
    for i in 0..16 {
        on[i] = mask(p0[i].abs_diff(q0[i]) < alpha[i])
            & mask(p1[i].abs_diff(p0[i]) < beta[i])
            & mask(q1[i].abs_diff(q0[i]) < beta[i])
            & lines[i];
    }
    (u128::from_ne_bytes(on) != 0).then_some(on)
}

/// Moves `p0` and `q0` towards each other by at most `tc`, spec 8-467 to
/// 8-469. No line changes where `tc` is 0.
#[inline(always)]
fn move_nearest(s: [&mut Row; 4], tc: &Row) {
    let [p1, p0, q0, q1] = s;
    // The step lies in -160..=160. With 128 added it is held in a byte, which
    // is exact as far as it matters: `tc` is at most 27.
    let mut step = [0; 16];
    for i in 0..16 {
        let (a1, a0) = (i16::from(p1[i]), i16::from(p0[i]));
        let (b0, b1) = (i16::from(q0[i]), i16::from(q1[i]));
        step[i] = (((4 * (b0 - a0) + (a1 - b1) + 4) >> 3) + 128).clamp(0, 255) as u8;
    }
    for i in 0..16 {
        let step = step[i].max(128 - tc[i]).min(128 + tc[i]);
        let (up, down) = (step.saturating_sub(128), 128u8.saturating_sub(step));
        p0[i] = p0[i].saturating_add(up).saturating_sub(down);
        q0[i] = q0[i].saturating_add(down).saturating_sub(up);
    }
}

/// Moves the second sample `x1` of a side by at most `limit` towards the mean
/// of the third sample `x2` and `middle`, the mean of `p0` and `q0`. Spec 8-470
/// and 8-472, with the clipping of the difference written as a clipping of the
/// result.
#[inline(always)]
fn move_second(x2: &Row, x1: &mut Row, middle: &Row, limit: &Row) {
    for i in 0..16 {
        let rounded_up = mean(x2[i], middle[i]);
        let target = rounded_up - ((x2[i] ^ middle[i]) & 1);
        let (low, high) = (x1[i].saturating_sub(limit[i]), x1[i].saturating_add(limit[i]));
        x1[i] = target.max(low).min(high);
    }
}

/// The mean of two samples, rounded up.
#[inline(always)]
fn mean(a: u8, b: u8) -> u8 {
    ((u16::from(a) + u16::from(b) + 1) >> 1) as u8
}

/// The `tC0` of each group of lines and the mask of those with a strength at
/// all, for strengths below 4.
///
/// A loop and not a `map`, which is left as a function call per element.
#[inline(always)]
fn groups(bs: [u8; 4], t: &Thresholds) -> ([u8; 4], [u8; 4]) {
    let (mut tc0, mut lines) = ([0; 4], [0; 4]);
    for (group, strength) in bs.into_iter().enumerate() {
        tc0[group] = t.tc0[usize::from(strength & 3)];
        lines[group] = mask(strength > 0);
    }
    (tc0, lines)
}

/// Repeats each value for its share of the sixteen lines.
#[inline(always)]
fn spread(values: &[u8]) -> Row {
    let mut row = [0; 16];
    for i in 0..16 {
        row[i] = values[i * values.len() / 16];
    }
    row
}

/// Filters sixteen luma lines with strengths below 4, spec 8.7.2.3.
///
/// `s` holds the samples `p3 p2 p1 p0 q0 q1 q2 q3`. Returns whether any line
/// may have changed, and then only in the middle four. `p3` and `q3` are not
/// read. [`filter_luma_window`] does the same for one line.
#[inline(never)]
fn normal_luma_lines(s: &mut [Row; 8], bs: [u8; 4], t: &Thresholds) -> bool {
    let [_, p2, p1, p0, q0, q1, q2, _] = s;
    let (tc0, lines) = groups(bs, t);
    let (tc0, lines) = (&spread(&tc0), &spread(&lines));
    let (alpha, beta) = ([t.alpha as u8; 16], [t.beta as u8; 16]);
    let Some(on) = lines_to_filter([p1, p0, q0, q1], &alpha, &beta, lines) else {
        return false;
    };
    // Where a line is not filtered every limit is 0, which turns the steps
    // below into "no change".
    let (mut tc, mut limit_p, mut limit_q, mut middle) = ([0; 16], [0; 16], [0; 16], [0; 16]);
    for i in 0..16 {
        let near_p = mask(p2[i].abs_diff(p0[i]) < beta[i]) & on[i];
        let near_q = mask(q2[i].abs_diff(q0[i]) < beta[i]) & on[i];
        limit_p[i] = tc0[i] & near_p;
        limit_q[i] = tc0[i] & near_q;
        tc[i] = (tc0[i] & on[i]) + (near_p & 1) + (near_q & 1);
        middle[i] = mean(p0[i], q0[i]);
    }
    move_nearest([p1, p0, q0, q1], &tc);
    move_second(p2, p1, &middle, &limit_p);
    move_second(q2, q1, &middle, &limit_q);
    true
}

/// Filters sixteen luma lines with strength 4, spec 8.7.2.4. `s` and the
/// result are those of [`normal_luma_lines`], except that everything but `p3`
/// and `q3` can change.
#[inline(never)]
fn strong_luma_lines(s: &mut [Row; 8], t: &Thresholds) -> bool {
    let [p3, p2, p1, p0, q0, q1, q2, q3] = s;
    let (alpha, beta) = ([t.alpha as u8; 16], [t.beta as u8; 16]);
    let Some(on) = lines_to_filter([p1, p0, q0, q1], &alpha, &beta, &[0xff; 16]) else {
        return false;
    };
    let close = (t.alpha as u8 >> 2) + 2;
    let (mut far_p, mut far_q) = ([0; 16], [0; 16]);
    for i in 0..16 {
        let step_is_small = mask(p0[i].abs_diff(q0[i]) < close) & on[i];
        far_p[i] = mask(p2[i].abs_diff(p0[i]) < beta[i]) & step_is_small;
        far_q[i] = mask(q2[i].abs_diff(q0[i]) < beta[i]) & step_is_small;
    }
    let new_p = strong_side([p3, p2, p1, p0, q0, q1], &on, &far_p);
    let new_q = strong_side([q3, q2, q1, q0, p0, p1], &on, &far_q);
    [*p2, *p1, *p0] = new_p;
    [*q2, *q1, *q0] = new_q;
    true
}

/// The three samples nearest the edge on one side, farthest first, after the
/// strong filter. The names are those of the `p` side.
///
/// Lines of `far` change all three, spec 8-477 to 8-479, and the other lines
/// of `on` only the nearest one, spec 8-480.
#[inline(always)]
fn strong_side(s: [&Row; 6], on: &Row, far: &Row) -> [Row; 3] {
    let [p3, p2, p1, p0, q0, q1] = s;
    let mut reaching = [[0; 16]; 3];
    let mut nearest = [0; 16];
    for i in 0..16 {
        let [p3, p2, p1, p0, q0, q1] = [p3[i], p2[i], p1[i], p0[i], q0[i], q1[i]].map(u16::from);
        let shared = p1 + p0 + q0;
        reaching[0][i] = ((2 * p3 + 3 * p2 + shared + 4) >> 3) as u8;
        reaching[1][i] = ((p2 + shared + 2) >> 2) as u8;
        reaching[2][i] = ((p2 + 2 * shared + q1 + 4) >> 3) as u8;
        nearest[i] = ((2 * p1 + p0 + q1 + 2) >> 2) as u8;
    }
    let mut new = [*p2, *p1, *p0];
    for i in 0..16 {
        let near = on[i] & !far[i];
        new[0][i] = reaching[0][i] & far[i] | p2[i] & !far[i];
        new[1][i] = reaching[1][i] & far[i] | p1[i] & !far[i];
        new[2][i] = reaching[2][i] & far[i] | nearest[i] & near | p0[i] & !on[i];
    }
    new
}

/// The thresholds of eight Cb lines and eight Cr lines, which can differ.
#[inline(always)]
fn chroma_thresholds(t: [&Thresholds; 2]) -> (Row, Row) {
    let [cb, cr] = t;
    (spread(&[cb.alpha as u8, cr.alpha as u8]), spread(&[cb.beta as u8, cr.beta as u8]))
}

/// Filters eight Cb lines and eight Cr lines at once with strengths below 4,
/// spec 8.7.2.3. Both planes go together because sixteen lines fill a vector
/// register and eight do not.
///
/// `s` holds the samples `p1 p0 q0 q1`. Returns whether any line may have
/// changed, and then only in the middle two.
#[inline(never)]
fn normal_chroma_lines(s: &mut [Row; 4], bs: [u8; 4], t: [&Thresholds; 2]) -> bool {
    let [p1, p0, q0, q1] = s;
    let (alpha, beta) = chroma_thresholds(t);
    let ((tc0_cb, lines), (tc0_cr, _)) = (groups(bs, t[0]), groups(bs, t[1]));
    let lines = spread([lines, lines].as_flattened());
    let Some(on) = lines_to_filter([p1, p0, q0, q1], &alpha, &beta, &lines) else {
        return false;
    };
    let tc0 = spread([tc0_cb, tc0_cr].as_flattened());
    // Chroma always gets the +1 that luma earns conditionally.
    let mut tc = [0; 16];
    for i in 0..16 {
        tc[i] = (tc0[i] + 1) & on[i];
    }
    move_nearest([p1, p0, q0, q1], &tc);
    true
}

/// As [`normal_chroma_lines`] with strength 4, spec 8.7.2.4: only the nearest
/// samples change, by 8-480 and 8-487.
#[inline(never)]
fn strong_chroma_lines(s: &mut [Row; 4], t: [&Thresholds; 2]) -> bool {
    let [p1, p0, q0, q1] = s;
    let (alpha, beta) = chroma_thresholds(t);
    let Some(on) = lines_to_filter([p1, p0, q0, q1], &alpha, &beta, &[0xff; 16]) else {
        return false;
    };
    let (mut new_p0, mut new_q0) = ([0; 16], [0; 16]);
    for i in 0..16 {
        let [p1, p0, q0, q1] = [p1[i], p0[i], q0[i], q1[i]].map(u16::from);
        new_p0[i] = ((2 * p1 + p0 + q1 + 2) >> 2) as u8;
        new_q0[i] = ((2 * q1 + q0 + p1 + 2) >> 2) as u8;
    }
    for i in 0..16 {
        p0[i] = new_p0[i] & on[i] | p0[i] & !on[i];
        q0[i] = new_q0[i] & on[i] | q0[i] & !on[i];
    }
    true
}

/// Two numbers of eight samples each, for two blocks that are turned on their
/// side at the same time: together they fill a vector register.
type Pair = [u64; 2];

/// Swaps the high half of every `2 * bits` wide field of `a` with the low half
/// of the same field of `b`: one step of turning a block of samples on its
/// side with whole registers. `low` marks the low halves.
#[inline(always)]
fn exchange(a: &mut Pair, b: &mut Pair, bits: u32, low: u64) {
    for i in 0..2 {
        let t = (a[i] >> bits ^ b[i]) & low;
        b[i] ^= t;
        a[i] ^= t << bits;
    }
}

const LOW_BYTES: u64 = 0x00ff_00ff_00ff_00ff;
const LOW_PAIRS: u64 = 0x0000_ffff_0000_ffff;
const LOW_WORDS: u64 = 0x0000_0000_ffff_ffff;

/// Turns eight lines of eight samples into eight columns, or back, in both
/// blocks. The first sample is the lowest byte.
#[inline(always)]
fn turn_8x8([mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h]: [Pair; 8]) -> [Pair; 8] {
    exchange(&mut a, &mut e, 32, LOW_WORDS);
    exchange(&mut b, &mut f, 32, LOW_WORDS);
    exchange(&mut c, &mut g, 32, LOW_WORDS);
    exchange(&mut d, &mut h, 32, LOW_WORDS);
    exchange(&mut a, &mut c, 16, LOW_PAIRS);
    exchange(&mut b, &mut d, 16, LOW_PAIRS);
    exchange(&mut e, &mut g, 16, LOW_PAIRS);
    exchange(&mut f, &mut h, 16, LOW_PAIRS);
    exchange(&mut a, &mut b, 8, LOW_BYTES);
    exchange(&mut c, &mut d, 8, LOW_BYTES);
    exchange(&mut e, &mut f, 8, LOW_BYTES);
    exchange(&mut g, &mut h, 8, LOW_BYTES);
    [a, b, c, d, e, f, g, h]
}

/// Turns two stacked blocks of four lines of four samples at once, or back, in
/// both halves of the pairs. Entry `i` holds line `i` of the first block in
/// its low half and of the second in its high half.
#[inline(always)]
fn turn_4x4_twice([mut a, mut b, mut c, mut d]: [Pair; 4]) -> [Pair; 4] {
    exchange(&mut a, &mut c, 16, LOW_PAIRS);
    exchange(&mut b, &mut d, 16, LOW_PAIRS);
    exchange(&mut a, &mut b, 8, LOW_BYTES);
    exchange(&mut c, &mut d, 8, LOW_BYTES);
    [a, b, c, d]
}

#[inline(always)]
fn to_row(pair: Pair) -> Row {
    let mut row = [0; 16];
    row[..8].copy_from_slice(&pair[0].to_le_bytes());
    row[8..].copy_from_slice(&pair[1].to_le_bytes());
    row
}

#[inline(always)]
fn to_pair(row: &Row) -> Pair {
    let half = |at: usize| u64::from_le_bytes(*row[at..].first_chunk().expect("eight of sixteen"));
    [half(0), half(8)]
}

/// The first `N` samples of the line `i` lines into `area`.
#[inline(always)]
fn line<const N: usize>(area: &[u8], stride: usize, i: usize) -> &[u8; N] {
    area[i * stride..].first_chunk().expect("the area holds the whole edge")
}

/// Sixteen lines of eight samples from `first` on, as eight rows that hold one
/// column each.
#[inline(always)]
fn read_8_columns(plane: &[u8], stride: usize, first: usize) -> [Row; 8] {
    let area = &plane[first..][..15 * stride + 8];
    let at = |i: usize| u64::from_le_bytes(*line(area, stride, i));
    let mut lines = [[0; 2]; 8];
    for (i, pair) in lines.iter_mut().enumerate() {
        *pair = [at(i), at(i + 8)];
    }
    let [a, b, c, d, e, f, g, h] = turn_8x8(lines);
    [to_row(a), to_row(b), to_row(c), to_row(d), to_row(e), to_row(f), to_row(g), to_row(h)]
}

/// Writes back what [`read_8_columns`] read.
#[inline(always)]
fn write_8_columns(plane: &mut [u8], stride: usize, first: usize, columns: &[Row; 8]) {
    let area = &mut plane[first..][..15 * stride + 8];
    let [a, b, c, d, e, f, g, h] = columns;
    let columns =
        [to_pair(a), to_pair(b), to_pair(c), to_pair(d), to_pair(e), to_pair(f), to_pair(g), to_pair(h)];
    for (i, [upper, lower]) in turn_8x8(columns).into_iter().enumerate() {
        area[i * stride..][..8].copy_from_slice(&upper.to_le_bytes());
        area[(i + 8) * stride..][..8].copy_from_slice(&lower.to_le_bytes());
    }
}

/// Eight lines of four samples from `first` on, as [`turn_4x4_twice`] wants
/// them.
#[inline(always)]
fn read_4x8(plane: &[u8], stride: usize, first: usize) -> [u64; 4] {
    let area = &plane[first..][..7 * stride + 4];
    let at = |i: usize| u64::from(u32::from_le_bytes(*line(area, stride, i)));
    [at(0) | at(4) << 32, at(1) | at(5) << 32, at(2) | at(6) << 32, at(3) | at(7) << 32]
}

/// Turns four columns of sixteen samples into what [`write_4x8`] wants for
/// the first eight lines and for the other eight.
#[inline(always)]
fn to_lines([a, b, c, d]: [&Row; 4]) -> [[u64; 4]; 2] {
    let [a, b, c, d] = turn_4x4_twice([to_pair(a), to_pair(b), to_pair(c), to_pair(d)]);
    [[a[0], b[0], c[0], d[0]], [a[1], b[1], c[1], d[1]]]
}

/// Writes back what [`read_4x8`] read.
#[inline(always)]
fn write_4x8(plane: &mut [u8], stride: usize, first: usize, lines: [u64; 4]) {
    let area = &mut plane[first..][..7 * stride + 4];
    for (i, lines) in lines.into_iter().enumerate() {
        area[i * stride..][..4].copy_from_slice(&(lines as u32).to_le_bytes());
        area[(i + 4) * stride..][..4].copy_from_slice(&((lines >> 32) as u32).to_le_bytes());
    }
}

/// The strengths of an edge whose lines can all be filtered together.
enum Together {
    /// One strength below 4 for each quarter of the edge.
    Normal([u8; 4]),
    /// Strength 4 everywhere.
    Strong,
}

/// `None` unless `edge` is a full macroblock edge of `length` lines with one
/// strength per quarter, all or none of them 4. Every edge of a macroblock is.
#[inline(always)]
fn together(edge: &Edge<'_>, length: usize) -> Option<Together> {
    let bs: [u8; 4] = edge.bs.try_into().ok()?;
    if edge.length != length {
        None
    } else if bs == [4; 4] {
        Some(Together::Strong)
    } else {
        bs.iter().all(|&strength| strength < 4).then_some(Together::Normal(bs))
    }
}

/// Filter a luma edge. Spec 8.7.2.3 and 8.7.2.4.
pub fn filter_luma_edge(plane: &mut [u8], stride: usize, edge: &Edge<'_>, t: &Thresholds) {
    let q0 = edge.y * stride + edge.x;
    let Some(strength) = together(edge, 16) else {
        return match edge.kind {
            EdgeKind::Vertical => filter_vertical_edge(plane, stride, edge, t, filter_luma_window),
            EdgeKind::Horizontal => {
                filter_horizontal_edge(plane, stride, edge, t, filter_luma_window)
            }
        };
    };
    match edge.kind {
        EdgeKind::Vertical => {
            let p3 = q0 - 4;
            let mut s = read_8_columns(plane, stride, p3);
            match strength {
                Together::Strong => {
                    if strong_luma_lines(&mut s, t) {
                        write_8_columns(plane, stride, p3, &s);
                    }
                }
                Together::Normal(bs) => {
                    if normal_luma_lines(&mut s, bs, t) {
                        let [upper, lower] = to_lines([&s[2], &s[3], &s[4], &s[5]]);
                        write_4x8(plane, stride, q0 - 2, upper);
                        write_4x8(plane, stride, q0 - 2 + 8 * stride, lower);
                    }
                }
            }
        }
        EdgeKind::Horizontal => {
            let p3 = q0 - 4 * stride;
            let mut s = [[0; 16]; 8];
            for (r, row) in s.iter_mut().enumerate() {
                *row = *line(&plane[p3..], stride, r);
            }
            let changed = match strength {
                Together::Strong if strong_luma_lines(&mut s, t) => 1..7,
                Together::Normal(bs) if normal_luma_lines(&mut s, bs, t) => 2..6,
                _ => return,
            };
            for r in changed {
                plane[p3 + r * stride..][..16].copy_from_slice(&s[r]);
            }
        }
    }
}

/// Filter the same edge of both chroma planes, each with its own thresholds.
/// Spec 8.7.2.3 and 8.7.2.4.
pub fn filter_chroma_edges(
    planes: [&mut [u8]; 2],
    stride: usize,
    edge: &Edge<'_>,
    t: [&Thresholds; 2],
) {
    let q0 = edge.y * stride + edge.x;
    let Some(strength) = together(edge, 8) else {
        for (plane, t) in planes.into_iter().zip(t) {
            match edge.kind {
                EdgeKind::Vertical => {
                    filter_vertical_edge(plane, stride, edge, t, filter_chroma_window)
                }
                EdgeKind::Horizontal => {
                    filter_horizontal_edge(plane, stride, edge, t, filter_chroma_window)
                }
            }
        }
        return;
    };
    let filter = |s: &mut [Row; 4]| match strength {
        Together::Strong => strong_chroma_lines(s, t),
        Together::Normal(bs) => normal_chroma_lines(s, bs, t),
    };
    let [cb, cr] = planes;
    match edge.kind {
        EdgeKind::Vertical => {
            let p1 = q0 - 2;
            let (a, b) = (read_4x8(cb, stride, p1), read_4x8(cr, stride, p1));
            let lines = [[a[0], b[0]], [a[1], b[1]], [a[2], b[2]], [a[3], b[3]]];
            let [c, d, e, f] = turn_4x4_twice(lines);
            let mut s = [to_row(c), to_row(d), to_row(e), to_row(f)];
            if filter(&mut s) {
                let [upper, lower] = to_lines(s.each_ref());
                write_4x8(cb, stride, p1, upper);
                write_4x8(cr, stride, p1, lower);
            }
        }
        EdgeKind::Horizontal => {
            let p1 = q0 - 2 * stride;
            let mut s = [[0; 16]; 4];
            for (r, row) in s.iter_mut().enumerate() {
                row[..8].copy_from_slice(line::<8>(&cb[p1..], stride, r));
                row[8..].copy_from_slice(line::<8>(&cr[p1..], stride, r));
            }
            if filter(&mut s) {
                for r in 1..3 {
                    cb[p1 + r * stride..][..8].copy_from_slice(&s[r][..8]);
                    cr[p1 + r * stride..][..8].copy_from_slice(&s[r][8..]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One chroma plane at a time, as most tests here want it.
    fn filter_chroma_edge(plane: &mut [u8], stride: usize, edge: &Edge<'_>, t: &Thresholds) {
        let mut other = plane.to_vec();
        filter_chroma_edges([plane, &mut other], stride, edge, [t, t]);
        assert_eq!(plane, other, "both planes had the same input");
    }

    // -- Tables -----------------------------------------------------------

    #[test]
    fn thresholds_are_monotonic_and_start_at_zero() {
        // Below qP 16 the filter is disabled entirely by a zero alpha, which
        // is what keeps high-quality streams from being smeared.
        for i in 0..16 {
            assert_eq!(ALPHA[i], 0, "alpha {i}");
            assert_eq!(BETA[i], 0, "beta {i}");
        }
        for w in ALPHA.windows(2) {
            assert!(w[1] >= w[0], "alpha is not monotonic");
        }
        for w in BETA.windows(2) {
            assert!(w[1] >= w[0], "beta is not monotonic");
        }
        assert_eq!(ALPHA[51], 255);
        assert_eq!(BETA[51], 18);
    }

    #[test]
    fn tc0_is_monotonic_in_both_axes() {
        for (i, row) in TC0.iter().enumerate() {
            for w in row.windows(2) {
                assert!(w[1] >= w[0], "tc0 row {i} not monotonic in strength");
            }
        }
        for w in TC0.windows(2) {
            for (k, (&lo, &hi)) in w[0].iter().zip(w[1].iter()).enumerate() {
                assert!(hi >= lo, "tc0 column {k} not monotonic in qP");
            }
        }
    }

    #[test]
    fn threshold_index_is_clipped() {
        let low = Thresholds::new(-30, 0, 0);
        assert_eq!(low, Thresholds::new(0, 0, 0));
        let high = Thresholds::new(90, 0, 0);
        assert_eq!(high, Thresholds::new(51, 0, 0));
        // Slice offsets shift the index, which is the point of them.
        assert_eq!(Thresholds::new(30, 6, 0).alpha, ALPHA[36] as i32);
        assert_eq!(Thresholds::new(30, 0, -6).beta, BETA[24] as i32);
    }

    // -- Boundary strength ------------------------------------------------

    #[test]
    fn intra_content_always_filters_hardest() {
        let intra = EdgeBlock {
            intra: true,
            has_coeffs: false,
            mv: [(0, 0); 2],
            ref_pic: [NO_REF; 2],
        };
        let inter = EdgeBlock {
            intra: false,
            has_coeffs: false,
            mv: [(0, 0); 2],
            ref_pic: [0, NO_REF],
        };
        assert_eq!(boundary_strength(intra, inter, true), 4);
        assert_eq!(boundary_strength(inter, intra, true), 4);
        // Inside a macroblock, intra gets 3 rather than the strong filter.
        assert_eq!(boundary_strength(intra, inter, false), 3);
    }

    #[test]
    fn coefficients_outrank_motion_differences() {
        let coded = EdgeBlock {
            intra: false,
            has_coeffs: true,
            mv: [(0, 0); 2],
            ref_pic: [0, NO_REF],
        };
        let clean = EdgeBlock {
            intra: false,
            has_coeffs: false,
            mv: [(0, 0); 2],
            ref_pic: [0, NO_REF],
        };
        assert_eq!(boundary_strength(coded, clean, false), 2);
        assert_eq!(boundary_strength(clean, coded, false), 2);
    }

    #[test]
    fn motion_discontinuity_triggers_the_weakest_filter() {
        let base = EdgeBlock {
            intra: false,
            has_coeffs: false,
            mv: [(0, 0); 2],
            ref_pic: [0, NO_REF],
        };

        // Identical motion, nothing to smooth.
        assert_eq!(boundary_strength(base, base, false), 0);

        // Three quarter-samples apart is below the one-sample threshold.
        let near = EdgeBlock {
            mv: [(3, 0), (0, 0)],
            ..base
        };
        assert_eq!(boundary_strength(base, near, false), 0);

        // Exactly one full sample apart does trigger it.
        let far = EdgeBlock {
            mv: [(4, 0), (0, 0)],
            ..base
        };
        assert_eq!(boundary_strength(base, far, false), 1);
        let far_y = EdgeBlock {
            mv: [(0, -4), (0, 0)],
            ..base
        };
        assert_eq!(boundary_strength(base, far_y, false), 1);

        // Different reference pictures, regardless of vector similarity.
        let other_ref = EdgeBlock {
            ref_pic: [1, NO_REF],
            ..base
        };
        assert_eq!(boundary_strength(base, other_ref, false), 1);
    }

    /// A block that uses list 0 on one side and list 1 on the other with the
    /// same picture and vector has no discontinuity: only the pictures matter.
    #[test]
    fn a_list_zero_against_a_list_one_with_the_same_picture_is_not_filtered() {
        let p = EdgeBlock {
            intra: false,
            has_coeffs: false,
            mv: [(8, 4), (0, 0)],
            ref_pic: [2, NO_REF],
        };
        let q = EdgeBlock {
            intra: false,
            has_coeffs: false,
            mv: [(0, 0), (8, 4)],
            ref_pic: [NO_REF, 2],
        };
        assert_eq!(boundary_strength(p, q, false), 0);
    }

    /// When both sides use the same picture twice, the two vectors can be
    /// matched straight or crossed; if the crossed match is near, the edge is
    /// smooth even when both straight matches are far.
    #[test]
    fn crossed_vectors_on_the_same_picture_are_near() {
        let p = EdgeBlock {
            intra: false,
            has_coeffs: false,
            mv: [(0, 0), (8, 0)],
            ref_pic: [3, 3],
        };
        let q = EdgeBlock {
            intra: false,
            has_coeffs: false,
            mv: [(8, 0), (0, 0)],
            ref_pic: [3, 3],
        };
        assert_eq!(boundary_strength(p, q, false), 0);
    }

    /// One vector against two is not the same pair of pictures, so the edge
    /// is filtered regardless of the vectors.
    #[test]
    fn one_vector_against_two_is_filtered() {
        let p = EdgeBlock {
            intra: false,
            has_coeffs: false,
            mv: [(0, 0), (0, 0)],
            ref_pic: [3, NO_REF],
        };
        let q = EdgeBlock {
            intra: false,
            has_coeffs: false,
            mv: [(0, 0), (0, 0)],
            ref_pic: [3, 3],
        };
        assert_eq!(boundary_strength(p, q, false), 1);
    }

    // -- Filtering --------------------------------------------------------

    /// Build a plane with a vertical step edge at x == 8, so `p` samples hold
    /// `left` and `q` samples hold `right`.
    fn step_plane(left: u8, right: u8) -> Vec<u8> {
        let mut p = vec![0u8; 16 * 16];
        for y in 0..16 {
            for x in 0..16 {
                p[y * 16 + x] = if x < 8 { left } else { right };
            }
        }
        p
    }

    /// A large step is real picture content, not a coding artefact, and
    /// `alpha` must reject it. This is the property that keeps the filter from
    /// destroying genuine edges.
    #[test]
    fn a_large_step_is_left_alone() {
        let mut plane = step_plane(20, 200);
        let before = plane.clone();
        let t = Thresholds::new(30, 0, 0);
        filter_luma_edge(
            &mut plane,
            16,
            &Edge {
                kind: EdgeKind::Vertical,
                x: 8,
                y: 0,
                length: 16,
                bs: &[3],
            },
            &t,
        );
        assert_eq!(plane, before, "a 180-level step must exceed alpha");
    }

    /// A small step is exactly what block coding produces, and must be
    /// smoothed: the samples nearest the edge move toward each other.
    #[test]
    fn a_small_step_is_smoothed() {
        let mut plane = step_plane(100, 108);
        let t = Thresholds::new(40, 0, 0);
        filter_luma_edge(
            &mut plane,
            16,
            &Edge {
                kind: EdgeKind::Vertical,
                x: 8,
                y: 0,
                length: 16,
                bs: &[2],
            },
            &t,
        );

        for y in 0..16 {
            let p0 = plane[y * 16 + 7];
            let q0 = plane[y * 16 + 8];
            assert!(p0 > 100, "row {y}: p0 {p0} should have risen");
            assert!(q0 < 108, "row {y}: q0 {q0} should have fallen");
            assert!(p0 <= q0, "row {y}: filter must not invert the step");
        }
    }

    /// Boundary strength 0 means the edge is not filtered at all, whatever the
    /// samples look like.
    #[test]
    fn strength_zero_filters_nothing() {
        let mut plane = step_plane(100, 106);
        let before = plane.clone();
        let t = Thresholds::new(40, 0, 0);
        filter_luma_edge(
            &mut plane,
            16,
            &Edge {
                kind: EdgeKind::Vertical,
                x: 8,
                y: 0,
                length: 16,
                bs: &[0],
            },
            &t,
        );
        assert_eq!(plane, before);
    }

    /// A flat plane has no seam, so filtering must be a no-op regardless of
    /// strength. Catches sign and rounding errors that a step test can hide.
    #[test]
    fn a_flat_plane_survives_every_strength() {
        for bs in 1..=4u8 {
            for value in [0u8, 1, 128, 254, 255] {
                let mut plane = vec![value; 16 * 16];
                let before = plane.clone();
                let t = Thresholds::new(45, 0, 0);
                filter_luma_edge(
                    &mut plane,
                    16,
                    &Edge {
                        kind: EdgeKind::Vertical,
                        x: 8,
                        y: 0,
                        length: 16,
                        bs: &[bs],
                    },
                    &t,
                );
                assert_eq!(plane, before, "bs {bs} on flat {value}");

                let mut chroma = vec![value; 16 * 16];
                filter_chroma_edge(
                    &mut chroma,
                    16,
                    &Edge {
                        kind: EdgeKind::Vertical,
                        x: 8,
                        y: 0,
                        length: 8,
                        bs: &[bs],
                    },
                    &t,
                );
                assert_eq!(chroma, before, "chroma bs {bs} on flat {value}");
            }
        }
    }

    /// Vertical and horizontal edges must filter identically on transposed
    /// input. This is what proves the `step`/`line_step` abstraction is right,
    /// and it is a classic place to get a stride wrong.
    #[test]
    fn horizontal_edges_match_transposed_vertical_edges() {
        let vertical_in = step_plane(100, 112);
        let mut horizontal_in = vec![0u8; 16 * 16];
        for y in 0..16 {
            for x in 0..16 {
                horizontal_in[x * 16 + y] = vertical_in[y * 16 + x];
            }
        }

        let t = Thresholds::new(40, 0, 0);
        let mut v = vertical_in.clone();
        filter_luma_edge(
            &mut v,
            16,
            &Edge {
                kind: EdgeKind::Vertical,
                x: 8,
                y: 0,
                length: 16,
                bs: &[3],
            },
            &t,
        );

        let mut h = horizontal_in.clone();
        filter_luma_edge(
            &mut h,
            16,
            &Edge {
                kind: EdgeKind::Horizontal,
                x: 0,
                y: 8,
                length: 16,
                bs: &[3],
            },
            &t,
        );

        for y in 0..16 {
            for x in 0..16 {
                assert_eq!(v[y * 16 + x], h[x * 16 + y], "mismatch at ({x},{y})");
            }
        }
    }

    /// The strong filter adjusts three samples either side; the normal filter
    /// at most two. Confirms `bs == 4` actually selects a different path.
    #[test]
    fn strong_filter_reaches_further_than_the_normal_one() {
        let t = Thresholds::new(45, 0, 0);

        let mut normal = step_plane(100, 110);
        filter_luma_edge(
            &mut normal,
            16,
            &Edge {
                kind: EdgeKind::Vertical,
                x: 8,
                y: 0,
                length: 16,
                bs: &[3],
            },
            &t,
        );

        let mut strong = step_plane(100, 110);
        filter_luma_edge(
            &mut strong,
            16,
            &Edge {
                kind: EdgeKind::Vertical,
                x: 8,
                y: 0,
                length: 16,
                bs: &[4],
            },
            &t,
        );

        // p2 is the third sample left of the edge, at x == 5.
        assert_eq!(normal[5], 100, "normal filter must not touch p2");
        assert_ne!(strong[5], 100, "strong filter must touch p2");
    }

    /// Chroma only ever moves the samples immediately either side.
    #[test]
    fn chroma_touches_only_the_nearest_samples() {
        let mut plane = step_plane(100, 110);
        let t = Thresholds::new(45, 0, 0);
        filter_chroma_edge(
            &mut plane,
            16,
            &Edge {
                kind: EdgeKind::Vertical,
                x: 8,
                y: 0,
                length: 8,
                bs: &[4],
            },
            &t,
        );

        for y in 0..8 {
            assert_eq!(plane[y * 16 + 6], 100, "p1 must be untouched");
            assert_ne!(plane[y * 16 + 7], 100, "p0 must be filtered");
            assert_ne!(plane[y * 16 + 8], 110, "q0 must be filtered");
            assert_eq!(plane[y * 16 + 9], 110, "q1 must be untouched");
        }
    }

    /// Per-group boundary strengths must be applied to the right lines: the
    /// spec derives one strength per four samples along the edge.
    #[test]
    fn per_group_strengths_apply_to_their_own_lines() {
        let mut plane = step_plane(100, 108);
        let t = Thresholds::new(40, 0, 0);
        // Filter the first and third groups of four lines only.
        filter_luma_edge(
            &mut plane,
            16,
            &Edge {
                kind: EdgeKind::Vertical,
                x: 8,
                y: 0,
                length: 16,
                bs: &[2, 0, 2, 0],
            },
            &t,
        );

        for y in 0..4 {
            assert_ne!(plane[y * 16 + 7], 100, "group 0 should be filtered");
        }
        for y in 4..8 {
            assert_eq!(plane[y * 16 + 7], 100, "group 1 should be untouched");
        }
        for y in 8..12 {
            assert_ne!(plane[y * 16 + 7], 100, "group 2 should be filtered");
        }
        for y in 12..16 {
            assert_eq!(plane[y * 16 + 7], 100, "group 3 should be untouched");
        }
    }

    /// A zero alpha disables the filter, which is how low-QP streams opt out.
    #[test]
    fn low_qp_disables_filtering() {
        let mut plane = step_plane(100, 104);
        let before = plane.clone();
        let t = Thresholds::new(10, 0, 0);
        assert_eq!(t.alpha, 0);
        filter_luma_edge(
            &mut plane,
            16,
            &Edge {
                kind: EdgeKind::Vertical,
                x: 8,
                y: 0,
                length: 16,
                bs: &[4],
            },
            &t,
        );
        assert_eq!(plane, before);
    }

    #[test]
    fn turning_blocks_swaps_lines_and_columns() {
        const STRIDE: usize = 9;
        let plane: Vec<u8> = (0..STRIDE * 16 + 2).map(|i| i as u8).collect();
        let columns = read_8_columns(&plane, STRIDE, 1);
        for (k, column) in columns.iter().enumerate() {
            let want: Row = std::array::from_fn(|i| plane[1 + i * STRIDE + k]);
            assert_eq!(*column, want, "column {k}");
        }
        let mut copy = vec![0; plane.len()];
        write_8_columns(&mut copy, STRIDE, 1, &columns);
        for (at, &sample) in copy.iter().enumerate() {
            let inside = at >= 1 && (at - 1) % STRIDE < 8 && (at - 1) / STRIDE < 16;
            assert_eq!(sample, if inside { plane[at] } else { 0 }, "sample {at}");
        }

        let lines = read_4x8(&plane, STRIDE, 2);
        let columns = turn_4x4_twice(lines.map(|line| [line, !line]));
        for (k, column) in columns.into_iter().enumerate() {
            let want: [u8; 8] = std::array::from_fn(|i| plane[2 + i * STRIDE + k]);
            assert_eq!(column[0].to_le_bytes(), want, "column {k}");
            assert_eq!(column[1], !column[0], "column {k} of the other half");
        }
        assert_eq!(turn_4x4_twice(columns).map(|pair| pair[0]), lines);
        let mut copy = vec![0; plane.len()];
        write_4x8(&mut copy, STRIDE, 2, lines);
        for (at, &sample) in copy.iter().enumerate() {
            let inside = at >= 2 && (at - 2) % STRIDE < 4 && (at - 2) / STRIDE < 8;
            assert_eq!(sample, if inside { plane[at] } else { 0 }, "sample {at}");
        }
    }

    /// Filtering a whole edge at once must give what filtering it line by
    /// line gives, for both planes, both directions and every strength.
    ///
    /// Samples are noise around a level, so that some lines pass each
    /// threshold and some do not. An edge written with sixteen (or eight)
    /// strengths, one per line, takes the line-by-line path.
    #[test]
    fn whole_edges_match_line_by_line_filtering() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 33) as u32
        };
        const STRIDE: usize = 24;
        let mut changed = [[0u32; 2]; 2];
        for round in 0..20_000 {
            let spread = 1 + next() % 40;
            let level = next() % 256;
            let mut plane = [0u8; STRIDE * 24];
            for sample in &mut plane {
                *sample = (level + next() % spread).saturating_sub(spread / 2).min(255) as u8;
            }
            // Strength 4 applies to a whole edge or not at all.
            let strong = next() % 4 == 0;
            let bs: [u8; 4] = std::array::from_fn(|_| if strong { 4 } else { (next() % 4) as u8 });
            let t = Thresholds::new((next() % 52) as i32, 0, (next() % 13) as i32 - 6);
            let kind = [EdgeKind::Vertical, EdgeKind::Horizontal][round % 2];
            let per_line: Vec<u8> = bs.iter().flat_map(|&strength| [strength; 4]).collect();
            let edge = Edge { kind, x: 4, y: 4, length: 16, bs: &bs };
            let mut together = plane;
            filter_luma_edge(&mut together, STRIDE, &edge, &t);
            let mut apart = plane;
            filter_luma_edge(&mut apart, STRIDE, &Edge { bs: &per_line, ..edge }, &t);
            assert_eq!(together, apart, "round {round} luma {kind:?} bs {bs:?} {t:?}");
            changed[0][usize::from(strong)] += u32::from(apart != plane);

            // The second plane is another picture with other thresholds.
            let mut second = plane;
            second.reverse();
            let t2 = Thresholds::new((next() % 52) as i32, 0, 0);
            let edge = Edge { length: 8, ..edge };
            let mut together = [plane, second];
            let [a, b] = &mut together;
            filter_chroma_edges([a, b], STRIDE, &edge, [&t, &t2]);
            let mut apart = [plane, second];
            let [a, b] = &mut apart;
            let per_line: Vec<u8> = bs.iter().flat_map(|&strength| [strength; 2]).collect();
            filter_chroma_edges([a, b], STRIDE, &Edge { bs: &per_line, ..edge }, [&t, &t2]);
            assert_eq!(together, apart, "round {round} chroma {kind:?} bs {bs:?} {t:?} {t2:?}");
            changed[1][usize::from(strong)] += u32::from(apart != [plane, second]);
        }
        // The comparison means nothing if the filters rarely ran.
        assert!(
            changed.iter().all(|[normal, strong]| *normal > 4_000 && *strong > 1_500),
            "filtered {changed:?} of 20000"
        );
    }
}
