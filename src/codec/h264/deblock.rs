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
    /// Index into [`TC0`], already clipped. Retained because `tC0` depends on
    /// boundary strength, which varies per four-sample group along the edge.
    index_a: usize,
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
        Thresholds {
            alpha: ALPHA[index_a] as i32,
            beta: BETA[index_b] as i32,
            index_a,
        }
    }

    /// `tC0` for a given boundary strength. Only defined for `bs` 1..=3.
    #[inline]
    fn tc0(&self, bs: u8) -> i32 {
        debug_assert!((1..=3).contains(&bs));
        TC0[self.index_a][bs as usize - 1] as i32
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

/// All ones where `condition` holds, for selecting without branching.
#[inline(always)]
fn mask(condition: bool) -> i16 {
    -i16::from(condition)
}

/// Filters `N` luma lines at once with strengths below 4, spec 8.7.2.3.
///
/// `s` holds the samples `p2 p1 p0 q0 q1 q2`, each as one row with a sample
/// per line. `tc0` is per line, negative where the line is not filtered.
/// Returns whether any line changed. The arithmetic is that of
/// [`filter_luma_window`], with every choice made by a mask so that all lines
/// take the same path.
#[inline(always)]
fn normal_luma_lines<const N: usize>(s: &mut [[u8; N]; 6], tc0: &[i16; N], t: &Thresholds) -> bool {
    let (alpha, beta) = (t.alpha as i16, t.beta as i16);
    let mut on = [0i16; N];
    let mut any = 0i16;
    for i in 0..N {
        let [_, p1, p0, q0, q1, _] = s.each_ref().map(|row| i16::from(row[i]));
        on[i] = mask((p0 - q0).abs() < alpha)
            & mask((p1 - p0).abs() < beta)
            & mask((q1 - q0).abs() < beta)
            & mask(tc0[i] >= 0);
        any |= on[i];
    }
    if any == 0 {
        return false;
    }
    let [p2, p1, p0, q0, q1, q2] = s;
    for i in 0..N {
        let (a2, a1, a0) = (i16::from(p2[i]), i16::from(p1[i]), i16::from(p0[i]));
        let (b0, b1, b2) = (i16::from(q0[i]), i16::from(q1[i]), i16::from(q2[i]));
        // Where the line is not filtered, `tc0` and `tc` become zero, which
        // turns every step below into "no change".
        let near_p = mask((a2 - a0).abs() < beta) & on[i];
        let near_q = mask((b2 - b0).abs() < beta) & on[i];
        let limit = tc0[i] & on[i];
        // A mask is -1 where it holds, so subtracting it adds one.
        let tc = limit - near_p - near_q;
        let delta = (((b0 - a0) * 4 + (a1 - b1) + 4) >> 3).max(-tc).min(tc);
        let middle = (a0 + b0 + 1) >> 1;
        let dp = ((a2 + middle - 2 * a1) >> 1).max(-limit).min(limit) & near_p;
        let dq = ((b2 + middle - 2 * b1) >> 1).max(-limit).min(limit) & near_q;
        p0[i] = (a0 + delta).clamp(0, 255) as u8;
        q0[i] = (b0 - delta).clamp(0, 255) as u8;
        p1[i] = (a1 + dp).clamp(0, 255) as u8;
        q1[i] = (b1 + dq).clamp(0, 255) as u8;
    }
    true
}

/// Filters eight Cb lines and then eight Cr lines at once with strengths
/// below 4, spec 8.7.2.3. As [`normal_luma_lines`], with only `p1 p0 q0 q1`.
///
/// Both planes go together because sixteen lines fill the vector registers
/// and eight do not. Their thresholds can differ, so those are per line too.
#[inline(always)]
fn normal_chroma_lines(s: &mut [[u8; 16]; 4], tc0: &[i16; 16], t: [&Thresholds; 2]) -> bool {
    let per_line = |values: [i32; 2]| -> [i16; 16] {
        std::array::from_fn(|i| values[i / 8] as i16)
    };
    let alpha = per_line(t.map(|t| t.alpha));
    let beta = per_line(t.map(|t| t.beta));
    let mut on = [0i16; 16];
    let mut any = 0i16;
    let [p1, p0, q0, q1] = s;
    for i in 0..16 {
        let (a1, a0) = (i16::from(p1[i]), i16::from(p0[i]));
        let (b0, b1) = (i16::from(q0[i]), i16::from(q1[i]));
        on[i] = mask((a0 - b0).abs() < alpha[i])
            & mask((a1 - a0).abs() < beta[i])
            & mask((b1 - b0).abs() < beta[i])
            & mask(tc0[i] >= 0);
        any |= on[i];
    }
    if any == 0 {
        return false;
    }
    for i in 0..16 {
        let (a1, a0) = (i16::from(p1[i]), i16::from(p0[i]));
        let (b0, b1) = (i16::from(q0[i]), i16::from(q1[i]));
        // Chroma always gets the +1 that luma earns conditionally.
        let tc = (tc0[i] + 1) & on[i];
        let delta = (((b0 - a0) * 4 + (a1 - b1) + 4) >> 3).max(-tc).min(tc);
        p0[i] = (a0 + delta).clamp(0, 255) as u8;
        q0[i] = (b0 - delta).clamp(0, 255) as u8;
    }
    true
}

/// The `tC0` of each of `N` lines, `N / 4` lines per strength; -1 where the
/// strength is 0.
#[inline(always)]
fn tc0_lines<const N: usize>(bs: [u8; 4], t: &Thresholds) -> [i16; N] {
    let groups = bs.map(|strength| match strength {
        0 => -1,
        _ => t.tc0(strength) as i16,
    });
    std::array::from_fn(|i| groups[i * 4 / N])
}

/// Swaps the high half of every `2 * bits` wide field of `a` with the low half
/// of the same field of `b`: one step of turning a block of samples on its
/// side with whole registers. `low` marks the low halves.
#[inline(always)]
fn exchange(a: &mut u64, b: &mut u64, bits: u32, low: u64) {
    let t = (*a >> bits ^ *b) & low;
    *b ^= t;
    *a ^= t << bits;
}

const LOW_BYTES: u64 = 0x00ff_00ff_00ff_00ff;
const LOW_PAIRS: u64 = 0x0000_ffff_0000_ffff;
const LOW_WORDS: u64 = 0x0000_0000_ffff_ffff;

/// Turns eight lines of eight samples into eight columns, or back. The first
/// sample is the lowest byte.
#[inline(always)]
fn turn_8x8(mut r: [u64; 8]) -> [u64; 8] {
    let [a, b, c, d, e, f, g, h] = &mut r;
    for (x, y) in [(&mut *a, &mut *e), (&mut *b, &mut *f), (&mut *c, &mut *g), (&mut *d, &mut *h)] {
        exchange(x, y, 32, LOW_WORDS);
    }
    for (x, y) in [(&mut *a, &mut *c), (&mut *b, &mut *d), (&mut *e, &mut *g), (&mut *f, &mut *h)] {
        exchange(x, y, 16, LOW_PAIRS);
    }
    for (x, y) in [(a, b), (c, d), (e, f), (g, h)] {
        exchange(x, y, 8, LOW_BYTES);
    }
    r
}

/// Turns two stacked blocks of four lines of four samples at once, or back.
/// Entry `i` holds line `i` of the first block in its low half and of the
/// second in its high half.
#[inline(always)]
fn turn_4x4_twice(mut r: [u64; 4]) -> [u64; 4] {
    let [a, b, c, d] = &mut r;
    exchange(a, c, 16, LOW_PAIRS);
    exchange(b, d, 16, LOW_PAIRS);
    exchange(a, b, 8, LOW_BYTES);
    exchange(c, d, 8, LOW_BYTES);
    r
}

/// Reads eight lines of four samples from `first` on. Entry `k` of the result
/// holds sample `k` of every line, the first line in the lowest byte.
#[inline(always)]
fn read_4_columns(plane: &[u8], stride: usize, first: usize) -> [u64; 4] {
    let area = &plane[first..first + 7 * stride + 4];
    let line = |i: usize| -> u64 {
        let samples = area[i * stride..].first_chunk::<4>().expect("the area holds eight lines");
        u64::from(u32::from_le_bytes(*samples))
    };
    turn_4x4_twice(std::array::from_fn(|i| line(i) | line(i + 4) << 32))
}

/// Writes back what [`read_4_columns`] read.
#[inline(always)]
fn write_4_columns(plane: &mut [u8], stride: usize, first: usize, columns: [u64; 4]) {
    let area = &mut plane[first..first + 7 * stride + 4];
    for (i, lines) in turn_4x4_twice(columns).into_iter().enumerate() {
        area[i * stride..][..4].copy_from_slice(&(lines as u32).to_le_bytes());
        area[(i + 4) * stride..][..4].copy_from_slice(&((lines >> 32) as u32).to_le_bytes());
    }
}

/// Eight samples of `row` from `at` on, as one number.
#[inline(always)]
fn eight(row: &[u8; 16], at: usize) -> u64 {
    u64::from_le_bytes(*row[at..].first_chunk().expect("eight samples from 0 or 8"))
}

/// The strengths of an edge whose lines can all be filtered together: a full
/// macroblock edge of `length` lines in four groups, none of them strong.
#[inline(always)]
fn together(edge: &Edge<'_>, length: usize) -> Option<[u8; 4]> {
    let bs: [u8; 4] = edge.bs.try_into().ok()?;
    (edge.length == length && bs.iter().all(|&strength| strength < 4)).then_some(bs)
}

/// Filter a luma edge. Spec 8.7.2.3 and 8.7.2.4.
pub fn filter_luma_edge(plane: &mut [u8], stride: usize, edge: &Edge<'_>, t: &Thresholds) {
    let q0 = edge.y * stride + edge.x;
    let mut s = [[0u8; 16]; 6];
    match (edge.kind, together(edge, 16)) {
        (EdgeKind::Vertical, Some(bs)) => {
            for at in [0, 8] {
                let area = &plane[q0 - 4 + at * stride..][..7 * stride + 8];
                let columns = turn_8x8(std::array::from_fn(|i| {
                    let line = area[i * stride..].first_chunk().expect("the area holds eight lines");
                    u64::from_le_bytes(*line)
                }));
                // The outermost columns, `p3` and `q3`, play no part.
                for (row, column) in s.iter_mut().zip(&columns[1..]) {
                    row[at..at + 8].copy_from_slice(&column.to_le_bytes());
                }
            }
            if normal_luma_lines(&mut s, &tc0_lines(bs, t), t) {
                // `p2` and `q2` never change.
                for at in [0, 8] {
                    let columns = std::array::from_fn(|k| eight(&s[1 + k], at));
                    write_4_columns(plane, stride, q0 - 2 + at * stride, columns);
                }
            }
        }
        (EdgeKind::Horizontal, Some(bs)) => {
            let p2 = q0 - 3 * stride;
            for (r, row) in s.iter_mut().enumerate() {
                row.copy_from_slice(&plane[p2 + r * stride..][..16]);
            }
            if normal_luma_lines(&mut s, &tc0_lines(bs, t), t) {
                // The outermost samples never change.
                for r in 1..5 {
                    plane[p2 + r * stride..][..16].copy_from_slice(&s[r]);
                }
            }
        }
        (EdgeKind::Vertical, None) => {
            filter_vertical_edge(plane, stride, edge, t, filter_luma_window)
        }
        (EdgeKind::Horizontal, None) => {
            filter_horizontal_edge(plane, stride, edge, t, filter_luma_window)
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
    let Some(bs) = together(edge, 8) else {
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
    let mut tc0 = [0i16; 16];
    tc0[..8].copy_from_slice(&tc0_lines::<8>(bs, t[0]));
    tc0[8..].copy_from_slice(&tc0_lines::<8>(bs, t[1]));
    let mut s = [[0u8; 16]; 4];
    match edge.kind {
        EdgeKind::Vertical => {
            for (plane, at) in planes.iter().zip([0, 8]) {
                let columns = read_4_columns(plane, stride, q0 - 2);
                for (row, column) in s.iter_mut().zip(&columns) {
                    row[at..at + 8].copy_from_slice(&column.to_le_bytes());
                }
            }
            if normal_chroma_lines(&mut s, &tc0, t) {
                for (plane, at) in planes.into_iter().zip([0, 8]) {
                    let columns = std::array::from_fn(|k| eight(&s[k], at));
                    write_4_columns(plane, stride, q0 - 2, columns);
                }
            }
        }
        EdgeKind::Horizontal => {
            let p1 = q0 - 2 * stride;
            for (which, plane) in planes.iter().enumerate() {
                for (r, row) in s.iter_mut().enumerate() {
                    row[which * 8..][..8].copy_from_slice(&plane[p1 + r * stride..][..8]);
                }
            }
            if normal_chroma_lines(&mut s, &tc0, t) {
                for (which, plane) in planes.into_iter().enumerate() {
                    for r in 1..3 {
                        plane[p1 + r * stride..][..8].copy_from_slice(&s[r][which * 8..][..8]);
                    }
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
        let lines: [u64; 8] =
            std::array::from_fn(|i| u64::from_le_bytes(std::array::from_fn(|k| (i * 8 + k) as u8)));
        for (k, column) in turn_8x8(lines).into_iter().enumerate() {
            let want: [u8; 8] = std::array::from_fn(|i| (i * 8 + k) as u8);
            assert_eq!(column.to_le_bytes(), want, "column {k}");
        }
        assert_eq!(turn_8x8(turn_8x8(lines)), lines);

        let plane: Vec<u8> = (0..80).collect();
        let columns = read_4_columns(&plane, 9, 2);
        for (k, column) in columns.into_iter().enumerate() {
            let want: [u8; 8] = std::array::from_fn(|i| (2 + i * 9 + k) as u8);
            assert_eq!(column.to_le_bytes(), want, "column {k}");
        }
        let mut copy = vec![0; 80];
        write_4_columns(&mut copy, 9, 2, columns);
        for (at, &sample) in copy.iter().enumerate() {
            let inside = at >= 2 && (at - 2) % 9 < 4 && (at - 2) / 9 < 8;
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
        let mut changed = [0u32; 2];
        for round in 0..20_000 {
            let spread = 1 + next() % 40;
            let level = next() % 256;
            let mut plane = [0u8; STRIDE * 24];
            for sample in &mut plane {
                *sample = (level + next() % spread).saturating_sub(spread / 2).min(255) as u8;
            }
            let bs: [u8; 4] = std::array::from_fn(|_| (next() % 4) as u8);
            let t = Thresholds::new((next() % 52) as i32, 0, (next() % 13) as i32 - 6);
            let kind = [EdgeKind::Vertical, EdgeKind::Horizontal][round % 2];
            let per_line: Vec<u8> = bs.iter().flat_map(|&strength| [strength; 4]).collect();
            let edge = Edge { kind, x: 4, y: 4, length: 16, bs: &bs };
            let mut together = plane;
            filter_luma_edge(&mut together, STRIDE, &edge, &t);
            let mut apart = plane;
            filter_luma_edge(&mut apart, STRIDE, &Edge { bs: &per_line, ..edge }, &t);
            assert_eq!(together, apart, "round {round} luma {kind:?} bs {bs:?} {t:?}");
            changed[0] += u32::from(apart != plane);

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
            changed[1] += u32::from(apart != [plane, second]);
        }
        // The comparison means nothing if the filters rarely ran.
        assert!(changed.iter().all(|&n| n > 5_000), "filtered {changed:?} of 20000");
    }
}
