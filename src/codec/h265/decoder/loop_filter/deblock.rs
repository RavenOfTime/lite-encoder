//! The deblocking filter: edge filtering (8.7.2.5).
//!
//! Sixteen luma lines, or eight lines of each chroma plane, are filtered at a
//! time across an edge, in 16-bit arithmetic. The decisions of 8.7.2.5.3 are
//! made for each group of four lines. What they come to is written down as a
//! limit for each line, `tC` or 0. With a limit of 0 nothing can change, so
//! all lines go through the same steps, which the compiler turns into vector
//! instructions.
//!
//! No two edges of one direction touch the same samples, so their order does
//! not matter. The tests hold the clauses as they are written, and compare.

use super::super::filter_map::{CtbFilter, FilterMap};
use super::super::intra::riffle;

/// `BitDepthY` and `BitDepthC`: 8 is all that is decoded so far.
const BIT_DEPTH: u32 = 8;

/// The largest sample.
const MAX: i16 = (1 << BIT_DEPTH) - 1;

/// `β′` by `Q` (table 8-12).
const BETA: [u8; 52] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 6, 7, 8, //
    9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, //
    38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 64,
];

/// `tC′` by `Q` (table 8-12).
const TC: [u8; 54] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, //
    1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, //
    5, 5, 6, 6, 7, 8, 9, 10, 11, 13, 14, 16, 18, 20, 22, 24,
];

/// `QpC` by `qPi` from 30 to 43 (table 8-10).
const QP_C: [u8; 14] = [29, 30, 31, 32, 33, 33, 34, 34, 35, 35, 36, 36, 37, 37];

/// The lines filtered together. In the luma plane they are one stretch of an
/// edge. In the chroma planes the first half are Cb and the others Cr, both
/// over the same stretch.
const LINES: usize = 16;

/// Samples across an edge: `p3`, `p2`, `p1`, `p0`, `q0`, `q1`, `q2`, `q3` of
/// every line.
type Across = [[u8; LINES]; 8];

/// A limit for each line, in the groups of four that share it.
type Limits = [[i16; 4]; LINES / 4];

/// `β` (8-348, 8-349).
fn beta(qp_l: i32, ctb: &CtbFilter) -> i16 {
    let q = (qp_l + i32::from(ctb.beta_offset)).clamp(0, 51);
    i16::from(BETA[q as usize]) << (BIT_DEPTH - 8)
}

/// `tC` of a luma edge (8-350, 8-351), or of a chroma edge (8-383, 8-384)
/// with `QpC` for `qp`. 0 where there is no edge.
fn t_c(qp: i32, bs: u8, ctb: &CtbFilter) -> i16 {
    if bs == 0 {
        return 0;
    }
    let q = (qp + 2 * (i32::from(bs) - 1) + i32::from(ctb.tc_offset)).clamp(0, 53);
    i16::from(TC[q as usize]) << (BIT_DEPTH - 8)
}

/// `QpC` in a 4:2:0 picture (table 8-10).
fn qp_c(qp_i: i32) -> i32 {
    match qp_i {
        ..30 => qp_i,
        30..=43 => i32::from(QP_C[qp_i as usize - 30]),
        _ => qp_i - 6,
    }
}

/// A stretch of 16 luma samples along an edge: the 8x8 luma blocks on both
/// sides of each half, as places in [`FilterMap::qp_y`], and the coding tree
/// block of the `q` side.
struct Stretch<'a> {
    map: &'a FilterMap,
    p: [usize; 2],
    q: [usize; 2],
    ctb: &'a CtbFilter,
}

impl<'a> Stretch<'a> {
    /// The stretch from `(x, y)` on, in luma samples. If the picture ends
    /// after half of it, the other half gets the same blocks.
    fn new(map: &'a FilterMap, (x, y): (usize, usize), vertical: bool) -> Stretch<'a> {
        let ctb_columns = map.width.div_ceil(1 << map.log2_ctb);
        let first = (y / 8) * map.block_stride + x / 8;
        let (across, along, whole) = if vertical {
            (1, map.block_stride, y + LINES <= map.height)
        } else {
            (map.block_stride, 1, x + LINES <= map.width)
        };
        let q = [first, first + if whole { along } else { 0 }];
        Stretch {
            map,
            p: q.map(|block| block - across),
            q,
            ctb: &map.ctbs[(y >> map.log2_ctb) * ctb_columns + (x >> map.log2_ctb)],
        }
    }

    /// `(QpQ + QpP + 1) >> 1` for each half (8-347).
    fn qp_l(&self) -> [i32; 2] {
        let qp = |block: usize| i32::from(self.map.qp_y[block]);
        let qp_l = |half: usize| (qp(self.q[half]) + qp(self.p[half]) + 1) >> 1;
        [qp_l(0), qp_l(1)]
    }

    /// Filters the luma samples `s`. `bs` is for each group of four lines.
    /// Returns whether anything may have changed.
    #[inline(always)]
    fn filter_luma<const KEEP: bool>(&self, bs: [u8; 4], s: &mut Across) -> bool {
        let qp_l = self.qp_l();
        let beta = |half: usize| [beta(qp_l[half], self.ctb); 4];
        let tc = |group: usize| [t_c(qp_l[group / 2], bs[group], self.ctb); 4];
        let before = if KEEP { *s } else { [[0; LINES]; 8] };
        let changed = filter_luma_lines(s, &[beta(0), beta(0), beta(1), beta(1)], &[tc(0), tc(1), tc(2), tc(3)]);
        if KEEP {
            self.put_back([0, 0, 1, 1], &before, s);
        }
        changed
    }

    /// Filters the chroma samples `s`: eight lines of Cb and eight of Cr.
    /// `bs` is for each half of the stretch.
    #[inline(always)]
    fn filter_chroma<const KEEP: bool>(&self, bs: [u8; 2], s: &mut Across) {
        let qp_l = self.qp_l();
        let tc = |group: usize| {
            let offset = i32::from(self.map.chroma_qp_offset[group / 2]);
            [t_c(qp_c(qp_l[group % 2] + offset), bs[group % 2], self.ctb); 4]
        };
        let before = if KEEP { *s } else { [[0; LINES]; 8] };
        filter_chroma_lines(s, &[tc(0), tc(1), tc(2), tc(3)]);
        if KEEP {
            self.put_back([0, 1, 0, 1], &before, s);
        }
    }

    /// Puts back what was there before in blocks that must stay as they are:
    /// `nDp` and `nDq` set to 0 at the end of 8.7.2.5.7, and the same for
    /// chroma in 8.7.2.5.8. `halves` is the half each group of lines is in.
    fn put_back(&self, halves: [usize; 4], before: &Across, s: &mut Across) {
        for (group, half) in halves.into_iter().enumerate() {
            for (block, distances) in [(self.p[half], 0..4), (self.q[half], 4..8)] {
                if self.map.keep[block] {
                    for i in distances {
                        let lines = group * 4..group * 4 + 4;
                        s[i][lines.clone()].copy_from_slice(&before[i][lines]);
                    }
                }
            }
        }
    }
}

/// All ones where `condition` holds, for choosing without a branch.
#[inline(always)]
fn mask(condition: bool) -> i16 {
    -i16::from(condition)
}

/// For every line, the sum of the values of the first and the last line in its
/// group of four.
#[inline(always)]
fn ends(values: &[i16; LINES]) -> [i16; LINES] {
    let mut sums = [0; LINES];
    for group in 0..LINES / 4 {
        for line in 0..4 {
            sums[4 * group + line] = values[4 * group] + values[4 * group + 3];
        }
    }
    sums
}

/// The decisions for luma edges (8.7.2.5.3, 8.7.2.5.6) and the filtering
/// (8.7.2.5.4). `beta` and `tc` are for each group of four lines. Returns
/// whether anything may have changed.
#[inline(always)]
fn filter_luma_lines(s: &mut Across, beta: &Limits, tc: &Limits) -> bool {
    let (beta, tc) = (beta.as_flattened(), tc.as_flattened());
    // `dp` and `dq` of each line, and whether it is smooth enough for the
    // strong filter: `dSam0` and `dSam3`. Only the first and the last line of
    // a group count.
    let mut bend = [[0i16; LINES]; 2];
    let mut smooth = [0i16; LINES];
    for i in 0..LINES {
        let [p3, p2, p1, p0] = [s[0][i], s[1][i], s[2][i], s[3][i]].map(i16::from);
        let [q0, q1, q2, q3] = [s[4][i], s[5][i], s[6][i], s[7][i]].map(i16::from);
        let dp = (p2 - 2 * p1 + p0).abs();
        let dq = (q2 - 2 * q1 + q0).abs();
        let flat = (p3 - p0).abs() + (q0 - q3).abs();
        let step = (p0 - q0).abs();
        (bend[0][i], bend[1][i]) = (dp, dq);
        smooth[i] = mask(2 * (dp + dq) < beta[i] >> 2)
            & mask(flat < beta[i] >> 3)
            & mask(step < (5 * tc[i] + 1) >> 1);
    }
    let [dp, dq] = [ends(&bend[0]), ends(&bend[1])];
    let smooth = ends(&smooth);

    // The limits of the weak filter, for `p0` and `q0`, `p1`, and `q1`, and
    // that of the strong one.
    let mut weak = [[0; LINES]; 3];
    let mut strong = [0; LINES];
    let (mut any_weak, mut any_strong) = (0, 0);
    for i in 0..LINES {
        // `dE` is 2 where both ends are smooth.
        let tc = tc[i] & mask(dp[i] + dq[i] < beta[i]);
        let is_strong = mask(smooth[i] == -2);
        strong[i] = (2 * tc) & is_strong;
        weak[0][i] = tc & !is_strong;
        // `dEp` and `dEq`.
        let side = (beta[i] + (beta[i] >> 1)) >> 3;
        weak[1][i] = (weak[0][i] >> 1) & mask(dp[i] < side);
        weak[2][i] = (weak[0][i] >> 1) & mask(dq[i] < side);
        any_weak |= weak[0][i];
        any_strong |= strong[i];
    }
    if any_weak != 0 {
        filter_weak(s, &weak);
    }
    if any_strong != 0 {
        filter_strong(s, &strong);
    }
    (any_weak | any_strong) != 0
}

/// The weak filter (8-395 to 8-402).
#[inline(always)]
fn filter_weak(s: &mut Across, [tc, tc_p, tc_q]: &[[i16; LINES]; 3]) {
    let [_, p2, p1, p0, q0, q1, q2, _] = s;
    for i in 0..LINES {
        let [a2, a1, a0] = [p2[i], p1[i], p0[i]].map(i16::from);
        let [b0, b1, b2] = [q0[i], q1[i], q2[i]].map(i16::from);
        // At most 12 * MAX + 8 in size, which fits up to 11 bits.
        let delta = (9 * (b0 - a0) - 3 * (b1 - a1) + 8) >> 4;
        let on = mask(delta.abs() < tc[i] * 10);
        let delta = delta.max(-tc[i]).min(tc[i]) & on;
        let delta_p = (((a2 + a0 + 1) >> 1) - a1 + delta) >> 1;
        let delta_q = (((b2 + b0 + 1) >> 1) - b1 - delta) >> 1;
        p0[i] = (a0 + delta).clamp(0, MAX) as u8;
        q0[i] = (b0 - delta).clamp(0, MAX) as u8;
        p1[i] = (a1 + (delta_p.max(-tc_p[i]).min(tc_p[i]) & on)).clamp(0, MAX) as u8;
        q1[i] = (b1 + (delta_q.max(-tc_q[i]).min(tc_q[i]) & on)).clamp(0, MAX) as u8;
    }
}

/// The strong filter (8-389 to 8-394). `limits` is `2 * tC`.
#[inline(always)]
fn filter_strong(s: &mut Across, limits: &[i16; LINES]) {
    let [p3, p2, p1, p0, q0, q1, q2, q3] = s;
    for i in 0..LINES {
        let [a3, a2, a1, a0] = [p3[i], p2[i], p1[i], p0[i]].map(i16::from);
        let [b0, b1, b2, b3] = [q0[i], q1[i], q2[i], q3[i]].map(i16::from);
        // Between a mean of samples and a sample, so never out of range.
        let near = |sample: i16, mean: i16| mean.max(sample - limits[i]).min(sample + limits[i]) as u8;
        let middle = a0 + b0;
        p0[i] = near(a0, (a2 + 2 * a1 + 2 * middle + b1 + 4) >> 3);
        p1[i] = near(a1, (a2 + a1 + middle + 2) >> 2);
        p2[i] = near(a2, (2 * a3 + 3 * a2 + a1 + middle + 4) >> 3);
        q0[i] = near(b0, (a1 + 2 * middle + 2 * b1 + b2 + 4) >> 3);
        q1[i] = near(b1, (middle + b1 + b2 + 2) >> 2);
        q2[i] = near(b2, (middle + b1 + 3 * b2 + 2 * b3 + 4) >> 3);
    }
}

/// The filtering process for chroma samples (8.7.2.5.8).
#[inline(always)]
fn filter_chroma_lines(s: &mut Across, limits: &Limits) {
    let tc = limits.as_flattened();
    let [_, _, p1, p0, q0, q1, _, _] = s;
    for i in 0..LINES {
        let [a1, a0, b0, b1] = [p1[i], p0[i], q0[i], q1[i]].map(i16::from);
        let delta = (4 * (b0 - a0) + a1 - b1 + 4) >> 3;
        let delta = delta.max(-tc[i]).min(tc[i]);
        p0[i] = (a0 + delta).clamp(0, MAX) as u8;
        q0[i] = (b0 - delta).clamp(0, MAX) as u8;
    }
}

/// Turns sixteen lines of eight samples across a vertical edge on their side.
/// The four bits of the line start above the three bits of the sample, and
/// four riffles put them below.
#[inline(always)]
fn from_lines(lines: &[[u8; 8]; LINES]) -> Across {
    let samples = lines.as_flattened().first_chunk().expect("128 samples");
    let samples = riffle(&riffle(&riffle(&riffle(samples))));
    *samples.as_chunks().0.first_chunk().expect("eight rows")
}

/// The reverse of [`from_lines`]: three riffles more make seven.
#[inline(always)]
fn to_lines(s: &Across) -> [[u8; 8]; LINES] {
    let samples = s.as_flattened().first_chunk().expect("128 samples");
    let samples = riffle(&riffle(&riffle(samples)));
    *samples.as_chunks().0.first_chunk().expect("sixteen lines")
}

/// `N` lines of a plane from `y` on, `width` samples long, cut into pieces of
/// `W` samples from `skip` on. Lines beyond `height` are empty.
fn pieces<const N: usize, const W: usize>(
    plane: &mut [u8],
    stride: usize,
    (width, height): (usize, usize),
    y: usize,
    skip: usize,
) -> [&mut [[u8; W]]; N] {
    let count = height.saturating_sub(y);
    let mut lines = plane[y * stride..].chunks_mut(stride).take(count);
    std::array::from_fn(|_| match lines.next() {
        Some(line) => line[skip..width].as_chunks_mut().0,
        None => &mut [],
    })
}

/// The first two of `pieces`. If the plane ends after one, the rest is 0.
#[inline(always)]
fn two<const W: usize>(pieces: &[[u8; W]]) -> [[u8; W]; 2] {
    match pieces {
        [first, second, ..] => [*first, *second],
        [first] => [*first, [0; W]],
        [] => [[0; W]; 2],
    }
}

/// Writes `samples` to the first two of `pieces`, or as many as there are.
#[inline(always)]
fn put_two<const W: usize>(pieces: &mut [[u8; W]], samples: &[[u8; W]]) {
    match (pieces, samples) {
        ([first, second, ..], [a, b, ..]) => (*first, *second) = (*a, *b),
        ([first], [a, ..]) => *first = *a,
        _ => {}
    }
}

/// Filters the vertical edges over the 16 luma rows from `y` on, in all
/// planes (8.7.2.5.1). `KEEP` is whether any block of the picture must stay
/// as it is.
pub(super) fn vertical_edges<const KEEP: bool>(
    planes: &mut [Vec<u8>; 3],
    strides: [usize; 3],
    map: &FilterMap,
    y: usize,
) {
    let edges = map.width / 8;
    let bs: [&[u8]; 4] = std::array::from_fn(|group| {
        let row = y / 4 + group;
        if row < map.height / 4 { &map.vertical[row * map.vertical_stride..][..edges] } else { &[] }
    });
    let bs = |edge: usize| bs.map(|bs| bs.get(edge).copied().unwrap_or(0));

    // Each piece has four samples from both sides of an edge.
    let [luma, cb, cr] = planes;
    let size = (map.width, map.height);
    let mut lines: [&mut [[u8; 8]]; LINES] = pieces(luma, strides[0], size, y, 4);
    for edge in 1..edges {
        let bs = bs(edge);
        if bs == [0; 4] {
            continue;
        }
        let samples = std::array::from_fn(|i| lines[i].get(edge - 1).copied().unwrap_or_default());
        let mut s = from_lines(&samples);
        let stretch = Stretch::new(map, (edge * 8, y), true);
        if stretch.filter_luma::<KEEP>(bs, &mut s) {
            for (line, samples) in lines.iter_mut().zip(to_lines(&s)) {
                if let Some(line) = line.get_mut(edge - 1) {
                    *line = samples;
                }
            }
        }
    }

    // Chroma edges lie on a grid of 8 chroma samples, so on every second luma
    // edge, and are filtered only with `bS` 2.
    let size = (map.width / 2, map.height / 2);
    let mut lines: [[&mut [[u8; 8]]; LINES / 2]; 2] =
        [pieces(cb, strides[1], size, y / 2, 4), pieces(cr, strides[2], size, y / 2, 4)];
    for edge in (2..edges).step_by(2) {
        let bs = bs(edge);
        let bs = [bs[0], bs[2]].map(|bs| if bs == 2 { 2 } else { 0 });
        if bs == [0; 2] {
            continue;
        }
        let lines = lines.as_flattened_mut();
        let samples = std::array::from_fn(|i| lines[i].get(edge / 2 - 1).copied().unwrap_or_default());
        let mut s = from_lines(&samples);
        Stretch::new(map, (edge * 8, y), true).filter_chroma::<KEEP>(bs, &mut s);
        for (line, samples) in lines.iter_mut().zip(to_lines(&s)) {
            if let Some(line) = line.get_mut(edge / 2 - 1) {
                *line = samples;
            }
        }
    }
}

/// Filters the horizontal edges at luma row `y`, a multiple of 8, in all
/// planes (8.7.2.5.2).
pub(super) fn horizontal_edges<const KEEP: bool>(
    planes: &mut [Vec<u8>; 3],
    strides: [usize; 3],
    map: &FilterMap,
    y: usize,
) {
    let bs = &map.horizontal[y / 8 * map.horizontal_stride..][..map.width / 4];
    let [luma, cb, cr] = planes;
    let mut rows: [&mut [[u8; 8]]; 8] = pieces(luma, strides[0], (map.width, map.height), y - 4, 0);
    for (i, bs) in bs.chunks(4).enumerate() {
        let bs: [u8; 4] = std::array::from_fn(|group| bs.get(group).copied().unwrap_or(0));
        if bs == [0; 4] {
            continue;
        }
        let mut s: Across = [[0; LINES]; 8];
        for (s, row) in s.iter_mut().zip(&rows) {
            s.as_chunks_mut().0.copy_from_slice(&two(&row[2 * i..]));
        }
        if Stretch::new(map, (i * 16, y), false).filter_luma::<KEEP>(bs, &mut s) {
            for (s, row) in s.iter().zip(&mut rows).take(7).skip(1) {
                put_two(&mut row[2 * i..], s.as_chunks().0);
            }
        }
    }

    if !y.is_multiple_of(16) {
        return;
    }
    let size = (map.width / 2, map.height / 2);
    let mut rows: [[&mut [[u8; 4]]; 4]; 2] =
        [pieces(cb, strides[1], size, y / 2 - 2, 0), pieces(cr, strides[2], size, y / 2 - 2, 0)];
    for (i, bs) in bs.chunks(4).enumerate() {
        let bs = [0, 2].map(|group| if bs.get(group) == Some(&2) { 2 } else { 0 });
        if bs == [0; 2] {
            continue;
        }
        let mut s: Across = [[0; LINES]; 8];
        for (plane, rows) in rows.iter().enumerate() {
            for (s, row) in s[2..6].iter_mut().zip(rows) {
                s[plane * 8..][..8].as_chunks_mut().0.copy_from_slice(&two(&row[2 * i..]));
            }
        }
        Stretch::new(map, (i * 16, y), false).filter_chroma::<KEEP>(bs, &mut s);
        for (plane, rows) in rows.iter_mut().enumerate() {
            for (s, row) in s[3..5].iter().zip(&mut rows[1..3]) {
                put_two(&mut row[2 * i..], s[plane * 8..].as_chunks().0);
            }
        }
    }
}

/// Edge filtering as the clauses have it.
#[cfg(test)]
pub(super) mod plain {
    use super::*;

    /// Table 8-12 for `Q` from 16 on.
    const BETA_PRIME: [i32; 36] = [
        6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44,
        46, 48, 50, 52, 54, 56, 58, 60, 62, 64,
    ];
    /// The `Q` from which on `tC′` is 1, 2 and so on.
    const TC_PRIME_FROM: [(i32, i32); 18] = [
        (18, 1), (27, 2), (31, 3), (35, 4), (38, 5), (40, 6), (42, 7), (43, 8), (44, 9), (45, 10), (46, 11),
        (47, 13), (48, 14), (49, 16), (50, 18), (51, 20), (52, 22), (53, 24),
    ];

    pub fn beta_prime(q: i32) -> i32 {
        if q < 16 { 0 } else { BETA_PRIME[q as usize - 16] }
    }

    pub fn tc_prime(q: i32) -> i32 {
        TC_PRIME_FROM.iter().rev().find(|(from, _)| q >= *from).map_or(0, |(_, tc)| *tc)
    }

    /// The samples on a line across an edge, by their place in the plane:
    /// `p(i)` and `q(i)`.
    struct Line<'a> {
        plane: &'a mut [u8],
        q0: usize,
        across: usize,
    }

    impl Line<'_> {
        fn p(&self, i: usize) -> i32 {
            i32::from(self.plane[self.q0 - (i + 1) * self.across])
        }
        fn q(&self, i: usize) -> i32 {
            i32::from(self.plane[self.q0 + i * self.across])
        }
        fn set_p(&mut self, i: usize, value: i32) {
            self.plane[self.q0 - (i + 1) * self.across] = u8::try_from(value).expect("a sample");
        }
        fn set_q(&mut self, i: usize, value: i32) {
            self.plane[self.q0 + i * self.across] = u8::try_from(value).expect("a sample");
        }
    }

    fn clip3(low: i32, high: i32, x: i32) -> i32 {
        x.clamp(low, high)
    }

    fn clip1(x: i32) -> i32 {
        clip3(0, 255, x)
    }

    /// 8.7.2.5.7. `keep` is whether `nDp` and `nDq` are set to 0 at the end.
    fn luma_sample(line: &mut Line, d_e: i32, d_ep: bool, d_eq: bool, tc: i32, keep: [bool; 2]) {
        let [p0, p1, p2, p3] = [0, 1, 2, 3].map(|i| line.p(i));
        let [q0, q1, q2, q3] = [0, 1, 2, 3].map(|i| line.q(i));
        let (mut new_p, mut new_q) = (vec![], vec![]);
        if d_e == 2 {
            new_p.push(clip3(p0 - 2 * tc, p0 + 2 * tc, (p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3));
            new_p.push(clip3(p1 - 2 * tc, p1 + 2 * tc, (p2 + p1 + p0 + q0 + 2) >> 2));
            new_p.push(clip3(p2 - 2 * tc, p2 + 2 * tc, (2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3));
            new_q.push(clip3(q0 - 2 * tc, q0 + 2 * tc, (p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3));
            new_q.push(clip3(q1 - 2 * tc, q1 + 2 * tc, (p0 + q0 + q1 + q2 + 2) >> 2));
            new_q.push(clip3(q2 - 2 * tc, q2 + 2 * tc, (p0 + q0 + q1 + 3 * q2 + 2 * q3 + 4) >> 3));
        } else {
            let delta = (9 * (q0 - p0) - 3 * (q1 - p1) + 8) >> 4;
            if delta.abs() < tc * 10 {
                let delta = clip3(-tc, tc, delta);
                new_p.push(clip1(p0 + delta));
                new_q.push(clip1(q0 - delta));
                if d_ep {
                    let delta_p = clip3(-(tc >> 1), tc >> 1, (((p2 + p0 + 1) >> 1) - p1 + delta) >> 1);
                    new_p.push(clip1(p1 + delta_p));
                }
                if d_eq {
                    let delta_q = clip3(-(tc >> 1), tc >> 1, (((q2 + q0 + 1) >> 1) - q1 - delta) >> 1);
                    new_q.push(clip1(q1 + delta_q));
                }
            }
        }
        if !keep[0] {
            new_p.into_iter().enumerate().for_each(|(i, value)| line.set_p(i, value));
        }
        if !keep[1] {
            new_q.into_iter().enumerate().for_each(|(i, value)| line.set_q(i, value));
        }
    }

    /// 8.7.2.5.3 and 8.7.2.5.4 for the four lines from `q0` on.
    fn luma_block(plane: &mut [u8], q0: usize, across: usize, along: usize, beta: i32, tc: i32, keep: [bool; 2]) {
        fn line(plane: &mut [u8], q0: usize, across: usize) -> Line<'_> {
            Line { plane, q0, across }
        }
        let second = |a: i32, b: i32, c: i32| (a - 2 * b + c).abs();
        let at = |line: &Line| (second(line.p(2), line.p(1), line.p(0)), second(line.q(2), line.q(1), line.q(0)));
        let (dp0, dq0) = at(&line(plane, q0, across));
        let (dp3, dq3) = at(&line(plane, q0 + 3 * along, across));
        let (dpq0, dpq3, dp, dq) = (dp0 + dq0, dp3 + dq3, dp0 + dp3, dq0 + dq3);
        let d = dpq0 + dpq3;
        if d >= beta {
            return;
        }
        // 8.7.2.5.6.
        let d_sam = |line: &Line, dpq: i32| {
            dpq < beta >> 2
                && (line.p(3) - line.p(0)).abs() + (line.q(0) - line.q(3)).abs() < beta >> 3
                && (line.p(0) - line.q(0)).abs() < (5 * tc + 1) >> 1
        };
        let d_sam0 = d_sam(&line(plane, q0, across), 2 * dpq0);
        let d_sam3 = d_sam(&line(plane, q0 + 3 * along, across), 2 * dpq3);
        let d_e = if d_sam0 && d_sam3 { 2 } else { 1 };
        let d_ep = dp < (beta + (beta >> 1)) >> 3;
        let d_eq = dq < (beta + (beta >> 1)) >> 3;
        for k in 0..4 {
            luma_sample(&mut line(plane, q0 + k * along, across), d_e, d_ep, d_eq, tc, keep);
        }
    }

    /// 8.7.2.1, 8.7.2.5.1, 8.7.2.5.2 and 8.7.2.5.5, with the picture as one
    /// block.
    pub fn plain_deblock(planes: &mut [Vec<u8>; 3], strides: [usize; 3], map: &FilterMap) {
        for vertical in [true, false] {
            for component in 0..3 {
                plain_edges(&mut planes[component], strides[component], map, component, vertical);
            }
        }
    }

    pub fn plain_edges(plane: &mut [u8], stride: usize, map: &FilterMap, component: usize, vertical: bool) {
        let sub = if component == 0 { 1 } else { 2 };
        let (width, height) = (map.width / sub, map.height / sub);
        // Edges are on a grid of 8 samples of the plane, their parts 4 long.
        let (step_x, step_y) = if vertical { (8, 4) } else { (4, 8) };
        for y in (0..height).step_by(step_y) {
            for x in (0..width).step_by(step_x) {
                // The place in luma samples, and one on the other side.
                let (luma_x, luma_y) = (x * sub, y * sub);
                let bs = if vertical {
                    map.vertical[luma_y / 4 * map.vertical_stride + luma_x / 8]
                } else {
                    map.horizontal[luma_y / 8 * map.horizontal_stride + luma_x / 4]
                };
                if bs == 0 || (component > 0 && bs != 2) {
                    continue;
                }
                let block_q = luma_y / 8 * map.block_stride + luma_x / 8;
                let block_p = block_q - if vertical { 1 } else { map.block_stride };
                let (qp_q, qp_p) = (i32::from(map.qp_y[block_q]), i32::from(map.qp_y[block_p]));
                let keep = [map.keep[block_p], map.keep[block_q]];
                let ctb_columns = map.width.div_ceil(1 << map.log2_ctb);
                let ctb = &map.ctbs[(luma_y >> map.log2_ctb) * ctb_columns + (luma_x >> map.log2_ctb)];
                let (across, along) = if vertical { (1, stride) } else { (stride, 1) };
                let q0 = y * stride + x;
                let qp_l = (qp_q + qp_p + 1) >> 1;
                if component == 0 {
                    let beta = beta_prime(clip3(0, 51, qp_l + i32::from(ctb.beta_offset)));
                    let tc = tc_prime(clip3(0, 53, qp_l + 2 * (i32::from(bs) - 1) + i32::from(ctb.tc_offset)));
                    luma_block(plane, q0, across, along, beta, tc, keep);
                } else {
                    let qp_i = qp_l + i32::from(map.chroma_qp_offset[component - 1]);
                    let qp_c = match qp_i {
                        ..30 => qp_i,
                        30..=34 => qp_i - 1,
                        35..=36 => qp_i - 2,
                        37..=38 => qp_i - 3,
                        39..=40 => qp_i - 4,
                        41..=42 => qp_i - 5,
                        _ => qp_i - 6,
                    };
                    let tc = tc_prime(clip3(0, 53, qp_c + 2 + i32::from(ctb.tc_offset)));
                    for k in 0..4 {
                        let mut line = Line { plane, q0: q0 + k * along, across };
                        let (p0, p1, q0, q1) = (line.p(0), line.p(1), line.q(0), line.q(1));
                        let delta = clip3(-tc, tc, (((q0 - p0) << 2) + p1 - q1 + 4) >> 3);
                        if !keep[0] {
                            line.set_p(0, clip1(p0 + delta));
                        }
                        if !keep[1] {
                            line.set_q(0, clip1(q0 - delta));
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{super::noise::Noise, random};
    use super::plain::*;
    use super::*;

    #[test]
    fn tables_match_and_never_fall() {
        for q in 0..=51 {
            assert_eq!(i32::from(BETA[q as usize]), beta_prime(q), "beta for {q}");
        }
        for q in 0..=53 {
            assert_eq!(i32::from(TC[q as usize]), tc_prime(q), "tC for {q}");
        }
        assert!(BETA.is_sorted() && TC.is_sorted() && QP_C.is_sorted());
        // Table 8-10 goes on without a step at both ends.
        assert_eq!([qp_c(-12), qp_c(29), qp_c(30), qp_c(43), qp_c(44), qp_c(57)], [-12, 29, 29, 37, 38, 51]);
    }

    /// A riffle moves the highest bit of the place to the lowest.
    #[test]
    fn lines_turn_into_rows_and_back() {
        let lines: [[u8; 8]; LINES] = std::array::from_fn(|y| std::array::from_fn(|x| (y * 8 + x) as u8));
        let s = from_lines(&lines);
        for (x, row) in s.iter().enumerate() {
            for (y, sample) in row.iter().enumerate() {
                assert_eq!(*sample, lines[y][x]);
            }
        }
        assert_eq!(to_lines(&s), lines);
    }

    /// Sixteen lines of the same eight samples, filtered with one `beta` and
    /// `tC`.
    fn filter_line(samples: [u8; 8], beta: i16, tc: i16) -> [u8; 8] {
        let mut s = samples.map(|sample| [sample; LINES]);
        filter_luma_lines(&mut s, &[[beta; 4]; 4], &[[tc; 4]; 4]);
        for row in s {
            assert_eq!(row, [row[0]; LINES]);
        }
        s.map(|row| row[0])
    }

    /// Worked out by hand from the clauses.
    #[test]
    fn small_edges_by_hand() {
        // A step of 8 between two flat sides, with beta 38 and tC 5: all of
        // 8.7.2.5.3 is 0, and 8 < (5 * 5 + 1) >> 1 = 13, so the filter is
        // strong. p0 = (3 * 100 + 2 * 100 + 2 * 108 + 108 + 4) >> 3 = 103 and
        // so on, all within 2 * tC.
        let step = [100, 100, 100, 100, 108, 108, 108, 108];
        assert_eq!(filter_line(step, 38, 5), [100, 101, 102, 103, 105, 106, 107, 108]);
        // With tC 1, 8 is not below 3, so it is weak: delta is
        // (9 * 8 - 3 * 8 + 8) >> 4 = 3, below 10, and clipped to 1. With
        // tC >> 1 = 0, p1 and q1 stay.
        assert_eq!(filter_line(step, 38, 1), [100, 100, 100, 101, 107, 108, 108, 108]);
        // A step of 16 with tC 4 is weak too: delta is (96 + 8) >> 4 = 6,
        // clipped to 4. dp is ((100 - 100) + 4) >> 1 = 2, and dq the same.
        let step = [100, 100, 100, 100, 116, 116, 116, 116];
        assert_eq!(filter_line(step, 38, 4), [100, 100, 102, 104, 112, 114, 116, 116]);
        // A step of 100 is left alone: (600 + 8) >> 4 = 38 is not below 30.
        let step = [100, 100, 100, 100, 200, 200, 200, 200];
        assert_eq!(filter_line(step, 38, 3), step);
        // A bend of 20 on each line makes d 40, not below 38.
        let bend = [100, 100, 110, 100, 100, 100, 100, 100];
        assert_eq!(filter_line(bend, 38, 5), bend);

        // Chroma: (4 * 8 + 4) >> 3 = 4, clipped to tC 3.
        let mut s = [100, 100, 100, 100, 108, 108, 108, 108].map(|sample| [sample; LINES]);
        filter_chroma_lines(&mut s, &[[3; 4]; 4]);
        assert_eq!(s.map(|row| row[5]), [100, 100, 100, 103, 105, 108, 108, 108]);
    }

    #[test]
    fn edges_match_the_plain_ones() {
        let mut noise = Noise::new(1);
        for round in 0..400 {
            let map = random::map(&mut noise);
            let (mut planes, strides) = random::planes(&mut noise, &map, round);
            let mut expected = planes.clone();
            for vertical in [true, false] {
                for y in (0..map.height).step_by(if vertical { 16 } else { 8 }) {
                    match (vertical, map.keep.contains(&true)) {
                        (true, true) => vertical_edges::<true>(&mut planes, strides, &map, y),
                        (true, false) => vertical_edges::<false>(&mut planes, strides, &map, y),
                        (false, _) if y == 0 => {}
                        (false, true) => horizontal_edges::<true>(&mut planes, strides, &map, y),
                        (false, false) => horizontal_edges::<false>(&mut planes, strides, &map, y),
                    }
                }
                for component in 0..3 {
                    let stride = strides[component];
                    plain_edges(&mut expected[component], stride, &map, component, vertical);
                    let wrong = planes[component].iter().zip(&expected[component]).position(|(a, b)| a != b);
                    let at = wrong.map(|i| (i % stride, i / stride));
                    let size = (map.width, map.height);
                    assert_eq!(at, None, "round {round}, plane {component} of {size:?}, vertical: {vertical}");
                }
            }
        }
    }
}
