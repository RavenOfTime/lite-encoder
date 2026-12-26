//! The loop filter (RFC 6386, section 15): it smooths the edges between
//! macroblocks and between the blocks in them, and later pictures predict from
//! the result.
//!
//! The order is that of the RFC, macroblock after macroblock and in each of them
//! the edge to its left, those inside from left to right, the edge above and
//! those inside from top to bottom. Every edge can change samples the next one
//! reads. The edges of the two chroma planes do not depend on those of luma. So
//! they share a pass with the ones at the same place in the order: 16 lines of
//! luma and eight each of Cb and Cr are 32, and that many bytes a register holds.
//!
//! One line of samples across an edge is a *lane* here. All lanes go through the
//! same steps, and every choice is made by a mask.

use super::header::{FilterMode, FrameHeader};
use super::modes::Macroblock;
use crate::avx2::{self, Kernel};

/// What decides how the edges of a macroblock are filtered (15.4).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Limits {
    /// How much there may be between the samples next to the edge to another
    /// macroblock, and to one inside.
    outer: u8,
    inner: u8,
    /// And between two neighbours further from the edge.
    interior: u8,
    /// Above this much the edge counts as one with a high variance.
    variance: u8,
}

impl Limits {
    fn new(level: u8, sharpness: u8, is_key: bool) -> Self {
        let mut interior = level;
        if sharpness > 0 {
            interior >>= if sharpness > 4 { 2 } else { 1 };
            interior = interior.min(9 - sharpness);
        }
        let interior = interior.max(1);
        Limits {
            outer: (level + 2) * 2 + interior,
            inner: level * 2 + interior,
            interior,
            variance: match level {
                40.. if is_key => 2,
                40.. => 3,
                20.. if !is_key => 2,
                15.. => 1,
                _ => 0,
            },
        }
    }
}

/// How to filter a macroblock.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Filter {
    /// `None` if none of its edges is filtered.
    limits: Option<Limits>,
    /// Whether those inside are.
    inside: bool,
}

/// The filters of a frame for every kind of macroblock in it.
pub struct FrameFilter {
    is_simple: bool,
    /// By segment, reference and mode.
    limits: [[[Option<Limits>; FilterMode::ALL.len()]; 4]; 4],
}

impl FrameFilter {
    /// `None` if the frame is not filtered. Then it does not matter what its
    /// segments say (9.6).
    pub fn new(header: &FrameHeader) -> Option<Self> {
        if header.filter.level == 0 {
            return None;
        }
        let limits = |segment, reference, mode| match header.filter_level(segment, reference, FilterMode::ALL[mode]) {
            0 => None,
            level => Some(Limits::new(level, header.filter.sharpness, header.is_key)),
        };
        Some(FrameFilter {
            is_simple: header.filter.simple,
            limits: std::array::from_fn(|segment| {
                std::array::from_fn(|reference| std::array::from_fn(|mode| limits(segment, reference, mode)))
            }),
        })
    }

    /// The filter for a macroblock. Without coefficients its inner edges are left
    /// alone, unless its blocks were predicted one by one (15).
    #[inline]
    pub fn of(&self, mb: &Macroblock, has_coefficients: bool) -> Filter {
        Filter {
            limits: self.limits[usize::from(mb.segment)][usize::from(mb.reference)][mb.kind as usize],
            inside: has_coefficients || !mb.has_y2(),
        }
    }

    /// Filters a row of macroblocks. `at` is where its first one starts in each
    /// plane, and the planes have the lines above it too unless `is_first`.
    pub fn filter_row(
        &self,
        planes: &mut [Vec<u8>; 3],
        at: [usize; 3],
        strides: [usize; 3],
        filters: &[Filter],
        is_first: bool,
    ) {
        let [y, cb, cr] = planes;
        let row = Row { y, cb, cr, at, strides, filters, is_first };
        if self.is_simple {
            avx2::run(Simple(row));
        } else {
            avx2::run(Normal(row));
        }
    }
}

struct Row<'a> {
    y: &'a mut [u8],
    cb: &'a mut [u8],
    cr: &'a mut [u8],
    at: [usize; 3],
    strides: [usize; 3],
    filters: &'a [Filter],
    is_first: bool,
}

/// The simple filter (15.2), which leaves chroma alone.
struct Simple<'a>(Row<'a>);

impl Kernel for Simple<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Row { y, at: [start, ..], strides: [stride, ..], filters, is_first, .. } = self.0;
        for (column, filter) in filters.iter().enumerate() {
            let Some(limits) = filter.limits else { continue };
            let at = start + 16 * column;
            if column > 0 {
                simple_vertical(y, stride, at, limits.outer);
            }
            if filter.inside {
                for x in [4, 8, 12] {
                    simple_vertical(y, stride, at + x, limits.inner);
                }
            }
            if !is_first {
                simple_horizontal(y, stride, at, limits.outer);
            }
            if filter.inside {
                for line in [4, 8, 12] {
                    simple_horizontal(y, stride, at + line * stride, limits.inner);
                }
            }
        }
    }
}

/// The edge to the left of `at`.
#[inline(always)]
fn simple_vertical(plane: &mut [u8], stride: usize, at: usize, limit: u8) {
    let mut lanes = [[0; 16]; 4];
    let area = &mut plane[at - 2..][..15 * stride + 4];
    for (lane, line) in (0..16).map(|line| line * stride).enumerate() {
        for (sample, &from) in lanes.iter_mut().zip(&area[line..line + 4]) {
            sample[lane] = from;
        }
    }
    simple(&mut lanes, limit);
    for (lane, line) in (0..16).map(|line| line * stride).enumerate() {
        area[line + 1] = lanes[1][lane];
        area[line + 2] = lanes[2][lane];
    }
}

/// The edge above `at`.
#[inline(always)]
fn simple_horizontal(plane: &mut [u8], stride: usize, at: usize, limit: u8) {
    let area = &mut plane[at - 2 * stride..][..3 * stride + 16];
    let mut lanes = std::array::from_fn(|line| *samples(area, line * stride));
    simple(&mut lanes, limit);
    for line in [1, 2] {
        area[line * stride..][..16].copy_from_slice(&lanes[line]);
    }
}

/// `lanes` has the two samples before the edge and the two after it.
#[inline(always)]
fn simple(lanes: &mut [[u8; 16]; 4], limit: u8) {
    let [p1, p0, q0, q1] = *lanes;
    for i in 0..16 {
        let a = outer_difference(p1[i], p0[i], q0[i], q1[i]) & mask(edge(p1[i], p0[i], q0[i], q1[i]) <= limit);
        (lanes[1][i], lanes[2][i]) = adjust(p0[i], q0[i], a);
    }
}

/// The normal filter (15.3).
struct Normal<'a>(Row<'a>);

impl Kernel for Normal<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Row { y, cb, cr, at, strides, filters, is_first } = self.0;
        let mut planes = Planes { y, cb, cr, strides };
        for (column, filter) in filters.iter().enumerate() {
            let Some(limits) = filter.limits else { continue };
            let at = [at[0] + 16 * column, at[1] + 8 * column];
            if column > 0 {
                let mut lanes = planes.load_across(at);
                outer_edge(&mut lanes, &limits);
                planes.store_across(at, &lanes);
            }
            if filter.inside {
                let place = [at[0] + 4, at[1] + 4];
                let mut lanes = planes.load_across(place);
                inner_edge(&mut lanes, &limits);
                planes.store_across(place, &lanes);
                for x in [8, 12] {
                    let mut lanes = planes.load_luma_across(at[0] + x);
                    inner_edge(&mut lanes, &limits);
                    planes.store_luma_across(at[0] + x, &lanes);
                }
            }
            if !is_first {
                let mut lanes = planes.load_down(at);
                outer_edge(&mut lanes, &limits);
                planes.store_down(at, &lanes);
            }
            if filter.inside {
                let place = [at[0] + 4 * strides[0], at[1] + 4 * strides[1]];
                let mut lanes = planes.load_down(place);
                inner_edge(&mut lanes, &limits);
                planes.store_down(place, &lanes);
                for line in [8, 12] {
                    let place = at[0] + line * strides[0];
                    let mut lanes = planes.load_luma_down(place);
                    inner_edge(&mut lanes, &limits);
                    planes.store_luma_down(place, &lanes);
                }
            }
        }
    }
}

/// The eight samples across an edge, for `N` lanes: four before it, from the
/// furthest to the nearest, and four after it.
type Lanes<const N: usize> = [[u8; N]; 8];

/// Loads and stores the samples across an edge. With chroma, 16 lanes of luma
/// come first, then eight of Cb and eight of Cr. Places are those of the first
/// sample behind the edge, in luma and in chroma.
struct Planes<'a> {
    y: &'a mut [u8],
    cb: &'a mut [u8],
    cr: &'a mut [u8],
    strides: [usize; 3],
}

impl Planes<'_> {
    #[inline(always)]
    fn load_across(&self, at: [usize; 2]) -> Lanes<32> {
        let mut lines = [[0; 4]; 8];
        load_quads(&mut lines, self.y, at[0], self.strides[0], &[0, 1]);
        load_quads(&mut lines, self.cb, at[1], self.strides[1], &[2]);
        load_quads(&mut lines, self.cr, at[1], self.strides[2], &[3]);
        turn(&mut lines);
        lines.map(to_bytes)
    }

    #[inline(always)]
    fn store_across(&mut self, at: [usize; 2], lanes: &Lanes<32>) {
        let mut lines: [[u64; 4]; 8] = std::array::from_fn(|sample| from_bytes(&lanes[sample]));
        turn(&mut lines);
        store_quads(&lines, self.y, at[0], self.strides[0], &[0, 1]);
        store_quads(&lines, self.cb, at[1], self.strides[1], &[2]);
        store_quads(&lines, self.cr, at[1], self.strides[2], &[3]);
    }

    #[inline(always)]
    fn load_luma_across(&self, at: usize) -> Lanes<16> {
        let mut lines = [[0; 2]; 8];
        load_quads(&mut lines, self.y, at, self.strides[0], &[0, 1]);
        turn(&mut lines);
        lines.map(to_bytes)
    }

    #[inline(always)]
    fn store_luma_across(&mut self, at: usize, lanes: &Lanes<16>) {
        let mut lines: [[u64; 2]; 8] = std::array::from_fn(|sample| from_bytes(&lanes[sample]));
        turn(&mut lines);
        store_quads(&lines, self.y, at, self.strides[0], &[0, 1]);
    }

    #[inline(always)]
    fn load_down(&self, at: [usize; 2]) -> Lanes<32> {
        let [y_stride, stride, _] = self.strides;
        let y = &self.y[at[0] - 4 * y_stride..][..7 * y_stride + 16];
        let cb = &self.cb[at[1] - 4 * stride..][..7 * stride + 8];
        let cr = &self.cr[at[1] - 4 * stride..][..7 * stride + 8];
        std::array::from_fn(|line| {
            let mut lanes = [0; 32];
            lanes[..16].copy_from_slice(samples::<16>(y, line * y_stride));
            lanes[16..24].copy_from_slice(samples::<8>(cb, line * stride));
            lanes[24..].copy_from_slice(samples::<8>(cr, line * stride));
            lanes
        })
    }

    /// The outermost samples never change.
    #[inline(always)]
    fn store_down(&mut self, at: [usize; 2], lanes: &Lanes<32>) {
        let [y_stride, stride, _] = self.strides;
        let y = &mut self.y[at[0] - 4 * y_stride..][..7 * y_stride + 16];
        let cb = &mut self.cb[at[1] - 4 * stride..][..7 * stride + 8];
        let cr = &mut self.cr[at[1] - 4 * stride..][..7 * stride + 8];
        for (line, lanes) in lanes.iter().enumerate().take(7).skip(1) {
            y[line * y_stride..][..16].copy_from_slice(&lanes[..16]);
            cb[line * stride..][..8].copy_from_slice(&lanes[16..24]);
            cr[line * stride..][..8].copy_from_slice(&lanes[24..]);
        }
    }

    #[inline(always)]
    fn load_luma_down(&self, at: usize) -> Lanes<16> {
        let stride = self.strides[0];
        let y = &self.y[at - 4 * stride..][..7 * stride + 16];
        std::array::from_fn(|line| *samples(y, line * stride))
    }

    #[inline(always)]
    fn store_luma_down(&mut self, at: usize, lanes: &Lanes<16>) {
        let stride = self.strides[0];
        let y = &mut self.y[at - 4 * stride..][..7 * stride + 16];
        for (line, lanes) in lanes.iter().enumerate().take(6).skip(2) {
            y[line * stride..][..16].copy_from_slice(lanes);
        }
    }
}

/// The edge to another macroblock.
#[inline(always)]
fn outer_edge<const N: usize>(lanes: &mut Lanes<N>, limits: &Limits) {
    let [p3, p2, p1, p0, q0, q1, q2, q3] = *lanes;
    for i in 0..N {
        let is_smooth = smooth([p3[i], p2[i], p1[i], p0[i], q0[i], q1[i], q2[i], q3[i]], limits.outer, limits.interior);
        let varies = varies(p1[i], p0[i], q0[i], q1[i], limits.variance);
        let w = outer_difference(p1[i], p0[i], q0[i], q1[i]) & is_smooth;
        // Where the variance is high only the two samples at the edge change.
        // An adjustment of 0 changes nothing, so both ways can follow each
        // other.
        let (new_p0, new_q0) = adjust(p0[i], q0[i], w & varies);
        let w = i16::from(w & !varies);
        // 3/7, 2/7 and 1/7 of the difference.
        let part = |weight: i16| ((weight * w + 63) >> 7) as i8;
        (lanes[3][i], lanes[4][i]) = apart(new_p0, new_q0, part(27));
        (lanes[2][i], lanes[5][i]) = apart(p1[i], q1[i], part(18));
        (lanes[1][i], lanes[6][i]) = apart(p2[i], q2[i], part(9));
    }
}

/// An edge between blocks of a macroblock.
#[inline(always)]
fn inner_edge<const N: usize>(lanes: &mut Lanes<N>, limits: &Limits) {
    let [p3, p2, p1, p0, q0, q1, q2, q3] = *lanes;
    for i in 0..N {
        let is_smooth = smooth([p3[i], p2[i], p1[i], p0[i], q0[i], q1[i], q2[i], q3[i]], limits.inner, limits.interior);
        let varies = varies(p1[i], p0[i], q0[i], q1[i], limits.variance);
        let outer = signed(p1[i]).saturating_sub(signed(q1[i])) & varies;
        let a = difference(outer, p0[i], q0[i]) & is_smooth;
        (lanes[3][i], lanes[4][i]) = adjust(p0[i], q0[i], a);
        let half = ((a.saturating_add(4) >> 3) + 1) >> 1;
        (lanes[2][i], lanes[5][i]) = apart(p1[i], q1[i], half & !varies);
    }
}

/// All ones if `condition` holds.
#[inline(always)]
fn mask(condition: bool) -> i8 {
    -i8::from(condition)
}

/// A sample as the filter calculates with it: 128 less.
#[inline(always)]
fn signed(sample: u8) -> i8 {
    (sample ^ 0x80) as i8
}

/// How much the samples differ at the edge. More than 255 are 255, which is more
/// than any limit.
#[inline(always)]
fn edge(p1: u8, p0: u8, q0: u8, q1: u8) -> u8 {
    let near = p0.abs_diff(q0);
    near.saturating_add(near).saturating_add(p1.abs_diff(q1) >> 1)
}

/// Whether to filter at all: only where the samples differ by little.
#[inline(always)]
fn smooth([p3, p2, p1, p0, q0, q1, q2, q3]: [u8; 8], limit: u8, interior: u8) -> i8 {
    let before = p3.abs_diff(p2).max(p2.abs_diff(p1)).max(p1.abs_diff(p0));
    let after = q3.abs_diff(q2).max(q2.abs_diff(q1)).max(q1.abs_diff(q0));
    mask(edge(p1, p0, q0, q1) <= limit) & mask(before.max(after) <= interior)
}

#[inline(always)]
fn varies(p1: u8, p0: u8, q0: u8, q1: u8, threshold: u8) -> i8 {
    mask(p1.abs_diff(p0).max(q1.abs_diff(q0)) > threshold)
}

/// `outer + 3 * (q0 - p0)`, clamped to eight bits.
///
/// The RFC clamps the sum once. Adding the difference three times with a clamp
/// each time gives the same, since all three go the same way. If the difference
/// alone needs one, the edge is over every limit and not filtered.
#[inline(always)]
fn difference(outer: i8, p0: u8, q0: u8) -> i8 {
    let near = signed(q0).saturating_sub(signed(p0));
    outer.saturating_add(near).saturating_add(near).saturating_add(near)
}

#[inline(always)]
fn outer_difference(p1: u8, p0: u8, q0: u8, q1: u8) -> i8 {
    difference(signed(p1).saturating_sub(signed(q1)), p0, q0)
}

/// Brings the two samples at the edge closer by an eighth of `a` each, one of
/// them rounded the other way.
#[inline(always)]
fn adjust(p0: u8, q0: u8, a: i8) -> (u8, u8) {
    let before = signed(p0).saturating_add(a.saturating_add(3) >> 3);
    let after = signed(q0).saturating_sub(a.saturating_add(4) >> 3);
    (before as u8 ^ 0x80, after as u8 ^ 0x80)
}

/// Adds `a` to one and takes it from the other.
#[inline(always)]
fn apart(p: u8, q: u8, a: i8) -> (u8, u8) {
    (signed(p).saturating_add(a) as u8 ^ 0x80, signed(q).saturating_sub(a) as u8 ^ 0x80)
}

/// `N` samples of `row` from `at` on.
#[inline(always)]
fn samples<const N: usize>(row: &[u8], at: usize) -> &[u8; N] {
    row[at..at + N].try_into().expect("N samples")
}

/// Eight lines of eight samples each, as numbers, for up to four blocks.
type Quads<const M: usize> = [[u64; M]; 8];

/// Loads the eight samples around the place `at` from eight lines for each of
/// `blocks`.
#[inline(always)]
fn load_quads<const M: usize>(lines: &mut Quads<M>, plane: &[u8], at: usize, stride: usize, blocks: &[usize]) {
    let area = &plane[at - 4..][..(8 * blocks.len() - 1) * stride + 8];
    for (place, &block) in blocks.iter().enumerate() {
        for (line, quads) in lines.iter_mut().enumerate() {
            quads[block] = u64::from_le_bytes(*samples(area, (8 * place + line) * stride));
        }
    }
}

#[inline(always)]
fn store_quads<const M: usize>(lines: &Quads<M>, plane: &mut [u8], at: usize, stride: usize, blocks: &[usize]) {
    let area = &mut plane[at - 4..][..(8 * blocks.len() - 1) * stride + 8];
    for (place, &block) in blocks.iter().enumerate() {
        for (line, quads) in lines.iter().enumerate() {
            area[(8 * place + line) * stride..][..8].copy_from_slice(&quads[block].to_le_bytes());
        }
    }
}

/// Turns the lines of each block into its columns, or back: swaps the halves of
/// each two lines four apart, then quarters, then single samples.
#[inline(always)]
fn turn<const M: usize>(lines: &mut Quads<M>) {
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *lines;
    const HALVES: u64 = 0x0000_0000_ffff_ffff;
    const QUARTERS: u64 = 0x0000_ffff_0000_ffff;
    const SINGLE: u64 = 0x00ff_00ff_00ff_00ff;
    swap(&mut a, &mut e, 32, HALVES);
    swap(&mut b, &mut f, 32, HALVES);
    swap(&mut c, &mut g, 32, HALVES);
    swap(&mut d, &mut h, 32, HALVES);
    swap(&mut a, &mut c, 16, QUARTERS);
    swap(&mut b, &mut d, 16, QUARTERS);
    swap(&mut e, &mut g, 16, QUARTERS);
    swap(&mut f, &mut h, 16, QUARTERS);
    swap(&mut a, &mut b, 8, SINGLE);
    swap(&mut c, &mut d, 8, SINGLE);
    swap(&mut e, &mut f, 8, SINGLE);
    swap(&mut g, &mut h, 8, SINGLE);
    *lines = [a, b, c, d, e, f, g, h];
}

/// Swaps the bits of `a` that are not in `low` with those of `b` that are.
#[inline(always)]
fn swap<const M: usize>(a: &mut [u64; M], b: &mut [u64; M], bits: u32, low: u64) {
    for i in 0..M {
        let (x, y) = (a[i], b[i]);
        a[i] = x & low | (y & low) << bits;
        b[i] = x >> bits & low | y & !low;
    }
}

#[inline(always)]
fn to_bytes<const M: usize, const N: usize>(quads: [u64; M]) -> [u8; N] {
    let mut bytes = [0; N];
    for (to, quad) in bytes.as_chunks_mut::<8>().0.iter_mut().zip(quads) {
        *to = quad.to_le_bytes();
    }
    bytes
}

#[inline(always)]
fn from_bytes<const M: usize, const N: usize>(bytes: &[u8; N]) -> [u64; M] {
    let mut quads = [0; M];
    for (quad, from) in quads.iter_mut().zip(bytes.as_chunks::<8>().0) {
        *quad = u64::from_le_bytes(*from);
    }
    quads
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The filters as section 15 of the RFC describes them, for one line across
    /// an edge.
    mod described {
        fn c(v: i32) -> i32 {
            v.clamp(-128, 127)
        }

        fn common_adjust(use_outer_taps: bool, s: &mut [i32; 8]) -> i32 {
            let [_, _, p1, p0, q0, q1, _, _] = *s;
            let a = c((if use_outer_taps { c(p1 - q1) } else { 0 }) + 3 * (q0 - p0));
            let b = c(a + 3) >> 3;
            let a = c(a + 4) >> 3;
            s[4] = c(q0 - a);
            s[3] = c(p0 + b);
            a
        }

        fn at_edge(s: &[i32; 8]) -> i32 {
            (s[3] - s[4]).abs() * 2 + (s[2] - s[5]).abs() / 2
        }

        pub fn simple(s: &mut [i32; 8], edge_limit: i32) {
            if at_edge(s) <= edge_limit {
                common_adjust(true, s);
            }
        }

        fn is_filtered(s: &[i32; 8], interior: i32, edge_limit: i32) -> bool {
            at_edge(s) <= edge_limit && [0, 1, 2, 4, 5, 6].iter().all(|&i| (s[i] - s[i + 1]).abs() <= interior)
        }

        fn hev(s: &[i32; 8], threshold: i32) -> bool {
            (s[2] - s[3]).abs() > threshold || (s[5] - s[4]).abs() > threshold
        }

        pub fn inner(s: &mut [i32; 8], variance: i32, interior: i32, edge_limit: i32) {
            if is_filtered(s, interior, edge_limit) {
                let hv = hev(s, variance);
                let a = (common_adjust(hv, s) + 1) >> 1;
                if !hv {
                    s[5] = c(s[5] - a);
                    s[2] = c(s[2] + a);
                }
            }
        }

        pub fn outer(s: &mut [i32; 8], variance: i32, interior: i32, edge_limit: i32) {
            if is_filtered(s, interior, edge_limit) {
                if hev(s, variance) {
                    common_adjust(true, s);
                } else {
                    let w = c(c(s[2] - s[5]) + 3 * (s[4] - s[3]));
                    for (weight, p, q) in [(27, 3, 4), (18, 2, 5), (9, 1, 6)] {
                        let a = c((weight * w + 63) >> 7);
                        s[q] = c(s[q] - a);
                        s[p] = c(s[p] + a);
                    }
                }
            }
        }
    }

    struct Noise(u64);

    impl Noise {
        fn below(&mut self, n: u32) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 33) as u32 % n
        }
    }

    const STRIDES: [usize; 3] = [67, 41, 41];
    const COLUMNS: usize = 3;

    /// Filters a plane edge by edge in the order of the RFC.
    fn plainly(plane: &mut [u8], stride: usize, at: usize, size: usize, filters: &[Filter], is_first: bool, simple: bool) {
        let mut edge = |at: usize, step: usize, along: usize, limits: &Limits, is_outer: bool| {
            for line in 0..size {
                let place = |i: usize| at + line * along + i * step - 4 * step;
                let mut s = std::array::from_fn(|i| i32::from(plane[place(i)]) - 128);
                let limit = i32::from(if is_outer { limits.outer } else { limits.inner });
                let (variance, interior) = (i32::from(limits.variance), i32::from(limits.interior));
                match (simple, is_outer) {
                    (true, _) => described::simple(&mut s, limit),
                    (false, true) => described::outer(&mut s, variance, interior, limit),
                    (false, false) => described::inner(&mut s, variance, interior, limit),
                }
                for (i, s) in s.into_iter().enumerate() {
                    plane[place(i)] = (s + 128) as u8;
                }
            }
        };
        for (column, filter) in filters.iter().enumerate() {
            let Some(limits) = &filter.limits else { continue };
            let at = at + size * column;
            for (step, along, has_outer) in [(1, stride, column > 0), (stride, 1, !is_first)] {
                if has_outer {
                    edge(at, step, along, limits, true);
                }
                for inner in (4..size).step_by(4).take_while(|_| filter.inside) {
                    edge(at + inner * step, step, along, limits, false);
                }
            }
        }
    }

    #[test]
    fn rows_are_filtered_as_the_rfc_describes() {
        let mut noise = Noise(0x9e37_79b9_7f4a_7c15);
        let mut changed = [0usize; 2];
        for round in 0..4000 {
            let (spread, middle) = (1 + noise.below(if round % 2 == 0 { 12 } else { 90 }), noise.below(256));
            let planes: [Vec<u8>; 3] = STRIDES.map(|stride| {
                let size = (stride - 1) / 16 * 4 + 4;
                (0..stride * (size + 4))
                    .map(|_| (middle + noise.below(spread)).saturating_sub(spread / 2).min(255) as u8)
                    .collect()
            });
            let filters: [Filter; COLUMNS] = std::array::from_fn(|_| Filter {
                limits: (noise.below(8) > 0)
                    .then(|| Limits::new(1 + noise.below(63) as u8, noise.below(8) as u8, noise.below(2) == 0)),
                inside: noise.below(4) > 0,
            });
            let is_first = noise.below(4) == 0;
            let is_simple = noise.below(3) == 0;
            let at = STRIDES.map(|stride| 4 * stride + 8);
            let mut expected = planes.clone();
            for (p, plane) in expected.iter_mut().enumerate().take(if is_simple { 1 } else { 3 }) {
                plainly(plane, STRIDES[p], at[p], [16, 8, 8][p], &filters, is_first, is_simple);
            }
            changed[usize::from(is_simple)] += usize::from(expected != planes);
            let filter = FrameFilter { is_simple, limits: [[[None; 5]; 4]; 4] };
            let mut filtered = planes.clone();
            filter.filter_row(&mut filtered, at, STRIDES, &filters, is_first);
            assert!(filtered == expected, "round {round}, simple: {is_simple}, {filters:?}");
            // The version for every processor.
            let [mut y, mut cb, mut cr] = planes;
            let row =
                Row { y: &mut y, cb: &mut cb, cr: &mut cr, at, strides: STRIDES, filters: &filters, is_first };
            if is_simple { Simple(row).run() } else { Normal(row).run() }
            assert!([y, cb, cr] == expected, "round {round} without AVX2");
        }
        assert!(changed.iter().all(|&count| count > 1000), "{changed:?}");
    }

    /// Section 15.4, with the numbers worked out by hand.
    #[test]
    fn limits_follow_from_level_and_sharpness() {
        let limits = |outer, inner, interior, variance| Limits { outer, inner, interior, variance };
        assert_eq!(Limits::new(1, 0, true), limits(7, 3, 1, 0));
        assert_eq!(Limits::new(14, 0, false), limits(46, 42, 14, 0));
        assert_eq!(Limits::new(15, 1, true), limits(41, 37, 7, 1));
        assert_eq!(Limits::new(20, 4, true), limits(49, 45, 5, 1));
        assert_eq!(Limits::new(20, 5, false), limits(48, 44, 4, 2));
        assert_eq!(Limits::new(63, 7, true), limits(132, 128, 2, 2));
        assert_eq!(Limits::new(63, 0, false), limits(193, 189, 63, 3));
        assert_eq!(Limits::new(2, 6, false), limits(9, 5, 1, 0));
    }
}
