//! The deblocking filter, 8.7, with samples of any depth and chroma planes of
//! any shape.
//!
//! How strong an edge is filtered, and which macroblock is on its other side,
//! does not depend on samples: that comes from [`super::super::loopfilter`].

use std::marker::PhantomData;
use std::ops::{Add, BitAnd, BitOr, Not, Shl, Shr, Sub};

use super::super::deblock::{EdgeKind, Thresholds};
use super::super::format::{Chroma, Format};
use super::super::loopfilter::{
    crosses, filter_in_pairs, for_each_filtered, slice_filter, strengths_before, strengths_within,
    Blocks, Edges, Lines, SliceFilter,
};
use super::super::neighbour::MbAddr;
use super::super::state::{MbInfo, PictureState};
use super::super::window::Window;
use super::Wide;
use crate::avx2::{self, Kernel};

/// See [`super::super::loopfilter::filter_row`].
pub fn filter_row<const INTERLACED: bool>(
    window: &mut Window<INTERLACED, Wide>,
    state: &PictureState<INTERLACED>,
    slices: &[SliceFilter],
    row: usize,
) {
    for_each_filtered(state, slices, row, |addr, slice| {
        let mut edges = WideEdges { window: &mut *window, state, slices, addr, slice };
        if state.neighbours.in_pairs() {
            filter_in_pairs(&mut edges, state, addr, slice.control);
        } else {
            filter_alone(&mut edges);
        }
    });
}

/// The edges of one macroblock.
struct WideEdges<'a, const INTERLACED: bool> {
    window: &'a mut Window<INTERLACED, Wide>,
    state: &'a PictureState<INTERLACED>,
    slices: &'a [SliceFilter],
    addr: MbAddr,
    slice: &'a SliceFilter,
}

/// Filters a macroblock that is not in a pair.
fn filter_alone<const INTERLACED: bool>(edges: &mut WideEdges<'_, INTERLACED>) {
    let (state, addr) = (edges.state, edges.addr);
    let n = &state.neighbours;
    let blocks = Blocks::new(state.get(addr));
    let first = 16 * n.mb_y(addr);
    let left = (n.mb_x(addr) > 0).then(|| addr - 1);
    let above = (first > 0).then(|| addr - n.width_mbs());
    for (kind, neighbour) in [(EdgeKind::Vertical, left), (EdgeKind::Horizontal, above)] {
        let across = |&other: &MbAddr| crosses(state, edges.slice.control, addr, other);
        if let Some(other) = neighbour.filter(across) {
            let bs = strengths_before::<INTERLACED>(&blocks, &Blocks::new(state.get(other)), kind);
            edges.outer(kind, other, (first, Lines::Frame, 16), bs);
        }
        edges.inner(kind, (first, Lines::Frame), &blocks);
    }
}

impl<const INTERLACED: bool> WideEdges<'_, INTERLACED> {
    /// What an edge between the macroblock and `other` goes by in a plane.
    fn limits(&self, plane: usize, other: &MbInfo, of_other: &SliceFilter) -> Limits {
        let format = self.window.format;
        let own = self.state.get(self.addr);
        // 8.7.2.2: quantisers without the part below 0 that more bits add.
        let sides = [(own, self.slice), (other, of_other)].map(|(info, slice)| {
            match plane.checked_sub(1) {
                None => i32::from(info.qp) - i32::from(format.below_zero_of(0)),
                Some(comp) => format.chroma_qp(info.qp, slice.chroma_qp_offset[comp]),
            }
        });
        let control = self.slice.control;
        let mean = (sides[0] + sides[1] + 1) >> 1;
        let of = Thresholds::new(mean, control.alpha_offset, control.beta_offset);
        let more = format.depth(plane) - 8;
        Limits {
            alpha: of.alpha << more,
            beta: of.beta << more,
            tc0: [1, 2, 3].map(|bs| of.tc0(bs) << more),
            most: (1 << format.depth(plane)) - 1,
        }
    }

    /// Filters an edge `offset` samples into the macroblock in one plane.
    /// `length` is in luma samples.
    fn edge(
        &mut self,
        plane: usize,
        kind: EdgeKind,
        (first, lines, length): (usize, Lines, usize),
        offset: usize,
        bs: [u8; 4],
        limits: &Limits,
    ) {
        if bs == [0; 4] || limits.alpha == 0 || limits.beta == 0 {
            return;
        }
        let (columns, high) = self.window.format.mb_sizes()[plane];
        let x = self.state.neighbours.mb_x(self.addr) * columns;
        let mut at = self.window.at(plane, x, first * high / 16);
        let mut stride = self.window.strides[plane];
        if let Lines::Field(parity) = lines {
            at += parity * stride;
            stride *= 2;
        }
        let (across, along, length) = match kind {
            EdgeKind::Vertical => (1, stride, length * high / 16),
            EdgeKind::Horizontal => (stride, 1, length * columns / 16),
        };
        let edge = Edge {
            samples: &mut self.window.planes[plane],
            first: at + offset * across,
            across,
            along,
            length,
            bs,
            limits: *limits,
        };
        let like_luma = plane == 0 || self.window.format.chroma == Chroma::Full;
        // Sums of eight samples of 12 bits still fit into 16 bits.
        match self.window.format.depth(plane) <= 12 {
            true => edge.filter::<i16>(like_luma),
            false => edge.filter::<i32>(like_luma),
        }
    }
}

impl<const INTERLACED: bool> Edges for WideEdges<'_, INTERLACED> {
    fn outer(
        &mut self,
        kind: EdgeKind,
        neighbour: MbAddr,
        place: (usize, Lines, usize),
        bs: [u8; 4],
    ) {
        let other = self.state.get(neighbour);
        let of_other = slice_filter(self.state, self.slices, neighbour).unwrap_or(self.slice);
        for plane in 0..self.window.format.planes() {
            let limits = self.limits(plane, other, of_other);
            self.edge(plane, kind, place, 0, bs, &limits);
        }
    }

    fn inner(&mut self, kind: EdgeKind, (first, lines): (usize, Lines), blocks: &Blocks) {
        let strengths = strengths_within::<INTERLACED>(blocks, kind);
        if strengths == [[0; 4]; 3] {
            return;
        }
        let place = (first, lines, 16);
        let format = self.window.format;
        for plane in 0..format.planes() {
            let limits = self.limits(plane, blocks.info, self.slice);
            let (columns, high) = format.mb_sizes()[plane];
            let size = match kind {
                EdgeKind::Vertical => columns,
                EdgeKind::Horizontal => high,
            };
            let like_luma = plane == 0 || format.chroma == Chroma::Full;
            for (e, bs) in (1..4).zip(strengths) {
                // The strength of an edge is that of the luma edge at the same
                // place, and small chroma planes always have the 4x4 transform.
                // So one as high as luma has edges where luma has none.
                let exists = match (like_luma, size) {
                    (true, _) => !blocks.info.transform_8x8 || e == 2,
                    (false, 8) => e == 2,
                    (false, _) => true,
                };
                if exists {
                    self.edge(plane, kind, place, e * size / 4, bs, &limits);
                }
            }
        }
    }
}

/// `alpha`, `beta` and `tC0` of 8.7.2.2 for the depth of the plane, the last one
/// for the strengths 1 to 3, and the highest sample.
#[derive(Debug, Clone, Copy)]
struct Limits {
    alpha: i32,
    beta: i32,
    tc0: [i32; 3],
    most: i32,
}

/// An edge of up to 16 samples.
struct Edge<'a> {
    samples: &'a mut [u16],
    /// The first sample behind the edge.
    first: usize,
    /// How far apart two samples are across and along the edge.
    across: usize,
    along: usize,
    length: usize,
    /// The strength of each quarter.
    bs: [u8; 4],
    limits: Limits,
}

/// Lines across the edge, one lane each.
type Lanes<T> = [T; 16];

/// A number in a lane, wide enough for what the filter adds up.
trait Lane:
    Copy
    + Default
    + Ord
    + Add<Output = Self>
    + Sub<Output = Self>
    + Shl<u32, Output = Self>
    + Shr<u32, Output = Self>
    + BitAnd<Output = Self>
    + BitOr<Output = Self>
    + Not<Output = Self>
{
    fn of(number: i32) -> Self;
    fn from_sample(sample: u16) -> Self;
    fn to_sample(self) -> u16;
}

impl Lane for i16 {
    #[inline(always)]
    fn of(number: i32) -> i16 {
        number as i16
    }

    #[inline(always)]
    fn from_sample(sample: u16) -> i16 {
        sample as i16
    }

    #[inline(always)]
    fn to_sample(self) -> u16 {
        self as u16
    }
}

impl Lane for i32 {
    #[inline(always)]
    fn of(number: i32) -> i32 {
        number
    }

    #[inline(always)]
    fn from_sample(sample: u16) -> i32 {
        sample.into()
    }

    #[inline(always)]
    fn to_sample(self) -> u16 {
        self as u16
    }
}

impl Edge<'_> {
    fn filter<T: Lane>(self, like_luma: bool) {
        match (like_luma, self.along == 1) {
            (true, true) => avx2::run(LikeLuma::<T, false>(self, PhantomData)),
            (true, false) => avx2::run(LikeLuma::<T, true>(self, PhantomData)),
            (false, true) => avx2::run(LikeChroma::<T, false>(self, PhantomData)),
            (false, false) => avx2::run(LikeChroma::<T, true>(self, PhantomData)),
        }
    }

    /// The `N` samples before the edge and those behind it, in lanes. `AREA` is
    /// 16 times as much, and `UPRIGHT` whether the edge is.
    #[inline(always)]
    fn load<T: Lane, const UPRIGHT: bool, const N: usize, const AREA: usize>(
        &self,
    ) -> [Lanes<T>; N] {
        let start = self.first - N / 2 * self.across;
        let mut lanes = [[T::default(); 16]; N];
        if UPRIGHT {
            let mut samples = [0; AREA];
            for (i, row) in samples.as_chunks_mut::<N>().0.iter_mut().enumerate().take(self.length) {
                row.copy_from_slice(&self.samples[start + i * self.along..][..N]);
            }
            // The number of a sample is that of its row and then that of its
            // column, in four bits and in some more. Four turns swap them.
            let samples = shuffled(shuffled(shuffled(shuffled(samples))));
            for (lanes, samples) in lanes.iter_mut().zip(samples.as_chunks::<16>().0) {
                *lanes = samples.map(T::from_sample);
            }
        } else {
            for (k, lanes) in lanes.iter_mut().enumerate() {
                let from = &self.samples[start + k * self.across..];
                match self.length {
                    16 => read::<T, 16>(from, lanes),
                    8 => read::<T, 8>(from, lanes),
                    _ => read::<T, 4>(from, lanes),
                }
            }
        }
        lanes
    }

    /// The reverse.
    #[inline(always)]
    fn store<T: Lane, const UPRIGHT: bool, const N: usize, const AREA: usize>(
        &mut self,
        lanes: &[Lanes<T>; N],
    ) {
        let start = self.first - N / 2 * self.across;
        if UPRIGHT {
            let mut samples = [0; AREA];
            for (samples, lanes) in samples.as_chunks_mut::<16>().0.iter_mut().zip(lanes) {
                *samples = lanes.map(T::to_sample);
            }
            for _ in 0..N.ilog2() {
                samples = shuffled(samples);
            }
            for (i, row) in samples.as_chunks::<N>().0.iter().enumerate().take(self.length) {
                self.samples[start + i * self.along..][..N].copy_from_slice(row);
            }
        } else {
            for (k, lanes) in lanes.iter().enumerate() {
                let to = &mut self.samples[start + k * self.across..];
                match self.length {
                    16 => write::<T, 16>(lanes, to),
                    8 => write::<T, 8>(lanes, to),
                    _ => write::<T, 4>(lanes, to),
                }
            }
        }
    }

    /// `tC0` of each lane, or -1 where there is nothing to filter, and all ones
    /// in those that have strength 4.
    #[inline(always)]
    fn strengths<T: Lane>(&self) -> (Lanes<T>, Lanes<T>) {
        let tc0 = self.bs.map(|bs| match bs {
            0 => T::of(-1),
            1..=3 => T::of(self.limits.tc0[usize::from(bs) - 1]),
            _ => T::default(),
        });
        let strong = self.bs.map(|bs| mask(bs > 3));
        match self.length {
            16 => (quarters::<T, 4>(tc0), quarters::<T, 4>(strong)),
            8 => (quarters::<T, 2>(tc0), quarters::<T, 2>(strong)),
            _ => (quarters::<T, 1>(tc0), quarters::<T, 1>(strong)),
        }
    }
}

// The lengths are known in these three, or the compiler makes loops for any.

/// The first lanes from the first `N` samples.
#[inline(always)]
fn read<T: Lane, const N: usize>(from: &[u16], lanes: &mut Lanes<T>) {
    let from: &[u16; N] = from.first_chunk().expect("lines as long as the edge");
    for (lane, &sample) in lanes.iter_mut().zip(from) {
        *lane = T::from_sample(sample);
    }
}

/// The reverse.
#[inline(always)]
fn write<T: Lane, const N: usize>(lanes: &Lanes<T>, to: &mut [u16]) {
    let to: &mut [u16; N] = to.first_chunk_mut().expect("lines as long as the edge");
    for (sample, &lane) in to.iter_mut().zip(lanes) {
        *sample = lane.to_sample();
    }
}

/// `N` lanes for each quarter of the edge.
#[inline(always)]
fn quarters<T: Lane, const N: usize>(of: [T; 4]) -> Lanes<T> {
    let mut lanes = [T::of(-1); 16];
    for (lanes, of) in lanes.as_chunks_mut::<N>().0.iter_mut().zip(of) {
        *lanes = [of; N];
    }
    lanes
}

/// The two halves like the halves of a pack of cards: one from each by turns.
/// The highest bit of a number in the pack becomes the lowest.
#[inline(always)]
fn shuffled<const AREA: usize>(samples: [u16; AREA]) -> [u16; AREA] {
    let mut out = [0; AREA];
    let (first, second) = samples.split_at(AREA / 2);
    for i in 0..AREA / 2 {
        out[2 * i] = first[i];
        out[2 * i + 1] = second[i];
    }
    out
}

#[inline(always)]
fn lanes<T: Lane>(of: impl Fn(usize) -> T) -> Lanes<T> {
    let mut lanes = [T::default(); 16];
    for (i, lane) in lanes.iter_mut().enumerate() {
        *lane = of(i);
    }
    lanes
}

/// `a` where the mask is all ones and `b` where it is zero.
#[inline(always)]
fn choose<T: Lane>(mask: T, a: T, b: T) -> T {
    (a & mask) | (b & !mask)
}

#[inline(always)]
fn mask<T: Lane>(condition: bool) -> T {
    match condition {
        true => T::of(-1),
        false => T::default(),
    }
}

/// All ones in the lanes where the edge is filtered: where the samples next to
/// it are close enough to come from one object.
#[inline(always)]
fn filtered<T: Lane>([tc0, p1, p0, q0, q1]: [&Lanes<T>; 5], alpha: T, beta: T) -> Lanes<T> {
    lanes(|i| {
        mask::<T>(tc0[i] >= T::default())
            & mask(apart(p0[i], q0[i]) < alpha)
            & mask(apart(p1[i], p0[i]) < beta)
            & mask(apart(q1[i], q0[i]) < beta)
    })
}

/// How far apart two samples are.
#[inline(always)]
fn apart<T: Lane>(a: T, b: T) -> T {
    (a - b).max(b - a)
}

/// Luma, and chroma of 4:4:4: up to three samples on each side change.
struct LikeLuma<'a, T, const UPRIGHT: bool>(Edge<'a>, PhantomData<T>);

impl<T: Lane, const UPRIGHT: bool> Kernel for LikeLuma<'_, T, UPRIGHT> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let mut edge = self.0;
        let (tc0, strong) = edge.strengths::<T>();
        let samples = edge.load::<T, UPRIGHT, 8, 128>();
        let limits = [edge.limits.alpha, edge.limits.beta, edge.limits.most].map(T::of);
        let [alpha, beta, most] = limits;
        let [two, four] = [2, 4].map(T::of);
        let zero = T::default();
        let [_, _, p1, p0, q0, q1, _, _] = &samples;
        let filtered = filtered([&tc0, p1, p0, q0, q1], alpha, beta);
        // Inside an object there is often nothing to do.
        if filtered.into_iter().fold(zero, |any, lane| any | lane) == zero {
            return;
        }
        let [p3, p2, p1, p0, q0, q1, q2, q3] = &samples;
        let mut out = samples;
        for i in 0..16 {
            let (p3, p2, p1, p0) = (p3[i], p2[i], p1[i], p0[i]);
            let (q0, q1, q2, q3) = (q0[i], q1[i], q2[i], q3[i]);
            let twice = |a: T| a + a;
            // Whether the side is flat, `ap` and `aq`.
            let (flat_p, flat_q) =
                (mask::<T>(apart(p2, p0) < beta), mask::<T>(apart(q2, q0) < beta));

            // 8.7.2.3.
            let tc = tc0[i] - flat_p - flat_q;
            let delta = (((q0 - p0) << 2) + (p1 - q1) + four) >> 3;
            let delta = delta.max(zero - tc).min(tc);
            let middle = (p0 + q0 + T::of(1)) >> 1;
            let step = |of: T, beyond: T| {
                of + ((beyond + middle - twice(of)) >> 1).max(zero - tc0[i]).min(tc0[i])
            };
            let weak = [
                p2,
                choose(flat_p, step(p1, p2), p1),
                (p0 + delta).max(zero).min(most),
                (q0 - delta).max(zero).min(most),
                choose(flat_q, step(q1, q2), q1),
                q2,
            ];

            // 8.7.2.4.
            let near = mask::<T>(apart(p0, q0) < (alpha >> 2) + two);
            let side = |flat: T, [a, b, c, d]: [T; 4], [e, f]: [T; 2]| {
                let all = flat & near;
                let three = b + a + e;
                [
                    choose(all, (f + twice(three) + c + four) >> 3, (twice(b) + a + f + two) >> 2),
                    choose(all, (c + three + two) >> 2, b),
                    choose(all, (twice(d + c) + c + three + four) >> 3, c),
                ]
            };
            let [sp0, sp1, sp2] = side(flat_p, [p0, p1, p2, p3], [q0, q1]);
            let [sq0, sq1, sq2] = side(flat_q, [q0, q1, q2, q3], [p0, p1]);
            let hard = [sp2, sp1, sp0, sq0, sq1, sq2];

            let before = [p2, p1, p0, q0, q1, q2];
            for k in 0..6 {
                out[k + 1][i] = choose(filtered[i], choose(strong[i], hard[k], weak[k]), before[k]);
            }
        }
        edge.store::<T, UPRIGHT, 8, 128>(&out);
    }
}

/// Smaller chroma planes: one sample on each side changes.
struct LikeChroma<'a, T, const UPRIGHT: bool>(Edge<'a>, PhantomData<T>);

impl<T: Lane, const UPRIGHT: bool> Kernel for LikeChroma<'_, T, UPRIGHT> {
    type Output = ();

    // One small loop after the other: of all in one, the compiler makes no
    // vector instructions.
    #[inline(always)]
    fn run(self) {
        let mut edge = self.0;
        let (tc0, strong) = edge.strengths::<T>();
        let mut samples = edge.load::<T, UPRIGHT, 4, 64>();
        let limits = [edge.limits.alpha, edge.limits.beta, edge.limits.most].map(T::of);
        let [alpha, beta, most] = limits;
        let [one, two, four] = [1, 2, 4].map(T::of);
        let zero = T::default();
        let [p1, p0, q0, q1] = &samples;
        let filtered = filtered([&tc0, p1, p0, q0, q1], alpha, beta);
        if filtered.into_iter().fold(zero, |any, lane| any | lane) == zero {
            return;
        }
        let delta = lanes(|i| {
            let tc = tc0[i] + one;
            let delta = (((q0[i] - p0[i]) << 2) + (p1[i] - q1[i]) + four) >> 3;
            delta.max(zero - tc).min(tc)
        });
        let weak = [
            lanes(|i| (p0[i] + delta[i]).max(zero).min(most)),
            lanes(|i| (q0[i] - delta[i]).max(zero).min(most)),
        ];
        let hard = [
            lanes(|i| (p1[i] + p1[i] + p0[i] + q1[i] + two) >> 2),
            lanes(|i| (q1[i] + q1[i] + q0[i] + p1[i] + two) >> 2),
        ];
        for (k, samples) in samples[1..3].iter_mut().enumerate() {
            let new = lanes(|i| choose(strong[i], hard[k][i], weak[k][i]));
            *samples = lanes(|i| choose(filtered[i], new[i], samples[i]));
        }
        edge.store::<T, UPRIGHT, 4, 64>(&samples);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 8.7.2.2 to 8.7.2.4 for one line of samples across an edge.
    fn by_the_book(line: &mut [i32; 8], bs: u8, limits: &Limits, like_luma: bool) {
        let [p3, p2, p1, p0, q0, q1, q2, q3] = *line;
        let Limits { alpha, beta, tc0, most } = *limits;
        let near = |a: i32, b: i32, limit: i32| (a - b).abs() < limit;
        if bs == 0 || !near(p0, q0, alpha) || !near(p1, p0, beta) || !near(q1, q0, beta) {
            return;
        }
        let (ap, aq) = (near(p2, p0, beta), near(q2, q0, beta));
        if bs < 4 {
            let tc0 = tc0[usize::from(bs) - 1];
            let tc = if like_luma { tc0 + i32::from(ap) + i32::from(aq) } else { tc0 + 1 };
            let delta = (((q0 - p0) * 4 + p1 - q1 + 4) >> 3).clamp(-tc, tc);
            line[3] = (p0 + delta).clamp(0, most);
            line[4] = (q0 - delta).clamp(0, most);
            if like_luma && ap {
                line[2] = p1 + ((p2 + ((p0 + q0 + 1) >> 1) - 2 * p1) >> 1).clamp(-tc0, tc0);
            }
            if like_luma && aq {
                line[5] = q1 + ((q2 + ((p0 + q0 + 1) >> 1) - 2 * q1) >> 1).clamp(-tc0, tc0);
            }
            return;
        }
        let flat = near(p0, q0, (alpha >> 2) + 2);
        line[3] = (2 * p1 + p0 + q1 + 2) >> 2;
        line[4] = (2 * q1 + q0 + p1 + 2) >> 2;
        if like_luma && ap && flat {
            line[3] = (p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3;
            line[2] = (p2 + p1 + p0 + q0 + 2) >> 2;
            line[1] = (2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3;
        }
        if like_luma && aq && flat {
            line[4] = (p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3;
            line[5] = (p0 + q0 + q1 + q2 + 2) >> 2;
            line[6] = (2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3;
        }
    }

    /// Edges of every length, direction and depth, with all strengths, against
    /// the formulas line by line.
    #[test]
    fn edges_are_filtered_as_the_standard_has_it() {
        const STRIDE: usize = 24;
        let mut noise = 1u32;
        let mut next = |below: i32| {
            noise = noise.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (noise >> 8) as i32 % below
        };
        let mut changed = 0;
        for round in 0..6000 {
            let depth = [8, 10, 12, 14][round % 4];
            let (upright, like_luma) = (round / 4 % 2 == 0, round / 8 % 2 == 0);
            let length = [16, 8, 4][round / 16 % 3];
            let more = depth - 8;
            let limits = Limits {
                alpha: (4 + next(252)) << more,
                beta: (2 + next(17)) << more,
                tc0: [next(14) << more, next(18) << more, next(26) << more],
                most: (1 << depth) - 1,
            };
            let bs = [(); 4].map(|()| next(5) as u8);
            // Two areas a step apart, near one end or in the middle.
            let level = [0, limits.most / 2, limits.most][next(3) as usize];
            let (rough, step) = (1 + (next(12) << more), next(40) << more);
            let (across, along) = if upright { (1, STRIDE) } else { (STRIDE, 1) };
            let first = 4 * across + 2 * along;
            let mut samples: Vec<u16> = (0..STRIDE * STRIDE)
                .map(|i| {
                    let behind = if upright { i % STRIDE >= 4 } else { i / STRIDE >= 4 };
                    let sample = level + next(2 * rough) - rough + if behind { step } else { 0 };
                    sample.clamp(0, limits.most) as u16
                })
                .collect();
            let before = samples.clone();
            let edge = Edge { samples: &mut samples, first, across, along, length, bs, limits };
            match depth <= 12 {
                true => edge.filter::<i16>(like_luma),
                false => edge.filter::<i32>(like_luma),
            }
            let mut want = before.clone();
            for i in 0..length {
                let at = |k: usize| first + i * along + k * across - 4 * across;
                let mut line = std::array::from_fn(|k| before[at(k)].into());
                by_the_book(&mut line, bs[i * 4 / length], &limits, like_luma);
                for (k, sample) in line.into_iter().enumerate() {
                    want[at(k)] = sample as u16;
                }
            }
            changed += usize::from(want != before);
            let how = format!("{round}: {depth} bits, upright {upright}, luma {like_luma}");
            assert!(samples == want, "{how}, {length} lines, {bs:?} {limits:?}");
        }
        assert!(changed > 3000, "only {changed} edges change");
    }
}
