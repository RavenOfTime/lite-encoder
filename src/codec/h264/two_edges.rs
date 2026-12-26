//! The deblocking filter for two parallel edges of a macroblock at once.
//!
//! [`super::deblock`] filters one edge at a time and explains the filter. Here
//! two edges eight luma samples apart share one pass: they are 32 lines, and
//! 32 bytes are what a register holds. Neither edge can reach the samples of
//! the other, so the order does not matter. Most macroblocks need no more than
//! that, the edge to the macroblock before them and the one in the middle.
//!
//! In chroma the two edges are four samples apart and eight lines long, so both
//! planes fit in a pass. Their samples are interleaved, and then a *lane* (one
//! byte of a register) belongs to the same quarter of the same edge in luma and
//! in chroma.
//!
//! Every choice is made by a mask, and every step is a loop of its own over
//! all lanes. That is what the compiler turns into vector instructions. The
//! whole-numbers trick in [`turn_8x8`] is the one form of turning a block on
//! its side that it handles well.

use super::deblock::EdgeKind;
use crate::avx2::{self, Kernel};

/// One sample from each of the 32 lines.
type Lanes = [u8; 32];

/// The thresholds of an edge, each repeated in all four bytes. In chroma, Cb
/// and Cr have every other byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Limits {
    pub alpha: u32,
    pub beta: u32,
    /// `tC0` where the strength is not 0.
    pub weak: u32,
    /// `tC0` where [`Strengths::coded`] is set too, at least as large.
    pub coded: u32,
}

impl Limits {
    /// The limits for both chroma planes, if these are those of one of them and
    /// `cr` are those of the other.
    #[inline(always)]
    pub fn and_cr(&self, cr: &Self) -> Self {
        let mixed = |cb: u32, cr: u32| cb & 0x00ff_00ff | cr & 0xff00_ff00;
        Self {
            alpha: mixed(self.alpha, cr.alpha),
            beta: mixed(self.beta, cr.beta),
            weak: mixed(self.weak, cr.weak),
            coded: mixed(self.coded, cr.coded),
        }
    }
}

/// The strengths along the edges of one direction, one bit for each four luma
/// samples. Bit `4 * y + x` stands for the edge at the left (or at the top) of
/// the 4x4 block in row `y` and column `x`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Strengths {
    /// Those that are not 0 and not 4.
    pub any: u16,
    /// Those of `any` that take [`Limits::coded`].
    pub coded: u16,
    /// Those with strength 4. Only the edge to another macroblock has it.
    pub strong: u16,
}

impl Strengths {
    /// Whether there is nothing to filter.
    #[inline(always)]
    pub fn are_zero(&self) -> bool {
        self.any | self.strong == 0
    }

    /// Those of other edges are added to these.
    #[inline(always)]
    pub fn add(&mut self, other: Self) {
        self.any |= other.any;
        self.coded |= other.coded;
        self.strong |= other.strong;
    }

    /// Only those of these blocks.
    #[inline(always)]
    pub fn only(&self, blocks: u16) -> Self {
        Self {
            any: self.any & blocks,
            coded: self.coded & blocks,
            strong: self.strong & blocks,
        }
    }

    /// The same for the blocks `bits` places before.
    #[inline(always)]
    pub fn moved_back(&self, bits: usize) -> Self {
        Self {
            any: self.any >> bits,
            coded: self.coded >> bits,
            strong: self.strong >> bits,
        }
    }

    /// The strengths of the four blocks behind edge `e` as numbers, if they are
    /// not those of strength 3.
    pub fn along(&self, kind: EdgeKind, e: usize) -> [u8; 4] {
        std::array::from_fn(|group| {
            let block = match kind {
                EdgeKind::Vertical => 4 * group + e,
                EdgeKind::Horizontal => 4 * e + group,
            };
            let bit = |of: u16| (of >> block & 1) as u8;
            4 * bit(self.strong) + bit(self.any) + bit(self.coded)
        })
    }
}

/// Which block each four lanes belong to if the edges are those left of the
/// blocks in columns 0 and 2. Rows 0 to 7 of both edges come first.
const BESIDE: [u32; 8] = blocks([0, 4, 2, 6, 8, 12, 10, 14]);
/// The same for the edges above the blocks in rows 0 and 2, one after the
/// other.
const ABOVE: [u32; 8] = blocks([0, 1, 2, 3, 8, 9, 10, 11]);

const fn blocks(at: [u32; 8]) -> [u32; 8] {
    let mut bits = at;
    let mut i = 0;
    while i < 8 {
        bits[i] = 1 << at[i];
        i += 1;
    }
    bits
}

/// Filters the luma edges at the blocks in columns (or rows) 0 and 2. `first` is
/// the first sample of the macroblock, and `limits` are those of the two edges.
pub fn filter_luma(
    plane: &mut [u8],
    first: usize,
    stride: usize,
    kind: EdgeKind,
    strengths: Strengths,
    limits: [&Limits; 2],
) {
    let from = match kind {
        EdgeKind::Vertical => first - 4,
        EdgeKind::Horizontal => first - 4 * stride,
    };
    let area = &mut plane[from..];
    match (kind, strengths.strong) {
        (EdgeKind::Vertical, 0) => {
            avx2::run(LumaBeside::<false> { area, stride, strengths, limits });
        }
        (EdgeKind::Vertical, _) => {
            avx2::run(LumaBeside::<true> { area, stride, strengths, limits });
        }
        (EdgeKind::Horizontal, 0) => {
            avx2::run(LumaAbove::<false> { area, stride, strengths, limits });
        }
        (EdgeKind::Horizontal, _) => {
            avx2::run(LumaAbove::<true> { area, stride, strengths, limits });
        }
    }
}

/// Filters both chroma planes where [`filter_luma`] filters luma.
pub fn filter_chroma(
    [cb, cr]: [&mut [u8]; 2],
    first: usize,
    stride: usize,
    kind: EdgeKind,
    strengths: Strengths,
    limits: [&Limits; 2],
) {
    let from = match kind {
        EdgeKind::Vertical => first - 2,
        EdgeKind::Horizontal => first - 2 * stride,
    };
    let areas = [&mut cb[from..], &mut cr[from..]];
    match (kind, strengths.strong) {
        (EdgeKind::Vertical, 0) => {
            avx2::run(ChromaBeside::<false> { areas, stride, strengths, limits });
        }
        (EdgeKind::Vertical, _) => {
            avx2::run(ChromaBeside::<true> { areas, stride, strengths, limits });
        }
        (EdgeKind::Horizontal, 0) => {
            avx2::run(ChromaAbove::<false> { areas, stride, strengths, limits });
        }
        (EdgeKind::Horizontal, _) => {
            avx2::run(ChromaAbove::<true> { areas, stride, strengths, limits });
        }
    }
}

struct LumaBeside<'a, const STRONG: bool> {
    area: &'a mut [u8],
    stride: usize,
    strengths: Strengths,
    limits: [&'a Limits; 2],
}

impl<const STRONG: bool> Kernel for LumaBeside<'_, STRONG> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Self { area, stride, strengths, limits: [a, b] } = self;
        let filter = Filter::new([a, a, b, b, a, a, b, b], strengths, &BESIDE);
        let mut lines = lines::<16, 16>(area, stride);
        let mut rows = [[0; 32]; 8];
        for (i, row) in rows.iter_mut().enumerate() {
            row[..16].copy_from_slice(lines[i]);
            row[16..].copy_from_slice(lines[i + 8]);
        }
        let columns = turn_8x8(rows.map(|row| to_quad(&row)));
        let mut s = columns.map(to_lanes);
        if filter.luma::<STRONG>(&mut s) {
            let mut filtered = columns;
            for i in if STRONG { 1..7 } else { 2..6 } {
                filtered[i] = to_quad(&s[i]);
            }
            let rows = turn_8x8(filtered);
            write_lines(&mut lines, &rows.map(to_lanes));
        }
    }
}

struct LumaAbove<'a, const STRONG: bool> {
    area: &'a mut [u8],
    stride: usize,
    strengths: Strengths,
    limits: [&'a Limits; 2],
}

impl<const STRONG: bool> Kernel for LumaAbove<'_, STRONG> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Self { area, stride, strengths, limits: [a, b] } = self;
        let filter = Filter::new([a, a, a, a, b, b, b, b], strengths, &ABOVE);
        let lines = lines::<16, 16>(area, stride);
        let mut s = [[0; 32]; 8];
        for (i, row) in s.iter_mut().enumerate() {
            row[..16].copy_from_slice(lines[i]);
            row[16..].copy_from_slice(lines[i + 8]);
        }
        if filter.luma::<STRONG>(&mut s) {
            for i in if STRONG { 1..7 } else { 2..6 } {
                lines[i].copy_from_slice(&s[i][..16]);
                lines[i + 8].copy_from_slice(&s[i][16..]);
            }
        }
    }
}

struct ChromaBeside<'a, const STRONG: bool> {
    areas: [&'a mut [u8]; 2],
    stride: usize,
    strengths: Strengths,
    limits: [&'a Limits; 2],
}

impl<const STRONG: bool> Kernel for ChromaBeside<'_, STRONG> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Self { areas: [cb, cr], stride, strengths, limits: [a, b] } = self;
        let filter = Filter::new([a, a, b, b, a, a, b, b], strengths, &BESIDE);
        let (mut cb, mut cr) = (lines::<8, 8>(cb, stride), lines::<8, 8>(cr, stride));
        let both = interleave(&cb, &cr);
        let mut rows = [[0; 32]; 4];
        for (i, row) in rows.iter_mut().enumerate() {
            row[..16].copy_from_slice(&both[i]);
            row[16..].copy_from_slice(&both[i + 4]);
        }
        let columns = turn_4x4(rows.map(|row| to_quad(&row)));
        let mut s = columns.map(to_lanes);
        if filter.chroma::<STRONG>(&mut s) {
            let [p1, _, _, q1] = columns;
            let rows = turn_4x4([p1, to_quad(&s[1]), to_quad(&s[2]), q1]);
            separate(&mut cb, &mut cr, &rows.map(to_lanes));
        }
    }
}

struct ChromaAbove<'a, const STRONG: bool> {
    areas: [&'a mut [u8]; 2],
    stride: usize,
    strengths: Strengths,
    limits: [&'a Limits; 2],
}

impl<const STRONG: bool> Kernel for ChromaAbove<'_, STRONG> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Self { areas: [cb, cr], stride, strengths, limits: [a, b] } = self;
        let filter = Filter::new([a, a, a, a, b, b, b, b], strengths, &ABOVE);
        let (cb, cr) = (lines::<8, 8>(cb, stride), lines::<8, 8>(cr, stride));
        let mut s = [[0; 32]; 4];
        for (i, row) in s.iter_mut().enumerate() {
            row[..16].copy_from_slice(&interleave_line(cb[i], cr[i]));
            row[16..].copy_from_slice(&interleave_line(cb[i + 4], cr[i + 4]));
        }
        if filter.chroma::<STRONG>(&mut s) {
            for i in 1..3 {
                separate_line(cb[i], cr[i], &s[i][..16]);
                separate_line(cb[i + 4], cr[i + 4], &s[i][16..]);
            }
        }
    }
}

/// `COUNT` lines of `N` samples, the first of which starts `area`.
#[inline(always)]
fn lines<const N: usize, const COUNT: usize>(
    area: &mut [u8],
    stride: usize,
) -> [&mut [u8; N]; COUNT] {
    let mut rest = area;
    std::array::from_fn(|i| {
        // The last line may be the last one of the plane.
        let to_next = if i + 1 < COUNT { stride } else { N };
        let (line, next) = std::mem::take(&mut rest).split_at_mut(to_next);
        rest = next;
        line.first_chunk_mut().expect("lines are longer than the edges are wide")
    })
}

/// Writes the lines back that [`LumaBeside`] reads.
///
/// A function of its own, as the two below: together with the arithmetic the
/// compiler takes the rows apart again.
#[inline(never)]
fn write_lines(lines: &mut [&mut [u8; 16]; 16], rows: &[Lanes; 8]) {
    let (upper, lower) = lines.split_at_mut(8);
    for ((upper, lower), row) in upper.iter_mut().zip(lower).zip(rows) {
        upper.copy_from_slice(&row[..16]);
        lower.copy_from_slice(&row[16..]);
    }
}

/// Lines of Cb and Cr samples in turn.
#[inline(never)]
fn interleave(cb: &[&mut [u8; 8]; 8], cr: &[&mut [u8; 8]; 8]) -> [[u8; 16]; 8] {
    let mut both = [[0; 16]; 8];
    for ((cb, cr), both) in cb.iter().zip(cr).zip(&mut both) {
        *both = interleave_line(cb, cr);
    }
    both
}

#[inline(always)]
fn interleave_line(cb: &[u8; 8], cr: &[u8; 8]) -> [u8; 16] {
    let mut both = [0; 16];
    for x in 0..8 {
        both[2 * x] = cb[x];
        both[2 * x + 1] = cr[x];
    }
    both
}

/// Writes back what [`interleave`] read, lines 0 to 3 from the first halves of
/// `rows` and the others from the second.
#[inline(never)]
fn separate(cb: &mut [&mut [u8; 8]; 8], cr: &mut [&mut [u8; 8]; 8], rows: &[Lanes; 4]) {
    for (i, (cb, cr)) in cb.iter_mut().zip(cr).enumerate() {
        separate_line(cb, cr, &rows[i % 4][i / 4 * 16..][..16]);
    }
}

#[inline(always)]
fn separate_line(cb: &mut [u8; 8], cr: &mut [u8; 8], both: &[u8]) {
    // By way of pairs, which every processor can take apart eight at a time.
    let mut pairs = [0; 8];
    for x in 0..8 {
        pairs[x] = u16::from_le_bytes([both[2 * x], both[2 * x + 1]]);
    }
    for x in 0..8 {
        cb[x] = pairs[x] as u8;
    }
    for x in 0..8 {
        cr[x] = (pairs[x] >> 8) as u8;
    }
}

/// All ones where `condition` holds, for selecting without branching.
#[inline(always)]
fn mask(condition: bool) -> u8 {
    0u8.wrapping_sub(u8::from(condition))
}

/// The mean of two samples, rounded up.
#[inline(always)]
fn mean(a: u8, b: u8) -> u8 {
    ((u16::from(a) + u16::from(b) + 1) >> 1) as u8
}

/// The lanes whose block has its bit set in `bits`, all ones for each.
#[inline(always)]
fn select(bits: u16, block: &[u32; 8]) -> Lanes {
    let mut fours = [0u32; 8];
    for i in 0..8 {
        fours[i] = if u32::from(bits) & block[i] == block[i] { !0 } else { 0 };
    }
    in_fours(fours)
}

#[inline(always)]
fn in_fours(fours: [u32; 8]) -> Lanes {
    let mut lanes = [0; 32];
    for i in 0..8 {
        lanes[4 * i..][..4].copy_from_slice(&fours[i].to_le_bytes());
    }
    lanes
}

/// What the filter of each lane depends on, besides the samples.
struct Filter {
    alpha: Lanes,
    beta: Lanes,
    tc0: Lanes,
    normal: Lanes,
    strong: Lanes,
}

impl Filter {
    #[inline(always)]
    fn new(limits: [&Limits; 8], strengths: Strengths, block: &[u32; 8]) -> Self {
        let [a, b, c, d, e, f, g, h] = limits;
        let fours = |of: fn(&Limits) -> u32| {
            in_fours([of(a), of(b), of(c), of(d), of(e), of(f), of(g), of(h)])
        };
        let (weak, full) = (fours(|limits| limits.weak), fours(|limits| limits.coded));
        let normal = select(strengths.any, block);
        let coded = select(strengths.coded, block);
        let mut tc0 = [0; 32];
        for i in 0..32 {
            tc0[i] = (weak[i] & normal[i]).max(full[i] & coded[i]);
        }
        Self {
            alpha: fours(|limits| limits.alpha),
            beta: fours(|limits| limits.beta),
            tc0,
            normal,
            strong: select(strengths.strong, block),
        }
    }

    /// Filters the samples `p3 p2 p1 p0 q0 q1 q2 q3`. Returns whether any may
    /// have changed: with `STRONG` all but the first and the last, and without
    /// only the middle four.
    #[inline(always)]
    fn luma<const STRONG: bool>(&self, s: &mut [Lanes; 8]) -> bool {
        let [p3, p2, p1, p0, q0, q1, q2, q3] = s;
        let mut any = self.normal;
        if STRONG {
            for (any, strong) in any.iter_mut().zip(&self.strong) {
                *any |= strong;
            }
        }
        let Some(on) = self.lines_to_filter([p1, p0, q0, q1], &any) else {
            return false;
        };
        let (mut near_p, mut near_q) = ([0; 32], [0; 32]);
        for i in 0..32 {
            near_p[i] = mask(p2[i].abs_diff(p0[i]) < self.beta[i]) & on[i];
            near_q[i] = mask(q2[i].abs_diff(q0[i]) < self.beta[i]) & on[i];
        }
        let (mut new_p, mut new_q) = ([[0; 32]; 3], [[0; 32]; 3]);
        if STRONG {
            let (mut far_p, mut far_q) = ([0; 32], [0; 32]);
            for i in 0..32 {
                let close = mask(p0[i].abs_diff(q0[i]) < (self.alpha[i] >> 2) + 2);
                far_p[i] = near_p[i] & close;
                far_q[i] = near_q[i] & close;
            }
            new_p = strong_side([p3, p2, p1, p0, q0, q1], &far_p);
            new_q = strong_side([q3, q2, q1, q0, p0, p1], &far_q);
        }

        // Where a line is not filtered every limit is 0, which turns the steps
        // below into "no change". Spec 8.7.2.3.
        let (mut tc, mut limit_p, mut limit_q) = ([0; 32], [0; 32], [0; 32]);
        let mut middle = [0; 32];
        for i in 0..32 {
            let normal = self.normal[i];
            limit_p[i] = self.tc0[i] & near_p[i];
            limit_q[i] = self.tc0[i] & near_q[i];
            tc[i] = (self.tc0[i] & on[i]) + (near_p[i] & normal & 1) + (near_q[i] & normal & 1);
            middle[i] = mean(p0[i], q0[i]);
        }
        let (old_p1, old_q1) = (*p1, *q1);
        move_second(p2, p1, &middle, &limit_p);
        move_second(q2, q1, &middle, &limit_q);
        move_nearest(&old_p1, p0, q0, &old_q1, &tc);

        if STRONG {
            let on = self.on_strong(&on);
            replace(p2, &new_p[0], &on);
            replace(p1, &new_p[1], &on);
            replace(p0, &new_p[2], &on);
            replace(q2, &new_q[0], &on);
            replace(q1, &new_q[1], &on);
            replace(q0, &new_q[2], &on);
        }
        true
    }

    /// Filters the samples `p1 p0 q0 q1` of both chroma planes. Returns whether
    /// the middle two may have changed.
    #[inline(always)]
    fn chroma<const STRONG: bool>(&self, s: &mut [Lanes; 4]) -> bool {
        let [p1, p0, q0, q1] = s;
        let mut any = self.normal;
        if STRONG {
            for (any, strong) in any.iter_mut().zip(&self.strong) {
                *any |= strong;
            }
        }
        let Some(on) = self.lines_to_filter([p1, p0, q0, q1], &any) else {
            return false;
        };
        let mut new = [[0; 32]; 2];
        if STRONG {
            // Spec 8-480 and 8-487.
            new = [nearest([p1, p0, q1]), nearest([q1, q0, p1])];
        }
        // Chroma always gets the +1 that luma earns conditionally.
        let mut tc = [0; 32];
        for i in 0..32 {
            tc[i] = (self.tc0[i] + 1) & on[i] & self.normal[i];
        }
        move_nearest(p1, p0, q0, q1, &tc);
        if STRONG {
            let on = self.on_strong(&on);
            replace(p0, &new[0], &on);
            replace(q0, &new[1], &on);
        }
        true
    }

    /// Those of `on` that have strength 4.
    #[inline(always)]
    fn on_strong(&self, on: &Lanes) -> Lanes {
        let mut lines = [0; 32];
        for i in 0..32 {
            lines[i] = on[i] & self.strong[i];
        }
        lines
    }

    /// Which of `lines` the filter applies to, those whose samples `p1 p0 q0 q1`
    /// differ by less than the thresholds. `None` if that is none of them. Spec
    /// 8-460.
    #[inline(always)]
    fn lines_to_filter(&self, s: [&Lanes; 4], lines: &Lanes) -> Option<Lanes> {
        let [p1, p0, q0, q1] = s;
        let mut on = [0; 32];
        for i in 0..32 {
            on[i] = mask(p0[i].abs_diff(q0[i]) < self.alpha[i])
                & mask(p1[i].abs_diff(p0[i]) < self.beta[i])
                & mask(q1[i].abs_diff(q0[i]) < self.beta[i])
                & lines[i];
        }
        (on != [0; 32]).then_some(on)
    }
}

/// Moves `p0` and `q0` towards each other by at most `tc`, spec 8-467 to
/// 8-469. No line changes where `tc` is 0.
#[inline(always)]
fn move_nearest(p1: &Lanes, p0: &mut Lanes, q0: &mut Lanes, q1: &Lanes, tc: &Lanes) {
    for i in 0..32 {
        // The step is ((q0 - p0) * 4 + (p1 - q1) + 4) >> 3, and here it is
        // worked out without a number that needs more than a byte. With d for
        // q0 - p0 it is the half of d + 1 + (p1 - q1) / 4, everything rounded
        // down. `half` is d / 2 + 128, `odd` what that lost, and `quarter` is
        // (p1 - q1) / 4 + 64. Where the sum leaves the range of a byte, the
        // step is far beyond `tc`, which is at most 27.
        let half = mean(q0[i], !p0[i]);
        let odd = (q0[i] ^ p0[i]) & 1;
        let quarter = mean(p1[i], !q1[i]) >> 1;
        let step = half.saturating_add(mean(quarter, odd)).saturating_sub(32);
        let step = step.max(128 - tc[i]).min(128 + tc[i]);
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
fn move_second(x2: &Lanes, x1: &mut Lanes, middle: &Lanes, limit: &Lanes) {
    for i in 0..32 {
        let target = mean(x2[i], middle[i]) - ((x2[i] ^ middle[i]) & 1);
        let (low, high) = (x1[i].saturating_sub(limit[i]), x1[i].saturating_add(limit[i]));
        x1[i] = target.max(low).min(high);
    }
}

/// The three samples nearest the edge on one side, farthest first, after the
/// strong filter. The names are those of the `p` side.
///
/// Lines of `far` change all three, spec 8-477 to 8-479, and the others only
/// the nearest one, spec 8-480.
#[inline(always)]
fn strong_side(s: [&Lanes; 6], far: &Lanes) -> [Lanes; 3] {
    let [p3, p2, p1, p0, q0, q1] = s;
    let mut new = [[0; 32]; 3];
    for i in 0..32 {
        let [p3, p2, p1, p0, q0] = [p3[i], p2[i], p1[i], p0[i], q0[i]].map(u16::from);
        new[0][i] = ((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3) as u8;
    }
    for i in 0..32 {
        let [p2, p1, p0, q0] = [p2[i], p1[i], p0[i], q0[i]].map(u16::from);
        new[1][i] = ((p2 + p1 + p0 + q0 + 2) >> 2) as u8;
    }
    for i in 0..32 {
        let [p2, p1, p0, q0, q1] = [p2[i], p1[i], p0[i], q0[i], q1[i]].map(u16::from);
        new[2][i] = ((p2 + 2 * (p1 + p0 + q0) + q1 + 4) >> 3) as u8;
    }
    let near = nearest([p1, p0, q1]);
    for i in 0..32 {
        new[0][i] = new[0][i] & far[i] | p2[i] & !far[i];
        new[1][i] = new[1][i] & far[i] | p1[i] & !far[i];
        new[2][i] = new[2][i] & far[i] | near[i] & !far[i];
    }
    new
}

/// `(2 * p1 + p0 + q1 + 2) >> 2` from the samples `p1 p0 q1`.
#[inline(always)]
fn nearest([p1, p0, q1]: [&Lanes; 3]) -> Lanes {
    let mut new = [0; 32];
    for i in 0..32 {
        // Half of p0 + q1, rounded down, loses nothing that matters.
        let sum = mean(p0[i], q1[i]) - ((p0[i] ^ q1[i]) & 1);
        new[i] = mean(p1[i], sum);
    }
    new
}

/// Puts `new` where `on` is set.
#[inline(always)]
fn replace(old: &mut Lanes, new: &Lanes, on: &Lanes) {
    for i in 0..32 {
        old[i] = new[i] & on[i] | old[i] & !on[i];
    }
}

/// The lanes as four numbers, the first lane in the lowest byte.
type Quad = [u64; 4];

#[inline(always)]
fn to_quad(lanes: &Lanes) -> Quad {
    let mut quad = [0; 4];
    for i in 0..4 {
        quad[i] = u64::from_le_bytes(*lanes[8 * i..].first_chunk().expect("eight of 32"));
    }
    quad
}

#[inline(always)]
fn to_lanes(quad: Quad) -> Lanes {
    let mut lanes = [0; 32];
    for i in 0..4 {
        lanes[8 * i..][..8].copy_from_slice(&quad[i].to_le_bytes());
    }
    lanes
}

const LOW_BYTES: u64 = 0x00ff_00ff_00ff_00ff;
const LOW_PAIRS: u64 = 0x0000_ffff_0000_ffff;
const LOW_WORDS: u64 = 0x0000_0000_ffff_ffff;

/// Swaps the high half of every `2 * bits` wide field of `a` with the low half
/// of the same field of `b`: one step of turning a block of samples on its
/// side with whole registers. `low` marks the low halves.
///
/// There is a way with fewer operations, but its steps wait for each other. A
/// chain that long is more than the compiler looks through, and it falls back
/// to one number at a time.
#[inline(always)]
fn exchange(a: &mut Quad, b: &mut Quad, bits: u32, low: u64) {
    for i in 0..4 {
        let (x, y) = (a[i], b[i]);
        a[i] = x & low | (y & low) << bits;
        b[i] = x >> bits & low | y & !low;
    }
}

/// Turns eight lines of eight samples into eight columns, or back, in each of
/// the four blocks.
#[inline(always)]
fn turn_8x8([mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h]: [Quad; 8]) -> [Quad; 8] {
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

/// The same for blocks of four lines of four *pairs* of samples.
#[inline(always)]
fn turn_4x4([mut a, mut b, mut c, mut d]: [Quad; 4]) -> [Quad; 4] {
    exchange(&mut a, &mut c, 32, LOW_WORDS);
    exchange(&mut b, &mut d, 32, LOW_WORDS);
    exchange(&mut a, &mut b, 16, LOW_PAIRS);
    exchange(&mut c, &mut d, 16, LOW_PAIRS);
    [a, b, c, d]
}

#[cfg(test)]
mod tests {
    use super::super::deblock::{filter_chroma_edges, filter_luma_edge, Edge, Thresholds};
    use super::*;

    const STRIDE: usize = 29;
    const LINES: usize = 24;
    /// Where the macroblock starts.
    const AT: usize = 4;
    type Plane = [u8; STRIDE * LINES];

    /// Two edges at once must give what filtering first one and then the other
    /// line by line gives.
    ///
    /// Samples are noise around a level, so that some lines pass each threshold
    /// and some do not. An edge with one strength for every line takes the
    /// line-by-line path of [`super::super::deblock`].
    #[test]
    fn two_edges_match_line_by_line_filtering() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move |n: u32| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 33) as u32 % n
        };
        let mut changed = [[0u32; 2]; 2];
        for round in 0..20_000 {
            let (spread, level) = (1 + next(40), next(256));
            let mut noise = || -> Plane {
                std::array::from_fn(|_| {
                    (level + next(spread)).saturating_sub(spread / 2).min(255) as u8
                })
            };
            let planes = [noise(), noise(), noise()];
            let kind = [EdgeKind::Vertical, EdgeKind::Horizontal][round % 2];
            // The two edges and their blocks.
            let line = |e: usize| match kind {
                EdgeKind::Vertical => 0x1111 << e,
                EdgeKind::Horizontal => 0x000f << (4 * e),
            };
            let strong = next(3) == 0;
            let any = (next(1 << 16) | next(1 << 16)) as u16 & (line(0) | line(2));
            let any = if strong { any & !line(0) } else { any };
            let strengths = Strengths {
                any,
                coded: any & next(1 << 16) as u16,
                strong: if strong { line(0) } else { 0 },
            };
            // An edge of a macroblock with intra samples has strength 3 instead
            // of 1 and 2.
            let intra = [next(4) == 0, next(4) == 0];
            let thresholds: [[Thresholds; 2]; 3] = std::array::from_fn(|_| {
                [0; 2].map(|_: i32| Thresholds::new(next(52) as i32, 0, next(13) as i32 - 6))
            });
            let limits = |plane: usize| -> [Limits; 2] {
                std::array::from_fn(|e| {
                    thresholds[plane][e].limits(if intra[e] { [3, 3] } else { [1, 2] })
                })
            };
            let luma = limits(0);
            let ([cb0, cb1], [cr0, cr1]) = (limits(1), limits(2));
            let chroma = [cb0.and_cr(&cr0), cb1.and_cr(&cr1)];

            let mut want = planes;
            let [y, cb, cr] = &mut want;
            for e in 0..2 {
                let bs = strengths.along(kind, 2 * e);
                let bs = bs.map(|bs| if intra[e] && (1..4).contains(&bs) { 3 } else { bs });
                let place = |size: usize| match kind {
                    EdgeKind::Vertical => (AT + e * size / 2, AT),
                    EdgeKind::Horizontal => (AT, AT + e * size / 2),
                };
                let ((x, y_of), lines) = (place(16), bs.map(|bs| [bs; 4]));
                let edge = Edge { kind, x, y: y_of, length: 16, bs: lines.as_flattened() };
                filter_luma_edge(y, STRIDE, &edge, &thresholds[0][e]);
                let ((x, y_of), lines) = (place(8), bs.map(|bs| [bs; 2]));
                let edge = Edge { kind, x, y: y_of, length: 8, bs: lines.as_flattened() };
                filter_chroma_edges([cb, cr], STRIDE, &edge, [&thresholds[1][e], &thresholds[2][e]]);
            }

            for avx2 in [false, true] {
                let mut found = planes;
                run(&mut found, kind, strengths, [&luma, &chroma], avx2);
                assert_eq!(found[0], want[0], "round {round} luma {kind:?} {strengths:?} {avx2}");
                assert_eq!(found[1], want[1], "round {round} Cb {kind:?} {strengths:?} {avx2}");
                assert_eq!(found[2], want[2], "round {round} Cr {kind:?} {strengths:?} {avx2}");
            }
            changed[0][usize::from(strong)] += u32::from(want[0] != planes[0]);
            changed[1][usize::from(strong)] += u32::from(want[1..] != planes[1..]);
        }
        // The comparison means nothing if the filters rarely ran.
        assert!(
            changed.iter().all(|[normal, strong]| *normal > 4_000 && *strong > 2_000),
            "filtered {changed:?} of 20000"
        );
    }

    /// Runs the kernels on whole planes, the version for every processor or
    /// the one that is picked here.
    fn run(
        planes: &mut [Plane; 3],
        kind: EdgeKind,
        strengths: Strengths,
        [luma, chroma]: [&[Limits; 2]; 2],
        avx2: bool,
    ) {
        fn go<K: Kernel<Output = ()>>(kernel: K, avx2: bool) {
            if avx2 { avx2::run(kernel) } else { kernel.run() }
        }
        let [y, cb, cr] = planes;
        let (stride, start) = (STRIDE, AT * STRIDE + AT);
        // The areas end where the edges do.
        let (luma_first, chroma_first) = match kind {
            EdgeKind::Vertical => (start - 4, start - 2),
            EdgeKind::Horizontal => (start - 4 * STRIDE, start - 2 * STRIDE),
        };
        let area = &mut y[luma_first..][..15 * STRIDE + 16];
        let areas = [cb, cr].map(|plane| &mut plane[chroma_first..][..7 * STRIDE + 8]);
        let luma = luma.each_ref();
        let limits = chroma.each_ref();
        match (kind, strengths.strong != 0) {
            (EdgeKind::Vertical, false) => {
                go(LumaBeside::<false> { area, stride, strengths, limits: luma }, avx2);
                go(ChromaBeside::<false> { areas, stride, strengths, limits }, avx2);
            }
            (EdgeKind::Vertical, true) => {
                go(LumaBeside::<true> { area, stride, strengths, limits: luma }, avx2);
                go(ChromaBeside::<true> { areas, stride, strengths, limits }, avx2);
            }
            (EdgeKind::Horizontal, false) => {
                go(LumaAbove::<false> { area, stride, strengths, limits: luma }, avx2);
                go(ChromaAbove::<false> { areas, stride, strengths, limits }, avx2);
            }
            (EdgeKind::Horizontal, true) => {
                go(LumaAbove::<true> { area, stride, strengths, limits: luma }, avx2);
                go(ChromaAbove::<true> { areas, stride, strengths, limits }, avx2);
            }
        }
    }
}
