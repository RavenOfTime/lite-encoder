//! Loop restoration (7.17): the Wiener filter and the self guided filter.
//!
//! The specification filters 4x4 blocks. The result does not depend on that,
//! so this goes by stripe and restoration unit. A stripe is 64 luma rows; it
//! sees two rows above and two below itself as they were before CDEF.

use super::frame::{Plane, RestorationUnit, RestorationUnits};
use super::lanes::{lines, row_by_row};
use super::sample::{Depth, Sample};
use crate::avx2::{self, Kernel};

/// `Sgr_Params` (7.17.3): radius and strength of both passes.
pub const SGR_PARAMS: [[(u8, u32); 2]; 16] = [
    [(2, 12), (1, 4)],
    [(2, 15), (1, 6)],
    [(2, 18), (1, 8)],
    [(2, 21), (1, 9)],
    [(2, 24), (1, 10)],
    [(2, 29), (1, 11)],
    [(2, 36), (1, 12)],
    [(2, 45), (1, 13)],
    [(2, 56), (1, 14)],
    [(2, 68), (1, 15)],
    [(0, 0), (1, 5)],
    [(0, 0), (1, 8)],
    [(0, 0), (1, 11)],
    [(0, 0), (1, 14)],
    [(2, 30), (0, 0)],
    [(2, 75), (0, 0)],
];

/// `SGRPROJ_RST_BITS`, `SGRPROJ_PRJ_BITS`, `SGRPROJ_MTABLE_BITS`,
/// `SGRPROJ_SGR_BITS` and `SGRPROJ_RECIP_BITS` (3).
const SGRPROJ_RST_BITS: u32 = 4;
const SGRPROJ_PRJ_BITS: u32 = 7;
const SGRPROJ_MTABLE_BITS: u32 = 20;
const SGRPROJ_SGR_BITS: u32 = 8;
const SGRPROJ_RECIP_BITS: u32 = 12;

/// `a2` of the box filter process for each value of `z`.
static A2: [u16; 256] = {
    let mut table = [0; 256];
    let mut z = 0;
    while z < 256 {
        table[z] = match z {
            0 => 1,
            255 => 256,
            _ => (((z << SGRPROJ_SGR_BITS) + z / 2) / (z + 1)) as u16,
        };
        z += 1;
    }
    table
};

/// How far both filters look past the samples they change.
const BORDER: usize = 3;
/// The most rows in a stripe.
const STRIPE: usize = 64;

/// The buffers of the filters.
pub struct Buffers<S> {
    /// A stripe with `BORDER` more samples on every side: what
    /// `get_source_sample()` (7.17.6) gives for all of it.
    samples: Vec<S>,
    stride: usize,
    /// `StripeNum` and the rows of that stripe.
    number: usize,
    rows: (usize, usize),
    strip: Box<Strip>,
    boxes: Box<Boxes>,
}

impl<S> Default for Buffers<S> {
    fn default() -> Self {
        let strip = Strip {
            source: [[[0; STRIP + 16]; STRIP_ROWS]; 2],
            rows: [[[0; STRIP]; STRIP_ROWS]; 2],
        };
        let boxes = Boxes {
            samples: [[0; WIDEST]; STRIP_ROWS],
            squares: [[0; WIDEST]; STRIP_ROWS],
            sums: [[0; WIDER]; STRIP_ROWS],
            square_sums: [[0; WIDER]; STRIP_ROWS],
            a: [[[0; WIDE]; STRIPE + 2]; 3],
            b: [[[0; WIDE]; STRIPE + 2]; 3],
        };
        Buffers {
            samples: Vec::new(),
            stride: 0,
            number: 0,
            rows: (0, 0),
            strip: Box::new(strip),
            boxes: Box::new(boxes),
        }
    }
}

/// The rows of a stripe.
#[derive(Debug, Clone, Copy)]
pub struct Stripe<'a, S> {
    /// `StripeNum`.
    pub number: usize,
    /// `StripeStartY` and one more than `StripeEndY`, no further than the
    /// picture goes.
    pub rows: (usize, usize),
    /// The two rows above and below the stripe as they were before CDEF. A
    /// stripe sees them instead of those that CDEF changed. They don't matter
    /// where the picture ends.
    pub above: [&'a [S]; 2],
    pub below: [&'a [S]; 2],
}

impl<S: Sample> Buffers<S> {
    /// The get source sample process (7.17.6) for all of a stripe.
    pub fn load(&mut self, plane: &Plane<S>, stripe: &Stripe<S>) {
        let width = plane.width;
        let (start, end) = stripe.rows;
        (self.number, self.rows) = (stripe.number, stripe.rows);
        // Strips may reach past the last column.
        self.stride = width + STRIP + 16;
        self.samples.resize(self.stride * (STRIPE + 2 * BORDER), S::default());
        let lines = self.samples.chunks_exact_mut(self.stride);
        for (i, line) in lines.take(end - start + 2 * BORDER).enumerate() {
            // Row start + i - 3, first kept inside the picture.
            let y = (start + i).saturating_sub(BORDER).min(plane.height - 1);
            let row = if y < start {
                // The third row above is the second one again.
                stripe.above[(y + 2).saturating_sub(start)]
            } else if y >= end {
                stripe.below[(y - end).min(1)]
            } else {
                plane.row(y)
            };
            line[BORDER..][..width].copy_from_slice(&row[..width]);
            line[..BORDER].fill(row[0]);
            line[BORDER + width..].fill(row[width - 1]);
        }
    }
}

/// The loop restoration process (7.17) for the stripe that `buffers` holds. The
/// results go into the same rows of `plane`.
pub fn restore<S: Sample>(
    plane: &mut Plane<S>,
    units: &RestorationUnits,
    unit_size: usize,
    sub_y: usize,
    depth: Depth<S>,
    buffers: &mut Buffers<S>,
) {
    let width = plane.width;
    let (start, end) = buffers.rows;
    for (i, unit) in units_of(units, unit_size, buffers.number, sub_y).iter().enumerate() {
        let from = i * unit_size;
        let to = if i + 1 == units.cols { width } else { from + unit_size };
        let area = Area { x: from, w: to - from, h: end - start };
        let (at, stride) = (plane.at(from, start), plane.stride);
        let target = &mut plane.data[at..];
        match unit {
            RestorationUnit::None => {}
            RestorationUnit::Wiener(taps) => {
                wiener(buffers, area, taps, depth, target, stride);
            }
            RestorationUnit::SelfGuided { set, xqd } => {
                self_guided(buffers, area, (*set, *xqd), depth, target, stride);
            }
        }
    }
}

/// The units that stripe `number` lies in.
fn units_of(
    units: &RestorationUnits,
    unit_size: usize,
    number: usize,
    sub_y: usize,
) -> &[RestorationUnit] {
    let row = ((64 * number) >> sub_y) / unit_size;
    &units.units[row.min(units.rows - 1) * units.cols..][..units.cols]
}

/// Whether any of the units that stripe `number` lies in is filtered.
pub fn has_units(
    units: &RestorationUnits,
    unit_size: usize,
    number: usize,
    sub_y: usize,
) -> bool {
    units_of(units, unit_size, number, sub_y).iter().any(|unit| *unit != RestorationUnit::None)
}

/// The part of a stripe that belongs to one unit.
#[derive(Debug, Clone, Copy)]
struct Area {
    x: usize,
    w: usize,
    h: usize,
}

/// The Wiener coefficient process (7.17.5).
fn wiener_filter(coded: &[i8; 3]) -> [i32; 7] {
    let c = coded.map(i32::from);
    [c[0], c[1], c[2], 128 - 2 * (c[0] + c[1] + c[2]), c[2], c[1], c[0]]
}

/// How many columns the Wiener filter works on at a time.
const STRIP: usize = 32;
/// Rows of a strip and those above and below it.
const STRIP_ROWS: usize = STRIPE + 2 * BORDER;
type Row = [i16; STRIP];

/// A row of samples as the filter along it sees them.
type LongRow<T> = [T; STRIP + 16];

/// What the Wiener filter keeps of a strip, in two parts for [`Taps::apply`]:
/// the high ones and the low ones. All rows are aligned like the whole.
#[repr(align(64))]
struct Strip {
    source: [[LongRow<i16>; STRIP_ROWS]; 2],
    /// The rows after the filter along them.
    rows: [[Row; STRIP_ROWS]; 2],
}

/// The Wiener filter process (7.17.4): rows first, then columns, on strips of
/// [`STRIP`] columns.
fn wiener<S: Sample>(
    buffers: &mut Buffers<S>,
    area: Area,
    taps: &[[i8; 3]; 2],
    depth: Depth<S>,
    out: &mut [S],
    stride: usize,
) {
    avx2::run(Wiener {
        // The filter starts 3 samples to the left, which is where the line
        // starts for x = 0.
        samples: &buffers.samples[area.x..],
        samples_stride: buffers.stride,
        out,
        stride,
        size: (area.w, area.h),
        taps: [&taps[0], &taps[1]].map(wiener_filter),
        depth,
        strip: &mut buffers.strip,
    });
}

struct Wiener<'a, S> {
    samples: &'a [S],
    samples_stride: usize,
    out: &'a mut [S],
    stride: usize,
    size: (usize, usize),
    /// For the columns and for the rows.
    taps: [[i32; 7]; 2],
    depth: Depth<S>,
    strip: &'a mut Strip,
}

impl<S: Sample> Kernel for Wiener<'_, S> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let (w, h) = self.size;
        let depth = self.depth;
        // InterRound0 and InterRound1 (7.11.3.2).
        let (round0, round1) = if depth.bits() == 12 { (5, 9) } else { (3, 11) };
        // The rows are kept `offset` lower than in the specification, so that
        // their limits are the same above and below 0. They have 13 bits with
        // the sign for samples of 8 bits, and 15 for others. The columns put it
        // back.
        let offset = 1 << (u32::from(depth.bits()) + 7 - round0 - 1);
        let row_bits = if S::IS_SMALL { 13 } else { 15 };
        let along = Taps::new(self.taps[1], -offset << round0, depth.above_8(), round0);
        let down = Taps::new(self.taps[0], offset << 7, row_bits - 8, round1);
        let Strip { source, rows } = self.strip;
        let count = h + 2 * BORDER;
        let source = source.each_mut().map(|rows| &mut rows[..count]);
        let [high, low] = source;
        let [high_rows, low_rows] = rows.each_mut().map(|rows| &mut rows[..count]);
        for x in (0..w).step_by(STRIP) {
            // One step for all rows, then the next: samples that are read again
            // at once, but from other places, would have to wait for the store.
            let from = lines::<S, { STRIP + 16 }>(&self.samples[x..], self.samples_stride);
            for ((high, low), from) in high.iter_mut().zip(&mut *low).zip(from) {
                split_samples(from, along.split, high, low);
            }
            let out = high_rows.iter_mut().zip(&mut *low_rows);
            for ((high, low), (high_row, low_row)) in high.iter().zip(&*low).zip(out) {
                row_by_row();
                let [high, low] = [high, low].map(|line| -> [&Row; 7] {
                    std::array::from_fn(|i| line[i..].first_chunk().expect("i is 6 at most"))
                });
                let row = if S::IS_SMALL { along.apply_high(high) } else { along.apply(high, low) };
                for i in 0..STRIP {
                    high_row[i] = row[i] >> (down.split & 15);
                    low_row[i] = row[i] & ((1 << (down.split & 15)) - 1);
                }
            }
            let count = STRIP.min(w - x);
            let windows = high_rows.array_windows().zip(low_rows.array_windows());
            for (y, (high, low)) in windows.enumerate() {
                row_by_row();
                let row = down.apply(high.each_ref(), low.each_ref());
                let mut samples = [S::default(); STRIP];
                for (sample, value) in samples.iter_mut().zip(&row) {
                    *sample = depth.clip(*value);
                }
                let out = &mut self.out[y * self.stride + x..];
                match out.first_chunk_mut::<STRIP>() {
                    Some(out) if count == STRIP => {
                        let halves = out.as_chunks_mut::<32>().0.iter_mut();
                        for (out, samples) in halves.zip(samples.as_chunks().0) {
                            // Without this it is a call, the same as below.
                            row_by_row();
                            *out = *samples;
                        }
                    }
                    _ => out[..count].copy_from_slice(&samples[..count]),
                }
            }
        }
    }
}

/// Takes the lowest `bits` of samples apart. Those of 8 bits have none.
#[inline(always)]
fn split_samples<S: Sample>(
    from: &LongRow<S>,
    bits: u32,
    high: &mut LongRow<i16>,
    low: &mut LongRow<i16>,
) {
    let chunks = high.as_chunks_mut::<16>().0.iter_mut().zip(low.as_chunks_mut::<16>().0);
    for (from, (high, low)) in from.as_chunks::<16>().0.iter().zip(chunks) {
        row_by_row();
        let mut wide = [0; 16];
        for (wide, sample) in wide.iter_mut().zip(from) {
            *wide = sample.to_i16();
        }
        if S::IS_SMALL {
            *high = wide;
            continue;
        }
        for i in 0..16 {
            high[i] = wide[i] >> (bits & 15);
            low[i] = wide[i] & ((1 << (bits & 15)) - 1);
        }
    }
}

/// A filter of seven taps that is the same from both ends, with what is added
/// to its sum and the shift that follows: `Round2( sum + add, shift )`.
///
/// It works in 16 bits, though the sum has up to 23. For that the values come
/// in two parts: `value >> split`, which has 8 bits, and the `split` bits below
/// those. The factor in the middle is 128 less twice the sum of the three on one
/// side, so without the 128 the sum of the high parts is at most 510 times what
/// the factors above 0 or those below 0 add up to on one side, which is 64 at
/// most. The 128 come in with an addition that stops at the limits of 16 bits,
/// and results beyond those are beyond the limits of the rows and of samples
/// too: for the rows the limits are even the same.
///
/// The bits of the low parts that `split` takes off don't matter, since no
/// other part of the sum has any.
struct Taps {
    factors: [i16; 4],
    add: i16,
    split: u32,
    shift: u32,
}

impl Taps {
    fn new(taps: [i32; 7], add: i32, split: u32, shift: u32) -> Self {
        let factors = std::array::from_fn(|i| taps[i] as i16);
        let add = (add + (1 << shift >> 1)) >> split;
        Taps { factors, add: add as i16, split, shift: shift - split }
    }

    /// Filters one row of a strip from the high and the low parts of the lines
    /// around it.
    #[inline(always)]
    fn apply(&self, high: [&Row; 7], low: [&Row; 7]) -> Row {
        let mut row = [0; STRIP];
        for (i, out) in row.iter_mut().enumerate() {
            let low = self.sum(low, i, 0) >> (self.split & 15);
            *out = self.finish(high, i, low);
        }
        row
    }

    /// The same without low parts.
    #[inline(always)]
    fn apply_high(&self, high: [&Row; 7]) -> Row {
        let mut row = [0; STRIP];
        for (i, out) in row.iter_mut().enumerate() {
            *out = self.finish(high, i, 0);
        }
        row
    }

    #[inline(always)]
    fn finish(&self, high: [&Row; 7], i: usize, low: i16) -> i16 {
        let middle = (high[3][i] << 7).wrapping_add(self.add).wrapping_add(low);
        self.sum(high, i, 128).saturating_add(middle) >> (self.shift & 15)
    }

    /// The sum of the products at place `i`, with a factor in the middle that is
    /// `less` than it should be. The outer lines have the same factors in pairs,
    /// so they are added first.
    #[inline(always)]
    fn sum(&self, [a, b, c, d, e, f, g]: [&Row; 7], i: usize, less: i16) -> i16 {
        let [outer, second, third, middle] = self.factors;
        let sum = a[i].wrapping_add(g[i]).wrapping_mul(outer);
        let sum = sum.wrapping_add(b[i].wrapping_add(f[i]).wrapping_mul(second));
        let sum = sum.wrapping_add(c[i].wrapping_add(e[i]).wrapping_mul(third));
        sum.wrapping_add(d[i].wrapping_mul(middle - less))
    }
}

/// How many columns the self guided filter works on at a time, those with one
/// more on each side, and the samples that the boxes around those need. The
/// last two are rounded up.
const WIDE: usize = 64;
const WIDER: usize = WIDE + 8;
const WIDEST: usize = WIDER + 8;

/// What the self guided filter keeps of a strip.
#[repr(align(64))]
struct Boxes {
    /// The samples and their squares.
    samples: [[i16; WIDEST]; STRIP_ROWS],
    squares: [[u32; WIDEST]; STRIP_ROWS],
    /// The sums of as many in a row as a box has columns.
    sums: [[u16; WIDER]; STRIP_ROWS],
    square_sums: [[u32; WIDER]; STRIP_ROWS],
    /// Sums of three neighbours in a line of `A` and of `B`, with the weights of
    /// [`FIRST`], [`OUTER`] and [`MIDDLE`]. Line `i` is for row `i - 1`, and only
    /// the samples of the strip count.
    a: [[[i16; WIDE]; STRIPE + 2]; 3],
    b: [[[i32; WIDE]; STRIPE + 2]; 3],
}

/// The weights of a line of `A` or `B` are 5, 6, 5 in the first pass. In the
/// second one they are 3, 4, 3 above and below a sample, and 4, 4, 4 in its own
/// line.
const FIRST: usize = 0;
const OUTER: usize = 1;
const MIDDLE: usize = 2;

/// The self guided filter process (7.17.2).
fn self_guided<S: Sample>(
    buffers: &mut Buffers<S>,
    area: Area,
    (set, xqd): (u8, [i8; 2]),
    depth: Depth<S>,
    out: &mut [S],
    stride: usize,
) {
    let [first, second] = SGR_PARAMS[usize::from(set)];
    let [w0, w1] = xqd.map(i32::from);
    let w2 = (1 << SGRPROJ_PRJ_BITS) - w0 - w1;
    avx2::run(SelfGuided {
        samples: &buffers.samples[area.x..],
        samples_stride: buffers.stride,
        out,
        stride,
        size: (area.w, area.h),
        // A pass that isn't there gives the samples as they are.
        passes: [(first, w0), (second, w2)]
            .map(|((radius, eps), weight)| (radius != 0).then_some((eps, weight))),
        depth,
        boxes: &mut buffers.boxes,
    });
}

struct SelfGuided<'a, S> {
    /// From three rows above and three columns left of the first sample on.
    samples: &'a [S],
    samples_stride: usize,
    out: &'a mut [S],
    stride: usize,
    size: (usize, usize),
    /// The strength of each pass, and what it weighs. The first one has the
    /// radius 2, the second one 1.
    passes: [Option<(u32, i32)>; 2],
    depth: Depth<S>,
    boxes: &'a mut Boxes,
}

impl<S: Sample> Kernel for SelfGuided<'_, S> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Self { samples, samples_stride, out, stride, size, passes, depth, boxes } = self;
        let (w, h) = size;
        let count = h + 2 * BORDER;
        for x in (0..w).step_by(WIDE) {
            let rows = boxes.samples.iter_mut().zip(&mut boxes.squares);
            for (i, (row, squares)) in rows.enumerate().take(count) {
                // A strip may reach further than the rows, but never in the part
                // that counts.
                let from = &samples[i * samples_stride + x..];
                let from = &from[..from.len().min(WIDEST)];
                match from.first_chunk::<WIDEST>() {
                    Some(from) => widen(from, row),
                    None => {
                        for (to, from) in row.iter_mut().zip(from) {
                            *to = from.to_i16();
                        }
                    }
                }
                for (square, &sample) in squares.iter_mut().zip(&*row) {
                    *square = (i32::from(sample) * i32::from(sample)) as u32;
                }
            }
            if let Some((eps, _)) = passes[0] {
                boxes.sum_up::<S, 2, 5>(h, eps, depth);
            }
            if let Some((eps, _)) = passes[1] {
                boxes.sum_up::<S, 1, 3>(h, eps, depth);
            }
            let count = WIDE.min(w - x);
            for y in 0..h {
                row_by_row();
                let source: &[i16; WIDE] =
                    boxes.samples[y + BORDER][BORDER..].first_chunk().expect("a row is longer");
                let mut sums = [1 << (SGRPROJ_RST_BITS + SGRPROJ_PRJ_BITS - 1); WIDE];
                for (sum, &sample) in sums.iter_mut().zip(source) {
                    *sum += i32::from(sample) << (SGRPROJ_RST_BITS + SGRPROJ_PRJ_BITS);
                }
                let bits = SGRPROJ_SGR_BITS - SGRPROJ_RST_BITS;
                let Boxes { a, b, .. } = &*boxes;
                if let Some((_, weight)) = passes[0] {
                    // Even rows lie between two that have `A` and `B`, others on
                    // one.
                    let filtered = if y & 1 == 0 {
                        let a = [&a[FIRST][y], &a[FIRST][y + 2]];
                        weigh(a, [&b[FIRST][y], &b[FIRST][y + 2]], source, bits + 5)
                    } else {
                        weigh([&a[FIRST][y + 1]], [&b[FIRST][y + 1]], source, bits + 4)
                    };
                    add_difference(&filtered, source, weight, depth, &mut sums);
                }
                if let Some((_, weight)) = passes[1] {
                    let a = [&a[OUTER][y], &a[MIDDLE][y + 1], &a[OUTER][y + 2]];
                    let b = [&b[OUTER][y], &b[MIDDLE][y + 1], &b[OUTER][y + 2]];
                    let filtered = weigh(a, b, source, bits + 5);
                    add_difference(&filtered, source, weight, depth, &mut sums);
                }
                let mut row = [S::default(); WIDE];
                for (sample, sum) in row.iter_mut().zip(&sums) {
                    *sample = depth.clip_wide(sum >> (SGRPROJ_RST_BITS + SGRPROJ_PRJ_BITS));
                }
                out[y * stride + x..][..count].copy_from_slice(&row[..count]);
            }
        }
    }
}

#[inline(always)]
fn widen<S: Sample, const N: usize>(from: &[S; N], to: &mut [i16; N]) {
    for (from, to) in from.as_chunks::<16>().0.iter().zip(to.as_chunks_mut::<16>().0) {
        row_by_row();
        let mut wide = [0; 16];
        for (wide, sample) in wide.iter_mut().zip(from) {
            *wide = sample.to_i16();
        }
        *to = wide;
    }
}

/// Adds how far a pass moves the samples, times its weight.
#[inline(always)]
fn add_difference<S: Sample>(
    filtered: &[i32; WIDE],
    source: &[i16; WIDE],
    weight: i32,
    depth: Depth<S>,
    sums: &mut [i32; WIDE],
) {
    if depth.bits() == 12 {
        for i in 0..WIDE {
            sums[i] += (filtered[i] - (i32::from(source[i]) << SGRPROJ_RST_BITS)) * weight;
        }
        return;
    }
    // Both have 14 bits, and the products of such numbers take half the time.
    let weight = weight as i16;
    for i in 0..WIDE {
        let moved = (filtered[i] as i16).wrapping_sub(source[i] << SGRPROJ_RST_BITS);
        sums[i] += i32::from(moved) * i32::from(weight);
    }
}

/// The second half of the box filter process (7.17.3):
/// `Round2( a * sample + b, bits )` with the sums of the lines `a` and `b`.
#[inline(always)]
fn weigh<const N: usize>(
    a: [&[i16; WIDE]; N],
    b: [&[i32; WIDE]; N],
    source: &[i16; WIDE],
    bits: u32,
) -> [i32; WIDE] {
    let mut out = [0; WIDE];
    for i in 0..WIDE {
        // At most 32 * 256.
        let mut factor = 0i16;
        let mut sum = 1 << bits >> 1;
        for k in 0..N {
            factor = factor.wrapping_add(a[k][i]);
            sum += b[k][i];
        }
        out[i] = (i32::from(factor) * i32::from(source[i]) + sum) >> bits;
    }
    out
}

/// `A` or `B` for one row, from one column left of the strip on.
type Line<T> = [T; WIDER];

impl Boxes {
    /// The first half of the box filter process (7.17.3) with radius `R`, of
    /// `COLUMNS` columns. The first pass, with radius 2, only needs the odd
    /// rows.
    #[inline(always)]
    fn sum_up<S: Sample, const R: usize, const COLUMNS: usize>(
        &mut self,
        h: usize,
        eps: u32,
        depth: Depth<S>,
    ) {
        let Boxes { samples, squares, sums, square_sums, .. } = self;
        let count = h + 2 * BORDER;
        let rows = samples.iter().zip(&*squares).zip(sums.iter_mut().zip(&mut *square_sums));
        for ((samples, squares), (sums, square_sums)) in rows.take(count) {
            row_by_row();
            let at = |k: usize| -> (&[i16; WIDER], &[u32; WIDER]) {
                let k = 2 - R + k;
                let row = samples[k..].first_chunk().expect("k is 4 at most");
                (row, squares[k..].first_chunk().expect("k is 4 at most"))
            };
            let columns: [_; COLUMNS] = std::array::from_fn(at);
            for i in 0..WIDER {
                let mut sum = 0u16;
                for (samples, _) in columns {
                    sum = sum.wrapping_add(samples[i] as u16);
                }
                sums[i] = sum;
            }
            for i in 0..WIDER {
                let mut sum = 0u32;
                for (_, squares) in columns {
                    sum = sum.wrapping_add(squares[i]);
                }
                square_sums[i] = sum;
            }
        }

        let factors = Factors::new((COLUMNS * COLUMNS) as u32, eps);
        // Each line is read after the next one is there: what was written just
        // before can't be read at once from places next to it.
        let mut lines: [([i16; WIDER], [i32; WIDER]); 2] = [([0; WIDER], [0; WIDER]); 2];
        for (turn, i) in (0..h + 2).step_by(R).enumerate() {
            row_by_row();
            let sums: &[_; COLUMNS] =
                self.sums[i + 2 - R..].first_chunk().expect("i is h + 1 at most");
            let squares: &[_; COLUMNS] =
                self.square_sums[i + 2 - R..].first_chunk().expect("i is h + 1 at most");
            let [even, odd] = &mut lines;
            let (now, before) = if turn & 1 == 0 { (even, odd) } else { (odd, even) };
            factors.line(sums, squares, depth, now);
            if i >= R {
                self.add_neighbours::<R>(i - R, before);
            }
        }
        // The last line: the one before the end of the loop.
        let turns = (h + 2).div_ceil(R);
        self.add_neighbours::<R>((turns - 1) * R, &lines[(turns - 1) & 1]);
    }

    /// Fills line `i` of [`Self::a`] and [`Self::b`] for a pass from `A` and `B`.
    #[inline(always)]
    fn add_neighbours<const R: usize>(&mut self, i: usize, (a, b): &(Line<i16>, Line<i32>)) {
        let (a, b) = (threes(a), threes(b));
        if R == 2 {
            let (to_a, to_b) = (&mut self.a[FIRST][i], &mut self.b[FIRST][i]);
            for j in 0..WIDE {
                let sum = a[0][j].wrapping_add(a[1][j]).wrapping_add(a[2][j]);
                to_a[j] = (sum << 2).wrapping_add(sum).wrapping_add(a[1][j]);
            }
            for j in 0..WIDE {
                to_b[j] = 5 * (b[0][j] + b[1][j] + b[2][j]) + b[1][j];
            }
            return;
        }
        let [_, outer, middle] = &mut self.a;
        for j in 0..WIDE {
            let ends = a[0][j].wrapping_add(a[2][j]);
            middle[i][j] = ends.wrapping_add(a[1][j]) << 2;
            outer[i][j] = middle[i][j].wrapping_sub(ends);
        }
        let [_, outer, middle] = &mut self.b;
        for j in 0..WIDE {
            let ends = b[0][j] + b[2][j];
            middle[i][j] = (ends + b[1][j]) << 2;
            outer[i][j] = middle[i][j] - ends;
        }
    }
}

/// What the first half of the box filter process multiplies with.
struct Factors {
    n: u32,
    s: u32,
    one_over_n: i16,
}

impl Factors {
    fn new(n: u32, eps: u32) -> Self {
        let n2e = n * n * eps;
        Factors {
            n,
            s: ((1 << SGRPROJ_MTABLE_BITS) + n2e / 2) / n2e,
            one_over_n: (((1 << SGRPROJ_RECIP_BITS) + n / 2) / n) as i16,
        }
    }

    /// `A` and `B` of a row from the sums of the rows around it.
    #[inline(always)]
    fn line<S: Sample, const ROWS: usize>(
        &self,
        sums: &[[u16; WIDER]; ROWS],
        squares: &[[u32; WIDER]; ROWS],
        depth: Depth<S>,
        (a, b): &mut (Line<i16>, Line<i32>),
    ) {
        let n = (ROWS * ROWS) as u32;
        debug_assert!(n == self.n);
        let shift = depth.above_8();
        let round = |v: u32, bits: u32| v.wrapping_add(1 << bits >> 1) >> (bits & 31);
        let mut all = [0u32; WIDER];
        if depth.bits() == 12 {
            for j in 0..WIDER {
                for sums in sums {
                    all[j] += u32::from(sums[j]);
                }
            }
        } else {
            // 25 * 1023 fits.
            for j in 0..WIDER {
                let mut sum = 0u16;
                for sums in sums {
                    sum = sum.wrapping_add(sums[j]);
                }
                all[j] = u32::from(sum);
            }
        }
        let mut z = [0u32; WIDER];
        for j in 0..WIDER {
            let mut square = 0u32;
            for squares in squares {
                square = square.wrapping_add(squares[j]);
            }
            // 25 * 255 at most, and half of 25 more.
            let d = round(all[j], shift) as i16;
            let p = round(square, 2 * shift).wrapping_mul(n);
            let p = p.saturating_sub((i32::from(d) * i32::from(d)) as u32);
            z[j] = round(p.wrapping_mul(self.s), SGRPROJ_MTABLE_BITS).min(255);
        }
        for (a, &z) in a.iter_mut().zip(&z) {
            *a = A2[(z & 255) as usize] as i16;
        }
        for j in 0..WIDER {
            let weight = i32::from(256 - a[j]) * i32::from(self.one_over_n);
            b[j] = round((weight as u32).wrapping_mul(all[j]), SGRPROJ_RECIP_BITS) as i32;
        }
    }
}

/// A line and the same from the next and from the third place on.
#[inline(always)]
fn threes<T>(line: &Line<T>) -> [&[T; WIDE]; 3] {
    [0, 1, 2].map(|k| line[k..].first_chunk().expect("a line has eight more"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plane(
        width: usize,
        height: usize,
        mut sample: impl FnMut(usize, usize) -> u16,
    ) -> Plane<u16> {
        let mut plane = Plane::new(width, height, (width, height));
        for y in 0..height {
            for x in 0..width {
                plane.row_mut(y)[x] = sample(x, y);
            }
        }
        plane
    }

    /// Restores a plane with one unit, stripe by stripe.
    fn restored(
        deblocked: &Plane<u16>,
        cdef: &Plane<u16>,
        unit: RestorationUnit,
        sub_y: usize,
        bit_depth: u8,
    ) -> Plane<u16> {
        if bit_depth == 8 {
            let [deblocked, cdef] = [deblocked, cdef].map(as_type::<u16, u8>);
            let depth = Depth::<u8>::new(8);
            return as_type(&restored_as(&deblocked, &cdef, unit, sub_y, depth));
        }
        restored_as(deblocked, cdef, unit, sub_y, Depth::new(bit_depth))
    }

    fn as_type<A: Sample, B: Sample>(plane: &Plane<A>) -> Plane<B> {
        let mut out = Plane::new(plane.width, plane.height, (plane.stride, plane.height));
        for (to, from) in out.data.iter_mut().zip(&plane.data) {
            *to = B::from_u16(from.to_u16());
        }
        out
    }

    fn restored_as<S: Sample>(
        deblocked: &Plane<S>,
        cdef: &Plane<S>,
        unit: RestorationUnit,
        sub_y: usize,
        depth: Depth<S>,
    ) -> Plane<S> {
        let units = RestorationUnits { cols: 1, rows: 1, units: vec![unit] };
        let mut out = cdef.clone();
        let mut buffers = Buffers::default();
        let row = |y: usize| deblocked.row(y.min(deblocked.height - 1));
        let mut start = 0;
        for number in 0.. {
            let end = ((64 * (number + 1) - 8) >> sub_y).min(cdef.height);
            if start == end {
                break;
            }
            let above = [2, 1].map(|n| row(start.saturating_sub(n)));
            let stripe =
                Stripe { number, rows: (start, end), above, below: [row(end), row(end + 1)] };
            buffers.load(&out, &stripe);
            restore(&mut out, &units, 64, sub_y, depth, &mut buffers);
            start = end;
        }
        out
    }

    #[test]
    fn the_wiener_filter_rounds_after_the_rows_and_after_the_columns() {
        // Weights 1, 126, 1 in a row and nothing in the columns.
        let unit = RestorationUnit::Wiener([[0, 0, 0], [0, 0, 1]]);
        let sample = |side: u16| {
            let input = plane(9, 4, |x, _| if x == 4 { 100 } else { side });
            restored(&input, &input, unit, 0, 10).row(1)[4]
        };
        // 12860 / 8 is rounded to 1608, and 1608 / 16 = 100.5 to 101.
        assert_eq!(sample(130), 101);
        // 12850 / 8 is rounded to 1606, and 1606 / 16 = 100.4 to 100.
        assert_eq!(sample(125), 100);
        // The largest samples of 10 bits stay in range.
        let input = plane(9, 4, |x, _| if x == 4 { 1023 } else { 0 });
        let unit = RestorationUnit::Wiener([[-5, -23, -17], [-5, -23, -17]]);
        assert_eq!(restored(&input, &input, unit, 0, 10).row(1)[4], 1023);
    }

    /// The process as the specification writes it, against extreme samples and
    /// taps, where the sums need the most bits.
    #[test]
    fn the_wiener_filter_is_exact_at_its_limits() {
        let taps = [[-5, -23, -17], [10, 8, 46], [10, -23, 46], [-5, 8, -17], [3, -7, 15]];
        let mut seed = 1u32;
        let mut random = || {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
            seed >> 16
        };
        for depth in [8u8, 10, 12] {
            let max = (1u16 << depth) - 1;
            let mut samples = plane(37, 23, |_, _| 0);
            for sample in &mut samples.data {
                *sample = if random() & 1 == 0 { 0 } else { max };
            }
            let at = |x: isize, y: isize| -> i32 {
                let row = samples.row(y.clamp(0, 22) as usize);
                i32::from(row[x.clamp(0, 36) as usize])
            };
            let (round0, round1) = if depth == 12 { (5, 9) } else { (3, 11) };
            let offset = 1 << (depth + 7 - round0 - 1);
            let limit = (1 << (depth + 8 - round0)) - 1;
            for pair in taps.iter().flat_map(|&v| taps.map(|h| [v, h])) {
                let [vertical, horizontal] = pair.map(|taps| wiener_filter(&taps));
                let row = |x: isize, y: isize| -> i32 {
                    let sum: i32 = (0..7).map(|t| horizontal[t as usize] * at(x + t - 3, y)).sum();
                    ((sum + (1 << round0 >> 1)) >> round0).clamp(-offset, limit - offset)
                };
                let unit = RestorationUnit::Wiener(pair);
                let out = restored(&samples, &samples, unit, 0, depth);
                for (y, x) in (0..23).flat_map(|y| (0..37).map(move |x| (y, x))) {
                    let sum: i32 = (0..7).map(|t| vertical[t as usize] * row(x, y + t - 3)).sum();
                    let sample = (sum + (1 << round1 >> 1)) >> round1;
                    let sample = sample.clamp(0, i32::from(max)) as u16;
                    assert_eq!(out.row(y as usize)[x as usize], sample, "{depth} {pair:?} {x} {y}");
                }
            }
        }
    }

    /// The same for the self guided filter, on both sides of the border between
    /// two strips. Some areas have only the darkest and the lightest samples,
    /// some have others and some hardly differ, for all values of `z`.
    #[test]
    fn the_self_guided_filter_is_exact_at_its_limits() {
        const SIZE: (usize, usize) = (70, 9);
        let mut seed = 1u32;
        let mut random = || {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
            seed >> 16
        };
        for depth in [8u8, 10, 12] {
            let max = (1u32 << depth) - 1;
            let samples = plane(SIZE.0, SIZE.1, |x, _| {
                let value = random();
                (match x {
                    0..30 => (value & 1) * max,
                    30..50 => value & max,
                    _ => max / 2 + value % (max / 12),
                }) as u16
            });
            let at = |x: isize, y: isize| -> i64 {
                let row = samples.row(y.clamp(0, SIZE.1 as isize - 1) as usize);
                i64::from(row[x.clamp(0, SIZE.0 as isize - 1) as usize])
            };
            let round = |value: i64, bits: u32| (value + (1 << bits >> 1)) >> bits;
            // A and B at a place.
            let box_at = |x: isize, y: isize, r: isize, eps: u32| -> [i64; 2] {
                let around = (-r..=r).flat_map(|dy| (-r..=r).map(move |dx| (x + dx, y + dy)));
                let (mut a, mut b) = (0, 0);
                for (x, y) in around {
                    a += at(x, y) * at(x, y);
                    b += at(x, y);
                }
                let n = ((2 * r + 1) * (2 * r + 1)) as i64;
                let n2e = n * n * i64::from(eps);
                let s = ((1 << SGRPROJ_MTABLE_BITS) + n2e / 2) / n2e;
                let above_8 = u32::from(depth) - 8;
                let d = round(b, above_8);
                let p = (round(a, 2 * above_8) * n - d * d).max(0);
                let a2 = match round(p * s, SGRPROJ_MTABLE_BITS) {
                    0 => 1,
                    255.. => 256,
                    z => ((z << SGRPROJ_SGR_BITS) + z / 2) / (z + 1),
                };
                let one_over_n = ((1 << SGRPROJ_RECIP_BITS) + n / 2) / n;
                [a2, round((256 - a2) * b * one_over_n, SGRPROJ_RECIP_BITS)]
            };
            for (set, passes) in SGR_PARAMS.iter().enumerate() {
                // The boxes of both passes, from the row above and the column on
                // the left on.
                let boxes = passes.map(|(r, eps)| -> Vec<Vec<[i64; 2]>> {
                    let row = |y| (0..SIZE.0 as isize + 2).map(move |x| (x - 1, y - 1));
                    let rows = (0..SIZE.1 as isize + 2).filter(|_| r != 0);
                    rows.map(|y| row(y).map(|(x, y)| box_at(x, y, r.into(), eps)).collect())
                        .collect()
                });
                let filtered = |pass: usize, x: usize, y: usize| -> i64 {
                    let own = at(x as isize, y as isize);
                    if passes[pass].0 == 0 {
                        return own << SGRPROJ_RST_BITS;
                    }
                    let (mut a, mut b) = (0, 0);
                    for (dy, dx) in (0..3).flat_map(|dy| (0..3).map(move |dx| (dy, dx))) {
                        let weight = match (pass, dy, dx) {
                            // Row y + dy - 1 has to be odd.
                            (0, _, _) if (y + dy) % 2 == 1 => 0,
                            (0, _, 1) => 6,
                            (0, _, _) => 5,
                            (_, 1, _) | (_, _, 1) => 4,
                            _ => 3,
                        };
                        let [a2, b2] = boxes[pass][y + dy][x + dx];
                        a += weight * a2;
                        b += weight * b2;
                    }
                    let shift = if pass == 0 && y % 2 == 1 { 4 } else { 5 };
                    round(a * own + b, SGRPROJ_SGR_BITS + shift - SGRPROJ_RST_BITS)
                };
                for xqd in [[-96, -32], [31, 95], [-96, 95], [31, -32], [-32, 31]] {
                    let unit = RestorationUnit::SelfGuided { set: set as u8, xqd };
                    let out = restored(&samples, &samples, unit, 0, depth);
                    let [w0, w1] = xqd.map(i64::from);
                    for (y, x) in (0..SIZE.1).flat_map(|y| (0..SIZE.0).map(move |x| (y, x))) {
                        let own = at(x as isize, y as isize) << SGRPROJ_RST_BITS;
                        let v = w1 * own
                            + w0 * filtered(0, x, y)
                            + (128 - w0 - w1) * filtered(1, x, y);
                        let sample = round(v, SGRPROJ_RST_BITS + SGRPROJ_PRJ_BITS);
                        let sample = sample.clamp(0, max.into()) as u16;
                        assert_eq!(out.row(y)[x], sample, "{depth} {set} {xqd:?} {x} {y}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_stripe_sees_two_rows_beyond_itself_from_before_cdef() {
        for (sub_y, border) in [(0, 56), (1, 28)] {
            let cdef = plane(8, 80 >> sub_y, |_, _| 100);
            // Up to the border: 900, 300, 200, and the same after it.
            let deblocked = plane(8, 80 >> sub_y, |_, y| {
                match if y < border { border - 1 - y } else { y - border } {
                    0 => 200,
                    1 => 300,
                    _ => 900,
                }
            });
            let near = |taps: [i8; 3]| {
                let unit = RestorationUnit::Wiener([taps, [0; 3]]);
                let out = restored(&deblocked, &cdef, unit, sub_y, 10);
                [border - 4, border - 1, border, border + 3].map(|y| out.row(y)[3])
            };
            // The third row beyond a stripe is the second one again:
            // (1 * 100 + 126 * 100 + 1 * 300) / 128 = 101.6.
            assert_eq!(near([1, 0, 0]), [100, 102, 102, 100]);
            // The first row beyond it: (16 * 100 + 96 * 100 + 16 * 200) / 128.
            assert_eq!(near([0, 0, 16]), [100, 113, 113, 100]);
        }
    }

    #[test]
    fn the_self_guided_filter_keeps_flat_areas_and_smooths_noise() {
        let flat = plane(20, 20, |_, _| 517);
        let noise = plane(20, 20, |x, y| 500 + ((x * 7 + y * 13) % 5) as u16);
        for set in 0..16 {
            let unit = RestorationUnit::SelfGuided { set, xqd: [40, 40] };
            assert_eq!(restored(&flat, &flat, unit, 0, 10), flat, "set {set}");
            let out = restored(&noise, &noise, unit, 0, 10);
            let spread = |plane: &Plane<u16>| -> u32 {
                plane.data.iter().map(|&s| u32::from(s.abs_diff(502))).sum()
            };
            assert!(spread(&out) < spread(&noise), "set {set}");
        }
    }
}
