//! Loop restoration (7.17): the Wiener filter and the self guided filter.
//!
//! The specification filters 4x4 blocks. The result does not depend on that,
//! so this goes by stripe and restoration unit. A stripe is 64 luma rows; it
//! sees two rows above and two below itself as they were before CDEF.

use super::frame::{Plane, RestorationUnit, RestorationUnits};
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
/// The most columns of a unit: the last one of a row can be half as wide
/// again as the others.
const UNIT_COLUMNS: usize = 256 * 3 / 2;

/// The buffers of the filters.
#[derive(Default)]
pub struct Buffers {
    /// A stripe with `BORDER` more samples on every side: what
    /// `get_source_sample()` (7.17.6) gives for all of it.
    samples: Vec<u16>,
    stride: usize,
    /// `StripeNum` and the rows of that stripe.
    number: usize,
    rows: (usize, usize),
    /// `A` and `B` of the self guided filter, and its outputs.
    a: Vec<u32>,
    b: Vec<u32>,
    filtered: [Vec<i32>; 2],
}

/// The rows of a stripe.
#[derive(Debug, Clone, Copy)]
pub struct Stripe<'a> {
    /// `StripeNum`.
    pub number: usize,
    /// `StripeStartY` and one more than `StripeEndY`, no further than the
    /// picture goes.
    pub rows: (usize, usize),
    /// The two rows above and below the stripe as they were before CDEF. A
    /// stripe sees them instead of those that CDEF changed. They don't matter
    /// where the picture ends.
    pub above: [&'a [u16]; 2],
    pub below: [&'a [u16]; 2],
}

impl Buffers {
    /// The get source sample process (7.17.6) for all of a stripe.
    pub fn load(&mut self, plane: &Plane, stripe: &Stripe) {
        let width = plane.width;
        let (start, end) = stripe.rows;
        (self.number, self.rows) = (stripe.number, stripe.rows);
        // Strips may reach past the last column.
        self.stride = width + 2 * BORDER + STRIP;
        self.samples.resize(self.stride * (STRIPE + 2 * BORDER), 0);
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
pub fn restore(
    plane: &mut Plane,
    units: &RestorationUnits,
    unit_size: usize,
    sub_y: usize,
    bit_depth: u8,
    buffers: &mut Buffers,
) {
    let width = plane.width;
    let unit_width = width.min(UNIT_COLUMNS);
    for sums in [&mut buffers.a, &mut buffers.b] {
        sums.resize((unit_width + 2) * (STRIPE + 2), 0);
    }
    for filtered in &mut buffers.filtered {
        filtered.resize(unit_width * STRIPE, 0);
    }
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
                wiener(buffers, area, taps, bit_depth, target, stride);
            }
            RestorationUnit::SelfGuided { set, xqd } => {
                self_guided(buffers, area, (*set, *xqd), bit_depth, target, stride);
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
const STRIP: usize = 16;
type Row = [i16; STRIP];

/// The Wiener filter process (7.17.4): rows first, then columns, on strips of
/// [`STRIP`] columns.
fn wiener(
    buffers: &Buffers,
    area: Area,
    taps: &[[i8; 3]; 2],
    bit_depth: u8,
    out: &mut [u16],
    stride: usize,
) {
    let (vertical, horizontal) = (wiener_filter(&taps[0]), wiener_filter(&taps[1]));
    // InterRound0 and InterRound1 (7.11.3.2).
    let (round0, round1) = if bit_depth == 12 { (5, 9) } else { (3, 11) };
    let bits = u32::from(bit_depth);
    // The rows are kept `offset` lower than in the specification. Then they
    // have 15 bits with the sign, and two of them can be added in 16. The
    // columns put it back.
    let offset = 1i32 << (bits + 7 - round0 - 1);
    let range = (-2 * offset, 2 * offset - 1);
    avx2::run(Wiener {
        // The filter starts 3 samples to the left, which is where the line
        // starts for x = 0.
        samples: &buffers.samples[area.x..],
        samples_stride: buffers.stride,
        out,
        stride,
        size: (area.w, area.h),
        rows: Taps::new(horizontal, -offset << round0, round0, range),
        columns: Taps::new(vertical, offset << 7, round1, (0, (1 << bits) - 1)),
    });
}

struct Wiener<'a> {
    samples: &'a [u16],
    samples_stride: usize,
    out: &'a mut [u16],
    stride: usize,
    size: (usize, usize),
    rows: Taps,
    columns: Taps,
}

impl Kernel for Wiener<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let (w, h) = self.size;
        let mut intermediate = [[0; STRIP]; STRIPE + 2 * BORDER];
        let intermediate = &mut intermediate[..h + 2 * BORDER];
        for x in (0..w).step_by(STRIP) {
            let lines = self.samples[x..].chunks(self.samples_stride);
            for (line, row) in lines.zip(&mut *intermediate) {
                // Samples have up to 12 bits.
                let line: &[u16; STRIP + 2 * BORDER] = line.first_chunk().unwrap();
                let line = line.map(|sample| sample as i16);
                let at = |i: usize| -> &Row { line[i..].first_chunk().unwrap() };
                *row = self.rows.apply([at(0), at(1), at(2), at(3), at(4), at(5), at(6)]);
            }
            let count = STRIP.min(w - x);
            let lines = self.out[x..].chunks_mut(self.stride);
            for (rows, line) in intermediate.windows(7).zip(lines) {
                let [a, b, c, d, e, f, g]: &[Row; 7] = rows.first_chunk().unwrap();
                let row = self.columns.apply([a, b, c, d, e, f, g]).map(|value| value as u16);
                if count == STRIP {
                    line[..STRIP].copy_from_slice(&row);
                } else {
                    line[..count].copy_from_slice(&row[..count]);
                }
            }
        }
    }
}

/// A filter of seven taps that is the same from both ends, with what is added
/// to its sum, the shift that follows and the range of its results.
struct Taps {
    factors: [i16; 4],
    add: i32,
    shift: u32,
    range: (i16, i16),
}

impl Taps {
    fn new(taps: [i32; 7], add: i32, shift: u32, (least, most): (i32, i32)) -> Self {
        let factors = std::array::from_fn(|i| taps[i] as i16);
        let add = add + (1 << shift >> 1);
        Taps { factors, add, shift, range: (least as i16, most as i16) }
    }

    /// Filters one row of a strip. The outer lines have the same factors in
    /// pairs, so they are added first: they have 15 bits with the sign.
    #[inline(always)]
    fn apply(&self, [a, b, c, d, e, f, g]: [&Row; 7]) -> Row {
        let (outer, second) = (sum(a, g), sum(b, f));
        let third = sum(c, e);
        let mut sums = [self.add; STRIP];
        add_products([&outer, &second], [self.factors[0], self.factors[1]], &mut sums);
        add_products([&third, d], [self.factors[2], self.factors[3]], &mut sums);
        let mut row = [0; STRIP];
        for (value, sum) in row.iter_mut().zip(sums) {
            // The first limits are those of the type, which there is an
            // instruction for.
            let sum = (sum >> (self.shift & 31)).clamp(-0x8000, 0x7fff) as i16;
            *value = sum.max(self.range.0).min(self.range.1);
        }
        row
    }
}

#[inline(always)]
fn sum(a: &Row, b: &Row) -> Row {
    let mut sums = [0; STRIP];
    for i in 0..STRIP {
        sums[i] = a[i].wrapping_add(b[i]);
    }
    sums
}

/// Adds two rows, each times its factor. With the values in turns this is one
/// instruction for four sums.
#[inline(always)]
fn add_products([a, b]: [&Row; 2], factors: [i16; 2], sums: &mut [i32; STRIP]) {
    let mut turns = [0; 2 * STRIP];
    for i in 0..STRIP {
        turns[2 * i] = a[i];
        turns[2 * i + 1] = b[i];
    }
    let mut products = [0; 2 * STRIP];
    for i in 0..2 * STRIP {
        products[i] = i32::from(turns[i]) * i32::from(factors[i % 2]);
    }
    for i in 0..STRIP {
        sums[i] += products[2 * i] + products[2 * i + 1];
    }
}

/// The self guided filter process (7.17.2).
fn self_guided(
    buffers: &mut Buffers,
    area: Area,
    (set, xqd): (u8, [i8; 2]),
    bit_depth: u8,
    out: &mut [u16],
    stride: usize,
) {
    let params = SGR_PARAMS[usize::from(set)];
    if params[0].0 != 0 {
        box_filter::<2>(buffers, area, params[0].1, bit_depth);
    }
    if params[1].0 != 0 {
        box_filter::<1>(buffers, area, params[1].1, bit_depth);
    }
    let w0 = i32::from(xqd[0]);
    let w1 = i32::from(xqd[1]);
    let w2 = (1 << SGRPROJ_PRJ_BITS) - w0 - w1;
    // A pass that isn't there gives the samples as they are.
    let weights = [
        if params[0].0 != 0 { w0 } else { 0 },
        if params[1].0 != 0 { w2 } else { 0 },
    ];
    let own = (1 << SGRPROJ_PRJ_BITS) - weights[0] - weights[1];
    let max = (1 << bit_depth) - 1;
    let shift = SGRPROJ_RST_BITS + SGRPROJ_PRJ_BITS;
    let Area { x, w, h } = area;
    for (y, row) in out.chunks_mut(stride).take(h).enumerate() {
        let source = &buffers.samples[(y + BORDER) * buffers.stride + BORDER + x..][..w];
        let first = &buffers.filtered[0][y * w..][..w];
        let second = &buffers.filtered[1][y * w..][..w];
        for (j, sample) in row[..w].iter_mut().enumerate() {
            let u = i32::from(source[j]) << SGRPROJ_RST_BITS;
            let v = own * u + weights[0] * first[j] + weights[1] * second[j];
            *sample = ((v + (1 << (shift - 1))) >> shift).clamp(0, max) as u16;
        }
    }
}

/// The box filter process (7.17.3) with radius `R`: 2 in the first pass, 1
/// in the second.
fn box_filter<const R: usize>(buffers: &mut Buffers, area: Area, eps: u32, bit_depth: u8) {
    let Area { x, w, h } = area;
    let n = ((2 * R + 1) * (2 * R + 1)) as u32;
    let n2e = n * n * eps;
    let s = ((1 << SGRPROJ_MTABLE_BITS) + n2e / 2) / n2e;
    let one_over_n = ((1 << SGRPROJ_RECIP_BITS) + n / 2) / n;
    let shift = u32::from(bit_depth - 8);
    let round = |v: u32, bits: u32| (v + (1 << bits >> 1)) >> bits;
    let wide = w + 2;
    // Row i of A and B is in line i + 1, and column j in place j + 1. The
    // first pass only needs the odd rows.
    let mut squares = [0u32; UNIT_COLUMNS + 2 * BORDER];
    let mut sums = squares;
    let columns = wide + 2 * R;
    let (squares, sums) = (&mut squares[..columns], &mut sums[..columns]);
    for i in (0..h + 2).step_by(R) {
        squares.fill(0);
        sums.fill(0);
        for row in i + 2 - R..=i + 2 + R {
            let line = &buffers.samples[row * buffers.stride + x + 2 - R..][..columns];
            for ((square, sum), &c) in squares.iter_mut().zip(sums.iter_mut()).zip(line) {
                let c = u32::from(c);
                *square += c * c;
                *sum += c;
            }
        }
        let a = &mut buffers.a[i * wide..][..wide];
        let b = &mut buffers.b[i * wide..][..wide];
        let windows = squares.windows(2 * R + 1).zip(sums.windows(2 * R + 1));
        for ((a, b), (squares, sums)) in a.iter_mut().zip(b.iter_mut()).zip(windows) {
            let square: u32 = squares.iter().sum();
            let sum: u32 = sums.iter().sum();
            let d = round(sum, shift);
            let p = (round(square, 2 * shift) * n).saturating_sub(d * d);
            let z = round(p * s, SGRPROJ_MTABLE_BITS).min(255);
            let a2 = u32::from(A2[z as usize]);
            *a = a2;
            *b = round((256 - a2) * sum * one_over_n, SGRPROJ_RECIP_BITS);
        }
    }
    for y in 0..h {
        let out = &mut buffers.filtered[2 - R][y * w..][..w];
        let source = &buffers.samples[(y + BORDER) * buffers.stride + BORDER + x..][..w];
        let (a, b) = (&buffers.a, &buffers.b);
        let above = y * wide..(y + 1) * wide;
        let middle = (y + 1) * wide..(y + 2) * wide;
        let below = (y + 2) * wide..(y + 3) * wide;
        let bits = SGRPROJ_SGR_BITS - SGRPROJ_RST_BITS;
        if R == 1 {
            let a = [&a[above.clone()], &a[middle.clone()], &a[below.clone()]];
            let b = [&b[above], &b[middle], &b[below]];
            for (j, to) in out.iter_mut().enumerate() {
                *to = weigh(cross(a, j), cross(b, j), source[j], bits + 5);
            }
        } else if y & 1 == 0 {
            let a = [&a[above.clone()], &a[below.clone()]];
            let b = [&b[above], &b[below]];
            for (j, to) in out.iter_mut().enumerate() {
                let sum = |v: [&[u32]; 2]| line_of_three(v[0], j) + line_of_three(v[1], j);
                *to = weigh(sum(a), sum(b), source[j], bits + 5);
            }
        } else {
            let (a, b) = (&a[middle.clone()], &b[middle]);
            for (j, to) in out.iter_mut().enumerate() {
                *to = weigh(line_of_three(a, j), line_of_three(b, j), source[j], bits + 4);
            }
        }
    }
}

/// `Round2( a * sample + b, bits )`.
#[inline(always)]
fn weigh(a: u32, b: u32, sample: u16, bits: u32) -> i32 {
    ((a * u32::from(sample) + b + (1 << (bits - 1))) >> bits) as i32
}

/// The weights of the first pass: 5, 6, 5.
#[inline(always)]
fn line_of_three(row: &[u32], j: usize) -> u32 {
    5 * (row[j] + row[j + 2]) + 6 * row[j + 1]
}

/// The weights of the second pass: 4, and 3 in the corners.
#[inline(always)]
fn cross(rows: [&[u32]; 3], j: usize) -> u32 {
    let corners = rows[0][j] + rows[0][j + 2] + rows[2][j] + rows[2][j + 2];
    let others = rows[0][j + 1] + rows[1][j] + rows[1][j + 1] + rows[1][j + 2] + rows[2][j + 1];
    3 * corners + 4 * others
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plane(width: usize, height: usize, sample: impl Fn(usize, usize) -> u16) -> Plane {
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
        deblocked: &Plane,
        cdef: &Plane,
        unit: RestorationUnit,
        sub_y: usize,
        bit_depth: u8,
    ) -> Plane {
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
            restore(&mut out, &units, 64, sub_y, bit_depth, &mut buffers);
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
            let spread = |plane: &Plane| -> u32 {
                plane.data.iter().map(|&s| u32::from(s.abs_diff(502))).sum()
            };
            assert!(spread(&out) < spread(&noise), "set {set}");
        }
    }
}
