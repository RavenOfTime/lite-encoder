//! Loop restoration (7.17): the Wiener filter and the self guided filter.
//!
//! The specification filters 4x4 blocks. The result does not depend on that,
//! so this goes by stripe and restoration unit. A stripe is 64 luma rows; it
//! sees two rows above and two below itself as they were before CDEF.

use super::frame::{Plane, RestorationUnit, RestorationUnits};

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

/// The rows of one plane next to each border between two stripes, as they
/// were before CDEF: two above it and two below. A stripe sees them instead
/// of the rows that CDEF changed.
#[derive(Default)]
pub struct Borders(pub Plane);

impl Borders {
    /// The first row below border `i`, which belongs to stripe `i + 1`.
    fn row(i: usize, sub_y: usize) -> usize {
        (64 * (i + 1) - 8) >> sub_y
    }

    /// Takes the rows from a plane, before CDEF. Past the bottom the last
    /// row counts again.
    pub fn save(&mut self, plane: &Plane, sub_y: usize) {
        let height = plane.height;
        let count = (0..).take_while(|&i| Self::row(i, sub_y) < height).count();
        let own = &mut self.0;
        (own.width, own.height, own.stride) = (plane.width, 4 * count, plane.stride);
        own.data.resize(own.height * own.stride, 0);
        for (i, to) in own.data.chunks_exact_mut(plane.stride).enumerate() {
            let y = (Self::row(i / 4, sub_y) - 2 + i % 4).min(height - 1);
            to.copy_from_slice(plane.row(y));
        }
    }
}

/// The buffers of the filters.
#[derive(Default)]
pub struct Buffers {
    /// A stripe with `BORDER` more samples on every side: what
    /// `get_source_sample()` (7.17.6) gives for all of it.
    samples: Vec<u16>,
    stride: usize,
    /// `intermediate` of the Wiener filter.
    intermediate: Vec<i16>,
    /// `A` and `B` of the self guided filter, and its outputs.
    a: Vec<u32>,
    b: Vec<u32>,
    filtered: [Vec<i32>; 2],
}

/// The loop restoration process (7.17) for one plane, in place. `borders`
/// holds the rows from before CDEF.
pub fn restore(
    plane: &mut Plane,
    borders: &Borders,
    units: &RestorationUnits,
    unit_size: usize,
    sub_y: usize,
    bit_depth: u8,
    buffers: &mut Buffers,
) {
    let (width, height) = (plane.width, plane.height);
    buffers.stride = width + 2 * BORDER;
    buffers.samples.resize(buffers.stride * (STRIPE + 2 * BORDER), 0);
    let unit_width = width.min(UNIT_COLUMNS);
    buffers.intermediate.resize(unit_width * (STRIPE + 2 * BORDER), 0);
    for sums in [&mut buffers.a, &mut buffers.b] {
        sums.resize((unit_width + 2) * (STRIPE + 2), 0);
    }
    for filtered in &mut buffers.filtered {
        filtered.resize(unit_width * STRIPE, 0);
    }
    for stripe in 0.. {
        // StripeStartY and StripeEndY, the second one counted past the end.
        let end = Borders::row(stripe, sub_y);
        let start = if stripe == 0 { 0 } else { Borders::row(stripe - 1, sub_y) };
        if start >= height {
            return;
        }
        let rows = (start, end.min(height));
        let unit_row = ((64 * stripe) >> sub_y) / unit_size;
        let row = &units.units[unit_row.min(units.rows - 1) * units.cols..][..units.cols];
        if row.iter().all(|unit| *unit == RestorationUnit::None) {
            continue;
        }
        load_stripe(plane, borders, stripe, rows, end, buffers);
        for (i, unit) in row.iter().enumerate() {
            let from = i * unit_size;
            let to = if i + 1 == units.cols { width } else { from + unit_size };
            let area = Area { x: from, w: to - from, h: rows.1 - rows.0 };
            let stride = plane.stride;
            let target = &mut plane.data[rows.0 * stride + from..];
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
}

/// The part of a stripe that belongs to one unit.
#[derive(Debug, Clone, Copy)]
struct Area {
    x: usize,
    w: usize,
    h: usize,
}

/// The get source sample process (7.17.6) for all of stripe `stripe`, the
/// rows `start` to `end`. `stripe_end` is where the stripe would end in a
/// higher picture.
fn load_stripe(
    plane: &Plane,
    borders: &Borders,
    stripe: usize,
    (start, end): (usize, usize),
    stripe_end: usize,
    buffers: &mut Buffers,
) {
    let (width, height) = (plane.width, plane.height);
    let lines = buffers.samples.chunks_exact_mut(buffers.stride);
    for (i, line) in lines.take(end - start + 2 * BORDER).enumerate() {
        // Row start + i - 3, first kept inside the picture.
        let y = (start + i).saturating_sub(BORDER).min(height - 1);
        let row = if y < start {
            // The third row above is the second one again.
            borders.0.row(4 * (stripe - 1) + (y + 2).saturating_sub(start))
        } else if y >= stripe_end {
            borders.0.row(4 * stripe + 2 + (y - stripe_end).min(1))
        } else {
            plane.row(y)
        };
        line[BORDER..][..width].copy_from_slice(&row[..width]);
        line[..BORDER].fill(row[0]);
        line[BORDER + width..].fill(row[width - 1]);
    }
}

/// The Wiener coefficient process (7.17.5).
fn wiener_filter(coded: &[i8; 3]) -> [i32; 7] {
    let c = coded.map(i32::from);
    [c[0], c[1], c[2], 128 - 2 * (c[0] + c[1] + c[2]), c[2], c[1], c[0]]
}

/// The Wiener filter process (7.17.4): rows first, then columns.
fn wiener(
    buffers: &mut Buffers,
    area: Area,
    taps: &[[i8; 3]; 2],
    bit_depth: u8,
    out: &mut [u16],
    stride: usize,
) {
    let (vertical, horizontal) = (wiener_filter(&taps[0]), wiener_filter(&taps[1]));
    let Area { x, w, h } = area;
    // InterRound0 and InterRound1 (7.11.3.2).
    let (round0, round1) = if bit_depth == 12 { (5, 9) } else { (3, 11) };
    let bits = u32::from(bit_depth);
    let offset = 1 << (bits + 7 - round0 - 1);
    let limit = (1 << (bits + 1 + 7 - round0)) - 1;
    let intermediate = &mut buffers.intermediate[..w * (h + 2 * BORDER)];
    let lines = buffers.samples.chunks_exact(buffers.stride);
    for (line, to) in lines.zip(intermediate.chunks_exact_mut(w)) {
        // The filter starts 3 samples to the left, which is where the line
        // starts for x = 0.
        for (to, s) in to.iter_mut().zip(line[x..][..w + 6].windows(7)) {
            let sum = symmetric(&horizontal, |i| i32::from(s[i]));
            *to = ((sum + (1 << (round0 - 1))) >> round0).clamp(-offset, limit - offset) as i16;
        }
    }
    let max = (1 << bits) - 1;
    for (y, row) in out.chunks_mut(stride).take(h).enumerate() {
        let lines: [&[i16]; 7] = std::array::from_fn(|i| &intermediate[(y + i) * w..][..w]);
        for (j, sample) in row[..w].iter_mut().enumerate() {
            let sum = symmetric(&vertical, |i| i32::from(lines[i][j]));
            *sample = ((sum + (1 << (round1 - 1))) >> round1).clamp(0, max) as u16;
        }
    }
}

/// A filter whose second half mirrors the first.
#[inline(always)]
fn symmetric(filter: &[i32; 7], sample: impl Fn(usize) -> i32) -> i32 {
    filter[0] * (sample(0) + sample(6))
        + filter[1] * (sample(1) + sample(5))
        + filter[2] * (sample(2) + sample(4))
        + filter[3] * sample(3)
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

    /// Restores a plane with one unit.
    fn restored(deblocked: &Plane, cdef: &Plane, unit: RestorationUnit, sub_y: usize) -> Plane {
        let units = RestorationUnits { cols: 1, rows: 1, units: vec![unit] };
        let mut out = cdef.clone();
        let mut borders = Borders::default();
        borders.save(deblocked, sub_y);
        restore(&mut out, &borders, &units, 64, sub_y, 10, &mut Buffers::default());
        out
    }

    #[test]
    fn the_wiener_filter_rounds_after_the_rows_and_after_the_columns() {
        // Weights 1, 126, 1 in a row and nothing in the columns.
        let unit = RestorationUnit::Wiener([[0, 0, 0], [0, 0, 1]]);
        let sample = |side: u16| {
            let input = plane(9, 4, |x, _| if x == 4 { 100 } else { side });
            restored(&input, &input, unit, 0).row(1)[4]
        };
        // 12860 / 8 is rounded to 1608, and 1608 / 16 = 100.5 to 101.
        assert_eq!(sample(130), 101);
        // 12850 / 8 is rounded to 1606, and 1606 / 16 = 100.4 to 100.
        assert_eq!(sample(125), 100);
        // The largest samples of 10 bits stay in range.
        let input = plane(9, 4, |x, _| if x == 4 { 1023 } else { 0 });
        let unit = RestorationUnit::Wiener([[-5, -23, -17], [-5, -23, -17]]);
        assert_eq!(restored(&input, &input, unit, 0).row(1)[4], 1023);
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
                let out = restored(&deblocked, &cdef, unit, sub_y);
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
            assert_eq!(restored(&flat, &flat, unit, 0), flat, "set {set}");
            let out = restored(&noise, &noise, unit, 0);
            let spread = |plane: &Plane| -> u32 {
                plane.data.iter().map(|&s| u32::from(s.abs_diff(502))).sum()
            };
            assert!(spread(&out) < spread(&noise), "set {set}");
        }
    }
}
