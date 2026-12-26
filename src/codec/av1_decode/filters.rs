//! The block inter prediction process (7.11.3.4): the filters between the
//! samples of a reference, with the rounding of 7.11.3.2.
//!
//! The filters work on strips of eight columns. Every coefficient of the
//! specification's filters is even, so the tables hold the halves: with 8
//! bit samples a sum then fits in 16 bits. Other sums need 32 bits and work
//! on pairs of rows, whose two products one instruction adds.
//!
//! Each step of a filter is a function of its own that isn't inlined. Its
//! loop goes over the rows of a strip, and so simple a loop is what the
//! compiler turns into vectors of eight columns.

use super::inter::{Source, BIAS, MAX_BLOCK};
use super::lanes::lines_mut;

/// Rows of a strip with the seven more that a filter looks at.
const STRIP_ROWS: usize = MAX_BLOCK + 7;
/// Samples in a row and rows of what a block can need from a reference that
/// is twice as large.
const MAX_SOURCE: usize = 2 * MAX_BLOCK + 8;
const EDGE_STRIDE: usize = MAX_SOURCE;

/// Rounding and clipping of 7.11.3.1 and 7.11.3.2. With `PREP` the result is
/// one of two predictions to be combined, an `i16` in the bits of a `u16`,
/// [`BIAS`] lower when the samples have more than 8 bits. Without it the
/// result is a sample.
#[derive(Debug, Clone, Copy)]
pub struct Rounding<const PREP: bool> {
    pub bit_depth: u8,
}

/// See [`Rounding`].
pub trait Output: Copy {
    /// `InterRound0`.
    fn first_shift(self) -> u32;
    /// The result from a sum of the second filter with whole coefficients.
    fn finish(self, sum: i32) -> u16;
}

impl<const PREP: bool> Output for Rounding<PREP> {
    fn first_shift(self) -> u32 {
        if self.bit_depth == 12 { 5 } else { 3 }
    }

    #[inline(always)]
    fn finish(self, sum: i32) -> u16 {
        let (round, shift) = self.second();
        // The sum is twice that with halved coefficients.
        self.close((sum + 2 * round) >> (shift + 1))
    }
}

impl<const PREP: bool> Rounding<PREP> {
    /// For a sum of halved coefficients and samples along a row, when there
    /// is no filter down the columns: what to add and how far to shift. The
    /// second filter would only multiply by 128, so its rounding is part of
    /// this one.
    fn along(self) -> (i32, u32) {
        let first = if self.bit_depth == 12 { 8 } else { 2 };
        if PREP { self.first() } else { (32 + first, 6) }
    }

    /// The same without a filter along the rows.
    fn down(self) -> (i32, u32) {
        if PREP { self.first() } else { (32, 6) }
    }

    /// `InterRound0`, for halved coefficients.
    fn first(self) -> (i32, u32) {
        if self.bit_depth == 12 { (8, 4) } else { (2, 2) }
    }

    /// `InterRound1`, for halved coefficients.
    fn second(self) -> (i32, u32) {
        match (PREP, self.bit_depth) {
            (true, _) => (32, 6),
            (false, 12) => (128, 8),
            (false, _) => (512, 10),
        }
    }

    /// `Clip1()`, or the bias of a prediction.
    #[inline(always)]
    fn close(self, value: i32) -> u16 {
        if PREP {
            (value - self.bias()) as i16 as u16
        } else {
            value.clamp(0, (1 << self.bit_depth) - 1) as u16
        }
    }

    /// How much lower the result is kept.
    #[inline(always)]
    fn bias(self) -> i32 {
        if PREP && self.bit_depth > 8 { BIAS } else { 0 }
    }
}

/// Eight columns of a row.
type Row = [i16; 8];
/// Eight columns of two neighbouring rows, or eight times two neighbouring
/// samples of a row, in turns: what a pair of coefficients is multiplied
/// with.
type Pairs = [i16; 16];
/// Eight sums.
type Sums = [i32; 8];

/// The eight coefficients of a filter.
struct Taps {
    taps: [i16; 8],
    /// How many in the middle are not 0: 4, 6 or 8.
    count: usize,
}

impl Taps {
    fn new(taps: &[i8; 8]) -> Taps {
        let count = if taps[0] | taps[7] != 0 {
            8
        } else if taps[1] | taps[6] != 0 {
            6
        } else {
            4
        };
        Taps { taps: taps.map(i16::from), count }
    }

    /// The `N` coefficients in the middle.
    fn middle<const N: usize>(&self) -> [i16; N] {
        std::array::from_fn(|i| self.taps[(8 - N) / 2 + i])
    }

    /// The coefficients that are not 0 in pairs, with the number of the
    /// first one of each pair and in the form that [`Pairs`] need.
    fn pairs(&self) -> impl Iterator<Item = (usize, Pairs)> + '_ {
        let first = (8 - self.count) / 2;
        (first..first + self.count).step_by(2).map(|at| {
            let mut pairs = [self.taps[at]; 16];
            for i in 0..8 {
                pairs[2 * i + 1] = self.taps[at + 1];
            }
            (at, pairs)
        })
    }
}

/// Buffers of the filters. Each block writes what it reads.
pub struct Buffers {
    /// A part of a reference with the samples outside of it.
    edge: Box<[u16]>,
    /// The first pass from a reference of another size.
    wide_rows: Box<[[i16; MAX_BLOCK]]>,
    /// A strip after the first filter or straight from the reference.
    rows: Box<[Row]>,
    /// Each row of the strip with the next one.
    pairs: Box<[Pairs]>,
    /// The sums for the rows of a strip.
    sums: Box<[Sums]>,
    /// The results of a block of fewer than eight columns.
    narrow: Box<[u16]>,
}

impl Default for Buffers {
    fn default() -> Self {
        Buffers {
            edge: vec![0; EDGE_STRIDE * MAX_SOURCE].into(),
            wide_rows: vec![[0; MAX_BLOCK]; MAX_SOURCE].into(),
            rows: vec![[0; 8]; STRIP_ROWS].into(),
            pairs: vec![[0; 16]; STRIP_ROWS].into(),
            sums: vec![[0; 8]; STRIP_ROWS].into(),
            narrow: vec![0; 8 * MAX_BLOCK].into(),
        }
    }
}

/// The first `N` samples of each row, as long as there are rows. The
/// iterators of the standard library would begin with a division.
#[inline(always)]
fn lines<const N: usize>(mut data: &[u16], stride: usize) -> impl Iterator<Item = &[u16; N]> {
    std::iter::from_fn(move || {
        let line = data.first_chunk();
        data = data.get(stride..).unwrap_or_default();
        line
    })
}

/// The block inter prediction process from a reference of the same size:
/// `w` by `h` samples from the position `start` in sixteenths of a sample.
/// Whole blocks are 2, 4 or a multiple of 8 samples wide.
#[allow(clippy::too_many_arguments)]
pub fn predict_unscaled<const PREP: bool>(
    rounding: Rounding<PREP>,
    source: Source,
    start: (i32, i32),
    filters: [&[[i8; 8]; 16]; 2],
    (w, h): (usize, usize),
    out: &mut [u16],
    out_stride: usize,
    buffers: &mut Buffers,
) {
    let (x, y) = (start.0 >> 4, start.1 >> 4);
    let filter = |of: &[[i8; 8]; 16], at: i32| {
        (at & 15 != 0).then(|| Taps::new(&of[(at & 15) as usize]))
    };
    let along = filter(filters[1], start.0);
    let down = filter(filters[0], start.1);
    let (before_x, more_x) = if along.is_some() { (3, 7) } else { (0, 0) };
    let (before_y, more_y) = if down.is_some() { (3, 7) } else { (0, 0) };
    let whole = w.next_multiple_of(8);
    let Buffers { edge, rows, pairs, sums, narrow, .. } = buffers;
    let (data, stride) = source.area(
        x - before_x,
        y - before_y,
        whole + more_x,
        h + more_y,
        edge,
        EDGE_STRIDE,
    );
    if along.is_none() && down.is_none() {
        copy(rounding, data, stride, (w, h), out, out_stride);
        return;
    }
    let (along, down) = (along.as_ref(), down.as_ref());
    let mut strip = Strip { rounding, stride, along, down, h, rows, pairs, sums };
    if w < 8 {
        strip.filter(data, narrow, 8);
        for (out, line) in out.chunks_mut(out_stride).zip(narrow.as_chunks::<8>().0).take(h) {
            for (out, sample) in out[..w].iter_mut().zip(line) {
                *out = *sample;
            }
        }
        return;
    }
    for x in (0..w).step_by(8) {
        strip.filter(&data[x..], &mut out[x..], out_stride);
    }
}

/// A block without a fraction.
fn copy<const PREP: bool>(
    rounding: Rounding<PREP>,
    data: &[u16],
    stride: usize,
    (w, h): (usize, usize),
    out: &mut [u16],
    out_stride: usize,
) {
    let rows = out.chunks_mut(out_stride).zip(data.chunks(stride)).take(h);
    if !PREP {
        for (out, row) in rows {
            out[..w].copy_from_slice(&row[..w]);
        }
        return;
    }
    let shift = if rounding.bit_depth == 12 { 2 } else { 4 };
    let bias = rounding.bias() as u16;
    for (out, row) in rows {
        for (out, sample) in out[..w].iter_mut().zip(&row[..w]) {
            *out = (sample << shift).wrapping_sub(bias);
        }
    }
}

/// How the strips of a block are filtered.
struct Strip<'a, const PREP: bool> {
    rounding: Rounding<PREP>,
    /// Samples from one row of the reference to the next.
    stride: usize,
    along: Option<&'a Taps>,
    down: Option<&'a Taps>,
    /// Rows of the block.
    h: usize,
    rows: &'a mut [Row],
    pairs: &'a mut [Pairs],
    sums: &'a mut [Sums],
}

impl<const PREP: bool> Strip<'_, PREP> {
    /// Filters eight columns. `data` starts three rows above and three
    /// samples to the left of them when there is a filter that way.
    fn filter(&mut self, data: &[u16], out: &mut [u16], out_stride: usize) {
        let Strip { rounding, stride, h, .. } = *self;
        let is_8bit = rounding.bit_depth == 8;
        let max = ((1u32 << rounding.bit_depth) - 1) as i16;
        let Some(down) = self.down else {
            let along = self.along.expect("one of the filters is there");
            if is_8bit {
                let size = (h, out_stride);
                match along.count {
                    4 => along_small_only::<4, PREP>(data, stride, &along.middle(), size, out),
                    6 => along_small_only::<6, PREP>(data, stride, &along.middle(), size, out),
                    _ => along_small_only::<8, PREP>(data, stride, &along.middle(), size, out),
                }
            } else {
                let (add, shift) = rounding.along();
                self.along_large(data, along, add - (rounding.bias() << shift), h);
                store::<PREP>(&self.sums[..h], shift, max, out, out_stride);
            }
            return;
        };
        let count = h + 7;
        match self.along {
            None => {
                load(data, stride, &mut self.rows[..count]);
                if is_8bit {
                    let rows = &self.rows[..count];
                    match down.count {
                        4 => down_small::<4, PREP>(rows, &down.middle(), out, out_stride),
                        6 => down_small::<6, PREP>(rows, &down.middle(), out, out_stride),
                        _ => down_small::<8, PREP>(rows, &down.middle(), out, out_stride),
                    }
                    return;
                }
            }
            Some(along) if is_8bit => {
                let rows = &mut self.rows[..count];
                match along.count {
                    4 => along_small::<4>(data, stride, &along.middle(), rows),
                    6 => along_small::<6>(data, stride, &along.middle(), rows),
                    _ => along_small::<8>(data, stride, &along.middle(), rows),
                }
            }
            Some(along) => {
                let (add, shift) = rounding.first();
                self.along_large(data, along, add, count);
                pack(&self.sums[..count], shift, &mut self.rows[..count]);
            }
        }
        let (add, shift) =
            if self.along.is_some() { rounding.second() } else { rounding.down() };
        let pairs = &mut self.pairs[..count - 1];
        interleave(&self.rows[..count], pairs);
        let sums = &mut self.sums[..h];
        sums.fill([add - (rounding.bias() << shift); 8]);
        for (row, taps) in down.pairs() {
            add_pair(&pairs[row..], &taps, sums);
        }
        store::<PREP>(sums, shift, max, out, out_stride);
    }

    /// A filter along `count` rows of samples of any depth.
    fn along_large(&mut self, data: &[u16], taps: &Taps, add: i32, count: usize) {
        let sums = &mut self.sums[..count];
        sums.fill([add; 8]);
        for (column, taps) in taps.pairs() {
            add_line_pair(&data[column..], self.stride, &taps, sums);
        }
    }
}

/// `N` rows, or `N` places in a row, weighted. With 8 bit samples a sum fits
/// in 16 bits: no filter's coefficients of one sign add up to more than 92.
///
/// The loops count on purpose: with iterators the code gets a quarter
/// longer.
#[allow(clippy::needless_range_loop)]
#[inline(always)]
fn weigh<const N: usize>(at: impl Fn(usize, usize) -> i16, taps: &[i16; N], add: i16) -> Row {
    // In two halves: with eight rows of eight columns in one loop the
    // compiler would make its vectors along the rows.
    let mut sum = [add; 8];
    let mut more = [0; 8];
    for k in 0..N / 2 {
        for i in 0..8 {
            sum[i] += at(k, i) * taps[k];
        }
    }
    for k in N / 2..N {
        for i in 0..8 {
            more[i] += at(k, i) * taps[k];
        }
    }
    for i in 0..8 {
        sum[i] += more[i];
    }
    sum
}

/// Stores the results of the only filter of 8 bit samples.
#[inline(always)]
fn close_small<const PREP: bool>(sum: &Row, out: &mut [u16; 8]) {
    for i in 0..8 {
        out[i] = if PREP { (sum[i] >> 2) as u16 } else { (sum[i] >> 6).clamp(0, 255) as u16 };
    }
}

/// The filter along the rows of 8 bit samples, before one down the columns.
#[inline(never)]
fn along_small<const N: usize>(data: &[u16], stride: usize, taps: &[i16; N], rows: &mut [Row]) {
    let first = const { (8 - N) / 2 };
    for (out, line) in rows.iter_mut().zip(lines::<15>(data, stride)) {
        let sum = weigh(|k, i| line[first + k + i] as i16, taps, 2);
        for i in 0..8 {
            out[i] = sum[i] >> 2;
        }
    }
}

/// The same when it is the only filter.
#[inline(never)]
fn along_small_only<const N: usize, const PREP: bool>(
    data: &[u16],
    stride: usize,
    taps: &[i16; N],
    (h, out_stride): (usize, usize),
    out: &mut [u16],
) {
    let first = const { (8 - N) / 2 };
    let add = if PREP { 2 } else { 34 };
    for (line, out) in lines::<15>(data, stride).take(h).zip(lines_mut(out, out_stride)) {
        close_small::<PREP>(&weigh(|k, i| line[first + k + i] as i16, taps, add), out);
    }
}

/// The filter down the columns of 8 bit samples, when it is the only one.
/// `rows` has the rows for eight coefficients.
#[inline(never)]
fn down_small<const N: usize, const PREP: bool>(
    rows: &[Row],
    taps: &[i16; N],
    out: &mut [u16],
    out_stride: usize,
) {
    let add = if PREP { 2 } else { 32 };
    let rows = &rows[(8 - N) / 2..rows.len() - (8 - N) / 2];
    for (rows, out) in rows.array_windows::<N>().zip(lines_mut(out, out_stride)) {
        close_small::<PREP>(&weigh(|k, i| rows[k][i], taps, add), out);
    }
}

/// Copies eight columns of the reference.
#[inline(never)]
fn load(data: &[u16], stride: usize, rows: &mut [Row]) {
    for (row, line) in rows.iter_mut().zip(lines::<8>(data, stride)) {
        for i in 0..8 {
            row[i] = line[i] as i16;
        }
    }
}

/// Puts each row together with the next one.
#[inline(never)]
fn interleave(rows: &[Row], pairs: &mut [Pairs]) {
    for ([a, b], pairs) in rows.array_windows::<2>().zip(pairs) {
        for i in 0..8 {
            pairs[2 * i] = a[i];
            pairs[2 * i + 1] = b[i];
        }
    }
}

/// Adds the products of a pair of coefficients.
#[inline(always)]
fn add_products(pairs: &Pairs, taps: &Pairs, sum: &mut Sums) {
    let mut products = [0; 16];
    for i in 0..16 {
        products[i] = i32::from(pairs[i]) * i32::from(taps[i]);
    }
    for i in 0..8 {
        // In this order the compiler finds the instruction for it.
        sum[i] += products[2 * i + 1] + products[2 * i];
    }
}

/// Adds a pair of coefficients down the columns to the sums of all rows. A
/// pass for each pair is faster than one for all of them: the compiler
/// doesn't find the instruction in a longer sum.
#[inline(never)]
fn add_pair(pairs: &[Pairs], taps: &Pairs, sums: &mut [Sums]) {
    for (sum, pairs) in sums.iter_mut().zip(pairs) {
        add_products(pairs, taps, sum);
    }
}

/// The same along the rows. `data` starts at the sample for the first
/// coefficient of the pair.
#[inline(never)]
fn add_line_pair(data: &[u16], stride: usize, taps: &Pairs, sums: &mut [Sums]) {
    for (sum, line) in sums.iter_mut().zip(lines::<9>(data, stride)) {
        let mut pairs = [0; 16];
        for i in 0..8 {
            pairs[2 * i] = line[i] as i16;
            pairs[2 * i + 1] = line[i + 1] as i16;
        }
        add_products(&pairs, taps, sum);
    }
}

/// `sum >> shift`, for results that fit in 16 bits. In this form the
/// compiler knows that they do. No filter shifts by more than 16.
#[inline(always)]
fn shifted(sum: i32, shift: u32) -> i16 {
    ((sum << ((16 - shift) & 15)) >> 16) as i16
}

/// The rows after the first filter from their sums.
#[inline(never)]
fn pack(sums: &[Sums], shift: u32, rows: &mut [Row]) {
    for (row, sum) in rows.iter_mut().zip(sums) {
        for i in 0..8 {
            row[i] = shifted(sum[i], shift);
        }
    }
}

/// Stores the results of the last filter: samples up to `max`, or
/// predictions as they are.
#[inline(never)]
fn store<const PREP: bool>(
    sums: &[Sums],
    shift: u32,
    max: i16,
    out: &mut [u16],
    out_stride: usize,
) {
    for (sum, out) in sums.iter().zip(lines_mut(out, out_stride)) {
        for i in 0..8 {
            let value = shifted(sum[i], shift);
            out[i] = if PREP { value as u16 } else { value.max(0).min(max) as u16 };
        }
    }
}

/// The block inter prediction process (7.11.3.4) from a reference of another
/// size: every sample has its own position, `step` apart in 1024ths of a
/// sample.
#[allow(clippy::too_many_arguments)]
pub fn predict_scaled<const PREP: bool>(
    rounding: Rounding<PREP>,
    source: Source,
    start: (i32, i32),
    step: (i32, i32),
    filters: [&[[i8; 8]; 16]; 2],
    (w, h): (usize, usize),
    out: &mut [u16],
    out_stride: usize,
    buffers: &mut Buffers,
) {
    // Whole samples and the filter for the fraction.
    let position = |start: i32, step: i32, i: usize, filter: usize| {
        let p = (start & 1023) + step * i as i32;
        ((p >> 10) as usize, &filters[filter][(p >> 6 & 15) as usize])
    };
    let source_w = position(start.0, step.0, w - 1, 1).0 + 8;
    let source_h = position(start.1, step.1, h - 1, 0).0 + 8;
    let (data, stride) = source.area(
        (start.0 >> 10) - 3,
        (start.1 >> 10) - 3,
        source_w,
        source_h,
        &mut buffers.edge,
        EDGE_STRIDE,
    );
    let sum_of = |samples: [i32; 8], taps: &[i8; 8]| -> i32 {
        samples.iter().zip(taps).map(|(s, &t)| s * i32::from(t)).sum()
    };
    let rows = &mut buffers.wide_rows[..source_h];
    let (add, shift) = rounding.first();
    for (y, row) in rows.iter_mut().enumerate() {
        for (c, value) in row[..w].iter_mut().enumerate() {
            let (at, taps) = position(start.0, step.0, c, 1);
            let samples: &[u16; 8] =
                data[y * stride + at..].first_chunk().expect("the area holds them");
            let samples = samples.map(i32::from);
            *value = ((sum_of(samples, taps) + add) >> shift) as i16;
        }
    }
    let (add, shift) = rounding.second();
    for (r, out) in out.chunks_mut(out_stride).take(h).enumerate() {
        let (at, taps) = position(start.1, step.1, r, 0);
        let rows: &[[i16; MAX_BLOCK]; 8] =
            rows[at..at + 8].try_into().expect("the rows are filtered");
        for (c, value) in out[..w].iter_mut().enumerate() {
            let samples = std::array::from_fn(|k| i32::from(rows[k][c]));
            *value = rounding.close((sum_of(samples, taps) + add) >> shift);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::frame::Plane;
    use super::super::inter_tables::SUBPEL_FILTERS;
    use super::*;

    /// The block inter prediction process (7.11.3.4) as it is printed, with
    /// the rounding variables of 7.11.3.2. The positions are in 1024ths of a
    /// sample.
    fn direct(
        (bit_depth, is_compound): (u8, bool),
        plane: &Plane,
        (start_x, start_y): (i32, i32),
        (step_x, step_y): (i32, i32),
        kinds: [usize; 2],
        (w, h): (usize, usize),
    ) -> Vec<i32> {
        let (first, second) = match (bit_depth, is_compound) {
            (12, false) => (5, 9),
            (12, true) => (5, 7),
            (_, false) => (3, 11),
            (_, true) => (3, 7),
        };
        let round = |v: i32, shift: u32| (v + (1 << (shift - 1))) >> shift;
        // The table has halved coefficients.
        let taps = |kind: usize, at: i32| {
            SUBPEL_FILTERS[kind][(at >> 6 & 15) as usize].map(|c| 2 * i32::from(c))
        };
        let sample = |x: i32, y: i32| {
            let x = x.clamp(0, plane.width as i32 - 1) as usize;
            let y = y.clamp(0, plane.height as i32 - 1) as usize;
            i32::from(plane.row(y)[x])
        };
        let mut out = Vec::new();
        for r in 0..h as i32 {
            let y = (start_y & 1023) + step_y * r;
            for c in 0..w as i32 {
                let x = start_x + step_x * c;
                let filter = taps(kinds[1], x);
                let row = |t: i32| {
                    let y = (start_y >> 10) + (y >> 10) + t - 3;
                    let sum = (0..8).map(|t| filter[t as usize] * sample((x >> 10) + t - 3, y));
                    round(sum.sum(), first)
                };
                let filter = taps(kinds[0], y);
                out.push(round((0..8).map(|t| filter[t as usize] * row(t)).sum(), second));
            }
        }
        out
    }

    /// A picture of samples that are random, or for an odd `seed` only the
    /// lowest and the highest, on which sums get largest.
    fn noise(seed: u32, bit_depth: u8) -> Plane {
        let mut plane = Plane::new(40, 24, (48, 24));
        let mut state = seed;
        let max = (1u32 << bit_depth) - 1;
        for sample in &mut plane.data {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12345);
            let random = state >> 16;
            *sample = if seed & 1 == 0 { random & max } else { max * (random & 1) } as u16;
        }
        plane
    }

    /// Compares both kinds of prediction with the printed process.
    fn check<const PREP: bool>(bit_depth: u8) {
        let rounding = Rounding::<PREP> { bit_depth };
        let max = (1 << bit_depth) - 1;
        let bias = if bit_depth > 8 { BIAS } else { 0 };
        let mut buffers = Buffers::default();
        // Starts inside and outside the picture, with and without a fraction
        // on either side, in 16ths.
        let starts = [(48, 64), (53, 64), (48, 75), (-93, 71), (600, 377), (5, -200), (137, 129)];
        for (i, start) in starts.into_iter().enumerate() {
            let plane = noise(i as u32 + 4, bit_depth);
            for (j, size) in [(4, 4), (8, 8), (16, 8), (2, 2), (8, 16)].into_iter().enumerate() {
                let kinds = [(i + j) % 6, (i + 2 * j + 1) % 6];
                let filters = kinds.map(|kind| &SUBPEL_FILTERS[kind]);
                let source = Source { plane: &plane, sub: (0, 0) };
                for step in [(1024, 1024), (2048, 1500), (700, 512)] {
                    // The fraction below a 16th only matters with a scale.
                    let at = (start.0 * 64, start.1 * 64);
                    let at = if step.0 == 1024 { at } else { (at.0 + 33, at.1 + 60) };
                    let mut out = vec![0; size.0 * size.1];
                    if step.0 == 1024 {
                        predict_unscaled(
                            rounding, source, start, filters, size, &mut out, size.0, &mut buffers,
                        );
                    } else {
                        predict_scaled(
                            rounding, source, at, step, filters, size, &mut out, size.0,
                            &mut buffers,
                        );
                    }
                    let expected: Vec<u16> =
                        direct((bit_depth, PREP), &plane, at, step, kinds, size)
                            .into_iter()
                            .map(|v| if PREP { v - bias } else { v.clamp(0, max) } as u16)
                            .collect();
                    assert_eq!(out, expected, "{bit_depth} bits, {start:?} {size:?} {step:?}");
                }
            }
        }
    }

    #[test]
    fn predictions_round_as_printed_at_every_bit_depth() {
        for bit_depth in [8, 10, 12] {
            check::<false>(bit_depth);
            check::<true>(bit_depth);
        }
    }
}
