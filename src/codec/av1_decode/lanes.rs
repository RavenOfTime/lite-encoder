//! Small steps on 16-bit values that the compiler turns into vector
//! instructions, for the filters and the transforms.
//!
//! They are function calls on purpose. Inlined into a longer computation the
//! compiler joins them with their surroundings and moves or multiplies every
//! value on its own.

/// Takes one value of the first half, one of the second half, and so on.
///
/// This turns rows into columns: with as many rows and columns as powers of
/// two, the place of a value is its row number followed by its column
/// number, in binary. Each step moves the first bit of the place to its end.
#[inline(never)]
pub fn interleave_halves<T: Copy, const AREA: usize>(from: &[T; AREA], to: &mut [T; AREA]) {
    let (first, second) = from.split_at(AREA / 2);
    for (pair, (&a, &b)) in to.as_chunks_mut().0.iter_mut().zip(first.iter().zip(second)) {
        *pair = [a, b];
    }
}

/// Turns eight rows of eight values into columns.
#[inline(always)]
pub fn transpose<T: Copy>(rows: &mut [T; 64]) {
    let mut other = *rows;
    interleave_halves(rows, &mut other);
    interleave_halves(&other, rows);
    interleave_halves(rows, &mut other);
    *rows = other;
}

/// The first eight samples of each row, to be written.
#[inline(always)]
pub fn lines_mut(mut data: &mut [u16], stride: usize) -> impl Iterator<Item = &mut [u16; 8]> {
    std::iter::from_fn(move || {
        let all = std::mem::take(&mut data);
        let (line, rest) = all.split_at_mut(stride.min(all.len()));
        data = rest;
        line.first_chunk_mut()
    })
}

/// The sum of eight products.
#[inline(never)]
pub fn weighted_sum(values: &[i16; 8], weights: &[i16; 8]) -> i32 {
    let mut sum = 0;
    for i in 0..8 {
        sum += i32::from(values[i]) * i32::from(weights[i]);
    }
    sum
}
