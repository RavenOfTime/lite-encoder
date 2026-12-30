//! Small steps on 16-bit values that the compiler turns into vector
//! instructions, for the filters and the transforms.
//!
//! They are function calls on purpose. Inlined into a longer computation the
//! compiler joins them with their surroundings and moves or multiplies every
//! value on its own.

/// The first `N` samples of each row, as long as there are rows. The
/// iterators of the standard library would begin with a division.
#[inline(always)]
pub fn lines<T, const N: usize>(
    mut data: &[T],
    stride: usize,
) -> impl Iterator<Item = &[T; N]> {
    std::iter::from_fn(move || {
        let line = data.first_chunk();
        data = data.get(stride..).unwrap_or_default();
        line
    })
}

/// The same for rows to be written.
#[inline(always)]
pub fn lines_mut<T, const N: usize>(
    mut data: &mut [T],
    stride: usize,
) -> impl Iterator<Item = &mut [T; N]> {
    std::iter::from_fn(move || {
        let all = std::mem::take(&mut data);
        let (line, rest) = all.split_at_mut(stride.min(all.len()));
        data = rest;
        line.first_chunk_mut()
    })
}

/// `values.fill(value)` for the entries of the few 4x4 blocks that a block has
/// next to each other. `fill` calls the C library, which takes longer than
/// writing them.
#[inline(always)]
pub fn fill_few<V: Copy>(values: &mut [V], value: V) {
    /// Fills `N` to `2 * N` values: the first ones and the last ones.
    #[inline(always)]
    fn ends<V: Copy, const N: usize>(values: &mut [V], value: V) {
        if let Some(first) = values.first_chunk_mut::<N>() {
            *first = [value; N];
        }
        if let Some(last) = values.last_chunk_mut::<N>() {
            *last = [value; N];
        }
    }
    match values.len() {
        0..=2 => ends::<V, 1>(values, value),
        3..=4 => ends::<V, 2>(values, value),
        5..=8 => ends::<V, 4>(values, value),
        9..=16 => ends::<V, 8>(values, value),
        17..=32 => ends::<V, 16>(values, value),
        _ => values.fill(value),
    }
}

/// Belongs into a loop over rows whose bodies are to become vector
/// instructions. Without it the compiler may make vectors out of one value of
/// each of several rows, which it has to collect one by one. This costs no
/// instruction.
#[inline(always)]
pub fn row_by_row() {
    std::hint::black_box(());
}

/// Copies rows of `L` values, of which `left` or all count, to rows of
/// `stride`.
#[inline(always)]
pub fn spread<V: Copy, const L: usize>(rows: &[[V; L]], out: &mut [V], stride: usize, left: usize) {
    #[inline(always)]
    fn columns<V: Copy, const L: usize, const W: usize>(
        rows: &[[V; L]],
        out: &mut [V],
        stride: usize,
    ) {
        for (out, row) in lines_mut::<V, W>(out, stride).zip(rows) {
            *out = *row.first_chunk().expect("there are at least W columns");
        }
    }
    match left {
        _ if left >= L => columns::<V, L, L>(rows, out, stride),
        4 => columns::<V, L, 4>(rows, out, stride),
        2 => columns::<V, L, 2>(rows, out, stride),
        _ => {
            for (out, row) in out.chunks_mut(stride).zip(rows) {
                out[..left].copy_from_slice(&row[..left]);
            }
        }
    }
}

/// The same as [`interleave_halves`] as a part of a kernel. The compiler
/// makes vectors of it as long as `AREA` is 64 or more.
#[inline(always)]
pub fn interleave<T: Copy, const AREA: usize>(from: &[T; AREA], to: &mut [T; AREA]) {
    let (first, second) = from.split_at(AREA / 2);
    for (pair, (&a, &b)) in to.as_chunks_mut().0.iter_mut().zip(first.iter().zip(second)) {
        *pair = [a, b];
    }
}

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

/// The values of two rows side by side.
#[inline(always)]
pub fn in_pairs<const W: usize>(a: &[i16; W], b: &[i16; W]) -> [[i16; 2]; W] {
    let mut pairs = [[0; 2]; W];
    for i in 0..W {
        pairs[i] = [a[i], b[i]];
    }
    pairs
}

/// `a * x + b * y` for each pair of values and of factors. In this form the
/// compiler finds the instruction for sums of two products, as long as it knows
/// nothing about the factors.
#[inline(always)]
pub fn sums_of_two<const W: usize>(
    pairs: &[[i16; 2]; W],
    factors: &[[i16; 2]; 16],
) -> [i32; W] {
    let mut products = [[0; 2]; W];
    for i in 0..W {
        products[i][0] = i32::from(pairs[i][0]) * i32::from(factors[i][0]);
        products[i][1] = i32::from(pairs[i][1]) * i32::from(factors[i][1]);
    }
    let mut sums = [0; W];
    for i in 0..W {
        sums[i] = products[i][1] + products[i][0];
    }
    sums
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_few_values_are_filled_and_no_others() {
        for len in 0..40 {
            let mut values = [1u8; 48];
            fill_few(&mut values[4..4 + len], 7);
            for (i, &value) in values.iter().enumerate() {
                assert_eq!(value, if (4..4 + len).contains(&i) { 7 } else { 1 }, "{len} {i}");
            }
        }
    }
}
