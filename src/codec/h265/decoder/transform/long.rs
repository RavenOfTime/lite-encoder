//! Residual samples in 32-bit arithmetic and more, for samples of up to 16
//! bits and coefficients of up to 22.
//!
//! The transform is the product with the matrix as it is, but for one of its
//! symmetries, which halves the work. That is slower than what [`super`] does,
//! and pictures like these are rare.

use std::ops::{Add, AddAssign, Mul, Sub};

use super::{Transform, FIRST_SHIFT, MATRIX};
use crate::avx2::{self, Kernel};

/// `transMatrix` (8-316), one line for each coefficient.
const DST: [[i8; 4]; 4] = [[29, 55, 74, 84], [74, 74, 0, -74], [84, -29, -74, 55], [55, -84, 74, -29]];

/// Turns the scaled coefficients of one block into its residual samples, in
/// place: 8.6.2 from step 2 on. `bd_shift` is `bdShift`, and coefficients have
/// `range` bits and a sign.
///
/// `block` is as in [`super::residual`].
pub fn residual(
    transform: Transform,
    log2_size: u32,
    block: &mut [i32],
    (columns, rows): (usize, usize),
    bd_shift: u32,
    range: u32,
) {
    let log2_size = log2_size.clamp(2, 5);
    let Some(block) = block.get_mut(..1 << (2 * log2_size)) else {
        return;
    };
    let most = (1 << range) - 1;
    if transform == Transform::Skip {
        // `tsShift`, which leaves up to 32 bits.
        let ts_shift = 5 + log2_size;
        for value in block {
            *value = (((i64::from(*value) << ts_shift) + (1 << (bd_shift - 1))) >> bd_shift) as i32;
        }
    } else if transform == Transform::Dct && columns <= 1 && rows <= 1 {
        // Every sample comes out the same.
        let once = |x: i32, shift: u32| (64 * i64::from(x) + (1 << (shift - 1))) >> shift;
        let first = once(block[0], FIRST_SHIFT).clamp(-i64::from(most) - 1, i64::from(most));
        block.fill(once(first as i32, bd_shift) as i32);
    } else if range == 15 {
        // The sizes in a column of the matrix add up to at most 2880, so sums
        // of 16-bit coefficients stay below 2^27.
        by_size::<i32>(transform, log2_size, block, [rows, columns], bd_shift, most);
    } else {
        by_size::<i64>(transform, log2_size, block, [rows, columns], bd_shift, most);
    }
}

/// A number that holds the sums of the transform.
trait Sum: Copy + Default + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + AddAssign + From<i32> {
    /// `(self + round) >> shift`, clipped to `most` and `-most - 1`.
    fn finish(self, shift: u32, most: i32) -> i32;
}

impl Sum for i32 {
    #[inline(always)]
    fn finish(self, shift: u32, most: i32) -> i32 {
        ((self + (1 << (shift - 1))) >> shift).max(-most - 1).min(most)
    }
}

impl Sum for i64 {
    #[inline(always)]
    fn finish(self, shift: u32, most: i32) -> i32 {
        ((self + (1 << (shift - 1))) >> shift).max(i64::from(-most - 1)).min(i64::from(most)) as i32
    }
}

fn by_size<T: Sum>(transform: Transform, log2_size: u32, block: &mut [i32], nonzero: [usize; 2], shift: u32, most: i32) {
    let is_dst = transform == Transform::Dst;
    match log2_size {
        2 => avx2::run(BothWays::<T, 4>::new(block, nonzero, shift, most, is_dst)),
        3 => avx2::run(BothWays::<T, 8>::new(block, nonzero, shift, most, is_dst)),
        4 => avx2::run(BothWays::<T, 16>::new(block, nonzero, shift, most, is_dst)),
        _ => avx2::run(BothWays::<T, 32>::new(block, nonzero, shift, most, is_dst)),
    }
}

/// The two transforms of 8.6.4.1 and the rounding of (8-299).
struct BothWays<'a, T, const N: usize> {
    block: &'a mut [[i32; N]; N],
    /// Rows, then columns, from which on all coefficients are 0.
    nonzero: [usize; 2],
    shift: u32,
    most: i32,
    /// Whether it is the 4x4 transform of intra luma blocks.
    is_dst: bool,
    sums: std::marker::PhantomData<T>,
}

impl<'a, T, const N: usize> BothWays<'a, T, N> {
    fn new(block: &'a mut [i32], nonzero: [usize; 2], shift: u32, most: i32, is_dst: bool) -> Self {
        let block = block.as_chunks_mut().0.first_chunk_mut().expect("a whole block");
        BothWays { block, nonzero, shift, most, is_dst, sums: std::marker::PhantomData }
    }
}

impl<T: Sum, const N: usize> Kernel for BothWays<'_, T, N> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Self { block, nonzero: [rows, columns], shift, most, is_dst, .. } = self;
        let one_way = |x: &[[i32; N]; N], nonzero: usize, end: (u32, i32), y: &mut [[i32; N]; N]| {
            if is_dst {
                dst::<T, N>(x, end, y);
            } else {
                dct::<T, N>(x, nonzero.min(N), end, y);
            }
        };
        let mut g = [[0; N]; N];
        one_way(block, rows, (FIRST_SHIFT, most), &mut g);
        let mut r = [[0; N]; N];
        // The residual samples are not clipped. They have at most 24 bits.
        one_way(&turned(&g), columns, (shift, i32::MAX), &mut r);
        *block = turned(&r);
    }
}

#[inline(always)]
fn turned<const N: usize>(block: &[[i32; N]; N]) -> [[i32; N]; N] {
    let mut out = [[0; N]; N];
    for (y, row) in block.iter().enumerate() {
        for (x, &value) in row.iter().enumerate() {
            out[x][y] = value;
        }
    }
    out
}

/// Adds `factor` times each of `values` to `sums`.
#[inline(always)]
fn add<T: Sum, const N: usize>(sums: &mut [T; N], factor: i8, values: &[i32; N]) {
    let factor = T::from(i32::from(factor));
    for (sum, &value) in sums.iter_mut().zip(values) {
        *sum += factor * T::from(value);
    }
}

/// The transform for `trType` 0 (8-317) down all columns of `x`, whose rows
/// are 0 from `nonzero` on, with the rounding and clipping after it.
#[inline(always)]
fn dct<T: Sum, const N: usize>(
    x: &[[i32; N]; N],
    nonzero: usize,
    (shift, most): (u32, i32),
    y: &mut [[i32; N]; N],
) {
    for i in 0..N / 2 {
        // Column `N - 1 - i` of the matrix is column `i` with the odd lines
        // negated.
        let mut halves = [[T::default(); N]; 2];
        for (j, x) in x[..nonzero].iter().enumerate() {
            add(&mut halves[j % 2], MATRIX[j * 32 / N][i], x);
        }
        let [even, odd] = halves;
        for lane in 0..N {
            y[i][lane] = (even[lane] + odd[lane]).finish(shift, most);
        }
        for lane in 0..N {
            y[N - 1 - i][lane] = (even[lane] - odd[lane]).finish(shift, most);
        }
    }
}

/// The same for `trType` 1 (8-315).
#[inline(always)]
fn dst<T: Sum, const N: usize>(
    x: &[[i32; N]; N],
    (shift, most): (u32, i32),
    y: &mut [[i32; N]; N],
) {
    for (i, y) in y.iter_mut().enumerate() {
        let mut sums = [T::default(); N];
        for (line, x) in DST.iter().zip(x) {
            add(&mut sums, line[i % 4], x);
        }
        for (y, sum) in y.iter_mut().zip(sums) {
            *y = sum.finish(shift, most);
        }
    }
}
