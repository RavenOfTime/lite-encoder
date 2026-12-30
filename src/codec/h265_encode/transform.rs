//! The transforms from samples to coefficients. The standard only has the way
//! back, spec 8.6.4; its matrices are orthogonal but for rounding, so the way
//! there uses the same ones on their side.
//!
//! The coefficients of a block of `N` by `N` samples come out
//! `128 / N` times as large as an orthonormal transform would make them, which
//! is what the way back expects.

use crate::avx2::{self, Kernel};
use crate::codec::h265::decoder::transform as inverse;
pub(super) use crate::codec::h265::decoder::transform::Transform;

/// The first half of each line of `transMatrix`, spec 8-319. The second is the
/// same backwards, with other signs in the odd lines.
const MATRIX: [[i16; 16]; 32] = matrix();

/// Line `k` holds `64 * sqrt(2) * cos((2 * m + 1) * k * pi / 64)`, but for some
/// that were tuned by hand. So it is enough to know the 31 numbers of its first
/// column, by the angle in parts of `pi / 64`.
const COSINES: [i16; 33] = [
    64, 90, 90, 90, 89, 88, 87, 85, 83, 82, 80, 78, 75, 73, 70, 67, 64, 61, 57, 54, 50, 46, 43, 38, 36, 31, 25,
    22, 18, 13, 9, 4, 0,
];

const fn matrix() -> [[i16; 16]; 32] {
    let mut all = [[64; 16]; 32];
    let mut k = 1;
    while k < 32 {
        let mut m = 0;
        while m < 16 {
            // The angle, brought into the first quarter of a turn.
            let angle = (2 * m + 1) * k % 128;
            let angle = if angle > 64 { 128 - angle } else { angle };
            all[k][m] = if angle > 32 { -COSINES[64 - angle] } else { COSINES[angle] };
            m += 1;
        }
        k += 1;
    }
    all
}

/// The coefficients of a residual block of `1 << log2_size` samples each way.
/// Both lie row by row. The residual of 8-bit samples has 9 bits.
pub(super) fn forward(transform: Transform, log2_size: u32, residual: &[i16], out: &mut [i16]) {
    match (transform, log2_size) {
        (Transform::Dst, _) => small::<true>(residual, out),
        (_, 2) => small::<false>(residual, out),
        (_, 3) => both_ways::<8>(residual, out),
        (_, 4) => both_ways::<16>(residual, out),
        _ => both_ways::<32>(residual, out),
    }
}

/// The samples that a block of levels, already scaled, adds to the prediction:
/// what a decoder makes of it. All values outside the first `columns` and
/// `rows` are 0.
pub(super) fn backward(transform: Transform, log2_size: u32, block: &mut [i16], (columns, rows): (usize, usize)) {
    inverse::residual(transform, log2_size, block, columns, rows, 8);
}

/// Both transforms of a block of 4x4 samples.
fn small<const DST: bool>(residual: &[i16], out: &mut [i16]) {
    let (Some(residual), Some(out)) = (residual.first_chunk::<16>(), out.first_chunk_mut::<16>()) else {
        return;
    };
    let once = |x: &[i16; 16], shift: u32| {
        let mut y = [0i16; 16];
        let round = 1 << (shift - 1);
        for lane in 0..4 {
            let [a, b, c, d] = [0, 1, 2, 3].map(|row| i32::from(x[row * 4 + lane]));
            let sums = if DST {
                // Spec 8-316.
                [
                    29 * a + 55 * b + 74 * c + 84 * d,
                    74 * (a + b - d),
                    84 * a - 29 * b - 74 * c + 55 * d,
                    55 * a - 84 * b + 74 * c - 29 * d,
                ]
            } else {
                let (outer, inner) = (a - d, b - c);
                [
                    64 * (a + d) + 64 * (b + c),
                    83 * outer + 36 * inner,
                    64 * (a + d) - 64 * (b + c),
                    36 * outer - 83 * inner,
                ]
            };
            // On its side, for the next time.
            for (k, sum) in sums.into_iter().enumerate() {
                y[lane * 4 + k] = ((sum + round) >> shift) as i16;
            }
        }
        y
    };
    *out = once(&once(residual, 1), 8);
}

/// Both transforms of a larger block.
fn both_ways<const N: usize>(residual: &[i16], out: &mut [i16]) {
    let (Some(residual), Some(out)) =
        (residual.as_chunks::<N>().0.first_chunk::<N>(), out.as_chunks_mut::<N>().0.first_chunk_mut::<N>())
    else {
        return;
    };
    let log2_size = N.ilog2();
    let mut turned = [[0; N]; N];
    // One bit less than there is room for, so that sums of two results still
    // fit into 16 bits.
    avx2::run(Lists { x: residual, shift: log2_size, y: &mut turned });
    avx2::run(Lists { x: &turned, shift: log2_size + 5, y: out });
}

/// The transform of `N` lists of `N` values each. Value `k` of the result for
/// list `i` goes to `y[k][i]`, so that doing it twice turns the block back.
///
/// The even lines of the matrix are the same backwards, and the odd ones the
/// same but for the sign. So half as many products are enough, of sums and
/// differences of two values each.
struct Lists<'a, const N: usize> {
    x: &'a [[i16; N]; N],
    shift: u32,
    y: &'a mut [[i16; N]; N],
}

impl<const N: usize> Kernel for Lists<'_, N> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Lists { x, shift, y } = self;
        let round = 1 << (shift - 1);
        for (i, x) in x.iter().enumerate() {
            let mut sums = [0i16; 16];
            let mut differences = [0i16; 16];
            for m in 0..N / 2 {
                sums[m] = x[m].wrapping_add(x[N - 1 - m]);
                differences[m] = x[m].wrapping_sub(x[N - 1 - m]);
            }
            for k in 0..N / 2 {
                let line = 2 * k * (32 / N) % 32;
                y[2 * k][i] = ((product::<N>(&MATRIX[line], &sums) + round) >> shift) as i16;
                y[2 * k + 1][i] = ((product::<N>(&MATRIX[line + 32 / N], &differences) + round) >> shift) as i16;
            }
        }
    }
}

/// Half a line of the matrix times half a list.
#[inline(always)]
fn product<const N: usize>(line: &[i16; 16], list: &[i16; 16]) -> i32 {
    let mut sum = 0;
    for m in 0..N / 2 {
        sum += i32::from(line[m]) * i32::from(list[m]);
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(seed: u32) -> impl FnMut(i32) -> i32 {
        let mut state = seed;
        move |most| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as i32 % (2 * most + 1) - most
        }
    }

    /// What comes back is what went in, but for the rounding and the few tenths
    /// of a percent by which the lines of the matrix are not at right angles.
    /// And the coefficients are as large as they should be.
    #[test]
    fn the_way_back_undoes_it() {
        for (transform, log2_size) in
            [(Transform::Dst, 2), (Transform::Dct, 2), (Transform::Dct, 3), (Transform::Dct, 4), (Transform::Dct, 5)]
        {
            let mut noise = noise(log2_size);
            for most in [1, 20, 255] {
                let count = 1 << (2 * log2_size);
                let residual: Vec<i16> = (0..count).map(|_| noise(most) as i16).collect();
                let mut coefficients = vec![0; count];
                forward(transform, log2_size, &residual, &mut coefficients);
                let energy = |values: &[i16]| values.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
                let gain = (energy(&coefficients) / energy(&residual)).sqrt() / f64::from(128 >> log2_size);
                assert!((gain - 1.0).abs() < 0.03, "{transform:?} {log2_size} {most}: {gain}");
                let size = 1 << log2_size;
                backward(transform, log2_size, &mut coefficients, (size, size));
                let error = residual.iter().zip(&coefficients).map(|(a, b)| (a - b).abs()).max();
                assert!(error <= Some(1 + most as i16 / 64), "{transform:?} {log2_size} {most}: {error:?}");
            }
        }
    }

    /// The largest numbers there can be neither overflow nor lose their sign.
    #[test]
    fn extremes_stay_within_their_type() {
        for log2_size in 2..=5 {
            let size = 1usize << log2_size;
            for (line, value) in [(0, 255), (0, -255), (1, 255), (size - 1, 255)] {
                // The signs of a line of the matrix in both directions.
                let sign = |m: usize| {
                    let half = MATRIX[line * 32 / size][if m < size / 2 { m } else { size - 1 - m }];
                    if (half < 0) != (m >= size / 2 && line % 2 == 1) { -1 } else { 1 }
                };
                let residual: Vec<i16> = (0..size * size).map(|i| value * sign(i / size) * sign(i % size)).collect();
                let mut coefficients = vec![0; size * size];
                forward(Transform::Dct, log2_size, &residual, &mut coefficients);
                let peak = coefficients[line * size + line];
                assert!(i32::from(peak) * i32::from(value) > 0, "{size} {line}: {peak}");
                backward(Transform::Dct, log2_size, &mut coefficients, (size, size));
                let error = residual.iter().zip(&coefficients).map(|(a, b)| (a - b).abs()).max();
                assert!(error <= Some(7), "{size} {line}: {error:?}");
            }
        }
    }
}
