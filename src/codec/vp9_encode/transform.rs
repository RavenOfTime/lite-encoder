//! The forward transforms: the decoder's inverse ones (spec 8.7) the other way
//! round, in floating point.
//!
//! All of them multiply with a matrix whose rows are at right angles to each
//! other, so what is an error in a coefficient is the same error in the samples.
//! The decoder wants them scaled: a coefficient is 8 times what such a transform
//! gives, or 4 times for 32x32 samples.
//!
//! A cosine transform of a row falls into two of half the length: of the sums of
//! opposite samples, and of their differences, weighted (B. G. Lee, "A new
//! algorithm to compute the discrete cosine transform", 1984). The sine
//! transform for 8 and 16 samples is a cosine transform of the same length with
//! weights before it and sums after it.

use std::f64::consts::PI;
use std::sync::LazyLock;

use crate::avx2::{self, Kernel};
use crate::codec::vp9::tables::{ADST_ADST, ADST_DCT, DCT_ADST};

/// The same value of eight rows or columns.
type Lanes = [f32; 8];

/// The weights of all sizes.
struct Weights {
    /// For halving a cosine transform of 4, 8, 16 and 32 samples.
    halves: [[f32; 16]; 4],
    /// For a sine transform of 8 and of 16 samples.
    sines: [[f32; 16]; 2],
    /// The sine transform of 4 samples as a matrix.
    four: [[f32; 4]; 4],
}

fn weights() -> &'static Weights {
    static WEIGHTS: LazyLock<Weights> = LazyLock::new(|| {
        let half = |angle: f64| (0.5 / angle.cos()) as f32;
        Weights {
            halves: [4, 8, 16, 32].map(|n: usize| {
                std::array::from_fn(|i| if 2 * i < n { half(PI * (2 * i + 1) as f64 / (2 * n) as f64) } else { 0.0 })
            }),
            sines: [8, 16].map(|n: usize| {
                std::array::from_fn(|i| if i < n { half(PI * (2 * i + 1) as f64 / (4 * n) as f64) } else { 0.0 })
            }),
            // Its lengths are 1.5 times those of the cosine transform.
            four: std::array::from_fn(|k| {
                std::array::from_fn(|i| {
                    let angle = PI * ((i + 1) * (2 * k + 1)) as f64 / 9.0;
                    (angle.sin() * (8.0f64 / 9.0).sqrt()) as f32
                })
            }),
        }
    });
    &WEIGHTS
}

#[inline(always)]
fn add(a: Lanes, b: Lanes) -> Lanes {
    let mut out = [0.0; 8];
    for i in 0..8 {
        out[i] = a[i] + b[i];
    }
    out
}

#[inline(always)]
fn sub(a: Lanes, b: Lanes) -> Lanes {
    let mut out = [0.0; 8];
    for i in 0..8 {
        out[i] = a[i] - b[i];
    }
    out
}

#[inline(always)]
fn scale(a: Lanes, by: f32) -> Lanes {
    let mut out = [0.0; 8];
    for i in 0..8 {
        out[i] = a[i] * by;
    }
    out
}

/// A cosine transform of 2 values, not scaled.
#[inline(always)]
fn dct2(x: [Lanes; 2]) -> [Lanes; 2] {
    [add(x[0], x[1]), scale(sub(x[0], x[1]), std::f32::consts::FRAC_1_SQRT_2)]
}

macro_rules! dct {
    ($name:ident, $half:ident, $n:expr, $weights:expr) => {
        #[inline(always)]
        fn $name(x: [Lanes; $n], weights: &Weights) -> [Lanes; $n] {
            const HALF: usize = $n / 2;
            let (mut sums, mut rest) = ([[0.0; 8]; HALF], [[0.0; 8]; HALF]);
            for i in 0..HALF {
                sums[i] = add(x[i], x[$n - 1 - i]);
                rest[i] = scale(sub(x[i], x[$n - 1 - i]), weights.halves[$weights][i]);
            }
            let (sums, rest) = ($half(sums, weights), $half(rest, weights));
            let mut out = [[0.0; 8]; $n];
            for k in 0..HALF {
                out[2 * k] = sums[k];
                out[2 * k + 1] = if k + 1 < HALF { add(rest[k], rest[k + 1]) } else { rest[k] };
            }
            out
        }
    };
}

#[inline(always)]
fn half_of_4(x: [Lanes; 2], _: &Weights) -> [Lanes; 2] {
    dct2(x)
}

dct!(dct4, half_of_4, 4, 0);
dct!(dct8, dct4, 8, 1);

macro_rules! adst {
    ($name:ident, $dct:ident, $n:expr, $weights:expr) => {
        #[inline(always)]
        fn $name(x: [Lanes; $n], weights: &Weights) -> [Lanes; $n] {
            let mut turned = [[0.0; 8]; $n];
            for i in 0..$n {
                turned[i] = scale(x[$n - 1 - i], weights.sines[$weights][i]);
            }
            let y = $dct(turned, weights);
            let mut out = [[0.0; 8]; $n];
            for k in 0..$n {
                let sum = if k + 1 < $n { add(y[k], y[k + 1]) } else { y[k] };
                out[k] = if k % 2 == 1 { scale(sum, -1.0) } else { sum };
            }
            out
        }
    };
}

adst!(adst8, dct8, 8, 0);

#[inline(always)]
fn adst4(x: [Lanes; 4], weights: &Weights) -> [Lanes; 4] {
    let mut out = [[0.0; 8]; 4];
    for (out, row) in out.iter_mut().zip(&weights.four) {
        for (&weight, &x) in row.iter().zip(&x) {
            *out = add(*out, scale(x, weight));
        }
    }
    out
}

/// The first row of a cosine transform is longer than the others by the root
/// of 2, up to here.
#[inline(always)]
fn even<const N: usize>(mut x: [Lanes; N]) -> [Lanes; N] {
    x[0] = scale(x[0], std::f32::consts::FRAC_1_SQRT_2);
    x
}

/// Rows of eight values become columns.
#[inline(always)]
fn turn(x: &[Lanes; 8]) -> [Lanes; 8] {
    // In steps of whole halves and quarters of a register.
    let mut a = [[0.0; 8]; 8];
    for i in 0..4 {
        let (p, q) = (x[i], x[i + 4]);
        a[i] = [p[0], p[1], p[2], p[3], q[0], q[1], q[2], q[3]];
        a[i + 4] = [p[4], p[5], p[6], p[7], q[4], q[5], q[6], q[7]];
    }
    let mut b = [[0.0; 8]; 8];
    for half in [0, 4] {
        for i in 0..2 {
            let (p, q) = (a[half + i], a[half + i + 2]);
            b[half + i] = [p[0], p[1], q[0], q[1], p[4], p[5], q[4], q[5]];
            b[half + i + 2] = [p[2], p[3], q[2], q[3], p[6], p[7], q[6], q[7]];
        }
    }
    let mut out = [[0.0; 8]; 8];
    for quarter in [0, 2, 4, 6] {
        let (p, q) = (b[quarter], b[quarter + 1]);
        out[quarter] = [p[0], q[0], p[2], q[2], p[4], q[4], p[6], q[6]];
        out[quarter + 1] = [p[1], q[1], p[3], q[3], p[5], q[5], p[7], q[7]];
    }
    out
}

// The compiler makes good code of the functions above for up to 8 values. With
// more it copies them from place to place, and what follows is two to three times
// as fast: all columns at once, each step within the block.

/// The bits of `k` in the other order: where value `k` of a transform of `n`
/// values is left.
const fn turned(k: usize, n: usize) -> usize {
    k.reverse_bits() >> (usize::BITS - n.ilog2())
}

/// Two rows of a block.
#[inline(always)]
fn two<const N: usize>(t: &mut [[f32; N]], a: usize, b: usize) -> (&mut [f32; N], &mut [f32; N]) {
    let (first, second) = t.split_at_mut(b);
    (&mut first[a], &mut second[0])
}

/// Sums and weighted differences of opposite values. The differences stay in
/// the order of the values they came from, so they run backwards.
#[inline(always)]
fn split<const N: usize>(t: &mut [[f32; N]], base: usize, n: usize, weights: &[f32; 16]) {
    for i in 0..n / 2 {
        let weight = weights[i & 15];
        let (a, b) = two(t, base + i, base + n - 1 - i);
        for i in 0..N {
            (a[i], b[i]) = (a[i] + b[i], (a[i] - b[i]) * weight);
        }
    }
}

/// The odd values of a transform are the sums of two neighbours in that of the
/// differences. As those ran backwards every other one has the wrong sign.
#[inline(always)]
fn merge<const N: usize>(t: &mut [[f32; N]], base: usize, n: usize) {
    let half = base + n / 2;
    for k in 0..n / 2 - 1 {
        let (to, from) = (half + turned(k, n / 2), half + turned(k + 1, n / 2));
        let (first, second) = two(t, to.min(from), to.max(from));
        let (to, from) = if to < from { (first, &*second) } else { (second, &*first) };
        if k % 2 == 0 {
            for i in 0..N {
                to[i] -= from[i];
            }
        } else {
            for i in 0..N {
                to[i] = from[i] - to[i];
            }
        }
    }
    for value in &mut t[half + turned(n / 2 - 1, n / 2)] {
        *value = -*value;
    }
}

/// Eight values at once, which are as many as there are registers for: fewer
/// trips to memory than with [`split`] and [`merge`] for each step.
#[inline(always)]
fn rows8<const N: usize>(t: &mut [[f32; N]], base: usize, weights: &Weights) {
    let [w0, w1, ..] = weights.halves[0];
    let [v0, v1, v2, v3, ..] = weights.halves[1];
    let t: &mut [[f32; N]; 8] = t[base..].first_chunk_mut().expect("eight rows");
    let [a, b, c, d, e, f, g, h] = t;
    const ROOT: f32 = std::f32::consts::FRAC_1_SQRT_2;
    // A transform of four values, left as `turned` has them.
    let four = |a: f32, b: f32, c: f32, d: f32| {
        let (p, q) = (a + d, b + c);
        let (r, s) = ((a - d) * w0, (b - c) * w1);
        let last = (r - s) * ROOT;
        [p + q, (p - q) * ROOT, r + s + last, last]
    };
    for i in 0..N {
        let sums = four(a[i] + h[i], b[i] + g[i], c[i] + f[i], d[i] + e[i]);
        let rest = four((d[i] - e[i]) * v3, (c[i] - f[i]) * v2, (b[i] - g[i]) * v1, (a[i] - h[i]) * v0);
        [a[i], b[i], c[i], d[i]] = sums;
        // As in `merge`.
        let [y0, y2, y1, y3] = rest;
        (e[i], g[i], f[i], h[i]) = (y0 - y1, y2 - y1, y2 - y3, -y3);
    }
}

macro_rules! rows {
    ($name:ident, $half:ident, $n:expr, $weights:expr) => {
        #[inline(always)]
        fn $name<const N: usize>(t: &mut [[f32; N]], base: usize, weights: &Weights) {
            split(t, base, $n, &weights.halves[$weights]);
            $half(t, base, weights);
            $half(t, base + $n / 2, weights);
            merge(t, base, $n);
        }
    };
}

rows!(rows16, rows8, 16, 2);

/// The first two steps in one: [`split`] of all 32 rows and of both halves.
#[inline(always)]
fn rows32<const N: usize>(t: &mut [[f32; N]], weights: &Weights) {
    let (outer, inner) = (&weights.halves[3], &weights.halves[2]);
    for i in 0..8 {
        let (first, second) = t.split_at_mut(16);
        let (a, b) = two(first, i, 15 - i);
        let (c, d) = two(second, i, 15 - i);
        let (v, w, u) = (outer[i], outer[15 - i], inner[i]);
        for i in 0..N {
            let (p, q) = (a[i] + d[i], b[i] + c[i]);
            let (r, s) = ((a[i] - d[i]) * v, (b[i] - c[i]) * w);
            (a[i], b[i]) = (p + q, (p - q) * u);
            (c[i], d[i]) = (s + r, (s - r) * u);
        }
    }
    for half in [0, 16] {
        rows8(t, half, weights);
        rows8(t, half + 8, weights);
        merge(t, half, 16);
    }
    merge(t, 0, 32);
}

/// One transform of all columns. Value `k` of the result is left at `turned(k)`.
#[inline(always)]
fn once<const N: usize, const ADST: bool>(t: &mut [[f32; N]; N], weights: &Weights) {
    if ADST {
        let sines = &weights.sines[1];
        for i in 0..N / 2 {
            let (a, b) = two(t, i, N - 1 - i);
            let (first, last) = (sines[i & 15], sines[(N - 1 - i) & 15]);
            for i in 0..N {
                (a[i], b[i]) = (b[i] * first, a[i] * last);
            }
        }
    }
    if N == 16 {
        rows16(t, 0, weights);
    } else {
        rows32(t, weights);
    }
    if ADST {
        for k in 0..N {
            let from = if k + 1 < N { t[turned(k + 1, N)] } else { [0.0; N] };
            let sign = if k % 2 == 1 { -1.0 } else { 1.0 };
            for (to, from) in t[turned(k, N)].iter_mut().zip(&from) {
                *to = (*to + from) * sign;
            }
        }
    } else {
        // The first row of a cosine transform is longer than the others by the
        // root of 2, up to here.
        for value in &mut t[0] {
            *value *= std::f32::consts::FRAC_1_SQRT_2;
        }
    }
}

/// Rows become columns, and those that a transform left in another order go to
/// their places.
#[inline(always)]
fn across<const N: usize>(t: &[[f32; N]; N], out: &mut [[f32; N]; N]) {
    for y in (0..N).step_by(8) {
        for x in (0..N).step_by(8) {
            let block = turn(&std::array::from_fn(|i| *t[turned(y + i, N)][x..].first_chunk().expect("inside")));
            for (i, row) in block.iter().enumerate() {
                out[x + i][y..y + 8].copy_from_slice(row);
            }
        }
    }
}

/// Room for the coefficients of the largest block.
#[repr(align(32))]
#[derive(Clone)]
pub(super) struct Coefs(pub(super) [f32; 1024]);

impl Default for Coefs {
    fn default() -> Self {
        Coefs([0.0; 1024])
    }
}

/// A transform of the block at the start of `residual`. The results are in the
/// order of the decoder's `coefficient_index`.
struct Transform<'a, const N: usize, const ROW_ADST: bool, const COL_ADST: bool> {
    residual: &'a [i16],
    stride: usize,
    out: &'a mut Coefs,
}

macro_rules! kernel {
    ($n:expr, $dct:ident, $adst:ident, $gain:expr) => {
        impl<const ROW_ADST: bool, const COL_ADST: bool> Kernel for Transform<'_, $n, ROW_ADST, COL_ADST> {
            type Output = ();

            #[inline(always)]
            fn run(self) {
                let weights = weights();
                let mut between = [[[0.0f32; 8]; $n]; $n / 8];
                for (at, columns) in between.iter_mut().enumerate() {
                    let mut x = [[0.0; 8]; $n];
                    for (row, x) in x.iter_mut().enumerate() {
                        let samples: &[i16; 8] =
                            self.residual[row * self.stride + 8 * at..].first_chunk().expect("a whole block");
                        for i in 0..8 {
                            x[i] = f32::from(samples[i]) * $gain;
                        }
                    }
                    *columns = if COL_ADST { $adst(x, weights) } else { even($dct(x, weights)) };
                }
                for (strip, out) in self.out.0.as_chunks_mut::<{ 8 * $n }>().0.iter_mut().take($n / 8).enumerate() {
                    let mut x = [[0.0; 8]; $n];
                    for (columns, x) in between.iter().zip(x.as_chunks_mut::<8>().0) {
                        *x = turn(columns[8 * strip..].first_chunk().expect("eight rows"));
                    }
                    let y = if ROW_ADST { $adst(x, weights) } else { even($dct(x, weights)) };
                    for (out, y) in out.as_chunks_mut::<8>().0.iter_mut().zip(&y) {
                        *out = *y;
                    }
                }
            }
        }
    };
}

macro_rules! large {
    ($n:expr, $gain:expr) => {
        impl<const ROW_ADST: bool, const COL_ADST: bool> Kernel for Transform<'_, $n, ROW_ADST, COL_ADST> {
            type Output = ();

            #[inline(always)]
            fn run(self) {
                let weights = weights();
                let mut t = [[0.0f32; $n]; $n];
                for (row, t) in t.iter_mut().enumerate() {
                    let samples: &[i16; $n] = self.residual[row * self.stride..].first_chunk().expect("a whole block");
                    for i in 0..$n {
                        t[i] = f32::from(samples[i]) * $gain;
                    }
                }
                once::<$n, COL_ADST>(&mut t, weights);
                let mut other = [[0.0f32; $n]; $n];
                across(&t, &mut other);
                once::<$n, ROW_ADST>(&mut other, weights);
                for (strip, out) in self.out.0.as_chunks_mut::<{ 8 * $n }>().0.iter_mut().take($n / 8).enumerate() {
                    for (k, out) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                        out.copy_from_slice(&other[turned(k, $n)][8 * strip..8 * strip + 8]);
                    }
                }
            }
        }
    };
}

// The lengths of the rows of a transform that is not scaled are the root of half
// its size, so the gain is 8 (or 4) times 2 divided by the size.
kernel!(8, dct8, adst8, 2.0);
large!(16, 1.0);
large!(32, 0.25);

/// 4x4 samples only fill half of each register.
impl<const ROW_ADST: bool, const COL_ADST: bool> Kernel for Transform<'_, 4, ROW_ADST, COL_ADST> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let weights = weights();
        let mut x = [[0.0; 8]; 4];
        for (row, x) in x.iter_mut().enumerate() {
            let samples: &[i16; 4] = self.residual[row * self.stride..].first_chunk().expect("a whole block");
            for i in 0..4 {
                x[i] = f32::from(samples[i]) * (8.0 * 2.0 / 4.0);
            }
        }
        let y = if COL_ADST { adst4(x, weights) } else { even(dct4(x, weights)) };
        let mut x = [[0.0; 8]; 4];
        for (i, x) in x.iter_mut().enumerate() {
            for (k, y) in y.iter().enumerate() {
                x[k] = y[i];
            }
        }
        let y = if ROW_ADST { adst4(x, weights) } else { even(dct4(x, weights)) };
        for (out, y) in self.out.0.as_chunks_mut::<4>().0.iter_mut().zip(&y) {
            out.copy_from_slice(&y[..4]);
        }
    }
}

/// The transform that the decoder undoes for this size and type.
pub(super) fn forward(residual: &[i16], stride: usize, tx_size: u8, tx_type: u8, out: &mut Coefs) {
    macro_rules! typed {
        ($n:expr) => {
            match tx_type {
                ADST_DCT => avx2::run(Transform::<$n, false, true> { residual, stride, out }),
                DCT_ADST => avx2::run(Transform::<$n, true, false> { residual, stride, out }),
                ADST_ADST => avx2::run(Transform::<$n, true, true> { residual, stride, out }),
                _ => avx2::run(Transform::<$n, false, false> { residual, stride, out }),
            }
        };
    }
    match tx_size {
        0 => typed!(4),
        1 => typed!(8),
        2 => typed!(16),
        _ => avx2::run(Transform::<32, false, false> { residual, stride, out }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::vp9::transform::{reconstruct, Residual};

    /// Samples that are transformed and back again are what they were.
    #[test]
    fn the_decoder_undoes_every_transform() {
        let mut state = 7u32;
        let mut random = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as i16 - 128
        };
        for tx_size in 0..4u8 {
            let n = 4usize << tx_size;
            for tx_type in 0..if tx_size == 3 { 1 } else { 4 } {
                for round in 0..8 {
                    let smooth = |i: usize| (i / n * 3 + i % n * 5) as i16 % 90 - 40;
                    let block: Vec<i16> = (0..n * n).map(|i| if round % 2 == 0 { random() } else { smooth(i) }).collect();
                    let mut coefs = Coefs::default();
                    forward(&block, n, tx_size, tx_type, &mut coefs);
                    let gain = if tx_size == 3 { 4.0 } else { 8.0 };
                    let energy: f32 = coefs.0.iter().map(|c| c / gain * (c / gain)).sum();
                    let samples: f32 = block.iter().map(|&x| f32::from(x) * f32::from(x)).sum();
                    assert!((energy / samples - 1.0).abs() < 1e-3, "{tx_size} {tx_type}: {energy} for {samples}");
                    let mut residual = Residual::default();
                    let mut seen = 0;
                    for (i, (out, c)) in residual.coefs.iter_mut().zip(&coefs.0).enumerate() {
                        *out = c.round() as i16;
                        seen |= if *out != 0 { i } else { 0 };
                    }
                    let mut out = vec![128u8; n * n];
                    reconstruct(&mut out, n, &mut residual, tx_size, tx_type, false, seen);
                    for (i, (&got, &want)) in out.iter().zip(&block).enumerate() {
                        assert!((i16::from(got) - 128 - want).abs() <= 1, "{tx_size} {tx_type} {i}: {got} {want}");
                    }
                }
            }
        }
    }
}
