//! The inverse transforms (7.13), from dequantized coefficients to samples.
//!
//! The one-dimensional transforms are the steps of 7.13.2 in their order.
//! Each step works on several rows or columns at once: `T[ i ]` is not one
//! number but a lane of `L` of them. Rows without a coefficient are left
//! out, and a block with only its first coefficient takes a short cut.
//!
//! A valid stream keeps every value inside 32 bits. Damaged ones may not,
//! so everything that could overflow wraps around.

use super::tables::*;

/// `Transform_Row_Shift` (7.13.3).
const TRANSFORM_ROW_SHIFT: [u32; TX_SIZES_ALL] =
    [0, 1, 2, 2, 2, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2];

/// `cos128()` (7.13.2.1) for a whole turn of 256 steps.
static COS128: [i32; 256] = {
    // Cos128_Lookup.
    const LOOKUP: [i32; 65] = [
        4096, 4095, 4091, 4085, 4076, 4065, 4052, 4036, 4017, 3996, 3973, 3948, 3920, 3889, 3857,
        3822, 3784, 3745, 3703, 3659, 3612, 3564, 3513, 3461, 3406, 3349, 3290, 3229, 3166, 3102,
        3035, 2967, 2896, 2824, 2751, 2675, 2598, 2520, 2440, 2359, 2276, 2191, 2106, 2019, 1931,
        1842, 1751, 1660, 1567, 1474, 1380, 1285, 1189, 1092, 995, 897, 799, 700, 601, 501, 401,
        301, 201, 101, 0,
    ];
    let mut out = [0; 256];
    let mut angle = 0;
    while angle < 256 {
        out[angle] = match angle {
            0..=64 => LOOKUP[angle],
            65..=128 => -LOOKUP[128 - angle],
            129..=192 => -LOOKUP[angle - 128],
            _ => LOOKUP[256 - angle],
        };
        angle += 1;
    }
    out
};

/// `SINPI_1_9` to `SINPI_4_9` (7.13.2.6).
const SINPI: [i32; 4] = [1321, 2482, 3344, 3803];

/// `INV_COS` for 45 degrees: `cos128( 32 )`.
const COS_45: i32 = 2896;

/// `L` values that go through the same steps.
type Lane<const L: usize> = [i32; L];

/// `Round2( x, 12 )`.
#[inline(always)]
fn round12(x: i32) -> i32 {
    x.wrapping_add(1 << 11) >> 12
}

/// `Round2( x, n )`.
#[inline(always)]
fn round2(x: i32, n: u32) -> i32 {
    x.wrapping_add(1 << n >> 1) >> n
}

/// `brev()` (7.13.2.1).
#[inline(always)]
const fn brev(bits: u32, x: usize) -> usize {
    x.reverse_bits() >> (usize::BITS - bits)
}

/// The array `T` with the operations on it.
struct T<'a, const N: usize, const L: usize> {
    t: &'a mut [Lane<L>; N],
    /// The largest value of `r` bits; the smallest is one below its
    /// negative.
    max: i32,
}

impl<const N: usize, const L: usize> T<'_, N, L> {
    /// `B( a, b, angle, flip )`: a rotation, and with `flip` an exchange of
    /// the two after it.
    #[inline(always)]
    fn b(&mut self, a: usize, b: usize, angle: usize, flip: bool) {
        let (cos, sin) = (COS128[angle & 255], COS128[angle.wrapping_sub(64) & 255]);
        let (ta, tb) = (self.t[a], self.t[b]);
        let (mut x, mut y) = ([0; L], [0; L]);
        for l in 0..L {
            x[l] = round12(ta[l].wrapping_mul(cos).wrapping_sub(tb[l].wrapping_mul(sin)));
            y[l] = round12(ta[l].wrapping_mul(sin).wrapping_add(tb[l].wrapping_mul(cos)));
        }
        let (a, b) = if flip { (b, a) } else { (a, b) };
        self.t[a] = x;
        self.t[b] = y;
    }

    /// `H( a, b, flip )`: sum and difference, kept inside `r` bits.
    #[inline(always)]
    fn h(&mut self, a: usize, b: usize, flip: bool) {
        let (a, b) = if flip { (b, a) } else { (a, b) };
        let (ta, tb) = (self.t[a], self.t[b]);
        let (mut x, mut y) = ([0; L], [0; L]);
        for l in 0..L {
            x[l] = ta[l].wrapping_add(tb[l]).clamp(-self.max - 1, self.max);
            y[l] = ta[l].wrapping_sub(tb[l]).clamp(-self.max - 1, self.max);
        }
        self.t[a] = x;
        self.t[b] = y;
    }

    /// The inverse DCT process (7.13.2.3) with its steps in order.
    #[inline(always)]
    fn dct(&mut self) {
        let n = N.ilog2();
        let source = *self.t;
        for i in 0..N {
            self.t[i] = source[brev(n, i)];
        }
        if n == 6 {
            (0..16).for_each(|i| self.b(32 + i, 63 - i, 63 - 4 * brev(4, i), false));
        }
        if n >= 5 {
            (0..8).for_each(|i| self.b(16 + i, 31 - i, 6 + (brev(3, 7 - i) << 3), false));
        }
        if n == 6 {
            (0..16).for_each(|i| self.h(32 + i * 2, 33 + i * 2, i & 1 == 1));
        }
        if n >= 4 {
            (0..4).for_each(|i| self.b(8 + i, 15 - i, 12 + (brev(2, 3 - i) << 4), false));
        }
        if n >= 5 {
            (0..8).for_each(|i| self.h(16 + 2 * i, 17 + 2 * i, i & 1 == 1));
        }
        if n == 6 {
            for i in 0..4 {
                for j in 0..2 {
                    let angle = 60 - 16 * brev(2, i) + 64 * j;
                    self.b(62 - i * 4 - j, 33 + i * 4 + j, angle, true);
                }
            }
        }
        if n >= 3 {
            (0..2).for_each(|i| self.b(4 + i, 7 - i, 56 - 32 * i, false));
        }
        if n >= 4 {
            (0..4).for_each(|i| self.h(8 + 2 * i, 9 + 2 * i, i & 1 == 1));
        }
        if n >= 5 {
            for i in 0..2 {
                for j in 0..2 {
                    let angle = 24 + (j << 6) + ((1 - i) << 5);
                    self.b(30 - 4 * i - j, 17 + 4 * i + j, angle, true);
                }
            }
        }
        if n == 6 {
            for i in 0..8 {
                (0..2).for_each(|j| self.h(32 + i * 4 + j, 35 + i * 4 - j, i & 1 == 1));
            }
        }
        (0..2).for_each(|i| self.b(2 * i, 2 * i + 1, 32 + 16 * i, i == 0));
        if n >= 3 {
            (0..2).for_each(|i| self.h(4 + 2 * i, 5 + 2 * i, i == 1));
        }
        if n >= 4 {
            (0..2).for_each(|i| self.b(14 - i, 9 + i, 48 + 64 * i, true));
        }
        if n >= 5 {
            for i in 0..4 {
                (0..2).for_each(|j| self.h(16 + 4 * i + j, 19 + 4 * i - j, i & 1 == 1));
            }
        }
        if n == 6 {
            for i in 0..2 {
                for j in 0..4 {
                    let angle = 56 - i * 32 + (j >> 1) * 64;
                    self.b(61 - i * 8 - j, 34 + i * 8 + j, angle, true);
                }
            }
        }
        (0..2).for_each(|i| self.h(i, 3 - i, false));
        if n >= 3 {
            self.b(6, 5, 32, true);
        }
        if n >= 4 {
            for i in 0..2 {
                (0..2).for_each(|j| self.h(8 + 4 * i + j, 11 + 4 * i - j, i == 1));
            }
        }
        if n >= 5 {
            (0..4).for_each(|i| self.b(29 - i, 18 + i, 48 + (i >> 1) * 64, true));
        }
        if n == 6 {
            for i in 0..4 {
                (0..4).for_each(|j| self.h(32 + 8 * i + j, 39 + 8 * i - j, i & 1 == 1));
            }
        }
        if n >= 3 {
            (0..4).for_each(|i| self.h(i, 7 - i, false));
        }
        if n >= 4 {
            (0..2).for_each(|i| self.b(13 - i, 10 + i, 32, true));
        }
        if n >= 5 {
            for i in 0..2 {
                (0..4).for_each(|j| self.h(16 + i * 8 + j, 23 + i * 8 - j, i == 1));
            }
        }
        if n == 6 {
            (0..8).for_each(|i| self.b(59 - i, 36 + i, if i < 4 { 48 } else { 112 }, true));
        }
        if n >= 4 {
            (0..8).for_each(|i| self.h(i, 15 - i, false));
        }
        if n >= 5 {
            (0..4).for_each(|i| self.b(27 - i, 20 + i, 32, true));
        }
        if n == 6 {
            for i in 0..8 {
                self.h(32 + i, 47 - i, false);
                self.h(48 + i, 63 - i, true);
            }
        }
        if n >= 5 {
            (0..16).for_each(|i| self.h(i, 31 - i, false));
        }
        if n == 6 {
            (0..8).for_each(|i| self.b(55 - i, 40 + i, 32, true));
            (0..32).for_each(|i| self.h(i, 63 - i, false));
        }
    }

    /// The inverse ADST input array permutation process (7.13.2.4).
    #[inline(always)]
    fn adst_input(&mut self) {
        let source = *self.t;
        for i in 0..N {
            self.t[i] = source[if i & 1 == 1 { i - 1 } else { N - i - 1 }];
        }
    }

    /// The inverse ADST output array permutation process (7.13.2.5).
    #[inline(always)]
    fn adst_output(&mut self) {
        let source = *self.t;
        for i in 0..N {
            let a = i >> 3 & 1;
            let b = (i >> 2 ^ i >> 3) & 1;
            let c = (i >> 1 ^ i >> 2) & 1;
            let d = (i ^ i >> 1) & 1;
            let from = source[(d << 3 | c << 2 | b << 1 | a) >> (4 - N.ilog2())];
            self.t[i] = if i & 1 == 1 { from.map(i32::wrapping_neg) } else { from };
        }
    }

    /// The inverse ADST8 process (7.13.2.7).
    #[inline(always)]
    fn adst8(&mut self) {
        self.adst_input();
        (0..4).for_each(|i| self.b(2 * i, 2 * i + 1, 60 - 16 * i, true));
        (0..4).for_each(|i| self.h(i, 4 + i, false));
        (0..2).for_each(|i| self.b(4 + 3 * i, 5 + i, 48 - 32 * i, true));
        for i in 0..2 {
            (0..2).for_each(|j| self.h(4 * j + i, 2 + 4 * j + i, false));
        }
        (0..2).for_each(|i| self.b(2 + 4 * i, 3 + 4 * i, 32, true));
        self.adst_output();
    }

    /// The inverse ADST16 process (7.13.2.8).
    #[inline(always)]
    fn adst16(&mut self) {
        self.adst_input();
        (0..8).for_each(|i| self.b(2 * i, 2 * i + 1, 62 - 8 * i, true));
        (0..8).for_each(|i| self.h(i, 8 + i, false));
        for i in 0..2 {
            self.b(8 + 2 * i, 9 + 2 * i, 56 - 32 * i, true);
            self.b(13 + 2 * i, 12 + 2 * i, 8 + 32 * i, true);
        }
        for i in 0..4 {
            (0..2).for_each(|j| self.h(8 * j + i, 4 + 8 * j + i, false));
        }
        for i in 0..2 {
            (0..2).for_each(|j| {
                self.b(4 + 8 * j + 3 * i, 5 + 8 * j + i, 48 - 32 * i, true);
            });
        }
        for i in 0..2 {
            (0..4).for_each(|j| self.h(4 * j + i, 2 + 4 * j + i, false));
        }
        (0..4).for_each(|i| self.b(2 + 4 * i, 3 + 4 * i, 32, true));
        self.adst_output();
    }
}

/// The inverse ADST4 process (7.13.2.6) for one value of each lane.
#[inline(always)]
fn adst4(t: [i32; 4]) -> [i32; 4] {
    let times = |a: i32, i: usize| a.wrapping_mul(SINPI[i - 1]);
    let b7 = t[0].wrapping_sub(t[2]).wrapping_add(t[3]);
    let s0 = times(t[0], 1).wrapping_add(times(t[2], 4)).wrapping_add(times(t[3], 2));
    let s1 = times(t[0], 2).wrapping_sub(times(t[2], 1)).wrapping_sub(times(t[3], 4));
    let s3 = times(t[1], 3);
    [
        round12(s0.wrapping_add(s3)),
        round12(s1.wrapping_add(s3)),
        round12(times(b7, 3)),
        round12(s0.wrapping_add(s1).wrapping_sub(s3)),
    ]
}

/// The inverse Walsh-Hadamard transform process (7.13.2.10).
#[inline(always)]
fn wht(t: [i32; 4], shift: u32) -> [i32; 4] {
    let [mut a, mut c, mut d, mut b] = t.map(|v| v >> shift);
    a = a.wrapping_add(c);
    d = d.wrapping_sub(b);
    let e = a.wrapping_sub(d) >> 1;
    b = e.wrapping_sub(b);
    c = e.wrapping_sub(c);
    [a.wrapping_sub(b), b, c, d.wrapping_add(c)]
}

/// The one-dimensional transforms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Dct,
    Adst,
    Identity,
    /// With the shift of the input.
    Wht(u32),
}

/// The transform of the columns and that of the rows, and whether the
/// result is upside down or left to right (`flipUD`, `flipLR`, 7.12.3).
fn kinds(tx_type: u8) -> (Kind, Kind, bool, bool) {
    let vertical = match tx_type {
        DCT_DCT | DCT_ADST | DCT_FLIPADST | V_DCT => Kind::Dct,
        IDTX | H_DCT | H_ADST | H_FLIPADST => Kind::Identity,
        _ => Kind::Adst,
    };
    let horizontal = match tx_type {
        DCT_DCT | ADST_DCT | FLIPADST_DCT | H_DCT => Kind::Dct,
        IDTX | V_DCT | V_ADST | V_FLIPADST => Kind::Identity,
        _ => Kind::Adst,
    };
    let flip_ud =
        matches!(tx_type, FLIPADST_DCT | FLIPADST_ADST | V_FLIPADST | FLIPADST_FLIPADST);
    let flip_lr =
        matches!(tx_type, DCT_FLIPADST | ADST_FLIPADST | H_FLIPADST | FLIPADST_FLIPADST);
    (vertical, horizontal, flip_ud, flip_lr)
}

/// Runs one transform of `1 << log2` values, in lanes, with sums kept
/// inside `bits` bits.
fn transform<const L: usize>(kind: Kind, log2: u8, t: &mut [Lane<L>; 64], bits: u32) {
    let max = (1 << (bits - 1)) - 1;
    /// The first `N` lanes.
    fn first<const N: usize, const L: usize>(t: &mut [Lane<L>; 64], max: i32) -> T<'_, N, L> {
        T { t: t.first_chunk_mut().expect("no transform is longer than 64"), max }
    }
    let four = |t: &mut [Lane<L>; 64], f: &dyn Fn([i32; 4]) -> [i32; 4]| {
        let [a, b, c, d, ..] = t;
        for (((a, b), c), d) in a.iter_mut().zip(b).zip(c).zip(d) {
            [*a, *b, *c, *d] = f([*a, *b, *c, *d]);
        }
    };
    match (kind, log2) {
        (Kind::Dct, 2) => first::<4, L>(t, max).dct(),
        (Kind::Dct, 3) => first::<8, L>(t, max).dct(),
        (Kind::Dct, 4) => first::<16, L>(t, max).dct(),
        (Kind::Dct, 5) => first::<32, L>(t, max).dct(),
        (Kind::Dct, _) => first::<64, L>(t, max).dct(),
        (Kind::Adst, 2) => four(t, &adst4),
        (Kind::Adst, 3) => first::<8, L>(t, max).adst8(),
        (Kind::Adst, _) => first::<16, L>(t, max).adst16(),
        (Kind::Wht(shift), _) => four(t, &|v| wht(v, shift)),
        // The inverse identity transform processes (7.13.2.11 to 14).
        (Kind::Identity, _) => {
            for v in t[..1 << log2].as_flattened_mut() {
                *v = match log2 {
                    2 => round12(v.wrapping_mul(5793)),
                    3 => v.wrapping_mul(2),
                    4 => round12(v.wrapping_mul(11586)),
                    _ => v.wrapping_mul(4),
                };
            }
        }
    }
}

/// A transform block as its coefficients describe it.
#[derive(Debug, Clone, Copy)]
pub struct Shape {
    pub tx: usize,
    /// `PlaneTxType`.
    pub tx_type: u8,
    pub lossless: bool,
    pub bit_depth: u8,
    /// Every coefficient that isn't 0 is in this many first rows.
    pub rows: usize,
    /// Only the very first coefficient isn't 0.
    pub only_dc: bool,
}

/// The 2D inverse transform process (7.13.3), and step 3 of the
/// reconstruction (7.12.3): adds the result to the samples from `out` on.
/// `coeffs` has rows of `Min( 32, w )` and is all 0 afterwards.
pub fn add_inverse(
    coeffs: &mut [i32; 1024],
    shape: &Shape,
    residual: &mut [i32; 4096],
    out: &mut [u16],
    stride: usize,
) {
    let (log2_w, log2_h) = (TX_WIDTH_LOG2[shape.tx], TX_HEIGHT_LOG2[shape.tx]);
    let bit_depth = u32::from(shape.bit_depth);
    let max = (1 << bit_depth) - 1;
    if shape.only_dc && shape.tx_type == DCT_DCT && !shape.lossless {
        let v = dc_only(coeffs[0], shape);
        coeffs[0] = 0;
        for row in out.chunks_mut(stride).take(1 << log2_h) {
            for sample in &mut row[..1 << log2_w] {
                *sample = (i32::from(*sample) + v).clamp(0, max) as u16;
            }
        }
        return;
    }
    if log2_h == 2 {
        rows::<4>(coeffs, shape, residual);
    } else {
        rows::<8>(coeffs, shape, residual);
    }
    if log2_w == 2 {
        columns::<4>(shape, residual, out, stride);
    } else {
        columns::<8>(shape, residual, out, stride);
    }
}

/// What every sample of a block gets when only the first coefficient of a
/// DCT in both directions isn't 0: each stage is then a multiplication by
/// the cosine of 45 degrees.
fn dc_only(coefficient: i32, shape: &Shape) -> i32 {
    let (log2_w, log2_h) = (TX_WIDTH_LOG2[shape.tx], TX_HEIGHT_LOG2[shape.tx]);
    let times = |v: i32| round12(v.wrapping_mul(COS_45));
    let mut v = coefficient;
    if log2_w.abs_diff(log2_h) == 1 {
        v = times(v);
    }
    let limit = 1 << (u32::from(shape.bit_depth) + 6).max(16) >> 1;
    v = round2(times(v), TRANSFORM_ROW_SHIFT[shape.tx]).clamp(-limit, limit - 1);
    round2(times(v), 4)
}

/// The row transforms, `L` rows at a time, as far as there are coefficients.
fn rows<const L: usize>(coeffs: &mut [i32; 1024], shape: &Shape, residual: &mut [i32; 4096]) {
    let (log2_w, log2_h) = (TX_WIDTH_LOG2[shape.tx], TX_HEIGHT_LOG2[shape.tx]);
    let (w, coded_w) = (1usize << log2_w, 1usize << log2_w.min(5));
    let bit_depth = u32::from(shape.bit_depth);
    let kind = if shape.lossless { Kind::Wht(2) } else { kinds(shape.tx_type).1 };
    let shift = if shape.lossless { 0 } else { TRANSFORM_ROW_SHIFT[shape.tx] };
    // colClampRange.
    let limit = 1 << (bit_depth + 6).max(16) >> 1;
    let mut t = [[0; L]; 64];
    for from in (0..shape.rows).step_by(L) {
        let source = &mut coeffs[from * coded_w..(from + L) * coded_w];
        for (l, row) in source.chunks_exact(coded_w).enumerate() {
            for (t, &c) in t.iter_mut().zip(row) {
                t[l] = c;
            }
        }
        source.fill(0);
        t[coded_w..].fill([0; L]);
        if log2_w.abs_diff(log2_h) == 1 {
            for v in t[..coded_w].as_flattened_mut() {
                *v = round12(v.wrapping_mul(COS_45));
            }
        }
        transform(kind, log2_w, &mut t, bit_depth + 8);
        for (l, row) in residual[from * w..(from + L) * w].chunks_exact_mut(w).enumerate() {
            for (r, t) in row.iter_mut().zip(&t) {
                *r = round2(t[l], shift).clamp(-limit, limit - 1);
            }
        }
    }
}

/// The column transforms, `L` columns at a time, and the addition to the
/// prediction.
fn columns<const L: usize>(
    shape: &Shape,
    residual: &[i32; 4096],
    out: &mut [u16],
    stride: usize,
) {
    let (log2_w, log2_h) = (TX_WIDTH_LOG2[shape.tx], TX_HEIGHT_LOG2[shape.tx]);
    let (w, h) = (1usize << log2_w, 1usize << log2_h);
    let bit_depth = u32::from(shape.bit_depth);
    let max = (1 << bit_depth) - 1;
    let (kind, _, flip_ud, flip_lr) = kinds(shape.tx_type);
    let kind = if shape.lossless { Kind::Wht(0) } else { kind };
    let shift = if shape.lossless { 0 } else { 4 };
    let coded_h = shape.rows.next_multiple_of(if h == 4 { 4 } else { 8 });
    let mut t = [[0; L]; 64];
    for from in (0..w).step_by(L) {
        for (t, row) in t.iter_mut().zip(residual.chunks_exact(w)).take(coded_h) {
            t.copy_from_slice(&row[from..from + L]);
        }
        t[coded_h..].fill([0; L]);
        transform(kind, log2_h, &mut t, (bit_depth + 6).max(16));
        let x = if flip_lr { w - L - from } else { from };
        for (i, lane) in t[..h].iter_mut().enumerate() {
            let y = if flip_ud { h - 1 - i } else { i };
            if flip_lr {
                lane.reverse();
            }
            for (sample, r) in out[y * stride + x..][..L].iter_mut().zip(lane) {
                *sample = i32::from(*sample).wrapping_add(round2(*r, shift)).clamp(0, max) as u16;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::{PI, SQRT_2};

    /// One transform of a single column of values, with a range so wide that
    /// nothing is clamped.
    fn one(kind: Kind, input: &[i32]) -> Vec<i32> {
        let mut t = [[0; 1]; 64];
        for (t, &v) in t.iter_mut().zip(input) {
            t[0] = v;
        }
        transform(kind, input.len().ilog2() as u8, &mut t, 30);
        t[..input.len()].iter().map(|t| t[0]).collect()
    }

    /// Compares the transform of each unit vector with its formula.
    fn matches_formula(kind: Kind, n: usize, formula: impl Fn(f64, f64) -> f64) {
        for k in 0..n {
            let mut input = vec![0; n];
            input[k] = 20000;
            for (i, v) in one(kind, &input).into_iter().enumerate() {
                let expected = 20000.0 * formula(k as f64, i as f64);
                let distance = (f64::from(v) - expected).abs();
                assert!(distance < 12.0, "{kind:?} {n}: {k}, {i}: {v} for {expected}");
            }
        }
    }

    #[test]
    fn dcts_are_cosines() {
        for n in [4, 8, 16, 32, 64] {
            matches_formula(Kind::Dct, n, |k, i| {
                let scale = if k == 0.0 { 0.5f64.sqrt() } else { 1.0 };
                scale * ((2.0 * i + 1.0) * k * PI / (2 * n) as f64).cos()
            });
        }
    }

    #[test]
    fn adsts_are_sines() {
        matches_formula(Kind::Adst, 4, |k, i| {
            2.0 * SQRT_2 / 3.0 * ((i + 1.0) * (2.0 * k + 1.0) * PI / 9.0).sin()
        });
        for n in [8, 16] {
            matches_formula(Kind::Adst, n, |k, i| {
                ((2.0 * i + 1.0) * (2.0 * k + 1.0) * PI / (4 * n) as f64).sin()
            });
        }
    }

    #[test]
    fn identities_only_scale() {
        // sqrt( 2 ), 2, 2 * sqrt( 2 ) and 4, rounded.
        assert_eq!(one(Kind::Identity, &[1000, 0, -1, 7]), [1414, 0, -1, 10]);
        assert_eq!(one(Kind::Identity, &[1000, 0, -1, 7, 0, 0, 0, 3])[..4], [2000, 0, -2, 14]);
        assert_eq!(one(Kind::Identity, &[1000; 16])[15], 2829);
        assert_eq!(one(Kind::Identity, &[-1000; 32])[31], -4000);
    }

    #[test]
    fn the_walsh_hadamard_transform_by_hand() {
        // a = 4, c = 2, d = 1, b = 3 after the shift: a = 6, d = -2, e = 4,
        // b = 1, c = 2, a = 5, d = 0.
        assert_eq!(one(Kind::Wht(2), &[16, 8, 4, 12]), [5, 1, 2, 0]);
        assert_eq!(one(Kind::Wht(0), &[4, 2, 1, 3]), [5, 1, 2, 0]);
    }

    /// 7.13.3 and step 3 of 7.12.3 as they are written: every row, every
    /// column, one after the other.
    fn direct(coeffs: &[i32; 1024], shape: &Shape, prediction: i32) -> Vec<u16> {
        let (log2_w, log2_h) = (TX_WIDTH_LOG2[shape.tx], TX_HEIGHT_LOG2[shape.tx]);
        let (w, h) = (1 << log2_w, 1 << log2_h);
        let bit_depth = u32::from(shape.bit_depth);
        let (vertical, horizontal, flip_ud, flip_lr) = kinds(shape.tx_type);
        let col_clamp = (bit_depth + 6).max(16);
        let mut residual = [[0; 64]; 64];
        for (i, row) in residual[..h].iter_mut().enumerate() {
            let mut t = [[0; 1]; 64];
            for (j, t) in t[..w].iter_mut().enumerate() {
                t[0] = if i < 32 && j < 32 { coeffs[i * w.min(32) + j] } else { 0 };
                if log2_w.abs_diff(log2_h) == 1 {
                    t[0] = ((i64::from(t[0]) * 2896 + 2048) >> 12) as i32;
                }
            }
            let kind = if shape.lossless { Kind::Wht(2) } else { horizontal };
            transform(kind, log2_w, &mut t, bit_depth + 8);
            let shift = if shape.lossless { 0 } else { TRANSFORM_ROW_SHIFT[shape.tx] };
            for (residual, [value]) in row[..w].iter_mut().zip(t) {
                let value = if shift == 0 { value } else { (value + (1 << (shift - 1))) >> shift };
                *residual = value.clamp(-(1 << (col_clamp - 1)), (1 << (col_clamp - 1)) - 1);
            }
        }
        let mut out = vec![0; w * h];
        for j in 0..w {
            let mut t = [[0; 1]; 64];
            for (t, row) in t.iter_mut().zip(&residual[..h]) {
                t[0] = row[j];
            }
            let kind = if shape.lossless { Kind::Wht(0) } else { vertical };
            transform(kind, log2_h, &mut t, col_clamp);
            for (i, [value]) in t[..h].iter().enumerate() {
                let value = if shape.lossless { *value } else { (value + 8) >> 4 };
                let xx = if flip_lr { w - j - 1 } else { j };
                let yy = if flip_ud { h - i - 1 } else { i };
                out[yy * w + xx] = (prediction + value).clamp(0, (1 << bit_depth) - 1) as u16;
            }
        }
        out
    }

    /// Runs both on the same coefficients and compares.
    fn check(coeffs: &[i32; 1024], shape: Shape) {
        let (w, h) = (1usize << TX_WIDTH_LOG2[shape.tx], 1usize << TX_HEIGHT_LOG2[shape.tx]);
        let coded_w = w.min(32);
        let last = coeffs.iter().rposition(|&c| c != 0).unwrap_or(0);
        let shape = Shape { rows: last / coded_w + 1, only_dc: last == 0, ..shape };
        let middle = 1 << (shape.bit_depth - 1);
        let expected = direct(coeffs, &shape, middle);
        // Not every place of the residual is written, so it starts dirty.
        let mut residual = [77777; 4096];
        let mut coeffs = *coeffs;
        let stride = w + 5;
        let mut out = vec![middle as u16; stride * h];
        add_inverse(&mut coeffs, &shape, &mut residual, &mut out, stride);
        for (row, expected) in out.chunks(stride).zip(expected.chunks(w)) {
            assert_eq!(&row[..w], expected, "{shape:?}");
            assert!(row[w..].iter().all(|&s| i32::from(s) == middle));
        }
        assert!(coeffs.iter().all(|&c| c == 0));
    }

    #[test]
    fn blocks_match_the_direct_process() {
        for bit_depth in [8, 10] {
            for tx in 0..TX_SIZES_ALL {
                let set = TxSet::of(tx, true, false);
                for tx_type in (0..16).filter(|&t| t == DCT_DCT || set.has(t)) {
                    let shape =
                        Shape { tx, tx_type, lossless: false, bit_depth, rows: 0, only_dc: false };
                    let coded = 1usize
                        << (TX_WIDTH_LOG2[tx].min(5) + TX_HEIGHT_LOG2[tx].min(5));
                    // Only the first coefficient, then only one other.
                    for (at, value) in
                        [(0, 1234), (0, -77), (1, 900), (coded / 3, -1500), (coded - 1, 3000)]
                    {
                        let mut coeffs = [0; 1024];
                        coeffs[at] = value << (bit_depth - 8);
                        check(&coeffs, shape);
                    }
                    // Some of the first ones.
                    let mut coeffs = [0; 1024];
                    let mut seed = 1u32;
                    for c in &mut coeffs[..coded / 2] {
                        seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
                        *c = (seed >> 16) as i32 % 300 - 150;
                    }
                    check(&coeffs, shape);
                }
            }
            let shape = Shape {
                tx: TX_4X4,
                tx_type: DCT_DCT,
                lossless: true,
                bit_depth,
                rows: 0,
                only_dc: false,
            };
            let mut coeffs = [0; 1024];
            coeffs[0] = 400;
            check(&coeffs, shape);
            coeffs[..16].copy_from_slice(&[
                -90, 44, 12, 8, 60, -20, 4, 0, 16, 40, -80, 24, 4, 12, 36, -48,
            ]);
            check(&coeffs, shape);
        }
    }

    #[test]
    fn values_between_rows_and_columns_are_kept_in_16_bits() {
        // Both rows go out of range, so what is left of them is 32767 and
        // -32768: their sum is -1 and their difference 65535, where the
        // values before the clamp have a sum of 18536.
        let mut coeffs = [0; 1024];
        coeffs[0] = 131071;
        coeffs[8] = -104857;
        let shape = Shape {
            tx: TX_4X4,
            tx_type: DCT_DCT,
            lossless: false,
            bit_depth: 10,
            rows: 3,
            only_dc: false,
        };
        check(&coeffs, shape);
        let mut out = [500; 16];
        add_inverse(&mut coeffs, &shape, &mut [0; 4096], &mut out, 4);
        assert_eq!(out.as_chunks::<4>().0, [[500; 4], [1023; 4], [1023; 4], [500; 4]]);
        // The short way for a lone DC: 92681 becomes 32767, then 23170.
        let shape = Shape { tx_type: DCT_DCT, rows: 1, only_dc: true, ..shape };
        assert_eq!(dc_only((1 << 17) - 1, &shape), 1448);
    }
}
