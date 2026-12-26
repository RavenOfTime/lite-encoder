//! The inverse transforms (7.13), from dequantized coefficients to samples.
//!
//! The one-dimensional transforms are the steps of 7.13.2 in their order.
//! Each step works on eight rows or columns at once: `T[ i ]` is not one
//! number but a lane of eight. Rows without a coefficient are left out, and
//! a block with only its first coefficient takes a short cut.
//!
//! A valid stream keeps every value inside the `r` bits of a transform: 16
//! for the rows of 8-bit video and for the columns up to 10 bits, and at
//! most 20 otherwise. So there are lanes of 16-bit values, which are several
//! times as fast, and lanes of 32 bits. Damaged streams may leave the range;
//! then values wrap around or stay at the end of it.

use super::lanes::{lines_mut, transpose};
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

/// Eight values that go through the same steps.
type Lane<V> = [V; 8];

/// What the lanes are made of.
trait Value: Copy + Default {
    /// The value, or the nearest one that there is.
    fn from_wide(v: i32) -> Self;

    fn wide(self) -> i32;

    /// `B()` (7.13.2.1): a rotation of `t[ from[ 0 ] ]` and `t[ from[ 1 ] ]`
    /// by an angle from 0 to 255, into the lanes `to`.
    fn rotate(t: &mut [Lane<Self>], from: [usize; 2], to: [usize; 2], angle: usize);

    /// The sum and the difference, no larger than `max` and no smaller than
    /// one below its negative.
    fn sum_and_difference(a: &Lane<Self>, b: &Lane<Self>, max: i32) -> (Lane<Self>, Lane<Self>);

    /// The inverse ADST4 process (7.13.2.6).
    fn adst4(t: &mut [Lane<Self>; 4]);

    /// The results of a row: `Round2( v, shift )`, no larger than `max` and
    /// no smaller than one below its negative.
    fn close_row<R: Value>(lane: &Lane<Self>, shift: u32, max: i32) -> Lane<R>;

    /// The results of a column, rounded by 4 bits. Beyond 14 bits they may
    /// be anything that changes a sample as much as it can be changed.
    fn close_column(lane: &Lane<Self>) -> Lane<i16>;
}

impl Value for i32 {
    #[inline(always)]
    fn from_wide(v: i32) -> i32 {
        v
    }

    #[inline(always)]
    fn wide(self) -> i32 {
        self
    }

    #[inline(always)]
    fn rotate(t: &mut [Lane<i32>], from: [usize; 2], to: [usize; 2], angle: usize) {
        let (cos, sin) = (COS128[angle & 255], COS128[angle.wrapping_sub(64) & 255]);
        let (a, b) = (t[from[0]], t[from[1]]);
        let (mut x, mut y) = ([0; 8], [0; 8]);
        for l in 0..8 {
            x[l] = round12(a[l].wrapping_mul(cos).wrapping_sub(b[l].wrapping_mul(sin)));
            y[l] = round12(a[l].wrapping_mul(sin).wrapping_add(b[l].wrapping_mul(cos)));
        }
        t[to[0]] = x;
        t[to[1]] = y;
    }

    #[inline(always)]
    fn sum_and_difference(a: &Lane<i32>, b: &Lane<i32>, max: i32) -> (Lane<i32>, Lane<i32>) {
        let (mut x, mut y) = ([0; 8], [0; 8]);
        for l in 0..8 {
            x[l] = a[l].wrapping_add(b[l]).clamp(-max - 1, max);
            y[l] = a[l].wrapping_sub(b[l]).clamp(-max - 1, max);
        }
        (x, y)
    }

    #[inline(always)]
    fn adst4(t: &mut [Lane<i32>; 4]) {
        each_four(t, |[a, b, c, d]| {
            let times = |a: i32, i: usize| a.wrapping_mul(SINPI[i - 1]);
            let b7 = a.wrapping_sub(c).wrapping_add(d);
            let s0 = times(a, 1).wrapping_add(times(c, 4)).wrapping_add(times(d, 2));
            let s1 = times(a, 2).wrapping_sub(times(c, 1)).wrapping_sub(times(d, 4));
            let s3 = times(b, 3);
            [
                round12(s0.wrapping_add(s3)),
                round12(s1.wrapping_add(s3)),
                round12(times(b7, 3)),
                round12(s0.wrapping_add(s1).wrapping_sub(s3)),
            ]
        });
    }

    #[inline(always)]
    fn close_row<R: Value>(lane: &Lane<i32>, shift: u32, max: i32) -> Lane<R> {
        each(lane, |v| round2(v, shift).max(-max - 1).min(max))
    }

    #[inline(always)]
    fn close_column(lane: &Lane<i32>) -> Lane<i16> {
        each(lane, |v| round2(v, 4).clamp(-8192, 8191))
    }
}

impl Value for i16 {
    #[inline(always)]
    fn from_wide(v: i32) -> i16 {
        v.clamp(-32768, 32767) as i16
    }

    #[inline(always)]
    fn wide(self) -> i32 {
        i32::from(self)
    }

    #[inline(always)]
    fn rotate(t: &mut [Lane<i16>], from: [usize; 2], to: [usize; 2], angle: usize) {
        let mut out = [[0; 8]; 2];
        weigh_pairs(&t[from[0]], &t[from[1]], &ROTATIONS[angle & 255], &mut out);
        [t[to[0]], t[to[1]]] = out;
    }

    /// Here the range is always that of 16 bits.
    #[inline(always)]
    fn sum_and_difference(a: &Lane<i16>, b: &Lane<i16>, _: i32) -> (Lane<i16>, Lane<i16>) {
        let (mut x, mut y) = ([0; 8], [0; 8]);
        for l in 0..8 {
            x[l] = a[l].saturating_add(b[l]);
            y[l] = a[l].saturating_sub(b[l]);
        }
        (x, y)
    }

    /// The process, taken apart into what each input adds to each output.
    fn adst4(t: &mut [Lane<i16>; 4]) {
        const S: [i16; 4] = [1321, 2482, 3344, 3803];
        // SINPI_1_9 + SINPI_2_9 is SINPI_4_9.
        static FACTORS: [[[i16; 16]; 2]; 4] = [
            [in_turns(S[0], S[2]), in_turns(S[3], S[1])],
            [in_turns(S[1], S[2]), in_turns(-S[0], -S[3])],
            [in_turns(S[2], 0), in_turns(-S[2], S[2])],
            [in_turns(S[3], -S[2]), in_turns(S[3] - S[0], S[1] - S[3])],
        ];
        let [a, b, c, d] = *t;
        for (t, factors) in t.iter_mut().zip(&FACTORS) {
            let (mut first, mut second) = ([0; 8], [0; 8]);
            sum_pairs(&a, &b, &factors[0], &mut first);
            sum_pairs(&c, &d, &factors[1], &mut second);
            for l in 0..8 {
                t[l] = i16::from_wide(round12(first[l] + second[l]));
            }
        }
    }

    #[inline(always)]
    fn close_row<R: Value>(lane: &Lane<i16>, shift: u32, _: i32) -> Lane<R> {
        let mut out = *lane;
        if shift > 0 {
            // `Round2()` without a sum that may not fit.
            for v in &mut out {
                *v = (*v >> (shift & 15)) + (*v >> ((shift - 1) & 15) & 1);
            }
        }
        each(&out, |v| v)
    }

    #[inline(always)]
    fn close_column(lane: &Lane<i16>) -> Lane<i16> {
        let mut out = [0; 8];
        for l in 0..8 {
            out[l] = lane[l].saturating_add(8) >> 4;
        }
        out
    }
}

/// Two factors in the form that the sums of pairs need.
const fn in_turns(x: i16, y: i16) -> [i16; 16] {
    [x, y, x, y, x, y, x, y, x, y, x, y, x, y, x, y]
}

/// The factors of a rotation by each angle, for its two results: cosine and
/// negative sine, then sine and cosine.
static ROTATIONS: [[[i16; 16]; 2]; 256] = {
    let mut out = [[[0; 16]; 2]; 256];
    let mut angle = 0;
    while angle < 256 {
        // None is above 4096.
        let (cos, sin) = (COS128[angle] as i16, COS128[(angle + 192) & 255] as i16);
        out[angle] = [in_turns(cos, -sin), in_turns(sin, cos)];
        angle += 1;
    }
    out
};

/// `a * x + b * y` for each pair of values, with `x` and `y` in turns in
/// `factors`. In this form the compiler finds the instruction for sums of
/// two products.
#[inline(always)]
fn sums_of_two(a: &Lane<i16>, b: &Lane<i16>, factors: &[i16; 16]) -> [i32; 8] {
    let mut pairs = [0; 16];
    for i in 0..8 {
        pairs[2 * i] = a[i];
        pairs[2 * i + 1] = b[i];
    }
    let mut products = [0; 16];
    for i in 0..16 {
        products[i] = i32::from(pairs[i]) * i32::from(factors[i]);
    }
    let mut sums = [0; 8];
    for i in 0..8 {
        sums[i] = products[2 * i + 1] + products[2 * i];
    }
    sums
}

/// Two sums of each pair of values, `Round2( sum, 12 )`. Not inlined, like
/// the steps in [`super::lanes`].
#[inline(never)]
fn weigh_pairs(
    a: &Lane<i16>,
    b: &Lane<i16>,
    factors: &[[i16; 16]; 2],
    out: &mut [Lane<i16>; 2],
) {
    for (out, factors) in out.iter_mut().zip(factors) {
        let sums = sums_of_two(a, b, factors);
        for l in 0..8 {
            out[l] = i16::from_wide((sums[l] + (1 << 11)) >> 12);
        }
    }
}

/// One sum of each pair, as it is.
#[inline(never)]
fn sum_pairs(a: &Lane<i16>, b: &Lane<i16>, factors: &[i16; 16], out: &mut [i32; 8]) {
    *out = sums_of_two(a, b, factors);
}

/// The same steps for each value of a lane. The compiler doesn't make
/// vectors of the `map()` of an array.
#[inline(always)]
fn each<V: Value, R: Value>(lane: &Lane<V>, step: impl Fn(i32) -> i32) -> Lane<R> {
    let mut out = [R::default(); 8];
    for l in 0..8 {
        out[l] = R::from_wide(step(lane[l].wide()));
    }
    out
}

/// Applies a transform of four values to each place in the lanes.
#[inline(always)]
fn each_four<V: Value>(t: &mut [Lane<V>; 4], f: impl Fn([i32; 4]) -> [i32; 4]) {
    let [a, b, c, d] = t;
    for (((a, b), c), d) in a.iter_mut().zip(b).zip(c).zip(d) {
        let four = f([a.wide(), b.wide(), c.wide(), d.wide()]);
        [*a, *b, *c, *d] = four.map(V::from_wide);
    }
}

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
struct T<'a, V: Value, const N: usize> {
    t: &'a mut [Lane<V>; N],
    /// The largest value of `r` bits; the smallest is one below its
    /// negative.
    max: i32,
}

impl<V: Value, const N: usize> T<'_, V, N> {
    /// `B( a, b, angle, flip )`: a rotation, and with `flip` an exchange of
    /// the two after it.
    #[inline(always)]
    fn b(&mut self, a: usize, b: usize, angle: usize, flip: bool) {
        V::rotate(self.t, [a, b], if flip { [b, a] } else { [a, b] }, angle);
    }

    /// `H( a, b, flip )`: sum and difference, kept inside `r` bits.
    #[inline(always)]
    fn h(&mut self, a: usize, b: usize, flip: bool) {
        let (a, b) = if flip { (b, a) } else { (a, b) };
        (self.t[a], self.t[b]) = V::sum_and_difference(&self.t[a], &self.t[b], self.max);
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
            self.t[i] = if i & 1 == 1 { each(&from, i32::wrapping_neg) } else { from };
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

/// The inverse identity transform processes (7.13.2.11 to 14). The factors
/// 5793 and 11586 go without their whole parts, 4096 and 8192: a 12-bit
/// coefficient times all of them doesn't fit 32 bits.
#[inline(always)]
fn identity(v: i32, log2: u8) -> i32 {
    match log2 {
        2 => v.wrapping_add(round12(v.wrapping_mul(5793 - 4096))),
        3 => v.wrapping_mul(2),
        4 => v.wrapping_mul(2).wrapping_add(round12(v.wrapping_mul(11586 - 8192))),
        _ => v.wrapping_mul(4),
    }
}

/// Runs one transform of `1 << log2` values, in lanes, with sums kept
/// inside `bits` bits.
fn transform<V: Value>(kind: Kind, log2: u8, t: &mut [Lane<V>; 64], bits: u32) {
    let max = (1 << (bits - 1)) - 1;
    /// The first `N` lanes.
    fn first<V: Value, const N: usize>(t: &mut [Lane<V>; 64], max: i32) -> T<'_, V, N> {
        T { t: t.first_chunk_mut().expect("no transform is longer than 64"), max }
    }
    match (kind, log2) {
        (Kind::Dct, 2) => first::<V, 4>(t, max).dct(),
        (Kind::Dct, 3) => first::<V, 8>(t, max).dct(),
        (Kind::Dct, 4) => first::<V, 16>(t, max).dct(),
        (Kind::Dct, 5) => first::<V, 32>(t, max).dct(),
        (Kind::Dct, _) => first::<V, 64>(t, max).dct(),
        (Kind::Adst, 2) => V::adst4(first::<V, 4>(t, max).t),
        (Kind::Adst, 3) => first::<V, 8>(t, max).adst8(),
        (Kind::Adst, _) => first::<V, 16>(t, max).adst16(),
        (Kind::Wht(shift), _) => each_four(first::<V, 4>(t, max).t, |v| wht(v, shift)),
        (Kind::Identity, _) => {
            for lane in &mut t[..1 << log2] {
                *lane = each(lane, |v| identity(v, log2));
            }
        }
    }
}

/// `Residual` between the rows and the columns, in rows of at least eight
/// values. Each block writes what it reads.
pub struct Residual {
    narrow: Box<[i16; 4096]>,
    wide: Box<[i32; 4096]>,
}

impl Default for Residual {
    fn default() -> Self {
        Residual { narrow: Box::new([0; 4096]), wide: Box::new([0; 4096]) }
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
    residual: &mut Residual,
    out: &mut [u16],
    stride: usize,
) {
    if shape.only_dc && shape.tx_type == DCT_DCT && !shape.lossless {
        let v = dc_only(coeffs[0], shape);
        coeffs[0] = 0;
        let w = 1usize << TX_WIDTH_LOG2[shape.tx];
        let lanes = &[[v as i16; 8]; 64][..1 << TX_HEIGHT_LOG2[shape.tx]];
        for x in (0..w).step_by(8) {
            add(lanes, &mut out[x..], stride, w.min(8), shape.bit_depth);
        }
        return;
    }
    // Lossless blocks have no limit of 16 bits.
    if shape.bit_depth > 10 || shape.lossless {
        rows::<i32, i32>(coeffs, shape, &mut residual.wide);
        columns(shape, &residual.wide, out, stride);
        return;
    }
    if shape.bit_depth > 8 {
        rows::<i32, i16>(coeffs, shape, &mut residual.narrow);
    } else {
        rows::<i16, i16>(coeffs, shape, &mut residual.narrow);
    }
    columns(shape, &residual.narrow, out, stride);
}

/// Adds a lane to each row of up to eight samples.
#[inline(never)]
fn add(lanes: &[Lane<i16>], out: &mut [u16], stride: usize, count: usize, bit_depth: u8) {
    let max = ((1u32 << bit_depth) - 1) as i16;
    // What is added has no more than 14 bits, the samples have 12.
    let sum = |samples: &mut [u16; 8], lane: &Lane<i16>| {
        for l in 0..8 {
            samples[l] = (samples[l] as i16).wrapping_add(lane[l]).max(0).min(max) as u16;
        }
    };
    if count == 8 {
        for (samples, lane) in lines_mut(out, stride).zip(lanes) {
            sum(samples, lane);
        }
        return;
    }
    for (row, lane) in out.chunks_mut(stride).zip(lanes) {
        let mut samples = [0; 8];
        samples[..4].copy_from_slice(&row[..4]);
        sum(&mut samples, lane);
        row[..4].copy_from_slice(&samples[..4]);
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

/// The row transforms, eight rows at a time, as far as there are
/// coefficients.
fn rows<V: Value, R: Value>(coeffs: &mut [i32; 1024], shape: &Shape, residual: &mut [R; 4096]) {
    let (log2_w, log2_h) = (TX_WIDTH_LOG2[shape.tx], TX_HEIGHT_LOG2[shape.tx]);
    let (w, coded_w) = (1usize << log2_w, 1usize << log2_w.min(5));
    let stride = w.max(8);
    let bit_depth = u32::from(shape.bit_depth);
    let kind = if shape.lossless { Kind::Wht(2) } else { kinds(shape.tx_type).1 };
    let shift = if shape.lossless { 0 } else { TRANSFORM_ROW_SHIFT[shape.tx] };
    // colClampRange.
    let max = (1 << ((bit_depth + 6).max(16) - 1)) - 1;
    let mut t = [[V::default(); 8]; 64];
    for from in (0..shape.rows).step_by(8) {
        for (i, lanes) in t[..coded_w.max(8)].as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let block = lanes.as_flattened_mut().first_chunk_mut().expect("eight lanes of eight");
            read_rows(coeffs, from * coded_w + i * 8, coded_w, block);
            transpose::<V>(block);
        }
        t[coded_w..w.max(coded_w)].fill([V::default(); 8]);
        if log2_w.abs_diff(log2_h) == 1 {
            for lane in &mut t[..coded_w] {
                *lane = each(lane, |v| round12(v.wrapping_mul(COS_45)));
            }
        }
        let is_identity = kind == Kind::Identity;
        if !is_identity {
            transform(kind, log2_w, &mut t, bit_depth + 8);
        }
        for (i, lanes) in t[..stride].as_chunks::<8>().0.iter().enumerate() {
            let mut block = [R::default(); 64];
            for (out, lane) in block.as_chunks_mut::<8>().0.iter_mut().zip(lanes) {
                // The result of an identity can take more bits than the
                // others until it is shifted.
                *out = if is_identity {
                    let finish = |v: i32| round2(v, shift).max(-max - 1).min(max);
                    each(lane, |v| finish(identity(v, log2_w)))
                } else {
                    V::close_row(lane, shift, max)
                };
            }
            transpose(&mut block);
            for (l, row) in block.as_chunks::<8>().0.iter().enumerate() {
                residual[(from + l) * stride + i * 8..][..8].copy_from_slice(row);
            }
        }
    }
}

/// Reads eight rows of up to eight coefficients from `at` on, and leaves
/// zeros in their place. A block four samples wide or high has only four.
#[inline(always)]
fn read_rows<V: Value>(
    coeffs: &mut [i32; 1024],
    at: usize,
    coded_w: usize,
    block: &mut [V; 64],
) {
    for (l, out) in block.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let row = coeffs.get_mut(at + l * coded_w..).unwrap_or_default();
        if coded_w >= 8 {
            if let Some(row) = row.first_chunk_mut::<8>() {
                *out = each(row, |v| v);
                *row = [0; 8];
            }
        } else if let Some(row) = row.first_chunk_mut::<4>() {
            for l in 0..4 {
                out[l] = V::from_wide(row[l]);
                out[l + 4] = V::default();
            }
            *row = [0; 4];
        }
    }
}

/// The column transforms, eight columns at a time, and the addition to the
/// prediction.
fn columns<V: Value>(shape: &Shape, residual: &[V; 4096], out: &mut [u16], stride: usize) {
    let (log2_w, log2_h) = (TX_WIDTH_LOG2[shape.tx], TX_HEIGHT_LOG2[shape.tx]);
    let (w, h) = (1usize << log2_w, 1usize << log2_h);
    let bit_depth = u32::from(shape.bit_depth);
    let (kind, _, flip_ud, flip_lr) = kinds(shape.tx_type);
    let kind = if shape.lossless { Kind::Wht(0) } else { kind };
    let coded_h = shape.rows.next_multiple_of(8).min(h);
    // Blocks of four columns use half of each lane.
    let count = w.min(8);
    let mut t = [[V::default(); 8]; 64];
    for from in (0..w).step_by(8) {
        for (t, row) in t.iter_mut().zip(residual.chunks_exact(w.max(8))).take(coded_h) {
            t.copy_from_slice(&row[from..from + 8]);
        }
        t[coded_h..h].fill([V::default(); 8]);
        transform(kind, log2_h, &mut t, (bit_depth + 6).max(16));
        let mut lanes = [[0; 8]; 64];
        for (i, lane) in t[..h].iter().enumerate() {
            let out = &mut lanes[if flip_ud { h - 1 - i } else { i }];
            *out = if shape.lossless {
                each(lane, |v| v.clamp(-8192, 8191))
            } else {
                V::close_column(lane)
            };
            if flip_lr {
                out[..count].reverse();
            }
        }
        let x = if flip_lr { w - count - from } else { from };
        add(&lanes[..h], &mut out[x..], stride, count, shape.bit_depth);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::{PI, SQRT_2};

    /// One transform of a single column of values, with a range so wide that
    /// nothing is clamped.
    fn one(kind: Kind, input: &[i32]) -> Vec<i32> {
        let mut t = [[0; 8]; 64];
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
        // The largest coefficients at 12 bits: 524287 * 5793 / 4096 and
        // -524288 * 11586 / 4096.
        assert_eq!(one(Kind::Identity, &[524287; 4])[0], 741503);
        assert_eq!(one(Kind::Identity, &[-524288; 16])[0], -1483008);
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
            let mut t = [[0; 8]; 64];
            for (j, t) in t[..w].iter_mut().enumerate() {
                t[0] = if i < 32 && j < 32 { coeffs[i * w.min(32) + j] } else { 0 };
                if log2_w.abs_diff(log2_h) == 1 {
                    t[0] = ((i64::from(t[0]) * 2896 + 2048) >> 12) as i32;
                }
            }
            let kind = if shape.lossless { Kind::Wht(2) } else { horizontal };
            transform(kind, log2_w, &mut t, bit_depth + 8);
            let shift = if shape.lossless { 0 } else { TRANSFORM_ROW_SHIFT[shape.tx] };
            for (residual, [value, ..]) in row[..w].iter_mut().zip(t) {
                let value = if shift == 0 { value } else { (value + (1 << (shift - 1))) >> shift };
                *residual = value.clamp(-(1 << (col_clamp - 1)), (1 << (col_clamp - 1)) - 1);
            }
        }
        let mut out = vec![0; w * h];
        for j in 0..w {
            let mut t = [[0; 8]; 64];
            for (t, row) in t.iter_mut().zip(&residual[..h]) {
                t[0] = row[j];
            }
            let kind = if shape.lossless { Kind::Wht(0) } else { vertical };
            transform(kind, log2_h, &mut t, col_clamp);
            for (i, [value, ..]) in t[..h].iter().enumerate() {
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
        let mut residual = Residual {
            narrow: Box::new([-7777; 4096]),
            wide: Box::new([77777; 4096]),
        };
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
        for bit_depth in [8, 10, 12] {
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
    fn lanes_of_16_and_of_32_bits_agree() {
        const MAX: i32 = 32767;
        let wide: [Lane<i32>; 4] = [
            [MAX, -MAX - 1, MAX, 0, 1, -1, 12345, -20000],
            [MAX, -MAX - 1, -MAX - 1, -1, 1, 7, -9999, 32000],
            [0, 1, 2, 3, -1, -2, -3, MAX],
            [-5, 5, 1000, -1000, 30000, -30000, MAX, -MAX - 1],
        ];
        let narrow = wide.map(|lane| lane.map(|v| v as i16));
        let same = |a: &[Lane<i32>], b: &[Lane<i16>]| {
            // The 16-bit ones stay at the end of their range.
            let a = a.as_flattened().iter().map(|&v| v.clamp(-MAX - 1, MAX));
            assert!(a.eq(b.as_flattened().iter().map(|&v| i32::from(v))));
        };
        for angle in 0..256 {
            let (mut a, mut b) = (wide, narrow);
            i32::rotate(&mut a, [0, 1], [1, 0], angle);
            i16::rotate(&mut b, [0, 1], [1, 0], angle);
            i32::rotate(&mut a, [2, 3], [2, 3], angle);
            i16::rotate(&mut b, [2, 3], [2, 3], angle);
            same(&a, &b);
        }
        let (a, b) = i32::sum_and_difference(&wide[0], &wide[1], MAX);
        let (c, d) = i16::sum_and_difference(&narrow[0], &narrow[1], MAX);
        same(&[a, b], &[c, d]);
        let (mut a, mut b) = (wide, narrow);
        i32::adst4(&mut a);
        i16::adst4(&mut b);
        same(&a, &b);
        for (wide, narrow) in wide.iter().zip(&narrow) {
            for shift in 0..3 {
                let expected: Lane<i16> = i32::close_row(wide, shift, MAX);
                assert_eq!(i16::close_row::<i16>(narrow, shift, MAX), expected);
            }
            // The sum before the shift may stay below 32768, which makes one
            // less of 2048: still more than any sample.
            let pairs = i32::close_column(wide).into_iter().zip(i16::close_column(narrow));
            for (a, b) in pairs {
                assert!(a == b || (a, b) == (2048, 2047));
            }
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
        add_inverse(&mut coeffs, &shape, &mut Residual::default(), &mut out, 4);
        assert_eq!(out.as_chunks::<4>().0, [[500; 4], [1023; 4], [1023; 4], [500; 4]]);
        // The short way for a lone DC: 92681 becomes 32767, then 23170.
        let shape = Shape { tx_type: DCT_DCT, rows: 1, only_dc: true, ..shape };
        assert_eq!(dc_only((1 << 17) - 1, &shape), 1448);
    }
}
