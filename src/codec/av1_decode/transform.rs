//! The inverse transforms (7.13), from dequantized coefficients to samples.
//!
//! The one-dimensional transforms are the steps of 7.13.2 in their order. They
//! are written down once as a [`Plan`], and the kernels for [`crate::avx2`] go
//! through it with 8 or 16 rows or columns at once: `T[ i ]` is not one number
//! but a lane of them. Rows without a coefficient are left out, and a block
//! with only its first coefficient takes a short cut.
//!
//! A valid stream keeps every value inside the `r` bits of a transform: 16
//! for the rows of 8-bit video and for the columns up to 10 bits, and at
//! most 20 otherwise. So there are lanes of 16-bit values, which are several
//! times as fast, and lanes of 32 bits. Damaged streams may leave the range;
//! then values wrap around or stay at the end of it.

use std::sync::OnceLock;

use super::lanes::transpose;
use super::tables::*;
use crate::avx2::{self, Kernel};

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

/// Values that go through the same steps, 8 or 16 of them.
type Lane<V, const W: usize> = [V; W];

/// The array `T` of a transform.
type Lanes<V, const W: usize> = [Lane<V, W>; 64];

/// Room for the pairs of values of eight rotations.
type Pairs<const W: usize> = [Lane<[i16; 2], W>; 8];

/// What the lanes are made of.
trait Value: Copy + Default {
    /// The value, or the nearest one that there is.
    fn from_wide(v: i32) -> Self;

    fn wide(self) -> i32;

    /// `B()` (7.13.2.1), several times for different lanes.
    fn rotate<const W: usize>(
        t: &mut Lanes<Self, W>,
        rotations: &[Rotation],
        pairs: &mut Pairs<W>,
    );

    /// The sum and the difference, no larger than `max` and no smaller than
    /// one below its negative.
    fn sum_and_difference(self, other: Self, max: i32) -> (Self, Self);

    /// `-T[ i ]`.
    fn negative(self) -> Self;

    /// The value times `cos128( 32 )`, for blocks twice as wide as high or the
    /// other way round.
    fn times_cos_45(self) -> Self;

    /// The inverse ADST4 process (7.13.2.6).
    fn adst4<const W: usize>(t: &mut [Lane<Self, W>; 4]);

    /// The inverse identity transform processes (7.13.2.11 to 14).
    fn identity(self, log2: u8) -> Self;

    /// The result of a row: `Round2( v, shift )`, no larger than `max` and no
    /// smaller than one below its negative.
    fn close_row<R: Value>(self, shift: u32, max: i32) -> R;

    /// The result of a column, rounded by `shift` bits, which are 4 or, without
    /// loss, none. Beyond 14 bits it may be anything that changes a sample as
    /// much as it can be changed.
    fn close_column(self, shift: u32) -> i16;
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
    fn rotate<const W: usize>(
        t: &mut Lanes<i32, W>,
        rotations: &[Rotation],
        _: &mut Pairs<W>,
    ) {
        for rotation in rotations {
            let [a, b] = rotation.from.map(|i| t[lane(i)]);
            let angle = rotation.angle;
            let (cos, sin) =
                (COS128[usize::from(angle)], COS128[usize::from(angle.wrapping_sub(64))]);
            let (mut x, mut y) = ([0; W], [0; W]);
            for l in 0..W {
                x[l] = round12(a[l].wrapping_mul(cos).wrapping_sub(b[l].wrapping_mul(sin)));
                y[l] = round12(a[l].wrapping_mul(sin).wrapping_add(b[l].wrapping_mul(cos)));
            }
            t[lane(rotation.to[0])] = x;
            t[lane(rotation.to[1])] = y;
        }
    }

    #[inline(always)]
    fn sum_and_difference(self, other: i32, max: i32) -> (i32, i32) {
        let limit = |v: i32| v.max(-max - 1).min(max);
        (limit(self.wrapping_add(other)), limit(self.wrapping_sub(other)))
    }

    #[inline(always)]
    fn negative(self) -> i32 {
        self.wrapping_neg()
    }

    #[inline(always)]
    fn times_cos_45(self) -> i32 {
        round12(self.wrapping_mul(COS_45))
    }

    #[inline(always)]
    fn adst4<const W: usize>(t: &mut [Lane<i32, W>; 4]) {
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
    fn identity(self, log2: u8) -> i32 {
        identity(self, log2)
    }

    #[inline(always)]
    fn close_row<R: Value>(self, shift: u32, max: i32) -> R {
        R::from_wide(round2(self, shift).max(-max - 1).min(max))
    }

    #[inline(always)]
    fn close_column(self, shift: u32) -> i16 {
        round2(self, shift).clamp(-8192, 8191) as i16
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

    /// First all values are put in pairs, then these are multiplied. In one
    /// loop the compiler would see what the pairs are made of, and multiply
    /// each value on its own.
    #[inline(always)]
    fn rotate<const W: usize>(
        t: &mut Lanes<i16, W>,
        rotations: &[Rotation],
        pairs: &mut Pairs<W>,
    ) {
        for rotations in rotations.chunks(8) {
            for (rotation, pairs) in rotations.iter().zip(&mut *pairs) {
                let [a, b] = rotation.from.map(|i| t[lane(i)]);
                *pairs = in_pairs(&a, &b);
            }
            for (rotation, pairs) in rotations.iter().zip(&*pairs) {
                for result in 0..2 {
                    let factors = &ROTATIONS[usize::from(rotation.angle)][result];
                    let sums = sums_of_two(pairs, factors);
                    let to = &mut t[lane(rotation.to[result])];
                    for l in 0..W {
                        to[l] = i16::from_wide((sums[l] + (1 << 11)) >> 12);
                    }
                }
            }
        }
    }

    /// Here the range is always that of 16 bits.
    #[inline(always)]
    fn sum_and_difference(self, other: i16, _: i32) -> (i16, i16) {
        (self.saturating_add(other), self.saturating_sub(other))
    }

    #[inline(always)]
    fn negative(self) -> i16 {
        self.saturating_neg()
    }

    #[inline(always)]
    fn times_cos_45(self) -> i16 {
        times(self, 8 * COS_45 as i16)
    }

    /// The process, taken apart into what each input adds to each output.
    #[inline(always)]
    fn adst4<const W: usize>(t: &mut [Lane<i16, W>; 4]) {
        const S: [i16; 4] = [1321, 2482, 3344, 3803];
        // SINPI_1_9 + SINPI_2_9 is SINPI_4_9.
        static FACTORS: [[Lane<[i16; 2], 16>; 2]; 4] = [
            [[[S[0], S[2]]; 16], [[S[3], S[1]]; 16]],
            [[[S[1], S[2]]; 16], [[-S[0], -S[3]]; 16]],
            [[[S[2], 0]; 16], [[-S[2], S[2]]; 16]],
            [[[S[3], -S[2]]; 16], [[S[3] - S[0], S[1] - S[3]]; 16]],
        ];
        let pairs = [in_pairs(&t[0], &t[1]), in_pairs(&t[2], &t[3])];
        for (t, factors) in t.iter_mut().zip(&FACTORS) {
            let first = sums_of_two(&pairs[0], &factors[0]);
            let second = sums_of_two(&pairs[1], &factors[1]);
            for l in 0..W {
                t[l] = i16::from_wide(round12(first[l] + second[l]));
            }
        }
    }

    /// See [`identity`]. A sum beyond 16 bits stays at the end of the range,
    /// and what is still added then has the same sign.
    #[inline(always)]
    fn identity(self, log2: u8) -> i16 {
        let twice = self.saturating_add(self);
        match log2 {
            2 => self.saturating_add(times(self, 8 * (5793 - 4096))),
            3 => twice,
            4 => twice.saturating_add(times(self, 8 * (11586 - 8192))),
            _ => twice.saturating_add(twice),
        }
    }

    /// `Round2()` without a sum that may not fit.
    #[inline(always)]
    fn close_row<R: Value>(self, shift: u32, _: i32) -> R {
        let last = if shift > 0 { self >> ((shift - 1) & 15) & 1 } else { 0 };
        R::from_wide(i32::from((self >> (shift & 15)) + last))
    }

    #[inline(always)]
    fn close_column(self, _: u32) -> i16 {
        self.saturating_add(8) >> 4
    }
}

/// `Round2( v * factor, 15 )`, in the form that there is an instruction for.
#[inline(always)]
fn times(v: i16, factor: i16) -> i16 {
    ((((i32::from(v) * i32::from(factor)) >> 14) + 1) >> 1) as i16
}

/// The factors of a rotation by each angle, for its two results: cosine and
/// negative sine, then sine and cosine.
static ROTATIONS: [[Lane<[i16; 2], 16>; 2]; 256] = {
    let mut out = [[[[0; 2]; 16]; 2]; 256];
    let mut angle = 0;
    while angle < 256 {
        // None is above 4096.
        let (cos, sin) = (COS128[angle] as i16, COS128[(angle + 192) & 255] as i16);
        out[angle] = [[[cos, -sin]; 16], [[sin, cos]; 16]];
        angle += 1;
    }
    out
};

/// The values of two lanes side by side.
#[inline(always)]
fn in_pairs<const W: usize>(a: &Lane<i16, W>, b: &Lane<i16, W>) -> Lane<[i16; 2], W> {
    let mut pairs = [[0; 2]; W];
    for i in 0..W {
        pairs[i] = [a[i], b[i]];
    }
    pairs
}

/// `a * x + b * y` for each pair of values and of factors. In this form the
/// compiler finds the instruction for sums of two products.
#[inline(always)]
fn sums_of_two<const W: usize>(
    pairs: &Lane<[i16; 2], W>,
    factors: &Lane<[i16; 2], 16>,
) -> Lane<i32, W> {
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

/// The same step for each value of a lane. The compiler doesn't make vectors of
/// the `map()` of an array.
#[inline(always)]
fn each<V: Copy, R: Copy + Default, const W: usize>(
    lane: &Lane<V, W>,
    step: impl Fn(V) -> R,
) -> Lane<R, W> {
    let mut out = [R::default(); W];
    for l in 0..W {
        out[l] = step(lane[l]);
    }
    out
}

/// Applies a transform of four values to each place in the lanes.
#[inline(always)]
fn each_four<V: Value, const W: usize>(
    t: &mut [Lane<V, W>; 4],
    f: impl Fn([i32; 4]) -> [i32; 4],
) {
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
const fn brev(bits: u32, x: usize) -> usize {
    x.reverse_bits() >> (usize::BITS - bits)
}

/// `B( a, b, angle, flip )` (7.13.2.1): a rotation of two lanes.
#[derive(Debug, Clone, Copy)]
struct Rotation {
    from: [u8; 2],
    to: [u8; 2],
    angle: u8,
}

/// Rotations of different lanes, and the sums and differences after them, each
/// of the first lane given and the second.
#[derive(Debug, Default)]
struct Stage {
    rotations: Vec<Rotation>,
    sums: Vec<[u8; 2]>,
}

/// A transform of `1 << log2` values with its steps in order.
#[derive(Debug)]
struct Plan {
    kind: Kind,
    log2: u8,
    /// Which lane each value goes to.
    input: Vec<u8>,
    /// Empty for the transforms that don't rotate.
    stages: Vec<Stage>,
    /// Which lane has each result in the end.
    output: Vec<u8>,
    /// Which lanes are not 0 after the steps so far, and before which step all
    /// that has changed them is done. Step `2 * i` are the rotations of stage
    /// `i`, step `2 * i + 1` its sums.
    lanes: [Option<usize>; 64],
}

/// The index of a lane, which is below 64 anyway.
#[inline(always)]
fn lane(i: u8) -> usize {
    usize::from(i & 63)
}

impl Plan {
    /// For a transform where only the first `count` values may be other than 0.
    fn new(kind: Kind, log2: u8, count: usize) -> Plan {
        let in_order: Vec<u8> = (0..1 << log2).collect();
        let (input, output) = (in_order.clone(), in_order);
        let lanes = [None; 64];
        let mut plan = Plan { kind, log2, input, stages: Vec::new(), output, lanes };
        match (kind, log2) {
            (Kind::Dct, _) => plan.dct(count),
            (Kind::Adst, 3) => plan.adst8(count),
            (Kind::Adst, 4) => plan.adst16(count),
            _ => {}
        }
        plan
    }

    /// The plan for a block with `count` rows or columns of coefficients.
    fn of(kind: Kind, log2: u8, count: usize) -> &'static Plan {
        static PLANS: OnceLock<Vec<Plan>> = OnceLock::new();
        const KINDS: [Kind; 5] =
            [Kind::Dct, Kind::Adst, Kind::Identity, Kind::Wht(2), Kind::Wht(0)];
        let plans = PLANS.get_or_init(|| {
            // Not all of them exist, but none of the others is asked for.
            let mut plans = Vec::new();
            for kind in KINDS {
                for log2 in 2..7 {
                    plans.extend([8, 16, 32].map(|count| Plan::new(kind, log2, count)));
                }
            }
            plans
        });
        let kind = match kind {
            Kind::Dct => 0,
            Kind::Adst => 1,
            Kind::Identity => 2,
            Kind::Wht(2) => 3,
            Kind::Wht(_) => 4,
        };
        let count = usize::from(count > 8) + usize::from(count > 16);
        &plans[(kind * 5 + usize::from(log2) - 2) * 3 + count]
    }

    /// Runs the transform, with sums no larger than `max` and no smaller than
    /// one below its negative.
    #[inline(always)]
    fn run<V: Value, const W: usize>(
        &self,
        t: &mut Lanes<V, W>,
        max: i32,
        pairs: &mut Pairs<W>,
    ) {
        if self.stages.is_empty() {
            let four = t.first_chunk_mut().expect("there are 64");
            match self.kind {
                Kind::Wht(shift) => each_four(four, |v| wht(v, shift)),
                Kind::Adst => V::adst4(four),
                _ => {
                    for lane in &mut t[..self.input.len()] {
                        *lane = each(lane, |v| v.identity(self.log2));
                    }
                }
            }
            return;
        }
        for stage in &self.stages {
            V::rotate(t, &stage.rotations, pairs);
            for lanes in &stage.sums {
                let [a, b] = lanes.map(lane);
                let (first, second) = (t[a], t[b]);
                let (mut sum, mut difference) = ([V::default(); W], [V::default(); W]);
                for l in 0..W {
                    (sum[l], difference[l]) = first[l].sum_and_difference(second[l], max);
                }
                t[a] = sum;
                t[b] = difference;
            }
        }
        if self.kind == Kind::Adst {
            for &[_, odd] in self.output.as_chunks::<2>().0 {
                t[lane(odd)] = each(&t[lane(odd)], V::negative);
            }
        }
    }

    /// The first `count` values are not 0.
    fn begin(&mut self, count: usize) {
        for &lane in self.input.iter().take(count) {
            self.lanes[usize::from(lane)] = Some(0);
        }
    }

    /// Finds the first step where two lanes are ready, among those with even
    /// numbers for a rotation or those with odd ones. There is none when both
    /// are 0, since then they stay so.
    fn step(&mut self, a: usize, b: usize, odd: usize) -> Option<&mut Stage> {
        let ready = self.lanes[a].max(self.lanes[b])?;
        let step = ready + (ready + odd) % 2;
        // The sums of a stage are done one after the other.
        let after = if odd == 1 { step } else { step + 1 };
        (self.lanes[a], self.lanes[b]) = (Some(after), Some(after));
        if self.stages.len() <= step / 2 {
            self.stages.resize_with(step / 2 + 1, Stage::default);
        }
        self.stages.get_mut(step / 2)
    }

    /// `B( a, b, angle, flip )`: a rotation, and with `flip` an exchange of
    /// the two after it.
    fn b(&mut self, a: usize, b: usize, angle: usize, flip: bool) {
        let from = [a as u8, b as u8];
        let to = if flip { [from[1], from[0]] } else { from };
        if let Some(stage) = self.step(a, b, 0) {
            stage.rotations.push(Rotation { from, to, angle: (angle & 255) as u8 });
        }
    }

    /// `H( a, b, flip )`: sum and difference, kept inside `r` bits.
    fn h(&mut self, a: usize, b: usize, flip: bool) {
        let lanes = if flip { [b as u8, a as u8] } else { [a as u8, b as u8] };
        if let Some(stage) = self.step(a, b, 1) {
            stage.sums.push(lanes);
        }
    }

    /// The inverse DCT process (7.13.2.3) with its steps in order.
    fn dct(&mut self, count: usize) {
        let n = u32::from(self.log2);
        // The reverse of the reverse is where a value comes from, too.
        self.input = (0..1 << n).map(|i| brev(n, i) as u8).collect();
        self.begin(count);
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

    /// The inverse ADST input and output array permutation processes (7.13.2.4
    /// and 5). Every second result also changes its sign.
    fn adst_order(&mut self, count: usize) {
        let n = self.log2;
        for i in 0..1 << n {
            let source = if i & 1 == 1 { i - 1 } else { (1 << n) - i - 1 };
            self.input[source] = i as u8;
            let a = i >> 3 & 1;
            let b = (i >> 2 ^ i >> 3) & 1;
            let c = (i >> 1 ^ i >> 2) & 1;
            let d = (i ^ i >> 1) & 1;
            self.output[i] = ((d << 3 | c << 2 | b << 1 | a) >> (4 - n)) as u8;
        }
        self.begin(count);
    }

    /// The inverse ADST8 process (7.13.2.7).
    fn adst8(&mut self, count: usize) {
        self.adst_order(count);
        (0..4).for_each(|i| self.b(2 * i, 2 * i + 1, 60 - 16 * i, true));
        (0..4).for_each(|i| self.h(i, 4 + i, false));
        (0..2).for_each(|i| self.b(4 + 3 * i, 5 + i, 48 - 32 * i, true));
        for i in 0..2 {
            (0..2).for_each(|j| self.h(4 * j + i, 2 + 4 * j + i, false));
        }
        (0..2).for_each(|i| self.b(2 + 4 * i, 3 + 4 * i, 32, true));
    }

    /// The inverse ADST16 process (7.13.2.8).
    fn adst16(&mut self, count: usize) {
        self.adst_order(count);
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

/// Room for the transforms. Each block writes what it reads.
#[derive(Default)]
pub struct Residual {
    narrow: Box<Room<i16>>,
    wide: Box<Room<i32>>,
}

struct Room<V> {
    /// `Residual` between the rows and the columns, in rows of at least eight
    /// values.
    residual: [V; 4096],
    /// The lanes of a transform, 64 with up to 16 values.
    t: [V; 1024],
    pairs: [[i16; 2]; 128],
}

impl<V: Value> Default for Room<V> {
    fn default() -> Self {
        let zero = V::default();
        Room { residual: [zero; 4096], t: [zero; 1024], pairs: [[0; 2]; 128] }
    }
}

/// The room as lanes of `W` values.
#[inline(always)]
fn lanes_of<'a, V, const W: usize>(
    t: &'a mut [V; 1024],
    pairs: &'a mut [[i16; 2]; 128],
) -> (&'a mut Lanes<V, W>, &'a mut Pairs<W>) {
    let t = t.as_chunks_mut().0.first_chunk_mut();
    let pairs = pairs.as_chunks_mut().0.first_chunk_mut();
    t.zip(pairs).expect("there is room for 16")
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

impl Shape {
    /// The width and the height as logarithms.
    fn log2(&self) -> (u8, u8) {
        (TX_WIDTH_LOG2[self.tx], TX_HEIGHT_LOG2[self.tx])
    }

    /// `colClampRange`: the largest value between the rows and the columns.
    fn column_max(&self) -> i32 {
        (1 << ((u32::from(self.bit_depth) + 6).max(16) - 1)) - 1
    }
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
        let value = dc_only(coeffs[0], shape) as i16;
        coeffs[0] = 0;
        match shape.log2().0 {
            2 => avx2::run(AddSame::<4> { value, shape, out, stride }),
            3 => avx2::run(AddSame::<8> { value, shape, out, stride }),
            _ => avx2::run(AddSame::<16> { value, shape, out, stride }),
        }
        return;
    }
    let Residual { narrow, wide } = residual;
    // Lossless blocks have no limit of 16 bits.
    if shape.bit_depth > 10 || shape.lossless {
        let Room { residual, t, pairs } = &mut **wide;
        rows(coeffs, shape, t, pairs, residual);
        columns(shape, wide, out, stride);
        return;
    }
    let Room { residual, t, pairs } = &mut **narrow;
    if shape.bit_depth > 8 {
        rows(coeffs, shape, &mut wide.t, pairs, residual);
    } else {
        rows(coeffs, shape, t, pairs, residual);
    }
    columns(shape, narrow, out, stride);
}

/// Adds the same to every sample of a block, which is `W` samples wide, or a
/// multiple of 16 with `W` 16.
struct AddSame<'a, const W: usize> {
    value: i16,
    shape: &'a Shape,
    out: &'a mut [u16],
    stride: usize,
}

impl<const W: usize> Kernel for AddSame<'_, W> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Self { value, shape, out, stride } = self;
        let (log2_w, log2_h) = shape.log2();
        let w = if W < 16 { W } else { 1 << log2_w };
        for y in 0..1 << log2_h {
            for samples in out[y * stride..][..w].as_chunks_mut::<W>().0 {
                add(samples, &[value; W], shape.bit_depth);
            }
        }
    }
}

/// Adds a lane to a row of samples.
#[inline(always)]
fn add<const W: usize>(samples: &mut [u16; W], lane: &Lane<i16, W>, bit_depth: u8) {
    let max = ((1u32 << bit_depth) - 1) as i16;
    // What is added has no more than 14 bits, the samples have 12.
    let mut out = [0; W];
    for l in 0..W {
        out[l] = (samples[l] as i16).wrapping_add(lane[l]).max(0).min(max) as u16;
    }
    *samples = out;
}

/// What every sample of a block gets when only the first coefficient of a
/// DCT in both directions isn't 0: each stage is then a multiplication by
/// the cosine of 45 degrees.
fn dc_only(coefficient: i32, shape: &Shape) -> i32 {
    let (log2_w, log2_h) = shape.log2();
    let mut v = coefficient;
    if log2_w.abs_diff(log2_h) == 1 {
        v = v.times_cos_45();
    }
    v = v.times_cos_45().close_row(TRANSFORM_ROW_SHIFT[shape.tx], shape.column_max());
    round2(v.times_cos_45(), 4)
}

/// The row transforms, as far as there are coefficients.
fn rows<V: Value, R: Value>(
    coeffs: &mut [i32; 1024],
    shape: &Shape,
    t: &mut [V; 1024],
    pairs: &mut [[i16; 2]; 128],
    residual: &mut [R; 4096],
) {
    let kind = if shape.lossless { Kind::Wht(2) } else { kinds(shape.tx_type).1 };
    let plan = Plan::of(kind, shape.log2().0, 32);
    if shape.rows > 8 {
        avx2::run(Rows::<V, R, 16> { plan, coeffs, shape, t, pairs, residual });
    } else {
        avx2::run(Rows::<V, R, 8> { plan, coeffs, shape, t, pairs, residual });
    }
}

/// See [`rows`]. Does `W` rows at once.
struct Rows<'a, V, R, const W: usize> {
    plan: &'static Plan,
    coeffs: &'a mut [i32; 1024],
    shape: &'a Shape,
    t: &'a mut [V; 1024],
    pairs: &'a mut [[i16; 2]; 128],
    residual: &'a mut [R; 4096],
}

impl<V: Value, R: Value, const W: usize> Kernel for Rows<'_, V, R, W> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Self { plan, coeffs, shape, t, pairs, residual } = self;
        let (t, pairs) = lanes_of::<V, W>(t, pairs);
        let (log2_w, log2_h) = shape.log2();
        let (w, coded_w) = (1usize << log2_w, 1usize << log2_w.min(5));
        let stride = w.max(8);
        let shift = if shape.lossless { 0 } else { TRANSFORM_ROW_SHIFT[shape.tx] };
        let max = shape.column_max();
        for from in (0..shape.rows).step_by(W) {
            for part in (0..W).step_by(8) {
                for (i, places) in plan.input[..coded_w].chunks(8).enumerate() {
                    let mut block = [V::default(); 64];
                    read_rows(coeffs, (from + part) * coded_w + i * 8, coded_w, &mut block);
                    transpose(&mut block);
                    for (&place, column) in places.iter().zip(block.as_chunks::<8>().0) {
                        t[lane(place)][part..part + 8].copy_from_slice(column);
                    }
                }
            }
            for &place in &plan.input[coded_w..] {
                t[lane(place)] = [V::default(); W];
            }
            if log2_w.abs_diff(log2_h) == 1 {
                for &place in &plan.input[..coded_w] {
                    t[lane(place)] = each(&t[lane(place)], V::times_cos_45);
                }
            }
            let is_identity = plan.kind == Kind::Identity;
            if !is_identity {
                plan.run(t, (1 << (shape.bit_depth + 7)) - 1, pairs);
            }
            for part in (0..W).step_by(8) {
                for (i, places) in plan.output.chunks(8).enumerate() {
                    let mut block = [R::default(); 64];
                    for (out, &place) in block.as_chunks_mut::<8>().0.iter_mut().zip(places) {
                        let lane = t[lane(place)][part..].first_chunk().expect("W is 8 or 16");
                        // The result of an identity can take more bits than
                        // the others until it is shifted.
                        *out = if is_identity {
                            each(lane, |v| identity(v.wide(), log2_w).close_row(shift, max))
                        } else {
                            each(lane, |v| v.close_row(shift, max))
                        };
                    }
                    transpose(&mut block);
                    for (l, row) in block.as_chunks::<8>().0.iter().enumerate() {
                        residual[(from + part + l) * stride + i * 8..][..8].copy_from_slice(row);
                    }
                }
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
                *out = each(row, V::from_wide);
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

/// The column transforms, and the addition to the prediction.
fn columns<V: Value>(shape: &Shape, room: &mut Room<V>, out: &mut [u16], stride: usize) {
    let (kind, _, flip_ud, flip_lr) = kinds(shape.tx_type);
    let kind = if shape.lossless { Kind::Wht(0) } else { kind };
    let (log2_w, log2_h) = shape.log2();
    let (plan, flip) = (Plan::of(kind, log2_h, shape.rows), (flip_ud, flip_lr));
    if log2_w > 3 {
        avx2::run(Columns::<V, 16> { plan, flip, shape, room, out, stride });
    } else {
        avx2::run(Columns::<V, 8> { plan, flip, shape, room, out, stride });
    }
}

/// See [`columns`]. Does `W` columns at once.
struct Columns<'a, V, const W: usize> {
    plan: &'static Plan,
    /// Whether the result is upside down, and left to right.
    flip: (bool, bool),
    shape: &'a Shape,
    room: &'a mut Room<V>,
    out: &'a mut [u16],
    stride: usize,
}

impl<V: Value, const W: usize> Kernel for Columns<'_, V, W> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Self { plan, flip: (flip_ud, flip_lr), shape, room, out, stride } = self;
        let Room { residual, t, pairs } = room;
        let (t, pairs) = lanes_of::<V, W>(t, pairs);
        let (log2_w, log2_h) = shape.log2();
        let (w, h) = (1usize << log2_w, 1usize << log2_h);
        let coded_h = shape.rows.next_multiple_of(8).min(h);
        // Blocks of four columns use half of each lane.
        let count = w.min(W);
        let shift = if shape.lossless { 0 } else { 4 };
        for from in (0..w).step_by(W) {
            for (i, &place) in plan.input[..coded_h].iter().enumerate() {
                t[lane(place)].copy_from_slice(&residual[i * w.max(8) + from..][..W]);
            }
            for &place in &plan.input[coded_h..] {
                t[lane(place)] = [V::default(); W];
            }
            plan.run(t, shape.column_max(), pairs);
            let x = if flip_lr { w - count - from } else { from };
            for (i, &place) in plan.output.iter().enumerate() {
                let mut lane = each(&t[lane(place)], |v| v.close_column(shift));
                if flip_lr {
                    lane[..count].reverse();
                }
                let y = if flip_ud { h - 1 - i } else { i };
                let row = &mut out[y * stride + x..][..count];
                if let Some(row) = row.first_chunk_mut::<W>() {
                    add(row, &lane, shape.bit_depth);
                } else {
                    let row = row.first_chunk_mut::<4>().expect("the least width is 4");
                    add(row, lane.first_chunk().expect("a lane is longer"), shape.bit_depth);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::{PI, SQRT_2};

    /// Runs one transform with sums kept inside `bits` bits.
    fn transform<V: Value>(kind: Kind, log2: u8, t: &mut Lanes<V, 8>, bits: u32) {
        let plan = Plan::new(kind, log2, 64);
        let mut lanes = [[V::default(); 8]; 64];
        for (&place, t) in plan.input.iter().zip(&*t) {
            lanes[lane(place)] = *t;
        }
        plan.run(&mut lanes, (1 << (bits - 1)) - 1, &mut [[[0; 2]; 8]; 8]);
        for (&place, t) in plan.output.iter().zip(t) {
            *t = lanes[lane(place)];
        }
    }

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
        let mut residual = Residual::default();
        residual.narrow.residual.fill(-7777);
        residual.narrow.t.fill(-7777);
        residual.wide.residual.fill(77777);
        residual.wide.t.fill(77777);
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
        let wide: [Lane<i32, 8>; 4] = [
            [MAX, -MAX - 1, MAX, 0, 1, -1, 12345, -20000],
            [MAX, -MAX - 1, -MAX - 1, -1, 1, 7, -9999, 32000],
            [0, 1, 2, 3, -1, -2, -3, MAX],
            [-5, 5, 1000, -1000, 30000, -30000, MAX, -MAX - 1],
        ];
        let narrow = wide.map(|lane| lane.map(|v| v as i16));
        let same = |a: &[Lane<i32, 8>], b: &[Lane<i16, 8>]| {
            // The 16-bit ones stay at the end of their range.
            let a = a.as_flattened().iter().map(|&v| v.clamp(-MAX - 1, MAX));
            assert!(a.eq(b.as_flattened().iter().map(|&v| i32::from(v))));
        };
        for angle in 0..=255 {
            let rotations = [
                Rotation { from: [0, 1], to: [1, 0], angle },
                Rotation { from: [2, 3], to: [2, 3], angle },
            ];
            let (mut a, mut b) = ([[0; 8]; 64], [[0; 8]; 64]);
            a[..4].copy_from_slice(&wide);
            b[..4].copy_from_slice(&narrow);
            let mut pairs = [[[0; 2]; 8]; 8];
            i32::rotate(&mut a, &rotations, &mut pairs);
            i16::rotate(&mut b, &rotations, &mut pairs);
            same(&a, &b);
        }
        for l in 0..8 {
            let (a, b) = wide[0][l].sum_and_difference(wide[1][l], MAX);
            let (c, d) = narrow[0][l].sum_and_difference(narrow[1][l], MAX);
            assert_eq!([a, b], [c, d].map(i32::from));
        }
        let (mut a, mut b) = (wide, narrow);
        i32::adst4(&mut a);
        i16::adst4(&mut b);
        same(&a, &b);
        for (&wide, &narrow) in wide.as_flattened().iter().zip(narrow.as_flattened()) {
            for shift in 0..3 {
                let expected: i16 = wide.close_row(shift, MAX);
                assert_eq!(narrow.close_row::<i16>(shift, MAX), expected);
            }
            let clamped = |v: i32| v.clamp(-MAX - 1, MAX);
            assert_eq!(i32::from(narrow.negative()), clamped(wide.negative()));
            assert_eq!(i32::from(narrow.times_cos_45()), wide.times_cos_45());
            for log2 in 2..6 {
                assert_eq!(i32::from(narrow.identity(log2)), clamped(wide.identity(log2)));
            }
            // The sum before the shift may stay below 32768, which makes one
            // less of 2048: still more than any sample.
            let (a, b) = (wide.close_column(4), narrow.close_column(4));
            assert!(a == b || (a, b) == (2048, 2047));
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
