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

use super::lanes::{in_pairs, interleave, lines_mut, row_by_row, sums_of_two};
use super::sample::{Depth, Sample};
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

/// The array `T` of a transform. Each of its 64 lanes has room for 16 values,
/// even where only 8 are in use.
type Lanes<V> = [V; 1024];

/// Where a lane begins in [`Lanes`]: 16 times its number.
type Place = u16;

/// The first values of a lane. There is no check left of this: no place that
/// remains is close to the end.
#[inline(always)]
fn lane<V, const W: usize>(t: &Lanes<V>, place: Place) -> &Lane<V, W> {
    t[usize::from(place & 0x3F0)..].first_chunk().expect("a lane has room for 16")
}

#[inline(always)]
fn lane_mut<V, const W: usize>(t: &mut Lanes<V>, place: Place) -> &mut Lane<V, W> {
    t[usize::from(place & 0x3F0)..].first_chunk_mut().expect("a lane has room for 16")
}

/// Room for the pairs of values of eight rotations.
type Pairs<const W: usize> = [Lane<[i16; 2], W>; 8];

/// What the lanes are made of.
trait Value: Copy + Default {
    /// The value, or the nearest one that there is.
    fn from_wide(v: i32) -> Self;

    fn wide(self) -> i32;

    /// `B()` (7.13.2.1), several times for different lanes.
    fn rotate<const W: usize>(
        t: &mut Lanes<Self>,
        rotations: &[Rotation],
        pairs: &mut Pairs<W>,
    );

    /// `B()` where one of the two values is always 0.
    fn rotate_one<const W: usize>(t: &mut Lanes<Self>, rotation: &HalfRotation);

    /// The sum and the difference, no larger than `max` and no smaller than
    /// one below its negative.
    fn sum_and_difference(self, other: Self, max: i32) -> (Self, Self);

    /// `-T[ i ]`.
    fn negative(self) -> Self;

    /// The value times `cos128( 32 )`, for blocks twice as wide as high or the
    /// other way round.
    fn times_cos_45(self) -> Self;

    /// The inverse ADST4 process (7.13.2.6).
    fn adst4<const W: usize>(t: &mut [Lane<Self, 16>; 4], factors: &Adst4Factors);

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
        t: &mut Lanes<i32>,
        rotations: &[Rotation],
        _: &mut Pairs<W>,
    ) {
        for rotation in rotations {
            let [a, b] = rotation.from.map(|place| *lane::<_, W>(t, place));
            let [cos, minus_sin] = rotation.factors[0][0].map(i32::from);
            let (mut x, mut y) = ([0; W], [0; W]);
            for l in 0..W {
                x[l] = round12(a[l].wrapping_mul(cos).wrapping_add(b[l].wrapping_mul(minus_sin)));
                y[l] = round12(b[l].wrapping_mul(cos).wrapping_sub(a[l].wrapping_mul(minus_sin)));
            }
            *lane_mut(t, rotation.to[0]) = x;
            *lane_mut(t, rotation.to[1]) = y;
        }
    }

    #[inline(always)]
    fn rotate_one<const W: usize>(t: &mut Lanes<i32>, rotation: &HalfRotation) {
        // One of the results may take the place of the value.
        let from: Lane<i32, W> = *lane(t, rotation.from);
        for (&to, &factor) in rotation.to.iter().zip(&rotation.factors) {
            *lane_mut(t, to) = each(&from, |v| round12(v.wrapping_mul(factor)));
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
    fn adst4<const W: usize>(t: &mut [Lane<i32, 16>; 4], _: &Adst4Factors) {
        each_four::<_, W>(t, |[a, b, c, d]| {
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
        t: &mut Lanes<i16>,
        rotations: &[Rotation],
        pairs: &mut Pairs<W>,
    ) {
        for rotations in rotations.chunks(8) {
            for (rotation, pairs) in rotations.iter().zip(&mut *pairs) {
                *pairs = in_pairs(lane(t, rotation.from[0]), lane(t, rotation.from[1]));
            }
            for (rotation, pairs) in rotations.iter().zip(&*pairs) {
                for (&to, factors) in rotation.to.iter().zip(rotation.factors) {
                    let sums = sums_of_two(pairs, factors);
                    let mut out = [0; W];
                    for l in 0..W {
                        out[l] = i16::from_wide((sums[l] + (1 << 11)) >> 12);
                    }
                    *lane_mut(t, to) = out;
                }
            }
        }
    }

    #[inline(always)]
    fn rotate_one<const W: usize>(t: &mut Lanes<i16>, rotation: &HalfRotation) {
        row_by_row();
        // One of the results may take the place of the value.
        let from: &Lane<i16, W> = lane(t, rotation.from);
        let (mut x, mut y) = ([0; W], [0; W]);
        for l in 0..W {
            x[l] = rotation.times_16[0].apply(from[l], l);
        }
        for l in 0..W {
            y[l] = rotation.times_16[1].apply(from[l], l);
        }
        *lane_mut(t, rotation.to[0]) = x;
        *lane_mut(t, rotation.to[1]) = y;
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
    fn adst4<const W: usize>(t: &mut [Lane<i16, 16>; 4], factors: &Adst4Factors) {
        let pairs: [Lane<[i16; 2], W>; 2] = {
            let [a, b, c, d] = t.each_ref().map(|t| t.first_chunk().expect("W is up to 16"));
            [in_pairs(a, b), in_pairs(c, d)]
        };
        for (t, factors) in t.iter_mut().zip(factors) {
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

    /// `Round2()` without a sum that may not fit: half of what a shift by one
    /// bit less gives, rounded up. Without a shift there is nothing to round.
    #[inline(always)]
    fn close_row<R: Value>(self, shift: u32, _: i32) -> R {
        let (before, last) = (shift.max(1) - 1, i16::from(shift > 0));
        R::from_wide(i32::from((self >> (shift & 15)) + (self >> (before & 15) & last)))
    }

    #[inline(always)]
    fn close_column(self, _: u32) -> i16 {
        self.saturating_add(8) >> 4
    }
}

/// `Round2( v * factor, 15 )` from the two halves of the product, which don't
/// need more than 16 bits. The factor is not -32768.
#[inline(always)]
fn times(v: i16, factor: i16) -> i16 {
    let high = ((i32::from(v) * i32::from(factor)) >> 16) as i16;
    let low = v.wrapping_mul(factor) as u16;
    high.wrapping_add(high).wrapping_add((((low >> 14) + 1) >> 1) as i16)
}

/// A factor of up to 1, times 65536, once for every value of a lane: as a whole
/// number and what is left of it, which may be negative.
#[derive(Debug)]
struct Factor {
    whole: Lane<i16, 16>,
    part: Lane<i16, 16>,
}

impl Factor {
    /// For a factor that is given times 4096.
    fn new(factor: i32) -> Factor {
        let part = (factor << 4) as i16;
        let whole = ((factor << 4) - i32::from(part)) >> 16;
        Factor { whole: [whole as i16; 16], part: [part; 16] }
    }

    /// `Round2( v * factor, 12 )` for value `l` of a lane, from the two halves
    /// of the product. All of it fits 16 bits.
    #[inline(always)]
    fn apply(&self, v: i16, l: usize) -> i16 {
        let high = ((i32::from(v) * i32::from(self.part[l])) >> 16) as i16;
        let low = v.wrapping_mul(self.part[l]) as u16;
        high.wrapping_add(v.wrapping_mul(self.whole[l])).wrapping_add((low >> 15) as i16)
    }
}

/// What each two inputs of the inverse ADST4 process add to each output.
type Adst4Factors = [[Lane<[i16; 2], 16>; 2]; 4];

static ADST4: Adst4Factors = {
    const S: [i16; 4] = [1321, 2482, 3344, 3803];
    // SINPI_1_9 + SINPI_2_9 is SINPI_4_9.
    [
        [[[S[0], S[2]]; 16], [[S[3], S[1]]; 16]],
        [[[S[1], S[2]]; 16], [[-S[0], -S[3]]; 16]],
        [[[S[2], 0]; 16], [[-S[2], S[2]]; 16]],
        [[[S[3], -S[2]]; 16], [[S[3] - S[0], S[1] - S[3]]; 16]],
    ]
};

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
    t: &mut [Lane<V, 16>; 4],
    f: impl Fn([i32; 4]) -> [i32; 4],
) {
    let [a, b, c, d] = t;
    for (((a, b), c), d) in a[..W].iter_mut().zip(b).zip(c).zip(d) {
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
    from: [Place; 2],
    to: [Place; 2],
    /// See [`ROTATIONS`].
    factors: &'static [Lane<[i16; 2], 16>; 2],
}

/// A rotation of a lane with one that is always 0.
#[derive(Debug)]
#[repr(align(32))]
struct HalfRotation {
    /// The same as `factors`.
    times_16: [Factor; 2],
    /// What the lane is multiplied with for the two results, times 4096.
    factors: [i32; 2],
    from: Place,
    to: [Place; 2],
}

/// Rotations of different lanes, and the sums and differences after them, each
/// of the first lane given and the second.
#[derive(Debug, Default)]
struct Stage {
    half_rotations: Vec<HalfRotation>,
    rotations: Vec<Rotation>,
    /// Sums whose second lane is 0, which come before the others.
    copies: Vec<[Place; 2]>,
    sums: Vec<[Place; 2]>,
}

/// A transform of `1 << log2` values with its steps in order.
#[derive(Debug)]
struct Plan {
    kind: Kind,
    log2: u8,
    /// How many of the first values may be other than 0.
    count: usize,
    /// Which lane each value goes to.
    input: Vec<Place>,
    /// Empty for the transforms that don't rotate.
    stages: Vec<Stage>,
    /// Which lane has each result in the end.
    output: Vec<Place>,
    /// Lanes that no value goes to although a step reads them.
    zeros: Vec<Place>,
    /// Kept here so that the compiler takes it for any factors. It would take
    /// known ones apart, which costs more than the transform.
    adst4: &'static Adst4Factors,
    /// Which lanes are not 0 after the steps so far, and before which step all
    /// that has changed them is done. Step `2 * i` are the rotations of stage
    /// `i`, step `2 * i + 1` its sums.
    lanes: [Option<usize>; 64],
}

/// Where lane `i` begins.
fn place(i: usize) -> Place {
    16 * i as Place
}

impl Plan {
    /// For a transform where only the first `count` values may be other than 0.
    fn new(kind: Kind, log2: u8, count: usize) -> Plan {
        let in_order: Vec<Place> = (0..1 << log2).map(place).collect();
        let (input, output) = (in_order.clone(), in_order);
        let lanes = [None; 64];
        let (stages, zeros) = (Vec::new(), Vec::new());
        let count = count.min(1 << log2);
        let mut plan =
            Plan { kind, log2, count, input, stages, output, zeros, adst4: &ADST4, lanes };
        match (kind, log2) {
            (Kind::Dct, _) => plan.dct(count),
            (Kind::Adst, 3) => plan.adst8(count),
            (Kind::Adst, 4) => plan.adst16(count),
            _ => plan.zeros = plan.input[count..].to_vec(),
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
                    plans.extend([4, 8, 16, 32].map(|count| Plan::new(kind, log2, count)));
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
        let count = [4, 8, 16].iter().filter(|&&limit| count > limit).count();
        &plans[(kind * 5 + usize::from(log2) - 2) * 4 + count]
    }

    /// Clears the lanes that steps read and nothing has been put into.
    #[inline(always)]
    fn fill_zeros<V: Value, const W: usize>(&self, t: &mut Lanes<V>) {
        for &zero in &self.zeros {
            *lane_mut(t, zero) = [V::default(); W];
        }
    }

    /// Runs the transform, with sums no larger than `max` and no smaller than
    /// one below its negative.
    #[inline(always)]
    fn run<V: Value, const W: usize>(
        &self,
        t: &mut Lanes<V>,
        max: i32,
        pairs: &mut Pairs<W>,
    ) {
        self.fill_zeros::<V, W>(t);
        if self.stages.is_empty() {
            let lanes = t.as_chunks_mut::<16>().0;
            let four = lanes.first_chunk_mut().expect("there are 64");
            match self.kind {
                Kind::Wht(shift) => each_four::<_, W>(four, |v| wht(v, shift)),
                Kind::Adst => V::adst4::<W>(four, self.adst4),
                _ => {
                    for &place in &self.input {
                        let lane = lane_mut::<_, W>(t, place);
                        *lane = each(lane, |v| v.identity(self.log2));
                    }
                }
            }
            return;
        }
        for stage in &self.stages {
            for rotation in &stage.half_rotations {
                V::rotate_one::<W>(t, rotation);
            }
            V::rotate(t, &stage.rotations, pairs);
            for &[a, b] in &stage.copies {
                let lane = each(lane::<_, W>(t, a), |v| v.sum_and_difference(V::default(), max).0);
                *lane_mut(t, a) = lane;
                *lane_mut(t, b) = lane;
            }
            for &[a, b] in &stage.sums {
                let (first, second) = (lane::<_, W>(t, a), lane::<_, W>(t, b));
                let (mut sum, mut difference) = ([V::default(); W], [V::default(); W]);
                for l in 0..W {
                    (sum[l], difference[l]) = first[l].sum_and_difference(second[l], max);
                }
                *lane_mut(t, a) = sum;
                *lane_mut(t, b) = difference;
            }
        }
        if self.kind == Kind::Adst {
            for &[_, odd] in self.output.as_chunks::<2>().0 {
                let lane = lane_mut::<_, W>(t, odd);
                *lane = each(lane, V::negative);
            }
        }
    }

    /// The first `count` values are not 0.
    fn begin(&mut self, count: usize) {
        for &place in self.input.iter().take(count) {
            self.lanes[usize::from(place / 16)] = Some(0);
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
        let from = [place(a), place(b)];
        let to = if flip { [from[1], from[0]] } else { from };
        let is_zero = [a, b].map(|lane| self.lanes[lane].is_none());
        let Some(stage) = self.step(a, b, 0) else { return };
        let angle = angle & 255;
        debug_assert!(!angle.is_multiple_of(64));
        let (cos, sin) = (COS128[angle], COS128[(angle + 192) & 255]);
        let (from, factors) = match is_zero {
            [_, true] => (from[0], [cos, sin]),
            [true, _] => (from[1], [-sin, cos]),
            _ => {
                stage.rotations.push(Rotation { from, to, factors: &ROTATIONS[angle] });
                return;
            }
        };
        let times_16 = factors.map(Factor::new);
        stage.half_rotations.push(HalfRotation { times_16, factors, from, to });
    }

    /// `H( a, b, flip )`: sum and difference, kept inside `r` bits.
    fn h(&mut self, a: usize, b: usize, flip: bool) {
        let (a, b) = if flip { (b, a) } else { (a, b) };
        let is_zero = [a, b].map(|lane| self.lanes[lane].is_none());
        let lanes = [place(a), place(b)];
        let Some(stage) = self.step(a, b, 1) else { return };
        // A copy can't take the place of a sum that needs another one first.
        let is_first = !stage.sums.as_flattened().iter().any(|lane| lanes.contains(lane));
        if is_zero[1] && is_first {
            stage.copies.push(lanes);
            return;
        }
        stage.sums.push(lanes);
        let zeros = lanes.iter().zip(is_zero).filter(|(_, is_zero)| *is_zero);
        self.zeros.extend(zeros.map(|(lane, _)| lane));
    }

    /// The inverse DCT process (7.13.2.3) with its steps in order.
    fn dct(&mut self, count: usize) {
        let n = u32::from(self.log2);
        // The reverse of the reverse is where a value comes from, too.
        self.input = (0..1 << n).map(|i| place(brev(n, i))).collect();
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
            self.input[source] = place(i);
            let a = i >> 3 & 1;
            let b = (i >> 2 ^ i >> 3) & 1;
            let c = (i >> 1 ^ i >> 2) & 1;
            let d = (i ^ i >> 1) & 1;
            self.output[i] = place((d << 3 | c << 2 | b << 1 | a) >> (4 - n));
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

/// The lanes begin at multiples of their size, since the memory is slower
/// where one crosses the end of a cache line.
#[repr(C, align(64))]
struct Room<V> {
    t: Lanes<V>,
    pairs: [[i16; 2]; 128],
    /// `Residual` between the rows and the columns. First come 32 rows of the
    /// first 16 columns, then those of the next 16. A block less wide than that
    /// has rows of eight values.
    residual: [V; 2048],
}

impl<V: Value> Default for Room<V> {
    fn default() -> Self {
        let zero = V::default();
        Room { t: [zero; 1024], pairs: [[0; 2]; 128], residual: [zero; 2048] }
    }
}

/// The room for pairs as lanes of `W` values.
#[inline(always)]
fn pairs_of<const W: usize>(pairs: &mut [[i16; 2]; 128]) -> &mut Pairs<W> {
    pairs.as_chunks_mut().0.first_chunk_mut().expect("there is room for 16")
}

/// A transform block as its coefficients describe it.
#[derive(Debug, Clone, Copy)]
pub struct Shape {
    pub tx: usize,
    /// `PlaneTxType`.
    pub tx_type: u8,
    pub lossless: bool,
    pub bit_depth: u8,
    /// Every coefficient that isn't 0 is in this many first rows and columns.
    pub rows: usize,
    pub cols: usize,
    /// Only the very first coefficient isn't 0.
    pub only_dc: bool,
    /// The magnitudes of all coefficients together.
    pub sum: u32,
}

/// With coefficients that amount to no more than this, every value of the row
/// transforms fits 16 bits: none is more than twice the sum of what goes in, or
/// four times that for the identity.
const SMALL_SUM: u32 = 8000;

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
/// `coeffs` has one column of `Min( 32, h )` after the other, and is all 0
/// afterwards.
pub fn add_inverse<S: Sample>(
    coeffs: &mut [i32; 1024],
    shape: &Shape,
    residual: &mut Residual,
    out: &mut [S],
    stride: usize,
) {
    if shape.only_dc && shape.tx_type == DCT_DCT && !shape.lossless {
        let value = dc_only(coeffs[0], shape) as i16;
        coeffs[0] = 0;
        match shape.log2().0 {
            2 => avx2::run(AddSame::<S, 4> { value, shape, out, stride }),
            3 => avx2::run(AddSame::<S, 8> { value, shape, out, stride }),
            _ => avx2::run(AddSame::<S, 16> { value, shape, out, stride }),
        }
        return;
    }
    let Residual { narrow, wide } = residual;
    // Lossless blocks have no limit of 16 bits.
    if shape.bit_depth > 10 || shape.lossless {
        let Room { t, pairs, residual } = &mut **wide;
        rows(coeffs, shape, t, pairs, residual);
        columns(shape, wide, out, stride);
        return;
    }
    let Room { t, pairs, residual } = &mut **narrow;
    if shape.bit_depth > 8 && shape.sum > SMALL_SUM {
        rows(coeffs, shape, &mut wide.t, pairs, residual);
    } else {
        rows(coeffs, shape, t, pairs, residual);
    }
    columns(shape, narrow, out, stride);
}

/// Adds the same to every sample of a block, which is `W` samples wide, or a
/// multiple of 16 with `W` 16.
struct AddSame<'a, S, const W: usize> {
    value: i16,
    shape: &'a Shape,
    out: &'a mut [S],
    stride: usize,
}

impl<S: Sample, const W: usize> Kernel for AddSame<'_, S, W> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Self { value, shape, out, stride } = self;
        let (log2_w, log2_h) = shape.log2();
        let w = if W < 16 { W } else { 1 << log2_w };
        let depth = Depth::new(shape.bit_depth);
        for y in 0..1 << log2_h {
            for samples in out[y * stride..][..w].as_chunks_mut::<W>().0 {
                add(samples, &[value; W], depth);
            }
        }
    }
}

/// Adds a lane to a row of samples.
#[inline(always)]
fn add<S: Sample, const W: usize>(samples: &mut [S; W], lane: &Lane<i16, W>, depth: Depth<S>) {
    // What is added has no more than 14 bits, the samples have 12.
    let mut sums = [0; W];
    for l in 0..W {
        sums[l] = samples[l].to_i16().wrapping_add(lane[l]);
    }
    *samples = depth.clip_short(&sums);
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
    residual: &mut [R; 2048],
) {
    let kind = if shape.lossless { Kind::Wht(2) } else { kinds(shape.tx_type).1 };
    let plan = Plan::of(kind, shape.log2().0, shape.cols);
    match (shape.rows > 8, shape.log2().0 > 3) {
        (false, false) => {
            avx2::run(Rows::<V, R, 8, 8, 64> { plan, coeffs, shape, t, pairs, residual })
        }
        (false, true) => {
            avx2::run(Rows::<V, R, 8, 16, 128> { plan, coeffs, shape, t, pairs, residual })
        }
        (true, false) => {
            avx2::run(Rows::<V, R, 16, 8, 128> { plan, coeffs, shape, t, pairs, residual })
        }
        (true, true) => {
            avx2::run(Rows::<V, R, 16, 16, 256> { plan, coeffs, shape, t, pairs, residual })
        }
    }
}

/// See [`rows`]. Does `W` rows at once, and gives `COLUMNS` columns together,
/// which are `AREA` values.
struct Rows<'a, V, R, const W: usize, const COLUMNS: usize, const AREA: usize> {
    plan: &'static Plan,
    coeffs: &'a mut [i32; 1024],
    shape: &'a Shape,
    t: &'a mut [V; 1024],
    pairs: &'a mut [[i16; 2]; 128],
    residual: &'a mut [R; 2048],
}

impl<V: Value, R: Value, const W: usize, const COLUMNS: usize, const AREA: usize> Kernel
    for Rows<'_, V, R, W, COLUMNS, AREA>
{
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Self { plan, coeffs, shape, t, pairs, residual } = self;
        let pairs = pairs_of::<W>(pairs);
        let (log2_w, log2_h) = shape.log2();
        let coded_h = 1usize << log2_h.min(5);
        let shift = if shape.lossless { 0 } else { TRANSFORM_ROW_SHIFT[shape.tx] };
        let max = shape.column_max();
        let is_identity = plan.kind == Kind::Identity;
        let cols = &plan.input[..plan.count];
        let mut blocks = Turned([[R::default(); AREA]; 2]);
        for from in (0..shape.rows).step_by(W) {
            let mut column = from;
            for &place in cols {
                row_by_row();
                read_column::<V, W>(&mut coeffs[column..], coded_h, lane_mut(t, place));
                column += coded_h;
            }
            if log2_w.abs_diff(log2_h) == 1 {
                for &place in cols {
                    row_by_row();
                    let lane = lane_mut::<_, W>(t, place);
                    *lane = each(lane, V::times_cos_45);
                }
            }
            if is_identity {
                plan.fill_zeros::<V, W>(t);
            } else {
                plan.run(t, (1 << (shape.bit_depth + 7)) - 1, pairs);
            }
            for (part, places) in plan.output.chunks(COLUMNS).enumerate() {
                let [block, other] = &mut blocks.0;
                // A block of four columns leaves the others as they are.
                let lanes = block.as_chunks_mut::<W>().0.iter_mut().zip(places);
                if is_identity {
                    // The result of an identity can take more bits than the
                    // others until it is shifted.
                    for (out, &place) in lanes {
                        row_by_row();
                        *out = each(lane(t, place), |v| {
                            identity(v.wide(), log2_w).close_row(shift, max)
                        });
                    }
                } else {
                    for (out, &place) in lanes {
                        row_by_row();
                        *out = each(lane(t, place), |v| v.close_row(shift, max));
                    }
                }
                interleave(block, other);
                interleave(other, block);
                interleave(block, other);
                let at = (part * 32 + from) * COLUMNS;
                let out = residual[at..].first_chunk_mut().expect("there are 32 rows");
                if COLUMNS == 16 {
                    interleave(other, block);
                    *out = *block;
                } else {
                    *out = *other;
                }
            }
        }
    }
}

/// Room for turning rows into columns.
#[repr(align(64))]
struct Turned<R, const AREA: usize>([[R; AREA]; 2]);

/// Reads `W` coefficients of a column and leaves zeros in their place. A block
/// four samples high has only four.
#[inline(always)]
fn read_column<V: Value, const W: usize>(
    coeffs: &mut [i32],
    coded_h: usize,
    out: &mut Lane<V, W>,
) {
    if coded_h == 4 {
        let column = coeffs.first_chunk_mut::<4>().expect("the columns are inside");
        *out = [V::default(); W];
        for l in 0..4 {
            out[l] = V::from_wide(column[l]);
        }
        *column = [0; 4];
    } else {
        let column = coeffs.first_chunk_mut::<W>().expect("the columns are inside");
        *out = each(column, V::from_wide);
        *column = [0; W];
    }
}

/// The column transforms, and the addition to the prediction.
fn columns<V: Value, S: Sample>(
    shape: &Shape,
    room: &mut Room<V>,
    out: &mut [S],
    stride: usize,
) {
    let (kind, _, flip_ud, flip_lr) = kinds(shape.tx_type);
    let kind = if shape.lossless { Kind::Wht(0) } else { kind };
    let (log2_w, log2_h) = shape.log2();
    let (plan, flip) = (Plan::of(kind, log2_h, shape.rows), (flip_ud, flip_lr));
    if log2_w > 3 {
        avx2::run(Columns::<V, S, 16> { plan, flip, shape, room, out, stride });
    } else {
        avx2::run(Columns::<V, S, 8> { plan, flip, shape, room, out, stride });
    }
}

/// See [`columns`]. Does `W` columns at once.
struct Columns<'a, V, S, const W: usize> {
    plan: &'static Plan,
    /// Whether the result is upside down, and left to right.
    flip: (bool, bool),
    shape: &'a Shape,
    room: &'a mut Room<V>,
    out: &'a mut [S],
    stride: usize,
}

impl<V: Value, S: Sample, const W: usize> Kernel for Columns<'_, V, S, W> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Self { plan, flip: (flip_ud, flip_lr), shape, room, out, stride } = self;
        let Room { t, pairs, residual } = room;
        let pairs = pairs_of::<W>(pairs);
        let w = 1usize << shape.log2().0;
        // Blocks of four columns use half of each lane.
        let count = w.min(W);
        let shift = if shape.lossless { 0 } else { 4 };
        let depth = Depth::new(shape.bit_depth);
        let mut places = [0; 64];
        let places = &mut places[..plan.output.len()];
        places.copy_from_slice(&plan.output);
        if flip_ud {
            places.reverse();
        }
        for (from, residual) in (0..w).step_by(W).zip(residual.as_chunks::<W>().0.chunks(32)) {
            for (&place, row) in plan.input[..plan.count].iter().zip(residual) {
                row_by_row();
                *lane_mut(t, place) = *row;
            }
            plan.run(t, shape.column_max(), pairs);
            let x = if flip_lr { w - count - from } else { from };
            if count == 4 {
                add_rows::<V, S, 4>(t, places, flip_lr, shift, &mut out[x..], stride, depth);
            } else {
                add_rows::<V, S, W>(t, places, flip_lr, shift, &mut out[x..], stride, depth);
            }
        }
    }
}

/// Adds the first `COUNT` values of the lanes at `places` to rows of samples.
#[inline(always)]
fn add_rows<V: Value, S: Sample, const COUNT: usize>(
    t: &Lanes<V>,
    places: &[Place],
    is_reversed: bool,
    shift: u32,
    out: &mut [S],
    stride: usize,
    depth: Depth<S>,
) {
    for (&place, row) in places.iter().zip(lines_mut::<S, COUNT>(out, stride)) {
        row_by_row();
        let mut lane = each(lane::<_, COUNT>(t, place), |v| v.close_column(shift));
        if is_reversed {
            lane.reverse();
        }
        add(row, &lane, depth);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::{PI, SQRT_2};

    /// Runs one transform with sums kept inside `bits` bits.
    fn transform<V: Value>(kind: Kind, log2: u8, t: &mut [Lane<V, 8>; 64], bits: u32) {
        run(&Plan::new(kind, log2, 64), t, (1 << (bits - 1)) - 1);
    }

    /// The same with a plan. What that takes for 0 is something else before.
    fn run<V: Value>(plan: &Plan, t: &mut [Lane<V, 8>; 64], max: i32) {
        let mut lanes = [V::from_wide(9999); 1024];
        for (&place, t) in plan.input[..plan.count].iter().zip(&*t) {
            *lane_mut(&mut lanes, place) = *t;
        }
        plan.run(&mut lanes, max, &mut [[[0; 2]; 8]; 8]);
        for (&place, t) in plan.output.iter().zip(t) {
            *t = *lane(&lanes, place);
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

    /// The coefficients of a block in the order that `add_inverse` takes.
    fn by_columns(coeffs: &[i32; 1024], shape: &Shape) -> [i32; 1024] {
        let (log2_w, log2_h) = shape.log2();
        let (w, h) = (1usize << log2_w.min(5), 1usize << log2_h.min(5));
        let mut out = [0; 1024];
        for (at, out) in out[..w * h].iter_mut().enumerate() {
            *out = coeffs[at % h * w + at / h];
        }
        out
    }

    /// Runs both on the same coefficients and compares.
    fn check(coeffs: &[i32; 1024], shape: Shape) {
        let (w, h) = (1usize << TX_WIDTH_LOG2[shape.tx], 1usize << TX_HEIGHT_LOG2[shape.tx]);
        let coded_w = w.min(32);
        let last = coeffs.iter().rposition(|&c| c != 0).unwrap_or(0);
        let in_use = |i: &usize| coeffs[*i] != 0;
        let cols = (0..1024).filter(in_use).map(|i| i % coded_w + 1).max().unwrap_or(1);
        let sum = coeffs.iter().map(|c| c.unsigned_abs()).sum();
        let shape =
            Shape { rows: last / coded_w + 1, cols, only_dc: last == 0, sum, ..shape };
        let middle = 1 << (shape.bit_depth - 1);
        let expected = direct(coeffs, &shape, middle);
        // Small sums take lanes of 16 bits, which the others must agree with.
        for shape in [shape, Shape { sum: u32::MAX, ..shape }] {
            // Not every place of the residual is written, so it starts dirty.
            let mut residual = Residual::default();
            residual.narrow.residual.fill(-7777);
            residual.narrow.t.fill(-7777);
            residual.wide.residual.fill(77777);
            residual.wide.t.fill(77777);
            let mut coeffs = by_columns(coeffs, &shape);
            let stride = w + 5;
            let mut out = vec![middle as u16; stride * h];
            add_inverse(&mut coeffs, &shape, &mut residual, &mut out, stride);
            for (row, expected) in out.chunks(stride).zip(expected.chunks(w)) {
                assert_eq!(&row[..w], expected, "{shape:?}");
                assert!(row[w..].iter().all(|&s| i32::from(s) == middle));
            }
            assert!(coeffs.iter().all(|&c| c == 0));
        }
    }

    const EMPTY: Shape = Shape {
        tx: TX_4X4,
        tx_type: DCT_DCT,
        lossless: false,
        bit_depth: 8,
        rows: 0,
        cols: 0,
        only_dc: false,
        sum: 0,
    };

    #[test]
    fn small_coefficients_stay_inside_16_bits() {
        // Every value on the way is a sum of the inputs times some factors. If
        // none goes beyond twice an input that is alone, none goes beyond twice
        // the sum of several. A rotation of two such values adds half of that.
        let input = SMALL_SUM as i32;
        // The identity of 32 values.
        assert!(4 * input <= i32::from(i16::MAX));
        let sizes = [(Kind::Dct, 2), (Kind::Dct, 3), (Kind::Dct, 4), (Kind::Dct, 5)];
        let sizes = sizes.into_iter().chain([(Kind::Dct, 6), (Kind::Adst, 2)]);
        for (kind, log2) in sizes.chain([(Kind::Adst, 3), (Kind::Adst, 4)]) {
            for at in 0..1 << log2 {
                let mut t = [[0; 8]; 64];
                t[at][0] = input;
                let mut limited = t;
                transform(kind, log2, &mut t, 30);
                run(&Plan::new(kind, log2, 64), &mut limited, 2 * input);
                assert_eq!(t[..1 << log2], limited[..1 << log2], "{kind:?} {log2}: {at}");
                assert!(t.iter().all(|t| t[0].abs() <= 2 * input));
            }
        }
    }

    #[test]
    fn plans_for_a_few_values_give_the_same() {
        for (kind, log2) in (2..7).map(|log2| (Kind::Dct, log2)).chain([
            (Kind::Adst, 2),
            (Kind::Adst, 3),
            (Kind::Adst, 4),
            (Kind::Identity, 3),
            (Kind::Identity, 5),
        ]) {
            for count in [1usize, 4, 8, 16, 32] {
                let count = count.min(1 << log2);
                let input: Vec<i32> = (0..count as i32).map(|i| 7000 - 437 * i).collect();
                let (mut all, mut few, mut narrow) =
                    ([[0; 8]; 64], [[0; 8]; 64], [[0i16; 8]; 64]);
                for (i, &v) in input.iter().enumerate() {
                    (all[i], few[i], narrow[i]) = ([v; 8], [v; 8], [v as i16; 8]);
                }
                transform(kind, log2, &mut all, 16);
                let plan = Plan::of(kind, log2, count);
                assert!(plan.count >= count);
                run(plan, &mut few, 32767);
                run(plan, &mut narrow, 32767);
                let size = 1 << log2;
                assert_eq!(few[..size], all[..size], "{kind:?} {log2}: {count}");
                for (narrow, all) in narrow[..size].iter().zip(&all) {
                    assert_eq!(narrow.map(i32::from), all.map(|v| v.min(32767)));
                }
            }
        }
    }

    #[test]
    fn blocks_match_the_direct_process() {
        for bit_depth in [8, 10, 12] {
            let shape = Shape { bit_depth, ..EMPTY };
            for tx in 0..TX_SIZES_ALL {
                let set = TxSet::of(tx, true, false);
                for tx_type in (0..16).filter(|&t| t == DCT_DCT || set.has(t)) {
                    let shape = Shape { tx, tx_type, ..shape };
                    let coded = 1usize
                        << (TX_WIDTH_LOG2[tx].min(5) + TX_HEIGHT_LOG2[tx].min(5));
                    // Only the first coefficient, then only one other. The last
                    // one has more than 16 bits in samples of more than 8.
                    for (at, value) in [
                        (0, 1234),
                        (0, -77),
                        (1, 900),
                        (coded / 3, -1500),
                        (coded - 1, 3000),
                        (coded / 5, 10_000),
                    ] {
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
            let shape = Shape { lossless: true, ..shape };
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
            let factors = &ROTATIONS[angle];
            let rotations = [
                Rotation { from: [0, 16], to: [16, 0], factors },
                Rotation { from: [32, 48], to: [32, 48], factors },
            ];
            let (mut a, mut b) = ([0; 1024], [0; 1024]);
            for (i, (wide, narrow)) in wide.iter().zip(&narrow).enumerate() {
                *lane_mut(&mut a, place(i)) = *wide;
                *lane_mut(&mut b, place(i)) = *narrow;
            }
            let (mut c, mut d) = (a, b);
            let mut pairs = [[[0; 2]; 8]; 8];
            i32::rotate(&mut a, &rotations, &mut pairs);
            i16::rotate(&mut b, &rotations, &mut pairs);
            same(a.as_chunks().0, b.as_chunks().0);
            // No transform rotates by a multiple of 90 degrees, where -32768
            // could become 32768.
            if angle.is_multiple_of(64) {
                continue;
            }
            let factors = [COS128[angle], COS128[(angle + 192) & 255]];
            let times_16 = factors.map(Factor::new);
            let rotation = HalfRotation { times_16, factors, from: 16, to: [0, 16] };
            i32::rotate_one::<8>(&mut c, &rotation);
            i16::rotate_one::<8>(&mut d, &rotation);
            same(c.as_chunks().0, d.as_chunks().0);
        }
        for l in 0..8 {
            let (a, b) = wide[0][l].sum_and_difference(wide[1][l], MAX);
            let (c, d) = narrow[0][l].sum_and_difference(narrow[1][l], MAX);
            assert_eq!([a, b], [c, d].map(i32::from));
        }
        let (mut a, mut b) = ([[0; 16]; 4], [[0; 16]; 4]);
        for (i, (wide, narrow)) in wide.iter().zip(&narrow).enumerate() {
            a[i][..8].copy_from_slice(wide);
            b[i][..8].copy_from_slice(narrow);
        }
        i32::adst4::<8>(&mut a, &ADST4);
        i16::adst4::<8>(&mut b, &ADST4);
        same(a.as_flattened().as_chunks().0, b.as_flattened().as_chunks().0);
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
        let shape = Shape { bit_depth: 10, rows: 3, cols: 1, sum: 235928, ..EMPTY };
        check(&coeffs, shape);
        coeffs = by_columns(&coeffs, &shape);
        let mut out = [500u16; 16];
        add_inverse(&mut coeffs, &shape, &mut Residual::default(), &mut out, 4);
        assert_eq!(out.as_chunks::<4>().0, [[500; 4], [1023; 4], [1023; 4], [500; 4]]);
        // The short way for a lone DC: 92681 becomes 32767, then 23170.
        let shape = Shape { tx_type: DCT_DCT, rows: 1, only_dc: true, ..shape };
        assert_eq!(dc_only((1 << 17) - 1, &shape), 1448);
    }
}
