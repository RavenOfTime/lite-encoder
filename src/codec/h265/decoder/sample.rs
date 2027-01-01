//! The types that samples are kept in.
//!
//! Nearly all video has 4:2:0 chroma. `u8` is for such pictures of 8 bits, and
//! `u16` for those of 9 and 10. [`Wide`] and [`Full`] are numbers of 16 bits
//! too, but stand for pictures of the format range extensions (A.3.5): other
//! chroma, and coding tools that the other profiles have not. `Wide` goes up to
//! 10 bits a sample, and `Full` further than 16-bit arithmetic does.
//!
//! The decoder is written once, for any [`Sample`], and compiled for all four.
//! So 8-bit pictures take half the memory and get twice the samples into a
//! vector instruction, and nothing in an inner loop asks which kind it has.
//! What the types do differently, for speed or because one has no room to
//! spare, is in the trait. Whatever only the range extensions have is behind
//! [`Sample::COMMON`], which is settled when the code is compiled: the common
//! pictures pay nothing for it. How many bits there are goes with the samples
//! as a [`Depth`], which is a constant for `u8`.

use std::fmt::Debug;
use std::marker::PhantomData;

use super::transform::{self, Transform};

/// The most bits a sample may have (7.4.3.2.1).
pub const MAX_BIT_DEPTH: u32 = 16;

/// The most bits a sample of any type but [`Full`] may have. Up to here the
/// interpolation filters keep within 16 bits.
pub const MAX_SHORT_DEPTH: u32 = 10;

/// A transform coefficient or a residual sample.
pub trait Coefficient: Copy + Default + Debug + Send + Sync + 'static {
    /// `value`, or the nearest number the type has.
    fn nearest(value: i32) -> Self;
    /// `value` clipped to `CoeffMin` and `CoeffMax` (7-27 to 7-30). `most` is
    /// the latter, which 16 bits always have.
    fn clipped(value: i64, most: i32) -> Self;
    fn to_i32(self) -> i32;

    /// [`residual`](transform::residual) for the type. The block is that of
    /// samples with `bit_depth`, and `range` is `log2TransformRange` if there
    /// is `extended_precision_processing_flag`, which only `i32` is for.
    fn residual(
        transform: Transform,
        log2_size: u32,
        block: &mut [Self],
        extent: (usize, usize),
        bit_depth: u32,
        range: Option<u32>,
    );
}

impl Coefficient for i16 {
    #[inline(always)]
    fn nearest(value: i32) -> i16 {
        value.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
    }
    #[inline(always)]
    fn clipped(value: i64, _most: i32) -> i16 {
        value.clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16
    }
    #[inline(always)]
    fn to_i32(self) -> i32 {
        i32::from(self)
    }
    fn residual(
        transform: Transform,
        log2_size: u32,
        block: &mut [i16],
        (columns, rows): (usize, usize),
        bit_depth: u32,
        _range: Option<u32>,
    ) {
        transform::residual(transform, log2_size, block, columns, rows, bit_depth);
    }
}

impl Coefficient for i32 {
    #[inline(always)]
    fn nearest(value: i32) -> i32 {
        value
    }
    #[inline(always)]
    fn clipped(value: i64, most: i32) -> i32 {
        value.clamp(-i64::from(most) - 1, i64::from(most)) as i32
    }
    #[inline(always)]
    fn to_i32(self) -> i32 {
        self
    }
    fn residual(
        transform: Transform,
        log2_size: u32,
        block: &mut [i32],
        extent: (usize, usize),
        bit_depth: u32,
        range: Option<u32>,
    ) {
        // `bdShift` (8-295).
        let bd_shift = (20 - bit_depth).max(if range.is_some() { 11 } else { 0 });
        transform::long::residual(transform, log2_size, block, extent, bd_shift, range.unwrap_or(15));
    }
}

/// The interpolation filters of 8.5.3.3.3, as [`Sample::filtered`] uses them:
/// 64 times a weighted mean of neighbouring samples.
pub trait Filter: Copy {
    const TAPS: usize;

    /// The filter over `W` places at once: `s[k][i]` is the sample under
    /// coefficient `k` at place `i`. Entries from `TAPS` on are not used.
    ///
    /// The result comes as an array of its own, not through a reference.
    /// Then the compiler sees that writing it changes no sample, and makes
    /// vector instructions of the loops.
    fn sum<const W: usize>(self, s: [&[i16; W]; 8]) -> [i16; W];
}

/// The two parts of a number that would need more than 16 bits in a filter:
/// `(high << shift) + low`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Part {
    High,
    Low,
}

pub trait Sample: Copy + Default + Ord + Debug + Send + Sync + 'static {
    /// Whether pictures are 4:2:0 and use none of the range extensions' tools.
    const COMMON: bool;
    /// Whether 16-bit arithmetic is too short, so that the functions in the
    /// modules called `long` have to do the work.
    const LONG: bool = false;
    /// What holds coefficients and residual samples.
    type Coefficient: Coefficient;

    /// The bits of samples that are said to have `bits`.
    fn depth(bits: u32) -> u32;

    /// The low bits of `value`.
    fn from_i16(value: i16) -> Self;
    fn from_u16(value: u16) -> Self;
    fn to_i16(self) -> i16;
    fn to_u16(self) -> u16;

    /// All ones where `condition` holds, for choosing without a branch.
    fn mask(condition: bool) -> Self;
    fn and(self, other: Self) -> Self;
    fn or(self, other: Self) -> Self;
    /// Adding and subtracting that go round at the ends of the type.
    fn plus(self, other: Self) -> Self;
    fn minus(self, other: Self) -> Self;
    fn shifted_down(self, by: u32) -> Self;

    /// Adds `up` and takes away `down`, one of which is 0, and clips the result
    /// to samples of `depth`.
    fn moved(self, up: Self, down: Self, depth: Depth<Self>) -> Self;

    /// The same samples from the other end.
    fn reversed(samples: &[Self; 8]) -> [Self; 8];

    /// Puts samples where the interpolation filters read them, in two parts
    /// split at `shift1` of 8.5.3.3.3. For 8 bits that is 0, all of a sample is
    /// in `high`, and `low` stays as it is.
    fn split<const W: usize>(samples: &[Self; W], shift1: u32, high: &mut [i16; W], low: &mut [i16; W]);

    /// `sum >> shift1` for the sums of `filter` over samples from
    /// [`Self::split`]. `part` gives the ones under each coefficient.
    fn filtered<'a, F: Filter, const W: usize>(
        filter: F,
        part: impl Fn(Part) -> [&'a [i16; W]; 8],
        shift1: u32,
    ) -> [i16; W];
}

impl Sample for u8 {
    const COMMON: bool = true;
    type Coefficient = i16;

    #[inline(always)]
    fn depth(_bits: u32) -> u32 {
        8
    }
    #[inline(always)]
    fn from_i16(value: i16) -> u8 {
        value as u8
    }
    #[inline(always)]
    fn from_u16(value: u16) -> u8 {
        value as u8
    }
    #[inline(always)]
    fn to_i16(self) -> i16 {
        i16::from(self)
    }
    #[inline(always)]
    fn to_u16(self) -> u16 {
        u16::from(self)
    }
    #[inline(always)]
    fn mask(condition: bool) -> u8 {
        u8::from(condition).wrapping_neg()
    }
    #[inline(always)]
    fn and(self, other: u8) -> u8 {
        self & other
    }
    #[inline(always)]
    fn or(self, other: u8) -> u8 {
        self | other
    }
    #[inline(always)]
    fn plus(self, other: u8) -> u8 {
        self.wrapping_add(other)
    }
    #[inline(always)]
    fn minus(self, other: u8) -> u8 {
        self.wrapping_sub(other)
    }
    #[inline(always)]
    fn shifted_down(self, by: u32) -> u8 {
        self >> by
    }
    #[inline(always)]
    fn moved(self, up: u8, down: u8, _depth: Depth<u8>) -> u8 {
        // The type has no room above the largest sample.
        self.saturating_add(up).saturating_sub(down)
    }
    #[inline(always)]
    fn reversed(samples: &[u8; 8]) -> [u8; 8] {
        // Eight samples are one number, turned round when it is read from the
        // other end.
        u64::from_be_bytes(*samples).to_le_bytes()
    }
    #[inline(always)]
    fn split<const W: usize>(samples: &[u8; W], _shift1: u32, high: &mut [i16; W], _low: &mut [i16; W]) {
        let mut wide = [0; W];
        for (wide, &sample) in wide.iter_mut().zip(samples) {
            *wide = i16::from(sample);
        }
        *high = wide;
    }
    #[inline(always)]
    fn filtered<'a, F: Filter, const W: usize>(
        filter: F,
        part: impl Fn(Part) -> [&'a [i16; W]; 8],
        _shift1: u32,
    ) -> [i16; W] {
        filter.sum(part(Part::High))
    }
}

impl Sample for u16 {
    const COMMON: bool = true;
    type Coefficient = i16;

    #[inline(always)]
    fn depth(bits: u32) -> u32 {
        bits
    }
    #[inline(always)]
    fn from_i16(value: i16) -> u16 {
        value as u16
    }
    #[inline(always)]
    fn from_u16(value: u16) -> u16 {
        value
    }
    #[inline(always)]
    fn to_i16(self) -> i16 {
        self as i16
    }
    #[inline(always)]
    fn to_u16(self) -> u16 {
        self
    }
    #[inline(always)]
    fn mask(condition: bool) -> u16 {
        u16::from(condition).wrapping_neg()
    }
    #[inline(always)]
    fn and(self, other: u16) -> u16 {
        self & other
    }
    #[inline(always)]
    fn or(self, other: u16) -> u16 {
        self | other
    }
    #[inline(always)]
    fn plus(self, other: u16) -> u16 {
        self.wrapping_add(other)
    }
    #[inline(always)]
    fn minus(self, other: u16) -> u16 {
        self.wrapping_sub(other)
    }
    #[inline(always)]
    fn shifted_down(self, by: u32) -> u16 {
        self >> by
    }
    #[inline(always)]
    fn moved(self, up: u16, down: u16, depth: Depth<u16>) -> u16 {
        // Offsets have 7 bits, so 16 are enough.
        depth.clip(self.to_i16() + up.to_i16() - down.to_i16())
    }
    #[inline(always)]
    fn reversed(samples: &[u16; 8]) -> [u16; 8] {
        let mut out = *samples;
        out.reverse();
        out
    }
    #[inline(always)]
    fn split<const W: usize>(samples: &[u16; W], shift1: u32, high: &mut [i16; W], low: &mut [i16; W]) {
        let below = (1 << shift1) - 1;
        let (mut highs, mut lows) = ([0; W], [0; W]);
        for (i, &sample) in samples.iter().enumerate() {
            highs[i] = (sample >> shift1) as i16;
            lows[i] = (sample & below) as i16;
        }
        (*high, *low) = (highs, lows);
    }
    /// `sum(c * s) >> shift1` is exactly
    /// `sum(c * high) + (sum(c * low) >> shift1)`. `high` has 8 bits, which is
    /// what the filters are made for.
    #[inline(always)]
    fn filtered<'a, F: Filter, const W: usize>(
        filter: F,
        part: impl Fn(Part) -> [&'a [i16; W]; 8],
        shift1: u32,
    ) -> [i16; W] {
        let mut sums = filter.sum(part(Part::High));
        let lows = filter.sum(part(Part::Low));
        for (sum, low) in sums.iter_mut().zip(lows) {
            *sum += low >> shift1;
        }
        sums
    }
}

/// A sample of a picture that has other chroma than 4:2:0 or uses tools of the
/// range extensions, and has 8 to 10 bits.
#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct Wide(pub u16);

/// A sample of a picture with more than 10 bits, up to 16, or with
/// `extended_precision_processing_flag`.
#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct Full(pub u16);

/// Everything in [`Sample`] that a type around `u16` does as `u16` itself.
macro_rules! as_u16 {
    ($type:ident) => {
        #[inline(always)]
        fn depth(bits: u32) -> u32 {
            bits
        }
        #[inline(always)]
        fn from_i16(value: i16) -> Self {
            $type(value as u16)
        }
        #[inline(always)]
        fn from_u16(value: u16) -> Self {
            $type(value)
        }
        #[inline(always)]
        fn to_i16(self) -> i16 {
            self.0 as i16
        }
        #[inline(always)]
        fn to_u16(self) -> u16 {
            self.0
        }
        #[inline(always)]
        fn mask(condition: bool) -> Self {
            $type(u16::mask(condition))
        }
        #[inline(always)]
        fn and(self, other: Self) -> Self {
            $type(self.0 & other.0)
        }
        #[inline(always)]
        fn or(self, other: Self) -> Self {
            $type(self.0 | other.0)
        }
        #[inline(always)]
        fn plus(self, other: Self) -> Self {
            $type(self.0.wrapping_add(other.0))
        }
        #[inline(always)]
        fn minus(self, other: Self) -> Self {
            $type(self.0.wrapping_sub(other.0))
        }
        #[inline(always)]
        fn shifted_down(self, by: u32) -> Self {
            $type(self.0 >> by)
        }
        #[inline(always)]
        fn reversed(samples: &[Self; 8]) -> [Self; 8] {
            let mut out = *samples;
            out.reverse();
            out
        }
        #[inline(always)]
        fn split<const W: usize>(samples: &[Self; W], shift1: u32, high: &mut [i16; W], low: &mut [i16; W]) {
            u16::split(&samples.map(|sample| sample.0), shift1, high, low);
        }
        #[inline(always)]
        fn filtered<'a, F: Filter, const W: usize>(
            filter: F,
            part: impl Fn(Part) -> [&'a [i16; W]; 8],
            shift1: u32,
        ) -> [i16; W] {
            u16::filtered(filter, part, shift1)
        }
    };
}

impl Sample for Wide {
    const COMMON: bool = false;
    type Coefficient = i16;

    as_u16!(Wide);

    #[inline(always)]
    fn moved(self, up: Wide, down: Wide, depth: Depth<Wide>) -> Wide {
        // Offsets have 5 bits and samples 10, so 16 are enough.
        depth.clip(self.to_i16() + up.to_i16() - down.to_i16())
    }
}

impl Sample for Full {
    const COMMON: bool = false;
    const LONG: bool = true;
    type Coefficient = i32;

    as_u16!(Full);

    #[inline(always)]
    fn moved(self, up: Full, down: Full, depth: Depth<Full>) -> Full {
        depth.clip_long(i32::from(self.0) + i32::from(up.0) - i32::from(down.0))
    }
}

/// `BitDepthY` or `BitDepthC`, of samples kept as `S`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Depth<S> {
    bits: u32,
    samples: PhantomData<S>,
}

impl<S> Default for Depth<S> {
    fn default() -> Self {
        Depth { bits: 8, samples: PhantomData }
    }
}

impl<S: Sample> Depth<S> {
    /// `bits` is 8 to [`MAX_SHORT_DEPTH`], only 8 for `u8`, and up to
    /// [`MAX_BIT_DEPTH`] for [`Full`].
    pub fn new(bits: u32) -> Depth<S> {
        let most = if S::LONG { MAX_BIT_DEPTH } else { MAX_SHORT_DEPTH };
        debug_assert!((8..=most).contains(&bits) && S::depth(bits) == bits);
        Depth { bits, samples: PhantomData }
    }

    #[inline(always)]
    pub fn bits(self) -> u32 {
        S::depth(self.bits)
    }

    /// The largest sample, for all types but [`Full`].
    #[inline(always)]
    pub fn max(self) -> i16 {
        ((1 << self.bits()) - 1) as i16
    }

    /// `1 << (BitDepth - 1)`, for samples that are missing (8.3.3.2, 8.4.4.2.2).
    #[inline(always)]
    pub fn middle(self) -> S {
        S::from_u16(1 << (self.bits() - 1))
    }

    /// `Clip1Y` or `Clip1C`.
    #[inline(always)]
    pub fn clip(self, value: i16) -> S {
        S::from_i16(value.clamp(0, self.max()))
    }

    /// The same for any number of bits.
    #[inline(always)]
    pub fn clip_long(self, value: i32) -> S {
        S::from_u16(value.clamp(0, (1 << self.bits()) - 1) as u16)
    }
}
