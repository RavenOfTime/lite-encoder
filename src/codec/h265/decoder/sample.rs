//! The types that samples are kept in: `u8` for pictures of 8 bits, `u16` for
//! those of 9 and 10.
//!
//! The decoder is written once, for any [`Sample`], and compiled for both. So
//! 8-bit pictures take half the memory and get twice the samples into a vector
//! instruction, and nothing in an inner loop asks which kind it has. What the
//! two do differently, for speed or because one type has no room to spare, is
//! in the trait. How many bits there are goes with the samples as a [`Depth`],
//! which is a constant for `u8`.

use std::fmt::Debug;
use std::marker::PhantomData;

/// The most bits a sample may have. Up to here the interpolation filters keep
/// within 16 bits, and nothing past 10 bits is in the Main 10 profile (A.3.3).
pub const MAX_BIT_DEPTH: u32 = 10;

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
    /// `bits` is 8 to [`MAX_BIT_DEPTH`], and only 8 for `u8`.
    pub fn new(bits: u32) -> Depth<S> {
        debug_assert!((8..=MAX_BIT_DEPTH).contains(&bits) && S::depth(bits) == bits);
        Depth { bits, samples: PhantomData }
    }

    #[inline(always)]
    pub fn bits(self) -> u32 {
        S::depth(self.bits)
    }

    /// The largest sample.
    #[inline(always)]
    pub fn max(self) -> i16 {
        ((1 << self.bits()) - 1) as i16
    }

    /// `1 << (BitDepth - 1)`, for samples that are missing (8.3.3.2, 8.4.4.2.2).
    #[inline(always)]
    pub fn middle(self) -> S {
        S::from_i16(1 << (self.bits() - 1))
    }

    /// `Clip1Y` or `Clip1C`.
    #[inline(always)]
    pub fn clip(self, value: i16) -> S {
        S::from_i16(value.clamp(0, self.max()))
    }
}
