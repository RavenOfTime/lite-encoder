//! The types that samples are kept in: `u8` for pictures of 8 bits, `u16` for
//! those of 10 and 12.
//!
//! What works with samples is written once, for any [`Sample`], and compiled
//! for both. So 8-bit pictures take half the memory, and nothing in an inner
//! loop asks which kind it has. Which type it is follows from the sequence
//! header and is decided once for each picture, in [`super::job::Factory`]. How
//! many bits there are goes with the samples as a [`Depth`], which is a constant
//! for `u8`.
//!
//! What is computed from samples is kept in 16 bits or more for both. Kernels
//! make samples wider as they load them and take the bits off at the end.

use std::fmt::Debug;
use std::hint::black_box;
use std::marker::PhantomData;

pub trait Sample: Copy + Default + Ord + Debug + Send + Sync + 'static {
    /// Whether samples have 8 bits, for which some kernels are simpler.
    const IS_SMALL: bool;

    /// The bits of samples that are said to have `bits`.
    fn depth(bits: u8) -> u8;

    /// The low bits of `value`.
    fn from_u16(value: u16) -> Self;
    fn to_u16(self) -> u16;

    /// The nearest sample to `value` of those from 0 to `max`, which is the
    /// largest one.
    fn nearest(value: i16, max: i16) -> Self;

    /// `self + other`, of which the bits above those of the type are lost.
    fn plus(self, other: Self) -> Self;
    /// The same, or the largest number of the type if it would be more.
    fn plus_at_most(self, other: Self) -> Self;
    /// `self - other`, or 0 if `other` is larger.
    fn minus(self, other: Self) -> Self;
    /// `self >> bits`, for fewer bits than the type has.
    fn shifted(self, bits: u32) -> Self;
    /// `(self + other + 1) >> 1`.
    fn mean(self, other: Self) -> Self;

    /// The samples if they are bytes, for kernels that are only for these.
    fn bytes(samples: &[Self]) -> &[u8];
    /// The nearest samples to values for the even and for the odd columns, in
    /// order.
    fn joined(even: &[i16; 16], odd: &[i16; 16], max: i16) -> [Self; 32];

    /// No sample has more than 12 bits.
    #[inline(always)]
    fn to_i16(self) -> i16 {
        self.to_u16() as i16
    }

    #[inline(always)]
    fn to_u32(self) -> u32 {
        u32::from(self.to_u16())
    }

    #[inline(always)]
    fn to_i32(self) -> i32 {
        i32::from(self.to_u16())
    }
}

impl Sample for u8 {
    const IS_SMALL: bool = true;

    #[inline(always)]
    fn depth(_: u8) -> u8 {
        8
    }

    #[inline(always)]
    fn from_u16(value: u16) -> u8 {
        value as u8
    }

    #[inline(always)]
    fn to_u16(self) -> u16 {
        u16::from(self)
    }

    /// There is an instruction for this, if the limits are constants.
    #[inline(always)]
    fn nearest(value: i16, _: i16) -> u8 {
        value.clamp(0, 255) as u8
    }

    #[inline(always)]
    fn plus(self, other: u8) -> u8 {
        self.wrapping_add(other)
    }

    #[inline(always)]
    fn plus_at_most(self, other: u8) -> u8 {
        self.saturating_add(other)
    }

    #[inline(always)]
    fn minus(self, other: u8) -> u8 {
        self.saturating_sub(other)
    }

    #[inline(always)]
    fn shifted(self, bits: u32) -> u8 {
        self >> (bits & 7)
    }

    #[inline(always)]
    fn mean(self, other: u8) -> u8 {
        ((u16::from(self) + u16::from(other) + 1) >> 1) as u8
    }

    #[inline(always)]
    fn bytes(samples: &[u8]) -> &[u8] {
        samples
    }

    /// Two samples at a time in one value of 16 bits. The compiler moves single
    /// bytes one by one.
    #[inline(always)]
    fn joined(even: &[i16; 16], odd: &[i16; 16], _: i16) -> [u8; 32] {
        let mut samples = [0; 32];
        for (i, pair) in samples.as_chunks_mut().0.iter_mut().enumerate() {
            *pair = (even[i].clamp(0, 255) | odd[i].clamp(0, 255) << 8).to_le_bytes();
        }
        samples
    }
}

impl Sample for u16 {
    const IS_SMALL: bool = false;

    #[inline(always)]
    fn depth(bits: u8) -> u8 {
        bits
    }

    #[inline(always)]
    fn from_u16(value: u16) -> u16 {
        value
    }

    #[inline(always)]
    fn to_u16(self) -> u16 {
        self
    }

    #[inline(always)]
    fn nearest(value: i16, max: i16) -> u16 {
        value.max(0).min(max) as u16
    }

    #[inline(always)]
    fn plus(self, other: u16) -> u16 {
        self.wrapping_add(other)
    }

    #[inline(always)]
    fn plus_at_most(self, other: u16) -> u16 {
        self.saturating_add(other)
    }

    #[inline(always)]
    fn minus(self, other: u16) -> u16 {
        self.saturating_sub(other)
    }

    #[inline(always)]
    fn shifted(self, bits: u32) -> u16 {
        self >> (bits & 15)
    }

    #[inline(always)]
    fn mean(self, other: u16) -> u16 {
        ((u32::from(self) + u32::from(other) + 1) >> 1) as u16
    }

    #[inline(always)]
    fn bytes(_: &[u16]) -> &[u8] {
        &[]
    }

    #[inline(always)]
    fn joined(even: &[i16; 16], odd: &[i16; 16], max: i16) -> [u16; 32] {
        let mut samples = [0; 32];
        for (i, pair) in samples.as_chunks_mut().0.iter_mut().enumerate() {
            *pair = [Self::nearest(even[i], max), Self::nearest(odd[i], max)];
        }
        samples
    }
}

/// `BitDepth`, of samples kept as `S`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Depth<S> {
    bits: u8,
    samples: PhantomData<S>,
}

impl<S: Sample> Depth<S> {
    /// `bits` is 8, 10 or 12, and only 8 for `u8`.
    #[inline(always)]
    pub fn new(bits: u8) -> Depth<S> {
        debug_assert!(S::depth(bits) == bits);
        Depth { bits, samples: PhantomData }
    }

    #[inline(always)]
    pub fn bits(self) -> u8 {
        S::depth(self.bits)
    }

    /// `BitDepth - 8`.
    #[inline(always)]
    pub fn above_8(self) -> u32 {
        u32::from(self.bits() - 8)
    }

    /// The largest sample.
    #[inline(always)]
    pub fn max(self) -> i16 {
        ((1u32 << self.bits()) - 1) as i16
    }

    /// `Clip1()` (4.7).
    #[inline(always)]
    pub fn clip(self, value: i16) -> S {
        S::nearest(value, self.max())
    }

    /// [`Self::clip`] for the fewer than 16 values of a short row.
    ///
    /// The compiler makes no vectors of fewer than 16 bytes, and would take the
    /// rest of a computation apart with them. So 16 bytes are written to memory,
    /// where it cannot see that only the first ones are used.
    #[inline(always)]
    pub fn clip_short<const N: usize>(self, values: &[i16; N]) -> [S; N] {
        if !S::IS_SMALL || N >= 16 {
            return self.clip_each(values);
        }
        let mut all = [0; 16];
        all[..N].copy_from_slice(values);
        let samples = self.clip_each(&all);
        *black_box(&samples).first_chunk().expect("N is 16 at most")
    }

    #[inline(always)]
    fn clip_each<const N: usize>(self, values: &[i16; N]) -> [S; N] {
        let mut samples = [S::default(); N];
        for (sample, &value) in samples.iter_mut().zip(values) {
            *sample = self.clip(value);
        }
        samples
    }

    /// The same for a larger value.
    #[inline(always)]
    pub fn clip_wide(self, value: i32) -> S {
        S::from_u16(value.clamp(0, i32::from(self.max())) as u16)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_stay_between_0_and_the_largest() {
        let (small, deep) = (Depth::<u8>::new(8), Depth::<u16>::new(10));
        let values = [-1, 0, 255, 256, 1023, 1024, i16::MIN, i16::MAX];
        assert_eq!(values.map(|v| small.clip(v)), [0, 0, 255, 255, 255, 255, 0, 255]);
        assert_eq!(values.map(|v| deep.clip(v)), [0, 0, 255, 256, 1023, 1023, 0, 1023]);
        assert_eq!([-70000, 200, 70000].map(|v| small.clip_wide(v)), [0, 200, 255]);
        assert_eq!([-70000, 200, 70000].map(|v| deep.clip_wide(v)), [0, 200, 1023]);
        assert_eq!((small.above_8(), deep.above_8()), (0, 2));
    }
}
