//! From the numbers in the stream to samples of a band.

use super::bits::BitReader;
use super::channels::{clip, Damage};

/// Levels of the quantizers whose numbers can be coded in blocks of four, by
/// the bit allocation less one, and bits of a block (clause C.3.2).
const BLOCKS: [(u32, u32); 7] = [(3, 7), (5, 10), (7, 12), (9, 13), (13, 15), (17, 17), (25, 19)];

/// Eight numbers without a Huffman code: in blocks of four, or each for
/// itself (table 5-26).
#[inline]
pub(super) fn read_block(r: &mut BitReader, allocation: usize) -> Result<[i32; 8], Damage> {
    let Some(&(levels, bits)) = BLOCKS.get(allocation - 1) else {
        return Ok(std::array::from_fn(|_| r.read_signed(allocation as u32 - 3)));
    };
    let mut numbers = [0; 8];
    for four in numbers.as_chunks_mut::<4>().0 {
        let mut code = r.read(bits);
        for number in four {
            *number = (code % levels) as i32 - (levels / 2) as i32;
            code /= levels;
        }
        if code > 0 {
            return Err("a block of numbers is outside of its table");
        }
    }
    Ok(numbers)
}

/// The distance between two levels of a quantizer: `factor` in units of
/// 2^-`shift`.
#[derive(Clone, Copy, Default)]
pub(super) struct Step {
    factor: i64,
    shift: u32,
}

impl Step {
    /// From a step in units of 2^-22 and a scale factor. The factor keeps 23
    /// bits, as table 6-16 has it for residuals.
    #[inline]
    pub(super) fn new(step: i32, scale: i32) -> Step {
        let product = i64::from(step) * i64::from(scale);
        let bits = 64 - product.leading_zeros();
        // Beyond that even the smallest number is louder than anything.
        let spare = bits.saturating_sub(23).min(22);
        Step { factor: product >> spare, shift: 22 - spare }
    }

    #[inline]
    pub(super) fn apply(self, number: i32) -> i32 {
        let product = self.factor * i64::from(number);
        clip((product + (1 << self.shift >> 1)) >> self.shift)
    }
}

/// Sets `out` to the samples that `numbers` stand for.
#[inline]
pub(super) fn scaled(numbers: &[i32; 8], step: Step, out: &mut [i32]) {
    for (out, &number) in out.iter_mut().zip(numbers) {
        *out = step.apply(number);
    }
}
