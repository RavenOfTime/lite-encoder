//! Puts the two bands of lossless sound at 176.4 or 192 kHz together, which
//! gives twice as many samples as each band has.
//!
//! The standard names the bands, and says that a frame has seven numbers for
//! what comes before the first ones, but not how to put them together. It was
//! found with streams that have a single number that is not zero, and by taking
//! what ffmpeg makes of them apart, step by step. The filter is a ladder of eight
//! rotations, with a delay by one number between them. Each one is made of steps
//! that subtract a part of one number from the other, rounded, so that an encoder can
//! undo them exactly.

use super::segments::HISTORY;

/// Factors in units of 2^-23 for the first rotation, which also makes the lower
/// band louder by the root of two, and the upper one less loud. They are by turns
/// for what to subtract of the upper band from the lower one, and of the lower
/// one from the upper one.
const FIRST: [i32; 6] = [1_737_338, -11_863_284, 5_931_642, -8_368_031, -41_153, 20_577];

/// The others. They start with what is subtracted from the delayed numbers.
const LADDER: [&[i32]; HISTORY] = [
    &[-122_631, 245_210, -122_631],
    &[393_647, -785_564, 393_647],
    &[-904_476, 1_788_164, -904_476],
    &[1_696_305, -3_259_333, 1_696_305],
    &[-2_825_313, 5_074_941, -2_825_313],
    &[4_430_736, -6_928_550, 4_430_736],
    // Here one of the factors is 1.
    &[1_597_295, -1 << 23, 183_725, 6_791_313],
];

/// Subtracts a part of one from the other, by turns. To add instead would round
/// what is halfway between two numbers to the other side.
fn climb(first: &mut [i32], second: &mut [i32], factors: &[i32]) {
    for (step, &factor) in factors.iter().enumerate() {
        let (to, from) = if step % 2 == 0 { (&mut *first, &*second) } else { (&mut *second, &*first) };
        for (to, &from) in to.iter_mut().zip(from) {
            let part = (i64::from(from) * i64::from(factor) + (1 << 22)) >> 23;
            *to = to.wrapping_sub(part as i32);
        }
    }
}

/// The samples of a channel from its two bands of the same length.
pub(super) fn join(mut low: Vec<i32>, mut high: Vec<i32>, history: &[i32; HISTORY]) -> Vec<i32> {
    climb(&mut low, &mut high, &FIRST);
    // What the first rotation gives for the upper band is what the next ones
    // delay. The numbers from before are in front, those that have been delayed
    // most often first.
    let mut delayed = history.to_vec();
    delayed.extend(high);
    let mut direct = low;
    for (step, factors) in LADDER.iter().enumerate() {
        climb(&mut delayed[HISTORY - 1 - step..][..direct.len()], &mut direct, factors);
    }
    delayed.iter().zip(&direct).flat_map(|(&even, &odd)| [even, odd]).collect()
}
