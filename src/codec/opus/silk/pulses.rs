//! The excitation's pulses (RFC 6716, section 4.2.7.8): how many there are in
//! each block of 16 samples, where they are, their low bits and their signs.

use super::tables::{
    LSB_ICDF, PULSE_COUNT_ICDF, RATE_LEVEL_ICDF, SIGN_ICDF, SPLIT_16_ICDF, SPLIT_2_ICDF,
    SPLIT_4_ICDF, SPLIT_8_ICDF, SPLIT_ROWS,
};
use super::{SignalType, MAX_FRAME};
use crate::codec::opus::range::RangeDecoder;

/// Samples in a block.
const BLOCK: usize = 16;
/// The count that says that all pulses of the block have one more low bit.
const MORE_BITS: usize = 17;
/// The rate level that the count after `MORE_BITS` is read with.
const EXTRA_LEVEL: usize = 9;
/// Samples read for a frame: 10 ms at 12 kHz ends inside a block.
pub(super) const MAX_PULSES: usize = MAX_FRAME;

/// Reads the pulses of a frame of `length` samples.
pub(super) fn read(
    range: &mut RangeDecoder,
    signal: SignalType,
    high_offset: bool,
    length: usize,
    pulses: &mut [i32; MAX_PULSES],
) {
    let level = range.symbol(&RATE_LEVEL_ICDF[usize::from(signal == SignalType::Voiced)], 8);
    let blocks = length.div_ceil(BLOCK);
    let mut counts = [0; MAX_PULSES / BLOCK];
    let mut low_bits = [0; MAX_PULSES / BLOCK];
    for (count, low_bits) in counts.iter_mut().zip(&mut low_bits).take(blocks) {
        *count = range.symbol(&PULSE_COUNT_ICDF[level], 8);
        while *count == MORE_BITS {
            *low_bits += 1;
            // After ten times, the count can only be a real one.
            let table = &PULSE_COUNT_ICDF[EXTRA_LEVEL];
            *count = range.symbol(&table[usize::from(*low_bits == 10)..], 8);
        }
    }

    pulses[..blocks * BLOCK].fill(0);
    let chunks = pulses.as_chunks_mut::<BLOCK>().0;
    for (&count, block) in counts[..blocks].iter().zip(chunks) {
        split(range, count, block);
    }
    for (block, &count) in low_bits[..blocks].iter().enumerate() {
        for pulse in &mut pulses[block * BLOCK..][..BLOCK] {
            for _ in 0..count {
                *pulse = *pulse << 1 | range.symbol(&LSB_ICDF, 8) as i32;
            }
        }
    }

    let signs = &SIGN_ICDF[2 * signal as usize + usize::from(high_offset)];
    for block in 0..blocks {
        if counts[block] == 0 && low_bits[block] == 0 {
            continue;
        }
        let table = [signs[counts[block].min(6)], 0];
        for pulse in &mut pulses[block * BLOCK..][..BLOCK] {
            if *pulse > 0 && range.symbol(&table, 8) == 0 {
                *pulse = -*pulse;
            }
        }
    }
}

/// Section 4.2.7.8.3: divides `count` pulses between the two halves of the
/// samples, and so on down to single samples.
fn split(range: &mut RangeDecoder, count: usize, samples: &mut [i32]) {
    if count == 0 {
        return;
    }
    let table = match samples.len() {
        16 => &SPLIT_16_ICDF,
        8 => &SPLIT_8_ICDF,
        4 => &SPLIT_4_ICDF,
        2 => &SPLIT_2_ICDF,
        _ => {
            samples[0] = count as i32;
            return;
        }
    };
    let row = usize::from(SPLIT_ROWS[count]);
    let first = range.symbol(&table[row..=row + count], 8);
    let (left, right) = samples.split_at_mut(samples.len() / 2);
    split(range, first, left);
    split(range, count - first, right);
}
