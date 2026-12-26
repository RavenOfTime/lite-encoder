//! The energy of each band (RFC 6716, section 4.3.2): a coarse part in 6 dB
//! steps, predicted from the last frame and the band below, and two finer parts.
//!
//! Energies are kept as base-2 logarithms of the amplitude, less the mean in
//! `ENERGY_MEANS`: 1.0 is 6 dB.

use super::allocation::{Allocation, MAX_FINE_BITS};
use super::tables::{ENERGY_MEANS, ENERGY_MODEL};
use super::{Shape, BANDS};
use crate::codec::opus::range::RangeDecoder;

/// By channel, then band.
pub(crate) type Energies = [[f32; BANDS]; 2];

/// The energy given to bands that are not coded, and to silence.
pub(crate) const SILENCE: f32 = -28.0;
/// No band is predicted from less than this.
pub(crate) const LOWEST_PREDICTOR: f32 = -9.0;
/// RFC 8251, section 8: the largest log energy that is turned into an amplitude.
const HIGHEST: f32 = 32.0;

/// How much of the last frame's energy is taken as the prediction, by `lm`.
pub(crate) const TIME_PREDICTION: [f32; 4] = [
    29440.0 / 32768.0,
    26112.0 / 32768.0,
    21248.0 / 32768.0,
    16384.0 / 32768.0,
];
/// How much of the band below's error the prediction forgets, by `lm`.
pub(crate) const BAND_DECAY: [f32; 4] = [
    30147.0 / 32768.0,
    22282.0 / 32768.0,
    12124.0 / 32768.0,
    6554.0 / 32768.0,
];
pub(crate) const BAND_DECAY_INTRA: f32 = 4915.0 / 32768.0;

/// Used when fewer than 15 bits are left: 0, -1 or 1.
pub(crate) const SMALL_ENERGY: [u8; 3] = [2, 1, 0];

/// A whole number with a Laplace-like distribution (section 4.3.2.1). `zero` is
/// the frequency of 0 out of 32768, and `decay`/16384 the ratio of each further
/// value's to the one before.
pub(crate) fn read_laplace(range: &mut RangeDecoder, zero: u32, decay: u32) -> i32 {
    /// Values on each side that can always be coded, with a frequency of 1.
    const TAIL: u32 = 16;
    let target = range.cumulative_bits(15);
    if target < zero {
        range.update(0, zero, 1 << 15);
        return 0;
    }
    let mut value = 1;
    let mut low = zero;
    // The frequency of `value`, and that of `-value` just below it.
    let mut size = ((((1 << 15) - 2 * TAIL - zero) * (16384 - decay)) >> 15) + 1;
    while size > 1 && target >= low + 2 * size {
        low += 2 * size;
        size = ((2 * (size - 1) * decay) >> 15) + 1;
        value += 1;
    }
    if size <= 1 {
        let further = (target - low) >> 1;
        value += further as i32;
        low += 2 * further;
    }
    if target < low + size {
        value = -value;
    } else {
        low += size;
    }
    range.update(low, (low + size).min(1 << 15), 1 << 15);
    value
}

/// The coarse part. `energies` holds the last frame's, and takes the new ones.
pub(crate) fn read_coarse(
    range: &mut RangeDecoder,
    shape: Shape,
    intra: bool,
    energies: &mut Energies,
) {
    let model = &ENERGY_MODEL[shape.lm][usize::from(intra)];
    let (time, decay) = if intra {
        (0.0, BAND_DECAY_INTRA)
    } else {
        (TIME_PREDICTION[shape.lm], BAND_DECAY[shape.lm])
    };
    let budget = range.len() as i32 * 8;
    let mut below = [0.0; 2];
    for band in shape.start..shape.end {
        for (channel, below) in energies[..shape.channels].iter_mut().zip(&mut below) {
            let left = budget - range.tell() as i32;
            let step = if left >= 15 {
                read_laplace(
                    range,
                    u32::from(model[2 * band]) << 7,
                    u32::from(model[2 * band + 1]) << 6,
                )
            } else if left >= 2 {
                [0, -1, 1][range.symbol(&SMALL_ENERGY, 2)]
            } else if left >= 1 {
                -i32::from(range.bit(1))
            } else {
                -1
            } as f32;
            channel[band] = time * channel[band].max(LOWEST_PREDICTOR) + *below + step;
            *below += step - decay * step;
        }
    }
}

/// The fine part: `allocation.fine` raw bits for each band.
pub(crate) fn read_fine(
    range: &mut RangeDecoder,
    shape: Shape,
    allocation: &Allocation,
    energies: &mut Energies,
) {
    for band in shape.start..shape.end {
        let bits = allocation.fine[band];
        if bits <= 0 {
            continue;
        }
        for channel in &mut energies[..shape.channels] {
            let step = range.raw_bits(bits as u32) as f32 + 0.5;
            channel[band] += step / (1 << bits) as f32 - 0.5;
        }
    }
}

/// Section 4.3.2.2: bits left at the end of the frame halve the error of one
/// band after the other.
pub(crate) fn read_final(
    range: &mut RangeDecoder,
    shape: Shape,
    allocation: &Allocation,
    mut bits_left: i32,
    energies: &mut Energies,
) {
    let channels = shape.channels as i32;
    for low_priority in [false, true] {
        for band in shape.start..shape.end {
            if bits_left < channels {
                break;
            }
            let fine = allocation.fine[band];
            if fine >= MAX_FINE_BITS || allocation.low_priority[band] != low_priority {
                continue;
            }
            for channel in &mut energies[..shape.channels] {
                let half = range.raw_bits(1) as f32 - 0.5;
                channel[band] += half / (2 << fine) as f32;
            }
            bits_left -= channels;
        }
    }
}

/// The amplitude an energy stands for.
pub(crate) fn amplitude(band: usize, energy: f32) -> f32 {
    (energy + ENERGY_MEANS[band]).min(HIGHEST).exp2()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_laplace_numbers_the_reference_wrote() {
        // Written with `ec_laplace_encode` of the RFC's `celt/laplace.c`. The model
        // is the first one of `ENERGY_MODEL`: 0 has a chance of 72/256, and each
        // further number 127/256 of the one before. 30 is the last one that has a
        // place of its own.
        let data = [0x27, 0x12, 0xd2, 0xd1, 0x29, 0x50, 0x84, 0xde, 0x00];
        assert_eq!(ENERGY_MODEL[0][0][..2], [72, 127]);
        let mut range = RangeDecoder::new(&data);
        for expected in [0, 1, -1, 3, -4, 12, -25, 0, 30] {
            assert_eq!(read_laplace(&mut range, 72 << 7, 127 << 6), expected);
        }
        assert_eq!((range.tell(), range.final_range()), (64, 22_282_240));
    }

    #[test]
    fn amplitudes_double_with_each_step_and_have_a_limit() {
        for band in 0..BANDS {
            let ratio = amplitude(band, 3.5) / amplitude(band, 2.5);
            assert!((ratio - 2.0).abs() < 1e-5, "{ratio}");
            // The means are over 0, so this is above the limit of RFC 8251.
            assert_eq!(amplitude(band, 32.0), 2f32.powi(32));
        }
    }
}
