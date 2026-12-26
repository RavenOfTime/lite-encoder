//! Writing the bands' energies (RFC 6716, sections 4.3.2 and 5.3.3). The state is
//! the decoder's: both keep the energies as they were sent.
//!
//! [`write_laplace`] follows `ec_laplace_encode` of the RFC's `celt/laplace.c`, and
//! [`write_coarse`] the way `celt/quant_bands.c` holds back when a frame is nearly
//! full.

use super::range::RangeEncoder;
use crate::codec::opus::celt::allocation::{Allocation, MAX_FINE_BITS};
use crate::codec::opus::celt::energy::{
    Energies, BAND_DECAY, BAND_DECAY_INTRA, LOWEST_PREDICTOR, SMALL_ENERGY, TIME_PREDICTION,
};
use crate::codec::opus::celt::tables::{BAND_EDGES, ENERGY_MEANS, ENERGY_MODEL};
use crate::codec::opus::celt::{Shape, BANDS};

/// Each band's norm.
pub(super) fn band_norms(spectrum: &[f32], shape: Shape) -> [f32; BANDS] {
    let mut norms = [0.0; BANDS];
    for band in shape.start..shape.end {
        let bins = &spectrum[BAND_EDGES[band] << shape.lm..BAND_EDGES[band + 1] << shape.lm];
        let (groups, rest) = bins.as_chunks::<8>();
        let mut sums = [0.0f32; 8];
        for group in groups {
            for (sum, value) in sums.iter_mut().zip(group) {
                *sum += value * value;
            }
        }
        let rest: f32 = rest.iter().map(|value| value * value).sum();
        norms[band] = (sums.iter().sum::<f32>() + rest).sqrt();
    }
    norms
}

/// The logarithm that is sent for a norm.
pub(super) fn log_energy(band: usize, norm: f32) -> f32 {
    (norm + 1e-9).log2() - ENERGY_MEANS[band]
}

/// Writes `wanted`, or the nearest number that has a place, and returns it.
pub(super) fn write_laplace(range: &mut RangeEncoder, wanted: i32, zero: u32, decay: u32) -> i32 {
    /// Values on each side that can always be coded, with a frequency of 1.
    const TAIL: u32 = 16;
    if wanted == 0 {
        range.encode_bits(0, zero, 15);
        return 0;
    }
    let mut value = 1;
    let mut low = zero;
    let mut size = ((((1 << 15) - 2 * TAIL - zero) * (16384 - decay)) >> 15) + 1;
    while size > 1 && value < wanted.unsigned_abs() {
        low += 2 * size;
        size = ((2 * (size - 1) * decay) >> 15) + 1;
        value += 1;
    }
    let positive = wanted > 0;
    if size <= 1 {
        // The tail, as far as it goes: the positive value lies one above.
        let room = ((1 << 15) - 1 - u32::from(positive) - low) / 2;
        let further = (wanted.unsigned_abs() - value).min(room);
        value += further;
        low += 2 * further;
    }
    low += if positive { size } else { 0 };
    range.encode_bits(low, (low + size).min(1 << 15), 15);
    if positive {
        value as i32
    } else {
        -(value as i32)
    }
}

/// The coarse part: steps of 6 dB. `energies` holds the last frame's as they were
/// sent, and takes the new ones. Returns how far, in all, the sent energies stay
/// behind because the frame is too small for the steps they need.
pub(super) fn write_coarse(
    range: &mut RangeEncoder,
    shape: Shape,
    intra: bool,
    wanted: &Energies,
    energies: &mut Energies,
) -> f32 {
    let model = &ENERGY_MODEL[shape.lm][usize::from(intra)];
    let (time, decay) = if intra {
        (0.0, BAND_DECAY_INTRA)
    } else {
        (TIME_PREDICTION[shape.lm], BAND_DECAY[shape.lm])
    };
    let mut below = [0.0; 2];
    let mut missed = 0.0;
    for band in shape.start..shape.end {
        for channel in 0..shape.channels {
            let last = &mut energies[channel][band];
            let predicted = time * last.max(LOWEST_PREDICTOR) + below[channel];
            let exact = (wanted[channel][band] - predicted).round() as i32;
            let mut step = exact;
            let left = range.total_bits() - range.tell();
            // Three bits for each energy still to come, or this one must be cheap.
            let spare = left - (3 * shape.channels * (shape.end - band)) as i32;
            if band != shape.start && spare < 24 {
                step = step.min(1);
                if spare < 16 {
                    step = step.max(-1);
                }
            }
            let step = if left >= 15 {
                let zero = u32::from(model[2 * band]) << 7;
                write_laplace(range, step, zero, u32::from(model[2 * band + 1]) << 6)
            } else if left >= 2 {
                let step = step.clamp(-1, 1);
                range.symbol([1, 0, 2][(step + 1) as usize], &SMALL_ENERGY, 2);
                step
            } else if left >= 1 {
                let step = step.clamp(-1, 0);
                range.bit(step < 0, 1);
                step
            } else {
                -1
            };
            missed += (exact - step).abs() as f32;
            let step = step as f32;
            *last = predicted + step;
            below[channel] += step - decay * step;
        }
    }
    missed
}

/// The fine part: `allocation.fine` raw bits for each band.
pub(super) fn write_fine(
    range: &mut RangeEncoder,
    shape: Shape,
    allocation: &Allocation,
    wanted: &Energies,
    energies: &mut Energies,
) {
    for band in shape.start..shape.end {
        let bits = allocation.fine[band];
        if bits <= 0 {
            continue;
        }
        let steps = (1 << bits) as f32;
        for (energy, wanted) in energies.iter_mut().zip(wanted).take(shape.channels) {
            let place = (wanted[band] - energy[band] + 0.5) * steps;
            let step = (place as i32).clamp(0, (1 << bits) - 1);
            range.raw_bits(step as u32, bits as u32);
            energy[band] += (step as f32 + 0.5) / steps - 0.5;
        }
    }
}

/// The bits left over at the end halve the error of one band after the other.
pub(super) fn write_final(
    range: &mut RangeEncoder,
    shape: Shape,
    allocation: &Allocation,
    wanted: &Energies,
    energies: &mut Energies,
) {
    let mut bits_left = range.total_bits() - range.tell();
    for low_priority in [false, true] {
        for band in shape.start..shape.end {
            if bits_left < shape.channels as i32 {
                return;
            }
            let fine = allocation.fine[band];
            if fine >= MAX_FINE_BITS || allocation.low_priority[band] != low_priority {
                continue;
            }
            for (energy, wanted) in energies.iter_mut().zip(wanted).take(shape.channels) {
                let above = wanted[band] >= energy[band];
                range.raw_bits(u32::from(above), 1);
                energy[band] += if above { 0.5 } else { -0.5 } / (2 << fine) as f32;
            }
            bits_left -= shape.channels as i32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::opus::celt::energy::read_laplace;
    use crate::codec::opus::range::RangeDecoder;

    #[test]
    fn writes_the_laplace_numbers_the_reference_wrote() {
        let mut range = RangeEncoder::new(9);
        for value in [0, 1, -1, 3, -4, 12, -25, 0, 30] {
            assert_eq!(write_laplace(&mut range, value, 72 << 7, 127 << 6), value);
        }
        let expected = [0x27, 0x12, 0xd2, 0xd1, 0x29, 0x50, 0x84, 0xde, 0x00];
        assert_eq!(range.finish().unwrap(), expected);
    }

    #[test]
    fn numbers_without_a_place_become_the_nearest() {
        for models in &ENERGY_MODEL {
            for band in 0..BANDS {
                let model = &models[band % 2];
                let (zero, decay) = (model[2 * band], model[2 * band + 1]);
                let (zero, decay) = (u32::from(zero) << 7, u32::from(decay) << 6);
                for wanted in [-1000, -40, -17, -2, 0, 1, 2, 16, 41, 1000] {
                    let mut range = RangeEncoder::new(4);
                    let value = write_laplace(&mut range, wanted, zero, decay);
                    assert!(range.tell() <= 16);
                    assert!(value == wanted || value.abs() > 15 && value.abs() < wanted.abs());
                    let bytes = range.finish().unwrap();
                    let read = read_laplace(&mut RangeDecoder::new(&bytes), zero, decay);
                    assert_eq!(read, value);
                }
            }
        }
    }
}
