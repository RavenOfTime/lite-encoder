//! From SILK's rate to 48 kHz (RFC 6716, section 4.2.9).
//!
//! The RFC lets a decoder use any resampler, but CELT's samples have to line up
//! with this one's, so it is the reference's: the rate is doubled with all-pass
//! filters, then an 8-tap filter interpolates between those samples.

use super::fixed::{mul16, round_shift, saturate16};
use super::tables::{RESAMPLE_FIR, UPSAMPLE_EVEN, UPSAMPLE_ODD};
use super::MAX_FRAME;

/// Taps of the interpolation filter.
const TAPS: usize = 8;
/// The longest delay, in samples of input.
const MAX_DELAY: usize = 7;

#[derive(Clone)]
pub(super) struct Resampler {
    /// Input rate in kHz.
    rate: usize,
    /// Memory of the all-pass filters, for the even and the odd samples.
    even: [i32; 3],
    odd: [i32; 3],
    /// The last samples at twice the rate.
    doubled: [i16; TAPS],
    /// Input held back, so that all rates have the same delay.
    held: [i16; MAX_DELAY],
}

impl Resampler {
    pub(super) fn new(rate: usize) -> Self {
        Resampler {
            rate,
            even: [0; 3],
            odd: [0; 3],
            doubled: [0; TAPS],
            held: [0; MAX_DELAY],
        }
    }

    /// Input samples held back (table 54's delays, made up to the same total).
    fn delay(&self) -> usize {
        match self.rate {
            16 => 7,
            12 => 4,
            _ => 0,
        }
    }

    /// Writes `input.len() * 48 / rate` samples.
    pub(super) fn process(&mut self, input: &[i16], output: &mut [i16]) {
        let delay = self.delay();
        let mut doubled = [0i16; TAPS + 2 * MAX_FRAME];
        let doubled = &mut doubled[..TAPS + 2 * input.len()];
        doubled[..TAPS].copy_from_slice(&self.doubled);
        let delayed = self.held[..delay].iter().chain(input);
        let pairs = doubled[TAPS..].as_chunks_mut::<2>().0;
        for (pair, &sample) in pairs.iter_mut().zip(delayed) {
            let sample = i32::from(sample) << 10;
            pair[0] = all_pass(&mut self.even, &UPSAMPLE_EVEN, sample);
            pair[1] = all_pass(&mut self.odd, &UPSAMPLE_ODD, sample);
        }
        self.held[..delay].copy_from_slice(&input[input.len() - delay..]);
        self.doubled.copy_from_slice(&doubled[2 * input.len()..]);

        // Each output sample is a whole number of twelfths past an input one.
        let step = 2 * self.rate * 12 / 48;
        let mut position = 0;
        for value in output {
            let (index, twelfth) = (position / 12, position % 12);
            let samples: &[i16; TAPS] = doubled[index..index + TAPS]
                .try_into()
                .expect("a slice of this length");
            let (rising, falling) = (&RESAMPLE_FIR[twelfth], &RESAMPLE_FIR[11 - twelfth]);
            let mut sum = 0;
            for i in 0..TAPS / 2 {
                sum += i32::from(samples[i]) * i32::from(rising[i]);
                sum += i32::from(samples[TAPS - 1 - i]) * i32::from(falling[i]);
            }
            *value = saturate16(round_shift(sum, 15));
            position += step;
        }
    }
}

/// Three all-pass sections of the first order, in Q10.
#[inline(always)]
fn all_pass(memory: &mut [i32; 3], coefficients: &[i32; 3], input: i32) -> i16 {
    let mut value = input;
    for (memory, &coefficient) in memory.iter_mut().zip(coefficients) {
        let change = value - *memory;
        // The third coefficient is above a half, and kept less one.
        let mut part = mul16(change, coefficient as i16);
        if coefficient < 0 {
            part += change;
        }
        let output = *memory + part;
        *memory = value + part;
        value = output;
    }
    saturate16(round_shift(value, 10))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The expected numbers are those of `silk_resampler` in the RFC's source code.
    #[test]
    fn impulse_responses_match_the_reference() {
        // Half of full scale, then nothing. The highest output sample is 0.6 ms
        // after it at each rate.
        let expected: [(usize, [i16; 48]); 3] = [
            (
                8,
                [
                    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 3, 5, 12, 30, 73, 163, 329, 615, 1069, 1738,
                    2667, 3875, 5348, 7028, 8803, 10507, 11936, 12870, 13102, 12483, 10955, 8576,
                    5540, 2153, -1193, -4080, -6135, -7089, -6844, -5488, -3297, -686, 1861, 3879,
                    5017, 5095, 4154,
                ],
            ),
            (
                12,
                [
                    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 5, 19,
                    73, 235, 615, 1374, 2667, 4581, 7028, 9676, 11936, 13085, 12483, 9863, 5540,
                    448, -4080, -6760, -6844, -4473, -686, 2962, 5017, 4741,
                ],
            ),
            (
                16,
                [
                    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1,
                    1, 5, 30, 163, 615, 1738, 3875, 7028, 10507, 12870, 12483, 8576, 2153, -4080,
                    -7089, -5488, -686, 3879, 5095, 2434, -1723, -4019,
                ],
            ),
        ];
        for (rate, expected) in expected {
            let mut resampler = Resampler::new(rate);
            let mut input = vec![0; 10 * rate];
            input[0] = 1 << 14;
            let mut output = [0; 480];
            resampler.process(&input, &mut output);
            assert_eq!(output[..48], expected, "{rate} kHz");
        }
    }

    #[test]
    fn frames_join_without_a_seam() {
        for (rate, expected) in [(8, 1_876_605_031), (12, 3_167_056_521), (16, 4_067_637_912)] {
            let mut resampler = Resampler::new(rate);
            let mut seed = 1u32;
            // A checksum of the output for three frames of loud noise.
            let mut sum = 0u32;
            for _ in 0..3 {
                let input: Vec<i16> = (0..10 * rate)
                    .map(|_| {
                        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        (seed >> 16) as i16
                    })
                    .collect();
                let mut output = [0; 480];
                resampler.process(&input, &mut output);
                for sample in output {
                    sum = sum.wrapping_mul(31).wrapping_add(u32::from(sample as u16));
                }
            }
            assert_eq!(sum, expected, "{rate} kHz");
        }
    }
}
