//! Pyramid vector quantisation (RFC 6716, section 4.3.4): which bin has how many
//! pulses, sent as one number, and the rotation that spreads the pulses out
//! (4.3.4.3).

use crate::codec::opus::range::RangeDecoder;

/// How much the pulses are spread, table 59. `None` is no rotation at all.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Spread {
    None,
    Light,
    Normal,
    Aggressive,
}

impl Spread {
    pub(crate) const ALL: [Spread; 4] = [
        Spread::None,
        Spread::Light,
        Spread::Normal,
        Spread::Aggressive,
    ];
}

/// The widest band: 22 bins in each of 8 blocks.
pub(crate) const MAX_BAND: usize = 176;

/// `COUNTS` has rows up to this. A band and its pulses never both exceed it: the
/// split in `bands` keeps every count within 32 bits.
const ROWS: usize = 14;

/// `U(N, K)` of section 4.3.4.2, the number of ways to put K pulses into N bins
/// when the first bin's sign is left out once it is empty:
/// `U(N, K) = U(N-1, K) + U(N, K-1) + U(N-1, K-1)`, with `U(N, 0) = 0` and
/// `U(1, K) = 1`. It is the same with N and K swapped, so rows are the smaller of
/// the two. Counts of more than 32 bits wrap round here, and are never used.
static COUNTS: [[u32; MAX_BAND + 1]; ROWS] = {
    let mut table = [[0u32; MAX_BAND + 1]; ROWS];
    let mut n = 1;
    while n < ROWS {
        let mut k = 1;
        while k <= MAX_BAND {
            table[n][k] = if n == 1 {
                1
            } else {
                table[n - 1][k]
                    .wrapping_add(table[n][k - 1])
                    .wrapping_add(table[n - 1][k - 1])
            };
            k += 1;
        }
        n += 1;
    }
    table
};

pub(crate) fn count(n: usize, k: usize) -> u32 {
    COUNTS[n.min(k)][n.max(k)]
}

/// Puts the pulses of the combination `index` into `pulses`, `total` in all.
/// Returns the sum of their squares.
fn place_pulses(pulses: &mut [i32], total: usize, mut index: u32) -> u32 {
    let mut left = total;
    let mut energy = 0;
    let bins = pulses.len();
    for (bin, pulse) in pulses.iter_mut().enumerate() {
        let n = bins - bin;
        // Combinations are ordered by this bin: positive values first, the
        // largest first, then zero, then the negative ones.
        let negative_from = count(n, left + 1);
        let negative = index >= negative_from;
        if negative {
            index -= negative_from;
        }
        let before = left;
        while count(n, left) > index {
            left -= 1;
        }
        index -= count(n, left);
        let size = (before - left) as i32;
        *pulse = if negative { -size } else { size };
        energy += (size * size) as u32;
    }
    energy
}

/// Reads one band of `total` pulses into `shape`, with a norm of `gain`. Returns
/// one bit for each of the band's `blocks` that got a pulse.
pub(crate) fn decode_shape(
    range: &mut RangeDecoder,
    shape: &mut [f32],
    total: usize,
    spread: Spread,
    blocks: usize,
    gain: f32,
) -> u32 {
    let mut buffer = [0i32; MAX_BAND];
    let pulses = &mut buffer[..shape.len()];
    let combinations = count(shape.len(), total) + count(shape.len(), total + 1);
    let energy = place_pulses(pulses, total, range.uniform(combinations));

    let scale = gain / (energy as f32).sqrt();
    for (value, &pulse) in shape.iter_mut().zip(pulses.iter()) {
        *value = pulse as f32 * scale;
    }
    rotate(shape, blocks, total, spread);

    if blocks <= 1 {
        return 1;
    }
    let mut mask = 0;
    for (block, bins) in pulses.chunks_exact(shape.len() / blocks).enumerate() {
        if bins.iter().any(|&pulse| pulse != 0) {
            mask |= 1 << block;
        }
    }
    mask
}

/// Section 4.3.4.3, as the decoder does it.
fn rotate(shape: &mut [f32], blocks: usize, pulses: usize, spread: Spread) {
    let factor = match spread {
        Spread::None => return,
        Spread::Light => 15,
        Spread::Normal => 10,
        Spread::Aggressive => 5,
    };
    let bins = shape.len();
    if 2 * pulses >= bins {
        return;
    }
    let gain = bins as f32 / (bins + factor * pulses) as f32;
    let (sin, cos) = (std::f32::consts::FRAC_PI_4 * gain * gain).sin_cos();
    // A long band is first rotated with a larger step, near the square root of
    // the bins in a block.
    let mut step = 0;
    if bins >= 8 * blocks {
        step = 1;
        while (step * step + step) * blocks + (blocks >> 2) < bins {
            step += 1;
        }
    }
    for block in shape.chunks_exact_mut(bins / blocks) {
        if step > 0 {
            rotate_pairs(block, step, sin, cos);
        }
        rotate_pairs(block, 1, cos, sin);
    }
}

/// Turns every pair of bins `step` apart, up the band and back down.
pub(crate) fn rotate_pairs(block: &mut [f32], step: usize, cos: f32, sin: f32) {
    let len = block.len();
    let mut turn = |i: usize| {
        let (low, high) = (block[i], block[i + step]);
        block[i + step] = cos * high + sin * low;
        block[i] = cos * low - sin * high;
    };
    for i in 0..len.saturating_sub(step) {
        turn(i);
    }
    for i in (0..len.saturating_sub(2 * step)).rev() {
        turn(i);
    }
}

#[cfg(test)]
mod tests {
    use super::super::allocation::{pulses, PulseCosts};
    use super::super::tables::BAND_EDGES;
    use super::super::BANDS;
    use super::*;

    #[test]
    fn counts_follow_the_recurrence() {
        // Exact numbers, as far as the table goes.
        const SIZE: usize = MAX_BAND + 1;
        let mut exact = vec![[0u128; SIZE]; ROWS];
        exact[1] = [1; SIZE];
        exact[1][0] = 0;
        for n in 2..ROWS {
            for k in 1..SIZE {
                exact[n][k] = exact[n - 1][k] + exact[n][k - 1] + exact[n - 1][k - 1];
            }
        }
        let exact = |n: usize, k: usize| exact[n.min(k)][n.max(k)];
        for n in 0..SIZE {
            for k in 0..SIZE {
                if n.min(k) < ROWS && exact(n, k) <= u128::from(u32::MAX) {
                    assert_eq!(u128::from(count(n, k)), exact(n, k), "{n} {k}");
                }
            }
        }

        // Every number of pulses that a band or a part of one can get stays within
        // 32 bits, so the numbers that wrap round in the table are never used.
        let mut largest = 0;
        for size in 0..=4 {
            for band in 0..BANDS {
                let bins = ((BAND_EDGES[band + 1] - BAND_EDGES[band]) << size) / 2;
                if bins < 2 {
                    continue;
                }
                let most = pulses(PulseCosts::new(band, size).nearest(i32::MAX));
                largest = largest.max(exact(bins, most) + exact(bins, most + 1));
            }
        }
        assert_eq!(largest, 4_196_289_420);
        assert!(largest <= u128::from(u32::MAX));
    }

    #[test]
    fn every_index_is_another_way_to_place_the_pulses() {
        for (bins, total, ways) in [(2, 3, 12), (3, 2, 18), (4, 3, 88), (5, 1, 10)] {
            assert_eq!(count(bins, total) + count(bins, total + 1), ways);
            let mut seen = Vec::new();
            for index in 0..ways {
                let mut pulses = vec![0; bins];
                let energy = place_pulses(&mut pulses, total, index);
                let sum: i32 = pulses.iter().map(|pulse| pulse.abs()).sum();
                assert_eq!(sum, total as i32);
                assert_eq!(energy, pulses.iter().map(|&p| (p * p) as u32).sum::<u32>());
                assert!(!seen.contains(&pulses));
                seen.push(pulses);
            }
        }
    }

    #[test]
    fn reads_the_vectors_the_reference_wrote() {
        // Written with `encode_pulses` of the RFC's `cwrs.c`.
        let mut data = [0; 24];
        data[..3].copy_from_slice(&[0xab, 0x50, 0xa8]);
        data[21..].copy_from_slice(&[0xbb, 0x0d, 0x60]);
        let mut range = RangeDecoder::new(&data);
        let expected: [&[i32]; 3] = [
            &[0, -2, 0, 1, 0, 0, 3, -1, 0, 0, 0, 1, 0, 0, 0, -1],
            &[5, -3],
            &[-1, 0, 0, 0, 0, 0, 0, 2, 0, -1],
        ];
        for expected in expected {
            let total = expected.iter().map(|pulse| pulse.unsigned_abs() as usize).sum();
            let ways = count(expected.len(), total) + count(expected.len(), total + 1);
            let mut pulses = vec![0; expected.len()];
            place_pulses(&mut pulses, total, range.uniform(ways));
            assert_eq!(pulses, expected);
        }
        assert_eq!(range.tell(), 46);
    }

    #[test]
    fn rotation_keeps_the_energy_and_spreads_it() {
        for (blocks, spread) in [(1, Spread::Light), (4, Spread::Normal), (8, Spread::Aggressive)] {
            let mut shape = [0.0f32; 64];
            shape[20] = 0.6;
            shape[41] = -0.8;
            rotate(&mut shape, blocks, 2, spread);
            let energy: f32 = shape.iter().map(|value| value * value).sum();
            assert!((energy - 1.0).abs() < 1e-5, "{energy}");
            // Each block keeps to itself.
            let block = 64 / blocks;
            let home = [20 / block, 41 / block];
            for (i, &value) in shape.iter().enumerate() {
                assert!(home.contains(&(i / block)) || value == 0.0);
            }
            assert!(shape.iter().filter(|value| value.abs() > 1e-3).count() > 8);
        }
        // Many pulses are left alone, and so is everything without a spread.
        for (pulses, spread) in [(32, Spread::Normal), (2, Spread::None)] {
            let mut shape = [0.0f32; 64];
            shape[20] = 1.0;
            rotate(&mut shape, 1, pulses, spread);
            assert_eq!(shape.iter().filter(|value| **value != 0.0).count(), 1);
        }
    }
}
