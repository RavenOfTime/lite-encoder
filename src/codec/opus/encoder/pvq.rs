//! Finding the pulses for a band's shape and numbering them (RFC 6716, sections
//! 5.3.8.1 and 5.3.8.2).
//!
//! The search is the one the RFC describes, projection first and then one pulse
//! after the other; [`rotate`] undoes the decoder's rotation, step for step.

use super::range::RangeEncoder;
use crate::codec::opus::celt::pvq::{count, rotate_pairs, Spread, MAX_BAND};

/// Writes `shape`, whose norm does not matter, with `total` pulses. `shape` is
/// used up.
pub(super) fn encode_shape(
    range: &mut RangeEncoder,
    shape: &mut [f32],
    total: usize,
    spread: Spread,
    blocks: usize,
) {
    rotate(shape, blocks, total, spread);
    let mut buffer = [0i32; MAX_BAND];
    let pulses = &mut buffer[..shape.len()];
    search(shape, total, pulses);
    let combinations = count(shape.len(), total) + count(shape.len(), total + 1);
    range.uniform(number(pulses, total), combinations);
}

/// The number of a combination of pulses, the inverse of the decoder's
/// `place_pulses`.
fn number(pulses: &[i32], total: usize) -> u32 {
    let mut left = total;
    let mut index = 0u32;
    let bins = pulses.len();
    for (bin, &pulse) in pulses.iter().enumerate() {
        let n = bins - bin;
        if pulse < 0 {
            index += count(n, left + 1);
        }
        left -= pulse.unsigned_abs() as usize;
        index += count(n, left);
    }
    index
}

/// Undoes the decoder's rotation: the same pairs, the other way round.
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
    let mut step = 0;
    if bins >= 8 * blocks {
        step = 1;
        while (step * step + step) * blocks + (blocks >> 2) < bins {
            step += 1;
        }
    }
    for block in shape.chunks_exact_mut(bins / blocks) {
        rotate_pairs(block, 1, cos, -sin);
        if step > 0 {
            rotate_pairs(block, step, sin, -cos);
        }
    }
}

/// Puts `total` pulses where their direction is nearest to that of `shape`.
fn search(shape: &[f32], total: usize, pulses: &mut [i32]) {
    let size = shape.len();
    let mut sizes = [0.0f32; MAX_BAND];
    let sizes = &mut sizes[..size];
    let mut sum = 0.0;
    for (size, value) in sizes.iter_mut().zip(shape) {
        *size = value.abs();
        sum += *size;
    }
    if !(sum > 1e-15 && sum < 1e15) {
        // Nothing to go by.
        pulses[0] = total as i32;
        return;
    }

    let mut placed = [0.0f32; MAX_BAND];
    let placed = &mut placed[..size];
    let mut left = total;
    // The product of shape and pulses, and the pulses' energy.
    let (mut product, mut energy) = (0.0f32, 0.0f32);
    if total > 2 {
        // Down to whole numbers of the shape scaled to not quite one pulse more,
        // which cannot be too many.
        let scale = (total as f32 + 0.9) / sum;
        let mut taken = 0.0;
        for (placed, &size) in placed.iter_mut().zip(sizes.iter()) {
            *placed = (scale * size) as i32 as f32;
            taken += *placed;
            product += *placed * size;
            energy += *placed * *placed;
        }
        left = left.saturating_sub(taken as usize);
    }
    for _ in 0..left {
        // One more pulse in a bin changes the energy by 1 + 2 * placed.
        let base = energy + 1.0;
        let best = nearest(sizes, placed, product, base);
        product += sizes[best];
        energy = base + 2.0 * placed[best];
        placed[best] += 1.0;
    }
    for ((pulse, &placed), &value) in pulses.iter_mut().zip(placed.iter()).zip(shape) {
        *pulse = if value < 0.0 { -(placed as i32) } else { placed as i32 };
    }
}

/// Where one more pulse brings the pulses nearest to a shape of these `sizes`: the
/// first such place, if there are several.
#[inline(always)]
fn nearest(sizes: &[f32], placed: &[f32], product: f32, base: f32) -> usize {
    const LANES: usize = 4;
    let score = |size: f32, placed: f32| {
        let with = product + size;
        with * with / (base + 2.0 * placed)
    };
    // The best of every fourth bin, and in which group of four it is.
    let mut tops = [-1.0f32; LANES];
    let mut groups = [0i32; LANES];
    let (size_groups, last_sizes) = sizes.as_chunks::<LANES>();
    let (placed_groups, last_placed) = placed.as_chunks::<LANES>();
    for (group, (sizes, placed)) in size_groups.iter().zip(placed_groups).enumerate() {
        let scores: [f32; LANES] = std::array::from_fn(|i| score(sizes[i], placed[i]));
        let better: [bool; LANES] = std::array::from_fn(|i| scores[i] > tops[i]);
        groups = std::array::from_fn(|i| if better[i] { group as i32 } else { groups[i] });
        tops = std::array::from_fn(|i| if better[i] { scores[i] } else { tops[i] });
    }
    let (mut top, mut best) = (-1.0, 0);
    for (lane, (&score, group)) in tops.iter().zip(groups).enumerate() {
        let place = group as usize * LANES + lane;
        if score > top || (score == top && place < best) {
            (top, best) = (score, place);
        }
    }
    let first = size_groups.len() * LANES;
    for (i, (&size, &placed)) in last_sizes.iter().zip(last_placed).enumerate() {
        let score = score(size, placed);
        if score > top {
            (top, best) = (score, first + i);
        }
    }
    best
}

/// The place of the largest of `scores`, the first one if there are several.
pub(super) fn largest(scores: &[f32]) -> usize {
    let mut tops = [f32::MIN; 8];
    let (groups, rest) = scores.as_chunks::<8>();
    for group in groups {
        for (top, &score) in tops.iter_mut().zip(group) {
            *top = if score > *top { score } else { *top };
        }
    }
    let top = tops.iter().chain(rest).copied().fold(f32::MIN, f32::max);
    scores.iter().position(|&score| score == top).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::opus::celt::pvq::decode_shape;
    use crate::codec::opus::range::RangeDecoder;

    #[test]
    fn numbers_the_vectors_as_the_reference_does() {
        let vectors: [&[i32]; 3] = [
            &[0, -2, 0, 1, 0, 0, 3, -1, 0, 0, 0, 1, 0, 0, 0, -1],
            &[5, -3],
            &[-1, 0, 0, 0, 0, 0, 0, 2, 0, -1],
        ];
        let mut range = RangeEncoder::new(24);
        for pulses in vectors {
            let total = pulses.iter().map(|pulse| pulse.unsigned_abs() as usize).sum();
            let ways = count(pulses.len(), total) + count(pulses.len(), total + 1);
            range.uniform(number(pulses, total), ways);
        }
        let mut expected = [0; 24];
        expected[..3].copy_from_slice(&[0xab, 0x50, 0xa8]);
        expected[21..].copy_from_slice(&[0xbb, 0x0d, 0x60]);
        assert_eq!(range.finish().unwrap(), expected);
    }

    /// More pulses must bring the decoded shape nearer, with every spread and
    /// number of blocks.
    #[test]
    fn decoded_shapes_come_near() {
        let mut seed = 3u32;
        let cases: [(usize, usize, &[usize]); 7] = [
            (2, 1, &[1, 3, 8, 40]),
            (8, 1, &[1, 3, 8]),
            (16, 1, &[1, 3, 8]),
            (16, 2, &[1, 3, 8]),
            (48, 1, &[1, 3, 6]),
            (64, 8, &[1, 3, 5]),
            (176, 1, &[1, 2, 4]),
        ];
        for (bins, blocks, totals) in cases {
            let shape: Vec<f32> = (0..bins)
                .map(|_| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (seed as i32 >> 16) as f32
                })
                .collect();
            for spread in Spread::ALL {
                let mut last = 0.0;
                for &total in totals {
                    let mut range = RangeEncoder::new(16);
                    encode_shape(&mut range, &mut shape.clone(), total, spread, blocks);
                    let bytes = range.finish().unwrap();
                    let mut decoded = vec![0.0; bins];
                    let mut range = RangeDecoder::new(&bytes);
                    decode_shape(&mut range, &mut decoded, total, spread, blocks, 1.0);
                    let product: f32 = shape.iter().zip(&decoded).map(|(a, b)| a * b).sum();
                    let energy: f32 = shape.iter().map(|value| value * value).sum();
                    let match_ = product / energy.sqrt();
                    assert!(match_ > last - 0.01, "{bins} {blocks} {spread:?} {total}: {match_}");
                    last = match_;
                }
                assert!(last > 0.6 || bins > 16, "{bins} {blocks} {spread:?}: {last}");
            }
        }
    }

    /// The best place is the one that a plain look at every bin finds.
    #[test]
    fn the_nearest_place_is_found() {
        let mut seed = 5u32;
        let mut next = |count: u32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) % count
        };
        for size in (1..40).chain([96, 176]) {
            for round in 0..20 {
                // Few different numbers, so that there are many bins alike.
                let sizes: Vec<f32> = (0..size).map(|_| next(5) as f32 / 4.0).collect();
                let placed: Vec<f32> = (0..size).map(|_| next(1 + round % 3) as f32).collect();
                let (product, base) = (next(9) as f32, 1.0 + next(50) as f32);
                let mut expected = (0.0, 0);
                for (i, (size, placed)) in sizes.iter().zip(&placed).enumerate() {
                    let score = (product + size) * (product + size) / (base + 2.0 * placed);
                    if score > expected.0 {
                        expected = (score, i);
                    }
                }
                assert_eq!(nearest(&sizes, &placed, product, base), expected.1, "{size} {round}");
            }
        }
    }

    #[test]
    fn a_shape_of_nothing_still_gets_its_pulses() {
        for bad in [0.0, f32::NAN] {
            let mut pulses = [0; 8];
            search(&[bad; 8], 5, &mut pulses);
            assert_eq!(pulses.iter().sum::<i32>(), 5);
        }
    }
}
