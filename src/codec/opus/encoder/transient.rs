//! Whether a frame's sound changes so much on the way that short blocks do better
//! than one long block.
//!
//! The noise of a long block is spread evenly over the whole frame, while the ear
//! only misses what is close to something loud: a good while after it, but hardly
//! any time before. So a long block's noise in a band counts for more the further
//! it sticks out, on average, of what the sound hides over time.

use super::ear::Neighbours;
use crate::codec::opus::celt::tables::BAND_EDGES;
use crate::codec::opus::celt::{Shape, BANDS, FULL_SCALE, MAX_FRAME};

/// What a sound hides falls by this much per 2.5 ms after it, and before it.
const AFTER: f32 = 0.6;
const BEFORE: f32 = 0.05;
/// Energy per bin and block that is never missed.
const FLOOR: f32 = FULL_SCALE * FULL_SCALE * 1e-11;

/// What a sound hides, by channel and band, at the end of the last frame.
pub(super) type Hidden = [[f32; BANDS]; 2];

/// How much each band's noise counts for when it is spread evenly over the frame: 1
/// if the band is as loud all the time, more the quieter it is before something
/// loud. `spectra` are those of short blocks.
pub(super) fn unevenness(
    spectra: &[[f32; MAX_FRAME]; 2],
    shape: Shape,
    neighbours: &Neighbours,
    hidden: &mut Hidden,
) -> [f32; BANDS] {
    let blocks = 1 << shape.lm;
    let mut result = [0.0f32; BANDS];
    for (spectrum, last) in spectra.iter().zip(hidden).take(shape.channels) {
        let mut energies = [[0.0f32; BANDS]; 8];
        for band in 0..BANDS {
            let width = BAND_EDGES[band + 1] - BAND_EDGES[band];
            let bins = &spectrum[BAND_EDGES[band] * blocks..BAND_EDGES[band + 1] * blocks];
            for bins in bins.chunks_exact(blocks) {
                for (energies, value) in energies.iter_mut().zip(bins) {
                    energies[band] += value * value;
                }
            }
            for energies in &mut energies[..blocks] {
                energies[band] += width as f32 * FLOOR;
            }
        }
        let energies = &mut energies[..blocks];
        let mut means = [0.0f32; BANDS];
        for block in energies.iter_mut() {
            for (mean, energy) in means.iter_mut().zip(block.iter()) {
                *mean += energy / blocks as f32;
            }
            neighbours.spread(block);
            for (energy, last) in block.iter_mut().zip(last.iter_mut()) {
                *last = energy.max(*last * AFTER);
                *energy = *last;
            }
        }
        let mut sums = [0.0f32; BANDS];
        let mut next = [0.0f32; BANDS];
        for block in energies.iter().rev() {
            for ((next, energy), sum) in next.iter_mut().zip(block).zip(&mut sums) {
                *next = energy.max(*next * BEFORE);
                *sum += 1.0 / *next;
            }
        }
        for ((result, sum), mean) in result.iter_mut().zip(&sums).zip(&means) {
            *result = result.max(mean * sum / blocks as f32);
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::super::ear::NEIGHBOURS;
    use super::*;

    const SHAPE: Shape = Shape { start: 0, end: BANDS, lm: 3, channels: 1 };

    /// Every band as loud as `levels` says in each block.
    fn spectra(levels: [f32; 8]) -> [[f32; MAX_FRAME]; 2] {
        let mut spectra = [[0.0; MAX_FRAME]; 2];
        for (i, value) in spectra[0].iter_mut().enumerate() {
            *value = levels[i % 8];
        }
        spectra
    }

    #[test]
    fn only_what_comes_before_something_loud_counts() {
        let measure = |levels| {
            let mut hidden = [[0.0; BANDS]; 2];
            unevenness(&spectra(levels), SHAPE, &NEIGHBOURS, &mut hidden)
        };
        for band in 0..BANDS {
            let steady = measure([100.0; 8])[band];
            assert!((0.5..1.1).contains(&steady), "{band}: {steady}");
            // An attack late in the frame, one at its start, and a sound that ends.
            let attack = measure([1.0, 1.0, 1.0, 1.0, 1.0, 100.0, 100.0, 100.0])[band];
            assert!(attack > 100.0, "{band}: {attack}");
            let start = measure([100.0, 60.0, 40.0, 25.0, 20.0, 15.0, 10.0, 8.0])[band];
            assert!(start < 3.0, "{band}: {start}");
        }
    }

    #[test]
    fn the_last_frame_hides_noise_too() {
        let quiet = spectra([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 10.0, 10.0]);
        let mut hidden = [[0.0; BANDS]; 2];
        let before = unevenness(&quiet, SHAPE, &NEIGHBOURS, &mut hidden)[10];
        unevenness(&spectra([1000.0; 8]), SHAPE, &NEIGHBOURS, &mut hidden);
        let after = unevenness(&quiet, SHAPE, &NEIGHBOURS, &mut hidden)[10];
        assert!(after < 0.1 * before, "{after} {before}");
    }
}
