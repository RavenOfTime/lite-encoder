//! The time-frequency resolution of each band (RFC 6716, section 5.3.6): the one
//! in which the band's energy sits in the fewest places.
//!
//! As the RFC describes it, the measure is the sum of absolute values, and the
//! choice weighs it against the bits that a change from band to band takes.

use super::bands::change_resolution;
use crate::codec::opus::celt::pvq::MAX_BAND;
use crate::codec::opus::celt::tables::BAND_EDGES;
use crate::codec::opus::celt::{Shape, BANDS, MAX_FRAME, RESOLUTION};

/// Which bands change their resolution, and by which of the two tables.
#[derive(Clone, Copy)]
pub(super) struct Flags {
    pub(super) flags: [bool; BANDS],
    pub(super) select: bool,
    /// What it takes, in bits; only good for comparing.
    cost: f32,
    /// The square of each band's sum of absolute values, per bin and channel: the
    /// noise at a given number of bits is about in proportion to it.
    pub(super) spread: [f32; BANDS],
}

/// `spectra` have bands with a norm of 1. `rate` is about how many bits there are
/// for each bin.
pub(super) fn choose(
    spectra: &[[f32; MAX_FRAME]; 2],
    shape: Shape,
    transient: bool,
    rate: f32,
) -> Flags {
    let blocks = if transient { 1 << shape.lm } else { 1 };
    let tables = &RESOLUTION[shape.lm][usize::from(transient)];
    // What each band costs at each resolution, from -3 to 3.
    let mut costs = [[f32::NAN; 7]; BANDS];
    let mut sums = [[0.0; 7]; BANDS];
    for band in shape.start..shape.end {
        let bins = BAND_EDGES[band] << shape.lm..BAND_EDGES[band + 1] << shape.lm;
        let size = bins.len();
        // Fewer places only save bits where bits are spent.
        let weight = (size * shape.channels) as f32 * rate.min(1.0);
        for &resolution in tables.iter().flatten() {
            let cost = &mut costs[band][(resolution + 3) as usize];
            if !cost.is_nan() {
                continue;
            }
            let mut sum = 0.0;
            for spectrum in &spectra[..shape.channels] {
                let mut copy = [0.0f32; MAX_BAND];
                let copy = &mut copy[..size];
                copy.copy_from_slice(&spectrum[bins.clone()]);
                if size > 1 {
                    change_resolution(copy, blocks, i32::from(resolution));
                }
                sum += copy.iter().map(|x| x.abs()).sum::<f32>();
            }
            sum /= ((size * shape.channels * shape.channels) as f32).sqrt();
            sums[band][(resolution + 3) as usize] = sum;
            *cost = weight * (sum + 1e-9).log2();
        }
    }
    let choices = [false, true].map(|select| best_path(&costs, shape, transient, select));
    let [first, second] = choices;
    let mut best = if second.cost < first.cost { second } else { first };
    for band in shape.start..shape.end {
        let table = &tables[usize::from(best.select)];
        let resolution = table[usize::from(best.flags[band])];
        best.spread[band] = sums[band][(resolution + 3) as usize].powi(2);
    }
    best
}

/// The cheapest flags for one table: Viterbi's algorithm with two states.
fn best_path(costs: &[[f32; 7]; BANDS], shape: Shape, transient: bool, select: bool) -> Flags {
    let table = &RESOLUTION[shape.lm][usize::from(transient)][usize::from(select)];
    // A flag that differs from the one before takes about this many bits, against
    // next to nothing.
    let change = if transient { 4.0 } else { 5.0 };
    let mut from = [[false; 2]; BANDS];
    let mut totals = [0.0, change - 1.0];
    for band in shape.start..shape.end {
        let before = totals;
        for flag in 0..2 {
            let switched = before[1 - flag] + change;
            let changes = band > shape.start && switched < before[flag];
            from[band][flag] = changes;
            let cost = costs[band][(table[flag] + 3) as usize];
            totals[flag] = cost + if changes { switched } else { before[flag] };
        }
    }
    let mut flag = usize::from(totals[1] < totals[0]);
    let cost = totals[flag];
    let mut flags = [false; BANDS];
    for band in (shape.start..shape.end).rev() {
        flags[band] = flag == 1;
        if from[band][flag] {
            flag = 1 - flag;
        }
    }
    Flags { flags, select, cost, spread: [0.0; BANDS] }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHAPE: Shape = Shape { start: 0, end: BANDS, lm: 3, channels: 1 };

    /// Bands with a norm of 1 whose energy is where `place` says.
    fn spectra(place: impl Fn(usize) -> bool) -> [[f32; MAX_FRAME]; 2] {
        let mut spectra = [[0.0; MAX_FRAME]; 2];
        for band in 0..BANDS {
            let bins = BAND_EDGES[band] << 3..BAND_EDGES[band + 1] << 3;
            let count = bins.clone().filter(|&bin| place(bin)).count();
            for bin in bins.filter(|&bin| place(bin)) {
                spectra[0][bin] = 1.0 / (count as f32).sqrt();
            }
        }
        spectra
    }

    #[test]
    fn tones_get_fine_frequencies_and_clicks_fine_times() {
        let changes = |spectra: &[[f32; MAX_FRAME]; 2], transient: bool| {
            let found = choose(spectra, SHAPE, transient, 1.0);
            let table = &RESOLUTION[3][usize::from(transient)][usize::from(found.select)];
            let change = found.flags.map(|flag| table[usize::from(flag)]);
            (change, found.spread)
        };
        // A line per band in a long block stays as it is.
        let (change, spread) = changes(&spectra(|bin| bin % 8 == 3), false);
        assert_eq!(change, [0; BANDS]);
        assert!(spread[20] < 0.2);
        // All bins of a long block alike are one moment.
        let (change, _) = changes(&spectra(|_| true), false);
        assert_eq!(change, [-3; BANDS]);
        // The same bin in all short blocks is a steady tone, one block of eight a
        // click.
        let (change, _) = changes(&spectra(|bin| bin / 8 % 4 == 0), true);
        assert_eq!(change, [3; BANDS]);
        let (change, _) = changes(&spectra(|bin| bin % 8 == 5), true);
        assert!(change[8..].iter().all(|&change| change <= 0));
    }
}
