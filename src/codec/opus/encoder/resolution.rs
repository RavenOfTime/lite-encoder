//! The time-frequency resolution of each band (RFC 6716, section 5.3.6): the one
//! in which the band's energy sits in the fewest places.
//!
//! As the RFC describes it, the measure is the sum of absolute values, and the
//! choice weighs it against the bits that a change from band to band takes.

use std::hint::black_box;

use super::bands::change_resolution;
use crate::avx2::{self, Kernel};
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
    // Each one after 0 starts from the one before it or from 0.
    let mut resolutions = [0; 4];
    let mut count = 1;
    for resolution in [1, 2, 3, -1, -2, -3] {
        if tables.as_flattened().contains(&resolution) {
            resolutions[count] = i32::from(resolution);
            count += 1;
        }
    }
    let resolutions = &resolutions[..count];
    let found = avx2::run(Sums { spectra, shape, blocks, resolutions });
    for band in shape.start..shape.end {
        let size = (BAND_EDGES[band + 1] - BAND_EDGES[band]) << shape.lm;
        // Fewer places only save bits where bits are spent.
        let weight = (size * shape.channels) as f32 * rate.min(1.0);
        for (&resolution, [left, right]) in resolutions.iter().zip(found[band]) {
            let sum = (left + right) / ((size * shape.channels * shape.channels) as f32).sqrt();
            sums[band][(resolution + 3) as usize] = sum;
            costs[band][(resolution + 3) as usize] = weight * (sum + 1e-9).log2();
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

/// The sums of the absolute values of each band's bins in both channels, at up to
/// four `resolutions`.
struct Sums<'a> {
    spectra: &'a [[f32; MAX_FRAME]; 2],
    shape: Shape,
    blocks: usize,
    resolutions: &'a [i32],
}

/// Sums that are worked out side by side.
const LANES: usize = 8;

impl Kernel for Sums<'_> {
    type Output = [[[f32; 2]; 4]; BANDS];

    #[inline(always)]
    fn run(self) -> Self::Output {
        let Sums { spectra, shape, blocks, resolutions } = self;
        let Shape { start, end, lm, channels } = shape;
        let mut views = [[[0.0f32; MAX_FRAME]; 2]; 4];
        views[0] = *spectra;
        let all = BAND_EDGES[start] << lm..BAND_EDGES[end] << lm;
        for i in 1..resolutions.len() {
            let from = if resolutions[i - 1] * resolutions[i] > 0 { i - 1 } else { 0 };
            let (done, rest) = views.split_at_mut(i);
            let (from, source, to) = (resolutions[from], &done[from], resolutions[i]);
            for (view, source) in rest[0].iter_mut().zip(source).take(channels) {
                *view = *source;
                if blocks << -to.min(0) <= 1 << lm {
                    // The groups of bins that change together divide every band.
                    change_resolution(&mut view[all.clone()], blocks, from, to);
                    continue;
                }
                for band in start..end {
                    let bins = BAND_EDGES[band] << lm..BAND_EDGES[band + 1] << lm;
                    change_resolution(&mut view[bins], blocks, from, to);
                }
            }
        }
        // The values of a sum are added in their order, which takes time; so all eight
        // sums go on together.
        let views = views.as_flattened();
        let mut sums = [[[0.0; 2]; 4]; BANDS];
        for band in start..end {
            let bins = BAND_EDGES[band] << lm..BAND_EDGES[band + 1] << lm;
            let mut totals = [0.0f32; LANES];
            let whole = bins.len() / LANES;
            for group in 0..whole {
                let mut rows = [[0.0; LANES]; LANES];
                for (row, view) in rows.iter_mut().zip(views) {
                    let Some(values) = view[bins.start + group * LANES..].first_chunk::<LANES>() else {
                        unreachable!("the bands end before the frame");
                    };
                    for (to, value) in row.iter_mut().zip(values) {
                        *to = value.abs();
                    }
                }
                // Kept in memory: the compiler would take the rows apart into numbers.
                for row in transpose(black_box(&rows)) {
                    for (total, value) in totals.iter_mut().zip(row) {
                        *total += value;
                    }
                }
            }
            for bin in bins.start + whole * LANES..bins.end {
                for (total, view) in totals.iter_mut().zip(views) {
                    *total += view[bin].abs();
                }
            }
            sums[band].as_flattened_mut().copy_from_slice(&totals);
        }
        sums
    }
}

/// Rows become columns, in steps for which there are instructions.
#[inline(always)]
pub(super) fn transpose(rows: &[[f32; LANES]; LANES]) -> [[f32; LANES]; LANES] {
    let mut twos = [[0.0; LANES]; LANES];
    for (to, [a, b]) in twos.as_chunks_mut::<2>().0.iter_mut().zip(rows.as_chunks::<2>().0) {
        to[0] = [a[0], b[0], a[1], b[1], a[4], b[4], a[5], b[5]];
        to[1] = [a[2], b[2], a[3], b[3], a[6], b[6], a[7], b[7]];
    }
    let mut fours = [[0.0; LANES]; LANES];
    for (to, [a, b, c, d]) in fours.as_chunks_mut::<4>().0.iter_mut().zip(twos.as_chunks::<4>().0) {
        to[0] = [a[0], a[1], c[0], c[1], a[4], a[5], c[4], c[5]];
        to[1] = [a[2], a[3], c[2], c[3], a[6], a[7], c[6], c[7]];
        to[2] = [b[0], b[1], d[0], d[1], b[4], b[5], d[4], d[5]];
        to[3] = [b[2], b[3], d[2], d[3], b[6], b[7], d[6], d[7]];
    }
    let mut columns = [[0.0; LANES]; LANES];
    let (first, second) = columns.split_at_mut(4);
    let (low, high) = fours.split_at(4);
    for (((first, second), a), b) in first.iter_mut().zip(second).zip(low).zip(high) {
        *first = [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]];
        *second = [a[4], a[5], a[6], a[7], b[4], b[5], b[6], b[7]];
    }
    columns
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

    /// Every sum is what it is when a band is turned and added up by itself, for
    /// all sizes of frames.
    #[test]
    fn sums_are_those_of_each_band_alone() {
        let mut seed = 3u32;
        let spectra: [[f32; MAX_FRAME]; 2] = std::array::from_fn(|_| {
            std::array::from_fn(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed as i32 >> 16) as f32 / 32768.0
            })
        });
        let orders: [&[i32]; 4] = [&[0, -1, -2, -3], &[0, -2, -3], &[0, 1, 2, 3], &[0, 1, 3, -1]];
        for lm in 0..4 {
            for (resolutions, long) in orders.into_iter().zip([true, true, false, false]) {
                let blocks = if long { 1 } else { 1 << lm };
                // Blocks can be joined as long as there are two.
                if resolutions.iter().any(|&resolution| 1 << resolution.max(0) > blocks) {
                    continue;
                }
                let shape = Shape { start: 0, end: BANDS, lm, channels: 2 };
                let sums = || Sums { spectra: &spectra, shape, blocks, resolutions };
                let found = avx2::run(sums());
                assert_eq!(found, sums().run());
                for band in 0..BANDS {
                    let bins = BAND_EDGES[band] << lm..BAND_EDGES[band + 1] << lm;
                    for (i, &resolution) in resolutions.iter().enumerate() {
                        for channel in 0..2 {
                            let mut copy = spectra[channel][bins.clone()].to_vec();
                            change_resolution(&mut copy, blocks, 0, resolution);
                            let sum: f32 = copy.iter().map(|value| value.abs()).sum();
                            assert_eq!(found[band][i][channel], sum, "{lm} {blocks} {band} {resolution}");
                        }
                    }
                }
            }
        }
    }
}
