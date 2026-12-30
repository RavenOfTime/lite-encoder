//! Where a frame's bits go: the trim and the boosts of single bands (RFC 6716,
//! section 5.3.4) that make the noise that is heard lowest.
//!
//! The format's own allocation is run with one setting after the other, and what
//! it gives each band is turned into the noise to expect there.

use std::sync::OnceLock;

use super::celt::{boost_step, write_boosts, AllocationWriter};
use super::ear::BandWeight;
use super::pvq::largest;
use super::range::{Choices, Counter, RangeEncoder};
use crate::codec::opus::celt::allocation::{allocate_from, Allocation, Table};
use crate::codec::opus::celt::tables::BAND_EDGES;
use crate::codec::opus::celt::{Shape, BANDS, BIT};

/// The most boosts in a frame, and the cost that one more must leave of what it was.
const MOST_BOOSTS: usize = 24;
const WORTH_A_BOOST: f32 = 0.998;

/// The part of a band's bits that lowers its noise as theory has it.
pub(super) const BITS_USED: f32 = 0.8;

/// How to divide a frame's bits.
#[derive(Clone, Copy)]
pub(super) struct Division {
    /// Steps of extra bits by band.
    pub(super) boosts: [i32; BANDS],
    pub(super) trim: i32,
}

/// What the allocation starts from.
pub(super) struct Budget<'a> {
    /// The encoder as it is before the boosts are written.
    pub(super) range: &'a RangeEncoder,
    pub(super) shape: Shape,
    pub(super) caps: &'a [i32; BANDS],
    /// Where the last frame's coded bands ended.
    pub(super) last_end: usize,
    /// The last frame's trim, where the search begins.
    pub(super) last_trim: i32,
    pub(super) intensity: usize,
    pub(super) dual_stereo: bool,
    pub(super) weights: &'a [BandWeight; BANDS],
}

/// What a division gives.
struct Outcome {
    /// The cost of all noise.
    cost: f32,
    /// What the noise in each band would cost less with one more boost there, per
    /// bit.
    gains: [f32; BANDS],
}

/// A search for the best division: all that stays the same from trial to trial.
struct Search<'a> {
    budget: &'a Budget<'a>,
    range: Counter,
    /// For the trim that is tried last.
    table: (i32, Table),
    noise: &'static NoiseTable,
    /// A boost's bits by band.
    steps: [i32; BANDS],
}

impl<'a> Search<'a> {
    fn new(budget: &'a Budget<'a>) -> Self {
        let Budget { shape, caps, last_trim: trim, .. } = *budget;
        Search {
            budget,
            range: Counter::new(budget.range),
            table: (trim, Table::new(shape, trim, caps)),
            noise: NoiseTable::get(shape),
            steps: std::array::from_fn(|band| boost_step(shape, band)),
        }
    }

    fn outcome(&mut self, division: &Division) -> Outcome {
        let allocation = self.allocate(division);
        let mut outcome = Outcome { cost: 0.0, gains: [0.0; BANDS] };
        let bands = self.budget.shape.start..self.budget.shape.end;
        let mut noise = [[0.0; BANDS]; 2];
        for band in bands.clone() {
            let bits = allocation.shape[band];
            noise[0][band] = self.noise.at(band, bits);
            noise[1][band] = self.noise.at(band, bits + self.steps[band]);
        }
        for band in bands {
            let weight = &self.budget.weights[band];
            let cost = noise_cost(weight, noise[0][band]);
            let boosted = noise_cost(weight, noise[1][band]);
            outcome.cost += cost;
            outcome.gains[band] = (cost - boosted) / self.steps[band] as f32;
        }
        outcome
    }

    fn allocate(&mut self, division: &Division) -> Allocation {
        let Budget { shape, caps, last_end, intensity, dual_stereo, .. } = *self.budget;
        if division.trim != self.table.0 {
            self.table = (division.trim, Table::new(shape, division.trim, caps));
        }
        let mut range = self.range.clone();
        let range = &mut range;
        let (boosts, _) = write_boosts(range, shape, caps, &division.boosts);
        // The trim takes up to seven bits, on average about three.
        let total = range.total_bits() * BIT - range.tell_frac() - 3 * BIT;
        let mut writer = AllocationWriter { range, shape, last_end, intensity, dual_stereo };
        allocate_from(&self.table.1, total, &boosts, &mut writer)
    }

    /// Looks for the best division: first the trim, then one boost after the other
    /// where it helps most, then the trim again. `effort` is how many bands are
    /// tried for each boost.
    fn divide(&mut self, effort: usize) -> Division {
        let mut best = Division { boosts: [0; BANDS], trim: self.budget.last_trim };
        let mut lowest = self.outcome(&best);
        self.improve_trim(&mut best, &mut lowest);
        for _ in 0..MOST_BOOSTS {
            let mut gains = lowest.gains;
            let mut found = None;
            for _ in 0..effort {
                let band = largest(&gains);
                if gains[band] <= 0.0 {
                    break;
                }
                gains[band] = 0.0;
                let mut division = best;
                division.boosts[band] += 1;
                let outcome = self.outcome(&division);
                if outcome.cost < lowest.cost * WORTH_A_BOOST {
                    (lowest, found) = (outcome, Some(division));
                }
            }
            match found {
                Some(division) => best = division,
                None => break,
            }
        }
        if best.boosts != [0; BANDS] {
            self.improve_trim(&mut best, &mut lowest);
        }
        best
    }

    fn improve_trim(&mut self, best: &mut Division, lowest: &mut Outcome) {
        for direction in [-1, 1] {
            loop {
                let trim = best.trim + direction;
                if !(0..=10).contains(&trim) {
                    break;
                }
                let division = Division { trim, ..*best };
                let outcome = self.outcome(&division);
                if outcome.cost >= lowest.cost {
                    break;
                }
                (*best, *lowest) = (division, outcome);
            }
        }
    }
}

impl Budget<'_> {
    /// The best division. `effort` is how many bands are tried for each boost.
    pub(super) fn divide(&self, effort: usize) -> Division {
        Search::new(self).divide(effort)
    }
}

/// The cost of `noise` in a band.
#[inline(always)]
fn noise_cost(weight: &BandWeight, noise: f32) -> f32 {
    weight.noise * noise + (weight.apart * noise).min(weight.most_apart)
}

/// The noise in a band that has `bits` for each of its bins, as a part of the
/// band's energy.
///
/// The decoder gives every band its full energy, so what counts is only how well
/// the direction is met. With `c` the cosine between the shapes, the noise is
/// `2 - 2c` of the energy, and `1 - c^2` falls by a factor of four for every bit
/// in theory, and somewhat less here, where angles and signs take their part.
fn noise(bits: f32) -> f32 {
    let missed = (-2.0 * BITS_USED * bits).exp2();
    2.0 - 2.0 * (1.0 - missed).max(0.0).sqrt()
}

/// [`noise`] for all bands of one kind of frame, by their bits. Working it out
/// each time took longer than all else in the search.
struct NoiseTable {
    /// One in so many 1/8 bits, by band.
    per_bin: [f32; BANDS],
    /// Where each band's numbers are in `noise`. Bands of the same width share
    /// them.
    places: [(usize, usize); BANDS],
    noise: Vec<f32>,
}

impl NoiseTable {
    /// The numbers go up to so many bits per bin, which is more than most frames
    /// have.
    const MOST: usize = 5;

    fn get(shape: Shape) -> &'static NoiseTable {
        static TABLES: [[OnceLock<NoiseTable>; 4]; 2] = [const { [const { OnceLock::new() }; 4] }; 2];
        TABLES[shape.channels - 1][shape.lm].get_or_init(|| NoiseTable::new(shape))
    }

    fn new(shape: Shape) -> Self {
        let bins = |band: usize| {
            let width = BAND_EDGES[band + 1] - BAND_EDGES[band];
            (BIT as usize * shape.channels * width) << shape.lm
        };
        let mut table = NoiseTable {
            per_bin: std::array::from_fn(|band| 1.0 / bins(band) as f32),
            places: [(0, 0); BANDS],
            noise: Vec::new(),
        };
        for band in 0..BANDS {
            // The bands get wider all the way up.
            if band > 0 && bins(band) == bins(band - 1) {
                table.places[band] = table.places[band - 1];
                continue;
            }
            let (start, count) = (table.noise.len(), Self::MOST * bins(band));
            table.places[band] = (start, count);
            table.noise.extend((0..count).map(|bits| noise(bits as f32 * table.per_bin[band])));
        }
        table
    }

    #[inline(always)]
    fn at(&self, band: usize, bits: i32) -> f32 {
        let (start, count) = self.places[band];
        if (bits as usize) < count {
            self.noise[start + bits as usize]
        } else {
            noise(bits as f32 * self.per_bin[band])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::opus::celt::allocation::band_caps;

    #[test]
    fn the_noise_table_has_what_it_stands_for() {
        for (lm, channels) in [(0, 1), (3, 1), (3, 2)] {
            let shape = Shape { start: 0, end: BANDS, lm, channels };
            let table = NoiseTable::get(shape);
            for band in 0..BANDS {
                let bins = (channels * (BAND_EDGES[band + 1] - BAND_EDGES[band])) << lm;
                for bits in (0..60 * bins as i32).step_by(7) {
                    let per_bin = 1.0 / (BIT as usize * bins) as f32;
                    assert_eq!(table.at(band, bits), noise(bits as f32 * per_bin), "{band} {bits}");
                }
            }
        }
    }

    #[test]
    fn bits_go_where_noise_is_heard() {
        let shape = Shape { start: 0, end: BANDS, lm: 3, channels: 1 };
        let range = RangeEncoder::new(160);
        let caps = band_caps(shape);
        let bits = |weights: &[BandWeight; BANDS]| {
            let budget = Budget {
                range: &range,
                shape,
                caps: &caps,
                last_end: BANDS,
                last_trim: 5,
                intensity: BANDS,
                dual_stereo: false,
                weights,
            };
            let plain = Division { boosts: [0; BANDS], trim: 5 };
            let division = budget.divide(3);
            let mut search = Search::new(&budget);
            assert!(search.outcome(&division).cost <= search.outcome(&plain).cost);
            search.allocate(&division).shape
        };
        let weights = |heard: std::ops::Range<usize>| {
            std::array::from_fn(|band| BandWeight {
                noise: if heard.contains(&band) { 100.0 } else { 0.01 },
                ..BandWeight::default()
            })
        };
        let even = bits(&weights(0..BANDS));
        let low = bits(&weights(0..5));
        let one = bits(&weights(14..15));
        assert!((0..5).all(|band| low[band] > even[band]));
        assert!(one[14] > even[14] * 3 / 2);
    }
}
