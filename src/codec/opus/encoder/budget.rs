//! Where a frame's bits go: the trim and the boosts of single bands (RFC 6716,
//! section 5.3.4) that make the noise that is heard lowest.
//!
//! The format's own allocation is run with one setting after the other, and what
//! it gives each band is turned into the noise to expect there.

use super::celt::{boost_step, write_boosts, AllocationWriter};
use super::ear::BandWeight;
use super::pvq::largest;
use super::range::RangeEncoder;
use crate::codec::opus::celt::allocation::{allocate, Allocation, Request};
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

impl Budget<'_> {
    fn outcome(&self, division: &Division) -> Outcome {
        let mut range = self.range.clone();
        let allocation = self.allocate(&mut range, division);
        let mut outcome = Outcome { cost: 0.0, gains: [0.0; BANDS] };
        for band in self.shape.start..self.shape.end {
            let width = BAND_EDGES[band + 1] - BAND_EDGES[band];
            let bins = (BIT as usize * self.shape.channels * width) << self.shape.lm;
            let per_bin = 1.0 / bins as f32;
            let bits = allocation.shape[band] as f32;
            let step = boost_step(self.shape, band) as f32;
            let cost = noise_cost(&self.weights[band], bits * per_bin);
            let boosted = noise_cost(&self.weights[band], (bits + step) * per_bin);
            outcome.cost += cost;
            outcome.gains[band] = (cost - boosted) / step;
        }
        outcome
    }

    fn allocate(&self, range: &mut RangeEncoder, division: &Division) -> Allocation {
        let frame_bits = range.total_bits() * BIT;
        let (boosts, _) = write_boosts(range, self.shape, self.caps, &division.boosts);
        // The trim takes up to seven bits, on average about three.
        let request = Request {
            total: frame_bits - range.tell_frac() - 3 * BIT,
            boosts: &boosts,
            trim: division.trim,
            caps: self.caps,
        };
        let mut writer = AllocationWriter {
            range,
            shape: self.shape,
            last_end: self.last_end,
            intensity: self.intensity,
            dual_stereo: self.dual_stereo,
        };
        allocate(self.shape, &request, &mut writer)
    }

    /// Looks for the best division: first the trim, then one boost after the other
    /// where it helps most, then the trim again. `effort` is how many bands are
    /// tried for each boost.
    pub(super) fn divide(&self, effort: usize) -> Division {
        let mut best = Division { boosts: [0; BANDS], trim: self.last_trim };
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

    fn improve_trim(&self, best: &mut Division, lowest: &mut Outcome) {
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

/// The cost of the noise in a band that has `bits` for each of its bins.
///
/// The decoder gives every band its full energy, so what counts is only how well
/// the direction is met. With `c` the cosine between the shapes, the noise is
/// `2 - 2c` of the energy, and `1 - c^2` falls by a factor of four for every bit
/// in theory, and somewhat less here, where angles and signs take their part.
fn noise_cost(weight: &BandWeight, bits: f32) -> f32 {
    let missed = (-2.0 * BITS_USED * bits).exp2();
    let noise = 2.0 - 2.0 * (1.0 - missed).max(0.0).sqrt();
    weight.noise * noise + (weight.apart * noise).min(weight.most_apart)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::opus::celt::allocation::band_caps;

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
            assert!(budget.outcome(&division).cost <= budget.outcome(&plain).cost);
            budget.allocate(&mut range.clone(), &division).shape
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
