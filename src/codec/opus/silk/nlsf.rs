//! Line spectral frequencies (RFC 6716, section 4.2.7.5): two stages of vectors
//! and a step that keeps the frequencies apart (with RFC 8251, section 7).
//!
//! Frequencies are in Q15: 32768 is half the sample rate.

use super::fixed::{mul16, round_shift, square_root};
use super::lpc::MAX_ORDER;
use super::tables::{
    NARROW_FIRST, NARROW_FIRST_ICDF, NARROW_MIN_DISTANCE, NARROW_PREDICTION, NARROW_SECOND_ICDF,
    NARROW_SELECT, NLSF_EXTENSION_ICDF, WIDE_FIRST, WIDE_FIRST_ICDF, WIDE_MIN_DISTANCE,
    WIDE_PREDICTION, WIDE_SECOND_ICDF, WIDE_SELECT,
};
use crate::codec::opus::range::RangeDecoder;

/// Frequencies in rising order. The first `order` are used.
pub(super) type Nlsf = [i16; MAX_ORDER];

/// The vectors of one bandwidth.
pub(super) struct Codebook {
    pub(super) order: usize,
    /// One step of the second stage, in Q16.
    step: i32,
    first: fn(usize) -> &'static [u8],
    first_icdf: &'static [[u8; 32]; 2],
    select: fn(usize) -> &'static [u8],
    second_icdf: &'static [[u8; 9]; 8],
    prediction: fn(usize) -> &'static [u8],
    min_distance: &'static [i16],
}

/// Narrow and medium band.
pub(super) static NARROW: Codebook = Codebook {
    order: 10,
    step: 11796,
    first: |index| &NARROW_FIRST[index],
    first_icdf: &NARROW_FIRST_ICDF,
    select: |index| &NARROW_SELECT[index],
    second_icdf: &NARROW_SECOND_ICDF,
    prediction: |set| &NARROW_PREDICTION[set],
    min_distance: &NARROW_MIN_DISTANCE,
};

pub(super) static WIDE: Codebook = Codebook {
    order: 16,
    step: 9830,
    first: |index| &WIDE_FIRST[index],
    first_icdf: &WIDE_FIRST_ICDF,
    select: |index| &WIDE_SELECT[index],
    second_icdf: &WIDE_SECOND_ICDF,
    prediction: |set| &WIDE_PREDICTION[set],
    min_distance: &WIDE_MIN_DISTANCE,
};

/// What a frame says about its frequencies.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Indices {
    /// The vector of the first stage.
    first: u8,
    /// Steps of the second stage, -10 to 10.
    second: [i8; MAX_ORDER],
}

/// Second stage steps that need no extension.
const MAX_STEP: i32 = 4;

impl Codebook {
    /// Sections 4.2.7.5.1 and 4.2.7.5.2.
    pub(super) fn read(&self, range: &mut RangeDecoder, voiced: bool) -> Indices {
        let first = range.symbol(&self.first_icdf[usize::from(voiced)], 8);
        let mut second = [0; MAX_ORDER];
        let codes = (self.select)(first)
            .iter()
            .flat_map(|&pair| [pair >> 1 & 7, pair >> 5]);
        for (step, code) in second.iter_mut().zip(codes) {
            let mut value = range.symbol(&self.second_icdf[usize::from(code)], 8) as i32;
            if value == 0 {
                value -= range.symbol(&NLSF_EXTENSION_ICDF, 8) as i32;
            } else if value == 2 * MAX_STEP {
                value += range.symbol(&NLSF_EXTENSION_ICDF, 8) as i32;
            }
            *step = (value - MAX_STEP) as i8;
        }
        Indices {
            first: first as u8,
            second,
        }
    }

    /// Section 4.2.7.5.3: the frequencies those indices stand for.
    pub(super) fn dequantise(&self, indices: &Indices) -> Nlsf {
        let order = self.order;
        let index = usize::from(indices.first);
        let first = (self.first)(index);
        let select = (self.select)(index);

        // The second stage, in Q10: each coefficient is predicted from the one
        // above it.
        let mut correction = [0i32; MAX_ORDER];
        let mut above = 0;
        for i in (0..order).rev() {
            let pair = select[i / 2];
            let set = if i % 2 == 0 { pair & 1 } else { pair >> 4 & 1 };
            // There is nothing above the last one.
            let weight = (self.prediction)(usize::from(set)).get(i).copied().unwrap_or(0);
            let predicted = (above * i32::from(weight)) >> 8;
            // The steps are a little closer to zero than whole numbers.
            let mut step = i32::from(indices.second[i]) << 10;
            step -= 102 * step.signum();
            above = predicted + mul32_16(step, self.step);
            correction[i] = above;
        }

        // The weight of a frequency is higher the closer its neighbours are; its
        // correction is divided by the root of it.
        let base = |i: usize| i32::from(first[i]) << 7;
        let mut nlsf = [0i16; MAX_ORDER];
        let mut below = (1 << 17) / base(0).max(1);
        for i in 0..order {
            let next = if i + 1 < order { base(i + 1) } else { 1 << 15 };
            let above = (1 << 17) / (next - base(i)).max(1);
            let weight = square_root((below + above).min(i32::from(i16::MAX)) << 16);
            let value = base(i) + (correction[i] << 14) / weight;
            nlsf[i] = value.clamp(0, i32::from(i16::MAX)) as i16;
            below = above;
        }
        self.keep_apart(&mut nlsf[..order]);
        nlsf
    }

    /// Section 4.2.7.5.4: moves the two frequencies that are closest to each
    /// other apart, until all have the least distance the codebook asks for.
    fn keep_apart(&self, nlsf: &mut [i16]) {
        let order = nlsf.len();
        let least: [i32; MAX_ORDER + 1] =
            std::array::from_fn(|i| self.min_distance.get(i).map_or(0, |&d| i32::from(d)));
        for _ in 0..20 {
            // The gap before each frequency, and after the last, less what it
            // must be.
            let (mut worst, mut smallest) = (0, i32::MAX);
            for i in 0..=order {
                let low = if i > 0 { i32::from(nlsf[i - 1]) } else { 0 };
                let high = if i < order { i32::from(nlsf[i]) } else { 1 << 15 };
                let gap = high - low - least[i];
                if gap < smallest {
                    (worst, smallest) = (i, gap);
                }
            }
            if smallest >= 0 {
                return;
            }
            if worst == 0 {
                nlsf[0] = least[0] as i16;
            } else if worst == order {
                nlsf[order - 1] = ((1 << 15) - least[order]) as i16;
            } else {
                // Keep their centre, as far as the others leave room.
                let half = least[worst] >> 1;
                let lowest = least[..worst].iter().sum::<i32>() + half;
                let highest = (1 << 15) - least[worst + 1..=order].iter().sum::<i32>() - half;
                let sum = i32::from(nlsf[worst - 1]) + i32::from(nlsf[worst]);
                let centre = round_shift(sum, 1).max(lowest).min(highest);
                nlsf[worst - 1] = (centre - half) as i16;
                nlsf[worst] = nlsf[worst - 1] + least[worst] as i16;
            }
        }

        // That did not settle: sort them, and push them apart from both ends.
        nlsf.sort_unstable();
        nlsf[0] = nlsf[0].max(least[0] as i16);
        for i in 1..order {
            // RFC 8251, section 7: without saturation this could wrap round.
            nlsf[i] = nlsf[i].max(nlsf[i - 1].saturating_add(least[i] as i16));
        }
        nlsf[order - 1] = nlsf[order - 1].min(((1 << 15) - least[order]) as i16);
        for i in (0..order - 1).rev() {
            nlsf[i] = nlsf[i].min(nlsf[i + 1] - least[i + 1] as i16);
        }
    }
}

/// `a * b / 2^16` for a step size `b` that fits in 16 bits.
fn mul32_16(a: i32, b: i32) -> i32 {
    mul16(a, b as i16)
}

#[cfg(test)]
mod tests {
    use super::super::fixed::next_random;
    use super::super::lpc;
    use super::*;

    fn indices(first: u8, second: &[i8]) -> Indices {
        let mut indices = Indices { first, ..Indices::default() };
        indices.second[..second.len()].copy_from_slice(second);
        indices
    }

    /// The expected numbers in these tests are those of `silk_NLSF_decode`,
    /// `silk_NLSF2A` and `silk_NLSF_stabilize` in the RFC's source code.
    #[test]
    fn wide_band_matches_the_reference() {
        let indices = indices(9, &[1, -2, 0, 3, 0, -1, 2, 0, 0, 1, -3, 0, 5, -1, 0, 2]);
        let nlsf = WIDE.dequantise(&indices);
        assert_eq!(
            nlsf,
            [
                1707, 2915, 7168, 9948, 9951, 11834, 15249, 15625, 17700, 19808, 20894, 26008,
                28114, 28123, 29901, 32421,
            ]
        );
        assert_eq!(
            lpc::from_nlsf(&nlsf),
            [
                -3888, -436, -1897, 334, 2395, 670, 3069, 2456, -205, 71, -2898, -2192, 391, -484,
                -508, 97,
            ]
        );
    }

    #[test]
    fn narrow_band_matches_the_reference() {
        let nlsf = NARROW.dequantise(&indices(21, &[0, 2, -1, 0, -4, 1, 0, 3, -1, 0]));
        assert_eq!(
            nlsf[..10],
            [
                3409, 4638, 6948, 10677, 11303, 18531, 20978, 25158, 25161, 28032,
            ]
        );
        assert_eq!(
            lpc::from_nlsf(&nlsf[..10])[..10],
            [
                2474, 723, 504, -2993, 1706, 713, -574, -1084, -1203, 1863,
            ]
        );
    }

    #[test]
    fn crowded_frequencies_are_pushed_apart() {
        // Steps that move every pair together, or past each other.
        let steps: [i8; 16] = std::array::from_fn(|i| if i % 2 == 0 { 9 } else { -9 });
        let nlsf = WIDE.dequantise(&indices(3, &steps));
        assert_eq!(
            nlsf,
            [
                2419, 2422, 5588, 5591, 8763, 8766, 12758, 12772, 16671, 16681, 20617, 20620,
                24143, 24152, 26358, 26361,
            ]
        );
        assert_eq!(
            lpc::from_nlsf(&nlsf),
            [
                7558, -10803, 14452, -19196, 22935, -26545, 28482, -29346, 28472, -26528, 22905,
                -19158, 14423, -10776, 7527, -4079,
            ]
        );
    }

    #[test]
    fn keeps_the_least_distances() {
        let mut nlsf = [3000, 2900, 2950, 9000, 9010, 9020, 20000, 32700, 32760, 32767];
        NARROW.keep_apart(&mut nlsf);
        assert_eq!(nlsf, [2948, 2951, 2957, 9000, 9010, 9020, 20000, 32301, 32304, 32307]);
        // All below the lowest place there is.
        let mut nlsf = [-300, -200, 10, 20, 30, 40, 50, 60, 70, 80];
        NARROW.keep_apart(&mut nlsf);
        assert_eq!(nlsf, [250, 253, 259, 262, 265, 268, 272, 275, 278, 281]);
        // All at the top: 20 rounds are not enough then, and they are sorted.
        let mut nlsf = [32767; 10];
        NARROW.keep_apart(&mut nlsf);
        assert_eq!(
            nlsf,
            [32276, 32279, 32285, 32288, 32291, 32294, 32298, 32301, 32304, 32307]
        );
    }

    #[test]
    fn any_frequencies_give_a_stable_filter() {
        let mut seed = 5;
        let mut random = || {
            seed = next_random(seed);
            (seed >> 16) as i16 & 0x7fff
        };
        for round in 0..2000 {
            let codebook = if round % 2 == 0 { &NARROW } else { &WIDE };
            let mut nlsf: Nlsf = std::array::from_fn(|_| random() >> (round / 100 % 12));
            let nlsf = &mut nlsf[..codebook.order];
            codebook.keep_apart(nlsf);
            assert!(nlsf.is_sorted_by(|a, b| a < b), "{nlsf:?}");
            let filter = lpc::from_nlsf(nlsf);
            // Section 4.2.7.5.8's limit.
            assert!(lpc::inverse_gain(&filter[..codebook.order]) >= 107_374, "{nlsf:?}");
        }
    }
}
