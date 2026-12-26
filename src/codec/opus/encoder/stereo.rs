//! Whether the two channels of a frame are coded as mid and side or one by one
//! (RFC 6716, section 5.3.5).

use crate::codec::opus::celt::tables::BAND_EDGES;
use crate::codec::opus::celt::{Shape, MAX_FRAME};

/// The bands that decide.
const BANDS_COMPARED: usize = 13;

/// True if left and right by themselves are the simpler ones, by the RFC's
/// measure: the sum of absolute values, which grows with the entropy, for each
/// number that has to be coded. Mid and side need an angle on top in every band
/// that has more than two bins. The spectra's bands have a norm of 1.
pub(super) fn apart_is_simpler(spectra: &[[f32; MAX_FRAME]; 2], shape: Shape) -> bool {
    let end = shape.end.min(BANDS_COMPARED);
    let bins = BAND_EDGES[shape.start] << shape.lm..BAND_EDGES[end] << shape.lm;
    let count = 2 * bins.len();
    let [left, right] = spectra;
    let (mut apart, mut joint) = (0.0f32, 0.0f32);
    for (a, b) in left[bins.clone()].iter().zip(&right[bins]) {
        apart += a.abs() + b.abs();
        joint += ((a + b).abs() + (a - b).abs()) * std::f32::consts::FRAC_1_SQRT_2;
    }
    let angles = (shape.start..end)
        .filter(|&band| (BAND_EDGES[band + 1] - BAND_EDGES[band]) << shape.lm > 2)
        .count();
    joint * count as f32 > apart * (count + angles) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::opus::celt::BANDS;

    #[test]
    fn channels_with_nothing_in_common_are_coded_apart() {
        let shape = Shape { start: 0, end: BANDS, lm: 3, channels: 2 };
        let lines = |place: usize| std::array::from_fn(|bin| f32::from(u8::from(bin % 8 == place)));
        assert!(apart_is_simpler(&[lines(1), lines(6)], shape));
        assert!(!apart_is_simpler(&[lines(1), lines(1)], shape));
    }
}
