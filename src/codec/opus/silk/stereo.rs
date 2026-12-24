//! SILK's stereo (RFC 6716, sections 4.2.7.1, 4.2.7.2 and 4.2.8): mid and side,
//! the side being predicted from the mid.

use super::fixed::{mul16, round_shift, saturate16};
use super::tables::{MID_ONLY_ICDF, STEREO_JOINT_ICDF, STEREO_WEIGHTS};
use crate::codec::opus::range::RangeDecoder;

/// The new weights fade in over 8 ms.
const FADE_MS: usize = 8;

/// The weights of the low-passed and of the whole mid channel, in Q13.
pub(super) type Weights = [i32; 2];

/// Section 4.2.7.1.
pub(super) fn read_weights(range: &mut RangeDecoder) -> Weights {
    const UNIFORM_3: [u8; 3] = [171, 85, 0];
    const UNIFORM_5: [u8; 5] = [205, 154, 102, 51, 0];
    let joint = range.symbol(&STEREO_JOINT_ICDF, 8);
    let [low, whole] = [joint / 5, joint % 5].map(|coarse| {
        let index = 3 * coarse + range.symbol(&UNIFORM_3, 8);
        let part = range.symbol(&UNIFORM_5, 8) as i32;
        let start = i32::from(STEREO_WEIGHTS[index]);
        // A tenth of the way to the next one.
        let step = mul16(i32::from(STEREO_WEIGHTS[index + 1]) - start, 6554);
        start + step * (2 * part + 1)
    });
    [low - whole, whole]
}

/// Section 4.2.7.2: the side channel has no frame.
pub(super) fn read_mid_only(range: &mut RangeDecoder) -> bool {
    range.symbol(&MID_ONLY_ICDF, 8) == 1
}

/// What the unmixing remembers.
#[derive(Clone, Default)]
pub(super) struct Unmixer {
    /// The last frame's weights.
    pub(super) weights: Weights,
    /// The last two samples of mid and side.
    pub(super) mid: [i16; 2],
    pub(super) side: [i16; 2],
}

impl Unmixer {
    /// Turns mid and side into left and right. Both have two samples from the
    /// frame before at the start, and the result lags one sample behind: it goes
    /// from index 1 to the last but one.
    pub(super) fn unmix(
        &mut self,
        mid: &mut [i16],
        side: &mut [i16],
        weights: Weights,
        rate: usize,
    ) {
        self.keep_mid(mid);
        side[..2].copy_from_slice(&self.side);
        self.side.copy_from_slice(&side[side.len() - 2..]);

        let fade = FADE_MS * rate;
        let part = (1 << 16) / fade as i32;
        let step: Weights = std::array::from_fn(|i| {
            let change = (weights[i] - self.weights[i]) as i16;
            round_shift(i32::from(change) * part, 16)
        });
        let mut current = self.weights;
        for n in 0..mid.len() - 2 {
            if n < fade {
                current = [current[0] + step[0], current[1] + step[1]];
            } else {
                current = weights;
            }
            let [before, now, after] = [mid[n], mid[n + 1], mid[n + 2]].map(i32::from);
            let low = (before + after + 2 * now) << 9;
            let predicted = (i32::from(side[n + 1]) << 8)
                + mul16(low, current[0] as i16)
                + mul16(now << 11, current[1] as i16);
            side[n + 1] = saturate16(round_shift(predicted, 8));
        }
        self.weights = weights;
        let last = mid.len() - 1;
        for (left, right) in mid[1..last].iter_mut().zip(&mut side[1..last]) {
            let (m, s) = (i32::from(*left), i32::from(*right));
            *left = saturate16(m + s);
            *right = saturate16(m - s);
        }
    }

    /// For a mono frame: only the mid channel's delay.
    pub(super) fn keep_mid(&mut self, mid: &mut [i16]) {
        mid[..2].copy_from_slice(&self.mid);
        self.mid.copy_from_slice(&mid[mid.len() - 2..]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn checksum(samples: &[i16]) -> u32 {
        samples
            .iter()
            .fold(0, |sum: u32, &x| sum.wrapping_mul(31).wrapping_add(u32::from(x as u16)))
    }

    /// The expected numbers are those of `silk_stereo_MS_to_LR` in the RFC's source
    /// code: the first samples, while the weights fade in, and a checksum of all.
    #[test]
    fn unmixing_matches_the_reference() {
        let mut unmixer = Unmixer::default();
        let expected = [
            (
                [-3000, 5000],
                [-1, 810, 962, 1118, 1275, 1432, 1340, 1506],
                [1, 1190, 1238, 1282, 1325, 1368, 1660, 1694],
                (677_497_535, 3_082_681_905),
            ),
            (
                [1200, -700],
                [1543, 614, 839, 1010, 1180, 1350, 1269, 1491],
                [857, 786, 761, 790, 820, 850, 1131, 1109],
                (3_267_418_661, 710_345_747),
            ),
        ];
        for (frame, (weights, left, right, sums)) in expected.into_iter().enumerate() {
            let mut mid = [0; 82];
            let mut side = [0; 82];
            for i in 0..80 {
                mid[2 + i] = 1000 + 100 * (i % 7) as i16 - 300 * frame as i16;
                side[2 + i] = 50 * (i % 5) as i16 - 200;
            }
            unmixer.unmix(&mut mid, &mut side, weights, 8);
            assert_eq!(mid[1..9], left);
            assert_eq!(side[1..9], right);
            assert_eq!((checksum(&mid[1..81]), checksum(&side[1..81])), sums);
            assert_eq!(unmixer.weights, weights);
        }
    }

    #[test]
    fn mono_frames_have_the_same_delay() {
        let mut unmixer = Unmixer::default();
        let mut mid = [0, 0, 1, 2, 3, 4];
        unmixer.keep_mid(&mut mid);
        assert_eq!(mid, [0, 0, 1, 2, 3, 4]);
        let mut mid = [0, 0, 5, 6, 7, 8];
        unmixer.keep_mid(&mut mid);
        assert_eq!(mid, [3, 4, 5, 6, 7, 8]);
    }

    #[test]
    fn loud_channels_are_clipped() {
        let mut unmixer = Unmixer::default();
        let (mut mid, mut side) = ([i16::MAX; 12], [i16::MAX; 12]);
        unmixer.unmix(&mut mid, &mut side, [0, 0], 8);
        assert_eq!((mid[5], side[5]), (i16::MAX, 0));
    }
}
