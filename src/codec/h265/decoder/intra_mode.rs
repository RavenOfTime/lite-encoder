//! Intra prediction modes of luma and chroma.
//!
//! Written from ITU-T H.265 (09/2023), clauses 8.4.2 and 8.4.3 (with
//! tables 8-2 and 8-3).

/// Names of table 8-1.
pub const INTRA_PLANAR: u8 = 0;
pub const INTRA_DC: u8 = 1;
const INTRA_ANGULAR10: u8 = 10;
const INTRA_ANGULAR26: u8 = 26;
const INTRA_ANGULAR34: u8 = 34;

/// How the luma mode of a prediction block is coded.
#[derive(Clone, Copy, Debug)]
pub enum CodedMode {
    /// `mpm_idx`.
    MostProbable(u8),
    /// `rem_intra_luma_pred_mode`.
    Remaining(u8),
}

/// `candModeList` from `candIntraPredModeA` (left) and
/// `candIntraPredModeB` (above), which are [`INTRA_DC`] where the
/// neighbour does not count (8.4.2, steps 2 and 3).
fn candidate_modes(left: u8, above: u8) -> [u8; 3] {
    if left == above {
        if left < 2 {
            [INTRA_PLANAR, INTRA_DC, INTRA_ANGULAR26]
        } else {
            // The directions on either side, going round at the ends.
            [left, 2 + (left + 29) % 32, 2 + (left - 2 + 1) % 32]
        }
    } else {
        let third = [INTRA_PLANAR, INTRA_DC, INTRA_ANGULAR26]
            .into_iter()
            .find(|&mode| mode != left && mode != above);
        [left, above, third.unwrap_or(INTRA_ANGULAR26)]
    }
}

/// `IntraPredModeY` (8.4.2, step 4).
pub fn luma_mode(coded: CodedMode, left: u8, above: u8) -> u8 {
    let mut candidates = candidate_modes(left, above);
    match coded {
        CodedMode::MostProbable(mpm_idx) => candidates[usize::from(mpm_idx.min(2))],
        CodedMode::Remaining(mut mode) => {
            candidates.sort_unstable();
            for candidate in candidates {
                mode += u8::from(mode >= candidate);
            }
            mode
        }
    }
}

/// `modeIdx` (table 8-2) from `intra_chroma_pred_mode` and the luma mode of
/// the prediction block, in 4:2:0 the coding unit's first one. It is
/// `IntraPredModeC`, but see [`in_half_columns`] for 4:2:2.
pub fn chroma_mode(intra_chroma_pred_mode: u8, luma_mode: u8) -> u8 {
    let mode = match intra_chroma_pred_mode {
        0 => INTRA_PLANAR,
        1 => INTRA_ANGULAR26,
        2 => INTRA_ANGULAR10,
        3 => INTRA_DC,
        _ => return luma_mode,
    };
    // A mode that value 4 already stands for would be coded twice.
    if mode == luma_mode { INTRA_ANGULAR34 } else { mode }
}

/// `IntraPredModeC` in 4:2:2 for a `modeIdx` (table 8-3). There a chroma sample
/// is twice as wide as it is high, and the same direction in the picture is
/// another one in the plane.
pub fn in_half_columns(mode_idx: u8) -> u8 {
    const MODE: [u8; 35] = [
        0, 1, 2, 2, 2, 2, 3, 5, 7, 8, 10, 12, 13, 15, 17, 18, 19, 20, //
        21, 22, 23, 23, 24, 24, 25, 25, 26, 27, 27, 28, 28, 29, 29, 30, 31,
    ];
    MODE[usize::from(mode_idx.min(INTRA_ANGULAR34))]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Table 8-3 gives the mode with the nearest angle, which is worked out here
    /// from the angles of table 8-5. Of two that are as near it is the one
    /// further from the axis.
    #[test]
    fn half_columns_keep_the_direction() {
        // From mode 2 to 18, and backwards from 34 to 18.
        const ANGLE: [i32; 17] = [32, 26, 21, 17, 13, 9, 5, 2, 0, -2, -5, -9, -13, -17, -21, -26, -32];
        let nearest = |angle: f64| {
            let distance = |i: &usize| (f64::from(ANGLE[*i]) - angle).abs();
            let from_the_middle = |i: &usize| std::cmp::Reverse(i.abs_diff(8));
            (0..17)
                .min_by(|a, b| {
                    let by_distance = distance(a).total_cmp(&distance(b));
                    by_distance.then(from_the_middle(a).cmp(&from_the_middle(b)))
                })
                .unwrap() as u8
        };
        for mode in 2..35 {
            let expected = if mode < 18 {
                // So many 32nds of a row for each column, which is two now.
                let angle = 2. * f64::from(ANGLE[usize::from(mode) - 2]);
                if angle < -32. {
                    34 - nearest(32. * 32. / angle)
                } else {
                    2 + nearest(angle)
                }
            } else {
                // So many 32nds of a column for each row.
                34 - nearest(f64::from(ANGLE[34 - usize::from(mode)]) / 2.)
            };
            assert_eq!(in_half_columns(mode), expected, "{mode}");
        }
        assert_eq!([0, 1].map(in_half_columns), [0, 1]);
    }

    #[test]
    fn candidates_are_three_different_modes() {
        for left in 0..35 {
            for above in 0..35 {
                let [a, b, c] = candidate_modes(left, above);
                assert!(a != b && b != c && a != c, "{left}, {above}: {a}, {b}, {c}");
                assert!(a < 35 && b < 35 && c < 35);
            }
        }
        assert_eq!(candidate_modes(0, 0), [0, 1, 26]);
        assert_eq!(candidate_modes(1, 1), [0, 1, 26]);
        assert_eq!(candidate_modes(2, 2), [2, 33, 3]);
        assert_eq!(candidate_modes(34, 34), [34, 33, 3]);
        assert_eq!(candidate_modes(20, 20), [20, 19, 21]);
        assert_eq!(candidate_modes(20, 5), [20, 5, 0]);
        assert_eq!(candidate_modes(0, 20), [0, 20, 1]);
        assert_eq!(candidate_modes(1, 0), [1, 0, 26]);
    }

    #[test]
    fn every_mode_can_be_coded_in_exactly_one_way() {
        for (left, above) in [(0, 0), (1, 7), (26, 26), (33, 34), (2, 2), (0, 1)] {
            let mut coded: Vec<u8> = (0..3)
                .map(|i| luma_mode(CodedMode::MostProbable(i), left, above))
                .chain((0..32).map(|rem| luma_mode(CodedMode::Remaining(rem), left, above)))
                .collect();
            coded.sort_unstable();
            assert!(coded.into_iter().eq(0..35), "{left}, {above}");
        }
    }

    #[test]
    fn chroma_modes_are_those_of_the_table() {
        let row = |coded| [0, 26, 10, 1, 17].map(|luma| chroma_mode(coded, luma));
        assert_eq!(row(0), [34, 0, 0, 0, 0]);
        assert_eq!(row(1), [26, 34, 26, 26, 26]);
        assert_eq!(row(2), [10, 10, 34, 10, 10]);
        assert_eq!(row(3), [1, 1, 1, 34, 1]);
        assert_eq!(row(4), [0, 26, 10, 1, 17]);
    }
}
