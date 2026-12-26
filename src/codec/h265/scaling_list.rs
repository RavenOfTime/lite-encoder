//! `scaling_list_data()`: the quantization matrices of an SPS or PPS.
//!
//! Written from ITU-T H.265 (09/2023), clauses 7.3.4 (syntax) and 7.4.5
//! (semantics, tables 7-5 and 7-6).

use super::bits::Bits;
use crate::Error;

/// `ScalingList` as clause 7.4.5 derives it: predicted lists are filled in,
/// so no reader has to know how a list was coded.
///
/// `sizeId` is 0 for 4x4 blocks up to 3 for 32x32 (table 7-3); `matrixId` is
/// `cIdx` for intra and `3 + cIdx` for inter coding units (table 7-4).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScalingList {
    /// `ScalingList[sizeId][matrixId][i]`, `i` along the up-right diagonal
    /// scan of the 4x4 (`sizeId` 0: 16 values) or 8x8 matrix (64 values).
    /// The 32x32 lists of `matrixId` 1, 2, 4 and 5, which only 4:4:4
    /// pictures use, are those of 16x16 (equation 7-50).
    pub list: [[[u8; 64]; 6]; 4],
    /// `scaling_list_dc_coef_minus8 + 8` for `sizeId` 2 and 3: the factor of
    /// the DC coefficient (equations 7-47, 7-49 and 7-51). For `sizeId` 0
    /// and 1 it is the first value of the list.
    pub dc: [[u8; 6]; 4],
}

/// Table 7-5, and the value every list starts with in table 7-6.
const FLAT: u8 = 16;

/// Table 7-6, `ScalingList[1..3][0..2]`.
const DEFAULT_INTRA: [u8; 64] = [
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 17, 16, 17, 16, 17, 18, //
    17, 18, 18, 17, 18, 21, 19, 20, 21, 20, 19, 21, 24, 22, 22, 24, //
    24, 22, 22, 24, 25, 25, 27, 30, 27, 25, 25, 29, 31, 35, 35, 31, //
    29, 36, 41, 44, 41, 36, 47, 54, 54, 47, 65, 70, 65, 88, 88, 115,
];

/// Table 7-6, `ScalingList[1..3][3..5]`.
const DEFAULT_INTER: [u8; 64] = [
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 17, 17, 17, 17, 17, 18, //
    18, 18, 18, 18, 18, 20, 20, 20, 20, 20, 20, 20, 24, 24, 24, 24, //
    24, 24, 24, 24, 25, 25, 25, 25, 25, 25, 25, 28, 28, 28, 28, 28, //
    28, 33, 33, 33, 33, 33, 41, 41, 41, 41, 54, 54, 54, 71, 71, 91,
];

impl Default for ScalingList {
    /// The default lists (tables 7-5 and 7-6), in use when
    /// `scaling_list_enabled_flag` is 1 and neither parameter set codes any.
    fn default() -> Self {
        let sizes = [DEFAULT_INTRA, DEFAULT_INTRA, DEFAULT_INTRA, DEFAULT_INTER, DEFAULT_INTER, DEFAULT_INTER];
        ScalingList {
            list: [[[FLAT; 64]; 6], sizes, sizes, sizes],
            dc: [[FLAT; 6]; 4],
        }
    }
}

/// `scaling_list_data()` (7.3.4).
pub fn parse_scaling_list_data(bits: &mut Bits) -> Result<ScalingList, Error> {
    let default = ScalingList::default();
    let mut out = default.clone();
    for size_id in 0..4 {
        let matrix_step = if size_id == 3 { 3 } else { 1 };
        for matrix_id in (0..6).step_by(matrix_step) {
            let subs = [size_id, matrix_id];
            if bits.flag_subs("scaling_list_pred_mode_flag", &subs)? == 0 {
                let most = (matrix_id / matrix_step) as u32;
                let delta =
                    bits.ue_in("scaling_list_pred_matrix_id_delta", &subs, 0..=most)? as usize;
                // Equation 7-42; a delta of 0 names the default list.
                let (from, matrix) = match delta {
                    0 => (&default, matrix_id),
                    _ => (&out, matrix_id - delta * matrix_step),
                };
                let (list, dc) = (from.list[size_id][matrix], from.dc[size_id][matrix]);
                out.list[size_id][matrix_id] = list;
                out.dc[size_id][matrix_id] = dc;
            } else {
                parse_coded_list(bits, size_id, matrix_id, &mut out)?;
            }
        }
    }
    for matrix_id in [1, 2, 4, 5] {
        out.list[3][matrix_id] = out.list[2][matrix_id];
        out.dc[3][matrix_id] = out.dc[2][matrix_id];
    }
    Ok(out)
}

/// The list itself, each value as the difference from the one before.
fn parse_coded_list(
    bits: &mut Bits,
    size_id: usize,
    matrix_id: usize,
    out: &mut ScalingList,
) -> Result<(), Error> {
    let mut next_coef = 8;
    if size_id > 1 {
        let subs = [size_id - 2, matrix_id];
        next_coef = 8 + bits.se_in("scaling_list_dc_coef_minus8", &subs, -7..=247)?;
        out.dc[size_id][matrix_id] = next_coef as u8;
    }
    let coef_num = if size_id == 0 { 16 } else { 64 };
    let list = &mut out.list[size_id][matrix_id];
    for (i, value) in list[..coef_num].iter_mut().enumerate() {
        let subs = [size_id, matrix_id, i];
        next_coef += bits.se_in("scaling_list_delta_coeff", &subs, -128..=127)?;
        next_coef = next_coef.rem_euclid(256);
        if next_coef == 0 {
            return Err(Error::Demux(format!(
                "H.265 ScalingList[{size_id}][{matrix_id}][{i}] is 0"
            )));
        }
        *value = next_coef as u8;
    }
    if size_id < 2 {
        out.dc[size_id][matrix_id] = list[0];
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::test_bits::BitWriter;
    use super::*;

    #[test]
    fn default_lists_have_the_sums_and_order_of_the_table() {
        // Sums of the four rows of table 7-6, added up from the page of the
        // standard and not from the constants.
        let rows = |list: &[u8; 64]| -> Vec<u32> {
            list.chunks(16).map(|row| row.iter().map(|&v| u32::from(v)).sum()).collect()
        };
        assert_eq!(rows(&DEFAULT_INTRA), [261, 321, 437, 920]);
        assert_eq!(rows(&DEFAULT_INTER), [263, 326, 411, 752]);
        // Both matrices are symmetric, so along each diagonal of the scan
        // the list reads the same both ways.
        for list in [DEFAULT_INTRA, DEFAULT_INTER] {
            let mut start = 0;
            for diagonal in 0..15usize {
                let len = 8 - diagonal.abs_diff(7);
                let values = &list[start..start + len];
                assert!(values.iter().eq(values.iter().rev()), "diagonal {diagonal}");
                start += len;
            }
            assert_eq!(start, 64);
        }
    }

    /// A `scaling_list_data()` that is all defaults except for what `edit`
    /// writes at one `(sizeId, matrixId)`.
    fn with_list(at: (usize, usize), edit: impl Fn(&mut BitWriter)) -> Result<ScalingList, Error> {
        let mut w = BitWriter::new();
        for size_id in 0..4 {
            for matrix_id in (0..6).step_by(if size_id == 3 { 3 } else { 1 }) {
                if (size_id, matrix_id) == at {
                    edit(&mut w);
                } else {
                    w.bit(0).ue(0);
                }
            }
        }
        parse_scaling_list_data(&mut Bits::new(&w.finish(), false))
    }

    #[test]
    fn lists_are_coded_as_differences_and_wrap() {
        let lists = with_list((2, 1), |w| {
            // DC 1; then 1 - 2 wraps to 255, 255 + 3 wraps to 2, and so on.
            w.bit(1).se(-7).se(-2).se(3);
            for _ in 2..64 {
                w.se(1);
            }
        })
        .unwrap();
        assert_eq!(lists.dc[2][1], 1);
        assert_eq!(lists.list[2][1][..4], [255, 2, 3, 4]);
        assert_eq!(lists.list[2][1][63], 64);
        // The 32x32 list of the same component follows the 16x16 one.
        assert_eq!((lists.dc[3][1], lists.list[3][1]), (1, lists.list[2][1]));
        assert_eq!(lists.list[3][3], DEFAULT_INTER);
        assert_eq!((lists.dc[2][2], lists.list[2][2]), (16, DEFAULT_INTRA));
    }

    #[test]
    fn lists_can_name_an_earlier_list() {
        let coded = |w: &mut BitWriter| {
            w.bit(1).se(20);
            (0..64).for_each(|i| {
                w.se(i32::from(i == 0));
            });
        };
        let mut w = BitWriter::new();
        (0..12).for_each(|_| {
            w.bit(0).ue(0);
        });
        coded(&mut w); // sizeId 2, matrixId 0
        w.bit(0).ue(1).bit(0).ue(2); // matrixId 1 and 2 from 0
        w.bit(0).ue(0).bit(0).ue(4).bit(0).ue(0); // default, from 0, default
        coded(&mut w); // sizeId 3, matrixId 0
        w.bit(0).ue(1); // matrixId 3 from 0
        let lists = parse_scaling_list_data(&mut Bits::new(&w.finish(), false)).unwrap();
        for (size_id, matrix_id) in [(2, 0), (2, 1), (2, 2), (2, 4), (3, 0), (3, 3)] {
            assert_eq!(lists.dc[size_id][matrix_id], 28);
            assert_eq!(lists.list[size_id][matrix_id], [29; 64]);
        }
        assert_eq!((lists.dc[2][3], lists.list[2][3]), (16, DEFAULT_INTER));
    }

    #[test]
    fn values_out_of_range_are_refused() {
        // matrixId 2 has two lists before it, and 32x32 has one at most.
        assert!(with_list((0, 2), |w| {
            w.bit(0).ue(2);
        })
        .is_ok());
        assert!(with_list((0, 2), |w| {
            w.bit(0).ue(3);
        })
        .is_err());
        assert!(with_list((3, 3), |w| {
            w.bit(0).ue(2);
        })
        .is_err());
        // A list value of 0: 8 - 8.
        assert!(with_list((0, 0), |w| {
            w.bit(1).se(-8);
        })
        .is_err());
        assert!(with_list((2, 0), |w| {
            w.bit(1).se(-8);
        })
        .is_err());
    }
}
