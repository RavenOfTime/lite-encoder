//! Quantization: the factor each coefficient level is scaled with, and the
//! chroma quantization parameters.
//!
//! Written from ITU-T H.265 (09/2023), clauses 7.4.5 (`ScalingFactor`),
//! 8.6.1 (chroma, with table 8-10) and 8.6.3.

use super::sample::Coefficient;
use super::scan::{DIAGONAL, SCAN_4X4, SCAN_8X8};
use crate::codec::h265::params::{Pps, Sps};
use crate::codec::h265::scaling_list::ScalingList;

/// `levelScale` (8.6.3).
const LEVEL_SCALE: [u8; 6] = [40, 45, 51, 57, 64, 72];

/// `m` where no scaling list applies (8.6.3).
const FLAT: i64 = 16;

/// `ScalingFactor` of a picture: the scaling lists spread out to one value
/// per coefficient, row by row.
pub struct ScalingFactors {
    /// By `sizeId`, the six matrices one after the other.
    by_size: [Vec<u8>; 4],
}

impl ScalingFactors {
    /// The factors a picture with these parameter sets uses, or `None` when
    /// all of them are 16.
    pub fn of_picture(sps: &Sps, pps: &Pps) -> Option<ScalingFactors> {
        if sps.scaling_list_enabled_flag == 0 {
            None
        } else if pps.pps_scaling_list_data_present_flag != 0 {
            Some(Self::new(&pps.scaling_list))
        } else if sps.sps_scaling_list_data_present_flag != 0 {
            Some(Self::new(&sps.scaling_list))
        } else {
            Some(Self::new(&ScalingList::default()))
        }
    }

    /// Equations 7-44 to 7-51.
    fn new(lists: &ScalingList) -> ScalingFactors {
        let by_size = std::array::from_fn(|size_id| {
            let log2_size = size_id + 2;
            // A 16x16 or 32x32 matrix repeats each value of an 8x8 one.
            let log2_coded = log2_size.min(3);
            let log2_repeat = log2_size - log2_coded;
            let mut out = Vec::with_capacity(6 << (2 * log2_size));
            for (list, &dc) in lists.list[size_id].iter().zip(&lists.dc[size_id]) {
                let start = out.len();
                for y in 0..1usize << log2_size {
                    for x in 0..1usize << log2_size {
                        let at = ((y >> log2_repeat) << log2_coded) + (x >> log2_repeat);
                        out.push(list[usize::from(if size_id == 0 {
                            SCAN_4X4[DIAGONAL].position[at]
                        } else {
                            SCAN_8X8.position[at]
                        })]);
                    }
                }
                if size_id > 1 {
                    out[start] = dc;
                }
            }
            out
        });
        ScalingFactors { by_size }
    }

    fn matrix(&self, log2_size: u32, matrix_id: usize) -> &[u8] {
        let size = 1 << (2 * log2_size);
        &self.by_size[log2_size as usize - 2][matrix_id * size..][..size]
    }
}

/// How the levels of one transform block become scaled coefficients `d`.
#[derive(Clone, Copy)]
pub struct Scaling<'a> {
    /// `(m *) levelScale[qP % 6] << (qP / 6)`; `m` is in it when it is the
    /// same for the whole block.
    factor: i64,
    /// `m` of each coefficient otherwise.
    matrix: Option<&'a [u8]>,
    /// `1 << (bdShift - 1)`.
    round: i64,
    bd_shift: u32,
    /// `CoeffMaxY` or `CoeffMaxC`.
    most: i32,
}

/// `log2TransformRange` without `extended_precision_processing_flag`.
const USUAL_RANGE: u32 = 15;

impl<'a> Scaling<'a> {
    /// Levels pass through unchanged: `cu_transquant_bypass_flag`. Only damaged
    /// ones are more than 22 bits and a sign.
    pub const BYPASS: Scaling<'static> =
        Scaling { factor: 1, matrix: None, round: 0, bd_shift: 0, most: (1 << 22) - 1 };

    /// For a block with quantization parameter `qp` (`qP`, not negative) in
    /// samples of `bit_depth`. `matrix_id` is `cIdx`, plus 3 in an inter coding
    /// unit (table 7-4).
    pub fn new(
        factors: Option<&'a ScalingFactors>,
        matrix_id: usize,
        log2_size: u32,
        qp: u32,
        bit_depth: u32,
    ) -> Scaling<'a> {
        Self::with_range(factors, matrix_id, log2_size, qp, bit_depth, USUAL_RANGE)
    }

    /// The same for coefficients of `range` bits and a sign:
    /// `log2TransformRange`.
    #[inline(always)]
    pub fn with_range(
        factors: Option<&'a ScalingFactors>,
        matrix_id: usize,
        log2_size: u32,
        qp: u32,
        bit_depth: u32,
        range: u32,
    ) -> Scaling<'a> {
        let factor = i64::from(LEVEL_SCALE[qp as usize % 6]) << (qp / 6);
        // At least 5: a range above 15 is only 6 more than the depth.
        let bd_shift = bit_depth + log2_size + 10 - range;
        Scaling {
            factor: if factors.is_some() { factor } else { factor * FLAT },
            matrix: factors.map(|factors| factors.matrix(log2_size, matrix_id)),
            round: 1 << (bd_shift - 1),
            bd_shift,
            most: (1 << range) - 1,
        }
    }

    /// The scaled coefficient `d` for a level at `at`, `y * nTbS + x`
    /// (equation 8-309).
    #[inline(always)]
    pub fn apply<C: Coefficient>(&self, level: i32, at: usize) -> C {
        let m = match self.matrix {
            Some(matrix) => i64::from(matrix[at]),
            None => 1,
        };
        let scaled = (i64::from(level) * m * self.factor + self.round) >> self.bd_shift;
        C::clipped(scaled, self.most)
    }
}

/// `log2TransformRange` for samples of `bit_depth` with
/// `extended_precision_processing_flag` (8-300, 8-304).
pub fn extended_range(bit_depth: u32) -> u32 {
    USUAL_RANGE.max(bit_depth + 6)
}

/// `Qp′Cb` or `Qp′Cr` from `QpY` and the offset of the picture and slice
/// (equations 8-285 to 8-290, and table 8-10 for 4:2:0).
///
/// `qp_bd_offset` is `QpBdOffsetC`.
pub fn chroma_qp(qp_y: i32, offset: i32, qp_bd_offset: i32) -> u32 {
    const QP_C: [u8; 14] = [29, 30, 31, 32, 33, 33, 34, 34, 35, 35, 36, 36, 37, 37];
    let qp_i = (qp_y + offset).clamp(-qp_bd_offset, 57);
    let qp_c = match qp_i {
        ..30 => qp_i,
        30..=43 => i32::from(QP_C[qp_i as usize - 30]),
        _ => qp_i - 6,
    };
    (qp_c + qp_bd_offset) as u32
}

/// The same when `ChromaArrayType` is not 1, where chroma has more samples and
/// the steps are the same as for luma.
pub fn full_chroma_qp(qp_y: i32, offset: i32, qp_bd_offset: i32) -> u32 {
    // `offset` is at most 12 for the picture and the slice together, 12 more
    // for the coding unit, and as much the other way.
    ((qp_y + offset).clamp(-qp_bd_offset, 57).min(51) + qp_bd_offset) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chroma_qp_rises_slower_than_luma_from_30_on() {
        let table: Vec<u32> = (0..=57).map(|qp| chroma_qp(qp, 0, 0)).collect();
        assert!((0..30).all(|qp| table[qp] == qp as u32));
        assert_eq!(table[30..44], [29, 30, 31, 32, 33, 33, 34, 34, 35, 35, 36, 36, 37, 37]);
        // On from there in steps of 1, with no step at the join.
        assert_eq!(table[43..58], std::array::from_fn::<u32, 15, _>(|i| 37 + i as u32)[..]);
        assert_eq!((chroma_qp(3, -12, 0), chroma_qp(51, 12, 0)), (0, 51));
        assert_eq!(chroma_qp(26, 12, 0), 35);
        // 10 bits have 12 more steps, all at the lower end.
        assert_eq!((chroma_qp(-12, -12, 12), chroma_qp(-5, 0, 12)), (0, 7));
        assert_eq!((chroma_qp(26, 12, 12), chroma_qp(51, 12, 12)), (47, 63));
    }

    #[test]
    fn full_chroma_has_the_steps_of_luma_up_to_51() {
        assert!((0..=51).all(|qp| full_chroma_qp(qp, 0, 0) == qp as u32));
        assert_eq!([(50, 1), (50, 2), (51, 12)].map(|(qp, offset)| full_chroma_qp(qp, offset, 0)), [51; 3]);
        assert_eq!((full_chroma_qp(3, -12, 0), full_chroma_qp(-20, -12, 24)), (0, 0));
        assert_eq!((full_chroma_qp(51, 3, 24), full_chroma_qp(-24, 4, 24)), (75, 4));
    }

    #[test]
    fn more_precise_coefficients_are_scaled_by_a_smaller_shift() {
        // 16 bits, 22 bits of range: 4x4, QP 26 + 48: 51 * 16 << 12, bdShift 6.
        let scaling = Scaling::with_range(None, 0, 2, 74, 16, extended_range(16));
        assert_eq!((scaling.apply::<i32>(3, 0), scaling.apply::<i32>(-1, 0)), (156672, -52224));
        assert_eq!((scaling.apply::<i32>(1 << 26, 0), scaling.apply::<i32>(-(1 << 26), 0)), (4194303, -4194304));
        // Up to 9 bits a sample there is nothing more precise about them.
        assert_eq!([8, 9, 10, 12].map(extended_range), [15, 15, 16, 18]);
        let usual = Scaling::new(None, 0, 3, 30, 12);
        assert_eq!((usual.apply::<i32>(1 << 26, 0), usual.apply::<i32>(-(1 << 26), 0)), (32767, -32768));
        assert_eq!(Scaling::BYPASS.apply::<i32>(1 << 20, 3), 1 << 20);
    }

    #[test]
    fn levels_are_scaled_as_in_the_equation() {
        // 4x4, QP 26: 51 * 16 << 4 = 13056, bdShift 5.
        let flat = Scaling::new(None, 0, 2, 26, 8);
        assert_eq!(flat.apply::<i16>(1, 0), 408);
        assert_eq!(flat.apply::<i16>(-1, 5), -408);
        // 32x32, QP 4: 64 * 16 = 1024, bdShift 8.
        let flat = Scaling::new(None, 0, 5, 4, 8);
        assert_eq!((flat.apply::<i16>(3, 0), flat.apply::<i16>(-3, 0)), (12, -12));
        // 32x32, QP 0: 640 * level + 128 >> 8.
        let flat = Scaling::new(None, 0, 5, 0, 8);
        assert_eq!([1, -1, 5].map(|level| flat.apply::<i16>(level, 0)), [3, -2, 13]);
        // With 10 bits `qp` is 12 higher for the same QpY, which is a factor of
        // 4, and so is the shift: samples are finer and coefficients are not.
        let deep = Scaling::new(None, 0, 2, 38, 10);
        assert_eq!([1, -7].map(|level| deep.apply::<i16>(level, 0)), [408, -7 * 408]);
        // 57 * 16 << 10, bdShift 10.
        let deep = Scaling::new(None, 0, 5, 63, 10);
        assert_eq!([1, -29].map(|level| deep.apply::<i16>(level, 0)), [912, -29 * 912]);
        // Results are clipped to 16 bits, whatever the level.
        let flat = Scaling::new(None, 0, 2, 51, 8);
        assert_eq!([1 << 26, -(1 << 26)].map(|level| flat.apply::<i16>(level, 0)), [32767, -32768]);
        assert_eq!([-77, 1 << 20].map(|level| Scaling::BYPASS.apply::<i16>(level, 3)), [-77, 32767]);
    }

    #[test]
    fn default_lists_spread_out_to_the_sizes_of_their_blocks() {
        let factors = ScalingFactors::new(&ScalingList::default());
        assert!(factors.matrix(2, 4).iter().all(|&m| m == 16));
        let intra = factors.matrix(3, 0);
        let inter = factors.matrix(3, 5);
        // The first row of each default list along the diagonals, and the
        // last value, in the last corner.
        assert_eq!(intra[..8], [16, 16, 16, 16, 17, 18, 21, 24]);
        assert_eq!(inter[..8], [16, 16, 16, 16, 17, 18, 20, 24]);
        assert_eq!((intra[63], inter[63]), (115, 91));
        for (log2_size, repeat) in [(4, 2), (5, 4)] {
            let large = factors.matrix(log2_size, 0);
            for (i, &m) in large.iter().enumerate() {
                let (x, y) = (i % (8 * repeat), i / (8 * repeat));
                assert_eq!(m, intra[y / repeat * 8 + x / repeat], "{log2_size}: {x}, {y}");
            }
        }
    }

    #[test]
    fn a_coded_list_is_laid_out_along_the_diagonals_with_its_own_dc() {
        let mut lists = ScalingList::default();
        for (i, value) in lists.list[0][3].iter_mut().enumerate() {
            *value = i as u8 + 1;
        }
        lists.dc[2][1] = 99;
        lists.dc[1][1] = 98;
        let factors = ScalingFactors::new(&lists);
        assert_eq!(factors.matrix(2, 3)[..8], [1, 3, 6, 10, 2, 5, 9, 13]);
        assert_eq!(factors.matrix(4, 1)[..2], [99, 16]);
        assert_eq!(factors.matrix(3, 1)[0], 16, "8x8 lists have no DC value of their own");
        let scaling = Scaling::new(Some(&factors), 1, 4, 4, 8);
        // 64 * 99 * 8 + 64 >> 7.
        assert_eq!([0, 1].map(|at| scaling.apply::<i16>(8, at)), [396, 64]);
    }
}
