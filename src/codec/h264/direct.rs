//! B-slice direct prediction, spec 8.4.1.2.
//!
//! The decoder works direct motion out from blocks it already has rather than
//! from vectors coded in the stream. The co-located block is in the same place
//! in the first picture of list 1, and its stored motion is what
//! [`super::picture::ColocatedMb`] keeps for every reference picture.
//!
//! The derivation lives in plain functions over neighbour states and a
//! co-located macroblock so it can be checked without building a stream.

use super::inter::{self, Neighbour, Partition};
use super::picture::ColocatedMb;
use super::state::NO_REF;
use crate::Error;

/// The motion direct prediction assigns to a macroblock's direct blocks.
///
/// Blocks that are not direct keep the initial `NO_REF` and zero vectors
/// until their own syntax is decoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirectMotion {
    /// Per list, per 8x8 block.
    pub ref_idx: [[i8; 4]; 2],
    /// Per list, per 4x4 block.
    pub mv: [[[i16; 2]; 16]; 2],
}

impl DirectMotion {
    pub const EMPTY: DirectMotion = DirectMotion {
        ref_idx: [[NO_REF; 4]; 2],
        mv: [[[0; 2]; 16]; 2],
    };
}

/// The co-located 4x4 block direct prediction reads for 4x4 block `blk`.
///
/// With `direct_8x8_inference` set every 4x4 block of an 8x8 block uses the
/// block at that 8x8 block's outer corner of the macroblock: luma positions
/// (0, 0), (12, 0), (0, 12) and (12, 12). Without it each block uses its
/// own position.
pub fn colocated_block(blk: u8, direct_8x8_inference: bool) -> u8 {
    const CORNERS: [u8; 4] = [0, 5, 10, 15];
    if direct_8x8_inference {
        CORNERS[(blk / 4) as usize]
    } else {
        blk
    }
}

/// Whether the co-located block for `blk` is still: reference 0 and both
/// vector parts within -1 to 1. An intra block is never still.
fn is_still(colocated: &ColocatedMb, blk: u8, direct_8x8_inference: bool) -> bool {
    let col_blk = colocated_block(blk, direct_8x8_inference);
    if colocated.ref_idx[(col_blk / 4) as usize] != 0 {
        return false;
    }
    let mv = colocated.mv[col_blk as usize];
    i32::from(mv[0]).abs() <= 1 && i32::from(mv[1]).abs() <= 1
}

/// Spatial direct prediction, spec 8.4.1.2.2.
///
/// `still_counts` says whether a block without motion in the co-located
/// picture stays without: not if that is a long-term reference picture.
///
/// `neighbours[list]` are the neighbours A, B and C of the whole 16x16 block
/// for that list, with C already falling back to D. `direct` has one bit per
/// 8x8 block predicted with direct.
pub fn spatial(
    neighbours: [[Neighbour; 3]; 2],
    colocated: &ColocatedMb,
    still_counts: bool,
    direct_8x8_inference: bool,
    direct: u8,
) -> DirectMotion {
    let mut motion = DirectMotion::EMPTY;
    let refs = [0, 1].map(|list| {
        neighbours[list]
            .iter()
            .map(|neighbour| neighbour.ref_idx)
            .filter(|&ref_idx| ref_idx >= 0)
            .min()
    });

    if refs[0].is_none() && refs[1].is_none() {
        for q in 0..4 {
            if direct >> q & 1 == 1 {
                motion.ref_idx[0][q] = 0;
                motion.ref_idx[1][q] = 0;
            }
        }
        return motion;
    }

    let predictions = [0, 1].map(|list| {
        refs[list].map(|ref_idx| {
            let [a, b, c] = neighbours[list];
            (
                ref_idx,
                inter::predict_mv(a, b, c, ref_idx, Partition::Other),
            )
        })
    });

    for (list, prediction) in predictions.into_iter().enumerate() {
        let Some((ref_idx, predicted)) = prediction else {
            continue;
        };
        for q in 0..4 {
            if direct >> q & 1 != 1 {
                continue;
            }
            motion.ref_idx[list][q] = ref_idx;
            for blk in q * 4..q * 4 + 4 {
                let mv = if ref_idx == 0
                    && still_counts
                    && is_still(colocated, blk as u8, direct_8x8_inference)
                {
                    (0, 0)
                } else {
                    (predicted.0 as i16, predicted.1 as i16)
                };
                motion.mv[list][blk] = [mv.0, mv.1];
            }
        }
    }
    motion
}

/// The temporal scale factor for `cur_poc` between the list 0 picture at
/// `poc0` and the list 1 picture at `poc1`, or `None` when `td` is 0.
///
/// Spec 8.4.1.2.3 and 8.4.2.3.2 share this: temporal direct scales the
/// co-located vector by it, and implicit B weights derive their pair from it.
/// Division drops the fraction towards zero.
pub fn temporal_scale(cur_poc: i64, poc0: i64, poc1: i64) -> Option<i32> {
    let tb = cur_poc.saturating_sub(poc0).clamp(-128, 127) as i32;
    let td = poc1.saturating_sub(poc0).clamp(-128, 127) as i32;
    if td == 0 {
        return None;
    }
    let tx = (16384 + (td / 2).abs()) / td;
    let scale = (tb * tx + 32) >> 6;
    Some(scale.clamp(-1024, 1023))
}

/// Temporal direct prediction, spec 8.4.1.2.3.
///
/// `list0_ids` are the picture ids in list 0 and `scales` the scale factor
/// for each list 0 entry, worked out once per slice: `None` for a picture that
/// vectors are not scaled for. `direct` has one bit per 8x8 block predicted
/// with direct.
pub fn temporal(
    colocated: &ColocatedMb,
    direct_8x8_inference: bool,
    direct: u8,
    list0_ids: &[u32],
    scales: &[Option<i32>],
) -> Result<DirectMotion, Error> {
    let mut motion = DirectMotion::EMPTY;
    for q in 0..4 {
        if direct >> q & 1 != 1 {
            continue;
        }
        if colocated.ref_idx[q] == NO_REF {
            // An intra co-located block uses both lists with zero motion.
            motion.ref_idx[0][q] = 0;
            motion.ref_idx[1][q] = 0;
            continue;
        }
        let id = colocated.ref_id[q];
        let list0 = list0_ids.iter().position(|&picture| picture == id).ok_or_else(|| {
            Error::Decode(format!(
                "direct prediction references picture {id}, which is not in list 0"
            ))
        })?;
        motion.ref_idx[0][q] = list0 as i8;
        motion.ref_idx[1][q] = 0;
        let scale = scales.get(list0).copied().flatten();
        for blk in q * 4..q * 4 + 4 {
            let col_blk = colocated_block(blk as u8, direct_8x8_inference);
            let col = colocated.mv[col_blk as usize];
            let (mv0, mv1) = match scale {
                Some(scale) => {
                    let x0 = (scale * i32::from(col[0]) + 128) >> 8;
                    let y0 = (scale * i32::from(col[1]) + 128) >> 8;
                    (
                        [x0 as i16, y0 as i16],
                        [(x0 - i32::from(col[0])) as i16, (y0 - i32::from(col[1])) as i16],
                    )
                }
                None => (col, [0, 0]),
            };
            motion.mv[0][blk] = mv0;
            motion.mv[1][blk] = mv1;
        }
    }
    Ok(motion)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temporal_scale_matches_the_worked_example() {
        let scale = temporal_scale(4, 0, 8).expect("td is not zero");
        assert_eq!(scale, 128);
        let colocated = ColocatedMb {
            ref_id: [7; 4],
            ref_idx: [0; 4],
            mv: [[10, -6]; 16],
        };
        let motion = temporal(&colocated, true, 0x0f, &[7], &[Some(scale)]).expect("temporal");
        for blk in 0..16 {
            assert_eq!(motion.mv[0][blk], [5, -3], "list 0 block {blk}");
            assert_eq!(motion.mv[1][blk], [-5, 3], "list 1 block {blk}");
        }
        for q in 0..4 {
            assert_eq!(motion.ref_idx[0][q], 0);
            assert_eq!(motion.ref_idx[1][q], 0);
        }
    }

    #[test]
    fn temporal_scale_of_equal_pictures_is_absent() {
        assert_eq!(temporal_scale(4, 0, 0), None);
    }

    fn neighbour(mv: (i32, i32), ref_idx: i8) -> Neighbour {
        Neighbour::moving(mv, ref_idx)
    }

    /// The fixtures only cover the corner rule, because x264 always sets
    /// `direct_8x8_inference`. This checks both cases.
    #[test]
    fn the_corner_rule_selects_the_right_colocated_block() {
        for blk in 0..16u8 {
            assert_eq!(colocated_block(blk, false), blk);
            assert_eq!(
                colocated_block(blk, true),
                [0, 5, 10, 15][(blk / 4) as usize],
                "block {blk}"
            );
        }
    }

    #[test]
    fn spatial_direct_without_a_reference_uses_index_zero_and_zero_motion() {
        let neighbours = [[Neighbour::UNAVAILABLE; 3]; 2];
        let colocated = ColocatedMb::EMPTY;
        let motion = spatial(neighbours, &colocated, true, true, 0x0f);
        for list in 0..2 {
            for q in 0..4 {
                assert_eq!(motion.ref_idx[list][q], 0);
            }
            for blk in 0..16 {
                assert_eq!(motion.mv[list][blk], [0, 0]);
            }
        }
    }

    #[test]
    fn spatial_direct_uses_the_smallest_neighbour_reference_and_leaves_the_other_list_unused() {
        let neighbours = [
            [
                neighbour((10, -4), 1),
                Neighbour::UNAVAILABLE,
                neighbour((3, 3), 0),
            ],
            [Neighbour::INTRA; 3],
        ];
        let motion = spatial(neighbours, &ColocatedMb::EMPTY, true, true, 0x0f);
        for q in 0..4 {
            assert_eq!(motion.ref_idx[0][q], 0, "smallest non-negative is 0");
            assert_eq!(motion.ref_idx[1][q], NO_REF, "list 1 has no reference");
        }
        // With C available at reference 0, it is the only neighbour matching
        // reference 0, so its vector is predicted outright.
        for blk in 0..16 {
            assert_eq!(motion.mv[0][blk], [3, 3], "block {blk}");
            assert_eq!(motion.mv[1][blk], [0, 0], "block {blk}");
        }
    }

    /// The still exception is evaluated per block on the co-located block
    /// the corner rule picks, so the corner rule changes which blocks are
    /// zeroed.
    #[test]
    fn spatial_direct_zeroes_a_still_colocated_block_only_when_reference_zero() {
        let neighbours = [
            [
                neighbour((10, 10), 0),
                Neighbour::UNAVAILABLE,
                Neighbour::UNAVAILABLE,
            ],
            [Neighbour::UNAVAILABLE; 3],
        ];
        let mut colocated = ColocatedMb {
            ref_id: [7; 4],
            ref_idx: [0; 4],
            mv: [[1, 1]; 16],
        };
        colocated.mv[0] = [2, 0];
        let inferred = spatial(neighbours, &colocated, true, true, 0x0f);
        // Block 0 is not still and is the outer corner for all of quadrant 0.
        for blk in 0..4 {
            assert_eq!(inferred.mv[0][blk], [10, 10], "block {blk}");
        }
        for blk in 4..16 {
            assert_eq!(inferred.mv[0][blk], [0, 0], "still block {blk}");
        }
        let own = spatial(neighbours, &colocated, true, false, 0x0f);
        assert_eq!(own.mv[0][0], [10, 10]);
        for blk in 1..16 {
            assert_eq!(own.mv[0][blk], [0, 0], "still block {blk}");
        }
        // Nor does stillness count in a long-term reference picture.
        let long_term = spatial(neighbours, &colocated, false, true, 0x0f);
        assert_eq!(long_term.mv[0], [[10, 10]; 16]);
        // An intra co-located block is never still.
        let mut intra = colocated;
        intra.ref_idx = [NO_REF; 4];
        let motion = spatial(neighbours, &intra, true, true, 0x0f);
        for blk in 0..16 {
            assert_eq!(motion.mv[0][blk], [10, 10], "intra colocated block {blk}");
        }
    }

    #[test]
    fn temporal_direct_finds_the_picture_by_id_not_by_position() {
        let colocated = ColocatedMb {
            ref_id: [7; 4],
            ref_idx: [0; 4],
            mv: [[10, -6]; 16],
        };
        let motion = temporal(
            &colocated,
            true,
            0x0f,
            &[100, 7],
            &[Some(128), Some(64)],
        )
        .expect("temporal");
        for q in 0..4 {
            assert_eq!(motion.ref_idx[0][q], 1);
            assert_eq!(motion.ref_idx[1][q], 0);
        }
        for blk in 0..16 {
            assert_eq!(motion.mv[0][blk], [3, -1], "list 0 block {blk}");
            assert_eq!(motion.mv[1][blk], [-7, 5], "list 1 block {blk}");
        }
    }

    #[test]
    fn temporal_direct_with_equal_pictures_keeps_the_colocated_vector() {
        let colocated = ColocatedMb {
            ref_id: [7; 4],
            ref_idx: [0; 4],
            mv: [[10, -6]; 16],
        };
        let motion = temporal(&colocated, true, 0x0f, &[7], &[None]).expect("temporal");
        for blk in 0..16 {
            assert_eq!(motion.mv[0][blk], [10, -6], "list 0 block {blk}");
            assert_eq!(motion.mv[1][blk], [0, 0], "list 1 block {blk}");
        }
    }

    #[test]
    fn temporal_direct_rejects_a_reference_missing_from_list_zero() {
        let colocated = ColocatedMb {
            ref_id: [99; 4],
            ref_idx: [0; 4],
            mv: [[1, 1]; 16],
        };
        let error = temporal(&colocated, true, 0x0f, &[7], &[Some(128)]).unwrap_err();
        assert!(error.to_string().contains("not in list 0"), "{error}");
    }
}
