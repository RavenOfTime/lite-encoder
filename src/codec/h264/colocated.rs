//! The co-located macroblock of interlaced video, spec 8.4.1.2.1.
//!
//! Direct prediction in B slices reads the motion that another picture has at
//! the same place. In interlaced video that picture may have been coded the
//! other way: the current macroblock covers lines of one field where the other
//! picture has frame macroblocks, or the other way round. One of them is then
//! twice as high as the other, so its blocks and its vectors have to be
//! converted.

use super::picture::{ColocatedMb, RefPicture, Structure};

/// The macroblock that direct prediction is worked out for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Position {
    /// What it covers lines of: the frame, or one field of it.
    pub part: Structure,
    /// Its column.
    pub x: usize,
    /// Its row in units of 32 lines of the frame. A field macroblock fills the
    /// row together with the one of the other field.
    pub pair_row: usize,
    /// For a frame macroblock: 0 if it is in the upper half of that row and 1
    /// if it is in the lower half.
    pub half: usize,
}

/// Motion found in another picture, and how its lines compare to those of the
/// macroblock it is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Colocated {
    /// The blocks are at the places where the current macroblock looks for
    /// them, the vectors and references as the other picture has them.
    pub motion: ColocatedMb,
    lines: Lines,
}

/// `vertMvScale`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Lines {
    Same,
    /// Frame macroblocks there, a field macroblock here.
    FrameToField(Structure),
    /// A field macroblock there, a frame macroblock here.
    FieldToFrame,
}

/// Finds the motion that `reference`, the first entry of list 1, has where the
/// macroblock at `at` is. `nearest` is the field of it whose order count is
/// closest to the current picture.
pub fn find(reference: RefPicture<'_>, at: Position, nearest: Structure) -> Colocated {
    let picture = reference.picture;
    let in_fields = picture.is_in_fields();
    // One of the two macroblocks that cover the pair's lines: of the field
    // with this parity, or the upper or lower one.
    let macroblock = |which: usize| {
        if in_fields {
            picture.field_motion(which, at.x, at.pair_row)
        } else {
            picture.motion(at.x, 2 * at.pair_row + which)
        }
    };
    match (at.part, in_fields || picture.is_field_pair(at.x, at.pair_row)) {
        (Structure::Frame, false) => Colocated {
            motion: *macroblock(at.half),
            lines: Lines::Same,
        },
        // A frame macroblock covers half of the lines of a field macroblock.
        (Structure::Frame, true) => {
            let from = macroblock(nearest.parity());
            Colocated {
                motion: gather(|q| (from, 2 * at.half + q / 2)),
                lines: Lines::FieldToFrame,
            }
        }
        (part, false) => Colocated {
            motion: gather(|q| (macroblock(q / 2), 2 * (q / 2))),
            lines: Lines::FrameToField(part),
        },
        // Of a frame that was decoded as one picture it is always the
        // macroblock of the same field, `mbAddrCol3` and `CurrMbAddr`.
        (part, true) => Colocated {
            motion: *macroblock(if in_fields { reference.part } else { part }.parity()),
            lines: Lines::Same,
        },
    }
}

/// Puts a macroblock's motion together from other ones. `from` gives for each
/// 8x8 block the macroblock and the row of 4x4 blocks (0 to 3) to read. The
/// column is always that at the outer edge, spec table 8-8: every interlaced
/// sequence has `direct_8x8_inference_flag` set.
fn gather<'a>(from: impl Fn(usize) -> (&'a ColocatedMb, usize)) -> ColocatedMb {
    /// The 4x4 blocks in the left and right column of each row.
    const EDGES: [[usize; 2]; 4] = [[0, 5], [2, 7], [8, 13], [10, 15]];
    let mut motion = ColocatedMb::EMPTY;
    for q in 0..4 {
        let (source, row) = from(q);
        let block = EDGES[row][q % 2];
        motion.ref_idx[q] = source.ref_idx[block / 4];
        motion.ref_id[q] = source.ref_id[block / 4];
        motion.mv[4 * q..4 * q + 4].fill(source.mv[block]);
    }
    motion
}

impl Colocated {
    /// The motion in the current macroblock's own terms, for temporal direct
    /// prediction: vectors in its lines, and references of its kind.
    pub fn converted(self) -> ColocatedMb {
        let mut motion = self.motion;
        let part = match self.lines {
            Lines::Same => return motion,
            Lines::FrameToField(part) => {
                // Drops the fraction towards zero.
                motion.mv.iter_mut().for_each(|mv| mv[1] /= 2);
                part
            }
            Lines::FieldToFrame => {
                motion.mv.iter_mut().for_each(|mv| mv[1] = mv[1].wrapping_mul(2));
                Structure::Frame
            }
        };
        for name in &mut motion.ref_id {
            *name = *name & !3 | u32::from(part.mask());
        }
        motion
    }
}

#[cfg(test)]
mod tests {
    use super::super::format::SampleFormat;
    use super::super::picture::{part_name, Picture};
    use super::*;
    use std::sync::Arc;

    /// Motion that says where it is from: every 4x4 block of macroblock `mb`
    /// has its own vector, and every 8x8 block its own reference.
    fn motion(mb: usize) -> ColocatedMb {
        ColocatedMb {
            ref_id: std::array::from_fn(|q| part_name((10 * mb + q) as u32, 1 + (q % 3) as u8)),
            ref_idx: std::array::from_fn(|q| (mb + q) as i8),
            mv: std::array::from_fn(|block| [(100 * mb + block) as i16, -((mb + 2 * block) as i16)]),
        }
    }

    /// A picture of 1 by 4 macroblocks, numbered from the top. In fields, 0 and
    /// 1 are the top field.
    fn picture(in_fields: bool) -> Picture {
        if in_fields {
            let (picture, writers) = Picture::in_fields(SampleFormat::COMMON, 1, 4, &Arc::default());
            for (parity, mut writer) in writers.into_iter().enumerate() {
                for row in 0..2 {
                    writer.motion([motion(2 * parity + row)].into_iter());
                    writer.end_row();
                }
            }
            return picture;
        }
        let (picture, mut writer) = Picture::new(1, 4, &Arc::default());
        for row in 0..4 {
            writer.motion([motion(row)].into_iter());
            writer.end_row();
        }
        picture
    }

    fn at(part: Structure, pair_row: usize, half: usize) -> Position {
        Position { part, x: 0, pair_row, half }
    }

    #[test]
    fn macroblocks_of_the_same_kind_are_read_as_they_are() {
        use Structure::{Bottom, Frame, Top};
        let frame = picture(false);
        let fields = picture(true);
        let found = |picture, part, at, nearest| find(RefPicture { picture, part }, at, nearest);
        for (row, mb) in [(0, 0), (1, 1), (2, 2), (3, 3)] {
            let same = found(&frame, Frame, at(Frame, row / 2, row % 2), Bottom);
            assert_eq!(same.motion, motion(mb));
            assert_eq!(same.converted(), motion(mb));
        }
        // The field that is the reference, whichever the current one is.
        for (part, row, mb) in [(Top, 0, 0), (Top, 1, 1), (Bottom, 0, 2), (Bottom, 1, 3)] {
            for current in [Top, Bottom] {
                let same = found(&fields, part, at(current, row, 0), part.opposite());
                assert_eq!(same.converted(), motion(mb), "{part:?} {row}");
            }
        }
    }

    /// Two frame macroblocks lie where one field macroblock is: the upper half
    /// of it takes the blocks at the top and in the middle of the upper one,
    /// the lower half those of the lower one. Spec table 8-8, `mbAddrCol1`.
    #[test]
    fn a_field_macroblock_reads_two_frame_macroblocks() {
        let frame = picture(false);
        let reference = RefPicture { picture: &frame, part: Structure::Top };
        let found = find(reference, at(Structure::Bottom, 1, 0), Structure::Top);
        // Macroblock, 4x4 block.
        let from = [(2, 0), (2, 5), (3, 8), (3, 13)];
        for (q, (mb, block)) in from.into_iter().enumerate() {
            let source = motion(mb);
            assert_eq!(found.motion.ref_idx[q], source.ref_idx[block / 4]);
            assert_eq!(found.motion.mv[4 * q..4 * q + 4], [source.mv[block]; 4]);
            let converted = found.converted();
            let [x, y] = source.mv[block];
            assert_eq!(converted.mv[4 * q + 3], [x, y / 2], "towards zero");
            // The field of the current parity, whatever part it was.
            assert_eq!(converted.ref_id[q] >> 2, source.ref_id[block / 4] >> 2);
            assert_eq!(converted.ref_id[q] & 3, 2);
        }
    }

    /// A frame macroblock covers half of a field macroblock. Spec table 8-8,
    /// `mbAddrCol4`.
    #[test]
    fn a_frame_macroblock_reads_half_a_field_macroblock() {
        let fields = picture(true);
        let reference = RefPicture { picture: &fields, part: Structure::Frame };
        for (nearest, first) in [(Structure::Top, 0), (Structure::Bottom, 2)] {
            for (half, blocks) in [(0, [0, 5, 2, 7]), (1, [8, 13, 10, 15])] {
                let found = find(reference, at(Structure::Frame, 1, half), nearest);
                let source = motion(first + 1);
                let converted = found.converted();
                for (q, block) in blocks.into_iter().enumerate() {
                    let [x, y] = source.mv[block];
                    assert_eq!(found.motion.mv[4 * q + 1], [x, y]);
                    assert_eq!(converted.mv[4 * q + 1], [x, 2 * y]);
                    assert_eq!(converted.ref_idx[q], source.ref_idx[block / 4]);
                    assert_eq!(converted.ref_id[q], source.ref_id[block / 4] | 3);
                }
            }
        }
    }

    /// In a frame of macroblock pairs, each pair says whether it is two field
    /// macroblocks. Then the upper one is the top field's, and whichever field
    /// a macroblock belongs to, it reads the one of the same field.
    #[test]
    fn pairs_are_read_as_what_they_are() {
        let (picture, mut writer) = Picture::new(1, 4, &Arc::default());
        for row in 0..4 {
            writer.motion([motion(row)].into_iter());
            // The first pair is two field macroblocks, the second is not.
            writer.field_pairs([row == 0].into_iter().filter(|_| row % 2 == 0));
            writer.end_row();
        }
        let fields = self::picture(true);
        let frame = self::picture(false);
        let same_place = |part, pair_row, half, nearest| {
            let part_of_list = if part == Structure::Frame { part } else { Structure::Top };
            let at = at(part, pair_row, half);
            let found = find(RefPicture { picture: &picture, part: part_of_list }, at, nearest);
            // What a frame that is one kind all over gives. In the pair of
            // fields, macroblock 2 is the bottom field's upper one.
            let other = if pair_row == 0 { &fields } else { &frame };
            let part = if pair_row == 0 && part != Structure::Frame { part } else { part_of_list };
            (found, find(RefPicture { picture: other, part }, at, nearest))
        };
        for nearest in [Structure::Top, Structure::Bottom] {
            for part in [Structure::Frame, Structure::Top, Structure::Bottom] {
                for half in 0..2 {
                    let (found, want) = same_place(part, 1, half, nearest);
                    assert_eq!(found, want, "frame macroblocks, {part:?} {half}");
                    let (found, want) = same_place(part, 0, half, nearest);
                    assert_eq!(found.lines, want.lines, "field macroblocks, {part:?} {half}");
                    let mb = match (part, nearest) {
                        (Structure::Frame, field) | (field, _) => field.parity(),
                    };
                    let source = motion(mb);
                    assert!(found.motion.mv.iter().all(|mv| source.mv.contains(mv)), "{part:?}");
                }
            }
        }
    }
}
