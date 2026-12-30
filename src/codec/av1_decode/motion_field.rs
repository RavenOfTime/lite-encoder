//! Motion vectors from earlier frames: what a frame keeps of its own ones
//! (7.19), and the motion field that the frames before and after the current
//! one give by linear projection (7.9).

use super::frame::Frame;
use super::header::{
    relative_dist, FrameHeader, ALTREF2_FRAME, ALTREF_FRAME, BWDREF_FRAME, GOLDEN_FRAME,
    LAST2_FRAME, LAST_FRAME,
};
use super::inter_tables::DIV_MULT;
use super::mvpred::Mv;
use super::Picture;

/// `MAX_FRAME_DISTANCE`, `MFMV_STACK_SIZE`, `MAX_OFFSET_WIDTH`,
/// `MAX_OFFSET_HEIGHT` and `REFMVS_LIMIT` (3).
const MAX_FRAME_DISTANCE: i32 = 31;
const MFMV_STACK_SIZE: i32 = 3;
const MAX_OFFSET_WIDTH: i32 = 8;
const MAX_OFFSET_HEIGHT: i32 = 0;
const REFMVS_LIMIT: u16 = (1 << 12) - 1;

/// `MfMvs` and `MfRefFrames` of an 8x8 luma block. `reference` is 0 where
/// there is no vector to project.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SavedMv {
    pub mv: [i16; 2],
    pub reference: u8,
}

/// The motion field motion vector storage process (7.19), only for the 4x4
/// blocks with an odd row and column: no other is ever looked at.
pub fn save(frame: &Frame, header: &FrameHeader, order_hint_bits: u32, saved: &mut Vec<SavedMv>) {
    saved.clear();
    if header.frame_type.is_intra() {
        // The projection leaves intra frames out.
        return;
    }
    // Only references that come before this frame count.
    let is_before = header
        .order_hints
        .map(|hint| relative_dist(order_hint_bits, hint, header.order_hint) < 0);
    // A block is looked at once for every 8x8 block in it, so what it gives
    // is worked out first.
    let of_block: Vec<SavedMv> = frame
        .blocks
        .iter()
        .map(|block| {
            let mut best = SavedMv::default();
            for (&reference, &mv) in block.ref_frame.iter().zip(&block.mvs) {
                if reference > 0
                    && is_before[reference as usize]
                    && mv.iter().all(|v| v.unsigned_abs() <= REFMVS_LIMIT)
                {
                    best = SavedMv { mv, reference: reference as u8 };
                }
            }
            best
        })
        .collect();
    for row in (1..frame.mi_rows).step_by(2) {
        let numbers = frame.block_numbers(row).as_chunks().0;
        saved.extend(numbers.iter().map(|&[_, at]| {
            of_block.get(at as usize).copied().unwrap_or_default()
        }));
    }
}

/// One entry of `MotionFieldMvs`, before the last projection: a vector and
/// how many frames it covers, 0 where there is none.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Sample {
    mv: [i16; 2],
    distance: u8,
}

/// `MotionFieldMvs`. The vectors to the seven references differ only in the
/// distance they are projected to, so that is done when one is used.
#[derive(Debug, Default)]
pub struct MotionField {
    /// 8x8 luma blocks in a row.
    cols: usize,
    samples: Vec<Sample>,
    /// From the current frame back to each reference.
    distances: [i32; 8],
}

impl MotionField {
    /// The motion field estimation process (7.9.1). `references` are the
    /// pictures by reference frame name.
    pub fn estimate(
        &mut self,
        header: &FrameHeader,
        order_hint_bits: u32,
        references: &[Option<&Picture>; 8],
    ) {
        let (cols, rows) = (header.size.mi_cols as usize / 2, header.size.mi_rows as usize / 2);
        let dist = |a: u32, b: u32| relative_dist(order_hint_bits, a, b);
        self.cols = cols;
        self.distances = header.order_hints.map(|hint| dist(header.order_hint, hint));
        self.samples.clear();
        self.samples.resize(cols * rows, Sample::default());

        let last_altref =
            references[LAST_FRAME].map(|last| last.header.order_hints[ALTREF_FRAME]);
        if last_altref != Some(header.order_hints[GOLDEN_FRAME]) {
            self.project_frame(header, order_hint_bits, references, LAST_FRAME, -1);
        }
        let mut left = MFMV_STACK_SIZE - 2;
        for source in [BWDREF_FRAME, ALTREF2_FRAME, ALTREF_FRAME] {
            // The limit is not looked at before the third one.
            if dist(header.order_hints[source], header.order_hint) > 0
                && (source != ALTREF_FRAME || left >= 0)
                && self.project_frame(header, order_hint_bits, references, source, 1)
            {
                left -= 1;
            }
        }
        if left >= 0 {
            self.project_frame(header, order_hint_bits, references, LAST2_FRAME, -1);
        }
    }

    /// The projection process (7.9.2): moves the vectors of the reference
    /// `source` to where they pass through the current frame. Gives whether
    /// that frame could be used.
    fn project_frame(
        &mut self,
        header: &FrameHeader,
        order_hint_bits: u32,
        references: &[Option<&Picture>; 8],
        source: usize,
        sign: i32,
    ) -> bool {
        let Some(picture) = references[source] else { return false };
        let (own, other) = (&header.size, &picture.header.size);
        if (own.mi_rows, own.mi_cols) != (other.mi_rows, other.mi_cols)
            || picture.header.frame_type.is_intra()
        {
            return false;
        }
        let hint = header.order_hints[source];
        let to_current = relative_dist(order_hint_bits, hint, header.order_hint);
        if to_current.abs() > MAX_FRAME_DISTANCE {
            // None of its vectors counts, but the frame does.
            return true;
        }
        // How far each reference of that frame is before it; 0 where it is
        // not before it or too far away.
        let covered = picture.header.order_hints.map(|saved| {
            let distance = relative_dist(order_hint_bits, hint, saved);
            if (1..=MAX_FRAME_DISTANCE).contains(&distance) { distance as u8 } else { 0 }
        });
        let cols = self.cols;
        let rows = own.mi_rows as i32 / 2;
        for (y, line) in picture.parsed().saved_mvs.chunks_exact(cols).enumerate() {
            for (x, saved) in line.iter().enumerate() {
                let distance = covered[usize::from(saved.reference & 7)];
                if saved.reference == 0 || distance == 0 {
                    continue;
                }
                let moved = project(saved.mv, to_current * sign, distance);
                let row = position(y as i32, moved[0], sign, rows, MAX_OFFSET_HEIGHT);
                let col = position(x as i32, moved[1], sign, cols as i32, MAX_OFFSET_WIDTH);
                if let (Some(row), Some(col)) = (row, col) {
                    self.samples[row * cols + col] = Sample { mv: saved.mv, distance };
                }
            }
        }
        true
    }

    /// The entry of an 8x8 luma block, if it has a vector.
    #[inline]
    pub fn at(&self, row8: usize, col8: usize) -> Option<Sample> {
        self.samples.get(row8 * self.cols + col8).copied().filter(|s| s.distance != 0)
    }

    /// The vector of an entry to a reference frame.
    pub fn project(&self, sample: Sample, reference: i8) -> Mv {
        project(sample.mv, self.distances[reference as usize & 7], sample.distance)
    }
}

/// The get MV projection process (7.9.3): `mv` covers `denominator` frames,
/// the result `numerator` ones.
fn project(mv: [i16; 2], numerator: i32, denominator: u8) -> Mv {
    let numerator = numerator.clamp(-MAX_FRAME_DISTANCE, MAX_FRAME_DISTANCE);
    let factor = numerator * DIV_MULT[usize::from(denominator.min(31))];
    mv.map(|v| {
        let scaled = i32::from(v) * factor;
        // Round2Signed().
        let size = (scaled.abs() + (1 << 13)) >> 14;
        (size * scaled.signum()).clamp(-(1 << 14) + 1, (1 << 14) - 1)
    })
}

/// `project()` of the get block position process (7.9.4), for one direction:
/// where the vector goes from the 8x8 block `at`, if that is inside the
/// frame and no more than `reach` blocks past its 64x64 block.
fn position(at: i32, delta: i32, sign: i32, end: i32, reach: i32) -> Option<usize> {
    // Eighths of a sample to 8 samples, towards 0.
    let moved = at + sign * (delta / 64);
    let base = at & !7;
    let range = (base - reach).max(0)..(base + 8 + reach).min(end);
    range.contains(&moved).then_some(moved as usize)
}

#[cfg(test)]
impl MotionField {
    /// A field with the same vector everywhere, for a frame of `cols` by
    /// `rows` 8x8 blocks. It is not projected any further.
    pub fn uniform(cols: usize, rows: usize, mv: [i16; 2]) -> MotionField {
        let samples = vec![Sample { mv, distance: 1 }; cols * rows];
        MotionField { cols, samples, distances: [1; 8] }
    }
}

#[cfg(test)]
mod tests {
    use super::super::header::{FrameType, INTRA_FRAME};
    use super::super::tables::{BLOCK_16X16, BLOCK_8X8};
    use std::sync::Arc;

    use super::super::picture::Parsed;
    use super::super::sequence::SequenceHeader;
    use super::super::testing;
    use super::*;

    const BITS: u32 = 7;
    /// The 8x8 blocks of the frames below.
    const COLS: usize = 22;
    const ROWS: usize = 18;

    /// Frame 10 with frame 8 as `LAST_FRAME`, whose own `LAST_FRAME` was
    /// frame 4 and whose `GOLDEN_FRAME` comes after it.
    ///
    /// `vectors` changes what frame 8 saved.
    fn two_frames(vectors: impl FnOnce(&mut [SavedMv])) -> (FrameHeader, Picture) {
        let parts = testing::first_frame(testing::DEFAULT);
        let mut header = testing::inter_header(&parts);
        header.order_hints[LAST_FRAME] = 8;
        let mut last_header = header.clone();
        last_header.order_hint = 8;
        last_header.order_hints[LAST_FRAME] = 4;
        last_header.order_hints[GOLDEN_FRAME] = 9;
        last_header.order_hints[ALTREF_FRAME] = 3;
        let mut saved_mvs = vec![SavedMv::default(); COLS * ROWS];
        vectors(&mut saved_mvs);
        let last = with_vectors(&parts.seq, &last_header, saved_mvs);
        (header, last)
    }

    fn with_vectors(
        seq: &Arc<SequenceHeader>,
        header: &FrameHeader,
        saved_mvs: Vec<SavedMv>,
    ) -> Picture {
        let parsed = Parsed { saved_mvs, ..Default::default() };
        testing::finished(seq, header, |_, _, _| 0, parsed)
    }

    /// Projects `last` and gives what is in the field then: place, vector
    /// and distance, and whether the frame counts as used.
    fn projected(header: &FrameHeader, last: &Picture) -> (Vec<(usize, usize, Sample)>, bool) {
        let mut field = MotionField::default();
        // Nothing but `LAST_FRAME` is there.
        let mut references = [None; 8];
        field.estimate(header, BITS, &references);
        references[LAST_FRAME] = Some(last);
        let used = field.project_frame(header, BITS, &references, LAST_FRAME, -1);
        let all = (0..ROWS).flat_map(|row| (0..COLS).map(move |col| (row, col)));
        let found = all.filter_map(|(row, col)| Some((row, col, field.at(row, col)?))).collect();
        (found, used)
    }

    #[test]
    fn a_vector_moves_on_to_where_it_passes_through_this_frame() {
        // From frame 8 to 4 it goes 32 samples up and 64 to the right, so
        // from frame 8 to 10 it is 16 down and 32 to the left.
        let mv = [-256, 512];
        let (header, last) = two_frames(|saved| {
            saved[COLS + 5] = SavedMv { mv, reference: LAST_FRAME as u8 };
        });
        let sample = Sample { mv, distance: 4 };
        assert_eq!(projected(&header, &last), (vec![(3, 1, sample)], true));
        // And from this frame to frame 8 it covers half of the four frames.
        let mut field = MotionField::default();
        field.estimate(&header, BITS, &[None, Some(&last), None, None, None, None, None, None]);
        assert_eq!(field.at(3, 1), Some(sample));
        assert_eq!(field.project(sample, LAST_FRAME as i8), [-128, 256]);
        // One frame before this one, and frame 9 after the turn.
        assert_eq!(field.project(sample, GOLDEN_FRAME as i8), [-64, 128]);
    }

    #[test]
    fn vectors_that_lead_too_far_are_left_out() {
        let place = |row: usize, col: usize, mv: [i16; 2]| {
            let (header, last) = two_frames(|saved| {
                saved[row * COLS + col] = SavedMv { mv, reference: LAST_FRAME as u8 };
            });
            let found = projected(&header, &last).0;
            found.first().map(|&(row, col, _)| (row, col))
        };
        // A vector of 128 goes half as far, 8 samples or one block. Rows
        // stay in their 64x64 block.
        assert_eq!(place(9, 9, [128, 0]), Some((8, 9)));
        assert_eq!(place(9, 9, [256, 0]), None);
        assert_eq!(place(14, 9, [-128, 0]), Some((15, 9)));
        assert_eq!(place(14, 9, [-256, 0]), None);
        // Columns may go 8 blocks beyond it, but not out of the frame.
        assert_eq!(place(9, 9, [0, 9 * 128]), Some((9, 0)));
        assert_eq!(place(9, 9, [0, 10 * 128]), None);
        assert_eq!(place(9, 17, [0, 9 * 128]), Some((9, 8)));
        assert_eq!(place(9, 17, [0, 10 * 128]), None);
        assert_eq!(place(9, 5, [0, -10 * 128]), Some((9, 15)));
        assert_eq!(place(9, 5, [0, -11 * 128]), None);
        assert_eq!(place(9, 20, [0, -128]), Some((9, 21)));
        assert_eq!(place(9, 20, [0, -256]), None);
        // The last two rows of the frame are only 16 samples high.
        assert_eq!(place(16, 0, [-128, 0]), Some((17, 0)));
        assert_eq!(place(17, 0, [-128, 0]), None);
        // Less than 8 samples is no block.
        assert_eq!(place(9, 9, [126, -126]), Some((9, 9)));
    }

    #[test]
    fn references_after_the_frame_or_far_before_it_are_left_out() {
        let has_vector = |reference: usize, hint: u32| {
            let (header, mut last) = two_frames(|saved| {
                saved[0] = SavedMv { mv: [8, 8], reference: reference as u8 };
            });
            Arc::make_mut(&mut last.header).order_hints[reference] = hint;
            let (found, used) = projected(&header, &last);
            assert!(used);
            !found.is_empty()
        };
        assert!(has_vector(LAST_FRAME, 7));
        assert!(!has_vector(LAST_FRAME, 8));
        assert!(!has_vector(GOLDEN_FRAME, 9));
        // Hints of seven bits go round at 128: 31 and 32 frames before 8.
        assert!(has_vector(LAST_FRAME, 8 + 128 - 31));
        assert!(!has_vector(LAST_FRAME, 8 + 128 - 32));
        assert!(!has_vector(INTRA_FRAME, 4));
    }

    #[test]
    fn frames_without_usable_vectors_are_left_out() {
        let all = SavedMv { mv: [0; 2], reference: LAST_FRAME as u8 };
        let (header, last) = two_frames(|saved| saved.fill(all));
        let (found, used) = projected(&header, &last);
        assert_eq!((found.len(), used), (ROWS * COLS, true));
        let change = |change: fn(&mut FrameHeader)| {
            let mut other = with_vectors(&last.seq, &last.header, vec![all; COLS * ROWS]);
            change(Arc::make_mut(&mut other.header));
            let (found, used) = projected(&header, &other);
            assert!(found.is_empty());
            used
        };
        assert!(!change(|header| header.frame_type = FrameType::Key));
        assert!(!change(|header| header.frame_type = FrameType::IntraOnly));
        assert!(!change(|header| header.size.mi_cols -= 2));
        assert!(!change(|header| header.size.mi_rows += 2));
        // A frame that is too far away counts, but gives nothing.
        let mut header = header;
        header.order_hint = 8 + 32;
        let (found, used) = projected(&header, &last);
        assert_eq!((found.len(), used), (0, true));
        // The last frame isn't used if its `ALTREF_FRAME` is the golden one.
        header.order_hint = 10;
        let mut field = MotionField::default();
        let references = [None, Some(&last), None, None, None, None, None, None];
        field.estimate(&header, BITS, &references);
        assert!(field.at(0, 0).is_some());
        header.order_hints[GOLDEN_FRAME] = 3;
        field.estimate(&header, BITS, &references);
        assert!(field.at(0, 0).is_none());
    }

    #[test]
    fn of_four_small_blocks_the_last_one_counts() {
        let parts = testing::first_frame(testing::DEFAULT);
        let header = testing::inter_header(&parts);
        let mut frame = Frame::default();
        frame.start(&parts.seq, &header);
        let block = |mv| testing::block_info(BLOCK_8X8, LAST_FRAME as i8, mv);
        frame.add_block(0, 0, (2 * COLS, 2 * ROWS), block([0; 2]));
        for (i, (row, col)) in [(2, 4), (2, 5), (3, 4), (3, 5)].into_iter().enumerate() {
            frame.add_block(row, col, (1, 1), block([1 + i as i16, 7]));
        }
        let mut saved = Vec::new();
        save(&frame, &header, BITS, &mut saved);
        let others = saved.iter().enumerate().filter(|(_, entry)| entry.mv != [0; 2]);
        let others: Vec<_> = others.map(|(at, entry)| (at, entry.mv)).collect();
        assert_eq!(others, [(COLS + 2, [4, 7])]);
    }

    #[test]
    fn a_frame_keeps_the_last_short_vector_to_a_frame_before_it() {
        let parts = testing::first_frame(testing::DEFAULT);
        let mut header = testing::inter_header(&parts);
        // The backward reference comes after the frame.
        header.order_hints[BWDREF_FRAME] = 12;
        let mut frame = Frame::default();
        frame.start(&parts.seq, &header);
        let (last, golden) = (LAST_FRAME as i8, GOLDEN_FRAME as i8);
        let mut blocks = [testing::block_info(BLOCK_8X8, last, [4095, -4095]); 6];
        blocks[1].mvs[0] = [4096, 0];
        blocks[2].ref_frame = [last, golden];
        blocks[2].mvs = [[1, 2], [3, 4]];
        blocks[3].ref_frame = [last, BWDREF_FRAME as i8];
        blocks[3].mvs = [[1, 2], [3, 4]];
        blocks[4].ref_frame = [golden, last];
        blocks[4].mvs = [[1, 2], [3, -4096]];
        blocks[5] = testing::block_info(BLOCK_16X16, 0, [0; 2]);
        for (i, block) in blocks.into_iter().enumerate() {
            frame.add_block(0, i * 2, (2, 2), block);
        }
        let mut saved = Vec::new();
        save(&frame, &header, BITS, &mut saved);
        let entry = |mv, reference: usize| SavedMv { mv, reference: reference as u8 };
        let expected = [
            entry([4095, -4095], LAST_FRAME),
            SavedMv::default(),
            entry([3, 4], GOLDEN_FRAME),
            entry([1, 2], LAST_FRAME),
            entry([1, 2], GOLDEN_FRAME),
            SavedMv::default(),
        ];
        assert_eq!((saved.len(), &saved[..6]), (ROWS * COLS, &expected[..]));
        header.frame_type = FrameType::IntraOnly;
        save(&frame, &header, BITS, &mut saved);
        assert_eq!(saved, []);
    }
}
