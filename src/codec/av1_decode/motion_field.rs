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
        saved.extend(frame.block_numbers(row).iter().skip(1).step_by(2).map(|&at| {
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
        for (y, line) in picture.saved_mvs.chunks_exact(cols).enumerate() {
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
