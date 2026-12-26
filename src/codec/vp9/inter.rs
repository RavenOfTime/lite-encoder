//! VP9 inter prediction (spec 8.5.2): the motion vector of each predicted
//! area (8.5.2.1), its clamping (8.5.2.2), the position and step in a
//! reference of another size (8.5.2.3), and the two 8-tap filter passes with
//! the compound average (8.5.2.4).
//!
//! The spec clamps the coordinates of every sample it reads to the reference
//! frame. Here an area that lies inside the frame is read in place, and one
//! that does not is first copied into a small block with its missing edge
//! samples filled in, so the filters themselves never look at the edges. The
//! same is done for an area that lies in two bands of the picture (see
//! `picture`). Reading a line waits until it is there, so a block waits for
//! exactly the rows it needs, with a reference of another size too.

use std::sync::Arc;

use super::filters::{average, copy, horizontal, vertical, Pairs, Source, Taps, TAPS_AFTER, TAPS_BEFORE};
use super::header::valid_scale;
use super::mode_info::{BlockMvs, Mv};
use super::picture::{Picture, Plane};
use super::tables::{NUM_8X8_BLOCKS_HIGH_LOOKUP, NUM_8X8_BLOCKS_WIDE_LOOKUP, SUBPEL_FILTERS};

/// REF_SCALE_SHIFT (section 3).
const REF_SCALE_SHIFT: u32 = 14;

/// A reference frame's size compared with the current frame's (8.5.2.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scale {
    x_scale: i64,
    y_scale: i64,
    /// stepX and stepY, in 1/16 samples: 16 for a reference of the same
    /// size, 32 for one twice as large.
    pub x_step: i32,
    pub y_step: i32,
}

impl Scale {
    /// `None` when the sizes are too different to predict from.
    pub fn new(frame: (u32, u32), reference: (u32, u32)) -> Option<Scale> {
        if !valid_scale(frame, reference) {
            return None;
        }
        let x_scale = (i64::from(reference.0) << REF_SCALE_SHIFT) / i64::from(frame.0);
        let y_scale = (i64::from(reference.1) << REF_SCALE_SHIFT) / i64::from(frame.1);
        Some(Scale {
            x_scale,
            y_scale,
            x_step: ((16 * x_scale) >> REF_SCALE_SHIFT) as i32,
            y_step: ((16 * y_scale) >> REF_SCALE_SHIFT) as i32,
        })
    }

    /// startX and startY in 1/16 samples of the reference plane, for the
    /// area at (`x`, `y`) of a plane subsampled by `sub` and the clamped
    /// vector `mv` (row, column), which is in 1/16 samples.
    pub fn start(&self, x: usize, y: usize, sub: u32, mv: (i32, i32)) -> (i32, i32) {
        let along = |position: usize, scale: i64, mv: i32| {
            let position = position as i64;
            let base = (position * scale) >> REF_SCALE_SHIFT;
            // The fraction comes from the luma position even for chroma.
            let luma = position << sub;
            let frac = ((16 * luma * scale) >> REF_SCALE_SHIFT) & 15;
            let delta = ((i64::from(mv) * scale) >> REF_SCALE_SHIFT) + frac;
            ((base << 4) + delta) as i32
        };
        (along(x, self.x_scale, mv.1), along(y, self.y_scale, mv.0))
    }
}

/// One of the three reference frames of an inter frame.
#[derive(Clone, Debug)]
pub struct Reference {
    pub picture: Arc<Picture>,
    /// `None` when its size cannot be scaled to this frame's.
    pub scale: Option<Scale>,
}

impl Reference {
    pub fn new(picture: Arc<Picture>, size: (u32, u32)) -> Self {
        let scale = Scale::new(size, picture.size());
        Reference { picture, scale }
    }
}

/// The vector of a 4:2:0 chroma block that covers four 4x4 luma blocks:
/// round_mv_comp_q4 of their sum (8.5.2.1).
pub fn average_mv(mvs: &BlockMvs, list: usize) -> Mv {
    let average = |component: fn(&Mv) -> i16| {
        let sum: i32 = mvs.iter().map(|mv| i32::from(component(&mv[list]))).sum();
        // Division truncates, so this rounds halves away from zero.
        let rounded = if sum < 0 { sum - 2 } else { sum + 2 };
        (rounded / 4) as i16
    };
    Mv {
        row: average(|mv| mv.row),
        col: average(|mv| mv.col),
    }
}

/// Where a block is, for the clamping of its vectors.
#[derive(Clone, Copy)]
pub struct Position {
    pub mi_row: usize,
    pub mi_col: usize,
    pub mi_rows: usize,
    pub mi_cols: usize,
    pub mi_size: u8,
}

/// The motion vector clamping process (8.5.2.2): the vector (row, column)
/// in 1/16 samples of the plane, kept close enough to the frame that only a
/// few samples past the edge are needed.
pub fn clamp_mv(mv: Mv, at: Position, sub: u32) -> (i32, i32) {
    let along = |value: i16, position: usize, total: usize, size: u8| {
        let size = i32::from(size);
        // In 1/16 samples an 8x8 block is 128 long.
        let to_start = -(position as i32 * 128) >> sub;
        let to_end = ((total as i32 - size - position as i32) * 128) >> sub;
        // INTERP_EXTEND is 4, SUBPEL_SHIFTS 16.
        let before = (4 + ((size * 8) >> sub)) << 4;
        let after = before - 16;
        ((2 * i32::from(value)) >> sub).clamp(to_start - before, to_end + after)
    };
    let high = NUM_8X8_BLOCKS_HIGH_LOOKUP[usize::from(at.mi_size)];
    let wide = NUM_8X8_BLOCKS_WIDE_LOOKUP[usize::from(at.mi_size)];
    (
        along(mv.row, at.mi_row, at.mi_rows, high),
        along(mv.col, at.mi_col, at.mi_cols, wide),
    )
}

/// Rows and columns of the largest area read for one block: 64 samples at
/// twice the size, and the filter taps around them.
const MAX_SOURCE: usize = 64 * 2 + TAPS_BEFORE + TAPS_AFTER;
/// Distance between the rows of the scratch blocks.
const SCRATCH_STRIDE: usize = 144;

/// Working space for the prediction of one block.
pub struct Scratch {
    /// Source samples with the frame's edges filled in.
    edge: Box<Edge>,
    /// The `intermediate` array of 8.5.2.4.
    rows: Box<[u8; 64 * MAX_SOURCE]>,
    pairs: Pairs,
}

impl Default for Scratch {
    fn default() -> Self {
        Scratch {
            edge: Box::new([0; SCRATCH_STRIDE * MAX_SOURCE]),
            rows: Box::new([0; 64 * MAX_SOURCE]),
            pairs: Pairs::default(),
        }
    }
}

/// An area to read from `plane`: `high` lines of `wide` samples at (`x`, `y`).
/// Any of it may lie outside the picture.
#[derive(Clone, Copy)]
struct Area<'a> {
    plane: Plane<'a>,
    x: i32,
    y: i32,
    wide: usize,
    high: usize,
}

type Edge = [u8; SCRATCH_STRIDE * MAX_SOURCE];

impl Area<'_> {
    /// Whether every sample exists, so that nothing needs filling in.
    #[inline(always)]
    fn is_inside(&self) -> bool {
        let Area { plane, x, y, wide, high } = *self;
        x >= 0 && y >= 0 && x as usize + wide <= plane.width && y as usize + high <= plane.height
    }

    /// Calls `f` for each part of the lines that is in one piece, from top to
    /// bottom: with the samples and the number of the first line. An area that
    /// is not inside the picture is one piece, a copy in `edge` with every
    /// coordinate clamped to the picture.
    ///
    /// A third of all blocks lie in two bands, so copying those would cost a
    /// twentieth of the time.
    #[inline(always)]
    fn pieces(&self, edge: &mut Edge, mut f: impl FnMut(Source, usize)) {
        if !self.is_inside() {
            self.copy_to(edge);
            f(Source { samples: &edge[..], stride: SCRATCH_STRIDE, high: self.high }, 0);
            return;
        }
        let mut done = 0;
        while done < self.high {
            let (samples, lines) = self.plane.lines_from(self.y as usize + done);
            let high = lines.min(self.high - done);
            f(Source { samples: &samples[self.x as usize..], stride: self.plane.stride, high }, done);
            done += high;
        }
    }

    /// The samples, if all are there in one piece.
    #[inline(always)]
    fn in_place(&self) -> Option<&[u8]> {
        if !self.is_inside() {
            return None;
        }
        let (samples, lines) = self.plane.lines_from(self.y as usize);
        (self.high <= lines).then(|| &samples[self.x as usize..])
    }

    /// Copies the samples to `edge`, with every coordinate clamped to the
    /// picture.
    #[inline(never)]
    fn copy_to(&self, edge: &mut Edge) {
        let Area { plane, x, y, wide, high } = *self;
        let last_x = plane.width as i32 - 1;
        let last_y = plane.height as i32 - 1;
        // Of each line, `before` samples lie left of the picture and `inside`
        // in it. The rest lies to the right.
        let before = (-x).clamp(0, wide as i32) as usize;
        let inside = (last_x + 1 - x.max(0)).clamp(0, (wide - before) as i32) as usize;
        let from = x.clamp(0, last_x) as usize;
        let line_at = |i: usize| (y + i as i32).clamp(0, last_y) as usize;
        let (mut samples, mut lines) = plane.lines_from(line_at(0));
        for (i, out) in edge.as_chunks_mut::<SCRATCH_STRIDE>().0.iter_mut().take(high).enumerate() {
            let line = &samples[..plane.width];
            out[..before].fill(line[0]);
            out[before..before + inside].copy_from_slice(&line[from..from + inside]);
            out[before + inside..wide].fill(line[last_x as usize]);
            // On to the next line, unless it is the last one of the picture or
            // still above the first.
            if i + 1 < high && line_at(i + 1) > line_at(i) {
                lines -= 1;
                if lines > 0 {
                    samples = &samples[plane.stride..];
                } else {
                    (samples, lines) = plane.lines_from(line_at(i + 1));
                }
            }
        }
    }
}

/// What the block inter prediction process needs to know of a block, apart
/// from the samples.
#[derive(Clone, Copy, Debug)]
pub struct Motion {
    /// startX, startY.
    pub start: (i32, i32),
    /// xStep, yStep.
    pub step: (i32, i32),
    pub filter: u8,
    /// Average with the prediction already in place: the second reference
    /// of a compound block.
    pub average: bool,
}

/// Whether [`predict`] would not have to wait for any sample of `reference`.
/// For one of another size it says no without looking.
pub fn is_ready(reference: Plane, motion: Motion, high: usize) -> bool {
    let after = if motion.start.1 & 15 == 0 { 0 } else { TAPS_AFTER };
    let last = (motion.start.1 >> 4) + (high + after) as i32 - 1;
    motion.step == (16, 16) && reference.has_line(last.clamp(0, reference.height as i32 - 1) as usize)
}

/// The block inter prediction process (8.5.2.4) for a `wide` by `high` area,
/// written to the start of `dst`.
pub fn predict(
    dst: &mut [u8],
    dst_stride: usize,
    reference: Plane,
    motion: Motion,
    wide: usize,
    high: usize,
    scratch: &mut Scratch,
) {
    if motion.step != (16, 16) {
        predict_scaled(dst, dst_stride, reference, motion, wide, high, scratch);
        return;
    }
    match (wide, motion.average) {
        (4, false) => predict_unscaled::<4, false>(dst, dst_stride, reference, motion, high, scratch),
        (4, true) => predict_unscaled::<4, true>(dst, dst_stride, reference, motion, high, scratch),
        (8, false) => predict_unscaled::<8, false>(dst, dst_stride, reference, motion, high, scratch),
        (8, true) => predict_unscaled::<8, true>(dst, dst_stride, reference, motion, high, scratch),
        (16, false) => predict_unscaled::<16, false>(dst, dst_stride, reference, motion, high, scratch),
        (16, true) => predict_unscaled::<16, true>(dst, dst_stride, reference, motion, high, scratch),
        (32, false) => predict_unscaled::<32, false>(dst, dst_stride, reference, motion, high, scratch),
        (32, true) => predict_unscaled::<32, true>(dst, dst_stride, reference, motion, high, scratch),
        (_, false) => predict_unscaled::<64, false>(dst, dst_stride, reference, motion, high, scratch),
        (_, true) => predict_unscaled::<64, true>(dst, dst_stride, reference, motion, high, scratch),
    }
}

/// Prediction from a reference of the same size. A pass whose fraction is 0
/// would copy its input, so it is left out.
fn predict_unscaled<const W: usize, const AVERAGE: bool>(
    dst: &mut [u8],
    dst_stride: usize,
    reference: Plane,
    motion: Motion,
    high: usize,
    scratch: &mut Scratch,
) {
    let (x, y) = (motion.start.0 >> 4, motion.start.1 >> 4);
    let fraction = |start: i32| (start & 15) as usize;
    let (x_fraction, y_fraction) = (fraction(motion.start.0), fraction(motion.start.1));
    let taps = |fraction| Taps::new(motion.filter, fraction);
    let before = TAPS_BEFORE as i32;
    let around = TAPS_BEFORE + TAPS_AFTER;
    let Scratch { edge, rows, pairs } = scratch;
    let area = |x, y, wide, high| Area { plane: reference, x, y, wide, high };
    match (x_fraction != 0, y_fraction != 0) {
        (false, false) => area(x, y, W, high).pieces(edge, |src, first| {
            copy::<W, AVERAGE>(&mut dst[first * dst_stride..], dst_stride, src);
        }),
        (true, false) => area(x - before, y, W + around, high).pieces(edge, |src, first| {
            horizontal::<W, AVERAGE>(&mut dst[first * dst_stride..], dst_stride, src, taps(x_fraction), pairs);
        }),
        (false, true) => {
            let area = area(x, y - before, W, high + around);
            if let Some(samples) = area.in_place() {
                let src = Source { samples, stride: reference.stride, high };
                vertical::<W, AVERAGE>(dst, dst_stride, src, taps(y_fraction), pairs);
            } else {
                area.pieces(edge, |src, first| copy::<W, false>(&mut rows[first * W..], W, src));
                let src = Source { samples: &rows[..], stride: W, high };
                vertical::<W, AVERAGE>(dst, dst_stride, src, taps(y_fraction), pairs);
            }
        }
        (true, true) => {
            area(x - before, y - before, W + around, high + around).pieces(edge, |src, first| {
                horizontal::<W, false>(&mut rows[first * W..], W, src, taps(x_fraction), pairs);
            });
            let src = Source { samples: &rows[..], stride: W, high };
            vertical::<W, AVERAGE>(dst, dst_stride, src, taps(y_fraction), pairs);
        }
    }
}

/// Prediction from a reference of another size: every sample has its own
/// position and fraction, `step` apart.
fn predict_scaled(
    dst: &mut [u8],
    dst_stride: usize,
    reference: Plane,
    motion: Motion,
    wide: usize,
    high: usize,
    scratch: &mut Scratch,
) {
    let filters = &SUBPEL_FILTERS[usize::from(motion.filter)];
    let (x_frac, y_frac) = (motion.start.0 & 15, motion.start.1 & 15);
    let position = |frac: i32, step: i32, i: usize| {
        let p = frac + step * i as i32;
        ((p >> 4) as usize, &filters[(p & 15) as usize])
    };
    let around = TAPS_BEFORE + TAPS_AFTER;
    let source_wide = position(x_frac, motion.step.0, wide - 1).0 + 1 + around;
    let source_high = position(y_frac, motion.step.1, high - 1).0 + 1 + around;
    let area = Area {
        plane: reference,
        x: (motion.start.0 >> 4) - TAPS_BEFORE as i32,
        y: (motion.start.1 >> 4) - TAPS_BEFORE as i32,
        wide: source_wide,
        high: source_high,
    };
    let (src, stride) = match area.in_place() {
        Some(src) => (src, reference.stride),
        None => {
            area.copy_to(&mut scratch.edge);
            (&scratch.edge[..], SCRATCH_STRIDE)
        }
    };
    let filter = |samples: [u8; 8], taps: &[i16; 8]| {
        let sum: i32 = samples.iter().zip(taps).map(|(&s, &t)| i32::from(s) * i32::from(t)).sum();
        ((sum + 64) >> 7).clamp(0, 255) as u8
    };
    let rows = &mut scratch.rows;
    for (row, out) in src.chunks(stride).zip(rows.as_chunks_mut::<64>().0).take(source_high) {
        for (c, value) in out[..wide].iter_mut().enumerate() {
            let (at, taps) = position(x_frac, motion.step.0, c);
            *value = filter(row[at..at + 8].try_into().expect("8 samples"), taps);
        }
    }
    for (r, out) in dst.chunks_mut(dst_stride).take(high).enumerate() {
        let (at, taps) = position(y_frac, motion.step.1, r);
        let rows = &rows[at * 64..];
        for (c, value) in out[..wide].iter_mut().enumerate() {
            let filtered = filter(std::array::from_fn(|t| rows[t * 64 + c]), taps);
            *value = if motion.average { average(*value, filtered) } else { filtered };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::picture::tests::picture;
    use super::*;

    /// A small generator of repeatable values (xorshift).
    struct Random(u32);

    impl Random {
        fn next(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            self.0
        }

        fn below(&mut self, limit: u32) -> u32 {
            self.next() % limit
        }
    }

    #[test]
    fn positions_in_a_reference_twice_as_large() {
        let scale = Scale::new((64, 64), (128, 128)).unwrap();
        assert_eq!((scale.x_step, scale.y_step), (32, 32));
        // Luma x = 8 is sample 16 of the reference, and a vector of 5/16
        // is 10/16 there.
        assert_eq!(scale.start(8, 24, 0, (-3, 5)), (16 * 16 + 10, 48 * 16 - 6));
        // Chroma works the same in its own samples.
        assert_eq!(scale.start(5, 0, 1, (0, 3)), (10 * 16 + 6, 0));
    }

    #[test]
    fn positions_in_a_reference_half_as_large() {
        let scale = Scale::new((64, 64), (32, 32)).unwrap();
        assert_eq!((scale.x_step, scale.y_step), (8, 8));
        // Luma x = 9: base (9 * 8192) >> 14 = 4, fraction (16 * 9 / 2) & 15
        // = 8, vector (5 * 8192) >> 14 = 2.
        assert_eq!(scale.start(9, 0, 0, (0, 5)).0, 4 * 16 + 8 + 2);
        // Chroma x = 5: base 2, and the fraction of luma x = 10, which is
        // (16 * 10 / 2) & 15 = 0 and not the 8 of position 2.5. The vector
        // -3 becomes -1.5, rounded down to -2.
        assert_eq!(scale.start(5, 0, 1, (0, -3)).0, 2 * 16 - 2);
    }

    #[test]
    fn same_size_reference_is_not_scaled() {
        let scale = Scale::new((130, 98), (130, 98)).unwrap();
        assert_eq!((scale.x_step, scale.y_step), (16, 16));
        assert_eq!(scale.start(72, 40, 1, (-17, 33)), (72 * 16 + 33, 40 * 16 - 17));
        // Sizes that cannot be scaled.
        assert_eq!(Scale::new((64, 64), (129, 64)), None);
        assert_eq!(Scale::new((64, 65), (64, 4)), None);
    }

    #[test]
    fn chroma_vector_of_a_split_block_is_the_rounded_average() {
        let mv = |row, col| [Mv { row, col }, Mv { row: col, col: row }];
        // Rows 1 + 2 + 3 + 5 = 11: (11 + 2) / 4 = 3. Columns the same with
        // the sign changed, -3: halves round away from zero.
        let mvs = [mv(1, -1), mv(2, -2), mv(3, -3), mv(5, -5)];
        assert_eq!(average_mv(&mvs, 0), Mv { row: 3, col: -3 });
        assert_eq!(average_mv(&mvs, 1), Mv { row: -3, col: 3 });
        // Sums of 2 and -2 round to 1 and -1, 1 and -1 to 0.
        let mvs = [mv(2, -2), mv(0, 0), mv(0, 0), mv(0, 0)];
        assert_eq!(average_mv(&mvs, 0), Mv { row: 1, col: -1 });
        let mvs = [mv(1, -1), mv(0, 0), mv(0, 0), mv(0, 0)];
        assert_eq!(average_mv(&mvs, 0), Mv { row: 0, col: 0 });
    }

    #[test]
    fn vectors_are_clamped_near_the_frame() {
        // A 16x16 block at (row 2, column 1) of a 10x8 block frame.
        let at = Position {
            mi_row: 2,
            mi_col: 1,
            mi_rows: 10,
            mi_cols: 8,
            mi_size: 6,
        };
        let far = |v| Mv { row: v, col: v };
        // Inside the limits luma doubles, and chroma keeps the value.
        assert_eq!(clamp_mv(Mv { row: -9, col: 7 }, at, 0), (-18, 14));
        assert_eq!(clamp_mv(Mv { row: -9, col: 7 }, at, 1), (-9, 7));
        // Up: 2 * 128 to the edge, then (4 + 16) * 16. Down: 6 * 128 to the
        // edge, then 16 less than that.
        assert_eq!(clamp_mv(far(-9000), at, 0), (-256 - 320, -128 - 320));
        assert_eq!(clamp_mv(far(9000), at, 0), (768 + 304, 640 + 304));
        // Chroma: half the distances, (4 + 8) * 16 beyond.
        assert_eq!(clamp_mv(far(-9000), at, 1), (-128 - 192, -64 - 192));
        assert_eq!(clamp_mv(far(9000), at, 1), (384 + 176, 320 + 176));
    }

    /// 8.5.2.4 as the spec writes it.
    fn spec_predict(reference: Plane, motion: Motion, wide: usize, high: usize) -> Vec<u8> {
        let filters = &SUBPEL_FILTERS[usize::from(motion.filter)];
        let (x, y) = motion.start;
        let (x_step, y_step) = motion.step;
        let (last_x, last_y) = (reference.width as i32 - 1, reference.height as i32 - 1);
        let clip = |s: i32| ((s + 64) >> 7).clamp(0, 255);
        let rows = (((high as i32 - 1) * y_step + 15) >> 4) + 8;
        let mut intermediate = vec![0i32; rows as usize * wide];
        for r in 0..rows {
            for c in 0..wide {
                let p = x + x_step * c as i32;
                let sum = (0..8)
                    .map(|t| {
                        let row = ((y >> 4) + r - 3).clamp(0, last_y) as usize;
                        let col = ((p >> 4) + t - 3).clamp(0, last_x) as usize;
                        i32::from(filters[(p & 15) as usize][t as usize]) * i32::from(reference.lines_from(row).0[col])
                    })
                    .sum();
                intermediate[r as usize * wide + c] = clip(sum);
            }
        }
        let mut pred = Vec::new();
        for r in 0..high {
            for c in 0..wide {
                let p = (y & 15) + y_step * r as i32;
                let sum = (0..8)
                    .map(|t| {
                        i32::from(filters[(p & 15) as usize][t])
                            * intermediate[((p >> 4) as usize + t) * wide + c]
                    })
                    .sum();
                pred.push(clip(sum) as u8);
            }
        }
        pred
    }

    #[test]
    fn prediction_matches_the_spec_formula_everywhere() {
        let mut random = Random(0x1234_5678);
        // A 150x150 picture in a wider buffer and in three bands. The samples
        // past its edges are not to be read, so they are far from their
        // neighbours.
        let (width, height) = (150usize, 150usize);
        let mut samples = vec![0u8; 192 * 192];
        for (i, value) in samples.iter_mut().enumerate() {
            let inside = i % 192 < width && i / 192 < height;
            // Mostly extreme values, which reach the filters' limits.
            *value = match (inside, random.below(4)) {
                (false, _) => 77,
                (true, 0) => 0,
                (true, 1 | 2) => 255,
                (true, _) => random.below(256) as u8,
            };
        }
        let picture = picture(width as u32, height as u32, |plane, x, y| {
            // Chroma has the same samples, half as many each way.
            let inside = plane == 0 || (x < width / 2 && y < height / 2);
            if inside { samples[y * 192 + x] } else { 77 }
        });
        let mut scratch = Scratch::default();
        let shapes = [(4, 4), (4, 8), (8, 4), (8, 8), (16, 8), (16, 32), (32, 16), (32, 32), (64, 32), (64, 64)];
        let steps = [(16, 16), (16, 16), (16, 16), (32, 32), (8, 8), (16, 32), (1, 1), (20, 27)];
        for round in 0..1600 {
            let plane = random.below(2) as usize;
            let reference = picture.plane(plane);
            let (width, height) = (reference.width, reference.height);
            let (wide, high) = shapes[random.below(10) as usize];
            let motion = Motion {
                start: (
                    random.below((width as u32 + 180) * 16) as i32 - 90 * 16,
                    random.below((height as u32 + 180) * 16) as i32 - 90 * 16,
                ),
                step: steps[random.below(8) as usize],
                filter: random.below(4) as u8,
                average: random.below(2) == 1,
            };
            // Whole positions are common in real streams, so try them too.
            let mask = [(!0, !0), (!15, !0), (!0, !15), (!15, !15)][random.below(4) as usize];
            let motion = Motion {
                start: (motion.start.0 & mask.0, motion.start.1 & mask.1),
                ..motion
            };
            let before: Vec<u8> = (0..70 * 64).map(|_| random.next() as u8).collect();
            let mut dst = before.clone();
            predict(&mut dst, 70, reference, motion, wide, high, &mut scratch);
            let expected = spec_predict(reference, motion, wide, high);
            for (i, (&got, &old)) in dst.iter().zip(&before).enumerate() {
                let (row, col) = (i / 70, i % 70);
                let want = if row >= high || col >= wide {
                    old
                } else if motion.average {
                    // Round2( first + second, 1 )
                    (u32::from(old) + u32::from(expected[row * wide + col])).div_ceil(2) as u8
                } else {
                    expected[row * wide + col]
                };
                assert_eq!(got, want, "round {round}: {wide}x{high} at ({col}, {row}), {motion:?}");
            }
        }
    }

    #[test]
    fn filter_types_are_not_interchangeable() {
        // The four filters at a half sample position on one step edge.
        let picture = picture(16, 16, |_, x, _| if x < 8 { 40 } else { 200 });
        let reference = picture.plane(0);
        let first_row = |filter| {
            let motion = Motion {
                start: (6 * 16 + 8, 4 * 16),
                step: (16, 16),
                filter,
                average: false,
            };
            let mut dst = [0u8; 16];
            predict(&mut dst, 4, reference, motion, 4, 4, &mut Scratch::default());
            [dst[0], dst[1], dst[2]]
        };
        // Position 7.5 lies in the middle of the edge: always 120. One
        // sample to the left the taps after the edge add up to -14 (regular:
        // -19 + 6 - 1), 9 (smooth: 14 - 4 - 1), -16 (sharp: -23 + 11 - 4)
        // and 0 (bilinear) of 128, times the step of 160.
        assert_eq!(first_row(0), [23, 120, 218]); // 40 - 17.5, rounded up
        assert_eq!(first_row(1), [51, 120, 189]); // 40 + 11.25
        assert_eq!(first_row(2), [20, 120, 220]); // 40 - 20
        assert_eq!(first_row(3), [40, 120, 200]);
    }
}
