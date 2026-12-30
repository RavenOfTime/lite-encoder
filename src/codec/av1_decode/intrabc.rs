//! Intra block copy: the block's vector (5.11.26) with the check of where it
//! may point (6.10.25), and the copy (7.11.3 with the bilinear filter of
//! 7.11.3.4).

use super::frame::Plane;
use super::picture::Stored;
use super::reconstruct::Reconstructor;
use super::sample::Sample;
use super::tables::{block_size4, subsampled_size};
use super::tile::{err, Block, TileDecoder};
use crate::Error;

/// `INTRABC_DELAY_PIXELS` and `INTRABC_DELAY_SB64` (3).
const INTRABC_DELAY_PIXELS: i32 = 256;
const INTRABC_DELAY_SB64: i32 = 4;
/// `MV_INTRABC_CONTEXT` (3).
const MV_CTX: usize = 1;

impl TileDecoder<'_> {
    /// `find_mv_stack( 0 )` and `assign_mv( 0 )` (5.11.26) for a block that
    /// uses intra block copy.
    pub fn read_intrabc_mv(&mut self, b: &mut Block) -> Result<(), Error> {
        let stack = self.find_mv_stack(b);
        let mut mv = stack.mvs[0][0];
        if mv == [0, 0] {
            mv = stack.mvs[1][0];
        }
        if mv == [0, 0] {
            let sb_size4 = self.sb_size4 as i32;
            mv = if (b.row as i32) - sb_size4 < self.rows.start as i32 {
                [0, -(sb_size4 * 4 + INTRABC_DELAY_PIXELS) * 8]
            } else {
                [-(sb_size4 * 4 * 8), 0]
            };
        }
        let difference = self.read_mv_difference(MV_CTX);
        b.mvs[0] = [mv[0] + difference[0], mv[1] + difference[1]];
        self.check_intrabc_mv(b)
    }

    /// `is_mv_valid()` (6.10.25): the source must be decoded, inside the
    /// tile and some way back.
    fn check_intrabc_mv(&self, b: &Block) -> Result<(), Error> {
        let far = b.mvs[0].iter().any(|v| v.abs() >= 1 << 14 || v & 7 != 0);
        let (row, col) = (b.row as i32, b.col as i32);
        let (w, h) = (b.w4 as i32 * 4, b.h4 as i32 * 4);
        let mut top = row * 4 + (b.mvs[0][0] >> 3);
        let mut left = col * 4 + (b.mvs[0][1] >> 3);
        let (bottom, right) = (top + h, left + w);
        if b.has_chroma {
            // The chroma of a small block belongs to its neighbours too.
            left -= if w < 8 { 4 * self.frame.sub_x as i32 } else { 0 };
            top -= if h < 8 { 4 * self.frame.sub_y as i32 } else { 0 };
        }
        let (rows, cols) = (&self.rows, &self.cols);
        let outside = top < rows.start as i32 * 4
            || left < cols.start as i32 * 4
            || bottom > rows.end as i32 * 4
            || right > cols.end as i32 * 4;
        if far || outside {
            return err("AV1 intra block copy from outside the tile");
        }
        let sb_size = self.sb_size4 as i32 * 4;
        let active_sb_row = row * 4 / sb_size;
        let active_sb64_col = (col * 4) >> 6;
        let source_sb_row = (bottom - 1) / sb_size;
        let source_sb64_col = (right - 1) >> 6;
        let sb64_per_row = ((cols.end as i32 - cols.start as i32 - 1) >> 4) + 1;
        let active_sb64 = active_sb_row * sb64_per_row + active_sb64_col;
        let source_sb64 = source_sb_row * sb64_per_row + source_sb64_col;
        let gradient = 1 + INTRABC_DELAY_SB64 + i32::from(self.seq.use_128x128_superblock);
        let wavefront = gradient * (active_sb_row - source_sb_row);
        if source_sb64 >= active_sb64 - INTRABC_DELAY_SB64
            || source_sb_row > active_sb_row
            || source_sb64_col >= active_sb64_col - INTRABC_DELAY_SB64 + wavefront
        {
            return err("AV1 intra block copy from what is not decoded yet");
        }
        Ok(())
    }

}

impl<S: Stored> Reconstructor<'_, S> {
    /// The prediction of a block with intra block copy: 5.11.33, and 7.11.3
    /// for a vector of whole luma samples. Subsampled planes can point
    /// between two samples; the filter takes their average there.
    pub fn predict_intrabc(&mut self, b: &Block) {
        for plane in 0..if b.has_chroma { 3 } else { 1 } {
            let (sx, sy) = self.frame.subsampling(plane);
            let (w4, h4) = if plane == 0 {
                (b.w4, b.h4)
            } else {
                block_size4(subsampled_size(b.size, sx == 1, sy == 1))
            };
            let (x, y) = ((b.col >> sx) * 4, (b.row >> sy) * 4);
            // Eighths of a luma sample are sixteenths of a halved plane.
            let half_x = b.mvs[0][1] & ((8 << sx) - 1) != 0;
            let half_y = b.mvs[0][0] & ((8 << sy) - 1) != 0;
            let from_x = (x as i32 + (b.mvs[0][1] >> (3 + sx))) as usize;
            let from_y = (y as i32 + (b.mvs[0][0] >> (3 + sy))) as usize;
            // lastX and lastY (7.11.3.3): the edges of the coded picture.
            let last_x = ((self.frame.mi_cols * 4) >> sx) - 1;
            let last_y = ((self.frame.mi_rows * 4) >> sy) - 1;
            let layout = &self.picture.layout;
            let published =
                |y: usize| self.picture.band::<S>(layout.band_of(plane, y))[plane].row(y);
            copy_block(
                &mut self.window.planes[plane],
                published,
                (from_x, from_y),
                (x, y),
                (w4 * 4, h4 * 4),
                (half_x, half_y),
                (last_x, last_y),
            );
        }
    }
}

/// The block inter prediction process (7.11.3.4) with the bilinear filter at
/// position 0 or 8, and the rounding of 7.11.3.2 for intra block copy. With
/// half a sample both ways the two stages of the filter keep all bits, so
/// one rounding at the end gives the same.
///
/// Frames that use this have no filters, so all rows are as they will be.
/// `published` gives those above the ones in `plane`.
fn copy_block<'a, S: Sample>(
    plane: &mut Plane<S>,
    published: impl Fn(usize) -> &'a [S],
    (from_x, from_y): (usize, usize),
    (x, y): (usize, usize),
    (w, h): (usize, usize),
    (half_x, half_y): (bool, bool),
    (last_x, last_y): (usize, usize),
) {
    // Samples and rows of the source, with one more where it is halved.
    let mut line = [S::default(); 129];
    let mut next = [S::default(); 129];
    let load = |plane: &Plane<S>, row: usize, line: &mut [S; 129]| {
        let y = (from_y + row).min(last_y);
        let row = if y < plane.top { published(y) } else { plane.row(y) };
        let inside = (last_x + 1).saturating_sub(from_x).min(w + 1);
        line[..inside].copy_from_slice(&row[from_x..from_x + inside]);
        line[inside..=w].fill(row[last_x]);
    };
    load(plane, 0, &mut line);
    for row in 0..h {
        if half_y || row + 1 < h {
            load(plane, row + 1, &mut next);
        }
        let to = &mut plane.row_mut(y + row)[x..][..w];
        let two = |pair: &[S]| pair[0].to_u16() + pair[1].to_u16();
        match (half_x, half_y) {
            (false, false) => to.copy_from_slice(&line[..w]),
            (true, false) => {
                for (to, pair) in to.iter_mut().zip(line.windows(2)) {
                    *to = S::from_u16((two(pair) + 1) >> 1);
                }
            }
            (false, true) => {
                for (to, (&a, &b)) in to.iter_mut().zip(line.iter().zip(&next)) {
                    *to = S::from_u16((two(&[a, b]) + 1) >> 1);
                }
            }
            (true, true) => {
                for (to, (a, b)) in to.iter_mut().zip(line.windows(2).zip(next.windows(2))) {
                    *to = S::from_u16((two(a) + two(b) + 2) >> 2);
                }
            }
        }
        std::mem::swap(&mut line, &mut next);
    }
}
