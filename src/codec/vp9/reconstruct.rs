//! Turning parsed blocks into samples: the prediction and the residual of
//! each block in decoding order (spec 6.4.21, 8.5, 8.6.2), one row of superblocks
//! at a time.
//!
//! Intra prediction (8.5.1) uses samples to the left and above. Those to the
//! left count as missing at the edge of a tile column, the one above and to the
//! left with them, and above and to the right it never goes further than the
//! block itself. So all it reads of other rows is the last line of the one
//! above.

use std::collections::VecDeque;

use super::header::FrameHeader;
use super::inter::{self, Motion, Position, Reference, Scratch};
use super::intra::{self, Edges, DC_PRED};
use super::mode_info::{BlockInfo, BlockMvs};
use super::modes::ModeRow;
use super::parse::{transform_type, uv_tx_size, Coefficients};
use super::picture::{Band, Layout, Plane, ABOVE, ROW_SHIFT};
use super::tables::*;
use super::transform::{reconstruct, Residual};
use super::window::Window;

/// Where the samples of a picture are made, kept for the next one.
#[derive(Default)]
pub struct Reconstruction {
    pub window: Window,
    residual: Box<Residual>,
    scratch: Scratch,
    /// For each block of the row that was looked at ahead, a bit for each plane
    /// that is predicted.
    ahead: VecDeque<u8>,
}

/// What the blocks of a picture are predicted from.
pub struct Sources<'a> {
    pub header: &'a FrameHeader,
    /// LAST_FRAME, GOLDEN_FRAME and ALTREF_FRAME. Empty for an intra frame.
    pub references: &'a [Reference],
}

/// A block being reconstructed.
struct Placed<'a> {
    info: &'a BlockInfo,
    mvs: &'a BlockMvs,
    mi_row: usize,
    mi_col: usize,
    have_left: bool,
}

/// The coefficients that are still to be used.
struct Left<'a> {
    blocks: &'a [[u16; 2]],
    values: &'a [(u16, i16)],
}

impl Reconstruction {
    /// Starts a picture with its first row, in a used buffer if there is one.
    pub fn begin_picture(&mut self, layout: &Layout, spare: Option<Band>) {
        self.window.begin_picture(layout, spare);
        // The picture before may have ended with an error.
        self.ahead.clear();
    }

    /// Reconstructs the blocks of the row in the window that one tile column
    /// covers.
    pub fn add_blocks(&mut self, sources: &Sources, modes: &ModeRow, coefs: &Coefficients) {
        let mut left = Left { blocks: &coefs.blocks, values: &coefs.values };
        for ((info, mvs), &[row, col]) in modes.blocks.iter().zip(&modes.mvs).zip(&modes.places) {
            let (mi_row, mi_col) = (usize::from(row), usize::from(col));
            let block = Placed { info, mvs, mi_row, mi_col, have_left: mi_col > modes.col };
            let ahead = self.ahead.pop_front().unwrap_or(0);
            self.block(sources, &block, ahead, &mut left);
        }
    }

    /// The part of residual( ) (6.4.21) that makes samples: the prediction of
    /// the block and, unless it is skipped, its residual. `ahead` has a bit for
    /// each plane that is predicted already.
    fn block(&mut self, sources: &Sources, block: &Placed, ahead: u8, left: &mut Left) {
        let header = sources.header;
        let info = block.info;
        let is_inter = info.is_inter();
        for plane in 0..3 {
            let sub = usize::from(plane > 0);
            let (num4x4w, num4x4h) = size_in_plane(info, plane);
            // Everything from here on is in 4x4 blocks of the plane, from the
            // left edge of the picture and the top of the row.
            let base_x = (block.mi_col * 2) >> sub;
            let base_y = ((block.mi_row & 7) * 2) >> sub;
            let top = ((block.mi_row & !7) * 2) >> sub;
            if is_inter {
                if ahead >> plane & 1 == 0 {
                    self.predict_inter(sources, block, plane);
                }
                if info.skip {
                    continue;
                }
            }
            let max_x = (header.mi_cols() as usize * 2) >> sub;
            let max_y = ((header.mi_rows() as usize * 2) >> sub) - top;
            let tx_size = if plane == 0 { info.tx_size } else { uv_tx_size(info) };
            let step = 1usize << tx_size;
            let stride = self.window.strides[plane];
            for y in (0..num4x4h).step_by(step) {
                for x in (0..num4x4w).step_by(step) {
                    let x4 = base_x + x;
                    let y4 = base_y + y;
                    if x4 >= max_x || y4 >= max_y {
                        continue;
                    }
                    let samples = self.window.plane(plane);
                    let mut mode = DC_PRED;
                    if !is_inter {
                        mode = if plane > 0 { info.uv_mode } else { info.luma_mode(2 * y + x) };
                        let edges = Edges {
                            have_left: block.have_left || x > 0,
                            have_above: block.mi_row > 0 || y > 0,
                            not_on_right: intra::not_on_right(x, step, num4x4w),
                            max_x: max_x * 4 - 1,
                            max_y: ABOVE + max_y * 4 - 1,
                        };
                        intra::predict(samples, stride, x4 * 4, ABOVE + y4 * 4, u32::from(tx_size) + 2, mode, &edges);
                        if info.skip {
                            continue;
                        }
                    }
                    let (&[count, seen], blocks) = left.blocks.split_first().expect("parsed for this block");
                    left.blocks = blocks;
                    if count == 0 {
                        continue;
                    }
                    let (values, rest) = left.values.split_at(usize::from(count));
                    left.values = rest;
                    for &(place, value) in values {
                        self.residual.coefs[usize::from(place) & 1023] = value;
                    }
                    let start = (ABOVE + y4 * 4) * stride + x4 * 4;
                    reconstruct(
                        &mut samples[start..],
                        stride,
                        &mut self.residual,
                        tx_size,
                        transform_type(plane, tx_size, header.lossless, mode),
                        header.lossless,
                        usize::from(seen),
                    );
                }
            }
        }
    }

    /// Predicts what it can of the blocks of a row before [`Self::add_blocks`]
    /// is called for them: the inter blocks whose reference samples are there.
    /// Those depend on nothing in this picture. `parts` are all tile columns of
    /// the row.
    ///
    /// This is for a row whose turn has not come, since the last samples it
    /// needs are still being made.
    pub fn predict_ahead<'m>(&mut self, sources: &Sources, parts: impl Iterator<Item = &'m ModeRow>) {
        self.ahead.clear();
        for modes in parts {
            for ((info, mvs), &[row, col]) in modes.blocks.iter().zip(&modes.mvs).zip(&modes.places) {
                let block = Placed { info, mvs, mi_row: usize::from(row), mi_col: usize::from(col), have_left: false };
                let mut planes = 0;
                for plane in 0..3 {
                    let mut ready = info.is_inter();
                    predictions(sources, &block, plane, |from: Prediction| {
                        ready &= inter::is_ready(from.reference, from.motion, from.high);
                    });
                    if ready {
                        self.predict_inter(sources, &block, plane);
                        planes |= 1 << plane;
                    }
                }
                self.ahead.push_back(planes);
            }
        }
    }

    /// The inter prediction process (8.5.2) for one plane of a block.
    #[inline(always)]
    fn predict_inter(&mut self, sources: &Sources, block: &Placed, plane: usize) {
        let stride = self.window.strides[plane];
        predictions(sources, block, plane, |Prediction { x, y, wide, high, reference, motion }| {
            let dst = &mut self.window.plane(plane)[(ABOVE + y) * stride + x..];
            inter::predict(dst, stride, reference, motion, wide, high, &mut self.scratch);
        });
    }
}

/// The width and the height of a block in 4x4 blocks of a plane.
#[inline(always)]
fn size_in_plane(info: &BlockInfo, plane: usize) -> (usize, usize) {
    let bsize = info.mi_size.max(BLOCK_8X8);
    let plane_size = if plane == 0 { bsize } else { SS_SIZE_LOOKUP[usize::from(bsize)][1][1] };
    let wide = NUM_4X4_BLOCKS_WIDE_LOOKUP[usize::from(plane_size)];
    let high = NUM_4X4_BLOCKS_HIGH_LOOKUP[usize::from(plane_size)];
    (usize::from(wide), usize::from(high))
}

/// An area to be predicted from one reference.
struct Prediction<'a> {
    /// Its place in the plane, the line counted from the top of the row.
    x: usize,
    y: usize,
    wide: usize,
    high: usize,
    reference: Plane<'a>,
    motion: Motion,
}

/// Calls `f` for all that one plane of a block is predicted from, in order. The
/// luma of a block smaller than 8x8 is predicted in 4x4 pieces.
#[inline(always)]
fn predictions<'a>(sources: &Sources<'a>, block: &Placed, plane: usize, mut f: impl FnMut(Prediction<'a>)) {
    let sub = u32::from(plane > 0);
    let info = block.info;
    let at = Position {
        mi_row: block.mi_row,
        mi_col: block.mi_col,
        mi_rows: sources.header.mi_rows() as usize,
        mi_cols: sources.header.mi_cols() as usize,
        mi_size: info.mi_size,
    };
    let (wide, high) = size_in_plane(info, plane);
    let (x, y) = ((block.mi_col * 8) >> sub, (block.mi_row * 8) >> sub);
    let top = y & !((1 << ROW_SHIFT[plane]) - 1);
    let split = plane == 0 && info.mi_size < BLOCK_8X8;
    for (list, &ref_frame) in info.ref_frame.iter().enumerate() {
        if ref_frame == INTRA_FRAME {
            continue;
        }
        let reference = &sources.references[usize::from(ref_frame) - 1];
        // Checked when the reference was read.
        let Some(scale) = reference.scale else {
            continue;
        };
        let source = reference.picture.plane(plane);
        let pieces = if split { 4 } else { 1 };
        for piece in 0..pieces {
            let (x, y) = (x + 4 * (piece & 1), y + 4 * (piece >> 1));
            let (wide, high) = if split { (4, 4) } else { (wide * 4, high * 4) };
            let mv = if plane > 0 && info.mi_size < BLOCK_8X8 {
                inter::average_mv(block.mvs, list)
            } else {
                block.mvs[piece][list]
            };
            let motion = Motion {
                start: scale.start(x, y, sub, inter::clamp_mv(mv, at, sub)),
                step: (scale.x_step, scale.y_step),
                filter: info.interp_filter,
                average: list == 1,
            };
            f(Prediction { x, y: y - top, wide, high, reference: source, motion });
        }
    }
}
