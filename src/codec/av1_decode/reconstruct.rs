//! From the records of a tile to samples: the prediction of each block
//! (5.11.33), and of each transform block the intra prediction and the
//! residual (5.11.35).

use super::frame::Frame;
use super::inter::{References, Scratch};
use super::intra::Position;
use super::picture::{Band, Layout, Picture, Stored};
use super::records::{Records, Transform};
use super::sample::Depth;
use super::sequence::SequenceHeader;
use super::tables::*;
use super::tile::Block;
use super::transform::{self, add_inverse, Residual};

/// The rows of the picture that are being worked on: a row of superblocks,
/// and room for the rows above it that the filters have not finished yet.
#[derive(Default)]
pub struct Window<S> {
    pub planes: Band<S>,
    /// Of each plane the last row above the superblocks, as it was before any
    /// filter: intra prediction uses it like that (7.11.2).
    above: [Vec<S>; 3],
    /// The first row of the superblocks in each plane.
    start: [usize; 3],
}

impl<S: Stored> Window<S> {
    /// Starts row `row` of superblocks, which are to be decoded into `planes`.
    pub fn start(&mut self, layout: &Layout, row: usize, planes: Band<S>) {
        self.planes = planes;
        layout.prepare(&mut self.planes, row);
        self.start = std::array::from_fn(|plane| layout.sb_start(plane, row));
    }

    /// Keeps what the next row of superblocks needs from before the filters.
    pub fn keep_last_row(&mut self, layout: &Layout) {
        for i in 0..layout.plane_count {
            let last = self.start[i] + (layout.sb_size() >> layout.subsampling(i).1) - 1;
            self.above[i].clear();
            self.above[i].extend_from_slice(self.planes[i].row(last));
        }
    }

    /// The row above row `y` of a plane, before the filters. There is none
    /// above the first one.
    pub fn row_above(&self, plane: usize, y: usize) -> &[S] {
        if y > self.start[plane] {
            self.planes[plane].row(y - 1)
        } else {
            &self.above[plane]
        }
    }
}

/// The buffers of a [`Reconstructor`].
pub struct Buffers<S> {
    /// `Dequant`, columns of at most 32. All 0 between transform blocks.
    coeffs: Box<[i32; 1024]>,
    residual: Residual,
    /// `MaxLumaW` and `MaxLumaH`.
    pub max_luma: (usize, usize),
    pub inter: Scratch<S>,
}

impl<S: Stored> Default for Buffers<S> {
    fn default() -> Self {
        Buffers {
            coeffs: Box::new([0; 1024]),
            residual: Residual::default(),
            max_luma: (0, 0),
            inter: Scratch::default(),
        }
    }
}

/// Reconstructs parts of a tile.
pub struct Reconstructor<'a, S> {
    pub seq: &'a SequenceHeader,
    pub frame: &'a Frame,
    pub records: &'a Records,
    pub refs: &'a References,
    /// The picture itself, for intra block copy: rows above the window are
    /// published.
    pub picture: &'a Picture,
    pub window: &'a mut Window<S>,
    pub work: &'a mut Buffers<S>,
}

impl<S: Stored> Reconstructor<'_, S> {
    /// The bits of a sample.
    #[inline(always)]
    pub fn depth(&self) -> Depth<S> {
        Depth::new(self.seq.bit_depth)
    }

    /// Reconstructs row `row` of superblocks, counted from the tile's first.
    pub fn superblock_row(&mut self, row: usize) {
        let records = self.records;
        let mut place = records.rows[row];
        let end = records.rows.get(row + 1).map_or(records.blocks.len(), |next| next.block);
        for block in &records.blocks[place.block..end] {
            if block.ref_frame[0] > 0 {
                self.predict_inter(block);
            } else if block.is_inter {
                self.predict_intrabc(block);
            }
            let after = place.transform + block.transforms as usize;
            for transform in &records.transforms[place.transform..after] {
                if !block.is_inter {
                    self.predict_transform_block(block, transform);
                }
                if transform.count > 0 {
                    self.add_residual(block, transform, place.coefficient);
                    place.coefficient += usize::from(transform.count);
                }
            }
            place.transform = after;
        }
    }

    /// The intra part of `transform_block()` (5.11.35).
    fn predict_transform_block(&mut self, b: &Block, transform: &Transform) {
        let (plane, tx) = (usize::from(transform.plane), usize::from(transform.tx));
        let (x4, y4) = (usize::from(transform.x4), usize::from(transform.y4));
        let (sx, sy) = self.frame.subsampling(plane);
        let (x, y) = (x4 * 4, y4 * 4);
        // The place in the block, in 4x4 blocks.
        let inside = (x4 - (b.col >> sx), y4 - (b.row >> sy));
        if b.palette_sizes[plane.min(1)] > 0 {
            let palette = &self.records.palettes[b.palette as usize];
            self.predict_palette(palette, plane, (x, y), inside, tx);
        } else {
            let is_cfl = plane > 0 && b.uv_mode == UV_CFL_PRED;
            let mode = match plane {
                0 => b.y_mode,
                _ if is_cfl => DC_PRED,
                _ => b.uv_mode,
            };
            let (left, above) = if plane == 0 {
                (b.avail_left, b.avail_up)
            } else {
                (b.avail_left_chroma, b.avail_up_chroma)
            };
            let position = Position {
                plane,
                x,
                y,
                have_left: left || inside.0 > 0,
                have_above: above || inside.1 > 0,
                have_above_right: transform.have_above_right,
                have_below_left: transform.have_below_left,
            };
            self.predict_intra(b, position, mode, tx);
            if is_cfl {
                self.predict_chroma_from_luma(b, plane, (x, y), tx);
            }
        }
        if plane == 0 {
            let (step_x, step_y) = tx_size4(tx);
            self.work.max_luma = (x + step_x * 4, y + step_y * 4);
        }
    }

    /// The intra prediction of a block that blends it with an inter one
    /// (5.11.33): `w` by `h` samples at (`x`, `y`) of a plane.
    pub fn predict_intra_part(
        &mut self,
        b: &Block,
        plane: usize,
        (x, y): (usize, usize),
        (w, h): (usize, usize),
        mode: u8,
    ) {
        let position = Position {
            plane,
            x,
            y,
            have_left: if plane == 0 { b.avail_left } else { b.avail_left_chroma },
            have_above: if plane == 0 { b.avail_up } else { b.avail_up_chroma },
            // None of the four modes of these blocks looks that far.
            have_above_right: false,
            have_below_left: false,
        };
        let tx = find_tx_size((w / 4).ilog2() as u8, (h / 4).ilog2() as u8);
        self.predict_intra(b, position, mode, tx);
    }

    /// The reconstruction process (7.12.3) with the coefficients from `first`
    /// on.
    fn add_residual(&mut self, b: &Block, transform: &Transform, first: usize) {
        let coeffs = &mut *self.work.coeffs;
        let sum = self.records.load_coefficients(first, usize::from(transform.count), coeffs);
        let shape = transform::Shape {
            tx: usize::from(transform.tx),
            tx_type: transform.tx_type,
            lossless: b.lossless,
            bit_depth: self.seq.bit_depth,
            rows: usize::from(transform.rows),
            cols: usize::from(transform.cols),
            only_dc: transform.only_dc,
            sum,
        };
        let target = &mut self.window.planes[usize::from(transform.plane)];
        let at = target.at(usize::from(transform.x4) * 4, usize::from(transform.y4) * 4);
        let stride = target.stride;
        add_inverse(coeffs, &shape, &mut self.work.residual, &mut target.data[at..], stride);
    }
}
