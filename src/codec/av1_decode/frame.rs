//! What parsing a frame builds up and the filters and later blocks have to
//! know about each block (`YModes`, `MiSizes`, `SegmentIds` and the other
//! arrays that 5.11.5 fills), and the form that samples are kept in.

use std::ops::Range;

use super::header::FrameHeader;
use super::lanes::fill_few;
use super::sample::Sample;
use super::sequence::SequenceHeader;

/// Rows of one plane of samples, from row `top` on. They are stored with
/// whole superblocks, so that a block at the edge of the picture can be
/// written like any other.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Plane<S> {
    pub data: Vec<S>,
    pub stride: usize,
    /// The part of the whole plane that belongs to the picture.
    pub width: usize,
    pub height: usize,
    /// Which row of the plane `data` starts with.
    pub top: usize,
}

impl<S: Sample> Plane<S> {
    #[cfg(test)]
    pub fn new(width: usize, height: usize, padded: (usize, usize)) -> Self {
        let data = vec![S::default(); padded.0 * padded.1];
        Plane { data, stride: padded.0, width, height, top: 0 }
    }

    /// The place of a sample in `data`.
    #[inline(always)]
    pub fn at(&self, x: usize, y: usize) -> usize {
        (y - self.top) * self.stride + x
    }

    /// Whether row `y` is in `data`.
    pub fn holds(&self, y: usize) -> bool {
        y >= self.top && self.at(0, y) < self.data.len()
    }

    /// Row `y` with its padding.
    #[inline]
    pub fn row(&self, y: usize) -> &[S] {
        &self.data[self.at(0, y)..][..self.stride]
    }

    #[inline]
    pub fn row_mut(&mut self, y: usize) -> &mut [S] {
        let at = self.at(0, y);
        &mut self.data[at..][..self.stride]
    }
}

/// What is remembered of a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockInfo {
    /// `MiSize`.
    pub size: u8,
    pub y_mode: u8,
    pub uv_mode: u8,
    pub segment_id: u8,
    pub skip: bool,
    pub skip_mode: bool,
    /// `is_inter`, which is also set for intra block copy.
    pub is_inter: bool,
    /// `PaletteSizeY` and `PaletteSizeUV`.
    pub palette_sizes: [u8; 2],
    /// `RefFrame`: 0 is `INTRA_FRAME` and -1 `NONE`.
    pub ref_frame: [i8; 2],
    /// `Mv`: rows first, in eighths of a sample.
    pub mvs: [[i16; 2]; 2],
    /// `InterpFilters`: down the columns, then along the rows.
    pub interp_filter: [u8; 2],
    pub comp_group_idx: bool,
    pub compound_idx: bool,
    /// The deblocking level (7.14.4) for vertical and horizontal luma edges
    /// and for U and V.
    pub levels: [u8; 4],
}

/// `LrType`, `LrWiener`, `LrSgrSet` and `LrSgrXqd` of one unit (5.11.58).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RestorationUnit {
    #[default]
    None,
    /// The three coded taps of the vertical and of the horizontal filter.
    Wiener([[i8; 3]; 2]),
    SelfGuided { set: u8, xqd: [i8; 2] },
}

/// The restoration units of a plane.
#[derive(Debug, Clone, Default)]
pub struct RestorationUnits {
    /// `unitCols` and `unitRows`.
    pub cols: usize,
    pub rows: usize,
    pub units: Vec<RestorationUnit>,
}

/// `count_units_in_frame()` (5.11.57).
fn count_units(unit_size: usize, frame_size: usize) -> usize {
    ((frame_size + (unit_size >> 1)) / unit_size).max(1)
}

/// A 4x4 block that isn't decoded yet, in [`Frame::map`].
const NOT_DECODED: u32 = u32::MAX;

/// The frame being decoded, without its samples. Its buffers are used for one
/// frame after the other.
#[derive(Default)]
pub struct Frame {
    /// `NumPlanes`.
    pub plane_count: usize,
    pub mi_cols: usize,
    pub mi_rows: usize,
    pub sub_x: usize,
    pub sub_y: usize,
    /// All blocks in the order they were decoded.
    pub blocks: Vec<BlockInfo>,
    /// For each 4x4 luma block, which of `blocks` it is in.
    map: Vec<u32>,
    /// `LoopfilterTxSizes`, by 4x4 block of each plane.
    pub tx_sizes: [Vec<u8>; 3],
    /// `SegmentIds`, empty without segmentation, when they are all 0.
    pub segment_ids: Vec<u8>,
    /// `cdef_idx` of each 64x64 luma block.
    pub cdef_idx: Vec<i8>,
    /// Where blocks have a residual (`skip` is 0): for 8 luma rows and 64
    /// columns, a bit for each 8x8 block, the first one the lowest.
    coded: Vec<u8>,
    pub restoration: [RestorationUnits; 3],
}

impl Frame {
    /// Starts a frame.
    pub fn start(&mut self, seq: &SequenceHeader, header: &FrameHeader) {
        let size = &header.size;
        let (mi_cols, mi_rows) = (size.mi_cols as usize, size.mi_rows as usize);
        (self.mi_cols, self.mi_rows, self.plane_count) = (mi_cols, mi_rows, seq.planes());
        (self.sub_x, self.sub_y) =
            (usize::from(seq.subsampling_x), usize::from(seq.subsampling_y));
        for plane in 0..3 {
            let (sx, sy) = self.subsampling(plane);
            let own = &mut self.restoration[plane];
            own.units.clear();
            if plane >= self.plane_count {
                self.tx_sizes[plane].clear();
                continue;
            }
            self.tx_sizes[plane].resize((mi_cols >> sx) * (mi_rows >> sy), 0);
            let unit = header.restoration.unit_size[plane] as usize;
            (own.cols, own.rows) = (0, 0);
            if unit != 0 {
                let (width, height) = (size.upscaled_width as usize, size.height as usize);
                own.cols = count_units(unit, width.div_ceil(1 << sx));
                own.rows = count_units(unit, height.div_ceil(1 << sy));
            }
            own.units.resize(own.cols * own.rows, RestorationUnit::None);
        }
        self.blocks.clear();
        self.map.clear();
        self.map.resize(mi_cols * mi_rows, NOT_DECODED);
        self.segment_ids.clear();
        if header.segmentation.enabled {
            self.segment_ids.resize(mi_cols * mi_rows, 0);
        }
        self.cdef_idx.clear();
        self.cdef_idx.resize(mi_cols.div_ceil(16) * mi_rows.div_ceil(16), -1);
        self.coded.clear();
        self.coded.resize(mi_cols.div_ceil(16) * mi_rows.div_ceil(2), 0);
    }

    /// Which 8x8 blocks with their first row of 4x4 blocks at `row` have a
    /// residual, 64 luma columns after the other.
    pub fn coded_blocks(&self, row: usize) -> &[u8] {
        let cols = self.mi_cols.div_ceil(16);
        &self.coded[row / 2 * cols..][..cols]
    }

    /// The subsampling shifts of a plane.
    pub fn subsampling(&self, plane: usize) -> (usize, usize) {
        if plane == 0 {
            (0, 0)
        } else {
            (self.sub_x, self.sub_y)
        }
    }

    /// The block at a 4x4 position that is known to be decoded.
    #[inline]
    pub fn block(&self, row: usize, col: usize) -> &BlockInfo {
        &self.blocks[self.map[row * self.mi_cols + col] as usize]
    }

    /// The block at a 4x4 position, if it is decoded.
    pub fn decoded_block(&self, row: usize, col: usize) -> Option<&BlockInfo> {
        self.blocks.get(self.map[row * self.mi_cols + col] as usize)
    }

    /// For each 4x4 block of a row, which of `blocks` it is in.
    pub fn block_numbers(&self, row: usize) -> &[u32] {
        &self.map[row * self.mi_cols..][..self.mi_cols]
    }

    /// Adds tiles that were parsed into another frame. `places` has the rows and
    /// columns of 4x4 blocks in each.
    pub fn add_tiles(
        &mut self,
        from: &Frame,
        places: impl Iterator<Item = (Range<usize>, Range<usize>)>,
    ) {
        let first = self.blocks.len() as u32;
        self.blocks.extend_from_slice(&from.blocks);
        for (rows, cols) in places {
            for row in rows.clone() {
                let row = row * self.mi_cols;
                let part = row + cols.start..row + cols.end;
                for (to, number) in self.map[part.clone()].iter_mut().zip(&from.map[part.clone()]) {
                    *to = first + number;
                }
                if !self.segment_ids.is_empty() {
                    self.segment_ids[part.clone()].copy_from_slice(&from.segment_ids[part]);
                }
            }
            for plane in 0..self.plane_count {
                let (sx, sy) = self.subsampling(plane);
                for row in rows.start >> sy..rows.end >> sy {
                    let row = row * (self.mi_cols >> sx);
                    let part = row + (cols.start >> sx)..row + (cols.end >> sx);
                    self.tx_sizes[plane][part.clone()].copy_from_slice(&from.tx_sizes[plane][part]);
                }
            }
            // Tiles start with whole superblocks.
            for row in rows.start / 16..rows.end.div_ceil(16) {
                let row = row * self.mi_cols.div_ceil(16);
                let part = row + cols.start / 16..row + cols.end.div_ceil(16);
                self.cdef_idx[part.clone()].copy_from_slice(&from.cdef_idx[part]);
            }
            for row in rows.start / 2..rows.end.div_ceil(2) {
                let row = row * self.mi_cols.div_ceil(16);
                let part = row + cols.start / 16..row + cols.end.div_ceil(16);
                self.coded[part.clone()].copy_from_slice(&from.coded[part]);
            }
        }
        // Each unit is read in one tile, which need not be the one it lies in.
        for (own, from) in self.restoration.iter_mut().zip(&from.restoration) {
            for (own, from) in own.units.iter_mut().zip(&from.units) {
                if *from != RestorationUnit::None {
                    *own = *from;
                }
            }
        }
    }

    /// Records a block of `w` by `h` 4x4 blocks.
    pub fn add_block(&mut self, row: usize, col: usize, (w, h): (usize, usize), info: BlockInfo) {
        let index = self.blocks.len() as u32;
        self.blocks.push(info);
        let cols = col..(col + w).min(self.mi_cols);
        for row in row..(row + h).min(self.mi_rows) {
            let row = row * self.mi_cols;
            fill_few(&mut self.map[row + cols.start..row + cols.end], index);
            if !self.segment_ids.is_empty() {
                fill_few(&mut self.segment_ids[row + cols.start..row + cols.end], info.segment_id);
            }
        }
        if !info.skip {
            let (first, end) = (cols.start / 2, cols.end.div_ceil(2));
            // At most two bytes in a row, the size of the largest block.
            for part in first / 8..end.div_ceil(8) {
                let bit = |col: usize| col.clamp(part * 8, part * 8 + 8) - part * 8;
                let bits = (0xffu32 << bit(first)) as u8 & !(0xffu32 << bit(end)) as u8;
                for row in row / 2..(row + h).min(self.mi_rows).div_ceil(2) {
                    self.coded[row * self.mi_cols.div_ceil(16) + part] |= bits;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing;
    use super::*;

    /// 7.15: a block of 8x8 is left out if all four of its 4x4 blocks are.
    #[test]
    fn coded_blocks_are_those_that_are_not_skipped() {
        let parts = testing::first_frame(testing::DEFAULT);
        let mut frame = Frame::default();
        frame.start(&parts.seq, &parts.header);
        let (cols, rows) = (frame.mi_cols, frame.mi_rows);
        assert_eq!((cols, rows), (44, 36));
        let skipped = BlockInfo { skip: true, ..testing::block_info(0, 0, [0; 2]) };
        let coded = BlockInfo { skip: false, ..skipped };
        frame.add_block(0, 0, (32, 32), skipped);
        frame.add_block(0, 32, (32, 32), skipped);
        frame.add_block(32, 0, (32, 32), coded);
        frame.add_block(32, 32, (32, 32), skipped);
        // Sizes up to 64x64, some of them past the edges, and single 4x4 blocks.
        for (row, col, size) in [
            (0, 16, (16, 16)),
            (16, 40, (8, 2)),
            (18, 40, (1, 1)),
            (21, 43, (1, 1)),
            (24, 8, (4, 8)),
            (24, 14, (2, 1)),
            (35, 32, (1, 1)),
        ] {
            frame.add_block(row, col, size, coded);
        }
        for row in (0..rows).step_by(2) {
            let bits = frame.coded_blocks(row);
            assert_eq!(bits.len(), 3);
            for col in (0..cols).step_by(2) {
                let four = [(0, 0), (0, 1), (1, 0), (1, 1)];
                let is_coded = four.iter().any(|(y, x)| !frame.block(row + y, col + x).skip);
                let bit = bits[col / 16] >> (col % 16 / 2) & 1;
                assert_eq!(bit == 1, is_coded, "row {row}, column {col}");
            }
            assert_eq!(bits[2] >> 6, 0, "there is nothing beyond the picture");
        }
        frame.start(&parts.seq, &parts.header);
        assert!((0..rows).step_by(2).all(|row| frame.coded_blocks(row) == [0; 3]));
    }
}
