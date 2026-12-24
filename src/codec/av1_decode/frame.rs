//! What decoding a frame builds up: its samples, and what the filters and
//! later blocks have to know about each block (`YModes`, `MiSizes`,
//! `SegmentIds` and the other arrays that 5.11.5 fills).

use super::header::FrameHeader;
use super::sequence::SequenceHeader;

/// One plane of samples. Its rows are stored with whole superblocks, so
/// that a block at the edge of the picture can be written like any other.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Plane {
    pub data: Vec<u16>,
    pub stride: usize,
    /// The part that belongs to the picture.
    pub width: usize,
    pub height: usize,
}

impl Plane {
    #[cfg(test)]
    pub fn new(width: usize, height: usize, padded: (usize, usize)) -> Plane {
        Plane::with_buffer(Vec::new(), (width, height), padded)
    }

    /// A plane that has room for `padded` samples. The buffer `data` keeps
    /// what it held: all of it is written before it is read.
    pub fn with_buffer(
        mut data: Vec<u16>,
        (width, height): (usize, usize),
        padded: (usize, usize),
    ) -> Plane {
        data.resize(padded.0 * padded.1, 0);
        Plane { data, stride: padded.0, width, height }
    }

    /// Row `y` with its padding.
    pub fn row(&self, y: usize) -> &[u16] {
        &self.data[y * self.stride..][..self.stride]
    }

    pub fn row_mut(&mut self, y: usize) -> &mut [u16] {
        &mut self.data[y * self.stride..][..self.stride]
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

/// The frame being decoded. Its buffers are used for one frame after the
/// other, but for the planes.
#[derive(Default)]
pub struct Frame {
    /// `CurrFrame`.
    pub planes: [Plane; 3],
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
    pub restoration: [RestorationUnits; 3],
}

impl Frame {
    /// Starts a frame, with `buffers` for its samples.
    pub fn start(&mut self, seq: &SequenceHeader, header: &FrameHeader, buffers: [Vec<u16>; 3]) {
        let size = &header.size;
        let (mi_cols, mi_rows) = (size.mi_cols as usize, size.mi_rows as usize);
        (self.mi_cols, self.mi_rows, self.plane_count) = (mi_cols, mi_rows, seq.planes());
        (self.sub_x, self.sub_y) =
            (usize::from(seq.subsampling_x), usize::from(seq.subsampling_y));
        // Whole superblocks of the larger size.
        let mut padded =
            ((mi_cols * 4).next_multiple_of(128), (mi_rows * 4).next_multiple_of(128));
        if padded.0 % 1024 == 0 {
            // The samples of a column would share a few cache lines.
            padded.0 += 64;
        }
        for (plane, buffer) in buffers.into_iter().enumerate() {
            let (sx, sy) = self.subsampling(plane);
            let own = &mut self.restoration[plane];
            if plane >= self.plane_count {
                self.planes[plane] = Plane::default();
                self.tx_sizes[plane].clear();
                own.units.clear();
                continue;
            }
            let (width, height) = (size.width as usize, size.height as usize);
            let area = (width.div_ceil(1 << sx), height.div_ceil(1 << sy));
            self.planes[plane] =
                Plane::with_buffer(buffer, area, (padded.0 >> sx, padded.1 >> sy));
            self.tx_sizes[plane].resize((mi_cols >> sx) * (mi_rows >> sy), 0);
            let unit = header.restoration.unit_size[plane] as usize;
            (own.cols, own.rows) = (0, 0);
            if unit != 0 {
                let upscaled = size.upscaled_width as usize;
                own.cols = count_units(unit, upscaled.div_ceil(1 << sx));
                own.rows = count_units(unit, area.1);
            }
            own.units.clear();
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

    /// Records a block of `w` by `h` 4x4 blocks.
    pub fn add_block(&mut self, row: usize, col: usize, (w, h): (usize, usize), info: BlockInfo) {
        let index = self.blocks.len() as u32;
        self.blocks.push(info);
        let cols = col..(col + w).min(self.mi_cols);
        for row in row..(row + h).min(self.mi_rows) {
            let row = row * self.mi_cols;
            self.map[row + cols.start..row + cols.end].fill(index);
            if !self.segment_ids.is_empty() {
                self.segment_ids[row + cols.start..row + cols.end].fill(info.segment_id);
            }
        }
    }
}
