//! What is kept of a picture's blocks: for the blocks parsed after them, for
//! the reconstruction and the loop filter, and for the next picture, whose
//! vectors (6.5) and segment ids (6.4.14) are predicted from this one's.
//!
//! The unit is a [`ModeRow`], the blocks of one row of superblocks in one tile
//! column. It is published as soon as it is parsed (see
//! [`frame_threads`](crate::codec::frame_threads)), long before the samples
//! are there: all that the next picture asks of it is at the place of its own
//! block, so two pictures can be parsed one row apart.

use std::sync::Arc;

use super::mode_info::{BlockInfo, BlockMvs};
use super::tables::{NUM_8X8_BLOCKS_HIGH_LOOKUP, NUM_8X8_BLOCKS_WIDE_LOOKUP};
use crate::codec::frame_threads::{BandWriter, Bands, Stash};

/// The blocks of a row of superblocks in a tile column, in decoding order,
/// and which of them covers each 8x8 position.
#[derive(Clone, Debug, Default)]
pub struct ModeRow {
    /// The first position, and how many there are of them inside the picture.
    pub row: usize,
    pub col: usize,
    rows: usize,
    cols: usize,
    /// Index into `blocks` and `mvs` for each position, row by row. A tile is
    /// at most 64 superblocks wide, so there are at most 4096 blocks.
    grid: Vec<u16>,
    pub blocks: Vec<BlockInfo>,
    pub mvs: Vec<BlockMvs>,
    /// Row and column of each block's first position.
    pub places: Vec<[u16; 2]>,
    /// SegmentIds, one for each position, row by row. Only there when the
    /// picture has a new map.
    segment_ids: Vec<u8>,
}

impl ModeRow {
    /// Makes this an empty row at a position.
    pub fn begin(&mut self, row: usize, col: usize, rows: usize, cols: usize) {
        (self.row, self.col, self.rows, self.cols) = (row, col, rows, cols);
        // Every position is stored before it is read.
        self.grid.resize(rows * cols, 0);
        self.blocks.clear();
        self.mvs.clear();
        self.places.clear();
        self.segment_ids.clear();
    }

    /// The index in `blocks` and `mvs` of the block at a position of the
    /// picture.
    #[inline(always)]
    pub fn index(&self, row: usize, col: usize) -> usize {
        usize::from(self.grid[(row - self.row) * self.cols + col - self.col])
    }

    /// The columns of positions it covers.
    pub fn cols(&self) -> std::ops::Range<usize> {
        self.col..self.col + self.cols
    }

    #[inline(always)]
    pub fn block(&self, row: usize, col: usize) -> &BlockInfo {
        &self.blocks[self.index(row, col)]
    }

    /// Stores a block over the part of its area that is inside the picture.
    pub fn store(&mut self, row: usize, col: usize, info: BlockInfo, mvs: BlockMvs) {
        let index = self.blocks.len() as u16;
        self.blocks.push(info);
        self.mvs.push(mvs);
        self.places.push([row as u16, col as u16]);
        let (row, col) = (row - self.row, col - self.col);
        let high = usize::from(NUM_8X8_BLOCKS_HIGH_LOOKUP[usize::from(info.mi_size)]).min(self.rows - row);
        let wide = usize::from(NUM_8X8_BLOCKS_WIDE_LOOKUP[usize::from(info.mi_size)]).min(self.cols - col);
        for line in self.grid[row * self.cols..].chunks_exact_mut(self.cols).take(high) {
            line[col..col + wide].fill(index);
        }
    }

    /// Keeps the segment ids, once all blocks are stored.
    pub fn keep_segment_ids(&mut self) {
        let ids = self.grid.iter().map(|&at| self.blocks[usize::from(at)].segment_id);
        self.segment_ids.extend(ids);
    }

    /// The smallest segment id in an area of `wide` by `high` positions, as
    /// far as they are inside this row.
    pub fn least_segment_id(&self, row: usize, col: usize, wide: usize, high: usize) -> u8 {
        let (row, col) = (row - self.row, col - self.col);
        let end = (col + wide).min(self.cols);
        self.segment_ids
            .chunks_exact(self.cols)
            .skip(row)
            .take(high)
            .flat_map(|line| &line[col..end])
            .fold(7, |least, &id| least.min(id))
    }
}

/// Where a tile column ends, and its blocks.
#[derive(Clone, Debug)]
struct Column {
    end: usize,
    rows: Arc<Bands<ModeRow>>,
}

/// The blocks of a picture. They may still be on their way.
#[derive(Clone, Debug)]
pub struct ModeMap {
    columns: Arc<[Column]>,
}

impl ModeMap {
    /// A map without blocks for a picture of `mi_rows` rows of positions, and
    /// what publishes each tile column. `columns` holds where those start and
    /// end.
    pub fn new(
        mi_rows: usize,
        columns: impl Iterator<Item = (usize, usize)>,
        stash: &Arc<Stash<ModeRow>>,
    ) -> (ModeMap, Vec<BandWriter<ModeRow>>) {
        let (columns, writers): (Vec<_>, Vec<_>) = columns
            .map(|(start, end)| {
                let spare = Arc::clone(stash);
                let blank = move |row: usize| {
                    let mut blank = spare.take().unwrap_or_default();
                    blank.begin(row * 8, start, (mi_rows - row * 8).min(8), end - start);
                    blank.grid.fill(0);
                    blank.blocks.push(BlockInfo::default());
                    blank.mvs.push(BlockMvs::default());
                    blank.keep_segment_ids();
                    blank
                };
                let (rows, writer) = Bands::new(mi_rows.div_ceil(8), Arc::clone(stash), blank);
                (Column { end, rows }, writer)
            })
            .unzip();
        (ModeMap { columns: columns.into() }, writers)
    }

    /// The row of superblocks at `sb_row`, in the tile column that holds the
    /// position `mi_col`. Waits until it is parsed.
    pub fn row(&self, sb_row: usize, mi_col: usize) -> &ModeRow {
        let column = self.columns.iter().find(|column| mi_col < column.end);
        column.expect("the position is inside the picture").rows.wait(sb_row)
    }

    /// Whether all of the row of superblocks at `sb_row` is parsed.
    pub fn has_row(&self, sb_row: usize) -> bool {
        self.columns.iter().all(|column| column.rows.get(sb_row).is_some())
    }

    /// The parts of a row of superblocks from left to right, one for each tile
    /// column. That of an empty one has no blocks.
    pub fn parts(&self, sb_row: usize) -> impl Iterator<Item = &ModeRow> {
        self.columns.iter().map(move |column| column.rows.wait(sb_row))
    }

    /// The row above the one at `sb_row` in one tile column.
    pub fn above(&self, column: usize, sb_row: usize) -> Option<&ModeRow> {
        Some(self.columns[column].rows.wait(sb_row.checked_sub(1)?))
    }
}
