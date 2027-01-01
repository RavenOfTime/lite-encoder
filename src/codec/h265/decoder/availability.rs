//! Which samples around a block are already decoded and may be used.
//!
//! Written from ITU-T H.265 (09/2023), clauses 6.4.1 (availability in
//! z-scan order) and 8.4.4.2.2 (which samples intra prediction leaves out
//! under `constrained_intra_pred_flag`).
//!
//! 6.4.1 asks whether a sample is inside the picture, decoded before the
//! current one, and in the same slice and tile. Slices and tiles are made
//! of whole coding tree blocks, so that part is settled once for each of
//! them, in [`CtbNeighbours`]. Whether a sample is decoded yet is what
//! [`Reconstructed`] keeps, one bit for each 4x4 luma block, so that a
//! whole edge is looked up at once and not sample by sample.

use super::intra::Available;
use super::picture::{Picture, NOT_DECODED};
use super::sample::Sample;
use super::tiles::TileLayout;

/// The coding tree block being decoded, and which of its neighbours are
/// available to it: decoded, in the same slice and in the same tile.
#[derive(Clone, Copy, Default, Debug)]
pub struct CtbNeighbours {
    /// Its top left luma sample, and its size.
    pub x: usize,
    pub y: usize,
    pub size: usize,
    pub left: bool,
    pub above_left: bool,
    pub above: bool,
    pub above_right: bool,
}

impl CtbNeighbours {
    /// For the block with raster address `rs` in the slice `slice_addr`.
    pub fn new<S: Sample>(
        pic: &Picture<S>,
        tiles: &TileLayout,
        rs: usize,
        slice_addr: u32,
        log2_ctb: u32,
    ) -> CtbNeighbours {
        debug_assert_ne!(slice_addr, NOT_DECODED);
        let (column, row) = (rs % tiles.width, rs / tiles.width);
        let available = |at: usize| {
            pic.slice_addr[at] == slice_addr && tiles.tile_id[at] == tiles.tile_id[rs]
        };
        CtbNeighbours {
            x: column << log2_ctb,
            y: row << log2_ctb,
            size: 1 << log2_ctb,
            left: column > 0 && available(rs - 1),
            above_left: column > 0 && row > 0 && available(rs - tiles.width - 1),
            above: row > 0 && available(rs - tiles.width),
            above_right: column + 1 < tiles.width
                && row > 0
                && available(rs - tiles.width + 1),
        }
    }

    /// Whether luma `(x, y)` is in this coding tree block or in a
    /// neighbour that is available. Only for places at most one coding
    /// tree block away. Within the current one this does not say whether
    /// the sample is decoded yet.
    #[inline]
    pub fn covers(&self, x: isize, y: isize) -> bool {
        let (left, top) = (self.x as isize, self.y as isize);
        let (right, bottom) = (left + self.size as isize, top + self.size as isize);
        if y < top {
            if x < left {
                self.above_left
            } else if x < right {
                self.above
            } else {
                self.above_right
            }
        } else if x < left {
            // What is below the left neighbour comes after this block.
            self.left && y < bottom
        } else {
            x < right && y < bottom
        }
    }
}

/// The most 4x4 blocks along the side of a coding tree block.
const MAX_UNITS: usize = 16;

/// Which 4x4 luma blocks of the current coding tree block and along its
/// edges are reconstructed and may be used for intra prediction.
///
/// The same bits are kept twice, by row and by column, so that a run of
/// blocks above another and one to its left are both a shift away. In both
/// there is one more row and column before the coding tree block's own, for
/// the last ones of its neighbours.
#[derive(Default)]
pub struct Reconstructed {
    /// Bit 0 is the column to the left of the coding tree block, bit 1 its
    /// first column. Row 0 is above the coding tree block and reaches on
    /// over the next one to the right.
    rows: [u64; MAX_UNITS + 1],
    /// Bit 0 is the row above the coding tree block.
    columns: [u32; MAX_UNITS + 1],
    units: usize,
    /// The last row of the lowest coding tree block decoded in each column
    /// of them, bit 0 at its left end.
    bottoms: Vec<u16>,
    /// `bottoms` of the coding tree block before, from the row above.
    replaced: u16,
    column: usize,
}

impl Reconstructed {
    pub fn begin_picture(&mut self, ctbs_per_row: usize) {
        self.bottoms.clear();
        self.bottoms.resize(ctbs_per_row, 0);
    }

    pub fn begin_ctb(&mut self, ctb: &CtbNeighbours) {
        // The block before was the left neighbour, if that is available.
        let last = self.columns[self.units];
        let units = ctb.size / 4;
        let column = ctb.x / ctb.size;
        let bit = |bits: u16, at: usize| u64::from(bits >> at & 1);
        let mut above = 0;
        if ctb.above_left {
            above |= bit(self.replaced, units - 1);
        }
        if ctb.above {
            above |= u64::from(self.bottoms[column]) << 1;
        }
        if ctb.above_right {
            above |= u64::from(self.bottoms[column + 1]) << (1 + units);
        }
        let left = if ctb.left { last & !1 } else { 0 };
        self.rows = [0; MAX_UNITS + 1];
        self.columns = [0; MAX_UNITS + 1];
        self.rows[0] = above;
        for i in 1..=units {
            self.rows[i] = u64::from(left >> i & 1);
            self.columns[i] = (above >> i & 1) as u32;
        }
        self.columns[0] = left | (above & 1) as u32;
        self.units = units;
        self.column = column;
    }

    pub fn end_ctb(&mut self) {
        let bottom = (self.rows[self.units] >> 1) as u16;
        self.replaced = std::mem::replace(&mut self.bottoms[self.column], bottom);
    }

    /// Marks the square of `size` luma samples at `(x, y)`, counted from
    /// the coding tree block's corner.
    #[inline]
    pub fn mark(&mut self, x: usize, y: usize, size: usize) {
        let (x, y, units) = (x / 4, y / 4, size / 4);
        let run = (1u32 << units) - 1;
        for row in &mut self.rows[y + 1..=y + units] {
            *row |= u64::from(run) << (x + 1);
        }
        for column in &mut self.columns[x + 1..=x + units] {
            *column |= run << (y + 1);
        }
    }

    /// The neighbours of the square of `size` luma samples at `(x, y)`,
    /// counted from the coding tree block's corner.
    #[inline]
    pub fn around(&self, x: usize, y: usize, size: usize) -> Available {
        self.beside(x, y, size, size)
    }

    /// The same for a block that covers more or fewer columns of the luma
    /// plane than rows, as one of 4:2:2 chroma does.
    #[inline]
    pub fn beside(&self, x: usize, y: usize, width: usize, height: usize) -> Available {
        let (x, y) = (x / 4, y / 4);
        // Twice the size, in 4x4 blocks: at most 16 for a 32x32 block.
        let run = |size: usize| (1u32 << (size / 2)) - 1;
        Available {
            left: self.columns[x] >> (y + 1) & run(height),
            above: (self.rows[y] >> (x + 1)) as u32 & run(width),
            corner: self.rows[y] >> x & 1 != 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::noise::Noise;
    use super::*;
    use crate::codec::h265::params::{Pps, Sps};

    /// `MinTbAddrZs` for 4x4 blocks (equation 6-10).
    fn z_scan_address(tiles: &TileLayout, log2_ctb: u32, x: usize, y: usize) -> u32 {
        let rs = (y >> (log2_ctb - 2)) * tiles.width + (x >> (log2_ctb - 2));
        let mut address = tiles.rs_to_ts[rs] << ((log2_ctb - 2) * 2);
        for i in 0..log2_ctb - 2 {
            let m = 1 << i;
            address += if m & x != 0 { m * m } else { 0 } as u32;
            address += if m & y != 0 { 2 * m * m } else { 0 } as u32;
        }
        address
    }

    /// Goes through whole pictures of blocks of random sizes, with slices
    /// and tiles, and compares every answer with 6.4.1 as it stands.
    #[test]
    fn answers_are_those_of_the_clause() {
        let mut noise = Noise::new(5);
        for round in 0..60 {
            let log2_ctb = 4 + round % 3;
            let (width, height) = (
                noise.between(1, 20) as usize * 8,
                noise.between(1, 20) as usize * 8,
            );
            let sps = Sps {
                pic_width_in_luma_samples: width as u16,
                pic_height_in_luma_samples: height as u16,
                log2_diff_max_min_luma_coding_block_size: log2_ctb as u8 - 3,
                ..Sps::default()
            };
            let mut pps = Pps::default();
            if sps.pic_width_in_ctbs_y() > 2 && sps.pic_height_in_ctbs_y() > 1 && round % 2 == 0 {
                pps.tiles_enabled_flag = 1;
                pps.uniform_spacing_flag = 1;
                pps.num_tile_columns_minus1 = 1;
                pps.num_tile_rows_minus1 = 1;
            }
            let tiles = TileLayout::new(&sps, &pps).unwrap();
            let mut pic = Picture::<u8>::default();
            pic.begin_whole(&sps, &pps, 0);
            let mut state = Reconstructed::default();
            state.begin_picture(tiles.width);
            let mut slice = 0;
            for &rs in &tiles.ts_to_rs {
                if noise.between(0, 3) == 0 {
                    slice = rs;
                }
                let ctb = CtbNeighbours::new(&pic, &tiles, rs as usize, slice, log2_ctb);
                pic.slice_addr[rs as usize] = slice;
                state.begin_ctb(&ctb);
                let expected = |xc: usize, yc: usize, xn: isize, yn: isize| -> bool {
                    if xn < 0 || yn < 0 || xn >= width as isize || yn >= height as isize {
                        return false;
                    }
                    let (xn, yn) = (xn as usize, yn as usize);
                    let at = |x, y| z_scan_address(&tiles, log2_ctb, x / 4, y / 4);
                    let nb = (yn >> log2_ctb) * tiles.width + (xn >> log2_ctb);
                    at(xn, yn) < at(xc, yc)
                        && pic.slice_addr[nb] == slice
                        && tiles.tile_id[nb] == tiles.tile_id[rs as usize]
                };
                // Blocks of 8 and 4 samples, in z-scan order.
                let mut stack = vec![(ctb.x, ctb.y, ctb.size)];
                while let Some((x, y, size)) = stack.pop() {
                    if x >= width || y >= height {
                        continue;
                    }
                    let whole = x + size <= width && y + size <= height && size <= 32;
                    if !whole || (size > 4 && noise.between(0, 1) == 0) {
                        let half = size / 2;
                        for (dx, dy) in [(half, half), (0, half), (half, 0), (0, 0)] {
                            stack.push((x + dx, y + dy, half));
                        }
                        continue;
                    }
                    let found = state.around(x - ctb.x, y - ctb.y, size);
                    let (xs, ys) = (x as isize, y as isize);
                    for i in 0..size / 2 {
                        let along = 4 * i as isize;
                        let left = expected(x, y, xs - 1, ys + along);
                        let above = expected(x, y, xs + along, ys - 1);
                        assert_eq!(found.left >> i & 1 != 0, left, "left {i} of {x}, {y}, {size}");
                        assert_eq!(found.above >> i & 1 != 0, above, "above {i} of {x}, {y}");
                        // What is not there may be in a neighbour that is.
                        assert!(!left || ctb.covers(xs - 1, ys + along));
                        assert!(!above || ctb.covers(xs + along, ys - 1));
                    }
                    assert_eq!(found.corner, expected(x, y, xs - 1, ys - 1), "corner of {x}, {y}");
                    state.mark(x - ctb.x, y - ctb.y, size);
                }
                state.end_ctb();
            }
        }
    }
}
