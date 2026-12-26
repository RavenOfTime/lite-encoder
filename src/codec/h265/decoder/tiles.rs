//! Tiles and the order of coding tree blocks.
//!
//! Written from ITU-T H.265 (09/2023), clause 6.5.1.

use crate::codec::h265::params::{Pps, Sps};
use crate::Error;

/// Where each coding tree block of a picture comes in decoding order, and
/// which tile it is in.
pub struct TileLayout {
    /// `PicWidthInCtbsY` and `PicHeightInCtbsY`.
    pub width: usize,
    pub height: usize,
    /// `CtbAddrRsToTs`.
    pub rs_to_ts: Vec<u32>,
    /// `CtbAddrTsToRs`.
    pub ts_to_rs: Vec<u32>,
    /// `TileId`, by raster scan address and not by tile scan address as in
    /// the standard: every use of it starts from a place in the picture.
    pub tile_id: Vec<u32>,
    /// `colBd` of the tile column each column of coding tree blocks is in.
    pub tile_start: Vec<u32>,
    /// For each row of coding tree blocks, the row after the last of those
    /// that are complete only together with it. With tiles next to each other
    /// they are the rows of a tile, and otherwise it is just the next row.
    pub row_ends: Vec<usize>,
}

/// `colBd` or `rowBd` (equations 6-3 to 6-6) for a picture `size` coding
/// tree blocks wide or high.
fn boundaries(size: usize, count: usize, uniform: bool, minus1: &[u16]) -> Option<Vec<usize>> {
    if count > size {
        return None;
    }
    if uniform {
        return Some((0..=count).map(|i| i * size / count).collect());
    }
    let mut out = vec![0];
    for i in 0..count - 1 {
        out.push(out[i] + usize::from(*minus1.get(i)?) + 1);
    }
    // The last one takes the rest, and has to have some.
    (out[count - 1] < size).then(|| {
        out.push(size);
        out
    })
}

impl TileLayout {
    pub fn new(sps: &Sps, pps: &Pps) -> Result<TileLayout, Error> {
        let width = sps.pic_width_in_ctbs_y() as usize;
        let height = sps.pic_height_in_ctbs_y() as usize;
        let tiles = pps.tiles_enabled_flag != 0;
        let count = |minus1: u8| if tiles { usize::from(minus1) + 1 } else { 1 };
        let uniform = !tiles || pps.uniform_spacing_flag != 0;
        let col_bd =
            boundaries(width, count(pps.num_tile_columns_minus1), uniform, &pps.column_width_minus1);
        let row_bd =
            boundaries(height, count(pps.num_tile_rows_minus1), uniform, &pps.row_height_minus1);
        let (Some(col_bd), Some(row_bd)) = (col_bd, row_bd) else {
            return Err(Error::Decode("H.265 PPS tiles do not fit the picture".into()));
        };

        let size = width * height;
        let mut layout = TileLayout {
            width,
            height,
            rs_to_ts: vec![0; size],
            ts_to_rs: Vec::with_capacity(size),
            tile_id: vec![0; size],
            tile_start: Vec::with_capacity(width),
            row_ends: Vec::with_capacity(height),
        };
        for rows in row_bd.windows(2) {
            let end = |row: usize| if col_bd.len() > 2 { rows[1] } else { row + 1 };
            layout.row_ends.extend((rows[0]..rows[1]).map(end));
        }
        for cols in col_bd.windows(2) {
            layout.tile_start.extend((cols[0]..cols[1]).map(|_| cols[0] as u32));
        }
        // Going through the picture tile by tile gives the tile scan
        // itself, so the two address lists fill up together.
        let mut tile_id = 0;
        for rows in row_bd.windows(2) {
            for cols in col_bd.windows(2) {
                for y in rows[0]..rows[1] {
                    for x in cols[0]..cols[1] {
                        let rs = y * width + x;
                        layout.rs_to_ts[rs] = layout.ts_to_rs.len() as u32;
                        layout.ts_to_rs.push(rs as u32);
                        layout.tile_id[rs] = tile_id;
                    }
                }
                tile_id += 1;
            }
        }
        Ok(layout)
    }

    /// `PicSizeInCtbsY`.
    pub fn ctb_count(&self) -> usize {
        self.ts_to_rs.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A picture `width` by `height` coding tree blocks of 16x16.
    fn layout(width: u16, height: u16, pps: Pps) -> Result<TileLayout, Error> {
        let sps = Sps {
            log2_diff_max_min_luma_coding_block_size: 1,
            pic_width_in_luma_samples: width * 16,
            pic_height_in_luma_samples: height * 16,
            ..Sps::default()
        };
        TileLayout::new(&sps, &pps)
    }

    #[test]
    fn without_tiles_both_scans_are_the_same() {
        let layout = layout(5, 3, Pps::default()).unwrap();
        assert_eq!((layout.width, layout.height, layout.ctb_count()), (5, 3, 15));
        assert!(layout.rs_to_ts.iter().zip(0..).all(|(&ts, rs)| ts == rs));
        assert_eq!(layout.rs_to_ts, layout.ts_to_rs);
        assert_eq!(layout.tile_id, [0; 15]);
        assert_eq!(layout.tile_start, [0; 5]);
        assert_eq!(layout.row_ends, [1, 2, 3]);
    }

    #[test]
    fn uniform_tiles_follow_the_equation() {
        let pps = Pps {
            tiles_enabled_flag: 1,
            uniform_spacing_flag: 1,
            num_tile_columns_minus1: 2,
            num_tile_rows_minus1: 1,
            ..Pps::default()
        };
        // Columns of 1, 2 and 2 and rows of 1 and 2.
        let layout = layout(5, 3, pps).unwrap();
        assert_eq!(layout.tile_id, [0, 1, 1, 2, 2, 3, 4, 4, 5, 5, 3, 4, 4, 5, 5]);
        assert_eq!(layout.ts_to_rs, [0, 1, 2, 3, 4, 5, 10, 6, 7, 11, 12, 8, 9, 13, 14]);
        assert_eq!(layout.tile_start, [0, 1, 1, 3, 3]);
        assert_eq!(layout.row_ends, [1, 3, 3]);
        for (rs, &ts) in layout.rs_to_ts.iter().enumerate() {
            assert_eq!(layout.ts_to_rs[ts as usize] as usize, rs);
        }
    }

    #[test]
    fn stacked_tiles_keep_the_rows_in_order() {
        let pps = Pps {
            tiles_enabled_flag: 1,
            uniform_spacing_flag: 1,
            num_tile_rows_minus1: 1,
            ..Pps::default()
        };
        let layout = layout(5, 4, pps).unwrap();
        assert_eq!(layout.rs_to_ts, layout.ts_to_rs);
        assert_eq!(layout.row_ends, [1, 2, 3, 4]);
    }

    #[test]
    fn coded_tile_sizes_leave_the_rest_to_the_last() {
        let pps = Pps {
            tiles_enabled_flag: 1,
            num_tile_columns_minus1: 1,
            column_width_minus1: vec![2],
            ..Pps::default()
        };
        let four = layout(4, 1, pps.clone()).unwrap();
        assert_eq!(four.tile_id, [0, 0, 0, 1]);
        // Nothing would be left of a picture of three.
        assert!(layout(3, 1, pps).is_err());
        let too_many = Pps {
            tiles_enabled_flag: 1,
            uniform_spacing_flag: 1,
            num_tile_rows_minus1: 1,
            ..Pps::default()
        };
        assert!(layout(3, 1, too_many).is_err());
    }
}
