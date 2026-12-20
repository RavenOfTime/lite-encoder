//! Tables for H.265 picture decoding: scan orders, the inverse transform
//! matrix and the default scaling lists.
//!
//! The scan orders and transform matrix are the spec's tables (6.5.3 and
//! 8.6.4) and the default scaling lists are its tables 7-4 and 7-5. They
//! were typed in from ffmpeg's `data.c`, `dsp.c` and `ps.c` in our own
//! layout.

/// `(x, y)` positions of the up-right diagonal scan of a 4x4 block, in scan
/// order.
pub const DIAG_SCAN4X4: [(u8, u8); 16] = [
    (0, 0), (0, 1), (1, 0), (0, 2), (1, 1), (2, 0), (0, 3), (1, 2), (2, 1), (3, 0), (1, 3), (2, 2), (3, 1), (2, 3), (3, 2), (3, 3),
];
/// `(x, y)` positions of the up-right diagonal scan of an 8x8 block.
pub const DIAG_SCAN8X8: [(u8, u8); 64] = [
    (0, 0), (0, 1), (1, 0), (0, 2), (1, 1), (2, 0), (0, 3), (1, 2),
    (2, 1), (3, 0), (0, 4), (1, 3), (2, 2), (3, 1), (4, 0), (0, 5),
    (1, 4), (2, 3), (3, 2), (4, 1), (5, 0), (0, 6), (1, 5), (2, 4),
    (3, 3), (4, 2), (5, 1), (6, 0), (0, 7), (1, 6), (2, 5), (3, 4),
    (4, 3), (5, 2), (6, 1), (7, 0), (1, 7), (2, 6), (3, 5), (4, 4),
    (5, 3), (6, 2), (7, 1), (2, 7), (3, 6), (4, 5), (5, 4), (6, 3),
    (7, 2), (3, 7), (4, 6), (5, 5), (6, 4), (7, 3), (4, 7), (5, 6),
    (6, 5), (7, 4), (5, 7), (6, 6), (7, 5), (6, 7), (7, 6), (7, 7),
];


/// Index of a position in the up-right diagonal scan of an 8x8 block.
pub fn diag_scan8x8_inv(x: usize, y: usize) -> usize {
    DIAG_SCAN8X8.iter().position(|&(sx, sy)| sx as usize == x && sy as usize == y).unwrap_or(0)
}

/// The 32-point inverse transform matrix (`dsp.c`'s `transform`). Each
/// row is one basis vector, scaled by 64.
pub const TRANSFORM: [[i8; 32]; 32] = [
    [  64,   64,   64,   64,   64,   64,   64,   64,   64,   64,   64,   64,   64,   64,   64,   64,   64,   64,   64,   64,   64,   64,   64,   64,   64,   64,   64,   64,   64,   64,   64,   64],
    [  90,   90,   88,   85,   82,   78,   73,   67,   61,   54,   46,   38,   31,   22,   13,    4,   -4,  -13,  -22,  -31,  -38,  -46,  -54,  -61,  -67,  -73,  -78,  -82,  -85,  -88,  -90,  -90],
    [  90,   87,   80,   70,   57,   43,   25,    9,   -9,  -25,  -43,  -57,  -70,  -80,  -87,  -90,  -90,  -87,  -80,  -70,  -57,  -43,  -25,   -9,    9,   25,   43,   57,   70,   80,   87,   90],
    [  90,   82,   67,   46,   22,   -4,  -31,  -54,  -73,  -85,  -90,  -88,  -78,  -61,  -38,  -13,   13,   38,   61,   78,   88,   90,   85,   73,   54,   31,    4,  -22,  -46,  -67,  -82,  -90],
    [  89,   75,   50,   18,  -18,  -50,  -75,  -89,  -89,  -75,  -50,  -18,   18,   50,   75,   89,   89,   75,   50,   18,  -18,  -50,  -75,  -89,  -89,  -75,  -50,  -18,   18,   50,   75,   89],
    [  88,   67,   31,  -13,  -54,  -82,  -90,  -78,  -46,   -4,   38,   73,   90,   85,   61,   22,  -22,  -61,  -85,  -90,  -73,  -38,    4,   46,   78,   90,   82,   54,   13,  -31,  -67,  -88],
    [  87,   57,    9,  -43,  -80,  -90,  -70,  -25,   25,   70,   90,   80,   43,   -9,  -57,  -87,  -87,  -57,   -9,   43,   80,   90,   70,   25,  -25,  -70,  -90,  -80,  -43,    9,   57,   87],
    [  85,   46,  -13,  -67,  -90,  -73,  -22,   38,   82,   88,   54,   -4,  -61,  -90,  -78,  -31,   31,   78,   90,   61,    4,  -54,  -88,  -82,  -38,   22,   73,   90,   67,   13,  -46,  -85],
    [  83,   36,  -36,  -83,  -83,  -36,   36,   83,   83,   36,  -36,  -83,  -83,  -36,   36,   83,   83,   36,  -36,  -83,  -83,  -36,   36,   83,   83,   36,  -36,  -83,  -83,  -36,   36,   83],
    [  82,   22,  -54,  -90,  -61,   13,   78,   85,   31,  -46,  -90,  -67,    4,   73,   88,   38,  -38,  -88,  -73,   -4,   67,   90,   46,  -31,  -85,  -78,  -13,   61,   90,   54,  -22,  -82],
    [  80,    9,  -70,  -87,  -25,   57,   90,   43,  -43,  -90,  -57,   25,   87,   70,   -9,  -80,  -80,   -9,   70,   87,   25,  -57,  -90,  -43,   43,   90,   57,  -25,  -87,  -70,    9,   80],
    [  78,   -4,  -82,  -73,   13,   85,   67,  -22,  -88,  -61,   31,   90,   54,  -38,  -90,  -46,   46,   90,   38,  -54,  -90,  -31,   61,   88,   22,  -67,  -85,  -13,   73,   82,    4,  -78],
    [  75,  -18,  -89,  -50,   50,   89,   18,  -75,  -75,   18,   89,   50,  -50,  -89,  -18,   75,   75,  -18,  -89,  -50,   50,   89,   18,  -75,  -75,   18,   89,   50,  -50,  -89,  -18,   75],
    [  73,  -31,  -90,  -22,   78,   67,  -38,  -90,  -13,   82,   61,  -46,  -88,   -4,   85,   54,  -54,  -85,    4,   88,   46,  -61,  -82,   13,   90,   38,  -67,  -78,   22,   90,   31,  -73],
    [  70,  -43,  -87,    9,   90,   25,  -80,  -57,   57,   80,  -25,  -90,   -9,   87,   43,  -70,  -70,   43,   87,   -9,  -90,  -25,   80,   57,  -57,  -80,   25,   90,    9,  -87,  -43,   70],
    [  67,  -54,  -78,   38,   85,  -22,  -90,    4,   90,   13,  -88,  -31,   82,   46,  -73,  -61,   61,   73,  -46,  -82,   31,   88,  -13,  -90,   -4,   90,   22,  -85,  -38,   78,   54,  -67],
    [  64,  -64,  -64,   64,   64,  -64,  -64,   64,   64,  -64,  -64,   64,   64,  -64,  -64,   64,   64,  -64,  -64,   64,   64,  -64,  -64,   64,   64,  -64,  -64,   64,   64,  -64,  -64,   64],
    [  61,  -73,  -46,   82,   31,  -88,  -13,   90,   -4,  -90,   22,   85,  -38,  -78,   54,   67,  -67,  -54,   78,   38,  -85,  -22,   90,    4,  -90,   13,   88,  -31,  -82,   46,   73,  -61],
    [  57,  -80,  -25,   90,   -9,  -87,   43,   70,  -70,  -43,   87,    9,  -90,   25,   80,  -57,  -57,   80,   25,  -90,    9,   87,  -43,  -70,   70,   43,  -87,   -9,   90,  -25,  -80,   57],
    [  54,  -85,   -4,   88,  -46,  -61,   82,   13,  -90,   38,   67,  -78,  -22,   90,  -31,  -73,   73,   31,  -90,   22,   78,  -67,  -38,   90,  -13,  -82,   61,   46,  -88,    4,   85,  -54],
    [  50,  -89,   18,   75,  -75,  -18,   89,  -50,  -50,   89,  -18,  -75,   75,   18,  -89,   50,   50,  -89,   18,   75,  -75,  -18,   89,  -50,  -50,   89,  -18,  -75,   75,   18,  -89,   50],
    [  46,  -90,   38,   54,  -90,   31,   61,  -88,   22,   67,  -85,   13,   73,  -82,    4,   78,  -78,   -4,   82,  -73,  -13,   85,  -67,  -22,   88,  -61,  -31,   90,  -54,  -38,   90,  -46],
    [  43,  -90,   57,   25,  -87,   70,    9,  -80,   80,   -9,  -70,   87,  -25,  -57,   90,  -43,  -43,   90,  -57,  -25,   87,  -70,   -9,   80,  -80,    9,   70,  -87,   25,   57,  -90,   43],
    [  38,  -88,   73,   -4,  -67,   90,  -46,  -31,   85,  -78,   13,   61,  -90,   54,   22,  -82,   82,  -22,  -54,   90,  -61,  -13,   78,  -85,   31,   46,  -90,   67,    4,  -73,   88,  -38],
    [  36,  -83,   83,  -36,  -36,   83,  -83,   36,   36,  -83,   83,  -36,  -36,   83,  -83,   36,   36,  -83,   83,  -36,  -36,   83,  -83,   36,   36,  -83,   83,  -36,  -36,   83,  -83,   36],
    [  31,  -78,   90,  -61,    4,   54,  -88,   82,  -38,  -22,   73,  -90,   67,  -13,  -46,   85,  -85,   46,   13,  -67,   90,  -73,   22,   38,  -82,   88,  -54,   -4,   61,  -90,   78,  -31],
    [  25,  -70,   90,  -80,   43,    9,  -57,   87,  -87,   57,   -9,  -43,   80,  -90,   70,  -25,  -25,   70,  -90,   80,  -43,   -9,   57,  -87,   87,  -57,    9,   43,  -80,   90,  -70,   25],
    [  22,  -61,   85,  -90,   73,  -38,   -4,   46,  -78,   90,  -82,   54,  -13,  -31,   67,  -88,   88,  -67,   31,   13,  -54,   82,  -90,   78,  -46,    4,   38,  -73,   90,  -85,   61,  -22],
    [  18,  -50,   75,  -89,   89,  -75,   50,  -18,  -18,   50,  -75,   89,  -89,   75,  -50,   18,   18,  -50,   75,  -89,   89,  -75,   50,  -18,  -18,   50,  -75,   89,  -89,   75,  -50,   18],
    [  13,  -38,   61,  -78,   88,  -90,   85,  -73,   54,  -31,    4,   22,  -46,   67,  -82,   90,  -90,   82,  -67,   46,  -22,   -4,   31,  -54,   73,  -85,   90,  -88,   78,  -61,   38,  -13],
    [   9,  -25,   43,  -57,   70,  -80,   87,  -90,   90,  -87,   80,  -70,   57,  -43,   25,   -9,   -9,   25,  -43,   57,  -70,   80,  -87,   90,  -90,   87,  -80,   70,  -57,   43,  -25,    9],
    [   4,  -13,   22,  -31,   38,  -46,   54,  -61,   67,  -73,   78,  -82,   85,  -88,   90,  -90,   90,  -90,   88,  -85,   82,  -78,   73,  -67,   61,  -54,   46,  -38,   31,  -22,   13,   -4],
];

/// Default scaling list for intra matrix ids 0, 1 and 2 (spec table 7-4).
pub const DEFAULT_SCALING_LIST_INTRA: [u8; 64] = [
     16,  16,  16,  16,  17,  18,  21,  24,
     16,  16,  16,  16,  17,  19,  22,  25,
     16,  16,  17,  18,  20,  22,  25,  29,
     16,  16,  18,  21,  24,  27,  31,  36,
     17,  17,  20,  24,  30,  35,  41,  47,
     18,  19,  22,  27,  35,  44,  54,  65,
     21,  22,  25,  31,  41,  54,  70,  88,
     24,  25,  29,  36,  47,  65,  88, 115,
];

/// Default scaling list for inter matrix ids 3, 4 and 5 (spec table 7-5).
pub const DEFAULT_SCALING_LIST_INTER: [u8; 64] = [
     16,  16,  16,  16,  17,  18,  20,  24,
     16,  16,  16,  17,  18,  20,  24,  25,
     16,  16,  17,  18,  20,  24,  25,  28,
     16,  17,  18,  20,  24,  25,  28,  33,
     17,  18,  20,  24,  25,  28,  33,  41,
     18,  20,  24,  25,  28,  33,  41,  54,
     20,  24,  25,  28,  33,  41,  54,  71,
     24,  25,  28,  33,  41,  54,  71,  91,
];

use crate::Error;
use crate::codec::h265::params::{Pps, ScalingList, Sps};

/// Tile grid, tile-scan addresses and z-scan block addresses derived from
/// the active SPS and PPS (spec 6.5 and 7.4.3).
#[derive(Debug, Clone)]
pub struct TileLayout {
    pub ctb_width: usize,
    pub ctb_height: usize,
    pub ctb_count: usize,
    pub num_cols: usize,
    pub num_rows: usize,
    pub column_width: Vec<usize>,
    pub row_height: Vec<usize>,
    pub col_bd: Vec<usize>,
    pub row_bd: Vec<usize>,
    /// CTB column index for each CTB column, and row index for each row.
    pub col_idx_x: Vec<usize>,
    pub row_idx_y: Vec<usize>,
    /// Raster-scan CTB address to tile-scan address and back.
    pub ctb_addr_rs_to_ts: Vec<usize>,
    pub ctb_addr_ts_to_rs: Vec<usize>,
    /// Tile id by tile-scan address.
    pub tile_id: Vec<usize>,
    /// `min_tb_addr_zs` from ffmpeg's `setup_pps`, padded by one sentinel
    /// row and column on the top and left.
    min_tb_addr_zs: Vec<i32>,
    tb_mask: usize,
}

impl TileLayout {
    pub fn new(sps: &Sps, pps: &Pps) -> Result<TileLayout, Error> {
        let ctb_width = sps.pic_width_in_ctbs_y() as usize;
        let ctb_height = sps.pic_height_in_ctbs_y() as usize;
        if ctb_width == 0 || ctb_height == 0 {
            return Err(Error::Decode("H.265 picture has no CTBs".into()));
        }
        let ctb_count = ctb_width
            .checked_mul(ctb_height)
            .ok_or_else(|| Error::Decode("H.265 picture has too many CTBs".into()))?;
        let (num_cols, num_rows) = if pps.tiles_enabled_flag != 0 {
            let cols = usize::from(pps.num_tile_columns_minus1) + 1;
            let rows = usize::from(pps.num_tile_rows_minus1) + 1;
            if cols > ctb_width || rows > ctb_height {
                return Err(Error::Decode(format!(
                    "H.265 PPS has {cols}x{rows} tiles for a {ctb_width}x{ctb_height} CTB picture"
                )));
            }
            (cols, rows)
        } else {
            (1, 1)
        };

        let mut column_width = Vec::with_capacity(num_cols);
        if pps.uniform_spacing_flag != 0 || pps.tiles_enabled_flag == 0 {
            for i in 0..num_cols {
                let left = (i as u64 * ctb_width as u64) / num_cols as u64;
                let right = ((i + 1) as u64 * ctb_width as u64) / num_cols as u64;
                column_width.push((right - left) as usize);
            }
        } else {
            let mut sum = 0usize;
            for &minus1 in pps.column_width_minus1.iter().take(num_cols - 1) {
                let width = usize::from(minus1) + 1;
                sum = sum
                    .checked_add(width)
                    .ok_or_else(|| Error::Decode("H.265 tile widths overflow".into()))?;
                column_width.push(width);
            }
            if sum >= ctb_width {
                return Err(Error::Decode(
                    "H.265 PPS tile columns are wider than the picture".into(),
                ));
            }
            column_width.push(ctb_width - sum);
        }
        let mut row_height = Vec::with_capacity(num_rows);
        if pps.uniform_spacing_flag != 0 || pps.tiles_enabled_flag == 0 {
            for i in 0..num_rows {
                let top = (i as u64 * ctb_height as u64) / num_rows as u64;
                let bottom = ((i + 1) as u64 * ctb_height as u64) / num_rows as u64;
                row_height.push((bottom - top) as usize);
            }
        } else {
            let mut sum = 0usize;
            for &minus1 in pps.row_height_minus1.iter().take(num_rows - 1) {
                let height = usize::from(minus1) + 1;
                sum = sum
                    .checked_add(height)
                    .ok_or_else(|| Error::Decode("H.265 tile heights overflow".into()))?;
                row_height.push(height);
            }
            if sum >= ctb_height {
                return Err(Error::Decode(
                    "H.265 PPS tile rows are taller than the picture".into(),
                ));
            }
            row_height.push(ctb_height - sum);
        }

        let mut col_bd = vec![0usize; num_cols + 1];
        for i in 0..num_cols {
            col_bd[i + 1] = col_bd[i] + column_width[i];
        }
        let mut row_bd = vec![0usize; num_rows + 1];
        for i in 0..num_rows {
            row_bd[i + 1] = row_bd[i] + row_height[i];
        }

        let mut col_idx_x = vec![0usize; ctb_width];
        let mut tile_x = 0usize;
        for (x, slot) in col_idx_x.iter_mut().enumerate() {
            while tile_x + 1 < num_cols && x >= col_bd[tile_x + 1] {
                tile_x += 1;
            }
            *slot = tile_x;
        }
        let mut row_idx_y = vec![0usize; ctb_height];
        let mut tile_y = 0usize;
        for (y, slot) in row_idx_y.iter_mut().enumerate() {
            while tile_y + 1 < num_rows && y >= row_bd[tile_y + 1] {
                tile_y += 1;
            }
            *slot = tile_y;
        }

        let mut ctb_addr_rs_to_ts = vec![0usize; ctb_count];
        let mut ctb_addr_ts_to_rs = vec![0usize; ctb_count];
        for (rs, slot) in ctb_addr_rs_to_ts.iter_mut().enumerate() {
            let tb_x = rs % ctb_width;
            let tb_y = rs / ctb_width;
            let tx = col_idx_x[tb_x];
            let ty = row_idx_y[tb_y];
            let mut val = 0usize;
            for &width in column_width.iter().take(tx) {
                val += row_height[ty] * width;
            }
            for &height in row_height.iter().take(ty) {
                val += ctb_width * height;
            }
            val += (tb_y - row_bd[ty]) * column_width[tx] + tb_x - col_bd[tx];
            if val >= ctb_count {
                return Err(Error::Decode(
                    "H.265 tile scan address is outside the picture".into(),
                ));
            }
            *slot = val;
            ctb_addr_ts_to_rs[val] = rs;
        }

        let mut tile_id = vec![0usize; ctb_count];
        let mut id = 0usize;
        for ty in 0..num_rows {
            for tx in 0..num_cols {
                for y in row_bd[ty]..row_bd[ty + 1] {
                    for x in col_bd[tx]..col_bd[tx + 1] {
                        let ts = ctb_addr_rs_to_ts[y * ctb_width + x];
                        tile_id[ts] = id;
                    }
                }
                id += 1;
            }
        }

        let log2_ctb = sps.ctb_log2_size_y();
        let log2_min_tb =
            u32::from(sps.log2_min_luma_transform_block_size_minus2) + 2;
        let log2_diff = log2_ctb.saturating_sub(log2_min_tb);
        let tb_mask = (1usize << log2_diff) - 1;
        let stride = tb_mask + 2;
        let mut min_tb_addr_zs = vec![0i32; stride * stride];
        // Sentinel top row and left column.
        for y in 0..stride {
            min_tb_addr_zs[y * stride] = -1;
        }
        for slot in min_tb_addr_zs.iter_mut().take(stride) {
            *slot = -1;
        }
        for y in 0..=tb_mask {
            for x in 0..=tb_mask {
                let tb_x = x >> log2_diff;
                let tb_y = y >> log2_diff;
                let rs = ctb_width * tb_y + tb_x;
                let mut val = (ctb_addr_rs_to_ts.get(rs).copied().unwrap_or(0)
                    << (log2_diff * 2)) as i32;
                for i in 0..log2_diff {
                    let m = 1usize << i;
                    if m & x != 0 {
                        val += (m * m) as i32;
                    }
                    if m & y != 0 {
                        val += (2 * m * m) as i32;
                    }
                }
                min_tb_addr_zs[(y + 1) * stride + (x + 1)] = val;
            }
        }

        Ok(TileLayout {
            ctb_width,
            ctb_height,
            ctb_count,
            num_cols,
            num_rows,
            column_width,
            row_height,
            col_bd,
            row_bd,
            col_idx_x,
            row_idx_y,
            ctb_addr_rs_to_ts,
            ctb_addr_ts_to_rs,
            tile_id,
            min_tb_addr_zs,
            tb_mask,
        })
    }

    /// `min_tb_addr_zs` for a local min-TB coordinate within a CTB; a
    /// negative coordinate reads the sentinel -1.
    pub fn min_tb_addr_zs(&self, x: isize, y: isize) -> i32 {
        if x < 0 || y < 0 || x as usize > self.tb_mask || y as usize > self.tb_mask {
            return -1;
        }
        let stride = self.tb_mask + 2;
        self.min_tb_addr_zs[(y as usize + 1) * stride + (x as usize + 1)]
    }

    pub fn rs_to_ts(&self, rs: usize) -> Option<usize> {
        self.ctb_addr_rs_to_ts.get(rs).copied()
    }

    pub fn ts_to_rs(&self, ts: usize) -> Option<usize> {
        self.ctb_addr_ts_to_rs.get(ts).copied()
    }
}

/// Scaling lists after prediction and delta decoding (spec 7.4.5), plus
/// their DC values. `sl[size_id][matrix_id]` holds 16 entries for 4x4 and
/// 64 for the larger sizes.
#[derive(Clone)]
pub struct ScalingFactors {
    pub sl: [[[u8; 64]; 6]; 4],
    pub dc: [[u8; 6]; 2],
}

impl ScalingFactors {
    fn defaults() -> Self {
        let mut sl = [[[0u8; 64]; 6]; 4];
        let dc = [[16u8; 6]; 2];
        for matrix in &mut sl[0] {
            for value in matrix.iter_mut().take(16) {
                *value = 16;
            }
        }
        for size in sl.iter_mut().skip(1) {
            for (matrix_id, matrix) in size.iter_mut().enumerate() {
                let source = if matrix_id < 3 {
                    &DEFAULT_SCALING_LIST_INTRA
                } else {
                    &DEFAULT_SCALING_LIST_INTER
                };
                matrix.copy_from_slice(source);
            }
        }
        ScalingFactors { sl, dc }
    }

    fn apply(
        &mut self,
        raw: &ScalingList,
        chroma_format_idc: u8,
    ) {
        for size_id in 0..4usize {
            let step = if size_id == 3 { 3 } else { 1 };
            let mut matrix_id = 0usize;
            while matrix_id < 6 {
                let mode = raw.scaling_list_pred_mode_flag[size_id][matrix_id];
                if mode == 0 {
                    let delta = usize::from(
                        raw.scaling_list_pred_matrix_id_delta[size_id][matrix_id],
                    ) * step;
                    if delta != 0 && delta <= matrix_id {
                        let copy_len = if size_id == 0 { 16 } else { 64 };
                        let source = self.sl[size_id][matrix_id - delta];
                        self.sl[size_id][matrix_id][..copy_len]
                            .copy_from_slice(&source[..copy_len]);
                        if size_id > 1 {
                            self.dc[size_id - 2][matrix_id] =
                                self.dc[size_id - 2][matrix_id - delta];
                        }
                    }
                } else {
                    let mut next_coef: i32 = 8;
                    let coef_num = 64usize.min(1usize << (4 + (size_id << 1)));
                    if size_id > 1 {
                        next_coef =
                            i32::from(raw.scaling_list_dc_coef_minus8[size_id - 2][matrix_id])
                                + 8;
                        self.dc[size_id - 2][matrix_id] = next_coef as u8;
                    }
                    let coeffs = raw
                        .scaling_list_delta_coeff
                        .get(size_id)
                        .and_then(|row| row.get(matrix_id));
                    for i in 0..coef_num {
                        let (x, y) = if size_id == 0 {
                            let (x, y) = DIAG_SCAN4X4[i];
                            (x as usize, y as usize)
                        } else {
                            let (x, y) = DIAG_SCAN8X8[i];
                            (x as usize, y as usize)
                        };
                        let pos = if size_id == 0 {
                            y * 4 + x
                        } else {
                            y * 8 + x
                        };
                        let delta = coeffs
                            .and_then(|v| v.get(i))
                            .copied()
                            .unwrap_or(0) as i32;
                        next_coef = (next_coef + 256 + delta) % 256;
                        self.sl[size_id][matrix_id][pos] = next_coef as u8;
                    }
                }
                matrix_id += step;
            }
        }
        if chroma_format_idc == 3 {
            for i in 0..64 {
                self.sl[3][1][i] = self.sl[2][1][i];
                self.sl[3][2][i] = self.sl[2][2][i];
                self.sl[3][4][i] = self.sl[2][4][i];
                self.sl[3][5][i] = self.sl[2][5][i];
            }
            for matrix_id in [1usize, 2, 4, 5] {
                self.dc[1][matrix_id] = self.dc[0][matrix_id];
            }
        }
    }

    /// Build the per-picture scaling factors: the PPS's own lists when it
    /// carries them, else the SPS's, else the defaults.
    pub fn build(sps: &Sps, pps: &Pps) -> Self {
        let mut factors = Self::defaults();
        let chroma = sps.chroma_format_idc;
        if pps.pps_scaling_list_data_present_flag != 0 {
            factors.apply(&pps.scaling_list, chroma);
        } else if sps.scaling_list_enabled_flag != 0
            && sps.sps_scaling_list_data_present_flag != 0
        {
            factors.apply(&sps.scaling_list, chroma);
        }
        factors
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_tile_spacing_splits_three_ctbs_into_one_and_two() {
        let sps = Sps {
            pic_width_in_luma_samples: 192,
            pic_height_in_luma_samples: 192,
            log2_diff_max_min_luma_coding_block_size: 3,
            ..Sps::default()
        };
        let pps = Pps {
            tiles_enabled_flag: 1,
            uniform_spacing_flag: 1,
            num_tile_columns_minus1: 1,
            num_tile_rows_minus1: 1,
            ..Pps::default()
        };

        let layout = TileLayout::new(&sps, &pps).unwrap();
        assert_eq!((layout.ctb_width, layout.ctb_height), (3, 3));
        assert_eq!((layout.num_cols, layout.num_rows), (2, 2));
        assert_eq!(layout.column_width, [1, 2]);
        assert_eq!(layout.row_height, [1, 2]);
        assert_eq!(layout.col_bd, [0, 1, 3]);
        assert_eq!(layout.row_bd, [0, 1, 3]);
        assert_eq!(layout.ctb_count, 9);

        let sps = Sps {
            pic_width_in_luma_samples: 320,
            pic_height_in_luma_samples: 192,
            log2_diff_max_min_luma_coding_block_size: 3,
            ..Sps::default()
        };
        let pps = Pps {
            tiles_enabled_flag: 1,
            uniform_spacing_flag: 1,
            num_tile_columns_minus1: 2,
            num_tile_rows_minus1: 1,
            ..Pps::default()
        };
        let layout = TileLayout::new(&sps, &pps).unwrap();
        assert_eq!((layout.ctb_width, layout.ctb_height), (5, 3));
        assert_eq!(layout.column_width, [1, 2, 2]);
        assert_eq!(layout.row_height, [1, 2]);
    }

    #[test]
    fn scaling_dc_is_kept_apart_from_the_list_first_coefficient() {
        let mut raw = ScalingList::default();
        raw.scaling_list_pred_mode_flag[2][0] = 1;
        raw.scaling_list_dc_coef_minus8[0][0] = 24;
        raw.scaling_list_delta_coeff = vec![vec![Vec::new(); 6]; 4];
        raw.scaling_list_delta_coeff[2][0] = vec![-20];

        let mut factors = ScalingFactors::defaults();
        factors.apply(&raw, 1);
        assert_eq!(factors.dc[0][0], 32);
        assert_eq!(factors.sl[2][0][0], 12);
        assert_ne!(factors.sl[2][0][0], factors.dc[0][0]);
    }
}
