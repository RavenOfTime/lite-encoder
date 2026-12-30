//! Decoding a tile: superblocks and partitions (5.11.2 to 5.11.4), the block
//! (5.11.5), and what an intra frame codes about it (5.11.7 to 5.11.13,
//! 5.11.42 to 5.11.45), with the contexts of 8.3.2, plus the parameters of
//! CDEF and loop restoration (5.11.55 to 5.11.58).
//!
//! This only parses: what it finds goes into a [`Frame`] and [`Records`], and
//! [`super::reconstruct`] makes samples of it.

use std::ops::Range;

use super::cdf::Cdfs;
use super::deblock;
use super::frame::{BlockInfo, Frame, RestorationUnit};
use super::header::{inverse_recenter, FrameHeader, RestorationType, SEG_LVL_SKIP};
use super::inter::References;
use super::inter_info::{Compound, InterIntra, MotionMode};
use super::lanes::fill_few;
use super::mvpred::Mv;
use super::records::{Coefficient, Records};
use super::restoration::SGR_PARAMS;
use super::sequence::SequenceHeader;
use super::symbol::SymbolDecoder;
use super::tables::*;
use super::warp::{self, WarpSamples};
use crate::codec::frame_threads::Stop;
use crate::Error;

/// 4x4 blocks on a side of the largest superblock.
pub const SB: usize = 32;

/// Rows of a level map: 32 coefficients and room for the neighbours that
/// the contexts look at past the end.
pub const LEVEL_STRIDE: usize = 32 + 4;

/// `Wiener_Taps_Mid`, `_Min`, `_Max` and `_K` (5.11.2, 5.11.58).
const WIENER_TAPS_MID: [i32; 3] = [3, -7, 15];
const WIENER_TAPS_MIN: [i32; 3] = [-5, -23, -17];
const WIENER_TAPS_MAX: [i32; 3] = [10, 8, 46];
const WIENER_TAPS_K: [u32; 3] = [1, 2, 3];
/// `Sgrproj_Xqd_Mid`, `_Min` and `_Max` (5.11.2, 5.11.58).
const SGRPROJ_XQD_MID: [i32; 2] = [-32, 31];
const SGRPROJ_XQD_MIN: [i32; 2] = [-96, -32];
const SGRPROJ_XQD_MAX: [i32; 2] = [31, 95];
/// `SGRPROJ_PRJ_SUBEXP_K` and `SGRPROJ_PRJ_BITS` (3).
const SGRPROJ_PRJ_SUBEXP_K: u32 = 4;
const SGRPROJ_PRJ_BITS: u32 = 7;

pub fn err<T>(what: impl Into<String>) -> Result<T, Error> {
    Err(Error::Decode(what.into()))
}

/// Contexts and buffers that tiles use one after the other. What is kept
/// along the row above has an entry for each 4x4 column of the frame, what
/// is kept along the left side one for each 4x4 row of a superblock.
pub struct Work {
    /// `AboveLevelContext`, `AboveDcContext` and their left counterparts.
    /// Entries outside the frame are 0, which is what a context makes of
    /// them.
    pub above_level: [Vec<u8>; 3],
    pub above_dc: [Vec<u8>; 3],
    pub left_level: [[u8; SB]; 3],
    pub left_dc: [[u8; SB]; 3],
    /// `InterTxSizes` of the blocks above, to the left and in this block.
    pub above_tx: Vec<u8>,
    pub left_tx: [u8; SB],
    pub inter_tx: [[u8; SB]; SB],
    /// `PaletteColors` for luma and U.
    pub above_palette: [Vec<[u16; 8]>; 2],
    pub left_palette: [[[u16; 8]; SB]; 2],
    /// `palette_colors_y`, `_u` and `_v`.
    pub palette: [[u16; 8]; 3],
    /// `ColorMapY` or `ColorMapUV`, 64 to a row.
    pub color_map: Box<[u8; 4096]>,
    /// `BlockDecoded`: a word for each row from -1 on, a bit for each column
    /// from -1 on.
    pub decoded: [[u64; SB + 2]; 3],
    /// `TxTypes` of the current superblock.
    pub tx_types: [[u8; SB]; SB],
    /// The absolute values of `Quant` as contexts look at them, see
    /// `residual::around`. Between transform blocks they are all 0.
    pub levels: Box<[u16; LEVEL_STRIDE * LEVEL_STRIDE]>,
    /// The coefficients of a transform block that aren't 0.
    pub found: Box<[Coefficient; 1024]>,
    /// `AboveSegPredContext` and `LeftSegPredContext`.
    pub above_seg_pred: Vec<u8>,
    pub left_seg_pred: [u8; SB],
    /// Those of the current block.
    pub warp_samples: WarpSamples,
}

impl Default for Work {
    fn default() -> Self {
        Work {
            above_level: Default::default(),
            above_dc: Default::default(),
            left_level: [[0; SB]; 3],
            left_dc: [[0; SB]; 3],
            above_tx: Vec::new(),
            left_tx: [0; SB],
            inter_tx: [[0; SB]; SB],
            above_palette: Default::default(),
            left_palette: [[[0; 8]; SB]; 2],
            palette: [[0; 8]; 3],
            color_map: Box::new([0; 4096]),
            decoded: [[0; SB + 2]; 3],
            tx_types: [[0; SB]; SB],
            levels: Box::new([0; LEVEL_STRIDE * LEVEL_STRIDE]),
            found: Box::new([Coefficient::default(); 1024]),
            above_seg_pred: Vec::new(),
            left_seg_pred: [0; SB],
            warp_samples: WarpSamples::default(),
        }
    }
}

impl Work {
    /// Gets everything ready for a frame.
    pub fn start(&mut self, header: &FrameHeader, planes: usize) {
        // Blocks reach past the right edge by less than a superblock.
        let cols = header.size.mi_cols as usize + 2 * SB;
        for plane in 0..planes {
            self.above_level[plane].resize(cols, 0);
            self.above_dc[plane].resize(cols, 0);
        }
        self.above_tx.resize(cols, 0);
        self.above_seg_pred.resize(cols, 0);
        if header.allow_screen_content_tools {
            for palettes in &mut self.above_palette {
                palettes.resize(cols, [0; 8]);
            }
        }
        // A frame before this one may have ended in the middle of a block.
        self.levels.fill(0);
    }
}

/// The variables of the block being decoded (5.11.5).
#[derive(Debug, Clone, Default)]
pub struct Block {
    /// `MiRow`, `MiCol` and `MiSize`.
    pub row: usize,
    pub col: usize,
    pub size: usize,
    /// `Num_4x4_Blocks_Wide` and `Num_4x4_Blocks_High` of the size.
    pub w4: usize,
    pub h4: usize,
    pub has_chroma: bool,
    pub avail_up: bool,
    pub avail_left: bool,
    pub avail_up_chroma: bool,
    pub avail_left_chroma: bool,
    pub segment_id: u8,
    pub lossless: bool,
    pub skip: bool,
    pub skip_mode: bool,
    /// `is_inter`, which an intra frame sets for intra block copy.
    pub is_inter: bool,
    pub y_mode: u8,
    pub uv_mode: u8,
    /// `AngleDeltaY` and `AngleDeltaUV`.
    pub angle_delta: [i32; 2],
    /// `CflAlphaU` and `CflAlphaV`.
    pub cfl_alpha: [i32; 2],
    /// `filter_intra_mode` when `use_filter_intra` is 1.
    pub filter_intra: Option<u8>,
    pub palette_sizes: [usize; 2],
    /// The place of the palettes in [`Records::palettes`].
    pub palette: u32,
    pub tx_size: usize,
    /// `RefFrame`: 0 is `INTRA_FRAME` and -1 `NONE`.
    pub ref_frame: [i8; 2],
    /// `Mv`.
    pub mvs: [Mv; 2],
    /// `interp_filter`: down the columns, then along the rows.
    pub interp_filter: [u8; 2],
    pub motion_mode: MotionMode,
    /// The place of the local warp in [`Records::warps`], if it has one.
    pub local_warp: Option<u32>,
    /// `interintra` with what belongs to it.
    pub inter_intra: Option<InterIntra>,
    pub comp_group_idx: bool,
    pub compound_idx: bool,
    pub compound: Compound,
    /// `get_qidx(0, segment_id)`.
    pub q_index: u8,
    /// How many [`Records::transforms`] are its own.
    pub transforms: u32,
}

/// Parses one tile.
pub struct TileDecoder<'a> {
    pub seq: &'a SequenceHeader,
    pub header: &'a FrameHeader,
    pub frame: &'a mut Frame,
    pub records: &'a mut Records,
    pub work: &'a mut Work,
    pub symbols: SymbolDecoder<'a>,
    pub cdfs: &'a mut Cdfs,
    /// Nothing in an intra frame.
    pub refs: &'a References,
    /// `MiRowStart` to `MiRowEnd` and `MiColStart` to `MiColEnd`.
    pub rows: Range<usize>,
    pub cols: Range<usize>,
    /// 4x4 blocks on a side of a superblock.
    pub sb_size4: usize,
    /// `CurrentQIndex`.
    current_q_index: u8,
    /// `DeltaLF`.
    delta_lf: [i8; 4],
    read_deltas: bool,
    /// `RefLrWiener` and `RefSgrXqd`.
    ref_wiener: [[[i32; 3]; 2]; 3],
    ref_sgr_xqd: [[i32; 2]; 3],
}

impl<'a> TileDecoder<'a> {
    /// Sets up the decoding of tile `number`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        seq: &'a SequenceHeader,
        header: &'a FrameHeader,
        frame: &'a mut Frame,
        records: &'a mut Records,
        work: &'a mut Work,
        cdfs: &'a mut Cdfs,
        refs: &'a References,
        number: usize,
        data: &'a [u8],
    ) -> TileDecoder<'a> {
        let tiles = &header.tiles;
        let (row, col) = (number / tiles.cols(), number % tiles.cols());
        let range = |starts: &[u32], i: usize| starts[i] as usize..starts[i + 1] as usize;
        TileDecoder {
            seq,
            header,
            frame,
            records,
            work,
            symbols: SymbolDecoder::new(data, !header.disable_cdf_update),
            cdfs,
            refs,
            rows: range(&tiles.row_starts, row),
            cols: range(&tiles.col_starts, col),
            sb_size4: if seq.use_128x128_superblock { 32 } else { 16 },
            current_q_index: header.quant.base_q_idx,
            delta_lf: [0; 4],
            read_deltas: false,
            ref_wiener: [[WIENER_TAPS_MID; 2]; 3],
            ref_sgr_xqd: [SGRPROJ_XQD_MID; 3],
        }
    }

    /// `decode_tile()` (5.11.2) and the check of the tile's last bits.
    /// `stop` is asked before each row of superblocks.
    pub fn decode(mut self, stop: &Stop) -> Result<(), Error> {
        self.records.clear();
        for plane in 0..self.frame.plane_count {
            self.work.above_level[plane].fill(0);
            self.work.above_dc[plane].fill(0);
        }
        self.work.above_seg_pred.fill(0);
        for row in self.rows.clone().step_by(self.sb_size4) {
            stop.check()?;
            self.records.start_row();
            self.work.left_level = [[0; SB]; 3];
            self.work.left_dc = [[0; SB]; 3];
            self.work.left_seg_pred = [0; SB];
            for col in self.cols.clone().step_by(self.sb_size4) {
                if self.symbols.is_exhausted() {
                    return err("AV1 tile ends too early");
                }
                self.read_deltas = self.header.delta.q_present;
                self.clear_block_decoded_flags(row, col);
                self.read_lr(row, col);
                self.decode_partition(row, col, self.sb_size4.ilog2() as usize)?;
            }
        }
        self.symbols.finish()
    }

    /// `clear_block_decoded_flags()` (5.11.3). `cdef_idx` needs no clearing:
    /// it starts as -1 everywhere (5.11.55).
    fn clear_block_decoded_flags(&mut self, row: usize, col: usize) {
        for plane in 0..self.frame.plane_count {
            let (sx, sy) = self.frame.subsampling(plane);
            let decoded = &mut self.work.decoded[plane];
            // Bit x + 1 is column x: the row above counts to the end of the
            // tile, and no further than one 4x4 block past the superblock.
            let above = ((self.cols.end - col) >> sx).min((self.sb_size4 >> sx) + 1);
            decoded[0] = (1 << (above + 1)) - 1;
            let left = (self.rows.end - row) >> sy;
            for y in 0..=self.sb_size4 >> sy {
                decoded[y + 1] = u64::from(y < left && y < self.sb_size4 >> sy);
            }
        }
    }

    /// `is_inside()` (5.11.51).
    pub fn is_inside(&self, row: isize, col: isize) -> bool {
        let inside = |range: &Range<usize>, at: isize| at >= 0 && range.contains(&(at as usize));
        inside(&self.rows, row) && inside(&self.cols, col)
    }

    /// `decode_partition()` (5.11.4) of a square block of `4 << log2`
    /// samples.
    fn decode_partition(&mut self, r: usize, c: usize, log2: usize) -> Result<(), Error> {
        let (mi_rows, mi_cols) = (self.frame.mi_rows, self.frame.mi_cols);
        if r >= mi_rows || c >= mi_cols {
            return Ok(());
        }
        let half = (1 << log2) >> 1;
        let quarter = half >> 1;
        let has_rows = r + half < mi_rows;
        let has_cols = c + half < mi_cols;
        let partition = if log2 == 0 {
            PARTITION_NONE
        } else if has_rows || has_cols {
            self.read_partition(r, c, log2, has_rows, has_cols)
        } else {
            PARTITION_SPLIT
        };
        let size = partition_subsize(partition, log2);
        let split = partition_subsize(PARTITION_SPLIT, log2);
        let chroma_exists = self.frame.plane_count == 1
            || size < BLOCK_INVALID
                && subsampled_size(size, self.frame.sub_x == 1, self.frame.sub_y == 1)
                    != BLOCK_INVALID;
        if size == BLOCK_INVALID || !chroma_exists {
            return err("AV1 partition gives a block shape that does not exist");
        }
        match partition {
            PARTITION_NONE => self.decode_block(r, c, size)?,
            PARTITION_HORZ => {
                self.decode_block(r, c, size)?;
                if has_rows {
                    self.decode_block(r + half, c, size)?;
                }
            }
            PARTITION_VERT => {
                self.decode_block(r, c, size)?;
                if has_cols {
                    self.decode_block(r, c + half, size)?;
                }
            }
            PARTITION_SPLIT => {
                self.decode_partition(r, c, log2 - 1)?;
                self.decode_partition(r, c + half, log2 - 1)?;
                self.decode_partition(r + half, c, log2 - 1)?;
                self.decode_partition(r + half, c + half, log2 - 1)?;
            }
            PARTITION_HORZ_A => {
                self.decode_block(r, c, split)?;
                self.decode_block(r, c + half, split)?;
                self.decode_block(r + half, c, size)?;
            }
            PARTITION_HORZ_B => {
                self.decode_block(r, c, size)?;
                self.decode_block(r + half, c, split)?;
                self.decode_block(r + half, c + half, split)?;
            }
            PARTITION_VERT_A => {
                self.decode_block(r, c, split)?;
                self.decode_block(r + half, c, split)?;
                self.decode_block(r, c + half, size)?;
            }
            PARTITION_VERT_B => {
                self.decode_block(r, c, size)?;
                self.decode_block(r, c + half, split)?;
                self.decode_block(r + half, c + half, split)?;
            }
            PARTITION_HORZ_4 => {
                for r in (r..r + 4 * quarter).step_by(quarter).filter(|r| *r < mi_rows) {
                    self.decode_block(r, c, size)?;
                }
            }
            _ => {
                for c in (c..c + 4 * quarter).step_by(quarter).filter(|c| *c < mi_cols) {
                    self.decode_block(r, c, size)?;
                }
            }
        }
        Ok(())
    }

    /// `partition`, `split_or_horz` or `split_or_vert` with the context of
    /// 8.3.2.
    fn read_partition(
        &mut self,
        r: usize,
        c: usize,
        log2: usize,
        has_rows: bool,
        has_cols: bool,
    ) -> usize {
        let above = r > self.rows.start
            && usize::from(MI_WIDTH_LOG2[usize::from(self.frame.block(r - 1, c).size)]) < log2;
        let left = c > self.cols.start
            && usize::from(MI_HEIGHT_LOG2[usize::from(self.frame.block(r, c - 1).size)]) < log2;
        let ctx = usize::from(left) * 2 + usize::from(above);
        let cdfs = &mut *self.cdfs;
        if has_rows && has_cols {
            return match log2 {
                1 => self.symbols.symbol(&mut cdfs.partition_w8[ctx]),
                2 => self.symbols.symbol(&mut cdfs.partition_w16[ctx]),
                3 => self.symbols.symbol(&mut cdfs.partition_w32[ctx]),
                4 => self.symbols.symbol(&mut cdfs.partition_w64[ctx]),
                _ => self.symbols.symbol(&mut cdfs.partition_w128[ctx]),
            };
        }
        let cdf: &[u16] = match log2 {
            1 => &cdfs.partition_w8[ctx].0,
            2 => &cdfs.partition_w16[ctx].0,
            3 => &cdfs.partition_w32[ctx].0,
            4 => &cdfs.partition_w64[ctx].0,
            _ => &cdfs.partition_w128[ctx].0,
        };
        // The partitions that split the way this block has to be split.
        let (other, splits): (usize, &[usize]) = if has_cols {
            let splits = &[
                PARTITION_VERT,
                PARTITION_SPLIT,
                PARTITION_HORZ_A,
                PARTITION_VERT_A,
                PARTITION_VERT_B,
                PARTITION_VERT_4,
            ];
            (PARTITION_HORZ, splits)
        } else {
            let splits = &[
                PARTITION_HORZ,
                PARTITION_SPLIT,
                PARTITION_HORZ_A,
                PARTITION_HORZ_B,
                PARTITION_VERT_A,
                PARTITION_HORZ_4,
            ];
            (PARTITION_VERT, splits)
        };
        // The smallest and the largest blocks have fewer partitions.
        let symbols = cdf.len() - 1;
        let sum: u16 =
            splits.iter().filter(|s| **s < symbols).map(|&s| cdf[s] - cdf[s - 1]).sum();
        if self.symbols.flag_with(32768 - sum) {
            PARTITION_SPLIT
        } else {
            other
        }
    }

    /// `decode_block()` (5.11.5).
    fn decode_block(&mut self, row: usize, col: usize, size: usize) -> Result<(), Error> {
        let (w4, h4) = block_size4(size);
        let (sx, sy) = (self.frame.sub_x == 1, self.frame.sub_y == 1);
        let has_chroma = self.frame.plane_count > 1
            && !(h4 == 1 && sy && row & 1 == 0)
            && !(w4 == 1 && sx && col & 1 == 0);
        let (r, c) = (row as isize, col as isize);
        let above_chroma = if sy && h4 == 1 { 2 } else { 1 };
        let left_chroma = if sx && w4 == 1 { 2 } else { 1 };
        let mut b = Block {
            row,
            col,
            size,
            w4,
            h4,
            has_chroma,
            avail_up: self.is_inside(r - 1, c),
            avail_left: self.is_inside(r, c - 1),
            avail_up_chroma: has_chroma && self.is_inside(r - above_chroma, c),
            avail_left_chroma: has_chroma && self.is_inside(r, c - left_chroma),
            ref_frame: [0, -1],
            ..Block::default()
        };
        if self.header.frame_type.is_intra() {
            self.intra_frame_mode_info(&mut b)?;
        } else {
            self.inter_frame_mode_info(&mut b)?;
        }
        self.palette_tokens(&mut b);
        self.read_block_tx_size(&mut b);
        if b.skip {
            self.reset_block_context(&b);
        }
        let info = BlockInfo {
            size: size as u8,
            y_mode: b.y_mode,
            uv_mode: b.uv_mode,
            segment_id: b.segment_id,
            skip: b.skip,
            skip_mode: b.skip_mode,
            is_inter: b.is_inter,
            palette_sizes: b.palette_sizes.map(|n| n as u8),
            ref_frame: b.ref_frame,
            mvs: b.mvs.map(|mv| mv.map(|v| v as i16)),
            interp_filter: b.interp_filter,
            comp_group_idx: b.comp_group_idx,
            compound_idx: b.compound_idx,
            levels: deblock::levels(self.header, &b, &self.delta_lf),
        };
        self.frame.add_block(row, col, (w4, h4), info);
        self.store_palettes(&b);
        if b.motion_mode == MotionMode::LocalWarp {
            if let Some(warp) = warp::local_warp(&b, &self.work.warp_samples) {
                b.local_warp = Some(self.records.warps.len() as u32);
                self.records.warps.push(warp);
            }
        }
        let first = self.records.transforms.len();
        self.residual(&b)?;
        b.transforms = (self.records.transforms.len() - first) as u32;
        self.records.blocks.push(b);
        Ok(())
    }

    /// `reset_block_context()` (5.11.5).
    fn reset_block_context(&mut self, b: &Block) {
        for plane in 0..if b.has_chroma { 3 } else { 1 } {
            let (sx, sy) = self.frame.subsampling(plane);
            let cols = b.col >> sx..(b.col + b.w4) >> sx;
            fill_few(&mut self.work.above_level[plane][cols.clone()], 0);
            fill_few(&mut self.work.above_dc[plane][cols], 0);
            for row in b.row >> sy..(b.row + b.h4) >> sy {
                self.work.left_level[plane][row % SB] = 0;
                self.work.left_dc[plane][row % SB] = 0;
            }
        }
    }

    /// The block above and the one to the left, where there is one.
    pub fn neighbours(&self, b: &Block) -> [Option<&BlockInfo>; 2] {
        [
            b.avail_up.then(|| self.frame.block(b.row - 1, b.col)),
            b.avail_left.then(|| self.frame.block(b.row, b.col - 1)),
        ]
    }

    /// `intra_frame_mode_info()` (5.11.7).
    fn intra_frame_mode_info(&mut self, b: &mut Block) -> Result<(), Error> {
        let pre_skip = self.header.segmentation.id_pre_skip;
        if pre_skip {
            self.read_segment_id(b)?;
        }
        self.read_skip(b);
        if !pre_skip {
            self.read_segment_id(b)?;
        }
        self.read_block_parameters(b);
        if self.header.allow_intrabc {
            b.is_inter = self.symbols.flag(&mut self.cdfs.intrabc);
        }
        if b.is_inter {
            // Both modes stay DC_PRED, and there is no palette.
            return self.read_intrabc_mv(b);
        }
        let [above, left] = self
            .neighbours(b)
            .map(|n| INTRA_MODE_CONTEXT[usize::from(n.map_or(DC_PRED, |n| n.y_mode))]);
        let cdf = &mut self.cdfs.intra_frame_y_mode[usize::from(above)][usize::from(left)];
        b.y_mode = self.symbols.symbol(cdf) as u8;
        self.intra_modes(b);
        Ok(())
    }

    /// What follows the segment and `skip` in every frame: `Lossless`,
    /// `read_cdef()`, `read_delta_qindex()` and `read_delta_lf()`.
    pub fn read_block_parameters(&mut self, b: &mut Block) {
        b.lossless = self.header.lossless[usize::from(b.segment_id)];
        self.read_cdef(b);
        let whole_superblock = b.w4 == self.sb_size4 && b.h4 == self.sb_size4;
        if self.read_deltas && !(whole_superblock && b.skip) {
            self.read_delta_q_index();
            self.read_delta_lf();
        }
        self.read_deltas = false;
        b.q_index = self.header.block_qidx(b.segment_id, self.current_q_index);
    }

    /// What follows the luma mode of an intra block in every frame (5.11.7,
    /// 5.11.22).
    pub fn intra_modes(&mut self, b: &mut Block) {
        b.angle_delta[0] = self.read_angle_delta(b.size, b.y_mode);
        if b.has_chroma {
            b.uv_mode = self.read_uv_mode(b);
            if b.uv_mode == UV_CFL_PRED {
                self.read_cfl_alphas(b);
            }
            b.angle_delta[1] = self.read_angle_delta(b.size, b.uv_mode);
        }
        if b.size >= BLOCK_8X8
            && b.w4 <= 16
            && b.h4 <= 16
            && self.header.allow_screen_content_tools
        {
            self.palette_mode_info(b);
        }
        self.filter_intra_mode_info(b);
    }

    /// `intra_segment_id()` and `read_segment_id()` (5.11.8, 5.11.9).
    pub fn read_segment_id(&mut self, b: &mut Block) -> Result<(), Error> {
        let segmentation = &self.header.segmentation;
        if !segmentation.enabled {
            return Ok(());
        }
        let (at, cols) = (b.row * self.frame.mi_cols + b.col, self.frame.mi_cols);
        let id = |available: bool, back: usize| {
            available.then(|| i32::from(self.frame.segment_ids[at - back]))
        };
        let up_left = id(b.avail_up && b.avail_left, cols + 1);
        let up = id(b.avail_up, cols);
        let left = id(b.avail_left, 1);
        let predicted = match (up, left) {
            (None, None) => 0,
            (None, Some(only)) | (Some(only), None) => only,
            (Some(up), Some(left)) => {
                if up_left == Some(up) {
                    up
                } else {
                    left
                }
            }
        };
        if b.skip {
            b.segment_id = predicted as u8;
            return Ok(());
        }
        let ctx = if up_left.is_none() {
            0
        } else if up_left == up && up_left == left {
            2
        } else {
            usize::from(up_left == up || up_left == left || up == left)
        };
        let coded = self.symbols.symbol(&mut self.cdfs.segment_id[ctx]) as i32;
        let last = i32::from(segmentation.last_active_id);
        let id = neg_deinterleave(coded, predicted, last + 1);
        if !(0..=last).contains(&id) {
            return err(format!("AV1 block has segment {id} of {}", last + 1));
        }
        b.segment_id = id as u8;
        Ok(())
    }

    /// `read_skip()` (5.11.11).
    pub fn read_skip(&mut self, b: &mut Block) {
        let segmentation = &self.header.segmentation;
        if segmentation.id_pre_skip && segmentation.feature(b.segment_id, SEG_LVL_SKIP).is_some() {
            b.skip = true;
            return;
        }
        let ctx = self.neighbours(b).iter().flatten().filter(|n| n.skip).count();
        b.skip = self.symbols.flag(&mut self.cdfs.skip[ctx]);
    }

    /// `read_cdef()` (5.11.56).
    fn read_cdef(&mut self, b: &Block) {
        let header = self.header;
        if b.skip || header.coded_lossless || !self.seq.enable_cdef || header.allow_intrabc {
            return;
        }
        let cols = self.frame.mi_cols.div_ceil(16);
        let rows = self.frame.mi_rows.div_ceil(16);
        let (r, c) = (b.row / 16, b.col / 16);
        if self.frame.cdef_idx[r * cols + c] != -1 {
            return;
        }
        let index = self.symbols.literal(header.cdef.bits) as i8;
        for r in r..(r + b.h4.div_ceil(16)).min(rows) {
            for c in c..(c + b.w4.div_ceil(16)).min(cols) {
                self.frame.cdef_idx[r * cols + c] = index;
            }
        }
    }

    /// The size of a delta for the quantizer or the loop filter, once the
    /// symbol `small` is read: 3 stands for a longer number.
    fn read_delta(&mut self, small: usize) -> i32 {
        let mut value = small as i32;
        if small == 3 {
            let bits = self.symbols.literal(3) + 1;
            value = (self.symbols.literal(bits) + (1 << bits) + 1) as i32;
        }
        if value != 0 && self.symbols.bit() == 1 {
            value = -value;
        }
        value
    }

    /// `read_delta_qindex()` (5.11.12).
    fn read_delta_q_index(&mut self) {
        let small = self.symbols.symbol(&mut self.cdfs.delta_q);
        let delta = self.read_delta(small);
        if delta != 0 {
            let q_index = i32::from(self.current_q_index) + (delta << self.header.delta.q_res);
            self.current_q_index = q_index.clamp(1, 255) as u8;
        }
    }

    /// `read_delta_lf()` (5.11.13).
    fn read_delta_lf(&mut self) {
        let delta = &self.header.delta;
        if !delta.lf_present {
            return;
        }
        let count = match (delta.lf_multi, self.frame.plane_count) {
            (false, _) => 1,
            (true, 1) => 2,
            (true, _) => 4,
        };
        for i in 0..count {
            let small = if delta.lf_multi {
                self.symbols.symbol(&mut self.cdfs.delta_lf_multi[i])
            } else {
                self.symbols.symbol(&mut self.cdfs.delta_lf)
            };
            let change = self.read_delta(small) << delta.lf_res;
            self.delta_lf[i] = (i32::from(self.delta_lf[i]) + change).clamp(-63, 63) as i8;
        }
    }

    /// `uv_mode` with the choice of its CDF (8.3.2).
    fn read_uv_mode(&mut self, b: &Block) -> u8 {
        let cfl_allowed = if b.lossless {
            subsampled_size(b.size, self.frame.sub_x == 1, self.frame.sub_y == 1) == BLOCK_4X4
        } else {
            b.w4.max(b.h4) <= 8
        };
        let y_mode = usize::from(b.y_mode);
        if cfl_allowed {
            self.symbols.symbol(&mut self.cdfs.uv_mode_cfl_allowed[y_mode]) as u8
        } else {
            self.symbols.symbol(&mut self.cdfs.uv_mode_cfl_not_allowed[y_mode]) as u8
        }
    }

    /// `intra_angle_info_y()` and `intra_angle_info_uv()` (5.11.42, 5.11.43).
    fn read_angle_delta(&mut self, size: usize, mode: u8) -> i32 {
        if size < BLOCK_8X8 || !is_directional_mode(mode) {
            return 0;
        }
        let cdf = &mut self.cdfs.angle_delta[usize::from(mode - V_PRED)];
        self.symbols.symbol(cdf) as i32 - 3
    }

    /// `read_cfl_alphas()` (5.11.45).
    fn read_cfl_alphas(&mut self, b: &mut Block) {
        let signs = self.symbols.symbol(&mut self.cdfs.cfl_sign) + 1;
        // 0 is a zero, 1 negative and 2 positive.
        let signs = [signs / 3, signs % 3];
        for (i, alpha) in b.cfl_alpha.iter_mut().enumerate() {
            let (sign, other) = (signs[i], signs[1 - i]);
            *alpha = 0;
            if sign != 0 {
                let cdf = &mut self.cdfs.cfl_alpha[(sign - 1) * 3 + other];
                let size = 1 + self.symbols.symbol(cdf) as i32;
                *alpha = if sign == 1 { -size } else { size };
            }
        }
    }

    /// `filter_intra_mode_info()` (5.11.24).
    fn filter_intra_mode_info(&mut self, b: &mut Block) {
        if self.seq.enable_filter_intra
            && b.y_mode == DC_PRED
            && b.palette_sizes[0] == 0
            && b.w4.max(b.h4) <= 8
            && self.symbols.flag(&mut self.cdfs.filter_intra[b.size])
        {
            b.filter_intra = Some(self.symbols.symbol(&mut self.cdfs.filter_intra_mode) as u8);
        }
    }

    /// `read_lr()` (5.11.57): the units whose top left corner lies in this
    /// superblock.
    fn read_lr(&mut self, row: usize, col: usize) {
        if self.header.allow_intrabc {
            return;
        }
        let size = &self.header.size;
        for plane in 0..self.frame.plane_count {
            if self.header.restoration.kind[plane] == RestorationType::None {
                continue;
            }
            let (sx, sy) = self.frame.subsampling(plane);
            let unit_size = self.header.restoration.unit_size[plane] as usize;
            let (unit_rows, unit_cols) =
                (self.frame.restoration[plane].rows, self.frame.restoration[plane].cols);
            let units = |from: usize, numerator: usize, denominator: usize, count: usize| {
                let unit = |at: usize| (at * numerator).div_ceil(denominator);
                unit(from)..unit(from + self.sb_size4).min(count)
            };
            let rows = units(row, 4 >> sy, unit_size, unit_rows);
            let cols = if size.uses_superres() {
                let numerator = (4 >> sx) * size.superres_denom as usize;
                units(col, numerator, unit_size * 8, unit_cols)
            } else {
                units(col, 4 >> sx, unit_size, unit_cols)
            };
            for unit_row in rows {
                for unit_col in cols.clone() {
                    let unit = self.read_lr_unit(plane);
                    self.frame.restoration[plane].units[unit_row * unit_cols + unit_col] = unit;
                }
            }
        }
    }

    /// `read_lr_unit()` (5.11.58).
    fn read_lr_unit(&mut self, plane: usize) -> RestorationUnit {
        let kind = match self.header.restoration.kind[plane] {
            RestorationType::Wiener => usize::from(self.symbols.flag(&mut self.cdfs.use_wiener)),
            RestorationType::SgrProj => {
                2 * usize::from(self.symbols.flag(&mut self.cdfs.use_sgrproj))
            }
            _ => self.symbols.symbol(&mut self.cdfs.restoration_type),
        };
        match kind {
            0 => RestorationUnit::None,
            1 => {
                let mut taps = [[0; 3]; 2];
                for (pass, taps) in taps.iter_mut().enumerate() {
                    for i in usize::from(plane > 0)..3 {
                        let v = self.signed_subexp(
                            WIENER_TAPS_MIN[i],
                            WIENER_TAPS_MAX[i] + 1,
                            WIENER_TAPS_K[i],
                            self.ref_wiener[plane][pass][i],
                        );
                        self.ref_wiener[plane][pass][i] = v;
                        taps[i] = v as i8;
                    }
                }
                RestorationUnit::Wiener(taps)
            }
            _ => {
                let set = self.symbols.literal(4) as u8;
                let mut xqd = [0; 2];
                for i in 0..2 {
                    let (min, max) = (SGRPROJ_XQD_MIN[i], SGRPROJ_XQD_MAX[i]);
                    let v = if SGR_PARAMS[usize::from(set)][i].0 != 0 {
                        let before = self.ref_sgr_xqd[plane][i];
                        self.signed_subexp(min, max + 1, SGRPROJ_PRJ_SUBEXP_K, before)
                    } else if i == 1 {
                        ((1 << SGRPROJ_PRJ_BITS) - self.ref_sgr_xqd[plane][0]).clamp(min, max)
                    } else {
                        0
                    };
                    self.ref_sgr_xqd[plane][i] = v;
                    xqd[i] = v as i8;
                }
                RestorationUnit::SelfGuided { set, xqd }
            }
        }
    }

    /// `decode_signed_subexp_with_ref_bool()` (5.11.58).
    fn signed_subexp(&mut self, low: i32, high: i32, k: u32, reference: i32) -> i32 {
        let (most, r) = (high - low, reference - low);
        let v = self.subexp(most as u32, k) as i32;
        let x = if r << 1 <= most {
            inverse_recenter(r, v)
        } else {
            most - 1 - inverse_recenter(most - 1 - r, v)
        };
        x + low
    }

    /// `decode_subexp_bool()` (5.11.58).
    fn subexp(&mut self, count: u32, k: u32) -> u32 {
        let (mut i, mut mk) = (0, 0);
        loop {
            let bits = if i > 0 { k + i - 1 } else { k };
            let a = 1 << bits;
            if count <= mk + 3 * a {
                return self.non_symmetric(count - mk) + mk;
            }
            if self.symbols.bit() == 0 {
                return self.symbols.literal(bits) + mk;
            }
            i += 1;
            mk += a;
        }
    }

    /// The descriptor `NS(n)` (4.10.10).
    pub fn non_symmetric(&mut self, n: u32) -> u32 {
        let w = n.ilog2() + 1;
        let m = (1 << w) - n;
        let v = self.symbols.literal(w - 1);
        if v < m {
            v
        } else {
            (v << 1) - m + self.symbols.bit()
        }
    }
}

/// `neg_deinterleave()` (5.11.9).
fn neg_deinterleave(diff: i32, reference: i32, max: i32) -> i32 {
    // Around the reference in turns, as far as both sides reach.
    let step = (diff + 1) >> 1;
    let around = if diff & 1 == 1 { reference + step } else { reference - step };
    if reference == 0 {
        diff
    } else if reference >= max - 1 {
        max - diff - 1
    } else if 2 * reference < max {
        if diff <= 2 * reference {
            around
        } else {
            diff
        }
    } else if diff <= 2 * (max - reference - 1) {
        around
    } else {
        max - (diff + 1)
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing;
    use super::*;

    #[test]
    fn segment_ids_are_coded_by_their_distance_from_the_prediction() {
        // Every id is reached once, whatever the prediction.
        for max in 1..=8 {
            for reference in 0..max {
                let mut ids: Vec<i32> =
                    (0..max).map(|diff| neg_deinterleave(diff, reference, max)).collect();
                assert_eq!(ids[0], reference, "of {max}");
                ids.sort_unstable();
                assert!(ids.iter().enumerate().all(|(i, &id)| i as i32 == id));
            }
        }
        assert_eq!([1, 2, 3, 4].map(|d| neg_deinterleave(d, 2, 8)), [3, 1, 4, 0]);
        assert_eq!([1, 2, 3, 4].map(|d| neg_deinterleave(d, 5, 8)), [6, 4, 7, 3]);
        assert_eq!([5, 6, 7].map(|d| neg_deinterleave(d, 5, 8)), [2, 1, 0]);
    }

    #[test]
    fn a_skipped_block_takes_the_segment_its_neighbours_predict() {
        let parts = testing::first_frame(testing::DEFAULT);
        let mut header = testing::inter_header(&parts);
        header.segmentation.enabled = true;
        header.segmentation.update_map = true;
        header.segmentation.last_active_id = 7;
        // The segments of the blocks at the corner, above and to the left.
        let read = |[corner, above, left]: [u8; 3], [avail_up, avail_left]: [bool; 2]| {
            testing::with_decoder(&parts.seq, &header, &testing::MIDDLE, |decoder| {
                for (row, col, segment_id) in [(0, 0, corner), (0, 2, above), (2, 0, left)] {
                    let block = BlockInfo {
                        segment_id,
                        ..testing::block_info(BLOCK_8X8, 1, [0; 2])
                    };
                    decoder.frame.add_block(row, col, (2, 2), block);
                }
                let mut b = Block {
                    row: 2,
                    col: 2,
                    size: BLOCK_8X8,
                    w4: 2,
                    h4: 2,
                    avail_up,
                    avail_left,
                    skip: true,
                    ..Block::default()
                };
                decoder.read_segment_id(&mut b).unwrap();
                b.segment_id
            })
        };
        // The left one, unless there is no change from the corner to above.
        assert_eq!(read([1, 2, 3], [true, true]), 3);
        assert_eq!(read([2, 2, 3], [true, true]), 2);
        assert_eq!(read([3, 2, 3], [true, true]), 3);
        // The only one there is, or segment 0.
        assert_eq!(read([3, 2, 3], [true, false]), 2);
        assert_eq!(read([1, 1, 3], [false, true]), 3);
        assert_eq!(read([1, 2, 3], [false, false]), 0);
    }

    #[test]
    fn the_segment_comes_before_skip_only_when_a_feature_needs_it() {
        let parts = testing::first_frame(testing::DEFAULT);
        let mut header = (*parts.header).clone();
        header.segmentation.enabled = true;
        header.segmentation.last_active_id = 7;
        let mut skipped = 0;
        for seed in 0..32u8 {
            // A start with many ones is the unlikely symbol: a skip.
            let mut data = [seed; 32];
            data[0] = 255 - seed;
            for id_pre_skip in [false, true] {
                header.segmentation.id_pre_skip = id_pre_skip;
                // The first block of a tile: every context is 0, and segment
                // 0 is the prediction, so the id is coded as it is.
                let mut cdfs = Cdfs::new(header.quant.base_q_idx);
                let mut symbols = SymbolDecoder::new(&data, true);
                let (segment, skip) = if id_pre_skip {
                    let segment = symbols.symbol(&mut cdfs.segment_id[0]);
                    (segment, symbols.flag(&mut cdfs.skip[0]))
                } else if symbols.flag(&mut cdfs.skip[0]) {
                    // A skipped block takes the prediction.
                    skipped += 1;
                    (0, true)
                } else {
                    (symbols.symbol(&mut cdfs.segment_id[0]), false)
                };
                let size = BLOCK_8X8;
                let mut b = Block { size, w4: 2, h4: 2, has_chroma: true, ..Block::default() };
                testing::with_decoder(&parts.seq, &header, &data, |decoder| {
                    decoder.intra_frame_mode_info(&mut b).unwrap();
                });
                assert_eq!((usize::from(b.segment_id), b.skip), (segment, skip), "seed {seed}");
            }
        }
        assert!((1..32).contains(&skipped));
    }
}
