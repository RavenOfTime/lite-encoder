//! Transform sizes (5.11.15 to 5.11.17), the walk over the transform blocks
//! of a block (5.11.34 to 5.11.36), their coefficients (5.11.39, 5.11.40,
//! 5.11.47) with the contexts of 8.3.2, and dequantization (7.12.2, 7.12.3).

use super::cdf::Cdf;
use super::header::TxMode;
use super::intra::Position;
use super::qm_tables;
use super::quant_tables::{AC_QLOOKUP, DC_QLOOKUP};
use super::scan::{scan, TxClass};
use super::tables::*;
use super::tile::{err, Block, TileDecoder, LEVEL_STRIDE, SB};
use super::transform::{add_inverse, Shape};
use crate::Error;

/// `MAX_VARTX_DEPTH` (3).
const MAX_VARTX_DEPTH: usize = 2;

/// `Coeff_Base_Ctx_Offset` (8.3.2) for square, tall and wide transforms, by
/// row and column, both up to 4.
const COEFF_BASE_CTX_OFFSET: [[[u8; 5]; 5]; 3] = [
    [[0, 1, 6, 6, 21], [1, 6, 6, 21, 21], [6, 6, 21, 21, 21], [6, 21, 21, 21, 21], [21; 5]],
    [[0, 11, 11, 11, 11], [11; 5], [6, 6, 21, 21, 21], [6, 21, 21, 21, 21], [21; 5]],
    [
        [0, 16, 6, 6, 21],
        [16, 16, 6, 21, 21],
        [16, 16, 21, 21, 21],
        [16, 16, 21, 21, 21],
        [16, 16, 21, 21, 21],
    ],
];
/// `SIG_COEF_CONTEXTS_2D` (3).
const SIG_COEF_CONTEXTS_2D: usize = 26;

/// Where a transform block is and how it is coded.
#[derive(Debug, Clone, Copy)]
struct TxBlock {
    plane: usize,
    /// Its place in the plane in 4x4 blocks.
    x4: usize,
    y4: usize,
    tx: usize,
}

/// What `coeffs()` found out about the coefficients in `Work::coeffs`.
struct Coefficients {
    tx_type: u8,
    /// Rows up to the last one with a coefficient.
    rows: usize,
    only_dc: bool,
}

/// The quantizer steps of a block for one plane.
#[derive(Debug, Clone, Copy, Default)]
struct Quantizer {
    dc: u32,
    ac: u32,
    /// `SegQMLevel`, `None` for 15.
    matrix: Option<usize>,
}

impl TileDecoder<'_> {
    /// `read_block_tx_size()` (5.11.16).
    pub fn read_block_tx_size(&mut self, b: &mut Block) {
        let largest = MAX_TX_SIZE_RECT[b.size];
        if self.header.tx_mode == TxMode::Select
            && b.size > BLOCK_4X4
            && b.is_inter
            && !b.skip
            && !b.lossless
        {
            let (w4, h4) = tx_size4(largest);
            for row in (b.row..b.row + b.h4).step_by(h4) {
                for col in (b.col..b.col + b.w4).step_by(w4) {
                    self.read_var_tx_size(b, row, col, largest, 0);
                }
            }
            return;
        }
        b.tx_size = self.read_tx_size(b, !b.skip || !b.is_inter);
        self.store_tx_size(b.row, b.col, (b.w4, b.h4), b.tx_size);
        for row in &mut self.work.inter_tx[b.row % SB..][..b.h4] {
            row[b.col % SB..][..b.w4].fill(b.tx_size as u8);
        }
    }

    /// Keeps a transform size for the contexts of what follows below and to
    /// the right.
    fn store_tx_size(&mut self, row: usize, col: usize, (w4, h4): (usize, usize), tx: usize) {
        self.work.above_tx[col..col + w4].fill(tx as u8);
        self.work.left_tx[row % SB..][..h4].fill(tx as u8);
    }

    /// `read_tx_size()` (5.11.15).
    fn read_tx_size(&mut self, b: &Block, allow_select: bool) -> usize {
        if b.lossless {
            return TX_4X4;
        }
        let mut tx = MAX_TX_SIZE_RECT[b.size];
        if b.size > BLOCK_4X4 && allow_select && self.header.tx_mode == TxMode::Select {
            // The context of tx_depth (8.3.2).
            let [above, left] = self.neighbours(b);
            let above_width = match above {
                Some(n) if n.is_inter => 4 << MI_WIDTH_LOG2[usize::from(n.size)],
                Some(_) => self.above_tx_width(b, b.row, b.col),
                None => 0,
            };
            let left_height = match left {
                Some(n) if n.is_inter => 4 << MI_HEIGHT_LOG2[usize::from(n.size)],
                Some(_) => self.left_tx_height(b, b.row, b.col),
                None => 0,
            };
            let ctx = usize::from(above_width >= 1 << TX_WIDTH_LOG2[tx])
                + usize::from(left_height >= 1 << TX_HEIGHT_LOG2[tx]);
            let cdfs = &mut *self.cdfs;
            let depth = match MAX_TX_DEPTH[b.size] {
                4 => self.symbols.symbol(&mut cdfs.tx_64x64[ctx]),
                3 => self.symbols.symbol(&mut cdfs.tx_32x32[ctx]),
                2 => self.symbols.symbol(&mut cdfs.tx_16x16[ctx]),
                _ => self.symbols.symbol(&mut cdfs.tx_8x8[ctx]),
            };
            for _ in 0..depth {
                tx = SPLIT_TX_SIZE[tx];
            }
        }
        tx
    }

    /// `get_above_tx_width()` (8.3.2).
    fn above_tx_width(&self, b: &Block, row: usize, col: usize) -> usize {
        if row == b.row {
            if !b.avail_up {
                return 64;
            }
            let above = self.frame.block(row - 1, col);
            if above.skip && above.is_inter {
                return 4 << MI_WIDTH_LOG2[usize::from(above.size)];
            }
        }
        1 << TX_WIDTH_LOG2[usize::from(self.work.above_tx[col])]
    }

    /// `get_left_tx_height()` (8.3.2).
    fn left_tx_height(&self, b: &Block, row: usize, col: usize) -> usize {
        if col == b.col {
            if !b.avail_left {
                return 64;
            }
            let left = self.frame.block(row, col - 1);
            if left.skip && left.is_inter {
                return 4 << MI_HEIGHT_LOG2[usize::from(left.size)];
            }
        }
        1 << TX_HEIGHT_LOG2[usize::from(self.work.left_tx[row % SB])]
    }

    /// `read_var_tx_size()` (5.11.17).
    fn read_var_tx_size(&mut self, b: &mut Block, row: usize, col: usize, tx: usize, depth: usize) {
        if row >= self.frame.mi_rows || col >= self.frame.mi_cols {
            return;
        }
        let split = tx != TX_4X4 && depth < MAX_VARTX_DEPTH && {
            let above = self.above_tx_width(b, row, col) < 1 << TX_WIDTH_LOG2[tx];
            let left = self.left_tx_height(b, row, col) < 1 << TX_HEIGHT_LOG2[tx];
            // maxTxSz is the square size of the longer side, up to 64.
            let largest = (b.w4.max(b.h4).min(16)).ilog2() as usize;
            let ctx = usize::from(tx_size_sqr_up(tx) != largest) * 3
                + (TX_64X64 - largest) * 6
                + usize::from(above)
                + usize::from(left);
            self.symbols.flag(&mut self.cdfs.txfm_split[ctx])
        };
        let (w4, h4) = tx_size4(tx);
        if split {
            let smaller = SPLIT_TX_SIZE[tx];
            let (step_w, step_h) = tx_size4(smaller);
            for i in (0..h4).step_by(step_h) {
                for j in (0..w4).step_by(step_w) {
                    self.read_var_tx_size(b, row + i, col + j, smaller, depth + 1);
                }
            }
        } else {
            for line in &mut self.work.inter_tx[row % SB..][..h4] {
                line[col % SB..][..w4].fill(tx as u8);
            }
            self.store_tx_size(row, col, (w4, h4), tx);
            b.tx_size = tx;
        }
    }

    /// `residual()` (5.11.34): 64x64 luma samples at a time, each with its
    /// chroma.
    pub fn residual(&mut self, b: &Block) -> Result<(), Error> {
        let quantizers: [Quantizer; 3] = std::array::from_fn(|plane| self.quantizer(b, plane));
        let (chunks_x, chunks_y) = (b.w4.div_ceil(16), b.h4.div_ceil(16));
        let chunk_size = if chunks_x * chunks_y > 1 { BLOCK_64X64 } else { b.size };
        for chunk_y in 0..chunks_y {
            for chunk_x in 0..chunks_x {
                let planes = if b.has_chroma { 3 } else { 1 };
                for (plane, quantizer) in quantizers[..planes].iter().enumerate() {
                    let (sx, sy) = self.frame.subsampling(plane);
                    let x4 = ((b.col + chunk_x * 16) >> sx, (chunk_x * 16) >> sx);
                    let y4 = ((b.row + chunk_y * 16) >> sy, (chunk_y * 16) >> sy);
                    let (w4, h4) = if plane == 0 {
                        block_size4(chunk_size)
                    } else {
                        block_size4(subsampled_size(chunk_size, sx == 1, sy == 1))
                    };
                    if b.is_inter && !b.lossless && plane == 0 {
                        self.transform_tree(b, quantizer, x4.0, y4.0, w4, h4)?;
                        continue;
                    }
                    let tx = if b.lossless {
                        TX_4X4
                    } else if plane == 0 {
                        b.tx_size
                    } else {
                        chroma_tx_size(subsampled_size(b.size, sx == 1, sy == 1))
                    };
                    let (step_x, step_y) = tx_size4(tx);
                    for y in (0..h4).step_by(step_y) {
                        for x in (0..w4).step_by(step_x) {
                            let at = TxBlock { plane, x4: x4.0 + x, y4: y4.0 + y, tx };
                            self.transform_block(b, quantizer, at, (x4.1 + x, y4.1 + y))?;
                        }
                    }
                }
            }
        }
        Ok(())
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
        let (sx, sy) = self.frame.subsampling(plane);
        let sub_x4 = (x / 4) & ((self.sb_size4 >> sx) - 1);
        let sub_y4 = (y / 4) & ((self.sb_size4 >> sy) - 1);
        let decoded = &self.work.decoded[plane];
        let position = Position {
            plane,
            x,
            y,
            have_left: if plane == 0 { b.avail_left } else { b.avail_left_chroma },
            have_above: if plane == 0 { b.avail_up } else { b.avail_up_chroma },
            have_above_right: decoded[sub_y4] >> (sub_x4 + w / 4 + 1) & 1 == 1,
            have_below_left: decoded[sub_y4 + h / 4 + 1] >> sub_x4 & 1 == 1,
        };
        let tx = find_tx_size((w / 4).ilog2() as u8, (h / 4).ilog2() as u8);
        self.predict_intra(b, position, mode, tx);
    }

    /// `transform_tree()` (5.11.36), in units of 4 samples.
    fn transform_tree(
        &mut self,
        b: &Block,
        quantizer: &Quantizer,
        x4: usize,
        y4: usize,
        w4: usize,
        h4: usize,
    ) -> Result<(), Error> {
        if x4 >= self.frame.mi_cols || y4 >= self.frame.mi_rows {
            return Ok(());
        }
        let (tx_w4, tx_h4) = tx_size4(usize::from(self.work.inter_tx[y4 % SB][x4 % SB]));
        if w4 <= tx_w4 && h4 <= tx_h4 {
            let tx = find_tx_size(w4.ilog2() as u8, h4.ilog2() as u8);
            return self.transform_block(b, quantizer, TxBlock { plane: 0, x4, y4, tx }, (0, 0));
        }
        let (half_w, half_h) = (w4 / 2, h4 / 2);
        let mut tree = |x, y, w, h| self.transform_tree(b, quantizer, x4 + x, y4 + y, w, h);
        if w4 > h4 {
            tree(0, 0, half_w, h4)?;
            tree(half_w, 0, half_w, h4)
        } else if w4 < h4 {
            tree(0, 0, w4, half_h)?;
            tree(0, half_h, w4, half_h)
        } else {
            tree(0, 0, half_w, half_h)?;
            tree(half_w, 0, half_w, half_h)?;
            tree(0, half_h, half_w, half_h)?;
            tree(half_w, half_h, half_w, half_h)
        }
    }

    /// `transform_block()` (5.11.35). `inside` is the place in the block, in
    /// 4x4 blocks.
    fn transform_block(
        &mut self,
        b: &Block,
        quantizer: &Quantizer,
        at: TxBlock,
        inside: (usize, usize),
    ) -> Result<(), Error> {
        let TxBlock { plane, x4, y4, tx } = at;
        let (sx, sy) = self.frame.subsampling(plane);
        let (max_x4, max_y4) = (self.frame.mi_cols >> sx, self.frame.mi_rows >> sy);
        if x4 >= max_x4 || y4 >= max_y4 {
            return Ok(());
        }
        let (step_x, step_y) = tx_size4(tx);
        let (x, y) = (x4 * 4, y4 * 4);
        // The place in the superblock, for BlockDecoded.
        let sub_x4 = x4 & ((self.sb_size4 >> sx) - 1);
        let sub_y4 = y4 & ((self.sb_size4 >> sy) - 1);
        if !b.is_inter {
            if b.palette_sizes[plane.min(1)] > 0 {
                self.predict_palette(plane, (x, y), inside, tx);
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
                // Row y is at y + 1 and column x is bit x + 1.
                let decoded = &self.work.decoded[plane];
                let position = Position {
                    plane,
                    x,
                    y,
                    have_left: left || inside.0 > 0,
                    have_above: above || inside.1 > 0,
                    have_above_right: decoded[sub_y4] >> (sub_x4 + step_x + 1) & 1 == 1,
                    have_below_left: decoded[sub_y4 + step_y + 1] >> sub_x4 & 1 == 1,
                };
                self.predict_intra(b, position, mode, tx);
                if is_cfl {
                    self.predict_chroma_from_luma(b, plane, (x, y), tx);
                }
            }
            if plane == 0 {
                self.work.max_luma = (x + step_x * 4, y + step_y * 4);
            }
        }
        if !b.skip {
            if let Some(found) = self.coeffs(b, quantizer, at)? {
                let shape = Shape {
                    tx,
                    tx_type: found.tx_type,
                    lossless: b.lossless,
                    bit_depth: self.seq.bit_depth,
                    rows: found.rows,
                    only_dc: found.only_dc,
                };
                let target = &mut self.frame.planes[plane];
                let stride = target.stride;
                let out = &mut target.data[y * stride + x..];
                add_inverse(&mut self.work.coeffs, &shape, &mut self.work.residual, out, stride);
            }
        }
        let cols = x4..(x4 + step_x).min(max_x4);
        for row in y4..(y4 + step_y).min(max_y4) {
            let row = row * max_x4;
            self.frame.tx_sizes[plane][row + cols.start..row + cols.end].fill(tx as u8);
        }
        let bits = ((1u64 << step_x) - 1) << (sub_x4 + 1);
        for row in &mut self.work.decoded[plane][sub_y4 + 1..][..step_y] {
            *row |= bits;
        }
        Ok(())
    }

    /// `get_dc_quant()`, `get_ac_quant()` and `SegQMLevel` (7.12.2, 5.9.2).
    fn quantizer(&self, b: &Block, plane: usize) -> Quantizer {
        let quant = &self.header.quant;
        let depth = usize::from(self.seq.bit_depth - 8) >> 1;
        let q = |delta: i8| (i32::from(b.q_index) + i32::from(delta)).clamp(0, 255) as usize;
        let level = usize::from(quant.qm[plane]);
        Quantizer {
            dc: u32::from(DC_QLOOKUP[depth][q(quant.delta_dc[plane])]),
            ac: u32::from(AC_QLOOKUP[depth][q(quant.delta_ac[plane])]),
            matrix: (quant.using_qmatrix && !b.lossless && level < 15).then_some(level),
        }
    }

    /// `transform_type()` (5.11.47), and storing it in `TxTypes`.
    fn read_transform_type(&mut self, b: &Block, tx: usize) -> u8 {
        let set = TxSet::of(tx, b.is_inter, self.header.reduced_tx_set);
        if set == TxSet::DctOnly || self.header.segment_qidx(b.segment_id) == 0 {
            return DCT_DCT;
        }
        let size = tx_size_sqr(tx);
        let direction = usize::from(match b.filter_intra {
            Some(mode) => FILTER_INTRA_MODE_TO_INTRA_DIR[usize::from(mode)],
            None => b.y_mode,
        });
        let cdfs = &mut *self.cdfs;
        let symbols = &mut self.symbols;
        match set {
            TxSet::DctOnly => DCT_DCT,
            TxSet::Intra1 => {
                let cdf = &mut cdfs.intra_tx_type_set1[size][direction];
                TX_TYPE_INTRA_INV_SET1[symbols.symbol(cdf)]
            }
            TxSet::Intra2 => {
                let cdf = &mut cdfs.intra_tx_type_set2[size][direction];
                TX_TYPE_INTRA_INV_SET2[symbols.symbol(cdf)]
            }
            TxSet::Inter1 => {
                TX_TYPE_INTER_INV_SET1[symbols.symbol(&mut cdfs.inter_tx_type_set1[size])]
            }
            TxSet::Inter2 => {
                TX_TYPE_INTER_INV_SET2[symbols.symbol(&mut cdfs.inter_tx_type_set2)]
            }
            TxSet::Inter3 => {
                TX_TYPE_INTER_INV_SET3[symbols.symbol(&mut cdfs.inter_tx_type_set3[size])]
            }
        }
    }

    /// `compute_tx_type()` (5.11.40) for a chroma block.
    fn chroma_tx_type(&self, b: &Block, at: &TxBlock) -> u8 {
        if b.lossless || tx_size_sqr_up(at.tx) > TX_32X32 {
            return DCT_DCT;
        }
        let tx_type = if b.is_inter {
            let col = b.col.max(at.x4 << self.frame.sub_x);
            let row = b.row.max(at.y4 << self.frame.sub_y);
            self.work.tx_types[row % SB][col % SB]
        } else {
            MODE_TO_TXFM[usize::from(b.uv_mode)]
        };
        let set = TxSet::of(at.tx, b.is_inter, self.header.reduced_tx_set);
        if set.has(tx_type) {
            tx_type
        } else {
            DCT_DCT
        }
    }

    /// The context of `all_zero` (8.3.2).
    fn all_zero_ctx(&self, b: &Block, at: &TxBlock) -> usize {
        let TxBlock { plane, x4, y4, tx } = *at;
        let (w4, h4) = tx_size4(tx);
        let above = x4..x4 + w4;
        let left = y4 % SB..y4 % SB + h4;
        let work = &*self.work;
        if plane == 0 {
            if (w4, h4) == (b.w4, b.h4) {
                return 0;
            }
            let largest = |levels: &[u8]| levels.iter().copied().max().unwrap_or(0);
            let top = largest(&work.above_level[0][above]);
            let left = largest(&work.left_level[0][left]);
            let (most, least) = (top.max(left), top.min(left));
            return match (least, most) {
                (0, 0) => 1,
                (0, _) => 2 + usize::from(most > 3),
                (_, 0..=3) => 4,
                (0..=3, _) => 5,
                _ => 6,
            };
        }
        let any = |values: &[u8]| values.iter().any(|&v| v != 0);
        let above =
            any(&work.above_level[plane][above.clone()]) || any(&work.above_dc[plane][above]);
        let left = any(&work.left_level[plane][left.clone()]) || any(&work.left_dc[plane][left]);
        let size = subsampled_size(b.size, self.frame.sub_x == 1, self.frame.sub_y == 1);
        let (block_w4, block_h4) = block_size4(size);
        let larger = block_w4 * block_h4 > w4 * h4;
        7 + usize::from(above) + usize::from(left) + 3 * usize::from(larger)
    }

    /// The context of `dc_sign` (8.3.2).
    fn dc_sign_ctx(&self, at: &TxBlock) -> usize {
        let (w4, h4) = tx_size4(at.tx);
        let above = &self.work.above_dc[at.plane][at.x4..at.x4 + w4];
        let left = &self.work.left_dc[at.plane][at.y4 % SB..][..h4];
        let sum: i32 = above.iter().chain(left).map(|&v| [0, -1, 1][usize::from(v)]).sum();
        match sum {
            0 => 0,
            ..0 => 1,
            _ => 2,
        }
    }

    /// `coeffs()` (5.11.39): `None` when `all_zero` is 1. The coefficients
    /// are dequantized as they are read.
    fn coeffs(
        &mut self,
        b: &Block,
        quantizer: &Quantizer,
        at: TxBlock,
    ) -> Result<Option<Coefficients>, Error> {
        let TxBlock { plane, x4, y4, tx } = at;
        let (sqr, sqr_up) = (tx_size_sqr(tx), tx_size_sqr_up(tx));
        let size_ctx = (sqr + sqr_up + 1) >> 1;
        let ctx = self.all_zero_ctx(b, &at);
        let all_zero = self.symbols.flag(&mut self.cdfs.txb_skip[size_ctx][ctx]);
        let mut tx_type = DCT_DCT;
        if plane == 0 {
            if !all_zero {
                tx_type = self.read_transform_type(b, tx);
            }
            let (w4, h4) = tx_size4(tx);
            for row in &mut self.work.tx_types[y4 % SB..][..h4] {
                row[x4 % SB..][..w4].fill(tx_type);
            }
        }
        if all_zero {
            self.store_coeff_ctx(&at, 0, 0);
            return Ok(None);
        }
        if plane > 0 {
            tx_type = self.chroma_tx_type(b, &at);
        }
        let class = TxClass::of(tx_type);
        let ptype = usize::from(plane > 0);
        let eob = self.read_eob(tx, size_ctx, ptype, class);
        match class {
            TxClass::TwoD => self.read_levels::<0>(tx, size_ctx, ptype, eob),
            TxClass::Horizontal => self.read_levels::<1>(tx, size_ctx, ptype, eob),
            TxClass::Vertical => self.read_levels::<2>(tx, size_ctx, ptype, eob),
        }
        let found = self.read_signs(quantizer, &at, tx_type, eob)?;
        Ok(Some(found))
    }

    /// `eob_pt_*`, `eob_extra` and `eob_extra_bit`: one more than the scan
    /// position of the last coefficient.
    fn read_eob(&mut self, tx: usize, size_ctx: usize, ptype: usize, class: TxClass) -> usize {
        let ctx = usize::from(class != TxClass::TwoD);
        let cdfs = &mut *self.cdfs;
        let symbols = &mut self.symbols;
        let multisize = TX_WIDTH_LOG2[tx].min(5) + TX_HEIGHT_LOG2[tx].min(5) - 4;
        let eob_pt = 1 + match multisize {
            0 => symbols.symbol(&mut cdfs.eob_pt_16[ptype][ctx]),
            1 => symbols.symbol(&mut cdfs.eob_pt_32[ptype][ctx]),
            2 => symbols.symbol(&mut cdfs.eob_pt_64[ptype][ctx]),
            3 => symbols.symbol(&mut cdfs.eob_pt_128[ptype][ctx]),
            4 => symbols.symbol(&mut cdfs.eob_pt_256[ptype][ctx]),
            5 => symbols.symbol(&mut cdfs.eob_pt_512[ptype]),
            _ => symbols.symbol(&mut cdfs.eob_pt_1024[ptype]),
        };
        if eob_pt < 3 {
            return eob_pt;
        }
        let bits = eob_pt as u32 - 2;
        let extra = u32::from(symbols.flag(&mut cdfs.eob_extra[size_ctx][ptype][eob_pt - 3]));
        let rest = extra << (bits - 1) | symbols.literal(bits - 1);
        (1 << bits) + 1 + rest as usize
    }

    /// `coeff_base_eob`, `coeff_base` and `coeff_br`, from the last
    /// coefficient to the first. `CLASS` is `get_tx_class()`: 0 for 2D, 1
    /// for horizontal and 2 for vertical.
    fn read_levels<const CLASS: usize>(
        &mut self,
        tx: usize,
        size_ctx: usize,
        ptype: usize,
        eob: usize,
    ) {
        let (log2_w, log2_h) = (TX_WIDTH_LOG2[tx].min(5), TX_HEIGHT_LOG2[tx].min(5));
        let class = [TxClass::TwoD, TxClass::Horizontal, TxClass::Vertical][CLASS];
        let scan = &scan(tx, class)[..eob];
        // Here the size counts as it is, 64 included.
        let offsets = &COEFF_BASE_CTX_OFFSET[match TX_WIDTH_LOG2[tx].cmp(&TX_HEIGHT_LOG2[tx]) {
            std::cmp::Ordering::Equal => 0,
            std::cmp::Ordering::Less => 1,
            std::cmp::Ordering::Greater => 2,
        }];
        let br_cdfs = &mut self.cdfs.coeff_br[size_ctx.min(3)][ptype];
        let symbols = &mut self.symbols;
        let levels = &mut *self.work.levels;
        let mask = (1 << log2_w) - 1;

        /// Up to 4 increments of up to 3 on a level of 3.
        #[inline(always)]
        fn more(
            symbols: &mut super::symbol::SymbolDecoder,
            cdf: &mut Cdf<5>,
        ) -> u8 {
            let mut level = 3;
            for _ in 0..4 {
                let increment = symbols.symbol(cdf);
                level += increment as u8;
                if increment < 3 {
                    break;
                }
            }
            level
        }

        /// The context of `coeff_br`.
        #[inline(always)]
        fn br_ctx<const CLASS: usize>(near: &[u8], row: usize, col: usize) -> usize {
            let sum = near[1]
                + near[LEVEL_STRIDE]
                + match CLASS {
                    0 => near[LEVEL_STRIDE + 1],
                    1 => near[2],
                    _ => near[2 * LEVEL_STRIDE],
                };
            let mag = usize::from((sum + 1) >> 1).min(6);
            let first = match CLASS {
                0 => row < 2 && col < 2,
                1 => col == 0,
                _ => row == 0,
            };
            match (row | col, first) {
                (0, _) => mag,
                (_, true) => mag + 7,
                (_, false) => mag + 14,
            }
        }

        // The last coefficient is known not to be 0.
        let last = eob - 1;
        let pos = usize::from(scan[last]);
        let (row, col) = (pos >> log2_w, pos & mask);
        let area = 1 << (log2_w + log2_h);
        let ctx = match last {
            0 => 0,
            c if c <= area / 8 => 1,
            c if c <= area / 4 => 2,
            _ => 3,
        };
        let cdf = &mut self.cdfs.coeff_base_eob[size_ctx][ptype][ctx];
        let mut level = symbols.symbol(cdf) as u8 + 1;
        let at = row * LEVEL_STRIDE + col;
        if level == 3 {
            // Nothing is decoded around it.
            level = more(symbols, &mut br_cdfs[br_ctx::<CLASS>(&[0; 73], row, col)]);
        }
        levels[at] = level;

        let base_cdfs = &mut self.cdfs.coeff_base[size_ctx][ptype];
        for &pos in scan[..last].iter().rev() {
            let pos = usize::from(pos);
            let (row, col) = (pos >> log2_w, pos & mask);
            let at = row * LEVEL_STRIDE + col;
            // From here to 4 rows below and 4 columns to the right.
            let near = &mut levels[at..at + 4 * LEVEL_STRIDE + 1];
            let low = |i: usize| near[i].min(3);
            let sum = low(1)
                + low(LEVEL_STRIDE)
                + match CLASS {
                    0 => low(LEVEL_STRIDE + 1) + low(2) + low(2 * LEVEL_STRIDE),
                    1 => low(2) + low(3) + low(4),
                    _ => low(2 * LEVEL_STRIDE) + low(3 * LEVEL_STRIDE) + low(4 * LEVEL_STRIDE),
                };
            let mag = usize::from((sum + 1) >> 1).min(4);
            let ctx = match CLASS {
                0 if pos == 0 => 0,
                0 => mag + usize::from(offsets[row.min(4)][col.min(4)]),
                1 => mag + SIG_COEF_CONTEXTS_2D + 5 * col.min(2),
                _ => mag + SIG_COEF_CONTEXTS_2D + 5 * row.min(2),
            };
            let mut level = symbols.symbol(&mut base_cdfs[ctx]) as u8;
            if level == 3 {
                level = more(symbols, &mut br_cdfs[br_ctx::<CLASS>(near, row, col)]);
            }
            near[0] = level;
        }
    }

    /// The second half of `coeffs()`: signs and the rest of large levels,
    /// from the first coefficient to the last, with steps 1a to 1f of the
    /// reconstruction (7.12.3).
    fn read_signs(
        &mut self,
        quantizer: &Quantizer,
        at: &TxBlock,
        tx_type: u8,
        eob: usize,
    ) -> Result<Coefficients, Error> {
        let tx = at.tx;
        let log2_w = TX_WIDTH_LOG2[tx].min(5);
        let dc_ctx = self.dc_sign_ctx(at);
        let scan = &scan(tx, TxClass::of(tx_type))[..eob];
        // dqDenom, as a shift.
        let shift = match tx {
            TX_32X32 | TX_16X32 | TX_32X16 | TX_16X64 | TX_64X16 => 1,
            TX_64X64 | TX_32X64 | TX_64X32 => 2,
            _ => 0,
        };
        let limit = 1i32 << (7 + self.seq.bit_depth);
        let matrix = quantizer.matrix.filter(|_| tx_type < IDTX);
        let mut cul_level = 0u32;
        let mut dc_category = 0;
        let mut last_row = 0;
        for (c, &pos) in scan.iter().enumerate() {
            let pos = usize::from(pos);
            let row = pos >> log2_w;
            let level_at = row * LEVEL_STRIDE + (pos & ((1 << log2_w) - 1));
            let mut level = u32::from(std::mem::take(&mut self.work.levels[level_at]));
            if level == 0 {
                continue;
            }
            let negative = if c == 0 {
                let cdf = &mut self.cdfs.dc_sign[usize::from(at.plane > 0)][dc_ctx];
                let negative = self.symbols.flag(cdf);
                dc_category = if negative { 1 } else { 2 };
                negative
            } else {
                self.symbols.bit() == 1
            };
            if level > 14 {
                level = (self.read_golomb()? + 14) & 0xFFFFF;
            }
            cul_level += level;
            let mut q = if c == 0 { quantizer.dc } else { quantizer.ac };
            if let Some(matrix) = matrix {
                let weight = matrix_weight(matrix, at.plane, tx, row, pos & ((1 << log2_w) - 1));
                q = (q * weight + 16) >> 5;
            }
            // Only 24 bits of the product count, so it may wrap around.
            let value = ((level.wrapping_mul(q) & 0xFF_FFFF) >> shift) as i32;
            self.work.coeffs[pos] =
                if negative { (-value).max(-limit) } else { value.min(limit - 1) };
            last_row = last_row.max(row);
        }
        self.store_coeff_ctx(at, cul_level.min(63) as u8, dc_category);
        Ok(Coefficients { tx_type, rows: last_row + 1, only_dc: eob == 1 })
    }

    /// `golomb_length_bit` and `golomb_data_bit`.
    fn read_golomb(&mut self) -> Result<u32, Error> {
        let mut length = 1;
        while self.symbols.bit() == 0 {
            length += 1;
            if length > 20 {
                return err("AV1 coefficient is too large");
            }
        }
        Ok(1 << (length - 1) | self.symbols.literal(length - 1))
    }

    /// `AboveLevelContext` and the other three arrays at the end of
    /// `coeffs()`. What lies outside the frame stays 0.
    fn store_coeff_ctx(&mut self, at: &TxBlock, cul_level: u8, dc_category: u8) {
        let TxBlock { plane, x4, y4, tx } = *at;
        let (w4, h4) = tx_size4(tx);
        let (sx, sy) = self.frame.subsampling(plane);
        let fill = |values: &mut [u8], inside: usize, value: u8| {
            let inside = inside.min(values.len());
            values[..inside].fill(value);
            values[inside..].fill(0);
        };
        let inside = (self.frame.mi_cols >> sx) - x4;
        fill(&mut self.work.above_level[plane][x4..x4 + w4], inside, cul_level);
        fill(&mut self.work.above_dc[plane][x4..x4 + w4], inside, dc_category);
        let inside = (self.frame.mi_rows >> sy) - y4;
        let left = y4 % SB..y4 % SB + h4;
        fill(&mut self.work.left_level[plane][left.clone()], inside, cul_level);
        fill(&mut self.work.left_dc[plane][left], inside, dc_category);
    }
}

/// `Quantizer_Matrix` (9.5) at a row and column of a transform size. All
/// sizes are samples of one symmetric matrix of 32x32 and one of 32x16.
fn matrix_weight(level: usize, plane: usize, tx: usize, row: usize, col: usize) -> u32 {
    let (log2_w, log2_h) = (TX_WIDTH_LOG2[tx], TX_HEIGHT_LOG2[tx]);
    // Sizes of 64 use the matrix of half that size, which for 16x64 and
    // 64x16 halves one side only.
    let (log2_w, log2_h) = (log2_w.min(5), log2_h.min(5));
    let index = level * 2 + usize::from(plane > 0);
    // Which entry of the large matrix stands for an entry of a smaller one:
    // the one in the middle, the lower of two.
    let spread = |at: usize, log2: u8, full: u8| {
        let ratio = 1usize << (full - log2);
        at * ratio + ratio.div_ceil(2) - 1
    };
    let weight = if log2_w == log2_h {
        let (a, b) = (spread(row, log2_h, 5), spread(col, log2_w, 5));
        let (i, j) = (a.max(b), a.min(b));
        qm_tables::SQUARE[index][i * (i + 1) / 2 + j]
    } else if log2_w > log2_h {
        qm_tables::WIDE[index][spread(row, log2_h, 4) * 32 + spread(col, log2_w, 5)]
    } else {
        qm_tables::WIDE[index][spread(col, log2_w, 4) * 32 + spread(row, log2_h, 5)]
    };
    u32::from(weight)
}

#[cfg(test)]
mod tests {
    use super::super::testing;
    use super::*;

    #[test]
    fn quantizer_matrices_are_not_for_lossless_blocks() {
        let parts = testing::first_frame(testing::DEFAULT);
        let mut header = (*parts.header).clone();
        header.quant.using_qmatrix = true;
        header.quant.qm = [4, 0, 15];
        header.quant.delta_dc = [0, -9, 0];
        testing::with_decoder(&parts.seq, &header, &[0; 16], |decoder| {
            let mut b = Block { q_index: 8, ..Block::default() };
            let matrices = |b: &Block| [0, 1, 2].map(|plane| decoder.quantizer(b, plane).matrix);
            // Level 15 stands for no matrix.
            assert_eq!(matrices(&b), [Some(4), Some(0), None]);
            // Dc_Qlookup and Ac_Qlookup start with 4, 8, 8, 9, ... and
            // 4, 8, 9, 10, ...; an index below 0 is 0.
            let steps = |plane| (decoder.quantizer(&b, plane).dc, decoder.quantizer(&b, plane).ac);
            assert_eq!(steps(1), (4, 15));
            b.lossless = true;
            assert_eq!(matrices(&b), [None; 3]);
        });
    }

    #[test]
    fn matrices_of_every_size_come_from_the_two_large_ones() {
        // The corners of Quantizer_Matrix[ 0 ][ 0 ] for 4x4, 8x8 and 4x8.
        let weight = |tx, row, col| matrix_weight(0, 0, tx, row, col);
        assert_eq!(weight(TX_4X4, 0, 0), 32);
        assert_eq!(weight(TX_8X8, 0, 0), 32);
        for tx in 0..TX_SIZES_ALL {
            // The matrix of a tall block is that of the wide one, turned.
            let (w, h) = (TX_WIDTH_LOG2[tx].min(5), TX_HEIGHT_LOG2[tx].min(5));
            let turned = (0..TX_SIZES_ALL)
                .find(|&t| (TX_HEIGHT_LOG2[t].min(5), TX_WIDTH_LOG2[t].min(5)) == (w, h))
                .unwrap();
            for (row, col) in (0..1 << h).flat_map(|row| (0..1 << w).map(move |col| (row, col))) {
                assert_eq!(weight(tx, row, col), weight(turned, col, row), "{tx} {row} {col}");
            }
        }
    }
}
