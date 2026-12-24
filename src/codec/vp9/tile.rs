//! VP9 tile decoding: the tile layout (spec 6.4, 6.4.1, 7.4.1), the
//! partition tree (6.4.2, 6.4.3, 7.4.3), the block (6.4.4), the residual and
//! its coefficient tokens (6.4.21 to 6.4.26, 7.4.15 to 7.4.17, 9.3.2 and the
//! counts of 9.3.4), and the dequantisation of the reconstruct process
//! (8.6.1, 8.6.2). `mode_info` reads what is coded before the residual.

use std::sync::OnceLock;

use super::bits::BoolDecoder;
use super::header::{compound_refs, CompoundRefs, CompressedHeader, FrameHeader, ReferenceMode, SEG_LVL_ALT_Q};
use super::inter::{self, Motion, Plane, Position, Reference, Scratch};
use super::intra::{self, Edges, DC_PRED};
use super::mode_info::{Block, BlockInfo, BlockMvs, ModeMap, Neighbours};
use super::probs::{Counts, ProbContext};
use super::tables::*;
use super::transform::{coefficient_index, reconstruct, Residual};
use crate::Error;

/// A decoded frame, stored at a size rounded up to whole superblocks so
/// that blocks crossing the right and bottom edges can be written whole.
#[derive(Clone, Debug)]
pub struct FrameBuffer {
    pub width: u32,
    pub height: u32,
    pub subsampling_x: bool,
    pub subsampling_y: bool,
    pub bit_depth: u8,
    pub planes: [Vec<u8>; 3],
    pub strides: [usize; 3],
}

impl FrameBuffer {
    /// An 8-bit 4:2:0 buffer for a `width` by `height` frame. The
    /// caller has checked the size limits.
    pub fn new(width: u32, height: u32) -> Self {
        let sb_cols = (width as usize).div_ceil(64);
        let sb_rows = (height as usize).div_ceil(64);
        let luma_stride = sb_cols * 64;
        let chroma_stride = sb_cols * 32;
        FrameBuffer {
            width,
            height,
            subsampling_x: true,
            subsampling_y: true,
            bit_depth: 8,
            planes: [
                vec![0; luma_stride * sb_rows * 64],
                vec![0; chroma_stride * sb_rows * 32],
                vec![0; chroma_stride * sb_rows * 32],
            ],
            strides: [luma_stride, chroma_stride, chroma_stride],
        }
    }
}

/// Scan order and coefficient neighbours (9.3.2) for one transform size and
/// type, as the places of `coefficient_index`.
struct ScanInfo {
    scan: Vec<u16>,
    /// `nb[ 0 ]` and `nb[ 1 ]` for each scan position.
    neighbors: Vec<[u16; 2]>,
}

/// Indexed by `[tx_size][tx_type]`.
fn scan_infos() -> &'static [[ScanInfo; 4]; 4] {
    static INFOS: OnceLock<[[ScanInfo; 4]; 4]> = OnceLock::new();
    INFOS.get_or_init(|| {
        std::array::from_fn(|tx_size| {
            std::array::from_fn(|tx_type| {
                let tx_type = tx_type as u8;
                let scan: &'static [u16] = match (tx_size, tx_type) {
                    (0, ADST_DCT) => &ROW_SCAN_4X4,
                    (0, DCT_ADST) => &COL_SCAN_4X4,
                    (0, _) => &DEFAULT_SCAN_4X4,
                    (1, ADST_DCT) => &ROW_SCAN_8X8,
                    (1, DCT_ADST) => &COL_SCAN_8X8,
                    (1, _) => &DEFAULT_SCAN_8X8,
                    (2, ADST_DCT) => &ROW_SCAN_16X16,
                    (2, DCT_ADST) => &COL_SCAN_16X16,
                    (2, _) => &DEFAULT_SCAN_16X16,
                    _ => &DEFAULT_SCAN_32X32,
                };
                let n = 4usize << tx_size;
                let index = |pos: usize| coefficient_index(tx_size, pos / n, pos % n) as u16;
                let neighbors = scan
                    .iter()
                    .enumerate()
                    .map(|(c, &pos)| {
                        if c == 0 {
                            return [0, 0];
                        }
                        let pos = usize::from(pos);
                        let (i, j) = (pos / n, pos % n);
                        let above = if i > 0 { (i - 1) * n + j } else { 0 };
                        let left = if j > 0 { i * n + j - 1 } else { 0 };
                        let pair = if i > 0 && j > 0 {
                            match tx_type {
                                DCT_ADST => [above, above],
                                ADST_DCT => [left, left],
                                _ => [above, left],
                            }
                        } else if i > 0 {
                            [above, above]
                        } else {
                            [left, left]
                        };
                        pair.map(index)
                    })
                    .collect();
                ScanInfo {
                    scan: scan.iter().map(|&pos| index(usize::from(pos))).collect(),
                    neighbors,
                }
            })
        })
    })
}

/// Token probabilities for the tree nodes 2 to 9: pareto( node, prob ) of
/// 9.3.2 for every probability value.
fn pareto_probs() -> &'static [[u8; 8]; 256] {
    static TABLE: OnceLock<[[u8; 8]; 256]> = OnceLock::new();
    TABLE.get_or_init(|| {
        std::array::from_fn(|prob| {
            std::array::from_fn(|k| {
                let x = (prob.max(1) - 1) / 2;
                if prob & 1 == 1 {
                    PARETO_TABLE[x][k]
                } else {
                    let next = PARETO_TABLE[(x + 1).min(127)][k];
                    ((u16::from(PARETO_TABLE[x][k]) + u16::from(next)) >> 1) as u8
                }
            })
        })
    })
}

/// Everything about a frame that its tiles are decoded from.
pub struct FrameInputs<'a> {
    pub header: &'a FrameHeader,
    pub compressed: CompressedHeader,
    pub probs: &'a ProbContext,
    /// LAST_FRAME, GOLDEN_FRAME and ALTREF_FRAME. Empty for an intra frame.
    pub references: &'a [Reference],
    /// The previous frame's blocks, when UsePrevFrameMvs is 1.
    pub prev_modes: Option<&'a ModeMap>,
    /// PrevSegmentIds, or empty when they are all 0.
    pub prev_segment_ids: &'a [u8],
}

/// Decodes the tiles of one frame into `frame`.
pub struct TileDecoder<'a> {
    pub(super) header: &'a FrameHeader,
    pub(super) probs: &'a ProbContext,
    pub(super) counts: &'a mut Counts,
    pub(super) tx_mode: u8,
    pub(super) reference_mode: ReferenceMode,
    pub(super) compound_refs: CompoundRefs,
    pub(super) references: &'a [Reference],
    pub(super) prev_modes: Option<&'a ModeMap>,
    pub(super) prev_segment_ids: &'a [u8],
    pub(super) mi_cols: usize,
    pub(super) mi_rows: usize,
    pub(super) mi_col_start: usize,
    pub(super) mi_col_end: usize,
    pub modes: ModeMap,
    /// The above contexts cover the frame's width, the left ones one
    /// superblock row. AboveNonzeroContext is kept at 0 past the frame's
    /// edges, so that reading it needs no check.
    above_nonzero: [Vec<u8>; 3],
    left_nonzero: [[u8; 16]; 3],
    above_partition: Vec<u8>,
    left_partition: [u8; 8],
    pub(super) above_seg_pred: Vec<u8>,
    pub(super) left_seg_pred: [u8; 8],
    frame: &'a mut FrameBuffer,
    /// Per segment: Y DC, Y AC, UV DC and UV AC quantizer.
    dequant: [[i32; 4]; 8],
    residual: Box<Residual>,
    token_cache: [u8; 1024],
    scratch: Scratch,
}

impl<'a> TileDecoder<'a> {
    pub fn new(inputs: FrameInputs<'a>, counts: &'a mut Counts, frame: &'a mut FrameBuffer) -> Self {
        let header = inputs.header;
        let mi_cols = header.mi_cols() as usize;
        let mi_rows = header.mi_rows() as usize;
        let sb_cols = header.sb64_cols() as usize;
        let dequant = std::array::from_fn(|segment| {
            let qindex = qindex(header, segment as u8);
            let dc_q = |delta: i8| i32::from(DC_QLOOKUP[(qindex + i32::from(delta)).clamp(0, 255) as usize]);
            let ac_q = |delta: i8| i32::from(AC_QLOOKUP[(qindex + i32::from(delta)).clamp(0, 255) as usize]);
            [
                dc_q(header.delta_q_y_dc),
                ac_q(0),
                dc_q(header.delta_q_uv_dc),
                ac_q(header.delta_q_uv_ac),
            ]
        });
        TileDecoder {
            header,
            probs: inputs.probs,
            counts,
            tx_mode: inputs.compressed.tx_mode,
            reference_mode: inputs.compressed.reference_mode,
            compound_refs: compound_refs(header.ref_frame_sign_bias),
            references: inputs.references,
            prev_modes: inputs.prev_modes,
            prev_segment_ids: inputs.prev_segment_ids,
            mi_cols,
            mi_rows,
            mi_col_start: 0,
            mi_col_end: 0,
            modes: ModeMap::new(mi_rows, mi_cols),
            above_nonzero: std::array::from_fn(|_| vec![0; sb_cols * 16]),
            left_nonzero: [[0; 16]; 3],
            above_partition: vec![0; sb_cols * 8],
            left_partition: [0; 8],
            above_seg_pred: vec![0; sb_cols * 8],
            left_seg_pred: [0; 8],
            frame,
            dequant,
            residual: Box::default(),
            token_cache: [0; 1024],
            scratch: Scratch::default(),
        }
    }

    /// decode_tiles( sz ) (6.4): `data` is everything after the compressed
    /// header.
    pub fn decode_tiles(&mut self, data: &[u8]) -> Result<(), Error> {
        let tile_cols_log2 = u32::from(self.header.tile_cols_log2);
        let tile_rows_log2 = u32::from(self.header.tile_rows_log2);
        let tile_cols = 1usize << tile_cols_log2;
        let tile_rows = 1usize << tile_rows_log2;
        // clear_above_context( ): the arrays start zeroed.
        let mut rest = data;
        for tile_row in 0..tile_rows {
            for tile_col in 0..tile_cols {
                let last = tile_row == tile_rows - 1 && tile_col == tile_cols - 1;
                let tile_data;
                if last {
                    tile_data = rest;
                } else {
                    let Some((size_bytes, after)) = rest.split_first_chunk::<4>() else {
                        return Err(Error::Decode("VP9 tile size is past the end of the frame".into()));
                    };
                    let size = u32::from_be_bytes(*size_bytes) as usize;
                    if size > after.len() {
                        return Err(Error::Decode(format!(
                            "VP9 tile size {size} is past the end of the frame ({} bytes left)",
                            after.len()
                        )));
                    }
                    tile_data = &after[..size];
                    rest = &after[size..];
                }
                let row_start = tile_offset(tile_row, self.mi_rows, tile_rows_log2);
                let row_end = tile_offset(tile_row + 1, self.mi_rows, tile_rows_log2);
                let col_start = tile_offset(tile_col, self.mi_cols, tile_cols_log2);
                let col_end = tile_offset(tile_col + 1, self.mi_cols, tile_cols_log2);
                let mut bd = BoolDecoder::new(tile_data)?;
                self.decode_tile(&mut bd, row_start, row_end, col_start, col_end)?;
                bd.exit()?;
            }
        }
        Ok(())
    }

    /// decode_tile( ) (6.4.2).
    fn decode_tile(
        &mut self,
        bd: &mut BoolDecoder,
        row_start: usize,
        row_end: usize,
        col_start: usize,
        col_end: usize,
    ) -> Result<(), Error> {
        self.mi_col_start = col_start;
        self.mi_col_end = col_end;
        for r in (row_start..row_end).step_by(8) {
            // clear_left_context( )
            self.left_nonzero = [[0; 16]; 3];
            self.left_partition = [0; 8];
            self.left_seg_pred = [0; 8];
            for c in (col_start..col_end).step_by(8) {
                self.decode_partition(bd, r, c, BLOCK_64X64)?;
            }
            // Data that has run out is an error at the end of the tile.
            // There is no point in decoding zeros until then.
            bd.exit()?;
        }
        Ok(())
    }

    /// decode_partition( r, c, bsize ) (6.4.3).
    fn decode_partition(&mut self, bd: &mut BoolDecoder, r: usize, c: usize, bsize: u8) -> Result<(), Error> {
        if r >= self.mi_rows || c >= self.mi_cols {
            return Ok(());
        }
        let num8x8 = usize::from(NUM_8X8_BLOCKS_WIDE_LOOKUP[usize::from(bsize)]);
        let half_block = num8x8 >> 1;
        let has_rows = (r + half_block) < self.mi_rows;
        let has_cols = (c + half_block) < self.mi_cols;

        // Partition context (9.3.2).
        let bsl = usize::from(MI_WIDTH_LOG2_LOOKUP[usize::from(bsize)]);
        let boffset = 3 - bsl;
        let mut above = 0u8;
        let mut left = 0u8;
        for i in 0..num8x8 {
            above |= self.above_partition[c + i];
            left |= self.left_partition[(r + i) & 7];
        }
        let above = usize::from(above & (1 << boffset) != 0);
        let left = usize::from(left & (1 << boffset) != 0);
        let ctx = bsl * 4 + left * 2 + above;
        // Intra frames use the fixed key frame probabilities. (The text of
        // 9.3.2 has the two cases the wrong way round.)
        let probs = if self.header.frame_is_intra() {
            &KF_PARTITION_PROBS[ctx]
        } else {
            &self.probs.partition[ctx]
        };

        const PARTITION_NONE: u8 = 0;
        const PARTITION_HORZ: u8 = 1;
        const PARTITION_VERT: u8 = 2;
        const PARTITION_SPLIT: u8 = 3;
        let partition = if has_rows && has_cols {
            bd.read_tree(&PARTITION_TREE, |node| probs[node])
        } else if has_cols {
            if bd.read_bool(probs[1]) {
                PARTITION_SPLIT
            } else {
                PARTITION_HORZ
            }
        } else if has_rows {
            if bd.read_bool(probs[2]) {
                PARTITION_SPLIT
            } else {
                PARTITION_VERT
            }
        } else {
            PARTITION_SPLIT
        };
        // Counted even where nothing or only one bool was read.
        self.counts.partition[ctx][usize::from(partition)] += 1;

        let subsize = SUBSIZE_LOOKUP[usize::from(partition)][usize::from(bsize)];
        if subsize < BLOCK_8X8 || partition == PARTITION_NONE {
            self.decode_block(bd, r, c, subsize)?;
        } else if partition == PARTITION_HORZ {
            self.decode_block(bd, r, c, subsize)?;
            if has_rows {
                self.decode_block(bd, r + half_block, c, subsize)?;
            }
        } else if partition == PARTITION_VERT {
            self.decode_block(bd, r, c, subsize)?;
            if has_cols {
                self.decode_block(bd, r, c + half_block, subsize)?;
            }
        } else {
            self.decode_partition(bd, r, c, subsize)?;
            self.decode_partition(bd, r, c + half_block, subsize)?;
            self.decode_partition(bd, r + half_block, c, subsize)?;
            self.decode_partition(bd, r + half_block, c + half_block, subsize)?;
        }

        if bsize == BLOCK_8X8 || partition != PARTITION_SPLIT {
            let above_value = 15 >> B_WIDTH_LOG2_LOOKUP[usize::from(subsize)];
            let left_value = 15 >> B_HEIGHT_LOG2_LOOKUP[usize::from(subsize)];
            for i in 0..num8x8 {
                self.above_partition[c + i] = above_value;
                self.left_partition[(r + i) & 7] = left_value;
            }
        }
        Ok(())
    }

    /// decode_block( r, c, subsize ) (6.4.4).
    fn decode_block(&mut self, bd: &mut BoolDecoder, r: usize, c: usize, subsize: u8) -> Result<(), Error> {
        let neighbours = Neighbours {
            above: (r > 0).then(|| *self.modes.block(r - 1, c)),
            left: (c > self.mi_col_start).then(|| *self.modes.block(r, c - 1)),
        };
        let mut block = Block {
            mi_row: r,
            mi_col: c,
            neighbours,
            info: BlockInfo {
                mi_size: subsize,
                ..BlockInfo::default()
            },
            uv_mode: DC_PRED,
            mvs: BlockMvs::default(),
        };
        if self.header.frame_is_intra() {
            self.intra_frame_mode_info(bd, &mut block);
        } else {
            self.inter_frame_mode_info(bd, &mut block)?;
        }
        let any_coefs = self.residual(bd, &block);
        if block.info.is_inter() && subsize >= BLOCK_8X8 && !any_coefs {
            // From here on, for the neighbours and the loop filter, the
            // block counts as skipped.
            block.info.skip = true;
        }
        self.modes.store(r, c, block.info, block.mvs);
        Ok(())
    }

    /// residual( ) (6.4.21): the prediction of the block and, unless it is
    /// skipped, its coefficients. Returns whether EobTotal is above 0.
    fn residual(&mut self, bd: &mut BoolDecoder, block: &Block) -> bool {
        let mi_size = block.info.mi_size;
        let bsize = mi_size.max(BLOCK_8X8);
        let is_inter = block.info.is_inter();
        let mut any_coefs = false;
        for plane in 0..3 {
            let sub = usize::from(plane > 0);
            let tx_size = if plane == 0 { block.info.tx_size } else { uv_tx_size(&block.info) };
            let step = 1usize << tx_size;
            let plane_size = if plane == 0 { bsize } else { SS_SIZE_LOOKUP[usize::from(bsize)][1][1] };
            let num4x4w = usize::from(NUM_4X4_BLOCKS_WIDE_LOOKUP[usize::from(plane_size)]);
            let num4x4h = usize::from(NUM_4X4_BLOCKS_HIGH_LOOKUP[usize::from(plane_size)]);
            // Everything from here on is in 4x4 blocks of the plane.
            let base_x = (block.mi_col * 2) >> sub;
            let base_y = (block.mi_row * 2) >> sub;
            let max_x = (self.mi_cols * 2) >> sub;
            let max_y = (self.mi_rows * 2) >> sub;
            if is_inter {
                self.predict_inter(block, plane, base_x * 4, base_y * 4, num4x4w * 4, num4x4h * 4);
            }
            let left_mask = 15 >> sub;
            if block.info.skip && is_inter {
                self.above_nonzero[plane][base_x..base_x + num4x4w].fill(0);
                self.left_nonzero[plane][base_y & left_mask..][..num4x4h].fill(0);
                continue;
            }
            for y in (0..num4x4h).step_by(step) {
                for x in (0..num4x4w).step_by(step) {
                    let x4 = base_x + x;
                    let y4 = base_y + y;
                    let mut nonzero = false;
                    if x4 < max_x && y4 < max_y {
                        let mut mode = DC_PRED;
                        if !is_inter {
                            mode = if plane > 0 {
                                block.uv_mode
                            } else if mi_size >= BLOCK_8X8 {
                                block.info.y_mode
                            } else {
                                block.info.sub_modes[2 * y + x]
                            };
                            let edges = Edges {
                                have_left: block.neighbours.left.is_some() || x > 0,
                                have_above: block.neighbours.above.is_some() || y > 0,
                                not_on_right: intra::not_on_right(x, step, num4x4w),
                                max_x: max_x * 4 - 1,
                                max_y: max_y * 4 - 1,
                            };
                            let stride = self.frame.strides[plane];
                            intra::predict(
                                &mut self.frame.planes[plane],
                                stride,
                                x4 * 4,
                                y4 * 4,
                                u32::from(tx_size) + 2,
                                mode,
                                &edges,
                            );
                        }
                        if !block.info.skip {
                            nonzero = self.tokens_and_reconstruct(bd, block, plane, x4, y4, tx_size, mode);
                        }
                    }
                    any_coefs |= nonzero;
                    // Positions past the frame's edges stay 0.
                    let above = &mut self.above_nonzero[plane][x4..x4 + step];
                    above.fill(u8::from(nonzero));
                    if nonzero && x4 + step > max_x {
                        above[max_x - x4..].fill(0);
                    }
                    let left = &mut self.left_nonzero[plane][y4 & left_mask..][..step];
                    left.fill(u8::from(nonzero));
                    if nonzero && y4 + step > max_y {
                        left[max_y - y4..].fill(0);
                    }
                }
            }
        }
        any_coefs
    }

    /// The inter prediction process (8.5.2) for one plane of a block. The
    /// luma of a block smaller than 8x8 is predicted in 4x4 pieces.
    fn predict_inter(&mut self, block: &Block, plane: usize, x: usize, y: usize, wide: usize, high: usize) {
        let sub = u32::from(plane > 0);
        let at = Position {
            mi_row: block.mi_row,
            mi_col: block.mi_col,
            mi_rows: self.mi_rows,
            mi_cols: self.mi_cols,
            mi_size: block.info.mi_size,
        };
        let split = plane == 0 && block.info.mi_size < BLOCK_8X8;
        let stride = self.frame.strides[plane];
        for (list, &ref_frame) in block.info.ref_frame.iter().enumerate() {
            if ref_frame == INTRA_FRAME {
                continue;
            }
            let reference = &self.references[usize::from(ref_frame) - 1];
            // Checked when the reference was read.
            let Some(scale) = reference.scale else {
                continue;
            };
            let source = Plane::of(&reference.frame, plane);
            let pieces = if split { 4 } else { 1 };
            for piece in 0..pieces {
                let (x, y) = (x + 4 * (piece & 1), y + 4 * (piece >> 1));
                let (wide, high) = if split { (4, 4) } else { (wide, high) };
                let mv = if plane > 0 && block.info.mi_size < BLOCK_8X8 {
                    inter::average_mv(&block.mvs, list)
                } else {
                    block.mvs[piece][list]
                };
                let motion = Motion {
                    start: scale.start(x, y, sub, inter::clamp_mv(mv, at, sub)),
                    step: (scale.x_step, scale.y_step),
                    filter: block.info.interp_filter,
                    average: list == 1,
                };
                let dst = &mut self.frame.planes[plane][y * stride + x..];
                inter::predict(dst, stride, source, motion, wide, high, &mut self.scratch);
            }
        }
    }

    /// tokens( ) (6.4.24) for one transform block, dequantised on the way,
    /// then the rest of reconstruct( ) (8.6.2). Returns `nonzero`.
    #[allow(clippy::too_many_arguments)]
    fn tokens_and_reconstruct(
        &mut self,
        bd: &mut BoolDecoder,
        block: &Block,
        plane: usize,
        x4: usize,
        y4: usize,
        tx_size: u8,
        mode: u8,
    ) -> bool {
        let tx = usize::from(tx_size);
        let is_inter = usize::from(block.info.is_inter());
        // get_scan( ) (6.4.25): intra blocks take their transform type from
        // the prediction mode. `mode` is DC_PRED for an inter block, which
        // gives DCT_DCT.
        let tx_type = if plane > 0 || tx_size == 3 || self.header.lossless {
            DCT_DCT
        } else {
            MODE2TXFM_MAP[usize::from(mode)]
        };
        let info = &scan_infos()[tx][usize::from(tx_type)];
        let seg_eob = 16usize << (tx << 1);

        // The context of the first coefficient.
        let sub = usize::from(plane > 0);
        let step = 1usize << tx;
        let any = |context: &[u8]| context.iter().fold(0, |any, &nonzero| any | nonzero);
        let above = any(&self.above_nonzero[plane][x4..x4 + step]);
        let left = any(&self.left_nonzero[plane][y4 & (15 >> sub)..][..step]);
        let first_ctx = usize::from(above + left);

        let probs = &self.probs.coef[tx][sub][is_inter];
        let token_counts = &mut self.counts.token[tx][sub][is_inter];
        let more_counts = &mut self.counts.more_coefs[tx][sub][is_inter];
        let bands: &[u8] = if tx == 0 { &COEFBAND_4X4 } else { &COEFBAND_8X8PLUS };
        let segment = usize::from(block.info.segment_id);
        let dc_q = self.dequant[segment][2 * sub];
        let ac_q = self.dequant[segment][2 * sub + 1];
        let dq_shift = u32::from(tx == 3);
        let pareto = pareto_probs();

        let mut check_eob = true;
        // The places of the non-zero coefficients, combined with OR: it
        // tells `reconstruct` how much of the block is in use.
        let mut seen = 0usize;
        let mut c = 0usize;
        while c < seg_eob {
            let pos = usize::from(info.scan[c]);
            let band = usize::from(bands[c]);
            let ctx = if c == 0 {
                first_ctx
            } else {
                let [a, b] = info.neighbors[c];
                (1 + usize::from(self.token_cache[usize::from(a)]) + usize::from(self.token_cache[usize::from(b)])) >> 1
            };
            let p = &probs[band][ctx];
            if check_eob {
                let more = bd.read_bool(p[0]);
                more_counts[band][ctx][usize::from(more)] += 1;
                if !more {
                    break;
                }
            }
            let token = bd.read_tree(&TOKEN_TREE, |node| match node {
                0 => p[1],
                1 => p[2],
                _ => pareto[usize::from(p[2])][node - 2],
            });
            token_counts[band][ctx][usize::from(token.min(2))] += 1;
            self.token_cache[pos] = ENERGY_CLASS[usize::from(token)];
            if token == 0 {
                check_eob = false;
            } else {
                // read_coef( token ) (6.4.26), 8-bit.
                let [cat, num_extra, base] = EXTRA_BITS[usize::from(token)];
                let mut coef = i32::from(base);
                let num_extra = usize::from(num_extra);
                for (e, &prob) in CAT_PROBS[usize::from(cat)][..num_extra].iter().enumerate() {
                    coef += i32::from(bd.read_bool(prob)) << (num_extra - 1 - e);
                }
                let value = if bd.read_bool(128) { -coef } else { coef };
                let q = if pos == 0 { dc_q } else { ac_q };
                // Dequantise (8.6.2 steps 1 and 2): 32x32 divides by 2,
                // truncating toward zero. The spec requires the result to fit
                // in 16 bits; in a damaged stream it wraps.
                let dequantised = value * q;
                self.residual.coefs[pos] = (if dq_shift == 1 { dequantised / 2 } else { dequantised }) as i16;
                seen |= pos;
                check_eob = true;
            }
            c += 1;
        }
        if c == 0 {
            return false;
        }
        let stride = self.frame.strides[plane];
        let start = (y4 * stride + x4) * 4;
        reconstruct(
            &mut self.frame.planes[plane][start..],
            stride,
            &mut self.residual,
            tx_size,
            tx_type,
            self.header.lossless,
            seen,
        );
        true
    }
}

/// get_tile_offset( ) (6.4.1).
fn tile_offset(tile_num: usize, mis: usize, tile_size_log2: u32) -> usize {
    let sbs = (mis + 7) >> 3;
    let offset = ((tile_num * sbs) >> tile_size_log2) << 3;
    offset.min(mis)
}

/// get_uv_tx_size( ) (6.4.22) for 4:2:0.
pub(super) fn uv_tx_size(info: &BlockInfo) -> u8 {
    if info.mi_size < BLOCK_8X8 {
        return 0;
    }
    let uv_block = SS_SIZE_LOOKUP[usize::from(info.mi_size)][1][1];
    info.tx_size.min(MAX_TXSIZE_LOOKUP[usize::from(uv_block)])
}

/// get_qindex( ) (8.6.1).
fn qindex(header: &FrameHeader, segment_id: u8) -> i32 {
    let segmentation = &header.segmentation;
    if segmentation.feature_active(segment_id, SEG_LVL_ALT_Q) {
        let mut data = i32::from(segmentation.feature_data[usize::from(segment_id)][SEG_LVL_ALT_Q]);
        if !segmentation.abs_or_delta_update {
            data += i32::from(header.base_q_idx);
        }
        data.clamp(0, 255)
    } else {
        i32::from(header.base_q_idx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coefficient_bands_differ_between_4x4_and_larger() {
        // The tables agree up to position 12 and differ from 13 on.
        assert_eq!(COEFBAND_4X4[..13], COEFBAND_8X8PLUS[..13]);
        assert_eq!(COEFBAND_4X4[13..], [5, 5, 5]);
        assert_eq!(COEFBAND_8X8PLUS[13..16], [4, 4, 4]);
    }

    #[test]
    fn neighbours_follow_the_transform_type() {
        let infos = scan_infos();
        let at = |row, col| coefficient_index(0, row, col) as u16;
        // Default 4x4 scan: row 1, column 1 is at scan index 3; its
        // neighbours are above (0, 1) and left (1, 0).
        let default = &infos[0][usize::from(DCT_DCT)];
        assert_eq!(default.scan[3], at(1, 1));
        assert_eq!(default.neighbors[3], [at(0, 1), at(1, 0)]);
        // DCT_ADST uses the above neighbour twice, ADST_DCT the left one.
        let col = &infos[0][usize::from(DCT_ADST)];
        let c = col.scan.iter().position(|&p| p == at(1, 1)).unwrap();
        assert_eq!(col.neighbors[c], [at(0, 1); 2]);
        let row = &infos[0][usize::from(ADST_DCT)];
        let c = row.scan.iter().position(|&p| p == at(1, 1)).unwrap();
        assert_eq!(row.neighbors[c], [at(1, 0); 2]);
        // First row and first column only have one neighbour.
        assert_eq!(default.scan[2], at(0, 1));
        assert_eq!(default.neighbors[2], [at(0, 0); 2]);
        let c = default.scan.iter().position(|&p| p == at(2, 0)).unwrap();
        assert_eq!(default.neighbors[c], [at(1, 0); 2]);
    }

    #[test]
    fn pareto_interpolates_even_probabilities() {
        let table = pareto_probs();
        // Odd prob 3: row 1 of the Pareto table.
        assert_eq!(table[3], PARETO_TABLE[1]);
        // Even prob 4: the average of rows 1 and 2.
        assert_eq!(table[4][0], ((u16::from(PARETO_TABLE[1][0]) + u16::from(PARETO_TABLE[2][0])) >> 1) as u8);
    }

    #[test]
    fn tile_offsets() {
        // 1280 wide: 160 MI columns, 20 superblocks, 4 tiles.
        let offsets: Vec<usize> = (0..=4).map(|t| tile_offset(t, 160, 2)).collect();
        assert_eq!(offsets, vec![0, 40, 80, 120, 160]);
        // More tiles than superblocks give empty tiles, never past the end.
        // 9 MI columns are 2 superblocks: tiles 0 and 2 are empty.
        let offsets: Vec<usize> = (0..=4).map(|t| tile_offset(t, 9, 2)).collect();
        assert_eq!(offsets, vec![0, 0, 8, 8, 9]);
    }
}
