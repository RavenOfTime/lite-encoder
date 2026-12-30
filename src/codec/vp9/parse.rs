//! Parsing the tiles: their layout (spec 6.4, 6.4.1, 7.4.1), the partition
//! tree (6.4.2, 6.4.3, 7.4.3), the block (6.4.4), and the residual with its
//! coefficient tokens (6.4.21 to 6.4.26, 7.4.15 to 7.4.17, 9.3.2 and the counts
//! of 9.3.4), dequantised (8.6.1, 8.6.2). `mode_info` reads what is coded before
//! the residual.
//!
//! Nothing here looks at a sample. What is found out about the blocks goes into
//! a [`ModeRow`], and their coefficients into [`Coefficients`]; `reconstruct`
//! turns the two into samples, right away or much later. The parsing of the
//! next picture may depend on all of this one's (8.4), so on several threads it
//! must not have to wait for the samples.
//!
//! Tile columns are parsed on their own. What a block depends on around it is
//! either to its left or above, and a neighbour in another tile column does
//! not count (6.4.4, 6.5.2). The above contexts each have an entry for each
//! column of the picture, so that every tile column has a part of them to
//! itself. They are cleared once for a picture and not for each tile (6.4), so
//! the tiles of a column belong together, from the top one to the bottom one.
//! Only the counts are for the whole picture, and those are sums.

use std::sync::{Arc, OnceLock};

use super::bits::BoolDecoder;
use super::header::{compound_refs, CompoundRefs, CompressedHeader, FrameHeader, ReferenceMode, SEG_LVL_ALT_Q};
use super::intra::DC_PRED;
use super::mode_info::{Block, BlockInfo, BlockMvs, Neighbours};
use super::modes::{ModeMap, ModeRow};
use super::probs::{Counts, ProbContext};
use super::tables::*;
use super::transform::coefficient_index;
use crate::codec::frame_threads::BandWriter;
use crate::Error;

/// What there is to know of one position in a scan (9.3.2). Places are those of
/// `coefficient_index`.
#[derive(Clone, Copy)]
struct ScanStep {
    place: u16,
    /// `nb[ 0 ]` and `nb[ 1 ]`.
    neighbors: [u16; 2],
    band: u16,
}

/// The scans, indexed by `[tx_size][tx_type]`.
fn scans() -> &'static [[Vec<ScanStep>; 4]; 4] {
    static INFOS: OnceLock<[[Vec<ScanStep>; 4]; 4]> = OnceLock::new();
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
                let bands: &[u8] = if tx_size == 0 { &COEFBAND_4X4 } else { &COEFBAND_8X8PLUS };
                scan.iter()
                    .zip(bands)
                    .enumerate()
                    .map(|(c, (&pos, &band))| {
                        let (place, band) = (index(usize::from(pos)), u16::from(band));
                        if c == 0 {
                            return ScanStep { place, neighbors: [0, 0], band };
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
                        ScanStep { place, neighbors: pair.map(index), band }
                    })
                    .collect()
            })
        })
    })
}

/// Token probabilities for the tree nodes 2 to 9: pareto( node, prob ) of
/// 9.3.2 for every probability value.
pub(crate) fn pareto_probs() -> &'static [[u8; 8]; 256] {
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

/// The dequantised coefficients of a row of superblocks in one tile column.
#[derive(Default)]
pub struct Coefficients {
    /// For each transform block that is inside the picture and in a block that
    /// is not skipped, in decoding order: how many coefficients it has that
    /// are not 0, and their places combined with OR.
    pub blocks: Vec<[u16; 2]>,
    /// These coefficients: the place, see `coefficient_index`, and the value.
    pub values: Vec<(u16, i16)>,
}

impl Coefficients {
    pub fn clear(&mut self) {
        self.blocks.clear();
        self.values.clear();
    }
}

/// Everything about a picture that its tiles are parsed from.
pub struct ParseInputs {
    pub header: Arc<FrameHeader>,
    pub compressed: CompressedHeader,
    pub probs: ProbContext,
    /// Whether LAST_FRAME, GOLDEN_FRAME and ALTREF_FRAME have a size that this
    /// picture can predict from.
    pub usable_references: [bool; 3],
    /// The previous picture's blocks, when UsePrevFrameMvs is 1.
    pub prev_modes: Option<ModeMap>,
    /// The blocks that PrevSegmentIds comes from, or `None` when all of those
    /// are 0.
    pub prev_segments: Option<ModeMap>,
}

/// AboveNonzeroContext, AbovePartitionContext and AboveSegPredContext for the
/// columns of one tile column.
#[derive(Default)]
pub(super) struct AboveContexts {
    /// Kept at 0 past the picture's edge, so that reading it needs no check.
    nonzero: [Vec<u8>; 3],
    partition: Vec<u8>,
    pub(super) seg_pred: Vec<u8>,
}

impl AboveContexts {
    /// clear_above_context( ) for a tile column of so many superblocks.
    fn clear(&mut self, sb_cols: usize) {
        let [y, cb, cr] = &mut self.nonzero;
        for (context, len) in [(y, 16), (cb, 8), (cr, 8), (&mut self.partition, 8), (&mut self.seg_pred, 8)] {
            context.clear();
            context.resize(sb_cols * len, 0);
        }
    }
}

/// Per segment: Y DC, Y AC, UV DC and UV AC quantizer.
type Dequant = [[i32; 4]; 8];

fn dequant(header: &FrameHeader) -> Dequant {
    std::array::from_fn(|segment| {
        let qindex = qindex(header, segment as u8);
        let dc_q = |delta: i8| i32::from(DC_QLOOKUP[(qindex + i32::from(delta)).clamp(0, 255) as usize]);
        let ac_q = |delta: i8| i32::from(AC_QLOOKUP[(qindex + i32::from(delta)).clamp(0, 255) as usize]);
        [
            dc_q(header.delta_q_y_dc),
            ac_q(0),
            dc_q(header.delta_q_uv_dc),
            ac_q(header.delta_q_uv_ac),
        ]
    })
}

/// A tile column on its way from the top of a picture to the bottom.
pub struct TileColumn {
    index: usize,
    /// The positions it covers.
    start: usize,
    end: usize,
    above: AboveContexts,
    counts: Box<Counts>,
    dequant: Dequant,
    /// The picture's blocks, and what publishes those of this column.
    modes: ModeMap,
    writer: BandWriter<ModeRow>,
}

impl TileColumn {
    pub fn new(header: &FrameHeader, index: usize, modes: ModeMap, writer: BandWriter<ModeRow>) -> TileColumn {
        let (start, end) = tile_column(header, index);
        let mut above = AboveContexts::default();
        above.clear((end - start).div_ceil(8));
        TileColumn { index, start, end, above, counts: Counts::new(), dequant: dequant(header), modes, writer }
    }

    /// The end of the column: what was counted in it. Rows that were not parsed
    /// are published as blank ones.
    pub fn finish(self) -> Box<Counts> {
        self.counts
    }

    /// The part of decode_tile( ) (6.4.2) for one row of superblocks. Publishes
    /// its blocks and appends its coefficients to `coefs`.
    pub fn parse_row(
        &mut self,
        inputs: &ParseInputs,
        bd: &mut BoolDecoder,
        sb_row: usize,
        coefs: &mut Coefficients,
    ) -> Result<(), Error> {
        let header = &*inputs.header;
        let mi_rows = header.mi_rows() as usize;
        let row = sb_row * 8;
        let mut modes = self.writer.spare().unwrap_or_default();
        modes.begin(row, self.start, (mi_rows - row).min(8), self.end - self.start);
        // clear_left_context( ): the left contexts start zeroed.
        let mut parser = TileParser {
            header,
            probs: &inputs.probs,
            counts: &mut self.counts,
            tx_mode: inputs.compressed.tx_mode,
            reference_mode: inputs.compressed.reference_mode,
            compound_refs: compound_refs(header.ref_frame_sign_bias),
            usable_references: inputs.usable_references,
            prev_modes: None,
            prev_segments: None,
            mi_cols: header.mi_cols() as usize,
            mi_rows,
            mi_col_start: self.start,
            mi_col_end: self.end,
            modes,
            modes_above: self.modes.above(self.index, sb_row),
            above: &mut self.above,
            left_nonzero: [[0; 16]; 3],
            left_partition: [0; 8],
            left_seg_pred: [0; 8],
            dequant: &self.dequant,
            coefs,
            token_cache: [0; 1024],
        };
        for col in (self.start..self.end).step_by(8) {
            // The picture before may have had other tiles. But theirs end at
            // superblocks too, and everything asked of it is inside this one.
            parser.prev_modes = inputs.prev_modes.as_ref().map(|map| map.row(sb_row, col));
            parser.prev_segments = inputs.prev_segments.as_ref().map(|map| map.row(sb_row, col));
            parser.decode_partition(bd, row, col, BLOCK_64X64)?;
        }
        let mut modes = parser.modes;
        if header.segmentation.enabled && header.segmentation.update_map {
            modes.keep_segment_ids();
        }
        self.writer.publish(modes);
        // Data that has run out is an error at the end of the tile. There is
        // no point in decoding zeros until then.
        bd.exit()
    }
}

/// Parses a row of superblocks of one tile column.
pub(super) struct TileParser<'a> {
    pub(super) header: &'a FrameHeader,
    pub(super) probs: &'a ProbContext,
    pub(super) counts: &'a mut Counts,
    pub(super) tx_mode: u8,
    pub(super) reference_mode: ReferenceMode,
    pub(super) compound_refs: CompoundRefs,
    pub(super) usable_references: [bool; 3],
    /// The blocks of the previous picture around the superblock being parsed.
    pub(super) prev_modes: Option<&'a ModeRow>,
    pub(super) prev_segments: Option<&'a ModeRow>,
    pub(super) mi_cols: usize,
    pub(super) mi_rows: usize,
    pub(super) mi_col_start: usize,
    pub(super) mi_col_end: usize,
    /// This row's blocks so far, and those of the row above.
    pub(super) modes: ModeRow,
    pub(super) modes_above: Option<&'a ModeRow>,
    pub(super) above: &'a mut AboveContexts,
    left_nonzero: [[u8; 16]; 3],
    left_partition: [u8; 8],
    pub(super) left_seg_pred: [u8; 8],
    dequant: &'a Dequant,
    coefs: &'a mut Coefficients,
    token_cache: [u8; 1024],
}

impl TileParser<'_> {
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
        let above_partition = &mut self.above.partition[c - self.mi_col_start..][..num8x8];
        for (i, &value) in above_partition.iter().enumerate() {
            above |= value;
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
            self.above.partition[c - self.mi_col_start..][..num8x8].fill(above_value);
            for i in 0..num8x8 {
                self.left_partition[(r + i) & 7] = left_value;
            }
        }
        Ok(())
    }

    /// decode_block( r, c, subsize ) (6.4.4).
    fn decode_block(&mut self, bd: &mut BoolDecoder, r: usize, c: usize, subsize: u8) -> Result<(), Error> {
        let above = if r > self.modes.row {
            Some(*self.modes.block(r - 1, c))
        } else {
            self.modes_above.map(|map| *map.block(r - 1, c))
        };
        let neighbours = Neighbours {
            above,
            left: (c > self.mi_col_start).then(|| *self.modes.block(r, c - 1)),
        };
        let mut block = Block {
            mi_row: r,
            mi_col: c,
            neighbours,
            info: BlockInfo {
                mi_size: subsize,
                uv_mode: DC_PRED,
                ..BlockInfo::default()
            },
            mvs: BlockMvs::default(),
        };
        if self.header.frame_is_intra() {
            self.intra_frame_mode_info(bd, &mut block);
        } else {
            self.inter_frame_mode_info(bd, &mut block)?;
        }
        let first = self.coefs.blocks.len();
        let any_coefs = self.residual(bd, &block);
        if block.info.is_inter() && subsize >= BLOCK_8X8 && !any_coefs {
            // From here on, for the neighbours, the reconstruction and the
            // loop filter, the block counts as skipped.
            block.info.skip = true;
            self.coefs.blocks.truncate(first);
        }
        self.modes.store(r, c, block.info, block.mvs);
        Ok(())
    }

    /// residual( ) (6.4.21) without the prediction. Returns whether EobTotal is
    /// above 0.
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
            // Everything from here on is in 4x4 blocks of the plane, from the
            // left edge of the tile column and the top of the picture.
            let base_x = ((block.mi_col - self.mi_col_start) * 2) >> sub;
            let base_y = (block.mi_row * 2) >> sub;
            let max_x = ((self.mi_cols - self.mi_col_start) * 2) >> sub;
            let max_y = (self.mi_rows * 2) >> sub;
            let left_mask = 15 >> sub;
            if block.info.skip {
                self.above.nonzero[plane][base_x..base_x + num4x4w].fill(0);
                self.left_nonzero[plane][base_y & left_mask..][..num4x4h].fill(0);
                continue;
            }
            for y in (0..num4x4h).step_by(step) {
                for x in (0..num4x4w).step_by(step) {
                    let x4 = base_x + x;
                    let y4 = base_y + y;
                    let mut nonzero = false;
                    if x4 < max_x && y4 < max_y {
                        // get_scan( ) (6.4.25): intra blocks take their
                        // transform type from the prediction mode.
                        let mode = if is_inter || plane > 0 { DC_PRED } else { block.info.luma_mode(2 * y + x) };
                        let tx_type = transform_type(plane, tx_size, self.header.lossless, mode);
                        nonzero = self.tokens(bd, block, plane, x4, y4, tx_size, tx_type);
                    }
                    any_coefs |= nonzero;
                    // Positions past the picture's edges stay 0.
                    let above = &mut self.above.nonzero[plane][x4..x4 + step];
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

    /// tokens( ) (6.4.24) for one transform block, dequantised on the way.
    /// Returns `nonzero`.
    #[allow(clippy::too_many_arguments)]
    fn tokens(
        &mut self,
        decoder: &mut BoolDecoder,
        block: &Block,
        plane: usize,
        x4: usize,
        y4: usize,
        tx_size: u8,
        tx_type: u8,
    ) -> bool {
        let tx = usize::from(tx_size);
        let is_inter = usize::from(block.info.is_inter());
        let mut scan = scans()[tx][usize::from(tx_type)].iter();

        // The context of the first coefficient.
        let sub = usize::from(plane > 0);
        let step = 1usize << tx;
        let any = |context: &[u8]| context.iter().fold(0, |any, &nonzero| any | nonzero);
        let above = any(&self.above.nonzero[plane][x4..x4 + step]);
        let left = any(&self.left_nonzero[plane][y4 & (15 >> sub)..][..step]);
        let first_ctx = usize::from(above + left);

        let probs = &self.probs.coef[tx][sub][is_inter];
        let token_counts = &mut self.counts.token[tx][sub][is_inter];
        let more_counts = &mut self.counts.more_coefs[tx][sub][is_inter];
        let segment = usize::from(block.info.segment_id);
        let dc_q = self.dequant[segment][2 * sub];
        let ac_q = self.dequant[segment][2 * sub + 1];
        let dq_shift = u32::from(tx == 3);
        let pareto = pareto_probs();

        // The places of the non-zero coefficients, combined with OR: it
        // tells the inverse transform how much of the block is in use.
        let mut seen = 0usize;
        let values = &mut self.coefs.values;
        let first = values.len();
        // ENERGY_CLASS of the tokens so far, by place.
        let cache = &mut self.token_cache;
        let context = |cache: &[u8; 1024], step: &ScanStep| {
            let [a, b] = step.neighbors.map(|place| usize::from(cache[usize::from(place) & 1023]));
            (1 + a + b) >> 1
        };
        let mut bd = *decoder;
        let mut q = dc_q;
        // `step` is the position in the scan that is read next. Every block has
        // one.
        let mut step = scan.next().expect("a scan is not empty");
        let mut ctx = first_ctx;
        let mut any = false;
        'tokens: loop {
            let mut at = (usize::from(step.band), ctx);
            let more = bd.read_bool(probs[at.0][at.1][0]);
            more_counts[at.0][at.1][usize::from(more)] += 1;
            if !more {
                break;
            }
            any = true;
            // After a zero there is no check for the end of the block.
            while !bd.read_bool(probs[at.0][at.1][1]) {
                token_counts[at.0][at.1][0] += 1;
                cache[usize::from(step.place) & 1023] = 0;
                q = ac_q;
                match scan.next() {
                    Some(next) => step = next,
                    None => break 'tokens,
                }
                at = (usize::from(step.band), context(cache, step));
            }
            // The rest of the token tree (9.3.1): nodes 2 to 9 have their
            // probabilities from the Pareto table.
            let p = probs[at.0][at.1][2];
            let is_more_than_1 = bd.read_bool(p);
            token_counts[at.0][at.1][1 + usize::from(is_more_than_1)] += 1;
            let (class, coef) = if is_more_than_1 { large_token(&mut bd, &pareto[usize::from(p)]) } else { (1, 1) };
            cache[usize::from(step.place) & 1023] = class;
            let value = if bd.read_bool(128) { -coef } else { coef };
            // Dequantise (8.6.2 steps 1 and 2): 32x32 divides by 2,
            // truncating toward zero. The spec requires the result to fit
            // in 16 bits; in a damaged stream it wraps.
            let dequantised = value * q;
            values.push((step.place, (if dq_shift == 1 { dequantised / 2 } else { dequantised }) as i16));
            seen |= usize::from(step.place);
            q = ac_q;
            match scan.next() {
                Some(next) => step = next,
                None => break,
            }
            ctx = context(cache, step);
        }
        *decoder = bd;
        self.coefs.blocks.push([(values.len() - first) as u16, seen as u16]);
        any
    }
}

/// The rest of a token above ONE_TOKEN, with its extra bits (6.4.26, 8-bit).
/// `probs` are those of the nodes 2 to 9 of the token tree (9.3.1), which is
/// written out here. Returns ENERGY_CLASS of the token, and the coefficient
/// without its sign.
#[inline(always)]
fn large_token(bd: &mut BoolDecoder, probs: &[u8; 8]) -> (u8, i32) {
    const TWO_TOKEN: usize = 2;
    const DCT_VAL_CAT1: usize = 5;
    let token = if !bd.read_bool(probs[0]) {
        if !bd.read_bool(probs[1]) {
            TWO_TOKEN
        } else {
            TWO_TOKEN + 1 + usize::from(bd.read_bool(probs[2]))
        }
    } else if !bd.read_bool(probs[3]) {
        DCT_VAL_CAT1 + usize::from(bd.read_bool(probs[4]))
    } else if !bd.read_bool(probs[5]) {
        DCT_VAL_CAT1 + 2 + usize::from(bd.read_bool(probs[6]))
    } else {
        DCT_VAL_CAT1 + 4 + usize::from(bd.read_bool(probs[7]))
    };
    let [cat, num_extra, base] = EXTRA_BITS[token];
    let num_extra = usize::from(num_extra);
    let mut extra = 0;
    for &prob in &CAT_PROBS[usize::from(cat)][..num_extra] {
        extra = extra << 1 | i32::from(bd.read_bool(prob));
    }
    (ENERGY_CLASS[token], i32::from(base) + extra)
}

/// The transform type get_scan( ) (6.4.25) chooses. `mode` is the prediction
/// mode of an intra block and DC_PRED for an inter block, which gives DCT_DCT.
#[inline(always)]
pub(super) fn transform_type(plane: usize, tx_size: u8, lossless: bool, mode: u8) -> u8 {
    if plane > 0 || tx_size == 3 || lossless {
        DCT_DCT
    } else {
        MODE2TXFM_MAP[usize::from(mode)]
    }
}

/// The positions covered by the tile column at `index`: where it starts and
/// where it ends.
pub fn tile_column(header: &FrameHeader, index: usize) -> (usize, usize) {
    let offset = |index| tile_offset(index, header.mi_cols() as usize, u32::from(header.tile_cols_log2));
    (offset(index), offset(index + 1))
}

/// The rows of superblocks of the tiles in the tile row at `index`.
pub fn tile_rows(header: &FrameHeader, index: usize) -> std::ops::Range<usize> {
    let offset = |index| tile_offset(index, header.mi_rows() as usize, u32::from(header.tile_rows_log2));
    offset(index).div_ceil(8)..offset(index + 1).div_ceil(8)
}

/// get_tile_offset( ) (6.4.1).
fn tile_offset(tile_num: usize, mis: usize, tile_size_log2: u32) -> usize {
    let sbs = (mis + 7) >> 3;
    let offset = ((tile_num * sbs) >> tile_size_log2) << 3;
    offset.min(mis)
}

/// get_uv_tx_size( ) (6.4.22) for 4:2:0.
pub fn uv_tx_size(info: &BlockInfo) -> u8 {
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
        let scans = scans();
        let at = |row, col| coefficient_index(0, row, col) as u16;
        // Default 4x4 scan: row 1, column 1 is at scan index 3; its
        // neighbours are above (0, 1) and left (1, 0).
        let default = &scans[0][usize::from(DCT_DCT)];
        assert_eq!(default[3].place, at(1, 1));
        assert_eq!(default[3].neighbors, [at(0, 1), at(1, 0)]);
        // DCT_ADST uses the above neighbour twice, ADST_DCT the left one.
        let col = &scans[0][usize::from(DCT_ADST)];
        let c = col.iter().position(|step| step.place == at(1, 1)).unwrap();
        assert_eq!(col[c].neighbors, [at(0, 1); 2]);
        let row = &scans[0][usize::from(ADST_DCT)];
        let c = row.iter().position(|step| step.place == at(1, 1)).unwrap();
        assert_eq!(row[c].neighbors, [at(1, 0); 2]);
        // First row and first column only have one neighbour.
        assert_eq!(default[2].place, at(0, 1));
        assert_eq!(default[2].neighbors, [at(0, 0); 2]);
        let c = default.iter().position(|step| step.place == at(2, 0)).unwrap();
        assert_eq!(default[c].neighbors, [at(1, 0); 2]);
    }

    /// The token tree that is written out, against the one of the spec.
    #[test]
    fn large_tokens_follow_the_token_tree() {
        let probs = pareto_probs()[77];
        // Any data will do. The first bit is the marker, 0.
        let mut state = 1u32;
        let next = |_| {
            state = state.wrapping_mul(0x0019_660d).wrapping_add(0x3c6e_f35f);
            (state >> 24) as u8
        };
        let data: Vec<u8> = std::iter::once(0).chain((0..20000).map(next)).collect();
        let mut ours = BoolDecoder::new(&data).unwrap();
        let mut spec = ours;
        let mut seen = [0; 11];
        while !spec.overrun() {
            // From node 2 on, since the first two are read before.
            let mut n = 4;
            let token = loop {
                let bit = spec.read_bool(probs[(n >> 1) - 2]);
                match TOKEN_TREE[n + usize::from(bit)] {
                    next @ 1.. => n = next as usize,
                    leaf => break usize::from(leaf.unsigned_abs()),
                }
            };
            let [cat, num_extra, base] = EXTRA_BITS[token].map(usize::from);
            let extra = (0..num_extra).map(|e| i32::from(spec.read_bool(CAT_PROBS[cat][e])) << (num_extra - 1 - e));
            let coef = base as i32 + extra.sum::<i32>();
            assert_eq!(large_token(&mut ours, &probs), (ENERGY_CLASS[token], coef));
            seen[token] += 1;
        }
        assert!(seen[2..].iter().all(|&count| count > 0), "{seen:?}");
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
