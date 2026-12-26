//! The data of a slice segment, down to the coding quadtree.
//!
//! Written from ITU-T H.265 (09/2023), clauses 7.3.8.1 to 7.3.8.4 with
//! their semantics (7.4.9.1 to 7.4.9.4), 8.6.1 (the luma quantization
//! parameter), and 9.3.1 and 9.3.2 (where the context variables are set
//! up, saved and restored). Coding units are in `coding_unit.rs`.

use super::availability::{CtbNeighbours, Reconstructed};
use super::contexts::{init_type, Contexts};
use super::edges::Edges;
use super::filter_map::{CtbFilter, Sao, NEIGHBOURS};
use super::inter::Scratch;
use super::intra_mode::INTRA_DC;
use super::motion::InterSlice;
use super::reference::Format;
use super::picture::{Picture, NOT_DECODED};
use super::sample::{Sample, MAX_BIT_DEPTH};
use super::scaling::ScalingFactors;
use super::tiles::TileLayout;
use crate::codec::h264::cabac::{ArithDecoder, Context};
use crate::codec::h265::params::{Pps, Sps};
use crate::codec::h265::slice::SliceHeader;
use crate::Error;

/// What slice data decoding needs of the active parameter sets, with the
/// derived variables of 7.4.3.2.1 and 7.4.3.3.1 worked out.
pub struct Settings {
    pub tiles: TileLayout,
    pub scaling_factors: Option<ScalingFactors>,
    pub format: Format,
    /// `QpBdOffsetY` and `QpBdOffsetC`.
    pub qp_bd_offset: [i32; 2],
    /// `CtbLog2SizeY`, `MinCbLog2SizeY`, `MinTbLog2SizeY`,
    /// `MaxTbLog2SizeY` and `Log2MinCuQpDeltaSize`.
    pub log2_ctb: u32,
    pub log2_min_cb: u32,
    pub log2_min_tb: u32,
    pub log2_max_tb: u32,
    pub log2_min_cu_qp_delta_size: u32,
    pub max_transform_hierarchy_depth_inter: u32,
    pub max_transform_hierarchy_depth_intra: u32,
    pub init_qp: i32,
    /// `pps_cb_qp_offset` and `pps_cr_qp_offset`.
    pub chroma_qp_offset: [i32; 2],
    pub pcm: Option<PcmSettings>,
    pub amp: bool,
    pub transform_skip: bool,
    pub sign_data_hiding: bool,
    pub cu_qp_delta: bool,
    pub transquant_bypass: bool,
    pub constrained_intra_pred: bool,
    pub strong_intra_smoothing: bool,
    pub entropy_coding_sync: bool,
    pub loop_filter_across_tiles: bool,
}

/// The `pcm_` elements of an SPS with `pcm_enabled_flag`.
pub struct PcmSettings {
    /// `Log2MinIpcmCbSizeY` and `Log2MaxIpcmCbSizeY`.
    pub log2_min: u32,
    pub log2_max: u32,
    /// `PcmBitDepthY` and `PcmBitDepthC`.
    pub luma_bits: u32,
    pub chroma_bits: u32,
    pub loop_filter_disabled: bool,
}

impl Settings {
    pub fn new(sps: &Sps, pps: &Pps, tiles: TileLayout) -> Settings {
        let log2_ctb = sps.ctb_log2_size_y();
        let log2_min_tb = u32::from(sps.log2_min_luma_transform_block_size_minus2) + 2;
        let log2_min_pcm = u32::from(sps.log2_min_pcm_luma_coding_block_size_minus3) + 3;
        Settings {
            tiles,
            scaling_factors: ScalingFactors::of_picture(sps, pps),
            format: Format {
                width: usize::from(sps.pic_width_in_luma_samples),
                height: usize::from(sps.pic_height_in_luma_samples),
                bit_depths: sps.bit_depths(),
            },
            qp_bd_offset: sps.bit_depths().map(|bits| 6 * (bits as i32 - 8)),
            log2_ctb,
            log2_min_cb: sps.min_cb_log2_size_y(),
            log2_min_tb,
            log2_max_tb: log2_min_tb
                + u32::from(sps.log2_diff_max_min_luma_transform_block_size),
            log2_min_cu_qp_delta_size: log2_ctb - u32::from(pps.diff_cu_qp_delta_depth),
            max_transform_hierarchy_depth_inter: u32::from(sps.max_transform_hierarchy_depth_inter),
            max_transform_hierarchy_depth_intra: u32::from(sps.max_transform_hierarchy_depth_intra),
            init_qp: 26 + i32::from(pps.init_qp_minus26),
            chroma_qp_offset: [pps.pps_cb_qp_offset, pps.pps_cr_qp_offset].map(i32::from),
            pcm: (sps.pcm_enabled_flag != 0).then(|| PcmSettings {
                log2_min: log2_min_pcm,
                log2_max: log2_min_pcm
                    + u32::from(sps.log2_diff_max_min_pcm_luma_coding_block_size),
                luma_bits: u32::from(sps.pcm_sample_bit_depth_luma_minus1) + 1,
                chroma_bits: u32::from(sps.pcm_sample_bit_depth_chroma_minus1) + 1,
                loop_filter_disabled: sps.pcm_loop_filter_disabled_flag != 0,
            }),
            amp: sps.amp_enabled_flag != 0,
            transform_skip: pps.transform_skip_enabled_flag != 0,
            sign_data_hiding: pps.sign_data_hiding_enabled_flag != 0,
            cu_qp_delta: pps.cu_qp_delta_enabled_flag != 0,
            transquant_bypass: pps.transquant_bypass_enabled_flag != 0,
            constrained_intra_pred: pps.constrained_intra_pred_flag != 0,
            strong_intra_smoothing: sps.strong_intra_smoothing_enabled_flag != 0,
            entropy_coding_sync: pps.entropy_coding_sync_enabled_flag != 0,
            loop_filter_across_tiles: pps.loop_filter_across_tiles_enabled_flag != 0,
        }
    }

    /// Whether the coding tree block at `ts` in tile scan, not the first of
    /// the picture, starts a new substream: the condition for
    /// `end_of_subset_one_bit` in 7.3.8.1.
    fn starts_substream(&self, ts: usize) -> bool {
        let rs = self.tiles.ts_to_rs[ts] as usize;
        let before = self.tiles.ts_to_rs[ts - 1] as usize;
        self.tiles.tile_id[rs] != self.tiles.tile_id[before]
            || (self.entropy_coding_sync && self.starts_row(rs))
    }

    /// Whether a coding tree block is the first of its row in its tile.
    fn starts_row(&self, rs: usize) -> bool {
        let column = rs % self.tiles.width;
        self.tiles.tile_start[column] as usize == column
    }
}

/// What the contexts of `split_cu_flag` and `cu_skip_flag` (9.3.4.2.2)
/// want to know of the coding unit to the left and above.
#[derive(Clone, Copy, Default)]
pub struct NearbyUnit {
    /// `CtDepth`.
    pub ct_depth: u8,
    pub skipped: bool,
}

/// Working memory that outlasts a slice segment or a picture.
pub struct Workspace {
    /// The last coding unit decoded in each column and row of 8 luma
    /// samples; the rows are those of the coding tree block. Where a
    /// neighbour is not available this holds the default, which counts for
    /// nothing in 9.3.4.2.2, so nobody has to ask.
    pub units_above: Vec<NearbyUnit>,
    pub units_left: [NearbyUnit; 8],
    /// `candIntraPredModeB` and `candIntraPredModeA` (8.4.2) for each
    /// column and row of 4 luma samples of the coding tree block.
    pub modes_above: [u8; 16],
    pub modes_left: [u8; 16],
    pub reconstructed: Reconstructed,
    pub edges: Edges,
    pub scratch: Scratch,
    /// The coefficients of the current transform block, then its residual.
    pub coefficients: Box<[i16; 1024]>,
    /// `TableStateIdxWpp` and `TableMpsValWpp`.
    after_second_ctb: Option<Contexts>,
    /// `TableStateIdxDs` and `TableMpsValDs`, and the quantization
    /// parameter that a dependent slice segment goes on from.
    after_segment: Option<(Contexts, i32)>,
}

impl Default for Workspace {
    fn default() -> Self {
        Workspace {
            units_above: Vec::new(),
            units_left: Default::default(),
            modes_above: [INTRA_DC; 16],
            modes_left: [INTRA_DC; 16],
            reconstructed: Reconstructed::default(),
            edges: Edges::default(),
            scratch: Scratch::default(),
            coefficients: Box::new([0; 1024]),
            after_second_ctb: None,
            after_segment: None,
        }
    }
}

impl Workspace {
    pub fn begin_picture(&mut self, settings: &Settings) {
        self.units_above.clear();
        self.units_above.resize(settings.format.width.div_ceil(8), NearbyUnit::default());
        self.reconstructed.begin_picture(settings.tiles.width);
        self.edges.begin_picture(settings.format.width, settings.format.height);
        self.after_second_ctb = None;
        self.after_segment = None;
    }
}

/// A slice segment to decode.
pub struct Segment<'a, S> {
    pub header: &'a SliceHeader,
    /// `slice_segment_data()` and what follows it, without emulation
    /// prevention bytes.
    pub data: &'a [u8],
    /// `CtbAddrInTs` of its first coding tree block.
    pub start: usize,
    pub inter: &'a InterSlice<S>,
}

/// Decodes the coding units of one slice segment.
pub struct SliceDecoder<'a, S> {
    pub(super) cabac: ArithDecoder<'a>,
    pub(super) contexts: Contexts,
    pub(super) data: &'a [u8],
    pub(super) set: &'a Settings,
    pub(super) header: &'a SliceHeader,
    pub(super) inter: &'a InterSlice<S>,
    pub(super) pic: &'a mut Picture<S>,
    pub(super) work: &'a mut Workspace,
    /// Whether samples are wanted, and not only the syntax parsed.
    pub(super) reconstruct: bool,
    pub(super) ctb: CtbNeighbours,
    slice_qp_y: i32,
    /// `QpY` of the current coding unit, its prediction `qPY_PRED`, and
    /// the `QpY` of the coding unit before in decoding order.
    pub(super) qp_y: i32,
    qp_y_pred: i32,
    pub(super) last_qp_y: i32,
    /// `IsCuQpDeltaCoded`.
    is_cu_qp_delta_coded: bool,
}

fn damaged(what: &str) -> Error {
    Error::Decode(format!("H.265 slice segment data {what}"))
}

/// Decodes a slice segment into `pic`. Returns the tile scan address after
/// that of its last coding tree block.
///
/// With `reconstruct` off only the syntax is parsed, and the data has to
/// end at its trailing bits to the bit.
pub fn decode_slice_segment<S: Sample>(
    pic: &mut Picture<S>,
    work: &mut Workspace,
    set: &Settings,
    segment: &Segment<S>,
    reconstruct: bool,
) -> Result<usize, Error> {
    let header = segment.header;
    let slice_qp_y = set.init_qp + i32::from(header.slice_qp_delta);
    let mut decoder = SliceDecoder {
        cabac: ArithDecoder::new(segment.data).ok_or_else(|| damaged("is too short"))?,
        contexts: Contexts::new(init_type(header.slice_type, header.cabac_init_flag), slice_qp_y),
        data: segment.data,
        set,
        header,
        inter: segment.inter,
        pic,
        work,
        reconstruct,
        ctb: CtbNeighbours::default(),
        slice_qp_y,
        qp_y: slice_qp_y,
        qp_y_pred: slice_qp_y,
        last_qp_y: slice_qp_y,
        is_cu_qp_delta_coded: false,
    };
    decoder.slice_segment_data(segment.start)
}

impl<S: Sample> SliceDecoder<'_, S> {
    #[inline]
    pub(super) fn bypass(&mut self) -> bool {
        self.cabac.decode_bypass() != 0
    }

    /// `slice_segment_data()`.
    fn slice_segment_data(&mut self, start: usize) -> Result<usize, Error> {
        let set = self.set;
        let mut ts = start;
        loop {
            self.begin_ctb(ts, ts == start)?;
            self.coding_quadtree(self.ctb.x, self.ctb.y, set.log2_ctb, 0)?;
            self.end_ctb(ts);
            let end_of_slice_segment_flag = self.cabac.decode_terminate() != 0;
            if self.cabac.overran() {
                return Err(damaged("ends before its last coding tree unit"));
            }
            ts += 1;
            if end_of_slice_segment_flag {
                break;
            }
            if ts == set.tiles.ctb_count() {
                return Err(damaged("goes on after the last coding tree unit of the picture"));
            }
            if set.starts_substream(ts) {
                // end_of_subset_one_bit. The entry points of the header say
                // where the next substream starts as well, but it follows
                // right after this one.
                if self.cabac.decode_terminate() == 0 {
                    return Err(damaged("has no end where a substream ends"));
                }
                self.restart_at(self.next_byte())?;
            }
        }
        self.work.after_segment = Some((self.contexts.clone(), self.last_qp_y));
        if !self.reconstruct {
            self.check_trailing_bits()?;
        }
        Ok(ts)
    }

    /// The byte after the one with the last bit read. Once
    /// `decode_terminate` has given 1, that bit is the one that ends the
    /// arithmetic code word, and only bits for alignment follow (9.3.4.3.5).
    pub(super) fn next_byte(&self) -> usize {
        self.cabac.bits_read().div_ceil(8)
    }

    /// Starts the arithmetic decoder anew at a byte of the data (9.3.2.6).
    pub(super) fn restart_at(&mut self, byte: usize) -> Result<(), Error> {
        let bit = byte.saturating_mul(8);
        self.cabac = ArithDecoder::new_at_bit(self.data, bit)
            .ok_or_else(|| damaged("ends in the middle"))?;
        Ok(())
    }

    /// Whether the last bit read is `rbsp_stop_one_bit`, with nothing but
    /// zeros after it.
    fn check_trailing_bits(&self) -> Result<(), Error> {
        let last = self.cabac.bits_read() - 1;
        let stop = 0x80 >> (last % 8);
        let ends = self.data[last / 8] & (stop | (stop - 1)) == stop
            && self.data[last / 8 + 1..].iter().all(|&byte| byte == 0);
        if ends { Ok(()) } else { Err(damaged("does not end at its trailing bits")) }
    }

    /// What has to be done before a coding tree unit is parsed, and its
    /// sample adaptive offset.
    fn begin_ctb(&mut self, ts: usize, first_in_segment: bool) -> Result<(), Error> {
        let set = self.set;
        let tiles = &set.tiles;
        let rs = tiles.ts_to_rs[ts] as usize;
        self.pic.enter_row(rs / tiles.width)?;
        let slice_addr = self.header.slice_addr;
        let first_in_tile =
            ts == 0 || tiles.tile_id[tiles.ts_to_rs[ts - 1] as usize] != tiles.tile_id[rs];
        self.ctb = CtbNeighbours::new(self.pic, tiles, rs, slice_addr, set.log2_ctb);
        let ctb = self.ctb;

        // 9.3.2.1, and which quantization group is the first of a slice,
        // tile or row (8.6.1).
        let sync_row = set.entropy_coding_sync && set.starts_row(rs);
        if first_in_tile || sync_row {
            self.last_qp_y = self.slice_qp_y;
        }
        let dependent = first_in_segment && self.header.dependent_slice_segment_flag != 0;
        if first_in_tile || (sync_row && !ctb.above_right) {
            self.init_contexts();
        } else if sync_row {
            // The coding tree block above and to the right is available, so
            // the row above has got past its second one.
            if let Some(contexts) = &self.work.after_second_ctb {
                self.contexts = contexts.clone();
            }
        } else if dependent {
            let (contexts, last_qp_y) = self
                .work
                .after_segment
                .clone()
                .ok_or_else(|| damaged("depends on a slice segment that is missing"))?;
            self.contexts = contexts;
            self.last_qp_y = last_qp_y;
        }

        let columns = ctb.x / 8..((ctb.x + ctb.size).min(set.format.width)).div_ceil(8);
        if !ctb.above {
            self.work.units_above[columns].fill(NearbyUnit::default());
        }
        if !ctb.left {
            self.work.units_left = Default::default();
            self.work.modes_left = [INTRA_DC; 16];
        }
        // 8.4.2 does not look across the coding tree block's upper edge.
        self.work.modes_above = [INTRA_DC; 16];
        self.work.reconstructed.begin_ctb(&ctb);

        let (left_edge, top_edge) = self.join_neighbours(rs);
        let deblock = self.header.slice_deblocking_filter_disabled_flag == 0;
        self.work.edges.begin_ctb(&ctb, deblock, left_edge, top_edge);
        if self.header.slice_sao_luma_flag != 0 || self.header.slice_sao_chroma_flag != 0 {
            self.sample_adaptive_offset(rs);
        }
        Ok(())
    }

    fn init_contexts(&mut self) {
        let init_type = init_type(self.header.slice_type, self.header.cabac_init_flag);
        self.contexts = Contexts::new(init_type, self.slice_qp_y);
    }

    fn end_ctb(&mut self, ts: usize) {
        self.work.reconstructed.end_ctb();
        if self.set.entropy_coding_sync {
            // The storage process of 9.3.1, after the second coding tree
            // block of a row in a tile.
            let tiles = &self.set.tiles;
            let column = tiles.ts_to_rs[ts] as usize % tiles.width;
            if column == tiles.tile_start[column] as usize + 1 {
                self.work.after_second_ctb = Some(self.contexts.clone());
            }
        }
    }

    /// Enters the coding tree block into the picture, and works out which
    /// of its neighbours the loop filters may look at. Returns whether
    /// deblocking may cross its left and its top edge (8.7.2.1).
    fn join_neighbours(&mut self, rs: usize) -> (bool, bool) {
        let tiles = &self.set.tiles;
        let slice_addr = self.header.slice_addr;
        let across_slices = self.header.slice_loop_filter_across_slices_enabled_flag != 0;
        let across_tiles = self.set.loop_filter_across_tiles;
        self.pic.slice_addr[rs] = slice_addr;
        self.pic.filter.ctbs[rs] = CtbFilter {
            beta_offset: self.header.slice_beta_offset_div2 * 2,
            tc_offset: self.header.slice_tc_offset_div2 * 2,
            ..CtbFilter::default()
        };
        // Of two slices the flag of the later one counts, for deblocking
        // and for sample adaptive offset (8.7.3.2). So each pair of coding
        // tree blocks is settled when the later one is decoded.
        let (column, row) = ((rs % tiles.width) as isize, (rs / tiles.width) as isize);
        let mut readable = 0u8;
        for (bit, (dx, dy)) in NEIGHBOURS.into_iter().enumerate() {
            let (x, y) = (column + isize::from(dx), row + isize::from(dy));
            if x < 0 || y < 0 || x >= tiles.width as isize || y >= tiles.height as isize {
                continue;
            }
            let other = y as usize * tiles.width + x as usize;
            let addr = self.pic.slice_addr[other];
            if addr != NOT_DECODED
                && (addr == slice_addr || across_slices)
                && (tiles.tile_id[other] == tiles.tile_id[rs] || across_tiles)
            {
                readable |= 1 << bit;
                // The list of neighbours is the same from either end.
                self.pic.filter.ctbs[other].readable |= 0x80 >> bit;
            }
        }
        self.pic.filter.ctbs[rs].readable = readable;
        (readable & LEFT != 0, readable & ABOVE != 0)
    }

    /// `sao()` (7.3.8.3).
    fn sample_adaptive_offset(&mut self, rs: usize) {
        // The slice addresses compared in 7.3.8.3 and the tiles come down
        // to whether the neighbour is available.
        let merge_from = |ctx: &mut Context, cabac: &mut ArithDecoder, available: bool| {
            available && cabac.decode_decision(ctx) != 0
        };
        let merge_flag = &mut self.contexts.sao_merge_flag[0];
        let from = if merge_from(merge_flag, &mut self.cabac, self.ctb.left) {
            Some(rs - 1)
        } else if merge_from(merge_flag, &mut self.cabac, self.ctb.above) {
            Some(rs - self.set.tiles.width)
        } else {
            None
        };
        if let Some(from) = from {
            self.pic.filter.ctbs[rs].sao = self.pic.filter.ctbs[from].sao;
            return;
        }
        let mut sao = [Sao::Off; 3];
        if self.header.slice_sao_luma_flag != 0 {
            sao[0] = self.sao_component(0, None);
        }
        if self.header.slice_sao_chroma_flag != 0 {
            sao[1] = self.sao_component(1, None);
            sao[2] = self.sao_component(2, Some(sao[1]));
        }
        self.pic.filter.ctbs[rs].sao = sao;
    }

    /// The offsets of one colour component. Cr takes its type and edge
    /// class from Cb.
    fn sao_component(&mut self, component: usize, cb: Option<Sao>) -> Sao {
        // SaoTypeIdx 1 is a band offset and 2 an edge offset.
        let edge = match cb {
            Some(Sao::Off) => return Sao::Off,
            Some(Sao::Band { .. }) => false,
            Some(Sao::Edge { .. }) => true,
            None => {
                if self.cabac.decode_decision(&mut self.contexts.sao_type_idx[0]) == 0 {
                    return Sao::Off;
                }
                self.bypass()
            }
        };
        // log2OffsetScale is 0 without the range extension.
        const { assert!(MAX_BIT_DEPTH <= 10, "the offsets would need scaling") };
        let c_max = (1i8 << (self.pic.window.depths[component].bits() - 5)) - 1;
        let mut offsets = [0i8; 4];
        for offset in &mut offsets {
            while *offset < c_max && self.bypass() {
                *offset += 1;
            }
        }
        if edge {
            let class = match cb {
                Some(Sao::Edge { class, .. }) => class,
                _ => self.cabac.decode_fixed_bypass(2) as u8,
            };
            let [a, b, c, d] = offsets;
            Sao::Edge { class, offsets: [a, b, -c, -d] }
        } else {
            for offset in &mut offsets {
                if *offset != 0 && self.bypass() {
                    *offset = -*offset;
                }
            }
            Sao::Band { first: self.cabac.decode_fixed_bypass(5) as u8, offsets }
        }
    }

    /// `coding_quadtree()` (7.3.8.4).
    fn coding_quadtree(
        &mut self,
        x0: usize,
        y0: usize,
        log2_cb_size: u32,
        cqt_depth: u8,
    ) -> Result<(), Error> {
        let set = self.set;
        let size = 1usize << log2_cb_size;
        let split = if log2_cb_size > set.log2_min_cb {
            if x0 + size <= set.format.width && y0 + size <= set.format.height {
                let above = self.work.units_above[x0 / 8];
                let left = self.work.units_left[(y0 - self.ctb.y) / 8];
                let ctx_inc = usize::from(left.ct_depth > cqt_depth)
                    + usize::from(above.ct_depth > cqt_depth);
                self.cabac.decode_decision(&mut self.contexts.split_cu_flag[ctx_inc]) != 0
            } else {
                true
            }
        } else {
            false
        };
        // The group is one for the whole coding tree block when
        // cu_qp_delta_enabled_flag is 0.
        if log2_cb_size >= set.log2_min_cu_qp_delta_size {
            self.begin_quantization_group(x0, y0);
        }
        if !split {
            return self.coding_unit(x0, y0, log2_cb_size, cqt_depth);
        }
        let half = size / 2;
        for (x, y) in [(x0, y0), (x0 + half, y0), (x0, y0 + half), (x0 + half, y0 + half)] {
            if x < set.format.width && y < set.format.height {
                self.coding_quadtree(x, y, log2_cb_size - 1, cqt_depth + 1)?;
            }
        }
        Ok(())
    }

    /// Resets `CuQpDeltaVal`, and predicts `QpY` for the coding units of
    /// the quantization group at `(x_qg, y_qg)` (8.6.1).
    fn begin_quantization_group(&mut self, x_qg: usize, y_qg: usize) {
        self.is_cu_qp_delta_coded = false;
        // Neighbours count only within the coding tree block, where they
        // are always decoded before the group.
        let qp_at = |x: usize, y: usize| {
            i32::from(self.pic.filter.qp_y[(y / 8) * self.pic.filter.block_stride + x / 8])
        };
        let qp_y_prev = self.last_qp_y;
        let qp_y_a = if x_qg > self.ctb.x { qp_at(x_qg - 1, y_qg) } else { qp_y_prev };
        let qp_y_b = if y_qg > self.ctb.y { qp_at(x_qg, y_qg - 1) } else { qp_y_prev };
        self.qp_y_pred = (qp_y_a + qp_y_b + 1) >> 1;
        self.qp_y = self.qp_y_pred;
    }

    /// `delta_qp()` (7.3.8.14), and `QpY` with it (equation 8-283).
    pub(super) fn delta_qp(&mut self) -> Result<(), Error> {
        if !self.set.cu_qp_delta || self.is_cu_qp_delta_coded {
            return Ok(());
        }
        self.is_cu_qp_delta_coded = true;
        let mut abs = 0;
        while abs < 5 {
            let context = &mut self.contexts.cu_qp_delta_abs[usize::from(abs > 0)];
            if self.cabac.decode_decision(context) == 0 {
                break;
            }
            abs += 1;
        }
        if abs == 5 {
            abs += self.cabac.decode_exp_golomb_bypass(0) as i32;
        }
        let cu_qp_delta_val = if abs != 0 && self.bypass() { -abs } else { abs };
        // Its range is given in 7.4.9.14.
        let qp_bd_offset = self.set.qp_bd_offset[0];
        if !(-(26 + qp_bd_offset / 2)..=25 + qp_bd_offset / 2).contains(&cu_qp_delta_val) {
            return Err(Error::Decode(format!(
                "H.265 CuQpDeltaVal {cu_qp_delta_val} is out of range"
            )));
        }
        self.qp_y = (self.qp_y_pred + cu_qp_delta_val + 52 + 2 * qp_bd_offset) % (52 + qp_bd_offset) - qp_bd_offset;
        Ok(())
    }
}

/// The bits of [`CtbFilter::readable`] for the neighbours to the left and
/// above, as [`NEIGHBOURS`] lists them.
const LEFT: u8 = 1 << 3;
const ABOVE: u8 = 1 << 1;

#[cfg(test)]
mod tests {
    use super::super::noise::Noise;
    use super::super::slice_writer::{Expected, PictureWriter, Written};
    use super::*;
    use crate::codec::h265::slice::SLICE_I;

    /// Parameter sets with any mix of the tools of intra pictures.
    fn parameter_sets(noise: &mut Noise, bit_depths: [u32; 2]) -> (Sps, Pps) {
        let mut flag = || noise.between(0, 1) as u8;
        let mut pps = Pps {
            sign_data_hiding_enabled_flag: flag(),
            constrained_intra_pred_flag: flag(),
            transform_skip_enabled_flag: flag(),
            cu_qp_delta_enabled_flag: flag(),
            transquant_bypass_enabled_flag: flag(),
            entropy_coding_sync_enabled_flag: flag(),
            loop_filter_across_tiles_enabled_flag: flag(),
            tiles_enabled_flag: flag(),
            uniform_spacing_flag: 1,
            ..Pps::default()
        };
        let mut sps = Sps {
            chroma_format_idc: 1,
            bit_depth_luma_minus8: bit_depths[0] as u8 - 8,
            bit_depth_chroma_minus8: bit_depths[1] as u8 - 8,
            pcm_enabled_flag: flag(),
            pcm_loop_filter_disabled_flag: flag(),
            strong_intra_smoothing_enabled_flag: flag(),
            ..Sps::default()
        };
        let log2_ctb = noise.between(4, 6) as u8;
        let log2_min_cb = noise.between(3, i32::from(log2_ctb)) as u8;
        let log2_min_tb = noise.between(2, i32::from(log2_min_cb - 1)) as u8;
        // Transform blocks are at most as large as coding tree blocks and
        // at least a quarter of 64.
        let log2_max_tb =
            noise.between(i32::from(log2_min_tb.max(log2_ctb - 2)), i32::from(log2_ctb.min(5))) as u8;
        sps.log2_min_luma_coding_block_size_minus3 = log2_min_cb - 3;
        sps.log2_diff_max_min_luma_coding_block_size = log2_ctb - log2_min_cb;
        sps.log2_min_luma_transform_block_size_minus2 = log2_min_tb - 2;
        sps.log2_diff_max_min_luma_transform_block_size = log2_max_tb - log2_min_tb;
        sps.max_transform_hierarchy_depth_intra =
            noise.between(0, i32::from(log2_ctb - log2_min_tb)) as u8;
        let log2_min_pcm = noise.between(i32::from(log2_min_cb.min(5)), i32::from(log2_ctb.min(5))) as u8;
        sps.log2_min_pcm_luma_coding_block_size_minus3 = log2_min_pcm - 3;
        sps.log2_diff_max_min_pcm_luma_coding_block_size =
            noise.between(0, i32::from(log2_ctb.min(5) - log2_min_pcm)) as u8;
        sps.pcm_sample_bit_depth_luma_minus1 = noise.between(0, bit_depths[0] as i32 - 1) as u8;
        sps.pcm_sample_bit_depth_chroma_minus1 = noise.between(0, bit_depths[1] as i32 - 1) as u8;
        let mut side = || noise.between(1, 160 >> log2_min_cb) as u16 * (1 << log2_min_cb);
        sps.pic_width_in_luma_samples = side();
        sps.pic_height_in_luma_samples = side();
        if pps.cu_qp_delta_enabled_flag != 0 {
            pps.diff_cu_qp_delta_depth = noise.between(0, i32::from(log2_ctb - log2_min_cb)) as u8;
        }
        if pps.tiles_enabled_flag != 0 {
            let most = |ctbs: u32| ctbs.min(3) as i32 - 1;
            pps.num_tile_columns_minus1 = noise.between(0, most(sps.pic_width_in_ctbs_y())) as u8;
            pps.num_tile_rows_minus1 = noise.between(0, most(sps.pic_height_in_ctbs_y())) as u8;
        }
        // From `-QpBdOffsetY` on (7.4.3.3.1).
        pps.init_qp_minus26 = noise.between(-26 - 6 * (bit_depths[0] as i32 - 8), 25) as i8;
        (sps, pps)
    }

    /// Cuts the picture up into slices and slice segments, within the
    /// limits of 7.4.7.1, and writes them.
    fn write_picture(noise: &mut Noise, set: &Settings) -> (Vec<Written>, Expected) {
        let count = set.tiles.ctb_count();
        let new_tile = |ts: usize| {
            let tile = |ts: usize| set.tiles.tile_id[set.tiles.ts_to_rs[ts] as usize];
            ts == 0 || ts == count || tile(ts) != tile(ts - 1)
        };
        let new_row = |ts: usize| {
            new_tile(ts) || (set.entropy_coding_sync && set.starts_row(set.tiles.ts_to_rs[ts] as usize))
        };
        // Either all tiles belong to one slice, or every slice to one tile.
        let one_slice = noise.between(0, 2) == 0;
        let cut_one_in = [1, 3, 10, 100][noise.between(0, 3) as usize];
        let mut headers = Vec::new();
        let mut start = 0;
        let mut header = SliceHeader::default();
        // Whether the slice started inside a row, which it must not leave.
        let mut slice_starts_inside = false;
        while start < count {
            let next_after = |is_limit: &dyn Fn(usize) -> bool| (start + 1..=count).find(|&ts| is_limit(ts)).unwrap();
            let mut limit = next_after(if new_row(start) { &new_tile } else { &new_row });
            if one_slice && new_tile(start) && noise.between(0, 1) == 0 {
                // Whole tiles.
                limit = count;
            }
            let end = (start + 1..limit).find(|_| noise.between(1, cut_one_in) == 1).unwrap_or(limit);
            let end = if one_slice && end > next_after(&new_tile) {
                (end..=count).find(|&ts| new_tile(ts)).unwrap()
            } else {
                end
            };
            let dependent = start > 0
                && (one_slice
                    || !(new_tile(start) || (slice_starts_inside && new_row(start)))
                        && noise.between(0, 1) == 0);
            if dependent {
                header.dependent_slice_segment_flag = 1;
            } else {
                let mut flag = || noise.between(0, 1) as u8;
                header = SliceHeader {
                    slice_type: SLICE_I,
                    slice_addr: set.tiles.ts_to_rs[start],
                    slice_sao_luma_flag: flag(),
                    slice_sao_chroma_flag: flag(),
                    slice_deblocking_filter_disabled_flag: flag(),
                    slice_loop_filter_across_slices_enabled_flag: flag(),
                    slice_beta_offset_div2: noise.between(-6, 6) as i8,
                    slice_tc_offset_div2: noise.between(-6, 6) as i8,
                    slice_qp_delta: (noise.between(-6 * (set.format.bit_depths[0] as i32 - 8), 51) - set.init_qp) as _,
                    ..SliceHeader::default()
                };
                slice_starts_inside = !new_row(start);
            }
            headers.push((header.clone(), start, end));
            start = end;
        }
        let mut writer = PictureWriter::new(noise, set);
        let written =
            headers.into_iter().map(|(header, start, end)| writer.slice_segment(header, start, end)).collect();
        (written, writer.expected)
    }

    /// The `bS` that 8.7.2 gives the edges of an intra picture, and the
    /// neighbours that 8.7.3.2 lets edge offset read.
    fn expected_filtering(
        set: &Settings,
        segments: &[Written],
        expected: &Expected,
    ) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let tiles = &set.tiles;
        let ctb_at = |x: usize, y: usize| (y >> set.log2_ctb) * tiles.width + (x >> set.log2_ctb);
        // The flag of the slice each coding tree block is in.
        let mut across = vec![false; tiles.ctb_count()];
        for segment in segments {
            for ts in segment.start..segment.end {
                across[tiles.ts_to_rs[ts] as usize] =
                    segment.header.slice_loop_filter_across_slices_enabled_flag != 0;
            }
        }
        let crosses = |from: usize, to: usize| {
            let later = if tiles.rs_to_ts[from] > tiles.rs_to_ts[to] { from } else { to };
            (expected.slice_addr[from] == expected.slice_addr[to] || across[later])
                && (tiles.tile_id[from] == tiles.tile_id[to] || set.loop_filter_across_tiles)
        };
        let (width, height) = (set.format.width, set.format.height);
        let mut vertical = vec![0; width / 8 * (height / 4)];
        let mut horizontal = vec![0; width / 4 * (height / 8)];
        for &(x, y, size, segment) in &expected.blocks {
            if segments[segment].header.slice_deblocking_filter_disabled_flag != 0 {
                continue;
            }
            let here = ctb_at(x, y);
            for i in 0..size / 4 {
                if x > 0 && x % 8 == 0 && crosses(ctb_at(x - 1, y), here) {
                    vertical[(y / 4 + i) * (width / 8) + x / 8] = 2;
                }
                if y > 0 && y % 8 == 0 && crosses(ctb_at(x, y - 1), here) {
                    horizontal[y / 8 * (width / 4) + x / 4 + i] = 2;
                }
            }
        }
        let readable = (0..tiles.ctb_count()).map(|rs| {
            let (x, y) = ((rs % tiles.width) as i32, (rs / tiles.width) as i32);
            NEIGHBOURS.iter().enumerate().fold(0, |bits, (bit, &(h, v))| {
                let (x, y) = (x + i32::from(h), y + i32::from(v));
                let inside = (0..tiles.width as i32).contains(&x) && (0..tiles.height as i32).contains(&y);
                let may = inside && crosses(rs, y as usize * tiles.width + x as usize);
                bits | u8::from(may) << bit
            })
        });
        (vertical, horizontal, readable.collect())
    }

    /// Pictures with every tool of intra slices, cut up in every way,
    /// through the parser. Everything it notes has to be right, and each
    /// segment has to end where it was written to end.
    #[test]
    fn written_pictures_are_understood() {
        written_pictures::<u8>([8, 8], 300);
        for bit_depths in [[10, 10], [9, 10], [10, 8]] {
            written_pictures::<u16>(bit_depths, 100);
        }
    }

    fn written_pictures<S: Sample>(bit_depths: [u32; 2], rounds: usize) {
        let mut noise = Noise::new(21);
        let mut work = Workspace::default();
        let mut pic = Picture::<S>::default();
        let inter = InterSlice::default();
        for round in 0..rounds {
            let (sps, pps) = parameter_sets(&mut noise, bit_depths);
            let set = Settings::new(&sps, &pps, TileLayout::new(&sps, &pps).unwrap());
            let (segments, expected) = write_picture(&mut noise, &set);
            for reconstruct in [true, false] {
                pic.begin_whole(&sps, &pps, 0);
                work.begin_picture(&set);
                for (i, written) in segments.iter().enumerate() {
                    let segment = Segment {
                        header: &written.header,
                        data: &written.data,
                        start: written.start,
                        inter: &inter,
                    };
                    let end = decode_slice_segment(&mut pic, &mut work, &set, &segment, reconstruct)
                        .unwrap_or_else(|error| panic!("round {round}, segment {i}: {error}"));
                    assert_eq!(end, written.end, "round {round}, segment {i}");
                }
                let filter = &pic.filter;
                assert_eq!(filter.qp_y, expected.qp_y, "round {round}");
                assert_eq!(filter.keep, expected.keep, "round {round}");
                assert_eq!(pic.slice_addr, expected.slice_addr, "round {round}");
                let sao: Vec<_> = filter.ctbs.iter().map(|ctb| ctb.sao).collect();
                assert_eq!(sao, expected.sao, "round {round}");
                for segment in &segments {
                    for ts in segment.start..segment.end {
                        let ctb = &filter.ctbs[set.tiles.ts_to_rs[ts] as usize];
                        assert_eq!(ctb.beta_offset, 2 * segment.header.slice_beta_offset_div2);
                        assert_eq!(ctb.tc_offset, 2 * segment.header.slice_tc_offset_div2);
                    }
                }
                if !reconstruct {
                    continue;
                }
                let (vertical, horizontal, readable) = expected_filtering(&set, &segments, &expected);
                assert_eq!(filter.vertical, vertical, "round {round}");
                assert_eq!(filter.horizontal, horizontal, "round {round}");
                let found: Vec<_> = filter.ctbs.iter().map(|ctb| ctb.readable).collect();
                assert_eq!(found, readable, "round {round}");
                for &(component, x, y, value) in &expected.pcm {
                    let at = pic.window.at(component, x, y);
                    let found = pic.window.plane(component)[at];
                    assert_eq!(found.to_u16(), value, "round {round}, {component}: {x}, {y}");
                }
            }
        }
    }

    /// The chroma quantization parameters come from the sum of the picture's
    /// and the slice's offsets (8.6.1): the same data gives the same samples
    /// however the sum is made up, and others when it is another.
    #[test]
    fn chroma_offsets_of_picture_and_slice_add_up() {
        let mut noise = Noise::new(24);
        let mut work = Workspace::default();
        let inter = InterSlice::default();
        let mut changed = [false; 2];
        for round in 0..30 {
            let (sps, mut pps) = parameter_sets(&mut noise, [8, 8]);
            let set = Settings::new(&sps, &pps, TileLayout::new(&sps, &pps).unwrap());
            let (segments, _) = write_picture(&mut noise, &set);
            let mut decode = |of_picture: [i8; 2], of_slice: [i8; 2]| {
                [pps.pps_cb_qp_offset, pps.pps_cr_qp_offset] = of_picture;
                let set = Settings::new(&sps, &pps, TileLayout::new(&sps, &pps).unwrap());
                let mut pic = Picture::<u8>::default();
                pic.begin_whole(&sps, &pps, 0);
                work.begin_picture(&set);
                for written in &segments {
                    let mut header = written.header.clone();
                    [header.slice_cb_qp_offset, header.slice_cr_qp_offset] = of_slice;
                    let (data, start) = (&written.data[..], written.start);
                    let segment = Segment { header: &header, data, start, inter: &inter };
                    decode_slice_segment(&mut pic, &mut work, &set, &segment, true).unwrap();
                }
                [0, 1, 2].map(|i| pic.window.plane(i).to_vec())
            };
            let whole = decode([5, -7], [0, 0]);
            assert!(whole == decode([2, 1], [3, -8]), "round {round}");
            assert!(whole == decode([0, 0], [5, -7]), "round {round}");
            let without = decode([0, 0], [0, 0]);
            assert!(whole[0] == without[0], "round {round}");
            for i in 0..2 {
                changed[i] |= whole[i + 1] != without[i + 1];
            }
        }
        assert_eq!(changed, [true; 2]);
    }

    /// Slice data that is cut short is an error, wherever the cut is.
    #[test]
    fn data_that_ends_early_is_an_error() {
        let mut noise = Noise::new(22);
        let mut work = Workspace::default();
        let mut pic = Picture::<u8>::default();
        let inter = InterSlice::default();
        for _ in 0..60 {
            let (sps, pps) = parameter_sets(&mut noise, [8, 8]);
            let set = Settings::new(&sps, &pps, TileLayout::new(&sps, &pps).unwrap());
            let (segments, _) = write_picture(&mut noise, &set);
            let written = &segments[0];
            for cut in [1, 2, written.data.len() / 2] {
                pic.begin_whole(&sps, &pps, 0);
                work.begin_picture(&set);
                let data = &written.data[..written.data.len().saturating_sub(cut)];
                let segment = Segment { header: &written.header, data, start: 0, inter: &inter };
                let result = decode_slice_segment(&mut pic, &mut work, &set, &segment, false);
                assert!(result.is_err(), "{cut} bytes missing of {}", written.data.len());
            }
        }
    }

    /// A dependent slice segment goes on from the one before, so it cannot
    /// come first.
    #[test]
    fn a_dependent_segment_needs_the_one_before() {
        let mut noise = Noise::new(23);
        let mut work = Workspace::default();
        let mut pic = Picture::<u8>::default();
        let inter = InterSlice::default();
        let mut tried = 0;
        while tried < 10 {
            let (sps, pps) = parameter_sets(&mut noise, [8, 8]);
            let set = Settings::new(&sps, &pps, TileLayout::new(&sps, &pps).unwrap());
            let (segments, _) = write_picture(&mut noise, &set);
            let inside_row = |written: &&Written| {
                written.header.dependent_slice_segment_flag != 0
                    && !set.starts_substream(written.start)
            };
            let Some(written) = segments.iter().find(inside_row) else { continue };
            tried += 1;
            pic.begin_whole(&sps, &pps, 0);
            work.begin_picture(&set);
            let segment = Segment {
                header: &written.header,
                data: &written.data,
                start: written.start,
                inter: &inter,
            };
            let result = decode_slice_segment(&mut pic, &mut work, &set, &segment, false);
            assert!(result.is_err());
        }
    }
}
