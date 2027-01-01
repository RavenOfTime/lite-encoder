//! Coding units: their syntax, and the reconstruction of their samples.
//!
//! Written from ITU-T H.265 (09/2023), clauses 7.3.8.5, 7.3.8.7, 7.3.8.8
//! and 7.3.8.10 with their semantics (7.4.9.5 to 7.4.9.10), and 8.4.1,
//! 8.4.4.1 and 8.6.2 for the order of prediction and residual. What inter
//! coding units have besides is in `inter_syntax.rs`.

mod extended;

use super::intra::{predict, IntraBlock};
use super::intra_mode::{chroma_mode, in_half_columns, luma_mode, CodedMode, INTRA_DC};
use super::inter_syntax::PartMode;
use super::picture::fill_8x8;
use super::residual::{residual_coding, CodedBlock};
use super::sample::{Coefficient, Sample};
use super::scaling::{chroma_qp, Scaling};
use super::scan::{DIAGONAL, HORIZONTAL, VERTICAL};
use super::slice_data::{NearbyUnit, SliceDecoder};
use super::transform::{add_residual, Transform};
use crate::codec::h265::slice::SLICE_I;
use crate::Error;

/// The coding unit being decoded.
pub struct CodingUnit {
    /// Its top left luma sample, and its size.
    pub x: usize,
    pub y: usize,
    pub log2_size: u32,
    /// `CtDepth`.
    pub ct_depth: u8,
    /// `cu_transquant_bypass_flag`.
    pub transquant_bypass: bool,
    /// `CuPredMode` is `MODE_INTRA`.
    pub intra: bool,
    pub part_mode: PartMode,
    /// `IntraPredModeY` of its prediction blocks, and `IntraPredModeC`. The
    /// latter are all the same but in 4:4:4.
    luma_modes: [u8; 4],
    chroma_modes: [u8; 4],
    /// Whether `intra_chroma_pred_mode` is 4: the mode is that of luma.
    chroma_is_derived: [bool; 4],
    /// `MaxTrafoDepth`.
    max_trafo_depth: u32,
    /// `split_transform_flag` at depth 0 is not coded but 1:
    /// `IntraSplitFlag` or `interSplitFlag`.
    split_at_root: bool,
}

impl CodingUnit {
    pub fn size(&self) -> usize {
        1 << self.log2_size
    }
}

/// A place in the transform tree of a coding unit.
#[derive(Clone, Copy)]
struct TransformNode {
    /// The luma transform block.
    x: usize,
    y: usize,
    log2_size: u32,
    /// `trafoDepth` and `blkIdx`.
    depth: u32,
    index: usize,
    /// `cbf_cb` and `cbf_cr`, of the node above until its own are parsed.
    cbf_chroma: [bool; 2],
}

impl<S: Sample> SliceDecoder<'_, S> {
    /// `coding_unit()` (7.3.8.5).
    pub(super) fn coding_unit(
        &mut self,
        x0: usize,
        y0: usize,
        log2_size: u32,
        ct_depth: u8,
    ) -> Result<(), Error> {
        let set = self.set;
        let mut cu = CodingUnit {
            x: x0,
            y: y0,
            log2_size,
            ct_depth,
            transquant_bypass: false,
            intra: true,
            part_mode: PartMode::PART_2Nx2N,
            luma_modes: [INTRA_DC; 4],
            chroma_modes: [INTRA_DC; 4],
            chroma_is_derived: [false; 4],
            max_trafo_depth: 0,
            split_at_root: false,
        };
        let size = cu.size();
        let mut skipped = false;
        let mut pcm = false;
        if set.transquant_bypass {
            let context = &mut self.contexts.cu_transquant_bypass_flag[0];
            cu.transquant_bypass = self.cabac.decode_decision(context) != 0;
        }
        if self.header.slice_type != SLICE_I {
            skipped = self.cu_skip_flag(&cu);
            cu.intra = !skipped && self.pred_mode_is_intra();
        }
        if cu.intra {
            if log2_size == set.log2_min_cb {
                cu.part_mode = self.intra_part_mode();
            }
            pcm = cu.part_mode == PartMode::PART_2Nx2N && self.pcm_flag(log2_size);
            if pcm {
                self.pcm_sample(&cu)?;
            } else {
                self.intra_modes(&mut cu);
                let split = cu.part_mode == PartMode::PART_NxN;
                cu.split_at_root = split;
                cu.max_trafo_depth =
                    set.max_transform_hierarchy_depth_intra + u32::from(split);
                self.transform_tree(&cu)?;
            }
        } else {
            let merged = self.inter_prediction(&mut cu, skipped)?;
            if !set.constrained_intra_pred {
                self.work.reconstructed.mark(x0 - self.ctb.x, y0 - self.ctb.y, size);
            }
            // rqt_root_cbf is not coded, but 1, for a merged coding unit in
            // one piece that is not skipped.
            if !skipped && (merged || self.rqt_root_cbf()) {
                cu.split_at_root = set.max_transform_hierarchy_depth_inter == 0
                    && cu.part_mode != PartMode::PART_2Nx2N;
                cu.max_trafo_depth = set.max_transform_hierarchy_depth_inter;
                self.transform_tree(&cu)?;
            } else if self.reconstruct {
                self.work.edges.transform_block(self.pic, x0, y0, size, false);
            }
            if self.reconstruct {
                self.prediction_edges(&cu);
            }
        }
        if !cu.intra || pcm {
            // 8.4.2 takes such neighbours for INTRA_DC.
            self.remember_mode(&cu, 0, size, INTRA_DC);
        }

        let unit = NearbyUnit { ct_depth, skipped };
        self.work.units_above[x0 / 8..][..size / 8].fill(unit);
        self.work.units_left[(y0 - self.ctb.y) / 8..][..size / 8].fill(unit);
        self.last_qp_y = self.qp_y;
        let filter = &mut self.pic.filter;
        let stride = filter.block_stride;
        fill_8x8(&mut filter.qp_y, stride, x0, y0, size, self.qp_y as i8);
        if cu.transquant_bypass
            || (pcm && set.pcm.as_ref().is_some_and(|pcm| pcm.loop_filter_disabled))
        {
            fill_8x8(&mut filter.keep, stride, x0, y0, size, true);
        }
        Ok(())
    }

    /// `pcm_flag`, where it is coded.
    fn pcm_flag(&mut self, log2_size: u32) -> bool {
        self.set
            .pcm
            .as_ref()
            .is_some_and(|pcm| (pcm.log2_min..=pcm.log2_max).contains(&log2_size))
            && self.cabac.decode_terminate() != 0
    }

    /// `pcm_alignment_zero_bit` and `pcm_sample()` (7.3.8.7), stored as in
    /// equations 8-14 to 8-16. The arithmetic decoder starts anew after
    /// them (9.3.2.6).
    fn pcm_sample(&mut self, cu: &CodingUnit) -> Result<(), Error> {
        let Some(pcm) = &self.set.pcm else { return Ok(()) };
        let size = cu.size();
        let chroma = self.set.format.chroma;
        let count = |component: usize| {
            let (across, down) = chroma.shifts::<S>(component);
            (size >> across) * (size >> down)
        };
        let luma_bits = count(0) * pcm.luma_bits as usize;
        let chroma_bits = (1..chroma.count::<S>()).map(count).sum::<usize>() * pcm.chroma_bits as usize;
        let start = self.next_byte();
        let end = start + (luma_bits + chroma_bits).div_ceil(8);
        let Some(bytes) = self.data.get(start..end) else {
            return Err(Error::Decode("H.265 slice segment data ends inside pcm_sample()".into()));
        };
        if self.reconstruct {
            let mut samples = PcmSamples { bytes, bit: 0 };
            for component in 0..chroma.count::<S>() {
                let (across, down) = chroma.shifts::<S>(component);
                let bits = if component == 0 { pcm.luma_bits } else { pcm.chroma_bits };
                let window = &mut self.pic.window;
                let stride = window.strides[component];
                let at = window.at(component, cu.x >> across, cu.y >> down);
                // The parameter sets see to it that this is not below 0.
                let shift_up = window.depths[component].bits() - bits;
                let plane = &mut window.plane(component)[at..];
                for row in plane.chunks_mut(stride).take(size >> down) {
                    for sample in &mut row[..size >> across] {
                        *sample = S::from_u16(samples.next(bits) << shift_up);
                    }
                }
            }
            self.work.edges.transform_block(self.pic, cu.x, cu.y, size, false);
        }
        self.work.reconstructed.mark(cu.x - self.ctb.x, cu.y - self.ctb.y, size);
        self.restart_at(end)
    }

    /// The prediction modes of an intra coding unit.
    fn intra_modes(&mut self, cu: &mut CodingUnit) {
        let split = cu.part_mode == PartMode::PART_NxN;
        let count = if split { 4 } else { 1 };
        let pb_size = if split { cu.size() / 2 } else { cu.size() };
        let mut prev_intra_luma_pred_flag = [false; 4];
        for flag in &mut prev_intra_luma_pred_flag[..count] {
            let context = &mut self.contexts.prev_intra_luma_pred_flag[0];
            *flag = self.cabac.decode_decision(context) != 0;
        }
        for (index, &most_probable) in prev_intra_luma_pred_flag[..count].iter().enumerate() {
            let coded = if most_probable {
                // Truncated unary, up to 2.
                let past_first = self.bypass();
                CodedMode::MostProbable(u8::from(past_first) + u8::from(past_first && self.bypass()))
            } else {
                CodedMode::Remaining(self.cabac.decode_fixed_bypass(5) as u8)
            };
            let (column, row) = self.mode_place(cu, index, pb_size);
            let mode = luma_mode(coded, self.work.modes_left[row], self.work.modes_above[column]);
            cu.luma_modes[index] = mode;
            self.remember_mode(cu, index, pb_size, mode);
        }
        if !split {
            cu.luma_modes = [cu.luma_modes[0]; 4];
        }
        let chroma = self.set.format.chroma;
        let count = match chroma.count::<S>() {
            1 => return,
            _ if !S::COMMON && chroma.is_full() => count,
            _ => 1,
        };
        for index in 0..count {
            // Table 9-46: 4 is one bin, the others have two more.
            let context = &mut self.contexts.intra_chroma_pred_mode[0];
            let intra_chroma_pred_mode = if self.cabac.decode_decision(context) == 0 {
                4
            } else {
                self.cabac.decode_fixed_bypass(2) as u8
            };
            let mode = chroma_mode(intra_chroma_pred_mode, cu.luma_modes[index]);
            cu.chroma_modes[index] =
                if !S::COMMON && chroma.is_half() { in_half_columns(mode) } else { mode };
            cu.chroma_is_derived[index] = intra_chroma_pred_mode == 4;
        }
        if count == 1 {
            cu.chroma_modes = [cu.chroma_modes[0]; 4];
            cu.chroma_is_derived = [cu.chroma_is_derived[0]; 4];
        }
    }

    /// Column and row of prediction block `index` of `cu` in the
    /// coding tree block, in units of 4 luma samples.
    fn mode_place(&self, cu: &CodingUnit, index: usize, pb_size: usize) -> (usize, usize) {
        let x = cu.x - self.ctb.x + (index & 1) * pb_size;
        let y = cu.y - self.ctb.y + (index >> 1) * pb_size;
        (x / 4, y / 4)
    }

    /// Keeps the mode of a prediction block for the blocks to its right and
    /// below.
    fn remember_mode(&mut self, cu: &CodingUnit, index: usize, pb_size: usize, mode: u8) {
        let (column, row) = self.mode_place(cu, index, pb_size);
        self.work.modes_above[column..][..pb_size / 4].fill(mode);
        self.work.modes_left[row..][..pb_size / 4].fill(mode);
    }

    /// `transform_tree()` of a whole coding unit.
    fn transform_tree(&mut self, cu: &CodingUnit) -> Result<(), Error> {
        if !S::COMMON {
            return self.extended_tree(cu);
        }
        self.transform_node(
            cu,
            TransformNode {
                x: cu.x,
                y: cu.y,
                log2_size: cu.log2_size,
                depth: 0,
                index: 0,
                cbf_chroma: [true; 2],
            },
        )
    }

    /// `split_transform_flag` of a node of the transform tree.
    #[inline(always)]
    fn splits(&mut self, cu: &CodingUnit, log2_size: u32, depth: u32) -> bool {
        let set = self.set;
        let split_at_root = cu.split_at_root && depth == 0;
        if log2_size > set.log2_max_tb || split_at_root {
            true
        } else if log2_size > set.log2_min_tb && depth < cu.max_trafo_depth {
            // Sizes 4x4 and 64x64 do not get here.
            let ctx_inc = 5 - log2_size as usize;
            self.cabac.decode_decision(&mut self.contexts.split_transform_flag[ctx_inc]) != 0
        } else {
            false
        }
    }

    /// `transform_tree()` (7.3.8.8) from one node down.
    fn transform_node(&mut self, cu: &CodingUnit, mut node: TransformNode) -> Result<(), Error> {
        let log2_size = node.log2_size;
        let split = self.splits(cu, log2_size, node.depth);
        // 4x4 luma blocks share the chroma blocks of the node above.
        if log2_size > 2 {
            for cbf in &mut node.cbf_chroma {
                *cbf = *cbf && {
                    let context = &mut self.contexts.cbf_chroma[node.depth as usize];
                    self.cabac.decode_decision(context) != 0
                };
            }
        }
        if split {
            let half = 1 << (log2_size - 1);
            for index in 0..4 {
                self.transform_node(
                    cu,
                    TransformNode {
                        x: node.x + (index & 1) * half,
                        y: node.y + (index >> 1) * half,
                        log2_size: log2_size - 1,
                        depth: node.depth + 1,
                        index,
                        cbf_chroma: node.cbf_chroma,
                    },
                )?;
            }
            return Ok(());
        }
        let cbf_luma = if cu.intra || node.depth != 0 || node.cbf_chroma != [false; 2] {
            let context = &mut self.contexts.cbf_luma[usize::from(node.depth == 0)];
            self.cabac.decode_decision(context) != 0
        } else {
            true
        };
        self.transform_unit(cu, &node, cbf_luma)
    }

    /// `transform_unit()` (7.3.8.10), and the samples of its blocks.
    fn transform_unit(
        &mut self,
        cu: &CodingUnit,
        node: &TransformNode,
        cbf_luma: bool,
    ) -> Result<(), Error> {
        if cbf_luma || node.cbf_chroma != [false; 2] {
            self.delta_qp()?;
        }
        let size = 1usize << node.log2_size;
        // In NxN the transform blocks of a prediction block lie in its
        // quarter of the coding block.
        let half = cu.size() / 2;
        let quarter =
            usize::from(node.x - cu.x >= half) + 2 * usize::from(node.y - cu.y >= half);
        self.transform_block(cu, 0, node.x, node.y, node.log2_size, cu.luma_modes[quarter], cbf_luma);
        // The two 4x4 chroma blocks of four 4x4 luma blocks come with the
        // last of these.
        let chroma = if node.log2_size > 2 {
            Some((node.x / 2, node.y / 2, node.log2_size - 1))
        } else if node.index == 3 {
            Some((node.x / 8 * 4, node.y / 8 * 4, 2))
        } else {
            None
        };
        if let Some((x, y, log2_size)) = chroma {
            for component in 1..3 {
                let cbf = node.cbf_chroma[component - 1];
                self.transform_block(cu, component, x, y, log2_size, cu.chroma_modes[0], cbf);
            }
        }
        if cu.intra {
            self.work.reconstructed.mark(node.x - self.ctb.x, node.y - self.ctb.y, size);
        }
        if self.reconstruct {
            self.work.edges.transform_block(self.pic, node.x, node.y, size, cbf_luma);
        }
        Ok(())
    }

    /// One transform block of a colour component: intra prediction with
    /// `mode` where the coding unit has it, `residual_coding()` when it is
    /// coded, and the sum of both. `(x, y)` is in samples of the
    /// component.
    #[allow(clippy::too_many_arguments)]
    fn transform_block(
        &mut self,
        cu: &CodingUnit,
        component: usize,
        x: usize,
        y: usize,
        log2_size: u32,
        mode: u8,
        coded: bool,
    ) {
        let set = self.set;
        let size = 1usize << log2_size;
        let stride = self.pic.window.strides[component];
        let depth = self.pic.window.depths[component];
        // The line of the window.
        let line = self.pic.window.line(component, y);
        if cu.intra && self.reconstruct {
            let shift = usize::from(component != 0);
            let available = self.work.reconstructed.around(
                (x << shift) - self.ctb.x,
                (y << shift) - self.ctb.y,
                size << shift,
            );
            let block = IntraBlock {
                component,
                x,
                y: line,
                log2_size,
                mode,
                strong_smoothing: set.strong_intra_smoothing,
                no_boundary_filter: false,
            };
            predict(self.pic.window.plane(component), stride, &block, available, depth);
        }
        if !coded {
            return;
        }

        let luma = component == 0;
        // Log2MaxTransformSkipSize is 2 without the range extension.
        let skip = set.transform_skip && !cu.transquant_bypass && log2_size == 2 && {
            let context = &mut self.contexts.transform_skip_flag[usize::from(!luma)];
            self.cabac.decode_decision(context) != 0
        };
        let scan_idx = match mode {
            6..=14 => VERTICAL,
            22..=30 => HORIZONTAL,
            _ => DIAGONAL,
        };
        let by_mode = cu.intra && (log2_size == 2 || (log2_size == 3 && luma));
        let scaling = if cu.transquant_bypass {
            Scaling::BYPASS
        } else {
            let qp = if luma {
                // Qp′Y (equation 8-284).
                (self.qp_y + set.qp_bd_offset[0]) as u32
            } else {
                let slice_offset = if component == 1 {
                    self.header.slice_cb_qp_offset
                } else {
                    self.header.slice_cr_qp_offset
                };
                let offset = set.chroma_qp_offset[component - 1] + i32::from(slice_offset);
                chroma_qp(self.qp_y, offset, set.qp_bd_offset[1])
            };
            let matrix_id = if cu.intra { component } else { 3 + component };
            Scaling::new(set.scaling_factors.as_ref(), matrix_id, log2_size, qp, depth.bits())
        };
        let block = CodedBlock {
            log2_size,
            luma,
            scan_idx: if by_mode { scan_idx } else { DIAGONAL },
            scaling,
            hide_signs: set.sign_data_hiding && !cu.transquant_bypass,
        };
        let samples = &mut self.work.coefficients[..size * size];
        samples.fill(S::Coefficient::default());
        let extent = residual_coding(&mut self.cabac, &mut self.contexts, &block, samples);
        if !self.reconstruct {
            return;
        }
        if !cu.transquant_bypass {
            let transform = if skip {
                Transform::Skip
            } else if cu.intra && luma && log2_size == 2 {
                Transform::Dst
            } else {
                Transform::Dct
            };
            S::Coefficient::residual(transform, log2_size, samples, extent, depth.bits(), None);
        }
        add_residual(self.pic.window.plane(component), line * stride + x, stride, size, samples, depth);
    }
}

/// Reads the samples of `pcm_sample()`.
struct PcmSamples<'a> {
    bytes: &'a [u8],
    bit: usize,
}

impl PcmSamples<'_> {
    /// The next `bits` bits, at most 16.
    fn next(&mut self, bits: u32) -> u16 {
        let byte = |i: usize| u32::from(self.bytes.get(self.bit / 8 + i).copied().unwrap_or(0));
        let word = byte(0) << 16 | byte(1) << 8 | byte(2);
        let value = word >> (24 - (self.bit % 8) as u32 - bits);
        self.bit += bits as usize;
        (value & ((1 << bits) - 1)) as u16
    }
}
