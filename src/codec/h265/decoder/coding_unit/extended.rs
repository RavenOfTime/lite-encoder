//! Transform trees of pictures with other chroma than 4:2:0, and with the tools
//! of the range extension.
//!
//! It is the same syntax (7.3.8.8, 7.3.8.10 to 7.3.8.12, 7.3.8.15) as for other
//! pictures, but with everything in it. The short version is in the module
//! above, so that nothing here is in the way of the pictures that are nearly
//! all there are.

use super::super::modification::{accumulate, add_luma};
use super::super::intra::{predict_shaped, Shape};
use super::super::residual::{extended_residual_coding, Extension};
use super::super::sample::Coefficient;
use super::super::scaling::full_chroma_qp;
use super::*;

/// A place in the transform tree of a coding unit.
#[derive(Clone, Copy)]
struct Node {
    /// The luma transform block.
    x: usize,
    y: usize,
    log2_size: u32,
    /// `trafoDepth` and `blkIdx`.
    depth: u32,
    index: usize,
    /// `cbf_cb` and `cbf_cr`, of the node above until its own are parsed. In
    /// 4:2:2 the second of each pair is for the lower of the two blocks.
    cbf_chroma: [[bool; 2]; 2],
}

/// One transform block of a colour component.
struct Block {
    component: usize,
    /// In samples of the component.
    x: usize,
    y: usize,
    log2_size: u32,
    /// `predModeIntra`.
    mode: u8,
    /// Whether there is a `residual_coding()`.
    coded: bool,
    /// `ResScaleVal`.
    scale: i32,
}

impl<S: Sample> SliceDecoder<'_, S> {
    /// `transform_tree()` of a whole coding unit.
    pub(super) fn extended_tree(&mut self, cu: &CodingUnit) -> Result<(), Error> {
        let has_chroma = self.set.format.chroma.count::<S>() > 1;
        let root = Node {
            x: cu.x,
            y: cu.y,
            log2_size: cu.log2_size,
            depth: 0,
            index: 0,
            cbf_chroma: [[has_chroma, false]; 2],
        };
        self.extended_node(cu, root)
    }

    /// `transform_tree()` (7.3.8.8) from one node down.
    fn extended_node(&mut self, cu: &CodingUnit, mut node: Node) -> Result<(), Error> {
        let Node { log2_size, depth, .. } = node;
        let chroma = self.set.format.chroma;
        let split = self.splits(cu, log2_size, depth);
        if log2_size > 2 || chroma.is_full() {
            let two = chroma.is_half() && (!split || log2_size == 3);
            let context = &mut self.contexts.cbf_chroma[depth as usize];
            for cbf in &mut node.cbf_chroma {
                if cbf[0] {
                    cbf[0] = self.cabac.decode_decision(context) != 0;
                    cbf[1] = two && self.cabac.decode_decision(context) != 0;
                }
            }
        }
        if split {
            let half = 1 << (log2_size - 1);
            for index in 0..4 {
                let (x, y) = (node.x + (index & 1) * half, node.y + (index >> 1) * half);
                self.extended_node(cu, Node { x, y, log2_size: log2_size - 1, depth: depth + 1, index, ..node })?;
            }
            return Ok(());
        }
        let any_chroma = node.cbf_chroma != [[false; 2]; 2];
        let cbf_luma = !(cu.intra || depth != 0 || any_chroma) || {
            let context = &mut self.contexts.cbf_luma[usize::from(depth == 0)];
            self.cabac.decode_decision(context) != 0
        };
        if cbf_luma || any_chroma {
            self.delta_qp()?;
            if any_chroma && !cu.transquant_bypass {
                self.chroma_qp_offset();
            }
        }
        self.extended_unit(cu, &node, cbf_luma);
        Ok(())
    }

    /// The blocks of a `transform_unit()` (7.3.8.10).
    fn extended_unit(&mut self, cu: &CodingUnit, node: &Node, cbf_luma: bool) {
        let Node { x, y, log2_size, index, .. } = *node;
        let chroma = self.set.format.chroma;
        let size = 1usize << log2_size;
        let half = cu.size() / 2;
        let quarter = usize::from(x - cu.x >= half) + 2 * usize::from(y - cu.y >= half);
        self.extended_block(
            cu,
            &Block { component: 0, x, y, log2_size, mode: cu.luma_modes[quarter], coded: cbf_luma, scale: 0 },
        );
        // Before the chroma blocks, as the lower one of two in 4:2:2 is
        // predicted from the upper one.
        if cu.intra {
            self.work.reconstructed.mark(x - self.ctb.x, y - self.ctb.y, size);
        }
        if self.reconstruct {
            self.work.edges.transform_block(self.pic, x, y, size, cbf_luma);
        }
        let place = if chroma.count::<S>() == 1 {
            None
        } else if chroma.is_full() {
            Some((x, y, log2_size))
        } else {
            let (across, down) = chroma.shifts::<S>(1);
            match (log2_size, index) {
                // The chroma blocks of four 4x4 luma blocks come with the last
                // of these.
                (2, 3) => Some(((x / 8 * 8) >> across, (y / 8 * 8) >> down, 2)),
                (2, _) => None,
                _ => Some((x >> across, y >> down, log2_size - 1)),
            }
        };
        let Some((x, y, log2_size)) = place else {
            return;
        };
        let has_scale =
            self.set.tools.cross_component && cbf_luma && (!cu.intra || cu.chroma_is_derived[quarter]);
        for component in 1..3 {
            let scale = if has_scale { self.cross_comp_pred(component - 1) } else { 0 };
            for lower in 0..=usize::from(chroma.is_half()) {
                let y = y + (lower << log2_size);
                let coded = node.cbf_chroma[component - 1][lower];
                let mode = cu.chroma_modes[quarter];
                self.extended_block(cu, &Block { component, x, y, log2_size, mode, coded, scale });
            }
        }
    }

    /// `cross_comp_pred()` (7.3.8.12) for Cb or Cr: `ResScaleVal`.
    fn cross_comp_pred(&mut self, c: usize) -> i32 {
        let contexts = &mut self.extended.contexts;
        let mut log2_res_scale_abs_plus1 = 0;
        while log2_res_scale_abs_plus1 < 4 {
            let context = &mut contexts.log2_res_scale_abs_plus1[4 * c + log2_res_scale_abs_plus1];
            if self.cabac.decode_decision(context) == 0 {
                break;
            }
            log2_res_scale_abs_plus1 += 1;
        }
        if log2_res_scale_abs_plus1 == 0 {
            return 0;
        }
        let size = 1 << (log2_res_scale_abs_plus1 - 1);
        if self.cabac.decode_decision(&mut contexts.res_scale_sign_flag[c]) != 0 { -size } else { size }
    }

    /// `chroma_qp_offset()` (7.3.8.15).
    fn chroma_qp_offset(&mut self) {
        let list = &self.set.tools.chroma_qp_offsets;
        if self.header.cu_chroma_qp_offset_enabled_flag == 0 || self.is_cu_chroma_qp_offset_coded {
            return;
        }
        self.is_cu_chroma_qp_offset_coded = true;
        let contexts = &mut self.extended.contexts;
        self.cu_chroma_qp_offset = [0; 2];
        if self.cabac.decode_decision(&mut contexts.cu_chroma_qp_offset_flag[0]) != 0 {
            let mut index = 0;
            while index + 1 < list.len()
                && self.cabac.decode_decision(&mut contexts.cu_chroma_qp_offset_idx[0]) != 0
            {
                index += 1;
            }
            self.cu_chroma_qp_offset = list.get(index).copied().unwrap_or_default();
        }
    }

    /// One transform block: intra prediction where the coding unit has it, and
    /// the residual.
    fn extended_block(&mut self, cu: &CodingUnit, block: &Block) {
        let set = self.set;
        let tools = &set.tools;
        let Block { component, x, y, log2_size, mode, coded, scale } = *block;
        let luma = component == 0;
        let size = 1usize << log2_size;
        let stride = self.pic.window.strides[component];
        let depth = self.pic.window.depths[component];
        let line = self.pic.window.line(component, y);
        if cu.intra && self.reconstruct {
            let (across, down) = set.format.chroma.shifts::<S>(component);
            let available = self.work.reconstructed.beside(
                (x << across) - self.ctb.x,
                (y << down) - self.ctb.y,
                size << across,
                size << down,
            );
            let shape = Shape {
                left_run: 4 >> down,
                above_run: 4 >> across,
                smoothed: !tools.no_smoothing && (luma || set.format.chroma.is_full()),
            };
            let block = IntraBlock {
                component,
                x,
                y: line,
                log2_size,
                mode,
                strong_smoothing: set.strong_intra_smoothing,
                no_boundary_filter: tools.implicit_rdpcm && cu.transquant_bypass,
            };
            predict_shaped(self.pic.window.plane(component), stride, &block, shape, available, depth);
        }
        if !coded && scale == 0 {
            return;
        }

        let samples = &mut self.work.coefficients[..size * size];
        samples.fill(Default::default());
        let c = usize::from(!luma);
        if coded {
            let skip = set.transform_skip
                && !cu.transquant_bypass
                && log2_size <= tools.log2_max_skip
                && self.cabac.decode_decision(&mut self.contexts.transform_skip_flag[c]) != 0;
            let no_transform = skip || cu.transquant_bypass;
            // Whether samples are coded as differences, and downwards.
            let mut differences = None;
            if no_transform && cu.intra {
                if tools.implicit_rdpcm && (mode == 10 || mode == 26) {
                    differences = Some(mode == 26);
                }
            } else if no_transform && tools.explicit_rdpcm {
                let contexts = &mut self.extended.contexts;
                if self.cabac.decode_decision(&mut contexts.explicit_rdpcm_flag[c]) != 0 {
                    let down = self.cabac.decode_decision(&mut contexts.explicit_rdpcm_dir_flag[c]);
                    differences = Some(down != 0);
                }
            }

            let scan_idx = match mode {
                6..=14 => VERTICAL,
                22..=30 => HORIZONTAL,
                _ => DIAGONAL,
            };
            let by_mode =
                cu.intra && (log2_size == 2 || (log2_size == 3 && (luma || set.format.chroma.is_full())));
            let range = tools.ranges.map(|ranges| ranges[c]);
            let scaling = if cu.transquant_bypass {
                Scaling::BYPASS
            } else {
                let qp = if luma {
                    (self.qp_y + set.qp_bd_offset[0]) as u32
                } else {
                    let slice_offset = if component == 1 {
                        self.header.slice_cb_qp_offset
                    } else {
                        self.header.slice_cr_qp_offset
                    };
                    let offset = set.chroma_qp_offset[component - 1]
                        + i32::from(slice_offset)
                        + self.cu_chroma_qp_offset[component - 1];
                    let is_quarter = !set.format.chroma.is_full() && !set.format.chroma.is_half();
                    let qp = if is_quarter { chroma_qp } else { full_chroma_qp };
                    qp(self.qp_y, offset, set.qp_bd_offset[1])
                };
                let matrix_id = if cu.intra { component } else { 3 + component };
                // The lists do not count for a larger block without a
                // transform.
                let factors = set.scaling_factors.as_ref().filter(|_| !skip || log2_size == 2);
                Scaling::with_range(factors, matrix_id, log2_size, qp, depth.bits(), range.unwrap_or(15))
            };
            let coded_block = CodedBlock {
                log2_size,
                luma,
                scan_idx: if by_mode { scan_idx } else { DIAGONAL },
                scaling,
                hide_signs: set.sign_data_hiding && !cu.transquant_bypass && differences.is_none(),
            };
            let extension = Extension {
                state: &mut self.extended,
                one_context: tools.skip_context && no_transform,
                statistics: tools.persistent_rice.then_some(2 * usize::from(luma) + usize::from(no_transform)),
                align: tools.align_bypass,
                range,
            };
            let extent = extended_residual_coding(
                &mut self.cabac,
                &mut self.contexts,
                &coded_block,
                extension,
                samples,
            );
            if self.reconstruct {
                if !cu.transquant_bypass {
                    let transform = if skip {
                        Transform::Skip
                    } else if cu.intra && luma && log2_size == 2 {
                        Transform::Dst
                    } else {
                        Transform::Dct
                    };
                    S::Coefficient::residual(transform, log2_size, samples, extent, depth.bits(), range);
                }
                if tools.rotation && no_transform && cu.intra && log2_size == 2 {
                    samples.reverse();
                }
                if let Some(down) = differences {
                    accumulate(samples, size, down);
                }
            }
        }
        if !self.reconstruct {
            return;
        }
        if luma && tools.cross_component {
            self.work.luma_residual[..size * size].copy_from_slice(samples);
        }
        if scale != 0 {
            add_luma(samples, &self.work.luma_residual[..], scale, set.format.bit_depths);
        }
        add_residual(self.pic.window.plane(component), line * stride + x, stride, size, samples, depth);
    }
}
