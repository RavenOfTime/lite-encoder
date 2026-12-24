//! Prediction from other frames (7.11.3): where a block's samples come from
//! (7.11.3.3), overlapped motion compensation (7.11.3.9, 7.11.3.10), and
//! which of the ways to combine two predictions a block uses (7.11.3.1). The
//! filters between samples are in [`super::filters`], the masks in
//! [`super::masks`], the warps in [`super::warp`].

use std::sync::Arc;

use super::filters::{predict_scaled, predict_unscaled, Buffers, Rounding};
use super::frame::{BlockInfo, Plane};
use super::header::{relative_dist, FrameHeader, FrameSize, WarpType, INTRA_FRAME, LAST_FRAME};
use super::inter_info::{Compound, InterIntra, MotionMode};
use super::inter_tables::*;
use super::masks::{self, Blend};
use super::motion_field::MotionField;
use super::mvpred::Mv;
use super::sequence::SequenceHeader;
use super::tables::*;
use super::tile::{Block, TileDecoder};
use super::warp::{self, Warp};
use super::Picture;

/// `REF_SCALE_SHIFT` (3): the scale of a reference as large as the frame.
const REF_SCALE_SHIFT: u32 = 14;
/// The widest and highest block.
pub const MAX_BLOCK: usize = 128;
/// Above 8 bits a prediction that is to be combined with another one is kept
/// this much lower, so that it fits in 16 bits.
pub const BIAS: i32 = 8192;

/// A frame that the current one predicts from.
pub struct Reference {
    pub picture: Arc<Picture>,
    /// `xScale` and `yScale`, `None` for a frame of the same size.
    scale: Option<[i64; 2]>,
}

/// What an inter frame takes from other frames. The arrays go by reference
/// frame name.
#[derive(Default)]
pub struct References {
    frames: [Option<Reference>; 8],
    /// `gm_params` of the references with a global warp that can be used:
    /// `globalValid` of 7.11.3.1.
    global_warps: [Option<Warp>; 8],
    /// `get_relative_dist( OrderHints[ ref ], OrderHint )`.
    pub distances: [i32; 8],
    pub motion_field: MotionField,
    /// `PrevSegmentIds`, empty when they are all 0.
    pub segment_ids: Vec<u8>,
}

impl References {
    /// Sets up the references of a frame, `pictures` being those of the
    /// names from `LAST_FRAME` on.
    pub fn set_up(
        &mut self,
        seq: &SequenceHeader,
        header: &FrameHeader,
        pictures: Vec<Arc<Picture>>,
    ) {
        self.distances = header
            .order_hints
            .map(|hint| relative_dist(seq.order_hint_bits, hint, header.order_hint));
        self.frames = Default::default();
        self.global_warps = [None; 8];
        for (i, picture) in pictures.into_iter().enumerate() {
            let name = LAST_FRAME + i;
            let scale = scale_of(&header.size, &picture.header.size);
            let (kind, params) = header.global_motion[name];
            if kind > WarpType::Translation && scale.is_none() && !header.force_integer_mv {
                self.global_warps[name] = Warp::new(params);
            }
            self.frames[name] = Some(Reference { picture, scale });
        }
        if header.use_ref_frame_mvs {
            let pictures = self.frames.each_ref().map(|r| r.as_ref().map(|r| &*r.picture));
            self.motion_field.estimate(header, seq.order_hint_bits, &pictures);
        }
    }

    /// Lets go of the pictures, so that their memory can be used again.
    pub fn release(&mut self) -> [Option<Arc<Picture>>; 8] {
        std::mem::take(&mut self.frames).map(|reference| Some(reference?.picture))
    }

    /// `is_scaled()` (5.11.27).
    pub fn is_scaled(&self, reference: usize) -> bool {
        self.frames[reference].as_ref().is_some_and(|r| r.scale.is_some())
    }
}

/// `xScale` and `yScale` (7.11.3.3), if they change anything.
fn scale_of(frame: &FrameSize, reference: &FrameSize) -> Option<[i64; 2]> {
    let scale = |reference: u32, frame: u32| {
        ((i64::from(reference) << REF_SCALE_SHIFT) + i64::from(frame / 2)) / i64::from(frame)
    };
    let scales = [
        scale(reference.upscaled_width, frame.width),
        scale(reference.height, frame.height),
    ];
    (scales != [1 << REF_SCALE_SHIFT; 2]).then_some(scales)
}

/// The samples of one plane of a reference.
#[derive(Clone, Copy)]
pub struct Source<'a> {
    pub plane: &'a Plane,
    /// The subsampling shifts of the plane.
    pub sub: (usize, usize),
}

impl Source<'_> {
    /// The `w` by `h` samples at (`x`, `y`) with their stride: in place
    /// where they all exist, and otherwise a copy in `edge` with every
    /// coordinate clamped to the picture (`lastX`, `lastY`).
    #[inline]
    pub fn area<'b>(
        &'b self,
        x: i32,
        y: i32,
        w: usize,
        h: usize,
        edge: &'b mut [u16],
        edge_stride: usize,
    ) -> (&'b [u16], usize) {
        let plane = self.plane;
        if x >= 0
            && y >= 0
            && x as usize + w <= plane.width
            && y as usize + h <= plane.height
        {
            return (&plane.data[y as usize * plane.stride + x as usize..], plane.stride);
        }
        copy_area(plane, x, y, w, h, edge, edge_stride);
        (edge, edge_stride)
    }
}

/// The copy of [`Source::area`].
fn copy_area(
    plane: &Plane,
    x: i32,
    y: i32,
    w: usize,
    h: usize,
    edge: &mut [u16],
    edge_stride: usize,
) {
    let (last_x, last_y) = (plane.width as i32 - 1, plane.height as i32 - 1);
    // Of each row, `before` samples lie left of the picture and `inside` in
    // it. The rest lies to the right.
    let before = x.saturating_neg().clamp(0, w as i32) as usize;
    let inside = (last_x + 1 - x.max(0)).clamp(0, (w - before) as i32) as usize;
    let from = x.max(0) as usize;
    for (i, out) in edge.chunks_mut(edge_stride).take(h).enumerate() {
        let row = (y + i as i32).clamp(0, last_y) as usize;
        let row = &plane.data[row * plane.stride..][..plane.width];
        out[..before].fill(row[0]);
        if inside > 0 {
            out[before..before + inside].copy_from_slice(&row[from..from + inside]);
        }
        out[before + inside..w].fill(row[last_x as usize]);
    }
}

/// The motion vector scaling process (7.11.3.3) for one direction: where a
/// block at `at` starts in the reference and how far its samples are apart,
/// in 1024ths of a sample.
fn scaled_position(at: usize, mv: i32, sub: usize, scale: i64) -> (i32, i32) {
    let half = 8;
    let middle = ((at << 4) as i64) + i64::from((2 * mv) >> sub) + half;
    let base = middle * scale - (half << REF_SCALE_SHIFT);
    // Round2Signed() to 10 bits, and half of the 64 that make a sixteenth.
    let shift = REF_SCALE_SHIFT + 4 - 10;
    let start = ((base.abs() + (1 << (shift - 1))) >> shift) * base.signum() + 32;
    let step = (scale + (1 << (REF_SCALE_SHIFT - 10 - 1))) >> (REF_SCALE_SHIFT - 10);
    (start as i32, step as i32)
}

/// The filters of a block for its rows and its columns (7.11.3.4): short
/// sides have shorter ones.
fn filters_of(kinds: [u8; 2], (w, h): (usize, usize)) -> [&'static [[i8; 8]; 16]; 2] {
    let of = |kind: u8, side: usize| {
        let kind = match kind {
            BILINEAR => 3,
            _ if side > 4 => usize::from(kind.min(BILINEAR)),
            EIGHTTAP | EIGHTTAP_SHARP => 4,
            _ => 5,
        };
        &SUBPEL_FILTERS[kind]
    };
    [of(kinds[0], h), of(kinds[1], w)]
}

/// Buffers of the prediction. Each block writes what it reads.
pub struct Scratch {
    filters: Buffers,
    /// `preds`, in rows as wide as the block.
    preds: [Box<[u16]>; 2],
    /// `Mask` for the luma samples, and for chroma where a block has it.
    masks: [Box<[u8]>; 2],
}

impl Default for Scratch {
    fn default() -> Self {
        let area = MAX_BLOCK * MAX_BLOCK;
        Scratch {
            filters: Buffers::default(),
            preds: std::array::from_fn(|_| vec![0; area].into()),
            masks: std::array::from_fn(|_| vec![0; area].into()),
        }
    }
}

/// A prediction from one reference.
struct Prediction<'a> {
    reference: &'a Reference,
    mv: Mv,
    /// `InterpFilters`.
    filters: [u8; 2],
    warp: Option<&'a Warp>,
}

/// A block of one plane.
#[derive(Clone, Copy)]
struct Region {
    plane: usize,
    sub: (usize, usize),
    x: usize,
    y: usize,
    w: usize,
    h: usize,
}

impl Prediction<'_> {
    /// Steps 10 to 13 of 7.11.3.1.
    fn predict<const PREP: bool>(
        &self,
        at: Region,
        bit_depth: u8,
        out: &mut [u16],
        out_stride: usize,
        buffers: &mut Buffers,
    ) {
        let rounding = Rounding::<PREP> { bit_depth };
        let source = Source { plane: &self.reference.picture.planes[at.plane], sub: at.sub };
        let size = (at.w, at.h);
        if let Some(warp) = self.warp.filter(|_| at.w >= 8 && at.h >= 8) {
            warp::predict(rounding, warp, &source, (at.x, at.y), size, out, out_stride);
            return;
        }
        let filters = filters_of(self.filters, size);
        let (sub_x, sub_y) = at.sub;
        if let Some([scale_x, scale_y]) = self.reference.scale {
            let (x, step_x) = scaled_position(at.x, self.mv[1], sub_x, scale_x);
            let (y, step_y) = scaled_position(at.y, self.mv[0], sub_y, scale_y);
            let step = (step_x, step_y);
            predict_scaled(
                rounding, source, (x, y), step, filters, size, out, out_stride, buffers,
            );
            return;
        }
        let start = (
            ((at.x as i32) << 4) + ((2 * self.mv[1]) >> sub_x),
            ((at.y as i32) << 4) + ((2 * self.mv[0]) >> sub_y),
        );
        predict_unscaled(rounding, source, start, filters, size, out, out_stride, buffers);
    }
}

impl TileDecoder<'_> {
    /// The inter part of `compute_prediction()` (5.11.33) for all planes.
    pub fn predict_inter(&mut self, b: &Block) {
        let local_warp = match b.motion_mode {
            MotionMode::LocalWarp => warp::local_warp(b),
            _ => None,
        };
        for plane in 0..if b.has_chroma { 3 } else { 1 } {
            let sub = self.frame.subsampling(plane);
            let (w4, h4) = if plane == 0 {
                (b.w4, b.h4)
            } else {
                block_size4(subsampled_size(b.size, sub.0 == 1, sub.1 == 1))
            };
            let (x, y) = ((b.col >> sub.0) * 4, (b.row >> sub.1) * 4);
            let at = Region { plane, sub, x, y, w: w4 * 4, h: h4 * 4 };
            let is_small = plane > 0 && (b.w4 == 1 && sub.0 == 1 || b.h4 == 1 && sub.1 == 1);
            if is_small && self.predict_small_chroma(b, at) {
                continue;
            }
            if let Some(inter_intra) = &b.inter_intra {
                self.predict_inter_intra(b, inter_intra, at, local_warp.as_ref());
            } else if b.ref_frame[1] > 0 {
                self.predict_compound(b, at);
            } else {
                self.predict_single(b, at, local_warp.as_ref());
            }
            if b.motion_mode == MotionMode::Obmc {
                self.predict_overlaps(b, at);
            }
        }
    }

    /// The prediction of list `list` of a block.
    fn prediction_of<'a>(
        refs: &'a References,
        b: &Block,
        list: usize,
        local_warp: Option<&'a Warp>,
    ) -> Option<Prediction<'a>> {
        let name = b.ref_frame[list] as usize;
        let has_global_mode = matches!(b.y_mode, GLOBALMV | GLOBAL_GLOBALMV);
        let global = refs.global_warps[name].as_ref().filter(|_| has_global_mode);
        Some(Prediction {
            reference: refs.frames[name].as_ref()?,
            mv: b.mvs[list],
            filters: b.interp_filter,
            warp: local_warp.or(global),
        })
    }

    /// One reference, straight into the picture.
    fn predict_single(&mut self, b: &Block, at: Region, local_warp: Option<&Warp>) {
        let Some(prediction) = Self::prediction_of(self.refs, b, 0, local_warp) else { return };
        let to = &mut self.frame.planes[at.plane];
        let stride = to.stride;
        let out = &mut to.data[at.y * stride + at.x..];
        prediction.predict::<false>(at, self.seq.bit_depth, out, stride, &mut self.work.inter.filters);
    }

    /// The chroma of blocks with fewer than 8 luma samples a side, which
    /// belongs to up to four of them: each predicts its part, unless one of
    /// them is an intra block. Gives whether that was done.
    fn predict_small_chroma(&mut self, b: &Block, at: Region) -> bool {
        let rows = (b.row >> at.sub.1 << at.sub.1)..=b.row;
        let cols = (b.col >> at.sub.0 << at.sub.0)..=b.col;
        // A side that isn't short has only this block.
        let first_row = if b.h4 == 1 { *rows.start() } else { b.row };
        let first_col = if b.w4 == 1 { *cols.start() } else { b.col };
        let blocks = |row: usize, col: usize| *self.frame.block(row, col);
        let mut parts = [None; 4];
        let mut count = 0;
        for row in first_row..=b.row {
            for col in first_col..=b.col {
                let block = blocks(row, col);
                if block.ref_frame[0] == INTRA_FRAME as i8 {
                    return false;
                }
                parts[count] = Some((row - first_row, col - first_col, block));
                count += 1;
            }
        }
        let (w, h) = ((b.w4 * 4) >> at.sub.0, (b.h4 * 4) >> at.sub.1);
        for (row, col, block) in parts.iter().flatten() {
            let part = Region { x: at.x + col * w, y: at.y + row * h, w, h, ..at };
            self.predict_neighbour(block, part, None);
        }
        true
    }

    /// A prediction with the first vector of another block: into the
    /// picture, or into a buffer in rows as wide as the region.
    fn predict_neighbour(&mut self, block: &BlockInfo, at: Region, buffer: Option<&mut [u16]>) {
        let name = block.ref_frame[0] as usize;
        let Some(reference) = &self.refs.frames[name] else { return };
        let prediction = Prediction {
            reference,
            mv: block.mvs[0].map(i32::from),
            filters: block.interp_filter,
            warp: None,
        };
        let bit_depth = self.seq.bit_depth;
        let buffers = &mut self.work.inter.filters;
        if let Some(buffer) = buffer {
            prediction.predict::<false>(at, bit_depth, buffer, at.w, buffers);
            return;
        }
        let to = &mut self.frame.planes[at.plane];
        let stride = to.stride;
        let out = &mut to.data[at.y * stride + at.x..];
        prediction.predict::<false>(at, bit_depth, out, stride, buffers);
    }

    /// Two references, combined as `compound_type` says.
    fn predict_compound(&mut self, b: &Block, at: Region) {
        let bit_depth = self.seq.bit_depth;
        let mut preds = std::mem::take(&mut self.work.inter.preds);
        for (list, pred) in preds.iter_mut().enumerate() {
            if let Some(prediction) = Self::prediction_of(self.refs, b, list, None) {
                prediction.predict::<true>(at, bit_depth, pred, at.w, &mut self.work.inter.filters);
            }
        }
        let area = at.w * at.h;
        let [first, second] = preds.each_ref().map(|pred| &pred[..area]);
        let [luma_mask, chroma_mask] = &mut self.work.inter.masks;
        let to = &mut self.frame.planes[at.plane];
        let stride = to.stride;
        let out = &mut to.data[at.y * stride + at.x..];
        let blend = Blend { bit_depth, w: at.w, out_stride: stride };
        match b.compound {
            Compound::Average => blend.average(first, second, out),
            Compound::Distance => {
                let distances = b.ref_frame.map(|r| self.refs.distances[r as usize]);
                blend.distance(first, second, masks::distance_weights(distances), out);
            }
            Compound::Wedge(_) | Compound::Difference { .. } => {
                let luma_area = b.w4 * b.h4 * 16;
                if at.plane == 0 {
                    let mask = &mut luma_mask[..luma_area];
                    match b.compound {
                        Compound::Wedge(wedge) => {
                            mask.copy_from_slice(masks::wedge_mask(b.size, wedge));
                        }
                        Compound::Difference { inverse } => {
                            masks::difference_mask(first, second, bit_depth, inverse, mask);
                        }
                        _ => {}
                    }
                }
                let mask = if at.sub == (0, 0) {
                    &luma_mask[..area]
                } else {
                    if at.plane == 1 {
                        let luma = &luma_mask[..luma_area];
                        masks::subsample(luma, b.w4 * 4, at.sub, &mut chroma_mask[..area]);
                    }
                    &chroma_mask[..area]
                };
                blend.masked(first, second, mask, out);
            }
        }
        self.work.inter.preds = preds;
    }

    /// An intra prediction blended with an inter prediction.
    fn predict_inter_intra(
        &mut self,
        b: &Block,
        inter_intra: &InterIntra,
        at: Region,
        local_warp: Option<&Warp>,
    ) {
        self.predict_intra_part(b, at.plane, (at.x, at.y), (at.w, at.h), inter_intra.mode);
        let Some(prediction) = Self::prediction_of(self.refs, b, 0, local_warp) else { return };
        let bit_depth = self.seq.bit_depth;
        let mut preds = std::mem::take(&mut self.work.inter.preds);
        let area = at.w * at.h;
        let inter = &mut preds[0][..area];
        prediction.predict::<false>(at, bit_depth, inter, at.w, &mut self.work.inter.filters);
        let mask = &mut self.work.inter.masks[0][..area];
        match inter_intra.wedge {
            Some(wedge) => {
                let luma = masks::wedge_mask(b.size, wedge);
                if at.sub == (0, 0) {
                    mask.copy_from_slice(luma);
                } else {
                    masks::subsample(luma, b.w4 * 4, at.sub, mask);
                }
            }
            None => masks::inter_intra_mask(inter_intra.mode, (at.w, at.h), mask),
        }
        let to = &mut self.frame.planes[at.plane];
        let stride = to.stride;
        let out = to.data[at.y * stride + at.x..].chunks_mut(stride);
        for ((out, inter), mask) in
            out.zip(inter.chunks_exact(at.w)).zip(mask.chunks_exact(at.w))
        {
            masks::blend_samples(&mut out[..at.w], inter, |i| mask[i]);
        }
        self.work.inter.preds = preds;
    }

    /// The overlapped motion compensation process (7.11.3.9): the block's
    /// own prediction fades into that with the vectors of the blocks above,
    /// then of those to the left.
    fn predict_overlaps(&mut self, b: &Block, at: Region) {
        let (sub_x, sub_y) = at.sub;
        let mut buffer = std::mem::take(&mut self.work.inter.preds[0]);
        // get_plane_residual_size( MiSize, plane ) >= BLOCK_8X8, by number.
        let is_large_enough = subsampled_size(b.size, sub_x == 1, sub_y == 1) >= BLOCK_8X8;
        if b.avail_up && is_large_enough {
            let limit = (b.w4.ilog2() as usize).min(4);
            let end = (b.col + b.w4).min(self.frame.mi_cols);
            let (mut col, mut count) = (b.col, 0);
            while count < limit && col < end {
                let block = *self.frame.block(b.row - 1, col | 1);
                let step = (1 << MI_WIDTH_LOG2[usize::from(block.size)]).clamp(2, 16);
                if block.ref_frame[0] > 0 {
                    count += 1;
                    let w = at.w.min((step * 4) >> sub_x);
                    let h = (at.h >> 1).min(32 >> sub_y);
                    let part = Region { x: (col * 4) >> sub_x, w, h, ..at };
                    self.predict_neighbour(&block, part, Some(&mut buffer));
                    let mask = obmc_mask(h);
                    self.blend_overlap(part, &buffer, |row, _| mask[row]);
                }
                col += step;
            }
        }
        if b.avail_left {
            let limit = (b.h4.ilog2() as usize).min(4);
            let end = (b.row + b.h4).min(self.frame.mi_rows);
            let (mut row, mut count) = (b.row, 0);
            while count < limit && row < end {
                let block = *self.frame.block(row | 1, b.col - 1);
                let step = (1 << MI_HEIGHT_LOG2[usize::from(block.size)]).clamp(2, 16);
                if block.ref_frame[0] > 0 {
                    count += 1;
                    let w = (at.w >> 1).min(32 >> sub_x);
                    let h = at.h.min((step * 4) >> sub_y);
                    let part = Region { y: (row * 4) >> sub_y, w, h, ..at };
                    self.predict_neighbour(&block, part, Some(&mut buffer));
                    let mask = obmc_mask(w);
                    self.blend_overlap(part, &buffer, |_, col| mask[col]);
                }
                row += step;
            }
        }
        self.work.inter.preds[0] = buffer;
    }

    /// The overlap blending process (7.11.3.10). `mask` gives the weight of
    /// what is in the picture by row and column.
    fn blend_overlap(&mut self, at: Region, buffer: &[u16], mask: impl Fn(usize, usize) -> u8) {
        let to = &mut self.frame.planes[at.plane];
        let stride = to.stride;
        let rows = to.data[at.y * stride + at.x..].chunks_mut(stride);
        for (row, (out, other)) in rows.zip(buffer.chunks_exact(at.w)).take(at.h).enumerate() {
            masks::blend_samples(&mut out[..at.w], other, |i| mask(row, i));
        }
    }
}

/// `get_obmc_mask()` (7.11.3.9).
fn obmc_mask(length: usize) -> &'static [u8] {
    match length {
        2 => &OBMC_MASK_2,
        4 => &OBMC_MASK_4,
        8 => &OBMC_MASK_8,
        16 => &OBMC_MASK_16,
        _ => &OBMC_MASK_32,
    }
}
