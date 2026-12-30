//! Prediction from other frames (7.11.3): where a block's samples come from
//! (7.11.3.3), overlapped motion compensation (7.11.3.9, 7.11.3.10), and
//! which of the ways to combine two predictions a block uses (7.11.3.1). The
//! filters between samples are in [`super::filters`], the masks in
//! [`super::masks`], the warps in [`super::warp`].

use std::marker::PhantomData;
use std::ops::Range;
use std::sync::Arc;

use super::filters::{predict_scaled, predict_unscaled, Buffers, Output, Rounding};
use super::frame::{BlockInfo, Plane};
use super::header::{relative_dist, FrameHeader, FrameSize, WarpType, INTRA_FRAME, LAST_FRAME};
use super::inter_info::{Compound, InterIntra, MotionMode};
use super::inter_tables::*;
use super::masks::{self, Blend};
use super::motion_field::MotionField;
use super::mvpred::Mv;
use super::picture::{Band, Picture, Stored};
use super::reconstruct::Reconstructor;
use super::sample::Sample;
use super::sequence::SequenceHeader;
use super::tables::*;
use super::tile::Block;
use super::warp::{self, Warp};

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

/// Some rows of a block in a reference that lie at a constant distance.
#[derive(Debug, Clone)]
pub struct Piece<'a, S> {
    /// From the first sample on.
    pub data: &'a [S],
    /// From one row to the next. It is 0 above and below the picture, where all
    /// rows are the same.
    pub stride: usize,
    /// Which rows of the block these are.
    pub rows: Range<usize>,
}

/// The rows of a block in a reference, from top to bottom. The highest block
/// with the 7 rows more that a filter needs has 135 of them, and bands have at
/// least 64 but for the first and the last one. So they are in at most four
/// bands. There can be one more piece above the picture, and one below.
pub struct Pieces<'a, S>([Option<Piece<'a, S>>; 6]);

impl<'a, S> Pieces<'a, S> {
    fn one(data: &'a [S], stride: usize, h: usize) -> Self {
        let mut pieces = Pieces([const { None }; 6]);
        pieces.0[0] = Some(Piece { data, stride, rows: 0..h });
        pieces
    }

    #[inline(always)]
    pub fn iter(&self) -> impl Iterator<Item = &Piece<'a, S>> {
        self.0.iter().map_while(Option::as_ref)
    }
}

/// The samples of one plane of a reference.
#[derive(Clone, Copy)]
pub struct Source<'a, S> {
    picture: &'a Picture,
    plane: usize,
    /// The subsampling shifts of the plane.
    pub sub: (usize, usize),
    samples: PhantomData<&'a S>,
}

impl<'a, S: Stored> Source<'a, S> {
    pub fn new(picture: &'a Picture, plane: usize, sub: (usize, usize)) -> Self {
        Source { picture, plane, sub, samples: PhantomData }
    }

    /// The plane in the band at `index`.
    #[inline]
    fn band(&self, index: usize) -> &'a Plane<S> {
        &self.picture.band(index)[self.plane]
    }

    /// The `w` by `h` samples at (`x`, `y`) with their stride: in place
    /// where they all exist and are in one band, and otherwise a copy in
    /// `edge` with every coordinate clamped to the picture (`lastX`,
    /// `lastY`). Waits for bands that are not there yet.
    #[inline]
    pub fn area<'b>(
        &'b self,
        x: i32,
        y: i32,
        w: usize,
        h: usize,
        edge: &'b mut [S],
        edge_stride: usize,
    ) -> (&'b [S], usize) {
        let layout = &self.picture.layout;
        let shape = &layout.shapes[self.plane];
        if x >= 0
            && y >= 0
            && x as usize + w <= shape.width
            && y as usize + h <= shape.height
        {
            let (x, y) = (x as usize, y as usize);
            let band = layout.band_of(self.plane, y);
            if band == layout.band_of(self.plane, y + h - 1) {
                let rows = self.band(band);
                return (&rows.data[rows.at(x, y)..], rows.stride);
            }
        }
        self.copy_area(x, y, w, h, edge, edge_stride);
        (edge, edge_stride)
    }

    /// The same without a copy where the samples are in several bands, or above
    /// or below the picture.
    #[inline]
    pub fn pieces<'b>(
        &'b self,
        x: i32,
        y: i32,
        w: usize,
        h: usize,
        edge: &'b mut [S],
        edge_stride: usize,
    ) -> Pieces<'b, S> {
        let layout = &self.picture.layout;
        let shape = &layout.shapes[self.plane];
        if x < 0 || x as usize + w > shape.width {
            self.copy_area(x, y, w, h, edge, edge_stride);
            return Pieces::one(edge, edge_stride, h);
        }
        let x = x as usize;
        if y >= 0 {
            let (y, end) = (y as usize, y as usize + h);
            let band = layout.band_of(self.plane, y);
            if end <= layout.rows(self.plane, band).end {
                let rows = self.band(band);
                return Pieces::one(&rows.data[rows.at(x, y)..], rows.stride, h);
            }
        }
        let mut pieces = Pieces([const { None }; 6]);
        self.several_pieces(x, y, h, &mut pieces.0);
        pieces
    }

    /// Those of [`Self::pieces`] where one is not enough.
    fn several_pieces<'b>(
        &'b self,
        x: usize,
        y: i32,
        h: usize,
        pieces: &mut [Option<Piece<'b, S>>],
    ) {
        let layout = &self.picture.layout;
        let height = layout.shapes[self.plane].height as i32;
        // The rows of the block that lie above the picture, and those down to
        // its end.
        let above = (-y).clamp(0, h as i32) as usize;
        let inside = (height - y).clamp(0, h as i32) as usize;
        let row_of = |i: usize| (y + i as i32).clamp(0, height - 1) as usize;
        let mut band = layout.band_of(self.plane, row_of(0));
        let mut end = layout.rows(self.plane, band).end;
        let mut from = 0;
        for piece in pieces {
            if from == h {
                break;
            }
            let row = row_of(from);
            if row >= end {
                band += 1;
                end = layout.rows(self.plane, band).end;
            }
            let rows = self.band(band);
            let (to, stride) = if from < above {
                (above, 0)
            } else if from < inside {
                (from + (end - row).min(inside - from), rows.stride)
            } else {
                (h, 0)
            };
            *piece = Some(Piece { data: &rows.data[rows.at(x, row)..], stride, rows: from..to });
            from = to;
        }
    }

    /// The copy of [`Self::area`].
    fn copy_area(
        &self,
        x: i32,
        y: i32,
        w: usize,
        h: usize,
        edge: &mut [S],
        edge_stride: usize,
    ) {
        let layout = &self.picture.layout;
        let shape = &layout.shapes[self.plane];
        let (last_x, last_y) = (shape.width as i32 - 1, shape.height as i32 - 1);
        // Of each row, `before` samples lie left of the picture and `inside`
        // in it. The rest lies to the right.
        let before = x.saturating_neg().clamp(0, w as i32) as usize;
        let inside = (last_x + 1 - x.max(0)).clamp(0, (w - before) as i32) as usize;
        let from = x.max(0) as usize;
        let row_of = |i: usize| (y + i as i32).clamp(0, last_y) as usize;
        let mut band = layout.band_of(self.plane, row_of(0));
        let mut end = layout.rows(self.plane, band).end;
        let mut rows = self.band(band);
        for (i, out) in edge.chunks_mut(edge_stride).take(h).enumerate() {
            let row = row_of(i);
            if row >= end {
                // Rows go up by one at a time.
                band += 1;
                end = layout.rows(self.plane, band).end;
                rows = self.band(band);
            }
            let row = &rows.row(row)[..shape.width];
            out[..before].fill(row[0]);
            if inside > 0 {
                out[before..before + inside].copy_from_slice(&row[from..from + inside]);
            }
            out[before + inside..w].fill(row[last_x as usize]);
        }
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
pub struct Scratch<S> {
    filters: Buffers<S>,
    /// `preds`, in rows as wide as the block.
    preds: [Box<[i16]>; 2],
    /// The same for a prediction that is a sample already.
    other: Box<[S]>,
    /// `Mask` for the luma samples, and for chroma where a block has it.
    masks: [Box<[u8]>; 2],
}

impl<S: Sample> Default for Scratch<S> {
    fn default() -> Self {
        let area = MAX_BLOCK * MAX_BLOCK;
        Scratch {
            filters: Buffers::default(),
            preds: std::array::from_fn(|_| vec![0; area].into()),
            other: vec![S::default(); area].into(),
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
    /// Where the block starts in a reference of the same size, in sixteenths of
    /// a sample.
    fn start(&self, at: Region) -> (i32, i32) {
        let (sub_x, sub_y) = at.sub;
        (
            ((at.x as i32) << 4) + ((2 * self.mv[1]) >> sub_x),
            ((at.y as i32) << 4) + ((2 * self.mv[0]) >> sub_y),
        )
    }

    /// The warp of a block that is large enough for one.
    fn warp(&self, at: Region) -> Option<&Warp> {
        self.warp.filter(|_| at.w >= 8 && at.h >= 8)
    }

    /// The place of the block in the reference, if the prediction is nothing but
    /// a copy.
    fn copied_from(&self, at: Region) -> Option<(i32, i32)> {
        let (x, y) = self.start(at);
        let is_copy = self.reference.scale.is_none() && self.warp(at).is_none();
        (is_copy && (x | y) & 15 == 0).then_some((x >> 4, y >> 4))
    }

    /// Steps 10 to 13 of 7.11.3.1.
    fn predict<O: Output>(
        &self,
        at: Region,
        rounding: O,
        out: &mut [O::Value],
        out_stride: usize,
        buffers: &mut Buffers<O::Sample>,
    ) {
        let source = Source::new(&self.reference.picture, at.plane, at.sub);
        let size = (at.w, at.h);
        if let Some(warp) = self.warp(at) {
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
        let start = self.start(at);
        predict_unscaled(rounding, source, start, filters, size, out, out_stride, buffers);
    }
}

impl<S: Stored> Reconstructor<'_, S> {
    /// The inter part of `compute_prediction()` (5.11.33) for all planes.
    pub fn predict_inter(&mut self, b: &Block) {
        let records = self.records;
        let local_warp = b.local_warp.map(|at| &records.warps[at as usize]);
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
                self.predict_inter_intra(b, inter_intra, at, local_warp);
            } else if b.ref_frame[1] > 0 {
                self.predict_compound(b, at);
            } else {
                self.predict_single(b, at, local_warp);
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
        let rounding = Rounding::<S, false> { depth: self.depth() };
        let (out, stride) = target(&mut self.window.planes, at);
        prediction.predict(at, rounding, out, stride, &mut self.work.inter.filters);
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
    fn predict_neighbour(&mut self, block: &BlockInfo, at: Region, buffer: Option<&mut [S]>) {
        let name = block.ref_frame[0] as usize;
        let Some(reference) = &self.refs.frames[name] else { return };
        let prediction = Prediction {
            reference,
            mv: block.mvs[0].map(i32::from),
            filters: block.interp_filter,
            warp: None,
        };
        let rounding = Rounding::<S, false> { depth: self.depth() };
        let buffers = &mut self.work.inter.filters;
        if let Some(buffer) = buffer {
            prediction.predict(at, rounding, buffer, at.w, buffers);
            return;
        }
        let (out, stride) = target(&mut self.window.planes, at);
        prediction.predict(at, rounding, out, stride, buffers);
    }

    /// The mean of two references where neither needs a filter, which is common
    /// in what doesn't move: straight into the picture. Gives whether the block
    /// is one of these.
    fn predict_mean(&mut self, b: &Block, at: Region) -> bool {
        let copy_of = |list| {
            let prediction = Self::prediction_of(self.refs, b, list, None)?;
            let place = prediction.copied_from(at)?;
            Some((Source::<S>::new(&prediction.reference.picture, at.plane, at.sub), place))
        };
        // Narrow blocks have few samples.
        if at.w < 16 || !matches!(b.compound, Compound::Average) {
            return false;
        }
        let (Some((first, from)), Some((second, second_from))) = (copy_of(0), copy_of(1)) else {
            return false;
        };
        let Scratch { filters, other, .. } = &mut self.work.inter;
        let first = first.pieces(from.0, from.1, at.w, at.h, other, MAX_BLOCK);
        let (x, y) = second_from;
        let second = second.pieces(x, y, at.w, at.h, filters.edge(), MAX_BLOCK);
        let (out, stride) = target(&mut self.window.planes, at);
        mean_of_pieces(&first, &second, at.w, out, stride);
        true
    }

    /// Two references, combined as `compound_type` says.
    fn predict_compound(&mut self, b: &Block, at: Region) {
        if self.predict_mean(b, at) {
            return;
        }
        let depth = self.depth();
        let rounding = Rounding::<S, true> { depth };
        let mut preds = std::mem::take(&mut self.work.inter.preds);
        for (list, pred) in preds.iter_mut().enumerate() {
            if let Some(prediction) = Self::prediction_of(self.refs, b, list, None) {
                prediction.predict(at, rounding, pred, at.w, &mut self.work.inter.filters);
            }
        }
        let area = at.w * at.h;
        let [first, second] = preds.each_ref().map(|pred| &pred[..area]);
        let [luma_mask, chroma_mask] = &mut self.work.inter.masks;
        let (out, stride) = target(&mut self.window.planes, at);
        let blend = Blend { depth, w: at.w, out_stride: stride };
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
                            masks::difference_mask(first, second, depth.bits(), inverse, mask);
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
        let rounding = Rounding::<S, false> { depth: self.depth() };
        let mut buffer = std::mem::take(&mut self.work.inter.other);
        let area = at.w * at.h;
        let inter = &mut buffer[..area];
        prediction.predict(at, rounding, inter, at.w, &mut self.work.inter.filters);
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
        let (out, stride) = target(&mut self.window.planes, at);
        let out = out.chunks_mut(stride);
        for ((out, inter), mask) in
            out.zip(inter.chunks_exact(at.w)).zip(mask.chunks_exact(at.w))
        {
            masks::blend_samples(&mut out[..at.w], inter, |i| mask[i]);
        }
        self.work.inter.other = buffer;
    }

    /// The overlapped motion compensation process (7.11.3.9): the block's
    /// own prediction fades into that with the vectors of the blocks above,
    /// then of those to the left.
    fn predict_overlaps(&mut self, b: &Block, at: Region) {
        let (sub_x, sub_y) = at.sub;
        let mut buffer = std::mem::take(&mut self.work.inter.other);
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
        self.work.inter.other = buffer;
    }

    /// The overlap blending process (7.11.3.10). `mask` gives the weight of
    /// what is in the picture by row and column.
    fn blend_overlap(&mut self, at: Region, buffer: &[S], mask: impl Fn(usize, usize) -> u8) {
        let (out, stride) = target(&mut self.window.planes, at);
        let rows = out.chunks_mut(stride);
        for (row, (out, other)) in rows.zip(buffer.chunks_exact(at.w)).take(at.h).enumerate() {
            masks::blend_samples(&mut out[..at.w], other, |i| mask(row, i));
        }
    }
}

/// The mean of two references `w` samples wide, whose rows may lie in pieces of
/// different heights.
fn mean_of_pieces<'a, S: Sample>(
    first: &Pieces<'a, S>,
    second: &Pieces<'a, S>,
    w: usize,
    out: &mut [S],
    stride: usize,
) {
    for a in first.iter() {
        for b in second.iter() {
            // The rows that are in this piece of both.
            let rows = a.rows.start.max(b.rows.start)..a.rows.end.min(b.rows.end);
            if rows.is_empty() {
                continue;
            }
            let from = |piece: &Piece<'a, S>| {
                (&piece.data[(rows.start - piece.rows.start) * piece.stride..], piece.stride)
            };
            let out = &mut out[rows.start * stride..];
            masks::mean(from(a), from(b), (w, rows.len()), out, stride);
        }
    }
}

/// The samples of a plane from the first one of a region on, with their
/// stride.
fn target<S: Sample>(planes: &mut Band<S>, at: Region) -> (&mut [S], usize) {
    let plane = &mut planes[at.plane];
    let (from, stride) = (plane.at(at.x, at.y), plane.stride);
    (&mut plane.data[from..], stride)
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

#[cfg(test)]
mod tests {
    use super::super::testing::{self, block_info};
    use super::*;

    #[test]
    fn short_sides_have_filters_of_their_own() {
        const REGULAR: usize = EIGHTTAP as usize;
        const SMOOTH: usize = 1;
        const SHARP: usize = EIGHTTAP_SHARP as usize;
        let numbers = |kinds: [usize; 2], size: (usize, usize)| {
            filters_of(kinds.map(|kind| kind as u8), size)
                .map(|filter| SUBPEL_FILTERS.iter().position(|other| other == filter).unwrap())
        };
        // The first filter goes down the columns, so the height counts for
        // it, and the width for the second one.
        assert_eq!(numbers([SMOOTH, SHARP], (8, 8)), [1, 2]);
        assert_eq!(numbers([SMOOTH, SHARP], (4, 8)), [1, 4]);
        assert_eq!(numbers([SMOOTH, SHARP], (8, 4)), [5, 2]);
        assert_eq!(numbers([SHARP, SMOOTH], (2, 2)), [4, 5]);
        assert_eq!(numbers([REGULAR, REGULAR], (4, 128)), [0, 4]);
        // Two taps are short enough for all.
        assert_eq!(numbers([3, 3], (2, 64)), [3, 3]);
    }

    #[test]
    fn positions_in_a_reference_of_another_size_keep_the_middle_of_samples() {
        let (twice, half) = (2 << REF_SCALE_SHIFT, 1 << (REF_SCALE_SHIFT - 1));
        let sample = 1024;
        // The middle of sample 16, 16.5, is at 33 in a frame twice as large:
        // half a sample after the middle of number 32. All starts are 32
        // more, which rounds to the nearest 16th.
        assert_eq!(scaled_position(16, 0, 0, twice), (32 * sample + 512 + 32, 2 * sample));
        // And at 8.25 in one half as large, a quarter before that of 8.
        assert_eq!(scaled_position(16, 0, 0, half), (8 * sample - 256 + 32, sample / 2));
        // A vector of one sample, in eighths, goes two and half a sample.
        // It is half as long in a plane with half the samples.
        let start = |at, mv, sub, scale| scaled_position(at, mv, sub, scale).0 - 32;
        assert_eq!(start(16, 8, 0, twice) - start(16, 0, 0, twice), 2 * sample);
        assert_eq!(start(16, -8, 0, half) - start(16, 0, 0, half), -sample / 2);
        assert_eq!(start(16, 8, 1, twice) - start(16, 0, 0, twice), sample);
        assert_eq!(start(16, -1, 1, twice) - start(16, 0, 0, twice), -128);
        // Left of the frame: -63.5 is at -31.75.
        assert_eq!(start(0, -64 * 8, 0, half), -32 * sample - 256);
        // A size that isn't a multiple: 1 / 3, rounded away from 0.
        let third = (1 << REF_SCALE_SHIFT) / 3;
        assert_eq!(scaled_position(3, 0, 0, third), (683 + 32, 341));
        assert_eq!(start(0, -3 * 8, 0, third), -1365);
    }

    #[test]
    fn scales_are_only_for_frames_of_another_size() {
        let parts = testing::first_frame(testing::DEFAULT);
        let size = parts.header.size;
        let with = |upscaled_width: u32, height: u32| {
            scale_of(&size, &FrameSize { upscaled_width, height, ..size })
        };
        let same = 1 << REF_SCALE_SHIFT;
        assert_eq!(with(176, 144), None);
        assert_eq!(with(352, 144), Some([2 * same, same]));
        assert_eq!(with(176, 72), Some([same, same / 2]));
        // 100 / 176 of 16384 is 9309.1.
        assert_eq!(with(100, 144), Some([9309, same]));
    }

    #[test]
    fn means_take_each_row_from_its_piece_of_both_references() {
        // Two references of 20 rows of 32 samples, 40 apart, in pieces that
        // begin at different rows.
        let sample = |seed: usize, x: usize, y: usize| ((x * 7 + y * 31) * seed % 251) as u8;
        let reference = |seed: usize, heights: &[usize]| -> Vec<Vec<u8>> {
            let mut top = 0;
            let piece = |&h: &usize| {
                let rows = top..top + h;
                top += h;
                rows.flat_map(|y| (0..40).map(move |x| sample(seed, x, y))).collect()
            };
            heights.iter().map(piece).collect()
        };
        for (a, b) in [(&[20][..], &[20][..]), (&[8, 12], &[20]), (&[3, 9, 8], &[7, 5, 2, 6])] {
            let samples = [reference(3, a), reference(5, b)];
            let [first, second] = samples.each_ref().map(|data| {
                let mut pieces = Pieces([const { None }; 6]);
                let mut top = 0;
                for (piece, data) in pieces.0.iter_mut().zip(data) {
                    let rows = top..top + data.len() / 40;
                    top = rows.end;
                    *piece = Some(Piece { data, stride: 40, rows });
                }
                pieces
            });
            let mut out = vec![7; 20 * 48];
            mean_of_pieces(&first, &second, 32, &mut out, 48);
            for (i, &out) in out.iter().enumerate() {
                let (x, y) = (i % 48, i / 48);
                let sum = u16::from(sample(3, x, y)) + u16::from(sample(5, x, y));
                let expected = if x < 32 { sum.div_ceil(2) as u8 } else { 7 };
                assert_eq!(out, expected, "column {x}, row {y}, pieces {a:?} and {b:?}");
            }
        }
    }

    #[test]
    fn overlaps_take_as_many_neighbours_as_the_size_allows() {
        let parts = testing::first_frame(testing::DEFAULT);
        let header = testing::inter_header(&parts);
        let mut refs = References::default();
        let picture = Arc::new(testing::picture(&parts.seq, &header, 200));
        refs.frames[LAST_FRAME] = Some(Reference { picture, scale: None });
        // The samples along the first row and the first column of a block of
        // 64x64 that was 100 everywhere, one for every 8.
        let blend = |inter: &dyn Fn(usize) -> bool, size: usize, (up, left): (bool, bool)| {
            let neighbours = |frame: &mut super::super::frame::Frame| {
                for i in 0..22 {
                    let reference = i8::from(inter(i));
                    let block = block_info(BLOCK_8X8, reference, [0; 2]);
                    frame.add_block(14, 2 * i, (2, 2), block);
                    frame.add_block(2 * i, 14, (2, 2), block);
                }
            };
            testing::with_reconstructor(&parts, &header, &refs, 1, neighbours, |decoder| {
                decoder.window.planes[0].data.fill(100);
                let (w4, h4) = block_size4(size);
                let b = Block {
                    row: 16,
                    col: 16,
                    size,
                    w4,
                    h4,
                    avail_up: up,
                    avail_left: left,
                    ..Block::default()
                };
                let (w, h) = (w4 * 4, h4 * 4);
                let at = Region { plane: 0, sub: (0, 0), x: 64, y: 64, w, h };
                decoder.predict_overlaps(&b, at);
                let plane = &decoder.window.planes[0];
                let row: Vec<u8> = plane.row(64)[64..128].iter().copied().step_by(8).collect();
                let col: Vec<u8> = (64..128).step_by(8).map(|y| plane.row(y)[64]).collect();
                (row, col)
            })
        };
        // The first of 32 weights is 33: 33 * 100 and 31 * 200 make 148.
        let all: &dyn Fn(usize) -> bool = &|_| true;
        let (row, col) = blend(all, BLOCK_64X64, (true, false));
        assert_eq!(row, [148, 148, 148, 148, 100, 100, 100, 100]);
        // Down the first column it fades out within 24 samples.
        assert!(col[..4].is_sorted_by(|a, b| a > b));
        assert_eq!(col[3..], [100; 5]);
        // Intra blocks don't count, but take up their place.
        let (row, _) = blend(&|i| i != 9 && i != 10, BLOCK_64X64, (true, false));
        assert_eq!(row, [148, 100, 100, 148, 148, 148, 100, 100]);
        // From the left it is the same, with the rows.
        let (row, col) = blend(all, BLOCK_64X64, (false, true));
        assert_eq!(col, [148, 148, 148, 148, 100, 100, 100, 100]);
        assert!(row[..4].is_sorted_by(|a, b| a > b) && row[3..] == [100; 5]);
        // One neighbour for 8 samples, two for 16 and three for 32.
        for (size, count) in [(BLOCK_8X8, 1), (BLOCK_16X16, 2), (BLOCK_32X32, 3)] {
            let (row, _) = blend(all, size, (true, false));
            assert_eq!(row.iter().filter(|&&sample| sample != 100).count(), count);
        }
        // Where both sides meet, that from the left comes second.
        let (row, _) = blend(all, BLOCK_64X64, (true, true));
        assert_eq!(row[0], 173);
    }
}
