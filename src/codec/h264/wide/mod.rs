//! Macroblocks of every format but 8 bits with 4:2:0 chroma: 8 to 14 bits a
//! sample, without chroma or with 4:2:0, 4:2:2 or 4:4:4, and lossless.
//!
//! The common path keeps its samples in bytes, its coefficients in 16 bits and
//! its two chroma planes in one register. None of that fits here, so this is a
//! path of its own with 16 bits a sample and 32 a coefficient. It takes the
//! chroma format and the depths as they come: one version for all is enough
//! when the work is done a block at a time and the format is only looked at
//! between blocks.
//!
//! Headers, macroblock types, motion vectors, neighbours, reference pictures
//! and threads are the same as in the common path, see [`super::format`].

mod deblock;
mod inter;
mod intra;
pub mod output;
pub mod residual;
mod transform;

use super::around::Around;
use super::cabac::{ContextState, ContextVariant};
use super::entropy::Entropy;
use super::format::{Chroma, Format, SampleFormat};
use super::intra::{Intra16x16Mode, IntraChromaMode, IntraNxNMode};
use super::loopfilter::SliceFilter;
use super::mb::{deep_chroma_qp, MbType};
use super::neighbour::{luma_4x4_origin, luma_8x8_origin, MbAddr};
use super::picture::{PictureWriter, RefPicture, Structure, WidePlane};
use super::picture_decode::Canvas;
use super::recon::{
    chroma_shift, explicit_weights, for_each_motion_rect, nxn_mode, unavailable, BlockWeights,
    Place, PredictionInputs, ReconParams, ScalingLists, Source,
};
use super::state::{MbInfo, PictureState};
use super::window::Window;
use crate::Error;
use inter::{Combine, Prediction, Scratch, Shape};
use intra::Rim;
use residual::{Coefficients, FullContexts, Residual, Scales};
use transform::{AddBlocks, Along, Lossless};

/// A format as macroblocks need it. The planes of a picture that are coded
/// apart are decoded one by one, each as a grey picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Wide {
    pub chroma: Chroma,
    depths: [u8; 2],
    lossless: bool,
    /// Whose scaling lists the only plane takes, if it is one of three.
    colour_plane: usize,
}

/// Where each 4x4 block of a plane that is coded like luma starts. Every fourth
/// one is where an 8x8 block starts.
static LUMA_BLOCKS: [(usize, usize); 16] = {
    let mut origins = [(0, 0); 16];
    let mut blk = 0;
    while blk < 16 {
        origins[blk] = (
            (blk & 1) * 4 + (blk >> 2 & 1) * 8,
            (blk >> 1 & 1) * 4 + (blk >> 3) * 8,
        );
        blk += 1;
    }
    origins
};

/// The same for a smaller chroma plane.
static CHROMA_BLOCKS: [(usize, usize); 16] = {
    let mut origins = [(0, 0); 16];
    let mut blk = 0;
    while blk < 16 {
        origins[blk] = (blk % 2 * 4, blk / 2 * 4);
        blk += 1;
    }
    origins
};

impl Wide {
    /// `colour_plane` is 0 unless the planes are coded apart.
    pub fn new(format: SampleFormat, colour_plane: usize) -> Self {
        Self {
            chroma: if format.separate { Chroma::Absent } else { format.chroma },
            depths: format.depths,
            lossless: format.lossless,
            colour_plane,
        }
    }

    /// How many planes there are.
    fn planes(self) -> usize {
        if self.chroma == Chroma::Absent { 1 } else { 3 }
    }

    /// How many planes are coded like luma.
    fn like_luma(self) -> usize {
        if self.chroma == Chroma::Full { 3 } else { 1 }
    }

    fn depth(self, plane: usize) -> u8 {
        self.depths[usize::from(plane > 0)]
    }

    /// `QpBdOffsetY` or `QpBdOffsetC`.
    fn below_zero_of(self, plane: usize) -> u8 {
        6 * (self.depth(plane) - 8)
    }

    /// Mid-grey and the highest sample.
    fn limits(self, plane: usize) -> [i32; 2] {
        [i32::from(self.grey(plane)), (1 << self.depth(plane)) - 1]
    }

    /// `TransformBypassModeFlag`, by the luma quantiser counted from the lowest
    /// one.
    fn is_lossless(self, qp: u8) -> bool {
        self.lossless && qp == 0
    }

    /// `QPC`, which can be below 0, for a luma quantiser that is counted from
    /// the lowest one.
    fn chroma_qp(self, qp: u8, offset: i32) -> i32 {
        let lowest = -i32::from(self.below_zero_of(1));
        deep_chroma_qp(i32::from(qp) - i32::from(self.below_zero_of(0)), offset, lowest)
    }

    /// `QP'Y`, `QP'Cb` and `QP'Cr`.
    fn quantisers(self, qp: u8, offsets: [i32; 2]) -> [u8; 3] {
        let below = i32::from(self.below_zero_of(1));
        let [cb, cr] = offsets.map(|offset| (self.chroma_qp(qp, offset) + below) as u8);
        [qp, cb, cr]
    }

    /// Where the macroblock at `addr` is in a plane.
    fn place<const INTERLACED: bool>(
        window: &Window<INTERLACED, Self>,
        state: &PictureState<INTERLACED>,
        addr: MbAddr,
        plane: usize,
    ) -> Place {
        let n = &state.neighbours;
        let (columns, lines) = window.format.mb_sizes()[plane];
        let (x, y) = (n.mb_x(addr) * columns, n.mb_y(addr) * lines);
        let stride = window.strides[plane];
        if n.is_field(addr) {
            // Every other line of the pair.
            let (_, half) = n.pair_of(addr);
            return Place {
                first: window.at(plane, x, y - half * lines + half),
                stride: 2 * stride,
            };
        }
        Place { first: window.at(plane, x, y), stride }
    }
}

impl Format for Wide {
    type Sample = u16;

    #[inline(always)]
    fn mb_sizes(self) -> [(usize, usize); 3] {
        let chroma = match self.chroma {
            Chroma::Absent => (0, 0),
            Chroma::Quarter => (8, 8),
            Chroma::Half => (8, 16),
            Chroma::Full => (16, 16),
        };
        [(16, 16), chroma, chroma]
    }

    fn unsettled(self) -> [usize; 3] {
        match self.chroma {
            Chroma::Absent => [3, 0, 0],
            Chroma::Quarter | Chroma::Half => [3, 1, 1],
            Chroma::Full => [3; 3],
        }
    }

    fn grey(self, plane: usize) -> u16 {
        1 << (self.depth(plane) - 1)
    }

    fn publish(self, writer: &mut PictureWriter, plane: usize, lines: &[u16]) {
        writer.wide_lines(plane, lines);
    }
}

impl Canvas for Wide {
    type Scales = Scales;
    type Residual = Residual;

    fn has_small_chroma(self) -> bool {
        matches!(self.chroma, Chroma::Quarter | Chroma::Half)
    }

    fn below_zero(self) -> u8 {
        self.below_zero_of(0)
    }

    fn own_counts(macroblocks: usize) -> usize {
        macroblocks
    }

    fn scales(self, lists: &ScalingLists, field: bool) -> Scales {
        Scales::new(lists, field, self.colour_plane)
    }

    fn full_contexts(
        self,
        luma: &ContextState,
        variant: ContextVariant,
        qp: i32,
    ) -> Option<Box<FullContexts>> {
        (self.chroma == Chroma::Full).then(|| Box::new(FullContexts::new(luma, variant, qp)))
    }

    fn read_samples<const INTERLACED: bool, E: Entropy>(
        window: &mut Window<INTERLACED, Self>,
        state: &PictureState<INTERLACED>,
        addr: MbAddr,
        entropy: &mut E,
    ) -> Result<(), Error> {
        let format = window.format;
        let sizes = format.mb_sizes();
        let (mut luma, mut chroma) = ([0; 256], [0; 512]);
        let of_chroma = sizes[1].0 * sizes[1].1;
        let chroma = &mut chroma[..2 * of_chroma];
        entropy.raw_samples(addr, [(&mut luma, format.depths[0]), (chroma, format.depths[1])])?;
        let (cb, cr) = chroma.split_at(of_chroma);
        for (plane, samples) in [&luma[..], cb, cr].into_iter().enumerate().take(format.planes()) {
            let place = Self::place(window, state, addr, plane);
            let columns = sizes[plane].0;
            for (y, line) in samples.chunks_exact(columns).enumerate() {
                window.planes[plane][place.at(0, y)..][..columns].copy_from_slice(line);
            }
        }
        Ok(())
    }

    fn read_residual<const INTERLACED: bool, E: Entropy>(
        self,
        entropy: &mut E,
        around: &Around<'_, INTERLACED>,
        info: &mut MbInfo,
        params: &ReconParams<Scales>,
        out: &mut Residual,
    ) -> Result<(), Error> {
        let coefficients = Coefficients {
            format: self,
            scales: &params.scales,
            qp: self.quantisers(info.qp, params.chroma_qp_offset),
            out,
        };
        entropy.wide_residual(around, info, coefficients)
    }

    fn reconstruct<const INTERLACED: bool>(
        window: &mut Window<INTERLACED, Self>,
        state: &PictureState<INTERLACED>,
        refs: [&[RefPicture<'_>]; 2],
        addr: MbAddr,
        info: &MbInfo,
        residual: &mut Residual,
        params: &ReconParams<Scales>,
    ) -> Result<(), Error> {
        let format = window.format;
        let places = std::array::from_fn(|plane| match plane < format.planes() {
            true => Self::place(window, state, addr, plane),
            false => Place { first: 0, stride: 0 },
        });
        if info.mb_type == MbType::IPcm {
            return Ok(());
        }
        // What is there is from an earlier macroblock if none was read for this
        // one.
        if info.cbp_luma == 0 && info.cbp_chroma == 0 && !matches!(info.mb_type, MbType::Intra16x16 { .. }) {
            residual.coded = [0; 3];
        }
        if !info.is_intra() {
            predict_inter(window, state, refs, addr, info, params, (&places, &mut residual.scratch))?;
            for (plane, &place) in places.iter().enumerate().take(format.planes()) {
                add_plane(window, plane, place, info, residual, None);
            }
            return Ok(());
        }
        for (plane, &place) in places.iter().enumerate().take(format.planes()) {
            let rim = Rim::new(window, state, addr, plane, place, params.constrained_intra);
            if plane < format.like_luma() {
                predict_like_luma(window, plane, place, &rim, info, residual)?;
            } else {
                predict_small_chroma(window, plane, place, &rim, info, residual)?;
            }
        }
        Ok(())
    }

    fn filter_row<const INTERLACED: bool>(
        window: &mut Window<INTERLACED, Self>,
        state: &PictureState<INTERLACED>,
        slices: &[SliceFilter],
        row: usize,
    ) {
        deblock::filter_row(window, state, slices, row);
    }
}

/// Predicts an intra macroblock in a plane that is coded like luma, and adds
/// the residual.
fn predict_like_luma<const INTERLACED: bool>(
    window: &mut Window<INTERLACED, Wide>,
    plane: usize,
    place: Place,
    rim: &Rim,
    info: &MbInfo,
    residual: &Residual,
) -> Result<(), Error> {
    let limits @ [grey, most] = window.format.limits(plane);
    if let MbType::Intra16x16 { mode, .. } = info.mb_type {
        if !intra::predict_16x16(&mut window.planes[plane], rim, mode, limits) {
            return Err(unavailable(mode));
        }
        let along = match mode {
            Intra16x16Mode::Vertical => Some(Along::Columns),
            Intra16x16Mode::Horizontal => Some(Along::Rows),
            _ => None,
        };
        add_plane(window, plane, place, info, residual, along);
        return Ok(());
    }
    // Each block is predicted from the finished ones before it.
    let samples = &mut window.planes[plane][..];
    let (coded, flat) = (residual.coded[plane], residual.flat[plane]);
    let blocks = &residual.planes[plane];
    let large = info.transform_8x8;
    for first in (0..16u8).step_by(if large { 4 } else { 1 }) {
        let mode = nxn_mode(info.intra_modes[usize::from(first)])?;
        let (at, bits, predicted) = if large {
            let at = luma_8x8_origin(first / 4);
            (at, 0x0f << first, intra::predict_nxn::<8>(samples, rim, at, mode, grey as u16))
        } else {
            let at = luma_4x4_origin(first);
            (at, 1 << first, intra::predict_nxn::<4>(samples, rim, at, mode, grey as u16))
        };
        if !predicted {
            return Err(unavailable(mode));
        }
        if coded & bits == 0 {
            continue;
        }
        if residual.bypass {
            let (width, start) = (if large { 8 } else { 4 }, 16 * usize::from(first));
            let to = place.from(at.0, at.1);
            let along = match mode {
                IntraNxNMode::Vertical => Some(Along::Columns),
                IntraNxNMode::Horizontal => Some(Along::Rows),
                _ => None,
            };
            let values = &blocks[start..start + width * width];
            Lossless { plane: samples, to, samples: values, width, most }.add(along);
        } else {
            let (plane, coded) = (&mut *samples, coded & bits);
            AddBlocks { plane, to: place, blocks, coded, flat, most, origins: &LUMA_BLOCKS }.add(large);
        }
    }
    Ok(())
}

/// The same for a chroma plane that is smaller.
fn predict_small_chroma<const INTERLACED: bool>(
    window: &mut Window<INTERLACED, Wide>,
    plane: usize,
    place: Place,
    rim: &Rim,
    info: &MbInfo,
    residual: &Residual,
) -> Result<(), Error> {
    let mode = IntraChromaMode::from_id(info.chroma_mode)
        .ok_or_else(|| Error::Decode(format!("chroma mode {}", info.chroma_mode)))?;
    let format = window.format;
    let (_, lines) = format.mb_sizes()[plane];
    let limits = format.limits(plane);
    if !intra::predict_chroma(&mut window.planes[plane], rim, lines, mode, limits) {
        return Err(unavailable(mode));
    }
    let along = match mode {
        IntraChromaMode::Vertical => Some(Along::Columns),
        IntraChromaMode::Horizontal => Some(Along::Rows),
        _ => None,
    };
    add_plane(window, plane, place, info, residual, along);
    Ok(())
}

/// Adds the residual to a plane of a macroblock that is predicted. In a
/// lossless one `along` says how its samples are predicted from each other.
fn add_plane<const INTERLACED: bool>(
    window: &mut Window<INTERLACED, Wide>,
    plane: usize,
    place: Place,
    info: &MbInfo,
    residual: &Residual,
    along: Option<Along>,
) {
    let format = window.format;
    let [_, most] = format.limits(plane);
    let like_luma = plane < format.like_luma();
    let (large, origins) = match like_luma {
        true => (info.transform_8x8, &LUMA_BLOCKS),
        false => (false, &CHROMA_BLOCKS),
    };
    let (coded, flat) = (residual.coded[plane], residual.flat[plane]);
    if coded == 0 {
        return;
    }
    let blocks = &residual.planes[plane];
    let samples = &mut window.planes[plane][..];
    if !residual.bypass {
        AddBlocks { plane: samples, to: place, blocks, coded, flat, most, origins }.add(large);
        return;
    }
    // The samples of all blocks where they belong.
    let (columns, lines) = format.mb_sizes()[plane];
    let mut all = [0; 256];
    let (width, each) = if large { (8, 4) } else { (4, 1) };
    for first in (0..16).step_by(each) {
        if coded >> first & 1 == 0 {
            continue;
        }
        let (x, y) = origins[first];
        for (line, row) in blocks[16 * first..][..width * width].chunks_exact(width).enumerate() {
            all[(y + line) * columns + x..][..width].copy_from_slice(row);
        }
    }
    let samples = Lossless {
        plane: samples,
        to: place,
        samples: &all[..columns * lines],
        width: columns,
        most,
    };
    samples.add(along);
}

/// A plane of a reference picture, and the vector there of a macroblock in the
/// frame or field `part`.
#[inline(always)]
fn from_plane(
    (reference, (x, y)): Source<'_>,
    plane: usize,
    shape: Shape,
    part: Structure,
) -> (WidePlane<'_>, (i32, i32)) {
    // Only samples of 4:2:0 lie elsewhere in the other field.
    let shift = match shape {
        Shape::Chroma(Chroma::Quarter) => chroma_shift(part, reference.part),
        _ => 0,
    };
    (reference.wide(plane), (x, y + shift))
}

/// Predicts all planes of an inter macroblock.
fn predict_inter<const INTERLACED: bool>(
    window: &mut Window<INTERLACED, Wide>,
    state: &PictureState<INTERLACED>,
    refs: [&[RefPicture<'_>]; 2],
    addr: MbAddr,
    info: &MbInfo,
    params: &ReconParams<Scales>,
    (places, scratch): (&[Place; 3], &mut Scratch),
) -> Result<(), Error> {
    let format = window.format;
    let n = &state.neighbours;
    // The line of the field, if this is a field macroblock of a frame.
    let mb_line = 16 * if n.is_field(addr) { n.mb_y(addr) / 2 } else { n.mb_y(addr) };
    let (mb_x, mb_y) = (16 * n.mb_x(addr) as i32, mb_line as i32);
    for_each_motion_rect(info, |rect| {
        let inputs = PredictionInputs::new(refs, addr, &rect.motion, &params.weights)?;
        let combine = match inputs.weights {
            BlockWeights::Plain => [Combine::Plain; 3],
            BlockWeights::Implicit(w0, w1) => {
                let weight = |weight| super::inter::Weight { log2_denom: 5, weight, offset: 0 };
                [Combine::Weighted([w0, w1].map(weight)); 3]
            }
            BlockWeights::Explicit(first, second) => explicit_weights(first, second)
                .map(|weights| weights.map_or(Combine::Plain, Combine::Weighted)),
        };
        for (plane, place) in places.iter().enumerate().take(format.planes()) {
            let (columns, lines) = format.mb_sizes()[plane];
            let shape = match plane < format.like_luma() {
                true => Shape::Luma,
                false => Shape::Chroma(format.chroma),
            };
            let source = |source| from_plane(source, plane, shape, params.structure);
            Prediction {
                plane: &mut window.planes[plane],
                to: place.from(rect.x * columns / 16, rect.y * lines / 16),
                height: rect.height * lines / 16,
                shape,
                at: (mb_x + rect.x as i32, mb_y + rect.y as i32),
                sources: [Some(source(inputs.first)), inputs.second.map(source)],
                combine: combine[plane],
                depth: format.depth(plane),
            }
            .run(rect.width * columns / 16, scratch);
        }
        Ok(())
    })
}
