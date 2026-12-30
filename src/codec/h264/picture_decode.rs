//! Picture-level macroblock decode loop.
//!
//! This is the seam between parsed slice headers and reconstruction. A
//! [`PictureJob`] holds everything one picture needs, worked out beforehand in
//! decoding order: its slices, what each of them predicts from, and shares in
//! the reference pictures. Decoding it touches nothing else, so it can run on
//! any thread while other pictures are decoded.
//!
//! Every macroblock is made available only after its samples exist. The
//! macroblock loop is shared by CABAC and CAVLC through `Entropy`.
//!
//! In a frame of macroblock pairs a slice stands for three: its frame
//! macroblocks predict from frames, those of the top field from fields, and
//! those of the bottom field from the same fields in another order. Each has
//! lists, weights and distances of its own, its [`PartReferences`], and once
//! the kind of a macroblock is known it is decoded like any other.

use std::sync::Arc;
use std::time::Duration;

use super::around::Around;
use super::cabac::{ArithDecoder, ContextState, ContextVariant};
use super::cavlc::Cavlc;
use super::entropy::{Cabac, Entropy};
use super::format::{Common, Format, SampleFormat};
use super::inter::{self, WeightTable};
use super::loopfilter::{self, SliceFilter};
use super::mb::{self, BSubMbType, Lists, MbType, Partitioning};
use super::neighbour::MbAddr;
use super::colocated::{self, Position};
use super::dpb::{Current, Dpb, Reference};
use super::picture::{
    part_name, ColocatedMb, Cropping, Picture, PictureWriter, RefPicture, Structure,
};
use super::poc::Poc;
use super::quarter::LevelScales;
use super::recon::{
    self, ImplicitWeights, PredictionWeights, ReconParams, Residual, ScalingLists,
};
use super::slice::{PictureConfig, Slice, SliceInfo, SliceKind};
use super::state::{MbInfo, PictureState, DC_PRED_MODE, NO_REF};
use super::syntax::MbContext;
use super::wide::output::Wanted;
use super::wide::residual::FullContexts;
use super::wide::Wide;
use super::window::{Finished, Window};
use crate::codec::ffv1::AnyPicture;
use crate::codec::frame_threads::Stop;
use crate::Error;

/// What one slice predicts from.
#[derive(Debug, Default)]
pub struct SliceReferences {
    /// Its only entry, unless this is a frame of macroblock pairs. Then its
    /// frame macroblocks have the first one, and those of the top and bottom
    /// field the others.
    parts: Vec<PartReferences>,
}

/// What the macroblocks of a slice predict from that cover lines of the whole
/// frame, or those that cover lines of one of its fields.
#[derive(Debug)]
struct PartReferences {
    part: Structure,
    /// Reference lists 0 and 1.
    lists: [Vec<Reference>; 2],
    weights: PredictionWeights,
    /// Temporal scale for each list 0 entry, `None` when `td` is 0 or the entry
    /// is a long-term reference. Empty when the slice does not use temporal
    /// direct prediction.
    scales: Vec<Option<i32>>,
    /// Whether the first picture of list 1 is a short-term reference.
    colocated_is_short_term: bool,
    /// The field of the first picture of list 1 whose order count is closest
    /// to that of the slice's picture.
    colocated_field: Structure,
}

impl SliceReferences {
    /// Builds the slice's reference lists from the pictures `dpb` holds now.
    /// `poc` has the order counts of the slice's picture.
    pub fn new(slice: &Slice, dpb: &Dpb, poc: &Poc) -> Result<Self, Error> {
        let current = Current {
            frame_num: slice.info.frame_num,
            structure: slice.info.structure,
            poc: poc.decoding,
        };
        let active = [slice.info.num_ref_idx_l0, slice.info.num_ref_idx_l1];
        let lists = match slice.info.kind {
            SliceKind::B => {
                let mods = slice.list_mods.each_ref().map(Vec::as_slice);
                dpb.b_lists(current, mods, active)?
            }
            SliceKind::P => [
                dpb.p_list(current, &slice.list_mods[0], active[0])?,
                Vec::new(),
            ],
            SliceKind::I => [Vec::new(), Vec::new()],
        };
        let whole = PartReferences::new(slice, dpb, slice.info.structure, poc.decoding, lists);
        let mut parts = vec![whole];
        if slice.info.is_in_pairs() {
            for field in [Structure::Top, Structure::Bottom] {
                // 8.4.2.1: of every frame first the field with the lines of
                // the macroblock.
                let lists = parts[0].lists.each_ref().map(|list| {
                    let fields = |&entry: &Reference| {
                        [field, field.opposite()].map(|part| Reference { part, ..entry })
                    };
                    list.iter().flat_map(fields).collect()
                });
                let poc = poc.decoding_fields[field.parity()];
                parts.push(PartReferences::new(slice, dpb, field, poc, lists));
            }
        }
        Ok(Self { parts })
    }
}

impl PartReferences {
    /// `curr_poc` is the order count of `part` of the slice's picture.
    fn new(
        slice: &Slice,
        dpb: &Dpb,
        part: Structure,
        curr_poc: i64,
        lists: [Vec<Reference>; 2],
    ) -> Self {
        // Order counts only matter for short-term references.
        let pocs = lists.each_ref().map(|list| -> Vec<Option<i64>> {
            list.iter()
                .map(|&entry| (!entry.long_term).then(|| dpb.poc(entry)))
                .collect()
        });
        let weights = if let Some(tables) = &slice.weights {
            PredictionWeights::Explicit(match part == slice.info.structure {
                true => tables.clone(),
                false => tables.each_ref().map(WeightTable::for_fields),
            })
        } else if slice.info.kind == SliceKind::B && slice.info.weighted_bipred_idc == 2 {
            PredictionWeights::Implicit(ImplicitWeights::new(
                curr_poc,
                pocs.each_ref().map(Vec::as_slice),
            ))
        } else {
            PredictionWeights::None
        };
        let scales = match lists[1].first() {
            Some(&second) if !slice.info.direct_spatial => {
                let second = dpb.poc(second);
                pocs[0]
                    .iter()
                    .map(|&first| super::direct::temporal_scale(curr_poc, first?, second))
                    .collect()
            }
            _ => Vec::new(),
        };
        let colocated = lists[1].first();
        let distances = colocated
            .map_or([0; 2], |&entry| dpb.field_pocs(entry).map(|poc| poc.abs_diff(curr_poc)));
        Self {
            part,
            weights,
            scales,
            colocated_is_short_term: colocated.is_some_and(|entry| !entry.long_term),
            colocated_field: match distances[0] < distances[1] {
                true => Structure::Top,
                false => Structure::Bottom,
            },
            lists,
        }
    }
}

/// A list entry as one number, which deblocking compares: it wants to know
/// whether two blocks have the same pictures, and two indices can name the
/// same one. `NO_REF` stands for a picture that is not there.
fn reference_code<const INTERLACED: bool>(entry: &Reference) -> Result<i8, Error> {
    if entry.is_missing {
        return Ok(NO_REF);
    }
    let code = match INTERLACED {
        true => 4 * entry.position + usize::from(entry.part.mask()),
        false => entry.position,
    };
    i8::try_from(code).map_err(|_| Error::Decode("reference picture position exceeds i8".into()))
}

/// One picture, ready to be decoded.
#[derive(Debug)]
pub struct PictureJob {
    pub config: PictureConfig,
    /// Whether this is a whole frame or one field.
    pub structure: Structure,
    pub pts: Duration,
    pub slices: Arc<Vec<Slice>>,
    /// What each slice predicts from, up to the first that could not be worked
    /// out.
    pub slice_references: Vec<SliceReferences>,
    /// Why it could not be for the slice after those. The slices before it
    /// are decoded first, since an error in one of them comes first too.
    pub broken: Option<Error>,
    /// The pictures of the decoded picture buffer, in its order, from when
    /// this job was made. The buffer itself has moved on by the time the job
    /// runs.
    pub references: Vec<Picture>,
    /// Publishes this picture for others, if it is a reference picture.
    pub writer: Option<PictureWriter>,
    /// What to make of the samples.
    pub wanted: Wanted,
    /// Test hook: panic after all slices are decoded, when most rows are
    /// published and the last ones are not.
    #[cfg(test)]
    pub panics: bool,
}

/// The buffers pictures are decoded in, kept for the next one. Those a stream
/// has no use for stay empty.
#[derive(Debug, Default)]
pub struct Workspace {
    common: Sizes<Common>,
    wide: Sizes<Wide>,
}

/// The buffers for pictures of a format.
#[derive(Debug)]
struct Sizes<F: Format> {
    progressive: Option<Buffers<false, F>>,
    /// For the frames and the fields of interlaced video.
    frames: Option<Buffers<true, F>>,
    fields: Option<Buffers<true, F>>,
}

impl<F: Format> Default for Sizes<F> {
    fn default() -> Self {
        Self { progressive: None, frames: None, fields: None }
    }
}

#[derive(Debug)]
struct Buffers<const INTERLACED: bool, F: Format> {
    window: Window<INTERLACED, F>,
    state: PictureState<INTERLACED>,
}

impl<const INTERLACED: bool, F: Format> Buffers<INTERLACED, F> {
    fn new(format: F, width_mbs: usize, height_mbs: usize, pairs: bool) -> Self {
        Self {
            window: Window::with_step(format, width_mbs, height_mbs, if pairs { 2 } else { 1 }),
            state: match pairs {
                true => PictureState::sliding_in_pairs(width_mbs, height_mbs),
                false => PictureState::sliding(width_mbs, height_mbs),
            },
        }
    }
}

/// How the macroblocks of a format are read, reconstructed and filtered.
///
/// The luma quantiser is counted from the finest one there is everywhere here,
/// see [`SampleFormat::qp_offset`].
pub(super) trait Canvas: Format {
    /// The scaling lists in the form reconstruction wants them.
    type Scales: std::fmt::Debug;
    /// The coefficients of a macroblock.
    type Residual: Default;

    /// Whether chroma has intra modes and coded block patterns of its own. It
    /// has not if there is none, or if it is coded like luma.
    fn has_small_chroma(self) -> bool;

    /// How far the luma quantiser goes below 0.
    fn below_zero(self) -> u8;

    /// For how many of the macroblocks of a picture CAVLC has to keep counts of
    /// chroma blocks apart from the others: none or all.
    fn own_counts(macroblocks: usize) -> usize;

    fn scales(self, lists: &ScalingLists, field: bool) -> Self::Scales;

    /// The CABAC contexts at the start of a slice that only 4:4:4 has.
    fn full_contexts(
        self,
        _luma: &ContextState,
        _variant: ContextVariant,
        _qp: i32,
    ) -> Option<Box<FullContexts>> {
        None
    }

    /// Reads the samples of an `I_PCM` macroblock into the picture.
    fn read_samples<const INTERLACED: bool, E: Entropy>(
        window: &mut Window<INTERLACED, Self>,
        state: &PictureState<INTERLACED>,
        addr: MbAddr,
        entropy: &mut E,
    ) -> Result<(), Error>;

    /// Reads the coefficients, see [`Entropy::residual`].
    fn read_residual<const INTERLACED: bool, E: Entropy>(
        self,
        entropy: &mut E,
        around: &Around<'_, INTERLACED>,
        info: &mut MbInfo,
        params: &ReconParams<Self::Scales>,
        out: &mut Self::Residual,
    ) -> Result<(), Error>;

    /// Predicts a macroblock and adds the residual, see [`recon::reconstruct`].
    fn reconstruct<const INTERLACED: bool>(
        window: &mut Window<INTERLACED, Self>,
        state: &PictureState<INTERLACED>,
        refs: [&[RefPicture<'_>]; 2],
        addr: MbAddr,
        info: &MbInfo,
        residual: &mut Self::Residual,
        params: &ReconParams<Self::Scales>,
    ) -> Result<(), Error>;

    /// Filters a row, see [`loopfilter::filter_row`].
    fn filter_row<const INTERLACED: bool>(
        window: &mut Window<INTERLACED, Self>,
        state: &PictureState<INTERLACED>,
        slices: &[SliceFilter],
        row: usize,
    );
}

impl Canvas for Common {
    type Scales = LevelScales;
    type Residual = Residual;

    #[inline(always)]
    fn has_small_chroma(self) -> bool {
        true
    }

    #[inline(always)]
    fn below_zero(self) -> u8 {
        0
    }

    fn own_counts(_macroblocks: usize) -> usize {
        0
    }

    fn scales(self, lists: &ScalingLists, field: bool) -> LevelScales {
        LevelScales::new(lists, field)
    }

    fn read_samples<const INTERLACED: bool, E: Entropy>(
        window: &mut Window<INTERLACED>,
        state: &PictureState<INTERLACED>,
        addr: MbAddr,
        entropy: &mut E,
    ) -> Result<(), Error> {
        let raw = entropy.raw_block(addr)?;
        recon::write_pcm(window, state, addr, &raw);
        Ok(())
    }

    #[inline(always)]
    fn read_residual<const INTERLACED: bool, E: Entropy>(
        self,
        entropy: &mut E,
        around: &Around<'_, INTERLACED>,
        info: &mut MbInfo,
        params: &ReconParams,
        out: &mut Residual,
    ) -> Result<(), Error> {
        entropy.residual(around, info, params, out)
    }

    #[inline(always)]
    fn reconstruct<const INTERLACED: bool>(
        window: &mut Window<INTERLACED>,
        state: &PictureState<INTERLACED>,
        refs: [&[RefPicture<'_>]; 2],
        addr: MbAddr,
        info: &MbInfo,
        residual: &mut Residual,
        params: &ReconParams,
    ) -> Result<(), Error> {
        recon::reconstruct(window, state, refs, addr, info, residual, params)
    }

    #[inline(always)]
    fn filter_row<const INTERLACED: bool>(
        window: &mut Window<INTERLACED>,
        state: &PictureState<INTERLACED>,
        slices: &[SliceFilter],
        row: usize,
    ) {
        loopfilter::filter_row(window, state, slices, row);
    }
}

impl PictureJob {
    /// Decodes the picture and returns it cropped to its display rectangle. A
    /// field comes out as a frame of half the height.
    ///
    /// Rows are published while it runs. If it fails, the rows that are
    /// missing are published grey when the job is dropped.
    pub fn run(self, workspace: &mut Workspace, stop: &Stop) -> Result<AnyPicture, Error> {
        let format = self.config.format;
        if format.is_common() {
            let (pts, wanted) = (self.pts, self.wanted);
            let whole = Part { format: Common, colour_plane: 0 };
            let (finished, concealed) = self.run_as(whole, &mut workspace.common, stop)?;
            return Ok(wanted.of_frame(finished.into_frame(pts, concealed)));
        }
        self.run_wide(format, &mut workspace.wide, stop)
    }

    /// Decodes a picture of any format but the common one.
    fn run_wide(
        mut self,
        format: SampleFormat,
        buffers: &mut Sizes<Wide>,
        stop: &Stop,
    ) -> Result<AnyPicture, Error> {
        let (pts, wanted, is_field) = (self.pts, self.wanted, self.structure != Structure::Frame);
        let (size, planes, concealed) = if format.separate {
            // Three grey pictures, one after the other.
            let writers = match self.writer.take() {
                Some(writer) => writer.into_planes(),
                None => [None, None, None],
            };
            let mut planes: [Vec<u16>; 3] = Default::default();
            let (mut size, mut concealed) = ((0, 0), 0);
            let mut broken = self.broken.take();
            let mut references = self.slice_references.into_iter().map(Some).collect::<Vec<_>>();
            for (colour_plane, writer) in writers.into_iter().enumerate() {
                let own = |slice: &Slice| slice.info.colour_plane == colour_plane;
                let job = PictureJob {
                    slices: Arc::clone(&self.slices),
                    slice_references: references
                        .iter_mut()
                        .zip(self.slices.iter())
                        .map(|(references, slice)| references.take_if(|_| own(slice)))
                        .map(|references| references.unwrap_or_default())
                        .collect(),
                    broken: if colour_plane == 2 { broken.take() } else { None },
                    references: self.references.clone(),
                    writer,
                    #[cfg(test)]
                    panics: self.panics && colour_plane == 2,
                    ..self
                };
                let part = Part { format: Wide::new(format, colour_plane), colour_plane };
                let (finished, missing) = job.run_as(part, buffers, stop)?;
                let (width, height, [plane, ..]) = finished.into_planes();
                (size, planes[colour_plane]) = ((width, height), plane);
                concealed += missing;
            }
            (size, planes, concealed.div_ceil(3))
        } else {
            let whole = Part { format: Wide::new(format, 0), colour_plane: 0 };
            let (finished, concealed) = self.run_as(whole, buffers, stop)?;
            let (width, height, planes) = finished.into_planes();
            ((width, height), planes, concealed)
        };
        let picture = super::wide::output::planar(format, size, planes, pts, concealed);
        // The other field is still to be woven into this one.
        Ok(if is_field { AnyPicture::Whole(picture) } else { wanted.of_planar(picture) })
    }

    /// Decodes the picture, or one plane of it, in buffers for its format.
    /// Returns its samples and how many macroblocks are missing.
    fn run_as<F: Canvas>(
        self,
        part: Part<F>,
        workspace: &mut Sizes<F>,
        stop: &Stop,
    ) -> Result<(Finished<F>, u32), Error> {
        let is_field = self.structure != Structure::Frame;
        let PictureConfig { width_mbs, height_mbs, crop, pairs, .. } = self.config;
        let (height_mbs, crop) = match is_field {
            true => (height_mbs / 2, crop.of_field()),
            false => (height_mbs, crop),
        };
        if !self.config.interlaced {
            let buffers = &mut workspace.progressive;
            return self.run_in(
                buffers.get_or_insert_with(|| {
                    Buffers::new(part.format, width_mbs, height_mbs, false)
                }),
                part,
                crop,
                stop,
            );
        }
        let buffers = match is_field {
            true => &mut workspace.fields,
            false => &mut workspace.frames,
        };
        self.run_in(
            buffers.get_or_insert_with(|| {
                Buffers::new(part.format, width_mbs, height_mbs, pairs && !is_field)
            }),
            part,
            crop,
            stop,
        )
    }

    /// Decodes the picture in `buffers`, which have its size.
    fn run_in<const INTERLACED: bool, F: Canvas>(
        self,
        buffers: &mut Buffers<INTERLACED, F>,
        Part { format, colour_plane }: Part<F>,
        crop: Cropping,
        stop: &Stop,
    ) -> Result<(Finished<F>, u32), Error> {
        let Self {
            config: _,
            structure: _,
            pts: _,
            slices,
            slice_references,
            broken,
            references,
            writer,
            wanted: _,
            #[cfg(test)]
            panics,
        } = self;
        let Buffers { window, state } = buffers;
        // The buffers were made for another plane of the same size.
        window.format = format;
        let (width_mbs, height_mbs) = (state.neighbours.width_mbs(), state.neighbours.height_mbs());
        window.begin_picture();
        state.begin_picture();
        let mut decoder = PictureDecoder {
            window,
            state,
            references: &references,
            colour_plane,
            filters: SliceFilter::of_slices(
                slices.iter().map(|slice| (slice.info.deblocking, slice.info.chroma_qp_offset)),
            ),
            finished: Finished::of(format, (width_mbs, height_mbs), crop, writer),
            concealed_macroblocks: 0,
            stop,
        };
        // For each slice, the first row any later slice starts in.
        let mut open_from = vec![usize::MAX; slices.len()];
        for later in (1..slices.len()).rev() {
            let info = &slices[later].info;
            // Those of other planes do not write here.
            let own = info.colour_plane == colour_plane;
            let row = if own { info.first_mb / width_mbs } else { usize::MAX };
            open_from[later - 1] = open_from[later].min(row);
        }
        for (slice_id, references) in slice_references.into_iter().enumerate() {
            let slice = &slices[slice_id];
            if slice.info.colour_plane != colour_plane {
                continue;
            }
            decoder.decode_slice(slice, slice_id as u32, references, open_from[slice_id])?;
        }
        if let Some(error) = broken {
            return Err(error);
        }
        #[cfg(test)]
        assert!(!panics, "a test asked for this panic");
        decoder.finish_rest()?;
        Ok((decoder.finished, decoder.concealed_macroblocks))
    }
}

/// The part of a picture that is decoded in one go: all of it, or one plane if
/// they are coded apart.
#[derive(Debug, Clone, Copy)]
struct Part<F> {
    format: F,
    colour_plane: usize,
}

/// A picture while its slices are being decoded.
struct PictureDecoder<'a, const INTERLACED: bool, F: Format> {
    window: &'a mut Window<INTERLACED, F>,
    state: &'a mut PictureState<INTERLACED>,
    references: &'a [Picture],
    /// See [`Part`].
    colour_plane: usize,
    /// Deblocking settings per slice, in slice-id order.
    filters: Vec<SliceFilter>,
    finished: Finished<F>,
    concealed_macroblocks: u32,
    stop: &'a Stop,
}

impl<const INTERLACED: bool, F: Canvas> PictureDecoder<'_, INTERLACED, F> {
    /// Decodes one slice into this picture. `slice_id` is its place among the
    /// picture's slices; it is used by availability derivation. No later slice
    /// starts above macroblock row `open_from`.
    fn decode_slice(
        &mut self,
        slice: &Slice,
        slice_id: u32,
        references: SliceReferences,
        open_from: usize,
    ) -> Result<(), Error> {
        let (format, colour_plane) = (self.window.format, self.colour_plane);
        let pictures = self.references;
        let parts: Result<_, Error> = references
            .parts
            .into_iter()
            .map(|references| {
                PartContext::new::<INTERLACED, F>(format, slice, references, pictures, colour_plane)
            })
            .collect();
        let context = SliceContext {
            slice,
            slice_id,
            open_from,
            parts: parts?,
        };
        if slice.info.cabac {
            let d = ArithDecoder::new_at_bit(&slice.data, slice.bit_offset as usize)
                .ok_or_else(|| Error::Decode("truncated CABAC slice".into()))?;
            let variant = match slice.info.kind {
                SliceKind::I => ContextVariant::Intra,
                SliceKind::P | SliceKind::B => ContextVariant::Inter {
                    cabac_init_idc: slice.info.cabac_init_idc,
                },
            };
            let qp = i32::from(slice.info.slice_qp) - i32::from(format.below_zero());
            let cx = ContextState::new(variant, qp);
            let full = format.full_contexts(&cx, variant, qp);
            self.decode_macroblocks(&mut Cabac::new(d, cx, full), &context)
        } else {
            let bits = super::cavlc::Bits::new(&slice.data, slice.bit_offset)?;
            let macroblocks = self.state.neighbours.len();
            let counts = self.state.take_counts(macroblocks, F::own_counts(macroblocks));
            let mut entropy = Cavlc::new(bits, counts);
            let result = self.decode_macroblocks(&mut entropy, &context);
            self.state.put_counts(entropy.into_counts());
            result
        }
    }

    /// Decodes the macroblocks of one slice in stream order.
    fn decode_macroblocks<E: Entropy>(
        &mut self,
        entropy: &mut E,
        context: &SliceContext<'_, F::Scales>,
    ) -> Result<(), Error> {
        let slice = &context.slice.info;
        let mut scratch = Scratch::new(slice.slice_qp);
        if self.state.neighbours.in_pairs() {
            self.decode_pairs(entropy, context, &mut scratch)?;
            return entropy.finish();
        }
        for addr in slice.first_mb..self.state.neighbours.len() {
            let x = self.state.neighbours.mb_x(addr);
            if x == 0 || addr == slice.first_mb {
                self.enter_row(self.state.neighbours.mb_y(addr), context.open_from)?;
            }
            self.state.begin_macroblock(addr, context.slice_id);
            let around = Around::new(self.state, addr);
            let skip = is_skipped(&around, entropy, slice, &scratch.placeholder)?;
            decode_one(self.window, &around, entropy, slice, &context.parts[0], skip, &mut scratch)?;
            self.state.put(addr, context.slice_id, scratch.info);
            if entropy.slice_ends()? {
                break;
            }
        }
        entropy.finish()
    }

    /// The same for a frame of macroblock pairs, spec 7.3.4.
    fn decode_pairs<E: Entropy>(
        &mut self,
        entropy: &mut E,
        context: &SliceContext<'_, F::Scales>,
        scratch: &mut Scratch<F::Residual>,
    ) -> Result<(), Error> {
        let slice = &context.slice.info;
        let width = self.state.neighbours.width_mbs();
        let mut pair = slice.first_mb;
        while pair < self.state.neighbours.len() {
            let x = self.state.neighbours.mb_x(pair);
            if x == 0 || pair == slice.first_mb {
                self.enter_row(self.state.neighbours.mb_y(pair), context.open_from)?;
            }
            self.state.neighbours.begin_pair(pair, context.slice_id);
            let lower = pair + width;
            let mut skips = |state: &PictureState<INTERLACED>, addr| {
                is_skipped(&Around::new(state, addr), entropy, slice, &scratch.placeholder)
            };
            let upper_skipped = skips(self.state, pair)?;
            let mut lower_skipped = false;
            if upper_skipped {
                // What kind of pair this is comes with the first macroblock
                // that is not skipped, and the upper one has to know. The
                // lower one looks at the upper one for its context.
                self.state.put(pair, context.slice_id, scratch.placeholder);
                lower_skipped = skips(self.state, lower)?;
            }
            // If both are, it stays what its neighbours suggest.
            if !(upper_skipped && lower_skipped) {
                let around = self.state.neighbours.field_pairs_around(pair);
                let field = entropy.field_pair(around)?;
                self.state.neighbours.set_field(pair, field);
            }
            let parts = match self.state.neighbours.is_field(pair) {
                true => [&context.parts[1], &context.parts[2]],
                false => [&context.parts[0]; 2],
            };
            let around = Around::new(self.state, pair);
            decode_one(self.window, &around, entropy, slice, parts[0], upper_skipped, scratch)?;
            self.state.put(pair, context.slice_id, scratch.info);
            let around = Around::new(self.state, lower);
            if !upper_skipped {
                lower_skipped = is_skipped(&around, entropy, slice, &scratch.placeholder)?;
            }
            decode_one(self.window, &around, entropy, slice, parts[1], lower_skipped, scratch)?;
            self.state.put(lower, context.slice_id, scratch.info);
            if entropy.slice_ends()? {
                break;
            }
            pair = if x + 1 == width { lower + 1 } else { pair + 1 };
        }
        Ok(())
    }

    /// Gets ready to decode macroblock row `row`: finishes the rows above it
    /// that nothing can change any more, and makes room.
    ///
    /// Rows from `open_from` on stay, because a later slice starts there. If
    /// `row` is below that, the slice being decoded has run into a later one
    /// or the slices are out of order, and the rest of the picture has to be
    /// held until all slices are decoded. See [`super::window`].
    fn enter_row(&mut self, row: usize, open_from: usize) -> Result<(), Error> {
        self.stop.check()?;
        if self.window.holds(row) {
            return Ok(());
        }
        while self.window.first_row() < row.min(open_from) {
            self.finish_first_row();
        }
        if !self.window.holds(row) {
            self.window.grow();
            self.state.grow();
        }
        Ok(())
    }

    /// Finishes the first row of the window and moves on to the next one.
    fn finish_first_row(&mut self) {
        self.window.keep_unfiltered();
        self.window.restore_filtered();
        self.finish_rows(self.window.first_row());
        self.window.slide();
        self.state.slide();
    }

    /// Finishes every row that is left once all slices are decoded.
    fn finish_rest(&mut self) -> Result<(), Error> {
        let height = self.state.neighbours.height_mbs();
        while !self.window.holds(height - 1) {
            self.stop.check()?;
            self.finish_first_row();
        }
        self.window.restore_filtered();
        for first in (self.window.first_row()..height).step_by(self.window.step()) {
            self.stop.check()?;
            self.finish_rows(first);
        }
        Ok(())
    }

    /// Conceals, deblocks and hands on one reconstructed row, or the two of a
    /// row of macroblock pairs.
    fn finish_rows(&mut self, first: usize) {
        let neighbours = &self.state.neighbours;
        let rows = first..first + self.window.step();
        for row in rows.clone() {
            self.concealed_macroblocks += self.window.grey_unclaimed(row, neighbours);
        }
        F::filter_row(self.window, self.state, &self.filters, first);
        for row in rows {
            let width = neighbours.width_mbs();
            let addrs = row * width..(row + 1) * width;
            let motion = addrs
                .clone()
                .map(|addr| colocated_motion(self.state, self.references, addr));
            let pairs = if neighbours.in_pairs() && row == first { addrs } else { 0..0 };
            let field_pairs = pairs.map(|pair| neighbours.is_field(pair));
            self.finished.take_row(self.window, row, motion, field_pairs);
        }
    }
}

/// Everything that stays the same for the macroblocks of one slice.
struct SliceContext<'a, S> {
    slice: &'a Slice,
    slice_id: u32,
    open_from: usize,
    /// As in [`SliceReferences`].
    parts: Vec<PartContext<'a, S>>,
}

/// Everything that stays the same for those macroblocks of a slice that cover
/// lines of the same field, or of the frame.
struct PartContext<'a, S> {
    params: ReconParams<S>,
    lists: [Vec<RefPicture<'a>>; 2],
    /// The same lists as [`reference_code`] has them.
    codes: [Vec<i8>; 2],
    /// How many entries of each list the stream can choose from.
    num_ref_idx: [usize; 2],
    direct: DirectContext<'a>,
}

impl<'a, S> PartContext<'a, S> {
    fn new<const INTERLACED: bool, F: Canvas<Scales = S>>(
        format: F,
        slice: &Slice,
        references: PartReferences,
        pictures: &'a [Picture],
        colour_plane: usize,
    ) -> Result<Self, Error> {
        let PartReferences {
            part,
            lists: entries,
            weights,
            scales,
            colocated_is_short_term,
            colocated_field,
        } = references;
        // Some of these are not there. A macroblock that refers to one is an
        // error, but the list has to keep its length.
        let lists = entries.each_ref().map(|list| -> Vec<RefPicture<'_>> {
            list.iter()
                .map(|entry| RefPicture {
                    picture: pictures[entry.position].colour_plane(colour_plane),
                    part: entry.part,
                })
                .collect()
        });
        let codes = |list: &[Reference]| -> Result<Vec<i8>, Error> {
            list.iter().map(reference_code::<INTERLACED>).collect()
        };
        // The slice counts frames if it is one.
        let entries_each = if part == slice.info.structure { 1 } else { 2 };
        Ok(Self {
            params: ReconParams {
                scales: format.scales(&slice.scaling, INTERLACED && part != Structure::Frame),
                chroma_qp_offset: slice.info.chroma_qp_offset,
                constrained_intra: slice.info.constrained_intra,
                structure: part,
                weights,
            },
            codes: [codes(&entries[0])?, codes(&entries[1])?],
            num_ref_idx: [slice.info.num_ref_idx_l0, slice.info.num_ref_idx_l1]
                .map(|entries| entries * entries_each),
            direct: DirectContext {
                part,
                colocated: lists[1].first().copied(),
                list0_ids: lists[0]
                    .iter()
                    .map(|entry| match INTERLACED {
                        true => entry.name(),
                        false => entry.picture.id,
                    })
                    .collect(),
                scales,
                colocated_is_short_term,
                colocated_field,
            },
            lists,
        })
    }
}

/// What one macroblock of a slice leaves for the next one.
struct Scratch<R> {
    qp: u8,
    /// One for the whole slice: every coded block fills its own part of it,
    /// and reconstruction ignores uncoded blocks, so clearing all of it for
    /// every macroblock is wasted work.
    residual: R,
    /// The macroblock being decoded. Filled in place, because it is big enough
    /// for copies to show.
    info: MbInfo,
    /// Stands for a macroblock nothing is known about yet.
    placeholder: MbInfo,
}

impl<R: Default> Scratch<R> {
    fn new(qp: u8) -> Self {
        Self {
            qp,
            residual: R::default(),
            info: MbInfo::skipped(),
            placeholder: MbInfo::skipped(),
        }
    }
}

/// Decodes and reconstructs a macroblock that covers lines of `part`. What is
/// left of it for others is then in `scratch.info`.
#[inline(always)]
fn decode_one<const INTERLACED: bool, F: Canvas, E: Entropy>(
    window: &mut Window<INTERLACED, F>,
    around: &Around<'_, INTERLACED>,
    entropy: &mut E,
    slice: &SliceInfo,
    part: &PartContext<'_, F::Scales>,
    skip: bool,
    scratch: &mut Scratch<F::Residual>,
) -> Result<(), Error> {
    let Scratch { qp, residual, info, .. } = scratch;
    let addr = around.addr;
    decode_macroblock(window, around, part, entropy, *qp, slice, residual, skip, info)?;
    if info.mb_type != MbType::IPcm {
        *qp = info.qp;
    }
    if !info.is_intra() {
        info.pieces = info.motion_pieces();
    }
    F::reconstruct(
        window,
        around.state,
        [part.lists[0].as_slice(), part.lists[1].as_slice()],
        addr,
        info,
        residual,
        &part.params,
    )
    .map_err(|error| Error::Decode(format!("macroblock {addr} {info:?}: {error}")))?;
    for (list, codes) in part.codes.iter().enumerate() {
        let indices = info.ref_idx[list];
        // Most macroblocks have one index for all of a list, or none.
        info.ref_pic[list] = if indices == [NO_REF; 4] {
            indices
        } else if indices == [indices[0]; 4] {
            [picture_code(codes, list, indices[0], addr)?; 4]
        } else {
            let mut found = [NO_REF; 4];
            for (found, index) in found.iter_mut().zip(indices) {
                if index != NO_REF {
                    *found = picture_code(codes, list, index, addr)?;
                }
            }
            found
        };
    }
    Ok(())
}

/// The picture that reference index `index` of a list stands for.
fn picture_code(codes: &[i8], list: usize, index: i8, addr: MbAddr) -> Result<i8, Error> {
    let code = codes.get(index as usize).copied();
    code.filter(|&code| code != NO_REF).ok_or_else(|| {
        Error::Decode(format!(
            "macroblock {addr} references index {index}, which is not in list {list}"
        ))
    })
}

/// Reads whether a macroblock is skipped.
#[inline(always)]
fn is_skipped<const INTERLACED: bool, E: Entropy>(
    around: &Around<'_, INTERLACED>,
    entropy: &mut E,
    slice: &SliceInfo,
    placeholder: &MbInfo,
) -> Result<bool, Error> {
    if slice.kind == SliceKind::I {
        return Ok(false);
    }
    let c =
        MbContext { around, cur: placeholder, constrained_intra: slice.constrained_intra };
    entropy.skipped(&c, slice.kind == SliceKind::B)
}

#[allow(clippy::too_many_arguments)]
fn decode_macroblock<const INTERLACED: bool, F: Canvas, E: Entropy>(
    picture: &mut Window<INTERLACED, F>,
    around: &Around<'_, INTERLACED>,
    part: &PartContext<'_, F::Scales>,
    entropy: &mut E,
    qp: u8,
    slice: &SliceInfo,
    residual: &mut F::Residual,
    skip: bool,
    info: &mut MbInfo,
) -> Result<(), Error> {
    let SliceInfo {
        kind,
        transform_8x8_enabled: allow_8x8,
        ..
    } = *slice;
    let PartContext {
        params,
        num_ref_idx,
        direct: direct_context,
        ..
    } = part;
    let &Around { state, addr, .. } = around;
    let format = picture.format;
    let field = INTERLACED && params.structure != Structure::Frame;
    if skip {
        if kind == SliceKind::B {
            *info = MbInfo::new(MbType::BSkip, qp);
            info.field = field;
            apply_direct(around, info, slice, direct_context, 0x0f)?;
            return Ok(());
        }
        *info = MbInfo::skipped();
        info.field = field;
        info.qp = qp;
        let mv = skip_mv(around, info);
        info.fill_motion(0, 0, 0, 16, 16, [mv.0 as i16, mv.1 as i16]);
        return Ok(());
    }
    let ty = {
        // Nothing is known about it yet, and nothing here asks.
        let c = MbContext { around, cur: info, constrained_intra: params.constrained_intra };
        entropy.mb_type(&c, kind)?
    };
    if ty == MbType::IPcm {
        F::read_samples(picture, state, addr, entropy)?;
        // Deblocking takes its quantiser for 0.
        *info = MbInfo::new(MbType::IPcm, format.below_zero());
        info.field = field;
        return Ok(());
    }
    *info = MbInfo::new(ty, qp);
    info.field = field;
    if ty == MbType::BDirect16x16 {
        apply_direct(around, info, slice, direct_context, 0x0f)?;
    }
    if let MbType::Intra16x16 {
        cbp_luma,
        cbp_chroma,
        ..
    } = ty
    {
        info.cbp_luma = cbp_luma;
        info.cbp_chroma = cbp_chroma;
    }
    if info.is_intra() {
        // For I_NxN, transform_size_8x8_flag precedes mb_pred in the
        // bitstream. It selects whether mb_pred contains four 8x8 modes
        // or sixteen 4x4 modes, so it must be read before decode_intra.
        if allow_8x8 && ty == MbType::IntraNxN {
            let c = MbContext { around, cur: info, constrained_intra: params.constrained_intra };
            info.transform_8x8 = entropy.transform_size_8x8(&c)?;
        }
        let use_8x8 = info.transform_8x8;
        decode_intra(
            entropy,
            around,
            info,
            params.constrained_intra,
            use_8x8,
            format.has_small_chroma(),
        )?;
    }
    let mut sub_block_smaller_than_8x8 = false;
    match ty {
        MbType::Inter(shape) => {
            sub_block_smaller_than_8x8 = decode_inter(
                entropy,
                around,
                info,
                shape,
                num_ref_idx[0],
            )?;
        }
        MbType::InterB { shape, lists } => {
            sub_block_smaller_than_8x8 = decode_inter_b(
                entropy,
                around,
                info,
                shape,
                Some(lists),
                *num_ref_idx,
                slice,
                direct_context,
            )?;
        }
        MbType::InterB8x8 => {
            sub_block_smaller_than_8x8 = decode_inter_b(
                entropy,
                around,
                info,
                Partitioning::P8x8,
                None,
                *num_ref_idx,
                slice,
                direct_context,
            )?;
        }
        _ => {}
    }
    if ty.has_coded_block_pattern() {
        let c = MbContext { around, cur: info, constrained_intra: params.constrained_intra };
        let (l, ch) = entropy.coded_block_pattern(&c, format.has_small_chroma())?;
        info.cbp_luma = l;
        info.cbp_chroma = ch;
    }
    // Spec 7.3.5: `transform_size_8x8_flag` is absent whenever a
    // sub-partition is smaller than 8x8.
    let direct_stops_flag = !slice.direct_8x8_inference && info.direct != 0;
    if allow_8x8
        && matches!(
            ty,
            MbType::Inter(_)
                | MbType::InterB { .. }
                | MbType::InterB8x8
                | MbType::BDirect16x16
        )
        && info.cbp_luma != 0
        && !sub_block_smaller_than_8x8
        && !direct_stops_flag
    {
        let c = MbContext { around, cur: info, constrained_intra: params.constrained_intra };
        info.transform_8x8 = entropy.transform_size_8x8(&c)?;
    }
    if info.cbp_luma != 0 || info.cbp_chroma != 0 || matches!(ty, MbType::Intra16x16 { .. }) {
        // `mb_qp_delta` changes context after a non-zero delta in the
        // preceding macroblock of this slice. `before` also excludes
        // the macroblock before `first_mb_in_slice`, whose inferred
        // previous delta is zero.
        let previous_was_nonzero = state
            .neighbours
            .before(addr)
            .is_some_and(|before| state.get(before).qp_delta_nonzero);
        let delta = entropy.mb_qp_delta(previous_was_nonzero, format.below_zero())?;
        info.qp = mb::next_deep_qp(qp, delta, format.below_zero());
        info.qp_delta_nonzero = delta != 0;
    }
    format.read_residual(entropy, around, info, params, residual)
}

/// The motion direct prediction will read from the macroblock at `addr` of
/// this reference picture: each 8x8 block's list 0 motion, or list 1 when it
/// does not use list 0. Intra and uncovered macroblocks carry no reference and
/// zero vectors.
fn colocated_motion<const INTERLACED: bool>(
    state: &PictureState<INTERLACED>,
    references: &[Picture],
    addr: MbAddr,
) -> ColocatedMb {
    let mut col = ColocatedMb::EMPTY;
    if state.neighbours.slice_of(addr).is_none() {
        return col;
    }
    let info = state.get(addr);
    if info.is_intra() {
        return col;
    }
    for q in 0..4 {
        let list = if info.ref_idx[0][q] != NO_REF {
            0
        } else if info.ref_idx[1][q] != NO_REF {
            1
        } else {
            continue;
        };
        col.ref_idx[q] = info.ref_idx[list][q];
        let code = info.ref_pic[list][q];
        if code != NO_REF {
            let position = if INTERLACED { code >> 2 } else { code };
            let id = references.get(position as usize).map_or(0, |reference| reference.id);
            col.ref_id[q] = match INTERLACED {
                true => part_name(id, code as u8 & 3),
                false => id,
            };
        }
        for blk in q * 4..q * 4 + 4 {
            col.mv[blk] = info.mv[list][blk];
        }
    }
    col
}

/// What direct prediction needs from the slice and its reference lists.
struct DirectContext<'a> {
    /// What the macroblocks cover lines of.
    part: Structure,
    /// The first picture of list 1, which holds the co-located macroblock.
    colocated: Option<RefPicture<'a>>,
    /// The pictures of list 0, in list order: their ids, or their
    /// [names](RefPicture::name) in interlaced video.
    list0_ids: Vec<u32>,
    /// See [`SliceReferences`].
    scales: Vec<Option<i32>>,
    colocated_is_short_term: bool,
    colocated_field: Structure,
}

/// Fills the direct blocks of `info` with direct-predicted references and
/// vectors. `direct` has one bit per 8x8 block predicted with direct.
fn apply_direct<const INTERLACED: bool>(
    around: &Around<'_, INTERLACED>,
    info: &mut MbInfo,
    slice: &SliceInfo,
    context: &DirectContext<'_>,
    direct: u8,
) -> Result<(), Error> {
    if direct == 0 {
        return Ok(());
    }
    let reference = context.colocated.ok_or_else(|| {
        Error::Decode("B slice has no list 1 reference for direct prediction".into())
    })?;
    let &Around { state, addr, .. } = around;
    let (x, y) = (state.neighbours.mb_x(addr), state.neighbours.mb_y(addr));
    let found;
    let colocated = if INTERLACED {
        // A field has only one macroblock for each pair of the frame.
        let at = match slice.structure {
            Structure::Frame => Position { part: context.part, x, pair_row: y / 2, half: y % 2 },
            part => Position { part, x, pair_row: y, half: 0 },
        };
        let other = colocated::find(reference, at, context.colocated_field);
        found = match slice.direct_spatial {
            // This only asks whether there is any motion, in lines of the
            // other picture.
            true => other.motion,
            false => other.converted(),
        };
        &found
    } else {
        reference.picture.motion(x, y)
    };
    let motion = if slice.direct_spatial {
        let neighbours = [0, 1].map(|list| around.partition(info, list, (0, 0), 16));
        super::direct::spatial(
            neighbours,
            colocated,
            context.colocated_is_short_term,
            slice.direct_8x8_inference,
            direct,
        )
    } else {
        super::direct::temporal(
            colocated,
            slice.direct_8x8_inference,
            direct,
            &context.list0_ids,
            &context.scales,
        )?
    };
    for list in 0..2 {
        for q in 0..4 {
            if direct >> q & 1 == 0 {
                continue;
            }
            info.ref_idx[list][q] = motion.ref_idx[list][q];
            for blk in q * 4..q * 4 + 4 {
                info.mv[list][blk] = motion.mv[list][blk];
            }
        }
    }
    Ok(())
}

fn skip_mv<const INTERLACED: bool>(around: &Around<'_, INTERLACED>, cur: &MbInfo) -> (i32, i32) {
    // P_Skip predicts as one 16x16 partition, so its neighbour C is the
    // macroblock above and to the right, not a block inside the one above.
    // A skipped macroblock has no earlier partition of its own, and all
    // three neighbours of a 16x16 partition lie outside it.
    let [a, b, c] = around.partition(cur, 0, (0, 0), 16);
    inter::predict_skip_mv(a, b, c, around.left().is_some(), around.above().is_some())
}

// Inlined for the same reason as the CABAC side of [`Entropy`].
#[inline(always)]
fn decode_intra<const INTERLACED: bool, E: Entropy>(
    entropy: &mut E,
    around: &Around<'_, INTERLACED>,
    info: &mut MbInfo,
    constrained: bool,
    use_8x8: bool,
    has_chroma_mode: bool,
) -> Result<(), Error> {
    let &Around { state, addr, .. } = around;
    if info.mb_type == MbType::IntraNxN {
        let blocks = if use_8x8 { 4 } else { 16 };
        for blk in 0..blocks {
            let n = &state.neighbours;
            let (left, above, dst) = if use_8x8 {
                // Spec 8.3.2.1: an 8x8 block predicts its mode from a
                // *particular* 4x4 sub-block of each neighbouring 8x8 block —
                // the top-right one for the neighbour to the left, the
                // bottom-left one for the neighbour above. Those are the two
                // sub-blocks that actually touch this block's edges.
                //
                // It only matters when the neighbouring macroblock is coded
                // Intra_4x4 and so has four genuinely different modes in that
                // 8x8; when it is Intra_8x8 all four hold the same mode.
                // Getting it wrong therefore mispredicts the mode only where
                // an 8x8 macroblock sits beside a 4x4 one — and a mispredicted
                // mode decodes the same number of bins, so it corrupts the
                // picture without desynchronising CABAC.
                let sub = |dx, dy, corner| {
                    n.luma_8x8_neighbour(addr, blk, dx, dy)
                        .map(|b| super::neighbour::BlockRef {
                            mb: b.mb,
                            blk: b.blk * 4 + corner,
                        })
                };
                // Beside a frame macroblock, a field macroblock has only two
                // of its four rows of blocks, and the lower 8x8 block meets the
                // second one of those.
                let beside_field = blk == 2
                    && n.in_pairs()
                    && !n.is_field(addr)
                    && n.mb_a(addr).is_some_and(|left| n.is_field(left));
                (sub(-1, 0, if beside_field { 3 } else { 1 }), sub(0, -1, 2), blk * 4)
            } else {
                (n.luma_4x4_a(addr, blk), n.luma_4x4_b(addr, blk), blk)
            };
            // A preceding block in this macroblock is not in `state` yet;
            // resolve it against the in-progress information instead.  Using
            // the old stored value turns it into DC and eventually makes the
            // syntax-derived mode illegal at a picture edge.
            let mode_of = |block: Option<super::neighbour::BlockRef>| {
                let block = block?;
                let neighbour = if block.mb == addr {
                    &*info
                } else {
                    state.at(block)
                };
                if constrained && !neighbour.is_intra() {
                    None
                } else {
                    Some(neighbour.intra_modes[block.blk as usize])
                }
            };
            // If either neighbour is unavailable, the specification derives
            // DC directly; it does not include a substituted DC mode in the
            // `min` operation.
            let predicted = match (mode_of(left), mode_of(above)) {
                (Some(left), Some(above)) => left.min(above),
                _ => DC_PRED_MODE,
            };
            let mode = entropy.intra_pred_mode(predicted)?;
            if use_8x8 {
                // State is indexed as 4x4 blocks even when the syntax codes
                // one mode per 8x8 block. Populate every 4x4 location so
                // later macroblocks derive the right neighbour predictor.
                info.intra_modes[dst as usize..dst as usize + 4].fill(mode);
            } else {
                info.intra_modes[dst as usize] = mode;
            }
        }
    }
    if has_chroma_mode {
        let c = MbContext { around, cur: info, constrained_intra: constrained };
        info.chroma_mode = entropy.intra_chroma_pred_mode(&c)?;
    }
    Ok(())
}

#[inline(always)]
fn decode_inter<const INTERLACED: bool, E: Entropy>(
    entropy: &mut E,
    around: &Around<'_, INTERLACED>,
    info: &mut MbInfo,
    shape: Partitioning,
    num_ref_idx_l0: usize,
) -> Result<bool, Error> {
    // Spec 7.3.5.1 and 7.3.5.2: every partition's `ref_idx_l0` is coded
    // before any `mvd_l0`, not interleaved with it. The two loops cannot be
    // merged, and merging them desynchronises CABAC on the first macroblock
    // that has more than one partition.
    let codes_ref_idx = num_ref_idx_l0 > 1 && shape.codes_ref_idx();

    if shape.has_sub_partitions() {
        let mut sub = [super::mb::SubMbType::S8x8; 4];
        let mut any_smaller_than_8x8 = false;
        for item in &mut sub {
            *item = entropy.sub_mb_type()?;
            any_smaller_than_8x8 |= *item != super::mb::SubMbType::S8x8;
        }
        if codes_ref_idx {
            for part in shape.parts() {
                let ref_idx = decode_ref_idx(
                    entropy,
                    around,
                    info,
                    0,
                    part.x,
                    part.y,
                    num_ref_idx_l0,
                )?;
                info.fill_ref_idx(0, part.x, part.y, part.width, part.height, ref_idx);
            }
        }
        for (part_i, part) in shape.parts().iter().enumerate() {
            for child in sub[part_i].parts() {
                let x = part.x + child.x;
                let y = part.y + child.y;
                decode_motion(
                    entropy,
                    around,
                    info,
                    0,
                    x,
                    y,
                    child.width,
                    child.height,
                    inter::Partition::Other,
                )?;
            }
        }
        return Ok(any_smaller_than_8x8);
    }

    if codes_ref_idx {
        for part in shape.parts() {
            let ref_idx = decode_ref_idx(
                entropy,
                around,
                info,
                0,
                part.x,
                part.y,
                num_ref_idx_l0,
            )?;
            info.fill_ref_idx(0, part.x, part.y, part.width, part.height, ref_idx);
        }
    }
    for (part_i, part) in shape.parts().iter().enumerate() {
        decode_motion(
            entropy,
            around,
            info,
            0,
            part.x,
            part.y,
            part.width,
            part.height,
            shape.mv_prediction(part_i),
        )?;
    }
    Ok(false)
}

/// Decodes the motion syntax of a B macroblock. Spec 7.3.5.
///
/// `lists` is `Some` for `InterB` and `None` for `InterB8x8`, whose list
/// usage comes from the four sub-partition types instead.
#[allow(clippy::too_many_arguments)]
fn decode_inter_b<const INTERLACED: bool, E: Entropy>(
    entropy: &mut E,
    around: &Around<'_, INTERLACED>,
    info: &mut MbInfo,
    shape: Partitioning,
    lists: Option<[Lists; 2]>,
    num_ref_idx: [usize; 2],
    slice: &SliceInfo,
    direct_context: &DirectContext<'_>,
) -> Result<bool, Error> {
    if shape.has_sub_partitions() {
        let mut sub = [BSubMbType::Inter {
            shape: super::mb::SubMbType::S8x8,
            lists: Lists::L0,
        }; 4];
        let mut any_smaller_than_8x8 = false;
        let mut direct = 0u8;
        for (part_i, item) in sub.iter_mut().enumerate() {
            *item = entropy.b_sub_mb_type()?;
            match *item {
                BSubMbType::Direct => direct |= 1 << part_i,
                BSubMbType::Inter {
                    shape: sub_shape,
                    ..
                } => any_smaller_than_8x8 |= sub_shape != super::mb::SubMbType::S8x8,
            }
        }
        // Direct motion has to exist before any ref_idx or motion is read:
        // later blocks in this macroblock predict from it.
        if direct != 0 {
            info.direct = direct;
            apply_direct(around, info, slice, direct_context, direct)?;
        }
        let lists_of = |item: BSubMbType| match item {
            BSubMbType::Direct => None,
            BSubMbType::Inter { lists, .. } => Some(lists),
        };
        for (list, &num_active) in num_ref_idx.iter().enumerate() {
            let codes_ref_idx = num_active > 1;
            for (part_i, part) in shape.parts().iter().enumerate() {
                if !lists_of(sub[part_i]).is_some_and(|lists| lists.uses(list)) {
                    continue;
                }
                let ref_idx = if codes_ref_idx {
                    decode_ref_idx(
                        entropy,
                        around,
                        info,
                        list,
                        part.x,
                        part.y,
                        num_active,
                    )?
                } else {
                    0
                };
                info.fill_ref_idx(list, part.x, part.y, part.width, part.height, ref_idx);
            }
        }
        for list in 0..2 {
            for (part_i, part) in shape.parts().iter().enumerate() {
                let Some(lists) = lists_of(sub[part_i]) else {
                    continue;
                };
                if !lists.uses(list) {
                    continue;
                }
                let child_shape = match sub[part_i] {
                    BSubMbType::Direct => continue,
                    BSubMbType::Inter { shape, .. } => shape,
                };
                for child in child_shape.parts() {
                    let x = part.x + child.x;
                    let y = part.y + child.y;
                    decode_motion(
                        entropy,
                        around,
                        info,
                        list,
                        x,
                        y,
                        child.width,
                        child.height,
                        inter::Partition::Other,
                    )?;
                }
            }
        }
        return Ok(any_smaller_than_8x8);
    }

    let lists = lists.expect("non-8x8 B macroblock carries its lists");
    let part_lists = |part_i: usize| {
        if shape == Partitioning::P16x16 {
            lists[0]
        } else {
            lists[part_i]
        }
    };
    for (list, &num_active) in num_ref_idx.iter().enumerate() {
        let codes_ref_idx = num_active > 1;
        for (part_i, part) in shape.parts().iter().enumerate() {
            if !part_lists(part_i).uses(list) {
                continue;
            }
            let ref_idx = if codes_ref_idx {
                decode_ref_idx(
                    entropy,
                    around,
                    info,
                    list,
                    part.x,
                    part.y,
                    num_active,
                )?
            } else {
                0
            };
            info.fill_ref_idx(list, part.x, part.y, part.width, part.height, ref_idx);
        }
    }
    for list in 0..2 {
        for (part_i, part) in shape.parts().iter().enumerate() {
            if !part_lists(part_i).uses(list) {
                continue;
            }
            decode_motion(
                entropy,
                around,
                info,
                list,
                part.x,
                part.y,
                part.width,
                part.height,
                shape.mv_prediction(part_i),
            )?;
        }
    }
    Ok(false)
}

/// `ref_idx` for the partition whose top-left corner is at (`x`, `y`).
#[allow(clippy::too_many_arguments)]
fn decode_ref_idx<const INTERLACED: bool, E: Entropy>(
    entropy: &mut E,
    around: &Around<'_, INTERLACED>,
    info: &MbInfo,
    list: usize,
    x: usize,
    y: usize,
    active: usize,
) -> Result<i8, Error> {
    let c = MbContext { around, cur: info, constrained_intra: false };
    entropy.ref_idx(&c, list, super::neighbour::luma_4x4_index(x, y), active)
}

#[allow(clippy::too_many_arguments)]
fn decode_motion<const INTERLACED: bool, E: Entropy>(
    entropy: &mut E,
    around: &Around<'_, INTERLACED>,
    info: &mut MbInfo,
    list: usize,
    x: usize,
    y: usize,
    width: usize,
    height: usize,
    partition: inter::Partition,
) -> Result<(), Error> {
    let blk = super::neighbour::luma_4x4_index(x, y);
    // Whatever `ref_idx` decoding left here, which is 0 when the syntax
    // element was absent.
    let ref_idx = info.ref_idx_of_block(list, blk);
    let c = MbContext { around, cur: info, constrained_intra: false };
    let mvd = entropy.mvd(&c, list, blk)?;
    let [a, b, c_mv] = around.partition(info, list, (x, y), width);
    let pred = inter::predict_mv(a, b, c_mv, ref_idx, partition);
    let mv = [
        pred.0.saturating_add(i32::from(mvd[0])) as i16,
        pred.1.saturating_add(i32::from(mvd[1])) as i16,
    ];
    info.fill_mvd(list, x, y, width, height, mvd);
    info.fill_motion(list, x, y, width, height, mv);
    Ok(())
}

#[cfg(test)]
mod tests {
    use h264_reader::nal::sps::SeqParamSetId;

    use super::super::dpb::{NewReference, RefMarking};
    use super::super::inter::Weight;
    use super::super::output::OutputDelay;
    use super::super::picture::Cropping;
    use super::super::poc::{OrderInfo, PocSyntax};
    use super::super::slice::Deblocking;
    use super::*;

    fn config(width_mbs: usize, height_mbs: usize) -> PictureConfig {
        PictureConfig {
            width_mbs,
            height_mbs,
            format: super::super::format::SampleFormat::COMMON,
            interlaced: false,
            pairs: false,
            max_refs: 1,
            max_frame_num: 16,
            crop: Cropping::default(),
            delay: OutputDelay {
                depth: 0,
                release_next: false,
            },
            gaps_allowed: false,
        }
    }

    /// A P slice of a frame of macroblock pairs with these weights for list 0.
    fn weighted_pair_slice(weights: WeightTable) -> Slice {
        let active = weights.luma.len();
        Slice {
            info: SliceInfo {
                first_mb: 0,
                frame_num: 3,
                structure: Structure::Frame,
                kind: SliceKind::P,
                idr: false,
                nal_ref_idc: 1,
                colour_plane: 0,
                slice_qp: 26,
                cabac_init_idc: 0,
                picture: PictureConfig { interlaced: true, pairs: true, ..config(1, 2) },
                constrained_intra: false,
                chroma_qp_offset: [0; 2],
                transform_8x8_enabled: false,
                direct_spatial: false,
                direct_8x8_inference: true,
                weighted_bipred_idc: 0,
                deblocking: Deblocking::default(),
                num_ref_idx_l0: active,
                num_ref_idx_l1: 0,
                cabac: true,
            },
            sps_id: SeqParamSetId::from_u32(0).unwrap(),
            order: OrderInfo {
                idr: false,
                reference: true,
                frame_num: 3,
                max_frame_num: 16,
                structure: Structure::Frame,
                resets: false,
                syntax: PocSyntax::Type2,
            },
            scaling: Default::default(),
            list_mods: [Vec::new(), Vec::new()],
            weights: Some([weights, WeightTable::default()]),
            marking: RefMarking::SlidingWindow,
            data: Vec::new(),
            bit_offset: 0,
        }
    }

    /// The slice sends one weight per frame of a list. A field macroblock's
    /// list has both fields of every frame, and both have that weight.
    #[test]
    fn both_fields_of_a_frame_have_its_weight() {
        let weight = |weight| Weight { log2_denom: 5, weight, offset: 0 };
        let table = WeightTable {
            luma: vec![Some(weight(40)), None, Some(weight(50))],
            chroma: vec![None, Some([weight(20), weight(21)]), None],
        };
        let mut dpb = Dpb::new(3, 16);
        for frame_num in 0..3 {
            let (mut picture, _) = Picture::new(1, 2, &Default::default());
            picture.id = u32::from(frame_num);
            let poc = [i64::from(frame_num) * 2, i64::from(frame_num) * 2 + 1];
            let new = NewReference { picture, frame_num, structure: Structure::Frame, poc };
            dpb.mark_reference(new, &RefMarking::SlidingWindow, false).unwrap();
        }
        let poc = Poc {
            decoding: 6,
            output: 6,
            decoding_fields: [6, 7],
            output_fields: [6, 7],
            starts_sequence: false,
        };
        let slice = weighted_pair_slice(table.clone());
        let references = SliceReferences::new(&slice, &dpb, &poc).unwrap();
        assert_eq!(references.parts.len(), 3);
        for part in &references.parts {
            let PredictionWeights::Explicit([list0, _]) = &part.weights else {
                panic!("the slice has weights");
            };
            let fields = if part.part == Structure::Frame { 1 } else { 2 };
            assert_eq!(part.lists[0].len(), 3 * fields);
            for (index, entry) in part.lists[0].iter().enumerate() {
                // The most recent frame is first in both, the list and the buffer.
                assert_eq!(entry.position, index / fields);
                let index = index as i8;
                let frame = index / fields as i8;
                assert_eq!(list0.planes(index), table.planes(frame), "{:?} {index}", part.part);
            }
        }
    }

    /// Macroblocks no slice covered are counted and grey, wherever they are,
    /// and none of a finished picture is missing.
    #[test]
    fn holes_are_grey_and_counted() {
        let config = config(2, 3);
        let Buffers::<false, Common> { mut window, mut state } =
            Buffers::new(Common, 2, 3, false);
        window.planes.iter_mut().for_each(|plane| plane.fill(77));
        window.begin_picture();
        state.begin_picture();
        let (picture, writer) =
            Picture::new(config.width_mbs, config.height_mbs, &Default::default());
        let mut decoder = PictureDecoder {
            window: &mut window,
            state: &mut state,
            references: &[],
            colour_plane: 0,
            filters: vec![SliceFilter::new(
                Deblocking { disable_idc: 1, alpha_offset: 0, beta_offset: 0 },
                [0; 2],
            )],
            finished: Finished::new(2, 3, config.crop, Some(writer)),
            concealed_macroblocks: 0,
            stop: &Stop::default(),
        };
        // One macroblock in each of the first two rows, the last row empty.
        for (addr, row) in [(0, 0), (3, 1)] {
            decoder.enter_row(row, usize::MAX).unwrap();
            decoder.window.planes.iter_mut().for_each(|plane| plane.fill(77));
            decoder.state.put(addr, 0, MbInfo::skipped());
        }
        decoder.finish_rest().unwrap();
        assert_eq!(picture.rows_there(), 3);
        let concealed = decoder.concealed_macroblocks;
        let frame = decoder.finished.into_frame(Duration::from_millis(40), concealed);
        assert_eq!(frame.concealed_macroblocks, 4);
        assert_eq!(frame.pts, Duration::from_millis(40));
        for (addr, want) in [77, 128, 128, 77, 128, 128].into_iter().enumerate() {
            let (x, y) = (addr % 2, addr / 2);
            assert_eq!(frame.planes[0][(y * 16 + 5) * 32 + x * 16 + 5], want, "{addr}");
            assert_eq!(frame.planes[2][(y * 8 + 5) * 16 + x * 8 + 5], want, "{addr}");
        }
    }

    /// A row stays in the window while a later slice can still start in it or
    /// above it.
    #[test]
    fn a_row_is_kept_while_a_later_slice_can_reach_it() {
        let config = config(2, 6);
        let Buffers::<false, Common> { mut window, mut state } =
            Buffers::new(Common, 2, 6, false);
        let (picture, writer) = Picture::new(2, 6, &Default::default());
        let mut decoder = PictureDecoder {
            window: &mut window,
            state: &mut state,
            references: &[],
            colour_plane: 0,
            filters: Vec::new(),
            finished: Finished::new(2, 6, config.crop, Some(writer)),
            concealed_macroblocks: 0,
            stop: &Stop::default(),
        };
        // Some later slice starts in row 3: up to there rows leave.
        for row in 0..=3 {
            decoder.enter_row(row, 3).unwrap();
            assert_eq!(decoder.window.first_row(), row);
        }
        // The slice runs past it: row 3 stays and the rest comes in.
        decoder.enter_row(4, 3).unwrap();
        assert_eq!(decoder.window.first_row(), 3);
        assert!(decoder.window.holds(3) && decoder.window.holds(5));
        assert!(picture.rows_there() <= 2, "row 2 waits for row 3");
        // The later slice, after which nothing holds rows back.
        decoder.enter_row(3, usize::MAX).unwrap();
        decoder.enter_row(5, usize::MAX).unwrap();
        decoder.finish_rest().unwrap();
        assert_eq!(picture.rows_there(), 6);
    }

    #[test]
    fn a_cancelled_job_ends_at_the_next_row() {
        let config = config(1, 4);
        let (picture, writer) = Picture::new(1, 4, &Default::default());
        let job = PictureJob {
            config,
            structure: Structure::Frame,
            pts: Duration::ZERO,
            slices: Arc::default(),
            slice_references: Vec::new(),
            broken: None,
            references: Vec::new(),
            writer: Some(writer),
            wanted: Default::default(),
            panics: false,
        };
        let stop = Stop::default();
        stop.set();
        let error = job.run(&mut Workspace::default(), &stop).unwrap_err();
        assert!(error.to_string().contains("cancelled"), "{error}");
        assert_eq!(picture.rows_there(), 4, "whoever waits must not wait forever");
    }
}
