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

use std::sync::Arc;
use std::time::Duration;

use super::cabac::{ArithDecoder, ContextState, ContextVariant};
use super::cavlc::Cavlc;
use super::entropy::{Cabac, Entropy};
use super::inter;
use super::loopfilter::{self, SliceFilter};
use super::mb::{self, BSubMbType, Lists, MbType, Partitioning};
use super::neighbour::{luma_4x4_index, MbAddr};
use super::colocated::{self, Position};
use super::dpb::{Current, Dpb, Reference};
use super::picture::{
    part_name, ColocatedMb, Cropping, Picture, PictureWriter, RefPicture, Structure,
};
use super::recon::{self, ImplicitWeights, PredictionWeights, ReconParams, Residual};
use super::slice::{PictureConfig, Slice, SliceInfo, SliceKind};
use super::state::{MbInfo, PictureState, DC_PRED_MODE, NO_REF};
use super::syntax::MbContext;
use super::window::{Finished, Window};
use crate::codec::frame_threads::Stop;
use crate::media::Frame;
use crate::Error;

/// What one slice predicts from.
#[derive(Debug)]
pub struct SliceReferences {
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
    /// `curr_poc` is the decoding picture order count of the slice's picture.
    pub fn new(slice: &Slice, dpb: &Dpb, curr_poc: i64) -> Result<Self, Error> {
        let current = Current {
            frame_num: slice.info.frame_num,
            structure: slice.info.structure,
            poc: curr_poc,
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
        // Order counts only matter for short-term references.
        let pocs = lists.each_ref().map(|list| -> Vec<Option<i64>> {
            list.iter()
                .map(|&entry| (!entry.long_term).then(|| dpb.poc(entry)))
                .collect()
        });
        let weights = if let Some(tables) = &slice.weights {
            PredictionWeights::Explicit(tables.clone())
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
        Ok(Self {
            weights,
            scales,
            colocated_is_short_term: colocated.is_some_and(|entry| !entry.long_term),
            colocated_field: match distances[0] < distances[1] {
                true => Structure::Top,
                false => Structure::Bottom,
            },
            lists,
        })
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
    /// Test hook: panic after all slices are decoded, when most rows are
    /// published and the last ones are not.
    #[cfg(test)]
    pub panics: bool,
}

/// The buffers pictures are decoded in, kept for the next one. Those a stream
/// has no use for stay empty.
#[derive(Debug, Default)]
pub struct Workspace {
    progressive: Option<Buffers<false>>,
    /// For the frames and the fields of interlaced video.
    frames: Option<Buffers<true>>,
    fields: Option<Buffers<true>>,
}

#[derive(Debug)]
struct Buffers<const INTERLACED: bool> {
    window: Window<INTERLACED>,
    state: PictureState<INTERLACED>,
}

impl<const INTERLACED: bool> Buffers<INTERLACED> {
    fn new(width_mbs: usize, height_mbs: usize) -> Self {
        Self {
            window: Window::sliding(width_mbs, height_mbs),
            state: PictureState::sliding(width_mbs, height_mbs),
        }
    }
}

impl PictureJob {
    /// Decodes the picture and returns it cropped to its display rectangle. A
    /// field comes out as a frame of half the height.
    ///
    /// Rows are published while it runs. If it fails, the rows that are
    /// missing are published grey when the job is dropped.
    pub fn run(self, workspace: &mut Workspace, stop: &Stop) -> Result<Frame, Error> {
        let is_field = self.structure != Structure::Frame;
        let PictureConfig { width_mbs, height_mbs, crop, .. } = self.config;
        let (height_mbs, crop) = match is_field {
            true => (height_mbs / 2, crop.of_field()),
            false => (height_mbs, crop),
        };
        if !self.config.interlaced {
            let buffers = &mut workspace.progressive;
            return self.run_in(
                buffers.get_or_insert_with(|| Buffers::new(width_mbs, height_mbs)),
                crop,
                stop,
            );
        }
        let buffers = match is_field {
            true => &mut workspace.fields,
            false => &mut workspace.frames,
        };
        self.run_in(
            buffers.get_or_insert_with(|| Buffers::new(width_mbs, height_mbs)),
            crop,
            stop,
        )
    }

    /// Decodes the picture in `buffers`, which have its size.
    fn run_in<const INTERLACED: bool>(
        self,
        buffers: &mut Buffers<INTERLACED>,
        crop: Cropping,
        stop: &Stop,
    ) -> Result<Frame, Error> {
        let Self {
            config: _,
            structure,
            pts,
            slices,
            slice_references,
            broken,
            references,
            writer,
            #[cfg(test)]
            panics,
        } = self;
        let Buffers { window, state } = buffers;
        let (width_mbs, height_mbs) = (state.neighbours.width_mbs(), state.neighbours.height_mbs());
        window.begin_picture();
        state.begin_picture();
        let mut decoder = PictureDecoder {
            window,
            state,
            structure,
            references: &references,
            filters: slices
                .iter()
                .map(|slice| SliceFilter {
                    control: slice.info.deblocking,
                    chroma_qp_offset: slice.info.chroma_qp_offset,
                })
                .collect(),
            finished: Finished::new(width_mbs, height_mbs, crop, writer),
            concealed_macroblocks: 0,
            stop,
        };
        // For each slice, the first row any later slice starts in.
        let mut open_from = vec![usize::MAX; slices.len()];
        for later in (1..slices.len()).rev() {
            let row = slices[later].info.first_mb / width_mbs;
            open_from[later - 1] = open_from[later].min(row);
        }
        for (slice_id, references) in slice_references.into_iter().enumerate() {
            let slice = &slices[slice_id];
            decoder.decode_slice(slice, slice_id as u32, references, open_from[slice_id])?;
        }
        if let Some(error) = broken {
            return Err(error);
        }
        #[cfg(test)]
        assert!(!panics, "a test asked for this panic");
        decoder.finish_rest()?;
        Ok(decoder
            .finished
            .into_frame(pts, decoder.concealed_macroblocks))
    }
}

/// A picture while its slices are being decoded.
struct PictureDecoder<'a, const INTERLACED: bool> {
    window: &'a mut Window<INTERLACED>,
    state: &'a mut PictureState<INTERLACED>,
    structure: Structure,
    references: &'a [Picture],
    /// Deblocking settings per slice, in slice-id order.
    filters: Vec<SliceFilter>,
    finished: Finished,
    concealed_macroblocks: u32,
    stop: &'a Stop,
}

impl<const INTERLACED: bool> PictureDecoder<'_, INTERLACED> {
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
        let SliceReferences {
            lists: entries,
            weights,
            scales,
            colocated_is_short_term,
            colocated_field,
        } = references;
        let pictures = self.references;
        // Some of these are not there. A macroblock that refers to one is an
        // error, but the list has to keep its length.
        let lists = entries.each_ref().map(|list| -> Vec<RefPicture<'_>> {
            list.iter()
                .map(|entry| RefPicture {
                    picture: &pictures[entry.position],
                    part: entry.part,
                })
                .collect()
        });
        let codes = |list: &[Reference]| -> Result<Vec<i8>, Error> {
            list.iter().map(reference_code::<INTERLACED>).collect()
        };
        let codes = [codes(&entries[0])?, codes(&entries[1])?];
        let context = SliceContext {
            slice,
            slice_id,
            open_from,
            params: ReconParams {
                scaling: slice.scaling.clone(),
                chroma_qp_offset: slice.info.chroma_qp_offset,
                constrained_intra: slice.info.constrained_intra,
                structure: self.structure,
                weights,
            },
            codes,
            direct: DirectContext {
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
        };
        if slice.info.cabac {
            let d = ArithDecoder::new_at_bit(&slice.data, slice.bit_offset as usize)
                .ok_or_else(|| Error::Decode("truncated CABAC slice".into()))?;
            let cx = ContextState::new(
                match slice.info.kind {
                    SliceKind::I => ContextVariant::Intra,
                    SliceKind::P | SliceKind::B => ContextVariant::Inter {
                        cabac_init_idc: slice.info.cabac_init_idc,
                    },
                },
                i32::from(slice.info.slice_qp),
            );
            self.decode_macroblocks(&mut Cabac::new(d, cx), &context)
        } else {
            let bits = super::cavlc::Bits::new(&slice.data, slice.bit_offset)?;
            let counts = self.state.take_counts(self.state.neighbours.len());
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
        context: &SliceContext<'_>,
    ) -> Result<(), Error> {
        let slice = &context.slice.info;
        let slice_id = context.slice_id;
        let mut qp = slice.slice_qp;
        // One residual scratch for the whole slice: every coded block fills
        // its own slice of it, and reconstruction ignores uncoded blocks, so
        // clearing the whole struct for every macroblock is wasted work.
        let mut residual = Residual::default();
        let placeholder = MbInfo::skipped();
        // Filled in place, because it is big enough for copies to show.
        let mut info = MbInfo::skipped();
        for addr in slice.first_mb..self.state.neighbours.len() {
            let x = self.state.neighbours.mb_x(addr);
            if x == 0 || addr == slice.first_mb {
                self.enter_row(self.state.neighbours.mb_y(addr), context.open_from)?;
            }
            self.state.begin_macroblock(addr, slice_id);
            decode_macroblock(
                self.window,
                self.state,
                &context.params,
                entropy,
                addr,
                qp,
                slice,
                &mut residual,
                &placeholder,
                &context.direct,
                &mut info,
            )?;
            if info.mb_type != MbType::IPcm {
                qp = info.qp;
            }
            if !info.is_intra() {
                info.pieces = info.motion_pieces();
            }
            recon::reconstruct(
                self.window,
                self.state,
                [context.lists[0].as_slice(), context.lists[1].as_slice()],
                addr,
                &info,
                &residual,
                &context.params,
            )
            .map_err(|error| Error::Decode(format!("macroblock {addr} {info:?}: {error}")))?;
            for (list, codes) in context.codes.iter().enumerate() {
                for part in 0..4 {
                    let ref_idx = info.ref_idx[list][part];
                    info.ref_pic[list][part] = if ref_idx == NO_REF {
                        NO_REF
                    } else {
                        let code = codes.get(ref_idx as usize).copied();
                        code.filter(|&code| code != NO_REF).ok_or_else(|| {
                            Error::Decode(format!(
                                "macroblock {addr} references index {ref_idx}, which is not in list {list}"
                            ))
                        })?
                    };
                }
            }
            self.state.put(addr, slice_id, info);
            if entropy.slice_ends()? {
                break;
            }
        }
        entropy.finish()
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
        self.finish_row(self.window.first_row());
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
        for row in self.window.first_row()..height {
            self.stop.check()?;
            self.finish_row(row);
        }
        Ok(())
    }

    /// Conceals, deblocks and hands on one reconstructed row.
    fn finish_row(&mut self, row: usize) {
        self.concealed_macroblocks += self.window.grey_unclaimed(row, &self.state.neighbours);
        loopfilter::filter_row(self.window, self.state, &self.filters, row);
        let width = self.state.neighbours.width_mbs();
        let motion = (row * width..(row + 1) * width)
            .map(|addr| colocated_motion(self.state, self.references, addr));
        self.finished.take_row(self.window, row, motion);
    }
}

/// Everything that stays the same for the macroblocks of one slice.
struct SliceContext<'a> {
    slice: &'a Slice,
    slice_id: u32,
    open_from: usize,
    params: ReconParams,
    lists: [Vec<RefPicture<'a>>; 2],
    /// The same lists as [`reference_code`] has them.
    codes: [Vec<i8>; 2],
    direct: DirectContext<'a>,
}

#[allow(clippy::too_many_arguments)]
fn decode_macroblock<const INTERLACED: bool, E: Entropy>(
    picture: &mut Window<INTERLACED>,
    state: &PictureState<INTERLACED>,
    params: &ReconParams,
    entropy: &mut E,
    addr: MbAddr,
    qp: u8,
    slice: &SliceInfo,
    residual: &mut Residual,
    placeholder: &MbInfo,
    direct_context: &DirectContext<'_>,
    info: &mut MbInfo,
) -> Result<(), Error> {
    let SliceInfo {
        kind,
        transform_8x8_enabled: allow_8x8,
        num_ref_idx_l0,
        num_ref_idx_l1,
        ..
    } = *slice;
    let field = INTERLACED && params.structure != Structure::Frame;
    let skip = match kind {
        SliceKind::I => false,
        SliceKind::P | SliceKind::B => {
            let c = MbContext {
                state,
                cur: placeholder,
                addr,
                constrained_intra: params.constrained_intra,
            };
            entropy.skipped(&c, kind == SliceKind::B)?
        }
    };
    if skip {
        if kind == SliceKind::B {
            *info = MbInfo::new(MbType::BSkip, qp);
            info.field = field;
            apply_direct(
                state,
                addr,
                info,
                slice,
                direct_context,
                0x0f,
            )?;
            return Ok(());
        }
        *info = MbInfo::skipped();
        info.field = field;
        info.qp = qp;
        let mv = skip_mv(state, addr, placeholder);
        info.fill_motion(0, 0, 0, 16, 16, [mv.0 as i16, mv.1 as i16]);
        return Ok(());
    }
    let ty = {
        let c = MbContext {
            state,
            cur: placeholder,
            addr,
            constrained_intra: params.constrained_intra,
        };
        entropy.mb_type(&c, kind)?
    };
    if ty == MbType::IPcm {
        let raw = entropy.raw_block(addr)?;
        recon::write_pcm(picture, state, addr, &raw);
        *info = MbInfo::new(MbType::IPcm, 0);
        info.field = field;
        return Ok(());
    }
    *info = MbInfo::new(ty, qp);
    info.field = field;
    if ty == MbType::BDirect16x16 {
        apply_direct(state, addr, info, slice, direct_context, 0x0f)?;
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
            let c = MbContext {
                state,
                cur: info,
                addr,
                constrained_intra: params.constrained_intra,
            };
            info.transform_8x8 = entropy.transform_size_8x8(&c)?;
        }
        let use_8x8 = info.transform_8x8;
        decode_intra(
            entropy,
            state,
            addr,
            info,
            params.constrained_intra,
            use_8x8,
        )?;
    }
    let mut sub_block_smaller_than_8x8 = false;
    match ty {
        MbType::Inter(shape) => {
            sub_block_smaller_than_8x8 = decode_inter(
                entropy,
                state,
                addr,
                info,
                shape,
                num_ref_idx_l0,
            )?;
        }
        MbType::InterB { shape, lists } => {
            sub_block_smaller_than_8x8 = decode_inter_b(
                entropy,
                state,
                addr,
                info,
                shape,
                Some(lists),
                [num_ref_idx_l0, num_ref_idx_l1],
                slice,
                direct_context,
            )?;
        }
        MbType::InterB8x8 => {
            sub_block_smaller_than_8x8 = decode_inter_b(
                entropy,
                state,
                addr,
                info,
                Partitioning::P8x8,
                None,
                [num_ref_idx_l0, num_ref_idx_l1],
                slice,
                direct_context,
            )?;
        }
        _ => {}
    }
    if ty.has_coded_block_pattern() {
        let c = MbContext {
            state,
            cur: info,
            addr,
            constrained_intra: params.constrained_intra,
        };
        let (l, ch) = entropy.coded_block_pattern(&c)?;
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
        let c = MbContext {
            state,
            cur: info,
            addr,
            constrained_intra: params.constrained_intra,
        };
        info.transform_8x8 = entropy.transform_size_8x8(&c)?;
    }
    if info.cbp_luma != 0 || info.cbp_chroma != 0 || matches!(ty, MbType::Intra16x16 { .. }) {
        // `mb_qp_delta` changes context after a non-zero delta in the
        // preceding macroblock of this slice. `available` also excludes
        // the macroblock before `first_mb_in_slice`, whose inferred
        // previous delta is zero.
        let previous_was_nonzero = addr
            .checked_sub(1)
            .and_then(|prev| state.available(prev, addr))
            .is_some_and(|prev| prev.qp_delta_nonzero);
        let delta = entropy.mb_qp_delta(previous_was_nonzero)?;
        info.qp = mb::next_qp(qp, delta);
        info.qp_delta_nonzero = delta != 0;
    }
    entropy.residual(
        state,
        addr,
        info,
        params.constrained_intra,
        residual,
    )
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
    state: &PictureState<INTERLACED>,
    addr: MbAddr,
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
    let (x, y) = (state.neighbours.mb_x(addr), state.neighbours.mb_y(addr));
    let found;
    let colocated = if INTERLACED {
        let at = match slice.structure {
            Structure::Frame => Position { part: Structure::Frame, x, pair_row: y / 2, half: y % 2 },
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
        let neighbours = [0, 1].map(|list| {
            let (a, b, c) = partition_neighbours(state, addr, info, list, 0, 0, 16);
            [a, b, c]
        });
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

fn skip_mv<const INTERLACED: bool>(state: &PictureState<INTERLACED>, addr: MbAddr, placeholder: &MbInfo) -> (i32, i32) {
    // P_Skip predicts as one 16x16 partition, so its neighbour C is the
    // macroblock above and to the right, not a block inside the one above.
    // A skipped macroblock has no earlier partition of its own, and all
    // three neighbours of a 16x16 partition lie outside it.
    let (a, b, c) = partition_neighbours(state, addr, placeholder, 0, 0, 0, 16);
    let n = &state.neighbours;
    inter::predict_skip_mv(a, b, c, n.mb_a(addr).is_some(), n.mb_b(addr).is_some())
}

/// Neighbours A, B and C of a partition, in the form vector prediction wants.
///
/// C falls back to D when it is unavailable, which spec 8.4.1.3.2 requires and
/// which happens for every partition along the right edge of a picture as well
/// as for any partition whose above-right block is not yet decoded.
fn partition_neighbours<const INTERLACED: bool>(
    state: &PictureState<INTERLACED>,
    addr: MbAddr,
    cur: &MbInfo,
    list: usize,
    x: usize,
    y: usize,
    width: usize,
) -> (inter::Neighbour, inter::Neighbour, inter::Neighbour) {
    let n = &state.neighbours;
    // The block in the partition's top left corner has the same A and B.
    let first = luma_4x4_index(x, y);
    (
        state.motion(
            n.luma_4x4_a(addr, first),
            addr,
            cur,
            list,
        ),
        state.motion(
            n.luma_4x4_b(addr, first),
            addr,
            cur,
            list,
        ),
        state.motion(
            n.luma_partition_neighbour(addr, x, y, width as i32, -1)
                .or_else(|| n.luma_partition_neighbour(addr, x, y, -1, -1)),
            addr,
            cur,
            list,
        ),
    )
}

fn decode_intra<const INTERLACED: bool, E: Entropy>(
    entropy: &mut E,
    state: &PictureState<INTERLACED>,
    addr: MbAddr,
    info: &mut MbInfo,
    constrained: bool,
    use_8x8: bool,
) -> Result<(), Error> {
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
                (sub(-1, 0, 1), sub(0, -1, 2), blk * 4)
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
    let c = MbContext {
        state,
        cur: info,
        addr,
        constrained_intra: constrained,
    };
    info.chroma_mode = entropy.intra_chroma_pred_mode(&c)?;
    Ok(())
}

fn decode_inter<const INTERLACED: bool, E: Entropy>(
    entropy: &mut E,
    state: &PictureState<INTERLACED>,
    addr: MbAddr,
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
                    state,
                    addr,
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
                    state,
                    addr,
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
                state,
                addr,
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
            state,
            addr,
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
    state: &PictureState<INTERLACED>,
    addr: MbAddr,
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
            apply_direct(state, addr, info, slice, direct_context, direct)?;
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
                        state,
                        addr,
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
                        state,
                        addr,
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
                    state,
                    addr,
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
                state,
                addr,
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
    state: &PictureState<INTERLACED>,
    addr: MbAddr,
    info: &MbInfo,
    list: usize,
    x: usize,
    y: usize,
    active: usize,
) -> Result<i8, Error> {
    let c = MbContext {
        state,
        cur: info,
        addr,
        constrained_intra: false,
    };
    entropy.ref_idx(&c, list, super::neighbour::luma_4x4_index(x, y), active)
}

#[allow(clippy::too_many_arguments)]
fn decode_motion<const INTERLACED: bool, E: Entropy>(
    entropy: &mut E,
    state: &PictureState<INTERLACED>,
    addr: MbAddr,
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
    let c = MbContext {
        state,
        cur: info,
        addr,
        constrained_intra: false,
    };
    let mvd = entropy.mvd(&c, list, blk)?;
    let (a, b, c_mv) = partition_neighbours(state, addr, info, list, x, y, width);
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
    use super::super::output::OutputDelay;
    use super::super::picture::Cropping;
    use super::super::slice::Deblocking;
    use super::*;

    fn config(width_mbs: usize, height_mbs: usize) -> PictureConfig {
        PictureConfig {
            width_mbs,
            height_mbs,
            interlaced: false,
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

    /// Macroblocks no slice covered are counted and grey, wherever they are,
    /// and none of a finished picture is missing.
    #[test]
    fn holes_are_grey_and_counted() {
        let config = config(2, 3);
        let Buffers::<false> { mut window, mut state } = Buffers::new(2, 3);
        window.planes.iter_mut().for_each(|plane| plane.fill(77));
        window.begin_picture();
        state.begin_picture();
        let (picture, writer) =
            Picture::new(config.width_mbs, config.height_mbs, &Default::default());
        let mut decoder = PictureDecoder {
            window: &mut window,
            state: &mut state,
            structure: Structure::Frame,
            references: &[],
            filters: vec![SliceFilter {
                control: Deblocking {
                    disable_idc: 1,
                    alpha_offset: 0,
                    beta_offset: 0,
                },
                chroma_qp_offset: [0; 2],
            }],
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
        let Buffers::<false> { mut window, mut state } = Buffers::new(2, 6);
        let (picture, writer) = Picture::new(2, 6, &Default::default());
        let mut decoder = PictureDecoder {
            window: &mut window,
            state: &mut state,
            structure: Structure::Frame,
            references: &[],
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
            panics: false,
        };
        let stop = Stop::default();
        stop.set();
        let error = job.run(&mut Workspace::default(), &stop).unwrap_err();
        assert!(error.to_string().contains("cancelled"), "{error}");
        assert_eq!(picture.rows_there(), 4, "whoever waits must not wait forever");
    }
}
