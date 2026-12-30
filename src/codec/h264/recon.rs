//! Macroblock reconstruction: prediction plus residual, into the picture.
//!
//! The syntax layer decides *what* a macroblock is; this decides what it
//! looks like. Prediction is formed from already-reconstructed neighbours
//! (intra) or from a reference picture (inter), the residual is dequantised
//! and inverse transformed, and the two are added with clipping.
//!
//! # Order matters
//!
//! Intra prediction reads reconstructed samples, not predicted ones, so a
//! block's residual has to be added before the next block predicts from it.
//! That is why reconstruction walks blocks in decoding order and writes
//! straight into the picture rather than assembling a macroblock off to one
//! side. "The picture" is a [`Window`] on the rows being decoded, which also
//! says when the deblocking filter may run.
//!
//! # Speed
//!
//! Sample availability is resolved per sample rather than per edge, and
//! prediction goes through the general routines in [`super::intra`] and
//! [`super::inter`] even where a specialised path would be far quicker. That
//! follows the same reasoning as the six-tap filter in `inter`: match the
//! spec's structure closely enough to audit, and optimise once real streams
//! decode correctly.

use super::inter::{self, Weight, WeightTable};
use super::intra::{self, Intra16x16Mode, IntraChromaMode, IntraNxNMode, Neighbours};
use super::mb::{self, MbType};
use super::neighbour::{luma_4x4_index, luma_4x4_origin, luma_8x8_origin, MbAddr};
use super::picture::{RefPicture, Structure, MB_LINES};
use super::quarter::{self, AddQuarters, LevelScales, Quarter};
use super::residual::{FIELD_SCAN_4X4, ZIGZAG_4X4, ZIGZAG_8X8};
use super::state::{MbInfo, MotionPieces, PictureState, NO_REF};
use super::transform;
use super::window::Window;
use crate::avx2::{self, Kernel};
use crate::Error;

/// One scaling list as the SPS/PPS syntax delivers it, before fallback rules
/// and before the scan→raster remap that dequant needs.
///
/// `h264-reader` hands us this shape; reconstruction never sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScalingListSyntax<const N: usize> {
    /// `scaling_list_present_flag` was 0: fall back per 7.4.2.1.1.1.
    NotPresent,
    /// Present but `use_default_scaling_matrix_flag`: Table 7-3 / 7-4.
    UseDefault,
    /// Present with explicit values, in the bitstream's scanning order.
    Scan([u8; N]),
}

/// The dequantisation weights in force, from the sequence and picture
/// parameter sets.
///
/// Six 4x4 lists and two 8x8 ones, indexed as the spec indexes them: intra
/// then inter, luma then Cb then Cr. Values are in *raster* order — the form
/// [`transform::dequant_4x4`] indexes — remapped from the bitstream's scan
/// order via the zig-zag tables. Cameras almost always send flat lists, but a
/// non-flat list changes every coefficient in the picture, so it cannot be
/// assumed away.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScalingLists {
    pub weight_4x4: [[u8; 16]; 6],
    /// Those of luma, for intra and then for inter macroblocks.
    pub weight_8x8: [[u8; 64]; 2],
    /// The same for Cb and then for Cr. Only 4:4:4 has any.
    pub chroma_8x8: [[[u8; 64]; 2]; 2],
}

impl Default for ScalingLists {
    fn default() -> Self {
        Self {
            weight_4x4: [transform::FLAT_WEIGHT_SCALE_4X4; 6],
            weight_8x8: [transform::FLAT_WEIGHT_SCALE_8X8; 2],
            chroma_8x8: [[transform::FLAT_WEIGHT_SCALE_8X8; 2]; 2],
        }
    }
}

impl ScalingLists {
    /// Spec Tables 7-3 and 7-4, in the raster WeightScale form dequant
    /// indexes. The constants already hold raster order, unlike explicit
    /// scaling lists from the bitstream, which arrive in scan order.
    ///
    /// Used as the NotPresent fallback when resolving a matrix that has no
    /// earlier SPS matrix to inherit from — not as the no-matrix-at-all case,
    /// which is flat.
    pub fn default_matrices() -> Self {
        let large = [
            transform::DEFAULT_SCALING_LIST_8X8_INTRA,
            transform::DEFAULT_SCALING_LIST_8X8_INTER,
        ];
        Self {
            weight_4x4: [
                transform::DEFAULT_SCALING_LIST_4X4_INTRA,
                transform::DEFAULT_SCALING_LIST_4X4_INTRA,
                transform::DEFAULT_SCALING_LIST_4X4_INTRA,
                transform::DEFAULT_SCALING_LIST_4X4_INTER,
                transform::DEFAULT_SCALING_LIST_4X4_INTER,
                transform::DEFAULT_SCALING_LIST_4X4_INTER,
            ],
            weight_8x8: large,
            chroma_8x8: [large; 2],
        }
    }

    /// Applies the 7.4.2.1.1.1 fallback rules to one scaling matrix.
    ///
    /// `fallback` supplies the lists used when a slot is [`ScalingListSyntax::NotPresent`]
    /// and that slot is the first of its intra/inter group (indices 0 and 3 for
    /// 4x4, 0 and 1 for 8x8). The 8x8 lists are those of luma, Cb and Cr, each
    /// intra and then inter; the last four are absent except in 4:4:4. When resolving an SPS matrix that is Default
    /// tables; when resolving a PPS matrix that is the already-resolved SPS
    /// lists, or the Default tables if the SPS carried none.
    pub fn resolve(
        lists_4x4: &[ScalingListSyntax<16>; 6],
        lists_8x8: &[ScalingListSyntax<64>; 6],
        fallback: &Self,
    ) -> Self {
        let mut weight_4x4 = [[0u8; 16]; 6];
        for i in 0..6 {
            weight_4x4[i] = match lists_4x4[i] {
                ScalingListSyntax::Scan(scan) => scan_to_raster_4x4(&scan),
                ScalingListSyntax::UseDefault => {
                    if i < 3 {
                        transform::DEFAULT_SCALING_LIST_4X4_INTRA
                    } else {
                        transform::DEFAULT_SCALING_LIST_4X4_INTER
                    }
                }
                ScalingListSyntax::NotPresent => {
                    if i == 0 || i == 3 {
                        fallback.weight_4x4[i]
                    } else {
                        weight_4x4[i - 1]
                    }
                }
            };
        }
        let mut large = [[0u8; 64]; 6];
        for i in 0..6 {
            large[i] = match lists_8x8[i] {
                ScalingListSyntax::Scan(scan) => scan_to_raster_8x8(&scan),
                ScalingListSyntax::UseDefault => {
                    if i % 2 == 0 {
                        transform::DEFAULT_SCALING_LIST_8X8_INTRA
                    } else {
                        transform::DEFAULT_SCALING_LIST_8X8_INTER
                    }
                }
                ScalingListSyntax::NotPresent if i < 2 => fallback.weight_8x8[i],
                ScalingListSyntax::NotPresent => large[i - 2],
            };
        }
        let [y_intra, y_inter, cb_intra, cb_inter, cr_intra, cr_inter] = large;
        Self {
            weight_4x4,
            weight_8x8: [y_intra, y_inter],
            chroma_8x8: [[cb_intra, cb_inter], [cr_intra, cr_inter]],
        }
    }

    /// Combines SPS and PPS scaling matrices into the lists reconstruction uses.
    ///
    /// No matrix in either set → flat. SPS only → resolve against the Default
    /// tables. PPS present → resolve against the SPS result (or Default tables
    /// when the SPS carried none), so a picture-level override inherits the
    /// slots it leaves absent.
    pub fn from_syntax(
        sps: Option<(&[ScalingListSyntax<16>; 6], &[ScalingListSyntax<64>; 6])>,
        pps: Option<(
            &[ScalingListSyntax<16>; 6],
            Option<&[ScalingListSyntax<64>; 6]>,
        )>,
    ) -> Self {
        let defaults = Self::default_matrices();
        let sps_lists = sps.map(|(a, b)| Self::resolve(a, b, &defaults));
        match pps {
            None => sps_lists.unwrap_or_default(),
            Some((lists_4x4, lists_8x8)) => {
                let fallback = sps_lists.unwrap_or(defaults);
                let lists_8x8 = match lists_8x8 {
                    Some(lists) => *lists,
                    // PPS without 8x8 (no `transform_8x8_mode_flag`): keep the
                    // fallback's 8x8 slots by pretending both were NotPresent.
                    None => [ScalingListSyntax::NotPresent; 6],
                };
                Self::resolve(lists_4x4, &lists_8x8, &fallback)
            }
        }
    }
}

/// Bitstream scanning order → raster WeightScale, via Table 8-13.
fn scan_to_raster_4x4(scan: &[u8; 16]) -> [u8; 16] {
    let mut out = [0u8; 16];
    for (s, &v) in scan.iter().enumerate() {
        out[ZIGZAG_4X4[s]] = v;
    }
    out
}

/// Bitstream scanning order → raster WeightScale, via Table 8-14.
fn scan_to_raster_8x8(scan: &[u8; 64]) -> [u8; 64] {
    let mut out = [0u8; 64];
    for (s, &v) in scan.iter().enumerate() {
        out[ZIGZAG_8X8[s]] = v;
    }
    out
}

/// The weighting a slice applies after inter prediction.
#[derive(Debug, Clone)]
pub enum PredictionWeights {
    /// No weights: bi-predicted blocks average their two predictions.
    None,
    /// The slice's own weight tables, for lists 0 and 1.
    Explicit([WeightTable; 2]),
    /// Implicit B-slice weights, for every pair of reference indices.
    Implicit(ImplicitWeights),
}

/// Implicit B-slice weights, worked out once per slice for every pair of
/// reference indices. Spec 8.4.2.3.2.
#[derive(Debug, Clone)]
pub struct ImplicitWeights {
    /// `(w0, w1)`, indexed by list 0 index then list 1 index.
    pairs: Vec<Vec<(i32, i32)>>,
}

impl ImplicitWeights {
    /// `lists` are the order counts of the pictures in lists 0 and 1, `None`
    /// for a long-term reference: those are plainly averaged.
    pub fn new(curr_poc: i64, lists: [&[Option<i64>]; 2]) -> Self {
        let scale = |first: Option<i64>, second: Option<i64>| {
            super::direct::temporal_scale(curr_poc, first?, second?)
        };
        let pairs = lists[0]
            .iter()
            .map(|&first| {
                lists[1]
                    .iter()
                    .map(|&second| {
                        let Some(scale) = scale(first, second) else {
                            return (32, 32);
                        };
                        let w1 = scale >> 2;
                        let w0 = 64 - w1;
                        if !(-64..=128).contains(&w1) {
                            (32, 32)
                        } else {
                            (w0, w1)
                        }
                    })
                    .collect()
            })
            .collect();
        Self { pairs }
    }

    fn pair(&self, l0: i8, l1: i8) -> Option<(i32, i32)> {
        let l0 = usize::try_from(l0).ok()?;
        let l1 = usize::try_from(l1).ok()?;
        self.pairs.get(l0)?.get(l1).copied()
    }
}

/// Picture-wide parameters reconstruction needs.
#[derive(Debug, Clone)]
pub struct ReconParams<S = LevelScales> {
    /// In the form that the format wants.
    pub scales: S,
    /// `chroma_qp_index_offset` and `second_chroma_qp_index_offset`, per
    /// component. High profile lets the two chroma planes be quantised
    /// differently, which is why this is a pair and not one value.
    pub chroma_qp_offset: [i32; 2],
    pub constrained_intra: bool,
    /// Whether the macroblocks cover lines of the frame or of one field.
    pub structure: Structure,
    /// Weighting for the current slice.
    pub weights: PredictionWeights,
}

/// Whole frames, flat scaling lists and nothing else in force.
#[cfg(test)]
impl Default for ReconParams {
    fn default() -> Self {
        Self {
            scales: LevelScales::new(&ScalingLists::default(), false),
            chroma_qp_offset: [0; 2],
            constrained_intra: false,
            structure: Structure::Frame,
            weights: PredictionWeights::None,
        }
    }
}

impl ReconParams {
    /// The quantiser of a chroma component in a macroblock whose luma has `qp`.
    #[inline]
    pub fn chroma_qp(&self, qp: u8, comp: usize) -> u8 {
        mb::chroma_qp(qp, self.chroma_qp_offset[comp])
    }
}

/// One macroblock's coefficients, scaled and where the transform wants them,
/// except for the DC levels that go through a transform of their own first.
///
/// Held as a block rather than streamed into the picture because the syntax
/// order and the reconstruction order differ: every coefficient of the
/// macroblock is coded before any of it can be reconstructed, since intra
/// prediction of the second block needs the first block's *final* samples.
///
/// It is reused for the next macroblock. What the coded block pattern leaves
/// out keeps whatever an earlier one left there, and must not be read.
#[derive(Debug, Clone)]
pub struct Residual {
    /// The `I_16x16` luma DC levels, in scan order, if the macroblock has any.
    pub luma_dc: [i16; 16],
    /// The coefficients of each 8x8 luma samples, in the arrangement that
    /// [`super::quarter`] describes for the kind of blocks they are.
    pub luma: [Quarter; 4],
    /// Per component, the four chroma DC levels, if it has any.
    pub chroma_dc: [[i16; 4]; 2],
    /// Per component, the AC coefficients of its four blocks side by side.
    pub chroma: [Quarter; 2],
    /// Which quarters of the luma have no coefficient but the first one of
    /// their blocks, or none (bits 0 to 3), and which chroma components (from
    /// [`Self::CHROMA`] on).
    pub flat: u8,
}

impl Residual {
    /// The bit of [`Self::flat`] for the first chroma component.
    pub const CHROMA: u8 = 1 << 4;
    pub const ALL_FLAT: u8 = 0x3f;
}

impl Default for Residual {
    fn default() -> Self {
        Self {
            luma_dc: [0; 16],
            luma: [[0; 64]; 4],
            chroma_dc: [[0; 4]; 2],
            chroma: [[0; 64]; 2],
            flat: Self::ALL_FLAT,
        }
    }
}

/// Where a macroblock's samples are in one plane of the picture.
#[derive(Debug, Clone, Copy)]
pub(super) struct Place {
    /// The index of the top left sample.
    pub(super) first: usize,
    /// How far apart two lines of the macroblock are.
    pub(super) stride: usize,
}

impl Place {
    #[inline(always)]
    fn of<const INTERLACED: bool>(
        picture: &Window<INTERLACED>,
        state: &PictureState<INTERLACED>,
        addr: MbAddr,
        plane: usize,
    ) -> Self {
        let (x, y) = state.neighbours.origin(addr);
        let (x, y) = if plane == 0 { (x, y) } else { (x / 2, y / 2) };
        if state.neighbours.is_field(addr) {
            // Every other line of the pair.
            let (_, half) = state.neighbours.pair_of(addr);
            return Self {
                first: picture.at(plane, x, y - half * MB_LINES[plane] + half),
                stride: 2 * picture.strides[plane],
            };
        }
        Self {
            first: picture.at(plane, x, y),
            stride: picture.strides[plane],
        }
    }

    /// The index of the sample in column `x` of line `y` of the macroblock.
    #[inline(always)]
    pub(super) fn at(self, x: usize, y: usize) -> usize {
        self.first + y * self.stride + x
    }

    /// The same place seen from that sample.
    #[inline(always)]
    pub(super) fn from(self, x: usize, y: usize) -> Self {
        Self { first: self.at(x, y), ..self }
    }
}

/// Reconstructs one macroblock into `picture`.
///
/// `info` must already hold the macroblock's decoded prediction data: type,
/// intra modes, motion vectors and reference indices.
pub fn reconstruct<const INTERLACED: bool>(
    picture: &mut Window<INTERLACED>,
    state: &PictureState<INTERLACED>,
    refs: [&[RefPicture<'_>]; 2],
    addr: MbAddr,
    info: &MbInfo,
    residual: &mut Residual,
    params: &ReconParams,
) -> Result<(), Error> {
    if info.is_intra() {
        predict_intra_luma(picture, state, addr, info, residual, params)?;
    } else {
        predict_inter(picture, refs, state, addr, info, params)?;
        add_luma_residual(picture, state, addr, info, residual);
    }
    reconstruct_chroma(picture, state, addr, info, residual, params)
}

/// Writes an `I_PCM` macroblock's raw samples into the picture.
///
/// The 384 bytes are 16 rows of 16 luma samples, then eight rows of eight
/// Cb samples, then eight rows of eight Cr samples.
pub fn write_pcm<const INTERLACED: bool>(
    picture: &mut Window<INTERLACED>,
    state: &PictureState<INTERLACED>,
    addr: MbAddr,
    raw: &[u8; 384],
) {
    for (plane, size, from) in [(0, 16, 0), (1, 8, 256), (2, 8, 320)] {
        let place = Place::of(picture, state, addr, plane);
        blit(picture, plane, place, (0, 0), size, &raw[from..from + size * size]);
    }
}

// -- Intra luma -----------------------------------------------------------

fn predict_intra_luma<const INTERLACED: bool>(
    picture: &mut Window<INTERLACED>,
    state: &PictureState<INTERLACED>,
    addr: MbAddr,
    info: &MbInfo,
    residual: &mut Residual,
    params: &ReconParams,
) -> Result<(), Error> {
    let place = Place::of(picture, state, addr, 0);

    match info.mb_type {
        MbType::Intra16x16 { mode, .. } => {
            let mut pred = [0u8; 256];
            let mut top = [0u8; 32];
            let mut left = [0u8; 16];
            let n = gather_luma_neighbours(
                picture, state, addr, 0, 0, 16, 16, params, &mut top, &mut left,
            );
            if !intra::predict_16x16(mode, &n, &mut pred) {
                return Err(unavailable(mode));
            }
            blit(picture, 0, place, (0, 0), 16, &pred);
            add_intra_16x16_residual(picture, place, info, residual, params);
        }
        MbType::IntraNxN if info.transform_8x8 => {
            for blk in 0..4u8 {
                let (bx, by) = luma_8x8_origin(blk);
                let mode = nxn_mode(info.intra_modes[blk as usize * 4])?;
                let mut pred = [0u8; 64];
                let mut top = [0u8; 32];
                let mut left = [0u8; 16];
                let n = gather_luma_neighbours(
                    picture,
                    state,
                    addr,
                    bx,
                    by,
                    8,
                    blk * 4,
                    params,
                    &mut top,
                    &mut left,
                );
                if !intra::predict_8x8(mode, &n, &mut pred) {
                    return Err(unavailable(mode));
                }
                blit(picture, 0, place, (bx, by), 8, &pred);

                AddQuarters {
                    plane: &mut picture.planes[0],
                    to: place.from(bx, by),
                    quarters: std::slice::from_ref(&residual.luma[usize::from(blk)]),
                    coded: u8::from(info.luma_cbf(blk * 4)),
                    flat: residual.flat >> blk,
                    large: true,
                }
                .add();
            }
        }
        MbType::IntraNxN => {
            for blk in 0..16u8 {
                let (bx, by) = luma_4x4_origin(blk);
                let mode = nxn_mode(info.intra_modes[blk as usize])?;
                let mut pred = [0u8; 16];
                let mut top = [0u8; 32];
                let mut left = [0u8; 16];
                let n = gather_luma_neighbours(
                    picture, state, addr, bx, by, 4, blk, params, &mut top, &mut left,
                );
                if !intra::predict_4x4(mode, &n, &mut pred) {
                    return Err(unavailable(mode));
                }
                blit(picture, 0, place, (bx, by), 4, &pred);

                if info.luma_cbf(blk) {
                    let quarter = &residual.luma[usize::from(blk / 4)];
                    quarter::add_separate(
                        &mut picture.planes[0],
                        place.from(bx, by),
                        quarter,
                        usize::from(blk % 4),
                    );
                }
            }
        }
        // I_PCM writes its samples directly and has no residual; the slice
        // layer does that before calling here.
        _ => {}
    }
    Ok(())
}

/// Adds the residual of an `I_16x16` macroblock, whose DC coefficients went
/// through a second transform of their own.
fn add_intra_16x16_residual<const INTERLACED: bool>(
    picture: &mut Window<INTERLACED>,
    place: Place,
    info: &MbInfo,
    residual: &mut Residual,
    params: &ReconParams,
) {
    // Without AC coefficients nothing is left to do without DC coefficients,
    // and what an earlier macroblock left of either must not be used.
    if !info.cbf_luma_dc && info.cbp_luma == 0 {
        return;
    }
    // The DC stage runs once for the whole macroblock; its outputs become the
    // first coefficient of each 4x4 block.
    let mut dc = [0i16; 16];
    if info.cbf_luma_dc {
        dc = unscan_4x4::<INTERLACED>(&residual.luma_dc, info.field);
        transform::dequant_luma_dc(&mut dc, info.qp, params.scales.weights(true, 0));
    }
    for (q, quarter) in residual.luma.iter_mut().enumerate() {
        for (b, first) in quarter[..4].iter_mut().enumerate() {
            *first = dc[dc_index((4 * q + b) as u8)];
        }
    }
    AddQuarters {
        plane: &mut picture.planes[0],
        to: place,
        quarters: &residual.luma,
        coded: 0x0f,
        flat: residual.flat,
        large: false,
    }
    .add();
}

/// Where a 4x4 block's DC coefficient sits in the 4x4 DC array.
///
/// The DC array is a raster of the sixteen blocks, but the blocks themselves
/// are numbered quadrant-major, so this is a re-scan and not the identity.
pub(super) fn dc_index(blk: u8) -> usize {
    let (x, y) = luma_4x4_origin(blk);
    (y / 4) * 4 + x / 4
}

// -- Inter ----------------------------------------------------------------

/// One 4x4 block's reference choice and vector for both lists, in raster
/// block order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct BlockMotion {
    ref_idx: [i8; 2],
    mv: [(i16, i16); 2],
}

impl BlockMotion {
    /// The lowest list this block predicts from.
    fn first_list(&self, addr: MbAddr) -> Result<usize, Error> {
        self.ref_idx
            .iter()
            .position(|&ref_idx| ref_idx != NO_REF)
            .ok_or_else(|| {
                Error::Decode(format!("macroblock {addr} predicts from neither list"))
            })
    }

    /// Whether the prediction is the average of one from each list.
    fn uses_both(&self) -> bool {
        self.ref_idx.iter().all(|&ref_idx| ref_idx != NO_REF)
    }
}

/// One rectangle of the macroblock's motion grid that shares a reference and
/// a vector, in luma samples relative to the macroblock's top-left corner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct MotionRect {
    pub(super) x: usize,
    pub(super) y: usize,
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) motion: BlockMotion,
}

/// Calls `each` with the rectangles of equal motion that make up an inter
/// macroblock.
///
/// Most macroblocks move as one piece and most others as two or four, which is
/// quicker to see than to find by merging blocks.
pub(super) fn for_each_motion_rect(
    info: &MbInfo,
    mut each: impl FnMut(&MotionRect) -> Result<(), Error>,
) -> Result<(), Error> {
    let mut rect = |x: usize, y: usize, width: usize, height: usize| {
        let motion = block_motion(info, luma_4x4_index(x, y));
        each(&MotionRect { x, y, width, height, motion })
    };
    match info.pieces {
        MotionPieces::Whole => rect(0, 0, 16, 16),
        MotionPieces::Quarters => {
            let quarter = |q: u8| block_motion(info, q * 4);
            let [a, b, c, d] = [quarter(0), quarter(1), quarter(2), quarter(3)];
            if a == c && b == d {
                rect(0, 0, 8, 16)?;
                return rect(8, 0, 8, 16);
            }
            for (y, wide) in [(0, a == b), (8, c == d)] {
                if wide {
                    rect(0, y, 16, 8)?;
                } else {
                    rect(0, y, 8, 8)?;
                    rect(8, y, 8, 8)?;
                }
            }
            Ok(())
        }
        MotionPieces::Blocks => {
            let (rects, count) = merge_motion(&motion_grid(info));
            rects[..count].iter().try_for_each(each)
        }
    }
}

/// The motion of one 4x4 block.
fn block_motion(info: &MbInfo, blk: u8) -> BlockMotion {
    let mv = |list: usize| {
        let [x, y] = info.mv[list][usize::from(blk)];
        (x, y)
    };
    BlockMotion {
        ref_idx: [0, 1].map(|list| info.ref_idx_of_block(list, blk)),
        mv: [mv(0), mv(1)],
    }
}

/// The 4x4 motion grid of an inter macroblock, in raster block order.
fn motion_grid(info: &MbInfo) -> [BlockMotion; 16] {
    let mut grid = [BlockMotion {
        ref_idx: [NO_REF; 2],
        mv: [(0, 0); 2],
    }; 16];
    for ry in 0..4 {
        for rx in 0..4 {
            grid[ry * 4 + rx] = block_motion(info, luma_4x4_index(rx * 4, ry * 4));
        }
    }
    grid
}

/// Merges equal neighbouring cells of the 4x4 motion grid into rectangles.
///
/// Motion compensation is defined per 4x4 block, but a partition — and in
/// practice whole macroblocks and rectangular stretches across them — shares
/// one vector and reference. Predicting a larger rectangle with the same
/// vector produces identical samples because every output sample's taps
/// depend only on its position and the vector, never on the block's size.
/// Merging equal neighbours into rectangles cuts a 16x16 inter macroblock
/// from sixteen interpolation setups and gathers to one.
///
/// Returns the rectangles and how many there are. Chroma uses the same
/// rectangles at half position and size, as spec 8.4.1.4 requires: each 4x4
/// luma block owns a 2x2 chroma block.
fn merge_motion(grid: &[BlockMotion; 16]) -> ([MotionRect; 16], usize) {
    let empty = MotionRect {
        x: 0,
        y: 0,
        width: 0,
        height: 0,
        motion: grid[0],
    };
    let mut rects = [empty; 16];
    let mut count = 0;
    let mut covered = [false; 16];
    for ry in 0..4 {
        for rx in 0..4 {
            let cell = ry * 4 + rx;
            if covered[cell] {
                continue;
            }
            let motion = grid[cell];
            // Extend right over cells with the same vector and reference.
            let mut rx_end = rx + 1;
            while rx_end < 4 && grid[ry * 4 + rx_end] == motion && !covered[ry * 4 + rx_end] {
                rx_end += 1;
            }
            // Widths are 4, 8 and 16, and a rectangle starts at a multiple of
            // its own, see `put_block`.
            let widest = [4, 2, 1].into_iter().find(|&n| rx % n == 0 && rx + n <= rx_end);
            rx_end = rx + widest.unwrap_or(1);
            // Extend down while the whole width still matches.
            let mut ry_end = ry + 1;
            'rows: while ry_end < 4 {
                for x in rx..rx_end {
                    let index = ry_end * 4 + x;
                    if covered[index] || grid[index] != motion {
                        break 'rows;
                    }
                }
                ry_end += 1;
            }
            for y in ry..ry_end {
                for x in rx..rx_end {
                    covered[y * 4 + x] = true;
                }
            }
            rects[count] = MotionRect {
                x: rx * 4,
                y: ry * 4,
                width: (rx_end - rx) * 4,
                height: (ry_end - ry) * 4,
                motion,
            };
            count += 1;
        }
    }
    (rects, count)
}

/// Predicts an inter macroblock in all three planes.
fn predict_inter<const INTERLACED: bool>(
    picture: &mut Window<INTERLACED>,
    refs: [&[RefPicture<'_>]; 2],
    state: &PictureState<INTERLACED>,
    addr: MbAddr,
    info: &MbInfo,
    params: &ReconParams,
) -> Result<(), Error> {
    let mut to = Target {
        origin: state.neighbours.origin(addr),
        part: params.structure,
        places: std::array::from_fn(|plane| Place::of(picture, state, addr, plane)),
    };
    if state.neighbours.is_field(addr) {
        // The line of the field.
        to.origin.1 = state.neighbours.mb_y(addr) / 2 * 16;
    }
    for_each_motion_rect(info, |rect| {
        let inputs = PredictionInputs::new(refs, addr, &rect.motion, &params.weights)?;
        // The width picks the code, so that every loop over a row knows its
        // length. Chroma uses the same rectangles at half position and size:
        // each 4x4 luma block's vector moves its own 2x2 chroma block, spec
        // 8.4.1.4.
        match rect.width {
            16 => predict_rect::<INTERLACED, 16, 8>(picture, &to, rect, &inputs),
            8 => predict_rect::<INTERLACED, 8, 4>(picture, &to, rect, &inputs),
            _ => predict_rect::<INTERLACED, 4, 2>(picture, &to, rect, &inputs),
        }
        Ok(())
    })
}

/// The macroblock that is being predicted.
struct Target {
    /// Its top left luma sample, in the frame or the field it is part of.
    origin: (usize, usize),
    /// Which of those.
    part: Structure,
    /// Where it goes in each plane.
    places: [Place; 3],
}

/// A picture to predict from, and the vector into it.
pub(super) type Source<'a> = (RefPicture<'a>, (i32, i32));

/// What a rectangle is predicted from, looked up once for all three planes.
pub(super) struct PredictionInputs<'a> {
    pub(super) first: Source<'a>,
    pub(super) second: Option<Source<'a>>,
    pub(super) weights: BlockWeights<'a>,
}

/// How the predictions of one rectangle become samples.
pub(super) enum BlockWeights<'a> {
    /// As they are, or their average.
    Plain,
    Implicit(i32, i32),
    /// The table and the reference index of the first prediction and of the
    /// second if there is one, see [`explicit_weights`].
    Explicit(IndexedTable<'a>, Option<IndexedTable<'a>>),
}

pub(super) type IndexedTable<'a> = (&'a WeightTable, i8);

impl<'a> PredictionInputs<'a> {
    #[inline(always)]
    pub(super) fn new(
        refs: [&[RefPicture<'a>]; 2],
        addr: MbAddr,
        motion: &BlockMotion,
        weights: &'a PredictionWeights,
    ) -> Result<Self, Error> {
        let first = motion.first_list(addr)?;
        let source = |list: usize| -> Result<Source<'a>, Error> {
            let ref_idx = motion.ref_idx[list];
            let Some(&reference) = refs[list].get(ref_idx.max(0) as usize) else {
                return Err(no_reference(addr, ref_idx));
            };
            let (x, y) = motion.mv[list];
            Ok((reference, (i32::from(x), i32::from(y))))
        };
        let both = motion.uses_both();
        // Before the weights: without a picture there are none either, and the
        // error should name the picture.
        let (first_source, second) = (source(first)?, if both { Some(source(1)?) } else { None });
        let weights = match weights {
            PredictionWeights::Implicit(table) if both => {
                let [l0, l1] = motion.ref_idx;
                let Some((w0, w1)) = table.pair(l0, l1) else {
                    return Err(no_implicit_weights(addr, (l0, l1)));
                };
                if w0 == w1 { BlockWeights::Plain } else { BlockWeights::Implicit(w0, w1) }
            }
            PredictionWeights::None | PredictionWeights::Implicit(_) => BlockWeights::Plain,
            PredictionWeights::Explicit(tables) => {
                let table = |list: usize| (&tables[list], motion.ref_idx[list]);
                let has = |list: usize| tables[list].has(motion.ref_idx[list]);
                // Most references of a slice with weights have none.
                if has(first) || (both && has(1)) {
                    BlockWeights::Explicit(table(first), both.then(|| table(1)))
                } else {
                    BlockWeights::Plain
                }
            }
        };
        Ok(Self { first: first_source, second, weights })
    }
}

/// Both of these are calls of their own to keep the usual path short.
#[cold]
fn no_reference(addr: MbAddr, ref_idx: i8) -> Error {
    Error::Decode(format!(
        "macroblock {addr} references picture {ref_idx}, which is not in the buffer"
    ))
}

#[cold]
fn no_implicit_weights(addr: MbAddr, (l0, l1): (i8, i8)) -> Error {
    Error::Decode(format!(
        "macroblock {addr} has no implicit weights for references ({l0}, {l1})"
    ))
}

/// Per plane, the explicit weights of the first prediction and of the second
/// if there is one. A plane without has plain prediction.
pub(super) fn explicit_weights(
    first: IndexedTable<'_>,
    second: Option<IndexedTable<'_>>,
) -> [Option<[Weight; 2]>; 3] {
    let planes = |(table, ref_idx): IndexedTable<'_>| table.planes(ref_idx);
    let (own, other) = (planes(first), second.map_or([None; 3], planes));
    std::array::from_fn(|plane| explicit_pair(own[plane], other[plane]))
}

/// The explicit weights of two predictions in one plane. One the slice sent no
/// weight for counts once, and if that is so for both there is nothing to do.
fn explicit_pair(first: Option<Weight>, second: Option<Weight>) -> Option<[Weight; 2]> {
    let log2_denom = first.or(second)?.log2_denom;
    let one = Weight {
        log2_denom,
        weight: 1 << log2_denom,
        offset: 0,
    };
    Some([first.unwrap_or(one), second.unwrap_or(one)])
}

/// Predicts one rectangle, `L` luma and `C` chroma samples wide.
fn predict_rect<const INTERLACED: bool, const L: usize, const C: usize>(
    picture: &mut Window<INTERLACED>,
    to: &Target,
    rect: &MotionRect,
    inputs: &PredictionInputs<'_>,
) {
    avx2::run(RectPrediction::<INTERLACED, L, C> { picture, to, rect, inputs });
}

/// Predicts one rectangle in all three planes: `L` luma samples wide, and as
/// many chroma samples, half of them in each plane, `C`.
struct RectPrediction<'a, 'p, const INTERLACED: bool, const L: usize, const C: usize> {
    picture: &'a mut Window<INTERLACED>,
    to: &'a Target,
    rect: &'a MotionRect,
    inputs: &'a PredictionInputs<'p>,
}

impl<const INTERLACED: bool, const L: usize, const C: usize> Kernel
    for RectPrediction<'_, '_, INTERLACED, L, C>
{
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Self { picture, to, rect, inputs } = self;
        let (x, y) = ((to.origin.0 + rect.x) as i32, (to.origin.1 + rect.y) as i32);

        let sources = [Some(&inputs.first), inputs.second.as_ref()];

        // Loops and not closures, which would not be compiled for AVX2: they
        // are too large to be inlined. Nor are there two calls of a filter
        // next to each other, because each is a copy of all of them.
        let mut blocks = [[[0; L]; 16]; 2];
        for (source, out) in sources.into_iter().zip(&mut blocks) {
            let Some(&(reference, mv)) = source else { break };
            let out = &mut out[..rect.height];
            if INTERLACED {
                inter::predict_luma(&reference.luma(), (x, y), mv, out);
            } else {
                inter::predict_luma(&reference.picture.luma(), (x, y), mv, out);
            }
        }
        let block = inputs.combine(&mut blocks, rect.height, [0; 2]);
        put_block::<L, L>(&mut picture.planes[0], to.places[0].from(rect.x, rect.y), block, 0);

        let (x, y) = (x / 2, y / 2);
        let mut blocks = [[[0; L]; 8]; 2];
        for (source, out) in sources.into_iter().zip(&mut blocks) {
            let Some(&(reference, mv)) = source else { break };
            let out = &mut out[..rect.height / 2];
            if INTERLACED {
                let mv = (mv.0, mv.1 + chroma_shift(to.part, reference.part));
                inter::predict_chroma::<C, L>(&reference.chroma(), (x, y), mv, out);
            } else {
                inter::predict_chroma::<C, L>(&reference.picture.chroma(), (x, y), mv, out);
            }
        }
        let block = inputs.combine(&mut blocks, rect.height / 2, [1, 2]);
        // Both planes have the same shape.
        let place = to.places[1].from(rect.x / 2, rect.y / 2);
        let [_, cb, cr] = &mut picture.planes;
        put_block::<L, C>(cb, place, block, 0);
        put_block::<L, C>(cr, place, block, C);
    }
}

/// Writes `W` columns of a block, from column `from` on, to the rows `stride`
/// apart that start at `first` of `plane`.
///
/// Blocks lie in the picture at multiples of their width, which is what makes
/// one check per row enough.
#[inline(always)]
fn put_block<const ALL: usize, const W: usize>(
    plane: &mut [u8],
    Place { first, stride }: Place,
    block: &[[u8; ALL]],
    from: usize,
) {
    debug_assert!(first.is_multiple_of(W) && stride.is_multiple_of(W));
    let places = plane.as_chunks_mut::<W>().0;
    for (y, row) in block.iter().enumerate() {
        places[first / W + y * (stride / W)].copy_from_slice(&row[from..][..W]);
    }
}

impl PredictionInputs<'_> {
    /// Makes one block of the predictions, `height` rows of the first of
    /// `blocks`. `planes` are those its left and right half belong to.
    #[inline(always)]
    fn combine<'b, const W: usize, const H: usize>(
        &self,
        blocks: &'b mut [[[u8; W]; H]; 2],
        height: usize,
        planes: [usize; 2],
    ) -> &'b [[u8; W]] {
        let [block, other] = blocks;
        let (block, other) = (&mut block[..height], &other[..height]);
        match (&self.weights, self.second) {
            (BlockWeights::Plain, None) => {}
            (BlockWeights::Plain, Some(_)) => inter::average_rows(block, other),
            (&BlockWeights::Implicit(w0, w1), _) => {
                for (row, other) in block.iter_mut().zip(other) {
                    inter::implicit_average(row, other, w0, w1);
                }
            }
            (&BlockWeights::Explicit(first, second), _) => {
                let weights = explicit_weights(first, second);
                for (half, plane) in planes.into_iter().enumerate() {
                    let columns = half * W / 2..(half + 1) * W / 2;
                    for (row, other) in block.iter_mut().zip(other) {
                        let (row, other) = (&mut row[columns.clone()], &other[columns.clone()]);
                        match (weights[plane], second) {
                            (None, None) => {}
                            (None, Some(_)) => inter::average(row, other),
                            (Some([own, _]), None) => inter::apply_weight(row, own),
                            (Some([own, others]), Some(_)) => {
                                inter::explicit_average(row, other, own, others);
                            }
                        }
                    }
                }
            }
        }
        block
    }
}

/// What is added to the vertical part of a chroma vector, spec table 8-10.
///
/// A chroma line of a field does not lie in the middle of its two luma lines
/// but a quarter of a chroma line off, up in one field and down in the other.
/// That shows when one field is predicted from the other.
pub(super) fn chroma_shift(current: Structure, reference: Structure) -> i32 {
    match (current, reference) {
        (Structure::Top, Structure::Bottom) => -2,
        (Structure::Bottom, Structure::Top) => 2,
        _ => 0,
    }
}

fn add_luma_residual<const INTERLACED: bool>(
    picture: &mut Window<INTERLACED>,
    state: &PictureState<INTERLACED>,
    addr: MbAddr,
    info: &MbInfo,
    residual: &Residual,
) {
    if info.cbf_luma == 0 {
        return;
    }
    let mut coded = 0;
    for q in 0..4 {
        coded |= u8::from(info.cbf_luma >> (4 * q) & 0x0f != 0) << q;
    }
    AddQuarters {
        to: Place::of(picture, state, addr, 0),
        plane: &mut picture.planes[0],
        quarters: &residual.luma,
        coded,
        flat: residual.flat,
        large: info.transform_8x8,
    }
    .add();
}

// -- Chroma ---------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn reconstruct_chroma<const INTERLACED: bool>(
    picture: &mut Window<INTERLACED>,
    state: &PictureState<INTERLACED>,
    addr: MbAddr,
    info: &MbInfo,
    residual: &mut Residual,
    params: &ReconParams,
) -> Result<(), Error> {
    if info.mb_type == MbType::IPcm {
        return Ok(());
    }
    for comp in 0..2 {
        let plane = comp + 1;
        let place = Place::of(picture, state, addr, plane);

        if info.is_intra() {
            let mode = IntraChromaMode::from_id(info.chroma_mode)
                .ok_or_else(|| Error::Decode(format!("chroma mode {}", info.chroma_mode)))?;
            let mut pred = [0u8; 64];
            let mut top = [0u8; 32];
            let mut left = [0u8; 16];
            let n =
                gather_chroma_neighbours(picture, state, addr, plane, params, &mut top, &mut left);
            let has_left = n.left.is_some();
            if !intra::predict_chroma_8x8(mode, &n, &mut pred) {
                return Err(Error::Decode(format!(
                    "chroma mode {mode:?} needs neighbours that macroblock {addr} does not have"
                )));
            }
            if mode == IntraChromaMode::Dc && !has_left && state.neighbours.in_pairs() {
                predict_beside_half_an_edge(picture, state, addr, plane, params, &mut pred);
            }
            blit(picture, plane, place, (0, 0), 8, &pred);
        }

        if info.cbp_chroma == 0 {
            continue;
        }

        // Without a DC block its coefficients are zero, not what an earlier
        // macroblock left there.
        let mut dc = [0; 4];
        if info.cbf_chroma_dc[comp] {
            dc = residual.chroma_dc[comp];
            let weights = params.scales.weights(info.is_intra(), comp + 1);
            transform::dequant_chroma_dc(&mut dc, params.chroma_qp(info.qp, comp), weights);
        }
        let flat = u8::from(residual.flat & (Residual::CHROMA << comp) != 0);
        let quarter = &mut residual.chroma[comp];
        quarter[..4].copy_from_slice(&dc);
        AddQuarters {
            plane: &mut picture.planes[plane],
            to: place,
            quarters: std::slice::from_ref(quarter),
            coded: u8::from(flat == 0 || dc != [0; 4]),
            flat,
            large: false,
        }
        .add();
    }
    Ok(())
}

// -- Neighbour samples ----------------------------------------------------

/// Gathers the reference samples an intra luma prediction reads.
///
/// `blk` is the 4x4 block index the prediction is for, used to reject
/// neighbours inside this macroblock that have not been reconstructed yet.
/// For a 16x16 prediction it is 0, which rejects the whole macroblock, as it
/// should: an `I_16x16` prediction reads only outside itself.
#[allow(clippy::too_many_arguments)]
fn gather_luma_neighbours<'buf, const INTERLACED: bool>(
    picture: &Window<INTERLACED>,
    state: &PictureState<INTERLACED>,
    addr: MbAddr,
    bx: usize,
    by: usize,
    size: usize,
    blk: u8,
    params: &ReconParams,
    top: &'buf mut [u8; 32],
    left: &'buf mut [u8; 16],
) -> Neighbours<'buf> {
    let n = &state.neighbours;
    if n.in_pairs() {
        let edges = Edges { picture, state, addr, plane: 0, blk, params };
        return edges.gather((bx, by), size, top, left);
    }
    let stride = picture.strides[0];
    let plane = &picture.planes[0];
    let constrained = params.constrained_intra;
    let (mb_x, mb_y) = n.origin(addr);

    // Top row and the top-right group. Reading each sample through
    // intra_sample resolves the macroblock location and slice availability
    // for every sample; for a whole edge that is the same answer repeated,
    // so resolve the edge's macroblock once and copy the samples directly.
    let mut top_len = 0;
    if by > 0 {
        let y = by - 1;
        let row = picture.at(0, mb_x, mb_y + y);
        if (0..size).all(|i| luma_4x4_index(bx + i, y) < blk) {
            top[..size].copy_from_slice(&plane[row + bx..row + bx + size]);
            top_len = size;
            let tr = bx + size;
            if tr + size <= 16 && (0..size).all(|i| luma_4x4_index(tr + i, y) < blk) {
                top[size..2 * size]
                    .copy_from_slice(&plane[row + tr..row + tr + size]);
                top_len = 2 * size;
            }
        }
    } else if let Some(mb) = n.mb_b(addr) {
        let allowed = !constrained || state.at(at_ref(mb)).is_intra();
        if allowed {
            let (ox, oy) = n.origin(mb);
            let row = picture.at(0, ox, oy + 15);
            top[..size].copy_from_slice(&plane[row + bx..row + bx + size]);
            top_len = size;
            let tr = bx + size;
            if tr < 16 {
                // Top-right still lies in the macroblock above.
                top[size..2 * size]
                    .copy_from_slice(&plane[row + tr..row + tr + size]);
                top_len = 2 * size;
            } else if let Some(right) = n.mb_c(addr) {
                let allowed = !constrained || state.at(at_ref(right)).is_intra();
                if allowed {
                    let (rx, ry) = n.origin(right);
                    let start = picture.at(0, rx + (tr - 16), ry + 15);
                    top[size..2 * size].copy_from_slice(&plane[start..start + size]);
                    top_len = 2 * size;
                }
            }
        }
    }

    let has_left = if bx > 0 {
        let x = bx - 1;
        let first = picture.at(0, mb_x + x, mb_y + by);
        let available = (0..size).all(|i| luma_4x4_index(x, by + i) < blk);
        if available {
            for i in 0..size {
                left[i] = plane[first + i * stride];
            }
        }
        available
    } else {
        let allowed = n
            .mb_a(addr)
            .filter(|&mb| !constrained || state.at(at_ref(mb)).is_intra());
        if let Some(mb) = allowed {
            let (ox, oy) = n.origin(mb);
            let first = picture.at(0, ox + 15, oy + by);
            for i in 0..size {
                left[i] = plane[first + i * stride];
            }
            true
        } else {
            false
        }
    };

    let sample = |x: i32, y: i32| intra_sample(picture, state, addr, x, y, blk, params);
    Neighbours {
        top: (top_len > 0).then(|| &top[..top_len]),
        left: has_left.then(|| &left[..size]),
        top_left: sample(bx as i32 - 1, by as i32 - 1),
    }
}

/// The chroma counterpart. A chroma prediction covers the whole macroblock,
/// so its neighbours are always in other macroblocks, and each edge is one
/// contiguous row or column of the neighbouring chroma macroblock.
fn gather_chroma_neighbours<'buf, const INTERLACED: bool>(
    picture: &Window<INTERLACED>,
    state: &PictureState<INTERLACED>,
    addr: MbAddr,
    plane: usize,
    params: &ReconParams,
    top: &'buf mut [u8; 32],
    left: &'buf mut [u8; 16],
) -> Neighbours<'buf> {
    let n = &state.neighbours;
    if n.in_pairs() {
        let edges = Edges { picture, state, addr, plane, blk: 0, params };
        return edges.gather((0, 0), 8, top, left);
    }
    let stride = picture.strides[plane];
    let data = &picture.planes[plane];
    let constrained = params.constrained_intra;

    let has_top = match n.mb_b(addr) {
        Some(mb) if !constrained || state.at(at_ref(mb)).is_intra() => {
            let (ox, oy) = n.origin(mb);
            let row = picture.at(plane, ox / 2, oy / 2 + 7);
            top[..8].copy_from_slice(&data[row..row + 8]);
            true
        }
        _ => false,
    };
    let has_left = match n.mb_a(addr) {
        Some(mb) if !constrained || state.at(at_ref(mb)).is_intra() => {
            let (ox, oy) = n.origin(mb);
            let first = picture.at(plane, ox / 2 + 7, oy / 2);
            for i in 0..8 {
                left[i] = data[first + i * stride];
            }
            true
        }
        _ => false,
    };

    let sample = |x: i32, y: i32| chroma_sample(picture, state, addr, x, y, params, plane);
    Neighbours {
        top: has_top.then(|| &top[..8]),
        left: has_left.then(|| &left[..8]),
        top_left: sample(-1, -1),
    }
}

/// One reconstructed luma sample, if intra prediction may read it.
///
/// `(x, y)` are relative to the current macroblock and may be negative.
/// Returns `None` when the sample is in an unavailable macroblock, in a block
/// of this macroblock that has not been reconstructed yet, or — under
/// `constrained_intra_pred_flag` — in an inter-coded macroblock.
#[inline]
fn intra_sample<const INTERLACED: bool>(
    picture: &Window<INTERLACED>,
    state: &PictureState<INTERLACED>,
    addr: MbAddr,
    x: i32,
    y: i32,
    blk: u8,
    params: &ReconParams,
) -> Option<u8> {
    let at = state.neighbours.luma_location(addr, x, y)?;
    if at.mb == addr {
        // Inside this macroblock: readable only if that block came earlier.
        if luma_4x4_index(at.x, at.y) >= blk {
            return None;
        }
    } else if params.constrained_intra && !state.at(at_ref(at.mb)).is_intra() {
        return None;
    }

    let (mb_x, mb_y) = state.neighbours.origin(at.mb);
    Some(picture.planes[0][picture.at(0, mb_x + at.x, mb_y + at.y)])
}

fn chroma_sample<const INTERLACED: bool>(
    picture: &Window<INTERLACED>,
    state: &PictureState<INTERLACED>,
    addr: MbAddr,
    x: i32,
    y: i32,
    params: &ReconParams,
    plane: usize,
) -> Option<u8> {
    let at = state.neighbours.chroma_location(addr, x, y)?;
    if at.mb == addr {
        return None;
    }
    if params.constrained_intra && !state.at(at_ref(at.mb)).is_intra() {
        return None;
    }
    let (mb_x, mb_y) = state.neighbours.origin(at.mb);
    Some(picture.planes[plane][picture.at(plane, mb_x / 2 + at.x, mb_y / 2 + at.y)])
}

/// The samples around a block in a frame of macroblock pairs.
///
/// The lines to the left of a macroblock can belong to two others: to both
/// field macroblocks of a pair in turn, or one half to each of two frame
/// macroblocks. So every line is looked up on its own.
struct Edges<'a, const INTERLACED: bool> {
    picture: &'a Window<INTERLACED>,
    state: &'a PictureState<INTERLACED>,
    addr: MbAddr,
    plane: usize,
    /// The 4x4 luma block the prediction is for, 0 for a whole macroblock.
    blk: u8,
    params: &'a ReconParams,
}

impl<const INTERLACED: bool> Edges<'_, INTERLACED> {
    /// Where a sample is in its plane, if intra prediction may read it. As in
    /// [`intra_sample`].
    fn find(&self, x: i32, y: i32) -> Option<usize> {
        let n = &self.state.neighbours;
        let at = match self.plane {
            0 => n.luma_location(self.addr, x, y),
            _ => n.chroma_location(self.addr, x, y),
        }?;
        if at.mb == self.addr {
            if luma_4x4_index(at.x, at.y) >= self.blk {
                return None;
            }
        } else if self.params.constrained_intra && !self.state.at(at_ref(at.mb)).is_intra() {
            return None;
        }
        // The line of the frame. Only that has to be in the window: the first
        // line of a macroblock above is not.
        let (pair, half) = n.pair_of(at.mb);
        let size = MB_LINES[self.plane];
        let line = match n.is_field(pair) {
            true => 2 * at.y + half,
            false => half * size + at.y,
        };
        let (mb_x, mb_y) = (n.mb_x(pair), n.mb_y(pair));
        Some(self.picture.at(self.plane, mb_x * size + at.x, mb_y * size + line))
    }

    /// Copies samples to the left of column `x`, from line `y` on. Returns
    /// whether all of them may be read.
    fn left(&self, x: usize, y: usize, to: &mut [u8]) -> bool {
        let samples = &self.picture.planes[self.plane];
        to.iter_mut().zip(y..).all(|(to, y)| {
            let found = self.find(x as i32 - 1, y as i32);
            *to = found.map_or(0, |at| samples[at]);
            found.is_some()
        })
    }

    /// The samples around the block of `size` samples at `(x, y)`.
    fn gather<'buf>(
        &self,
        (x, y): (usize, usize),
        size: usize,
        top: &'buf mut [u8; 32],
        left: &'buf mut [u8; 16],
    ) -> Neighbours<'buf> {
        let samples = &self.picture.planes[self.plane];
        let above = y as i32 - 1;
        let mut top_len = 0;
        // Those above are all in one line of one macroblock, and so are those
        // further to the right. Only smaller blocks predict from the latter.
        let wanted = if self.plane == 0 && size < 16 { 2 * size } else { size };
        while top_len < wanted {
            let Some(at) = self.find((x + top_len) as i32, above) else {
                break;
            };
            top[top_len..][..size].copy_from_slice(&samples[at..][..size]);
            top_len += size;
        }
        let has_left = self.left(x, y, &mut left[..size]);
        Neighbours {
            top: (top_len > 0).then(|| &top[..top_len]),
            left: has_left.then(|| &left[..size]),
            top_left: self.find(x as i32 - 1, above).map(|at| samples[at]),
        }
    }
}

/// Chroma DC prediction where only one half of the left edge can be read.
///
/// That happens to a field macroblock beside two frame macroblocks one of which
/// is inter coded, with constrained intra prediction. The blocks beside the
/// other one do use the edge, spec 8.3.4. `pred` is the prediction without it.
fn predict_beside_half_an_edge<const INTERLACED: bool>(
    picture: &Window<INTERLACED>,
    state: &PictureState<INTERLACED>,
    addr: MbAddr,
    plane: usize,
    params: &ReconParams,
    pred: &mut [u8; 64],
) {
    let edges = Edges { picture, state, addr, plane, blk: 0, params };
    for half in 0..2 {
        let (mut top, mut left) = ([0; 32], [0; 16]);
        if !edges.left(0, 4 * half, &mut left[4 * half..][..4]) {
            continue;
        }
        let mut lines = [0; 16];
        let mut around = edges.gather((0, 0), 8, &mut top, &mut lines);
        around.left = Some(&left[..8]);
        let mut with_edge = [0; 64];
        if intra::predict_chroma_8x8(IntraChromaMode::Dc, &around, &mut with_edge) {
            pred[32 * half..][..32].copy_from_slice(&with_edge[32 * half..][..32]);
        }
    }
}

pub(super) fn at_ref(mb: MbAddr) -> super::neighbour::BlockRef {
    super::neighbour::BlockRef { mb, blk: 0 }
}

// -- Helpers --------------------------------------------------------------

/// Writes a predicted block, `size` samples wide and high, to `(x, y)` in a
/// macroblock.
fn blit<const INTERLACED: bool>(
    picture: &mut Window<INTERLACED>,
    plane: usize,
    place: Place,
    (x, y): (usize, usize),
    size: usize,
    src: &[u8],
) {
    for (row, src) in src.chunks_exact(size).enumerate() {
        picture.planes[plane][place.at(x, y + row)..][..size].copy_from_slice(src);
    }
}

/// Scan order to raster order for a 4x4 block.
///
/// `levels` is indexed by scan position throughout, including for the
/// categories whose DC was coded in a separate block: those leave index 0
/// empty rather than packing the AC coefficients down onto it, so there is no
/// shift to apply here. Applying one anyway moves every AC coefficient a
/// position further along the scan, which turns a horizontal frequency into a
/// vertical one — invisible on symmetric content, and badly wrong on a
/// vertical edge.
///
/// The scan is that of a field macroblock if `field` says so.
#[inline(always)]
fn unscan_4x4<const INTERLACED: bool>(levels: &[i16; 16], field: bool) -> [i16; 16] {
    let scan = if INTERLACED && field { &FIELD_SCAN_4X4 } else { &ZIGZAG_4X4 };
    let mut block = [0i16; 16];
    for (&position, &level) in scan.iter().zip(levels) {
        block[position] = level;
    }
    block
}

pub(super) fn nxn_mode(id: u8) -> Result<IntraNxNMode, Error> {
    IntraNxNMode::from_id(id)
        .ok_or_else(|| Error::Decode(format!("intra mode {id} is not defined")))
}

pub(super) fn unavailable(mode: impl std::fmt::Debug) -> Error {
    Error::Decode(format!(
        "intra mode {mode:?} needs neighbouring samples that are not available"
    ))
}

/// So that `Intra16x16Mode` can go through [`unavailable`] too.
const _: fn(Intra16x16Mode) -> Error = unavailable;

#[cfg(test)]
mod tests {
    use super::super::mb::Partitioning;
    use super::super::picture::Picture;
    use super::*;

    fn params() -> ReconParams {
        ReconParams::default()
    }

    /// Implicit weights derive a pair for every list 0 and list 1 index,
    /// defaulting to 32/32 when the pictures share a POC, one of them is a
    /// long-term reference, or the weight falls outside the spec's range.
    #[test]
    fn implicit_weights_are_a_table_for_every_pair_of_indices() {
        let weights =
            ImplicitWeights::new(4, [&[Some(0), Some(4), None, Some(5)], &[Some(4), None]]);
        // cur 4, poc0 0, poc1 4 gives scale 256: w1 = 64, w0 = 0.
        assert_eq!(weights.pair(0, 0), Some((0, 64)));
        // cur 4, poc0 4, poc1 4 gives td 0: both 32.
        assert_eq!(weights.pair(1, 0), Some((32, 32)));
        assert_eq!(weights.pair(2, 0), Some((32, 32)));
        assert_eq!(weights.pair(0, 1), Some((32, 32)));
        assert_eq!(weights.pair(3, 0), Some((0, 64)), "both on the same side");
        assert_eq!(weights.pair(4, 0), None);
        assert_eq!(weights.pair(0, 2), None);
        assert_eq!(weights.pair(-1, 0), None);
        // Extrapolating five times the distance: 64 - 320 is out of range.
        let far = ImplicitWeights::new(10, [&[Some(0)], &[Some(2)]]);
        assert_eq!(far.pair(0, 0), Some((32, 32)));
    }

    fn frame(picture: &Picture) -> RefPicture<'_> {
        RefPicture { picture, part: Structure::Frame }
    }

    /// One list has a weight for this picture and the other none: the block
    /// that uses both still needs both, in the same denominator.
    #[test]
    fn explicit_weights_of_a_pair_are_filled_up_with_ones() {
        let table = |weight: i32| WeightTable {
            luma: vec![Some(Weight { log2_denom: 5, weight, offset: 3 }), None, None],
            chroma: vec![None, None, Some([Weight { log2_denom: 5, weight, offset: 3 }; 2])],
        };
        let weights = PredictionWeights::Explicit([table(20), table(-7)]);
        let pictures = [100, 200].map(|sample| Picture::ready(1, 1, |_, _, _| sample));
        let lists = pictures.each_ref().map(|picture| [frame(picture); 3]);
        let predict = |ref_idx: [i8; 2]| {
            let motion = BlockMotion { ref_idx, mv: [(0, 0); 2] };
            let inputs =
                PredictionInputs::new([&lists[0], &lists[1]], 0, &motion, &weights).unwrap();
            let mut picture = Window::whole(1, 1);
            let rect = MotionRect { x: 0, y: 0, width: 4, height: 4, motion };
            let state = PictureState::new(1, 1);
            let to = Target {
                origin: (0, 0),
                part: Structure::Frame,
                places: std::array::from_fn(|plane| Place::of(&picture, &state, 0, plane)),
            };
            predict_rect::<false, 4, 2>(&mut picture, &to, &rect, &inputs);
            [picture.planes[0][picture.at(0, 0, 0)], picture.planes[1][picture.at(1, 0, 0)]]
        };
        // ((100 * 20 + 200 * -7 + 32) >> 6) + ((3 + 3 + 1) >> 1), chroma plain.
        assert_eq!(predict([0, 0]), [12, 150]);
        // ((100 * 20 + 200 * 32 + 32) >> 6) + ((3 + 0 + 1) >> 1)
        assert_eq!(predict([0, 1]), [133, 150]);
        assert_eq!(predict([1, 1]), [150, 150]);
        // One list alone: ((200 * -7 + 16) >> 5) + 3, clipped, and 62 + 3.
        assert_eq!(predict([-1, 0]), [0, 200]);
        assert_eq!(predict([0, -1]), [66, 100]);
        // Weights for chroma alone.
        assert_eq!(predict([2, 1]), [150, 133]);
        assert_eq!(predict([2, -1]), [100, 66]);
    }

    /// The error for a picture that is not there names that picture, and not
    /// the weights that are missing because of it.
    #[test]
    fn a_missing_picture_is_named_before_its_weights() {
        let picture = Picture::ready(1, 1, |_, _, _| 100);
        let list = [frame(&picture)];
        let weights = PredictionWeights::Implicit(ImplicitWeights { pairs: Vec::new() });
        let motion = BlockMotion { ref_idx: [0, 1], mv: [(0, 0); 2] };
        let result = PredictionInputs::new([&list, &list], 7, &motion, &weights);
        let error = result.err().expect("an error").to_string();
        assert!(error.contains("macroblock 7 references picture 1"), "{error}");
    }

    /// Implicit weights apply only to blocks that use both lists. A block
    /// that uses one list keeps its unweighted prediction.
    #[test]
    fn implicit_weights_do_not_apply_to_a_block_using_one_list() {
        let first = Picture::ready(1, 1, |_, _, _| 100);
        let second = Picture::ready(1, 1, |_, _, _| 200);
        let refs = [[frame(&first)], [frame(&second)]];
        let mut picture = Window::whole(1, 1);
        let mut state = PictureState::new(1, 1);
        state.begin_macroblock(0, 0);
        let mut info = MbInfo::new(
            MbType::InterB {
                shape: Partitioning::P16x16,
                lists: [super::super::mb::Lists::L0, super::super::mb::Lists::L0],
            },
            26,
        );
        info.ref_idx[0] = [0; 4];
        let params = ReconParams {
            weights: PredictionWeights::Implicit(ImplicitWeights {
                pairs: vec![vec![(32, 32)]],
            }),
            ..params()
        };
        reconstruct(
            &mut picture,
            &state,
            [&refs[0][..], &refs[1][..]],
            0,
            &info,
            &mut Residual::default(),
            &params,
        )
        .expect("reconstruct");
        for (plane, lines) in MB_LINES.into_iter().enumerate() {
            let samples = picture.at(plane, 0, 0)..picture.at(plane, 0, lines);
            assert!(picture.planes[plane][samples].iter().all(|&s| s == 100));
        }
    }

    /// De-zigzagging places every level at its scan position, and a block
    /// whose DC was coded separately — which reaches here with scan position 0
    /// left empty — must come out with the DC position still empty rather than
    /// with its AC coefficients shifted along by one.
    #[test]
    fn dezigzagging_places_every_level_at_its_scan_position() {
        let levels: [i16; 16] = std::array::from_fn(|i| i as i16 + 1);
        let block = unscan_4x4::<false>(&levels, false);
        assert_eq!(block.iter().filter(|&&v| v != 0).count(), 16);
        assert_eq!(block[0], 1);

        let mut ac = levels;
        ac[0] = 0;
        let ac = unscan_4x4::<false>(&ac, false);
        assert_eq!(ac[0], 0, "an AC block must not write the DC position");
        assert_eq!(ac.iter().filter(|&&v| v != 0).count(), 15);
        // Scan position 1 is the first horizontal frequency, raster index 1.
        // Landing on raster index 4 instead would make it a vertical one.
        assert_eq!(ac[1], 2);
    }

    /// The coefficients of one macroblock stay where they are for the next one.
    /// None of them may show in a macroblock that does not have its own.
    #[test]
    fn coefficients_of_an_earlier_macroblock_are_not_used() {
        let used = || Residual {
            luma_dc: [40; 16],
            luma: [[-300; 64]; 4],
            chroma_dc: [[50; 4]; 2],
            chroma: [[-200; 64]; 2],
            flat: Residual::ALL_FLAT,
        };
        let reference = Picture::ready(1, 1, |_, _, _| 100);
        let refs = [frame(&reference)];
        let types = [
            MbType::Inter(Partitioning::P16x16),
            MbType::IntraNxN,
            MbType::Intra16x16 { mode: Intra16x16Mode::Dc, cbp_luma: 0, cbp_chroma: 0 },
        ];
        for (ty, transform_8x8, cbp_chroma) in types.into_iter().flat_map(|ty| {
            [(ty, false, 0), (ty, true, 0), (ty, false, 1)]
        }) {
            // Nothing but what the pattern says is coded: for chroma that is
            // the DC levels, of which only Cr has any here.
            let mut info = MbInfo::new(ty, 30);
            (info.transform_8x8, info.cbp_chroma) = (transform_8x8, cbp_chroma);
            info.cbf_chroma_dc = [false, cbp_chroma == 1];
            let mut state = PictureState::new(1, 1);
            state.begin_macroblock(0, 0);
            let run = |residual: &mut Residual| {
                let mut picture = Window::whole(1, 1);
                reconstruct(&mut picture, &state, [&refs[..], &[][..]], 0, &info, residual, &params())
                    .expect("reconstruct");
                picture.planes
            };
            let mut clean = Residual::default();
            clean.chroma_dc[1] = used().chroma_dc[1];
            let (found, want) = (run(&mut used()), run(&mut clean));
            assert_eq!(found, want, "{ty:?} {transform_8x8} {cbp_chroma}");
            let cr_changed = found[1] != found[2];
            assert_eq!(cr_changed, cbp_chroma == 1, "{ty:?}");
        }
    }

    /// However the blocks of a macroblock move, every one of them is in exactly
    /// one rectangle, that of its own motion, and no rectangle has a width or
    /// place that the kernels cannot write.
    #[test]
    fn rectangles_of_equal_motion_cover_the_macroblock() {
        let mut seed = 1u32;
        for round in 0..2000 {
            // Long runs of equal blocks at first, short ones later.
            let grid: [BlockMotion; 16] = std::array::from_fn(|_| {
                seed = seed.wrapping_mul(0x0019_660d).wrapping_add(0x3c6e_f35f);
                let other = seed >> 16 & 0xfff < 200 + 2 * round;
                BlockMotion { ref_idx: [0, NO_REF], mv: [(i16::from(other), 0), (0, 0)] }
            });
            let (rects, count) = merge_motion(&grid);
            let mut covered = [0; 16];
            for &MotionRect { x, y, width, height, motion } in &rects[..count] {
                assert!([4, 8, 16].contains(&width) && x % width == 0, "{x} {width}");
                for (row, column) in (y / 4..(y + height) / 4)
                    .flat_map(|row| (x / 4..(x + width) / 4).map(move |column| (row, column)))
                {
                    covered[row * 4 + column] += 1;
                    assert_eq!(grid[row * 4 + column], motion, "round {round}");
                }
            }
            assert_eq!(covered, [1; 16], "round {round}");
        }
    }

    /// The DC array is a raster of blocks while the blocks themselves are
    /// numbered quadrant-major, so the mapping is a permutation and not the
    /// identity.
    #[test]
    fn the_luma_dc_index_is_a_permutation_of_the_block_scan() {
        let indices: Vec<usize> = (0..16u8).map(dc_index).collect();
        let mut sorted = indices.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), 16);
        // Block 1 is to the right of block 0, but block 4 opens the next
        // quadrant rather than continuing the raster row.
        assert_eq!(indices[0], 0);
        assert_eq!(indices[1], 1);
        assert_eq!(indices[2], 4);
        assert_eq!(indices[4], 2);
    }

    /// An intra macroblock at the top-left of a picture has no neighbours, so
    /// only the modes that need none can be used. DC is the one that always
    /// works, which is why it is the substituted default everywhere.
    #[test]
    fn the_first_macroblock_predicts_dc_from_nothing() {
        let mut picture = Window::whole(2, 2);
        let mut state = PictureState::new(2, 2);
        state.begin_macroblock(0, 0);

        let info = MbInfo::new(
            MbType::Intra16x16 {
                mode: Intra16x16Mode::Dc,
                cbp_luma: 0,
                cbp_chroma: 0,
            },
            26,
        );
        reconstruct(
            &mut picture,
            &state,
            [&[][..], &[][..]],
            0,
            &info,
            &mut Residual::default(),
            &params(),
        )
        .expect("reconstruct");

        // With no neighbours, DC prediction is the midpoint of the range.
        for y in 0..16 {
            for x in 0..16 {
                assert_eq!(picture.planes[0][picture.at(0, x, y)], 128);
            }
        }
    }

    /// Vertical prediction at the top edge has nothing above it, so it cannot
    /// be used there. The stream is malformed rather than the decoder being
    /// unable, and it must say so instead of predicting from zeroes.
    #[test]
    fn a_mode_without_its_neighbours_is_rejected() {
        let mut picture = Window::whole(2, 2);
        let mut state = PictureState::new(2, 2);
        state.begin_macroblock(0, 0);

        let info = MbInfo::new(
            MbType::Intra16x16 {
                mode: Intra16x16Mode::Vertical,
                cbp_luma: 0,
                cbp_chroma: 0,
            },
            26,
        );
        let err = reconstruct(
            &mut picture,
            &state,
            [&[][..], &[][..]],
            0,
            &info,
            &mut Residual::default(),
            &params(),
        )
        .expect_err("vertical prediction cannot work at the top edge");
        assert!(format!("{err}").contains("not available"), "{err}");
    }

    /// Inter prediction with a zero vector is a straight copy of the
    /// reference, which is the case that has to be exactly right before any
    /// fractional position can be.
    #[test]
    fn a_zero_vector_copies_the_reference_exactly() {
        let sample = |plane: usize, x: usize, y: usize| ((y * 32 + x + plane) % 251) as u8;
        let reference = Picture::ready(2, 2, sample);
        let refs = [RefPicture { picture: &reference, part: Structure::Frame }];

        let mut picture = Window::whole(2, 2);
        let mut state = PictureState::new(2, 2);
        state.begin_macroblock(1, 0);

        let info = MbInfo::new(MbType::Inter(Partitioning::P16x16), 26);
        reconstruct(
            &mut picture,
            &state,
            [&refs[..], &[][..]],
            1,
            &info,
            &mut Residual::default(),
            &params(),
        )
        .expect("reconstruct");

        for (plane, size) in [16, 8, 8].into_iter().enumerate() {
            for y in 0..size {
                for x in size..2 * size {
                    assert_eq!(
                        picture.planes[plane][picture.at(plane, x, y)],
                        sample(plane, x, y),
                        "plane {plane}, sample ({x}, {y})"
                    );
                }
            }
        }
    }

    /// A field predicted from the other field: its chroma lines lie a quarter
    /// of a line higher or lower than half of what the luma vector says, spec
    /// table 8-10.
    #[test]
    fn chroma_moves_a_quarter_line_between_fields_of_different_parity() {
        use Structure::{Bottom, Top};
        // Of a frame of 4 rows: line y of a field has value 4y or 4y + 2.
        let reference = Picture::ready(2, 4, |_, _, y| (2 * y) as u8);
        let cases = [(Top, Top, 0), (Bottom, Bottom, 0), (Top, Bottom, -1), (Bottom, Top, 1)];
        for (part, from, off) in cases {
            let mut picture = Window::<true>::sliding(2, 2);
            picture.grow();
            let mut state = PictureState::<true>::sliding(2, 2);
            state.grow();
            state.begin_macroblock(3, 0);
            let mut info = MbInfo::new(MbType::Inter(Partitioning::P16x16), 26);
            info.field = true;
            // Two lines up, so that nothing is off the picture.
            info.fill_motion(0, 0, 0, 16, 16, [0, -8]);
            let refs = [RefPicture { picture: &reference, part: from }];
            let params = ReconParams { structure: part, ..params() };
            reconstruct(
                &mut picture,
                &state,
                [&refs[..], &[][..]],
                3,
                &info,
                &mut Residual::default(),
                &params,
            )
            .unwrap();
            let line = |plane: usize, y: usize| {
                let x = [16, 8, 8][plane];
                i32::from(picture.planes[plane][picture.at(plane, x, y)])
            };
            let parity = 2 * from.parity() as i32;
            for y in 8..15 {
                // A line further is 4 more, so a quarter of a line is 1.
                assert_eq!(line(1, y), 4 * (y as i32 - 1) + parity + off, "{part:?} from {from:?}");
            }
            for y in 16..30 {
                assert_eq!(line(0, y), 4 * (y as i32 - 2) + parity, "{part:?} from {from:?}");
            }
        }
    }

    /// An inter macroblock with no reference picture is a stream error, not a
    /// reason to predict from grey.
    #[test]
    fn inter_prediction_without_a_reference_is_an_error() {
        let mut picture = Window::whole(2, 2);
        let mut state = PictureState::new(2, 2);
        state.begin_macroblock(0, 0);
        let info = MbInfo::new(MbType::Inter(Partitioning::P16x16), 26);

        let err = reconstruct(
            &mut picture,
            &state,
            [&[][..], &[][..]],
            0,
            &info,
            &mut Residual::default(),
            &params(),
        )
        .expect_err("there is no reference picture");
        assert!(format!("{err}").contains("not in the buffer"), "{err}");
    }

    /// No matrix in either parameter set must stay flat: that is what every
    /// camera in the supported subset sends, and what the decoder used before
    /// scaling lists were wired up.
    #[test]
    fn absent_matrices_resolve_to_flat_lists() {
        let lists = ScalingLists::from_syntax(None, None);
        assert_eq!(lists, ScalingLists::default());
        assert!(lists
            .weight_4x4
            .iter()
            .all(|list| list == &transform::FLAT_WEIGHT_SCALE_4X4));
        assert!(lists
            .weight_8x8
            .iter()
            .all(|list| list == &transform::FLAT_WEIGHT_SCALE_8X8));
    }

    /// Scan-order bitstream values are remapped through the zig-zag so
    /// dequant, which indexes by raster position, sees WeightScale(i, j).
    #[test]
    fn explicit_lists_are_stored_in_raster_order() {
        let mut scan = [0u8; 16];
        for (i, slot) in scan.iter_mut().enumerate() {
            *slot = (i + 1) as u8;
        }
        let lists_4x4 = [ScalingListSyntax::Scan(scan); 6];
        let lists_8x8 = [ScalingListSyntax::NotPresent; 6];
        let lists =
            ScalingLists::resolve(&lists_4x4, &lists_8x8, &ScalingLists::default_matrices());
        // Scan index 2 lands at raster 4 (Table 8-13).
        assert_eq!(lists.weight_4x4[0][4], 3);
        assert_eq!(lists.weight_4x4[0][0], 1);
    }

    /// NotPresent slots inherit: first of each intra/inter group from the
    /// fallback, later slots from the previous resolved list.
    #[test]
    fn not_present_slots_follow_the_fallback_chain() {
        let mut fallback = ScalingLists::default();
        fallback.weight_4x4[0][0] = 11;
        fallback.weight_4x4[3][0] = 22;
        let lists_4x4 = [ScalingListSyntax::NotPresent; 6];
        let lists_8x8 = [ScalingListSyntax::NotPresent; 6];
        let lists = ScalingLists::resolve(&lists_4x4, &lists_8x8, &fallback);
        assert_eq!(lists.weight_4x4[0][0], 11);
        assert_eq!(lists.weight_4x4[1][0], 11);
        assert_eq!(lists.weight_4x4[2][0], 11);
        assert_eq!(lists.weight_4x4[3][0], 22);
        assert_eq!(lists.weight_4x4[4][0], 22);
        assert_eq!(lists.weight_4x4[5][0], 22);
    }

    /// UseDefault always pulls Tables 7-3 / 7-4, never the SPS fallback.
    #[test]
    fn use_default_ignores_the_fallback_and_loads_table_7_3() {
        let lists_4x4 = [
            ScalingListSyntax::UseDefault,
            ScalingListSyntax::NotPresent,
            ScalingListSyntax::NotPresent,
            ScalingListSyntax::UseDefault,
            ScalingListSyntax::NotPresent,
            ScalingListSyntax::NotPresent,
        ];
        let lists_8x8 = [ScalingListSyntax::UseDefault; 6];
        let lists = ScalingLists::resolve(
            &lists_4x4,
            &lists_8x8,
            &ScalingLists::default(), // flat fallback must not leak in
        );
        let expected = ScalingLists::default_matrices();
        assert_eq!(lists.weight_4x4[0], expected.weight_4x4[0]);
        assert_eq!(lists.weight_4x4[1], expected.weight_4x4[0]); // chained
        assert_eq!(lists.weight_4x4[3], expected.weight_4x4[3]);
        assert_eq!(lists.weight_8x8[0], expected.weight_8x8[0]);
        assert_eq!(lists.weight_8x8[1], expected.weight_8x8[1]);
    }

    /// In 4:4:4, 8x8 lists follow for Cb and Cr, intra and inter by turns, and
    /// a list that is not there is the one before it of its own kind (Table
    /// 7-2, fall-back rules for lists 8 to 11).
    #[test]
    fn chroma_8x8_lists_take_after_the_list_before_of_their_kind() {
        let flat = |value| ScalingListSyntax::Scan([value; 64]);
        let absent = ScalingListSyntax::NotPresent;
        let resolved = |lists_8x8| {
            let lists = ScalingLists::resolve(&[absent4(); 6], &lists_8x8, &ScalingLists::default());
            let first = |list: &[u8; 64]| list[0];
            [lists.weight_8x8.each_ref().map(first), lists.chroma_8x8[0].each_ref().map(first),
             lists.chroma_8x8[1].each_ref().map(first)]
        };
        assert_eq!(resolved([flat(20), flat(21), absent, absent, absent, absent]), [[20, 21]; 3]);
        assert_eq!(
            resolved([flat(20), flat(21), flat(22), absent, absent, flat(25)]),
            [[20, 21], [22, 21], [22, 25]]
        );
    }

    fn absent4() -> ScalingListSyntax<16> {
        ScalingListSyntax::NotPresent
    }

    /// The default tables against the spec's own print of them, which is in
    /// scan order. Written as (value, how many in a row).
    #[test]
    fn the_default_matrices_match_the_spec_tables_in_scan_order() {
        fn expand<const N: usize>(runs: &[(u8, usize)]) -> [u8; N] {
            let list: Vec<u8> = runs
                .iter()
                .flat_map(|&(value, count)| std::iter::repeat_n(value, count))
                .collect();
            list.try_into().expect("the runs cover the whole list")
        }
        let intra_4x4 = expand(&[(6, 1), (13, 2), (20, 3), (28, 4), (32, 3), (37, 2), (42, 1)]);
        let inter_4x4 = expand(&[(10, 1), (14, 2), (20, 3), (24, 4), (27, 3), (30, 2), (34, 1)]);
        let intra_8x8 = expand(&[
            (6, 1), (10, 2), (13, 1), (11, 1), (13, 1), (16, 4), (18, 5), (23, 6), (25, 7),
            (27, 8), (29, 7), (31, 6), (33, 5), (36, 4), (38, 3), (40, 2), (42, 1),
        ]);
        let inter_8x8 = expand(&[
            (9, 1), (13, 2), (15, 1), (13, 1), (15, 1), (17, 4), (19, 5), (21, 6), (22, 7),
            (24, 8), (25, 7), (27, 6), (28, 5), (30, 4), (32, 3), (33, 2), (35, 1),
        ]);
        let defaults = ScalingLists::default_matrices();
        for list in 0..3 {
            assert_eq!(defaults.weight_4x4[list], scan_to_raster_4x4(&intra_4x4));
            assert_eq!(defaults.weight_4x4[list + 3], scan_to_raster_4x4(&inter_4x4));
        }
        assert_eq!(defaults.weight_8x8[0], scan_to_raster_8x8(&intra_8x8));
        assert_eq!(defaults.weight_8x8[1], scan_to_raster_8x8(&inter_8x8));
    }

    /// A PPS matrix with absent 8x8 lists must keep the SPS 8x8 weights.
    #[test]
    fn pps_without_8x8_keeps_sps_8x8_lists() {
        let mut scan = transform::DEFAULT_SCALING_LIST_8X8_INTRA;
        scan[0] = 99;
        let sps_4 = [ScalingListSyntax::NotPresent; 6];
        let mut sps_8 = [ScalingListSyntax::NotPresent; 6];
        sps_8[..2].copy_from_slice(&[ScalingListSyntax::Scan(scan), ScalingListSyntax::UseDefault]);
        let pps_4 = [ScalingListSyntax::UseDefault; 6];
        let lists = ScalingLists::from_syntax(Some((&sps_4, &sps_8)), Some((&pps_4, None)));
        assert_eq!(lists.weight_8x8[0][ZIGZAG_8X8[0]], 99);
        assert_eq!(
            lists.weight_8x8[1],
            ScalingLists::default_matrices().weight_8x8[1]
        );
        assert_eq!(
            lists.weight_4x4[0],
            ScalingLists::default_matrices().weight_4x4[0]
        );
    }

    /// Beside two frame macroblocks of which only one is intra, a field
    /// macroblock has half a left edge if intra prediction is constrained. The
    /// chroma blocks beside that half use it, the others do not, and luma has
    /// no use for half an edge.
    #[test]
    fn chroma_dc_uses_half_an_edge() {
        for intra_half in 0..2 {
            let mut picture = Window::<true>::sliding_in_pairs(2, 2);
            let mut state = PictureState::<true>::sliding_in_pairs(2, 2);
            let dc = MbType::Intra16x16 { mode: Intra16x16Mode::Dc, cbp_luma: 0, cbp_chroma: 0 };
            state.neighbours.begin_pair(0, 0);
            state.neighbours.set_field(0, false);
            for half in 0..2 {
                let ty = if half == intra_half { dc } else { MbType::Inter(Partitioning::P16x16) };
                state.put(2 * half, 0, MbInfo::new(ty, 26));
            }
            for (plane, size) in MB_LINES.into_iter().enumerate() {
                for y in 0..2 * size {
                    let at = picture.at(plane, 0, y);
                    // Even lines have 40 and odd ones 60.
                    let sample = 40 + 20 * (y % 2) as u8;
                    picture.planes[plane][at..][..size].fill(sample);
                }
            }
            state.neighbours.begin_pair(1, 0);
            state.neighbours.set_field(1, true);
            for (parity, structure) in [Structure::Top, Structure::Bottom].into_iter().enumerate() {
                let mut info = MbInfo::new(dc, 26);
                info.field = true;
                let params = ReconParams { constrained_intra: true, structure, ..params() };
                let addr = 1 + 2 * parity;
                let mut residual = Residual::default();
                reconstruct(&mut picture, &state, [&[][..]; 2], addr, &info, &mut residual, &params)
                    .unwrap();
                for y in 0..8 {
                    let beside = y / 4 == intra_half;
                    let want = if beside { 40 + 20 * parity as u8 } else { 128 };
                    for x in 8..16 {
                        let sample = picture.planes[1][picture.at(1, x, 2 * y + parity)];
                        assert_eq!(sample, want, "field {parity}, ({x}, {y})");
                    }
                }
                assert_eq!(picture.planes[0][picture.at(0, 20, 8 + parity)], 128);
            }
        }
    }
}
