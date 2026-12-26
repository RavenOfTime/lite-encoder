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

use super::inter::{Weight, WeightTable};
use super::intra::{self, Intra16x16Mode, IntraChromaMode, IntraNxNMode, Neighbours};
use super::mb::{self, MbType};
use super::neighbour::{luma_4x4_index, luma_4x4_origin, luma_8x8_origin, MbAddr};
use super::picture::{BandedPlane, PartPlane, RefPicture, Structure};
use super::residual::{FIELD_SCAN_4X4, FIELD_SCAN_8X8, ZIGZAG_4X4, ZIGZAG_8X8};
use super::state::{MbInfo, MotionPieces, PictureState, NO_REF};
use super::transform;
use super::window::Window;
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
    /// Luma only: 4:2:0 High profile defines just the intra and inter luma
    /// 8x8 lists.
    pub weight_8x8: [[u8; 64]; 2],
}

impl Default for ScalingLists {
    fn default() -> Self {
        Self {
            weight_4x4: [transform::FLAT_WEIGHT_SCALE_4X4; 6],
            weight_8x8: [transform::FLAT_WEIGHT_SCALE_8X8; 2],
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
        Self {
            weight_4x4: [
                transform::DEFAULT_SCALING_LIST_4X4_INTRA,
                transform::DEFAULT_SCALING_LIST_4X4_INTRA,
                transform::DEFAULT_SCALING_LIST_4X4_INTRA,
                transform::DEFAULT_SCALING_LIST_4X4_INTER,
                transform::DEFAULT_SCALING_LIST_4X4_INTER,
                transform::DEFAULT_SCALING_LIST_4X4_INTER,
            ],
            weight_8x8: [
                transform::DEFAULT_SCALING_LIST_8X8_INTRA,
                transform::DEFAULT_SCALING_LIST_8X8_INTER,
            ],
        }
    }

    /// Applies the 7.4.2.1.1.1 fallback rules to one scaling matrix.
    ///
    /// `fallback` supplies the lists used when a slot is [`ScalingListSyntax::NotPresent`]
    /// and that slot is the first of its intra/inter group (indices 0 and 3 for
    /// 4x4, 0 and 1 for 8x8). When resolving an SPS matrix that is Default
    /// tables; when resolving a PPS matrix that is the already-resolved SPS
    /// lists, or the Default tables if the SPS carried none.
    pub fn resolve(
        lists_4x4: &[ScalingListSyntax<16>; 6],
        lists_8x8: &[ScalingListSyntax<64>; 2],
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
        let mut weight_8x8 = [[0u8; 64]; 2];
        for i in 0..2 {
            weight_8x8[i] = match lists_8x8[i] {
                ScalingListSyntax::Scan(scan) => scan_to_raster_8x8(&scan),
                ScalingListSyntax::UseDefault => {
                    if i == 0 {
                        transform::DEFAULT_SCALING_LIST_8X8_INTRA
                    } else {
                        transform::DEFAULT_SCALING_LIST_8X8_INTER
                    }
                }
                ScalingListSyntax::NotPresent => fallback.weight_8x8[i],
            };
        }
        Self {
            weight_4x4,
            weight_8x8,
        }
    }

    /// Combines SPS and PPS scaling matrices into the lists reconstruction uses.
    ///
    /// No matrix in either set → flat. SPS only → resolve against the Default
    /// tables. PPS present → resolve against the SPS result (or Default tables
    /// when the SPS carried none), so a picture-level override inherits the
    /// slots it leaves absent.
    pub fn from_syntax(
        sps: Option<(&[ScalingListSyntax<16>; 6], &[ScalingListSyntax<64>; 2])>,
        pps: Option<(
            &[ScalingListSyntax<16>; 6],
            Option<&[ScalingListSyntax<64>; 2]>,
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
                    None => [ScalingListSyntax::NotPresent; 2],
                };
                Self::resolve(lists_4x4, &lists_8x8, &fallback)
            }
        }
    }

    /// The 4x4 list for a plane, spec table 7-2 ordering.
    fn list_4x4(&self, intra: bool, plane: usize) -> &[u8; 16] {
        &self.weight_4x4[if intra { plane } else { 3 + plane }]
    }

    fn list_8x8(&self, intra: bool) -> &[u8; 64] {
        &self.weight_8x8[usize::from(!intra)]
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
pub struct ReconParams {
    pub scaling: ScalingLists,
    /// `chroma_qp_index_offset` and `second_chroma_qp_index_offset`, per
    /// component. High profile lets the two chroma planes be quantised
    /// differently, which is why this is a pair and not one value.
    pub chroma_qp_offset: [i32; 2],
    pub constrained_intra: bool,
    /// Whether the picture is a frame or a field.
    pub structure: Structure,
    /// Weighting for the current slice.
    pub weights: PredictionWeights,
}

/// One macroblock's decoded coefficient levels, before dequantisation.
///
/// Held as a block rather than streamed into the picture because the syntax
/// order and the reconstruction order differ: every coefficient of the
/// macroblock is coded before any of it can be reconstructed, since intra
/// prediction of the second block needs the first block's *final* samples.
#[derive(Debug, Clone)]
pub struct Residual {
    /// The `I_16x16` luma DC block, in scan order.
    pub luma_dc: [i16; 16],
    /// Per 4x4 luma block, in scan order. For `I_16x16` these are AC only and
    /// position 0 is unused.
    pub luma: [[i16; 16]; 16],
    /// Per 8x8 luma block, when `transform_size_8x8_flag` is set.
    pub luma_8x8: [[i16; 64]; 4],
    /// Per component, the four chroma DC coefficients.
    pub chroma_dc: [[i16; 4]; 2],
    /// Per component, per 4x4 chroma block: AC coefficients only.
    pub chroma: [[[i16; 16]; 4]; 2],
}

impl Default for Residual {
    fn default() -> Self {
        Self {
            luma_dc: [0; 16],
            luma: [[0; 16]; 16],
            luma_8x8: [[0; 64]; 4],
            chroma_dc: [[0; 4]; 2],
            chroma: [[[0; 16]; 4]; 2],
        }
    }
}

/// Where a macroblock's samples are in one plane of the picture.
#[derive(Debug, Clone, Copy)]
struct Place {
    /// The index of the top left sample.
    first: usize,
    /// How far apart two lines of the macroblock are.
    stride: usize,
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
        Self {
            first: picture.at(plane, x, y),
            stride: picture.strides[plane],
        }
    }

    /// The index of the sample in column `x` of line `y` of the macroblock.
    #[inline(always)]
    fn at(self, x: usize, y: usize) -> usize {
        self.first + y * self.stride + x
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
    residual: &Residual,
    params: &ReconParams,
) -> Result<(), Error> {
    if info.is_intra() {
        predict_intra_luma(picture, state, addr, info, residual, params)?;
    } else {
        predict_inter(picture, refs, state, addr, info, params)?;
        add_luma_residual(picture, state, addr, info, residual, params);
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
    residual: &Residual,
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
            add_intra_16x16_residual(picture, addr, state, info, residual, params);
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

                if info.luma_cbf(blk * 4) {
                    let mut block = unscan_8x8::<INTERLACED>(&residual.luma_8x8[blk as usize], info.field);
                    transform::dequant_8x8(&mut block, info.qp, params.scaling.list_8x8(true));
                    transform::inverse_8x8(&mut block);
                    transform::add_residual_8x8(
                        &mut picture.planes[0],
                        place.at(bx, by),
                        place.stride,
                        &block,
                    );
                }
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
                    let mut block = unscan_4x4::<INTERLACED>(&residual.luma[blk as usize], info.field);
                    transform::dequant_4x4(
                        &mut block,
                        info.qp,
                        params.scaling.list_4x4(true, 0),
                        false,
                    );
                    transform::inverse_4x4(&mut block);
                    transform::add_residual_4x4(
                        &mut picture.planes[0],
                        place.at(bx, by),
                        place.stride,
                        &block,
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
    addr: MbAddr,
    state: &PictureState<INTERLACED>,
    info: &MbInfo,
    residual: &Residual,
    params: &ReconParams,
) {
    let place = Place::of(picture, state, addr, 0);
    let weights = params.scaling.list_4x4(true, 0);

    // The DC stage runs once for the whole macroblock; its outputs become
    // position 0 of each 4x4 block.
    let mut dc = [0i16; 16];
    if info.cbf_luma_dc {
        dc = unscan_4x4::<INTERLACED>(&residual.luma_dc, info.field);
    }
    transform::dequant_luma_dc(&mut dc, info.qp, weights);

    for blk in 0..16u8 {
        let (bx, by) = luma_4x4_origin(blk);
        // The residual buffer is reused across macroblocks, so an uncoded AC
        // block must be treated as zero rather than as whatever the previous
        // macroblock left there.
        let coded = info.luma_cbf(blk);
        let mut block = if coded {
            unscan_4x4::<INTERLACED>(&residual.luma[blk as usize], info.field)
        } else {
            [0i16; 16]
        };
        if coded {
            transform::dequant_4x4(&mut block, info.qp, weights, true);
        }
        // The DC values are indexed by 4x4 block in the quadrant-major scan,
        // laid out as a 4x4 grid of blocks.
        block[0] = dc[dc_index(blk)];
        transform::inverse_4x4(&mut block);
        transform::add_residual_4x4(&mut picture.planes[0], place.at(bx, by), place.stride, &block);
    }
}

/// Where a 4x4 block's DC coefficient sits in the 4x4 DC array.
///
/// The DC array is a raster of the sixteen blocks, but the blocks themselves
/// are numbered quadrant-major, so this is a re-scan and not the identity.
fn dc_index(blk: u8) -> usize {
    let (x, y) = luma_4x4_origin(blk);
    (y / 4) * 4 + x / 4
}

// -- Inter ----------------------------------------------------------------

/// One 4x4 block's reference choice and vector for both lists, in raster
/// block order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BlockMotion {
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
struct MotionRect {
    x: usize,
    y: usize,
    width: usize,
    height: usize,
    motion: BlockMotion,
}

/// Calls `each` with the rectangles of equal motion that make up an inter
/// macroblock.
///
/// Most macroblocks move as one piece and most others as two or four, which is
/// quicker to see than to find by merging blocks.
fn for_each_motion_rect(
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
    let origin = state.neighbours.origin(addr);
    let part = params.structure;
    for_each_motion_rect(info, |rect| {
        let inputs = PredictionInputs::new(refs, addr, &rect.motion, &params.weights)?;
        // The width picks the code, so that every loop over a row knows its
        // length. Chroma uses the same rectangles at half position and size:
        // each 4x4 luma block's vector moves its own 2x2 chroma block, spec
        // 8.4.1.4.
        match rect.width {
            16 => predict_rect::<INTERLACED, 16, 8>(picture, origin, part, rect, &inputs),
            12 => predict_rect::<INTERLACED, 12, 6>(picture, origin, part, rect, &inputs),
            8 => predict_rect::<INTERLACED, 8, 4>(picture, origin, part, rect, &inputs),
            _ => predict_rect::<INTERLACED, 4, 2>(picture, origin, part, rect, &inputs),
        }
        Ok(())
    })
}

/// A picture to predict from, and the vector into it.
type Source<'a> = (RefPicture<'a>, (i32, i32));

/// What a rectangle is predicted from, looked up once for all three planes.
struct PredictionInputs<'a> {
    first: Source<'a>,
    second: Option<Source<'a>>,
    weights: BlockWeights,
}

/// How the predictions of one rectangle become samples.
enum BlockWeights {
    /// As they are, or their average.
    Plain,
    Implicit(i32, i32),
    /// Per plane, the weights of the first prediction and of the second if
    /// there is one. A plane without has plain prediction.
    Explicit([Option<[Weight; 2]>; 3]),
}

impl<'a> PredictionInputs<'a> {
    fn new(
        refs: [&[RefPicture<'a>]; 2],
        addr: MbAddr,
        motion: &BlockMotion,
        weights: &PredictionWeights,
    ) -> Result<Self, Error> {
        let first = motion.first_list(addr)?;
        let source = |list: usize| -> Result<Source<'a>, Error> {
            let ref_idx = motion.ref_idx[list];
            let reference = refs[list].get(ref_idx.max(0) as usize).copied().ok_or_else(|| {
                Error::Decode(format!(
                    "macroblock {addr} references picture {ref_idx}, which is not in the buffer"
                ))
            })?;
            let (x, y) = motion.mv[list];
            Ok((reference, (i32::from(x), i32::from(y))))
        };
        let mut inputs = Self {
            first: source(first)?,
            second: None,
            weights: BlockWeights::Plain,
        };
        if motion.uses_both() {
            inputs.second = Some(source(1)?);
        }
        match weights {
            PredictionWeights::None => {}
            PredictionWeights::Implicit(table) => {
                if motion.uses_both() {
                    let [l0, l1] = motion.ref_idx;
                    let (w0, w1) = table.pair(l0, l1).ok_or_else(|| {
                        Error::Decode(format!(
                            "macroblock {addr} has no implicit weights for references ({l0}, {l1})"
                        ))
                    })?;
                    if w0 != w1 {
                        inputs.weights = BlockWeights::Implicit(w0, w1);
                    }
                }
            }
            PredictionWeights::Explicit(tables) => {
                let own = tables[first].planes(motion.ref_idx[first]);
                let other = if motion.uses_both() {
                    tables[1].planes(motion.ref_idx[1])
                } else {
                    [None; 3]
                };
                inputs.weights = BlockWeights::Explicit(std::array::from_fn(|plane| {
                    explicit_pair(own[plane], other[plane])
                }));
            }
        }
        Ok(inputs)
    }

    /// Predicts one block of plane `plane` into the picture. `predict` does
    /// one motion-compensated prediction.
    #[inline(always)]
    fn block<const W: usize, const INTERLACED: bool>(
        &self,
        picture: &mut Window<INTERLACED>,
        plane: usize,
        (x, y): (usize, usize),
        height: usize,
        predict: impl Fn(RefPicture<'_>, (i32, i32), &mut [[u8; W]]),
    ) {
        let mut block = [[0u8; W]; 16];
        let block = &mut block[..height];
        predict(self.first.0, self.first.1, block);
        let explicit = match &self.weights {
            BlockWeights::Explicit(planes) => planes[plane],
            _ => None,
        };
        if let Some((reference, mv)) = self.second {
            let mut other = [[0u8; W]; 16];
            let other = &mut other[..height];
            predict(reference, mv, other);
            let (block, other) = (block.as_flattened_mut(), other.as_flattened());
            match (&self.weights, explicit) {
                (&BlockWeights::Implicit(w0, w1), _) => {
                    super::inter::implicit_average(block, other, w0, w1);
                }
                (_, Some([own, second])) => {
                    super::inter::explicit_average(block, other, own, second);
                }
                _ => super::inter::average(block, other),
            }
        } else if let Some([weight, _]) = explicit {
            super::inter::apply_weight(block.as_flattened_mut(), weight);
        }
        let stride = picture.strides[plane];
        let mut at = picture.at(plane, x, y);
        for row in block {
            picture.planes[plane][at..at + W].copy_from_slice(row);
            at += stride;
        }
    }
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

/// Predicts one rectangle, `L` luma and `C` chroma samples wide. `part` is what
/// the macroblock is part of: the frame or a field.
fn predict_rect<const INTERLACED: bool, const L: usize, const C: usize>(
    picture: &mut Window<INTERLACED>,
    origin: (usize, usize),
    part: Structure,
    rect: &MotionRect,
    inputs: &PredictionInputs<'_>,
) {
    let (x, y) = (origin.0 + rect.x, origin.1 + rect.y);
    inputs.block::<L, INTERLACED>(picture, 0, (x, y), rect.height, |reference, mv, out| {
        match reference_plane::<INTERLACED>(reference, 0) {
            ReferencePlane::Frame(plane) => super::inter::luma_block(&plane, x as i32, y as i32, mv, out),
            ReferencePlane::Part(plane) => super::inter::luma_block(&plane, x as i32, y as i32, mv, out),
        }
    });
    let (x, y) = (x / 2, y / 2);
    for plane in 1..3 {
        inputs.block::<C, INTERLACED>(picture, plane, (x, y), rect.height / 2, |reference, mv, out| {
            match reference_plane::<INTERLACED>(reference, plane) {
                ReferencePlane::Frame(plane) => {
                    super::inter::chroma_block(&plane, x as i32, y as i32, mv, out);
                }
                ReferencePlane::Part(plane) => {
                    let mv = (mv.0, mv.1 + chroma_shift(part, reference.part));
                    super::inter::chroma_block(&plane, x as i32, y as i32, mv, out);
                }
            }
        });
    }
}

/// A plane to predict from.
enum ReferencePlane<'a> {
    /// Of a frame of progressive video.
    Frame(BandedPlane<'a>),
    /// Of a frame of interlaced video, or of a field.
    Part(PartPlane<'a>),
}

#[inline(always)]
fn reference_plane<const INTERLACED: bool>(
    reference: RefPicture<'_>,
    plane: usize,
) -> ReferencePlane<'_> {
    if INTERLACED {
        ReferencePlane::Part(reference.plane(plane))
    } else if plane == 0 {
        ReferencePlane::Frame(reference.picture.luma())
    } else {
        ReferencePlane::Frame(reference.picture.chroma(plane - 1))
    }
}

/// What is added to the vertical part of a chroma vector, spec table 8-10.
///
/// A chroma line of a field does not lie in the middle of its two luma lines
/// but a quarter of a chroma line off, up in one field and down in the other.
/// That shows when one field is predicted from the other.
fn chroma_shift(current: Structure, reference: Structure) -> i32 {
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
    params: &ReconParams,
) {
    let place = Place::of(picture, state, addr, 0);

    if info.transform_8x8 {
        for blk in 0..4u8 {
            if !info.luma_cbf(blk * 4) {
                continue;
            }
            let (bx, by) = luma_8x8_origin(blk);
            let mut block = unscan_8x8::<INTERLACED>(&residual.luma_8x8[blk as usize], info.field);
            transform::dequant_8x8(&mut block, info.qp, params.scaling.list_8x8(false));
            transform::inverse_8x8(&mut block);
            transform::add_residual_8x8(
                &mut picture.planes[0],
                place.at(bx, by),
                place.stride,
                &block,
            );
        }
        return;
    }

    for blk in 0..16u8 {
        if !info.luma_cbf(blk) {
            continue;
        }
        let (bx, by) = luma_4x4_origin(blk);
        let mut block = unscan_4x4::<INTERLACED>(&residual.luma[blk as usize], info.field);
        transform::dequant_4x4(
            &mut block,
            info.qp,
            params.scaling.list_4x4(false, 0),
            false,
        );
        transform::inverse_4x4(&mut block);
        transform::add_residual_4x4(
            &mut picture.planes[0],
            place.at(bx, by),
            place.stride,
            &block,
        );
    }
}

// -- Chroma ---------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn reconstruct_chroma<const INTERLACED: bool>(
    picture: &mut Window<INTERLACED>,
    state: &PictureState<INTERLACED>,
    addr: MbAddr,
    info: &MbInfo,
    residual: &Residual,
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
            if !intra::predict_chroma_8x8(mode, &n, &mut pred) {
                return Err(Error::Decode(format!(
                    "chroma mode {mode:?} needs neighbours that macroblock {addr} does not have"
                )));
            }
            blit(picture, plane, place, (0, 0), 8, &pred);
        }

        if info.cbp_chroma == 0 {
            continue;
        }

        let qp = mb::chroma_qp(info.qp, params.chroma_qp_offset[comp]);
        let weights = params.scaling.list_4x4(info.is_intra(), comp + 1);

        // The residual buffer is reused across macroblocks; an uncoded chroma
        // DC block contributes zero rather than the previous macroblock's
        // coefficients.
        let mut dc = if info.cbf_chroma_dc[comp] {
            residual.chroma_dc[comp]
        } else {
            [0; 4]
        };
        transform::dequant_chroma_dc(&mut dc, qp, weights);

        for (blk, &dc_level) in dc.iter().enumerate() {
            // Chroma DC is always coded; AC only when the pattern says 2
            // and the coded-block flag says this block has coefficients.
            let coded_ac =
                info.cbp_chroma == 2 && info.chroma_cbf(comp, blk as u8);
            if !coded_ac && dc_level == 0 {
                continue;
            }
            let mut block = if coded_ac {
                unscan_4x4::<INTERLACED>(&residual.chroma[comp][blk], info.field)
            } else {
                [0; 16]
            };
            if coded_ac {
                transform::dequant_4x4(&mut block, qp, weights, true);
            }
            block[0] = dc_level;
            transform::inverse_4x4(&mut block);
            let (bx, by) = ((blk % 2) * 4, (blk / 2) * 4);
            transform::add_residual_4x4(
                &mut picture.planes[plane],
                place.at(bx, by),
                place.stride,
                &block,
            );
        }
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

fn at_ref(mb: MbAddr) -> super::neighbour::BlockRef {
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

#[inline(always)]
fn unscan_8x8<const INTERLACED: bool>(levels: &[i16; 64], field: bool) -> [i16; 64] {
    let scan = if INTERLACED && field { &FIELD_SCAN_8X8 } else { &ZIGZAG_8X8 };
    let mut block = [0i16; 64];
    // Most blocks have nothing but zeros in the later part of the scan, so
    // look at eight levels at a time first.
    let positions = scan.as_chunks::<8>().0;
    for (levels, positions) in levels.as_chunks::<8>().0.iter().zip(positions) {
        if levels.iter().fold(0, |any, &level| any | level) != 0 {
            for (&level, &position) in levels.iter().zip(positions) {
                block[position] = level;
            }
        }
    }
    block
}

fn nxn_mode(id: u8) -> Result<IntraNxNMode, Error> {
    IntraNxNMode::from_id(id)
        .ok_or_else(|| Error::Decode(format!("intra mode {id} is not defined")))
}

fn unavailable(mode: impl std::fmt::Debug) -> Error {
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
        ReconParams {
            scaling: ScalingLists::default(),
            chroma_qp_offset: [0; 2],
            constrained_intra: false,
            structure: Structure::Frame,
            weights: PredictionWeights::None,
        }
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
            luma: vec![Some(Weight { log2_denom: 5, weight, offset: 3 }), None],
            chroma: vec![None, None],
        };
        let weights = PredictionWeights::Explicit([table(20), table(-7)]);
        let pictures = [100, 200].map(|sample| Picture::ready(1, 1, |_, _, _| sample));
        let lists = pictures.each_ref().map(|picture| [frame(picture); 2]);
        let predict = |ref_idx: [i8; 2]| {
            let motion = BlockMotion { ref_idx, mv: [(0, 0); 2] };
            let inputs =
                PredictionInputs::new([&lists[0], &lists[1]], 0, &motion, &weights).unwrap();
            let mut picture = Window::whole(1, 1);
            let rect = MotionRect { x: 0, y: 0, width: 4, height: 4, motion };
            predict_rect::<false, 4, 2>(&mut picture, (0, 0), Structure::Frame, &rect, &inputs);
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
            scaling: ScalingLists::default(),
            chroma_qp_offset: [0; 2],
            constrained_intra: false,
            structure: Structure::Frame,
            weights: PredictionWeights::Implicit(ImplicitWeights {
                pairs: vec![vec![(32, 32)]],
            }),
        };
        reconstruct(
            &mut picture,
            &state,
            [&refs[0][..], &refs[1][..]],
            0,
            &info,
            &Residual::default(),
            &params,
        )
        .expect("reconstruct");
        for plane in 0..3 {
            let from = picture.at(plane, 0, 0);
            assert!(picture.planes[plane][from..].iter().all(|&s| s == 100));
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

        let levels: [i16; 64] = std::array::from_fn(|i| i as i16 + 1);
        assert_eq!(
            unscan_8x8::<false>(&levels, false).iter().filter(|&&v| v != 0).count(),
            64
        );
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
            &Residual::default(),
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
            &Residual::default(),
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
            &Residual::default(),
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
                &Residual::default(),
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
            &Residual::default(),
            &params(),
        )
        .expect_err("there is no reference picture");
        assert!(format!("{err}").contains("not in the buffer"), "{err}");
    }

    /// The scaling list selection follows table 7-2: intra lists first, then
    /// inter, luma before the chroma planes.
    #[test]
    fn scaling_lists_are_selected_by_prediction_mode_and_plane() {
        let mut scaling = ScalingLists::default();
        for (i, list) in scaling.weight_4x4.iter_mut().enumerate() {
            list[0] = i as u8;
        }
        assert_eq!(scaling.list_4x4(true, 0)[0], 0);
        assert_eq!(scaling.list_4x4(true, 2)[0], 2);
        assert_eq!(scaling.list_4x4(false, 0)[0], 3);
        assert_eq!(scaling.list_4x4(false, 2)[0], 5);

        scaling.weight_8x8[1][0] = 9;
        assert_eq!(scaling.list_8x8(true)[0], 16);
        assert_eq!(scaling.list_8x8(false)[0], 9);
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
        let lists_8x8 = [ScalingListSyntax::NotPresent; 2];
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
        let lists_8x8 = [ScalingListSyntax::NotPresent; 2];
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
        let lists_8x8 = [ScalingListSyntax::UseDefault, ScalingListSyntax::UseDefault];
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
        let sps_8 = [ScalingListSyntax::Scan(scan), ScalingListSyntax::UseDefault];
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
}
