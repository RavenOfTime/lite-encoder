//! The frame header OBU: `uncompressed_header()` with everything below it
//! (5.9), the values its semantics derive (6.8), the choice of references
//! from two explicit ones (7.8), and the header part of what is kept in the
//! eight reference slots (7.20, 7.21).
//!
//! It reads every frame type, so a stream's headers can be walked from start
//! to end without decoding a picture.

use std::ops::Range;
use std::sync::Arc;

use super::bits::BitReader;
use super::sequence::{SequenceHeader, SELECT_PER_FRAME};
use crate::Error;

/// `NUM_REF_FRAMES` (3).
pub const NUM_REF_FRAMES: usize = 8;
/// `REFS_PER_FRAME` (3).
pub const REFS_PER_FRAME: usize = 7;
/// `MAX_SEGMENTS` (3).
pub const MAX_SEGMENTS: usize = 8;
/// `PRIMARY_REF_NONE` (3).
pub const PRIMARY_REF_NONE: usize = 7;

/// Reference frame names (6.10.25). `RefFrame` values of a block.
pub const INTRA_FRAME: usize = 0;
pub const LAST_FRAME: usize = 1;
pub const LAST2_FRAME: usize = 2;
pub const LAST3_FRAME: usize = 3;
pub const GOLDEN_FRAME: usize = 4;
pub const BWDREF_FRAME: usize = 5;
pub const ALTREF2_FRAME: usize = 6;
pub const ALTREF_FRAME: usize = 7;

/// Segmentation features (3).
pub const SEG_LVL_ALT_Q: usize = 0;
pub const SEG_LVL_ALT_LF_Y_V: usize = 1;
pub const SEG_LVL_REF_FRAME: usize = 5;
pub const SEG_LVL_SKIP: usize = 6;
pub const SEG_LVL_GLOBALMV: usize = 7;
const SEG_LVL_MAX: usize = 8;

/// The most luma samples a frame may have, that of level 6.3 (Annex A), and
/// the longest side the syntax can code.
const MAX_LUMA_SAMPLES: u64 = 35_651_584;
const MAX_SIDE: u32 = 65_536;
/// Super-resolution makes no frame narrower than this.
const MIN_SCALED_WIDTH: u32 = 16;

const MAX_TILE_WIDTH: u32 = 4096;
const MAX_TILE_AREA: u32 = 4096 * 2304;
pub const MAX_TILE_COLS: usize = 64;
pub const MAX_TILE_ROWS: usize = 64;

const WARPEDMODEL_PREC_BITS: u32 = 16;

fn err<T>(what: impl Into<String>) -> Result<T, Error> {
    Err(Error::Decode(what.into()))
}

/// `frame_type` (6.8.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameType {
    Key,
    Inter,
    IntraOnly,
    Switch,
}

impl FrameType {
    /// `FrameIsIntra`.
    pub fn is_intra(self) -> bool {
        matches!(self, FrameType::Key | FrameType::IntraOnly)
    }
}

/// `frame_size()`, `superres_params()`, `render_size()` and
/// `compute_image_size()` (5.9.5 to 5.9.9).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FrameSize {
    /// `FrameWidth`: the coded width, before super-resolution.
    pub width: u32,
    pub height: u32,
    pub upscaled_width: u32,
    pub render_width: u32,
    pub render_height: u32,
    /// `SuperresDenom`, 8 when super-resolution is off.
    pub superres_denom: u32,
    pub mi_cols: u32,
    pub mi_rows: u32,
}

impl FrameSize {
    pub fn uses_superres(&self) -> bool {
        self.width != self.upscaled_width
    }
}

/// `loop_filter_params()` (5.9.11).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoopFilterParams {
    pub level: [u8; 4],
    pub sharpness: u8,
    pub delta_enabled: bool,
    pub ref_deltas: [i8; 8],
    pub mode_deltas: [i8; 2],
}

impl LoopFilterParams {
    /// The deltas `setup_past_independence()` sets (6.8.2).
    fn default_deltas() -> LoopFilterParams {
        LoopFilterParams {
            level: [0; 4],
            sharpness: 0,
            delta_enabled: true,
            // Intra, last, last2, last3, golden, backward, altref2, altref.
            ref_deltas: [1, 0, 0, 0, -1, 0, -1, -1],
            mode_deltas: [0; 2],
        }
    }
}

/// `quantization_params()` (5.9.12).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct QuantParams {
    pub base_q_idx: u8,
    /// `DeltaQYDc`, `DeltaQUDc` and `DeltaQVDc`.
    pub delta_dc: [i8; 3],
    /// 0 for luma, `DeltaQUAc` and `DeltaQVAc`.
    pub delta_ac: [i8; 3],
    pub using_qmatrix: bool,
    /// `qm_y`, `qm_u` and `qm_v`.
    pub qm: [u8; 3],
}

/// `segmentation_params()` (5.9.14).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Segmentation {
    pub enabled: bool,
    pub update_map: bool,
    pub temporal_update: bool,
    /// `FeatureEnabled` and `FeatureData` in one: `None` is disabled.
    pub features: [[Option<i16>; SEG_LVL_MAX]; MAX_SEGMENTS],
    /// `SegIdPreSkip`.
    pub id_pre_skip: bool,
    /// `LastActiveSegId`.
    pub last_active_id: u8,
}

impl Segmentation {
    /// The value of a feature, when `seg_feature_active_idx` (5.11.14) is
    /// true for it.
    pub fn feature(&self, segment: u8, feature: usize) -> Option<i32> {
        if !self.enabled {
            return None;
        }
        self.features[usize::from(segment)][feature].map(i32::from)
    }
}

/// `tile_info()` (5.9.15).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TileInfo {
    /// `MiColStarts` with its closing entry: one more than there are tiles.
    pub col_starts: Vec<u32>,
    pub row_starts: Vec<u32>,
    pub cols_log2: u32,
    pub rows_log2: u32,
    pub context_update_tile_id: usize,
    /// `TileSizeBytes`.
    pub size_bytes: u32,
}

impl TileInfo {
    pub fn cols(&self) -> usize {
        self.col_starts.len().saturating_sub(1)
    }

    pub fn rows(&self) -> usize {
        self.row_starts.len().saturating_sub(1)
    }

    /// `NumTiles`.
    pub fn count(&self) -> usize {
        self.cols() * self.rows()
    }

    /// The rows and columns of 4x4 blocks in a tile: `MiRowStart` to
    /// `MiRowEnd` and `MiColStart` to `MiColEnd`.
    pub fn place(&self, number: usize) -> (Range<usize>, Range<usize>) {
        let range = |starts: &[u32], i: usize| starts[i] as usize..starts[i + 1] as usize;
        let (row, col) = (number / self.cols(), number % self.cols());
        (range(&self.row_starts, row), range(&self.col_starts, col))
    }
}

/// `delta_q_params()` and `delta_lf_params()` (5.9.17, 5.9.18).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DeltaParams {
    pub q_present: bool,
    pub q_res: u32,
    pub lf_present: bool,
    pub lf_res: u32,
    pub lf_multi: bool,
}

/// `cdef_params()` (5.9.19).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CdefParams {
    /// `CdefDamping`.
    pub damping: u8,
    pub bits: u32,
    /// Primary and secondary strength for luma and for chroma.
    pub y: [(u8, u8); 8],
    pub uv: [(u8, u8); 8],
}

/// `FrameRestorationType` and `restoration_type` (6.10.15).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RestorationType {
    #[default]
    None,
    Wiener,
    SgrProj,
    Switchable,
}

/// `lr_params()` (5.9.20).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RestorationParams {
    pub kind: [RestorationType; 3],
    /// `LoopRestorationSize`.
    pub unit_size: [u32; 3],
}

impl RestorationParams {
    /// `UsesLr`.
    pub fn is_used(&self) -> bool {
        self.kind.iter().any(|k| *k != RestorationType::None)
    }
}

/// `TxMode` (6.8.21).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TxMode {
    Only4x4,
    Largest,
    Select,
}

/// `GmType` (6.8.18): what a global motion model can do.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd)]
pub enum WarpType {
    Identity,
    Translation,
    RotZoom,
    Affine,
}

/// The model that moves nothing.
const IDENTITY_MODEL: [i32; 6] =
    [0, 0, 1 << WARPEDMODEL_PREC_BITS, 0, 0, 1 << WARPEDMODEL_PREC_BITS];

/// One scaling function of the film grain: value and scaling of each point.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GrainPoints {
    pub count: usize,
    pub points: [(u8, u8); 14],
}

impl GrainPoints {
    pub fn as_slice(&self) -> &[(u8, u8)] {
        &self.points[..self.count]
    }

    fn parse(r: &mut BitReader, most: usize, plane: &str) -> Result<GrainPoints, Error> {
        let count = r.f(4)? as usize;
        if count > most {
            return err(format!("AV1 film grain has {count} {plane} points"));
        }
        let mut out = GrainPoints { count, ..GrainPoints::default() };
        for i in 0..count {
            out.points[i] = (r.f(8)? as u8, r.f(8)? as u8);
            if i > 0 && out.points[i].0 <= out.points[i - 1].0 {
                return err(format!("AV1 film grain {plane} points are out of order"));
            }
        }
        Ok(out)
    }
}

/// `film_grain_params()` (5.9.30), for a frame that has `apply_grain`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FilmGrain {
    pub seed: u16,
    pub y_points: GrainPoints,
    pub cb_points: GrainPoints,
    pub cr_points: GrainPoints,
    pub chroma_scaling_from_luma: bool,
    /// `grain_scaling_minus_8 + 8`.
    pub scaling_shift: u32,
    pub ar_coeff_lag: usize,
    /// The coefficients with their 128 taken off.
    pub ar_coeffs_y: [i8; 24],
    pub ar_coeffs_cb: [i8; 25],
    pub ar_coeffs_cr: [i8; 25],
    /// `ar_coeff_shift_minus_6 + 6`.
    pub ar_coeff_shift: u32,
    pub grain_scale_shift: u32,
    /// `cb_mult`, `cb_luma_mult` and `cb_offset` as coded.
    pub cb: (i32, i32, i32),
    pub cr: (i32, i32, i32),
    pub overlap: bool,
    pub clip_to_restricted_range: bool,
}

/// `uncompressed_header()` of a frame that is coded in the stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameHeader {
    pub frame_type: FrameType,
    pub show_frame: bool,
    pub showable_frame: bool,
    pub error_resilient_mode: bool,
    pub disable_cdf_update: bool,
    pub allow_screen_content_tools: bool,
    pub force_integer_mv: bool,
    pub current_frame_id: u32,
    pub order_hint: u32,
    /// The reference this frame starts from, `None` for `PRIMARY_REF_NONE`.
    pub primary_ref_frame: Option<usize>,
    pub refresh_frame_flags: u8,
    pub size: FrameSize,
    pub allow_intrabc: bool,
    /// `ref_frame_idx`, the slots an inter frame predicts from.
    pub ref_frame_idx: [usize; REFS_PER_FRAME],
    /// `OrderHints`, by reference frame name.
    pub order_hints: [u32; 8],
    /// `RefFrameSignBias`, by reference frame name.
    pub sign_bias: [bool; 8],
    pub allow_high_precision_mv: bool,
    /// `interpolation_filter`, 4 when each block has its own.
    pub interpolation_filter: u32,
    pub is_motion_mode_switchable: bool,
    pub use_ref_frame_mvs: bool,
    pub disable_frame_end_update_cdf: bool,
    pub tiles: TileInfo,
    pub quant: QuantParams,
    pub segmentation: Segmentation,
    pub delta: DeltaParams,
    /// `CodedLossless` and `AllLossless`.
    pub coded_lossless: bool,
    pub all_lossless: bool,
    /// `LosslessArray`.
    pub lossless: [bool; MAX_SEGMENTS],
    pub loop_filter: LoopFilterParams,
    pub cdef: CdefParams,
    pub restoration: RestorationParams,
    pub tx_mode: TxMode,
    pub reference_select: bool,
    /// `SkipModeFrame` when `skip_mode_present` is 1.
    pub skip_mode_frames: Option<[usize; 2]>,
    pub allow_warped_motion: bool,
    pub reduced_tx_set: bool,
    /// `GmType` and `gm_params`, by reference frame name.
    pub global_motion: [(WarpType, [i32; 6]); 8],
    /// `None` when `apply_grain` is 0.
    pub film_grain: Option<FilmGrain>,
}

impl FrameHeader {
    /// `get_qidx(1, segment)` (7.12.2): the segment's quantizer index before
    /// any delta of a block.
    pub fn segment_qidx(&self, segment: u8) -> u8 {
        qidx(&self.segmentation, segment, i32::from(self.quant.base_q_idx))
    }

    /// `get_qidx(0, segment)` (7.12.2) with a block's `CurrentQIndex`.
    pub fn block_qidx(&self, segment: u8, current: u8) -> u8 {
        let base = if self.delta.q_present { current } else { self.quant.base_q_idx };
        qidx(&self.segmentation, segment, i32::from(base))
    }
}

fn qidx(segmentation: &Segmentation, segment: u8, base: i32) -> u8 {
    match segmentation.feature(segment, SEG_LVL_ALT_Q) {
        Some(data) => (base + data).clamp(0, 255) as u8,
        None => base as u8,
    }
}

/// What a frame header OBU asks for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HeaderOutcome {
    /// `show_existing_frame`: output the picture in this slot, and when it
    /// is a key frame, put it into every slot.
    ShowExisting { slot: usize, frame_type: FrameType },
    Frame(Arc<FrameHeader>),
}

/// The header part of one reference slot (7.20).
#[derive(Debug, Clone, Default)]
pub struct RefSlot {
    /// `RefValid`.
    pub valid: bool,
    /// `RefOrderHint`. Shown key frames clear it before they fill the slots.
    pub order_hint: u32,
    pub header: Option<Arc<FrameHeader>>,
}

/// Reads frame headers. Holds what one header needs from those before it.
#[derive(Default, Clone)]
pub struct HeaderReader {
    pub slots: [RefSlot; NUM_REF_FRAMES],
    /// `current_frame_id` of the last frame.
    current_frame_id: u32,
}

impl HeaderReader {
    /// `uncompressed_header()`. The slots change only when the whole header
    /// could be read. `layer` is the OBU's `temporal_id` and `spatial_id`.
    pub fn read(
        &mut self,
        r: &mut BitReader,
        seq: &SequenceHeader,
        layer: (u32, u32),
    ) -> Result<HeaderOutcome, Error> {
        let mut slots = self.slots.clone();
        let mut parser = Parser {
            r,
            seq,
            slots: &mut slots,
            last_frame_id: self.current_frame_id,
        };
        let outcome = parser.uncompressed_header(layer)?;
        self.slots = slots;
        if let HeaderOutcome::Frame(header) = &outcome {
            self.current_frame_id = header.current_frame_id;
        }
        Ok(outcome)
    }

    /// The header part of the reference frame update process (7.20).
    pub fn update(&mut self, header: &Arc<FrameHeader>) {
        self.store(header, header.refresh_frame_flags);
    }

    /// A shown existing key frame goes into every slot (7.21 and 7.20).
    pub fn refresh_all(&mut self, slot: usize) {
        if let Some(header) = self.slots[slot].header.clone() {
            self.current_frame_id = header.current_frame_id;
            self.store(&header, 0xff);
        }
    }

    fn store(&mut self, header: &Arc<FrameHeader>, flags: u8) {
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if flags >> i & 1 == 1 {
                *slot = RefSlot {
                    valid: true,
                    order_hint: header.order_hint,
                    header: Some(header.clone()),
                };
            }
        }
    }
}

struct Parser<'a, 'b> {
    r: &'a mut BitReader<'b>,
    seq: &'a SequenceHeader,
    slots: &'a mut [RefSlot; NUM_REF_FRAMES],
    last_frame_id: u32,
}

/// `get_relative_dist()` (5.9.3): how far order hint `a` is after `b`.
pub fn relative_dist(order_hint_bits: u32, a: u32, b: u32) -> i32 {
    if order_hint_bits == 0 {
        return 0;
    }
    let m = 1 << (order_hint_bits - 1);
    let diff = a as i32 - b as i32;
    (diff & (m - 1)) - (diff & m)
}

/// `tile_log2()` (5.9.16): the smallest k for which `size << k` reaches
/// `target`.
fn tile_log2(size: u32, target: u32) -> u32 {
    let mut k = 0;
    while (u64::from(size) << k) < u64::from(target) {
        k += 1;
    }
    k
}

impl Parser<'_, '_> {
    fn relative_dist(&self, a: u32, b: u32) -> i32 {
        relative_dist(self.seq.order_hint_bits, a, b)
    }

    fn slot_header(&self, slot: usize) -> Result<Arc<FrameHeader>, Error> {
        match &self.slots[slot].header {
            Some(header) => Ok(header.clone()),
            None => err(format!("AV1 reference slot {slot} is empty")),
        }
    }

    fn temporal_point_info(&mut self) -> Result<(), Error> {
        if let Some(model) = self.seq.decoder_model {
            if !self.seq.equal_picture_interval {
                self.r.f(model.frame_presentation_time_length)?;
            }
        }
        Ok(())
    }

    fn uncompressed_header(&mut self, layer: (u32, u32)) -> Result<HeaderOutcome, Error> {
        let seq = self.seq;
        let all_frames = 0xff;
        let mut frame_type = FrameType::Key;
        let mut show_frame = true;
        let mut showable_frame = false;
        let mut error_resilient_mode = true;
        if !seq.reduced_still_picture_header {
            if self.r.bit()? {
                return self.show_existing_frame();
            }
            frame_type = match self.r.f(2)? {
                0 => FrameType::Key,
                1 => FrameType::Inter,
                2 => FrameType::IntraOnly,
                _ => FrameType::Switch,
            };
            show_frame = self.r.bit()?;
            if show_frame {
                self.temporal_point_info()?;
                showable_frame = frame_type != FrameType::Key;
            } else {
                showable_frame = self.r.bit()?;
            }
            error_resilient_mode = frame_type == FrameType::Switch
                || (frame_type == FrameType::Key && show_frame)
                || self.r.bit()?;
        }
        let is_intra = frame_type.is_intra();
        if frame_type == FrameType::Key && show_frame {
            for slot in self.slots.iter_mut() {
                slot.valid = false;
                slot.order_hint = 0;
            }
        }
        let disable_cdf_update = self.r.bit()?;
        let allow_screen_content_tools = match seq.force_screen_content_tools {
            SELECT_PER_FRAME => self.r.bit()?,
            forced => forced != 0,
        };
        let mut force_integer_mv = false;
        if allow_screen_content_tools {
            force_integer_mv = match seq.force_integer_mv {
                SELECT_PER_FRAME => self.r.bit()?,
                forced => forced != 0,
            };
        }
        if is_intra {
            force_integer_mv = true;
        }
        let mut current_frame_id = 0;
        if let Some((delta_length, id_length)) = seq.frame_ids {
            current_frame_id = self.r.f(id_length)?;
            let previous = self.last_frame_id;
            if frame_type != FrameType::Key || !show_frame {
                let distance = if current_frame_id > previous {
                    current_frame_id - previous
                } else {
                    (1 << id_length) + current_frame_id - previous
                };
                if current_frame_id == previous || distance >= 1 << (id_length - 1) {
                    return err(format!(
                        "AV1 frame id {current_frame_id} cannot follow {previous}"
                    ));
                }
            }
            self.mark_ref_frames(current_frame_id, delta_length, id_length);
        }
        let frame_size_override = match frame_type {
            FrameType::Switch => true,
            _ if seq.reduced_still_picture_header => false,
            _ => self.r.bit()?,
        };
        let order_hint = self.r.f(seq.order_hint_bits)?;
        let mut primary_ref_frame = None;
        if !is_intra && !error_resilient_mode {
            primary_ref_frame = Some(self.r.f(3)? as usize).filter(|&p| p != PRIMARY_REF_NONE);
        }
        if let Some(model) = seq.decoder_model {
            if self.r.bit()? {
                for point in seq.operating_points.iter().filter(|p| p.decoder_model_present) {
                    let in_temporal = point.idc >> layer.0 & 1 == 1;
                    let in_spatial = point.idc >> (layer.1 + 8) & 1 == 1;
                    if point.idc == 0 || (in_temporal && in_spatial) {
                        self.r.f(model.buffer_removal_time_length)?;
                    }
                }
            }
        }
        let shown_key = frame_type == FrameType::Key && show_frame;
        let refresh_frame_flags = if frame_type == FrameType::Switch || shown_key {
            all_frames
        } else {
            self.r.f(8)? as u8
        };
        if frame_type == FrameType::IntraOnly && refresh_frame_flags == all_frames {
            return err("AV1 intra-only frame refreshes every reference");
        }
        if (!is_intra || refresh_frame_flags != all_frames)
            && error_resilient_mode
            && seq.order_hint_bits > 0
        {
            for i in 0..NUM_REF_FRAMES {
                let expected = self.r.f(seq.order_hint_bits)?;
                if expected != self.slots[i].order_hint {
                    self.slots[i].valid = false;
                }
            }
        }

        let mut size = FrameSize::default();
        let mut allow_intrabc = false;
        let mut ref_frame_idx = [0; REFS_PER_FRAME];
        let mut order_hints = [0; 8];
        let mut sign_bias = [false; 8];
        let mut allow_high_precision_mv = false;
        let mut interpolation_filter = 0;
        let mut is_motion_mode_switchable = false;
        let mut use_ref_frame_mvs = false;
        if is_intra {
            self.frame_size(&mut size, frame_size_override)?;
            self.render_size(&mut size)?;
            if allow_screen_content_tools && !size.uses_superres() {
                allow_intrabc = self.r.bit()?;
            }
        } else {
            ref_frame_idx = self.reference_indices(current_frame_id, order_hint)?;
            if frame_size_override && !error_resilient_mode {
                self.frame_size_with_refs(&mut size, &ref_frame_idx)?;
            } else {
                self.frame_size(&mut size, frame_size_override)?;
                self.render_size(&mut size)?;
            }
            self.check_reference_sizes(&size, &ref_frame_idx)?;
            allow_high_precision_mv = !force_integer_mv && self.r.bit()?;
            interpolation_filter = if self.r.bit()? { 4 } else { self.r.f(2)? };
            is_motion_mode_switchable = self.r.bit()?;
            use_ref_frame_mvs =
                !error_resilient_mode && seq.enable_ref_frame_mvs && self.r.bit()?;
            for (i, &slot) in ref_frame_idx.iter().enumerate() {
                let hint = self.slots[slot].order_hint;
                order_hints[LAST_FRAME + i] = hint;
                sign_bias[LAST_FRAME + i] = self.relative_dist(hint, order_hint) > 0;
            }
        }
        let disable_frame_end_update_cdf =
            seq.reduced_still_picture_header || disable_cdf_update || self.r.bit()?;
        let previous = match primary_ref_frame {
            Some(primary) => Some(self.slot_header(ref_frame_idx[primary])?),
            None => None,
        };
        let tiles = self.tile_info(&size)?;
        let quant = self.quantization_params()?;
        let segmentation =
            self.segmentation_params(previous.as_ref().map(|p| &p.segmentation))?;
        let delta = self.delta_params(quant.base_q_idx, allow_intrabc)?;

        let mut lossless = [false; MAX_SEGMENTS];
        for (segment, lossless) in lossless.iter_mut().enumerate() {
            *lossless = qidx(&segmentation, segment as u8, i32::from(quant.base_q_idx)) == 0
                && quant.delta_dc == [0; 3]
                && quant.delta_ac == [0; 3];
        }
        let coded_lossless = lossless.iter().all(|&l| l);
        if coded_lossless && delta.q_present {
            return err("AV1 lossless frame with quantizer deltas");
        }
        let all_lossless = coded_lossless && !size.uses_superres();
        let loop_filter = self.loop_filter_params(
            coded_lossless || allow_intrabc,
            previous.as_ref().map(|p| &p.loop_filter),
        )?;
        let cdef = self.cdef_params(coded_lossless || allow_intrabc)?;
        let restoration = self.lr_params(all_lossless || allow_intrabc)?;
        let tx_mode = if coded_lossless {
            TxMode::Only4x4
        } else if self.r.bit()? {
            TxMode::Select
        } else {
            TxMode::Largest
        };
        let reference_select = !is_intra && self.r.bit()?;
        let skip_mode_frames = if reference_select && seq.order_hint_bits > 0 {
            self.skip_mode_params(&ref_frame_idx, order_hint)?
        } else {
            None
        };
        let allow_warped_motion = !is_intra
            && !error_resilient_mode
            && seq.enable_warped_motion
            && self.r.bit()?;
        let reduced_tx_set = self.r.bit()?;
        let global_motion = if is_intra {
            [(WarpType::Identity, IDENTITY_MODEL); 8]
        } else {
            self.global_motion_params(
                allow_high_precision_mv,
                previous.as_ref().map(|p| &p.global_motion),
            )?
        };
        let film_grain = if seq.film_grain_params_present && (show_frame || showable_frame) {
            self.film_grain_params(frame_type, &ref_frame_idx)?
        } else {
            None
        };
        Ok(HeaderOutcome::Frame(Arc::new(FrameHeader {
            frame_type,
            show_frame,
            showable_frame,
            error_resilient_mode,
            disable_cdf_update,
            allow_screen_content_tools,
            force_integer_mv,
            current_frame_id,
            order_hint,
            primary_ref_frame,
            refresh_frame_flags,
            size,
            allow_intrabc,
            ref_frame_idx,
            order_hints,
            sign_bias,
            allow_high_precision_mv,
            interpolation_filter,
            is_motion_mode_switchable,
            use_ref_frame_mvs,
            disable_frame_end_update_cdf,
            tiles,
            quant,
            segmentation,
            delta,
            coded_lossless,
            all_lossless,
            lossless,
            loop_filter,
            cdef,
            restoration,
            tx_mode,
            reference_select,
            skip_mode_frames,
            allow_warped_motion,
            reduced_tx_set,
            global_motion,
            film_grain,
        })))
    }

    /// The part of the header after `show_existing_frame` 1.
    fn show_existing_frame(&mut self) -> Result<HeaderOutcome, Error> {
        let slot = self.r.f(3)? as usize;
        self.temporal_point_info()?;
        let header = self.slot_header(slot)?;
        if let Some((_, id_length)) = self.seq.frame_ids {
            let id = self.r.f(id_length)?;
            if id != header.current_frame_id || !self.slots[slot].valid {
                return err(format!("AV1 frame {id} to show is not in slot {slot}"));
            }
        }
        if !header.showable_frame {
            return err(format!("AV1 frame in slot {slot} may not be shown again"));
        }
        Ok(HeaderOutcome::ShowExisting { slot, frame_type: header.frame_type })
    }

    /// `mark_ref_frames()` (5.9.4).
    fn mark_ref_frames(&mut self, current: u32, delta_length: u32, id_length: u32) {
        let reach = 1 << delta_length;
        for slot in self.slots.iter_mut() {
            let Some(id) = slot.header.as_ref().map(|h| h.current_frame_id) else {
                continue;
            };
            let too_old = if current > reach {
                id > current || id < current - reach
            } else {
                id > current && id < (1 << id_length) + current - reach
            };
            if too_old {
                slot.valid = false;
            }
        }
    }

    /// The reference frames of an inter frame, and the checks on them.
    fn reference_indices(
        &mut self,
        current_frame_id: u32,
        order_hint: u32,
    ) -> Result<[usize; REFS_PER_FRAME], Error> {
        let seq = self.seq;
        let short_signaling = seq.order_hint_bits > 0 && self.r.bit()?;
        let mut idx = [0; REFS_PER_FRAME];
        if short_signaling {
            let last = self.r.f(3)? as usize;
            let gold = self.r.f(3)? as usize;
            idx = self.set_frame_refs(last, gold, order_hint)?;
        }
        for slot in idx.iter_mut() {
            if !short_signaling {
                *slot = self.r.f(3)? as usize;
            }
            let mut expected = None;
            if let Some((delta_length, id_length)) = seq.frame_ids {
                let delta = self.r.f(delta_length)? + 1;
                let modulus = 1 << id_length;
                expected = Some((current_frame_id + modulus - delta) % modulus);
            }
            let header = self.slot_header(*slot)?;
            if !self.slots[*slot].valid {
                return err(format!("AV1 reference slot {slot} is not valid any more"));
            }
            if expected.is_some_and(|id| id != header.current_frame_id) {
                return err(format!("AV1 reference slot {slot} holds another frame"));
            }
        }
        Ok(idx)
    }

    /// Set frame refs process (7.8).
    fn set_frame_refs(
        &self,
        last: usize,
        gold: usize,
        order_hint: u32,
    ) -> Result<[usize; REFS_PER_FRAME], Error> {
        let mut idx = [None; REFS_PER_FRAME];
        let mut used = [false; NUM_REF_FRAMES];
        idx[0] = Some(last);
        idx[GOLDEN_FRAME - LAST_FRAME] = Some(gold);
        used[last] = true;
        used[gold] = true;
        // Order hints relative to the current frame, which is 0 here.
        let hints: [i32; NUM_REF_FRAMES] =
            std::array::from_fn(|i| self.relative_dist(self.slots[i].order_hint, order_hint));
        if hints[last] >= 0 || hints[gold] >= 0 {
            return err("AV1 last or golden reference is not before the frame");
        }
        // Later slots win a tie for the latest frame, earlier ones a tie for
        // the earliest.
        let pick = |used: &[bool; 8], forward: bool, latest: bool| {
            let mut best: Option<usize> = None;
            for i in 0..NUM_REF_FRAMES {
                if used[i] || (hints[i] < 0) != forward {
                    continue;
                }
                let better = match best {
                    None => true,
                    Some(b) if latest => hints[i] >= hints[b],
                    Some(b) => hints[i] < hints[b],
                };
                if better {
                    best = Some(i);
                }
            }
            best
        };
        for (name, latest) in
            [(ALTREF_FRAME, true), (BWDREF_FRAME, false), (ALTREF2_FRAME, false)]
        {
            if let Some(slot) = pick(&used, false, latest) {
                idx[name - LAST_FRAME] = Some(slot);
                used[slot] = true;
            }
        }
        for name in [LAST2_FRAME, LAST3_FRAME, BWDREF_FRAME, ALTREF2_FRAME, ALTREF_FRAME] {
            if idx[name - LAST_FRAME].is_none() {
                if let Some(slot) = pick(&used, true, true) {
                    idx[name - LAST_FRAME] = Some(slot);
                    used[slot] = true;
                }
            }
        }
        let mut earliest = 0;
        for i in 1..NUM_REF_FRAMES {
            if hints[i] < hints[earliest] {
                earliest = i;
            }
        }
        Ok(idx.map(|slot| slot.unwrap_or(earliest)))
    }

    /// `frame_size()` (5.9.5). A frame should not be larger than the sequence
    /// header says, but SVT-AV1 writes such frames with super-resolution, and
    /// the limit on the size in `superres_params()` is enough here.
    fn frame_size(&mut self, size: &mut FrameSize, override_flag: bool) -> Result<(), Error> {
        let seq = self.seq;
        let (mut width, mut height) = (seq.max_frame_width, seq.max_frame_height);
        if override_flag {
            width = self.r.f(seq.frame_width_bits)? + 1;
            height = self.r.f(seq.frame_height_bits)? + 1;
        }
        size.upscaled_width = width;
        size.height = height;
        self.superres_params(size)
    }

    /// `superres_params()` and `compute_image_size()` (5.9.8, 5.9.9), from
    /// the upscaled width and the height.
    fn superres_params(&mut self, size: &mut FrameSize) -> Result<(), Error> {
        let use_superres = self.seq.enable_superres && self.r.bit()?;
        size.superres_denom = if use_superres { self.r.f(3)? + 9 } else { 8 };
        let denom = size.superres_denom;
        // Annex A wants frames at least 16 samples wide. libaom and libdav1d
        // read one that would be narrower as that wide.
        size.width = ((size.upscaled_width * 8 + denom / 2) / denom)
            .max(size.upscaled_width.min(MIN_SCALED_WIDTH));
        let samples = u64::from(size.upscaled_width) * u64::from(size.height);
        if samples > MAX_LUMA_SAMPLES
            || size.upscaled_width > MAX_SIDE
            || size.height > MAX_SIDE
        {
            return err(format!(
                "AV1 frame of {}x{} is too large",
                size.upscaled_width, size.height
            ));
        }
        size.mi_cols = 2 * ((size.width + 7) >> 3);
        size.mi_rows = 2 * ((size.height + 7) >> 3);
        Ok(())
    }

    /// `render_size()` (5.9.6).
    fn render_size(&mut self, size: &mut FrameSize) -> Result<(), Error> {
        if self.r.bit()? {
            size.render_width = self.r.f(16)? + 1;
            size.render_height = self.r.f(16)? + 1;
        } else {
            size.render_width = size.upscaled_width;
            size.render_height = size.height;
        }
        Ok(())
    }

    /// `frame_size_with_refs()` (5.9.7).
    fn frame_size_with_refs(
        &mut self,
        size: &mut FrameSize,
        ref_frame_idx: &[usize; REFS_PER_FRAME],
    ) -> Result<(), Error> {
        for &slot in ref_frame_idx {
            if self.r.bit()? {
                *size = self.slot_header(slot)?.size;
                return self.superres_params(size);
            }
        }
        self.frame_size(size, true)?;
        self.render_size(size)
    }

    /// The limits on the scale of a reference (6.8.6).
    fn check_reference_sizes(
        &self,
        size: &FrameSize,
        ref_frame_idx: &[usize; REFS_PER_FRAME],
    ) -> Result<(), Error> {
        for &slot in ref_frame_idx {
            let from = self.slot_header(slot)?.size;
            if 2 * size.width < from.upscaled_width
                || 2 * size.height < from.height
                || size.width > 16 * from.upscaled_width
                || size.height > 16 * from.height
            {
                return err(format!(
                    "AV1 reference of {}x{} for a frame of {}x{}",
                    from.upscaled_width, from.height, size.width, size.height
                ));
            }
        }
        Ok(())
    }

    /// `tile_info()` (5.9.15).
    fn tile_info(&mut self, size: &FrameSize) -> Result<TileInfo, Error> {
        let sb_shift = if self.seq.use_128x128_superblock { 5 } else { 4 };
        let sb_size = sb_shift + 2;
        let sb_cols = (size.mi_cols + (1 << sb_shift) - 1) >> sb_shift;
        let sb_rows = (size.mi_rows + (1 << sb_shift) - 1) >> sb_shift;
        let max_width_sb = MAX_TILE_WIDTH >> sb_size;
        let mut max_area_sb = MAX_TILE_AREA >> (2 * sb_size);
        let min_log2_cols = tile_log2(max_width_sb, sb_cols);
        let max_log2_cols = tile_log2(1, sb_cols.min(MAX_TILE_COLS as u32));
        let max_log2_rows = tile_log2(1, sb_rows.min(MAX_TILE_ROWS as u32));
        let min_log2_tiles = min_log2_cols.max(tile_log2(max_area_sb, sb_rows * sb_cols));
        let mut info = TileInfo::default();
        if self.r.bit()? {
            info.cols_log2 = self.increments(min_log2_cols, max_log2_cols)?;
            let width_sb = (sb_cols + (1 << info.cols_log2) - 1) >> info.cols_log2;
            info.col_starts = (0..sb_cols)
                .step_by(width_sb as usize)
                .map(|sb| sb << sb_shift)
                .collect();
            let min_log2_rows = min_log2_tiles.saturating_sub(info.cols_log2);
            info.rows_log2 = self.increments(min_log2_rows, max_log2_rows)?;
            let height_sb = (sb_rows + (1 << info.rows_log2) - 1) >> info.rows_log2;
            info.row_starts = (0..sb_rows)
                .step_by(height_sb as usize)
                .map(|sb| sb << sb_shift)
                .collect();
        } else {
            let (starts, widest) = self.explicit_starts(sb_cols, max_width_sb, sb_shift)?;
            info.col_starts = starts;
            info.cols_log2 = tile_log2(1, info.col_starts.len() as u32);
            max_area_sb = sb_rows * sb_cols;
            if min_log2_tiles > 0 {
                max_area_sb >>= min_log2_tiles + 1;
            }
            let max_height_sb = (max_area_sb / widest).max(1);
            (info.row_starts, _) = self.explicit_starts(sb_rows, max_height_sb, sb_shift)?;
            info.rows_log2 = tile_log2(1, info.row_starts.len() as u32);
        }
        if info.col_starts.len() > MAX_TILE_COLS || info.row_starts.len() > MAX_TILE_ROWS {
            return err(format!(
                "AV1 frame of {} by {} tiles",
                info.col_starts.len(),
                info.row_starts.len()
            ));
        }
        info.col_starts.push(size.mi_cols);
        info.row_starts.push(size.mi_rows);
        if info.cols_log2 > 0 || info.rows_log2 > 0 {
            info.context_update_tile_id = self.r.f(info.rows_log2 + info.cols_log2)? as usize;
            info.size_bytes = self.r.f(2)? + 1;
            if info.context_update_tile_id >= info.count() {
                return err(format!(
                    "AV1 CDFs from tile {} of {}",
                    info.context_update_tile_id,
                    info.count()
                ));
            }
        }
        Ok(info)
    }

    /// A number that starts at `value` and grows by one for each one bit, up
    /// to `most`.
    fn increments(&mut self, mut value: u32, most: u32) -> Result<u32, Error> {
        while value < most && self.r.bit()? {
            value += 1;
        }
        Ok(value)
    }

    /// Tile starts with a coded size for each, in units of 4 samples, and the
    /// largest size in superblocks.
    fn explicit_starts(
        &mut self,
        total_sb: u32,
        most_sb: u32,
        sb_shift: u32,
    ) -> Result<(Vec<u32>, u32), Error> {
        let mut starts = Vec::new();
        let (mut start, mut widest) = (0, 0);
        while start < total_sb {
            starts.push(start << sb_shift);
            let size = self.r.ns((total_sb - start).min(most_sb))? + 1;
            widest = size.max(widest);
            start += size;
        }
        Ok((starts, widest))
    }

    /// `read_delta_q()` (5.9.13).
    fn delta_q(&mut self) -> Result<i8, Error> {
        Ok(if self.r.bit()? { self.r.su(7)? as i8 } else { 0 })
    }

    /// `quantization_params()` (5.9.12).
    fn quantization_params(&mut self) -> Result<QuantParams, Error> {
        let mut q = QuantParams { base_q_idx: self.r.f(8)? as u8, ..QuantParams::default() };
        q.delta_dc[0] = self.delta_q()?;
        if !self.seq.mono_chrome {
            let diff_uv_delta = self.seq.separate_uv_delta_q && self.r.bit()?;
            q.delta_dc[1] = self.delta_q()?;
            q.delta_ac[1] = self.delta_q()?;
            if diff_uv_delta {
                q.delta_dc[2] = self.delta_q()?;
                q.delta_ac[2] = self.delta_q()?;
            } else {
                q.delta_dc[2] = q.delta_dc[1];
                q.delta_ac[2] = q.delta_ac[1];
            }
        }
        q.using_qmatrix = self.r.bit()?;
        if q.using_qmatrix {
            q.qm[0] = self.r.f(4)? as u8;
            q.qm[1] = self.r.f(4)? as u8;
            q.qm[2] = if self.seq.separate_uv_delta_q { self.r.f(4)? as u8 } else { q.qm[1] };
        }
        Ok(q)
    }

    /// `segmentation_params()` (5.9.14). `previous` holds the parameters of
    /// the primary reference frame, when there is one.
    fn segmentation_params(
        &mut self,
        previous: Option<&Segmentation>,
    ) -> Result<Segmentation, Error> {
        /// `Segmentation_Feature_Bits`, `_Signed` and `_Max`.
        const FEATURES: [(u32, bool, i32); SEG_LVL_MAX] = [
            (8, true, 255),
            (6, true, 63),
            (6, true, 63),
            (6, true, 63),
            (6, true, 63),
            (3, false, 7),
            (0, false, 0),
            (0, false, 0),
        ];
        let mut s = Segmentation { enabled: self.r.bit()?, ..Segmentation::default() };
        if !s.enabled {
            return Ok(s);
        }
        let mut update_data = true;
        match previous {
            None => s.update_map = true,
            Some(previous) => {
                s.update_map = self.r.bit()?;
                s.temporal_update = s.update_map && self.r.bit()?;
                update_data = self.r.bit()?;
                s.features = previous.features;
            }
        }
        if update_data {
            for features in s.features.iter_mut() {
                for (feature, &(bits, signed, limit)) in features.iter_mut().zip(&FEATURES) {
                    *feature = None;
                    if self.r.bit()? {
                        let value =
                            if signed { self.r.su(1 + bits)? } else { self.r.f(bits)? as i32 };
                        let low = if signed { -limit } else { 0 };
                        *feature = Some(value.clamp(low, limit) as i16);
                    }
                }
            }
        }
        for (i, features) in s.features.iter().enumerate() {
            for (j, feature) in features.iter().enumerate() {
                if feature.is_some() {
                    s.last_active_id = i as u8;
                    s.id_pre_skip |= j >= SEG_LVL_REF_FRAME;
                }
            }
        }
        Ok(s)
    }

    /// `delta_q_params()` and `delta_lf_params()` (5.9.17, 5.9.18).
    fn delta_params(&mut self, base_q_idx: u8, intrabc: bool) -> Result<DeltaParams, Error> {
        let q_present = base_q_idx > 0 && self.r.bit()?;
        let mut d = DeltaParams { q_present, ..Default::default() };
        if d.q_present {
            d.q_res = self.r.f(2)?;
            d.lf_present = !intrabc && self.r.bit()?;
            if d.lf_present {
                d.lf_res = self.r.f(2)?;
                d.lf_multi = self.r.bit()?;
            }
        }
        Ok(d)
    }

    /// `loop_filter_params()` (5.9.11). `off` is `CodedLossless` or
    /// `allow_intrabc`.
    fn loop_filter_params(
        &mut self,
        off: bool,
        previous: Option<&LoopFilterParams>,
    ) -> Result<LoopFilterParams, Error> {
        let mut lf = LoopFilterParams::default_deltas();
        if off {
            return Ok(lf);
        }
        if let Some(previous) = previous {
            lf.ref_deltas = previous.ref_deltas;
            lf.mode_deltas = previous.mode_deltas;
        }
        lf.level[0] = self.r.f(6)? as u8;
        lf.level[1] = self.r.f(6)? as u8;
        if !self.seq.mono_chrome && (lf.level[0] != 0 || lf.level[1] != 0) {
            lf.level[2] = self.r.f(6)? as u8;
            lf.level[3] = self.r.f(6)? as u8;
        }
        lf.sharpness = self.r.f(3)? as u8;
        lf.delta_enabled = self.r.bit()?;
        if lf.delta_enabled && self.r.bit()? {
            for delta in lf.ref_deltas.iter_mut().chain(lf.mode_deltas.iter_mut()) {
                if self.r.bit()? {
                    *delta = self.r.su(7)? as i8;
                }
            }
        }
        Ok(lf)
    }

    /// `cdef_params()` (5.9.19). `off` is `CodedLossless` or `allow_intrabc`.
    fn cdef_params(&mut self, off: bool) -> Result<CdefParams, Error> {
        let mut c = CdefParams { damping: 3, ..CdefParams::default() };
        if off || !self.seq.enable_cdef {
            return Ok(c);
        }
        c.damping = self.r.f(2)? as u8 + 3;
        c.bits = self.r.f(2)?;
        for i in 0..1 << c.bits {
            c.y[i] = self.cdef_strength()?;
            if !self.seq.mono_chrome {
                c.uv[i] = self.cdef_strength()?;
            }
        }
        Ok(c)
    }

    /// A primary strength, and a secondary one where 3 stands for 4.
    fn cdef_strength(&mut self) -> Result<(u8, u8), Error> {
        let primary = self.r.f(4)? as u8;
        let secondary = self.r.f(2)? as u8;
        Ok((primary, if secondary == 3 { 4 } else { secondary }))
    }

    /// `lr_params()` (5.9.20). `off` is `AllLossless` or `allow_intrabc`.
    fn lr_params(&mut self, off: bool) -> Result<RestorationParams, Error> {
        let mut lr = RestorationParams::default();
        if off || !self.seq.enable_restoration {
            return Ok(lr);
        }
        for kind in lr.kind.iter_mut().take(self.seq.planes()) {
            // Remap_Lr_Type.
            *kind = match self.r.f(2)? {
                0 => RestorationType::None,
                1 => RestorationType::Switchable,
                2 => RestorationType::Wiener,
                _ => RestorationType::SgrProj,
            };
        }
        if !lr.is_used() {
            return Ok(lr);
        }
        let mut shift = self.r.f(1)?;
        if self.seq.use_128x128_superblock {
            shift += 1;
        } else if shift == 1 {
            shift += self.r.f(1)?;
        }
        let uses_chroma = lr.kind[1..].iter().any(|k| *k != RestorationType::None);
        let subsampled = self.seq.subsampling_x && self.seq.subsampling_y;
        let uv_shift = if subsampled && uses_chroma { self.r.f(1)? } else { 0 };
        let size = 256 >> (2 - shift);
        lr.unit_size = [size, size >> uv_shift, size >> uv_shift];
        Ok(lr)
    }

    /// `skip_mode_params()` (5.9.22), for a frame with `reference_select`.
    fn skip_mode_params(
        &mut self,
        ref_frame_idx: &[usize; REFS_PER_FRAME],
        order_hint: u32,
    ) -> Result<Option<[usize; 2]>, Error> {
        let hints = ref_frame_idx.map(|slot| self.slots[slot].order_hint);
        // The closest references before and after the frame.
        let mut forward: Option<(usize, u32)> = None;
        let mut backward: Option<(usize, u32)> = None;
        for (i, &hint) in hints.iter().enumerate() {
            let distance = self.relative_dist(hint, order_hint);
            if distance < 0 {
                if forward.is_none_or(|(_, best)| self.relative_dist(hint, best) > 0) {
                    forward = Some((i, hint));
                }
            } else if distance > 0
                && backward.is_none_or(|(_, best)| self.relative_dist(hint, best) < 0)
            {
                backward = Some((i, hint));
            }
        }
        let Some((first, first_hint)) = forward else {
            return Ok(None);
        };
        let mut second = backward;
        if second.is_none() {
            for (i, &hint) in hints.iter().enumerate() {
                if self.relative_dist(hint, first_hint) < 0
                    && second.is_none_or(|(_, best)| self.relative_dist(hint, best) > 0)
                {
                    second = Some((i, hint));
                }
            }
        }
        let Some((second, _)) = second else {
            return Ok(None);
        };
        let frames = [LAST_FRAME + first.min(second), LAST_FRAME + first.max(second)];
        Ok(self.r.bit()?.then_some(frames))
    }

    /// `global_motion_params()` (5.9.24) of an inter frame.
    fn global_motion_params(
        &mut self,
        high_precision: bool,
        previous: Option<&[(WarpType, [i32; 6]); 8]>,
    ) -> Result<[(WarpType, [i32; 6]); 8], Error> {
        let mut out = [(WarpType::Identity, IDENTITY_MODEL); 8];
        for name in LAST_FRAME..=ALTREF_FRAME {
            let kind = if !self.r.bit()? {
                WarpType::Identity
            } else if self.r.bit()? {
                WarpType::RotZoom
            } else if self.r.bit()? {
                WarpType::Translation
            } else {
                WarpType::Affine
            };
            let before = previous.map_or(IDENTITY_MODEL, |p| p[name].1);
            let mut params = IDENTITY_MODEL;
            if kind >= WarpType::RotZoom {
                params[2] = self.global_param(kind, 2, high_precision, &before)?;
                params[3] = self.global_param(kind, 3, high_precision, &before)?;
                if kind == WarpType::Affine {
                    params[4] = self.global_param(kind, 4, high_precision, &before)?;
                    params[5] = self.global_param(kind, 5, high_precision, &before)?;
                } else {
                    params[4] = -params[3];
                    params[5] = params[2];
                }
            }
            if kind >= WarpType::Translation {
                params[0] = self.global_param(kind, 0, high_precision, &before)?;
                params[1] = self.global_param(kind, 1, high_precision, &before)?;
            }
            out[name] = (kind, params);
        }
        Ok(out)
    }

    /// `read_global_param()` (5.9.25).
    fn global_param(
        &mut self,
        kind: WarpType,
        idx: usize,
        high_precision: bool,
        previous: &[i32; 6],
    ) -> Result<i32, Error> {
        let (mut abs_bits, mut prec_bits) = (12, 15);
        if idx < 2 {
            if kind == WarpType::Translation {
                let less = u32::from(!high_precision);
                (abs_bits, prec_bits) = (9 - less, 3 - less);
            } else {
                (abs_bits, prec_bits) = (12, 6);
            }
        }
        let diagonal = idx % 3 == 2;
        let round = if diagonal { 1 << WARPEDMODEL_PREC_BITS } else { 0 };
        let sub = if diagonal { 1 << prec_bits } else { 0 };
        let shift = WARPEDMODEL_PREC_BITS - prec_bits;
        let most = 1 << abs_bits;
        let reference = (previous[idx] >> shift) - sub;
        let value = self.signed_subexp_with_ref(-most, most + 1, reference)?;
        Ok((value << shift) + round)
    }

    /// `decode_signed_subexp_with_ref()` and what it calls (5.9.26 to
    /// 5.9.29): a number from `low` to `high - 1`, coded by its distance
    /// from `reference`.
    fn signed_subexp_with_ref(
        &mut self,
        low: i32,
        high: i32,
        reference: i32,
    ) -> Result<i32, Error> {
        let most = high - low;
        let reference = reference - low;
        let v = self.subexp(most)?;
        let x = if reference << 1 <= most {
            inverse_recenter(reference, v)
        } else {
            most - 1 - inverse_recenter(most - 1 - reference, v)
        };
        Ok(x + low)
    }

    /// `decode_subexp()`: a number below `symbols`.
    fn subexp(&mut self, symbols: i32) -> Result<i32, Error> {
        let (mut i, mut mk) = (0, 0);
        loop {
            let bits = if i > 0 { 3 + i - 1 } else { 3 };
            let a = 1 << bits;
            if symbols <= mk + 3 * a {
                return Ok(self.r.ns((symbols - mk) as u32)? as i32 + mk);
            }
            if !self.r.bit()? {
                return Ok(self.r.f(bits)? as i32 + mk);
            }
            i += 1;
            mk += a;
        }
    }

    /// `film_grain_params()` (5.9.30), after the tests that can skip it.
    fn film_grain_params(
        &mut self,
        frame_type: FrameType,
        ref_frame_idx: &[usize; REFS_PER_FRAME],
    ) -> Result<Option<FilmGrain>, Error> {
        if !self.r.bit()? {
            return Ok(None);
        }
        let seed = self.r.f(16)? as u16;
        let update = frame_type != FrameType::Inter || self.r.bit()?;
        if !update {
            let slot = self.r.f(3)? as usize;
            if !ref_frame_idx.contains(&slot) {
                return err(format!("AV1 film grain from slot {slot}, which is not a reference"));
            }
            // The slot's parameters replace all of this frame's, its
            // apply_grain included.
            let from = self.slot_header(slot)?.film_grain;
            return Ok(from.map(|grain| FilmGrain { seed, ..grain }));
        }
        let mono = self.seq.mono_chrome;
        let subsampled = self.seq.subsampling_x && self.seq.subsampling_y;
        let y_points = GrainPoints::parse(self.r, 14, "luma")?;
        let chroma_scaling_from_luma = !mono && self.r.bit()?;
        let mut cb_points = GrainPoints::default();
        let mut cr_points = GrainPoints::default();
        if !mono && !chroma_scaling_from_luma && !(subsampled && y_points.count == 0) {
            cb_points = GrainPoints::parse(self.r, 10, "Cb")?;
            cr_points = GrainPoints::parse(self.r, 10, "Cr")?;
            if subsampled && (cb_points.count == 0) != (cr_points.count == 0) {
                return err("AV1 film grain for one chroma plane only");
            }
        }
        let scaling_shift = self.r.f(2)? + 8;
        let ar_coeff_lag = self.r.f(2)? as usize;
        let luma_count = 2 * ar_coeff_lag * (ar_coeff_lag + 1);
        let chroma_count = luma_count + usize::from(y_points.count > 0);
        let mut ar_coeffs_y = [0; 24];
        let mut ar_coeffs_cb = [0; 25];
        let mut ar_coeffs_cr = [0; 25];
        if y_points.count > 0 {
            self.ar_coeffs(&mut ar_coeffs_y[..luma_count])?;
        }
        if chroma_scaling_from_luma || cb_points.count > 0 {
            self.ar_coeffs(&mut ar_coeffs_cb[..chroma_count])?;
        }
        if chroma_scaling_from_luma || cr_points.count > 0 {
            self.ar_coeffs(&mut ar_coeffs_cr[..chroma_count])?;
        }
        let ar_coeff_shift = self.r.f(2)? + 6;
        let grain_scale_shift = self.r.f(2)?;
        let mut mults = [(0, 0, 0); 2];
        for (mult, points) in mults.iter_mut().zip([&cb_points, &cr_points]) {
            if points.count > 0 {
                *mult = (self.r.f(8)? as i32, self.r.f(8)? as i32, self.r.f(9)? as i32);
            }
        }
        Ok(Some(FilmGrain {
            seed,
            y_points,
            cb_points,
            cr_points,
            chroma_scaling_from_luma,
            scaling_shift,
            ar_coeff_lag,
            ar_coeffs_y,
            ar_coeffs_cb,
            ar_coeffs_cr,
            ar_coeff_shift,
            grain_scale_shift,
            cb: mults[0],
            cr: mults[1],
            overlap: self.r.bit()?,
            clip_to_restricted_range: self.r.bit()?,
        }))
    }

    fn ar_coeffs(&mut self, out: &mut [i8]) -> Result<(), Error> {
        for coeff in out {
            *coeff = (self.r.f(8)? as i32 - 128) as i8;
        }
        Ok(())
    }
}

/// `inverse_recenter()` (5.9.29): v counts outwards from r, to both sides in
/// turn while there is room below.
pub fn inverse_recenter(r: i32, v: i32) -> i32 {
    if v > 2 * r {
        v
    } else if v & 1 == 1 {
        r - ((v + 1) >> 1)
    } else {
        r + (v >> 1)
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing;
    use super::*;

    #[test]
    fn distances_between_order_hints_wrap_around() {
        assert_eq!(relative_dist(7, 5, 3), 2);
        assert_eq!(relative_dist(7, 1, 127), 2);
        assert_eq!(relative_dist(7, 127, 1), -2);
        // Half of the range away counts as before.
        assert_eq!(relative_dist(7, 63, 0), 63);
        assert_eq!(relative_dist(7, 64, 0), -64);
        assert_eq!(relative_dist(3, 0, 7), 1);
        // Without order hints every distance is 0.
        assert_eq!(relative_dist(0, 5, 3), 0);
    }

    /// The parser of a frame with these order hints in the slots.
    fn with_slots<T>(hints: [u32; 8], test: impl FnOnce(&mut Parser) -> T) -> T {
        let parts = testing::first_frame(testing::DEFAULT);
        let seq = SequenceHeader { order_hint_bits: 7, ..(*parts.seq).clone() };
        let mut slots = hints.map(|order_hint| RefSlot {
            valid: true,
            order_hint,
            header: Some(parts.header.clone()),
        });
        let r = &mut BitReader::new(&[]);
        test(&mut Parser { r, seq: &seq, slots: &mut slots, last_frame_id: 0 })
    }

    #[test]
    fn references_follow_from_the_last_and_the_golden_one() {
        // Frame 9 with 8 as last and 4 as golden frame. After it come 10, 12
        // and 16: backward, second alternative and alternative reference.
        // Before it 8 (once more) and 6 are the next ones.
        let refs = with_slots([4, 6, 8, 2, 12, 16, 10, 8], |p| p.set_frame_refs(2, 0, 9));
        assert_eq!(refs.unwrap(), [2, 7, 1, 0, 6, 4, 5]);
        // The same across the wrap of the hints.
        let hints = [4, 6, 8, 2, 12, 16, 10, 8].map(|hint| (hint + 119) & 127);
        assert_eq!(with_slots(hints, |p| p.set_frame_refs(2, 0, 0)).unwrap(), [2, 7, 1, 0, 6, 4, 5]);
        // Nothing comes after the frame: the later slots win between equals.
        let refs = with_slots([8, 8, 8, 8, 8, 8, 8, 3], |p| p.set_frame_refs(0, 7, 9));
        assert_eq!(refs.unwrap(), [0, 6, 5, 7, 4, 3, 2]);
        // Nothing more comes before it: the earliest frame fills in.
        let refs = with_slots([8, 5, 10, 11, 12, 13, 14, 15], |p| p.set_frame_refs(0, 1, 9));
        assert_eq!(refs.unwrap(), [0, 1, 1, 1, 2, 3, 7]);
        // Last and golden have to come before the frame.
        assert!(with_slots([9; 8], |p| p.set_frame_refs(0, 1, 9)).is_err());
    }

    #[test]
    fn super_resolution_stops_at_16_samples() {
        let parts = testing::first_frame(testing::DEFAULT);
        let seq = SequenceHeader { enable_superres: true, ..(*parts.seq).clone() };
        let width = |upscaled_width: u32| {
            // use_superres and coded_denom 7, which halves the width.
            let r = &mut BitReader::new(&[0xf0]);
            let mut slots = Default::default();
            let mut parser = Parser { r, seq: &seq, slots: &mut slots, last_frame_id: 0 };
            let mut size = FrameSize { upscaled_width, height: 16, ..FrameSize::default() };
            parser.superres_params(&mut size).unwrap();
            size.width
        };
        assert_eq!([200, 40, 24, 16, 9].map(width), [100, 20, 16, 16, 9]);
    }
}
