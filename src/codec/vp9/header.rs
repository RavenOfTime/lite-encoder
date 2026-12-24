//! VP9 frame headers: the uncompressed header (spec 6.2 and 7.2, with
//! `setup_past_independence` and the frame size taken from a reference,
//! 6.2.5) and the compressed header (6.3 and 7.3, including the delta
//! probability coding of 6.3.3 to 6.3.6 and the compound reference setup
//! of 6.3.18).

use super::bits::{BitReader, BoolDecoder};
use super::probs::ProbContext;
use super::tables::{
    ALTREF_FRAME, GOLDEN_FRAME, INV_MAP_TABLE, LAST_FRAME, LITERAL_TO_TYPE, SEGMENTATION_FEATURE_BITS,
    SEGMENTATION_FEATURE_SIGNED, SWITCHABLE,
};
use crate::Error;

/// Largest frame width or height accepted: anything the 16-bit size fields
/// can code. The luma sample limit below is what bounds memory; libvpx's own
/// test vectors include a 19200x108 frame.
pub const MAX_DIMENSION: u32 = 65536;
/// Largest number of luma samples accepted in one frame.
pub const MAX_LUMA_SAMPLES: u64 = 35_651_584;

/// `tx_mode` values (7.3.1).
pub const ONLY_4X4: u8 = 0;
pub const ALLOW_32X32: u8 = 3;
pub const TX_MODE_SELECT: u8 = 4;

/// Segment feature indices (section 3).
pub const SEG_LVL_ALT_Q: usize = 0;
pub const SEG_LVL_ALT_L: usize = 1;
pub const SEG_LVL_REF_FRAME: usize = 2;
pub const SEG_LVL_SKIP: usize = 3;

/// Loop filter parameters (6.2.8). The deltas persist from frame to frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoopFilter {
    pub level: u8,
    pub sharpness: u8,
    pub delta_enabled: bool,
    pub delta_update: bool,
    /// Indexed by INTRA_FRAME, LAST_FRAME, GOLDEN_FRAME, ALTREF_FRAME.
    pub ref_deltas: [i8; 4],
    pub mode_deltas: [i8; 2],
}

impl Default for LoopFilter {
    /// The values `setup_past_independence` sets (7.2).
    fn default() -> Self {
        LoopFilter {
            level: 0,
            sharpness: 0,
            delta_enabled: true,
            delta_update: false,
            ref_deltas: [1, 0, -1, -1],
            mode_deltas: [0, 0],
        }
    }
}

/// Segmentation parameters (6.2.11). The feature values persist from
/// frame to frame.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Segmentation {
    pub enabled: bool,
    pub update_map: bool,
    pub tree_probs: [u8; 7],
    pub pred_probs: [u8; 3],
    pub temporal_update: bool,
    pub update_data: bool,
    pub abs_or_delta_update: bool,
    pub feature_enabled: [[bool; 4]; 8],
    pub feature_data: [[i16; 4]; 8],
}

impl Segmentation {
    /// seg_feature_active( feature ) for `segment_id` (6.4.9).
    pub fn feature_active(&self, segment_id: u8, feature: usize) -> bool {
        self.enabled && self.feature_enabled[usize::from(segment_id)][feature]
    }
}

/// State carried from one frame header to the next.
#[derive(Clone, Debug, Default)]
pub struct HeaderState {
    pub loop_filter: LoopFilter,
    pub segmentation: Segmentation,
}

/// The size of the frame in each of the eight reference slots, or `None`
/// for an empty slot.
pub type SlotSizes = [Option<(u32, u32)>; 8];

/// An uncompressed header.
#[derive(Clone, Debug)]
pub struct FrameHeader {
    pub profile: u8,
    pub key_frame: bool,
    pub show_frame: bool,
    pub error_resilient_mode: bool,
    pub intra_only: bool,
    pub reset_frame_context: u8,
    pub bit_depth: u8,
    pub color_space: u8,
    pub color_range: bool,
    pub subsampling_x: bool,
    pub subsampling_y: bool,
    pub refresh_frame_flags: u8,
    /// The slots of LAST_FRAME, GOLDEN_FRAME and ALTREF_FRAME. All 0 for an
    /// intra frame, like the three fields after it.
    pub ref_frame_idx: [u8; 3],
    /// Indexed by reference frame; entry 0 (INTRA_FRAME) is unused.
    pub ref_frame_sign_bias: [bool; 4],
    pub allow_high_precision_mv: bool,
    /// One of the four filter types, or SWITCHABLE.
    pub interpolation_filter: u8,
    pub width: u32,
    pub height: u32,
    pub render_width: u32,
    pub render_height: u32,
    pub refresh_frame_context: bool,
    pub frame_parallel_decoding_mode: bool,
    /// After `setup_past_independence`, so 0 for every intra or error
    /// resilient frame.
    pub frame_context_idx: u8,
    /// `frame_context_idx` as coded, before it is forced to 0.
    pub coded_frame_context_idx: u8,
    pub loop_filter: LoopFilter,
    pub base_q_idx: u8,
    pub delta_q_y_dc: i8,
    pub delta_q_uv_dc: i8,
    pub delta_q_uv_ac: i8,
    pub lossless: bool,
    pub segmentation: Segmentation,
    pub tile_cols_log2: u8,
    pub tile_rows_log2: u8,
    pub header_size_in_bytes: u16,
    /// Length of the uncompressed header in bytes, trailing bits included.
    pub uncompressed_size: usize,
}

impl FrameHeader {
    pub fn mi_cols(&self) -> u32 {
        (self.width + 7) >> 3
    }

    pub fn mi_rows(&self) -> u32 {
        (self.height + 7) >> 3
    }

    pub fn sb64_cols(&self) -> u32 {
        (self.mi_cols() + 7) >> 3
    }

    pub fn sb64_rows(&self) -> u32 {
        (self.mi_rows() + 7) >> 3
    }

    /// FrameIsIntra (7.2).
    pub fn frame_is_intra(&self) -> bool {
        self.key_frame || self.intra_only
    }

    /// Whether `setup_past_independence` applies (6.2): the frame then
    /// starts from default probabilities, deltas and segment ids.
    pub fn resets_state(&self) -> bool {
        self.frame_is_intra() || self.error_resilient_mode
    }
}

/// What the start of a frame says it is.
#[derive(Debug)]
pub enum HeaderOutcome {
    /// `show_existing_frame`: show the frame in this slot.
    ShowExisting(u8),
    /// A frame to decode.
    Frame(Box<FrameHeader>),
}

fn decode_error(message: impl Into<String>) -> Error {
    Error::Decode(message.into())
}

/// Reads frame_marker, the profile and the profile check. Returns the
/// profile.
fn read_profile(reader: &mut BitReader) -> Result<u8, Error> {
    if reader.f(2)? != 2 {
        return Err(decode_error("VP9 frame marker is not 2"));
    }
    let low = reader.f(1)?;
    let high = reader.f(1)?;
    let profile = ((high << 1) + low) as u8;
    if profile != 0 {
        return Err(decode_error(format!(
            "VP9 profile {profile} is not supported (only profile 0)"
        )));
    }
    Ok(profile)
}

/// Whether `frame` starts with a key frame header. Reads only the first
/// byte; anything that is not a well-formed key frame start gives `false`.
pub fn is_key_frame(frame: &[u8]) -> bool {
    let Some(&byte) = frame.first() else {
        return false;
    };
    if byte >> 6 != 2 {
        return false;
    }
    let profile = (((byte >> 4) & 1) << 1) | ((byte >> 5) & 1);
    // Profile 3 has a reserved bit before show_existing_frame.
    let shift = if profile == 3 { 2 } else { 3 };
    let show_existing = (byte >> shift) & 1;
    let frame_type = (byte >> (shift - 1)) & 1;
    show_existing == 0 && frame_type == 0
}

fn frame_sync_code(reader: &mut BitReader) -> Result<(), Error> {
    let code = reader.f(24)?;
    if code != 0x49_83_42 {
        return Err(decode_error(format!("VP9 frame sync code {code:06x} is not 498342")));
    }
    Ok(())
}

/// frame_size( ) and the size limits (6.2.3).
fn frame_size(reader: &mut BitReader) -> Result<(u32, u32), Error> {
    let width = reader.f(16)? + 1;
    let height = reader.f(16)? + 1;
    // A size taken from a reference passed these limits when the reference
    // itself was read.
    if width > MAX_DIMENSION
        || height > MAX_DIMENSION
        || u64::from(width) * u64::from(height) > MAX_LUMA_SAMPLES
    {
        return Err(decode_error(format!("VP9 frame size {width}x{height} is too large")));
    }
    Ok((width, height))
}

/// Whether a reference of size `reference` can predict a frame of size
/// `frame`: at most 2 times larger and at most 16 times smaller, in each
/// direction (7.2.5).
pub fn valid_scale(frame: (u32, u32), reference: (u32, u32)) -> bool {
    let fits = |size: u32, ref_size: u32| {
        2 * u64::from(size) >= u64::from(ref_size) && u64::from(size) <= 16 * u64::from(ref_size)
    };
    fits(frame.0, reference.0) && fits(frame.1, reference.1)
}

/// frame_size_with_refs( ) without its render_size( ) (6.2.5): the size of
/// one of the three references, or a coded one. Checks the references as
/// 7.2.5 requires.
fn frame_size_with_refs(
    reader: &mut BitReader,
    ref_frame_idx: [u8; 3],
    slot_sizes: &SlotSizes,
) -> Result<(u32, u32), Error> {
    let mut ref_sizes = [(0, 0); 3];
    for (size, &slot) in ref_sizes.iter_mut().zip(&ref_frame_idx) {
        *size = slot_sizes[usize::from(slot)]
            .ok_or_else(|| decode_error(format!("VP9 frame refers to empty slot {slot}")))?;
    }
    let mut size = None;
    for &ref_size in &ref_sizes {
        // found_ref
        if reader.bit()? {
            size = Some(ref_size);
            break;
        }
    }
    let size = match size {
        Some(size) => size,
        None => frame_size(reader)?,
    };
    // One reference in range is enough here. A block that uses one of the
    // others is an error of its own.
    if !ref_sizes.iter().any(|&ref_size| valid_scale(size, ref_size)) {
        return Err(decode_error(format!(
            "VP9 frame of {}x{} has no reference it can be scaled from",
            size.0, size.1
        )));
    }
    Ok(size)
}

/// read_interpolation_filter( ) (6.2.7).
fn read_interpolation_filter(reader: &mut BitReader) -> Result<u8, Error> {
    if reader.bit()? {
        Ok(SWITCHABLE)
    } else {
        Ok(LITERAL_TO_TYPE[reader.f(2)? as usize])
    }
}

/// render_size( ) (6.2.4).
fn render_size(reader: &mut BitReader, width: u32, height: u32) -> Result<(u32, u32), Error> {
    if reader.bit()? {
        Ok((reader.f(16)? + 1, reader.f(16)? + 1))
    } else {
        Ok((width, height))
    }
}

/// read_delta_q( ) (6.2.10).
fn read_delta_q(reader: &mut BitReader) -> Result<i8, Error> {
    if reader.bit()? {
        Ok(reader.s(4)? as i8)
    } else {
        Ok(0)
    }
}

/// read_prob( ) (6.2.12).
fn read_prob(reader: &mut BitReader) -> Result<u8, Error> {
    if reader.bit()? {
        Ok(reader.f(8)? as u8)
    } else {
        Ok(255)
    }
}

/// Parses an uncompressed header (6.2). `state` holds the loop filter
/// deltas and segmentation values from earlier frames; the header returned
/// carries their new values, and `state` is not changed. `slot_sizes` holds
/// the sizes of the reference frames.
pub fn parse_uncompressed_header(
    data: &[u8],
    state: &HeaderState,
    slot_sizes: &SlotSizes,
) -> Result<HeaderOutcome, Error> {
    let mut reader = BitReader::new(data);
    let profile = read_profile(&mut reader)?;
    if reader.bit()? {
        // show_existing_frame
        return Ok(HeaderOutcome::ShowExisting(reader.f(3)? as u8));
    }
    let key_frame = !reader.bit()?;
    let show_frame = reader.bit()?;
    let error_resilient_mode = reader.bit()?;

    let mut intra_only = false;
    let mut reset_frame_context = 0;
    let refresh_frame_flags;
    let mut ref_frame_idx = [0u8; 3];
    let mut ref_frame_sign_bias = [false; 4];
    let mut allow_high_precision_mv = false;
    let mut interpolation_filter = 0;
    let (width, height, render_width, render_height);
    // Profile 0: 8-bit 4:2:0 (6.2.2).
    let mut color_space = 1; // CS_BT_601
    let mut color_range = false;
    if key_frame {
        frame_sync_code(&mut reader)?;
        // color_config( ) for profile 0.
        color_space = reader.f(3)? as u8;
        if color_space == 7 {
            return Err(decode_error("VP9 profile 0 frame uses the RGB colour space"));
        }
        color_range = reader.bit()?;
        (width, height) = frame_size(&mut reader)?;
        (render_width, render_height) = render_size(&mut reader, width, height)?;
        refresh_frame_flags = 0xff;
    } else {
        if !show_frame {
            intra_only = reader.bit()?;
        }
        if !error_resilient_mode {
            reset_frame_context = reader.f(2)? as u8;
        }
        if intra_only {
            frame_sync_code(&mut reader)?;
            // Profile 0 intra-only frames code no colour config: BT.601,
            // 4:2:0, 8 bits (6.2).
            refresh_frame_flags = reader.f(8)? as u8;
            (width, height) = frame_size(&mut reader)?;
            (render_width, render_height) = render_size(&mut reader, width, height)?;
        } else {
            refresh_frame_flags = reader.f(8)? as u8;
            for (i, idx) in ref_frame_idx.iter_mut().enumerate() {
                *idx = reader.f(3)? as u8;
                ref_frame_sign_bias[usize::from(LAST_FRAME) + i] = reader.bit()?;
            }
            (width, height) = frame_size_with_refs(&mut reader, ref_frame_idx, slot_sizes)?;
            (render_width, render_height) = render_size(&mut reader, width, height)?;
            allow_high_precision_mv = reader.bit()?;
            interpolation_filter = read_interpolation_filter(&mut reader)?;
        }
    }
    let frame_is_intra = key_frame || intra_only;

    let (refresh_frame_context, frame_parallel_decoding_mode) = if error_resilient_mode {
        (false, true)
    } else {
        (reader.bit()?, reader.bit()?)
    };
    let coded_frame_context_idx = reader.f(2)? as u8;

    let mut segmentation = state.segmentation.clone();
    let mut loop_filter = state.loop_filter.clone();
    let mut frame_context_idx = coded_frame_context_idx;
    if frame_is_intra || error_resilient_mode {
        // setup_past_independence (7.2): segmentation features, loop filter
        // deltas and sign biases return to their defaults. The probability
        // contexts are reset by the caller.
        segmentation.feature_enabled = [[false; 4]; 8];
        segmentation.feature_data = [[0; 4]; 8];
        segmentation.abs_or_delta_update = false;
        loop_filter = LoopFilter::default();
        ref_frame_sign_bias = [false; 4];
        frame_context_idx = 0;
    }
    // loop_filter_params( ) (6.2.8).
    loop_filter.level = reader.f(6)? as u8;
    loop_filter.sharpness = reader.f(3)? as u8;
    loop_filter.delta_enabled = reader.bit()?;
    loop_filter.delta_update = false;
    if loop_filter.delta_enabled {
        loop_filter.delta_update = reader.bit()?;
        if loop_filter.delta_update {
            for delta in loop_filter.ref_deltas.iter_mut() {
                if reader.bit()? {
                    *delta = reader.s(6)? as i8;
                }
            }
            for delta in loop_filter.mode_deltas.iter_mut() {
                if reader.bit()? {
                    *delta = reader.s(6)? as i8;
                }
            }
        }
    }

    // quantization_params( ) (6.2.9).
    let base_q_idx = reader.f(8)? as u8;
    let delta_q_y_dc = read_delta_q(&mut reader)?;
    let delta_q_uv_dc = read_delta_q(&mut reader)?;
    let delta_q_uv_ac = read_delta_q(&mut reader)?;
    let lossless = base_q_idx == 0 && delta_q_y_dc == 0 && delta_q_uv_dc == 0 && delta_q_uv_ac == 0;

    // segmentation_params( ) (6.2.11).
    segmentation.enabled = reader.bit()?;
    segmentation.update_map = false;
    segmentation.update_data = false;
    if segmentation.enabled {
        segmentation.update_map = reader.bit()?;
        if segmentation.update_map {
            for prob in segmentation.tree_probs.iter_mut() {
                *prob = read_prob(&mut reader)?;
            }
            segmentation.temporal_update = reader.bit()?;
            for prob in segmentation.pred_probs.iter_mut() {
                *prob = if segmentation.temporal_update {
                    read_prob(&mut reader)?
                } else {
                    255
                };
            }
        }
        segmentation.update_data = reader.bit()?;
        if segmentation.update_data {
            segmentation.abs_or_delta_update = reader.bit()?;
            for segment in 0..8 {
                for feature in 0..4 {
                    let mut value = 0i16;
                    let enabled = reader.bit()?;
                    segmentation.feature_enabled[segment][feature] = enabled;
                    if enabled {
                        value = reader.f(u32::from(SEGMENTATION_FEATURE_BITS[feature]))? as i16;
                        if SEGMENTATION_FEATURE_SIGNED[feature] && reader.bit()? {
                            value = -value;
                        }
                    }
                    segmentation.feature_data[segment][feature] = value;
                }
            }
        }
    }

    // tile_info( ) (6.2.13, 6.2.14).
    let sb64_cols = (width.div_ceil(8)).div_ceil(8);
    let mut min_log2 = 0u8;
    while (64u32 << min_log2) < sb64_cols {
        min_log2 += 1;
    }
    let mut max_log2 = 1u8;
    while (sb64_cols >> max_log2) >= 4 {
        max_log2 += 1;
    }
    let max_log2 = max_log2 - 1;
    let mut tile_cols_log2 = min_log2;
    while tile_cols_log2 < max_log2 {
        if reader.bit()? {
            tile_cols_log2 += 1;
        } else {
            break;
        }
    }
    let mut tile_rows_log2 = reader.f(1)? as u8;
    if tile_rows_log2 == 1 {
        tile_rows_log2 += reader.f(1)? as u8;
    }

    let header_size_in_bytes = reader.f(16)? as u16;
    if header_size_in_bytes == 0 {
        return Err(decode_error("VP9 compressed header size is 0"));
    }
    reader.byte_align();

    Ok(HeaderOutcome::Frame(Box::new(FrameHeader {
        profile,
        key_frame,
        show_frame,
        error_resilient_mode,
        intra_only,
        reset_frame_context,
        bit_depth: 8,
        color_space,
        color_range,
        subsampling_x: true,
        subsampling_y: true,
        refresh_frame_flags,
        ref_frame_idx,
        ref_frame_sign_bias,
        allow_high_precision_mv,
        interpolation_filter,
        width,
        height,
        render_width,
        render_height,
        refresh_frame_context,
        frame_parallel_decoding_mode,
        frame_context_idx,
        coded_frame_context_idx,
        loop_filter,
        base_q_idx,
        delta_q_y_dc,
        delta_q_uv_dc,
        delta_q_uv_ac,
        lossless,
        segmentation,
        tile_cols_log2,
        tile_rows_log2,
        header_size_in_bytes,
        uncompressed_size: reader.position() / 8,
    })))
}

/// inv_recenter_nonneg( v, m ) (6.3.6).
pub fn inv_recenter_nonneg(v: i32, m: i32) -> i32 {
    if v > 2 * m {
        v
    } else if v & 1 == 1 {
        m - ((v + 1) >> 1)
    } else {
        m + (v >> 1)
    }
}

/// inv_remap_prob( deltaProb, prob ) (6.3.5).
pub fn inv_remap_prob(delta_prob: u32, prob: u8) -> u8 {
    let v = i32::from(INV_MAP_TABLE[(delta_prob as usize).min(INV_MAP_TABLE.len() - 1)]);
    let m = i32::from(prob) - 1;
    let result = if (m << 1) <= 255 {
        1 + inv_recenter_nonneg(v, m)
    } else {
        255 - inv_recenter_nonneg(v, 255 - 1 - m)
    };
    result.clamp(1, 255) as u8
}

/// decode_term_subexp( ) (6.3.4).
pub fn decode_term_subexp(bool_decoder: &mut BoolDecoder) -> u32 {
    if bool_decoder.read_literal(1) == 0 {
        return bool_decoder.read_literal(4);
    }
    if bool_decoder.read_literal(1) == 0 {
        return bool_decoder.read_literal(4) + 16;
    }
    if bool_decoder.read_literal(1) == 0 {
        return bool_decoder.read_literal(5) + 32;
    }
    let v = bool_decoder.read_literal(7);
    if v < 65 {
        return v + 64;
    }
    let bit = bool_decoder.read_literal(1);
    (v << 1) - 1 + bit
}

/// diff_update_prob( prob ) (6.3.3).
pub fn diff_update_prob(bool_decoder: &mut BoolDecoder, prob: u8) -> u8 {
    if bool_decoder.read_bool(252) {
        let delta = decode_term_subexp(bool_decoder);
        inv_remap_prob(delta, prob)
    } else {
        prob
    }
}

/// `reference_mode` (6.3.12).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReferenceMode {
    Single,
    Compound,
    /// Each block says which.
    Select,
}

/// The two kinds of reference in a compound block (6.3.18).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompoundRefs {
    /// CompFixedRef: one of the two is always this frame.
    pub fixed: u8,
    /// CompVarRef: the other is one of these.
    pub var: [u8; 2],
}

/// setup_compound_reference_mode( ) (6.3.18): the reference whose sign bias
/// differs from the other two is the fixed one.
pub fn compound_refs(sign_bias: [bool; 4]) -> CompoundRefs {
    let bias = |frame: u8| sign_bias[usize::from(frame)];
    if bias(LAST_FRAME) == bias(GOLDEN_FRAME) {
        CompoundRefs {
            fixed: ALTREF_FRAME,
            var: [LAST_FRAME, GOLDEN_FRAME],
        }
    } else if bias(LAST_FRAME) == bias(ALTREF_FRAME) {
        CompoundRefs {
            fixed: GOLDEN_FRAME,
            var: [LAST_FRAME, ALTREF_FRAME],
        }
    } else {
        CompoundRefs {
            fixed: LAST_FRAME,
            var: [GOLDEN_FRAME, ALTREF_FRAME],
        }
    }
}

/// Whether compound prediction is possible (6.3.12): two references must
/// lie on different sides, so their sign biases must not all be equal.
pub fn compound_allowed(sign_bias: [bool; 4]) -> bool {
    let last = sign_bias[usize::from(LAST_FRAME)];
    sign_bias[usize::from(GOLDEN_FRAME)] != last || sign_bias[usize::from(ALTREF_FRAME)] != last
}

/// What the compressed header says besides probabilities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompressedHeader {
    pub tx_mode: u8,
    pub reference_mode: ReferenceMode,
}

/// Updates every probability of `probs` in order with diff_update_prob.
fn update_probs(bd: &mut BoolDecoder, probs: &mut [u8]) {
    for prob in probs {
        *prob = diff_update_prob(bd, *prob);
    }
}

/// update_mv_prob( prob ) (6.3.17) for each of `probs` in order.
fn update_mv_probs(bd: &mut BoolDecoder, probs: &mut [u8]) {
    for prob in probs {
        if bd.read_bool(252) {
            *prob = ((bd.read_literal(7) << 1) | 1) as u8;
        }
    }
}

/// frame_reference_mode( ) (6.3.12).
fn frame_reference_mode(bd: &mut BoolDecoder, sign_bias: [bool; 4]) -> ReferenceMode {
    if !compound_allowed(sign_bias) || bd.read_literal(1) == 0 {
        ReferenceMode::Single
    } else if bd.read_literal(1) == 0 {
        ReferenceMode::Compound
    } else {
        ReferenceMode::Select
    }
}

/// mv_probs( ) (6.3.16).
fn mv_probs(bd: &mut BoolDecoder, probs: &mut ProbContext, allow_high_precision_mv: bool) {
    update_mv_probs(bd, &mut probs.mv_joint);
    for comp in 0..2 {
        update_mv_probs(bd, std::slice::from_mut(&mut probs.mv_sign[comp]));
        update_mv_probs(bd, &mut probs.mv_class[comp]);
        update_mv_probs(bd, std::slice::from_mut(&mut probs.mv_class0_bit[comp]));
        update_mv_probs(bd, &mut probs.mv_bits[comp]);
    }
    for comp in 0..2 {
        for row in probs.mv_class0_fr[comp].iter_mut() {
            update_mv_probs(bd, row);
        }
        update_mv_probs(bd, &mut probs.mv_fr[comp]);
    }
    if allow_high_precision_mv {
        for comp in 0..2 {
            update_mv_probs(bd, std::slice::from_mut(&mut probs.mv_class0_hp[comp]));
            update_mv_probs(bd, std::slice::from_mut(&mut probs.mv_hp[comp]));
        }
    }
}

/// Parses the compressed header (6.3), updating `probs`.
pub fn parse_compressed_header(
    data: &[u8],
    header: &FrameHeader,
    probs: &mut ProbContext,
) -> Result<CompressedHeader, Error> {
    let mut bd = BoolDecoder::new(data)?;
    // read_tx_mode( ) (6.3.1).
    let tx_mode = if header.lossless {
        ONLY_4X4
    } else {
        let mut tx_mode = bd.read_literal(2) as u8;
        if tx_mode == ALLOW_32X32 {
            tx_mode += bd.read_literal(1) as u8;
        }
        tx_mode
    };
    // tx_mode_probs( ) (6.3.2): rows 1, 2 and 3 of tx_probs are the 8x8,
    // 16x16 and 32x32 tables.
    if tx_mode == TX_MODE_SELECT {
        for max_tx in 1..4 {
            for ctx in 0..2 {
                update_probs(&mut bd, &mut probs.tx[max_tx][ctx][..max_tx]);
            }
        }
    }
    // read_coef_probs( ) (6.3.7).
    let max_tx_size = usize::from(super::tables::TX_MODE_TO_BIGGEST_TX_SIZE[usize::from(tx_mode)]);
    for tx_size in 0..=max_tx_size {
        if bd.read_literal(1) == 1 {
            for i in 0..2 {
                for j in 0..2 {
                    for k in 0..6 {
                        let max_l = if k == 0 { 3 } else { 6 };
                        for l in 0..max_l {
                            update_probs(&mut bd, &mut probs.coef[tx_size][i][j][k][l]);
                        }
                    }
                }
            }
        }
    }
    // read_skip_prob( ) (6.3.8).
    update_probs(&mut bd, &mut probs.skip);

    let mut reference_mode = ReferenceMode::Single;
    if !header.frame_is_intra() {
        // read_inter_mode_probs( ) to read_is_inter_probs( ) (6.3.9 to
        // 6.3.11).
        for row in probs.inter_mode.iter_mut() {
            update_probs(&mut bd, row);
        }
        if header.interpolation_filter == SWITCHABLE {
            for row in probs.interp_filter.iter_mut() {
                update_probs(&mut bd, row);
            }
        }
        update_probs(&mut bd, &mut probs.is_inter);
        reference_mode = frame_reference_mode(&mut bd, header.ref_frame_sign_bias);
        // frame_reference_mode_probs( ) (6.3.13).
        if reference_mode == ReferenceMode::Select {
            update_probs(&mut bd, &mut probs.comp_mode);
        }
        if reference_mode != ReferenceMode::Compound {
            for row in probs.single_ref.iter_mut() {
                update_probs(&mut bd, row);
            }
        }
        if reference_mode != ReferenceMode::Single {
            update_probs(&mut bd, &mut probs.comp_ref);
        }
        // read_y_mode_probs( ) and read_partition_probs( ) (6.3.14, 6.3.15).
        for row in probs.y_mode.iter_mut() {
            update_probs(&mut bd, row);
        }
        for row in probs.partition.iter_mut() {
            update_probs(&mut bd, row);
        }
        mv_probs(&mut bd, probs, header.allow_high_precision_mv);
    }
    bd.exit()?;
    Ok(CompressedHeader { tx_mode, reference_mode })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inv_recenter_nonneg_cases() {
        // v above 2m is returned as is.
        assert_eq!(inv_recenter_nonneg(9, 4), 9);
        // Odd v steps below m, even v steps above it.
        assert_eq!(inv_recenter_nonneg(1, 10), 9);
        assert_eq!(inv_recenter_nonneg(3, 10), 8);
        assert_eq!(inv_recenter_nonneg(2, 10), 11);
        assert_eq!(inv_recenter_nonneg(0, 10), 10);
        assert_eq!(inv_recenter_nonneg(20, 10), 20);
        assert_eq!(inv_recenter_nonneg(21, 10), 21);
    }

    #[test]
    fn inv_remap_prob_cases() {
        // deltaProb 0 maps to v = 7 through inv_map_table.
        // prob 100: m = 99, 1 + inv_recenter_nonneg(7, 99) = 1 + 99 - 4 = 96.
        assert_eq!(inv_remap_prob(0, 100), 96);
        // deltaProb 20 maps to v = 1: 1 + (99 - 1) = 99.
        assert_eq!(inv_remap_prob(20, 100), 99);
        // deltaProb 21 maps to v = 2: 1 + 99 + 1 = 101.
        assert_eq!(inv_remap_prob(21, 100), 101);
        // High prob takes the mirrored branch: prob 200, m = 199,
        // 255 - inv_recenter_nonneg(2, 55) = 255 - 56 = 199.
        assert_eq!(inv_remap_prob(21, 200), 199);
        // Large v beyond 2m is used directly: prob 2, m = 1, v = 254.
        assert_eq!(inv_remap_prob(19, 2), 255);
    }

    #[test]
    fn delta_probability_decode() {
        // update_prob = 1, then decode_term_subexp: bit 0, then 4 bits of
        // 0b0101 = 5 -> deltaProb 5 -> v = inv_map_table[5] = 72.
        // prob 100: m = 99, 72 <= 198 and even: 1 + 99 + 36 = 136.
        let mut symbols = vec![(true, 252u8), (false, 128)];
        for bit in [false, true, false, true] {
            symbols.push((bit, 128));
        }
        // A second update: no update (update_prob = 0).
        symbols.push((false, 252));
        // A third: bits 1, 1, 1 then v = 70 (7 bits) >= 65, then bit 1:
        // (70 << 1) - 1 + 1 = 140 -> v = inv_map_table[140] = 131.
        symbols.push((true, 252));
        symbols.extend([(true, 128), (true, 128), (true, 128)]);
        for i in (0..7).rev() {
            symbols.push(((70 >> i) & 1 == 1, 128));
        }
        symbols.push((true, 128));
        let data = crate::codec::vp9::bits::encode_bools(&symbols);
        let mut bd = BoolDecoder::new(&data).unwrap();
        assert_eq!(diff_update_prob(&mut bd, 100), 136);
        assert_eq!(diff_update_prob(&mut bd, 100), 100);
        // prob 100: m = 99, v = 131 <= 198, odd: 1 + 99 - 66 = 34.
        assert_eq!(diff_update_prob(&mut bd, 100), 34);
    }

    #[test]
    fn compound_setup_for_each_sign_bias_pattern() {
        // The biases of LAST, GOLDEN and ALTREF, then whether compound is
        // allowed, the fixed reference and the two variable ones.
        const L: u8 = LAST_FRAME;
        const G: u8 = GOLDEN_FRAME;
        const A: u8 = ALTREF_FRAME;
        for (last, golden, altref, allowed, fixed, var) in [
            (false, false, false, false, A, [L, G]),
            (false, false, true, true, A, [L, G]),
            (false, true, false, true, G, [L, A]),
            (false, true, true, true, L, [G, A]),
            (true, false, false, true, L, [G, A]),
            (true, false, true, true, G, [L, A]),
            (true, true, false, true, A, [L, G]),
            (true, true, true, false, A, [L, G]),
        ] {
            let sign_bias = [false, last, golden, altref];
            assert_eq!(compound_allowed(sign_bias), allowed, "{sign_bias:?}");
            assert_eq!(compound_refs(sign_bias), CompoundRefs { fixed, var }, "{sign_bias:?}");
        }
    }

    #[test]
    fn reference_mode_needs_different_sign_biases() {
        // Both bits 1: with equal biases neither is read.
        let data = crate::codec::vp9::bits::encode_bools(&[(true, 128), (true, 128)]);
        let mut bd = BoolDecoder::new(&data).unwrap();
        assert_eq!(frame_reference_mode(&mut bd, [false; 4]), ReferenceMode::Single);
        let bias = [false, false, false, true];
        assert_eq!(frame_reference_mode(&mut bd, bias), ReferenceMode::Select);
        let data = crate::codec::vp9::bits::encode_bools(&[(true, 128), (false, 128), (false, 128)]);
        let mut bd = BoolDecoder::new(&data).unwrap();
        assert_eq!(frame_reference_mode(&mut bd, bias), ReferenceMode::Compound);
        assert_eq!(frame_reference_mode(&mut bd, bias), ReferenceMode::Single);
    }

    #[test]
    fn reference_ratios() {
        // From 2 times larger to 16 times smaller than the frame.
        assert!(valid_scale((64, 64), (128, 128)));
        assert!(!valid_scale((64, 64), (129, 128)));
        assert!(!valid_scale((64, 64), (128, 129)));
        assert!(valid_scale((64, 64), (4, 4)));
        assert!(!valid_scale((65, 64), (4, 4)));
        assert!(!valid_scale((64, 65), (4, 4)));
    }

    #[test]
    fn key_frame_peek() {
        // frame_marker 2, profile 0, show_existing 0, frame_type 0.
        assert!(is_key_frame(&[0b1000_0010]));
        // frame_type 1.
        assert!(!is_key_frame(&[0b1000_0110]));
        // show_existing_frame 1.
        assert!(!is_key_frame(&[0b1000_1000]));
        assert!(!is_key_frame(&[]));
    }
}
