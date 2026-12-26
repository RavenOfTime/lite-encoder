//! The sequence header OBU: its syntax (5.5) and the values its semantics
//! (6.4) derive.

use super::bits::BitReader;
use super::ChromaFormat;
use crate::media::Colour;
use crate::Error;

/// `SELECT_SCREEN_CONTENT_TOOLS` and `SELECT_INTEGER_MV` (3): each frame
/// header holds the flag itself.
pub const SELECT_PER_FRAME: u32 = 2;

/// Color primaries, transfer characteristics and matrix coefficients that
/// together mean sRGB samples stored as they are (6.4.2).
const CP_BT_709: u8 = 1;
const TC_SRGB: u8 = 13;
const MC_IDENTITY: u8 = 0;

/// One entry of the operating point list (5.5.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct OperatingPoint {
    /// Bits 0 to 7: temporal layers, bits 8 to 11: spatial layers. 0 means
    /// that the stream has no layers.
    pub idc: u32,
    pub seq_level_idx: u32,
    pub seq_tier: bool,
    pub decoder_model_present: bool,
}

/// `decoder_model_info()` (5.5.4), the lengths later headers need.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecoderModelInfo {
    pub buffer_delay_length: u32,
    pub buffer_removal_time_length: u32,
    pub frame_presentation_time_length: u32,
}

/// `sequence_header_obu()`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SequenceHeader {
    pub profile: u32,
    pub still_picture: bool,
    pub reduced_still_picture_header: bool,
    /// `num_units_in_display_tick` and `time_scale`.
    pub timing: Option<(u32, u32)>,
    pub equal_picture_interval: bool,
    pub decoder_model: Option<DecoderModelInfo>,
    pub operating_points: Vec<OperatingPoint>,
    pub frame_width_bits: u32,
    pub frame_height_bits: u32,
    pub max_frame_width: u32,
    pub max_frame_height: u32,
    /// `delta_frame_id_length_minus_2 + 2` and `idLen`, when frames carry
    /// ids.
    pub frame_ids: Option<(u32, u32)>,
    pub use_128x128_superblock: bool,
    pub enable_filter_intra: bool,
    pub enable_intra_edge_filter: bool,
    pub enable_interintra_compound: bool,
    pub enable_masked_compound: bool,
    pub enable_warped_motion: bool,
    pub enable_dual_filter: bool,
    pub enable_jnt_comp: bool,
    pub enable_ref_frame_mvs: bool,
    /// 0, 1 or [`SELECT_PER_FRAME`].
    pub force_screen_content_tools: u32,
    /// 0, 1 or [`SELECT_PER_FRAME`].
    pub force_integer_mv: u32,
    /// `OrderHintBits`. 0 when order hints are off.
    pub order_hint_bits: u32,
    pub enable_superres: bool,
    pub enable_cdef: bool,
    pub enable_restoration: bool,
    pub bit_depth: u8,
    pub mono_chrome: bool,
    pub subsampling_x: bool,
    pub subsampling_y: bool,
    pub colour: Colour,
    pub chroma_sample_position: u32,
    pub separate_uv_delta_q: bool,
    pub film_grain_params_present: bool,
}

impl SequenceHeader {
    /// Reads the payload of a sequence header OBU, with its trailing bits.
    pub fn parse(data: &[u8]) -> Result<SequenceHeader, Error> {
        let r = &mut BitReader::new(data);
        let profile = r.f(3)?;
        if profile > 2 {
            return Err(Error::Decode(format!("AV1 profile {profile} does not exist")));
        }
        let still_picture = r.bit()?;
        let reduced = r.bit()?;
        if reduced && !still_picture {
            return Err(Error::Decode("AV1 reduced header without a still picture".into()));
        }
        let mut timing = None;
        let mut equal_picture_interval = false;
        let mut decoder_model = None;
        let mut operating_points = Vec::new();
        if reduced {
            operating_points.push(OperatingPoint {
                seq_level_idx: r.f(5)?,
                ..OperatingPoint::default()
            });
        } else {
            if r.bit()? {
                timing = Some((r.f(32)?, r.f(32)?));
                equal_picture_interval = r.bit()?;
                if equal_picture_interval {
                    // num_ticks_per_picture_minus_1
                    r.uvlc()?;
                }
                if r.bit()? {
                    let buffer_delay_length = r.f(5)? + 1;
                    // num_units_in_decoding_tick
                    r.f(32)?;
                    decoder_model = Some(DecoderModelInfo {
                        buffer_delay_length,
                        buffer_removal_time_length: r.f(5)? + 1,
                        frame_presentation_time_length: r.f(5)? + 1,
                    });
                }
            }
            let initial_display_delay_present = r.bit()?;
            let count = r.f(5)? + 1;
            for _ in 0..count {
                let mut point = OperatingPoint { idc: r.f(12)?, ..OperatingPoint::default() };
                point.seq_level_idx = r.f(5)?;
                if point.seq_level_idx > 7 {
                    point.seq_tier = r.bit()?;
                }
                if let Some(model) = decoder_model {
                    point.decoder_model_present = r.bit()?;
                    if point.decoder_model_present {
                        // decoder_buffer_delay, encoder_buffer_delay and
                        // low_delay_mode_flag only matter to a player that
                        // models its buffer.
                        r.f(model.buffer_delay_length)?;
                        r.f(model.buffer_delay_length)?;
                        r.bit()?;
                    }
                }
                if initial_display_delay_present && r.bit()? {
                    // initial_display_delay_minus_1
                    r.f(4)?;
                }
                operating_points.push(point);
            }
        }
        let frame_width_bits = r.f(4)? + 1;
        let frame_height_bits = r.f(4)? + 1;
        let max_frame_width = r.f(frame_width_bits)? + 1;
        let max_frame_height = r.f(frame_height_bits)? + 1;
        let mut frame_ids = None;
        if !reduced && r.bit()? {
            let delta_length = r.f(4)? + 2;
            let id_length = r.f(3)? + delta_length + 1;
            if id_length > 16 {
                return Err(Error::Decode(format!("AV1 frame ids of {id_length} bits")));
            }
            frame_ids = Some((delta_length, id_length));
        }
        let use_128x128_superblock = r.bit()?;
        let enable_filter_intra = r.bit()?;
        let enable_intra_edge_filter = r.bit()?;
        let mut enable_interintra_compound = false;
        let mut enable_masked_compound = false;
        let mut enable_warped_motion = false;
        let mut enable_dual_filter = false;
        let mut enable_jnt_comp = false;
        let mut enable_ref_frame_mvs = false;
        let mut force_screen_content_tools = SELECT_PER_FRAME;
        let mut force_integer_mv = SELECT_PER_FRAME;
        let mut order_hint_bits = 0;
        if !reduced {
            enable_interintra_compound = r.bit()?;
            enable_masked_compound = r.bit()?;
            enable_warped_motion = r.bit()?;
            enable_dual_filter = r.bit()?;
            let enable_order_hint = r.bit()?;
            if enable_order_hint {
                enable_jnt_comp = r.bit()?;
                enable_ref_frame_mvs = r.bit()?;
            }
            if !r.bit()? {
                force_screen_content_tools = r.f(1)?;
            }
            if force_screen_content_tools > 0 && !r.bit()? {
                force_integer_mv = r.f(1)?;
            }
            if enable_order_hint {
                order_hint_bits = r.f(3)? + 1;
            }
        }
        let enable_superres = r.bit()?;
        let enable_cdef = r.bit()?;
        let enable_restoration = r.bit()?;
        let color = ColorConfig::parse(r, profile)?;
        let film_grain_params_present = r.bit()?;
        r.trailing_bits()?;
        Ok(SequenceHeader {
            profile,
            still_picture,
            reduced_still_picture_header: reduced,
            timing,
            equal_picture_interval,
            decoder_model,
            operating_points,
            frame_width_bits,
            frame_height_bits,
            max_frame_width,
            max_frame_height,
            frame_ids,
            use_128x128_superblock,
            enable_filter_intra,
            enable_intra_edge_filter,
            enable_interintra_compound,
            enable_masked_compound,
            enable_warped_motion,
            enable_dual_filter,
            enable_jnt_comp,
            enable_ref_frame_mvs,
            force_screen_content_tools,
            force_integer_mv,
            order_hint_bits,
            enable_superres,
            enable_cdef,
            enable_restoration,
            bit_depth: color.bit_depth,
            mono_chrome: color.mono_chrome,
            subsampling_x: color.subsampling_x,
            subsampling_y: color.subsampling_y,
            colour: color.colour,
            chroma_sample_position: color.chroma_sample_position,
            separate_uv_delta_q: color.separate_uv_delta_q,
            film_grain_params_present,
        })
    }

    /// `OperatingPointIdc`, always of operating point 0.
    pub fn operating_point_idc(&self) -> u32 {
        self.operating_points.first().map_or(0, |p| p.idc)
    }

    /// `NumPlanes`.
    pub fn planes(&self) -> usize {
        if self.mono_chrome { 1 } else { 3 }
    }

    pub fn format(&self) -> ChromaFormat {
        match (self.mono_chrome, self.subsampling_x, self.subsampling_y) {
            (true, _, _) => ChromaFormat::Monochrome,
            (_, true, true) => ChromaFormat::Yuv420,
            (_, true, false) => ChromaFormat::Yuv422,
            // color_config() has no way to say 4:4:0.
            (_, false, _) => ChromaFormat::Yuv444,
        }
    }
}

/// `color_config()` (5.5.2).
struct ColorConfig {
    bit_depth: u8,
    mono_chrome: bool,
    subsampling_x: bool,
    subsampling_y: bool,
    colour: Colour,
    chroma_sample_position: u32,
    separate_uv_delta_q: bool,
}

impl ColorConfig {
    fn parse(r: &mut BitReader, profile: u32) -> Result<ColorConfig, Error> {
        let high_bitdepth = r.bit()?;
        let bit_depth = match (profile == 2 && high_bitdepth, high_bitdepth) {
            (true, _) => {
                if r.bit()? {
                    12
                } else {
                    10
                }
            }
            (false, true) => 10,
            (false, false) => 8,
        };
        let mono_chrome = profile != 1 && r.bit()?;
        let mut colour = Colour::default();
        if r.bit()? {
            colour.primaries = r.f(8)? as u8;
            colour.transfer = r.f(8)? as u8;
            colour.matrix = r.f(8)? as u8;
        }
        let mut config = ColorConfig {
            bit_depth,
            mono_chrome,
            subsampling_x: true,
            subsampling_y: true,
            colour,
            chroma_sample_position: 0,
            separate_uv_delta_q: false,
        };
        if mono_chrome {
            config.colour.full_range = Some(r.bit()?);
            return Ok(config);
        }
        if (colour.primaries, colour.transfer, colour.matrix) == (CP_BT_709, TC_SRGB, MC_IDENTITY)
        {
            config.colour.full_range = Some(true);
            config.subsampling_x = false;
            config.subsampling_y = false;
        } else {
            config.colour.full_range = Some(r.bit()?);
            (config.subsampling_x, config.subsampling_y) = match profile {
                0 => (true, true),
                1 => (false, false),
                _ if bit_depth == 12 => {
                    let x = r.bit()?;
                    (x, x && r.bit()?)
                }
                _ => (true, false),
            };
            if config.subsampling_x && config.subsampling_y {
                config.chroma_sample_position = r.f(2)?;
            }
        }
        if colour.matrix == MC_IDENTITY && (config.subsampling_x || config.subsampling_y) {
            return Err(Error::Decode("AV1 identity matrix with subsampled chroma".into()));
        }
        config.separate_uv_delta_q = r.bit()?;
        Ok(config)
    }
}
