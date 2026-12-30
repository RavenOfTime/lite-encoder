//! Parameter sets, slice headers, the level and the tier, spec 7.3.1, 7.3.2,
//! 7.3.6 and annex A.

use super::bits::{append_nal, aspect_terms, BitWriter, Sink};
use super::fade::Weights;
use crate::codec::h264::avcc::access_unit_to_annexb;
use crate::codec::h265::hvcc;
use crate::media::{Colour, PixelAspect};
use crate::Error;

/// `nal_unit_type`, spec table 7-1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Unit {
    /// A picture that no other needs, and one that others are predicted from.
    TrailFree = 0,
    Trail = 1,
    /// The same for pictures shown before a CRA picture that need others from
    /// before it: they are lost when a decoder starts there.
    LostFree = 8,
    Lost = 9,
    /// A key picture with nothing before it on the screen that comes after it in
    /// the stream, and one where there may be such pictures.
    Idr = 20,
    Cra = 21,
    Vps = 32,
    Sps = 33,
    Pps = 34,
    /// Messages for a picture that follows.
    Sei = 39,
}

impl Unit {
    /// The two bytes in front, spec 7.3.1.2: layer 0, temporal layer 0.
    pub(super) fn header(self) -> [u8; 2] {
        [(self as u8) << 1, 1]
    }

    pub(super) fn is_key(self) -> bool {
        matches!(self, Unit::Idr | Unit::Cra)
    }
}

/// `log2_max_pic_order_cnt_lsb_minus4 + 4`. A picture is less than half of this
/// many pictures away from the last one that others are predicted from.
const ORDER_BITS: u32 = 6;

/// One row of spec tables A.8 and A.9, with only the limits that this encoder
/// can run into. Where there are two numbers they are those of the Main and the
/// High tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Level {
    /// Ten times the number of the level.
    pub(super) number: u8,
    pub(super) high_tier: bool,
    /// Luma samples in a picture, and in a second.
    size: u64,
    rate: u64,
    /// Kilobits a second, and in a player's buffer.
    bits: [u32; 2],
    /// How many times smaller than its samples a picture has to be
    /// (`MinCrBase`).
    least_compression: [u32; 2],
}

impl Level {
    /// `MaxDpbSize`, spec A-2: how many pictures of this many luma samples a
    /// decoder can keep, the one it is decoding included.
    pub(super) fn most_pictures(&self, samples: usize) -> usize {
        let samples = samples as u64;
        match () {
            _ if samples <= self.size / 4 => 16,
            _ if samples <= self.size / 2 => 12,
            _ if samples <= 3 * self.size / 4 => 8,
            _ => 6,
        }
    }

    /// The most bytes a picture may take, spec A.4.2: a bound on what a decoder
    /// has to read in the time it has for the picture.
    pub(super) fn most_bytes(&self, frame_rate: (u32, u32)) -> f64 {
        let seconds = f64::from(frame_rate.1) / f64::from(frame_rate.0);
        let least = self.least_compression[usize::from(self.high_tier)];
        1.5 * self.rate as f64 * seconds / f64::from(least)
    }
}

const fn level(number: u8, size: u64, rate: u64, bits: [u32; 2], least_compression: [u32; 2]) -> Level {
    Level { number, high_tier: false, size, rate, bits, least_compression }
}

/// From the lowest level up. The levels below 4 have no High tier.
const LEVELS: [Level; 13] = [
    level(10, 36_864, 552_960, [128, 0], [2, 2]),
    level(20, 122_880, 3_686_400, [1_500, 0], [2, 2]),
    level(21, 245_760, 7_372_800, [3_000, 0], [2, 2]),
    level(30, 552_960, 16_588_800, [6_000, 0], [2, 2]),
    level(31, 983_040, 33_177_600, [10_000, 0], [2, 2]),
    level(40, 2_228_224, 66_846_720, [12_000, 30_000], [4, 4]),
    level(41, 2_228_224, 133_693_440, [20_000, 50_000], [4, 4]),
    level(50, 8_912_896, 267_386_880, [25_000, 100_000], [6, 4]),
    level(51, 8_912_896, 534_773_760, [40_000, 160_000], [8, 4]),
    level(52, 8_912_896, 1_069_547_520, [60_000, 240_000], [8, 4]),
    level(60, 35_651_584, 1_069_547_520, [60_000, 240_000], [8, 4]),
    level(61, 35_651_584, 2_139_095_040, [120_000, 480_000], [8, 4]),
    level(62, 35_651_584, 4_278_190_080, [240_000, 800_000], [6, 4]),
];

/// The largest buffer of level 1, which is more than what comes in a second.
/// At all others the two are the same.
const SMALLEST_BUFFER: u32 = 350;

/// What a stream asks of its level.
#[derive(Debug, Clone, Copy)]
pub(super) struct Demands {
    /// Of whole coding blocks.
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) frame_rate: (u32, u32),
    /// Bits per second, and in a player's buffer. 0 if nobody knows.
    pub(super) bit_rate: u64,
    pub(super) buffer: u64,
    /// Whether every picture must fit whatever is in it, raw samples and all,
    /// if any level allows that.
    pub(super) anything: bool,
}

/// The lowest level that does, and the High tier only where the bits need it:
/// not every player has that.
pub(super) fn choose_level(demands: Demands) -> Result<Level, Error> {
    let Demands { width, height, frame_rate, bit_rate, buffer, anything } = demands;
    let size = u64::from(width) * u64::from(height);
    let fits = |level: &&Level| {
        // Neither side may be longer than the root of eight times the area.
        let longest = u64::from(width.max(height));
        size <= level.size
            && longest * longest <= 8 * level.size
            && u128::from(size) * u128::from(frame_rate.0) <= u128::from(level.rate) * u128::from(frame_rate.1)
    };
    // `CpbVclFactor` and `BrVclFactor` of the Main profile are 1000.
    let carries = |level: &&Level, tier: usize| {
        let most = level.bits[tier];
        let room = if level.number == 10 { SMALLEST_BUFFER } else { most };
        bit_rate <= u64::from(most) * 1000 && buffer <= u64::from(room) * 1000
    };
    let raw = size as f64 * 1.55;
    let tiers = [false, true].map(|high_tier| {
        let level = move |level: &Level| Level { high_tier, ..*level };
        let mut fitting = LEVELS.iter().filter(fits).filter(|level| carries(level, high_tier.into())).map(level);
        let lowest = fitting.clone().next();
        let holding = fitting.find(|level| level.most_bytes(frame_rate) >= raw);
        if anything { holding.or(lowest) } else { lowest }
    });
    let [main, high] = tiers;
    main.or(high.filter(|level| level.bits[1] > 0)).ok_or_else(|| {
        let limits = match bit_rate {
            0 => String::new(),
            _ => format!(" with {bit_rate} bits per second and a buffer of {buffer} bits"),
        };
        let (pictures, seconds) = frame_rate;
        Error::Encode(format!(
            "no H.265 level allows {width}x{height} at {pictures}/{seconds} pictures per second{limits}"
        ))
    })
}

/// How bits come to a player that has a buffer for them, annex C.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Supply {
    /// Bits per second, and in the buffer.
    pub(super) bit_rate: u64,
    pub(super) buffer: u64,
}

/// When a picture leaves that buffer, and when it is shown.
#[derive(Debug, Clone, Copy)]
pub(super) struct Timing {
    /// For key pictures: how many seconds the first of its bits have waited by
    /// then, and how many it can be at most.
    pub(super) waits: Option<(f64, f64)>,
    /// How many pictures after the last key picture before it.
    pub(super) after: u64,
    /// How many pictures later it is shown.
    pub(super) shown: u64,
}

/// How many bits these take. The first starts over in long groups, which
/// decoders are prepared for.
const AFTER_BITS: u32 = 16;
const SHOWN_BITS: u32 = 8;

/// A number as `scale` and a value less 1, for `value << (scale + least)`.
/// Rounded up if need be: a player that is prepared for more can take less.
fn scaled(number: u64, least: u32) -> (u32, u32) {
    let scale = number.trailing_zeros().clamp(least, least + 15) - least;
    let value = number.div_ceil(1 << (scale + least)).clamp(1, u32::MAX.into());
    (scale, value as u32 - 1)
}

/// What the parameter sets say about the stream.
#[derive(Debug, Clone)]
pub(super) struct StreamHeader {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) level: Level,
    pub(super) frame_rate: (u32, u32),
    /// Only if the encoder watches it.
    pub(super) supply: Option<Supply>,
    pub(super) colour: Colour,
    pub(super) pixel_aspect: Option<PixelAspect>,
    /// The logarithm of the width of a coding tree block: 5 or 6.
    pub(super) log2_tree: u32,
    /// Whether transform blocks of inter blocks may be split once.
    pub(super) splits_transforms: bool,
    /// Whether blocks may be split into parts of unequal size (`amp`).
    pub(super) uneven_parts: bool,
    /// The quantizer slices start from.
    pub(super) qp: u8,
    /// How many times the coding tree block is halved to get the blocks that
    /// may have a quantizer of their own. `None` if there is one a picture.
    pub(super) quantizer_depth: Option<u32>,
    /// How many pictures are usual in each list of reference pictures.
    pub(super) references: [u8; 2],
    /// How many pictures a decoder has room for, the current one included.
    pub(super) kept: u8,
    /// How many pictures can come before one in the stream that is shown before
    /// them all: 0 if the order in the stream is that of showing.
    pub(super) reorders: u8,
    /// Whether there may be weighted prediction. Slices that use it name the
    /// second picture parameter set, for the first says they have none.
    pub(super) weighted: bool,
}

impl StreamHeader {
    /// The size of the pictures as they are coded: whole coding blocks.
    pub(super) fn coded_size(&self) -> (u32, u32) {
        (self.width.next_multiple_of(8), self.height.next_multiple_of(8))
    }

    /// `profile_tier_level`, spec 7.3.3: the Main profile, which decoders for
    /// Main 10 can play as well.
    fn profile(&self, w: &mut BitWriter) {
        w.put(0, 2); // general_profile_space
        w.put(self.level.high_tier.into(), 1);
        w.put(1, 5); // general_profile_idc
        w.put(0b11 << 29, 32); // general_profile_compatibility_flag 1 and 2
        w.put(1, 1); // general_progressive_source_flag
        w.put(0, 1); // general_interlaced_source_flag
        w.put(1, 1); // general_non_packed_constraint_flag
        w.put(1, 1); // general_frame_only_constraint_flag
        w.put(0, 32); // general_reserved_zero_43bits
        w.put(0, 11);
        w.put(0, 1); // general_reserved_zero_bit
        w.put(3 * u32::from(self.level.number), 8); // general_level_idc
    }

    /// What a decoder needs room for, in the parameter sets for the stream and
    /// for the sequence.
    fn buffering(&self, w: &mut BitWriter) {
        w.put(1, 1); // sub_layer_ordering_info_present_flag
        w.ue(u32::from(self.kept) - 1); // max_dec_pic_buffering_minus1
        w.ue(self.reorders.into()); // max_num_reorder_pics
        w.ue(0); // max_latency_increase_plus1: no limit
    }

    /// A tick is a picture. How long pictures are really shown is up to the
    /// container.
    fn timing(&self, w: &mut BitWriter) {
        w.put(1, 1); // timing_info_present_flag
        w.put(self.frame_rate.1, 32);
        w.put(self.frame_rate.0, 32);
        w.put(0, 1); // poc_proportional_to_timing_flag
    }

    /// The video parameter set, spec 7.3.2.1.
    fn vps(&self) -> Vec<u8> {
        let mut w = BitWriter::default();
        w.put(0, 4); // vps_video_parameter_set_id
        w.put(0b11, 2); // vps_base_layer_internal_flag, vps_base_layer_available_flag
        w.put(0, 6); // vps_max_layers_minus1
        w.put(0, 3); // vps_max_sub_layers_minus1
        w.put(1, 1); // vps_temporal_id_nesting_flag
        w.put(0xffff, 16); // vps_reserved_0xffff_16bits
        self.profile(&mut w);
        self.buffering(&mut w);
        w.put(0, 6); // vps_max_layer_id
        w.ue(0); // vps_num_layer_sets_minus1
        self.timing(&mut w);
        w.ue(0); // vps_num_hrd_parameters
        w.put(0, 1); // vps_extension_flag
        w.finish()
    }

    /// The sequence parameter set, spec 7.3.2.2.
    fn sps(&self) -> Vec<u8> {
        let mut w = BitWriter::default();
        w.put(0, 4); // sps_video_parameter_set_id
        w.put(0, 3); // sps_max_sub_layers_minus1
        w.put(1, 1); // sps_temporal_id_nesting_flag
        self.profile(&mut w);
        w.ue(0); // sps_seq_parameter_set_id
        w.ue(1); // chroma_format_idc: 4:2:0
        let (width, height) = self.coded_size();
        w.ue(width);
        w.ue(height);
        // The window counts chroma samples, so in steps of two luma samples.
        let (right, bottom) = ((width - self.width) / 2, (height - self.height) / 2);
        let cropped = right + bottom > 0;
        w.put(cropped.into(), 1); // conformance_window_flag
        if cropped {
            w.ue(0);
            w.ue(right);
            w.ue(0);
            w.ue(bottom);
        }
        w.ue(0); // bit_depth_luma_minus8
        w.ue(0); // bit_depth_chroma_minus8
        w.ue(ORDER_BITS - 4);
        self.buffering(&mut w);
        w.ue(0); // log2_min_luma_coding_block_size_minus3
        w.ue(self.log2_tree - 3); // log2_diff_max_min_luma_coding_block_size
        w.ue(0); // log2_min_luma_transform_block_size_minus2
        w.ue(3); // log2_diff_max_min_luma_transform_block_size: up to 32
        w.ue(self.splits_transforms.into()); // max_transform_hierarchy_depth_inter
        w.ue(0); // max_transform_hierarchy_depth_intra
        w.put(0, 1); // scaling_list_enabled_flag
        w.put(self.uneven_parts.into(), 1); // amp_enabled_flag
        w.put(1, 1); // sample_adaptive_offset_enabled_flag
        w.put(1, 1); // pcm_enabled_flag
        w.put(7, 4); // pcm_sample_bit_depth_luma_minus1
        w.put(7, 4); // pcm_sample_bit_depth_chroma_minus1
        w.ue(0); // log2_min_pcm_luma_coding_block_size_minus3
        w.ue(0); // log2_diff_max_min_pcm_luma_coding_block_size: only blocks of 8
        w.put(0, 1); // pcm_loop_filter_disabled_flag
        w.ue(0); // num_short_term_ref_pic_sets: slices bring their own
        w.put(0, 1); // long_term_ref_pics_present_flag
        w.put(1, 1); // sps_temporal_mvp_enabled_flag
        w.put(1, 1); // strong_intra_smoothing_enabled_flag
        w.put(1, 1); // vui_parameters_present_flag
        self.vui(&mut w);
        w.put(0, 1); // sps_extension_present_flag
        w.finish()
    }

    /// Display information, spec E.2.1.
    fn vui(&self, w: &mut BitWriter) {
        w.put(self.pixel_aspect.is_some().into(), 1);
        if let Some(aspect) = self.pixel_aspect {
            let (width, height) = aspect_terms(aspect);
            if width == height {
                w.put(1, 8);
            } else {
                w.put(255, 8); // EXTENDED_SAR
                w.put(width, 16);
                w.put(height, 16);
            }
        }
        w.put(0, 1); // overscan_info_present_flag
        let c = self.colour;
        w.put(c.is_known().into(), 1);
        if c.is_known() {
            w.put(5, 3); // video_format: unspecified
            w.put((c.full_range == Some(true)).into(), 1);
            let described = [c.primaries, c.transfer, c.matrix] != [Colour::UNSPECIFIED; 3];
            w.put(described.into(), 1);
            if described {
                w.put(c.primaries.into(), 8);
                w.put(c.transfer.into(), 8);
                w.put(c.matrix.into(), 8);
            }
        }
        w.put(0, 1); // chroma_loc_info_present_flag
        w.put(0, 1); // neutral_chroma_indication_flag
        w.put(0, 1); // field_seq_flag
        w.put(0, 1); // frame_field_info_present_flag
        w.put(0, 1); // default_display_window_flag
        self.timing(w);
        w.put(self.supply.is_some().into(), 1); // vui_hrd_parameters_present_flag
        if let Some(supply) = self.supply {
            supply.write(w);
        }
        w.put(1, 1); // bitstream_restriction_flag
        w.put(0, 1); // tiles_fixed_structure_flag
        w.put(1, 1); // motion_vectors_over_pic_boundaries_flag
        w.put(1, 1); // restricted_ref_pic_lists_flag: one slice a picture
        w.ue(0); // min_spatial_segmentation_idc: no promise
        w.ue(0); // max_bytes_per_pic_denom: no promise
        w.ue(0); // max_bits_per_min_cu_denom: no promise
        w.ue(15); // log2_max_mv_length_horizontal
        w.ue(15); // log2_max_mv_length_vertical
    }

    /// The messages that say when a decoder with a buffer takes the next picture
    /// out of it, spec D.2.2 and D.2.3. Nothing if nobody watches a buffer.
    pub(super) fn append_timing(&self, out: &mut Vec<u8>, timing: Timing) {
        if self.supply.is_none() {
            return;
        }
        let mut message = |kind: u8, payload: &[u8]| {
            let mut unit = vec![kind, payload.len() as u8];
            unit.extend_from_slice(payload);
            // The stop bit of the NAL unit.
            unit.push(0x80);
            append_nal(out, &Unit::Sei.header(), &unit);
        };
        if let Some((now, most)) = timing.waits {
            // In ticks of 90 kHz. The two are always as much together.
            let ticks = |seconds: f64| (seconds * 90_000.0).clamp(1.0, u32::MAX.into()) as u32;
            let (now, most) = (ticks(now), ticks(most));
            let mut w = BitWriter::default();
            w.ue(0); // bp_seq_parameter_set_id
            w.put(0, 1); // irap_cpb_params_present_flag
            w.put(0, 1); // concatenation_flag
            w.put(0, AFTER_BITS); // au_cpb_removal_delay_delta_minus1
            w.put(now, 32); // nal_initial_cpb_removal_delay
            w.put(most.saturating_sub(now), 32); // nal_initial_cpb_removal_offset
            message(0, &w.finish());
        }
        // `au_cpb_removal_delay_minus1` and `pic_dpb_output_delay`. The first
        // picture of all comes after none, and nobody reads it.
        let after = timing.after.saturating_sub(1) as u16;
        let [high, low] = after.to_be_bytes();
        message(1, &[high, low, timing.shown.min(255) as u8]);
    }

    /// A picture parameter set, spec 7.3.2.3.
    fn pps(&self, id: u32, weighted: bool) -> Vec<u8> {
        let mut w = BitWriter::default();
        w.ue(id); // pps_pic_parameter_set_id
        w.ue(0); // pps_seq_parameter_set_id
        w.put(0, 1); // dependent_slice_segments_enabled_flag
        w.put(0, 1); // output_flag_present_flag
        w.put(0, 3); // num_extra_slice_header_bits
        w.put(1, 1); // sign_data_hiding_enabled_flag
        w.put(0, 1); // cabac_init_present_flag
        w.ue(u32::from(self.references[0]) - 1);
        w.ue(u32::from(self.references[1]) - 1);
        w.se(i32::from(self.qp) - 26); // init_qp_minus26
        w.put(0, 1); // constrained_intra_pred_flag
        w.put(0, 1); // transform_skip_enabled_flag
        w.put(self.quantizer_depth.is_some().into(), 1); // cu_qp_delta_enabled_flag
        if let Some(depth) = self.quantizer_depth {
            w.ue(depth);
        }
        w.se(0); // pps_cb_qp_offset
        w.se(0); // pps_cr_qp_offset
        w.put(0, 1); // pps_slice_chroma_qp_offsets_present_flag
        w.put(0, 1); // weighted_pred_flag: there are no P slices
        w.put(weighted.into(), 1); // weighted_bipred_flag
        w.put(0, 1); // transquant_bypass_enabled_flag
        w.put(0, 1); // tiles_enabled_flag
        w.put(1, 1); // entropy_coding_sync_enabled_flag
        w.put(0, 1); // pps_loop_filter_across_slices_enabled_flag
        w.put(0, 1); // deblocking_filter_control_present_flag: on, offsets 0
        w.put(0, 1); // pps_scaling_list_data_present_flag
        w.put(0, 1); // lists_modification_present_flag
        w.ue(0); // log2_parallel_merge_level_minus2
        w.put(0, 1); // slice_segment_header_extension_present_flag
        w.put(0, 1); // pps_extension_present_flag
        w.finish()
    }

    /// The parameter sets as NAL units with 4-byte lengths.
    pub(super) fn append_parameter_sets(&self, out: &mut Vec<u8>) {
        append_nal(out, &Unit::Vps.header(), &self.vps());
        append_nal(out, &Unit::Sps.header(), &self.sps());
        append_nal(out, &Unit::Pps.header(), &self.pps(0, false));
        if self.weighted {
            append_nal(out, &Unit::Pps.header(), &self.pps(1, true));
        }
    }

    /// The parameter sets as an `hvcC` record.
    pub(super) fn hvcc_record(&self) -> Vec<u8> {
        let mut units = Vec::new();
        self.append_parameter_sets(&mut units);
        let annexb = access_unit_to_annexb(&units, 4).expect("the lengths were just written");
        hvcc::parameter_set_record(&annexb).expect("all parameter sets are there")
    }
}

impl Supply {
    /// `hrd_parameters`, spec E.2.2.
    fn write(self, w: &mut BitWriter) {
        let (rate_scale, rate) = scaled(self.bit_rate, 6);
        let (size_scale, size) = scaled(self.buffer, 4);
        w.put(1, 1); // nal_hrd_parameters_present_flag
        w.put(0, 1); // vcl_hrd_parameters_present_flag
        w.put(0, 1); // sub_pic_hrd_params_present_flag
        w.put(rate_scale, 4); // bit_rate_scale
        w.put(size_scale, 4); // cpb_size_scale
        w.put(31, 5); // initial_cpb_removal_delay_length_minus1
        w.put(AFTER_BITS - 1, 5); // au_cpb_removal_delay_length_minus1
        w.put(SHOWN_BITS - 1, 5); // dpb_output_delay_length_minus1
        // The times that count are those in the container.
        w.put(0, 1); // fixed_pic_rate_general_flag
        w.put(0, 1); // fixed_pic_rate_within_cvs_flag
        w.put(0, 1); // low_delay_hrd_flag
        w.ue(0); // cpb_cnt_minus1
        w.ue(rate); // bit_rate_value_minus1
        w.ue(size); // cpb_size_value_minus1
        w.put(0, 1); // cbr_flag
    }
}

/// What a slice of predicted blocks says about the pictures they come from.
#[derive(Debug, Clone, Copy)]
pub(super) struct Predicted<'a> {
    /// How many pictures are in each list, and how many are usual.
    pub(super) references: [u8; 2],
    pub(super) usual: [u8; 2],
    /// The weights of each list, for a slice that has any.
    pub(super) weights: Option<[&'a [Weights]; 2]>,
    /// Which picture has the vectors that others are guessed from: a list, and
    /// a place in it. `None` if there are none to be had.
    pub(super) vectors_from: Option<(usize, u8)>,
    /// Whether the second of two vectors is always just what was predicted
    /// (`mvd_l1_zero_flag`).
    pub(super) second_as_predicted: bool,
    /// `MaxNumMergeCand`.
    pub(super) merge_candidates: u8,
}

/// What changes from one slice header to the next.
#[derive(Debug, Clone, Copy)]
pub(super) struct SliceHeader<'a> {
    pub(super) unit: Unit,
    /// Where the picture is on the screen, counted from the last IDR picture.
    pub(super) order: i64,
    /// How much earlier and later on the screen the pictures are that a decoder
    /// has to keep, the nearest first, and whether this one uses them.
    pub(super) earlier: &'a [(u32, bool)],
    pub(super) later: &'a [(u32, bool)],
    /// `None` for a slice with nothing but intra blocks.
    pub(super) predicted: Option<Predicted<'a>>,
    /// Whether SAO is used in luma and in chroma.
    pub(super) offsets: [bool; 2],
    /// The difference from the quantizer in the picture parameter set.
    pub(super) qp_delta: i32,
    /// How many bytes each substream has, the emulation prevention bytes
    /// included.
    pub(super) rows: &'a [usize],
}

impl SliceHeader<'_> {
    /// Spec 7.3.6.1, for the only slice of a picture.
    pub(super) fn write(&self, w: &mut BitWriter) {
        w.put(1, 1); // first_slice_segment_in_pic_flag
        if self.unit.is_key() {
            w.put(0, 1); // no_output_of_prior_pics_flag
        }
        let weights = self.predicted.and_then(|predicted| predicted.weights);
        w.ue(weights.is_some().into()); // slice_pic_parameter_set_id
        w.ue(if self.predicted.is_some() { 0 } else { 2 }); // slice_type: B or I
        if self.unit != Unit::Idr {
            w.put((self.order & ((1 << ORDER_BITS) - 1)) as u32, ORDER_BITS);
            w.put(0, 1); // short_term_ref_pic_set_sps_flag
            self.write_kept(w);
            w.put(self.vectors_from().is_some().into(), 1); // slice_temporal_mvp_enabled_flag
        }
        for offset in self.offsets {
            w.put(offset.into(), 1); // slice_sao_luma_flag, slice_sao_chroma_flag
        }
        if let Some(predicted) = &self.predicted {
            predicted.write(w);
        }
        w.se(self.qp_delta);
        // Where each row of coding tree blocks begins.
        let lengths = &self.rows[..self.rows.len() - 1];
        w.ue(lengths.len() as u32); // num_entry_point_offsets
        if let Some(&longest) = lengths.iter().max() {
            let bits = (longest - 1).max(1).ilog2() + 1;
            w.ue(bits - 1); // offset_len_minus1
            for &length in lengths {
                w.put(length as u32 - 1, bits);
            }
        }
    }

    fn vectors_from(&self) -> Option<(usize, u8)> {
        self.predicted.and_then(|predicted| predicted.vectors_from)
    }

    /// `st_ref_pic_set`, spec 7.3.7.
    fn write_kept(&self, w: &mut BitWriter) {
        w.ue(self.earlier.len() as u32); // num_negative_pics
        w.ue(self.later.len() as u32); // num_positive_pics
        for pictures in [self.earlier, self.later] {
            let mut last = 0;
            for &(distance, used) in pictures {
                w.ue(distance - last - 1); // delta_poc_s0_minus1, delta_poc_s1_minus1
                w.put(used.into(), 1);
                last = distance;
            }
        }
    }
}

impl Predicted<'_> {
    fn write(&self, w: &mut BitWriter) {
        let unusual = self.references != self.usual;
        w.put(unusual.into(), 1); // num_ref_idx_active_override_flag
        if unusual {
            for count in self.references {
                w.ue(u32::from(count) - 1);
            }
        }
        w.put(self.second_as_predicted.into(), 1); // mvd_l1_zero_flag
        if let Some((list, place)) = self.vectors_from {
            w.put((list == 0).into(), 1); // collocated_from_l0_flag
            if self.references[list] > 1 {
                w.ue(place.into()); // collocated_ref_idx
            }
        }
        if let Some(weights) = self.weights {
            write_weights(w, weights);
        }
        w.ue(5 - u32::from(self.merge_candidates)); // five_minus_max_num_merge_cand
    }
}

/// `pred_weight_table`, spec 7.3.6.3.
fn write_weights(w: &mut BitWriter, lists: [&[Weights]; 2]) {
    let all = || lists.into_iter().flatten();
    let luma = all().find_map(|weights| weights.luma).map_or(0, |weight| weight.log2_denom);
    let chroma = all().find_map(|weights| weights.chroma).map_or(0, |[weight, _]| weight.log2_denom);
    w.ue(luma.into()); // luma_log2_weight_denom
    w.se(i32::from(chroma) - i32::from(luma)); // delta_chroma_log2_weight_denom
    for list in lists {
        for weights in list {
            w.put(weights.luma.is_some().into(), 1);
        }
        for weights in list {
            w.put(weights.chroma.is_some().into(), 1);
        }
        for weights in list {
            if let Some(weight) = weights.luma {
                w.se(weight.weight - (1 << luma)); // delta_luma_weight
                w.se(weight.offset);
            }
            for weight in weights.chroma.iter().flatten() {
                w.se(weight.weight - (1 << chroma)); // delta_chroma_weight
                w.se(coded_offset(weight.weight, weight.offset, chroma.into()));
            }
        }
    }
}

/// `delta_chroma_offset`, spec 7-56 the other way round: chroma is taken to be
/// scaled around its middle, and only what differs from that is coded.
fn coded_offset(weight: i32, offset: i32, log2_denom: u32) -> i32 {
    offset - 128 + ((128 * weight) >> log2_denom)
}

#[cfg(test)]
mod tests {
    use super::super::fade::Weight;
    use super::*;
    use crate::codec::h265::params::ParameterSets;
    use crate::codec::h265::slice::parse_slice_header;

    fn demands(width: u32, height: u32, frame_rate: (u32, u32)) -> Demands {
        Demands { width, height, frame_rate, bit_rate: 0, buffer: 0, anything: false }
    }

    /// Number and tier.
    fn level_of(demands: Demands) -> (u8, bool) {
        let level = choose_level(demands).expect("a level");
        (level.number, level.high_tier)
    }

    #[test]
    fn level_follows_size_and_rate() {
        assert_eq!(level_of(demands(176, 144, (15, 1))), (10, false));
        assert_eq!(level_of(demands(352, 288, (30, 1))), (20, false));
        assert_eq!(level_of(demands(1280, 720, (30, 1))), (31, false));
        assert_eq!(level_of(demands(1920, 1080, (30, 1))), (40, false));
        assert_eq!(level_of(demands(1920, 1088, (32, 1))), (40, false));
        assert_eq!(level_of(demands(1920, 1088, (33, 1))), (41, false));
        assert_eq!(level_of(demands(3840, 2160, (60, 1))), (51, false));
        assert_eq!(level_of(demands(8192, 4320, (120, 1))), (62, false));
        // Too long for its area at level 1.
        assert_eq!(level_of(demands(552, 8, (1, 1))), (20, false));
        assert!(choose_level(demands(8192, 4320, (121, 1))).is_err());
        assert!(choose_level(demands(16_896, 8, (1, 1))).is_err());
    }

    #[test]
    fn level_and_tier_follow_the_bits() {
        let hd = demands(1920, 1080, (30, 1));
        let with = |bit_rate, buffer| level_of(Demands { bit_rate, buffer, ..hd });
        assert_eq!(with(12_000_000, 12_000_000), (40, false));
        assert_eq!(with(12_000_001, 0), (41, false));
        assert_eq!(with(1, 25_000_000), (50, false));
        assert_eq!(with(240_000_000, 0), (62, false));
        // Only the High tier has so much.
        assert_eq!(with(240_000_001, 0), (61, true));
        assert!(choose_level(Demands { bit_rate: 800_000_001, ..hd }).is_err());
        // A picture of raw samples takes 78 kB, and level 2 has 61 of them each
        // second at this rate, but level 1 only 14.
        let small = Demands { anything: true, ..demands(176, 144, (15, 1)) };
        assert_eq!(level_of(small), (20, false));
        // The smallest buffer is larger than what comes in a second.
        let qcif = Demands { bit_rate: 128_000, buffer: 350_000, ..demands(176, 144, (15, 1)) };
        assert_eq!(level_of(qcif), (10, false));
        assert_eq!(level_of(Demands { buffer: 350_001, ..qcif }), (20, false));
    }

    #[test]
    fn room_for_pictures_follows_their_size() {
        let level = LEVELS[5];
        assert_eq!(level.number, 40);
        let kept = [2_228_224, 1_671_169, 1_671_168, 1_114_112, 557_056].map(|samples| level.most_pictures(samples));
        assert_eq!(kept, [6, 6, 8, 12, 16]);
    }

    fn header() -> StreamHeader {
        StreamHeader {
            width: 350,
            height: 286,
            level: Level { high_tier: true, ..LEVELS[6] },
            frame_rate: (30_000, 1001),
            supply: Some(Supply { bit_rate: 1_000_001, buffer: 2_000_000 }),
            colour: Colour { full_range: Some(true), primaries: 9, transfer: 16, matrix: 9 },
            pixel_aspect: Some(PixelAspect::new(16, 11).expect("a shape")),
            log2_tree: 6,
            splits_transforms: true,
            uneven_parts: true,
            qp: 31,
            quantizer_depth: Some(2),
            references: [3, 2],
            kept: 5,
            reorders: 3,
            weighted: true,
        }
    }

    /// The NAL units behind their lengths.
    fn units(mut data: &[u8]) -> Vec<&[u8]> {
        let mut units = Vec::new();
        while let Some((length, rest)) = data.split_first_chunk::<4>() {
            let (unit, rest) = rest.split_at(u32::from_be_bytes(*length) as usize);
            units.push(unit);
            data = rest;
        }
        units
    }

    fn sets(header: &StreamHeader) -> ParameterSets {
        let mut data = Vec::new();
        header.append_parameter_sets(&mut data);
        let mut sets = ParameterSets::new();
        for unit in units(&data) {
            sets.parse_nal(unit).expect("a parameter set");
        }
        sets
    }

    #[test]
    fn parameter_sets_say_what_was_meant() {
        let sets = sets(&header());
        let sps = sets.sps[0].as_ref().expect("SPS");
        let tier_level = &sps.profile_tier_level;
        assert_eq!((tier_level.general_profile_idc, tier_level.general_tier_flag, tier_level.general_level_idc), (1, 1, 123));
        assert_eq!((sps.pic_width_in_luma_samples, sps.pic_height_in_luma_samples), (352, 288));
        assert_eq!((sps.conf_win_right_offset, sps.conf_win_bottom_offset), (1, 1));
        assert_eq!((sps.log2_min_luma_coding_block_size_minus3, sps.log2_diff_max_min_luma_coding_block_size), (0, 3));
        assert_eq!((sps.sps_max_dec_pic_buffering_minus1[0], sps.sps_max_num_reorder_pics[0]), (4, 3));
        assert_eq!((sps.max_transform_hierarchy_depth_inter, sps.max_transform_hierarchy_depth_intra), (1, 0));
        assert_eq!((sps.amp_enabled_flag, sps.pcm_enabled_flag, sps.sps_temporal_mvp_enabled_flag), (1, 1, 1));
        let vui = &sps.vui;
        assert_eq!((vui.sar_width, vui.sar_height), (16, 11));
        assert_eq!((vui.vui_num_units_in_tick, vui.vui_time_scale), (1001, 30_000));
        assert_eq!((vui.colour_primaries, vui.transfer_characteristics, vui.matrix_coefficients), (9, 16, 9));
        assert_eq!(vui.video_full_range_flag, 1);
        // At least as much as was said, and hardly more.
        let hrd = &vui.hrd_parameters;
        let sub = &hrd.nal_sub_layer_hrd_parameters[0];
        assert_eq!((sub.bit_rate_value_minus1[0] + 1) << (hrd.bit_rate_scale + 6), 1_000_064);
        assert_eq!((sub.cpb_size_value_minus1[0] + 1) << (hrd.cpb_size_scale + 4), 2_000_000);
        assert_eq!(sub.cbr_flag, [0]);
        let [first, second] = [0, 1].map(|id| sets.pps[id].as_ref().expect("PPS"));
        assert_eq!((first.weighted_bipred_flag, second.weighted_bipred_flag), (0, 1));
        for pps in [first, second] {
            assert_eq!((pps.init_qp_minus26, pps.diff_cu_qp_delta_depth), (5, 2));
            assert_eq!((pps.num_ref_idx_l0_default_active_minus1, pps.num_ref_idx_l1_default_active_minus1), (2, 1));
            assert_eq!((pps.entropy_coding_sync_enabled_flag, pps.sign_data_hiding_enabled_flag), (1, 1));
        }
    }

    #[test]
    fn slice_headers_say_what_was_meant() {
        let sets = sets(&header());
        let weight = Weight { log2_denom: 6, weight: 50, offset: -7 };
        let plain = Weights::default();
        let faded = Weights { luma: Some(weight), chroma: Some([weight, Weight { offset: 9, ..weight }]) };
        let slice = SliceHeader {
            unit: Unit::Trail,
            order: 64 + 41,
            earlier: &[(1, true), (4, false), (9, true)],
            later: &[(3, true)],
            predicted: Some(Predicted {
                references: [2, 1],
                usual: [3, 2],
                weights: Some([&[plain, faded], &[faded]]),
                vectors_from: Some((0, 1)),
                second_as_predicted: true,
                merge_candidates: 4,
            }),
            offsets: [true, false],
            qp_delta: -9,
            rows: &[300, 17, 40],
        };
        let mut w = BitWriter::default();
        slice.write(&mut w);
        let mut unit = Unit::Trail.header().to_vec();
        unit.extend(w.finish());
        let (read, _) = parse_slice_header(&unit, &sets, false).expect("a slice header");
        assert_eq!((read.slice_pic_parameter_set_id, read.slice_type, read.slice_pic_order_cnt_lsb), (1, 0, 41));
        let set = &read.short_term_ref_pic_set;
        assert_eq!((set.num_negative_pics, set.num_positive_pics), (3, 1));
        assert_eq!((&set.delta_poc_s0[..3], &set.delta_poc_s1[..1]), (&[-1, -4, -9][..], &[3][..]));
        assert_eq!((&set.used_by_curr_pic_s0[..3], &set.used_by_curr_pic_s1[..1]), (&[true, false, true][..], &[true][..]));
        assert_eq!((read.slice_sao_luma_flag, read.slice_sao_chroma_flag), (1, 0));
        assert_eq!((read.num_ref_idx_l0_active_minus1, read.num_ref_idx_l1_active_minus1), (1, 0));
        assert_eq!((read.collocated_from_l0_flag, read.collocated_ref_idx), (1, 1));
        assert_eq!((read.mvd_l1_zero_flag, read.five_minus_max_num_merge_cand, read.slice_qp_delta), (1, 1, -9));
        assert_eq!(read.entry_point_offset_minus1, [299, 16]);
        assert_eq!((read.delta_luma_weight_l0[1], read.luma_offset_l0[1]), (50 - 64, -7));
        // An offset of 9, less what the weight does to the middle of the range.
        assert_eq!((read.delta_chroma_weight_l1[0][1], read.chroma_offset_l1[0][1]), (50 - 64, 9 - 28));
    }
}
