//! Parameter sets, slice headers and the level, spec 7.3.2, 7.3.3 and annex A.

use super::bits::{append_nal, aspect_terms, BitWriter, Sink};
use super::fade::Weights;
use super::macroblock::PictureType;
use super::Profile;
use crate::codec::h264::avcc;
use crate::media::{Colour, PixelAspect};
use crate::Error;

/// `log2_max_frame_num`: the smallest the standard allows. With a few reference
/// pictures nothing needs a longer number, and every slice header carries it.
pub(super) const FRAME_NUM_BITS: u32 = 4;

/// NAL header bytes: `nal_ref_idc` 3 and the type, spec table 7-1.
pub(super) const NAL_SPS: u8 = 0x67;
pub(super) const NAL_PPS: u8 = 0x68;
pub(super) const NAL_IDR: u8 = 0x65;
/// A slice of a picture that is not an IDR picture; `nal_ref_idc` 2.
pub(super) const NAL_SLICE: u8 = 0x41;
/// The same of a B picture that others are predicted from, and of one that none
/// is: `nal_ref_idc` 1 and 0.
pub(super) const NAL_MIDDLE_SLICE: u8 = 0x21;
pub(super) const NAL_FREE_SLICE: u8 = 0x01;

/// `log2_max_pic_order_cnt_lsb`. The count goes up by two with each picture,
/// and by less than eight pictures from any that others are predicted from to
/// the next one that is coded.
const ORDER_BITS: u32 = 5;

/// `profile_idc` of High.
const HIGH_IDC: u32 = 100;

/// One row of spec table A-1, with only the limits this encoder can run into.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Level {
    pub(super) idc: u8,
    /// Macroblocks per second.
    pub(super) rate: u64,
    /// Macroblocks per picture.
    pub(super) size: u32,
    /// Macroblocks a decoder has room for in all the pictures it keeps.
    kept: u32,
    /// Kilobits per second, and kilobits in a player's buffer.
    bit_rate: u32,
    buffer: u32,
    /// Vertical vectors stay within plus and minus this many samples.
    pub(super) vertical_range: i32,
    /// How many times smaller than its samples a picture has to be on average
    /// (`MinCR`).
    least_compression: u32,
    /// Most vectors two consecutive macroblocks may have together.
    pub(super) vectors_per_pair: u32,
}

impl Level {
    /// Whether the split 8x8 blocks are limited in how far apart their
    /// vectors may reach (`MaxSubMbRectSize`), which only Baseline knows, spec
    /// A.3.3 and table A-4.
    pub(super) fn limits_spread(&self, profile: Profile) -> bool {
        profile == Profile::Baseline && self.idc <= 30
    }

    /// How many pictures of this many macroblocks a decoder can keep
    /// (`MaxDpbFrames`), spec A.3.1.
    pub(super) fn most_pictures(&self, macroblocks: usize) -> usize {
        (self.kept as usize / macroblocks).min(16)
    }

    /// The most bytes a picture may take, spec A.3.1 and A.3.3: a bound on
    /// what a decoder has to read in the time it has for the picture. The
    /// first one may be a little larger; it is treated like all others.
    pub(super) fn most_bytes(&self, frame_rate: (u32, u32)) -> f64 {
        let seconds = f64::from(frame_rate.1) / f64::from(frame_rate.0);
        384.0 * self.rate as f64 * seconds / f64::from(self.least_compression)
    }
}

const fn level(
    idc: u8,
    rate: u64,
    (size, kept): (u32, u32),
    (bit_rate, buffer): (u32, u32),
    vertical_range: i32,
    least_compression: u32,
    vectors_per_pair: u32,
) -> Level {
    Level { idc, rate, size, kept, bit_rate, buffer, vertical_range, least_compression, vectors_per_pair }
}

/// Table A-1 from the lowest level up. Level 1b is left out: it differs from
/// level 1 only in the bit rate, and Baseline writes it in a way of its own.
const LEVELS: [Level; 19] = [
    level(10, 1_485, (99, 396), (64, 175), 64, 2, u32::MAX),
    level(11, 3_000, (396, 900), (192, 500), 128, 2, u32::MAX),
    level(12, 6_000, (396, 2_376), (384, 1_000), 128, 2, u32::MAX),
    level(13, 11_880, (396, 2_376), (768, 2_000), 128, 2, u32::MAX),
    level(20, 11_880, (396, 2_376), (2_000, 2_000), 128, 2, u32::MAX),
    level(21, 19_800, (792, 4_752), (4_000, 4_000), 256, 2, u32::MAX),
    level(22, 20_250, (1_620, 8_100), (4_000, 4_000), 256, 2, u32::MAX),
    level(30, 40_500, (1_620, 8_100), (10_000, 10_000), 256, 2, 32),
    level(31, 108_000, (3_600, 18_000), (14_000, 14_000), 512, 4, 16),
    level(32, 216_000, (5_120, 20_480), (20_000, 20_000), 512, 4, 16),
    level(40, 245_760, (8_192, 32_768), (20_000, 25_000), 512, 4, 16),
    level(41, 245_760, (8_192, 32_768), (50_000, 62_500), 512, 2, 16),
    level(42, 522_240, (8_704, 34_816), (50_000, 62_500), 512, 2, 16),
    level(50, 589_824, (22_080, 110_400), (135_000, 135_000), 512, 2, 16),
    level(51, 983_040, (36_864, 184_320), (240_000, 240_000), 512, 2, 16),
    level(52, 2_073_600, (36_864, 184_320), (240_000, 240_000), 512, 2, 16),
    level(60, 4_177_920, (139_264, 696_320), (240_000, 240_000), 8_192, 2, 16),
    level(61, 8_355_840, (139_264, 696_320), (480_000, 480_000), 8_192, 2, 16),
    level(62, 16_711_680, (139_264, 696_320), (800_000, 800_000), 8_192, 2, 16),
];

/// What a stream asks of its level.
#[derive(Debug, Clone, Copy)]
pub(super) struct Demands {
    pub(super) width_mbs: u32,
    pub(super) height_mbs: u32,
    pub(super) frame_rate: (u32, u32),
    pub(super) profile: Profile,
    /// Bits per second, and in a player's buffer. 0 if nobody knows.
    pub(super) bit_rate: u64,
    pub(super) buffer: u64,
    /// Whether every picture must fit whatever is in it, raw samples and all,
    /// if any level allows that.
    pub(super) anything: bool,
}

/// The lowest level that does.
pub(super) fn choose_level(demands: Demands) -> Result<Level, Error> {
    let Demands { width_mbs, height_mbs, frame_rate, bit_rate, buffer, .. } = demands;
    let size = u64::from(width_mbs) * u64::from(height_mbs);
    let fits = |level: &&Level| {
        // Neither side may be longer than the root of eight times the area.
        let longest = u64::from(width_mbs.max(height_mbs));
        size <= u64::from(level.size)
            && longest * longest <= 8 * u64::from(level.size)
            && u128::from(size) * u128::from(frame_rate.0)
                <= u128::from(level.rate) * u128::from(frame_rate.1)
    };
    // High may have a quarter more bits, spec A.3.3 (`cpbBrVclFactor`).
    let factor = if demands.profile == Profile::High { 1_250 } else { 1_000 };
    let carries = |level: &&Level| {
        bit_rate <= u64::from(level.bit_rate) * factor && buffer <= u64::from(level.buffer) * factor
    };
    // Raw samples, and a little for the type of each macroblock.
    let raw = size as f64 * 400.0;
    let holds_anything = |level: &&Level| level.most_bytes(frame_rate) >= raw;
    let mut fitting = LEVELS.iter().filter(fits).filter(carries);
    let lowest = fitting.clone().next().copied().ok_or_else(|| {
        let limits = match bit_rate {
            0 => String::new(),
            _ => format!(" with {bit_rate} bits per second and a buffer of {buffer} bits"),
        };
        Error::Encode(format!(
            "no H.264 level allows {}x{} at {}/{} pictures per second{limits}",
            u64::from(width_mbs) * 16,
            u64::from(height_mbs) * 16,
            frame_rate.0,
            frame_rate.1
        ))
    })?;
    match demands.anything {
        true => Ok(fitting.find(holds_anything).copied().unwrap_or(lowest)),
        false => Ok(lowest),
    }
}

/// What the parameter sets say about the stream.
#[derive(Debug, Clone)]
pub(super) struct StreamHeader {
    pub(super) profile: Profile,
    /// Whether slices are coded with CABAC.
    pub(super) cabac: bool,
    /// Whether macroblocks may use the 8x8 transform.
    pub(super) wide_allowed: bool,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) level: Level,
    pub(super) frame_rate: (u32, u32),
    pub(super) colour: Colour,
    pub(super) pixel_aspect: Option<PixelAspect>,
    /// The quantizer slices start from, so that a P slice needs no change.
    pub(super) qp: u8,
    /// How many pictures P slices are predicted from, unless they say
    /// otherwise.
    pub(super) references: u8,
    /// How many a decoder has to keep.
    pub(super) kept: u8,
    /// How many pictures can be coded before one that is shown before them all:
    /// 0 if the order of coding is that of showing.
    pub(super) reorders: u8,
}

impl StreamHeader {
    /// Whether P slices say how their reference pictures are weighted.
    /// Baseline doesn't have that.
    pub(super) fn weighted(&self) -> bool {
        self.profile != Profile::Baseline
    }

    fn size_in_mbs(&self) -> (u32, u32) {
        (self.width.div_ceil(16), self.height.div_ceil(16))
    }

    /// The sequence parameter set, spec 7.3.2.1.1.
    fn sps(&self) -> Vec<u8> {
        let (width_mbs, height_mbs) = self.size_in_mbs();
        let mut w = BitWriter::default();
        // constraint_set0_flag and constraint_set1_flag: no tool outside
        // Baseline, and none outside Main. Together: Constrained Baseline.
        let (profile_idc, constraints) = match self.profile {
            Profile::Baseline => (66, 0b1100_0000),
            Profile::Main => (77, 0b0100_0000),
            Profile::High => (HIGH_IDC, 0),
        };
        w.put(profile_idc, 8);
        w.put(constraints, 8);
        w.put(u32::from(self.level.idc), 8);
        w.ue(0); // seq_parameter_set_id
        if self.profile == Profile::High {
            w.ue(1); // chroma_format_idc: 4:2:0
            w.ue(0); // bit_depth_luma_minus8
            w.ue(0); // bit_depth_chroma_minus8
            w.put(0, 1); // qpprime_y_zero_transform_bypass_flag
            w.put(0, 1); // seq_scaling_matrix_present_flag: flat lists
        }
        w.ue(FRAME_NUM_BITS - 4);
        if self.reorders > 0 {
            w.ue(0); // pic_order_cnt_type: every slice says when it is shown
            w.ue(ORDER_BITS - 4);
        } else {
            // Pictures are shown in the order they are coded, and no slice has
            // to say so.
            w.ue(2);
        }
        w.ue(self.kept.into()); // max_num_ref_frames
        w.put(0, 1); // gaps_in_frame_num_value_allowed_flag
        w.ue(width_mbs - 1);
        w.ue(height_mbs - 1);
        w.put(1, 1); // frame_mbs_only_flag
        w.put(1, 1); // direct_8x8_inference_flag
        // Cropping counts chroma samples, so in steps of two luma samples.
        let right = (width_mbs * 16 - self.width) / 2;
        let bottom = (height_mbs * 16 - self.height) / 2;
        let cropped = right + bottom > 0;
        w.put(u32::from(cropped), 1);
        if cropped {
            w.ue(0);
            w.ue(right);
            w.ue(0);
            w.ue(bottom);
        }
        w.put(1, 1); // vui_parameters_present_flag
        self.vui(&mut w);
        w.finish()
    }

    /// Display information, spec E.1.1.
    fn vui(&self, w: &mut BitWriter) {
        w.put(u32::from(self.pixel_aspect.is_some()), 1);
        if let Some(aspect) = self.pixel_aspect {
            let (width, height) = aspect_terms(aspect);
            if width == height {
                w.put(1, 8);
            } else {
                w.put(255, 8); // Extended_SAR
                w.put(width, 16);
                w.put(height, 16);
            }
        }
        w.put(0, 1); // overscan_info_present_flag
        let c = self.colour;
        w.put(u32::from(c.is_known()), 1);
        if c.is_known() {
            w.put(5, 3); // video_format: unspecified
            w.put(u32::from(c.full_range == Some(true)), 1);
            let described = [c.primaries, c.transfer, c.matrix] != [Colour::UNSPECIFIED; 3];
            w.put(u32::from(described), 1);
            if described {
                w.put(u32::from(c.primaries), 8);
                w.put(u32::from(c.transfer), 8);
                w.put(u32::from(c.matrix), 8);
            }
        }
        w.put(0, 1); // chroma_loc_info_present_flag
        // A tick is half a picture, because the count is in fields.
        let (ticks, scale) = match self.frame_rate.0.checked_mul(2) {
            Some(scale) => (self.frame_rate.1, scale),
            None => ((self.frame_rate.1 / 2).max(1), self.frame_rate.0),
        };
        w.put(1, 1); // timing_info_present_flag
        w.put(ticks, 32);
        w.put(scale, 32);
        // The caller's timestamps rule, and they need not be even.
        w.put(0, 1); // fixed_frame_rate_flag
        w.put(0, 1); // nal_hrd_parameters_present_flag
        w.put(0, 1); // vcl_hrd_parameters_present_flag
        w.put(0, 1); // pic_struct_present_flag
        w.put(1, 1); // bitstream_restriction_flag
        w.put(1, 1); // motion_vectors_over_pic_boundaries_flag
        w.ue(0); // max_bytes_per_pic_denom: no promise
        w.ue(0); // max_bits_per_mb_denom: no promise
        w.ue(13); // log2_max_mv_length_horizontal: up to 2048 samples
        w.ue(2 + self.level.vertical_range.ilog2()); // log2_max_mv_length_vertical
        w.ue(self.reorders.into()); // max_num_reorder_frames
        w.ue(self.kept.into()); // max_dec_frame_buffering
    }

    /// The picture parameter set, spec 7.3.2.2.
    fn pps(&self) -> Vec<u8> {
        let mut w = BitWriter::default();
        w.ue(0); // pic_parameter_set_id
        w.ue(0); // seq_parameter_set_id
        w.put(u32::from(self.cabac), 1); // entropy_coding_mode_flag
        w.put(0, 1); // bottom_field_pic_order_in_frame_present_flag
        w.ue(0); // num_slice_groups_minus1
        w.ue(u32::from(self.references) - 1); // num_ref_idx_l0_default_active_minus1
        w.ue(0); // num_ref_idx_l1_default_active_minus1
        w.put(u32::from(self.weighted()), 1); // weighted_pred_flag
        w.put(0, 2); // weighted_bipred_idc
        w.se(i32::from(self.qp) - 26); // pic_init_qp_minus26
        w.se(0); // pic_init_qs_minus26
        w.se(0); // chroma_qp_index_offset
        w.put(0, 1); // deblocking_filter_control_present_flag: on, offsets 0
        w.put(0, 1); // constrained_intra_pred_flag
        w.put(0, 1); // redundant_pic_cnt_present_flag
        if self.profile == Profile::High {
            w.put(u32::from(self.wide_allowed), 1); // transform_8x8_mode_flag
            w.put(0, 1); // pic_scaling_matrix_present_flag
            w.se(0); // second_chroma_qp_index_offset
        }
        w.finish()
    }

    /// Both parameter sets as NAL units with 4-byte lengths.
    pub(super) fn append_parameter_sets(&self, out: &mut Vec<u8>) {
        append_nal(out, &[NAL_SPS], &self.sps());
        append_nal(out, &[NAL_PPS], &self.pps());
    }

    /// Both parameter sets as an `avcC` record.
    pub(super) fn avcc_record(&self) -> Vec<u8> {
        let mut units = Vec::new();
        self.append_parameter_sets(&mut units);
        let annexb = avcc::access_unit_to_annexb(&units, 4).expect("the lengths were just written");
        let mut record = avcc::parameter_set_record(&annexb).expect("both parameter sets are there");
        if self.profile == Profile::High {
            // ISO/IEC 14496-15 repeats the sample format for the profiles
            // that have a choice: 4:2:0, 8 bits for luma and for chroma, and
            // no extended parameter sets. Reserved bits are ones.
            record.extend_from_slice(&[0b1111_1101, 0b1111_1000, 0b1111_1000, 0]);
        }
        record
    }
}

/// What changes from one slice header to the next.
#[derive(Debug, Clone, Copy)]
pub(super) struct SliceHeader<'a> {
    pub(super) picture: PictureType,
    /// Whether others are predicted from it.
    pub(super) is_kept: bool,
    pub(super) frame_num: u32,
    /// How many pictures after the last IDR picture it is shown, if
    /// [`StreamHeader::reorders`].
    pub(super) order: Option<u64>,
    /// Tells two IDR pictures in a row apart.
    pub(super) idr_pic_id: u32,
    /// The difference from the quantizer in the PPS.
    pub(super) qp_delta: i32,
    /// `cabac_init_idc`, for a P or B slice with CABAC.
    pub(super) start: Option<u8>,
    /// For a P slice, if [`StreamHeader::weighted`].
    pub(super) weights: Option<&'a [Weights]>,
    /// How many reference pictures it has in each list, and how many are usual
    /// in the first. In the second one is.
    pub(super) references: [u8; 2],
    pub(super) usual_references: u8,
    /// The `frame_num`s of those to put in front in the first list, see
    /// [`to_name`].
    pub(super) named: &'a [u32],
}

/// Which reference pictures of a P picture have to be named, so that its list
/// begins with those `wanted`. Without that it is `usual`: as they were coded,
/// the last one first, spec 8.2.4.2.1.
pub(super) fn to_name<'a>(wanted: &'a [u64], usual: &[u64]) -> &'a [u64] {
    let enough = |named: &&[u64]| {
        let others = usual.iter().filter(|number| !named.contains(number));
        named.iter().chain(others).take(wanted.len()).eq(wanted)
    };
    let mut parts = (0..=wanted.len()).map(|count| &wanted[..count]);
    parts.find(enough).expect("all of them do")
}

impl SliceHeader<'_> {
    /// Spec 7.3.3, for the only slice of a picture.
    pub(super) fn write(&self, w: &mut BitWriter) {
        let (idr, between) = (self.picture == PictureType::I, self.picture == PictureType::B);
        w.ue(0); // first_mb_in_slice
        // Types 5 to 9 promise that all slices of the picture have this type.
        w.ue(match self.picture {
            PictureType::P => 5,
            PictureType::B => 6,
            PictureType::I => 7,
        });
        w.ue(0); // pic_parameter_set_id
        w.put(self.frame_num % (1 << FRAME_NUM_BITS), FRAME_NUM_BITS);
        if idr {
            w.ue(self.idr_pic_id);
        }
        if let Some(order) = self.order {
            w.put((2 * order % (1 << ORDER_BITS)) as u32, ORDER_BITS);
        }
        if between {
            w.put(1, 1); // direct_spatial_mv_pred_flag
        }
        if !idr {
            let [first, second] = self.references;
            let unusual = first != self.usual_references;
            w.put(unusual.into(), 1); // num_ref_idx_active_override_flag
            if unusual {
                w.ue(u32::from(first) - 1);
                if between {
                    w.ue(u32::from(second) - 1);
                }
            }
            self.write_names(w);
            if between {
                w.put(0, 1); // ref_pic_list_modification_flag_l1
            }
            if let Some(weights) = self.weights {
                write_weights(w, weights);
            }
        }
        // Reference picture marking, spec 7.3.3.3: an IDR picture replaces
        // everything, and any other pushes out the oldest.
        if self.is_kept {
            w.put(0, if idr { 2 } else { 1 });
        }
        if let Some(start) = self.start {
            w.ue(start.into());
        }
        w.se(self.qp_delta);
    }

    /// The first half of `ref_pic_list_modification`, spec 7.3.3.1: each
    /// picture is given by how much further back it is than the one named
    /// before it, spec 8.2.4.3.1.
    fn write_names(&self, w: &mut BitWriter) {
        w.put(u32::from(!self.named.is_empty()), 1); // ref_pic_list_modification_flag_l0
        let mut last = self.frame_num;
        for &frame_num in self.named {
            w.ue(0); // modification_of_pic_nums_idc: further back
            w.ue(last.wrapping_sub(frame_num) % (1 << FRAME_NUM_BITS) - 1);
            last = frame_num;
        }
        if !self.named.is_empty() {
            w.ue(3); // That was the last one.
        }
    }
}

/// `pred_weight_table`, spec 7.3.3.2, for a list of reference pictures.
fn write_weights(w: &mut BitWriter, weights: &[Weights]) {
    let luma = weights.iter().find_map(|weights| weights.luma);
    let chroma = weights.iter().find_map(|weights| weights.chroma);
    w.ue(luma.map_or(0, |weight| weight.log2_denom.into()));
    w.ue(chroma.map_or(0, |[weight, _]| weight.log2_denom.into()));
    for Weights { luma, chroma } in weights {
        for plane in [luma.as_slice(), chroma.as_ref().map_or(&[], |both| both)] {
            w.put(u32::from(!plane.is_empty()), 1);
            for weight in plane {
                w.se(weight.weight);
                w.se(weight.offset);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn demands(width_mbs: u32, height_mbs: u32, frame_rate: (u32, u32)) -> Demands {
        let profile = Profile::High;
        Demands { width_mbs, height_mbs, frame_rate, profile, bit_rate: 0, buffer: 0, anything: false }
    }

    fn idc(width: u32, height: u32, rate: (u32, u32)) -> u8 {
        choose_level(demands(width.div_ceil(16), height.div_ceil(16), rate)).unwrap().idc
    }

    #[test]
    fn level_follows_bit_rate_and_buffer() {
        let sd = demands(45, 36, (25, 1));
        let idc = |demands| choose_level(demands).unwrap().idc;
        assert_eq!(idc(Demands { bit_rate: 12_500_000, ..sd }), 30);
        assert_eq!(idc(Demands { bit_rate: 12_500_001, ..sd }), 31);
        assert_eq!(idc(Demands { bit_rate: 12_500_000, profile: Profile::Main, ..sd }), 31);
        assert_eq!(idc(Demands { bit_rate: 1, buffer: 20_000_000, ..sd }), 32);
        let hd = demands(120, 68, (30, 1));
        assert_eq!(idc(Demands { bit_rate: 30_000_000, ..hd }), 41);
        assert_eq!(idc(Demands { bit_rate: 1_000_000_000, ..hd }), 62);
        assert!(choose_level(Demands { bit_rate: 1_000_000_001, ..hd }).is_err());
        // Raw pictures of 160 kB, 25 times a second.
        assert_eq!(idc(Demands { anything: true, ..demands(22, 18, (25, 1)) }), 30);
        assert_eq!(idc(Demands { anything: true, ..demands(512, 256, (30, 1)) }), 61);
        // No level lets all of these through raw.
        assert_eq!(idc(Demands { anything: true, ..demands(512, 256, (120, 1)) }), 62);
    }

    #[test]
    fn pictures_are_named_that_come_out_of_turn() {
        // A P picture after one with three B pictures before it, whose middle
        // one was coded last.
        let usual = [24, 23, 20, 19];
        assert!(to_name(&[24, 23], &usual).is_empty());
        assert_eq!(to_name(&[23, 24], &usual), [23]);
        assert_eq!(to_name(&[23], &usual), [23]);
        assert_eq!(to_name(&[23, 24, 19], &usual), [23, 24, 19]);
        assert_eq!(to_name(&[23, 24, 20, 19], &usual), [23]);

        let bits = |frame_num: u32, named: &[u32]| {
            let slice = SliceHeader {
                picture: PictureType::P,
                is_kept: true,
                frame_num,
                order: None,
                idr_pic_id: 0,
                qp_delta: 0,
                start: None,
                weights: None,
                references: [2, 0],
                usual_references: 2,
                named,
            };
            let mut w = BitWriter::default();
            slice.write_names(&mut w);
            w.finish()
        };
        // A 0, and the 1 that ends the data.
        assert_eq!(bits(5, &[]), [0b0100_0000]);
        // Two back, which is written as 1: 1, 1, 010 and 00100.
        assert_eq!(bits(5, &[3]), [0b1101_0001, 0b0010_0000]);
        // The same across the end of the count, and then one more back.
        let last = (1 << FRAME_NUM_BITS) - 1;
        assert_eq!(bits(1, &[last]), bits(5, &[3]));
        assert_eq!(bits(1, &[last, last - 1]), [0b1101_0110, 0b0100_1000]);
    }

    /// Spec A.3.1: 4 pictures of 1080p at level 4, 5 of 720p at level 3.1.
    #[test]
    fn a_level_has_room_for_some_pictures() {
        let most = |width: u32, height: u32, rate: u32| {
            let size = (width.div_ceil(16), height.div_ceil(16));
            choose_level(demands(size.0, size.1, (rate, 1))).unwrap().most_pictures((size.0 * size.1) as usize)
        };
        assert_eq!(most(1920, 1080, 30), 4);
        assert_eq!(most(1280, 720, 30), 5);
        assert_eq!(most(352, 288, 7), 2);
        assert_eq!(most(176, 144, 15), 4);
        assert_eq!(most(16, 16, 15), 16);
    }

    #[test]
    fn level_follows_size_and_rate() {
        assert_eq!(idc(176, 144, (15, 1)), 10);
        assert_eq!(idc(176, 144, (30, 1)), 11);
        assert_eq!(idc(352, 288, (15, 1)), 12);
        assert_eq!(idc(352, 288, (30, 1)), 13);
        assert_eq!(idc(640, 360, (25, 1)), 30);
        assert_eq!(idc(720, 576, (25, 1)), 30);
        assert_eq!(idc(1280, 720, (30, 1)), 31);
        assert_eq!(idc(1920, 1080, (30, 1)), 40);
        assert_eq!(idc(1920, 1080, (30000, 1001)), 40);
        assert_eq!(idc(1920, 1080, (60, 1)), 42);
        assert_eq!(idc(3840, 2160, (30, 1)), 51);
        assert_eq!(idc(3840, 2160, (60, 1)), 52);
        assert_eq!(idc(7680, 4320, (30, 1)), 60);
        // Few macroblocks, but in a line longer than level 1 allows.
        assert_eq!(idc(16 * 28, 16, (1, 1)), 10);
        assert_eq!(idc(16 * 29, 16, (1, 1)), 11);
    }

    #[test]
    fn impossible_sizes_and_rates_are_refused() {
        assert!(choose_level(demands(2000, 100, (25, 1))).is_err());
        assert!(choose_level(demands(1000, 1000, (25, 1))).is_err());
        assert!(choose_level(demands(120, 68, (100_000, 1))).is_err());
        assert!(choose_level(demands(1 << 28, 1 << 28, (u32::MAX, 1))).is_err());
    }

    #[test]
    fn large_pixel_shapes_are_scaled_to_fit() {
        let terms = |w, h| aspect_terms(PixelAspect::new(w, h).unwrap());
        assert_eq!(terms(40, 33), (40, 33));
        assert_eq!(terms(65_535, 65_534), (65_535, 65_534));
        assert_eq!(terms(131_071, 65_536), (65_535, 32_767));
        assert_eq!(terms(1, 4_000_000_000), (1, 65_535));
    }
}
