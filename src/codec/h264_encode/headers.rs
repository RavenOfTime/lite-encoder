//! Parameter sets, slice headers and the level, spec 7.3.2, 7.3.3 and annex A.

use super::bits::{append_nal, BitWriter, Sink};
use crate::codec::h264::avcc;
use crate::media::{Colour, PixelAspect};
use crate::Error;

/// `log2_max_frame_num`: the smallest the standard allows. With one reference
/// picture nothing needs a longer number, and every slice header carries it.
pub(super) const FRAME_NUM_BITS: u32 = 4;

/// NAL header bytes: `nal_ref_idc` 3 and the type, spec table 7-1.
pub(super) const NAL_SPS: u8 = 0x67;
pub(super) const NAL_PPS: u8 = 0x68;
pub(super) const NAL_IDR: u8 = 0x65;
/// A slice of a picture that is not an IDR picture; `nal_ref_idc` 2.
pub(super) const NAL_SLICE: u8 = 0x41;

/// One row of spec table A-1, with only the limits this encoder can run into.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Level {
    pub(super) idc: u8,
    /// Macroblocks per second.
    pub(super) rate: u64,
    /// Macroblocks per picture.
    pub(super) size: u32,
    /// Vertical vectors stay within plus and minus this many samples.
    pub(super) vertical_range: i32,
    /// Most vectors two consecutive macroblocks may have together.
    pub(super) vectors_per_pair: u32,
    /// Whether the split 8x8 blocks are limited in how far apart their
    /// vectors may reach (`MaxSubMbRectSize`, table A-3).
    pub(super) limits_spread: bool,
}

const fn level(idc: u8, rate: u64, size: u32, vertical_range: i32, vectors_per_pair: u32) -> Level {
    Level { idc, rate, size, vertical_range, vectors_per_pair, limits_spread: idc <= 30 }
}

/// Table A-1 from the lowest level up. Levels that differ from the one before
/// only in bit rate or picture storage are left out.
const LEVELS: [Level; 16] = [
    level(10, 1_485, 99, 64, u32::MAX),
    level(11, 3_000, 396, 128, u32::MAX),
    level(12, 6_000, 396, 128, u32::MAX),
    level(13, 11_880, 396, 128, u32::MAX),
    level(21, 19_800, 792, 256, u32::MAX),
    level(22, 20_250, 1_620, 256, u32::MAX),
    level(30, 40_500, 1_620, 256, 32),
    level(31, 108_000, 3_600, 512, 16),
    level(32, 216_000, 5_120, 512, 16),
    level(40, 245_760, 8_192, 512, 16),
    level(42, 522_240, 8_704, 512, 16),
    level(50, 589_824, 22_080, 512, 16),
    level(51, 983_040, 36_864, 512, 16),
    level(52, 2_073_600, 36_864, 512, 16),
    level(60, 4_177_920, 139_264, 8_192, 16),
    level(62, 16_711_680, 139_264, 8_192, 16),
];

/// The lowest level that allows pictures of this many macroblocks at this
/// many pictures per second.
pub(super) fn choose_level(
    width_mbs: u32,
    height_mbs: u32,
    frame_rate: (u32, u32),
) -> Result<Level, Error> {
    let size = u64::from(width_mbs) * u64::from(height_mbs);
    let fits = |level: &&Level| {
        // Neither side may be longer than the root of eight times the area.
        let longest = u64::from(width_mbs.max(height_mbs));
        size <= u64::from(level.size)
            && longest * longest <= 8 * u64::from(level.size)
            && u128::from(size) * u128::from(frame_rate.0)
                <= u128::from(level.rate) * u128::from(frame_rate.1)
    };
    LEVELS.iter().find(fits).copied().ok_or_else(|| {
        Error::Encode(format!(
            "no H.264 level allows {}x{} at {}/{} pictures per second",
            u64::from(width_mbs) * 16,
            u64::from(height_mbs) * 16,
            frame_rate.0,
            frame_rate.1
        ))
    })
}

/// What the parameter sets say about the stream.
#[derive(Debug, Clone)]
pub(super) struct StreamHeader {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) level: Level,
    pub(super) frame_rate: (u32, u32),
    pub(super) colour: Colour,
    pub(super) pixel_aspect: Option<PixelAspect>,
    /// The quantizer slices start from, so that a P slice needs no change.
    pub(super) qp: u8,
}

impl StreamHeader {
    fn size_in_mbs(&self) -> (u32, u32) {
        (self.width.div_ceil(16), self.height.div_ceil(16))
    }

    /// The sequence parameter set, spec 7.3.2.1.1.
    fn sps(&self) -> Vec<u8> {
        let (width_mbs, height_mbs) = self.size_in_mbs();
        let mut w = BitWriter::default();
        w.put(66, 8);
        // constraint_set0_flag and constraint_set1_flag: no tool outside
        // Baseline, and none outside Main. Together: Constrained Baseline.
        w.put(0b1100_0000, 8);
        w.put(u32::from(self.level.idc), 8);
        w.ue(0); // seq_parameter_set_id
        w.ue(FRAME_NUM_BITS - 4);
        // pic_order_cnt_type 2: pictures are shown in the order they are
        // coded, and no slice has to say so.
        w.ue(2);
        w.ue(1); // max_num_ref_frames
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
        w.ue(0); // max_num_reorder_frames
        w.ue(1); // max_dec_frame_buffering
    }

    /// The picture parameter set, spec 7.3.2.2.
    fn pps(&self) -> Vec<u8> {
        let mut w = BitWriter::default();
        w.ue(0); // pic_parameter_set_id
        w.ue(0); // seq_parameter_set_id
        w.put(0, 1); // entropy_coding_mode_flag: CAVLC
        w.put(0, 1); // bottom_field_pic_order_in_frame_present_flag
        w.ue(0); // num_slice_groups_minus1
        w.ue(0); // num_ref_idx_l0_default_active_minus1
        w.ue(0); // num_ref_idx_l1_default_active_minus1
        w.put(0, 1); // weighted_pred_flag
        w.put(0, 2); // weighted_bipred_idc
        w.se(i32::from(self.qp) - 26); // pic_init_qp_minus26
        w.se(0); // pic_init_qs_minus26
        w.se(0); // chroma_qp_index_offset
        w.put(0, 1); // deblocking_filter_control_present_flag: on, offsets 0
        w.put(0, 1); // constrained_intra_pred_flag
        w.put(0, 1); // redundant_pic_cnt_present_flag
        w.finish()
    }

    /// Both parameter sets as NAL units with 4-byte lengths.
    pub(super) fn append_parameter_sets(&self, out: &mut Vec<u8>) {
        append_nal(out, NAL_SPS, &self.sps());
        append_nal(out, NAL_PPS, &self.pps());
    }

    /// Both parameter sets as an `avcC` record.
    pub(super) fn avcc_record(&self) -> Vec<u8> {
        let mut units = Vec::new();
        self.append_parameter_sets(&mut units);
        let annexb = avcc::access_unit_to_annexb(&units, 4).expect("the lengths were just written");
        avcc::parameter_set_record(&annexb).expect("both parameter sets are there")
    }
}

/// The terms of a pixel shape as 16-bit fields. A shape with larger terms is
/// given as the nearest one that fits.
fn aspect_terms(aspect: PixelAspect) -> (u32, u32) {
    let (width, height) = (aspect.width(), aspect.height());
    let largest = width.max(height);
    if largest <= 0xffff {
        return (width, height);
    }
    let scaled = |term: u32| ((u64::from(term) * 0xffff / u64::from(largest)) as u32).max(1);
    (scaled(width), scaled(height))
}

/// What changes from one slice header to the next.
#[derive(Debug, Clone, Copy)]
pub(super) struct SliceHeader {
    pub(super) idr: bool,
    pub(super) frame_num: u32,
    /// Tells two IDR pictures in a row apart.
    pub(super) idr_pic_id: u32,
    /// The difference from the quantizer in the PPS.
    pub(super) qp_delta: i32,
}

impl SliceHeader {
    /// Spec 7.3.3, for the only slice of a picture.
    pub(super) fn write(&self, w: &mut BitWriter) {
        w.ue(0); // first_mb_in_slice
        // Types 5 to 9 promise that all slices of the picture have this type.
        w.ue(if self.idr { 7 } else { 5 });
        w.ue(0); // pic_parameter_set_id
        w.put(self.frame_num % (1 << FRAME_NUM_BITS), FRAME_NUM_BITS);
        if self.idr {
            w.ue(self.idr_pic_id);
        } else {
            w.put(0, 1); // num_ref_idx_active_override_flag
            w.put(0, 1); // ref_pic_list_modification_flag_l0
        }
        // Reference picture marking, spec 7.3.3.3: an IDR picture replaces
        // everything, and any other picture pushes out the oldest.
        w.put(0, if self.idr { 2 } else { 1 });
        w.se(self.qp_delta);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn idc(width: u32, height: u32, rate: (u32, u32)) -> u8 {
        choose_level(width.div_ceil(16), height.div_ceil(16), rate).unwrap().idc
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
        assert!(choose_level(2000, 100, (25, 1)).is_err());
        assert!(choose_level(1000, 1000, (25, 1)).is_err());
        assert!(choose_level(120, 68, (100_000, 1)).is_err());
        assert!(choose_level(1 << 28, 1 << 28, (u32::MAX, 1)).is_err());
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
