//! Changes to what the parameter sets say about how pictures are shown.
//!
//! Written from ITU-T H.264 (08/2021), clauses 7.3.2.1.1 and E.1.1, and H.265
//! (09/2023), clauses 7.3.2.1, 7.3.2.2 and E.2.1. A set is copied bit by bit up to
//! what changes and behind it, so that everything nobody asked about stays as it is.

use super::Labels;
use crate::codec::encode_common::bits::{append_escaped, BitWriter, Sink};
use crate::codec::h265::bits::{Bits, Field};
use crate::codec::h265::sps::{parse_sps, Sps};
use crate::codec::h265::vps::{parse_vps, Vps};
use crate::Error;

/// `aspect_ratio_idc` 1 to 16, tables E-1 of both standards.
const ASPECTS: [(u32, u32); 16] = [
    (1, 1),
    (12, 11),
    (10, 11),
    (16, 11),
    (40, 33),
    (24, 11),
    (20, 11),
    (32, 11),
    (80, 33),
    (18, 11),
    (15, 11),
    (64, 33),
    (160, 99),
    (4, 3),
    (3, 2),
    (2, 1),
];

/// `Extended_SAR`: the ratio itself follows.
const EXTENDED: u32 = 255;

/// The profiles whose SPS says which chroma format and bit depth it has.
const WITH_FORMAT: [u32; 13] = [100, 110, 122, 244, 44, 83, 86, 118, 128, 138, 139, 134, 135];

/// A parameter set on its way into another one, from the front to the back.
struct Rewriter {
    source: Vec<u8>,
    fields: Vec<Field>,
    /// How much of it is done.
    at: usize,
    out: BitWriter,
}

impl Rewriter {
    fn new(nal: &[u8], fields: Vec<Field>) -> Self {
        Rewriter {
            source: Bits::new(nal, false).into_rbsp(),
            fields,
            at: 0,
            out: BitWriter::default(),
        }
    }

    fn position(&self, name: &str) -> Option<usize> {
        self.fields.iter().find(|field| field.name == name).map(|field| field.position)
    }

    fn value(&self, name: &str) -> Option<u32> {
        let field = self.fields.iter().find(|field| field.name == name)?;
        u32::try_from(field.value).ok()
    }

    /// Where an element is that every set has.
    fn place(&self, name: &str) -> Result<usize, Error> {
        self.position(name).ok_or_else(|| Error::Demux(format!("a parameter set has no {name}")))
    }

    fn copy_to(&mut self, end: usize) {
        for at in self.at..end {
            let byte = self.source.get(at / 8).copied().unwrap_or(0);
            self.out.put(u32::from(byte >> (7 - at % 8) & 1), 1);
        }
        self.at = self.at.max(end);
    }

    /// Everything that is left, with a new end.
    fn finish(mut self) -> Vec<u8> {
        let last = self.source.iter().rposition(|&byte| byte != 0).unwrap_or(0);
        let zeros = self.source.get(last).map_or(0, |byte| byte.trailing_zeros().min(7));
        self.copy_to(last * 8 + 7 - zeros as usize);
        let set = self.out.finish();
        let mut nal = Vec::with_capacity(set.len() + 4);
        append_escaped(&mut nal, &set);
        nal
    }

    /// One part of the VUI, which ends where `next` is: `write` puts in the new one, and
    /// without it the old one stays.
    fn part(
        &mut self,
        has_vui: bool,
        next: &str,
        write: Option<impl FnOnce(&mut BitWriter)>,
    ) -> Result<(), Error> {
        let end = if has_vui { self.place(next)? } else { self.at };
        match write {
            Some(write) => {
                write(&mut self.out);
                self.at = end;
            }
            None if has_vui => self.copy_to(end),
            None => self.out.put(0, 1),
        }
        Ok(())
    }

    /// The window that is shown, which both standards count in chroma samples.
    fn window(
        &mut self,
        crop: [Option<u32>; 4],
        units: (u32, u32),
        size: (u32, u32),
        names: [&str; 4],
    ) -> Result<(), Error> {
        let mut offsets = [0; 4];
        for (side, offset) in offsets.iter_mut().enumerate() {
            let unit = if side < 2 { units.0 } else { units.1 };
            *offset = match crop[side] {
                Some(samples) if samples % unit != 0 => {
                    return Err(Error::Mux(format!(
                        "this video can only be cropped by multiples of {unit} there, not {samples}"
                    )))
                }
                Some(samples) => samples / unit,
                None => self.value(names[side]).unwrap_or(0),
            };
        }
        let cut = |a: u32, b: u32, unit: u32| u64::from(unit) * (u64::from(a) + u64::from(b));
        if cut(offsets[0], offsets[1], units.0) >= u64::from(size.0)
            || cut(offsets[2], offsets[3], units.1) >= u64::from(size.1)
        {
            return Err(Error::Mux(format!(
                "cropping leaves nothing of a picture of {}x{}",
                size.0, size.1
            )));
        }
        self.out.put(1, 1);
        offsets.iter().for_each(|&offset| self.out.ue(offset));
        Ok(())
    }

    /// The parts that both standards have, from the shape of a pixel to the place of the
    /// chroma samples; `next` is what follows.
    fn labels(&mut self, has_vui: bool, labels: &Labels, next: &str) -> Result<(), Error> {
        let aspect = labels.aspect.map(|aspect| {
            move |out: &mut BitWriter| {
                out.put(1, 1);
                // 0 is for one that isn't known.
                let known = ASPECTS.iter().position(|&known| known == aspect);
                match (aspect, known) {
                    ((0, _) | (_, 0), _) => out.put(0, 8),
                    (_, Some(number)) => out.put(number as u32 + 1, 8),
                    _ => {
                        out.put(EXTENDED, 8);
                        out.put(aspect.0, 16);
                        out.put(aspect.1, 16);
                    }
                }
            }
        });
        self.part(has_vui, "overscan_info_present_flag", aspect)?;

        let overscan = labels.overscan.map(|is_right| {
            move |out: &mut BitWriter| {
                out.put(1, 1);
                out.put(u32::from(is_right), 1);
            }
        });
        self.part(has_vui, "video_signal_type_present_flag", overscan)?;

        let old = |name: &str, usual: u32| self.value(name).unwrap_or(usual);
        // 5 and 2 are for what isn't known.
        let format = labels.format.unwrap_or(old("video_format", 5));
        let range = labels.full_range.map_or(old("video_full_range_flag", 0), u32::from);
        let names = ["colour_primaries", "transfer_characteristics", "matrix_coefficients"];
        let given = [labels.primaries, labels.transfer, labels.matrix];
        let codes = [0, 1, 2].map(|n| given[n].map_or(old(names[n], 2), u32::from));
        let has_codes = given.iter().any(Option::is_some) || self.position(names[0]).is_some();
        let has_signal = labels.format.is_some()
            || labels.full_range.is_some()
            || given.iter().any(Option::is_some);
        let signal = has_signal.then_some(move |out: &mut BitWriter| {
            out.put(1, 1);
            out.put(format, 3);
            out.put(range, 1);
            out.put(u32::from(has_codes), 1);
            if has_codes {
                codes.iter().for_each(|&code| out.put(code, 8));
            }
        });
        self.part(has_vui, "chroma_loc_info_present_flag", signal)?;

        let place = labels.chroma_place.map(|place| {
            move |out: &mut BitWriter| {
                out.put(1, 1);
                out.ue(place);
                out.ue(place);
            }
        });
        self.part(has_vui, next, place)
    }
}

/// The SPS of H.264 up to the timing in the VUI. The rest is only copied.
fn read_h264(nal: &[u8]) -> Result<Vec<Field>, Error> {
    let mut bits = Bits::new(nal, true);
    bits.u(8, "header")?;
    let profile = bits.u(8, "profile_idc")?;
    bits.u(8, "constraint_flags")?;
    bits.u(8, "level_idc")?;
    bits.ue("seq_parameter_set_id")?;
    if WITH_FORMAT.contains(&profile) {
        let format = bits.ue_in("chroma_format_idc", &[], 0..=3)?;
        if format == 3 {
            bits.flag("separate_colour_plane_flag")?;
        }
        bits.ue("bit_depth_luma_minus8")?;
        bits.ue("bit_depth_chroma_minus8")?;
        bits.flag("qpprime_y_zero_transform_bypass_flag")?;
        if bits.flag("seq_scaling_matrix_present_flag")? != 0 {
            for list in 0..if format == 3 { 12 } else { 8 } {
                if bits.flag("seq_scaling_list_present_flag")? != 0 {
                    pass_scaling_list(&mut bits, if list < 6 { 16 } else { 64 })?;
                }
            }
        }
    }
    bits.ue("log2_max_frame_num_minus4")?;
    match bits.ue_in("pic_order_cnt_type", &[], 0..=2)? {
        0 => {
            bits.ue("log2_max_pic_order_cnt_lsb_minus4")?;
        }
        1 => {
            bits.flag("delta_pic_order_always_zero_flag")?;
            bits.se("offset_for_non_ref_pic")?;
            bits.se("offset_for_top_to_bottom_field")?;
            let count = bits.ue_in("num_ref_frames_in_pic_order_cnt_cycle", &[], 0..=255)?;
            for _ in 0..count {
                bits.se("offset_for_ref_frame")?;
            }
        }
        _ => {}
    }
    bits.ue("max_num_ref_frames")?;
    bits.flag("gaps_in_frame_num_value_allowed_flag")?;
    bits.ue_in("pic_width_in_mbs_minus1", &[], 0..=0xfff)?;
    bits.ue_in("pic_height_in_map_units_minus1", &[], 0..=0xfff)?;
    if bits.flag("frame_mbs_only_flag")? == 0 {
        bits.flag("mb_adaptive_frame_field_flag")?;
    }
    bits.flag("direct_8x8_inference_flag")?;
    if bits.flag("frame_cropping_flag")? != 0 {
        for name in H264_WINDOW {
            bits.ue(name)?;
        }
    }
    if bits.flag("vui_parameters_present_flag")? == 0 {
        return Ok(bits.take_trace());
    }
    if bits.flag("aspect_ratio_info_present_flag")? != 0
        && bits.u(8, "aspect_ratio_idc")? == EXTENDED
    {
        bits.u(16, "sar_width")?;
        bits.u(16, "sar_height")?;
    }
    if bits.flag("overscan_info_present_flag")? != 0 {
        bits.flag("overscan_appropriate_flag")?;
    }
    if bits.flag("video_signal_type_present_flag")? != 0 {
        bits.u(3, "video_format")?;
        bits.flag("video_full_range_flag")?;
        if bits.flag("colour_description_present_flag")? != 0 {
            for name in ["colour_primaries", "transfer_characteristics", "matrix_coefficients"] {
                bits.u(8, name)?;
            }
        }
    }
    if bits.flag("chroma_loc_info_present_flag")? != 0 {
        bits.ue("chroma_sample_loc_type_top_field")?;
        bits.ue("chroma_sample_loc_type_bottom_field")?;
    }
    if bits.flag("timing_info_present_flag")? != 0 {
        bits.u(32, "num_units_in_tick")?;
        bits.u(32, "time_scale")?;
        bits.flag("fixed_frame_rate_flag")?;
    }
    bits.flag("nal_hrd_parameters_present_flag")?;
    Ok(bits.take_trace())
}

const H264_WINDOW: [&str; 4] = [
    "frame_crop_left_offset",
    "frame_crop_right_offset",
    "frame_crop_top_offset",
    "frame_crop_bottom_offset",
];

const H265_WINDOW: [&str; 4] = [
    "conf_win_left_offset",
    "conf_win_right_offset",
    "conf_win_top_offset",
    "conf_win_bottom_offset",
];

/// `scaling_list()`, 7.3.2.1.1.1: it ends early where the next entry is 0.
fn pass_scaling_list(bits: &mut Bits, size: usize) -> Result<(), Error> {
    let (mut last, mut next) = (8, 8);
    for _ in 0..size {
        if next != 0 {
            next = (last + bits.se("delta_scale")?) & 0xff;
        }
        last = if next == 0 { last } else { next };
    }
    Ok(())
}

/// How a rate is written: ticks of a second, and how many of them one lasts.
fn put_ticks(out: &mut BitWriter, (rate, units): (u32, u32)) {
    out.put(units, 32);
    out.put(rate, 32);
}

/// The SPS of an H.264 stream with other labels.
pub(super) fn change_h264(nal: &[u8], labels: &Labels) -> Result<Vec<u8>, Error> {
    let mut set = Rewriter::new(nal, read_h264(nal)?);
    if labels.has_no_constraints {
        // The last two of the six, which newer editions added, and two reserved bits.
        let flags = set.place("constraint_flags")?;
        set.copy_to(flags + 4);
        set.out.put(0, 4);
        set.at = flags + 8;
    }
    if let Some(level) = labels.level {
        let place = set.place("level_idc")?;
        set.copy_to(place);
        set.out.put(level, 8);
        set.at = place + 8;
    }
    if labels.crop.iter().any(Option::is_some) {
        let format = set.value("chroma_format_idc").unwrap_or(1);
        let is_apart = set.value("separate_colour_plane_flag") == Some(1);
        let fields = 2 - set.value("frame_mbs_only_flag").unwrap_or(1);
        // CropUnitX and CropUnitY, equations 7-19 to 7-22.
        let units = match format {
            _ if is_apart => (1, fields),
            0 | 3 => (1, fields),
            1 => (2, 2 * fields),
            _ => (2, fields),
        };
        let blocks = |name| set.value(name).map_or(0, |count| 16 * (count + 1));
        let size =
            (blocks("pic_width_in_mbs_minus1"), blocks("pic_height_in_map_units_minus1") * fields);
        set.copy_to(set.place("frame_cropping_flag")?);
        set.window(labels.crop, units, size, H264_WINDOW)?;
        set.at = set.place("vui_parameters_present_flag")?;
    }
    if labels.changes_vui() {
        let has_vui = set.value("vui_parameters_present_flag") == Some(1);
        set.copy_to(set.place("vui_parameters_present_flag")?);
        set.out.put(1, 1);
        set.at += 1;
        set.labels(has_vui, labels, "timing_info_present_flag")?;
        let old = |name: &str| set.value(name);
        // A frame lasts two ticks, one for each field, and so whoever asks for a rate gives
        // twice the one of the frames.
        let ticks = labels.tick_rate.or(old("time_scale").zip(old("num_units_in_tick")));
        let is_fixed = labels.is_fixed.map(u32::from).or(old("fixed_frame_rate_flag")).unwrap_or(0);
        let is_asked = labels.tick_rate.is_some() || labels.is_fixed.is_some();
        let timing = ticks.filter(|_| is_asked).map(|ticks| {
            move |out: &mut BitWriter| {
                out.put(1, 1);
                put_ticks(out, ticks);
                out.put(is_fixed, 1);
            }
        });
        set.part(has_vui, "nal_hrd_parameters_present_flag", timing)?;
        if !has_vui {
            // No limits for the buffer in NAL units and in slices, no word about how long
            // each picture lasts, and no other limits.
            set.out.put(0, 4);
        }
    }
    Ok(set.finish())
}

fn read_h265(nal: &[u8]) -> Result<(Sps, Vec<Field>), Error> {
    // The set only has to agree with its VPS about how many layers there can be.
    let any = Vps { vps_max_sub_layers_minus1: 6, ..Vps::default() };
    parse_sps(nal, Some(&any), true)
}

/// The size of the pictures of an H.265 stream, as they are shown.
pub(super) fn size_h265(nal: &[u8]) -> Result<(u32, u32), Error> {
    Ok(read_h265(nal)?.0.cropped_size())
}

/// The SPS of an H.265 stream with other labels.
pub(super) fn change_h265(nal: &[u8], labels: &Labels) -> Result<Vec<u8>, Error> {
    let (sps, mut fields) = read_h265(nal)?;
    for field in &mut fields {
        // The one name that differs between the standards.
        if field.name == "matrix_coeffs" {
            field.name = "matrix_coefficients".into();
        }
    }
    let mut set = Rewriter::new(nal, fields);
    if let Some(level) = labels.level {
        let place = set.place("general_level_idc")?;
        set.copy_to(place);
        set.out.put(level * 3, 8);
        set.at = place + 8;
    }
    if labels.crop.iter().any(Option::is_some) {
        let size = [sps.pic_width_in_luma_samples, sps.pic_height_in_luma_samples].map(u32::from);
        set.copy_to(set.place("conformance_window_flag")?);
        let units = (sps.sub_width_c(), sps.sub_height_c());
        set.window(labels.crop, units, (size[0], size[1]), H265_WINDOW)?;
        set.at = set.place("bit_depth_luma_minus8")?;
    }
    if labels.changes_vui() {
        let has_vui = sps.vui_parameters_present_flag != 0;
        set.copy_to(set.place("vui_parameters_present_flag")?);
        set.out.put(1, 1);
        set.at += 1;
        set.labels(has_vui, labels, "neutral_chroma_indication_flag")?;
        if has_vui {
            set.copy_to(set.place("vui_timing_info_present_flag")?);
        } else {
            // Colour is there, there are no fields, and all of the picture is shown.
            set.out.put(0, 4);
        }
        set.timing("vui", labels)?;
        if !has_vui {
            set.out.put(0, 1);
        }
    }
    Ok(set.finish())
}

/// The VPS of an H.265 stream with another rate and level.
pub(super) fn change_vps(nal: &[u8], labels: &Labels) -> Result<Vec<u8>, Error> {
    let mut set = Rewriter::new(nal, parse_vps(nal, true)?.1);
    if let Some(level) = labels.level {
        let place = set.place("general_level_idc")?;
        set.copy_to(place);
        set.out.put(level * 3, 8);
        set.at = place + 8;
    }
    if labels.tick_rate.is_some() || labels.picture_ticks.is_some() {
        set.copy_to(set.place("vps_timing_info_present_flag")?);
        set.timing("vps", labels)?;
    }
    Ok(set.finish())
}

impl Rewriter {
    /// The timing of H.265, which has the same elements in both sets, but for how they are
    /// named and what follows. It starts where this one is.
    fn timing(&mut self, of: &str, labels: &Labels) -> Result<(), Error> {
        let name = |rest: &str| format!("{of}_{rest}");
        let flag = name("timing_info_present_flag");
        let is_there = self.value(&flag) == Some(1);
        let end = if is_there {
            let next = if of == "vps" { "num_hrd_parameters" } else { "hrd_parameters_present_flag" };
            self.place(&name(next))?
        } else {
            self.at + usize::from(self.position(&flag).is_some())
        };
        let old = self.value(&name("time_scale")).zip(self.value(&name("num_units_in_tick")));
        let picture_ticks = match labels.picture_ticks {
            Some(ticks) => Some(ticks),
            None => self
                .value(&name("poc_proportional_to_timing_flag"))
                .filter(|&is_so| is_so == 1)
                .and(self.value(&name("num_ticks_poc_diff_one_minus1")))
                .map(|ticks| ticks + 1),
        };
        let Some(ticks) = labels.tick_rate.or(old) else {
            // Without a rate there is nothing that a picture could last.
            if self.position(&flag).is_some() {
                self.copy_to(end);
            } else {
                self.out.put(0, 1);
            }
            return Ok(());
        };
        self.out.put(1, 1);
        put_ticks(&mut self.out, ticks);
        self.out.put(u32::from(picture_ticks.is_some()), 1);
        if let Some(ticks) = picture_ticks {
            self.out.ue(ticks.saturating_sub(1));
        }
        if !is_there {
            // No parameters of a buffer: a number in one set, a flag in the other.
            self.out.put(u32::from(of == "vps"), 1);
        }
        self.at = end;
        Ok(())
    }
}
