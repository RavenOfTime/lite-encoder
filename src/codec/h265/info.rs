//! What an H.265 stream's first SPS says: size, colour, pixel shape,
//! frame rate, profile and pixel format.
//!
//! Works from `extra_data` in either form: an `hvcC` record or Annex B
//! parameter sets. With no readable SPS this returns `None`, leaving the
//! probe line in its old `hevc, WxH` form.

use super::annexb::nal_units;
use super::decoder::unit::{check_pps, check_sps};
use super::hvcc;
use super::nal::NalHeader;
use super::params::{parse_sps, parse_vps, sps_vps_id, ParameterSets, Sps};
use super::bits::Bits;
use super::decoder::reference::Chroma;
use crate::codec::h264::format::{self as formats, SampleFormat};
use crate::media::{Colour, PixelAspect};
use crate::Error;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Info {
    pub width: u32,
    pub height: u32,
    pub colour: Colour,
    pub pixel_aspect: Option<PixelAspect>,
    pub profile: String,
    /// The usual name, as `yuv422p10le`, see [`SampleFormat::name`].
    pub pixel_format: String,
    /// Whether the planes are green, blue and red.
    pub rgb: bool,
    pub frame_rate: Option<u32>,
    pub log2_max_pic_order_cnt_lsb_minus4: u8,
}

fn sps_colour(sps: &Sps) -> Option<Colour> {
    if sps.vui_parameters_present_flag == 0
        || sps.vui.video_signal_type_present_flag == 0
    {
        return None;
    }
    let full_range = Some(sps.vui.video_full_range_flag != 0);
    if sps.vui.colour_description_present_flag != 0 {
        Some(Colour {
            primaries: sps.vui.colour_primaries,
            transfer: sps.vui.transfer_characteristics,
            matrix: sps.vui.matrix_coefficients,
            full_range,
        })
    } else {
        Some(Colour {
            full_range,
            ..Colour::default()
        })
    }
}

fn sps_pixel_aspect(sps: &Sps) -> Option<PixelAspect> {
    if sps.vui_parameters_present_flag == 0
        || sps.vui.aspect_ratio_info_present_flag == 0
    {
        return None;
    }
    match sps.vui.aspect_ratio_idc {
        1 => PixelAspect::new(1, 1),
        2 => PixelAspect::new(12, 11),
        3 => PixelAspect::new(10, 11),
        4 => PixelAspect::new(16, 11),
        5 => PixelAspect::new(40, 33),
        6 => PixelAspect::new(24, 11),
        7 => PixelAspect::new(20, 11),
        8 => PixelAspect::new(32, 11),
        9 => PixelAspect::new(80, 33),
        10 => PixelAspect::new(18, 11),
        11 => PixelAspect::new(15, 11),
        12 => PixelAspect::new(64, 33),
        13 => PixelAspect::new(160, 99),
        14 => PixelAspect::new(4, 3),
        15 => PixelAspect::new(3, 2),
        16 => PixelAspect::new(2, 1),
        255 => PixelAspect::new(
            u64::from(sps.vui.sar_width),
            u64::from(sps.vui.sar_height),
        ),
        _ => None,
    }
}

fn timing_rate(num_units_in_tick: u32, time_scale: u32) -> Option<u32> {
    if num_units_in_tick == 0 || time_scale == 0 {
        return None;
    }
    let fps = f64::from(time_scale) / f64::from(num_units_in_tick);
    let rounded = fps.round();
    if rounded >= 1.0 && rounded <= f64::from(u32::MAX) {
        Some(rounded as u32)
    } else {
        None
    }
}

/// `(time_scale, num_units_in_tick)` when it makes a usable frame rate.
fn usable_timing(num_units_in_tick: u32, time_scale: u32) -> Option<(u32, u32)> {
    timing_rate(num_units_in_tick, time_scale).map(|_| (time_scale, num_units_in_tick))
}

fn sps_timing(sps: &Sps) -> Option<(u32, u32)> {
    if sps.vui_parameters_present_flag == 0 || sps.vui.vui_timing_info_present_flag == 0 {
        return None;
    }
    usable_timing(sps.vui.vui_num_units_in_tick, sps.vui.vui_time_scale)
}

fn sps_frame_rate(sps: &Sps) -> Option<u32> {
    sps_timing(sps).and_then(|(time_scale, units)| timing_rate(units, time_scale))
}

fn resolved_profile_idc(sps: &Sps) -> u8 {
    let ptl = &sps.profile_tier_level;
    if ptl.general_profile_idc != 0 {
        return ptl.general_profile_idc;
    }
    for j in 1..32 {
        if ptl.general_profile_compatibility_flag[j] != 0 {
            return j as u8;
        }
    }
    0
}

fn profile_name(idc: u8) -> String {
    match idc {
        1 => "Main".into(),
        2 => "Main 10".into(),
        3 => "Main Still Picture".into(),
        4 => "Rext".into(),
        6 => "Multiview Main".into(),
        9 => "Scc".into(),
        other => format!("Profile {other}"),
    }
}

/// Whether the planes of a picture are green, blue and red (table E.5).
pub fn is_rgb(sps: &Sps) -> bool {
    sps.chroma_array_type() == 3 && sps_colour(sps).is_some_and(|colour| colour.matrix == 0)
}

/// What the samples of the pictures are. H.265 and H.264 have the same formats,
/// so they have the same description and the same names.
fn format_of(sps: &Sps) -> SampleFormat {
    let chroma = Chroma::of_type(sps.chroma_format_idc);
    let mut depths = sps.bit_depths();
    if chroma.planes == 1 {
        // Chroma that is not there has a depth too.
        depths[1] = depths[0];
    }
    sample_format(chroma, depths, is_rgb(sps))
}

/// The same from what the decoder knows of a picture.
pub(crate) fn sample_format(chroma: Chroma, depths: [u32; 2], rgb: bool) -> SampleFormat {
    SampleFormat {
        chroma: match chroma {
            _ if chroma.planes == 1 => formats::Chroma::Absent,
            Chroma::QUARTER => formats::Chroma::Quarter,
            _ if chroma.is_half() => formats::Chroma::Half,
            _ => formats::Chroma::Full,
        },
        depths: depths.map(|bits| bits as u8),
        rgb,
        ..SampleFormat::COMMON
    }
}

fn info_from_sps(sps: &Sps) -> Info {
    let (width, height) = sps.cropped_size();
    Info {
        width,
        height,
        colour: sps_colour(sps).unwrap_or_default(),
        pixel_aspect: sps_pixel_aspect(sps),
        profile: profile_name(resolved_profile_idc(sps)),
        pixel_format: format_of(sps).name(),
        rgb: is_rgb(sps),
        frame_rate: sps_frame_rate(sps),
        log2_max_pic_order_cnt_lsb_minus4: sps.log2_max_pic_order_cnt_lsb_minus4,
    }
}

/// Whether `nal` is a layer-0 VPS, SPS or PPS.
fn is_parameter_set(nal: &[u8]) -> Option<u8> {
    let header = NalHeader::parse(nal)?;
    if header.nuh_layer_id != 0 {
        return None;
    }
    match header.nal_unit_type {
        32..=34 => Some(header.nal_unit_type),
        _ => None,
    }
}

/// The parameter set NAL units an `extra_data` in either form holds, in
/// stream order.
fn parameter_sets_in(extra_data: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    if hvcc::is_record(extra_data) {
        if let Ok(record) = hvcc::parse_record(extra_data) {
            for array in record.arrays {
                for nal in array.nals {
                    if is_parameter_set(&nal).is_some() {
                        out.push(nal);
                    }
                }
            }
        }
    } else {
        for nal in nal_units(extra_data) {
            if is_parameter_set(nal).is_some() {
                out.push(nal.to_vec());
            }
        }
    }
    out
}

struct Scanned {
    first_sps: Option<Info>,
    colour: Option<Colour>,
    pixel_aspect: Option<PixelAspect>,
    timing: Option<(u32, u32)>,
}

impl Scanned {
    fn frame_rate(&self) -> Option<u32> {
        let (time_scale, units) = self.timing?;
        timing_rate(units, time_scale)
    }
}

fn record_sps(sps: &Sps, scanned: &mut Scanned) {
    if scanned.first_sps.is_none() {
        scanned.first_sps = Some(info_from_sps(sps));
    }
    if scanned.colour.is_none() {
        if let Some(colour) = sps_colour(sps) {
            scanned.colour = Some(colour);
        }
    }
    if scanned.pixel_aspect.is_none() {
        if let Some(aspect) = sps_pixel_aspect(sps) {
            scanned.pixel_aspect = Some(aspect);
        }
    }
    if scanned.timing.is_none() {
        scanned.timing = sps_timing(sps);
    }
}

fn scan(extra_data: &[u8]) -> Scanned {
    let mut scanned = Scanned {
        first_sps: None,
        colour: None,
        pixel_aspect: None,
        timing: None,
    };
    let mut sets = ParameterSets::new();
    let mut vps_timing: Option<(u32, u32)> = None;
    let mut pending_sps: Vec<Vec<u8>> = Vec::new();
    for nal in parameter_sets_in(extra_data) {
        let Some(kind) = is_parameter_set(&nal) else {
            continue;
        };
        match kind {
            32 => {
                if let Ok((vps, _)) = parse_vps(&nal, false) {
                    if vps_timing.is_none()
                        && vps.vps_timing_info_present_flag != 0
                    {
                        vps_timing = usable_timing(
                            vps.vps_num_units_in_tick,
                            vps.vps_time_scale,
                        );
                    }
                    let id = usize::from(vps.vps_video_parameter_set_id);
                    if id < sets.vps.len() {
                        sets.vps[id] = Some(vps);
                    }
                    let mut i = 0;
                    while i < pending_sps.len() {
                        let pending_id = match sps_vps_id(&pending_sps[i]) {
                            Ok(id) => id,
                            Err(_) => {
                                i += 1;
                                continue;
                            }
                        };
                        if pending_id == id as u8 {
                            let pending = pending_sps.remove(i);
                            let vps = sets
                                .vps
                                .get(id)
                                .and_then(|v| v.as_ref());
                            if let Ok((sps, _)) = parse_sps(&pending, vps, false) {
                                record_sps(&sps, &mut scanned);
                                let sps_id = usize::from(sps.sps_seq_parameter_set_id);
                                if sps_id < sets.sps.len() {
                                    sets.sps[sps_id] = Some(sps);
                                }
                            }
                        } else {
                            i += 1;
                        }
                    }
                }
            }
            33 => {
                let mut bits = Bits::new(&nal, false);
                let Ok(()) = super::params::parse_nal_header(&mut bits, Some(33)).map(|_| ())
                else {
                    continue;
                };
                let Ok(vps_id) = bits.u_subs(4, "sps_video_parameter_set_id", &[]) else {
                    continue;
                };
                let vps = sets
                    .vps
                    .get(vps_id as usize)
                    .and_then(|v| v.as_ref());
                if vps.is_none() {
                    pending_sps.push(nal);
                    continue;
                }
                let Ok((sps, _)) = parse_sps(&nal, vps, false) else {
                    continue;
                };
                record_sps(&sps, &mut scanned);
                let id = usize::from(sps.sps_seq_parameter_set_id);
                if id < sets.sps.len() {
                    sets.sps[id] = Some(sps);
                }
            }
            34 => {
                // PPS does not affect the SPS info; zero is left as set.
            }
            _ => {}
        }
    }
    if scanned.timing.is_none() {
        scanned.timing = vps_timing;
    }
    let frame_rate = scanned.frame_rate();
    if let Some(info) = &mut scanned.first_sps {
        if let Some(colour) = scanned.colour {
            info.colour = colour;
        }
        if scanned.pixel_aspect.is_some() {
            info.pixel_aspect = scanned.pixel_aspect;
        }
        info.frame_rate = frame_rate;
    }
    scanned
}

/// Info from `extra_data` in either form; `None` when there is no readable
/// SPS.
pub fn from_extra_data(extra_data: &[u8]) -> Option<Info> {
    scan(extra_data).first_sps
}

/// Whether the decoder can decode the pictures these parameter sets
/// describe, going by the first SPS and the first PPS. The error names what
/// it cannot decode. Sets that cannot be read pass: decoding reports them.
pub fn check_decodable(extra_data: &[u8]) -> Result<(), Error> {
    let mut sets = ParameterSets::new();
    let (mut sps_checked, mut pps_checked) = (false, false);
    for nal in parameter_sets_in(extra_data) {
        let _ = sets.parse_nal(&nal);
        if !sps_checked {
            if let Some(sps) = sets.sps.iter().flatten().next() {
                check_sps(sps)?;
                sps_checked = true;
            }
        }
        if !pps_checked {
            if let Some(pps) = sets.pps.iter().flatten().next() {
                check_pps(pps)?;
                pps_checked = true;
            }
        }
    }
    Ok(())
}

/// Frames per second as `(time_scale, num_units_in_tick)`, from the first SPS
/// VUI timing or else the VPS timing.
pub fn frame_timing_from_extra_data(extra_data: &[u8]) -> Option<(u32, u32)> {
    scan(extra_data).timing
}

/// Colour from the first SPS whose VUI holds it, or the default.
pub fn colour_from_extra_data(extra_data: &[u8]) -> Colour {
    scan(extra_data).colour.unwrap_or_default()
}

/// Pixel shape from the first SPS whose VUI states one.
pub fn pixel_aspect_from_extra_data(extra_data: &[u8]) -> Option<PixelAspect> {
    scan(extra_data).pixel_aspect
}

/// Frame rate from the first SPS VUI timing or else the VPS timing.
pub fn stream_frame_rate(stream: &[u8]) -> Option<u32> {
    scan(stream).frame_rate()
}
