//! Changes to coded pictures that need no decoding: other labels in the parameter sets
//! of H.264 and H.265, and NAL units that are added or left out.
//!
//! [`Filter::parse`] takes what ffmpeg's `-bsf:v` takes for `h264_metadata`,
//! `hevc_metadata`, `filter_units` and `dump_extra`.

mod parameters;
mod units;

#[cfg(test)]
mod tests;

use bytes::Bytes;

use crate::codec::encode_common::bits::{append_escaped, BitWriter, Sink};
use crate::codec::h264::annexb;
use crate::codec::h265::bits::Bits;
use crate::media::{Codec, Colour, Packet, PixelAspect, Track, TrackKind};
use crate::Error;
use units::{change_setup, kind, parameter_sets, Form, Types};

/// `user_data_unregistered` and `filler_payload`, clause D.1.1 of H.264 and D.2.1 of H.265.
const USER_DATA: u32 = 5;
const FILLER: u32 = 3;

/// What the parameter sets are to say. Whatever isn't given stays as it is.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct Labels {
    /// The shape of a pixel; a 0 is for one that isn't known.
    aspect: Option<(u32, u32)>,
    /// Whether the edges may be cut off by the display.
    overscan: Option<bool>,
    format: Option<u32>,
    full_range: Option<bool>,
    primaries: Option<u8>,
    transfer: Option<u8>,
    matrix: Option<u8>,
    chroma_place: Option<u32>,
    /// Ticks in a time, as a fraction. H.264 has two of them in a frame.
    tick_rate: Option<(u32, u32)>,
    is_fixed: Option<bool>,
    /// How many ticks H.265 pictures are apart.
    picture_ticks: Option<u32>,
    /// Samples left out at the left, the right, the top and the bottom.
    crop: [Option<u32>; 4],
    /// Ten times the level.
    level: Option<u32>,
    has_no_constraints: bool,
}

impl Labels {
    fn changes_vui(&self) -> bool {
        let without = Labels {
            crop: [None; 4],
            level: None,
            has_no_constraints: false,
            ..self.clone()
        };
        without != Labels::default()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Change {
    Labels {
        codec: Codec,
        labels: Labels,
        /// Whether each picture gets a delimiter in front of it, or loses its own.
        delimiters: Option<bool>,
        has_no_filler: bool,
        /// A message in front of the first picture, and of each one with an SPS.
        message: Option<Vec<u8>>,
    },
    /// Only NAL units whose type is on the list, or only those that aren't.
    Units { types: Vec<u8>, keeps: bool },
    /// The parameter sets in front of each key picture, or of each at all.
    Repeat { always: bool },
}

/// One change to the packets of a track; it works on any number of tracks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Filter {
    name: &'static str,
    change: Change,
    /// The tracks that a packet has come for.
    started: Vec<u32>,
}

impl Filter {
    /// `text` is the name and its options, such as `h264_metadata=level=4.1:crop_top=8`.
    /// `None` is for a name that isn't known.
    pub fn parse(text: &str) -> Option<Result<Filter, String>> {
        let (name, options) = text.split_once('=').unwrap_or((text, ""));
        let (name, change) = match name {
            "h264_metadata" => ("h264_metadata", labels(Codec::H264, options)),
            "hevc_metadata" => ("hevc_metadata", labels(Codec::H265, options)),
            "filter_units" => ("filter_units", listed(options)),
            "dump_extra" => ("dump_extra", repeated(options)),
            _ => return None,
        };
        let filter = change.map(|change| Filter { name, change, started: Vec::new() });
        Some(filter.map_err(|e| format!("`{name}`: {e}")))
    }

    pub fn name(&self) -> &'static str {
        self.name
    }

    /// Whether it can change a track of this codec.
    pub fn takes(&self, codec: Codec) -> bool {
        match &self.change {
            Change::Labels { codec: own, .. } => codec == *own,
            _ => matches!(codec, Codec::H264 | Codec::H265),
        }
    }

    /// Change what a track says about its packets, before the first of them.
    pub fn change_track(&self, track: &mut Track) -> Result<(), Error> {
        let Change::Labels { labels, .. } = &self.change else {
            return Ok(());
        };
        let form = Form::of(track)?;
        let old = size(track.codec, &track.extra_data, form)?;
        track.extra_data = self.change_setup(track, &track.extra_data)?;
        let new = size(track.codec, &track.extra_data, form)?;
        let TrackKind::Video { width, height, display } = &mut track.kind else {
            return Ok(());
        };
        // What the file says about the pictures has to go with what they say.
        if let (Some(old), Some(new)) = (old, new) {
            if (*width, *height) == old {
                (*width, *height) = new;
            }
        }
        if let Some((width, height)) = labels.aspect {
            let aspect = PixelAspect::new(u64::from(width), u64::from(height));
            display.pixel_aspect = aspect.unwrap_or(PixelAspect::SQUARE);
        }
        let colour = &mut display.colour;
        *colour = Colour {
            primaries: labels.primaries.unwrap_or(colour.primaries),
            transfer: labels.transfer.unwrap_or(colour.transfer),
            matrix: labels.matrix.unwrap_or(colour.matrix),
            full_range: labels.full_range.or(colour.full_range),
        };
        Ok(())
    }

    /// The setup data of a track after this.
    pub fn change_setup(&self, track: &Track, setup: &[u8]) -> Result<Vec<u8>, Error> {
        match &self.change {
            Change::Labels { labels, .. } if !setup.is_empty() => {
                let change = |unit: &[u8]| {
                    Ok(relabelled(track.codec, unit, labels)?.unwrap_or_else(|| unit.to_vec()))
                };
                change_setup(track.codec, setup, Form::of(track)?, change)
            }
            _ => Ok(setup.to_vec()),
        }
    }

    /// Change a packet of `track`. `None` is for one that nothing is left of.
    pub fn change_packet(&mut self, track: &Track, packet: Packet) -> Result<Option<Packet>, Error> {
        let (codec, form) = (track.codec, Form::of(track)?);
        let types = Types::of(codec);
        let is_first = !self.started.contains(&track.id.0);
        if is_first {
            self.started.push(track.id.0);
        }
        let old = form.split(&packet.data)?;
        let kind = |unit: &[u8]| kind(codec, unit);
        let mut new: Vec<Bytes> = Vec::with_capacity(old.len() + 2);
        let same = |unit: &[u8]| packet.data.slice_ref(unit);
        let mut has_changed = false;
        match &self.change {
            Change::Units { types, keeps } => {
                let is_kept = |unit: &&[u8]| kind(unit).is_some_and(|k| types.contains(&k)) == *keeps;
                new.extend(old.iter().copied().filter(is_kept).map(same));
                has_changed = new.len() != old.len();
            }
            Change::Repeat { always } => {
                let has_own = old.iter().any(|unit| kind(unit) == Some(types.sequence));
                if (*always || packet.keyframe) && !has_own {
                    let sets = parameter_sets(codec, &track.extra_data, form)?;
                    // A delimiter has to stay in front of everything else.
                    let start =
                        usize::from(old.first().is_some_and(|unit| kind(unit) == Some(types.delimiter)));
                    new.extend(old[..start].iter().copied().map(same));
                    new.extend(sets.into_iter().map(Bytes::from));
                    new.extend(old[start..].iter().copied().map(same));
                    has_changed = true;
                }
            }
            Change::Labels { labels, delimiters, has_no_filler, message, .. } => {
                let mut has_sets = false;
                for unit in &old {
                    let Some(kind) = kind(unit) else { continue };
                    if (kind == types.delimiter && delimiters.is_some())
                        || (kind == types.filler && *has_no_filler)
                    {
                        has_changed = true;
                        continue;
                    }
                    has_sets |= kind == types.sequence;
                    let mut other = relabelled(codec, unit, labels)?;
                    if *has_no_filler && types.messages.contains(&kind) {
                        match without_filler(codec, unit)? {
                            Some(rest) if rest.is_empty() => {
                                has_changed = true;
                                continue;
                            }
                            rest => other = rest,
                        }
                    }
                    has_changed |= other.is_some();
                    new.push(other.map_or_else(|| same(unit), Bytes::from));
                }
                if let Some(message) = message.as_ref().filter(|_| is_first || has_sets) {
                    // In front of the first slice, whose types are below those of all else.
                    let limit = if codec == Codec::H265 { 32 } else { 6 };
                    let at = new.iter().position(|unit| kind(unit).is_some_and(|kind| kind < limit));
                    new.insert(at.unwrap_or(new.len()), message_unit(codec, message).into());
                    has_changed = true;
                }
                if *delimiters == Some(true) {
                    new.insert(0, delimiter(codec, &old, packet.keyframe)?.into());
                    has_changed = true;
                }
            }
        }
        if !has_changed {
            return Ok(Some(packet));
        }
        if new.is_empty() {
            return Ok(None);
        }
        Ok(Some(Packet { data: form.join(codec, &new).into(), ..packet }))
    }
}

/// The size that the first SPS gives the pictures.
fn size(codec: Codec, setup: &[u8], form: Form) -> Result<Option<(u32, u32)>, Error> {
    if setup.is_empty() {
        return Ok(None);
    }
    let sets = parameter_sets(codec, setup, form)?;
    if codec == Codec::H265 {
        let sps = sets.iter().find(|unit| kind(codec, unit) == Some(Types::of(codec).sequence));
        return sps.map(|unit| parameters::size_h265(unit)).transpose();
    }
    Ok(annexb::sps_dimensions(&Form::StartCodes.join(codec, &sets)))
}

/// A parameter set with other labels, or `None` for any other NAL unit.
fn relabelled(codec: Codec, unit: &[u8], labels: &Labels) -> Result<Option<Vec<u8>>, Error> {
    if *labels == Labels::default() {
        return Ok(None);
    }
    let (types, kind) = (Types::of(codec), kind(codec, unit));
    if kind == Some(types.sequence) {
        let change = if codec == Codec::H265 { parameters::change_h265 } else { parameters::change_h264 };
        return change(unit, labels).map(Some);
    }
    if kind.is_some() && kind == types.video {
        return parameters::change_vps(unit, labels).map(Some);
    }
    Ok(None)
}

/// The header of a NAL unit of the lowest layer.
fn header(codec: Codec, kind: u8) -> Vec<u8> {
    if codec == Codec::H265 {
        vec![kind << 1, 1]
    } else {
        vec![kind]
    }
}

/// An access unit delimiter for a picture of these NAL units: it names the kinds of slices
/// that there may be.
fn delimiter(codec: Codec, units: &[&[u8]], is_key: bool) -> Result<Vec<u8>, Error> {
    let kinds = if codec == Codec::H265 {
        // 0 is for I alone, and 2 for all three.
        if is_key { 0 } else { 2 }
    } else {
        let mut kinds = 0;
        for unit in units.iter().filter(|unit| matches!(kind(codec, unit), Some(1 | 2 | 5))) {
            // A few bytes are enough for two numbers.
            let mut bits = Bits::new(&unit[..unit.len().min(16)], false);
            bits.u(8, "header")?;
            bits.ue("first_mb_in_slice")?;
            // Table 7-5 lists I, then P too, then B too, and so with SI and SP.
            kinds = kinds.max(match bits.ue("slice_type")? % 5 {
                2 => 0,
                0 => 1,
                1 => 2,
                _ => 7,
            });
        }
        kinds
    };
    let mut out = BitWriter::default();
    out.put(kinds, 3);
    let mut unit = header(codec, Types::of(codec).delimiter);
    unit.extend_from_slice(&out.finish());
    Ok(unit)
}

/// A NAL unit with one message of user data, of which the first 16 bytes say whose it is.
fn message_unit(codec: Codec, message: &[u8]) -> Vec<u8> {
    let mut payload = vec![USER_DATA as u8];
    payload.extend(std::iter::repeat_n(255, message.len() / 255));
    payload.push((message.len() % 255) as u8);
    payload.extend_from_slice(message);
    payload.push(0x80);
    let mut unit = header(codec, Types::of(codec).messages[0]);
    append_escaped(&mut unit, &payload);
    unit
}

/// A NAL unit of messages without those that are only there to take up space. `None` if
/// there is none of them, and nothing at all if there is no other.
fn without_filler(codec: Codec, unit: &[u8]) -> Result<Option<Vec<u8>>, Error> {
    let data = Bits::new(unit, false).into_rbsp();
    let start = header(codec, 0).len();
    let (mut at, mut kept) = (start, data[..start.min(data.len())].to_vec());
    let mut has_filler = false;
    // What is behind the last message is a stop bit and the zeros after it.
    let end = data.iter().rposition(|&byte| byte != 0).unwrap_or(0);
    while at < end {
        let from = at;
        let mut number = || {
            let mut sum = 0;
            loop {
                let byte = *data.get(at)?;
                at += 1;
                sum += u32::from(byte);
                if byte != 255 {
                    return Some(sum);
                }
            }
        };
        let (Some(kind), Some(length)) = (number(), number()) else {
            return Err(Error::Demux("a message in the video is cut off".into()));
        };
        at += length as usize;
        let message = data
            .get(from..at)
            .ok_or_else(|| Error::Demux("a message in the video is cut off".into()))?;
        if kind == FILLER {
            has_filler = true;
        } else {
            kept.extend_from_slice(message);
        }
    }
    if !has_filler {
        return Ok(None);
    }
    if kept.len() == start {
        return Ok(Some(Vec::new()));
    }
    kept.push(0x80);
    let mut out = Vec::with_capacity(kept.len() + 4);
    append_escaped(&mut out, &kept);
    Ok(Some(out))
}

/// The options behind the name, each a name and a value.
fn options(text: &str) -> impl Iterator<Item = Result<(&str, &str), String>> {
    let options = text.split(':').filter(|option| !option.is_empty());
    options.map(|option| option.split_once('=').ok_or_else(|| format!("`{option}` has no value")))
}

fn labels(codec: Codec, text: &str) -> Result<Change, String> {
    let mut labels = Labels::default();
    let (mut delimiters, mut has_no_filler, mut message) = (None, false, None);
    let is_h264 = codec == Codec::H264;
    for option in options(text) {
        let (name, value) = option?;
        let number = |most: u32| {
            let number = value.parse().ok().filter(|number| *number <= most);
            number.ok_or_else(|| format!("`{name}` is a number up to {most}, not `{value}`"))
        };
        let flag = || Ok::<_, String>(number(1)? == 1);
        let code = || Ok::<_, String>(number(255)? as u8);
        let fraction = || {
            let parts = value.split_once('/').unwrap_or((value, "1"));
            let terms = parts.0.parse().ok().zip(parts.1.parse().ok());
            terms.ok_or_else(|| format!("`{name}` is a fraction such as 4/3, not `{value}`"))
        };
        match name {
            "aud" => {
                delimiters = match value {
                    "pass" | "0" => None,
                    "insert" | "1" => Some(true),
                    "remove" | "2" => Some(false),
                    _ => return Err(format!("`aud` is pass, insert or remove, not `{value}`")),
                }
            }
            "sample_aspect_ratio" => {
                let aspect: (u32, u32) = fraction()?;
                // The two are written with 16 bits.
                if aspect.0 > 0xffff || aspect.1 > 0xffff {
                    return Err(format!("`{value}` has terms above 65535"));
                }
                let least = PixelAspect::new(u64::from(aspect.0), u64::from(aspect.1));
                labels.aspect = Some(least.map_or((0, 1), |least| (least.width(), least.height())));
            }
            "overscan_appropriate_flag" if is_h264 => labels.overscan = Some(flag()?),
            "video_format" => labels.format = Some(number(7)?),
            "video_full_range_flag" => labels.full_range = Some(flag()?),
            "colour_primaries" => labels.primaries = Some(code()?),
            "transfer_characteristics" => labels.transfer = Some(code()?),
            "matrix_coefficients" => labels.matrix = Some(code()?),
            "chroma_sample_loc_type" => labels.chroma_place = Some(number(5)?),
            "tick_rate" => {
                let rate: (u32, u32) = fraction()?;
                if rate.0 == 0 || rate.1 == 0 {
                    return Err(format!("`tick_rate` can't be `{value}`"));
                }
                labels.tick_rate = Some(rate);
            }
            "fixed_frame_rate_flag" if is_h264 => labels.is_fixed = Some(flag()?),
            "num_ticks_poc_diff_one" if !is_h264 => {
                labels.picture_ticks = Some(number(u32::MAX)?.max(1));
            }
            "zero_new_constraint_set_flags" if is_h264 => labels.has_no_constraints = flag()?,
            "crop_left" => labels.crop[0] = Some(number(0xffff)?),
            "crop_right" => labels.crop[1] = Some(number(0xffff)?),
            "crop_top" => labels.crop[2] = Some(number(0xffff)?),
            "crop_bottom" => labels.crop[3] = Some(number(0xffff)?),
            "level" => labels.level = Some(level(value, is_h264)?),
            "delete_filler" if is_h264 => has_no_filler = flag()?,
            "sei_user_data" if is_h264 => message = Some(user_data(value)?),
            _ => return Err(format!("there is no option `{name}`")),
        }
    }
    Ok(Change::Labels { codec, labels, delimiters, has_no_filler, message })
}

/// The levels that there are, ten times each: tables A-1 of H.264 and A.8 of H.265.
const LEVELS: [u32; 19] =
    [10, 11, 12, 13, 20, 21, 22, 30, 31, 32, 40, 41, 42, 50, 51, 52, 60, 61, 62];
const LEVELS_H265: [u32; 13] = [10, 20, 21, 30, 31, 40, 41, 50, 51, 52, 60, 61, 62];

/// Ten times a level: `4.1` and `41` are the same, and so are `4` and `40`.
fn level(text: &str, is_h264: bool) -> Result<u32, String> {
    let (whole, part) = text.split_once('.').unwrap_or((text, "0"));
    let level = whole.parse::<u32>().ok().zip(part.parse::<u32>().ok().filter(|part| *part < 10));
    let level = level.map(|(whole, part)| if whole < 10 { whole * 10 + part } else { whole });
    let known = if is_h264 { &LEVELS[..] } else { &LEVELS_H265 };
    level.filter(|level| known.contains(level)).ok_or_else(|| format!("there is no level `{text}`"))
}

/// 16 bytes in base 16, a plus, and a text.
fn user_data(text: &str) -> Result<Vec<u8>, String> {
    let wrong = || format!("`{text}` isn't a UUID, a `+` and a text");
    let (id, message) = text.split_once('+').ok_or_else(wrong)?;
    let digits: Option<Vec<u8>> =
        id.chars().filter(|&c| c != '-').map(|c| c.to_digit(16).map(|digit| digit as u8)).collect();
    let digits = digits.filter(|digits| digits.len() == 32).ok_or_else(wrong)?;
    let mut data: Vec<u8> = digits.chunks(2).map(|pair| pair[0] << 4 | pair[1]).collect();
    data.extend_from_slice(message.as_bytes());
    // As ffmpeg has it, for programs that read it as a C string.
    data.push(0);
    Ok(data)
}

fn listed(text: &str) -> Result<Change, String> {
    let mut change = Err("it needs `pass_types` or `remove_types`".to_owned());
    for option in options(text) {
        let (name, value) = option?;
        let keeps = match name {
            "pass_types" => true,
            "remove_types" => false,
            _ => return Err(format!("there is no option `{name}`")),
        };
        if change.is_ok() {
            return Err("`pass_types` and `remove_types` don't go together".into());
        }
        let mut types = Vec::new();
        for range in value.split('|') {
            let (first, last) = range.split_once('-').unwrap_or((range, range));
            let ends = first.parse::<u8>().ok().zip(last.parse::<u8>().ok());
            let (first, last) = ends
                .filter(|(first, last)| first <= last)
                .ok_or_else(|| format!("`{range}` isn't a type or a range of them"))?;
            types.extend(first..=last);
        }
        change = Ok(Change::Units { types, keeps });
    }
    change
}

fn repeated(text: &str) -> Result<Change, String> {
    let mut always = false;
    for option in text.split(':').filter(|option| !option.is_empty()) {
        always = match option.strip_prefix("freq=").unwrap_or(option) {
            "k" | "keyframe" => false,
            "e" | "all" => true,
            other => return Err(format!("`freq` is keyframe or all, not `{other}`")),
        };
    }
    Ok(Change::Repeat { always })
}
