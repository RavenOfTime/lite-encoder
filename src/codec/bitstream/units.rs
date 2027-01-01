//! The NAL units of H.264 and H.265 pictures, in either of the two forms in which
//! files hold them, and the records with parameter sets that MP4 and Matroska have.

use crate::codec::h264::{annexb, avcc};
use crate::codec::h265::hvcc;
use crate::media::{Codec, Track};
use crate::Error;

/// The types of the NAL units that matter here, tables 7-1 of both standards.
pub(super) struct Types {
    /// VPS, SPS and PPS; H.264 has no VPS.
    pub video: Option<u8>,
    pub sequence: u8,
    pub picture: u8,
    pub delimiter: u8,
    pub filler: u8,
    /// Supplemental information in front of a picture, and behind it.
    pub messages: [u8; 2],
}

const H264: Types =
    Types { video: None, sequence: 7, picture: 8, delimiter: 9, filler: 12, messages: [6, 6] };

const H265: Types = Types {
    video: Some(32),
    sequence: 33,
    picture: 34,
    delimiter: 35,
    filler: 38,
    messages: [39, 40],
};

impl Types {
    pub fn of(codec: Codec) -> &'static Types {
        if codec == Codec::H265 {
            &H265
        } else {
            &H264
        }
    }

    /// Whether it is the header of all that follows.
    pub fn is_parameter_set(&self, kind: u8) -> bool {
        kind == self.sequence || kind == self.picture || Some(kind) == self.video
    }
}

/// The type of a NAL unit.
pub(super) fn kind(codec: Codec, unit: &[u8]) -> Option<u8> {
    let first = *unit.first()?;
    Some(if codec == Codec::H265 { first >> 1 & 0x3f } else { first & 0x1f })
}

/// How the NAL units of a track are told apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Form {
    /// Each is behind its length, of so many bytes.
    Lengths(usize),
    /// Each is behind a start code, as in annex B.
    StartCodes,
}

impl Form {
    pub fn of(track: &Track) -> Result<Form, Error> {
        let setup = &track.extra_data;
        Ok(match track.codec {
            Codec::H264 if avcc::is_avcc_record(setup) => Form::Lengths(avcc::nal_length_size(setup)?),
            Codec::H265 if hvcc::is_record(setup) => Form::Lengths(hvcc::nal_length_size(setup)?),
            _ => Form::StartCodes,
        })
    }

    pub fn split(self, data: &[u8]) -> Result<Vec<&[u8]>, Error> {
        let size = match self {
            Form::StartCodes => return Ok(annexb::nal_units(data).collect()),
            Form::Lengths(size) => size,
        };
        let (mut units, mut rest) = (Vec::new(), data);
        while !rest.is_empty() {
            let (unit, after) = counted(rest, size)?;
            units.push(unit);
            rest = after;
        }
        Ok(units)
    }

    pub fn join<T: AsRef<[u8]>>(self, codec: Codec, units: &[T]) -> Vec<u8> {
        let types = Types::of(codec);
        let mut out = Vec::with_capacity(units.iter().map(|unit| unit.as_ref().len() + 4).sum());
        for (number, unit) in units.iter().enumerate() {
            let unit = unit.as_ref();
            match self {
                Form::Lengths(size) => {
                    out.extend_from_slice(&(unit.len() as u32).to_be_bytes()[4 - size..]);
                }
                // The longer code is for where a picture or a parameter set starts (B.1.2).
                Form::StartCodes => {
                    let is_long = number == 0
                        || kind(codec, unit).is_some_and(|kind| types.is_parameter_set(kind));
                    out.extend_from_slice(if is_long { &[0, 0, 0, 1] } else { &[0, 0, 1] });
                }
            }
            out.extend_from_slice(unit);
        }
        out
    }
}

/// What a length of `size` bytes counts, and what is behind that.
fn counted(data: &[u8], size: usize) -> Result<(&[u8], &[u8]), Error> {
    let ends = || Error::Demux("a NAL unit is longer than what holds it".into());
    let (length, rest) = data.split_at_checked(size).ok_or_else(ends)?;
    let length = length.iter().fold(0, |sum, &byte| sum << 8 | usize::from(byte));
    rest.split_at_checked(length).ok_or_else(ends)
}

/// Change the parameter sets in a track's setup data, whichever form that has.
/// `change` gives the new NAL unit.
pub(super) fn change_setup(
    codec: Codec,
    setup: &[u8],
    form: Form,
    mut change: impl FnMut(&[u8]) -> Result<Vec<u8>, Error>,
) -> Result<Vec<u8>, Error> {
    if form == Form::StartCodes {
        let units: Result<Vec<Vec<u8>>, Error> =
            annexb::nal_units(setup).map(&mut change).collect();
        return Ok(form.join(codec, &units?));
    }
    let short = || Error::Demux("the parameter sets of the track are cut off".into());
    // Both records have a head, and then lists of units that say how long they are.
    let head = if codec == Codec::H265 { 22 } else { 5 };
    let (start, mut rest) = setup.split_at_checked(head).ok_or_else(short)?;
    let mut out = start.to_vec();
    let lists = if codec == Codec::H265 { usize::from(*rest.first().ok_or_else(short)?) } else { 2 };
    if codec == Codec::H265 {
        out.push(rest[0]);
        rest = &rest[1..];
    }
    for _ in 0..lists {
        let (count, name) = match codec {
            Codec::H265 => {
                let (name, after) = rest.split_at_checked(3).ok_or_else(short)?;
                rest = after;
                (usize::from(u16::from_be_bytes([name[1], name[2]])), name)
            }
            // There are three reserved bits in front of the number of SPS.
            _ => {
                let (name, after) = rest.split_at_checked(1).ok_or_else(short)?;
                rest = after;
                let is_first = out.len() == head;
                (usize::from(if is_first { name[0] & 0x1f } else { name[0] }), name)
            }
        };
        out.extend_from_slice(name);
        for _ in 0..count {
            let (unit, after) = counted(rest, 2)?;
            rest = after;
            let unit = change(unit)?;
            // The head of `avcC` repeats the profile and the level.
            if codec == Codec::H264 && kind(codec, &unit) == Some(H264.sequence) && unit.len() > 3 {
                out[1..4].copy_from_slice(&unit[1..4]);
            }
            let length = u16::try_from(unit.len())
                .map_err(|_| Error::Mux("a parameter set is too long for its record".into()))?;
            out.extend_from_slice(&length.to_be_bytes());
            out.extend_from_slice(&unit);
        }
    }
    out.extend_from_slice(rest);
    Ok(out)
}

/// The parameter sets of a track's setup data.
pub(super) fn parameter_sets(codec: Codec, setup: &[u8], form: Form) -> Result<Vec<Vec<u8>>, Error> {
    let mut sets = Vec::new();
    change_setup(codec, setup, form, |unit| {
        if kind(codec, unit).is_some_and(|kind| Types::of(codec).is_parameter_set(kind)) {
            sets.push(unit.to_vec());
        }
        Ok(unit.to_vec())
    })?;
    Ok(sets)
}
