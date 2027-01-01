//! What a track only says in its samples.
//!
//! An `avc3` or `hev1` sample entry may leave its `avcC` or `hvcC` record
//! without any. The rest of this crate finds them only in `extra_data`, so
//! the ones in the first key frame are copied into the record. When there are
//! none there either, the record stays as it is, and the code that needs the
//! sets reports the fault.
//!
//! MP3, MP2, AC-3 and E-AC-3 have no setup data at all: every packet starts
//! with a header that says what it is.

use h264_reader::nal::sps::{ChromaFormat, SeqParameterSet};
use h264_reader::nal::RefNal;

use crate::audio::hear_aac;
use crate::codec::ac3::PacketInfo;
use crate::codec::dts;
use crate::codec::h265::hvcc;
use crate::codec::mp3::{FrameHeader, Layer};
use crate::media::{Codec, TrackKind};
use crate::Error;

use super::{
    avcc_colour, avcc_pixel_aspect, hvcc_colour, hvcc_pixel_aspect, video_display, video_entry,
    Source, TrackReader,
};

const SPS: u8 = 7;
const PPS: u8 = 8;

/// Fill in `extra_data` from the first key frame when the sample entry holds
/// an H.264 or H.265 record without an SPS.
/// `moov` is the box that `reader` was read from.
pub(super) fn complete_extra_data(
    moov: &[u8],
    source: &Source,
    reader: &mut TrackReader,
) -> Result<(), Error> {
    let record = &reader.track.extra_data;
    let is_empty = match reader.track.codec {
        Codec::H264 => record.len() >= 6 && record[0] == 1 && record[5] & 0x1f == 0,
        Codec::H265 => {
            hvcc::parse_record(record).is_ok_and(|parsed| {
                let has_sps = |array: &hvcc::Array| {
                    array.nal_unit_type == 33 && !array.nals.is_empty()
                };
                !parsed.arrays.iter().any(has_sps)
            })
        }
        _ => false,
    };
    // A track without a key frame can't be decoded, only looked at.
    let first_key = reader.samples.iter().position(|sample| sample.keyframe);
    let Some(index) = first_key.filter(|_| is_empty) else {
        return Ok(());
    };
    let sample = &reader.samples[index].bytes(source, index)?;
    let is_h264 = reader.track.codec == Codec::H264;
    let complete = if is_h264 {
        complete_avcc(record, sample)
    } else {
        complete_hvcc(record, sample)
    };
    let Some(complete) = complete else {
        return Ok(());
    };
    let (colour, aspect) = if is_h264 {
        (avcc_colour(&complete), avcc_pixel_aspect(&complete))
    } else {
        (hvcc_colour(&complete), hvcc_pixel_aspect(&complete))
    };

    // The colour and pixel shape that the container leaves open come from
    // the SPS, which only now is there to ask.
    let (entry_body, entry_end) = reader.entry;
    let (.., children) = video_entry(moov, entry_body, "video")?;
    if let TrackKind::Video { display, .. } = &mut reader.track.kind {
        let rotation = display.rotation;
        *display = video_display(moov, children, entry_end, colour, aspect);
        display.rotation = rotation;
    }
    reader.track.extra_data = complete;
    Ok(())
}

/// Take the layer, sample rate and channels of an MP3 or MP2 track from its
/// first packet. The sample entry says nothing about the first, and is often
/// wrong about the others. Without a header there it has to do, and the
/// decoder reports the fault.
pub(super) fn read_mpeg_audio_header(
    source: &Source,
    reader: &mut TrackReader,
) -> Result<(), Error> {
    if reader.track.codec != Codec::Mp3 {
        return Ok(());
    }
    let Some(first) = reader.samples.first() else {
        return Ok(());
    };
    if let Some(header) = FrameHeader::parse(&first.bytes(source, 0)?) {
        if header.layer != Layer::III {
            reader.track.codec = Codec::Mp2;
        }
        reader.track.kind = TrackKind::Audio {
            sample_rate: header.sample_rate,
            channels: header.channels,
        };
    }
    Ok(())
}

/// The same for AAC, whose packets may have more in them than the sample entry says.
pub(super) fn read_aac_packet(source: &Source, reader: &mut TrackReader) -> Result<(), Error> {
    if let (Codec::Aac, Some(first)) = (reader.track.codec, reader.samples.first()) {
        hear_aac(&mut reader.track, &first.bytes(source, 0)?);
    }
    Ok(())
}

/// Take the sample rate and channels of an AC-3 or E-AC-3 track from its first
/// packet: the sample entry always says that there are two channels.
pub(super) fn read_ac3_header(source: &Source, reader: &mut TrackReader) -> Result<(), Error> {
    if !matches!(reader.track.codec, Codec::Ac3 | Codec::Eac3) {
        return Ok(());
    }
    let Some(first) = reader.samples.first() else {
        return Ok(());
    };
    if let Some(info) = PacketInfo::read(&first.bytes(source, 0)?) {
        reader.track.kind = TrackKind::Audio {
            sample_rate: info.sample_rate,
            channels: info.channels(),
        };
    }
    Ok(())
}

/// The same for DTS, of which the sample entry may only describe the core.
pub(super) fn read_dts_header(source: &Source, reader: &mut TrackReader) -> Result<(), Error> {
    if reader.track.codec != Codec::DTS {
        return Ok(());
    }
    let Some(first) = reader.samples.first() else {
        return Ok(());
    };
    if let Some(info) = dts::PacketInfo::read(&first.bytes(source, 0)?) {
        reader.track.kind = TrackKind::Audio {
            sample_rate: info.sample_rate,
            channels: info.channels(),
        };
    }
    Ok(())
}

/// The NAL units of a sample, each behind a length of `length_size` bytes.
/// Stops at the first length that doesn't fit.
fn length_prefixed_nals(sample: &[u8], length_size: usize) -> impl Iterator<Item = &[u8]> {
    let mut rest = sample;
    std::iter::from_fn(move || {
        let (length, tail) = rest.split_at_checked(length_size)?;
        let length = length
            .iter()
            .fold(0usize, |all, &byte| all << 8 | usize::from(byte));
        let (nal, tail) = tail.split_at_checked(length)?;
        rest = tail;
        Some(nal)
    })
}

/// An `avcC` record with the length size of `record` and the parameter sets
/// in `sample` (ISO/IEC 14496-15, section 5.3.3.1). `None` when the sample
/// lacks an SPS or a PPS, or has more than a record can hold.
fn complete_avcc(record: &[u8], sample: &[u8]) -> Option<Vec<u8>> {
    let length_size = usize::from(record[4] & 3) + 1;
    let sets_of = |kind: u8| {
        let mut sets: Vec<&[u8]> = Vec::new();
        for nal in length_prefixed_nals(sample, length_size) {
            if nal.first().is_some_and(|byte| byte & 0x1f == kind) && !sets.contains(&nal) {
                sets.push(nal);
            }
        }
        sets
    };
    let (sps, pps) = (sets_of(SPS), sets_of(PPS));
    let first = sps.first().filter(|sps| sps.len() >= 4)?;
    let too_long = |set: &&[u8]| set.len() > 0xffff;
    if pps.is_empty()
        || sps.len() > 31
        || pps.len() > 255
        || sps.iter().any(too_long)
        || pps.iter().any(too_long)
    {
        return None;
    }

    let mut out = vec![1, first[1], first[2], first[3]];
    out.push(0xfc | record[4] & 3);
    out.push(0xe0 | sps.len() as u8);
    for set in &sps {
        out.extend_from_slice(&(set.len() as u16).to_be_bytes());
        out.extend_from_slice(set);
    }
    out.push(pps.len() as u8);
    for set in &pps {
        out.extend_from_slice(&(set.len() as u16).to_be_bytes());
        out.extend_from_slice(set);
    }
    // The High profiles also state the chroma format and the bit depths.
    if matches!(first[1], 100 | 110 | 122 | 144) {
        let nal = RefNal::new(first, &[], true);
        if let Ok(sps) = SeqParameterSet::from_bits(h264_reader::nal::Nal::rbsp_bits(&nal)) {
            let info = &sps.chroma_info;
            let chroma = match info.chroma_format {
                ChromaFormat::Monochrome => 0,
                ChromaFormat::YUV420 => 1,
                ChromaFormat::YUV422 => 2,
                _ => 3,
            };
            out.push(0xfc | chroma);
            out.push(0xf8 | info.bit_depth_luma_minus8 & 7);
            out.push(0xf8 | info.bit_depth_chroma_minus8 & 7);
            out.push(0); // no SPS extensions
        }
    }
    Some(out)
}

/// An `hvcC` record with the length size of `record` and the parameter sets
/// in `sample`. `None` when the sample has no usable ones.
fn complete_hvcc(record: &[u8], sample: &[u8]) -> Option<Vec<u8>> {
    let length_size = hvcc::nal_length_size(record).ok()?;
    let mut sets = Vec::new();
    for nal in length_prefixed_nals(sample, length_size) {
        if nal.first().is_some_and(|byte| matches!(byte >> 1 & 0x3f, 32..=34)) {
            sets.extend_from_slice(&[0, 0, 0, 1]);
            sets.extend_from_slice(nal);
        }
    }
    let mut out = hvcc::parameter_set_record(&sets).ok()?;
    // `lengthSizeMinusOne` shares its byte with other fields.
    let byte = out.get_mut(21)?;
    *byte = *byte & !3 | record[21] & 3;
    Some(out)
}
