//! Turning a track's packets into what a transport stream carries: pictures
//! as Annex B with all that is needed to start at a key picture, AAC as ADTS
//! frames, Opus behind control headers, and other sound as it is.

use std::borrow::Cow;

use crate::codec::ac3::PacketInfo;
use crate::codec::dts;
use crate::codec::h264::avcc;
use crate::codec::h265::hvcc;
use crate::codec::mp3::FrameHeader;
use crate::codec::mpeg4::stream as mpeg4;
use crate::codec::mpeg2::header::start;
use crate::codec::opus::OpusHead;
use crate::media::{Codec, Packet, Track, TrackKind};
use crate::mux::AdtsMuxer;
use crate::Error;

use super::nal::{self, nal_kind, push_nal, NalKind, ParameterSets};
use super::opus;
use super::timing::Unit;

/// Bytes in the ADTS header that this crate writes, which has no CRC.
const ADTS_HEADER: usize = 7;

/// How a picture's NAL units are told apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Framing {
    /// By start codes, as in a transport stream.
    AnnexB,
    /// By a length of this many bytes in front of each, as in MP4 and
    /// Matroska.
    Lengths(usize),
}

impl Framing {
    /// The framing that goes with a track's `extra_data`.
    pub(crate) fn of(track: &Track) -> Result<Framing, Error> {
        let record = &track.extra_data;
        Ok(match track.codec {
            Codec::H264 if avcc::is_avcc_record(record) => {
                Framing::Lengths(avcc::nal_length_size(record)?)
            }
            Codec::H265 if hvcc::is_record(record) => {
                Framing::Lengths(hvcc::nal_length_size(record)?)
            }
            _ => Framing::AnnexB,
        })
    }

    pub(crate) fn split(self, data: &[u8]) -> Result<Vec<&[u8]>, Error> {
        match self {
            Framing::AnnexB => Ok(nal::split_annexb(data)),
            Framing::Lengths(size) => nal::split_lengths(data, size),
        }
    }
}

/// The pictures of a track as access units of a transport stream.
pub(crate) struct Pictures {
    codec: Codec,
    framing: Framing,
    sets: ParameterSets,
}

impl Pictures {
    pub(crate) fn new(track: &Track) -> Result<Self, Error> {
        Ok(Pictures {
            codec: track.codec,
            framing: Framing::of(track)?,
            sets: ParameterSets::from_extra_data(track.codec, &track.extra_data)?,
        })
    }

    /// One access unit: a delimiter, the parameter sets if decoding can start
    /// here, then the picture. What the packet has of these already isn't
    /// written twice.
    fn access_unit(&mut self, packet: &Packet) -> Result<Vec<u8>, Error> {
        self.write(packet, true)
    }

    /// The same as it is in a file of its own, where a delimiter only stands
    /// if the packet has one.
    pub(crate) fn bare_access_unit(&mut self, packet: &Packet) -> Result<Vec<u8>, Error> {
        self.write(packet, false)
    }

    fn write(&mut self, packet: &Packet, adds_delimiter: bool) -> Result<Vec<u8>, Error> {
        let nals = self.framing.split(&packet.data)?;
        let kinds: Vec<NalKind> = nals.iter().map(|nal| nal_kind(self.codec, nal)).collect();
        for (nal, kind) in nals.iter().zip(&kinds) {
            if matches!(kind, NalKind::ParameterSet(_)) {
                self.sets.note(nal);
            }
        }
        // All of them or none: a set has to come after the ones it refers to.
        let has_every_set = ParameterSets::kinds(self.codec)
            .iter()
            .all(|&kind| kinds.contains(&NalKind::ParameterSet(kind)));
        let adds_sets = packet.keyframe && !has_every_set;
        if adds_sets && !self.sets.is_complete() {
            return Err(Error::Mux(format!(
                "no parameter sets for the {} key picture at {:?}",
                self.codec.name(),
                packet.pts
            )));
        }

        let mut out = Vec::with_capacity(packet.data.len() + 256);
        let own = kinds.iter().position(|&kind| kind == NalKind::Delimiter);
        match own {
            Some(own) => push_nal(&mut out, nals[own]),
            None if adds_delimiter => push_nal(&mut out, nal::delimiter(self.codec)),
            None => {}
        }
        if adds_sets {
            self.sets.write_annexb(&mut out);
        }
        for (nal, kind) in nals.iter().zip(&kinds) {
            let is_written = match kind {
                NalKind::Delimiter => true,
                NalKind::ParameterSet(_) => adds_sets,
                _ => false,
            };
            if !is_written {
                push_nal(&mut out, nal);
            }
        }
        Ok(out)
    }
}

/// How much of an Opus track's start is not meant to be heard, and was not
/// said yet.
pub(crate) struct OpusStart {
    left: u32,
}

/// What has to be done to a track's packets.
pub(crate) enum Carriage {
    Pictures(Pictures),
    /// MPEG-4 Part 2, whose key pictures need these headers in front.
    Mpeg4(Vec<u8>),
    /// MPEG-1 or MPEG-2 pictures as they are, and the sequence header for key
    /// pictures without one.
    MpegVideo(Vec<u8>),
    /// AAC, behind this ADTS header, in which the length is still missing.
    Adts([u8; ADTS_HEADER]),
    /// MPEG audio frames, which start with a header of their own.
    Frames,
    /// AC-3 or E-AC-3 frames, which are sent as they are too.
    Ac3,
    /// And so is DTS.
    Dts,
    Opus(OpusStart),
}

/// How a track is announced in the PMT.
pub(crate) struct Announcement {
    pub(crate) stream_type: u8,
    pub(crate) descriptors: Vec<u8>,
}

impl Carriage {
    pub(crate) fn new(track: &Track) -> Result<(Carriage, Announcement), Error> {
        let is_video = matches!(track.kind, TrackKind::Video { .. });
        if is_video != track.codec.is_video() {
            return Err(Error::Mux(format!(
                "the {} track is described as {}",
                track.codec.name(),
                if is_video { "video" } else { "sound" }
            )));
        }
        let mut descriptors = Vec::new();
        // `stream_type`: ISO/IEC 13818-1, table 2-34.
        let (carriage, stream_type) = match track.codec {
            Codec::H264 => (Carriage::Pictures(Pictures::new(track)?), 0x1b),
            Codec::H265 => (Carriage::Pictures(Pictures::new(track)?), 0x24),
            Codec::Mpeg4 => (Carriage::Mpeg4(track.extra_data.clone()), 0x10),
            Codec::Mpeg1Video => (Carriage::MpegVideo(track.extra_data.clone()), 0x01),
            Codec::Mpeg2Video => (Carriage::MpegVideo(track.extra_data.clone()), 0x02),
            Codec::Aac => (Carriage::Adts(adts_header(track)?), 0x0f),
            // 3 is MPEG-1 audio, 4 the lower sample rates that MPEG-2 added.
            Codec::Mp3 | Codec::Mp2 => {
                let low = matches!(track.kind, TrackKind::Audio { sample_rate, .. } if sample_rate < 32_000);
                (Carriage::Frames, if low { 4 } else { 3 })
            }
            // As ATSC does it: A/52, annexes A and G. The descriptor makes the
            // private types known.
            Codec::Ac3 | Codec::Eac3 => {
                let is_plain = track.codec == Codec::Ac3;
                descriptors = vec![opus::REGISTRATION, 4];
                descriptors.extend_from_slice(if is_plain { b"AC-3" } else { b"EAC3" });
                (Carriage::Ac3, if is_plain { 0x81 } else { 0x87 })
            }
            // The type is that of Blu-ray discs, which nothing else has a
            // meaning for once the descriptor says what it is.
            Codec::DTS => {
                descriptors = [&[opus::REGISTRATION, 4][..], b"DTS1"].concat();
                (Carriage::Dts, 0x82)
            }
            Codec::Opus => {
                let head = OpusHead::parse(&track.extra_data)
                    .map_err(|error| Error::Mux(format!("invalid Opus setup data: {error}")))?;
                descriptors = opus::descriptors(&head)?;
                let start = OpusStart {
                    left: head.pre_skip.into(),
                };
                (Carriage::Opus(start), 0x06)
            }
            other => {
                return Err(Error::Mux(format!(
                    "a transport stream cannot hold {} here (H.264, H.265, MPEG-1, MPEG-2 or MPEG-4 Part 2 video and AAC, MP3, MP2, Opus, AC-3, E-AC-3 or DTS audio only)",
                    other.name()
                )));
            }
        };
        let announcement = Announcement {
            stream_type,
            descriptors,
        };
        Ok((carriage, announcement))
    }

    /// Whether these are pictures, which may be of any size.
    pub(crate) fn is_picture(&self) -> bool {
        matches!(self, Carriage::Pictures(_) | Carriage::Mpeg4(_) | Carriage::MpegVideo(_))
    }

    /// The bytes of a packet as they are sent.
    pub(crate) fn convert<'a>(&mut self, unit: &'a Unit) -> Result<Cow<'a, [u8]>, Error> {
        let packet = &unit.packet;
        match self {
            Carriage::Pictures(pictures) => Ok(pictures.access_unit(packet)?.into()),
            Carriage::Mpeg4(headers) => {
                Ok(mpeg4::with_headers(headers, &packet.data, packet.keyframe))
            }
            Carriage::MpegVideo(headers) => {
                let starts_sequence = packet.data.starts_with(&[0, 0, 1, start::SEQUENCE]);
                if !packet.keyframe || starts_sequence || headers.is_empty() {
                    return Ok(Cow::Borrowed(&packet.data));
                }
                Ok([&headers[..], &packet.data].concat().into())
            }
            Carriage::Adts(header) => Ok(adts_frame(*header, &packet.data)?.into()),
            Carriage::Frames => {
                if FrameHeader::parse(&packet.data).is_none() {
                    return Err(Error::Mux(format!(
                        "the MPEG audio packet at {:?} is not a frame",
                        packet.pts
                    )));
                }
                Ok(Cow::Borrowed(&packet.data))
            }
            Carriage::Ac3 => {
                if PacketInfo::read(&packet.data).is_none() {
                    return Err(Error::Mux(format!(
                        "the AC-3 packet at {:?} does not start with a frame",
                        packet.pts
                    )));
                }
                Ok(Cow::Borrowed(&packet.data))
            }
            Carriage::Dts => {
                if dts::PacketInfo::read(&packet.data).is_none() {
                    return Err(Error::Mux(format!(
                        "the DTS packet at {:?} does not start with a frame",
                        packet.pts
                    )));
                }
                Ok(Cow::Borrowed(&packet.data))
            }
            Carriage::Opus(start) => {
                let samples = u32::try_from((unit.end - unit.pts) * 48 / 90).unwrap_or(0);
                if samples == 0 {
                    return Err(Error::Mux(format!(
                        "the Opus packet at {:?} is not a legal one",
                        packet.pts
                    )));
                }
                // One packet can only drop as much as it holds.
                let dropped = start.left.min(samples);
                start.left -= dropped;
                let padding = unit.padding.min(samples - dropped);
                let mut out = opus::control_header(packet.data.len(), dropped, padding);
                out.extend_from_slice(&packet.data);
                Ok(out.into())
            }
        }
    }
}

/// The ADTS header for a track's frames, with a length of 0. Fails when a
/// header can't say what the track's setup data does; [`AdtsMuxer`] knows.
fn adts_header(track: &Track) -> Result<[u8; ADTS_HEADER], Error> {
    let mut frame = Vec::new();
    let mut writer = AdtsMuxer::new(&mut frame, vec![track.clone()])?;
    writer.write_packet(&Packet {
        track: track.id,
        pts: std::time::Duration::ZERO,
        keyframe: true,
        data: bytes::Bytes::new(),
    })?;
    let mut header = *frame
        .first_chunk::<ADTS_HEADER>()
        .ok_or_else(|| Error::Mux("no ADTS header".into()))?;
    header[3] &= !3;
    header[4] = 0;
    header[5] &= 0x1f;
    Ok(header)
}

/// A whole ADTS frame. Its 13-bit length counts the header too.
fn adts_frame(mut header: [u8; ADTS_HEADER], data: &[u8]) -> Result<Vec<u8>, Error> {
    let length = ADTS_HEADER + data.len();
    if length >= 1 << 13 {
        return Err(Error::Mux(format!(
            "an AAC packet of {} bytes is too large for an ADTS frame",
            data.len()
        )));
    }
    header[3] |= (length >> 11) as u8;
    header[4] = (length >> 3) as u8;
    header[5] |= (length << 5) as u8;
    let mut out = Vec::with_capacity(length);
    out.extend_from_slice(&header);
    out.extend_from_slice(data);
    Ok(out)
}
