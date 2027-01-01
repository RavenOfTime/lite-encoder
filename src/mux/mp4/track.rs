//! What both MP4 writers do with a track and its packets: check that the
//! codec can be carried, turn times into track ticks, and note what the
//! sample entry has to say.

use std::borrow::Cow;
use std::time::Duration;

use bytes::Bytes;

use crate::codec::aac::AudioSpecificConfig;
use crate::codec::alac;
use crate::codec::flac::frame;
use crate::codec::flac::metadata::{self, StreamInfo};
use crate::codec::h265::hvcc;
use crate::codec::mp3::FrameHeader;
use crate::codec::prores;
use crate::audio::packet_frames;
use crate::media::{Carried, Codec, Packet, Track, TrackKind};
use crate::mux::Trim;
use crate::Error;

use super::ac3::Ac3Track;
use super::{av1, opus, pcm, vp9};

/// The video track timescale. Pictures at 24, 25, 30, 50, 60 or 120 a second,
/// and at 1000/1001 of those rates, all last a whole number of ticks, and so
/// does a millisecond.
const VIDEO_TIMESCALE: u32 = 120_000;

/// What a codec's setup data in `extra_data` holds.
pub(super) enum Setup {
    H264,
    H265 {
        /// Size of the length prefix of a sample's NAL units.
        length_size: usize,
    },
    Av1,
    Vp9,
    Mpeg4,
    /// With the name of its kind.
    ProRes(&'static [u8; 4]),
    Ffv1,
    /// Pictures that need no other: QuickTime's name for them, and the number that
    /// MPEG-4 has.
    Stills(&'static [u8; 4], u8),
    Aac(AudioSpecificConfig),
    Opus(opus::OpusConfig),
    Flac(StreamInfo),
    /// How long the packets are that don't say so.
    Alac(u32),
    Ac3(Ac3Track),
    /// Samples as they are, and how many bytes one takes over all channels.
    Samples(usize),
    /// MP3 or MP2, which says everything in its frames.
    MpegAudio,
    /// A codec that is only copied. Of sound, how long the last packet was that
    /// said so.
    Carried(Codec, u32),
}

/// A track of a file being written.
pub(super) struct TrackWriter {
    pub(super) track: Track,
    pub(super) setup: Setup,
    /// Ticks per second of the track's times.
    pub(super) timescale: u32,
    /// Whether an H.265 sample held parameter sets or bad framing, which
    /// makes the track `hev1` with completeness 0.
    pub(super) has_in_band_sets: bool,
    /// Samples at both ends of a sound track that are not meant to be heard.
    /// At the start of an Opus track these are its pre-skip.
    pub(super) trim: Trim,
    /// The first VP9 key frame's header, which `vpcC` repeats.
    pub(super) vp9_key: Option<vp9::KeyFrame>,
    /// The time of the last packet, in ticks, and for sound its length.
    last: Option<(u64, u32)>,
}

/// A packet as its track stores it.
pub(super) struct Prepared {
    pub(super) data: Bytes,
    /// Presentation time in the track's timescale.
    pub(super) pts: u64,
    /// How long a sound packet lasts; 0 for a picture.
    pub(super) length: u32,
}

impl TrackWriter {
    pub(super) fn new(track: Track) -> Result<Self, Error> {
        let (name, wants_video) = match track.codec {
            Codec::H264 => ("H.264", true),
            Codec::H265 => ("H.265", true),
            Codec::Av1 => ("AV1", true),
            Codec::Vp9 => ("VP9", true),
            Codec::Mpeg4 => ("MPEG-4 Part 2", true),
            Codec::ProRes => ("ProRes", true),
            Codec::FFV1 => ("FFV1", true),
            Codec::Mjpeg | Codec::Png => (track.codec.name(), true),
            Codec::Aac => ("AAC", false),
            Codec::Opus => ("Opus", false),
            Codec::Flac => ("FLAC", false),
            Codec::Ac3 => ("AC-3", false),
            Codec::Eac3 => ("E-AC-3", false),
            Codec::Mp3 => ("MP3", false),
            Codec::Mp2 => ("MP2", false),
            Codec::Pcm(_) | Codec::Pcmu | Codec::Pcma => (track.codec.name(), false),
            Codec::Mpeg1Video | Codec::Mpeg2Video => (track.codec.name(), true),
            Codec::Alac => ("ALAC", false),
            Codec::Carried(Carried::Dts) => (track.codec.name(), false),
            other => {
                return Err(Error::Mux(format!(
                    "{other:?} is not carried by this MP4 muxer (H.264, H.265, AV1 or VP9 video and AAC, Opus, FLAC, AC-3, E-AC-3, MP3 or MP2 audio only)"
                )));
            }
        };
        match track.kind {
            TrackKind::Video { width, height, .. } if wants_video => {
                if width > 0xffff || height > 0xffff {
                    return Err(Error::Mux(format!(
                        "an MP4 file holds pictures of up to 65535x65535, not {width}x{height}"
                    )));
                }
            }
            TrackKind::Audio { .. } if !wants_video => {}
            _ => {
                let wanted = if wants_video { "a video" } else { "an audio" };
                return Err(Error::Mux(format!("{name} track must be {wanted} track")));
            }
        }
        let (setup, timescale) = match track.codec {
            Codec::H264 => {
                if track.extra_data.is_empty() {
                    return Err(Error::Mux(
                        "H.264 track requires an avcC record in extra_data".into(),
                    ));
                }
                (Setup::H264, VIDEO_TIMESCALE)
            }
            Codec::H265 => {
                if !hvcc::is_record(&track.extra_data) {
                    return Err(Error::Mux(
                        "H.265 track requires an hvcC record in extra_data".into(),
                    ));
                }
                hvcc::parse_record(&track.extra_data)
                    .map_err(|e| Error::Mux(format!("invalid H.265 hvcC record: {e}")))?;
                let length_size = hvcc::nal_length_size(&track.extra_data)?;
                (Setup::H265 { length_size }, VIDEO_TIMESCALE)
            }
            Codec::Av1 => {
                if !av1::is_record(&track.extra_data) {
                    return Err(Error::Mux(
                        "AV1 track requires an av1C record in extra_data".into(),
                    ));
                }
                (Setup::Av1, VIDEO_TIMESCALE)
            }
            Codec::Vp9 => (Setup::Vp9, VIDEO_TIMESCALE),
            Codec::Mpeg4 => (Setup::Mpeg4, VIDEO_TIMESCALE),
            Codec::ProRes => {
                let name = prores::name(&track.extra_data).ok_or_else(|| {
                    Error::Mux("ProRes track requires the name of its kind in extra_data".into())
                })?;
                (Setup::ProRes(name), VIDEO_TIMESCALE)
            }
            Codec::FFV1 => (Setup::Ffv1, VIDEO_TIMESCALE),
            Codec::Mjpeg => (Setup::Stills(b"jpeg", 0x6c), VIDEO_TIMESCALE),
            Codec::Png => (Setup::Stills(b"png ", 0x6d), VIDEO_TIMESCALE),
            Codec::Aac => {
                let config = AudioSpecificConfig::parse(&track.extra_data)
                    .map_err(|e| Error::Mux(format!("invalid AAC AudioSpecificConfig: {e}")))?;
                if config.sample_rate == 0 {
                    return Err(Error::Mux("AAC sample rate is zero".into()));
                }
                (Setup::Aac(config), config.sample_rate)
            }
            Codec::Flac => {
                let info = flac_info(&track.extra_data)?;
                let rate = info.sample_rate;
                (Setup::Flac(info), rate)
            }
            Codec::Alac => {
                let setup = alac::Setup::read(&track.extra_data)
                    .map_err(|e| Error::Mux(format!("invalid ALAC setup record: {e}")))?;
                if setup.sample_rate == 0 {
                    return Err(Error::Mux("ALAC sample rate is zero".into()));
                }
                (Setup::Alac(setup.frame_length), setup.sample_rate)
            }
            Codec::Ac3 | Codec::Eac3 => {
                let rate = match track.kind {
                    TrackKind::Audio { sample_rate, .. } if sample_rate > 0 => sample_rate,
                    _ => return Err(Error::Mux("AC-3 sample rate is zero".into())),
                };
                (Setup::Ac3(Ac3Track::new(track.codec == Codec::Eac3)), rate)
            }
            Codec::Mp3 | Codec::Mp2 => {
                let rate = match track.kind {
                    TrackKind::Audio { sample_rate, .. } if sample_rate > 0 => sample_rate,
                    _ => return Err(Error::Mux(format!("{name} sample rate is zero"))),
                };
                (Setup::MpegAudio, rate)
            }
            Codec::Pcm(_) | Codec::Pcmu | Codec::Pcma => {
                let rate = match track.kind {
                    TrackKind::Audio { sample_rate, .. } if sample_rate > 0 => sample_rate,
                    _ => return Err(Error::Mux(format!("{name} sample rate is zero"))),
                };
                (Setup::Samples(pcm::width(&track).unwrap_or(1)), rate)
            }
            codec @ (Codec::Mpeg1Video | Codec::Mpeg2Video | Codec::Carried(_)) => {
                let rate = match track.kind {
                    TrackKind::Video { .. } => VIDEO_TIMESCALE,
                    TrackKind::Audio { sample_rate: 0, .. } => {
                        return Err(Error::Mux(format!("{name} sample rate is zero")));
                    }
                    TrackKind::Audio { sample_rate, .. } => sample_rate,
                };
                (Setup::Carried(codec, 0), rate)
            }
            _ => {
                let config = opus::OpusConfig::from_head(&track.extra_data)?;
                (Setup::Opus(config), opus::RATE)
            }
        };
        let trim = match &setup {
            Setup::Opus(config) => Trim {
                start: u32::from(config.pre_skip),
                end: 0,
            },
            _ => Trim::default(),
        };
        Ok(TrackWriter {
            trim,
            track,
            setup,
            timescale,
            has_in_band_sets: false,
            vp9_key: None,
            last: None,
        })
    }

    pub(super) fn is_audio(&self) -> bool {
        matches!(self.track.kind, TrackKind::Audio { .. })
    }

    /// The encoder's setup data, now that it is done.
    pub(super) fn set_extra_data(&mut self, extra_data: Vec<u8>) -> Result<(), Error> {
        if let Setup::Flac(info) = &mut self.setup {
            *info = flac_info(&extra_data)?;
        }
        self.track.extra_data = extra_data;
        Ok(())
    }

    /// Samples at the start of the track that are only there to warm up the
    /// decoder, which an edit list has to skip.
    pub(super) fn pre_skip(&self) -> u32 {
        self.trim.start
    }

    /// The sample that `pkt` makes, together with those before it that it
    /// belongs to. `None` if it takes more.
    pub(super) fn gather<'a>(&mut self, pkt: &'a Packet) -> Option<Cow<'a, Packet>> {
        match &mut self.setup {
            Setup::Ac3(track) => track.gather(pkt),
            _ => Some(Cow::Borrowed(pkt)),
        }
    }

    /// The packets that are not a whole sample yet, when no more come.
    pub(super) fn take_open(&mut self) -> Option<Packet> {
        match &mut self.setup {
            Setup::Ac3(track) => track.take_open(),
            _ => None,
        }
    }

    /// Whether this is an AC-3 track without any packets so far, which nothing
    /// can be said about.
    pub(super) fn is_unknown_ac3(&self) -> bool {
        matches!(&self.setup, Setup::Ac3(track) if track.is_unknown())
    }

    /// Get a packet ready to be stored, and note what the sample entry needs
    /// to know about it.
    pub(super) fn prepare(&mut self, pkt: &Packet) -> Result<Prepared, Error> {
        let mut data = pkt.data.clone();
        let mut length = 0;
        match &mut self.setup {
            Setup::H264 | Setup::Mpeg4 | Setup::ProRes(_) | Setup::Ffv1 | Setup::Stills(..) => {}
            Setup::H265 { length_size } => {
                if hvcc::sample_has_parameter_sets(&data, *length_size) {
                    self.has_in_band_sets = true;
                }
            }
            Setup::Av1 => data = av1::without_temporal_delimiters(&data),
            Setup::Vp9 => {
                if pkt.keyframe && self.vp9_key.is_none() {
                    self.vp9_key = Some(vp9::read_key_frame(&data)?);
                }
            }
            Setup::Aac(config) => length = config.samples_per_packet,
            Setup::Alac(usual) => {
                length = packet_frames(&self.track, &data).unwrap_or(*usual);
            }
            Setup::Carried(_, usual) => {
                if let Some(samples) = packet_frames(&self.track, &data) {
                    *usual = samples;
                }
                length = *usual;
            }
            Setup::Samples(width) => {
                if !data.len().is_multiple_of(*width) {
                    return Err(Error::Mux(format!(
                        "the packet at {:?} ends inside a sample",
                        pkt.pts
                    )));
                }
                length = u32::try_from(data.len() / *width).unwrap_or(u32::MAX);
            }
            Setup::Ac3(track) => length = track.note(pkt)?,
            Setup::Flac(_) => {
                let header = frame::parse_header(&data).map_err(|error| {
                    Error::Mux(format!(
                        "the FLAC packet at {:?} is not a frame: {error}",
                        pkt.pts
                    ))
                })?;
                length = header.block_size;
            }
            Setup::MpegAudio => {
                let header = FrameHeader::parse(&data).ok_or_else(|| {
                    Error::Mux(format!(
                        "the {:?} packet at {:?} is not a frame",
                        self.track.codec, pkt.pts
                    ))
                })?;
                length = header.samples;
            }
            Setup::Opus(_) => {
                length = opus::packet_duration(&data).ok_or_else(|| {
                    Error::Mux(format!(
                        "the Opus packet at {:?} is not a legal one",
                        pkt.pts
                    ))
                })?;
            }
        }
        if u32::try_from(data.len()).is_err() {
            return Err(Error::Mux(format!(
                "a packet of {} bytes is too large for an MP4 file",
                data.len()
            )));
        }
        let pts = self.ticks(pkt.pts)?;
        if let (Setup::Av1, Some((last, _))) = (&self.setup, self.last) {
            // MP4 forbids composition offsets for AV1, whose pictures are
            // always shown in the order they are stored.
            if pts < last {
                return Err(Error::Mux(format!(
                    "the AV1 packet at {:?} is earlier than the one before it",
                    pkt.pts
                )));
            }
        }
        self.last = Some((pts, length));
        Ok(Prepared { data, pts, length })
    }

    /// `pts` in the track's timescale.
    fn ticks(&self, pts: Duration) -> Result<u64, Error> {
        let overflow = || Error::Mux(format!("{:?} timestamp overflows", self.track.codec));
        let rate = u128::from(self.timescale);
        let rounded = pts
            .as_nanos()
            .checked_mul(rate)
            .and_then(|scaled| scaled.checked_add(500_000_000))
            .ok_or_else(overflow)?
            / 1_000_000_000;
        let real = u64::try_from(rounded).map_err(|_| overflow())?;
        if !self.is_audio() {
            return Ok(real);
        }
        let Some((last, length)) = self.last else {
            return Ok(real);
        };
        let expected = last.checked_add(u64::from(length)).ok_or_else(overflow)?;
        // Within 1.5 ms of where the last packet ends: keep the grid.
        let ticks = if u128::from(real.abs_diff(expected)) * 2000 <= rate * 3 {
            expected
        } else {
            real
        };
        // Times never go backwards.
        Ok(ticks.max(last))
    }
}

/// STREAMINFO from a FLAC track's setup data, which has to be in the form
/// `dfLa` wants: the marker and the metadata blocks, and nothing else.
fn flac_info(extra_data: &[u8]) -> Result<StreamInfo, Error> {
    let bad = |what: String| Error::Mux(format!("invalid FLAC setup data: {what}"));
    let metadata = metadata::read(extra_data).map_err(|error| bad(error.to_string()))?;
    if metadata.frames_start != extra_data.len() {
        return Err(bad("bytes after the last block".into()));
    }
    let info = metadata.stream_info;
    if info.sample_rate == 0 {
        return Err(bad("a sample rate of 0".into()));
    }
    Ok(info)
}
