//! What both MP4 writers do with a track and its packets: check that the
//! codec can be carried, turn times into track ticks, and note what the
//! sample entry has to say.

use std::time::Duration;

use bytes::Bytes;

use crate::codec::aac::AudioSpecificConfig;
use crate::codec::flac::frame;
use crate::codec::flac::metadata::{self, StreamInfo};
use crate::codec::h265::hvcc;
use crate::media::{Codec, Packet, Track, TrackKind};
use crate::mux::Trim;
use crate::Error;

use super::{av1, opus, vp9};

/// The video track timescale. Whole milliseconds are enough for video.
const VIDEO_TIMESCALE: u32 = 1000;

/// What a codec's setup data in `extra_data` holds.
pub(super) enum Setup {
    H264,
    H265 {
        /// Size of the length prefix of a sample's NAL units.
        length_size: usize,
    },
    Av1,
    Vp9,
    Aac(AudioSpecificConfig),
    Opus(opus::OpusConfig),
    Flac(StreamInfo),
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
            Codec::Aac => ("AAC", false),
            Codec::Opus => ("Opus", false),
            Codec::Flac => ("FLAC", false),
            other => {
                return Err(Error::Mux(format!(
                    "{other:?} is not carried by this MP4 muxer (H.264, H.265, AV1 or VP9 video and AAC, Opus or FLAC audio only)"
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

    /// Get a packet ready to be stored, and note what the sample entry needs
    /// to know about it.
    pub(super) fn prepare(&mut self, pkt: &Packet) -> Result<Prepared, Error> {
        let mut data = pkt.data.clone();
        let mut length = 0;
        match &self.setup {
            Setup::H264 => {}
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
            Setup::Flac(_) => {
                let header = frame::parse_header(&data).map_err(|error| {
                    Error::Mux(format!(
                        "the FLAC packet at {:?} is not a frame: {error}",
                        pkt.pts
                    ))
                })?;
                length = header.block_size;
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
        if !self.is_audio() {
            // `VIDEO_TIMESCALE` is 1000, so each millisecond is one tick.
            return u64::try_from(pts.as_millis()).map_err(|_| overflow());
        }
        let rate = u128::from(self.timescale);
        let rounded = pts
            .as_nanos()
            .checked_mul(rate)
            .and_then(|scaled| scaled.checked_add(500_000_000))
            .ok_or_else(overflow)?
            / 1_000_000_000;
        let real = u64::try_from(rounded).map_err(|_| overflow())?;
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
