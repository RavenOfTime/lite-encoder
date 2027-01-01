//! Demux: read compressed [`Packet`]s and their [`Track`] layout from an input.
//!
//! Implementations: [`annexb::AnnexBDemuxer`] for elementary H.264 and H.265,
//! [`mkv::MkvDemuxer`] (also for WebM) and [`mp4::Mp4Demuxer`] for their
//! containers, [`avi::AviDemuxer`] for older ones, [`flv::FlvDemuxer`] for what streaming programs record,
//! [`ts::TsDemuxer`] for one program of an MPEG transport stream,
//! [`ps::PsDemuxer`] for a programme stream,
//! [`hls::HlsDemuxer`] for a playlist and its segments, [`ivf::IvfReader`] for
//! bare VP9 and AV1, and for files that are only sound [`wav::WavDemuxer`],
//! [`flac::FlacDemuxer`],
//! [`mpeg_audio::MpegAudioDemuxer`] (MP3 and MP2), [`adts::AdtsDemuxer`]
//! (AAC), [`ac3::Ac3Demuxer`], [`dts::DtsDemuxer`] and [`ogg::OggDemuxer`] (Opus, Vorbis and FLAC).
//! [`subtitles::SubtitleDemuxer`] is for files with nothing but subtitles.

pub mod ac3;
pub mod adts;
pub mod aiff;
pub mod annexb;
pub mod avi;
pub(crate) mod av1;
pub mod dts;
pub mod ffmetadata;
pub mod flac;
pub mod flv;
pub mod hls;
pub mod images;
pub mod ivf;
pub mod mkv;
pub mod mp4;
pub mod mpeg_audio;
pub mod ogg;
pub mod picture_stream;
pub mod ps;
pub mod raw;
pub(crate) mod samples;
mod source;
pub mod subtitles;
pub mod ts;
pub mod wav;

pub use ac3::Ac3Demuxer;
pub use ivf::IvfReader;
pub use adts::AdtsDemuxer;
pub use dts::DtsDemuxer;
pub use aiff::AiffDemuxer;
pub use annexb::AnnexBDemuxer;
pub use avi::AviDemuxer;
pub use ffmetadata::FfmetadataDemuxer;
pub use flac::FlacDemuxer;
pub use flv::FlvDemuxer;
pub use mkv::MkvDemuxer;
pub use mp4::Mp4Demuxer;
pub use mpeg_audio::MpegAudioDemuxer;
pub use picture_stream::PictureStreamDemuxer;
pub use ps::{MpegVideoDemuxer, PsDemuxer};
pub use raw::RawVideoDemuxer;
pub use hls::HlsDemuxer;
pub use ogg::OggDemuxer;
pub use source::{is_plain_file, Pipe, Source};
pub use subtitles::SubtitleDemuxer;
pub use ts::TsDemuxer;
pub use wav::WavDemuxer;

use std::time::Duration;

use bytes::Bytes;

use crate::codec::h264::{
    annexb::{sps_colour, sps_pixel_aspect},
    avcc,
};
use crate::codec::h265;
use crate::media::{Colour, Metadata, Packet, PixelAspect, Track, TrackId};
use crate::subtitle::SubtitleTrack;
use crate::Error;

/// What kind of track a [`SkippedTrack`] is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkippedKind {
    Video,
    Audio,
    /// The names of the chapters, which [`Demuxer::metadata`] gives.
    Chapters,
    Other,
}

/// A track the demuxer found but cannot carry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkippedTrack {
    pub id: u32,
    pub kind: SkippedKind,
    /// What it holds: in MP4 the four-character code of its sample entry, such
    /// as `dtsc`, and for `mp4a`, which covers several formats, `mp4a.` and
    /// the object type in hex. In Matroska its CodecID.
    pub format: String,
}

/// The part of a sound track that is meant to be heard, on the packets' own
/// timeline.
///
/// A video track has it too: pictures before `from` are only there for later
/// ones to build on.
///
/// Packets hold whole frames, but not every sample in them is sound: an
/// encoder puts a delay in front of it and padding behind it. To find the
/// samples, count from the track's first packet and round to the nearest one
/// at the track's own rate, as [`SampleClock`](crate::audio::SampleClock)
/// does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Audible {
    /// Sound before this is an encoder's delay.
    pub from: Duration,
    /// Sound from here on is padding. `None` when it is heard to the end.
    pub to: Option<Duration>,
}

impl Audible {
    /// Everything can be heard.
    pub const ALL: Audible = Audible {
        from: Duration::ZERO,
        to: None,
    };
}

/// What to say about a file whose tracks were all skipped.
fn no_usable_track(skipped: &[SkippedTrack]) -> Error {
    let found: Vec<String> = skipped
        .iter()
        .map(|s| {
            let kind = match s.kind {
                SkippedKind::Video => "video",
                SkippedKind::Audio => "audio",
                SkippedKind::Chapters => "chapters",
                SkippedKind::Other => "other",
            };
            format!("{} {kind}", s.format)
        })
        .collect();
    Error::Demux(format!("no usable track (found {})", found.join(", ")))
}

/// Bytes of the ID3v2 tags in front of a file of sound. Some programs put
/// them in formats that have no place for them.
pub(crate) fn id3v2_length(data: &[u8]) -> usize {
    let mut start = 0;
    while let Some(header) = data.get(start..).and_then(|rest| rest.first_chunk::<10>()) {
        let size = &header[6..];
        if !header.starts_with(b"ID3") || size.iter().any(|&byte| byte >= 0x80) {
            break;
        }
        let size = size.iter().fold(0, |size, &byte| size << 7 | usize::from(byte));
        // Bit 4 of the flags: the header is repeated as a footer.
        let footer = if header[5] & 0x10 != 0 { 10 } else { 0 };
        if data.len() - start < 10 + size + footer {
            break;
        }
        start += 10 + size + footer;
    }
    start
}

/// Where the sound in `data` is, between the ID3 tags around it.
fn without_tags(data: &[u8]) -> std::ops::Range<usize> {
    let start = id3v2_length(data);
    let end = match data.len().checked_sub(128) {
        Some(tag) if tag >= start && data[tag..].starts_with(b"TAG") => tag,
        _ => data.len(),
    };
    start..end
}

/// Colour labels from the SPS inside an `avcC` record.
///
/// A record that cannot be read gives the default here. The code that needs
/// its parameter sets reports the fault.
fn avcc_colour(avcc_record: &[u8]) -> Colour {
    avcc::annexb_parameter_sets(avcc_record)
        .map(|sets| sps_colour(&sets))
        .unwrap_or_default()
}

/// Pixel shape from the SPS inside an `avcC` record.
///
/// A record that cannot be read, or an SPS that states no shape, gives `None`.
pub(crate) fn avcc_pixel_aspect(avcc_record: &[u8]) -> Option<PixelAspect> {
    avcc::annexb_parameter_sets(avcc_record)
        .ok()
        .and_then(|sets| sps_pixel_aspect(&sets))
}

/// Colour labels from the SPS inside an `hvcC` record or Annex B extra data.
pub(crate) fn hvcc_colour(record: &[u8]) -> Colour {
    h265::info::colour_from_extra_data(record)
}

/// Pixel shape from the SPS inside an `hvcC` record or Annex B extra data.
pub(crate) fn hvcc_pixel_aspect(record: &[u8]) -> Option<PixelAspect> {
    h265::info::pixel_aspect_from_extra_data(record)
}

/// What a container says about a packet, before its bytes are read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PacketInfo {
    pub track: TrackId,
    pub pts: Duration,
    pub keyframe: bool,
    /// How many bytes it has.
    pub size: u64,
}

impl PacketInfo {
    fn of(packet: &Packet) -> Self {
        let &Packet { track, pts, keyframe, ref data } = packet;
        PacketInfo { track, pts, keyframe, size: data.len() as u64 }
    }
}

/// Read compressed packets out of a container or elementary stream.
///
/// `tracks` is fixed once the demuxer is constructed: every format we target
/// declares its tracks up front (SPS/PPS, a Matroska Tracks element, an MP4
/// `moov`), so there is no "tracks changed mid-stream" case to model.
pub trait Demuxer {
    fn tracks(&self) -> &[Track];

    /// Next packet in the input, or `None` at end of stream.
    fn read_packet(&mut self) -> Result<Option<Packet>, Error>;

    /// The next packet as well, but without its bytes if `wants` turns it
    /// down: `data` is then empty. A demuxer that knows where the bytes are
    /// doesn't read them, which makes looking through a large file quick.
    fn read_packet_if(
        &mut self,
        wants: &mut dyn FnMut(&PacketInfo) -> bool,
    ) -> Result<Option<Packet>, Error> {
        let mut packet = self.read_packet()?;
        if let Some(packet) = &mut packet {
            if !wants(&PacketInfo::of(packet)) {
                packet.data = Bytes::new();
            }
        }
        Ok(packet)
    }

    /// At most `count` of the packets that come next, which are still to come after this.
    /// `None` is from a demuxer that has to read them to know.
    fn upcoming(&self, _count: usize) -> Option<Vec<PacketInfo>> {
        None
    }

    /// Tracks found in the input that this demuxer cannot carry.
    fn skipped(&self) -> &[SkippedTrack] {
        &[]
    }

    /// The subtitles in the input, without their cues. Neither [`Demuxer::tracks`]
    /// nor [`Demuxer::skipped`] has them.
    fn subtitle_tracks(&self) -> &[SubtitleTrack] {
        &[]
    }

    /// The subtitles with this `id`, and their cues on the packets' own
    /// timeline. They are read when this is called, which can be at any time.
    fn read_subtitles(&mut self, id: u32) -> Result<SubtitleTrack, Error> {
        Err(Error::Demux(format!("there are no subtitles with the number {id}")))
    }

    /// All of the subtitles.
    fn subtitles(&mut self) -> Result<Vec<SubtitleTrack>, Error> {
        let ids: Vec<u32> = self.subtitle_tracks().iter().map(|track| track.id).collect();
        ids.into_iter().map(|id| self.read_subtitles(id)).collect()
    }

    /// What is wrong with the input, in words, if it is damaged or was cut
    /// short and could be read all the same.
    fn damage(&self) -> Option<&str> {
        None
    }

    /// The part of a sound track that is meant to be heard, on the packets'
    /// own timeline.
    fn audible(&self, _track: TrackId) -> Audible {
        Audible::ALL
    }

    /// What the file says about itself: titles, languages, chapters and covers.
    /// They are read when this is called, and it can be called at any time.
    ///
    /// What is damaged is left out. An error is only for a file that can't be
    /// read any more.
    fn metadata(&mut self) -> Result<Metadata, Error> {
        Ok(Metadata::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn id3_tags_are_measured() {
        assert_eq!(id3v2_length(b"fLaC"), 0);
        let mut data = b"ID3\x04\x00\x00\x00\x00\x01\x02".to_vec();
        data.resize(10 + 130, 0);
        data.extend_from_slice(b"ID3\x04\x00\x10\x00\x00\x00\x01.3DI\x04\x00\x10\x00\x00\x00\x01");
        data.extend_from_slice(b"sound");
        assert_eq!(id3v2_length(&data), data.len() - 5);
        // One that claims more than there is counts as sound.
        assert_eq!(id3v2_length(&data[..100]), 0);

        let start = data.len() - 5;
        assert_eq!(without_tags(&data), start..data.len());
        data.extend_from_slice(b"TAG");
        data.resize(start + 5 + 128, b' ');
        assert_eq!(without_tags(&data), start..start + 5);
    }
}
