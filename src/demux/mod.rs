//! Demux: read compressed [`Packet`]s and their [`Track`] layout from an input.
//!
//! Implementations: [`annexb::AnnexBDemuxer`] for elementary H.264 and H.265,
//! [`mkv::MkvDemuxer`] (also for WebM) and [`mp4::Mp4Demuxer`] for their
//! containers, [`ts::TsDemuxer`] for H.264 and H.265 in an MPEG transport
//! stream with one program, and [`ivf`] and [`wav`] for those two formats.

pub mod annexb;
pub mod ivf;
pub mod mkv;
pub mod mp4;
pub mod ts;
pub mod wav;

pub use annexb::AnnexBDemuxer;
pub use mkv::MkvDemuxer;
pub use mp4::Mp4Demuxer;
pub use ts::TsDemuxer;

use crate::codec::h264::{
    annexb::{sps_colour, sps_pixel_aspect},
    avcc,
};
use crate::codec::h265;
use crate::media::{Colour, Packet, PixelAspect, Track};
use crate::Error;

/// What kind of track a [`SkippedTrack`] is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkippedKind {
    Video,
    Audio,
    Other,
}

/// A track the demuxer found but cannot carry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkippedTrack {
    pub id: u32,
    pub kind: SkippedKind,
    /// What it holds: the four-character code of its sample entry, such as
    /// `ac-3`. For `mp4a`, which covers several formats, `mp3` or `mp4a.` and
    /// the object type in hex.
    pub format: String,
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

/// Read compressed packets out of a container or elementary stream.
///
/// `tracks` is fixed once the demuxer is constructed: every format we target
/// declares its tracks up front (SPS/PPS, a Matroska Tracks element, an MP4
/// `moov`), so there is no "tracks changed mid-stream" case to model.
pub trait Demuxer {
    fn tracks(&self) -> &[Track];

    /// Next packet in the input, or `None` at end of stream.
    fn read_packet(&mut self) -> Result<Option<Packet>, Error>;

    /// Tracks found in the input that this demuxer cannot carry.
    fn skipped(&self) -> &[SkippedTrack] {
        &[]
    }
}
