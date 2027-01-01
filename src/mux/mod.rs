pub mod adts;
pub mod aiff;
pub mod avi;
pub mod checksum;
pub mod ebml;
pub mod dash;
pub mod flac;
pub mod flv;
pub mod frames;
pub mod hls;
pub mod images;
pub mod ivf;
pub(crate) mod matroska;
pub mod mkv;
pub mod mp3;
pub mod mp4;
pub mod ogg;
pub mod ps;
pub mod ts;
pub mod wav;
pub mod webm;
pub mod y4m;

pub use adts::AdtsMuxer;
pub use aiff::AiffMuxer;
pub use avi::AviMuxer;
pub use checksum::{Checksum, ChecksumMuxer};
pub use dash::DashMuxer;
pub use flac::FlacMuxer;
pub use frames::FramesMuxer;
pub use hls::HlsMuxer;
pub use ivf::IvfMuxer;
pub use mkv::MkvMuxer;
pub use mp3::Mp3Muxer;
pub use flv::FlvMuxer;
pub use ogg::OggMuxer;
pub use ps::{PsKind, PsMuxer, PsOptions};
pub use ts::TsMuxer;
pub use mp4::{FragmentOptions, FragmentedMp4Muxer, Mp4Muxer};
pub use wav::WavMuxer;
pub use webm::WebmMuxer;
pub use y4m::Y4mWriter;

use crate::media::tags::ilst;
use crate::media::{Codec, Cover, Metadata, Packet, Track};
use crate::subtitle::{Format, SubtitleTrack};
use crate::Error;

/// Samples per channel at the two ends of a sound track that are not meant
/// to be heard: the encoder's delay and its padding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Trim {
    pub start: u32,
    pub end: u32,
}

/// The track of a file that holds just one, of a codec that `accept` knows.
fn only_track(
    tracks: Vec<Track>,
    file: &str,
    accept: impl Fn(Codec) -> bool,
) -> Result<Track, Error> {
    let [track] = <[Track; 1]>::try_from(tracks).map_err(|tracks| {
        Error::Mux(format!("{file} holds one track, not {}", tracks.len()))
    })?;
    if !accept(track.codec) {
        return Err(Error::Mux(format!("{file} cannot hold {}", track.codec.name())));
    }
    Ok(track)
}

/// Write compressed packets to a container.
///
/// `WebmMuxer` and `MkvMuxer` share their cluster-writing core
/// (`matroska::MatroskaMuxer`); `Mp4Muxer` and `FragmentedMp4Muxer` write
/// ISOBMFF instead, and [`WavMuxer`], [`AiffMuxer`], [`FlacMuxer`],
/// [`Mp3Muxer`], [`AdtsMuxer`] and [`OggMuxer`] write files that are only sound. [`IvfMuxer`]
/// and [`FramesMuxer`] write one track with nothing around it. `finalize`
/// stays an inherent method per muxer rather than part of this trait: it
/// consumes the muxer to report a final byte count, which is not
/// object-safe.
pub trait Muxer {
    fn write_packet(&mut self, pkt: &Packet) -> Result<(), Error>;
    fn flush(&mut self) -> Result<(), Error>;

    /// What the file is to say about itself. This comes before the first packet,
    /// for most formats have it in front. What a format has no place for is left
    /// out.
    fn set_metadata(&mut self, _metadata: Metadata) {}

    /// Whether the format has a place for subtitles stored like this.
    fn takes_subtitles(&self, _format: &Format) -> bool {
        false
    }

    /// Adds a track of subtitles with all its cues, before the first packet. The
    /// muxer puts them between the packets where they belong.
    fn add_subtitles(&mut self, track: SubtitleTrack) -> Result<(), Error> {
        Err(Error::Mux(format!("this format has no place for {} subtitles", track.format.name())))
    }

    /// Leaves out the subtitles that aren't in the file yet: it ends before their time.
    fn end_subtitles(&mut self) {}

    /// Whether the format has a place for this picture.
    fn takes_cover(&self, _cover: &Cover) -> bool {
        false
    }

    /// Whether the format has a place for other files.
    fn takes_attachments(&self) -> bool {
        false
    }
}

impl<W: std::io::Write> Muxer for WebmMuxer<W> {
    fn write_packet(&mut self, pkt: &Packet) -> Result<(), Error> {
        WebmMuxer::write_packet(self, pkt)
    }

    fn flush(&mut self) -> Result<(), Error> {
        WebmMuxer::flush(self)
    }

    fn set_metadata(&mut self, metadata: Metadata) {
        WebmMuxer::set_metadata(self, metadata);
    }

    fn takes_subtitles(&self, format: &Format) -> bool {
        WebmMuxer::takes_subtitles(self, format)
    }

    fn add_subtitles(&mut self, track: SubtitleTrack) -> Result<(), Error> {
        WebmMuxer::add_subtitles(self, track)
    }

    fn end_subtitles(&mut self) {
        WebmMuxer::end_subtitles(self);
    }

    fn takes_cover(&self, cover: &Cover) -> bool {
        WebmMuxer::takes_cover(self, cover)
    }
}

impl<W: std::io::Write> Muxer for MkvMuxer<W> {
    fn write_packet(&mut self, pkt: &Packet) -> Result<(), Error> {
        MkvMuxer::write_packet(self, pkt)
    }

    fn flush(&mut self) -> Result<(), Error> {
        MkvMuxer::flush(self)
    }

    fn set_metadata(&mut self, metadata: Metadata) {
        MkvMuxer::set_metadata(self, metadata);
    }

    fn takes_subtitles(&self, format: &Format) -> bool {
        MkvMuxer::takes_subtitles(self, format)
    }

    fn add_subtitles(&mut self, track: SubtitleTrack) -> Result<(), Error> {
        MkvMuxer::add_subtitles(self, track)
    }

    fn end_subtitles(&mut self) {
        MkvMuxer::end_subtitles(self);
    }

    fn takes_cover(&self, cover: &Cover) -> bool {
        MkvMuxer::takes_cover(self, cover)
    }

    fn takes_attachments(&self) -> bool {
        true
    }
}

impl<W: std::io::Write> Muxer for FragmentedMp4Muxer<W> {
    fn write_packet(&mut self, pkt: &Packet) -> Result<(), Error> {
        FragmentedMp4Muxer::write_packet(self, pkt)
    }

    fn flush(&mut self) -> Result<(), Error> {
        FragmentedMp4Muxer::flush(self)
    }

    fn set_metadata(&mut self, metadata: Metadata) {
        FragmentedMp4Muxer::set_metadata(self, metadata);
    }

    fn takes_cover(&self, cover: &Cover) -> bool {
        ilst::holds(cover)
    }
}

impl<W: std::io::Write> Muxer for Mp4Muxer<W> {
    fn takes_subtitles(&self, format: &Format) -> bool {
        Mp4Muxer::takes_subtitles(self, format)
    }

    fn add_subtitles(&mut self, track: SubtitleTrack) -> Result<(), Error> {
        Mp4Muxer::add_subtitles(self, track)
    }

    fn end_subtitles(&mut self) {
        Mp4Muxer::end_subtitles(self);
    }

    fn write_packet(&mut self, pkt: &Packet) -> Result<(), Error> {
        Mp4Muxer::write_packet(self, pkt)
    }

    fn flush(&mut self) -> Result<(), Error> {
        Mp4Muxer::flush(self)
    }

    fn set_metadata(&mut self, metadata: Metadata) {
        Mp4Muxer::set_metadata(self, metadata);
    }

    fn takes_cover(&self, cover: &Cover) -> bool {
        ilst::holds(cover)
    }
}

impl<W: std::io::Write + std::io::Seek> Muxer for AiffMuxer<W> {
    fn write_packet(&mut self, pkt: &Packet) -> Result<(), Error> {
        AiffMuxer::write_packet(self, pkt)
    }

    fn flush(&mut self) -> Result<(), Error> {
        AiffMuxer::flush(self)
    }

    fn set_metadata(&mut self, metadata: Metadata) {
        AiffMuxer::set_metadata(self, metadata);
    }

    fn takes_cover(&self, _cover: &Cover) -> bool {
        true
    }
}

impl<W: std::io::Write + std::io::Seek> Muxer for WavMuxer<W> {
    fn write_packet(&mut self, pkt: &Packet) -> Result<(), Error> {
        WavMuxer::write_packet(self, pkt)
    }

    fn flush(&mut self) -> Result<(), Error> {
        WavMuxer::flush(self)
    }

    fn set_metadata(&mut self, metadata: Metadata) {
        WavMuxer::set_metadata(self, metadata);
    }

    fn takes_cover(&self, _cover: &Cover) -> bool {
        true
    }
}

impl<W: std::io::Write + std::io::Seek> Muxer for FlacMuxer<W> {
    fn write_packet(&mut self, pkt: &Packet) -> Result<(), Error> {
        FlacMuxer::write_packet(self, pkt)
    }

    fn flush(&mut self) -> Result<(), Error> {
        FlacMuxer::flush(self)
    }

    fn set_metadata(&mut self, metadata: Metadata) {
        FlacMuxer::set_metadata(self, metadata);
    }

    fn takes_cover(&self, _cover: &Cover) -> bool {
        true
    }
}

impl<W: std::io::Write + std::io::Seek> Muxer for Mp3Muxer<W> {
    fn write_packet(&mut self, pkt: &Packet) -> Result<(), Error> {
        Mp3Muxer::write_packet(self, pkt)
    }

    fn flush(&mut self) -> Result<(), Error> {
        Mp3Muxer::flush(self)
    }

    fn set_metadata(&mut self, metadata: Metadata) {
        Mp3Muxer::set_metadata(self, metadata);
    }

    fn takes_cover(&self, _cover: &Cover) -> bool {
        true
    }
}

impl<W: std::io::Write> Muxer for OggMuxer<W> {
    fn write_packet(&mut self, pkt: &Packet) -> Result<(), Error> {
        OggMuxer::write_packet(self, pkt)
    }

    fn flush(&mut self) -> Result<(), Error> {
        OggMuxer::flush(self)
    }

    fn set_metadata(&mut self, metadata: Metadata) {
        OggMuxer::set_metadata(self, metadata);
    }

    fn takes_cover(&self, _cover: &Cover) -> bool {
        true
    }
}

impl<W: std::io::Write + std::io::Seek> Muxer for AviMuxer<W> {
    fn write_packet(&mut self, pkt: &Packet) -> Result<(), Error> {
        AviMuxer::write_packet(self, pkt)
    }

    fn flush(&mut self) -> Result<(), Error> {
        AviMuxer::flush(self)
    }

    fn set_metadata(&mut self, metadata: Metadata) {
        AviMuxer::set_metadata(self, metadata);
    }
}

impl<W: std::io::Write + std::io::Seek> Muxer for FlvMuxer<W> {
    fn write_packet(&mut self, pkt: &Packet) -> Result<(), Error> {
        FlvMuxer::write_packet(self, pkt)
    }

    fn flush(&mut self) -> Result<(), Error> {
        FlvMuxer::flush(self)
    }
}

impl<W: std::io::Write> Muxer for AdtsMuxer<W> {
    fn write_packet(&mut self, pkt: &Packet) -> Result<(), Error> {
        AdtsMuxer::write_packet(self, pkt)
    }

    fn flush(&mut self) -> Result<(), Error> {
        AdtsMuxer::flush(self)
    }
}

impl<W: std::io::Write> Muxer for FramesMuxer<W> {
    fn write_packet(&mut self, pkt: &Packet) -> Result<(), Error> {
        FramesMuxer::write_packet(self, pkt)
    }

    fn flush(&mut self) -> Result<(), Error> {
        FramesMuxer::flush(self)
    }
}

impl<W: std::io::Write + std::io::Seek> Muxer for IvfMuxer<W> {
    fn write_packet(&mut self, pkt: &Packet) -> Result<(), Error> {
        IvfMuxer::write_packet(self, pkt)
    }

    fn flush(&mut self) -> Result<(), Error> {
        IvfMuxer::flush(self)
    }
}
