pub mod adts;
pub mod ebml;
pub mod flac;
pub mod hls;
pub mod images;
pub(crate) mod matroska;
pub mod mkv;
pub mod mp3;
pub mod mp4;
pub mod ts;
pub mod wav;
pub mod webm;
pub mod y4m;

pub use adts::AdtsMuxer;
pub use flac::FlacMuxer;
pub use hls::HlsMuxer;
pub use mkv::MkvMuxer;
pub use mp3::Mp3Muxer;
pub use ts::TsMuxer;
pub use mp4::{FragmentOptions, FragmentedMp4Muxer, Mp4Muxer};
pub use wav::WavMuxer;
pub use webm::WebmMuxer;
pub use y4m::Y4mWriter;

use crate::media::{Codec, Packet, Track};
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
/// ISOBMFF instead, and [`WavMuxer`], [`FlacMuxer`], [`Mp3Muxer`] and
/// [`AdtsMuxer`] write files that are only sound. `finalize`
/// stays an inherent method per muxer rather than part of this trait: it
/// consumes the muxer to report a final byte count, which is not
/// object-safe.
pub trait Muxer {
    fn write_packet(&mut self, pkt: &Packet) -> Result<(), Error>;
    fn flush(&mut self) -> Result<(), Error>;
}

impl<W: std::io::Write> Muxer for WebmMuxer<W> {
    fn write_packet(&mut self, pkt: &Packet) -> Result<(), Error> {
        WebmMuxer::write_packet(self, pkt)
    }

    fn flush(&mut self) -> Result<(), Error> {
        WebmMuxer::flush(self)
    }
}

impl<W: std::io::Write> Muxer for MkvMuxer<W> {
    fn write_packet(&mut self, pkt: &Packet) -> Result<(), Error> {
        MkvMuxer::write_packet(self, pkt)
    }

    fn flush(&mut self) -> Result<(), Error> {
        MkvMuxer::flush(self)
    }
}

impl<W: std::io::Write> Muxer for FragmentedMp4Muxer<W> {
    fn write_packet(&mut self, pkt: &Packet) -> Result<(), Error> {
        FragmentedMp4Muxer::write_packet(self, pkt)
    }

    fn flush(&mut self) -> Result<(), Error> {
        FragmentedMp4Muxer::flush(self)
    }
}

impl<W: std::io::Write> Muxer for Mp4Muxer<W> {
    fn write_packet(&mut self, pkt: &Packet) -> Result<(), Error> {
        Mp4Muxer::write_packet(self, pkt)
    }

    fn flush(&mut self) -> Result<(), Error> {
        Mp4Muxer::flush(self)
    }
}

impl<W: std::io::Write + std::io::Seek> Muxer for WavMuxer<W> {
    fn write_packet(&mut self, pkt: &Packet) -> Result<(), Error> {
        WavMuxer::write_packet(self, pkt)
    }

    fn flush(&mut self) -> Result<(), Error> {
        WavMuxer::flush(self)
    }
}

impl<W: std::io::Write + std::io::Seek> Muxer for FlacMuxer<W> {
    fn write_packet(&mut self, pkt: &Packet) -> Result<(), Error> {
        FlacMuxer::write_packet(self, pkt)
    }

    fn flush(&mut self) -> Result<(), Error> {
        FlacMuxer::flush(self)
    }
}

impl<W: std::io::Write + std::io::Seek> Muxer for Mp3Muxer<W> {
    fn write_packet(&mut self, pkt: &Packet) -> Result<(), Error> {
        Mp3Muxer::write_packet(self, pkt)
    }

    fn flush(&mut self) -> Result<(), Error> {
        Mp3Muxer::flush(self)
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
