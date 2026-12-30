//! WebM muxer: [`super::matroska::MatroskaMuxer`] restricted to WebM-legal
//! codecs, with the `"webm"` DocType browsers require.

use super::matroska::MatroskaMuxer;
use crate::media::{Codec, Cover, Metadata, Packet, Track, TrackId};
use crate::subtitle::{Format, SubtitleTrack};
use crate::Error;
use std::io::{Seek, Write};
use std::time::Duration;

pub struct WebmMuxer<W: Write>(MatroskaMuxer<W>);

impl<W: Write> WebmMuxer<W> {
    /// Write the EBML header and track headers.
    ///
    /// Fails on any track WebM cannot legally carry, so an invalid file is
    /// never created in the first place.
    pub fn new(out: W, tracks: Vec<Track>) -> Result<Self, Error> {
        Self::with_delays(out, tracks, Vec::new())
    }

    /// The same, for sound tracks that start with samples which are not meant
    /// to be heard: how many per channel. On those tracks a packet's time is
    /// the one to be stored, later by the delay than when the packet starts.
    pub fn with_delays(
        out: W,
        tracks: Vec<Track>,
        delays: Vec<(TrackId, u32)>,
    ) -> Result<Self, Error> {
        Ok(WebmMuxer(MatroskaMuxer::new(
            out,
            tracks,
            delays,
            "webm",
            &Codec::webm_legal,
        )?))
    }

    /// A file that has no tracks but the subtitles that are added to it.
    pub fn only_subtitles(out: W) -> Result<Self, Error> {
        let muxer = MatroskaMuxer::with_any(out, Vec::new(), Vec::new(), "webm", &|_| true)?;
        Ok(WebmMuxer(muxer))
    }

    /// What the file is to say about itself. Has to come before the first packet.
    pub fn set_metadata(&mut self, about: Metadata) {
        self.0.set_metadata(about);
    }

    /// Whether the file can have subtitles in this format.
    pub fn takes_subtitles(&self, format: &Format) -> bool {
        self.0.takes_subtitles(format)
    }

    /// Adds a track of subtitles. Has to come before the first packet.
    pub fn add_subtitles(&mut self, track: SubtitleTrack) -> Result<(), Error> {
        self.0.add_subtitles(track)
    }

    /// Leaves out the subtitles that aren't in the file yet: it ends before their time.
    pub fn end_subtitles(&mut self) {
        self.0.end_subtitles();
    }

    /// Whether the file has a place for this cover.
    pub fn takes_cover(&self, _: &Cover) -> bool {
        self.0.takes_covers()
    }

    /// Append the last packet of a sound track that ends with `padding`
    /// samples per channel which are not meant to be heard.
    pub fn write_last_packet(&mut self, pkt: &Packet, padding: u32) -> Result<(), Error> {
        self.0.write_last_packet(pkt, padding)
    }

    /// Append a packet.
    ///
    /// Starts a new cluster on a video keyframe, or when the current cluster
    /// has run long, so every cluster begins at a seekable point.
    pub fn write_packet(&mut self, pkt: &Packet) -> Result<(), Error> {
        self.0.write_packet(pkt)
    }

    /// Flush the open cluster so everything written so far is durable.
    pub fn flush(&mut self) -> Result<(), Error> {
        self.0.flush()
    }

    /// Close the file and report its size.
    pub fn finalize(self) -> Result<u64, Error> {
        self.0.finalize()
    }

    /// Bytes on disk plus whatever is buffered in the open cluster.
    pub fn bytes_written(&self) -> u64 {
        self.0.bytes_written()
    }

    /// Media duration seen so far.
    pub fn media_duration(&self) -> Duration {
        self.0.media_duration()
    }
}

impl<W: Write + Seek> WebmMuxer<W> {
    /// Write an index and the length as well, which are only known at the end:
    /// [`Self::finalize`] goes back for that. Without it, as for a pipe, players
    /// don't see how long the file is and find a place in it slowly. Call this
    /// before the first packet.
    pub fn with_index(self) -> Self {
        WebmMuxer(self.0.with_index())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media::{Display, Packet, PixelAspect, TrackKind};

    const CLUSTER_ID: [u8; 4] = [0x1F, 0x43, 0xB6, 0x75];

    fn video_track() -> Track {
        Track {
            id: TrackId(1),
            codec: Codec::Av1,
            kind: TrackKind::Video {
                width: 1920,
                height: 1080,
                display: Display::default(),
            },
            extra_data: vec![],
        }
    }

    fn pkt(ms: u64, key: bool) -> Packet {
        Packet {
            track: TrackId(1),
            pts: Duration::from_millis(ms),
            keyframe: key,
            data: bytes::Bytes::from_static(&[0x01, 0x02, 0x03]),
        }
    }

    fn drain(mut m: WebmMuxer<Vec<u8>>) -> Vec<u8> {
        m.flush().unwrap();
        m.0.into_writer()
    }

    fn count_clusters(out: &[u8]) -> usize {
        out.windows(4).filter(|w| *w == CLUSTER_ID).count()
    }

    #[test]
    fn writes_recognisable_webm_header() {
        let out = drain(WebmMuxer::new(Vec::new(), vec![video_track()]).unwrap());
        assert_eq!(&out[..4], &[0x1A, 0x45, 0xDF, 0xA3], "EBML magic");
        // The "webm" doctype is what makes browsers accept the file.
        assert!(out.windows(4).any(|w| w == b"webm"));
    }

    #[test]
    fn segment_size_is_unknown_while_live() {
        let out = drain(WebmMuxer::new(Vec::new(), vec![video_track()]).unwrap());
        let seg = out
            .windows(4)
            .position(|w| w == [0x18, 0x53, 0x80, 0x67])
            .expect("segment element");
        assert_eq!(&out[seg + 4..seg + 12], &crate::mux::ebml::UNKNOWN_SIZE);
    }

    #[test]
    fn rejects_codecs_webm_cannot_carry() {
        let t = Track {
            id: TrackId(1),
            codec: Codec::H264,
            kind: TrackKind::Video {
                width: 640,
                height: 480,
                display: Display::default(),
            },
            extra_data: vec![],
        };
        match WebmMuxer::new(Vec::new(), vec![t]) {
            Err(Error::Mux(_)) => {}
            Err(e) => panic!("wrong error: {e:?}"),
            Ok(_) => panic!("H.264 must be rejected: WebM cannot carry it"),
        }
    }

    #[test]
    fn rejects_opus_without_opushead() {
        let t = Track {
            id: TrackId(2),
            codec: Codec::Opus,
            kind: TrackKind::Audio {
                sample_rate: 48000,
                channels: 2,
            },
            extra_data: vec![],
        };
        assert!(WebmMuxer::new(Vec::new(), vec![t]).is_err());
    }

    #[test]
    fn keyframe_opens_a_new_cluster() {
        let mut m = WebmMuxer::new(Vec::new(), vec![video_track()]).unwrap();
        m.write_packet(&pkt(0, true)).unwrap();
        m.write_packet(&pkt(40, false)).unwrap();
        m.write_packet(&pkt(80, true)).unwrap();
        assert_eq!(count_clusters(&drain(m)), 2);
    }

    #[test]
    fn long_gop_is_split_before_block_offsets_overflow() {
        let mut m = WebmMuxer::new(Vec::new(), vec![video_track()]).unwrap();
        // A camera with a 60s GOP sends no keyframe for a minute. Without the
        // duration cap this would overflow the i16 block offset.
        for i in 0..600 {
            m.write_packet(&pkt(i * 100, i == 0)).unwrap();
        }
        assert!(count_clusters(&drain(m)) >= 12, "expected periodic splits");
    }

    #[test]
    fn tracks_are_required() {
        assert!(WebmMuxer::new(Vec::new(), vec![]).is_err());
    }

    #[test]
    fn reports_media_duration_and_size() {
        let mut m = WebmMuxer::new(Vec::new(), vec![video_track()]).unwrap();
        m.write_packet(&pkt(0, true)).unwrap();
        m.write_packet(&pkt(1000, false)).unwrap();
        assert_eq!(m.media_duration(), Duration::from_millis(1000));
        assert!(m.bytes_written() > 0);
    }

    #[test]
    fn webm_writes_display_size_pixels_for_40_33_at_352x288() {
        let mut track = video_track();
        if let TrackKind::Video {
            width,
            height,
            display,
        } = &mut track.kind
        {
            *width = 352;
            *height = 288;
            display.pixel_aspect = PixelAspect::new(40, 33).unwrap();
        }
        let mut m = WebmMuxer::new(Vec::new(), vec![track]).unwrap();
        m.write_packet(&pkt(0, true)).unwrap();
        let out = drain(m);
        // DisplayWidth 427 = 0x1AB, DisplayHeight 288 = 0x120.
        for pattern in [
            &[0x54, 0xB0, 0x82, 0x01, 0xAB][..],
            &[0x54, 0xBA, 0x82, 0x01, 0x20][..],
        ] {
            assert!(
                out.windows(pattern.len()).any(|w| w == pattern),
                "missing {pattern:?}"
            );
        }
        // WebM has no DisplayUnit.
        assert!(!out.windows(2).any(|w| w == [0x54, 0xB2]));
    }
}
