//! Matroska (`.mkv`) muxer: [`MatroskaMuxer`] with the full Matroska codec
//! list rather than WebM's restricted subset — H.264 in particular, which is
//! what the `-c copy` remux path exists for.

use super::matroska::MatroskaMuxer;
use crate::media::{Codec, Cover, Metadata, Packet, Track, TrackId};
use crate::subtitle::{Format, SubtitleTrack};
use crate::Error;
use std::io::{Seek, Write};
use std::time::Duration;

pub struct MkvMuxer<W: Write>(MatroskaMuxer<W>);

impl<W: Write> MkvMuxer<W> {
    /// Write the EBML header and track headers.
    ///
    /// Fails on any track with no Matroska `CodecID` at all (see
    /// [`Codec::matroska_id`]); everything that has one is accepted.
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
        Ok(MkvMuxer(MatroskaMuxer::new(
            out,
            tracks,
            delays,
            "matroska",
            &|c: Codec| c.matroska_id().is_some(),
        )?))
    }

    /// A file that has no tracks but the subtitles that are added to it.
    pub fn only_subtitles(out: W) -> Result<Self, Error> {
        let muxer = MatroskaMuxer::with_any(out, Vec::new(), Vec::new(), "matroska", &|_| true)?;
        Ok(MkvMuxer(muxer))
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

    pub fn write_packet(&mut self, pkt: &Packet) -> Result<(), Error> {
        self.0.write_packet(pkt)
    }

    pub fn flush(&mut self) -> Result<(), Error> {
        self.0.flush()
    }

    pub fn finalize(self) -> Result<u64, Error> {
        self.0.finalize()
    }

    pub fn bytes_written(&self) -> u64 {
        self.0.bytes_written()
    }

    pub fn media_duration(&self) -> Duration {
        self.0.media_duration()
    }
}

impl<W: Write + Seek> MkvMuxer<W> {
    /// Write an index and the length as well, which are only known at the end:
    /// [`Self::finalize`] goes back for that. Without it, as for a pipe, players
    /// don't see how long the file is and find a place in it slowly. Call this
    /// before the first packet.
    pub fn with_index(self) -> Self {
        MkvMuxer(self.0.with_index())
    }
}

#[cfg(test)]
impl<W: Write> MkvMuxer<W> {
    /// Unwrap the writer for `demux::mkv`'s round-trip tests. Test-only: the
    /// muxer itself never exposes the raw bytes it writes.
    pub fn into_writer_for_test(self) -> W {
        self.0.into_writer()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media::{Colour, Display, Packet, PixelAspect, Rotation, TrackKind};

    fn h264_track() -> Track {
        Track {
            id: TrackId(1),
            codec: Codec::H264,
            kind: TrackKind::Video {
                width: 1920,
                height: 1080,
                display: Display::default(),
            },
            extra_data: vec![0x00, 0x00, 0x00, 0x01, 0x67],
        }
    }

    fn pkt(ms: u64, key: bool) -> Packet {
        Packet {
            track: TrackId(1),
            pts: Duration::from_millis(ms),
            keyframe: key,
            data: bytes::Bytes::from_static(&[0xAA, 0xBB]),
        }
    }

    fn drain(mut m: MkvMuxer<Vec<u8>>) -> Vec<u8> {
        m.flush().unwrap();
        m.0.into_writer()
    }

    fn avcc_extra(aspect: Option<(u16, u16)>) -> Vec<u8> {
        use crate::codec::h264::{annexb::test_sps::sps_stream_with_aspect, avcc};
        let mut sets =
            sps_stream_with_aspect(Some((false, Some((1, 1, 1)))), aspect);
        sets.extend_from_slice(&[0, 0, 0, 1, 0x68, 0xCE]);
        avcc::parameter_set_record(&sets).unwrap()
    }

    fn track_with_extra(extra_data: Vec<u8>) -> Track {
        Track {
            id: TrackId(1),
            codec: Codec::H264,
            kind: TrackKind::Video {
                width: 352,
                height: 288,
                display: Display::default(),
            },
            extra_data,
        }
    }

    #[test]
    fn writes_a_matroska_doctype() {
        let out = drain(MkvMuxer::new(Vec::new(), vec![h264_track()]).unwrap());
        assert_eq!(&out[..4], &[0x1A, 0x45, 0xDF, 0xA3], "EBML magic");
        assert!(out.windows(8).any(|w| w == b"matroska"));
    }

    #[test]
    fn accepts_h264_which_webm_rejects() {
        assert!(MkvMuxer::new(Vec::new(), vec![h264_track()]).is_ok());
    }

    #[test]
    fn round_trips_packets_through_a_cluster() {
        let mut m = MkvMuxer::new(Vec::new(), vec![h264_track()]).unwrap();
        m.write_packet(&pkt(0, true)).unwrap();
        m.write_packet(&pkt(40, false)).unwrap();
        let out = drain(m);
        assert!(out.windows(4).any(|w| w == [0x1F, 0x43, 0xB6, 0x75]));
    }

    #[test]
    fn plain_files_keep_doc_type_version_2_and_write_no_colour_or_projection() {
        let out = drain(MkvMuxer::new(Vec::new(), vec![h264_track()]).unwrap());
        assert!(
            out.windows(4).any(|w| w == [0x42, 0x87, 0x81, 0x02]),
            "DocTypeVersion 2"
        );
        assert!(!out.windows(2).any(|w| w == [0x55, 0xB0]), "no Colour");
        assert!(!out.windows(2).any(|w| w == [0x76, 0x70]), "no Projection");
    }

    #[test]
    fn projection_roll_counts_the_opposite_way_in_files() {
        let cases = [
            (Rotation::Clockwise90, -90.0f64),
            (Rotation::Half, 180.0),
            (Rotation::Clockwise270, 90.0),
        ];
        for (rotation, roll) in cases {
            let mut track = h264_track();
            if let TrackKind::Video { display, .. } = &mut track.kind {
                *display = Display {
                    rotation,
                    colour: Colour::default(),
                    pixel_aspect: PixelAspect::SQUARE,
                };
            }
            let mut m = MkvMuxer::new(Vec::new(), vec![track]).unwrap();
            m.write_packet(&pkt(0, true)).unwrap();
            let out = drain(m);
            let mut expected = vec![0x76, 0x75, 0x88];
            expected.extend_from_slice(&roll.to_be_bytes());
            assert!(
                out.windows(expected.len()).any(|w| w == expected),
                "roll {roll} for {rotation:?}"
            );
            assert!(
                out.windows(4).any(|w| w == [0x42, 0x87, 0x81, 0x04]),
                "DocTypeVersion 4"
            );
        }
    }

    #[test]
    fn rejects_a_codec_with_no_matroska_codec_id() {
        let t = Track {
            id: TrackId(2),
            codec: Codec::Bmp,
            kind: TrackKind::Audio {
                sample_rate: 8000,
                channels: 1,
            },
            extra_data: vec![],
        };
        assert!(MkvMuxer::new(Vec::new(), vec![t]).is_err());
    }

    #[test]
    fn matroska_round_trips_keep_16_11_and_40_33_pixel_aspects() {
        use crate::demux::{Demuxer, MkvDemuxer};
        for aspect in [
            PixelAspect::new(16, 11).unwrap(),
            PixelAspect::new(40, 33).unwrap(),
        ] {
            let mut track = h264_track();
            if let TrackKind::Video { display, .. } = &mut track.kind {
                display.pixel_aspect = aspect;
            }
            let mut m = MkvMuxer::new(Vec::new(), vec![track]).unwrap();
            m.write_packet(&pkt(0, true)).unwrap();
            let out = drain(m);
            let demux = MkvDemuxer::new(&out).unwrap();
            let got = match &demux.tracks()[0].kind {
                TrackKind::Video { display, .. } => display.pixel_aspect,
                TrackKind::Audio { .. } => panic!("expected video"),
            };
            assert_eq!(got, aspect);
        }
    }

    #[test]
    fn a_square_track_with_a_non_square_sps_gets_its_picture_shape() {
        let track = track_with_extra(avcc_extra(Some((16, 11))));
        let mut m = MkvMuxer::new(Vec::new(), vec![track]).unwrap();
        m.write_packet(&pkt(0, true)).unwrap();
        let out = drain(m);
        for pattern in [
            &[0x54, 0xB0, 0x81, 0x0B][..], // DisplayWidth 11
            &[0x54, 0xBA, 0x81, 0x09][..], // DisplayHeight 9
            &[0x54, 0xB2, 0x81, 0x03][..], // DisplayUnit 3
        ] {
            assert!(
                out.windows(pattern.len()).any(|w| w == pattern),
                "missing {pattern:?}"
            );
        }
    }

    #[test]
    fn a_square_track_with_a_square_or_silent_sps_writes_no_display_size() {
        for aspect in [Some((1, 1)), None] {
            let track = track_with_extra(avcc_extra(aspect));
            let mut m = MkvMuxer::new(Vec::new(), vec![track]).unwrap();
            m.write_packet(&pkt(0, true)).unwrap();
            let out = drain(m);
            for element in [[0x54, 0xB0], [0x54, 0xBA], [0x54, 0xB2]] {
                assert!(
                    !out.windows(2).any(|w| w == element),
                    "unexpected {element:?} for {aspect:?} SPS"
                );
            }
        }
    }
    #[test]
    fn delay_and_padding_come_back_as_what_is_heard() {
        use crate::demux::{Demuxer, MkvDemuxer};
        let track = Track {
            id: TrackId(1),
            codec: Codec::Mp3,
            kind: TrackKind::Audio {
                sample_rate: 44_100,
                channels: 2,
            },
            extra_data: vec![],
        };
        let frame = |n: u64| Packet {
            track: TrackId(1),
            pts: crate::audio::frames_to_time(n * 1152, 44_100),
            keyframe: true,
            data: bytes::Bytes::from_static(&[0xff, 0xfb, 0x90, 0x64]),
        };
        for end in [0, 1, 407, 5000] {
            let mut m =
                MkvMuxer::with_delays(Vec::new(), vec![track.clone()], vec![(TrackId(1), 1105)])
                    .unwrap();
            for n in 0..9 {
                m.write_packet(&frame(n)).unwrap();
            }
            m.write_last_packet(&frame(9), end).unwrap();
            let demuxer = MkvDemuxer::new(&drain(m)).unwrap();
            let audible = demuxer.audible(TrackId(1));
            let clock = crate::audio::SampleClock::new(44_100, Duration::ZERO);
            assert_eq!(clock.sample_at(audible.from), 1105);
            let heard = audible.to.map(|to| clock.sample_at(to));
            assert_eq!(heard, (end > 0).then_some(11_520 - i64::from(end)));
        }
    }

    #[test]
    fn layer_1_is_refused() {
        let track = Track {
            id: TrackId(1),
            codec: Codec::Mp2,
            kind: TrackKind::Audio {
                sample_rate: 44_100,
                channels: 2,
            },
            extra_data: vec![],
        };
        let mut m = MkvMuxer::new(Vec::new(), vec![track]).unwrap();
        let layer_1 = Packet {
            data: bytes::Bytes::from_static(&[0xff, 0xff, 0x40, 0]),
            ..pkt(0, true)
        };
        assert!(m.write_packet(&layer_1).is_err());
    }
}
