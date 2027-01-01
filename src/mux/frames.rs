//! Writing files that are one track's frames and nothing else: H.264 and
//! H.265 as Annex B (`.h264`, `.hevc`), MPEG-1, MPEG-2 (`.m2v`) and MPEG-4 Part 2 as
//! they are, sound whose frames say themselves what they are (`.mp2`, `.ac3`, `.eac3`,
//! `.dts`), samples of sound, and picture files one behind the other (`.mjpeg`).

use std::borrow::Cow;
use std::io::Write;

use crate::codec::ac3::PacketInfo;
use crate::codec::dts;
use crate::codec::mp3::FrameHeader;
use crate::codec::mpeg2::header::start as mpeg2;
use crate::codec::mpeg4::stream as mpeg4;
use crate::media::{Codec, Packet, Track};
use crate::Error;

use super::only_track;
use super::ts::track::Pictures;

/// A packet of MPEG-1 or MPEG-2 video, for which a key picture gets the sequence
/// header in front if it has none. Nothing can be decoded without it.
pub(super) fn with_sequence_header<'a>(header: &[u8], packet: &'a Packet) -> Cow<'a, [u8]> {
    if !packet.keyframe || packet.data.starts_with(&[0, 0, 1, mpeg2::SEQUENCE]) {
        return Cow::Borrowed(&packet.data);
    }
    [header, &packet.data].concat().into()
}

/// Writes the frames of one track, one behind the other.
///
/// Such a file has no times: a reader gets those of pictures from a frame
/// rate, and those of sound from how long the frames are.
pub struct FramesMuxer<W: Write> {
    out: W,
    track: Track,
    /// For pictures, what puts them behind start codes.
    pictures: Option<Pictures>,
    bytes_written: u64,
}

impl<W: Write> FramesMuxer<W> {
    pub fn new(out: W, tracks: Vec<Track>) -> Result<Self, Error> {
        let track = only_track(tracks, "a file of bare frames", |codec| {
            matches!(
                codec,
                Codec::H264
                    | Codec::H265
                    | Codec::Mpeg4
                    | Codec::Mpeg1Video
                    | Codec::Mpeg2Video
                    | Codec::Mp2
                    | Codec::Ac3
                    | Codec::Eac3
                    | Codec::DTS
                    | Codec::Pcm(_)
                    | Codec::Pcmu
                    | Codec::Pcma
            ) || codec.is_picture()
        })?;
        let pictures = match track.codec {
            Codec::H264 | Codec::H265 => Some(Pictures::new(&track)?),
            _ => None,
        };
        Ok(FramesMuxer { out, track, pictures, bytes_written: 0 })
    }

    pub fn write_packet(&mut self, packet: &Packet) -> Result<(), Error> {
        if packet.track != self.track.id {
            return Err(Error::Mux(format!("unknown track {:?}", packet.track)));
        }
        let data = match &mut self.pictures {
            Some(pictures) => Cow::Owned(pictures.bare_access_unit(packet)?),
            None if self.track.codec == Codec::Mpeg4 => {
                mpeg4::with_headers(&self.track.extra_data, &packet.data, packet.keyframe)
            }
            None if self.track.codec.is_video() => {
                with_sequence_header(&self.track.extra_data, packet)
            }
            None => {
                let is_frame = match self.track.codec {
                    Codec::Pcm(_) | Codec::Pcmu | Codec::Pcma => true,
                    codec if codec.is_picture() => !packet.data.is_empty(),
                    Codec::Mp2 => FrameHeader::parse(&packet.data).is_some(),
                    Codec::DTS => dts::PacketInfo::read(&packet.data).is_some(),
                    _ => PacketInfo::read(&packet.data).is_some(),
                };
                if !is_frame {
                    return Err(Error::Mux(format!(
                        "the {} packet at {:?} does not start with a frame",
                        self.track.codec.name(),
                        packet.pts
                    )));
                }
                Cow::Borrowed(&packet.data[..])
            }
        };
        self.out.write_all(&data)?;
        self.bytes_written += data.len() as u64;
        Ok(())
    }

    pub fn flush(&mut self) -> Result<(), Error> {
        self.out.flush()?;
        Ok(())
    }

    /// Close the file and report its size.
    pub fn finalize(mut self) -> Result<u64, Error> {
        if matches!(self.track.codec, Codec::Mpeg1Video | Codec::Mpeg2Video) {
            let end = [0, 0, 1, mpeg2::SEQUENCE_END];
            self.out.write_all(&end)?;
            self.bytes_written += end.len() as u64;
        }
        self.out.flush()?;
        Ok(self.bytes_written)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::h264::annexb::nal_units;
    use crate::demux::{Ac3Demuxer, AnnexBDemuxer, Demuxer, Mp4Demuxer, MpegAudioDemuxer};

    fn copy(mut demuxer: impl Demuxer) -> Vec<u8> {
        let track = demuxer.tracks()[0].clone();
        let id = track.id;
        let mut out = Vec::new();
        let mut muxer = FramesMuxer::new(&mut out, vec![track]).unwrap();
        while let Some(packet) = demuxer.read_packet().unwrap() {
            if packet.track == id {
                muxer.write_packet(&packet).unwrap();
            }
        }
        let size = muxer.finalize().unwrap();
        assert_eq!(size, out.len() as u64);
        out
    }

    #[test]
    fn frames_of_sound_are_copied_as_they_are() {
        let mp2 = include_bytes!("../../tests/fixtures/mp2-stereo-48k.mp2");
        assert!(copy(MpegAudioDemuxer::new(mp2).unwrap()) == mp2);
        let ac3 = include_bytes!("../../tests/fixtures/ac3-noise-stereo-32k.ac3");
        let whole = Ac3Demuxer::from_bytes(bytes::Bytes::from_static(ac3)).unwrap();
        assert!(copy(whole) == ac3);
    }

    #[test]
    fn pictures_from_an_mp4_get_start_codes_and_parameter_sets() {
        let mp4 = include_bytes!("../../tests/fixtures/x264-352x288-bframes.mp4");
        let count = |data: &[u8], kind: u8| {
            nal_units(data).filter(|nal| nal.first().is_some_and(|b| b & 0x1f == kind)).count()
        };
        let mut source = Mp4Demuxer::new(mp4).unwrap();
        let mut times = Vec::new();
        let mut keys = 0;
        while let Some(packet) = source.read_packet().unwrap() {
            times.push(packet.pts);
            keys += usize::from(packet.keyframe);
        }
        let stream = copy(Mp4Demuxer::new(mp4).unwrap());
        // An access unit delimiter is for transport streams.
        let kinds = [5, 7, 8, 9].map(|kind| count(&stream, kind));
        assert_eq!(kinds, [keys, keys, keys, 0]);

        // The order in which the pictures are shown is in them.
        let mut reader = AnnexBDemuxer::new(&stream, 30).unwrap();
        let again: Vec<_> =
            std::iter::from_fn(|| reader.read_packet().unwrap()).map(|p| p.pts).collect();
        let ranks = |times: &[std::time::Duration]| {
            let rank = |time| times.iter().filter(|&other| other < time).count();
            times.iter().map(rank).collect::<Vec<_>>()
        };
        assert_eq!(ranks(&again), ranks(&times));
        // Once more changes nothing.
        assert!(copy(AnnexBDemuxer::new(&stream, 30).unwrap()) == stream);
    }

    #[test]
    fn what_is_no_frame_is_refused() {
        let mp2 = include_bytes!("../../tests/fixtures/mp2-stereo-48k.mp2");
        let mut demuxer = MpegAudioDemuxer::new(mp2).unwrap();
        let mut muxer = FramesMuxer::new(Vec::new(), demuxer.tracks().to_vec()).unwrap();
        let mut packet = demuxer.read_packet().unwrap().unwrap();
        packet.data = bytes::Bytes::from_static(b"no frame at all");
        let error = muxer.write_packet(&packet).unwrap_err().to_string();
        assert!(error.contains("does not start with a frame"), "{error}");

        let mut track = demuxer.tracks()[0].clone();
        track.codec = Codec::Opus;
        assert!(FramesMuxer::new(Vec::new(), vec![track]).is_err());
    }
}
