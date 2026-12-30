//! Writing IVF, the simple file that VP8, VP9 and AV1 encoders give: a 32-byte
//! header, then every frame behind its size and time.

use std::io::{Seek, SeekFrom, Write};

use bytes::Bytes;

use crate::demux::av1;
use crate::media::{Codec, Packet, Track, TrackKind};
use crate::Error;

use super::mp4::av1::{is_record, without_temporal_delimiters};
use super::only_track;

/// Where the header has the number of frames.
const COUNT_AT: u64 = 24;
/// Times are in units of a nanosecond, as packets have them, so none is
/// rounded.
const UNITS_PER_SECOND: u32 = 1_000_000_000;
/// An OBU that says that a new temporal unit starts.
const TEMPORAL_DELIMITER: [u8; 2] = [0x12, 0];

pub struct IvfMuxer<W: Write + Seek> {
    out: W,
    track: Track,
    /// Where in `out` the file starts, if `out` can go back to it.
    origin: Option<u64>,
    frames: u32,
    bytes_written: u64,
}

impl<W: Write + Seek> IvfMuxer<W> {
    pub fn new(mut out: W, tracks: Vec<Track>) -> Result<Self, Error> {
        let origin = out.stream_position()?;
        Self::with_origin(out, tracks, Some(origin))
    }

    /// For an output that can't go back, such as a pipe. The header says 0
    /// frames, which readers don't rely on.
    pub fn new_stream(out: W, tracks: Vec<Track>) -> Result<Self, Error> {
        Self::with_origin(out, tracks, None)
    }

    fn with_origin(mut out: W, tracks: Vec<Track>, origin: Option<u64>) -> Result<Self, Error> {
        let track = only_track(tracks, "an IVF file", |codec| {
            matches!(codec, Codec::Vp8 | Codec::Vp9 | Codec::Av1)
        })?;
        let TrackKind::Video { width, height, .. } = track.kind else {
            return Err(Error::Mux("an IVF file needs a video track".into()));
        };
        let side = |length: u32| {
            u16::try_from(length)
                .map_err(|_| Error::Mux(format!("a picture side of {length} is too long for IVF")))
        };
        let mut header = b"DKIF\0\0\x20\0".to_vec();
        header.extend_from_slice(match track.codec {
            Codec::Av1 => b"AV01",
            Codec::Vp8 => b"VP80",
            _ => b"VP90",
        });
        header.extend_from_slice(&side(width)?.to_le_bytes());
        header.extend_from_slice(&side(height)?.to_le_bytes());
        header.extend_from_slice(&UNITS_PER_SECOND.to_le_bytes());
        header.extend_from_slice(&1u32.to_le_bytes());
        header.extend_from_slice(&[0; 8]);
        out.write_all(&header)?;
        Ok(IvfMuxer { out, track, origin, frames: 0, bytes_written: header.len() as u64 })
    }

    pub fn write_packet(&mut self, packet: &Packet) -> Result<(), Error> {
        if packet.track != self.track.id {
            return Err(Error::Mux(format!("unknown track {:?}", packet.track)));
        }
        let parts = if self.track.codec == Codec::Av1 {
            temporal_unit(&self.track, packet, self.frames == 0)
        } else {
            [Bytes::new(), Bytes::new(), packet.data.clone()]
        };
        let size: usize = parts.iter().map(Bytes::len).sum();
        let size = u32::try_from(size)
            .map_err(|_| Error::Mux("a frame of 4 GB or more doesn't fit in IVF".into()))?;
        let time = packet.pts.as_nanos() as u64; // 584 years
        self.out.write_all(&size.to_le_bytes())?;
        self.out.write_all(&time.to_le_bytes())?;
        for part in &parts {
            self.out.write_all(part)?;
        }
        self.frames = self.frames.saturating_add(1);
        self.bytes_written += 12 + u64::from(size);
        Ok(())
    }

    pub fn flush(&mut self) -> Result<(), Error> {
        self.out.flush()?;
        Ok(())
    }

    /// Fill in the number of frames, close the file and report its size.
    pub fn finalize(mut self) -> Result<u64, Error> {
        if let Some(origin) = self.origin {
            self.out.seek(SeekFrom::Start(origin + COUNT_AT))?;
            self.out.write_all(&self.frames.to_le_bytes())?;
            self.out.seek(SeekFrom::Start(origin + self.bytes_written))?;
        }
        self.out.flush()?;
        Ok(self.bytes_written)
    }
}

/// A packet of AV1 as a whole unit: with the delimiter, and with the sequence
/// header if it `needs_header`, both of which MP4 and Matroska may leave out.
pub(super) fn temporal_unit(track: &Track, packet: &Packet, needs_header: bool) -> [Bytes; 3] {
    let record = &track.extra_data;
    let is_missing = needs_header && is_record(record) && av1::setup(&packet.data).is_none();
    let header = if is_missing { &record[4..] } else { &[] };
    [
        Bytes::from_static(&TEMPORAL_DELIMITER),
        Bytes::copy_from_slice(header),
        without_temporal_delimiters(&packet.data),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demux::ivf::IvfReader;
    use crate::demux::{Demuxer, Mp4Demuxer};
    use std::io::Cursor;

    const AV1: &[u8] = include_bytes!("../../tests/fixtures/mp4-av1-opus.mp4");
    const VP9: &[u8] = include_bytes!("../../tests/fixtures/mp4-vp9.mp4");

    fn source(file: &[u8]) -> (Track, Vec<Packet>) {
        let mut demuxer = Mp4Demuxer::new(file).unwrap();
        let track = demuxer.tracks()[0].clone();
        let packets = std::iter::from_fn(|| demuxer.read_packet().unwrap());
        let packets = packets.filter(|packet| packet.track == track.id).collect();
        (track, packets)
    }

    fn mux(track: &Track, packets: &[Packet]) -> Vec<u8> {
        let mut out = Cursor::new(b"before".to_vec());
        out.set_position(6);
        let mut muxer = IvfMuxer::new(&mut out, vec![track.clone()]).unwrap();
        packets.iter().for_each(|packet| muxer.write_packet(packet).unwrap());
        let size = muxer.finalize().unwrap();
        assert_eq!(out.position(), 6 + size);
        out.into_inner().split_off(6)
    }

    #[test]
    fn vp8_goes_from_file_to_file() {
        let file = include_bytes!("../../tests/fixtures/vp8-altref-112x96.ivf");
        let mut reader = IvfReader::new(file).unwrap();
        let track = reader.tracks()[0].clone();
        let packets: Vec<_> = std::iter::from_fn(|| reader.read_packet().unwrap()).collect();
        let ivf = mux(&track, &packets);
        assert_eq!(ivf[8..16], file[8..16]);
        let mut again = IvfReader::new(&ivf).unwrap();
        assert_eq!(again.tracks()[0].codec, Codec::Vp8);
        for packet in &packets {
            let read = again.read_packet().unwrap().unwrap();
            assert_eq!((read.pts, &read.data), (packet.pts, &packet.data));
        }
        assert!(again.read_packet().unwrap().is_none());
    }

    #[test]
    fn a_file_reads_back_as_it_was() {
        for file in [AV1, VP9] {
            let (track, packets) = source(file);
            let ivf = mux(&track, &packets);
            let mut reader = IvfReader::new(&ivf).unwrap();
            assert_eq!(reader.header_frame_count() as usize, packets.len());
            let read = &reader.tracks()[0];
            assert_eq!(read.codec, track.codec);
            if track.codec == Codec::Av1 {
                assert_eq!(read.extra_data, av1::setup(&packets[0].data).unwrap().1);
            }
            let size = |track: &Track| match track.kind {
                TrackKind::Video { width, height, .. } => (width, height),
                TrackKind::Audio { .. } => panic!("no video"),
            };
            assert_eq!(size(read), size(&track));
            for packet in &packets {
                let again = reader.read_packet().unwrap().unwrap();
                assert_eq!((again.pts, again.keyframe), (packet.pts, packet.keyframe));
                let is_av1 = track.codec == Codec::Av1;
                let start = if is_av1 { &TEMPORAL_DELIMITER[..] } else { &[] };
                assert!(again.data == [start, &packet.data].concat());
            }
            assert!(reader.read_packet().unwrap().is_none());
        }
    }

    /// Matroska may keep the sequence header in `CodecPrivate` only.
    #[test]
    fn the_first_unit_gets_a_missing_sequence_header() {
        let (mut track, mut packets) = source(AV1);
        let whole = mux(&track, &packets);
        track.extra_data = av1::setup(&packets[0].data).unwrap().1;
        packets[0].data = packets[0].data.slice(track.extra_data.len() - 4..);
        assert!(mux(&track, &packets) == whole);
    }

    #[test]
    fn a_pipe_gets_no_count() {
        let (track, packets) = source(VP9);
        let mut whole = mux(&track, &packets);
        let mut out = Cursor::new(Vec::new());
        let mut muxer = IvfMuxer::new_stream(&mut out, vec![track]).unwrap();
        packets.iter().for_each(|packet| muxer.write_packet(packet).unwrap());
        muxer.finalize().unwrap();
        whole[24..28].fill(0);
        assert!(out.into_inner() == whole);
    }
}
