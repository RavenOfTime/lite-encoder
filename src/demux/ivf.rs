//! IVF as a [`Demuxer`]: a 32-byte file header (`DKIF`, version 0, header
//! size 32, fourcc, width, height, time base, frame count) and frames each
//! with a 12-byte header (size, 64-bit timestamp). Only the `VP90` fourcc
//! is accepted. The key frame flag comes from the VP9 uncompressed header
//! (VP9 spec 6.2) of the packet's first frame (Annex B).

use std::time::Duration;

use bytes::Bytes;

use super::Demuxer;
use crate::codec::vp9::{header::is_key_frame, split_superframe};
use crate::media::{Codec, Display, Packet, Track, TrackId, TrackKind};
use crate::Error;

const TRACK_ID: TrackId = TrackId(1);
const FILE_HEADER_SIZE: usize = 32;
const FRAME_HEADER_SIZE: usize = 12;

pub struct IvfReader {
    data: Bytes,
    track: Track,
    /// Time base numerator and denominator: a timestamp of 1 is
    /// `numerator / denominator` seconds.
    numerator: u32,
    denominator: u32,
    /// Frame count from the file header. Not trusted for anything.
    header_frame_count: u32,
    position: usize,
}

fn u16_at(data: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([data[offset], data[offset + 1]])
}

fn u32_at(data: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([data[offset], data[offset + 1], data[offset + 2], data[offset + 3]])
}

impl IvfReader {
    pub fn new(data: &[u8]) -> Result<Self, Error> {
        Self::from_bytes(Bytes::copy_from_slice(data))
    }

    pub fn from_bytes(data: Bytes) -> Result<Self, Error> {
        if data.len() < FILE_HEADER_SIZE {
            return Err(Error::Demux(format!(
                "IVF file of {} bytes is shorter than its 32-byte header",
                data.len()
            )));
        }
        if &data[0..4] != b"DKIF" {
            return Err(Error::Demux("not an IVF file: no DKIF signature".into()));
        }
        let version = u16_at(&data, 4);
        if version != 0 {
            return Err(Error::Demux(format!("IVF version {version} is not supported")));
        }
        let header_size = u16_at(&data, 6);
        if usize::from(header_size) != FILE_HEADER_SIZE {
            return Err(Error::Demux(format!("IVF header size {header_size} is not 32")));
        }
        let fourcc = &data[8..12];
        if fourcc != b"VP90" {
            return Err(Error::Demux(format!(
                "IVF fourcc {} is not VP90",
                String::from_utf8_lossy(fourcc).escape_debug()
            )));
        }
        let width = u32::from(u16_at(&data, 12));
        let height = u32::from(u16_at(&data, 14));
        let denominator = u32_at(&data, 16);
        let numerator = u32_at(&data, 20);
        if denominator == 0 || numerator == 0 {
            return Err(Error::Demux(format!(
                "IVF time base {numerator}/{denominator} has a zero term"
            )));
        }
        let header_frame_count = u32_at(&data, 24);
        let track = Track {
            id: TRACK_ID,
            codec: Codec::Vp9,
            kind: TrackKind::Video {
                width,
                height,
                display: Display::default(),
            },
            extra_data: Vec::new(),
        };
        Ok(IvfReader {
            data,
            track,
            numerator,
            denominator,
            header_frame_count,
            position: FILE_HEADER_SIZE,
        })
    }

    /// The frame count the file header claims.
    pub fn header_frame_count(&self) -> u32 {
        self.header_frame_count
    }

    /// A timestamp in time base units as a duration.
    fn duration(&self, timestamp: u64) -> Duration {
        let nanos = u128::from(timestamp) * u128::from(self.numerator) * 1_000_000_000
            / u128::from(self.denominator);
        Duration::from_nanos(u64::try_from(nanos).unwrap_or(u64::MAX))
    }
}

impl Demuxer for IvfReader {
    fn tracks(&self) -> &[Track] {
        std::slice::from_ref(&self.track)
    }

    fn read_packet(&mut self) -> Result<Option<Packet>, Error> {
        let left = self.data.len() - self.position;
        if left == 0 {
            return Ok(None);
        }
        if left < FRAME_HEADER_SIZE {
            return Err(Error::Demux(format!(
                "IVF frame header at byte {} is cut short",
                self.position
            )));
        }
        let size = u32_at(&self.data, self.position) as usize;
        let timestamp = u64::from_le_bytes(
            self.data[self.position + 4..self.position + 12]
                .try_into()
                .expect("8 bytes"),
        );
        let start = self.position + FRAME_HEADER_SIZE;
        if size > self.data.len() - start {
            return Err(Error::Demux(format!(
                "IVF frame at byte {} claims {size} bytes, {} are left",
                self.position,
                self.data.len() - start
            )));
        }
        let data = self.data.slice(start..start + size);
        self.position = start + size;
        let keyframe = split_superframe(&data)
            .ok()
            .and_then(|frames| frames.first().map(|frame| is_key_frame(frame)))
            .unwrap_or(false);
        Ok(Some(Packet {
            track: TRACK_ID,
            pts: self.duration(timestamp),
            keyframe,
            data,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(fourcc: &[u8; 4], frames: &[(&[u8], u64)]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"DKIF");
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&32u16.to_le_bytes());
        out.extend_from_slice(fourcc);
        out.extend_from_slice(&176u16.to_le_bytes());
        out.extend_from_slice(&144u16.to_le_bytes());
        out.extend_from_slice(&25u32.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&999u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        for (data, timestamp) in frames {
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&timestamp.to_le_bytes());
            out.extend_from_slice(data);
        }
        out
    }

    #[test]
    fn reads_packets_with_pts_and_key_flags() {
        let key = [0x82u8, 0x49, 0x83, 0x42];
        let inter = [0x86u8, 0x00];
        let data = file(b"VP90", &[(&key, 0), (&inter, 1), (&inter, 3)]);
        let mut reader = IvfReader::new(&data).unwrap();
        assert_eq!(reader.tracks()[0].codec, Codec::Vp9);
        let mut packets = Vec::new();
        while let Some(packet) = reader.read_packet().unwrap() {
            packets.push(packet);
        }
        assert_eq!(packets.len(), 3);
        assert_eq!(packets[1].pts, Duration::from_millis(40));
        assert_eq!(packets[2].pts, Duration::from_millis(120));
        assert_eq!(
            packets.iter().map(|p| p.keyframe).collect::<Vec<_>>(),
            vec![true, false, false]
        );
    }

    #[test]
    fn other_fourcc_is_named() {
        let data = file(b"VP80", &[]);
        let error = IvfReader::new(&data).err().unwrap().to_string();
        assert!(error.contains("VP80"), "{error}");
    }

    #[test]
    fn frame_larger_than_the_file_is_an_error() {
        let mut data = file(b"VP90", &[(&[1, 2, 3], 0)]);
        data.truncate(data.len() - 1);
        let mut reader = IvfReader::new(&data).unwrap();
        assert!(reader.read_packet().is_err());
    }
}
