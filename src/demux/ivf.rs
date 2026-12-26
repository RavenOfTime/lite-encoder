//! IVF as a [`Demuxer`]: a 32-byte file header (`DKIF`, version 0, header
//! size 32, fourcc, width, height, time base, frame count) and frames each
//! with a 12-byte header (size, 64-bit timestamp). The fourcc is `VP80`, `VP90` or
//! `AV01`. Whether a frame is a key frame is in the frame itself: in the first
//! bit (VP8), in the VP9 uncompressed header (VP9 spec 6.2) of the packet's
//! first frame (Annex B), or in the first OBUs.

use std::ops::Range;
use std::time::Duration;

use bytes::Bytes;

use super::{av1, Demuxer, Source};
use crate::codec::{vp8, vp9};
use crate::media::{Codec, Display, Packet, Track, TrackId, TrackKind};
use crate::Error;

const TRACK_ID: TrackId = TrackId(1);
const FILE_HEADER_SIZE: u64 = 32;
const FRAME_HEADER_SIZE: u64 = 12;

pub struct IvfReader {
    data: Source,
    track: Track,
    /// Time base numerator and denominator: a timestamp of 1 is
    /// `numerator / denominator` seconds.
    numerator: u32,
    denominator: u32,
    /// Frame count from the file header. Not trusted for anything.
    header_frame_count: u32,
    position: u64,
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
        Self::from_source(data.into())
    }

    /// Reads a file as it goes, each frame when it is wanted.
    pub fn from_source(data: Source) -> Result<Self, Error> {
        if data.len() < FILE_HEADER_SIZE {
            return Err(Error::Demux(format!(
                "IVF file of {} bytes is shorter than its 32-byte header",
                data.len()
            )));
        }
        let header = data.read(0..FILE_HEADER_SIZE)?;
        if &header[0..4] != b"DKIF" {
            return Err(Error::Demux("not an IVF file: no DKIF signature".into()));
        }
        let version = u16_at(&header, 4);
        if version != 0 {
            return Err(Error::Demux(format!("IVF version {version} is not supported")));
        }
        let header_size = u16_at(&header, 6);
        if u64::from(header_size) != FILE_HEADER_SIZE {
            return Err(Error::Demux(format!("IVF header size {header_size} is not 32")));
        }
        let codec = match &header[8..12] {
            b"VP80" => Codec::Vp8,
            b"VP90" => Codec::Vp9,
            b"AV01" => Codec::Av1,
            fourcc => {
                return Err(Error::Demux(format!(
                    "IVF fourcc {} is none of VP80, VP90 and AV01",
                    String::from_utf8_lossy(fourcc).escape_debug()
                )))
            }
        };
        let mut width = u32::from(u16_at(&header, 12));
        let mut height = u32::from(u16_at(&header, 14));
        let denominator = u32_at(&header, 16);
        let numerator = u32_at(&header, 20);
        if denominator == 0 || numerator == 0 {
            return Err(Error::Demux(format!(
                "IVF time base {numerator}/{denominator} has a zero term"
            )));
        }
        let header_frame_count = u32_at(&header, 24);
        let mut display = Display::default();
        let mut extra_data = Vec::new();
        if codec == Codec::Av1 {
            // An AV1 track says what it holds, which here only the stream does.
            let first = match frame_at(&data, FILE_HEADER_SIZE)? {
                Some((range, _)) => data.read(range)?,
                None => Bytes::new(),
            };
            let (sequence, record) = av1::setup(&first).ok_or_else(|| {
                Error::Demux("the first AV1 frame has no sequence header".into())
            })?;
            (width, height) = (sequence.max_frame_width, sequence.max_frame_height);
            display.colour = sequence.colour;
            extra_data = record;
        }
        let track = Track {
            id: TRACK_ID,
            codec,
            kind: TrackKind::Video { width, height, display },
            extra_data,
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

/// Where the data of the frame with its header at `position` is, and its
/// timestamp. `None` at the end of the file.
fn frame_at(data: &Source, position: u64) -> Result<Option<(Range<u64>, u64)>, Error> {
    let left = data.len() - position;
    if left == 0 {
        return Ok(None);
    }
    if left < FRAME_HEADER_SIZE {
        return Err(Error::Demux(format!("IVF frame header at byte {position} is cut short")));
    }
    let start = position + FRAME_HEADER_SIZE;
    let header = data.read(position..start)?;
    let size = u64::from(u32_at(&header, 0));
    if size > data.len() - start {
        return Err(Error::Demux(format!(
            "IVF frame at byte {position} claims {size} bytes, {} are left",
            data.len() - start
        )));
    }
    let timestamp = u64::from(u32_at(&header, 4)) | u64::from(u32_at(&header, 8)) << 32;
    Ok(Some((start..start + size, timestamp)))
}

impl Demuxer for IvfReader {
    fn tracks(&self) -> &[Track] {
        std::slice::from_ref(&self.track)
    }

    fn read_packet(&mut self) -> Result<Option<Packet>, Error> {
        let Some((range, timestamp)) = frame_at(&self.data, self.position)? else {
            return Ok(None);
        };
        let data = self.data.read(range.clone())?;
        self.position = range.end;
        let keyframe = match self.track.codec {
            Codec::Av1 => av1::is_key(&data),
            Codec::Vp8 => vp8::header::is_key_frame(&data),
            _ => vp9::split_superframe(&data)
                .ok()
                .and_then(|frames| frames.first().map(|frame| vp9::header::is_key_frame(frame)))
                .unwrap_or(false),
        };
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
        let data = file(b"H264", &[]);
        let error = IvfReader::new(&data).err().unwrap().to_string();
        assert!(error.contains("H264"), "{error}");
    }

    #[test]
    fn frame_larger_than_the_file_is_an_error() {
        let mut data = file(b"VP90", &[(&[1, 2, 3], 0)]);
        data.truncate(data.len() - 1);
        let mut reader = IvfReader::new(&data).unwrap();
        assert!(reader.read_packet().is_err());
    }
}
