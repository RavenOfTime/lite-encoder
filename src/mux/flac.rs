//! Writing a native FLAC file (`.flac`, RFC 9639).

use std::io::{Seek, SeekFrom, Write};
use std::time::Duration;

use crate::codec::flac::frame;
use crate::codec::flac::metadata::{self, StreamInfo, STREAMINFO_LEN};
use crate::demux::flac::{file_start, speaker_mask};
use crate::media::{Codec, Metadata, Packet, Track};
use crate::Error;

use super::only_track;

/// Where STREAMINFO's contents start: behind the marker and the block header.
const STREAMINFO_AT: u64 = 8;

/// Writes FLAC packets, which are whole frames, behind the metadata blocks
/// in the track's extra data.
///
/// How long the sound is and how large its frames are is only known at the
/// end, so [`Self::finalize`] goes back and fills it in, unless the output
/// is one that can't go back.
pub struct FlacMuxer<W: Write + Seek> {
    out: W,
    track: Track,
    info: StreamInfo,
    /// Whether what stands in front of the frames is written, and what it is to
    /// say about the file, if that isn't what the track's setup data says.
    has_start: bool,
    about: Option<Metadata>,
    /// Where in `out` the file starts, if `out` can go back to it.
    origin: Option<u64>,
    bytes_written: u64,
    samples: u64,
    frame_sizes: Option<(u32, u32)>,
    /// Smallest and largest block. The smallest leaves out the last one,
    /// which may be shorter than STREAMINFO says.
    block_sizes: Option<(u32, u32)>,
    last_block: Option<u32>,
}

impl<W: Write + Seek> FlacMuxer<W> {
    pub fn new(mut out: W, tracks: Vec<Track>) -> Result<Self, Error> {
        let origin = out.stream_position()?;
        Self::with_origin(out, tracks, Some(origin))
    }

    /// For an output that can't go back, such as a pipe. STREAMINFO says that
    /// the length, the frame sizes and the MD5 are not known.
    pub fn new_stream(out: W, tracks: Vec<Track>) -> Result<Self, Error> {
        Self::with_origin(out, tracks, None)
    }

    fn with_origin(out: W, tracks: Vec<Track>, origin: Option<u64>) -> Result<Self, Error> {
        let mut track = only_track(tracks, "a FLAC file", |codec| codec == Codec::Flac)?;
        let info = stream_info(&track.extra_data)?;
        if origin.is_none() {
            let unknown = StreamInfo {
                min_frame_size: 0,
                max_frame_size: 0,
                total_samples: 0,
                md5: [0; 16],
                ..info.clone()
            };
            let at = STREAMINFO_AT as usize;
            track.extra_data[at..at + STREAMINFO_LEN].copy_from_slice(&unknown.to_bytes());
        }
        Ok(FlacMuxer {
            out,
            info,
            has_start: false,
            about: None,
            origin,
            bytes_written: 0,
            track,
            samples: 0,
            frame_sizes: None,
            block_sizes: None,
            last_block: None,
        })
    }

    /// What the file is to say about itself, in place of what the track's setup
    /// data has. Nothing happens once there is a packet.
    pub fn set_metadata(&mut self, metadata: Metadata) {
        self.about = Some(metadata);
    }

    /// The start of a file whose first packet is at `time`.
    fn write_start(&mut self, time: Duration) -> Result<(), Error> {
        if !self.has_start {
            if let Some(about) = self.about.take() {
                let setup = &mut self.track.extra_data;
                let mask = speaker_mask(setup);
                *setup = file_start(&stream_info(setup)?, mask, &about.counted_from(time));
            }
            self.out.write_all(&self.track.extra_data)?;
            self.bytes_written += self.track.extra_data.len() as u64;
            self.has_start = true;
        }
        Ok(())
    }

    pub fn write_packet(&mut self, packet: &Packet) -> Result<(), Error> {
        if packet.track != self.track.id {
            return Err(Error::Mux(format!("unknown track {:?}", packet.track)));
        }
        self.write_start(packet.pts)?;
        let header = frame::parse_header(&packet.data).map_err(|error| {
            Error::Mux(format!("the FLAC packet at {:?} is not a frame: {error}", packet.pts))
        })?;
        self.out.write_all(&packet.data)?;
        self.bytes_written += packet.data.len() as u64;
        self.samples += u64::from(header.block_size);
        self.frame_sizes = Some(grown(self.frame_sizes, packet.data.len() as u32));
        if let Some(block) = self.last_block.replace(header.block_size) {
            self.block_sizes = Some(grown(self.block_sizes, block));
        }
        Ok(())
    }

    /// The encoder's setup data, now that it is done. It has the MD5 of all
    /// samples.
    pub fn set_extra_data(&mut self, extra_data: &[u8]) -> Result<(), Error> {
        self.info = stream_info(extra_data)?;
        Ok(())
    }

    pub fn flush(&mut self) -> Result<(), Error> {
        self.write_start(Duration::ZERO)?;
        self.out.flush()?;
        Ok(())
    }

    /// Fill in STREAMINFO, close the file and report its size.
    pub fn finalize(mut self) -> Result<u64, Error> {
        self.write_start(Duration::ZERO)?;
        let Some(origin) = self.origin else {
            self.out.flush()?;
            return Ok(self.bytes_written);
        };
        let mut info = self.info;
        // The MD5 is that of all the source's samples. When some of them
        // didn't come along it is wrong, and all zeros means "not known".
        if info.total_samples != self.samples {
            info.md5 = [0; 16];
        }
        info.total_samples = self.samples;
        if let Some((smallest, largest)) = self.frame_sizes {
            info.min_frame_size = smallest;
            info.max_frame_size = largest;
        }
        if let Some(last) = self.last_block {
            let (smallest, largest) = self.block_sizes.unwrap_or((last, last));
            let limited = |size: u32| u16::try_from(size).unwrap_or(u16::MAX);
            // 16 is the least a stream may state, whatever its last block.
            info.min_block_size = limited(smallest).max(16);
            info.max_block_size = limited(largest.max(last)).max(16);
        }
        let end = origin + self.bytes_written;
        self.out.seek(SeekFrom::Start(origin + STREAMINFO_AT))?;
        self.out.write_all(&info.to_bytes())?;
        self.out.seek(SeekFrom::Start(end))?;
        self.out.flush()?;
        Ok(self.bytes_written)
    }
}

/// The smallest and the largest of what was seen before and `size`.
fn grown(seen: Option<(u32, u32)>, size: u32) -> (u32, u32) {
    seen.map_or((size, size), |(least, most)| (least.min(size), most.max(size)))
}

fn stream_info(extra_data: &[u8]) -> Result<StreamInfo, Error> {
    let metadata = metadata::read(extra_data)
        .map_err(|error| Error::Mux(format!("invalid FLAC setup data: {error}")))?;
    // Anything behind the last block would be taken for sound.
    if metadata.frames_start != extra_data.len() {
        return Err(Error::Mux("invalid FLAC setup data: bytes after the last block".into()));
    }
    debug_assert_eq!(metadata.blocks[0].1, STREAMINFO_LEN);
    Ok(metadata.stream_info)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::flac::FlacReader;
    use crate::demux::{Demuxer, FlacDemuxer};
    use std::io::Cursor;

    const FIXTURE: &[u8] = include_bytes!("../../tests/fixtures/flac-s16-stereo-c8.flac");

    fn source() -> (Track, Vec<Packet>) {
        let mut demuxer = FlacDemuxer::new(FIXTURE).unwrap();
        let track = demuxer.tracks()[0].clone();
        let packets = std::iter::from_fn(|| demuxer.read_packet().unwrap()).collect();
        (track, packets)
    }

    fn mux(track: Track, packets: &[Packet]) -> Vec<u8> {
        let mut out = Cursor::new(b"before".to_vec());
        out.set_position(6);
        let mut muxer = FlacMuxer::new(&mut out, vec![track]).unwrap();
        for packet in packets {
            muxer.write_packet(packet).unwrap();
        }
        let size = muxer.finalize().unwrap();
        assert_eq!(out.position(), 6 + size);
        out.into_inner().split_off(6)
    }

    #[test]
    fn a_copy_keeps_the_header_and_every_frame() {
        let (track, packets) = source();
        let info = stream_info(&track.extra_data).unwrap();
        let copy = mux(track, &packets);
        let mut reader = FlacReader::new(&copy).unwrap();
        assert_eq!(*reader.stream_info(), info);
        // The reader checks the total and the MD5.
        while reader.next_block().unwrap().is_some() {}
        assert_eq!(reader.samples(), info.total_samples);
    }

    #[test]
    fn a_part_gets_its_own_total_and_no_md5() {
        let (track, packets) = source();
        let whole = stream_info(&track.extra_data).unwrap();
        let copy = mux(track, &packets[..2]);
        let info = metadata::read(&copy).unwrap().stream_info;
        let samples = |packet: &Packet| frame::parse_header(&packet.data).unwrap().block_size;
        let total: u32 = packets[..2].iter().map(samples).sum();
        assert_eq!(info.total_samples, u64::from(total));
        assert_eq!(info.md5, [0; 16]);
        assert_ne!(whole.md5, [0; 16]);
        let sizes = [0, 1].map(|n| packets[n].data.len() as u32);
        assert_eq!(info.min_frame_size, sizes[0].min(sizes[1]));
        assert_eq!(info.max_frame_size, sizes[0].max(sizes[1]));
    }

    #[test]
    fn the_encoders_final_setup_data_wins() {
        let (mut track, packets) = source();
        let last = track.extra_data.clone();
        // As an encoder starts: total and MD5 unknown.
        track.extra_data[21] &= 0xf0;
        track.extra_data[22..42].fill(0);
        let mut out = Cursor::new(Vec::new());
        let mut muxer = FlacMuxer::new(&mut out, vec![track]).unwrap();
        for packet in &packets {
            muxer.write_packet(packet).unwrap();
        }
        muxer.set_extra_data(&last).unwrap();
        muxer.finalize().unwrap();
        let info = metadata::read(out.get_ref()).unwrap().stream_info;
        assert_eq!(info, stream_info(&last).unwrap());
    }

    #[test]
    fn bad_setup_data_and_packets_are_refused() {
        let (track, packets) = source();
        let with = |extra_data: Vec<u8>| Track {
            extra_data,
            ..track.clone()
        };
        let new = |track| FlacMuxer::new(Cursor::new(Vec::new()), vec![track]);
        assert!(new(with(Vec::new())).is_err());
        assert!(new(with([&track.extra_data[..], b"x"].concat())).is_err());
        let mut muxer = new(track.clone()).unwrap();
        let cut = Packet {
            data: packets[0].data.slice(1..),
            ..packets[0].clone()
        };
        assert!(muxer.write_packet(&cut).is_err());
    }
}
