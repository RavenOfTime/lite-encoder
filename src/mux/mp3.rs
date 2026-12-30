//! Writing a bare MP3 file (`.mp3`): one frame after the other, behind an
//! Info frame when some of the sound is not meant to be heard.
//!
//! The Info frame, called Xing when the bit rate varies, is a silent frame
//! that describes the file. The standard doesn't know it, but every player
//! does.

use std::io::{Seek, SeekFrom, Write};
use std::time::Duration;

use crate::audio::frames_to_time;
use crate::codec::mp3::{FrameHeader, Layer};
use crate::demux::mpeg_audio::LAYER3_DECODER_DELAY;
use crate::media::tags::id3::{self, Id3Version};
use crate::media::{Codec, Metadata, Packet, Track};
use crate::Error;

use super::{only_track, Trim};

/// What the part with the delay starts with. LAME, whose addition it is, puts
/// its name and version here, and some players only read on when they find it.
const LAME: &[u8; 9] = b"LAME     ";
/// Everything behind the side info: the mark, the flags, the counts of
/// frames and bytes, the seek table, the quality and what LAME added.
const TAG_LENGTH: usize = 4 + 4 + 4 + 4 + 100 + 4 + 36;
/// Frames, bytes, seek table and quality are all there.
const FLAGS: u32 = 0xf;
/// The delay and the padding are 12-bit fields.
const MAX_FIELD: u32 = 0xfff;

/// Writes MP3 packets, which are whole frames.
pub struct Mp3Muxer<W: Write + Seek> {
    out: W,
    track: Track,
    /// Where in `out` the frames start, if `out` can go back to it.
    origin: Option<u64>,
    /// What the tag in front of them is to say, as long as it isn't written, and
    /// then how long that is.
    about: Metadata,
    tag_version: Id3Version,
    tag_length: u64,
    trim: Trim,
    /// The Info frame's header, once the first packet is there, and how long
    /// that frame is. The rest of it waits for [`Self::finalize`].
    info: Option<([u8; 4], usize)>,
    /// How many bytes were written before each frame.
    offsets: Vec<u64>,
    bytes_written: u64,
    /// The first frame's bit rate, and whether all others have it too.
    bitrate: Option<u32>,
    is_constant: bool,
    crc: u16,
}

impl<W: Write + Seek> Mp3Muxer<W> {
    /// `trim` counts from the decoder's first sample, its own delay
    /// included. Only one that [`Self::can_state`] is written.
    pub fn new(mut out: W, tracks: Vec<Track>, trim: Trim) -> Result<Self, Error> {
        let origin = out.stream_position()?;
        Self::with_origin(out, tracks, trim, Some(origin))
    }

    /// For an output that can't go back, such as a pipe. It gets no Info
    /// frame, so nothing says how long the sound is or what to leave out.
    pub fn new_stream(out: W, tracks: Vec<Track>) -> Result<Self, Error> {
        Self::with_origin(out, tracks, Trim::default(), None)
    }

    fn with_origin(
        out: W,
        tracks: Vec<Track>,
        trim: Trim,
        origin: Option<u64>,
    ) -> Result<Self, Error> {
        let track = only_track(tracks, "an MP3 file", |codec| codec == Codec::Mp3)?;
        Ok(Mp3Muxer {
            origin,
            about: Metadata::default(),
            tag_version: Id3Version::default(),
            tag_length: 0,
            out,
            track,
            trim,
            info: None,
            offsets: Vec::new(),
            bytes_written: 0,
            bitrate: None,
            is_constant: true,
            crc: 0,
        })
    }

    /// Whether an Info frame can say `trim`. The decoder's own delay is
    /// always taken off, so less than that can't be stated.
    pub fn can_state(trim: Trim) -> bool {
        trim.start
            .checked_sub(LAYER3_DECODER_DELAY)
            .is_some_and(|delay| delay <= MAX_FIELD)
            && trim.end <= MAX_FIELD - LAYER3_DECODER_DELAY
    }

    /// The version of the ID3 tag, which is 2.4 without this.
    pub fn set_tag_version(&mut self, version: Id3Version) {
        self.tag_version = version;
    }

    /// What the file is to say about itself: an ID3 tag, if there is anything to
    /// say. Nothing happens once there is a packet.
    pub fn set_metadata(&mut self, metadata: Metadata) {
        if self.offsets.is_empty() {
            self.about = metadata;
        }
    }

    /// The tag of a file that is heard from `start` on.
    fn write_tag(&mut self, start: Duration) -> Result<(), Error> {
        let about = std::mem::take(&mut self.about).counted_from(start);
        let tag = id3::write(&about, self.tag_version);
        self.out.write_all(&tag)?;
        self.tag_length += tag.len() as u64;
        // The Info frame counts from itself on.
        self.origin = self.origin.map(|origin| origin + tag.len() as u64);
        Ok(())
    }

    pub fn write_packet(&mut self, packet: &Packet) -> Result<(), Error> {
        if packet.track != self.track.id {
            return Err(Error::Mux(format!("unknown track {:?}", packet.track)));
        }
        let header = FrameHeader::parse(&packet.data)
            .filter(|header| header.layer == Layer::III)
            .ok_or_else(|| {
                Error::Mux(format!("the packet at {:?} is not an MP3 frame", packet.pts))
            })?;
        if self.offsets.is_empty() {
            self.bitrate = header.bitrate;
            if self.origin.is_some() && Self::can_state(self.trim) {
                self.info = info_header(&packet.data);
            }
            let hidden = self.info.map_or(0, |_| self.trim.start);
            self.write_tag(packet.pts + frames_to_time(hidden.into(), header.sample_rate))?;
            if let Some((bytes, length)) = self.info {
                // Silence, until the end shows what to say.
                let mut frame = bytes.to_vec();
                frame.resize(length, 0);
                self.out.write_all(&frame)?;
                self.bytes_written = length as u64;
            }
        }
        self.is_constant &= header.bitrate == self.bitrate;
        self.offsets.push(self.bytes_written);
        self.out.write_all(&packet.data)?;
        self.bytes_written += packet.data.len() as u64;
        self.crc = crc16(self.crc, &packet.data);
        Ok(())
    }

    /// [`Self::write_packet`] for the last packet of sound whose length was not
    /// known before: `padding` samples at its end are not heard.
    pub fn write_last_packet(&mut self, packet: &Packet, padding: u32) -> Result<(), Error> {
        self.write_packet(packet)?;
        let trim = Trim { end: padding, ..self.trim };
        // It says nothing of the end rather than something wrong.
        if Self::can_state(trim) {
            self.trim = trim;
        }
        Ok(())
    }

    pub fn flush(&mut self) -> Result<(), Error> {
        self.out.flush()?;
        Ok(())
    }

    /// Fill in the Info frame, close the file and report its size.
    pub fn finalize(mut self) -> Result<u64, Error> {
        self.write_tag(Duration::ZERO)?;
        if let (Some((bytes, length)), Some(origin)) = (self.info, self.origin) {
            let frame = self.info_frame(bytes, length);
            self.out.seek(SeekFrom::Start(origin))?;
            self.out.write_all(&frame)?;
            self.out.seek(SeekFrom::Start(origin + self.bytes_written))?;
        }
        self.out.flush()?;
        Ok(self.tag_length + self.bytes_written)
    }

    fn info_frame(&self, bytes: [u8; 4], length: usize) -> Vec<u8> {
        let mut frame = bytes.to_vec();
        frame.resize(tag_start(&bytes), 0);
        frame.extend_from_slice(if self.is_constant { b"Info" } else { b"Xing" });
        frame.extend_from_slice(&FLAGS.to_be_bytes());
        let limited = |number: u64| u32::try_from(number).unwrap_or(u32::MAX);
        frame.extend_from_slice(&limited(self.offsets.len() as u64).to_be_bytes());
        frame.extend_from_slice(&limited(self.bytes_written).to_be_bytes());
        // For every hundredth of the time, how much of the file is before
        // it, in 256ths.
        for percent in 0..100 {
            let offset = self.offsets[self.offsets.len() * percent / 100];
            frame.push((offset * 256 / self.bytes_written) as u8);
        }
        frame.extend_from_slice(&0u32.to_be_bytes()); // quality: not known

        frame.extend_from_slice(LAME);
        // Tag revision 0, and the kind of bit rate: constant or not known.
        frame.push(u8::from(self.is_constant));
        // Low-pass, peak, two gains, encoder flags and bit rate: not known.
        frame.extend_from_slice(&[0; 1 + 4 + 2 + 2 + 1 + 1]);
        let delay = self.trim.start - LAYER3_DECODER_DELAY;
        let padding = self.trim.end + LAYER3_DECODER_DELAY;
        frame.extend_from_slice(&(delay << 12 | padding).to_be_bytes()[1..]);
        // Noise shaping, gain change and preset: not known.
        frame.extend_from_slice(&[0; 1 + 1 + 2]);
        frame.extend_from_slice(&limited(self.bytes_written).to_be_bytes());
        frame.extend_from_slice(&self.crc.to_be_bytes());
        frame.extend_from_slice(&crc16(0, &frame).to_be_bytes());
        frame.resize(length, 0);
        frame
    }
}

/// Where the tag starts in a frame without a CRC: behind the side info.
fn tag_start(header: &[u8; 4]) -> usize {
    let side_info = FrameHeader::parse(header).map_or(0, |header| header.side_info_length());
    FrameHeader::LENGTH + side_info
}

/// The header for an Info frame in front of `first`, and that frame's length:
/// the lowest bit rate that has room for the tag.
fn info_header(first: &[u8]) -> Option<([u8; 4], usize)> {
    let mut bytes = *first.first_chunk::<4>()?;
    bytes[1] |= 1; // no CRC
    (1..15).find_map(|bitrate| {
        // No padding, and nothing that only this file's sound needs.
        bytes[2] = bitrate << 4 | bytes[2] & 0x0c;
        bytes[3] &= 0xcf;
        let length = FrameHeader::parse(&bytes)?.frame_length()?;
        (length >= tag_start(&bytes) + TAG_LENGTH).then_some((bytes, length))
    })
}

/// The CRC-16 that LAME uses: x^16 + x^15 + x^2 + 1, lowest bit first.
fn crc16(crc: u16, data: &[u8]) -> u16 {
    data.iter().fold(crc, |crc, &byte| {
        (crc >> 8) ^ CRC16_TABLE[usize::from(crc as u8 ^ byte)]
    })
}

static CRC16_TABLE: [u16; 256] = {
    let mut table = [0u16; 256];
    let mut i = 0;
    while i < 256 {
        let mut crc = i as u16;
        let mut bit = 0;
        while bit < 8 {
            crc = if crc & 1 != 0 { (crc >> 1) ^ 0xa001 } else { crc >> 1 };
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::mp3::FrameReader;
    use crate::demux::{Demuxer, MpegAudioDemuxer};
    use std::io::Cursor;

    const STEREO: &[u8] = include_bytes!("../../tests/fixtures/mp3-stereo-44k.mp3");
    const MONO_LSF: &[u8] = include_bytes!("../../tests/fixtures/mp3-mono-22k.mp3");

    fn source(file: &[u8]) -> (Track, Vec<Packet>) {
        let mut demuxer = MpegAudioDemuxer::new(file).unwrap();
        let track = demuxer.tracks()[0].clone();
        let packets = std::iter::from_fn(|| demuxer.read_packet().unwrap()).collect();
        (track, packets)
    }

    fn mux(file: &[u8], trim: Trim) -> Vec<u8> {
        let (track, packets) = source(file);
        let mut out = Cursor::new(Vec::new());
        let mut muxer = Mp3Muxer::new(&mut out, vec![track], trim).unwrap();
        for packet in &packets {
            muxer.write_packet(packet).unwrap();
        }
        let size = muxer.finalize().unwrap();
        assert_eq!(out.position(), size);
        out.into_inner()
    }

    #[test]
    fn the_info_frame_says_what_to_leave_out() {
        for file in [STEREO, MONO_LSF] {
            let trim = Trim { start: 1105, end: 407 };
            let out = mux(file, trim);
            let reader = FrameReader::new(&out);
            let info = reader.info().clone();
            assert_eq!(info.delay, Some(576));
            assert_eq!(info.padding, Some(407 + 529));
            assert_eq!(info.bytes, Some(out.len() as u32));
            let (_, packets) = source(file);
            assert_eq!(info.frames, Some(packets.len() as u32));
            assert_eq!(reader.count(), packets.len());
            for (frame, packet) in FrameReader::new(&out).zip(&packets) {
                assert_eq!(frame, &packet.data[..]);
            }
        }
    }

    #[test]
    fn without_a_trim_there_are_only_the_frames() {
        let (_, packets) = source(STEREO);
        let frames: Vec<u8> = packets.iter().flat_map(|packet| packet.data.to_vec()).collect();
        assert_eq!(mux(STEREO, Trim::default()), frames);
        let state = |start, end| Mp3Muxer::<Cursor<Vec<u8>>>::can_state(Trim { start, end });
        assert!(!state(528, 0));
        assert!(state(529, 0));
        assert!(state(529 + 4095, 4095 - 529));
        assert!(!state(529 + 4096, 0));
        assert!(!state(529, 4096 - 529));
    }

    #[test]
    fn the_last_packet_can_say_where_the_sound_ends() {
        let (track, packets) = source(STEREO);
        let write = |trim: Trim, end: Option<u32>| {
            let mut out = Cursor::new(Vec::new());
            let mut muxer = Mp3Muxer::new(&mut out, vec![track.clone()], trim).unwrap();
            let (last, others) = packets.split_last().unwrap();
            for packet in others {
                muxer.write_packet(packet).unwrap();
            }
            match end {
                Some(end) => muxer.write_last_packet(last, end).unwrap(),
                None => muxer.write_packet(last).unwrap(),
            }
            muxer.finalize().unwrap();
            out.into_inner()
        };
        let known = write(Trim { start: 1105, end: 281 }, None);
        assert!(known == write(Trim { start: 1105, end: 0 }, Some(281)));
        // More than the tag has room for.
        let unknown = write(Trim { start: 1105, end: 0 }, None);
        assert!(known != unknown);
        assert!(unknown == write(Trim { start: 1105, end: 0 }, Some(4_000)));
    }

    #[test]
    fn crc16_check_value() {
        assert_eq!(crc16(0, b"123456789"), 0xbb3d);
    }

    #[test]
    fn layer_2_is_refused() {
        let file = include_bytes!("../../tests/fixtures/mp2-stereo-48k.mp2");
        let (mut track, packets) = source(file);
        let new = |track| Mp3Muxer::new(Cursor::new(Vec::new()), vec![track], Trim::default());
        assert!(new(track.clone()).is_err());
        track.codec = Codec::Mp3;
        assert!(new(track).unwrap().write_packet(&packets[0]).is_err());
    }
}
