//! Writing AIFF, and AIFF-C for the sound that AIFF itself has no name for. See
//! [`crate::demux::aiff`] for what the files are made of.
//!
//! The header comes with the first samples, and [`AiffMuxer::finalize`] goes
//! back to fill in how many there are. An output that can't go back, such as a
//! pipe, has the largest size and no samples there, which readers take as "until
//! the end".

use std::io::{Seek, SeekFrom, Write};
use std::time::Duration;

use bytes::Bytes;

use crate::audio::format::SampleFormat;
use crate::demux::aiff::TEXTS;
use crate::demux::samples::{apple_layout, Change, Recast};
use crate::media::tags::id3::{self, Id3Version};
use crate::media::{Codec, Metadata, Packet, Track, TrackKind};
use crate::Error;

use super::only_track;

fn bad(message: impl Into<String>) -> Error {
    Error::Mux(message.into())
}

/// The day that the draft on AIFF-C was finished, as every such file has it.
const DRAFT: u32 = 0xa280_5140;

/// Bytes of a `COMM` chunk in front of the count, and of an `SSND` chunk in front
/// of the samples.
const BEFORE_COUNT: usize = 2;
const BEFORE_SAMPLES: usize = 8;

/// Writes packets of raw samples to an AIFF file. The track's extra data is a WAV
/// speaker mask or empty, as for a [`WavMuxer`](super::WavMuxer).
pub struct AiffMuxer<W: Write + Seek> {
    output: W,
    track: Track,
    recast: Recast,
    /// Bytes of a sample of every channel.
    frame: usize,
    /// What stands in front of the samples, as long as it isn't written.
    header: Vec<u8>,
    header_bytes: u64,
    data_bytes: u64,
    /// Where the file starts, unless it can't be gone back to.
    start: Option<u64>,
    /// Where the count of samples is, from there.
    count_at: u64,
    /// As long as it isn't written.
    about: Option<Metadata>,
}

/// A sample rate as a number of 80 bits.
fn to_extended(rate: u32) -> [u8; 10] {
    let shift = rate.max(1).leading_zeros();
    let power = 16383 + 31 - shift as u16;
    let mut out = [0; 10];
    out[..2].copy_from_slice(&power.to_be_bytes());
    out[2..6].copy_from_slice(&(rate << shift).to_be_bytes());
    out
}

impl<W: Write + Seek> AiffMuxer<W> {
    pub fn new(mut output: W, tracks: Vec<Track>) -> Result<Self, Error> {
        let start = output.stream_position()?;
        Self::with_start(output, tracks, Some(start))
    }

    /// For an output that can't go back.
    pub fn new_stream(output: W, tracks: Vec<Track>) -> Result<Self, Error> {
        Self::with_start(output, tracks, None)
    }

    fn with_start(output: W, tracks: Vec<Track>, start: Option<u64>) -> Result<Self, Error> {
        let track = only_track(tracks, "an AIFF file", |codec| codec.sample_bytes().is_some())?;
        let &TrackKind::Audio { sample_rate, channels } = &track.kind else {
            return Err(bad("an AIFF file needs a sound track"));
        };
        if sample_rate == 0 || channels == 0 {
            return Err(bad("an AIFF file needs at least one channel and a sample rate"));
        }
        let bytes = track.codec.sample_bytes().unwrap_or(1);
        // Only AIFF-C has a name for the kind of samples, and then one to show.
        let (kind, change): (&[u8], _) = match track.codec {
            Codec::Pcm(SampleFormat::U8) => (b"", Change::Sign),
            Codec::Pcm(SampleFormat::F32) => (b"fl32\x0c32-bit float\0", Change::Reverse(bytes)),
            Codec::Pcm(SampleFormat::F64) => (b"fl64\x0c64-bit float\0", Change::Reverse(bytes)),
            Codec::Pcm(_) => (b"", Change::Reverse(bytes)),
            // Both make 16 bits out of 8.
            Codec::Pcma => (b"alaw\x08ALaw 2:1\0", Change::None),
            _ => (b"ulaw\x08\xb5Law 2:1\0", Change::None),
        };
        let bits = if track.codec.sample_bytes() == Some(1) && !kind.is_empty() { 16 } else { bytes * 8 };

        let mut muxer = AiffMuxer {
            output,
            recast: Recast { change, ..Recast::default() },
            frame: bytes * usize::from(channels),
            header: [&b"FORM\0\0\0\0AIF"[..], if kind.is_empty() { b"F" } else { b"C" }].concat(),
            header_bytes: 0,
            data_bytes: 0,
            start,
            count_at: 0,
            about: None,
            track,
        };
        if !kind.is_empty() {
            muxer.add_chunk(b"FVER", &DRAFT.to_be_bytes());
        }
        let common = [
            &u16::from(channels).to_be_bytes()[..],
            &[0; 4],
            &(bits as u16).to_be_bytes(),
            &to_extended(sample_rate),
            kind,
        ];
        muxer.count_at = (muxer.header.len() + 8 + BEFORE_COUNT) as u64;
        muxer.add_chunk(b"COMM", &common.concat());
        let mask = muxer.track.extra_data.first_chunk().map(|&mask| u32::from_le_bytes(mask));
        // One and two channels are what everybody thinks they are.
        if !matches!((mask, channels), (None | Some(4), 1) | (None | Some(3), 2)) {
            let layout = apple_layout(mask, channels);
            if !layout.is_empty() {
                muxer.add_chunk(b"CHAN", &layout);
            }
        }
        Ok(muxer)
    }

    fn add_chunk(&mut self, name: &[u8; 4], body: &[u8]) {
        // No chunk made here comes near this limit but a picture somebody gave.
        let Ok(size) = u32::try_from(body.len()) else {
            return;
        };
        self.header.extend_from_slice(name);
        self.header.extend_from_slice(&size.to_be_bytes());
        self.header.extend_from_slice(body);
        self.header.resize(self.header.len().next_multiple_of(2), 0);
    }

    /// What the file is to say about itself: a chunk for each of a few texts, and an
    /// ID3 tag if there is more. Nothing happens once there is a packet.
    pub fn set_metadata(&mut self, metadata: Metadata) {
        self.about = Some(metadata);
    }

    /// Write everything that stands in front of the samples, unless that is done. The
    /// first packet is at `time`.
    fn begin(&mut self, time: Duration) -> Result<(), Error> {
        if self.header.is_empty() {
            return Ok(());
        }
        if let Some(metadata) = self.about.take() {
            let metadata = metadata.counted_from(time);
            let mut fits = metadata.covers.is_empty() && metadata.chapters.is_empty();
            for (name, values) in metadata.tags.groups() {
                let chunk = TEXTS.iter().find(|(_, known)| known.eq_ignore_ascii_case(name));
                fits &= chunk.is_some() && values.len() == 1;
                if let Some((chunk, _)) = chunk {
                    self.add_chunk(chunk, values.join("; ").as_bytes());
                }
            }
            if !fits {
                self.add_chunk(b"ID3 ", &id3::write(&metadata, Id3Version::V4));
            }
        }
        self.add_chunk(b"SSND", &[0; BEFORE_SAMPLES]);
        if self.start.is_none() {
            let size_at = self.header.len() - BEFORE_SAMPLES - 4;
            for at in [4, size_at] {
                self.header[at..at + 4].fill(0xff);
            }
        }
        self.header_bytes = self.header.len() as u64;
        self.output.write_all(&std::mem::take(&mut self.header))?;
        Ok(())
    }

    pub fn write_packet(&mut self, packet: &Packet) -> Result<(), Error> {
        if packet.track != self.track.id {
            return Err(bad(format!("unknown track {:?}", packet.track)));
        }
        if !packet.data.len().is_multiple_of(self.frame) {
            return Err(bad("a packet does not hold a whole number of samples"));
        }
        self.begin(packet.pts)?;
        let bytes = self.data_bytes + packet.data.len() as u64;
        // The size of all counts the header too. One more makes it even.
        if self.start.is_some() && self.header_bytes + bytes + 1 > u64::from(u32::MAX) {
            return Err(bad("an AIFF file holds at most 4 GB; a .wav file holds more"));
        }
        let data: Bytes = packet.data.clone();
        self.output.write_all(&self.recast.apply(data))?;
        self.data_bytes = bytes;
        Ok(())
    }

    pub fn flush(&mut self) -> Result<(), Error> {
        self.begin(Duration::ZERO)?;
        self.output.flush()?;
        Ok(())
    }

    /// Fill in the sizes, close the file and report its size.
    pub fn finalize(mut self) -> Result<u64, Error> {
        self.begin(Duration::ZERO)?;
        let mut size = self.header_bytes + self.data_bytes;
        if let Some(start) = self.start {
            if size % 2 == 1 {
                self.output.write_all(&[0])?;
                size += 1;
            }
            let samples = BEFORE_SAMPLES as u64;
            let count = self.data_bytes / self.frame as u64;
            for (at, value) in [
                (4, size - 8),
                (self.count_at, count),
                (self.header_bytes - samples - 4, samples + self.data_bytes),
            ] {
                self.output.seek(SeekFrom::Start(start + at))?;
                self.output.write_all(&(value as u32).to_be_bytes())?;
            }
            self.output.seek(SeekFrom::Start(start + size))?;
        }
        self.output.flush()?;
        Ok(size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demux::{AiffDemuxer, Demuxer};
    use crate::media::{Tags, TrackId};
    use std::io::Cursor;

    fn track(codec: Codec, channels: u8, extra_data: &[u8]) -> Track {
        let kind = TrackKind::Audio { sample_rate: 44_100, channels };
        Track { id: TrackId(7), codec, kind, extra_data: extra_data.to_vec() }
    }

    fn packet(data: &[u8]) -> Packet {
        let data = Bytes::copy_from_slice(data);
        Packet { track: TrackId(7), pts: Duration::ZERO, keyframe: true, data }
    }

    fn write(track: Track, data: &[u8], about: Metadata) -> Vec<u8> {
        let mut out = Cursor::new(Vec::new());
        let mut muxer = AiffMuxer::new(&mut out, vec![track]).unwrap();
        muxer.set_metadata(about);
        muxer.write_packet(&packet(data)).unwrap();
        let size = muxer.finalize().unwrap();
        assert_eq!(size, out.get_ref().len() as u64);
        out.into_inner()
    }

    #[test]
    fn every_kind_of_samples_comes_back() {
        let data: Vec<u8> = (0..144).collect();
        for &codec in Codec::ALL.iter().filter(|codec| codec.sample_bytes().is_some()) {
            for (channels, mask) in [(1, &[][..]), (2, &[]), (3, &[7, 0, 0, 0]), (6, &[0x3f, 0, 0, 0])] {
                let file = write(track(codec, channels, mask), &data, Metadata::default());
                let mut demuxer = AiffDemuxer::new(&file).unwrap();
                let read = &demuxer.tracks()[0];
                assert_eq!((read.codec, &read.extra_data[..]), (codec, mask));
                let kind = TrackKind::Audio { sample_rate: 44_100, channels };
                assert_eq!(format!("{:?}", read.kind), format!("{kind:?}"));
                assert_eq!(demuxer.read_packet().unwrap().unwrap().data, data, "{codec:?}");
                assert_eq!(demuxer.damage(), None);
            }
        }
    }

    #[test]
    fn sizes_are_even_and_say_what_is_there() {
        let file = write(track(Codec::Pcmu, 1, &[]), &[1, 2, 3], Metadata::default());
        assert_eq!(file.len() % 2, 0);
        assert_eq!(file[4..8], (file.len() as u32 - 8).to_be_bytes());
        assert!(file.ends_with(b"SSND\0\0\0\x0b\0\0\0\0\0\0\0\0\x01\x02\x03\0"));
        assert_eq!(AiffDemuxer::new(&file).unwrap().read_packet().unwrap().unwrap().data[..], [1, 2, 3]);
        // A pipe.
        let mut out = Cursor::new(Vec::new());
        let mut muxer = AiffMuxer::new_stream(&mut out, vec![track(Codec::Pcmu, 1, &[])]).unwrap();
        muxer.write_packet(&packet(&[4, 5, 6])).unwrap();
        muxer.finalize().unwrap();
        let mut demuxer = AiffDemuxer::new(out.get_ref()).unwrap();
        assert_eq!(demuxer.read_packet().unwrap().unwrap().data[..], [4, 5, 6]);
        assert!(demuxer.read_packet().unwrap().is_none());
    }

    #[test]
    fn texts_and_tags_come_back() {
        let pcm = Codec::Pcm(SampleFormat::S16);
        let mut tags = Tags::new();
        tags.add("title", "Tune");
        tags.add("artist", "Somebody");
        let about = |tags: &Tags| Metadata { tags: tags.clone(), ..Metadata::default() };
        let read = |file: &[u8]| {
            let tags = AiffDemuxer::new(file).unwrap().metadata().unwrap().tags;
            let mut all: Vec<_> = tags.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect();
            all.sort();
            all
        };
        let file = write(track(pcm, 1, &[]), &[0; 4], about(&tags));
        assert!(!file.windows(4).any(|four| four == b"ID3 "));
        let own = |list: &[(&str, &str)]| -> Vec<_> {
            list.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect()
        };
        assert_eq!(read(&file), own(&[("artist", "Somebody"), ("title", "Tune")]));
        tags.add("album", "All");
        let file = write(track(pcm, 1, &[]), &[0; 4], about(&tags));
        assert!(file.windows(4).any(|four| four == b"ID3 "));
        assert_eq!(read(&file), own(&[("album", "All"), ("artist", "Somebody"), ("title", "Tune")]));
    }

    #[test]
    fn half_a_sample_is_refused() {
        let pcm = Codec::Pcm(SampleFormat::S24);
        let mut muxer = AiffMuxer::new(Cursor::new(Vec::new()), vec![track(pcm, 2, &[])]).unwrap();
        assert!(muxer.write_packet(&packet(&[0; 5])).is_err());
        assert!(AiffMuxer::new(Cursor::new(Vec::new()), vec![track(Codec::Mp3, 2, &[])]).is_err());
    }
}
