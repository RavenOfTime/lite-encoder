//! WAV writing: plain RIFF with `WAVE_FORMAT_PCM` for up to two channels of
//! up to 16 bits, `WAVE_FORMAT_EXTENSIBLE` (with a channel mask) for
//! anything else, and RF64 once the file passes the 4 GB that RIFF's 32-bit
//! sizes can hold.
//!
//! The header comes with the first samples, with sizes of zero and a 36-byte `JUNK`
//! chunk; [`WavWriter::finish`] patches the sizes, and for RF64 turns the
//! `JUNK` chunk into the `ds64` chunk that holds the 64-bit sizes.
//!
//! An output that can't go back, such as a pipe, gets sizes of 0xFFFFFFFF
//! instead. Readers take that as "until the end".
//!
//! [`WavMuxer`] does the same for packets of raw samples.

use std::io::{Seek, SeekFrom, Write};
use std::time::Duration;

use crate::codec::g711::Law;
use crate::demux::wav::{
    FloatBlock, PcmBlock, WavFormat, FORMAT_ALAW, FORMAT_EXTENSIBLE, FORMAT_IEEE_FLOAT,
    FORMAT_MULAW, FORMAT_PCM, SUBFORMAT_GUID_TAIL,
};
use crate::media::tags::id3::{self, Id3Version};
use crate::media::tags::info;
use crate::media::{Codec, Metadata, Packet, Track, TrackKind};
use crate::Error;

use super::only_track;

fn bad(message: impl Into<String>) -> Error {
    Error::Mux(message.into())
}

/// Speaker masks for 1 to 8 channels in FLAC's default channel orders, used
/// when the format gives none.
const DEFAULT_MASKS: [u32; 8] = [0x4, 0x3, 0x7, 0x33, 0x37, 0x3F, 0x70F, 0x63F];

/// Body length of the `ds64` chunk this writer reserves: RIFF size, data
/// size and sample count (8 bytes each), then an empty table (4 bytes).
const DS64_LEN: u32 = 28;

/// What a `fmt ` chunk says about samples in `format`: the plain form where
/// that is enough, or else the longer one.
pub(crate) fn describe(format: &WavFormat) -> Result<Vec<u8>, Error> {
    let bits = format.bits_per_sample;
    let block_align = u16::try_from(format.block_align())
        .map_err(|_| bad("too many channels for a WAV block align"))?;
    let extensible = format.law.is_none() && (format.channels > 2 || bits > 16 || format.float);
    let mut fmt = Vec::with_capacity(40);
    let tag = match format.law {
        Some(Law::A) => FORMAT_ALAW,
        Some(Law::Mu) => FORMAT_MULAW,
        None if extensible => FORMAT_EXTENSIBLE,
        None => FORMAT_PCM,
    };
    fmt.extend_from_slice(&tag.to_le_bytes());
    fmt.extend_from_slice(&format.channels.to_le_bytes());
    fmt.extend_from_slice(&format.sample_rate.to_le_bytes());
    let byte_rate = u64::from(format.sample_rate) * u64::from(block_align);
    fmt.extend_from_slice(&(byte_rate.min(u64::from(u32::MAX)) as u32).to_le_bytes());
    fmt.extend_from_slice(&block_align.to_le_bytes());
    fmt.extend_from_slice(&bits.to_le_bytes());
    if extensible {
        let valid_bits = if format.valid_bits == 0 || format.valid_bits > bits {
            bits
        } else {
            format.valid_bits
        };
        let mask = format.channel_mask.unwrap_or_else(|| {
            DEFAULT_MASKS
                .get(usize::from(format.channels) - 1)
                .copied()
                .unwrap_or(0)
        });
        fmt.extend_from_slice(&22u16.to_le_bytes());
        fmt.extend_from_slice(&valid_bits.to_le_bytes());
        fmt.extend_from_slice(&mask.to_le_bytes());
        let subformat = if format.float { FORMAT_IEEE_FLOAT } else { FORMAT_PCM };
        fmt.extend_from_slice(&subformat.to_le_bytes());
        fmt.extend_from_slice(&SUBFORMAT_GUID_TAIL);
    } else if format.law.is_some() {
        // All but PCM say how much follows.
        fmt.extend_from_slice(&0u16.to_le_bytes());
    }
    Ok(fmt)
}

/// The format of a track of raw samples. Its extra data is the speaker mask,
/// or empty for the usual one.
pub(crate) fn format_of(track: &Track) -> Option<WavFormat> {
    let &TrackKind::Audio { sample_rate, channels } = &track.kind else {
        return None;
    };
    let bits = track.codec.sample_bytes()? as u16 * 8;
    Some(WavFormat {
        channels: u16::from(channels),
        sample_rate,
        bits_per_sample: bits,
        valid_bits: bits,
        float: matches!(track.codec, Codec::Pcm(format) if format.is_float()),
        channel_mask: track.extra_data.first_chunk().copied().map(u32::from_le_bytes),
        law: Law::of(track.codec),
    })
}

/// Writes a WAV file.
pub struct WavWriter<W: Write + Seek> {
    output: W,
    format: WavFormat,
    /// Offset of the RIFF header, so the writer can start mid-stream.
    start: u64,
    /// Offset of the `data` chunk's size field.
    data_size_at: u64,
    /// Bytes in front of the samples.
    header_bytes: u64,
    /// These, as long as they are not written.
    header: Vec<u8>,
    data_bytes: u64,
    /// Largest RIFF size before switching to RF64.
    rf64_threshold: u64,
    /// Whether the sizes stay unknown.
    is_stream: bool,
}

impl<W: Write + Seek> WavWriter<W> {
    /// Makes the header for `format`: integer samples of 8, 16, 24 or 32
    /// bits, or float samples of 32 or 64 bits.
    pub fn new(mut output: W, format: WavFormat) -> Result<Self, Error> {
        let start = output.stream_position()?;
        Self::with_start(output, format, start, false)
    }

    /// The same for an output that can't go back, such as a pipe. The sizes
    /// say that the sound lasts until the end.
    pub fn new_stream(output: W, format: WavFormat) -> Result<Self, Error> {
        Self::with_start(output, format, 0, true)
    }

    fn with_start(
        output: W,
        format: WavFormat,
        start: u64,
        is_stream: bool,
    ) -> Result<Self, Error> {
        let bits = format.bits_per_sample;
        let supported = if format.float {
            matches!(bits, 32 | 64)
        } else {
            matches!(bits, 8 | 16 | 24 | 32)
        };
        if !supported {
            return Err(bad(format!(
                "cannot write {bits}-bit {} WAV",
                if format.float { "float" } else { "integer" }
            )));
        }
        if format.channels == 0 || format.sample_rate == 0 {
            return Err(bad("WAV needs at least one channel and a sample rate"));
        }
        let fmt = describe(&format)?;

        let unknown_size = if is_stream { u32::MAX } else { 0 }.to_le_bytes();
        let mut header = Vec::with_capacity(80);
        header.extend_from_slice(b"RIFF");
        header.extend_from_slice(&unknown_size);
        header.extend_from_slice(b"WAVE");
        header.extend_from_slice(b"JUNK");
        header.extend_from_slice(&DS64_LEN.to_le_bytes());
        header.extend_from_slice(&[0; DS64_LEN as usize]);
        header.extend_from_slice(b"fmt ");
        header.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
        header.extend_from_slice(&fmt);
        header.extend_from_slice(b"data");
        header.extend_from_slice(&unknown_size);
        Ok(WavWriter {
            output,
            format,
            start,
            data_size_at: start + header.len() as u64 - 4,
            header_bytes: header.len() as u64,
            header,
            data_bytes: 0,
            rf64_threshold: u64::from(u32::MAX),
            is_stream,
        })
    }

    /// Puts a chunk in front of the samples, unless some are written.
    fn add_chunk(&mut self, id: &[u8; 4], body: &[u8]) {
        let Some(at) = self.header.len().checked_sub(8) else {
            return;
        };
        let Ok(size) = u32::try_from(body.len()) else {
            return;
        };
        let padding = &[0][..body.len() % 2];
        let chunk = [id, &size.to_le_bytes()[..], body, padding].concat();
        self.data_size_at += chunk.len() as u64;
        self.header_bytes += chunk.len() as u64;
        self.header.splice(at..at, chunk);
    }

    fn write_header(&mut self) -> Result<(), Error> {
        self.output.write_all(&std::mem::take(&mut self.header))?;
        Ok(())
    }

    fn check_block(
        &self,
        channels: u16,
        sample_rate: u32,
        bits: u8,
        float: bool,
    ) -> Result<(), Error> {
        let f = &self.format;
        if channels != f.channels
            || sample_rate != f.sample_rate
            || u16::from(bits) != f.bits_per_sample
            || float != f.float
        {
            return Err(bad("block does not match the WAV writer's format"));
        }
        Ok(())
    }

    /// Writes integer samples; the block must match the format.
    pub fn write_block(&mut self, block: &PcmBlock) -> Result<(), Error> {
        self.check_block(block.channels, block.sample_rate, block.bits_per_sample, false)?;
        let bits = u32::from(block.bits_per_sample);
        let (low, high) = crate::codec::flac::sample_range(bits);
        let width = (bits / 8) as usize;
        let mut bytes = Vec::with_capacity(block.samples.len() * width);
        for &s in &block.samples {
            if !(low..=high).contains(&i64::from(s)) {
                return Err(bad(format!("sample {s} does not fit in {bits} bits")));
            }
            if width == 1 {
                bytes.push((s + 128) as u8);
            } else {
                bytes.extend_from_slice(&s.to_le_bytes()[..width]);
            }
        }
        self.write_data(&bytes)
    }

    /// Writes float samples; the block must match the format.
    pub fn write_float(&mut self, block: &FloatBlock) -> Result<(), Error> {
        self.check_block(block.channels, block.sample_rate, block.bits_per_sample, true)?;
        let mut bytes = Vec::with_capacity(block.samples.len() * usize::from(block.bits_per_sample / 8));
        for &s in &block.samples {
            if block.bits_per_sample == 32 {
                bytes.extend_from_slice(&(s as f32).to_le_bytes());
            } else {
                bytes.extend_from_slice(&s.to_le_bytes());
            }
        }
        self.write_data(&bytes)
    }

    fn write_data(&mut self, bytes: &[u8]) -> Result<(), Error> {
        if !bytes.len().is_multiple_of(self.format.block_align()) {
            return Err(bad("block does not hold a whole number of sample frames"));
        }
        self.write_header()?;
        self.output.write_all(bytes)?;
        self.data_bytes += bytes.len() as u64;
        Ok(())
    }

    /// Pads the data to an even length, fills in the sizes and returns the
    /// output, positioned at the end of the file.
    pub fn finish(mut self) -> Result<W, Error> {
        self.write_header()?;
        if self.is_stream {
            // A padding byte would be taken for sound.
            self.output.flush()?;
            return Ok(self.output);
        }
        if self.data_bytes % 2 == 1 {
            self.output.write_all(&[0])?;
        }
        let end = self.output.stream_position()?;
        let riff_size = end - self.start - 8;
        let frames = self.data_bytes / self.format.block_align() as u64;
        if riff_size > self.rf64_threshold {
            self.output.seek(SeekFrom::Start(self.start))?;
            let mut head = Vec::with_capacity(12 + 8 + DS64_LEN as usize);
            head.extend_from_slice(b"RF64");
            head.extend_from_slice(&u32::MAX.to_le_bytes());
            head.extend_from_slice(b"WAVE");
            head.extend_from_slice(b"ds64");
            head.extend_from_slice(&DS64_LEN.to_le_bytes());
            head.extend_from_slice(&riff_size.to_le_bytes());
            head.extend_from_slice(&self.data_bytes.to_le_bytes());
            head.extend_from_slice(&frames.to_le_bytes());
            head.extend_from_slice(&0u32.to_le_bytes());
            self.output.write_all(&head)?;
            self.output.seek(SeekFrom::Start(self.data_size_at))?;
            self.output.write_all(&u32::MAX.to_le_bytes())?;
        } else {
            self.output.seek(SeekFrom::Start(self.start + 4))?;
            self.output.write_all(&(riff_size as u32).to_le_bytes())?;
            self.output.seek(SeekFrom::Start(self.data_size_at))?;
            self.output.write_all(&(self.data_bytes as u32).to_le_bytes())?;
        }
        self.output.seek(SeekFrom::Start(end))?;
        self.output.flush()?;
        Ok(self.output)
    }
}

/// Writes packets of raw samples to a WAV file. The track's extra data is
/// the speaker mask, as [`WavDemuxer`](crate::demux::WavDemuxer) gives it, or
/// empty for the usual one.
pub struct WavMuxer<W: Write + Seek> {
    writer: WavWriter<W>,
    track: Track,
    /// As long as it isn't written.
    about: Option<Metadata>,
}

impl<W: Write + Seek> WavMuxer<W> {
    pub fn new(output: W, tracks: Vec<Track>) -> Result<Self, Error> {
        let (track, format) = Self::format(tracks)?;
        Ok(WavMuxer { writer: WavWriter::new(output, format)?, track, about: None })
    }

    /// For an output that can't go back; see [`WavWriter::new_stream`].
    pub fn new_stream(output: W, tracks: Vec<Track>) -> Result<Self, Error> {
        let (track, format) = Self::format(tracks)?;
        Ok(WavMuxer { writer: WavWriter::new_stream(output, format)?, track, about: None })
    }

    fn format(tracks: Vec<Track>) -> Result<(Track, WavFormat), Error> {
        let track = only_track(tracks, "a WAV file", |codec| codec.sample_bytes().is_some())?;
        let format = format_of(&track).ok_or_else(|| bad("a WAV file needs a sound track"))?;
        Ok((track, format))
    }

    /// What the file is to say about itself: an `INFO` list, and an ID3 tag if
    /// that has no place for all of it. Nothing happens once there is a packet.
    pub fn set_metadata(&mut self, metadata: Metadata) {
        self.about = Some(metadata);
    }

    /// Adds that to a file whose first packet is at `time`.
    fn write_about(&mut self, time: Duration) {
        let Some(metadata) = self.about.take() else {
            return;
        };
        let metadata = metadata.counted_from(time);
        let list = info::write(&metadata.tags);
        if !list.is_empty() {
            self.writer.add_chunk(b"LIST", &list);
        }
        let fits = metadata.tags.groups().iter().all(|(name, values)| info::holds(name) && values.len() == 1);
        if !fits || !metadata.covers.is_empty() || !metadata.chapters.is_empty() {
            self.writer.add_chunk(b"id3 ", &id3::write(&metadata, Id3Version::V4));
        }
    }

    pub fn write_packet(&mut self, packet: &Packet) -> Result<(), Error> {
        if packet.track != self.track.id {
            return Err(bad(format!("unknown track {:?}", packet.track)));
        }
        self.write_about(packet.pts);
        self.writer.write_data(&packet.data)
    }

    pub fn flush(&mut self) -> Result<(), Error> {
        self.write_about(Duration::ZERO);
        self.writer.write_header()?;
        self.writer.output.flush()?;
        Ok(())
    }

    /// Fill in the sizes, close the file and report its size.
    pub fn finalize(mut self) -> Result<u64, Error> {
        self.write_about(Duration::ZERO);
        let writer = &self.writer;
        let padding = if writer.is_stream { 0 } else { writer.data_bytes % 2 };
        let size = writer.header_bytes + writer.data_bytes + padding;
        self.writer.finish()?;
        Ok(size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demux::wav::{WavBlock, WavReader};
    use std::io::Cursor;

    fn format(channels: u16, bits: u16, float: bool) -> WavFormat {
        WavFormat {
            channels,
            sample_rate: 48_000,
            bits_per_sample: bits,
            valid_bits: bits,
            float,
            channel_mask: None,
            law: None,
        }
    }

    fn format_tag(file: &[u8]) -> u16 {
        // RIFF header (12), JUNK chunk (8 + 28), fmt chunk header (8).
        u16::from_le_bytes([file[56], file[57]])
    }

    fn write_ints(format: WavFormat, samples: &[i32], threshold: Option<u64>) -> Vec<u8> {
        let mut writer = WavWriter::new(Cursor::new(Vec::new()), format.clone()).unwrap();
        if let Some(threshold) = threshold {
            writer.rf64_threshold = threshold;
        }
        writer
            .write_block(&PcmBlock {
                samples: samples.to_vec(),
                channels: format.channels,
                sample_rate: format.sample_rate,
                bits_per_sample: format.bits_per_sample as u8,
            })
            .unwrap();
        writer.finish().unwrap().into_inner()
    }

    fn read_ints(file: &[u8]) -> Vec<i32> {
        let mut reader = WavReader::new(file).unwrap();
        let mut out = Vec::new();
        while let Some(block) = reader.read_block().unwrap() {
            let WavBlock::Int(block) = block else {
                panic!("float block");
            };
            out.extend(block.samples);
        }
        out
    }

    #[test]
    fn header_kind_follows_channels_and_bits() {
        let stereo16 = write_ints(format(2, 16, false), &[1, -1], None);
        assert_eq!(&stereo16[0..4], b"RIFF");
        assert_eq!(format_tag(&stereo16), FORMAT_PCM);
        let stereo24 = write_ints(format(2, 24, false), &[1, -1], None);
        assert_eq!(format_tag(&stereo24), FORMAT_EXTENSIBLE);
        let reader = WavReader::new(&stereo24[..]).unwrap();
        assert!(reader.is_extensible());
        assert_eq!(reader.format().channel_mask, Some(0x3));
        let six = write_ints(format(6, 16, false), &[0; 6], None);
        assert_eq!(format_tag(&six), FORMAT_EXTENSIBLE);
        assert_eq!(WavReader::new(&six[..]).unwrap().format().channel_mask, Some(0x3F));
        assert_eq!(
            u32::from_le_bytes(stereo16[4..8].try_into().unwrap()) as usize,
            stereo16.len() - 8
        );
    }

    #[test]
    fn rf64_past_the_threshold() {
        let samples: Vec<i32> = (0..301).map(|i| i * 100 - 15_000).collect();
        let file = write_ints(format(1, 16, false), &samples, Some(100));
        assert_eq!(&file[0..4], b"RF64");
        assert_eq!(&file[12..16], b"ds64");
        let reader = WavReader::new(&file[..]).unwrap();
        assert!(reader.is_rf64());
        assert_eq!(read_ints(&file), samples);
        // Odd data length: padded.
        assert_eq!(file.len() % 2, 0);
    }

    #[test]
    fn out_of_range_and_mismatched_blocks_are_refused() {
        let mut writer = WavWriter::new(Cursor::new(Vec::new()), format(1, 8, false)).unwrap();
        let block = |samples: Vec<i32>, bits| PcmBlock {
            samples,
            channels: 1,
            sample_rate: 48_000,
            bits_per_sample: bits,
        };
        assert!(writer.write_block(&block(vec![128], 8)).is_err());
        assert!(writer.write_block(&block(vec![1], 16)).is_err());
        assert!(WavWriter::new(Cursor::new(Vec::new()), format(1, 12, false)).is_err());
        assert!(WavWriter::new(Cursor::new(Vec::new()), format(1, 16, true)).is_err());
    }
    #[test]
    fn packets_come_back_with_their_format_and_speaker_mask() {
        use crate::demux::{Demuxer, WavDemuxer};
        for file in [
            &include_bytes!("../../tests/fixtures/wav-s24-ext-stereo.wav")[..],
            include_bytes!("../../tests/fixtures/wav-f32-mono.wav"),
        ] {
            let mut source = WavDemuxer::new(file).unwrap();
            let mut out = Cursor::new(Vec::new());
            let mut muxer = WavMuxer::new(&mut out, source.tracks().to_vec()).unwrap();
            let mut samples = Vec::new();
            while let Some(packet) = source.read_packet().unwrap() {
                muxer.write_packet(&packet).unwrap();
                samples.extend_from_slice(&packet.data);
            }
            let size = muxer.finalize().unwrap();
            let out = out.into_inner();
            assert_eq!(size, out.len() as u64);
            let mut copy = WavDemuxer::new(&out).unwrap();
            assert_eq!(copy.tracks()[0].codec, source.tracks()[0].codec);
            let kind = |demuxer: &WavDemuxer| format!("{:?}", demuxer.tracks()[0].kind);
            assert_eq!(kind(&copy), kind(&source));
            let first = copy.read_packet().unwrap().unwrap();
            assert_eq!(first.data[..], samples[..first.data.len()]);
        }
        // A mask that is not the usual one for its channels is kept.
        let mut track = WavDemuxer::new(include_bytes!("../../tests/fixtures/wav-f32-mono.wav"))
            .unwrap()
            .tracks()[0]
            .clone();
        track.extra_data = vec![1, 0, 0, 0];
        let mut out = Cursor::new(Vec::new());
        WavMuxer::new(&mut out, vec![track]).unwrap().finalize().unwrap();
        let copy = WavDemuxer::new(out.get_ref()).unwrap();
        assert_eq!(copy.tracks()[0].extra_data, [1, 0, 0, 0]);
    }
}
