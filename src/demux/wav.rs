//! WAV reading: RIFF and RF64 (`ds64`) files, with a `fmt ` chunk of
//! `WAVE_FORMAT_PCM`, `WAVE_FORMAT_IEEE_FLOAT`, `WAVE_FORMAT_ALAW`,
//! `WAVE_FORMAT_MULAW` or `WAVE_FORMAT_EXTENSIBLE` (with one of those as its
//! subformat), then the `data` chunk's samples in blocks.
//!
//! Integer samples come out as [`PcmBlock`]s (8-bit, unsigned in the file,
//! is made signed by subtracting 128). Float samples come out as
//! [`FloatBlock`]s, widened to `f64` so 32- and 64-bit files share one type.
//!
//! [`WavDemuxer`] gives the same samples as packets, in the file's own bytes.

use std::io::{self, Read};
use std::time::Duration;

use crate::audio::format::SampleFormat;
use crate::audio::SampleClock;
pub use crate::codec::flac::PcmBlock;
use crate::codec::g711::Law;
use crate::media::tags::{id3, info};
use crate::media::{Codec, Metadata, Packet, Track, TrackId, TrackKind};
use crate::Error;

use super::{no_usable_track, Demuxer, SkippedKind, SkippedTrack, Source};

/// `fmt ` format tags.
pub const FORMAT_PCM: u16 = 1;
pub const FORMAT_IEEE_FLOAT: u16 = 3;
pub const FORMAT_ALAW: u16 = 6;
pub const FORMAT_MULAW: u16 = 7;
pub const FORMAT_EXTENSIBLE: u16 = 0xFFFE;

/// The last 14 bytes of the PCM and float subformat GUIDs; their first two
/// bytes are the format tag, little-endian.
pub const SUBFORMAT_GUID_TAIL: [u8; 14] = [
    0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

/// Most bytes one call to [`WavReader::read_block`] reads.
const MAX_BLOCK_BYTES: usize = 1 << 20;
/// Most chunks that are looked at for tags.
const MAX_CHUNKS: usize = 1000;

fn bad(message: impl Into<String>) -> Error {
    Error::Demux(message.into())
}

/// Interleaved floating-point samples.
#[derive(Debug, Clone, PartialEq)]
pub struct FloatBlock {
    /// Interleaved; 32-bit file samples are widened exactly.
    pub samples: Vec<f64>,
    pub channels: u16,
    pub sample_rate: u32,
    /// 32 or 64: the width in the file.
    pub bits_per_sample: u8,
}

/// One block of samples from a WAV file.
#[derive(Debug, Clone, PartialEq)]
pub enum WavBlock {
    Int(PcmBlock),
    Float(FloatBlock),
}

/// The sample layout a `fmt ` chunk describes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WavFormat {
    pub channels: u16,
    pub sample_rate: u32,
    /// Bits each sample takes in the file: 8, 16, 24 or 32 for integers, 32
    /// or 64 for floats.
    pub bits_per_sample: u16,
    /// EXTENSIBLE's count of meaningful bits; otherwise `bits_per_sample`.
    pub valid_bits: u16,
    pub float: bool,
    /// EXTENSIBLE's speaker mask.
    pub channel_mask: Option<u32>,
    /// For G.711, whose 8 bits stand for a sample of 16.
    pub law: Option<Law>,
}

impl WavFormat {
    /// Bytes one sample frame (a sample of every channel) takes.
    pub fn block_align(&self) -> usize {
        usize::from(self.channels) * usize::from(self.bits_per_sample / 8)
    }

    /// How the samples are stored.
    pub fn codec(&self) -> Codec {
        Codec::Pcm(match (self.law, self.float, self.bits_per_sample) {
            (Some(Law::A), ..) => return Codec::Pcma,
            (Some(Law::Mu), ..) => return Codec::Pcmu,
            (_, false, 8) => SampleFormat::U8,
            (_, false, 16) => SampleFormat::S16,
            (_, false, 24) => SampleFormat::S24,
            (_, false, _) => SampleFormat::S32,
            (_, true, 32) => SampleFormat::F32,
            (_, true, _) => SampleFormat::F64,
        })
    }

    /// Sample frames in a block: a power of two that lasts up to a tenth of a
    /// second, as in ffmpeg, whose filters look at `enable` once for each.
    fn block_frames(&self) -> usize {
        let most = 1 << (self.sample_rate / 10).max(1).ilog2().min(16);
        (MAX_BLOCK_BYTES / self.block_align()).clamp(1, most)
    }
}

/// ffmpeg's name for a format tag, for the formats that turn up most.
pub(super) fn format_name(tag: u16) -> String {
    match tag {
        0x02 => "adpcm_ms".into(),
        0x11 => "adpcm_ima_wav".into(),
        0x55 => "mp3".into(),
        _ => format!("format {tag:#06x}"),
    }
}

/// Reads a WAV file's header on creation, then its samples block by block.
pub struct WavReader<R: Read> {
    input: R,
    format: WavFormat,
    rf64: bool,
    extensible: bool,
    /// Bytes of sample data left; `None` reads to the end of the input.
    data_left: Option<u64>,
}

/// Reads up to `buf.len()` bytes, fewer only at the end of the input.
fn read_full(input: &mut impl Read, buf: &mut [u8]) -> Result<usize, Error> {
    let mut filled = 0;
    while filled < buf.len() {
        match input.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e.into()),
        }
    }
    Ok(filled)
}

fn read_exact(input: &mut impl Read, buf: &mut [u8], what: &str) -> Result<(), Error> {
    if read_full(input, buf)? < buf.len() {
        return Err(bad(format!("WAV {what} runs past the end of the file")));
    }
    Ok(())
}

/// Skips `count` bytes of a chunk without holding them.
fn skip(input: &mut impl Read, count: u64, what: &str) -> Result<(), Error> {
    let skipped = io::copy(&mut input.take(count), &mut io::sink())?;
    if skipped < count {
        return Err(bad(format!(
            "WAV {what} claims {count} bytes, but only {skipped} remain"
        )));
    }
    Ok(())
}

fn u16_at(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().expect("8 bytes"))
}

/// Reads a `fmt ` chunk body (at most its first 40 bytes are needed).
pub(super) fn parse_format(body: &[u8], chunk_len: u32) -> Result<(WavFormat, bool), Error> {
    if chunk_len < 16 || body.len() < 16 {
        return Err(bad(format!("WAV fmt chunk of {chunk_len} bytes is too short")));
    }
    let mut tag = u16_at(body, 0);
    let channels = u16_at(body, 2);
    let sample_rate = u32_at(body, 4);
    let block_align = u16_at(body, 12);
    let bits = u16_at(body, 14);
    let mut valid_bits = bits;
    let mut channel_mask = None;
    let extensible = tag == FORMAT_EXTENSIBLE;
    if extensible {
        if body.len() < 40 || u16_at(body, 16) < 22 {
            return Err(bad("WAV EXTENSIBLE fmt chunk is too short"));
        }
        valid_bits = u16_at(body, 18);
        channel_mask = Some(u32_at(body, 20));
        if body[26..40] != SUBFORMAT_GUID_TAIL {
            return Err(bad("WAV EXTENSIBLE subformat is not PCM or float"));
        }
        tag = u16_at(body, 24);
        if valid_bits == 0 || valid_bits > bits {
            valid_bits = bits;
        }
    }
    let law = match tag {
        FORMAT_ALAW => Some(Law::A),
        FORMAT_MULAW => Some(Law::Mu),
        _ => None,
    };
    let float = match tag {
        _ if law.is_some() => {
            if bits != 8 {
                return Err(bad(format!("{bits}-bit G.711 WAV is not supported")));
            }
            false
        }
        FORMAT_PCM => {
            if !matches!(bits, 8 | 16 | 24 | 32) {
                return Err(bad(format!("{bits}-bit integer WAV is not supported")));
            }
            false
        }
        FORMAT_IEEE_FLOAT => {
            if !matches!(bits, 32 | 64) {
                return Err(bad(format!("{bits}-bit float WAV is not supported")));
            }
            true
        }
        other => {
            return Err(no_usable_track(&[SkippedTrack {
                id: 1,
                kind: SkippedKind::Audio,
                format: format_name(other),
            }]))
        }
    };
    if channels == 0 {
        return Err(bad("WAV fmt chunk gives 0 channels"));
    }
    if sample_rate == 0 {
        return Err(bad("WAV fmt chunk gives a sample rate of 0"));
    }
    let format = WavFormat {
        channels,
        sample_rate,
        bits_per_sample: bits,
        valid_bits,
        float,
        channel_mask,
        law,
    };
    if usize::from(block_align) != format.block_align() {
        return Err(bad(format!(
            "WAV block align {block_align} does not match {channels} channels of {bits} bits"
        )));
    }
    Ok((format, extensible))
}

impl<R: Read> WavReader<R> {
    /// Reads the header up to the start of the `data` chunk.
    pub fn new(mut input: R) -> Result<Self, Error> {
        let mut head = [0u8; 12];
        read_exact(&mut input, &mut head, "header")?;
        let rf64 = match &head[0..4] {
            b"RIFF" => false,
            b"RF64" | b"BW64" => true,
            _ => return Err(bad("not a WAV file (no RIFF or RF64 header)")),
        };
        if &head[8..12] != b"WAVE" {
            return Err(bad("RIFF file is not WAVE"));
        }
        let mut format = None;
        let mut ds64_data_size = None;
        loop {
            let mut chunk = [0u8; 8];
            if read_full(&mut input, &mut chunk)? < chunk.len() {
                return Err(bad("WAV file has no data chunk"));
            }
            let id = [chunk[0], chunk[1], chunk[2], chunk[3]];
            let len = u32_at(&chunk, 4);
            match &id {
                b"ds64" if rf64 => {
                    if len < 24 {
                        return Err(bad("WAV ds64 chunk is too short"));
                    }
                    let mut body = [0u8; 24];
                    read_exact(&mut input, &mut body, "ds64 chunk")?;
                    ds64_data_size = Some(u64_at(&body, 8));
                    skip(&mut input, u64::from(len - 24) + u64::from(len & 1), "ds64 chunk")?;
                }
                b"fmt " => {
                    let keep = len.min(40) as usize;
                    let mut body = [0u8; 40];
                    read_exact(&mut input, &mut body[..keep], "fmt chunk")?;
                    format = Some(parse_format(&body[..keep], len)?);
                    skip(&mut input, u64::from(len) - keep as u64 + u64::from(len & 1), "fmt chunk")?;
                }
                b"data" => {
                    let Some((format, extensible)) = format else {
                        return Err(bad("WAV data chunk comes before the fmt chunk"));
                    };
                    let data_left = if rf64 && len == u32::MAX {
                        Some(ds64_data_size.ok_or_else(|| bad("RF64 file has no ds64 chunk"))?)
                    } else if !rf64 && (len == 0 || len == u32::MAX) {
                        None
                    } else {
                        Some(u64::from(len))
                    };
                    return Ok(WavReader {
                        input,
                        format,
                        rf64,
                        extensible,
                        data_left,
                    });
                }
                _ => {
                    // Any other chunk, and its pad byte when its size is odd.
                    skip(&mut input, u64::from(len) + u64::from(len & 1), "chunk")?;
                }
            }
        }
    }

    pub fn format(&self) -> &WavFormat {
        &self.format
    }

    /// Whether the file is RF64 (64-bit sizes in a `ds64` chunk).
    pub fn is_rf64(&self) -> bool {
        self.rf64
    }

    /// Whether the `fmt ` chunk is `WAVE_FORMAT_EXTENSIBLE`.
    pub fn is_extensible(&self) -> bool {
        self.extensible
    }

    /// The next block of up to a tenth of a second, or `None` at the end of the
    /// data.
    pub fn read_block(&mut self) -> Result<Option<WavBlock>, Error> {
        let align = self.format.block_align();
        let mut frames = self.format.block_frames();
        if let Some(left) = self.data_left {
            frames = frames.min(usize::try_from(left / align as u64).unwrap_or(usize::MAX));
            if frames == 0 {
                if left != 0 {
                    return Err(bad("WAV data size is not a whole number of sample frames"));
                }
                return Ok(None);
            }
        }
        let mut buf = vec![0u8; frames * align];
        let got = read_full(&mut self.input, &mut buf)?;
        if let Some(left) = self.data_left.as_mut() {
            if got < buf.len() {
                return Err(bad("WAV data chunk is cut short"));
            }
            *left -= got as u64;
        } else if got == 0 {
            return Ok(None);
        } else if got % align != 0 {
            return Err(bad("WAV data ends inside a sample frame"));
        }
        buf.truncate(got);
        Ok(Some(self.convert(&buf)))
    }

    fn convert(&self, bytes: &[u8]) -> WavBlock {
        let format = &self.format;
        let width = usize::from(format.bits_per_sample / 8);
        let chunks = bytes.chunks_exact(width);
        if format.float {
            let samples = if width == 4 {
                chunks
                    .map(|b| f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]])))
                    .collect()
            } else {
                chunks
                    .map(|b| f64::from_le_bytes(b.try_into().expect("8 bytes")))
                    .collect()
            };
            return WavBlock::Float(FloatBlock {
                samples,
                channels: format.channels,
                sample_rate: format.sample_rate,
                bits_per_sample: format.bits_per_sample as u8,
            });
        }
        if let Some(law) = format.law {
            return WavBlock::Int(PcmBlock {
                samples: bytes.iter().map(|&byte| law.expand(byte).into()).collect(),
                channels: format.channels,
                sample_rate: format.sample_rate,
                bits_per_sample: 16,
            });
        }
        let samples = match width {
            1 => chunks.map(|b| i32::from(b[0]) - 128).collect(),
            2 => chunks.map(|b| i32::from(i16::from_le_bytes([b[0], b[1]]))).collect(),
            3 => chunks
                .map(|b| i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8)
                .collect(),
            _ => chunks
                .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
        };
        WavBlock::Int(PcmBlock {
            samples,
            channels: format.channels,
            sample_rate: format.sample_rate,
            bits_per_sample: format.bits_per_sample as u8,
        })
    }
}

/// Reads a WAV file's samples as packets of up to 4096 for every channel.
///
/// The track's codec says how they are stored, and its extra data is the
/// speaker mask as four bytes, little-endian, when the file has one.
pub struct WavDemuxer {
    source: Source,
    /// Where the samples are that have not been read yet.
    left: std::ops::Range<u64>,
    /// Where the samples start, and where the chunk with them ends if the file
    /// says so. `None` for bare samples, which have no chunks.
    data: Option<(u64, Option<u64>)>,
    tracks: Vec<Track>,
    clock: SampleClock,
    block_align: usize,
    packet_bytes: usize,
    damage: Option<&'static str>,
}

impl WavDemuxer {
    pub fn new(data: &[u8]) -> Result<Self, Error> {
        Self::from_bytes(bytes::Bytes::copy_from_slice(data))
    }

    /// Read from `data`, with each packet's bytes a slice of the same buffer.
    pub fn from_bytes(data: bytes::Bytes) -> Result<Self, Error> {
        Self::from_source(data.into())
    }

    /// Read from `source`, each packet's bytes when it is its turn.
    pub fn from_source(source: Source) -> Result<Self, Error> {
        let reader = WavReader::new(source.reader())?;
        let start = reader.input.position;
        let left = source.len() - start;
        let (format, stated) = (reader.format, reader.data_left);
        let length = stated.unwrap_or(left).min(left);
        let whole = length - length % format.block_align() as u64;
        let mut demuxer = Self::with_format(source, start..start + whole, format)?;
        let end = |length: u64| start.checked_add(length)?.checked_add(length % 2);
        demuxer.data = Some((start, stated.and_then(end)));
        if stated.is_some_and(|stated| stated > left) {
            demuxer.damage = Some("the file has been cut short; what is there is read");
        } else if whole < length {
            demuxer.damage = Some("the file ends inside a sample, which is left out");
        }
        Ok(demuxer)
    }

    /// Samples without a header, which somebody has to describe. What is left
    /// of the last one at the end is not read.
    pub fn bare(
        source: Source,
        codec: Codec,
        channels: u8,
        sample_rate: u32,
    ) -> Result<Self, Error> {
        if channels == 0 || sample_rate == 0 {
            return Err(bad("sound needs at least one channel and a sample rate"));
        }
        let bytes = codec.sample_bytes().ok_or_else(|| bad("only raw samples need no header"))?;
        let bits = bytes as u16 * 8;
        let format = WavFormat {
            channels: channels.into(),
            sample_rate,
            bits_per_sample: bits,
            valid_bits: bits,
            float: matches!(codec, Codec::Pcm(format) if format.is_float()),
            channel_mask: None,
            law: Law::of(codec),
        };
        let length = source.len() - source.len() % format.block_align() as u64;
        Self::with_format(source, 0..length, format)
    }

    pub(super) fn with_format(
        source: Source,
        samples: std::ops::Range<u64>,
        format: WavFormat,
    ) -> Result<Self, Error> {
        let channels = u8::try_from(format.channels)
            .map_err(|_| bad(format!("{} channels are not supported", format.channels)))?;
        Ok(WavDemuxer {
            left: samples,
            data: None,
            source,
            tracks: vec![Track {
                id: TrackId(1),
                codec: format.codec(),
                kind: TrackKind::Audio {
                    sample_rate: format.sample_rate,
                    channels,
                },
                extra_data: format
                    .channel_mask
                    .map_or(Vec::new(), |mask| mask.to_le_bytes().to_vec()),
            }],
            clock: SampleClock::new(format.sample_rate, Duration::ZERO),
            block_align: format.block_align(),
            packet_bytes: format.block_frames() * format.block_align(),
            damage: None,
        })
    }
}

impl Demuxer for WavDemuxer {
    fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    fn read_packet(&mut self) -> Result<Option<Packet>, Error> {
        if self.left.is_empty() {
            return Ok(None);
        }
        let end = self.left.end.min(self.left.start + self.packet_bytes as u64);
        let data = if self.source.reaches(end)? {
            self.source.read(self.left.start..end)?
        } else {
            // A pipe that ends.
            let data = self.source.read_up_to(self.left.start, end - self.left.start)?;
            if data.len() < self.block_align {
                self.left = end..end;
                return Ok(None);
            }
            data.slice(..data.len() - data.len() % self.block_align)
        };
        self.left.start = end;
        let pts = self.clock.time(self.clock.count());
        self.clock.advance((data.len() / self.block_align) as u64);
        Ok(Some(Packet {
            track: self.tracks[0].id,
            pts,
            keyframe: true,
            data,
        }))
    }

    fn damage(&self) -> Option<&str> {
        self.damage
    }

    /// From an `INFO` list and an ID3 tag, which can be on either side of the
    /// samples.
    fn metadata(&mut self) -> Result<Metadata, Error> {
        let Some((samples, samples_end)) = self.data else {
            return Ok(Metadata::default());
        };
        let mut about = Metadata::default();
        let mut list = Vec::new();
        // Behind `RIFF`, the size, and `WAVE`.
        let mut at = 12;
        for _ in 0..MAX_CHUNKS {
            let head = self.source.read_up_to(at, 8)?;
            if head.len() < 8 {
                break;
            }
            let (start, length) = (at + 8, u64::from(u32_at(&head, 4)));
            if start == samples {
                let Some(end) = samples_end else {
                    break;
                };
                at = end;
                continue;
            }
            match &head[..4] {
                b"LIST" => {
                    if &self.source.read_up_to(start, 4)?[..] == info::MARK {
                        list.push(self.source.read_up_to(start + 4, length.saturating_sub(4))?);
                    }
                }
                b"id3 " | b"ID3 " => {
                    let tag = id3::read(&self.source.read_up_to(start, length)?);
                    about.tags.fill_from(&tag.tags);
                    about.chapters.extend(tag.chapters);
                    about.covers.extend(tag.covers);
                }
                _ => {}
            }
            at = start + length + length % 2;
        }
        // ID3 keeps several values apart, and says which characters it means.
        for list in list {
            about.tags.fill_from(&info::read(&list));
        }
        Ok(about)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A plain RIFF file with the given chunks after `fmt `.
    fn wav(format_tag: u16, channels: u16, bits: u16, extra: &[u8], data: &[u8]) -> Vec<u8> {
        let mut fmt = Vec::new();
        fmt.extend_from_slice(&format_tag.to_le_bytes());
        fmt.extend_from_slice(&channels.to_le_bytes());
        fmt.extend_from_slice(&8000u32.to_le_bytes());
        let align = channels * bits / 8;
        fmt.extend_from_slice(&(8000 * u32::from(align)).to_le_bytes());
        fmt.extend_from_slice(&align.to_le_bytes());
        fmt.extend_from_slice(&bits.to_le_bytes());
        let mut out = b"RIFF\0\0\0\0WAVE".to_vec();
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
        out.extend_from_slice(&fmt);
        out.extend_from_slice(extra);
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
        out
    }

    fn int_samples(file: &[u8]) -> Vec<i32> {
        let mut reader = WavReader::new(file).unwrap();
        let mut out = Vec::new();
        while let Some(block) = reader.read_block().unwrap() {
            match block {
                WavBlock::Int(b) => out.extend(b.samples),
                WavBlock::Float(_) => panic!("float block"),
            }
        }
        out
    }

    #[test]
    fn eight_bit_is_offset_by_128() {
        let file = wav(FORMAT_PCM, 1, 8, &[], &[0, 128, 255, 127]);
        assert_eq!(int_samples(&file), [-128, 0, 127, -1]);
    }

    #[test]
    fn odd_chunk_is_skipped_with_its_pad_byte() {
        // A 3-byte LIST chunk, its pad byte, then data.
        let extra = b"LIST\x03\0\0\0abc\0";
        let file = wav(FORMAT_PCM, 1, 16, extra, &[0x01, 0x02, 0xFF, 0xFF]);
        assert_eq!(int_samples(&file), [0x0201, -1]);
    }

    #[test]
    fn twenty_four_bit_is_sign_extended() {
        let file = wav(FORMAT_PCM, 2, 24, &[], &[0xFF, 0xFF, 0x7F, 0x00, 0x00, 0x80]);
        assert_eq!(int_samples(&file), [8_388_607, -8_388_608]);
    }

    #[test]
    fn unknown_size_reads_to_the_end() {
        let mut file = wav(FORMAT_PCM, 1, 16, &[], &[1, 0, 2, 0]);
        let at = file.len() - 8;
        file[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(int_samples(&file), [1, 2]);
        file[at..at + 4].copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(int_samples(&file), [1, 2]);
    }

    #[test]
    fn bad_files_are_errors() {
        // Data size past the end.
        let mut file = wav(FORMAT_PCM, 1, 16, &[], &[1, 0, 2, 0]);
        let at = file.len() - 8;
        file[at] = 6;
        let mut reader = WavReader::new(&file[..]).unwrap();
        assert!(reader.read_block().is_err());
        // A chunk claiming more than the file has.
        let file = wav(FORMAT_PCM, 1, 16, b"junk\xFF\xFF\0\0", &[]);
        assert!(WavReader::new(&file[..]).is_err());
        // Unsupported tag, bad block align, no data chunk.
        assert!(WavReader::new(&wav(2, 1, 16, &[], &[])[..]).is_err());
        let mut file = wav(FORMAT_PCM, 2, 16, &[], &[]);
        file[32] = 3;
        assert!(WavReader::new(&file[..]).is_err());
        let file = wav(FORMAT_PCM, 1, 16, &[], &[]);
        assert!(WavReader::new(&file[..file.len() - 8]).is_err());
    }
    #[test]
    fn packets_are_the_files_own_bytes() {
        // 800 stereo samples: a packet of 512 and one of 288.
        let samples: Vec<u8> = (0..3200u32).map(|n| (n * 7) as u8).collect();
        let file = wav(FORMAT_PCM, 2, 16, &[], &samples);
        let mut demuxer = WavDemuxer::new(&file).unwrap();
        let track = demuxer.tracks()[0].clone();
        assert_eq!(track.codec, Codec::Pcm(SampleFormat::S16));
        assert!(matches!(track.kind, TrackKind::Audio { sample_rate: 8000, channels: 2 }));
        assert!(track.extra_data.is_empty());
        let first = demuxer.read_packet().unwrap().unwrap();
        let second = demuxer.read_packet().unwrap().unwrap();
        assert!(demuxer.read_packet().unwrap().is_none());
        assert_eq!((first.data.len(), first.pts), (2048, Duration::ZERO));
        assert_eq!((second.data.len(), second.pts), (1152, Duration::from_millis(64)));
        assert_eq!([&first.data[..], &second.data[..]].concat(), samples);
    }

    #[test]
    fn the_demuxer_knows_every_sample_format_and_the_speaker_mask() {
        let codec = |tag, bits: u16| {
            let file = wav(tag, 1, bits, &[], &vec![0; usize::from(bits)]);
            let demuxer = WavDemuxer::new(&file).unwrap();
            demuxer.tracks()[0].codec
        };
        assert_eq!(codec(FORMAT_PCM, 8), Codec::Pcm(SampleFormat::U8));
        assert_eq!(codec(FORMAT_PCM, 24), Codec::Pcm(SampleFormat::S24));
        assert_eq!(codec(FORMAT_PCM, 32), Codec::Pcm(SampleFormat::S32));
        assert_eq!(codec(FORMAT_IEEE_FLOAT, 32), Codec::Pcm(SampleFormat::F32));
        assert_eq!(codec(FORMAT_IEEE_FLOAT, 64), Codec::Pcm(SampleFormat::F64));
        assert_eq!(codec(FORMAT_ALAW, 8), Codec::Pcma);
        assert_eq!(codec(FORMAT_MULAW, 8), Codec::Pcmu);

        let file = include_bytes!("../../tests/fixtures/wav-s24-ext-stereo.wav");
        let demuxer = WavDemuxer::new(file).unwrap();
        assert_eq!(demuxer.tracks()[0].codec, Codec::Pcm(SampleFormat::S24));
        // Front left and front right.
        assert_eq!(demuxer.tracks()[0].extra_data, [3, 0, 0, 0]);
    }

    #[test]
    fn the_demuxer_names_what_it_cannot_read() {
        let error = |file: &[u8]| WavDemuxer::new(file).err().unwrap().to_string();
        let adpcm = wav(0x11, 1, 4, &[], &[0; 4]);
        assert!(error(&adpcm).contains("no usable track (found adpcm_ima_wav audio)"));
    }

    #[test]
    fn a_file_that_was_cut_short_is_read_as_far_as_it_goes() {
        let read = |file: &[u8]| {
            let mut demuxer = WavDemuxer::new(file).unwrap();
            let damage = demuxer.damage().unwrap().to_string();
            (demuxer.read_packet().unwrap().unwrap().data.len(), damage)
        };
        let mut cut = wav(FORMAT_PCM, 1, 16, &[], &[0; 8]);
        cut.truncate(cut.len() - 3);
        let (length, damage) = read(&cut);
        assert_eq!(length, 4);
        assert!(damage.contains("cut short"));
        let (length, damage) = read(&wav(FORMAT_PCM, 2, 16, &[], &[0; 6]));
        assert_eq!(length, 4);
        assert!(damage.contains("inside a sample"));
        assert!(WavDemuxer::new(&wav(FORMAT_PCM, 2, 16, &[], &[0; 8])).unwrap().damage().is_none());
    }
}
