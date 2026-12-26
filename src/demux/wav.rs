//! WAV reading: RIFF and RF64 (`ds64`) files, with a `fmt ` chunk of
//! `WAVE_FORMAT_PCM`, `WAVE_FORMAT_IEEE_FLOAT` or `WAVE_FORMAT_EXTENSIBLE`
//! (PCM or float subformat), then the `data` chunk's samples in blocks.
//!
//! Integer samples come out as [`PcmBlock`]s (8-bit, unsigned in the file,
//! is made signed by subtracting 128). Float samples come out as
//! [`FloatBlock`]s, widened to `f64` so 32- and 64-bit files share one type.

use std::io::{self, Read};

pub use crate::codec::flac::PcmBlock;
use crate::Error;

/// `fmt ` format tags.
pub const FORMAT_PCM: u16 = 1;
pub const FORMAT_IEEE_FLOAT: u16 = 3;
pub const FORMAT_EXTENSIBLE: u16 = 0xFFFE;

/// The last 14 bytes of the PCM and float subformat GUIDs; their first two
/// bytes are the format tag, little-endian.
pub const SUBFORMAT_GUID_TAIL: [u8; 14] = [
    0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

/// Most bytes one call to [`WavReader::read_block`] reads.
const MAX_BLOCK_BYTES: usize = 1 << 20;
/// Most sample frames one block holds.
const MAX_BLOCK_FRAMES: usize = 4096;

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
}

impl WavFormat {
    /// Bytes one sample frame (a sample of every channel) takes.
    pub fn block_align(&self) -> usize {
        usize::from(self.channels) * usize::from(self.bits_per_sample / 8)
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
fn parse_format(body: &[u8], chunk_len: u32) -> Result<(WavFormat, bool), Error> {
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
    let float = match tag {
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
            return Err(bad(format!(
                "WAV format tag {other:#06x} is not supported (only PCM and float)"
            )))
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

    /// The next block of up to 4096 sample frames, or `None` at the end of
    /// the data.
    pub fn read_block(&mut self) -> Result<Option<WavBlock>, Error> {
        let align = self.format.block_align();
        let mut frames = (MAX_BLOCK_BYTES / align).clamp(1, MAX_BLOCK_FRAMES);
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
}
