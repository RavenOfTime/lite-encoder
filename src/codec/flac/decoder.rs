//! Decoding a native FLAC stream frame by frame: each frame's header is
//! checked against STREAMINFO, its subframes decoded and its channels
//! decorrelated, and its CRC-16 checked. At the end the sample count and the
//! MD5 of every decoded sample are compared with STREAMINFO.

use super::bits::BitReader;
use super::crc::crc16;
use super::frame::{self, ChannelAssignment};
use super::md5::Md5;
use super::metadata::{self, StreamInfo};
use super::{sample_range, subframe, PcmBlock};
use crate::avx2::{self, Kernel};
use crate::Error;

fn bad(message: impl Into<String>) -> Error {
    Error::Decode(message.into())
}

/// Reads frames from a whole native FLAC stream held in memory.
pub struct FlacReader<'a> {
    data: &'a [u8],
    info: StreamInfo,
    /// Where the next frame starts.
    pos: usize,
    /// One buffer per channel, a block long.
    channels: Vec<Vec<i32>>,
    md5: Md5,
    /// Samples per channel decoded so far.
    decoded: u64,
    frames: u64,
    /// A frame failed: the sample count and MD5 can no longer match, and the
    /// next call looks for the next valid frame header.
    damaged: bool,
    resync: bool,
    finished: bool,
}

impl<'a> FlacReader<'a> {
    /// Checks the `fLaC` marker, reads every metadata block and refuses
    /// streams outside what this decoder handles.
    pub fn new(data: &'a [u8]) -> Result<Self, Error> {
        let meta = metadata::read(data)?;
        let info = meta.stream_info;
        info.check_supported()?;
        Ok(FlacReader {
            data,
            channels: vec![Vec::new(); usize::from(info.channels)],
            info,
            pos: meta.frames_start,
            md5: Md5::new(),
            decoded: 0,
            frames: 0,
            damaged: false,
            resync: false,
            finished: false,
        })
    }

    pub fn stream_info(&self) -> &StreamInfo {
        &self.info
    }

    /// Byte offset of the next frame.
    pub fn position(&self) -> usize {
        self.pos
    }

    /// Frames decoded so far.
    pub fn frames(&self) -> u64 {
        self.frames
    }

    /// Samples per channel decoded so far.
    pub fn samples(&self) -> u64 {
        self.decoded
    }

    /// The next frame's samples, or `None` after the last frame.
    ///
    /// The end of the stream is where the data ends, or where STREAMINFO's
    /// sample count is reached (anything after is ignored). At the end the
    /// sample count and MD5 are checked, unless a frame failed earlier.
    ///
    /// After an error the reader can go on: the next call skips to the next
    /// frame sync code whose header has a matching CRC-8.
    pub fn next_block(&mut self) -> Result<Option<PcmBlock>, Error> {
        if self.finished {
            return Ok(None);
        }
        if self.resync {
            self.resync = false;
            self.pos = self.find_frame(self.pos).unwrap_or(self.data.len());
        }
        let total = self.info.total_samples;
        if self.pos >= self.data.len() || (total != 0 && self.decoded >= total) {
            self.finished = true;
            self.check_end()?;
            return Ok(None);
        }
        match self.decode_frame() {
            Ok(block) => Ok(Some(block)),
            Err(error) => {
                self.damaged = true;
                self.resync = true;
                self.pos += 1;
                Err(error)
            }
        }
    }

    fn check_end(&mut self) -> Result<(), Error> {
        if self.damaged {
            return Ok(());
        }
        let total = self.info.total_samples;
        if total != 0 && self.decoded != total {
            return Err(bad(format!(
                "FLAC stream ends after {} of {total} samples",
                self.decoded
            )));
        }
        if self.info.md5 != [0; 16] {
            let digest = std::mem::take(&mut self.md5).finish();
            if digest != self.info.md5 {
                return Err(bad("FLAC MD5 of the decoded samples does not match STREAMINFO"));
            }
        }
        Ok(())
    }

    /// The first offset at or after `from` holding a frame header with a
    /// valid CRC-8.
    fn find_frame(&self, from: usize) -> Option<usize> {
        let mut at = from;
        loop {
            at += frame::find_sync(self.data.get(at..)?)?;
            if frame::parse_header(&self.data[at..]).is_ok() {
                return Some(at);
            }
            at += 1;
        }
    }

    fn decode_frame(&mut self) -> Result<PcmBlock, Error> {
        let start = self.pos;
        let data = &self.data[start..];
        let header = frame::parse_header(data)?;
        let info = &self.info;

        let channel_count = header.channels.channels();
        if channel_count != u32::from(info.channels) {
            return Err(bad(format!(
                "FLAC frame has {channel_count} channels, STREAMINFO {}",
                info.channels
            )));
        }
        let bits = header.bits_per_sample.unwrap_or(info.bits_per_sample);
        if bits != info.bits_per_sample {
            return Err(bad(format!(
                "FLAC frame has {bits}-bit samples, STREAMINFO {}-bit",
                info.bits_per_sample
            )));
        }
        if let Some(rate) = header.sample_rate {
            if rate != info.sample_rate {
                return Err(bad(format!(
                    "FLAC frame has sample rate {rate}, STREAMINFO {}",
                    info.sample_rate
                )));
            }
        }
        let block_size = header.block_size;
        if block_size > u32::from(info.max_block_size) || block_size > 65_535 {
            return Err(bad(format!(
                "FLAC block of {block_size} samples is above the maximum {}",
                info.max_block_size
            )));
        }
        let block_size = block_size as usize;

        let mut reader = BitReader::new(data);
        reader.skip(header.len * 8)?;
        for (index, channel) in self.channels.iter_mut().enumerate() {
            channel.resize(block_size, 0);
            let side = u32::from(header.channels.is_side(index));
            subframe::decode(&mut reader, u32::from(bits) + side, channel)?;
        }
        reader.align();
        let body_len = reader.byte_position();
        let stored = reader.read(16)?;
        if u32::from(crc16(&data[..body_len])) != stored {
            return Err(bad("FLAC frame CRC-16 mismatch"));
        }

        if let [first, second] = &mut self.channels[..] {
            frame::restore_stereo(header.channels, first, second);
            if header.channels != ChannelAssignment::Independent(2) {
                let range = sample_range(u32::from(bits));
                if avx2::run(Outside(first, range)) || avx2::run(Outside(second, range)) {
                    return Err(bad("FLAC stereo channel is outside the sample size"));
                }
            }
        }

        let channel_count = self.channels.len();
        let mut samples = vec![0; block_size * channel_count];
        interleave(&self.channels, &mut samples);
        update_md5(&mut self.md5, &samples, bits);

        self.pos = start + body_len + 2;
        self.decoded += block_size as u64;
        self.frames += 1;
        Ok(PcmBlock {
            samples,
            channels: u16::from(self.info.channels),
            sample_rate: self.info.sample_rate,
            bits_per_sample: bits,
        })
    }
}

/// Whether any of the samples is outside a range.
struct Outside<'a>(&'a [i32], (i64, i64));

impl Kernel for Outside<'_> {
    type Output = bool;

    #[inline(always)]
    fn run(self) -> bool {
        // Every sample is looked at, whatever the ones before it say: that way
        // the compiler can look at several at once.
        let (mut least, mut most) = (0, 0);
        for &sample in self.0 {
            least = sample.min(least);
            most = sample.max(most);
        }
        let (low, high) = self.1;
        i64::from(least) < low || i64::from(most) > high
    }
}

/// Puts the channels' samples in turn into `out`.
fn interleave(channels: &[Vec<i32>], out: &mut [i32]) {
    if let [first, second] = channels {
        avx2::run(Pairs { first, second, out: out.as_chunks_mut().0 });
    } else {
        for (index, channel) in channels.iter().enumerate() {
            let places = out.iter_mut().skip(index).step_by(channels.len());
            for (place, &sample) in places.zip(channel) {
                *place = sample;
            }
        }
    }
}

struct Pairs<'a> {
    first: &'a [i32],
    second: &'a [i32],
    out: &'a mut [[i32; 2]],
}

impl Kernel for Pairs<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        for (pair, (&first, &second)) in self.out.iter_mut().zip(self.first.iter().zip(self.second)) {
            *pair = [first, second];
        }
    }
}

/// Adds interleaved samples to a stream MD5 the way the format defines it:
/// each sample little-endian, in the fewest whole bytes that hold `bits`.
pub fn update_md5(md5: &mut Md5, samples: &[i32], bits: u8) {
    fn add<const WIDTH: usize>(md5: &mut Md5, samples: &[i32]) {
        // Not all at once, so that the bytes are still in the fastest cache
        // when they are read again. Three times 1024 are whole blocks of MD5
        // too.
        let mut bytes = [[0; WIDTH]; 1024];
        for samples in samples.chunks(bytes.len()) {
            let bytes = &mut bytes[..samples.len()];
            avx2::run(LowBytes { samples, bytes });
            md5.update(bytes.as_flattened());
        }
    }
    match bits.div_ceil(8) {
        1 => add::<1>(md5, samples),
        2 => add::<2>(md5, samples),
        3 => add::<3>(md5, samples),
        _ => add::<4>(md5, samples),
    }
}

struct LowBytes<'a, const WIDTH: usize> {
    samples: &'a [i32],
    bytes: &'a mut [[u8; WIDTH]],
}

impl<const WIDTH: usize> Kernel for LowBytes<'_, WIDTH> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        for (bytes, sample) in self.bytes.iter_mut().zip(self.samples) {
            if let Some(low) = sample.to_le_bytes().first_chunk() {
                *bytes = *low;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::bits::BitWriter;
    use super::super::crc::crc8;
    use super::*;

    /// A stream with the given frames after a STREAMINFO for 16-bit stereo
    /// at 44.1 kHz with no sample count or MD5.
    fn stream(frames: &[Vec<u8>]) -> Vec<u8> {
        let info = StreamInfo {
            min_block_size: 16,
            max_block_size: 4096,
            min_frame_size: 0,
            max_frame_size: 0,
            sample_rate: 44_100,
            channels: 2,
            bits_per_sample: 16,
            total_samples: 0,
            md5: [0; 16],
        };
        let mut out = b"fLaC".to_vec();
        out.extend_from_slice(&[0x80, 0, 0, 34]);
        out.extend_from_slice(&info.to_bytes());
        for frame in frames {
            out.extend_from_slice(frame);
        }
        out
    }

    /// A frame of `block` samples whose two subframes are VERBATIM with the
    /// given sample sizes.
    fn verbatim_frame(
        number: u8,
        assignment: ChannelAssignment,
        first: (&[i32], u32),
        second: (&[i32], u32),
    ) -> Vec<u8> {
        let block = first.0.len() as u32;
        let mut header = vec![0xFF, 0xF8, 0x69, (assignment.code() << 4) | 0x08, number];
        header.push((block - 1) as u8);
        header.push(crc8(&header));
        let mut w = BitWriter::new();
        for &byte in &header {
            w.write(u32::from(byte), 8);
        }
        for (samples, bits) in [first, second] {
            w.write(0, 1);
            w.write(1, 6);
            w.write(0, 1);
            for &s in samples {
                w.write_signed(s, bits);
            }
        }
        let mut bytes = w.into_bytes();
        let crc = crc16(&bytes);
        bytes.extend_from_slice(&crc.to_be_bytes());
        bytes
    }

    fn decode_all(data: &[u8]) -> Result<Vec<i32>, Error> {
        let mut reader = FlacReader::new(data)?;
        let mut out = Vec::new();
        while let Some(block) = reader.next_block()? {
            out.extend(block.samples);
        }
        Ok(out)
    }

    #[test]
    fn side_channel_carries_an_extra_bit() {
        // Left 32767 and -32768, right -32768 and 32767: side 65535 and
        // -65535 need 17 bits.
        let left = [32_767, -32_768];
        let side = [65_535, -65_535];
        let right = [-32_768, 32_767];
        let frames = [
            verbatim_frame(0, ChannelAssignment::LeftSide, (&left, 16), (&side, 17)),
            verbatim_frame(1, ChannelAssignment::RightSide, (&side, 17), (&right, 16)),
        ];
        let samples = decode_all(&stream(&frames)).unwrap();
        assert_eq!(samples, [32_767, -32_768, -32_768, 32_767, 32_767, -32_768, -32_768, 32_767]);
    }

    #[test]
    fn crc16_damage_is_an_error_and_the_reader_resyncs() {
        let a = [1, 2, 3, 4];
        let b = [5, 6, 7, 8];
        let first = verbatim_frame(0, ChannelAssignment::Independent(2), (&a, 16), (&b, 16));
        let second = verbatim_frame(1, ChannelAssignment::Independent(2), (&b, 16), (&a, 16));
        let mut data = stream(&[first, second]);
        // Flip a bit in a sample of the first frame: only CRC-16 can tell.
        let frames_start = 4 + 4 + 34;
        data[frames_start + 10] ^= 0x01;
        let mut reader = FlacReader::new(&data).unwrap();
        let error = reader.next_block().unwrap_err();
        assert!(error.to_string().contains("CRC-16"), "{error}");
        let block = reader.next_block().unwrap().unwrap();
        assert_eq!(block.samples, [5, 1, 6, 2, 7, 3, 8, 4]);
        assert!(reader.next_block().unwrap().is_none());
    }

    #[test]
    fn header_disagreeing_with_streaminfo_is_an_error() {
        let a = [1, 2];
        let one_channel = {
            let mut header = vec![0xFF, 0xF8, 0x69, 0x08, 0];
            header.push(1);
            header.push(crc8(&header));
            header
        };
        assert!(decode_all(&stream(&[one_channel])).is_err());
        // 8-bit frame in a 16-bit stream.
        let mut frame = verbatim_frame(0, ChannelAssignment::Independent(2), (&a, 8), (&a, 8));
        frame[3] = 0x12;
        frame[6] = crc8(&frame[..6]);
        assert!(decode_all(&stream(&[frame])).is_err());
    }
}
