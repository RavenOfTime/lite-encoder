//! The start of a native FLAC stream: the `fLaC` marker, then metadata
//! blocks, the first of which must be STREAMINFO. Every other block
//! (PADDING, APPLICATION, SEEKTABLE, VORBIS_COMMENT, CUESHEET, PICTURE) is
//! skipped by its length.

use crate::Error;

/// The stream marker every native FLAC file starts with.
pub const MARKER: &[u8; 4] = b"fLaC";

/// Metadata block type 0.
pub const BLOCK_STREAMINFO: u8 = 0;
/// STREAMINFO's body is always this long.
pub const STREAMINFO_LEN: usize = 34;

/// The STREAMINFO block: the stream's fixed properties.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamInfo {
    pub min_block_size: u16,
    pub max_block_size: u16,
    /// Smallest and largest frame in bytes; 0 means unknown.
    pub min_frame_size: u32,
    pub max_frame_size: u32,
    pub sample_rate: u32,
    pub channels: u8,
    pub bits_per_sample: u8,
    /// Samples per channel; 0 means unknown.
    pub total_samples: u64,
    /// MD5 of the decoded samples; all zeros means not computed.
    pub md5: [u8; 16],
}

impl StreamInfo {
    /// Reads the 34-byte STREAMINFO body.
    pub fn parse(body: &[u8]) -> Result<Self, Error> {
        if body.len() != STREAMINFO_LEN {
            return Err(Error::Decode(format!(
                "FLAC STREAMINFO is {} bytes, not {STREAMINFO_LEN}",
                body.len()
            )));
        }
        let be24 = |at: usize| u32::from_be_bytes([0, body[at], body[at + 1], body[at + 2]]);
        // Bytes 10..18 pack sample rate (20 bits), channels - 1 (3), bits per
        // sample - 1 (5) and total samples (36).
        let packed = u64::from_be_bytes(body[10..18].try_into().expect("8 bytes"));
        let mut md5 = [0u8; 16];
        md5.copy_from_slice(&body[18..34]);
        Ok(StreamInfo {
            min_block_size: u16::from_be_bytes([body[0], body[1]]),
            max_block_size: u16::from_be_bytes([body[2], body[3]]),
            min_frame_size: be24(4),
            max_frame_size: be24(7),
            sample_rate: (packed >> 44) as u32,
            channels: ((packed >> 41) & 0x7) as u8 + 1,
            bits_per_sample: ((packed >> 36) & 0x1F) as u8 + 1,
            total_samples: packed & 0xF_FFFF_FFFF,
            md5,
        })
    }

    /// The 34-byte STREAMINFO body.
    pub fn to_bytes(&self) -> [u8; STREAMINFO_LEN] {
        let mut out = [0u8; STREAMINFO_LEN];
        out[0..2].copy_from_slice(&self.min_block_size.to_be_bytes());
        out[2..4].copy_from_slice(&self.max_block_size.to_be_bytes());
        out[4..7].copy_from_slice(&self.min_frame_size.min(0xFF_FFFF).to_be_bytes()[1..]);
        out[7..10].copy_from_slice(&self.max_frame_size.min(0xFF_FFFF).to_be_bytes()[1..]);
        let packed = (u64::from(self.sample_rate & 0xF_FFFF) << 44)
            | (u64::from(self.channels.saturating_sub(1) & 0x7) << 41)
            | (u64::from(self.bits_per_sample.saturating_sub(1) & 0x1F) << 36)
            | (self.total_samples & 0xF_FFFF_FFFF);
        out[10..18].copy_from_slice(&packed.to_be_bytes());
        out[18..34].copy_from_slice(&self.md5);
        out
    }

    /// Refuses streams this decoder does not handle.
    pub fn check_supported(&self) -> Result<(), Error> {
        if self.sample_rate == 0 {
            return Err(Error::Decode("FLAC STREAMINFO gives a sample rate of 0".into()));
        }
        if !matches!(self.bits_per_sample, 8 | 12 | 16 | 20 | 24) {
            return Err(Error::Decode(format!(
                "{}-bit FLAC is not supported (only 8, 12, 16, 20 and 24 bits)",
                self.bits_per_sample
            )));
        }
        if self.max_block_size < 16 {
            return Err(Error::Decode(format!(
                "FLAC STREAMINFO gives a maximum block size of {}, below 16",
                self.max_block_size
            )));
        }
        Ok(())
    }
}

/// What reading the metadata gives: STREAMINFO, and where the first frame
/// starts.
#[derive(Debug, Clone)]
pub struct Metadata {
    pub stream_info: StreamInfo,
    /// Offset of the first frame in the data.
    pub frames_start: usize,
    /// Type and body length of every block, in order, STREAMINFO included.
    pub blocks: Vec<(u8, usize)>,
}

/// Reads the marker and every metadata block.
pub fn read(data: &[u8]) -> Result<Metadata, Error> {
    if data.len() < MARKER.len() || &data[..MARKER.len()] != MARKER {
        return Err(Error::Decode("not a native FLAC stream (no fLaC marker)".into()));
    }
    let mut pos = MARKER.len();
    let mut stream_info = None;
    let mut blocks = Vec::new();
    loop {
        let Some(header) = data.get(pos..pos + 4) else {
            return Err(Error::Decode(
                "FLAC metadata block header runs past the end of the file".into(),
            ));
        };
        let last = header[0] & 0x80 != 0;
        let kind = header[0] & 0x7F;
        let len = u32::from_be_bytes([0, header[1], header[2], header[3]]) as usize;
        pos += 4;
        if len > data.len() - pos {
            return Err(Error::Decode(format!(
                "FLAC metadata block of type {kind} claims {len} bytes, but only {} remain",
                data.len() - pos
            )));
        }
        if kind == 127 {
            return Err(Error::Decode("FLAC metadata block type 127 is invalid".into()));
        }
        let body = &data[pos..pos + len];
        if blocks.is_empty() {
            if kind != BLOCK_STREAMINFO {
                return Err(Error::Decode(
                    "first FLAC metadata block is not STREAMINFO".into(),
                ));
            }
            stream_info = Some(StreamInfo::parse(body)?);
        } else if kind == BLOCK_STREAMINFO {
            return Err(Error::Decode("second FLAC STREAMINFO block".into()));
        }
        blocks.push((kind, len));
        pos += len;
        if last {
            break;
        }
    }
    let stream_info = stream_info.expect("first block is STREAMINFO");
    Ok(Metadata {
        stream_info,
        frames_start: pos,
        blocks,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_info() -> StreamInfo {
        StreamInfo {
            min_block_size: 4096,
            max_block_size: 4096,
            min_frame_size: 14,
            max_frame_size: 12_345,
            sample_rate: 44_100,
            channels: 2,
            bits_per_sample: 16,
            total_samples: 0x9_8765_4321,
            md5: [7; 16],
        }
    }

    #[test]
    fn stream_info_round_trips() {
        let info = sample_info();
        assert_eq!(StreamInfo::parse(&info.to_bytes()).unwrap(), info);
    }

    #[test]
    fn blocks_are_walked_and_checked() {
        let mut file = MARKER.to_vec();
        file.extend_from_slice(&[0x00, 0, 0, 34]);
        file.extend_from_slice(&sample_info().to_bytes());
        // PADDING of 3 bytes, marked last.
        file.extend_from_slice(&[0x81, 0, 0, 3, 0, 0, 0]);
        let meta = read(&file).unwrap();
        assert_eq!(meta.frames_start, file.len());
        assert_eq!(meta.blocks, vec![(0, 34), (1, 3)]);

        // A length one past the end.
        let mut long = file.clone();
        let at = long.len() - 4;
        long[at] = 4;
        assert!(read(&long).is_err());

        // No last flag and nothing after.
        let mut open = file.clone();
        let at = open.len() - 7;
        open[at] = 0x01;
        assert!(read(&open).is_err());
    }
}
