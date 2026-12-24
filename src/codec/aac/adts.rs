//! ADTS, the Audio Data Transport Stream of ISO/IEC 13818-7 and ISO/IEC
//! 14496-3, subpart 4, section 1.A.2: `adts_frame()` with its fixed and
//! variable headers (tables 1.A.5 to 1.A.7), the optional CRC, and one
//! `raw_data_block()`.

use crate::Error;

fn damaged(what: String) -> Error {
    Error::Decode(format!("ADTS {what}"))
}

/// The fields of an ADTS header a decoder needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdtsHeader {
    /// `profile_ObjectType`: the audio object type minus one (1 is AAC-LC).
    pub profile: u8,
    pub sampling_frequency_index: u8,
    pub channel_configuration: u8,
    /// `protection_absent`: false when a CRC follows the header.
    pub protection_absent: bool,
    /// `number_of_raw_data_blocks_in_frame` plus one.
    pub raw_data_blocks: u8,
    /// The whole frame in bytes, header included.
    pub frame_length: usize,
}

impl AdtsHeader {
    /// Read the 7-byte header at the start of `data`.
    pub fn parse(data: &[u8]) -> Result<AdtsHeader, Error> {
        let Some(h) = data.get(..7) else {
            return Err(damaged("header is cut short".into()));
        };
        if h[0] != 0xff || h[1] & 0xf0 != 0xf0 {
            return Err(damaged("sync word is missing".into()));
        }
        let header = AdtsHeader {
            profile: h[2] >> 6,
            sampling_frequency_index: (h[2] >> 2) & 0x0f,
            channel_configuration: ((h[2] & 1) << 2) | (h[3] >> 6),
            protection_absent: h[1] & 1 == 1,
            raw_data_blocks: (h[6] & 3) + 1,
            frame_length: (usize::from(h[3] & 3) << 11)
                | (usize::from(h[4]) << 3)
                | usize::from(h[5] >> 5),
        };
        if header.sampling_frequency_index > 12 {
            return Err(damaged(format!(
                "sample rate index {} is reserved",
                header.sampling_frequency_index
            )));
        }
        if header.frame_length < header.header_length() {
            return Err(damaged(format!(
                "frame length {} is shorter than its header",
                header.frame_length
            )));
        }
        Ok(header)
    }

    /// Header bytes before the raw data block: 7, or 9 with a CRC.
    pub fn header_length(&self) -> usize {
        if self.protection_absent {
            7
        } else {
            9
        }
    }

    /// The `AudioSpecificConfig` the frames decode with: the object type,
    /// rate and channel configuration, and a `GASpecificConfig` with
    /// 1024-sample frames and no core coder or extension.
    pub fn audio_specific_config(&self) -> Result<Vec<u8>, Error> {
        if self.channel_configuration == 0 {
            return Err(Error::Decode(
                "ADTS with channel configuration 0 is not decoded".into(),
            ));
        }
        let object_type = u16::from(self.profile) + 1;
        let bits = (object_type << 11)
            | (u16::from(self.sampling_frequency_index) << 7)
            | (u16::from(self.channel_configuration) << 3);
        Ok(bits.to_be_bytes().to_vec())
    }
}

/// One ADTS frame: its header and its raw data block.
#[derive(Debug, Clone, Copy)]
pub struct AdtsFrame<'a> {
    pub header: AdtsHeader,
    pub raw_data_block: &'a [u8],
}

/// Splits an ADTS byte stream into frames. Every frame must hold one raw
/// data block and keep the first frame's rate and channel configuration.
pub struct AdtsReader<'a> {
    data: &'a [u8],
    position: usize,
    first: Option<AdtsHeader>,
}

impl<'a> AdtsReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        AdtsReader {
            data,
            position: 0,
            first: None,
        }
    }

    /// The next frame, `None` at the end of the data.
    pub fn next_frame(&mut self) -> Result<Option<AdtsFrame<'a>>, Error> {
        if self.position >= self.data.len() {
            return Ok(None);
        }
        let start = self.position;
        let header = AdtsHeader::parse(&self.data[start..])
            .map_err(|e| Error::Decode(format!("{e} (at byte {start})")))?;
        if header.raw_data_blocks > 1 {
            return Err(damaged(format!(
                "frame at byte {start} holds {} raw data blocks; only one per frame is decoded",
                header.raw_data_blocks
            )));
        }
        if let Some(first) = self.first {
            if first.sampling_frequency_index != header.sampling_frequency_index
                || first.channel_configuration != header.channel_configuration
            {
                return Err(damaged(format!(
                    "frame at byte {start} changes the sample rate or channel configuration"
                )));
            }
        } else {
            self.first = Some(header);
        }
        let end = start
            .checked_add(header.frame_length)
            .filter(|&end| end <= self.data.len())
            .ok_or_else(|| {
                damaged(format!("frame at byte {start} runs past the end of the data"))
            })?;
        self.position = end;
        Ok(Some(AdtsFrame {
            header,
            raw_data_block: &self.data[start + header.header_length()..end],
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A header with the given fields and a payload of `payload` bytes.
    fn header(
        profile: u8,
        rate: u8,
        channels: u8,
        crc: bool,
        blocks: u8,
        payload: usize,
    ) -> Vec<u8> {
        let length = payload + if crc { 9 } else { 7 };
        let mut h = vec![
            0xff,
            0xf0 | u8::from(!crc),
            (profile << 6) | (rate << 2) | (channels >> 2),
            ((channels & 3) << 6) | ((length >> 11) as u8 & 3),
            (length >> 3) as u8,
            ((length & 7) as u8) << 5 | 0x1f,
            0xfc | (blocks - 1),
        ];
        if crc {
            h.extend_from_slice(&[0x12, 0x34]);
        }
        h
    }

    #[test]
    fn reads_header_fields_and_builds_the_config() {
        let mut data = header(1, 3, 2, false, 1, 3);
        data.extend_from_slice(&[1, 2, 3]);
        let mut reader = AdtsReader::new(&data);
        let frame = reader.next_frame().unwrap().unwrap();
        assert_eq!(frame.header.profile, 1);
        assert_eq!(frame.header.sampling_frequency_index, 3);
        assert_eq!(frame.header.channel_configuration, 2);
        assert!(frame.header.protection_absent);
        assert_eq!(frame.header.raw_data_blocks, 1);
        assert_eq!(frame.raw_data_block, &[1, 2, 3]);
        assert!(reader.next_frame().unwrap().is_none());
        // LC, 48 kHz, stereo: 00010 0011 0010 000.
        assert_eq!(frame.header.audio_specific_config().unwrap(), [0x11, 0x90]);
    }

    #[test]
    fn skips_the_crc() {
        let mut data = header(1, 4, 1, true, 1, 2);
        data.extend_from_slice(&[7, 8]);
        let frame = AdtsReader::new(&data).next_frame().unwrap().unwrap();
        assert!(!frame.header.protection_absent);
        assert_eq!(frame.raw_data_block, &[7, 8]);
    }

    #[test]
    fn refuses_bad_frames() {
        // Two raw data blocks.
        let mut data = header(1, 3, 2, false, 2, 1);
        data.push(0);
        let error = AdtsReader::new(&data).next_frame().unwrap_err().to_string();
        assert!(error.contains("2 raw data blocks"), "{error}");
        // A rate change.
        let mut data = header(1, 3, 2, false, 1, 1);
        data.push(0);
        data.extend(header(1, 4, 2, false, 1, 1));
        data.push(0);
        let mut reader = AdtsReader::new(&data);
        reader.next_frame().unwrap();
        assert!(reader.next_frame().is_err());
        // A cut frame, a missing sync word, a length shorter than the header.
        let data = header(1, 3, 2, false, 1, 10);
        assert!(AdtsReader::new(&data).next_frame().is_err());
        assert!(AdtsReader::new(&[0u8; 10]).next_frame().is_err());
        let mut data = header(1, 3, 2, false, 1, 0);
        data[4] = 0;
        data[5] &= 0x1f;
        assert!(AdtsReader::new(&data).next_frame().is_err());
        // Channel configuration 0 has no config to build.
        let data = header(1, 3, 0, false, 1, 0);
        let frame = AdtsReader::new(&data).next_frame().unwrap().unwrap();
        assert!(frame.header.audio_specific_config().is_err());
    }
}
