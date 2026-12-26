//! The frame header of MPEG audio: ISO/IEC 11172-3 (MPEG-1) section 2.4.1.3
//! and 2.4.2.3, ISO/IEC 13818-3 (MPEG-2 low sampling frequencies, LSF)
//! section 2.4.2.3, and the unofficial MPEG-2.5 extension to 8, 11.025 and
//! 12 kHz, which uses the version code MPEG-1 and MPEG-2 leave reserved.

/// The `ID` field, with the extra sync bit MPEG-2.5 took over.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Version {
    /// 32, 44.1 and 48 kHz.
    Mpeg1,
    /// 16, 22.05 and 24 kHz.
    Mpeg2,
    /// 8, 11.025 and 12 kHz.
    Mpeg25,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layer {
    I,
    II,
    III,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Stereo,
    JointStereo,
    DualChannel,
    Mono,
}

/// Bit rates in kbit/s by `bitrate_index` 1 to 14, for MPEG-1 Layers I, II
/// and III.
pub(super) const BITRATES_MPEG1: [[u32; 14]; 3] = [
    [32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448],
    [32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384],
    [32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320],
];

/// The same for MPEG-2 and 2.5. Layers II and III share a row.
pub(super) const BITRATES_LSF: [[u32; 14]; 3] = [
    [32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256],
    [8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
    [8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
];

/// The 4-byte header every frame starts with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameHeader {
    pub version: Version,
    pub layer: Layer,
    /// In bits per second. `None` is free format: the stream keeps one rate
    /// the header does not state.
    pub bitrate: Option<u32>,
    /// In Hz.
    pub sample_rate: u32,
    pub channels: u8,
    /// Samples per channel in this frame: 384, 576 or 1152.
    pub samples: u32,
    pub mode: Mode,
    /// `mode_extension`, which only means something in joint stereo.
    pub mode_extension: u8,
    /// The frame is one slot longer: 4 bytes in Layer I, 1 in the others.
    pub padding: bool,
    /// A 16-bit CRC follows the header.
    pub protected: bool,
    /// `sampling_frequency`, 0 to 2.
    pub(crate) rate_index: u8,
}

impl FrameHeader {
    /// Bytes in a header, without the CRC.
    pub(crate) const LENGTH: usize = 4;

    /// Read the header at the start of `bytes`. `None` when there is none:
    /// too few bytes, no sync word, or a reserved version, layer, bit rate
    /// or sample rate. The reserved `emphasis` value is let through, because
    /// emphasis never changes how a frame is decoded.
    pub fn parse(bytes: &[u8]) -> Option<FrameHeader> {
        let h = bytes.first_chunk::<4>()?;
        if h[0] != 0xff || h[1] & 0xe0 != 0xe0 {
            return None;
        }
        let version = match (h[1] >> 3) & 3 {
            0 => Version::Mpeg25,
            2 => Version::Mpeg2,
            3 => Version::Mpeg1,
            _ => return None,
        };
        let (layer, row) = match (h[1] >> 1) & 3 {
            1 => (Layer::III, 2),
            2 => (Layer::II, 1),
            3 => (Layer::I, 0),
            _ => return None,
        };
        let bitrates = match version {
            Version::Mpeg1 => &BITRATES_MPEG1[row],
            _ => &BITRATES_LSF[row],
        };
        let bitrate = match h[2] >> 4 {
            0 => None,
            15 => return None,
            index => Some(bitrates[usize::from(index) - 1] * 1000),
        };
        let rate_index = (h[2] >> 2) & 3;
        let mpeg1_rate = match rate_index {
            0 => 44100,
            1 => 48000,
            2 => 32000,
            _ => return None,
        };
        let sample_rate = match version {
            Version::Mpeg1 => mpeg1_rate,
            Version::Mpeg2 => mpeg1_rate / 2,
            Version::Mpeg25 => mpeg1_rate / 4,
        };
        let mode = match h[3] >> 6 {
            0 => Mode::Stereo,
            1 => Mode::JointStereo,
            2 => Mode::DualChannel,
            _ => Mode::Mono,
        };
        Some(FrameHeader {
            version,
            layer,
            bitrate,
            sample_rate,
            channels: if mode == Mode::Mono { 1 } else { 2 },
            samples: match (layer, version) {
                (Layer::I, _) => 384,
                (Layer::II, _) | (Layer::III, Version::Mpeg1) => 1152,
                (Layer::III, _) => 576,
            },
            mode,
            mode_extension: (h[3] >> 4) & 3,
            padding: h[2] & 2 != 0,
            protected: h[1] & 1 == 0,
            rate_index,
        })
    }

    /// The whole frame in bytes, header included; `None` in free format,
    /// where only the distance to the next header tells.
    pub fn frame_length(&self) -> Option<usize> {
        let bitrate = self.bitrate?;
        // samples / 8 bytes per bit rate, in whole slots.
        let slots = self.samples / 8 / self.slot_length() as u32 * bitrate / self.sample_rate;
        Some(slots as usize * self.slot_length() + self.padding_length())
    }

    /// Bytes in a slot, the unit frame lengths are counted in.
    pub(crate) fn slot_length(&self) -> usize {
        if self.layer == Layer::I {
            4
        } else {
            1
        }
    }

    /// Bytes the padding slot adds to this frame.
    pub(crate) fn padding_length(&self) -> usize {
        if self.padding {
            self.slot_length()
        } else {
            0
        }
    }

    /// Bytes before the frame's own data: the header and the CRC.
    pub(crate) fn data_offset(&self) -> usize {
        Self::LENGTH + if self.protected { 2 } else { 0 }
    }

    /// MPEG-2 and 2.5: one granule per Layer III frame, and other tables.
    pub(crate) fn is_lsf(&self) -> bool {
        self.version != Version::Mpeg1
    }

    /// Whether `other` can be the next frame of the same stream. The bit
    /// rate and the mode may change from frame to frame.
    pub(crate) fn same_stream(&self, other: &FrameHeader) -> bool {
        self.version == other.version
            && self.layer == other.layer
            && self.sample_rate == other.sample_rate
    }

    /// Bytes of Layer III side information.
    pub(crate) fn side_info_length(&self) -> usize {
        match (self.is_lsf(), self.channels) {
            (false, 1) => 17,
            (false, _) => 32,
            (true, 1) => 9,
            (true, _) => 17,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A header without a CRC from its coded fields.
    fn bytes(version: u8, layer: u8, bitrate: u8, rate: u8, padding: u8, mode: u8) -> [u8; 4] {
        [
            0xff,
            0xe0 | version << 3 | layer << 1 | 1,
            bitrate << 4 | rate << 2 | padding << 1,
            mode << 6,
        ]
    }

    #[test]
    fn reads_every_version_and_layer() {
        let versions = [
            (3, Version::Mpeg1, [44100, 48000, 32000]),
            (2, Version::Mpeg2, [22050, 24000, 16000]),
            (0, Version::Mpeg25, [11025, 12000, 8000]),
        ];
        let layers = [(3, Layer::I), (2, Layer::II), (1, Layer::III)];
        for (version_bits, version, rates) in versions {
            for (layer_bits, layer) in layers {
                for (rate_bits, &rate) in rates.iter().enumerate() {
                    let b = bytes(version_bits, layer_bits, 9, rate_bits as u8, 0, 0);
                    let h = FrameHeader::parse(&b).unwrap();
                    assert_eq!((h.version, h.layer, h.sample_rate), (version, layer, rate));
                    assert_eq!((h.channels, h.mode), (2, Mode::Stereo));
                    assert!(!h.protected && !h.padding);
                    let samples = match (layer, version) {
                        (Layer::I, _) => 384,
                        (Layer::III, Version::Mpeg2 | Version::Mpeg25) => 576,
                        _ => 1152,
                    };
                    assert_eq!(h.samples, samples);
                    let bitrate = match (version, layer) {
                        (Version::Mpeg1, Layer::I) => 288_000,
                        (Version::Mpeg1, Layer::II) => 160_000,
                        (Version::Mpeg1, Layer::III) => 128_000,
                        (_, Layer::I) => 144_000,
                        _ => 80_000,
                    };
                    assert_eq!(h.bitrate, Some(bitrate));
                }
            }
        }
    }

    #[test]
    fn reads_modes_crc_and_free_format() {
        let modes = [Mode::Stereo, Mode::JointStereo, Mode::DualChannel, Mode::Mono];
        for (bits, mode) in modes.into_iter().enumerate() {
            let h = FrameHeader::parse(&bytes(3, 1, 9, 0, 0, bits as u8)).unwrap();
            assert_eq!(h.mode, mode);
            assert_eq!(h.channels, if mode == Mode::Mono { 1 } else { 2 });
        }
        let mut b = bytes(3, 1, 9, 0, 0, 1);
        b[1] &= !1;
        b[3] |= 0x20;
        let h = FrameHeader::parse(&b).unwrap();
        assert!(h.protected);
        assert_eq!(h.mode_extension, 2);
        assert_eq!(h.data_offset(), 6);
        let free = FrameHeader::parse(&bytes(3, 1, 0, 0, 0, 0)).unwrap();
        assert_eq!(free.bitrate, None);
        assert_eq!(free.frame_length(), None);
    }

    #[test]
    fn refuses_reserved_values() {
        assert!(FrameHeader::parse(&bytes(1, 1, 9, 0, 0, 0)).is_none(), "version 1");
        assert!(FrameHeader::parse(&bytes(3, 0, 9, 0, 0, 0)).is_none(), "layer 0");
        assert!(FrameHeader::parse(&bytes(3, 1, 15, 0, 0, 0)).is_none(), "bit rate 15");
        assert!(FrameHeader::parse(&bytes(3, 1, 9, 3, 0, 0)).is_none(), "sample rate 3");
        let mut no_sync = bytes(3, 1, 9, 0, 0, 0);
        no_sync[1] &= !0x80;
        assert!(FrameHeader::parse(&no_sync).is_none());
        assert!(FrameHeader::parse(&bytes(3, 1, 9, 0, 0, 0)[..3]).is_none());
    }

    #[test]
    fn frame_lengths_with_and_without_padding() {
        // (version, layer, bit rate index, rate index) and the length without
        // padding, worked out by hand from 11172-3 section 2.4.3.1.
        let cases = [
            // Layer III, 128 kbit/s, 44.1 kHz: 144 * 128000 / 44100 = 417.9.
            ((3, 1, 9, 0), 417, 1),
            // Layer III, 320 kbit/s, 32 kHz: the longest, 1440.
            ((3, 1, 14, 2), 1440, 1),
            // Layer III LSF, 64 kbit/s, 22.05 kHz: 72 * 64000 / 22050 = 208.9.
            ((2, 1, 8, 0), 208, 1),
            // Layer III 2.5, 8 kbit/s, 8 kHz: 72.
            ((0, 1, 1, 2), 72, 1),
            // Layer II, 192 kbit/s, 44.1 kHz: 144 * 192000 / 44100 = 626.9.
            ((3, 2, 10, 0), 626, 1),
            // Layer II LSF keeps 1152 samples: 144 * 160000 / 22050 = 1044.8.
            ((2, 2, 14, 0), 1044, 1),
            // Layer I, 128 kbit/s, 44.1 kHz: 12 * 128000 / 44100 = 34 slots
            // of 4 bytes, and the padding is a whole slot.
            ((3, 3, 4, 0), 136, 4),
        ];
        for ((version, layer, bitrate, rate), length, padding) in cases {
            let plain = bytes(version, layer, bitrate, rate, 0, 0);
            let padded = bytes(version, layer, bitrate, rate, 1, 0);
            assert_eq!(FrameHeader::parse(&plain).unwrap().frame_length(), Some(length));
            assert_eq!(
                FrameHeader::parse(&padded).unwrap().frame_length(),
                Some(length + padding)
            );
        }
    }
}
