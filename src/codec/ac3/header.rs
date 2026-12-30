//! The start of a frame: synchronization and bit stream information, clauses
//! 4.3.1 and 4.3.2 for AC-3, E.1.2.1 and E.1.2.2 for E-AC-3.

use super::bits::{crc16, BitReader};
use crate::audio::Speaker;

/// Samples of each channel in one audio block.
pub(super) const BLOCK: usize = 256;

/// The two bytes every frame starts with.
pub const SYNC_WORD: [u8; 2] = [0x0b, 0x77];

/// Nominal bit rates of AC-3 in kbit/s, by `frmsizecod / 2`. A frame has the
/// bits of 1536 samples at that rate (table 4.13).
pub(super) const BIT_RATES: [u32; 19] =
    [32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 576, 640];

/// Sample rates by `fscod`.
const SAMPLE_RATES: [u32; 3] = [48_000, 44_100, 32_000];

/// What a frame is to the other frames around it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamType {
    /// Sound that stands on its own. All AC-3 frames are of this type.
    Independent,
    /// More channels for the independent frame before it, or better ones.
    Dependent,
}

/// What a frame says about itself.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameHeader {
    /// Whether this is E-AC-3 and not AC-3.
    pub enhanced: bool,
    pub stream_type: StreamType,
    /// Numbers the independent streams, which are different programmes, and
    /// the dependent ones of each.
    pub substream: u8,
    /// Of the whole frame, in bytes.
    pub length: usize,
    pub sample_rate: u32,
    /// `fscod`, or `fscod2` for the half sample rates.
    pub rate_code: u8,
    /// Whether the rate is half of what `rate_code` stands for.
    pub half_rate: bool,
    /// Audio blocks of 256 samples: 1, 2, 3 or 6.
    pub blocks: u8,
    /// Nominal, in kbit/s. AC-3 only.
    pub bit_rate_code: Option<u8>,
    /// Version of the format, `bsid`.
    pub version: u8,
    /// Kind of service, `bsmod`: 0 is a complete main programme.
    pub service: u8,
    /// Which full bandwidth channels there are, `acmod`.
    pub channel_mode: u8,
    /// Whether there is a low frequency channel.
    pub lfe: bool,
    /// How far the dialogue is below full scale, in dB, for the one or two
    /// programmes in the frame. 1 to 31.
    pub dialogue_level: [u8; 2],
    /// The gain for heavy compression as it is coded, `compr`.
    pub(super) heavy_gain: [Option<u8>; 2],
    /// The speakers of a dependent frame, if it names them itself: `chanmap`,
    /// the first location in the highest bit.
    pub channel_map: Option<u16>,
    /// Whether an encoder made this E-AC-3 out of AC-3, stream type 2.
    pub(super) converted: bool,
    /// The bit after these fields.
    pub(super) end: usize,
}

impl FrameHeader {
    /// Reads the header at the start of `data`. `None` if there is none, or
    /// one of a version that the standard does not define.
    ///
    /// Fields that lie past the end of `data` read as zero. The first 8 bytes
    /// are enough for everything that other frames depend on.
    pub fn parse(data: &[u8]) -> Option<FrameHeader> {
        if data.len() < 8 || data[..2] != SYNC_WORD {
            return None;
        }
        // `bsid` is at the same place in both formats.
        let header = match data[5] >> 3 {
            0..=8 => basic(data)?,
            11..=16 => enhanced(data)?,
            _ => return None,
        };
        (header.end / 8 < header.length).then_some(header)
    }

    /// Samples of each channel in this frame.
    pub fn samples(&self) -> u32 {
        u32::from(self.blocks) * BLOCK as u32
    }

    /// Full bandwidth channels.
    pub(super) fn full_channels(&self) -> usize {
        [2, 1, 2, 3, 3, 4, 4, 5][usize::from(self.channel_mode & 7)]
    }

    /// Channels in this frame, the low frequency channel included.
    pub fn channels(&self) -> u8 {
        self.full_channels() as u8 + u8::from(self.lfe)
    }

    /// The bit rate of these frames in bit/s: the nominal one for AC-3, that
    /// of this frame for E-AC-3.
    pub fn bit_rate(&self) -> u32 {
        match self.bit_rate_code {
            Some(code) => BIT_RATES[usize::from(code).min(18)] * 1000,
            None => {
                let bits = self.length as u64 * 8 * u64::from(self.sample_rate);
                (bits / u64::from(self.samples())) as u32
            }
        }
    }

    /// Whether this frame starts a new packet: everything up to the next such
    /// frame is played at the same time.
    pub fn starts_packet(&self) -> bool {
        self.stream_type == StreamType::Independent && self.substream == 0
    }

    /// The speaker of each channel, in the order of the channels in the frame,
    /// the low frequency channel last. `None` for a dependent frame with a
    /// speaker that this crate has no name for, or with a map that has not as
    /// many places as there are channels.
    pub fn speakers(&self) -> Option<Vec<Speaker>> {
        use Speaker::*;
        let Some(map) = self.channel_map else {
            let full: &[Speaker] = match self.channel_mode {
                1 => &[FrontCentre],
                // Two programmes at once: one on each side.
                0 | 2 => &[FrontLeft, FrontRight],
                3 => &[FrontLeft, FrontCentre, FrontRight],
                4 => &[FrontLeft, FrontRight, BackCentre],
                5 => &[FrontLeft, FrontCentre, FrontRight, BackCentre],
                6 => &[FrontLeft, FrontRight, SideLeft, SideRight],
                _ => &[FrontLeft, FrontCentre, FrontRight, SideLeft, SideRight],
            };
            let mut speakers = full.to_vec();
            speakers.extend(self.lfe.then_some(LowFrequency));
            return Some(speakers);
        };
        // Table E.1.4.
        let mut speakers = Vec::new();
        for location in 0..16 {
            if map & (0x8000 >> location) == 0 {
                continue;
            }
            speakers.extend_from_slice(match location {
                0 => &[FrontLeft],
                1 => &[FrontCentre],
                2 => &[FrontRight],
                3 => &[SideLeft],
                4 => &[SideRight],
                6 => &[BackLeft, BackRight],
                7 => &[BackCentre],
                15 => &[LowFrequency],
                _ => return None,
            });
        }
        // The channel with the low frequencies is always coded last, and it
        // is the only one that `lfe` can stand for.
        let has_lfe = speakers.last() == Some(&LowFrequency);
        (speakers.len() == usize::from(self.channels()) && has_lfe == self.lfe)
            .then_some(speakers)
    }
}

/// Whether the checksum at the end of a whole frame is right.
pub fn is_intact(frame: &[u8]) -> bool {
    frame.len() > 4 && crc16(&frame[2..]) == 0
}

fn dialogue_level(code: u32) -> u8 {
    // 0 is reserved, and decoders shall take it for 31.
    if code == 0 { 31 } else { code as u8 }
}

/// The bit stream information of AC-3.
fn basic(data: &[u8]) -> Option<FrameHeader> {
    let mut r = BitReader::at(data, 32);
    let rate_code = r.read(2) as u8;
    let sample_rate = *SAMPLE_RATES.get(usize::from(rate_code))?;
    let size_code = r.read(6);
    let bit_rate = *BIT_RATES.get(size_code as usize / 2)?;
    // Bytes of 1536 samples, in whole words of two bytes. At 44.1 kHz that is
    // no whole number, and an odd code stands for the longer frame.
    let words = bit_rate * 1000 * 96 / sample_rate;
    let longer = u32::from(rate_code == 1) * (size_code & 1);
    let version = r.read(5) as u8;
    let service = r.read(3) as u8;
    let channel_mode = r.read(3) as u8;
    if channel_mode & 1 != 0 && channel_mode != 1 {
        r.skip(2); // cmixlev
    }
    if channel_mode & 4 != 0 {
        r.skip(2); // surmixlev
    }
    if channel_mode == 2 {
        r.skip(2); // dsurmod
    }
    let lfe = r.flag();
    let mut levels = [31; 2];
    let mut heavy_gain = [None; 2];
    let programmes = if channel_mode == 0 { 2 } else { 1 };
    for i in 0..programmes {
        levels[i] = dialogue_level(r.read(5));
        heavy_gain[i] = r.optional(8).map(|code| code as u8);
        r.optional(8); // langcod
        r.optional(7); // mixlevel, roomtyp
    }
    r.skip(2); // copyrightb, origbs
    // Two time codes, or as much other information in the alternate syntax of
    // annex D.
    r.optional(14);
    r.optional(14);
    if let Some(length) = r.optional(6) {
        r.skip((length as usize + 1) * 8);
    }
    Some(FrameHeader {
        enhanced: false,
        stream_type: StreamType::Independent,
        substream: 0,
        length: 2 * (words + longer) as usize,
        sample_rate,
        rate_code,
        half_rate: false,
        blocks: 6,
        bit_rate_code: Some((size_code / 2) as u8),
        version,
        service,
        channel_mode,
        lfe,
        dialogue_level: levels,
        heavy_gain,
        channel_map: None,
        converted: false,
        end: r.position(),
    })
}

/// The bit stream information of E-AC-3.
fn enhanced(data: &[u8]) -> Option<FrameHeader> {
    let mut r = BitReader::at(data, 16);
    let kind = r.read(2);
    let stream_type = match kind {
        // Type 2 is sound that was AC-3 before.
        0 | 2 => StreamType::Independent,
        1 => StreamType::Dependent,
        _ => return None,
    };
    let substream = r.read(3) as u8;
    let length = 2 * (r.read(11) as usize + 1);
    let mut rate_code = r.read(2) as u8;
    let block_code = r.read(2);
    // The half sample rates are in the editions of the standard up to 2014.
    // Their code takes the place of the number of blocks, which is always 6.
    let half_rate = rate_code == 3;
    let blocks = if half_rate {
        rate_code = block_code as u8;
        6
    } else {
        [1, 2, 3, 6][block_code as usize]
    };
    let sample_rate = *SAMPLE_RATES.get(usize::from(rate_code))? >> u32::from(half_rate);
    let channel_mode = r.read(3) as u8;
    let lfe = r.flag();
    let version = r.read(5) as u8;
    let mut levels = [31; 2];
    let mut heavy_gain = [None; 2];
    let programmes = if channel_mode == 0 { 2 } else { 1 };
    for i in 0..programmes {
        levels[i] = dialogue_level(r.read(5));
        heavy_gain[i] = r.optional(8).map(|code| code as u8);
    }
    let channel_map = match stream_type {
        StreamType::Dependent => r.optional(16).map(|map| map as u16),
        StreamType::Independent => None,
    };
    if r.flag() {
        skip_mixing_data(&mut r, kind, channel_mode, lfe, blocks);
    }
    let mut service = 0;
    if r.flag() {
        service = r.read(3) as u8;
        r.skip(2); // copyrightb, origbs
        if channel_mode == 2 {
            r.skip(4); // dsurmod, dheadphonmod
        }
        if channel_mode >= 6 {
            r.skip(2); // dsurexmod
        }
        for _ in 0..programmes {
            r.optional(8); // mixlevel, roomtyp, adconvtyp
        }
        if !half_rate {
            r.skip(1); // sourcefscod
        }
    }
    if kind == 0 && blocks != 6 {
        r.skip(1); // convsync
    }
    if kind == 2 {
        let first_block = blocks == 6 || r.flag();
        if first_block {
            r.skip(6); // frmsizecod
        }
    }
    if let Some(length) = r.optional(6) {
        r.skip((length as usize + 1) * 8);
    }
    Some(FrameHeader {
        enhanced: true,
        stream_type,
        substream,
        length,
        sample_rate,
        rate_code,
        half_rate,
        blocks,
        bit_rate_code: None,
        version,
        service,
        channel_mode,
        lfe,
        dialogue_level: levels,
        heavy_gain,
        channel_map,
        converted: kind == 2,
        end: r.position(),
    })
}

/// The mixing metadata, which only matters to someone who mixes two
/// programmes or mixes down by the levels it suggests.
fn skip_mixing_data(r: &mut BitReader, kind: u32, channel_mode: u8, lfe: bool, blocks: u8) {
    if channel_mode > 2 {
        r.skip(2); // dmixmod
    }
    if channel_mode & 1 != 0 && channel_mode > 2 {
        r.skip(6); // ltrtcmixlev, lorocmixlev
    }
    if channel_mode & 4 != 0 {
        r.skip(6); // ltrtsurmixlev, lorosurmixlev
    }
    if lfe {
        r.optional(5); // lfemixlevcod
    }
    if kind != 0 {
        return;
    }
    r.optional(6); // pgmscl
    if channel_mode == 0 {
        r.optional(6); // pgmscl2
    }
    r.optional(6); // extpgmscl
    match r.read(2) {
        0 => {}
        1 => r.skip(5),
        2 => r.skip(12),
        _ => {
            let bytes = r.read(5) as usize + 2;
            r.skip(8 * bytes);
        }
    }
    if channel_mode < 2 {
        r.optional(14); // panmean, paninfo
        if channel_mode == 0 {
            r.optional(14);
        }
    }
    if r.flag() {
        if blocks == 1 {
            r.skip(5); // blkmixcfginfo
        } else {
            for _ in 0..blocks {
                r.optional(5);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_lengths_are_those_of_table_4_13() {
        let length = |rate_code: u8, size_code: u8| {
            let head = [0x0b, 0x77, 0, 0, (rate_code << 6) | size_code, 8 << 3, 0x40, 0];
            FrameHeader::parse(&head).map(|header| header.length / 2)
        };
        for (size_code, kbit, at_32, at_44, at_48) in [
            (0, 32, 96, 69, 64),
            (1, 32, 96, 70, 64),
            (2, 40, 120, 87, 80),
            (13, 96, 288, 209, 192),
            (20, 192, 576, 417, 384),
            (29, 384, 1152, 836, 768),
            (36, 640, 1920, 1393, 1280),
            (37, 640, 1920, 1394, 1280),
        ] {
            assert_eq!(length(0, size_code), Some(at_48), "{kbit}");
            assert_eq!(length(1, size_code), Some(at_44), "{kbit}");
            assert_eq!(length(2, size_code), Some(at_32), "{kbit}");
        }
        assert_eq!(length(3, 0), None);
        assert_eq!(length(0, 38), None);
    }

    #[test]
    fn versions_that_are_not_defined_are_refused() {
        for version in 0..32u8 {
            // The fifth byte has the sizes of the two formats.
            let size = if version < 9 { 0x14 } else { 0x34 };
            let head = [0x0b, 0x77, 0x03, 0xff, size, version << 3, 0x40, 0];
            let defined = matches!(version, 0..=8 | 11..=16);
            assert_eq!(FrameHeader::parse(&head).is_some(), defined, "{version}");
        }
    }

    #[test]
    fn a_dependent_frame_names_its_speakers() {
        use Speaker::*;
        let mut header = FrameHeader {
            enhanced: true,
            stream_type: StreamType::Dependent,
            substream: 0,
            length: 100,
            sample_rate: 48_000,
            rate_code: 0,
            half_rate: false,
            blocks: 6,
            bit_rate_code: None,
            version: 16,
            service: 0,
            channel_mode: 6,
            lfe: false,
            dialogue_level: [31; 2],
            heavy_gain: [None; 2],
            channel_map: Some(0b0001_1010_0000_0000),
            converted: false,
            end: 0,
        };
        let four = [SideLeft, SideRight, BackLeft, BackRight];
        assert_eq!(header.speakers().unwrap(), four);
        // One place too many, and a place above the listener.
        header.channel_map = Some(0b0001_1011_0000_0000);
        assert_eq!(header.speakers(), None);
        header.channel_map = Some(0b0001_1000_0000_0100);
        assert_eq!(header.speakers(), None);
        header.channel_map = None;
        assert_eq!(header.speakers().unwrap(), [FrontLeft, FrontRight, SideLeft, SideRight]);
    }
}
