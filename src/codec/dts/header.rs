//! The header of a core frame (clause 5.4.1 and 5.4.2).

use super::bits::BitReader;

/// What a core frame starts with.
pub const SYNC_WORD: u32 = 0x7ffe_8001;

/// What it starts with inside an extension substream.
pub(super) const INNER_SYNC_WORD: u32 = 0x02b0_9261;

/// Which extension of the core lies behind it (table 5-11).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoreExtension {
    /// One more channel, behind the listener.
    BackCentre,
    /// Twice the sampling rate.
    HighRate,
    /// Any more channels.
    MoreChannels,
}

/// The header of a core frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreHeader {
    /// Whether this is not the last frame before a break in the sound.
    pub is_normal: bool,
    /// Samples of each channel.
    pub samples: u32,
    /// In bytes, extensions of the core included, once it is in words of 16
    /// bits.
    pub length: usize,
    /// How the channels are arranged (table 5-4).
    pub arrangement: u8,
    /// Of the core alone.
    pub sample_rate: u32,
    /// The code of the bit rate (table 5-7).
    pub rate_code: u8,
    /// Whether each subframe has a gain for the dynamic range.
    pub has_range: bool,
    pub has_time_stamp: bool,
    pub has_auxiliary: bool,
    pub extension: Option<CoreExtension>,
    /// Whether there is a check word after each block of eight samples, and
    /// not only after each subframe.
    pub checks_each_block: bool,
    /// By how much the samples of the low-frequency channel are spread out:
    /// 64 or 128, or 0 if there is no such channel.
    pub lfe_spread: u8,
    /// Whether prediction goes on from the frame before.
    pub keeps_history: bool,
    /// Whether the filter bank is the one that can give back the sound as it
    /// was.
    pub is_exact_filter: bool,
    /// Whether there are checksums, which the standard says not to test.
    pub has_checksums: bool,
    pub version: u8,
    /// Bits of each sample of the source, and whether it was mixed for a
    /// speaker behind the listener.
    pub source_bits: u8,
    pub is_surround_matrixed: bool,
    pub front_is_sum_difference: bool,
    pub surround_is_sum_difference: bool,
    /// How far dialogue is to be brought down, in dB.
    pub dialogue_cut: u8,
}

/// By the code in the header (table 5-5).
const SAMPLE_RATES: [u32; 16] =
    [0, 8000, 16000, 32000, 0, 0, 11025, 22050, 44100, 0, 0, 12000, 24000, 48000, 0, 0];

/// How many channels an arrangement has (table 5-4).
const CHANNELS: [u8; 16] = [1, 2, 2, 2, 2, 3, 3, 4, 4, 5, 6, 6, 6, 7, 8, 8];

impl CoreHeader {
    /// Reads the header at the start of `data`, whose bytes are in order. All
    /// of the frame need not be there. `None` if this is no frame.
    pub fn parse(data: &[u8]) -> Option<CoreHeader> {
        let mut r = BitReader::new(data.get(..data.len().min(20))?);
        let header = CoreHeader::read(&mut r)?;
        (!r.overrun()).then_some(header)
    }

    pub(super) fn read(r: &mut BitReader) -> Option<CoreHeader> {
        if !matches!(r.read(32), SYNC_WORD | INNER_SYNC_WORD) {
            return None;
        }
        let is_normal = r.flag();
        let missing = 31 - r.read(5);
        let has_checksums = r.flag();
        let samples = 32 * (r.read(7) + 1);
        let length = r.read(14) as usize + 1;
        let arrangement = r.read(6) as u8;
        let sample_rate = SAMPLE_RATES[r.read(4) as usize];
        let rate_code = r.read(5) as u8;
        // This was a flag for a down-mix, before the standard gave it up.
        r.skip(1);
        let has_range = r.flag();
        let has_time_stamp = r.flag();
        let has_auxiliary = r.flag();
        // Whether the source was mastered for HDCD.
        r.skip(1);
        let kind = r.read(3);
        let is_extended = r.flag();
        let checks_each_block = r.flag();
        let lfe_spread = [0, 128, 64, 1][r.read(2) as usize];
        let keeps_history = r.flag();
        if has_checksums {
            r.skip(16);
        }
        let is_exact_filter = r.flag();
        let version = r.read(4) as u8;
        // The history of copies.
        r.skip(2);
        let resolution = r.read(3);
        let front_is_sum_difference = r.flag();
        let surround_is_sum_difference = r.flag();
        let dialogue = r.read(4) as u8;
        let extension = match kind {
            _ if !is_extended => None,
            0 => Some(CoreExtension::BackCentre),
            2 => Some(CoreExtension::HighRate),
            6 => Some(CoreExtension::MoreChannels),
            _ => None,
        };
        let is_valid = samples >= 6 * 32
            && length >= 96
            && sample_rate > 0
            && lfe_spread != 1
            // A normal frame is not short of samples, and has no other length
            // than those that a power of two gives.
            && (!is_normal || missing == 0 && samples.is_multiple_of(256));
        is_valid.then_some(CoreHeader {
            is_normal,
            samples,
            length,
            arrangement,
            sample_rate,
            rate_code,
            has_range,
            has_time_stamp,
            has_auxiliary,
            extension,
            checks_each_block,
            lfe_spread,
            keeps_history,
            is_exact_filter,
            has_checksums,
            version,
            source_bits: [16, 16, 20, 20, 24, 24, 24, 24][resolution as usize],
            is_surround_matrixed: matches!(resolution, 1 | 3 | 5),
            front_is_sum_difference,
            surround_is_sum_difference,
            dialogue_cut: match version {
                7 => dialogue,
                6 => dialogue + 16,
                _ => 0,
            },
        })
    }

    /// How many bits it has.
    pub(super) fn bits(&self) -> usize {
        if self.has_checksums { 120 } else { 104 }
    }

    /// Channels of the core, without the one for low frequencies. `None` if
    /// the arrangement is one that the standard leaves to users.
    pub fn channels(&self) -> Option<u8> {
        CHANNELS.get(usize::from(self.arrangement)).copied()
    }

    /// The first channels of pairs that are coded as a sum and a difference
    /// (clause C.3.5): left in front, and left behind.
    pub(super) fn sums(&self) -> impl Iterator<Item = usize> {
        let (front, back) = match self.arrangement {
            1..=4 | 6 => (Some(0), None),
            5 | 7 => (Some(1), None),
            8 => (Some(0), Some(2)),
            9 => (Some(1), Some(3)),
            _ => (None, None),
        };
        let front = front.filter(|_| self.front_is_sum_difference || self.arrangement == 3);
        let back = back.filter(|_| self.surround_is_sum_difference);
        front.into_iter().chain(back)
    }
}
