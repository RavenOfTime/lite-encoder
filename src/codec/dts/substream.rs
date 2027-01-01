//! The extension substream: a header that says where everything is, and then
//! one or more pieces of sound, called assets (clause 7.5).

use std::ops::Range;

use super::bits::{crc16, BitReader};

/// What an extension substream starts with.
pub(super) const SYNC_WORD: u32 = 0x6458_2025;

/// The parts of an asset that has a core, in their order (table 7-14).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Part {
    Core,
    /// More bits for the channels there are.
    Residual,
    MoreChannels,
    HighRate,
    /// Coding for low bit rates.
    Express,
    Lossless,
}

/// The parts with their bits in the mask, and how many bits their size has: 0
/// if as many as the size of the substream.
const PARTS: [(Part, u32, u32); 6] = [
    (Part::Core, 0x010, 14),
    (Part::Residual, 0x020, 14),
    (Part::MoreChannels, 0x040, 14),
    (Part::HighRate, 0x080, 12),
    (Part::Express, 0x100, 14),
    (Part::Lossless, 0x200, 0),
];

/// Channels for each bit of a speaker mask (table 7-10).
pub(super) const SPEAKERS_PER_BIT: [u8; 16] = [1, 2, 2, 1, 1, 2, 2, 1, 1, 2, 2, 2, 1, 2, 1, 2];

/// Sampling rates by their code (table 7-9).
pub(super) const SAMPLE_RATES: [u32; 16] = [
    8000, 16_000, 32_000, 64_000, 128_000, 22_050, 44_100, 88_200, 176_400, 352_800, 12_000,
    24_000, 48_000, 96_000, 192_000, 384_000,
];

/// What a substream says of an asset only in some of its frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) struct Static {
    pub(super) bits: u8,
    pub(super) sample_rate: u32,
    pub(super) channels: u16,
    /// By [`SPEAKERS_PER_BIT`], or 0 if it does not say.
    pub(super) speakers: u16,
    /// Whether each channel is for one speaker.
    pub(super) is_plain: bool,
}

/// Where lossless data starts in a frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct LosslessSync {
    /// How many frames to wait before the data is decoded.
    pub(super) delay: u32,
    /// Bytes from the start of the part to the first sync word.
    pub(super) offset: usize,
}

/// One piece of sound.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(super) struct Asset {
    pub(super) fixed: Option<Static>,
    /// Which parts of the asset lie in the core substream, or here.
    pub(super) mask: u16,
    /// Where the parts are, from the start of the substream.
    parts: Vec<(Part, Range<usize>)>,
    pub(super) lossless_sync: Option<LosslessSync>,
    /// Changes when the lossless stream starts anew.
    pub(super) stream: u8,
}

impl Asset {
    pub(super) fn part(&self, wanted: Part) -> Option<Range<usize>> {
        self.parts.iter().find(|(part, _)| *part == wanted).map(|(_, place)| place.clone())
    }
}

/// The header of an extension substream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Substream {
    /// Its number, if there are several one after the other.
    pub(super) index: u8,
    /// In bytes, all of it.
    pub(super) length: usize,
    /// Samples of a frame at one of the three basic rates, if it says so.
    pub(super) duration: Option<(u32, u32)>,
    pub(super) assets: Vec<Asset>,
}

/// What the descriptors of all assets have in common.
struct Common {
    size_bits: u32,
    has_static: bool,
    duration: u32,
    /// Channels of each mixer output, if there is anything about mixing.
    outputs: Option<Vec<u32>>,
}

/// The sizes of the header and of the whole substream, in bytes.
pub(super) fn sizes(data: &[u8]) -> Option<(usize, usize)> {
    let mut r = BitReader::new(data.get(..10)?);
    if r.read(32) != SYNC_WORD {
        return None;
    }
    r.skip(10);
    let (header, whole) = if r.flag() { (12, 20) } else { (8, 16) };
    let header = r.read(header) as usize + 1;
    let whole = r.read(whole) as usize + 1;
    (header >= 12 && header.is_multiple_of(4) && whole >= header).then_some((header, whole))
}

/// Whether `data` starts with a whole header that is not damaged.
pub(super) fn is_intact(data: &[u8]) -> bool {
    let header = sizes(data).and_then(|(header, _)| data.get(5..header));
    header.is_some_and(|header| crc16(header) == 0)
}

fn count_speakers(mask: u32) -> u32 {
    let bits = SPEAKERS_PER_BIT.iter().enumerate().filter(|(bit, _)| mask >> bit & 1 == 1);
    bits.map(|(_, &count)| u32::from(count)).sum()
}

impl Substream {
    /// Reads the header at the start of `data`. `None` if there is none, or a
    /// damaged one.
    pub(super) fn parse(data: &[u8]) -> Option<Substream> {
        let (header, length) = sizes(data)?;
        if !is_intact(data) {
            return None;
        }
        let mut r = BitReader::new(&data[..header]);
        r.skip(40);
        let index = r.read(2) as u8;
        let size_bits = if r.flag() { 20 } else { 16 };
        r.skip(if size_bits == 20 { 32 } else { 24 });
        let mut common = Common { size_bits, has_static: r.flag(), duration: 0, outputs: None };
        let mut duration = None;
        let mut count = 1;
        if common.has_static {
            let clock = [32_000, 44_100, 48_000, 0][r.read(2) as usize];
            common.duration = 512 * (r.read(3) + 1);
            duration = (clock > 0).then_some((common.duration, clock));
            if r.flag() {
                r.skip(36);
            }
            let presentations = r.read(3) as usize + 1;
            count = r.read(3) as usize + 1;
            let active: Vec<u32> =
                (0..presentations).map(|_| r.read(u32::from(index) + 1)).collect();
            r.skip(8 * active.iter().map(|mask| mask.count_ones() as usize).sum::<usize>());
            if r.flag() {
                r.skip(2);
                let bits = (r.read(2) + 1) * 4;
                let outputs = r.read(2) + 1;
                common.outputs = Some((0..outputs).map(|_| count_speakers(r.read(bits))).collect());
            }
        }
        let sizes: Vec<usize> = (0..count).map(|_| r.read(size_bits) as usize + 1).collect();
        let mut assets = Vec::new();
        let mut start = header;
        for size in sizes {
            let descriptor = r.position();
            let descriptor_size = r.read(9) as usize + 1;
            let end = start + size;
            assets.push(Asset::read(&mut r, &common, start..end)?);
            if r.position() > descriptor + 8 * descriptor_size {
                return None;
            }
            r.seek(descriptor + 8 * descriptor_size);
            start = end;
        }
        (!r.overrun() && start <= length).then_some(Substream { index, length, duration, assets })
    }
}

impl Asset {
    /// Reads a descriptor from its number on (tables 7-5 to 7-7). `None` if
    /// its parts are larger than its `place`.
    fn read(r: &mut BitReader, common: &Common, place: Range<usize>) -> Option<Asset> {
        r.skip(3);
        let mut asset = Asset::default();
        let (mut is_plain, mut has_stereo, mut has_six, mut channels) = (false, false, false, 0);
        if common.has_static {
            if r.flag() {
                r.skip(4);
            }
            if r.flag() {
                r.skip(24);
            }
            if r.flag() {
                let length = r.read(10) as usize + 1;
                r.skip(8 * length);
            }
            let bits = r.read(5) as u8 + 1;
            let sample_rate = SAMPLE_RATES[r.read(4) as usize];
            channels = r.read(8) + 1;
            is_plain = r.flag();
            let mut speakers = 0;
            if is_plain {
                has_stereo = channels > 2 && r.flag();
                has_six = channels > 6 && r.flag();
                let mut mask_bits = 0;
                if r.flag() {
                    mask_bits = (r.read(2) + 1) * 4;
                    speakers = r.read(mask_bits) as u16;
                }
                let sets = r.read(3);
                if sets > 0 && mask_bits == 0 {
                    return None;
                }
                let layouts: Vec<u32> = (0..sets).map(|_| r.read(mask_bits)).collect();
                for layout in layouts {
                    let from = r.read(5) + 1;
                    for _ in 0..count_speakers(layout) {
                        let factors = r.read(from).count_ones();
                        r.skip(5 * factors as usize);
                    }
                }
            } else {
                r.skip(3);
            }
            asset.fixed = Some(Static { bits, sample_rate, channels: channels as u16, speakers, is_plain });
        }
        // Gains for the dynamic range and for dialogue.
        let has_range = r.flag();
        if has_range {
            r.skip(8);
        }
        if r.flag() {
            r.skip(5);
        }
        if has_range && has_stereo {
            r.skip(8);
        }
        let mut is_mixed = false;
        if let Some(outputs) = &common.outputs {
            is_mixed = r.flag();
            if is_mixed {
                r.skip(7);
                let has_own_range = r.read(2) == 3;
                r.skip(if has_own_range { 8 } else { 3 });
                skip_scales(r, outputs);
                let sources = [channels, if has_six { 6 } else { 0 }, if has_stereo { 2 } else { 0 }];
                for &output in outputs {
                    for _ in 0..sources.iter().sum() {
                        let factors = if output > 0 { r.read(output).count_ones() } else { 0 };
                        r.skip(6 * factors as usize);
                    }
                }
            }
        }
        asset.read_parts(r, common, place)?;
        let has_lossless = asset.part(Part::Lossless).is_some();
        if has_lossless {
            asset.stream = r.read(3) as u8;
        }
        if let Some(outputs) = common.outputs.as_ref().filter(|_| is_plain && !is_mixed) {
            if r.flag() {
                skip_scales(r, outputs);
            }
        }
        Some(asset)
    }

    /// Where the parts are (table 7-7).
    fn read_parts(&mut self, r: &mut BitReader, common: &Common, place: Range<usize>) -> Option<()> {
        self.mask = match r.read(2) {
            0 => r.read(12) as u16,
            1 => 0x200,
            2 => 0x100,
            // Something that is not DTS.
            _ => 0,
        };
        let mut start = place.start;
        for (part, _, bits) in PARTS.into_iter().filter(|(_, bit, _)| u32::from(self.mask) & bit > 0) {
            let size = r.read(if bits > 0 { bits } else { common.size_bits }) as usize + 1;
            if start + size > place.end {
                return None;
            }
            self.parts.push((part, start..start + size));
            start += size;
            let has_sync = matches!(part, Part::Core | Part::Express | Part::Lossless) && r.flag();
            if has_sync && part == Part::Lossless {
                r.skip(4);
                let bits = r.read(5) + 1;
                let delay = r.read(bits);
                let offset = r.read(common.size_bits) as usize;
                self.lossless_sync = Some(LosslessSync { delay, offset });
            } else if has_sync {
                r.skip(2);
            }
        }
        // Two parts that are not defined yet.
        r.skip(16 * (self.mask >> 10).count_ones() as usize);
        Some(())
    }
}

/// Factors for the sound that this asset is mixed with: one for each output, or
/// for each of its channels.
fn skip_scales(r: &mut BitReader, outputs: &[u32]) {
    let is_each = r.flag();
    let count: u32 = outputs.iter().map(|&channels| if is_each { channels } else { 1 }).sum();
    r.skip(6 * count as usize);
}
