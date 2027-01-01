//! Lossless sound (XLL, clause 8): what a frame's headers say, and where its
//! data is.

use std::ops::Range;

use super::bits::{crc16, BitReader};
use super::channels::Damage;
use super::downmix::{DOWNMIX, DOWNMIX_INVERSE};
use super::prediction::REFLECTIONS;
use super::substream::SAMPLE_RATES;

pub(super) const SYNC_WORD: u32 = 0x41a2_9547;

/// The most samples of a band that a frame has.
const LENGTH: usize = 1 << 16;

/// The common header of a frame (table 8-1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct FrameHeader {
    /// Of this header in bytes.
    size: usize,
    /// Of the whole frame in bytes.
    pub(super) length: usize,
    sets: usize,
    pub(super) segments: usize,
    /// How many samples a segment has of each channel of the first set, as the
    /// exponent of two.
    samples_bits: u32,
    size_bits: u32,
    /// Which data has a checksum: that of the first band, its low bits, and
    /// all others, by how large this is.
    pub(super) checksums: u32,
    has_low_bits: bool,
    mask_bits: u32,
    /// How many low bits are apart from the others in all channels, or 0 if
    /// each channel says it.
    fixed_low_bits: u32,
}

impl FrameHeader {
    pub(super) fn fixed_low_bits(&self) -> u32 {
        self.fixed_low_bits
    }

    /// `None` if there is no intact header at the start of `data`.
    pub(super) fn read(data: &[u8]) -> Option<FrameHeader> {
        let mut r = BitReader::new(data);
        if r.read(32) != SYNC_WORD {
            return None;
        }
        let version = r.read(4) + 1;
        let size = r.read(8) as usize + 1;
        let length_bits = r.read(5) + 1;
        let length = r.read(length_bits) as usize + 1;
        let mut header = FrameHeader {
            size,
            length,
            sets: r.read(4) as usize + 1,
            segments: 1 << r.read(4),
            samples_bits: r.read(4),
            size_bits: r.read(5) + 1,
            checksums: r.read(2),
            has_low_bits: r.flag(),
            mask_bits: r.read(5) + 1,
            fixed_low_bits: 0,
        };
        if header.has_low_bits {
            header.fixed_low_bits = r.read(4);
        }
        let is_intact = data.get(4..size).is_some_and(|data| crc16(data) == 0);
        let is_possible = version == 1 && r.position() <= 8 * size && length > size;
        let samples = header.segments << header.samples_bits;
        (is_intact && is_possible && samples <= LENGTH).then_some(header)
    }
}

/// How a set of channels was mixed into others.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Mixing {
    /// Whether that was done to what the stream has.
    pub(super) is_done: bool,
    /// For a primary set: what to mix it into (table 8-8).
    pub(super) kind: Option<u32>,
    /// By channel to mix into, and then: a scale if the set is not a primary
    /// one, followed by a factor for each channel of the set.
    pub(super) codes: Vec<Vec<u16>>,
}

/// How a band of a set is coded.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(super) struct Band {
    /// The place that each coded channel has in the set, if pairs of them are
    /// coded together.
    pub(super) order: Option<Vec<usize>>,
    /// For each pair how much of the first is in the second.
    pub(super) pairs: Vec<i32>,
    /// By channel: how many samples its adaptive prediction looks back at, as
    /// the number of these reflection coefficients.
    pub(super) reflections: Vec<Vec<i32>>,
    /// By channel: the order of the fixed prediction.
    pub(super) fixed: Vec<u8>,
    /// Whether channels were mixed into others in this band.
    pub(super) is_mixed: bool,
    /// Size of the part with the low bits, in each segment.
    pub(super) low_size: usize,
    /// By channel: how many low bits are apart, and how many were left out.
    pub(super) low_bits: Vec<u32>,
    pub(super) missing_bits: Vec<u32>,
}

/// The header of a set of channels (table 8-4).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Set {
    pub(super) channels: usize,
    /// By bit: whether a channel is there as it is, without a core below.
    whole: u32,
    /// Of the samples.
    pub(super) bits: u32,
    /// How many bits the numbers have that say how samples are coded.
    pub(super) parameter_bits: u32,
    pub(super) sample_rate: u32,
    /// Whether another set stands for this one.
    pub(super) is_replaced: bool,
    pub(super) is_primary: bool,
    pub(super) mixing: Option<Mixing>,
    pub(super) is_hierarchical: bool,
    /// Bits of the speakers, or 0 if it does not say.
    pub(super) speakers: u32,
    pub(super) bands: Vec<Band>,
    /// Samples of a channel in each segment and band.
    pub(super) segment: usize,
}

/// A frame of lossless sound.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Frame {
    pub(super) header: FrameHeader,
    pub(super) sets: Vec<Set>,
    /// Where the data is: by band, then by segment, then by set.
    pub(super) places: Vec<Vec<Vec<Range<usize>>>>,
}

/// The signed number that stands in the place of `number` when 0, -1, 1, -2, 2
/// and so on have the numbers from 0 on.
#[inline]
pub(super) fn signed(number: u32) -> i32 {
    (number >> 1) as i32 ^ -((number & 1) as i32)
}

impl Set {
    /// Whether what is coded is the difference to the core.
    pub(super) fn is_difference(&self, channel: usize) -> bool {
        self.whole >> channel & 1 == 0
    }

    /// The speaker of a channel, if the set says so.
    pub(super) fn speaker(&self, channel: usize) -> Option<u32> {
        (0..32).filter(|bit| self.speakers >> bit & 1 == 1).nth(channel)
    }

    /// Reads the header at the start of `data`, and gives its size. `is_plain`
    /// says that each channel is for one speaker. `before` are the sets in
    /// front of it.
    fn read(
        data: &[u8],
        header: &FrameHeader,
        is_plain: bool,
        before: &[Set],
    ) -> Result<(Set, usize), Damage> {
        let mut r = BitReader::new(data);
        let size = r.read(10) as usize + 1;
        let data = data.get(..size).filter(|data| crc16(data) == 0);
        let data = data.ok_or("the header of a set of channels is damaged")?;
        let mut r = BitReader::new(data);
        r.skip(10);
        let channels = r.read(4) as usize + 1;
        let whole = r.read(channels as u32);
        let bits = r.read(5) + 1;
        let width = r.read(5) + 1;
        let sample_rate = SAMPLE_RATES[r.read(4) as usize];
        r.skip(2);
        let is_replaced = r.read(2) > 0 && !r.flag();
        let mut set = Set {
            channels,
            whole,
            bits,
            parameter_bits: match width {
                17.. => 5,
                9.. => 4,
                _ => 3,
            },
            sample_rate,
            is_replaced,
            is_primary: true,
            mixing: None,
            is_hierarchical: true,
            speakers: 0,
            bands: Vec::new(),
            segment: 0,
        };
        if is_plain {
            set.read_speakers(&mut r, header, before);
        } else {
            skip_mapping(&mut r, channels, header.mask_bits);
        }
        // So it is in the table of the syntax. The text next to it has half as
        // many for 192 kHz.
        let bands = match sample_rate {
            ..=96_000 => 1,
            _ if r.flag() => 4,
            _ => 2,
        };
        if (header.sets > 1 || bands > 1) && set.parameter_bits < 5 {
            // Mixing can make samples louder, and so can several bands. The
            // standard only says so of the first.
            set.parameter_bits += 1;
        }
        if bits > 24 || bits > width {
            return Err("lossless samples have more bits than they can have");
        }
        for index in 0..bands {
            let band = set.read_band(&mut r, header, index)?;
            set.bands.push(band);
        }
        if r.overrun() {
            return Err("the header of a set of channels ends early");
        }
        // All sets have the same length in time.
        let first = before.first().unwrap_or(&set);
        let samples = u64::from(sample_rate) * first.bands.len() as u64;
        let of_first = u64::from(first.sample_rate) * bands as u64;
        let segment = (samples << header.samples_bits) / of_first;
        if segment == 0 || !segment.is_power_of_two() || segment as usize * header.segments > LENGTH {
            return Err("a set of channels has an impossible number of samples");
        }
        set.segment = segment as usize;
        Ok((set, size))
    }

    /// Reads which speakers the channels are for, and what they were mixed
    /// into.
    fn read_speakers(&mut self, r: &mut BitReader, header: &FrameHeader, before: &[Set]) {
        self.is_primary = r.flag();
        if r.flag() {
            let is_done = r.flag();
            let kind = self.is_primary.then(|| r.read(3));
            self.mixing = Some(Mixing { is_done, kind, codes: Vec::new() });
        }
        self.is_hierarchical = r.flag();
        if let Some(mixing) = &mut self.mixing {
            let targets = match mixing.kind {
                Some(kind) => [1, 2, 2, 3, 3, 4, 4, 0][kind as usize],
                None => before.iter().filter(|set| set.is_hierarchical).map(|set| set.channels).sum(),
            };
            // Primary sets have no scale.
            let columns = self.channels + usize::from(!self.is_primary);
            let row = |r: &mut BitReader| (0..columns).map(|_| r.read(9) as u16).collect();
            mixing.codes = (0..targets).map(|_| row(r)).collect();
        }
        if r.flag() {
            self.speakers = r.read(header.mask_bits);
        } else {
            r.skip(25 * self.channels);
        }
    }

    /// Reads how a band is coded.
    fn read_band(
        &self,
        r: &mut BitReader,
        header: &FrameHeader,
        index: usize,
    ) -> Result<Band, Damage> {
        let mut band = Band { is_mixed: index == 0, ..Band::default() };
        let channels = self.channels;
        if r.flag() {
            let bits = channels.next_power_of_two().ilog2();
            let mut number = || if bits > 0 { r.read(bits) as usize } else { 0 };
            let order: Vec<usize> = (0..channels).map(|_| number()).collect();
            if (0..channels).any(|channel| !order.contains(&channel)) {
                return Err("the order of the channels is not one");
            }
            band.order = Some(order);
            band.pairs =
                (0..channels / 2).map(|_| if r.flag() { signed(r.read(7)) } else { 0 }).collect();
        }
        let orders: Vec<u32> = (0..channels).map(|_| r.read(4)).collect();
        band.fixed =
            orders.iter().map(|&order| if order == 0 { r.read(2) as u8 } else { 0 }).collect();
        for order in orders {
            let mut row = Vec::with_capacity(order as usize);
            for _ in 0..order {
                let number = signed(r.read(8));
                let size = REFLECTIONS.get(number.unsigned_abs() as usize);
                let size = *size.ok_or("a factor for prediction is outside of its table")?;
                row.push(size * number.signum());
            }
            band.reflections.push(row);
        }
        let mut has_low_bits = header.has_low_bits;
        if index > 0 {
            if self.mixing.as_ref().is_some_and(|mixing| mixing.is_done) {
                band.is_mixed = r.flag();
            }
            has_low_bits = r.flag();
        }
        band.low_bits = vec![0; channels];
        band.missing_bits = vec![0; channels];
        if has_low_bits {
            band.low_size = r.read(header.size_bits) as usize;
            band.low_bits.iter_mut().for_each(|bits| *bits = r.read(4));
        }
        if if index > 0 { r.flag() } else { has_low_bits } {
            band.missing_bits.iter_mut().for_each(|bits| *bits = r.read(4));
        }
        Ok(band)
    }
}

/// Steps over how channels that are not for one speaker each make up the sound
/// of speakers.
fn skip_mapping(r: &mut BitReader, channels: usize, mask_bits: u32) {
    if !r.flag() {
        return;
    }
    let bits = 6 + 2 * r.read(3) as usize;
    let configurations = r.read(2) + 1;
    for _ in 0..configurations {
        let active = r.read(channels as u32).count_ones() as usize;
        let speakers = r.read(6) as usize + 1;
        let has_mask = r.flag();
        if has_mask {
            r.skip(mask_bits as usize);
        }
        r.skip(speakers * (active * bits + if has_mask { 0 } else { 25 }));
    }
}

impl Frame {
    /// Reads the headers of the frame that `data` starts with.
    pub(super) fn read(data: &[u8], is_plain: bool) -> Result<Frame, Damage> {
        let header = FrameHeader::read(data).ok_or("the header of a lossless frame is damaged")?;
        let data = data.get(..header.length).ok_or("a lossless frame ends early")?;
        let mut start = header.size;
        let mut sets: Vec<Set> = Vec::with_capacity(header.sets);
        for _ in 0..header.sets {
            let rest = data.get(start..).ok_or("the headers of a lossless frame end early")?;
            let (set, size) = Set::read(rest, &header, is_plain, &sets)?;
            start += size;
            sets.push(set);
        }
        // The sizes of all parts, and a checksum.
        let rest = data.get(start..).ok_or("the headers of a lossless frame end early")?;
        let mut r = BitReader::new(rest);
        let bands = sets.iter().map(|set| set.bands.len()).max().unwrap_or(0);
        let mut sizes = Vec::new();
        for band in 0..bands {
            for _ in 0..header.segments {
                let has = |set: &Set| set.bands.len() > band;
                let mut size = |set| if has(set) { r.read(header.size_bits) as usize + 1 } else { 0 };
                sizes.push(sets.iter().map(&mut size).collect::<Vec<usize>>());
            }
            if r.overrun() {
                return Err("the table of a lossless frame ends early");
            }
        }
        let end = r.position().div_ceil(8) + 2;
        if rest.get(..end).is_none_or(|table| crc16(table) != 0) {
            return Err("the table of a lossless frame is damaged");
        }
        start += end;
        let mut place = |size: usize| {
            let place = start..start.saturating_add(size);
            start = place.end;
            place
        };
        let places: Vec<Vec<Range<usize>>> =
            sizes.into_iter().map(|sizes| sizes.into_iter().map(&mut place).collect()).collect();
        if start > data.len() {
            return Err("a lossless frame has more data than it says");
        }
        let places = places.chunks(header.segments).map(<[_]>::to_vec).collect();
        Ok(Frame { header, sets, places })
    }
}

/// A factor from its code of nine bits, in units of 2^-15 (clause C.9).
pub(super) fn factor(code: u16) -> Result<i32, Damage> {
    let Some(place) = usize::from(code & 0xff).checked_sub(1) else { return Ok(0) };
    let size = *DOWNMIX.get(place).ok_or("a factor for mixing is outside of its table")?;
    Ok(if code & 0x100 > 0 { size } else { -size })
}

/// One over a scale from its code, in units of 2^-16. The sign that a code can
/// have means nothing here: that is what other decoders do, and with it the
/// samples of a file come out right.
pub(super) fn inverse_scale(code: u16) -> Result<i32, Damage> {
    let size = usize::from(code & 0xff).checked_sub(41).and_then(|place| DOWNMIX_INVERSE.get(place));
    size.copied().ok_or("a scale for mixing is outside of its table")
}
