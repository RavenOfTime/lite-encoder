//! Writes the extensions of a frame for tests: more channels, more bands, and
//! differences to the samples, in the core and in the substream behind it.

use super::bits::crc16;
use super::random::{coding, fill, largest, random_frame, Random, SHAPES};
use super::writer::*;

/// Channels on top of the core's.
#[derive(Clone)]
struct Set {
    codings: Vec<ChannelCoding>,
    /// By subframe, then by channel.
    channels: Vec<Vec<ChannelData>>,
}

impl Set {
    /// `count` channels for `frame`, which can take bands from as many
    /// channels before them as `before` says.
    fn new(random: &mut Random, frame: &Frame, count: usize, before: usize) -> Set {
        let mut codings: Vec<ChannelCoding> =
            (0..count).map(|channel| coding(random, before + channel)).collect();
        // Numbers have three bits.
        codings.iter_mut().for_each(|coding| coding.joint = coding.joint.min(7));
        let mut own = Frame { codings: codings.clone(), ..frame.clone() };
        for subframe in &mut own.subframes {
            subframe.channels = vec![ChannelData::default(); count];
        }
        let blocks = frame.subframes[0].blocks;
        fill(random, &mut own, blocks);
        Set { codings, channels: own.subframes.into_iter().map(|s| s.channels).collect() }
    }

    /// The subframes, one after the other.
    fn put(&self, bits: &mut Bits, frame: &Frame, before: &[usize]) {
        let mut sources = before.to_vec();
        sources.extend(self.codings.iter().map(|coding| coding.bands));
        for (subframe, channels) in frame.subframes.iter().zip(&self.channels) {
            put_side(bits, &self.codings, channels, subframe.blocks, &sources);
            if frame.has_checksums {
                bits.put(0, 16);
            }
            put_shapes(bits, &self.codings, channels);
            let checks = frame.checks_each_block;
            put_samples(bits, &self.codings, channels, subframe.blocks, checks);
        }
    }
}

/// Fills a header up to `size` bytes, or as few as it takes, and puts the
/// checksum over all behind its first `skipped` bytes at its end.
pub(super) fn seal(bits: &mut Bits, skipped: usize) {
    bits.align(1);
    let sum = crc16(&bits.bytes[skipped..]);
    bits.put(sum.into(), 16);
}

/// The size of a header that `put` writes, less one, given what it writes with
/// 0 in place of it.
pub(super) fn sealed(skipped: usize, put: impl Fn(&mut Bits, u32)) -> Bits {
    let mut trial = Bits::default();
    put(&mut trial, 0);
    seal(&mut trial, skipped);
    let mut bits = Bits::default();
    put(&mut bits, trial.bytes.len() as u32 - 1);
    seal(&mut bits, skipped);
    bits
}

/// One more channel, behind the listener. Its size is that of the rest of the
/// frame.
fn back_centre(random: &mut Random, frame: &Frame) -> Vec<u8> {
    let before: Vec<usize> = frame.codings.iter().map(|coding| coding.bands).collect();
    let set = Set::new(random, frame, 1, before.len());
    let mut bits = Bits::default();
    bits.put(0x5a5a_5a5a, 32);
    bits.put(0, 10);
    bits.put(1, 4);
    bits.put(0, 3);
    put_codings(&mut bits, &set.codings);
    if frame.has_checksums {
        bits.put(0, 16);
    }
    set.put(&mut bits, frame, &before);
    bits.align(4);
    bits.bytes.resize(bits.bytes.len().max(96), 0);
    let length = bits.bytes.len() as u32 - 1;
    bits.bytes[4] = (length >> 2) as u8;
    bits.bytes[5] |= (length << 6) as u8;
    bits.bytes
}

/// Any more channels, in sets by the masks of their speakers. The core has all
/// speakers of the arrangement 9.
fn more_channels(random: &mut Random, frame: &Frame, core_mask: u32, masks: &[u32]) -> Vec<u8> {
    const MASK_BITS: u32 = 11;
    let mut last = frame.codings.last().unwrap().bands;
    let mut sets = Vec::new();
    let mut speakers_before = core_mask;
    for &mask in masks {
        let set = Set::new(random, frame, mask.count_ones() as usize, 1);
        let is_mixed = random.chance(80);
        // Codes for factors up to 1.
        let scale = 11 + random.below(50);
        let mixes: Vec<(u32, Vec<u32>)> = (0..set.codings.len())
            .map(|_| {
                let to = random.below(1 << MASK_BITS) & speakers_before & !(1 << 5);
                let factors = (0..to.count_ones()).map(|_| random.below(2) << 6 | random.below(61));
                (to, factors.collect())
            })
            .collect();
        let mut bits = sealed(0, |bits, size| {
            bits.put(size, 7);
            bits.put(set.codings.len() as u32 - 1, 3);
            bits.put(mask >> 6, MASK_BITS - 6);
            bits.put(is_mixed.into(), 1);
            if is_mixed {
                bits.put(1, 1);
                bits.put(scale, 6);
                mixes.iter().for_each(|(to, _)| bits.put(*to, MASK_BITS));
                mixes.iter().flat_map(|(_, factors)| factors).for_each(|&code| bits.put(code, 7));
            }
            put_codings(bits, &set.codings);
        });
        set.put(&mut bits, frame, &[last]);
        bits.align(4);
        last = set.codings.last().unwrap().bands;
        speakers_before |= mask;
        sets.push(bits.bytes);
    }
    let mut bits = sealed(4, |bits, size| {
        bits.put(0x4700_4a03, 32);
        bits.put(size, 6);
        bits.put(1, 1);
        bits.put(MASK_BITS - 1, 5);
        bits.put(sets.len() as u32 - 1, 2);
        sets.iter().for_each(|set| bits.put(set.len() as u32 - 1, 14));
        bits.put(core_mask, MASK_BITS);
    });
    sets.iter().for_each(|set| bits.bytes.extend(set));
    bits.bytes
}

/// A channel as the residual has to know it: how it is coded, and its data by
/// subframe.
type Known<'a> = (&'a ChannelCoding, Vec<&'a ChannelData>);

/// Differences to the samples of all these channels.
fn residual(random: &mut Random, frame: &Frame, channels: &[Known]) -> Vec<u8> {
    let bands: Vec<usize> = channels.iter().map(|_| 1 + random.index(32)).collect();
    let has_transients = random.chance(50);
    let mut data = Bits::default();
    for (index, subframe) in frame.subframes.iter().enumerate() {
        let widths: Vec<u32> = channels.iter().map(|_| 2 + random.below(3)).collect();
        widths.iter().for_each(|width| data.put(width - 2, 2));
        let of_channel = |(&bands, &width): (&usize, &u32)| -> Vec<usize> {
            (0..bands).map(|_| random.index(1 << width)).collect()
        };
        let allocations: Vec<Vec<usize>> = bands.iter().zip(&widths).map(of_channel).collect();
        for (allocations, &width) in allocations.iter().zip(&widths) {
            allocations.iter().for_each(|&allocation| data.put(allocation as u32, width));
        }
        // All tables have places up to 63.
        let widths: Vec<u32> = channels.iter().map(|_| 1 + random.below(5)).collect();
        widths.iter().for_each(|&width| data.put(width, 3));
        for ((allocations, &width), (coding, subframes)) in
            allocations.iter().zip(&widths).zip(channels)
        {
            let side = subframes[index];
            for band in (0..allocations.len()).filter(|&band| allocations[band] > 0) {
                let is_coded = band < coding.first_shape && side.allocation[band] > 0;
                let is_split = has_transients && is_coded && side.transient[band] > 0;
                for _ in 0..1 + u32::from(is_split) {
                    data.put(random.below(1 << width), width);
                }
            }
        }
        for block in 0..subframe.blocks {
            for &allocation in allocations.iter().flatten().filter(|&&allocation| allocation > 0) {
                let numbers: [i32; 8] = std::array::from_fn(|_| random.around(largest(allocation)));
                put_block(&mut data, allocation, &numbers);
            }
            if frame.checks_each_block || block + 1 == subframe.blocks {
                data.put(0xffff, 16);
            }
        }
    }
    data.align(4);
    let mut bits = sealed(4, |bits, size| {
        bits.put(0x655e_315e, 32);
        bits.put(size, 6);
        bits.put(0, 2);
        bits.put(data.bytes.len() as u32 - 1, 14);
        bits.put(has_transients.into(), 1);
        bits.put(channels.len() as u32 - 1, 3);
        bits.put(0, 2);
        bands.iter().for_each(|&bands| bits.put(bands as u32 - 1, 5));
    });
    bits.bytes.extend(data.bytes);
    bits.bytes
}

/// How a channel is coded at twice the rate.
struct HighCoding {
    end: usize,
    joint: u32,
    scale_book: usize,
    allocation_book: usize,
    select: Vec<usize>,
}

/// More bands for `count` channels, behind others whose last one ends at the
/// band `last`. `first` is the lowest band.
struct HighSet {
    codings: Vec<HighCoding>,
    /// Whether the allocations go up to 15, and not to 7.
    is_large: bool,
    first: Option<u32>,
    data: Bits,
}

impl HighSet {
    fn new(random: &mut Random, frame: &Frame, count: usize, first: Option<u32>, last: Option<usize>) -> HighSet {
        let is_large = random.chance(50);
        let before = usize::from(last.is_some());
        let codings: Vec<HighCoding> = (0..count)
            .map(|channel| HighCoding {
                end: 33 + random.index(32),
                joint: match before + channel {
                    0 => 0,
                    sources if random.chance(40) => 1 + random.below(sources as u32),
                    _ => 0,
                },
                scale_book: random.index(6),
                allocation_book: random.index(8),
                select: (0..if is_large { 10 } else { 6 })
                    .map(|n| random.index(SAMPLES[n].len() + 1))
                    .collect(),
            })
            .collect();
        let mut set = HighSet { codings, is_large, first, data: Bits::default() };
        let mut ends: Vec<usize> = last.into_iter().collect();
        ends.extend(set.codings.iter().map(|coding| coding.end));
        for subframe in &frame.subframes {
            set.put_subframe(random, frame, subframe.blocks, &ends);
        }
        set.data.align(4);
        set
    }

    fn put_codings(&self, bits: &mut Bits) {
        bits.put(self.is_large.into(), 1);
        if let Some(first) = self.first {
            bits.put(first, 5);
        }
        let all = &self.codings;
        all.iter().for_each(|coding| bits.put(coding.end as u32 - 1, 6));
        all.iter().for_each(|coding| bits.put(coding.joint, 3));
        all.iter().for_each(|coding| bits.put(coding.scale_book as u32, 3));
        all.iter().for_each(|coding| bits.put(coding.allocation_book as u32, 3));
        for (n, books) in SAMPLES.iter().enumerate().take(all[0].select.len()) {
            let width = (books.len() as u32 + 1).ilog2();
            all.iter().for_each(|coding| bits.put(coding.select[n] as u32, width));
        }
    }

    fn put_subframe(&mut self, random: &mut Random, frame: &Frame, blocks: usize, ends: &[usize]) {
        let bits = &mut self.data;
        let first = self.first.unwrap_or(32) as usize;
        let bands = |coding: &HighCoding| first..coding.end;
        let predictors: Vec<Option<u32>> = (self.codings.iter().flat_map(bands))
            .map(|_| random.chance(25).then(|| random.below(4096)))
            .collect();
        predictors.iter().for_each(|predictor| bits.put(predictor.is_some().into(), 1));
        predictors.iter().flatten().for_each(|&predictor| bits.put(predictor, 12));
        let (books, width) = if self.is_large { (SAMPLES[7], 4) } else { (SAMPLES[5], 3) };
        let mut allocations: Vec<Vec<usize>> = Vec::new();
        for coding in &self.codings {
            let mut last = 0;
            // 0 is noise, for which every decoder has other numbers.
            let ours = bands(coding).map(|_| 1 + random.index((1 << width) - 1)).collect::<Vec<_>>();
            for &allocation in &ours {
                match books.get(coding.allocation_book) {
                    Some(words) => bits.level(words, allocation as i32 - last),
                    None => bits.put(allocation as u32, width),
                }
                last = allocation as i32;
            }
            allocations.push(ours);
        }
        for coding in &self.codings {
            let mut scales = ScaleWriter { book: coding.scale_book, last: 0 };
            bands(coding).for_each(|_| scales.put(bits, random.below(40) as i32));
        }
        let shared: Vec<(usize, usize)> = (self.codings.iter())
            .filter(|coding| coding.joint > 0)
            .map(|coding| (ends[coding.joint as usize - 1].saturating_sub(coding.end), random.index(7)))
            .collect();
        shared.iter().for_each(|&(_, book)| bits.put(book as u32, 3));
        for (count, book) in shared {
            for _ in 0..count {
                let scale = if book < 5 { random.below(100) as i32 - 64 } else { random.below(60) as i32 };
                ScaleWriter { book, last: 0 }.put(bits, scale);
            }
        }
        if frame.has_checksums {
            bits.put(0, 16);
        }
        for &allocation in allocations.iter().flatten() {
            if allocation == 1 {
                (0..blocks.div_ceil(2)).for_each(|_| bits.put(random.below(1024), 10));
            }
        }
        for block in 0..blocks {
            for (coding, allocations) in self.codings.iter().zip(&allocations) {
                for &allocation in allocations.iter().filter(|&&allocation| allocation > 1) {
                    let allocation = allocation - 1;
                    let books = SAMPLES.get(allocation - 1).zip(coding.select.get(allocation - 1));
                    let numbers: [i32; 8] = std::array::from_fn(|_| random.around(largest(allocation)));
                    match books.and_then(|(books, &book)| books.get(book)) {
                        Some(words) => numbers.iter().for_each(|&n| bits.level(words, n)),
                        None => put_block(bits, allocation, &numbers),
                    }
                }
            }
            if frame.checks_each_block || block + 1 == blocks {
                bits.put(0xffff, 16);
            }
        }
    }
}

/// Twice the rate, inside of a core frame.
fn high_rate(random: &mut Random, frame: &Frame) -> Vec<u8> {
    let first = random.chance(50).then(|| random.below(28));
    let set = HighSet::new(random, frame, frame.codings.len(), first, None);
    let mut bits = Bits::default();
    bits.put(0x1d95_f262, 32);
    bits.put(0, 12);
    bits.put(if first.is_some() { 7 } else { 8 }, 4);
    set.put_codings(&mut bits);
    if frame.has_checksums {
        bits.put(0, 16);
    }
    bits.append(&set.data);
    bits.align(4);
    let length = bits.bytes.len() as u32 - 1;
    bits.bytes[4] = (length >> 4) as u8;
    bits.bytes[5] |= (length << 4) as u8;
    bits.bytes
}

/// The same for the substream: sets of so many channels.
fn high_rate_apart(random: &mut Random, frame: &Frame, counts: &[usize]) -> Vec<u8> {
    let first = random.chance(50).then(|| random.below(28));
    let mut last = None;
    let mut sets = Vec::new();
    for &count in counts {
        let mut end = None;
        sets.push(small(1 << 12, || {
            let set = HighSet::new(random, frame, count, first, last);
            end = set.codings.last().map(|coding| coding.end);
            let mut bits = sealed(0, |bits, size| {
                bits.put(size, 7);
                set.put_codings(bits);
            });
            bits.bytes.extend(&set.data.bytes);
            bits.bytes
        }));
        last = end;
    }
    let mut bits = sealed(4, |bits, size| {
        bits.put(0x1d95_f262, 32);
        bits.put(size, 6);
        bits.put(if first.is_some() { 7 } else { 8 }, 4);
        bits.put(1, 1);
        bits.put(sets.len() as u32 - 1, 2);
        sets.iter().for_each(|set| bits.put(set.len() as u32 - 1, 12));
        counts.iter().for_each(|&count| bits.put(count as u32 - 1, 3));
    });
    sets.iter().for_each(|set| bits.bytes.extend(set));
    bits.bytes
}

/// What a substream says about its sound.
pub(super) struct Sound {
    /// At 48 kHz.
    pub(super) samples: u32,
    pub(super) rate_code: u32,
    /// Channels, and their speakers after table 7-10.
    pub(super) channels: u32,
    pub(super) speakers: u32,
    pub(super) bits: u32,
}

/// The substream with these parts, each with its bit in the mask.
pub(super) fn substream(sound: &Sound, parts: &[(u32, Vec<u8>)]) -> Vec<u8> {
    let size: usize = parts.iter().map(|(_, part)| part.len()).sum();
    let descriptor = |bits: &mut Bits, own_size: u32| {
        bits.put(own_size, 9);
        // Its number, and no text about it.
        bits.put(0, 3 + 3);
        bits.put(sound.bits - 1, 5);
        bits.put(sound.rate_code, 4);
        bits.put(sound.channels - 1, 8);
        // Each channel is for one speaker, with no stereo or 5.1 mixed in.
        bits.put(1, 1);
        bits.put(0, u32::from(sound.channels > 2) + u32::from(sound.channels > 6));
        bits.put(1, 1);
        bits.put(3, 2);
        bits.put(sound.speakers, 16);
        bits.put(0, 3);
        // No gains.
        bits.put(0, 2);
        bits.put(0, 2);
        bits.put(parts.iter().map(|(bit, _)| bit).sum(), 12);
        for (bit, part) in parts {
            bits.put(part.len() as u32 - 1, match bit { 0x80 => 12, 0x200 => 16, _ => 14 });
            if *bit == 0x200 {
                // It starts with a frame, which nothing waits for. The last
                // three bits are the number of the stream.
                bits.put(1, 1);
                bits.put(0, 4 + 5 + 1 + 16 + 3);
            }
        }
        bits.align(1);
    };
    let mut trial = Bits::default();
    descriptor(&mut trial, 0);
    let own_size = trial.bytes.len() as u32;
    let put = |bits: &mut Bits, header: u32| {
        bits.put(0x6458_2025, 32);
        bits.put(0, 8 + 2 + 1);
        bits.put(header - 1, 8);
        bits.put(header + size as u32 - 1, 16);
        bits.put(1, 1);
        // Samples at 48 kHz, no time, one presentation of one asset, and
        // nothing about mixing.
        bits.put(2, 2);
        bits.put(sound.samples / 512 - 1, 3);
        bits.put(0, 1 + 3 + 3);
        bits.put(1, 1);
        bits.put(1, 8);
        bits.put(0, 1);
        bits.put(size as u32 - 1, 16);
        descriptor(bits, own_size - 1);
        bits.align(1);
        while bits.bytes.len() % 4 != 2 {
            bits.put(0, 8);
        }
    };
    let mut trial = Bits::default();
    put(&mut trial, 1);
    let mut bits = Bits::default();
    put(&mut bits, trial.bytes.len() as u32 + 2);
    seal(&mut bits, 5);
    parts.iter().for_each(|(_, part)| bits.bytes.extend(part));
    bits.bytes
}

/// What comes on top of the core.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    BackCentre,
    MoreChannels,
    HighRate,
    /// Differences, which are in the substream.
    Residual,
    /// Differences for the core, two more channels, and maybe twice the rate for
    /// all seven, in the substream too.
    Everything { is_high: bool },
}

/// One that has at most `most` bytes, as its field for the size asks for.
fn small(most: usize, mut make: impl FnMut() -> Vec<u8>) -> Vec<u8> {
    std::iter::repeat_with(&mut make).find(|made| made.len() <= most).unwrap()
}

/// The speakers of a core with the arrangement 9 and low frequencies.
const CORE_MASK: u32 = 0x3f;
/// The pair behind the listener.
const BACK_MASK: u32 = 3 << 7;

/// `count` frames of 5.1 channels with something on top of them.
pub(super) fn stream(seed: u64, kind: Kind, count: usize) -> Vec<u8> {
    let random = &mut Random::new(seed);
    // All frames are as long: ffmpeg forgets what was before one that is
    // longer than those before it.
    let shape = SHAPES[random.index(7)];
    let mut out = Vec::new();
    for _ in 0..count {
        let mut frame = random_frame(random, 9, 2, Some(shape));
        if !matches!(kind, Kind::HighRate | Kind::Residual) {
            // With more channels ffmpeg leaves the pairs as they are.
            frame.front_is_sum_difference = false;
            frame.surround_is_sum_difference = false;
        }
        let samples = 256 * (shape.0 * shape.1) as u32;
        let core: Vec<Known> = (0..5)
            .map(|channel| {
                let data = frame.subframes.iter().map(|subframe| &subframe.channels[channel]);
                (&frame.codings[channel], data.collect())
            })
            .collect();
        let bytes = match kind {
            Kind::BackCentre | Kind::HighRate => {
                // 24 bits, with the new channel in those beside it or not.
                let resolution = 5 + random.below(2);
                let code = if kind == Kind::BackCentre { 0 } else { 2 };
                let more = small(if code == 0 { 1 << 10 } else { 1 << 12 }, || match code {
                    0 => back_centre(random, &frame),
                    _ => high_rate(random, &frame),
                });
                Frame { extension: Some(code), resolution, ..frame.clone() }.write_with(&more)
            }
            Kind::MoreChannels => {
                let more = more_channels(random, &frame, CORE_MASK, &[BACK_MASK]);
                Frame { extension: Some(6), ..frame.clone() }.write_with(&more)
            }
            Kind::Residual => {
                let sound = Sound { samples, rate_code: 12, channels: 6, speakers: 0x0f, bits: 24 };
                let part = residual(random, &frame, &core);
                [frame.write(), substream(&sound, &[(0x20, part)])].concat()
            }
            Kind::Everything { is_high } => {
                let mut parts = vec![(0x20, residual(random, &frame, &core))];
                parts.push((0x40, more_channels(random, &frame, CORE_MASK, &[BACK_MASK])));
                if is_high {
                    let high = small(1 << 12, || high_rate_apart(random, &frame, &[5, 2]));
                    parts.push((0x80, high));
                }
                let rate_code = if is_high { 13 } else { 12 };
                let sound = Sound { samples, rate_code, channels: 8, speakers: 0x4f, bits: 24 };
                [frame.write(), substream(&sound, &parts)].concat()
            }
        };
        out.extend(bytes);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::random::hash;
    use super::super::{DtsDecoder, PacketInfo, PacketReader};
    use super::*;
    use crate::codec::ac3::AudioBlock;

    /// The hashes are of what ffmpeg 8.1 makes of the same streams with `-flags
    /// +bitexact`.
    #[test]
    fn extensions_give_what_other_decoders_give() {
        use Kind::*;
        #[rustfmt::skip]
        let expected = [
            (BackCentre, [0x4eac_c327_fc26_e883, 0xd769_216f_2440_7d8f, 0xdce3_a80a_3657_806c]),
            (MoreChannels, [0x429a_1213_a188_d278, 0x5b6c_dbcc_b6e7_9e85, 0x6f0a_7750_34d3_c108]),
            (Residual, [0x85ac_7258_90b3_4a3d, 0x06af_ead5_f127_a875, 0xb2d6_9e66_43f6_3c7d]),
            (Everything { is_high: false }, [0x3927_bedb_0701_22f7, 0xcf76_d256_393d_6c5b, 0xc8ee_4776_a995_ab08]),
        ];
        for (kind, hashes) in expected {
            for (seed, expected) in [1, 3, 7].into_iter().zip(hashes) {
                assert_eq!(hash(&stream(seed, kind, 6), 0), expected, "{kind:?} {seed}");
            }
        }
    }

    /// Checks one in 61 samples of a stream, interleaved, against ffmpeg's. That
    /// calculates in floats for twice the rate, so the last bits differ.
    fn check(stream: &[u8], expected: &[u8], channels: usize) {
        let mut decoder = DtsDecoder::new();
        let mut all = Vec::new();
        for packet in PacketReader::new(stream) {
            let info = PacketInfo::read(packet).unwrap();
            let AudioBlock { speakers, planes, sample_rate } = decoder.decode(packet).unwrap();
            assert_eq!((speakers.len(), sample_rate), (channels, 96_000));
            assert_eq!((info.speakers, info.sample_rate), (speakers, 96_000));
            assert_eq!(info.samples as usize, planes[0].len());
            for i in 0..planes[0].len() {
                all.extend(planes.iter().map(|plane| plane[i]));
            }
        }
        assert_eq!(decoder.damaged_frames(), 0);
        let expected = expected.as_chunks::<4>().0;
        assert_eq!(all.len().div_ceil(61), expected.len());
        for (index, (ours, theirs)) in all.iter().step_by(61).zip(expected).enumerate() {
            let theirs = f32::from_le_bytes(*theirs);
            assert!((ours - theirs).abs() < 2e-6, "{index}: {ours}, not {theirs}");
        }
    }

    #[test]
    fn twice_the_rate_sounds_as_in_other_decoders() {
        let inside = stream(3, Kind::HighRate, 3);
        check(&inside, include_bytes!("../../../tests/fixtures/dts-made-x96.f32-every61"), 6);

        // This one is a file, for the tests of containers.
        let everything = stream(5, Kind::Everything { is_high: true }, 2);
        let file = include_bytes!("../../../tests/fixtures/dts-made-7.1-96k.dts");
        assert!(everything == file, "the file is another stream");
        let expected = include_bytes!("../../../tests/fixtures/dts-made-7.1-96k.f32-every61");
        check(file, expected, 8);
    }

    /// Without an extension there is the core, in a frame of the same speakers.
    #[test]
    fn a_damaged_extension_costs_no_more_than_that() {
        for kind in [Kind::BackCentre, Kind::MoreChannels, Kind::Everything { is_high: true }] {
            let mut stream = stream(3, kind, 4);
            let mut decoder = DtsDecoder::new();
            let good: Vec<AudioBlock> =
                PacketReader::new(&stream).map(|packet| decoder.decode(packet).unwrap()).collect();
            let packets: Vec<usize> = PacketReader::new(&stream).map(<[u8]>::len).collect();
            // The end of the third packet, with a check word or a checksum.
            let end: usize = packets[..3].iter().sum();
            let middle = end - packets[2] / 6;
            stream[middle..middle + 40].fill(0xa5);
            let mut decoder = DtsDecoder::new();
            let blocks: Vec<AudioBlock> =
                PacketReader::new(&stream).map(|packet| decoder.decode(packet).unwrap()).collect();
            assert!(decoder.damaged_frames() > 0, "{kind:?}");
            assert_eq!(blocks.len(), 4);
            assert!(blocks[..2] == good[..2]);
            for (block, good) in blocks.iter().zip(&good) {
                assert_eq!(block.speakers, good.speakers);
                assert_eq!(block.sample_rate, good.sample_rate);
                assert!(block.planes.iter().all(|plane| plane.len() == good.planes[0].len()));
            }
        }
    }
}
