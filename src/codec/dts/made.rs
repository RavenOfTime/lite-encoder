//! Writes lossless streams for tests, with all that their frames can have, by
//! chance. The core below them is noise, and what they add to it as well.

use super::bits::crc16;
use super::extended::{seal, sealed, substream, Sound};
use super::random::{random_frame, Random, SHAPES};
use super::writer::Bits;

/// What to write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Plan {
    /// 48, 96 or 192.
    pub(super) kilohertz: u32,
    pub(super) bits: u32,
    /// Sets of channels, of three that there can be: 5.1, a channel behind the
    /// listener, and the two next to it.
    pub(super) sets: usize,
    pub(super) has_core: bool,
    /// The most bits that the numbers have, or 0 if there is nothing but the
    /// core.
    pub(super) level: u32,
}

/// How a band of a set is coded, as it is written.
struct Band {
    order: Option<Vec<u32>>,
    pairs: Vec<Option<u32>>,
    /// By channel, codes of the reflection coefficients.
    reflections: Vec<Vec<u32>>,
    fixed: Vec<u32>,
    low_bits: Vec<u32>,
    missing_bits: Vec<u32>,
    /// Whether a band after the first one is mixed into other sets, if the first
    /// one is.
    is_mixed: Option<bool>,
}

struct Set {
    /// Bits of the speakers.
    mask: u32,
    whole: u32,
    /// Channels before it that it is mixed into, with codes for a scale and a
    /// factor by channel.
    mixing: Vec<Vec<u32>>,
    bands: Vec<Band>,
}

impl Set {
    fn channels(&self) -> usize {
        self.mask.count_ones() as usize
    }
}

/// What a frame's header says of all sets.
struct Common {
    /// Samples of each channel and band in a segment.
    samples: usize,
    has_low_bits: bool,
    fixed_low_bits: u32,
    checksums: u32,
}

const MASK_BITS: u32 = 11;
/// Bits of the fields for sizes.
const SIZE_BITS: u32 = 20;

fn order(random: &mut Random, count: usize) -> Vec<u32> {
    let mut all: Vec<u32> = (0..count as u32).collect();
    for i in (1..count).rev() {
        all.swap(i, random.index(i + 1));
    }
    all
}

impl Band {
    fn new(random: &mut Random, channels: usize, common: &Common, plan: Plan) -> Band {
        let has_order = channels > 1 && random.chance(70);
        // A code has the sign in its lowest bit. Those near 1 make prediction
        // very loud.
        let mut reflections: Vec<Vec<u32>> = vec![Vec::new(); channels];
        for row in &mut reflections {
            if plan.level > 0 && random.chance(60) {
                let count = 1 + random.below(15);
                row.extend((0..count).map(|_| random.below(60) >> random.below(4)));
            }
        }
        let low_bits: Vec<u32> = (0..channels)
            .map(|_| match common.fixed_low_bits {
                _ if !common.has_low_bits => 0,
                0 => random.below(6),
                fixed => fixed,
            })
            .collect();
        let missing = |random: &mut Random| if common.has_low_bits { random.below(3) } else { 0 };
        Band {
            order: has_order.then(|| order(random, channels)),
            pairs: (0..channels / 2).map(|_| random.chance(60).then(|| random.below(40))).collect(),
            reflections,
            fixed: (0..channels).map(|_| if plan.level > 0 { random.below(4) } else { 0 }).collect(),
            missing_bits: low_bits
                .iter()
                .map(|&bits| if bits > 0 && common.fixed_low_bits == 0 { missing(random) } else { 0 })
                .collect(),
            low_bits,
            is_mixed: None,
        }
    }

    /// Bytes of the low bits in a segment.
    fn low_size(&self, samples: usize) -> usize {
        (self.low_bits.iter().sum::<u32>() as usize * samples).div_ceil(8)
    }

    fn put(&self, bits: &mut Bits, common: &Common, index: usize) {
        let channels = self.fixed.len();
        bits.put(self.order.is_some().into(), 1);
        if let Some(order) = &self.order {
            let width = channels.next_power_of_two().ilog2();
            order.iter().for_each(|&place| bits.put(place, width));
            for pair in &self.pairs {
                bits.put(pair.is_some().into(), 1);
                pair.iter().for_each(|&factor| bits.put(factor, 7));
            }
        }
        self.reflections.iter().for_each(|row| bits.put(row.len() as u32, 4));
        for (row, &order) in self.reflections.iter().zip(&self.fixed) {
            if row.is_empty() {
                bits.put(order, 2);
            }
        }
        self.reflections.iter().flatten().for_each(|&code| bits.put(code, 8));
        if index > 0 {
            if let Some(is_mixed) = self.is_mixed {
                bits.put(is_mixed.into(), 1);
            }
            bits.put(common.has_low_bits.into(), 1);
        }
        if common.has_low_bits {
            bits.put(self.low_size(common.samples) as u32, SIZE_BITS);
            self.low_bits.iter().for_each(|&count| bits.put(count, 4));
        }
        if index > 0 {
            bits.put(common.has_low_bits.into(), 1);
        }
        if common.has_low_bits {
            self.missing_bits.iter().for_each(|&count| bits.put(count, 4));
        }
    }
}

/// How the numbers of a channel are written.
#[derive(Clone, Copy)]
struct Coding {
    is_rice: bool,
    apart: u32,
    /// The code for the bits of the first samples, and of the others.
    codes: [u32; 2],
    /// Whether it was made for the first segment, where some samples come before
    /// the others.
    is_first: bool,
}

fn put_number(random: &mut Random, bits: &mut Bits, coding: Coding, code: u32) {
    if coding.is_rice {
        let zeros = random.below(4) * random.below(4);
        bits.put(1, zeros + 1);
        if code > 0 {
            bits.put(random.below(1 << code), code);
        }
    } else if code > 0 {
        bits.put(random.below(1 << (code + 1)), code + 1);
    }
}

/// Writes a segment of a band: how it is coded, all numbers, and the low bits.
fn put_segment(
    random: &mut Random,
    bits: &mut Bits,
    band: &Band,
    common: &Common,
    level: u32,
    last: &mut Vec<Coding>,
    segment: usize,
) {
    let channels = band.fixed.len();
    let is_first = segment == 0;
    let is_like_last = !is_first && random.chance(30);
    if !is_first {
        bits.put(is_like_last.into(), 1);
    }
    if !is_like_last {
        let is_common = random.chance(30);
        bits.put(is_common.into(), 1);
        // Prediction of a fixed order adds up all that came before, once or up to
        // three times: only small numbers stay within 24 bits then.
        let level_for = |order: u32| level.min([9, 7, 4, 1][order as usize]);
        *last = (0..if is_common { 1 } else { channels })
            .map(|channel| {
                let level = level_for(match is_common {
                    true => band.fixed.iter().copied().max().unwrap(),
                    false => band.fixed[channel],
                });
                let is_rice = level > 0 && random.chance(60);
                let has_apart = is_rice && !is_common && random.chance(30);
                Coding {
                    is_rice,
                    apart: if has_apart { 1 + random.below(level + 2) } else { 0 },
                    codes: [0; 2].map(|_| random.below(level.max(1))),
                    is_first,
                }
            })
            .collect();
        for coding in &*last {
            bits.put(coding.is_rice.into(), 1);
            if coding.is_rice && !is_common {
                bits.put((coding.apart > 0).into(), 1);
                if coding.apart > 0 {
                    bits.put(coding.apart - 1, 5);
                }
            }
        }
        for coding in &*last {
            let codes = if is_first { &coding.codes[..] } else { &coding.codes[1..] };
            codes.iter().for_each(|&code| bits.put(code, 5));
        }
    }
    let largest = band.reflections.iter().map(Vec::len).max().unwrap();
    for channel in 0..channels {
        let is_common = last.len() < channels;
        let coding = *last.get(channel).unwrap_or(&last[0]);
        let first = match coding.is_first {
            true if is_common => largest,
            true => band.reflections[channel].len(),
            false => 0,
        };
        (0..first).for_each(|_| put_number(random, bits, coding, coding.codes[0]));
        let mut is_apart = vec![false; common.samples - first];
        if coding.apart > 0 {
            let width = common.samples.ilog2();
            let count = random.below(7);
            bits.put(count, width);
            for _ in 0..count {
                let place = random.index(is_apart.len());
                is_apart[place] = true;
                bits.put(place as u32, width);
            }
        }
        for is_apart in is_apart {
            if is_apart {
                bits.put(random.below(1 << coding.apart), coding.apart);
            } else {
                put_number(random, bits, coding, coding.codes[1]);
            }
        }
    }
}

/// The history that a second band has, and checksums.
fn finish(
    random: &mut Random,
    mut bits: Bits,
    band: &Band,
    common: &Common,
    index: usize,
    segment: usize,
    level: u32,
) -> Vec<u8> {
    if index == 1 && segment == 0 {
        bits.put(31, 5);
        for _ in 0..7 * band.fixed.len() {
            let most = if level > 0 { 1 << level } else { 0 };
            bits.put_signed(random.around(most), 32);
        }
    }
    bits.align(1);
    let has = |least| common.checksums >= if index == 0 { least } else { 3 };
    let mut out = bits.bytes;
    if has(1) {
        out.extend(crc16(&out).to_be_bytes());
    }
    if common.has_low_bits {
        let mut low = Bits::default();
        for &count in band.low_bits.iter().filter(|&&count| count > 0) {
            (0..common.samples).for_each(|_| low.put(random.below(1 << count), count));
        }
        low.align(1);
        if has(2) && !low.bytes.is_empty() {
            low.bytes.extend(crc16(&low.bytes).to_be_bytes());
        }
        out.extend(low.bytes);
    }
    out
}

/// A frame of lossless sound.
pub(super) fn frame(random: &mut Random, plan: Plan, samples: usize) -> Vec<u8> {
    let bands = if plan.kilohertz > 96 { 2 } else { 1 };
    let all = samples / bands;
    // Segments have at most 512 samples, or 256 at 48 kHz.
    let most = if plan.kilohertz > 48 { 512 } else { 256 };
    let segments = all.div_ceil(most) << random.below(3);
    let has_low_bits = plan.level > 0 && plan.bits > 16 && random.chance(60);
    let common = Common {
        samples: all / segments,
        has_low_bits,
        fixed_low_bits: if has_low_bits && random.chance(30) { 1 + random.below(5) } else { 0 },
        checksums: random.below(4),
    };
    let mut sets: Vec<Set> = Vec::new();
    let mut before = 0;
    for &mask in [&[0x3f][..], &[0x3f, 0x40], &[0x06, 0x39, 0x180]][plan.sets - 1] {
        let channels = u32::count_ones(mask) as usize;
        let is_mixed = before > 0 && random.chance(70);
        let whole = match (plan.has_core && before == 0, plan.level) {
            (true, 0) => 0,
            (true, _) => random.below(1 << channels) & random.below(1 << channels),
            _ => (1 << channels) - 1,
        };
        // The first code of a row is a scale, which is never negative.
        let mut code = |place| u32::from(place == 0 || random.chance(50)) << 8 | (150 + random.below(92));
        let mut row = || (0..=channels).map(&mut code).collect();
        let mixing = (0..if is_mixed { before } else { 0 }).map(|_| row());
        let mixing = mixing.collect();
        let bands = (0..bands).map(|_| Band {
            is_mixed: is_mixed.then(|| random.chance(70)),
            ..Band::new(random, channels, &common, plan)
        });
        let bands = bands.collect();
        sets.push(Set { mask, whole, mixing, bands });
        before += channels;
    }
    let mut headers = Vec::new();
    for (index, set) in sets.iter().enumerate() {
        let bits = sealed(0, |bits, size| {
            bits.put(size, 10);
            bits.put(set.channels() as u32 - 1, 4);
            bits.put(set.whole, set.channels() as u32);
            // The numbers for the coding have five bits each.
            bits.put(plan.bits - 1, 5);
            bits.put(23, 5);
            bits.put(match plan.kilohertz { 48 => 12, 96 => 13, _ => 14 }, 4);
            bits.put(0, 4);
            bits.put((index == 0).into(), 1);
            bits.put(u32::from(!set.mixing.is_empty()) * 3, if set.mixing.is_empty() { 1 } else { 2 });
            bits.put(1, 1);
            set.mixing.iter().flatten().for_each(|&code| bits.put(code, 9));
            bits.put(1, 1);
            bits.put(set.mask, MASK_BITS);
            if plan.kilohertz > 96 {
                bits.put(0, 1);
            }
            set.bands.iter().enumerate().for_each(|(index, band)| band.put(bits, &common, index));
        });
        headers.extend(bits.bytes);
    }
    let mut table = Bits::default();
    let mut data = Vec::new();
    for band in 0..bands {
        let mut last = vec![Vec::new(); sets.len()];
        for segment in 0..segments {
            for (set, last) in sets.iter().zip(&mut last) {
                let details = &set.bands[band];
                let mut bits = Bits::default();
                put_segment(random, &mut bits, details, &common, plan.level, last, segment);
                let part = finish(random, bits, details, &common, band, segment, plan.level);
                table.put(part.len() as u32 - 1, SIZE_BITS);
                data.extend(part);
            }
        }
    }
    seal(&mut table, 0);
    let rest = headers.len() + table.bytes.len() + data.len();
    let put = |bits: &mut Bits, size: u32, length: usize| {
        bits.put(0x41a2_9547, 32);
        bits.put(0, 4);
        bits.put(size, 8);
        bits.put(23, 5);
        bits.put(length as u32 - 1, 24);
        bits.put(sets.len() as u32 - 1, 4);
        bits.put(segments.ilog2(), 4);
        bits.put(common.samples.ilog2(), 4);
        bits.put(SIZE_BITS - 1, 5);
        bits.put(common.checksums, 2);
        bits.put(common.has_low_bits.into(), 1);
        bits.put(MASK_BITS - 1, 5);
        if common.has_low_bits {
            bits.put(common.fixed_low_bits, 4);
        }
    };
    let own = sealed(4, |bits, size| put(bits, size, 1)).bytes.len();
    let length = (own + rest).next_multiple_of(4);
    let mut out = sealed(4, |bits, size| put(bits, size, length)).bytes;
    out.extend(headers);
    out.extend(table.bytes);
    out.extend(data);
    out.resize(length, 0);
    out
}

/// `count` packets of sound after a plan.
pub(super) fn stream(seed: u64, plan: Plan, count: usize) -> Vec<u8> {
    let random = &mut Random::new(seed);
    let shape = SHAPES[random.index(7)];
    let times = plan.kilohertz / 48;
    let channels = [6, 7, 8][plan.sets - 1];
    let mut out = Vec::new();
    for _ in 0..count {
        let samples = 256 * (shape.0 * shape.1) as u32;
        let samples = if plan.has_core { samples } else { samples.max(512) };
        let part = frame(random, plan, (samples * times) as usize);
        let sound = Sound {
            samples,
            rate_code: 11 + times.ilog2() + 1,
            channels,
            speakers: [0x0f, 0x1f, 0x4f][plan.sets - 1],
            bits: plan.bits,
        };
        if plan.has_core {
            let mut core = random_frame(random, 9, 2, Some(shape));
            core.front_is_sum_difference = false;
            core.surround_is_sum_difference = false;
            out.extend(core.write());
        }
        out.extend(substream(&sound, &[(0x200, part)]));
        out.resize(out.len().next_multiple_of(4), 0);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::random::hash;
    use super::super::{DtsDecoder, PacketReader};
    use super::*;
    use crate::codec::ac3::AudioBlock;
    use crate::Error;

    const fn plan(kilohertz: u32, bits: u32, sets: usize, has_core: bool) -> Plan {
        Plan { kilohertz, bits, sets, has_core, level: 6 }
    }

    /// The hashes are of what ffmpeg 8.1 makes of the same streams with `-flags
    /// +bitexact`. It gives no more than the core for the first packet.
    #[test]
    fn every_sample_is_that_of_other_decoders() {
        let expected = [
            (1, plan(48, 16, 1, true), 0x7136_77fe_4630_221d),
            (3, plan(48, 24, 1, false), 0xf408_d297_fbe4_d990),
            (7, plan(48, 24, 3, true), 0x6fed_a61c_fe94_50ad),
            (5, plan(96, 24, 2, true), 0x050e_298c_f1af_e17e),
            (1, plan(192, 24, 1, false), 0x7d7a_8a51_2fc7_978e),
            (9, plan(192, 24, 3, true), 0x35b7_54b3_45fb_569f),
        ];
        for (seed, plan, expected) in expected {
            let hash = hash(&stream(seed, plan, 5), plan.has_core.into());
            assert_eq!(hash, expected, "{seed}: {hash:#x}");
        }
    }

    /// One of these is a file, for the tests of containers.
    #[test]
    fn a_stream_stays_as_it_is() {
        let file = include_bytes!("../../../tests/fixtures/dts-made-lossless.dts");
        assert!(stream(7, plan(48, 24, 3, true), 3) == file, "the file is another stream");
    }

    fn decode(stream: &[u8]) -> (Vec<Result<AudioBlock, Error>>, u64) {
        let mut decoder = DtsDecoder::new();
        let blocks = PacketReader::new(stream).map(|packet| decoder.decode(packet)).collect();
        (blocks, decoder.damaged_frames())
    }

    /// Where the lossless parts of a stream start.
    fn starts(stream: &[u8]) -> Vec<usize> {
        let starts_here = |&start: &usize| stream[start..].starts_with(&[0x41, 0xa2, 0x95, 0x47]);
        (0..stream.len()).step_by(4).filter(starts_here).collect()
    }

    #[test]
    fn the_core_takes_the_place_of_a_damaged_frame() {
        for (kilohertz, sets) in [(48, 2), (96, 1), (192, 3)] {
            let stream = stream(3, plan(kilohertz, 24, sets, true), 5);
            let (whole, damaged) = decode(&stream);
            assert_eq!(damaged, 0);
            let mut broken = stream.clone();
            broken[starts(&stream)[2] + 7] ^= 1;
            let (blocks, damaged) = decode(&broken);
            assert_eq!((blocks.len(), damaged), (5, 1));
            for (index, (whole, block)) in whole.iter().zip(&blocks).enumerate() {
                let (whole, block) = (whole.as_ref().unwrap(), block.as_ref().unwrap());
                assert_eq!((&block.speakers, block.sample_rate), (&whole.speakers, whole.sample_rate));
                assert_eq!(block.planes[0].len(), whole.planes[0].len());
                assert_eq!(block.planes == whole.planes, index != 2, "{kilohertz} {index}");
                assert!(block.planes[0].iter().any(|&sample| sample != 0.0));
            }
        }
    }

    #[test]
    fn a_damaged_frame_without_a_core_is_an_error() {
        let stream = stream(3, plan(48, 24, 1, false), 5);
        let (whole, _) = decode(&stream);
        let mut broken = stream.clone();
        broken[starts(&stream)[2] + 7] ^= 1;
        let (blocks, damaged) = decode(&broken);
        assert_eq!(damaged, 1);
        for (index, (whole, block)) in whole.iter().zip(&blocks).enumerate() {
            match block {
                Ok(block) => assert!(block.planes == whole.as_ref().unwrap().planes, "{index}"),
                Err(_) => assert_eq!(index, 2),
            }
        }
    }
}
