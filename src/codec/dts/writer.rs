//! Writes frames for tests: whatever a test wants to have in them, whether or
//! not it makes sense as sound.

use super::books::*;
use super::header::SYNC_WORD;

/// Bits, most significant first.
#[derive(Clone, Default)]
pub(super) struct Bits {
    pub(super) bytes: Vec<u8>,
    /// How many bits of the last byte are free.
    free: u32,
}

impl Bits {
    pub(super) fn put(&mut self, value: u32, count: u32) {
        assert!(count == 32 || value >> count == 0, "{value} does not fit in {count} bits");
        for bit in (0..count).rev() {
            if self.free == 0 {
                self.bytes.push(0);
                self.free = 8;
            }
            self.free -= 1;
            let last = self.bytes.len() - 1;
            self.bytes[last] |= ((value >> bit & 1) as u8) << self.free;
        }
    }

    /// The lowest bits of a signed number.
    pub(super) fn put_signed(&mut self, value: i32, count: u32) {
        let half = 1i64 << (count - 1);
        assert!((-half..half).contains(&i64::from(value)), "{value} does not fit in {count} bits");
        self.put((value as u32) << (32 - count) >> (32 - count), count);
    }

    /// Zeros up to the next multiple of so many bytes.
    pub(super) fn align(&mut self, bytes: usize) {
        self.free = 0;
        self.bytes.resize(self.bytes.len().next_multiple_of(bytes), 0);
    }

    /// All the bits of `other`, which ends with a whole byte.
    pub(super) fn append(&mut self, other: &Bits) {
        other.bytes.iter().for_each(|&byte| self.put(byte.into(), 8));
    }

    fn word(&mut self, (length, code): Word) {
        self.put(u32::from(code), u32::from(length));
    }

    /// A signed number, by a code for them.
    pub(super) fn level(&mut self, words: &[Word], number: i32) {
        let index = 2 * number.unsigned_abs() as usize - usize::from(number > 0);
        self.word(words[index]);
    }
}

/// How a channel is coded. All numbers are as they are written.
#[derive(Clone)]
pub(super) struct ChannelCoding {
    pub(super) bands: usize,
    pub(super) first_shape: usize,
    pub(super) joint: u32,
    pub(super) transient_book: usize,
    pub(super) scale_book: usize,
    pub(super) allocation_book: usize,
    pub(super) select: [usize; 10],
    pub(super) adjust: [u32; 10],
}

impl Default for ChannelCoding {
    /// No Huffman codes, and no shapes.
    fn default() -> Self {
        ChannelCoding {
            bands: 32,
            first_shape: 32,
            joint: 0,
            transient_book: 0,
            scale_book: 6,
            allocation_book: 6,
            select: [1, 3, 3, 3, 3, 7, 7, 7, 7, 7],
            adjust: [0; 10],
        }
    }
}

/// What a channel has in one subframe.
#[derive(Clone)]
pub(super) struct ChannelData {
    pub(super) predictor: [Option<u32>; 32],
    pub(super) allocation: [usize; 32],
    pub(super) transient: [usize; 32],
    /// Places in the table of scale factors.
    pub(super) scales: [[i32; 2]; 32],
    pub(super) joint_book: usize,
    pub(super) joint_scales: [i32; 32],
    pub(super) shape: [u32; 32],
    /// By band, then by time.
    pub(super) numbers: Vec<[i32; 32]>,
}

impl Default for ChannelData {
    fn default() -> Self {
        ChannelData {
            predictor: [None; 32],
            allocation: [0; 32],
            transient: [0; 32],
            scales: [[0; 2]; 32],
            joint_book: 5,
            joint_scales: [0; 32],
            shape: [0; 32],
            numbers: vec![[0; 32]; 32],
        }
    }
}

#[derive(Clone, Default)]
pub(super) struct Subframe {
    /// Of eight samples of each band.
    pub(super) blocks: usize,
    pub(super) range: Option<i32>,
    pub(super) channels: Vec<ChannelData>,
    pub(super) low: Vec<i32>,
    pub(super) low_scale: u32,
}

/// A frame of the core.
#[derive(Clone)]
pub(super) struct Frame {
    pub(super) is_normal: bool,
    pub(super) arrangement: u32,
    pub(super) sample_rate_code: u32,
    pub(super) rate_code: u32,
    /// The kind and whether there is one.
    pub(super) extension: Option<u32>,
    pub(super) checks_each_block: bool,
    pub(super) lfe: u32,
    pub(super) keeps_history: bool,
    pub(super) has_checksums: bool,
    pub(super) is_exact_filter: bool,
    pub(super) version: u32,
    pub(super) resolution: u32,
    pub(super) front_is_sum_difference: bool,
    pub(super) surround_is_sum_difference: bool,
    pub(super) dialogue: u32,
    pub(super) codings: Vec<ChannelCoding>,
    pub(super) subframes: Vec<Subframe>,
    /// Bytes that the frame has at least.
    pub(super) length: usize,
}

impl Default for Frame {
    fn default() -> Self {
        Frame {
            is_normal: true,
            arrangement: 0,
            sample_rate_code: 13,
            rate_code: 24,
            extension: None,
            checks_each_block: false,
            lfe: 0,
            keeps_history: true,
            has_checksums: false,
            is_exact_filter: true,
            version: 7,
            resolution: 6,
            front_is_sum_difference: false,
            surround_is_sum_difference: false,
            dialogue: 0,
            codings: Vec::new(),
            subframes: Vec::new(),
            length: 96,
        }
    }
}

const TRANSIENTS: [&[Word]; 4] = [&A4, &B4, &C4, &D4];
const ALLOCATIONS: [&[Word]; 5] = [&A12, &B12, &C12, &D12, &E12];
const SCALES: [&[Word]; 5] = [&SA129, &SB129, &SC129, &SD129, &SE129];
pub(super) const SAMPLES: [&[&[Word]]; 10] = [
    &[&A3],
    &[&A5, &B5, &C5],
    &[&A7, &B7, &C7],
    &[&A9, &B9, &C9],
    &[&A13, &B13, &C13],
    &[&A17, &B17, &C17, &D17, &E17, &F17, &G17],
    &[&A25, &B25, &C25, &D25, &E25, &F25, &G25],
    &[&A33, &B33, &C33, &D33, &E33, &F33, &G33],
    &[&A65, &B65, &C65, &D65, &E65, &F65, &G65],
    &[&A129, &B129, &C129, &D129, &E129, &F129, &G129],
];
/// Levels and bits of a block of four.
const BLOCKS: [(i32, u32); 7] = [(3, 7), (5, 10), (7, 12), (9, 13), (13, 15), (17, 17), (25, 19)];

/// Eight numbers without a Huffman code.
pub(super) fn put_block(bits: &mut Bits, allocation: usize, numbers: &[i32]) {
    match BLOCKS.get(allocation - 1) {
        Some(&(levels, count)) => {
            for four in numbers.chunks(4) {
                let code = four.iter().rev().fold(0, |code, number| {
                    assert!(number.abs() <= levels / 2);
                    code * levels + number + levels / 2
                });
                bits.put(code as u32, count);
            }
        }
        None => numbers.iter().for_each(|&n| bits.put_signed(n, allocation as u32 - 3)),
    }
}

/// The header of a group of channels, from the number of bands on.
pub(super) fn put_codings(bits: &mut Bits, codings: &[ChannelCoding]) {
    codings.iter().for_each(|c| bits.put(c.bands as u32 - 2, 5));
    codings.iter().for_each(|c| bits.put(c.first_shape as u32 - 1, 5));
    codings.iter().for_each(|c| bits.put(c.joint, 3));
    codings.iter().for_each(|c| bits.put(c.transient_book as u32, 2));
    codings.iter().for_each(|c| bits.put(c.scale_book as u32, 3));
    codings.iter().for_each(|c| bits.put(c.allocation_book as u32, 3));
    for (n, books) in SAMPLES.iter().enumerate() {
        let width = (books.len() as u32 + 1).ilog2();
        codings.iter().for_each(|c| bits.put(c.select[n] as u32, width));
    }
    for (n, books) in SAMPLES.iter().enumerate() {
        let coded = codings.iter().filter(|c| c.select[n] < books.len());
        coded.for_each(|c| bits.put(c.adjust[n], 2));
    }
}

/// Places in the table of scale factors, as `book` has them.
pub(super) struct ScaleWriter {
    pub(super) book: usize,
    pub(super) last: i32,
}

impl ScaleWriter {
    pub(super) fn put(&mut self, bits: &mut Bits, scale: i32) {
        match SCALES.get(self.book) {
            Some(words) => bits.level(words, scale - self.last),
            None => bits.put(scale as u32, self.book as u32 + 1),
        }
        self.last = scale;
    }
}

/// The part of a subframe before the gain for the dynamic range. The `sources`
/// say how many bands each channel has that others can share bands with.
pub(super) fn put_side(
    bits: &mut Bits,
    codings: &[ChannelCoding],
    channels: &[ChannelData],
    blocks: usize,
    sources: &[usize],
) {
    let both = || codings.iter().zip(channels);
    for (coding, data) in both() {
        data.predictor[..coding.bands].iter().for_each(|p| bits.put(p.is_some().into(), 1));
    }
    for (coding, data) in both() {
        data.predictor[..coding.bands].iter().flatten().for_each(|&p| bits.put(p, 12));
    }
    for (coding, data) in both() {
        for &allocation in &data.allocation[..coding.first_shape] {
            match ALLOCATIONS.get(coding.allocation_book) {
                Some(words) => bits.word(words[allocation - 1]),
                None => bits.put(allocation as u32, coding.allocation_book as u32 - 1),
            }
        }
    }
    let coded = |coding: &ChannelCoding, data: &ChannelData| {
        let allocation = data.allocation;
        (0..coding.first_shape).filter(move |&band| allocation[band] > 0)
    };
    if blocks > 1 {
        for (coding, data) in both() {
            for band in coded(coding, data) {
                bits.word(TRANSIENTS[coding.transient_book][data.transient[band]]);
            }
        }
    }
    for (coding, data) in both() {
        let mut scales = ScaleWriter { book: coding.scale_book, last: 0 };
        for band in coded(coding, data) {
            scales.put(bits, data.scales[band][0]);
            if data.transient[band] > 0 {
                scales.put(bits, data.scales[band][1]);
            }
        }
        for band in coding.first_shape..coding.bands {
            scales.put(bits, data.scales[band][0]);
        }
    }
    let joint = || both().filter(|(coding, _)| coding.joint > 0);
    joint().for_each(|(_, data)| bits.put(data.joint_book as u32, 3));
    for (coding, data) in joint() {
        for band in coding.bands..sources[coding.joint as usize - 1] {
            // Without the difference to the one before.
            let mut scales = ScaleWriter { book: data.joint_book, last: 0 };
            scales.put(bits, data.joint_scales[band] - 64);
        }
    }
}

pub(super) fn put_shapes(bits: &mut Bits, codings: &[ChannelCoding], channels: &[ChannelData]) {
    for (coding, data) in codings.iter().zip(channels) {
        for band in coding.first_shape..coding.bands {
            bits.put(data.shape[band], 10);
        }
    }
}

pub(super) fn put_samples(
    bits: &mut Bits,
    codings: &[ChannelCoding],
    channels: &[ChannelData],
    blocks: usize,
    checks_each_block: bool,
) {
    for block in 0..blocks {
        for (coding, data) in codings.iter().zip(channels) {
            for band in 0..coding.first_shape {
                let numbers = &data.numbers[band][8 * block..][..8];
                let allocation = data.allocation[band];
                if allocation == 0 {
                    continue;
                }
                let books = SAMPLES.get(allocation - 1);
                match books.and_then(|books| books.get(coding.select[allocation - 1])) {
                    Some(words) => numbers.iter().for_each(|&n| bits.level(words, n)),
                    None => put_block(bits, allocation, numbers),
                }
            }
        }
        if checks_each_block || block + 1 == blocks {
            bits.put(0xffff, 16);
        }
    }
}

impl Frame {
    /// A frame of `subframes` times 32 samples in each band.
    pub(super) fn new(arrangement: u32, codings: Vec<ChannelCoding>, subframes: usize) -> Frame {
        let channels = vec![ChannelData::default(); codings.len()];
        let subframe = Subframe { blocks: 4, channels, ..Subframe::default() };
        Frame { arrangement, codings, subframes: vec![subframe; subframes], ..Frame::default() }
    }

    fn put_header(&self, bits: &mut Bits, length: usize) {
        let blocks: usize = self.subframes.iter().map(|s| s.blocks).sum();
        bits.put(SYNC_WORD, 32);
        bits.put(self.is_normal.into(), 1);
        bits.put(31, 5);
        bits.put(self.has_checksums.into(), 1);
        bits.put(8 * blocks as u32 - 1, 7);
        bits.put(length as u32 - 1, 14);
        bits.put(self.arrangement, 6);
        bits.put(self.sample_rate_code, 4);
        bits.put(self.rate_code, 5);
        bits.put(0, 1);
        bits.put(self.subframes[0].range.is_some().into(), 1);
        bits.put(0, 3);
        bits.put(self.extension.unwrap_or(0), 3);
        bits.put(self.extension.is_some().into(), 1);
        bits.put(self.checks_each_block.into(), 1);
        bits.put(self.lfe, 2);
        bits.put(self.keeps_history.into(), 1);
        if self.has_checksums {
            bits.put(0, 16);
        }
        bits.put(self.is_exact_filter.into(), 1);
        bits.put(self.version, 4);
        bits.put(0, 2);
        bits.put(self.resolution, 3);
        bits.put(self.front_is_sum_difference.into(), 1);
        bits.put(self.surround_is_sum_difference.into(), 1);
        bits.put(self.dialogue, 4);
    }

    /// The frame with `more` behind it, which is one of its extensions.
    pub(super) fn write_with(&self, more: &[u8]) -> Vec<u8> {
        let mut bits = Bits::default();
        self.put_header(&mut bits, 1);
        bits.put(self.subframes.len() as u32 - 1, 4);
        bits.put(self.codings.len() as u32 - 1, 3);
        put_codings(&mut bits, &self.codings);
        if self.has_checksums {
            bits.put(0, 16);
        }
        for subframe in &self.subframes {
            bits.put(subframe.blocks as u32 - 1, 2);
            bits.put(0, 3);
            let sources: Vec<usize> = self.codings.iter().map(|coding| coding.bands).collect();
            put_side(&mut bits, &self.codings, &subframe.channels, subframe.blocks, &sources);
            if let Some(range) = subframe.range {
                bits.put_signed(range, 8);
            }
            if self.has_checksums {
                bits.put(0, 16);
            }
            put_shapes(&mut bits, &self.codings, &subframe.channels);
            if self.lfe > 0 {
                assert_eq!(subframe.low.len(), 2 * self.lfe as usize * subframe.blocks);
                subframe.low.iter().for_each(|&sample| bits.put_signed(sample, 8));
                bits.put(subframe.low_scale, 8);
            }
            let checks = self.checks_each_block;
            put_samples(&mut bits, &self.codings, &subframe.channels, subframe.blocks, checks);
        }
        bits.align(4);
        let least = self.length.next_multiple_of(4).saturating_sub(more.len());
        bits.bytes.resize(bits.bytes.len().max(least), 0);
        bits.bytes.extend_from_slice(more);
        // The header once more, now that the length is known.
        let mut header = Bits::default();
        self.put_header(&mut header, bits.bytes.len());
        bits.bytes[..12].copy_from_slice(&header.bytes[..12]);
        bits.bytes
    }

    pub(super) fn write(&self) -> Vec<u8> {
        self.write_with(&[])
    }
}
