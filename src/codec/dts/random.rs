//! Streams for tests with all that a core can have, by chance. They are noise,
//! but each decoder has to make the same noise of them.

use super::{DtsDecoder, PacketReader};
use super::writer::{ChannelCoding, Frame};

/// Numbers without any pattern.
pub(super) struct Random(u64);

impl Random {
    pub(super) fn new(seed: u64) -> Self {
        let mut random = Random(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
        (0..10).for_each(|_| random.0 = random.0.rotate_left(random.below(2)));
        random
    }

    pub(super) fn below(&mut self, end: u32) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (((self.0 >> 32) * u64::from(end)) >> 32) as u32
    }

    pub(super) fn index(&mut self, end: usize) -> usize {
        self.below(end as u32) as usize
    }

    pub(super) fn chance(&mut self, percent: u32) -> bool {
        self.below(100) < percent
    }

    /// Anything from `-most` to `most`.
    pub(super) fn around(&mut self, most: i32) -> i32 {
        self.below(2 * most as u32 + 1) as i32 - most
    }
}

/// The largest number for each bit allocation, up to 10.
const LARGEST: [i32; 11] = [0, 1, 2, 3, 4, 6, 8, 12, 16, 32, 64];

/// The largest number that a bit allocation can have in any of its codes.
pub(super) fn largest(allocation: usize) -> i32 {
    match LARGEST.get(allocation) {
        Some(&largest) if allocation <= 7 => largest,
        _ => (1 << (allocation - 4)) - 1,
    }
}

/// Channels by arrangement.
const CHANNELS: [usize; 10] = [1, 2, 2, 2, 2, 3, 3, 4, 4, 5];

/// How channels are coded. With `is_whole`, all have the same bands and
/// nothing shares any.
pub(super) fn coding(random: &mut Random, channel: usize) -> ChannelCoding {
    ChannelCoding {
        bands: 2 + random.index(31),
        first_shape: 1 + random.index(32),
        joint: if channel > 0 && random.chance(40) { 1 + random.below(channel as u32) } else { 0 },
        transient_book: random.index(4),
        scale_book: random.index(7),
        allocation_book: random.index(7),
        select: std::array::from_fn(|n| random.index([2, 4, 4, 4, 4, 8, 8, 8, 8, 8][n])),
        adjust: std::array::from_fn(|_| random.below(4)),
    }
}

/// Fills the subframes of a frame, whose settings are there already.
pub(super) fn fill(random: &mut Random, frame: &mut Frame, blocks: usize) {
    let is_ranged = random.chance(50);
    for subframe in &mut frame.subframes {
        subframe.blocks = blocks;
        subframe.range = is_ranged.then(|| random.around(127));
        let count = 2 * frame.lfe as usize * blocks;
        subframe.low = (0..count).map(|_| random.around(127)).collect();
        subframe.low_scale = random.below(90);
        for (coding, data) in frame.codings.iter().zip(&mut subframe.channels) {
            let scales = if coding.scale_book == 6 { 90 } else { 45 };
            data.joint_book = random.index(7);
            for band in 0..32 {
                let allocation = match coding.allocation_book {
                    // Books of codes for 1 to 12.
                    0..=4 => 1 + random.index(12),
                    5 => random.index(16),
                    _ => random.index(27),
                };
                data.allocation[band] = allocation;
                if blocks > 1 && random.chance(30) {
                    data.transient[band] = 1 + random.index(blocks - 1);
                }
                data.scales[band] = [0; 2].map(|_: i32| random.below(scales) as i32);
                data.joint_scales[band] =
                    if data.joint_book < 5 { random.below(100) } else { 64 + random.below(60) } as i32;
                data.shape[band] = random.below(1024);
                data.predictor[band] = random.chance(25).then(|| random.below(4096));
                let is_linear = allocation > 10
                    || allocation > 7 && coding.select[allocation - 1] == 7;
                let most = match LARGEST.get(allocation) {
                    Some(&largest) if !is_linear => largest,
                    _ => (1 << (allocation - 4)) - 1,
                };
                data.numbers[band].fill_with(|| random.around(most));
            }
        }
    }
}

/// Subframes of a frame, and blocks in each.
pub(super) const SHAPES: [(usize, usize); 7] =
    [(1, 2), (1, 4), (2, 1), (2, 2), (2, 4), (4, 1), (4, 2)];

/// A frame of any shape, or this one.
pub(super) fn random_frame(
    random: &mut Random,
    arrangement: u32,
    lfe: u32,
    shape: Option<(usize, usize)>,
) -> Frame {
    let count = CHANNELS[arrangement as usize];
    let codings = (0..count).map(|channel| coding(random, channel)).collect();
    let (subframes, blocks) = shape.unwrap_or_else(|| SHAPES[random.index(7)]);
    let mut frame = Frame::new(arrangement, codings, subframes);
    frame.lfe = lfe;
    frame.checks_each_block = random.chance(50);
    frame.has_checksums = random.chance(30);
    frame.keeps_history = random.chance(70);
    frame.is_exact_filter = random.chance(50);
    frame.rate_code = if random.chance(30) { 31 } else { 24 };
    frame.front_is_sum_difference = random.chance(30);
    frame.surround_is_sum_difference = random.chance(30);
    fill(random, &mut frame, blocks);
    frame
}

/// `count` frames. The channel for low frequencies is there if `lfe` is 1 or
/// 2, which is how its rate is written.
pub(super) fn stream(seed: u64, arrangement: u32, lfe: u32, count: usize) -> Vec<u8> {
    let random = &mut Random::new(seed);
    // The first frame is as long as any, and silent: ffmpeg forgets what was
    // before a frame that is longer than all before it.
    let codings = vec![ChannelCoding::default(); CHANNELS[arrangement as usize]];
    let mut first = Frame::new(arrangement, codings, 2);
    first.lfe = lfe;
    first.subframes.iter_mut().for_each(|subframe| subframe.low = vec![0; 8 * lfe as usize]);
    let mut out = first.write();
    for _ in 0..count {
        out.extend(random_frame(random, arrangement, lfe, None).write());
    }
    out
}

/// FNV-1a over all samples as whole numbers of 32 bits, little-endian and
/// one speaker after the other. Those of the first `skipped` packets do not count.
pub(super) fn hash(stream: &[u8], skipped: usize) -> u64 {
    let mut decoder = DtsDecoder::new();
    decoder.set_exact(true);
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for (index, packet) in PacketReader::new(stream).enumerate() {
        let block = decoder.decode(packet).unwrap();
        if index < skipped {
            continue;
        }
        for i in 0..block.planes[0].len() {
            for plane in &block.planes {
                for byte in ((plane[i] * 8_388_608.0) as i32).to_le_bytes() {
                    hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
                }
            }
        }
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::{hash, stream};

    /// Arrangement, low frequencies, and the hash of ffmpeg 8.1, which has decoded the same
    /// streams with `-flags +bitexact`.
    #[test]
    fn every_tool_gives_what_other_decoders_give() {
        for (arrangement, lfe, expected) in EXPECTED {
            assert_eq!(hash(&stream(1, arrangement, lfe, 8), 0), expected, "{arrangement} {lfe}");
        }
    }

    const EXPECTED: [(u32, u32, u64); 20] = [
        (0, 0, 0x9167_7ecd_b8ca_ab77),
        (1, 0, 0x8ffc_6794_7bba_a89b),
        (2, 0, 0x8ffc_6794_7bba_a89b),
        (3, 0, 0x3e3c_69a5_b07e_ed8a),
        (4, 0, 0x8ffc_6794_7bba_a89b),
        (5, 0, 0xb580_4d9e_414a_28b7),
        (6, 0, 0xcc6c_d39a_93c0_411b),
        (7, 0, 0x071f_9e98_5daa_7908),
        (8, 0, 0xd7db_8bb3_ace8_cfee),
        (9, 0, 0xdfa5_5a1f_92d4_dc0a),
        (0, 2, 0x809d_4a95_c0eb_ff04),
        (1, 2, 0xa6ba_123f_a3f0_789d),
        (2, 2, 0xa6ba_123f_a3f0_789d),
        (3, 2, 0xf82f_8021_fee5_64b6),
        (4, 2, 0xa6ba_123f_a3f0_789d),
        (5, 2, 0xc1d5_25d3_e1ce_9690),
        (6, 2, 0x0a39_be21_4b7d_f283),
        (7, 2, 0x5aed_dffd_a13b_a40e),
        (8, 2, 0x7d71_253a_cf00_23e7),
        (9, 2, 0x42b2_3042_c439_3fad),
    ];
}
