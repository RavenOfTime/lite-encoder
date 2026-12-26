//! What an E-AC-3 frame says once for all its blocks: `audfrm`, clause
//! E.1.2.3.

use super::bits::BitReader;
use super::exponents::Strategy;
use super::header::FrameHeader;

/// The most channels with full bandwidth in one frame.
pub(super) const FULL: usize = 5;
/// The coupling channel comes after them, then the low frequency channel.
pub(super) const COUPLING: usize = FULL;
pub(super) const LFE: usize = FULL + 1;
pub(super) const CHANNELS: usize = FULL + 2;

/// Blocks in a frame, at most.
pub(super) const BLOCKS: usize = 6;

/// Exponent strategies for six blocks in one code (table E.1.9).
#[rustfmt::skip]
const STRATEGIES: [[Strategy; BLOCKS]; 32] = [
    [1, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 3], [1, 0, 0, 0, 2, 0], [1, 0, 0, 0, 3, 3],
    [2, 0, 0, 2, 0, 0], [2, 0, 0, 2, 0, 3], [2, 0, 0, 3, 2, 0], [2, 0, 0, 3, 3, 3],
    [2, 0, 1, 0, 0, 0], [2, 0, 2, 0, 0, 3], [2, 0, 2, 0, 2, 0], [2, 0, 2, 0, 3, 3],
    [2, 0, 3, 2, 0, 0], [2, 0, 3, 2, 0, 3], [2, 0, 3, 3, 2, 0], [2, 0, 3, 3, 3, 3],
    [3, 1, 0, 0, 0, 0], [3, 1, 0, 0, 0, 3], [3, 2, 0, 0, 2, 0], [3, 2, 0, 0, 3, 3],
    [3, 2, 0, 2, 0, 0], [3, 2, 0, 2, 0, 3], [3, 2, 0, 3, 2, 0], [3, 2, 0, 3, 3, 3],
    [3, 3, 1, 0, 0, 0], [3, 3, 2, 0, 0, 3], [3, 3, 2, 0, 2, 0], [3, 3, 2, 0, 3, 3],
    [3, 3, 3, 2, 0, 0], [3, 3, 3, 2, 0, 3], [3, 3, 3, 3, 2, 0], [3, 3, 3, 3, 3, 3],
];

/// How the offsets to the mask are sent, `snroffststr`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Offsets {
    /// One for the frame, coarse and fine.
    Frame(u32, u32),
    /// One for each block that has a new one.
    Block,
    /// The same, with a fine one for each channel.
    Channel,
}

/// The parts of the blocks that the frame has settled for all of them, and
/// those that each block sends for itself.
pub(super) struct Plan {
    /// By block and channel.
    pub(super) strategies: [[Strategy; CHANNELS]; BLOCKS],
    /// Whether the block has something new about coupling.
    pub(super) coupling_news: [bool; BLOCKS],
    pub(super) coupling: [bool; BLOCKS],
    /// Channels that use the adaptive hybrid transform.
    pub(super) hybrid: [bool; CHANNELS],
    pub(super) offsets: Offsets,
    /// Whether each block has these fields.
    pub(super) block_switches: bool,
    pub(super) noise_flags: bool,
    pub(super) model: bool,
    pub(super) fast_gains: bool,
    pub(super) adjustments: bool,
    pub(super) skipped_bytes: bool,
    /// Whether the blocks have a field for turning the frame into AC-3.
    pub(super) for_conversion: bool,
    /// Codes for softer borders of the spectral extension.
    pub(super) attenuation: [Option<u8>; FULL],
}

impl Plan {
    /// Reads the plan, and leaves the reader at the first block. `None` if
    /// there is something in it that cannot be.
    pub(super) fn read(r: &mut BitReader, header: &FrameHeader) -> Option<Plan> {
        let full = header.full_channels();
        let blocks = usize::from(header.blocks);
        let whole = blocks == BLOCKS;
        let (each_block, hybrid_used) = if whole { (r.flag(), r.flag()) } else { (true, false) };
        let offsets = r.read(2);
        let transients = r.flag();
        let mut plan = Plan {
            strategies: [[0; CHANNELS]; BLOCKS],
            coupling_news: [false; BLOCKS],
            coupling: [false; BLOCKS],
            hybrid: [false; CHANNELS],
            offsets: match offsets {
                0 => Offsets::Frame(0, 0),
                1 => Offsets::Block,
                2 => Offsets::Channel,
                _ => return None,
            },
            block_switches: r.flag(),
            noise_flags: r.flag(),
            model: r.flag(),
            fast_gains: r.flag(),
            adjustments: r.flag(),
            skipped_bytes: r.flag(),
            for_conversion: header.stream_type == super::StreamType::Independent
                && !header.converted,
            attenuation: [None; FULL],
        };
        let attenuated = r.flag();

        if header.channel_mode > 1 {
            for block in 0..blocks {
                plan.coupling_news[block] = block == 0 || r.flag();
                plan.coupling[block] = if plan.coupling_news[block] {
                    r.flag()
                } else {
                    plan.coupling[block - 1]
                };
            }
        }
        if each_block {
            for block in 0..blocks {
                if plan.coupling[block] {
                    plan.strategies[block][COUPLING] = r.read(2) as Strategy;
                }
                for strategy in &mut plan.strategies[block][..full] {
                    *strategy = r.read(2) as Strategy;
                }
            }
        } else {
            let coupled = plan.coupling.contains(&true);
            for channel in coupled.then_some(COUPLING).into_iter().chain(0..full) {
                let row = STRATEGIES[r.read(5) as usize];
                for (block, strategy) in row.into_iter().enumerate() {
                    // The code speaks of all blocks, but the coupling channel
                    // may not be there in each.
                    if channel != COUPLING || plan.coupling[block] {
                        plan.strategies[block][channel] = strategy;
                    }
                }
            }
        }
        if header.lfe {
            for strategies in &mut plan.strategies[..blocks] {
                strategies[LFE] = r.read(1) as Strategy;
            }
        }
        // Exponent strategies for turning this frame into AC-3.
        if plan.for_conversion && (whole || r.flag()) {
            r.skip(5 * full);
        }
        if hybrid_used {
            // Only for channels that have one set of exponents in the frame.
            let strategies = plan.strategies;
            let sets = |channel: usize| strategies.iter().filter(|s| s[channel] != 0).count();
            let coupling_sets = (0..BLOCKS)
                .filter(|&b| plan.coupling_news[b] || plan.strategies[b][COUPLING] != 0)
                .count();
            if plan.coupling == [true; BLOCKS] && coupling_sets == 1 {
                plan.hybrid[COUPLING] = r.flag();
            }
            for channel in (0..full).chain(header.lfe.then_some(LFE)) {
                if sets(channel) == 1 {
                    plan.hybrid[channel] = r.flag();
                }
            }
        }
        if let Offsets::Frame(coarse, fine) = &mut plan.offsets {
            *coarse = r.read(6);
            *fine = r.read(4);
        }
        if transients {
            // Where a transient is, and how long the noise before it. This
            // decoder leaves that noise as it is.
            for _ in 0..full {
                r.optional(18);
            }
        }
        if attenuated {
            for code in &mut plan.attenuation[..full] {
                *code = r.optional(5).map(|code| code as u8);
            }
        }
        if blocks > 1 && r.flag() {
            // Where each block starts, for decoders that read several at once.
            let words = header.length as u32 / 2;
            r.skip((blocks - 1) * (4 + words.next_power_of_two().trailing_zeros() as usize));
        }
        Some(plan)
    }
}
