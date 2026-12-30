//! Which blocks are long and which are short.
//!
//! The noise of a block is spread over all of it. A sound that sets in suddenly
//! would have noise before it that nothing hides, so the blocks around such a
//! moment are short. There may be any number of them: the format lets blocks of
//! both sizes follow each other at will.

use crate::codec::sound_coding::attack::AttackFinder;

/// Samples of a short and a long block at the usual sample rates, which is also
/// the most there are.
const USUAL: Sizes = Sizes([256, 2048]);
pub(super) const LONGEST: usize = USUAL.0[1];
/// Below this many samples per second a block of 2048 lasts so long that speech
/// changes within it, so blocks have half the size.
const LOW_RATE: u32 = 26_000;

/// Samples the attack finder looks at together.
const UNIT: usize = 64;

/// Samples that must be known behind the middle of a block to decide on the
/// next one.
pub(super) const AHEAD: usize = LONGEST * 3 / 4 + UNIT;

/// Samples of a short and of a long block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Sizes(pub [usize; 2]);

impl Sizes {
    pub(super) fn new(sample_rate: u32) -> Sizes {
        if sample_rate < LOW_RATE { Sizes(USUAL.0.map(|size| size / 2)) } else { USUAL }
    }

    pub(super) fn of(self, long: bool) -> usize {
        self.0[usize::from(long)]
    }

    /// Samples from the middle of one block to that of the next.
    pub(super) fn distance(self, one: bool, two: bool) -> usize {
        (self.of(one) + self.of(two)) / 4
    }
}

/// Follows all channels of a stream.
pub(super) struct Plan {
    sizes: Sizes,
    finders: Vec<AttackFinder>,
    /// Where the attacks are that still matter, and up to where all are known.
    attacks: Vec<i64>,
    known: i64,
}

impl Plan {
    pub(super) fn new(sizes: Sizes, channels: usize) -> Plan {
        Plan { sizes, finders: (0..channels).map(|_| AttackFinder::new()).collect(), attacks: Vec::new(), known: 0 }
    }

    /// Look for attacks up to [`AHEAD`] samples behind `middle`, as far as that
    /// makes whole units. The first sample of each channel of `input` is number
    /// `start` of the sound.
    pub(super) fn follow(&mut self, input: &[Vec<f32>], start: i64, middle: i64) {
        while self.known + UNIT as i64 <= middle + AHEAD as i64 {
            let at = (self.known - start) as usize;
            let mut found = false;
            for (finder, channel) in self.finders.iter_mut().zip(input) {
                found |= finder.follow(&channel[at..at + UNIT]);
            }
            if found {
                self.attacks.push(self.known);
            }
            self.known += UNIT as i64;
        }
    }

    /// Whether the block after the one with its middle at `middle` is long.
    pub(super) fn next(&mut self, middle: i64, long: bool) -> bool {
        // The next block would begin at `middle`. What sets in shortly after
        // that does no harm: the noise before it is soft and short.
        let from = middle + self.sizes.of(false) as i64 / 2;
        // If a short block follows, a long one gives way to it a quarter of its
        // size behind its middle. Later attacks are a matter for that one.
        let to = middle + (self.sizes.distance(long, true) + self.sizes.of(true) / 4) as i64;
        self.attacks.retain(|&at| at >= from);
        !self.attacks.iter().any(|&at| at < to)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The middles of all blocks for clicks at some places, and which are long.
    fn blocks(sample_rate: u32, clicks: &[usize]) -> (Sizes, Vec<(i64, bool)>) {
        let sizes = Sizes::new(sample_rate);
        let mut sound = vec![0.0f32; 40_000];
        for &at in clicks {
            for i in 0..30 {
                sound[at + i] = if i % 2 == 0 { 0.7 } else { -0.7 };
            }
        }
        let (input, mut plan) = ([sound], Plan::new(sizes, 1));
        let (mut middle, mut long) = (0, false);
        let mut out = vec![(0, false)];
        while middle + ((AHEAD + LONGEST) as i64) < 40_000 {
            plan.follow(&input, 0, middle);
            let next = plan.next(middle, long);
            middle += sizes.distance(long, next) as i64;
            long = next;
            out.push((middle, long));
        }
        (sizes, out)
    }

    #[test]
    fn a_click_is_only_in_short_blocks() {
        for sample_rate in [16_000, 48_000] {
            for click in (9_000..12_000).step_by(170) {
                let (sizes, blocks) = blocks(sample_rate, &[click, 25_000]);
                let click = click as i64;
                for (n, &(middle, _)) in blocks.iter().enumerate().skip(1).filter(|(_, block)| block.1) {
                    // Where the block really begins and ends.
                    let left = if blocks[n - 1].1 { sizes.of(true) / 2 } else { sizes.distance(false, true) };
                    let right = if blocks.get(n + 1).is_none_or(|next| next.1) { sizes.of(true) / 2 } else { sizes.distance(false, true) };
                    let (from, to) = (middle - left as i64, middle + right as i64);
                    // At most a little noise can be before it, and at the end the
                    // window has hardly anything of it left.
                    assert!(click < from + sizes.of(false) as i64 / 2 || click >= to - sizes.of(false) as i64 / 2, "{click} in {from}..{to}");
                }
                let short = blocks.iter().filter(|block| !block.1).count();
                assert!((3..20).contains(&short), "{short} short blocks");
            }
        }
    }

    #[test]
    fn a_steady_sound_has_long_blocks() {
        let (_, blocks) = blocks(44_100, &[]);
        assert!(blocks[1..].iter().all(|block| block.1));
    }
}
