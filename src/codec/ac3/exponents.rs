//! Exponents, clause 6.1: how many leading zeros each coefficient has, sent
//! as steps of at most two from one to the next.

use super::bits::BitReader;

/// The three steps in each code word.
static STEPS: [[i8; 3]; 125] = {
    let mut table = [[0; 3]; 125];
    let mut code = 0;
    while code < 125 {
        table[code] =
            [(code / 25) as i8 - 2, (code / 5 % 5) as i8 - 2, (code % 5) as i8 - 2];
        code += 1;
    }
    table
};

/// How a block sends the exponents of a channel: 0 not at all, those of the
/// block before stay; 1, 2 and 3 with one step for each 1, 2 or 4 of them.
pub(super) type Strategy = u8;

/// Exponents that share a step.
fn spread(strategy: Strategy) -> usize {
    1 << (strategy - 1)
}

/// Code words for the exponents of the bins 1 up to `end`.
pub(super) fn channel_groups(strategy: Strategy, end: usize) -> usize {
    let size = 3 * spread(strategy);
    (end - 1 + size - 3) / size
}

/// Code words for the `count` exponents of the coupling channel.
pub(super) fn coupling_groups(strategy: Strategy, count: usize) -> usize {
    count / (3 * spread(strategy))
}

/// Room for the exponents that the last code word may hold too many.
pub(super) const SLACK: usize = 12;

/// Reads `groups` code words into `out`, starting from the exponent `last`.
/// `None` for a code word or an exponent that cannot be.
pub(super) fn read(
    r: &mut BitReader,
    strategy: Strategy,
    groups: usize,
    last: u32,
    out: &mut [u8],
) -> Option<()> {
    let spread = spread(strategy);
    let mut last = last as i32;
    for out in out.chunks_exact_mut(3 * spread).take(groups) {
        let steps = STEPS.get(r.read(7) as usize)?;
        for (step, out) in steps.iter().zip(out.chunks_exact_mut(spread)) {
            last += i32::from(*step);
            if !(0..=24).contains(&last) {
                return None;
            }
            out.fill(last as u8);
        }
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steps_are_shared_as_the_strategy_says() {
        // +2 -2 0, then -1 +1 +1.
        let words = [4 * 25 + 2, 25 + 3 * 5 + 3];
        let bits: u32 = words[0] << 25 | words[1] << 18;
        let bytes = bits.to_be_bytes();
        for (strategy, spread) in [(1, 1), (2, 2), (3, 4)] {
            let mut out = [99; 24];
            read(&mut BitReader::new(&bytes), strategy, 2, 5, &mut out).unwrap();
            let want: Vec<u8> =
                [7, 5, 5, 4, 5, 6].iter().flat_map(|&e| vec![e; spread]).collect();
            assert_eq!(out[..6 * spread], want);
            assert!(out[6 * spread..].iter().all(|&e| e == 99));
        }
        // Below 0, above 24, and a word that stands for no steps.
        let mut out = [0; 24];
        assert!(read(&mut BitReader::new(&bytes), 1, 2, 1, &mut out).is_some());
        assert!(read(&mut BitReader::new(&[0]), 1, 1, 1, &mut out).is_none());
        assert!(read(&mut BitReader::new(&bytes), 1, 1, 23, &mut out).is_none());
        assert!(read(&mut BitReader::new(&[125 << 1]), 1, 1, 9, &mut out).is_none());
    }

    #[test]
    fn groups_cover_the_bandwidth() {
        // Clause 6.1.3, for the widest and the narrowest channel.
        assert_eq!([1, 2, 3].map(|s| channel_groups(s, 253)), [84, 42, 21]);
        assert_eq!([1, 2, 3].map(|s| channel_groups(s, 73)), [24, 12, 6]);
        assert_eq!([1, 2, 3].map(|s| channel_groups(s, 76)), [25, 13, 7]);
        assert_eq!(channel_groups(1, 7), 2);
        assert_eq!([1, 2, 3].map(|s| coupling_groups(s, 36)), [12, 6, 3]);
    }
}
