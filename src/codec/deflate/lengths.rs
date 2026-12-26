//! Making Huffman codes with a longest length, for DEFLATE and for JPEG.

/// Code lengths of the shortest code for symbols that occur this often, with
/// no length over `limit`. A symbol that never occurs gets length 0, and a
/// lone one length 1.
///
/// This is the package-merge method of Larmore and Hirschberg ("A fast
/// algorithm for optimal length-limited Huffman codes", 1990). Each of the
/// `limit` lists holds the symbols and pairs of neighbours of the list after
/// it, cheapest first; a symbol's length is the number of lists in which it is
/// among the items taken.
pub(crate) fn code_lengths(frequencies: &[u32], limit: usize) -> Vec<u8> {
    let mut lengths = vec![0u8; frequencies.len()];
    let mut symbols: Vec<(u64, usize)> = frequencies
        .iter()
        .enumerate()
        .filter(|&(_, &frequency)| frequency > 0)
        .map(|(symbol, &frequency)| (u64::from(frequency), symbol))
        .collect();
    symbols.sort_unstable();
    let used = symbols.len();
    assert!(used <= 1 << limit, "{used} codes of at most {limit} bits do not exist");
    if used < 2 {
        for (_, symbol) in symbols {
            lengths[symbol] = 1;
        }
        return lengths;
    }

    // For each list, whether each item is a pair. A list is never needed
    // further than its first `2 * used - 2` items.
    let wanted = 2 * used - 2;
    let mut is_pair: Vec<Vec<bool>> = Vec::with_capacity(limit);
    let mut list: Vec<u64> = Vec::new();
    for _ in 0..limit {
        let mut next = Vec::with_capacity(wanted);
        let mut kinds = Vec::with_capacity(wanted);
        let mut pairs = list.as_chunks::<2>().0.iter().map(|[a, b]| a + b).peekable();
        let mut singles = symbols.iter().map(|&(weight, _)| weight).peekable();
        while next.len() < wanted {
            let takes_pair = match (singles.peek(), pairs.peek()) {
                (Some(single), Some(pair)) => pair < single,
                (Some(_), None) => false,
                (None, Some(_)) => true,
                (None, None) => break,
            };
            let item = if takes_pair { pairs.next() } else { singles.next() };
            next.extend(item);
            kinds.push(takes_pair);
        }
        drop(pairs);
        list = next;
        is_pair.push(kinds);
    }

    // The last list made is the one of the shortest codes. Of it all wanted
    // items are taken, and from each list before it the parts of its pairs.
    let mut taken = wanted;
    for kinds in is_pair.iter().rev() {
        let pairs = kinds[..taken].iter().filter(|&&is_pair| is_pair).count();
        for &(_, symbol) in &symbols[..taken - pairs] {
            lengths[symbol] += 1;
        }
        taken = 2 * pairs;
    }
    lengths
}

/// Canonical codes for these lengths: shorter ones first, and among equal
/// ones the lower symbol first (RFC 1951, clause 3.2.2).
pub(crate) fn canonical_codes(lengths: &[u8]) -> Vec<u16> {
    let longest = lengths.iter().copied().max().unwrap_or(0);
    let mut codes = vec![0u16; lengths.len()];
    let mut code = 0u32;
    for length in 1..=longest {
        code <<= 1;
        for (own, _) in codes.iter_mut().zip(lengths).filter(|&(_, &l)| l == length) {
            *own = code as u16;
            code += 1;
        }
    }
    codes
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bits that a message with these frequencies takes.
    fn cost(frequencies: &[u32], lengths: &[u8]) -> u64 {
        frequencies.iter().zip(lengths).map(|(&f, &l)| u64::from(f) * u64::from(l)).sum()
    }

    /// Codes left over, in units of the shortest possible one: 0 when the
    /// lengths make a complete code.
    fn unused(lengths: &[u8], limit: usize) -> i64 {
        let taken: i64 = lengths.iter().filter(|&&l| l > 0).map(|&l| 1 << (limit as u8 - l)).sum();
        (1 << limit) - taken
    }

    #[test]
    fn small_codes_are_the_known_ones() {
        assert_eq!(code_lengths(&[], 15), [0u8; 0]);
        assert_eq!(code_lengths(&[0, 7, 0], 15), [0, 1, 0]);
        assert_eq!(code_lengths(&[1, 0, 9], 15), [1, 0, 1]);
        assert_eq!(code_lengths(&[45, 13, 12, 16, 9, 5], 15), [1, 3, 3, 3, 4, 4]);
        // Fibonacci numbers make the longest code there is.
        let fibonacci = [1, 1, 2, 3, 5, 8, 13, 21];
        assert_eq!(code_lengths(&fibonacci, 15), [7, 7, 6, 5, 4, 3, 2, 1]);
        let limited = code_lengths(&fibonacci, 4);
        assert_eq!(unused(&limited, 4), 0);
        assert_eq!(limited.iter().max(), Some(&4));
        // Two bits for 21 and 13, three for 8 and 5, four for the rest.
        assert_eq!(cost(&fibonacci, &limited), 135);
    }

    #[test]
    fn long_codes_are_complete_and_within_the_limit() {
        let mut state = 1u32;
        let frequencies: Vec<u32> = (0..286)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 8) >> (state & 0x1F).min(23)
            })
            .collect();
        let mut before = u64::MAX;
        for limit in [9, 10, 12, 15, 30] {
            let lengths = code_lengths(&frequencies, limit);
            assert_eq!(unused(&lengths, limit), 0);
            for (&frequency, &length) in frequencies.iter().zip(&lengths) {
                assert_eq!(frequency == 0, length == 0);
                assert!(usize::from(length) <= limit);
            }
            let cost = cost(&frequencies, &lengths);
            assert!(cost <= before);
            before = cost;
        }
    }

    #[test]
    fn canonical_codes_are_those_of_the_rfc() {
        // The example of clause 3.2.2.
        let codes = canonical_codes(&[3, 3, 3, 3, 3, 2, 4, 4]);
        assert_eq!(codes, [0b010, 0b011, 0b100, 0b101, 0b110, 0b00, 0b1110, 0b1111]);
    }
}
