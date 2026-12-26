//! Splitting a window group's bands into sections of one codebook each
//! (`section_data()`, ISO/IEC 14496-3, subpart 4, section 4.6.3.1).

use super::quantise::{BOOKS, IMPOSSIBLE};

/// Bits a section of `length` bands takes besides its values: the codebook
/// and the length, which counts up in fields of `length_bits` bits as long as
/// they are full.
pub(crate) fn section_bits(length: usize, length_bits: u32) -> u32 {
    let escape = (1usize << length_bits) - 1;
    4 + length_bits * (1 + (length / escape) as u32)
}

/// The codebook of every band that makes the values and the sections
/// together shortest, by a shortest-path search: the best way to end a
/// section at a band builds on the best way to end one before each of the
/// section's possible first bands. `costs` holds each band's bits by
/// codebook. Returns the total bits.
pub(crate) fn choose_codebooks(costs: &[[u16; BOOKS]], length_bits: u32, out: &mut [u8]) -> u32 {
    const MOST: usize = 64;
    let bands = costs.len();
    debug_assert!(bands < MOST);
    // Best total up to the end of each band, and the section that ends there.
    let mut best = [u32::MAX; MOST];
    let mut from = [(0u8, 0u8); MOST];
    best[0] = 0;
    for end in 1..=bands {
        let mut sums = [0u16; BOOKS];
        for start in (0..end).rev() {
            for (sum, cost) in sums.iter_mut().zip(&costs[start]) {
                *sum = sum.saturating_add(*cost);
            }
            let mut half = [0u16; BOOKS / 2];
            for (i, least) in half.iter_mut().enumerate() {
                *least = sums[i].min(sums[i + BOOKS / 2]);
            }
            let least = half.iter().copied().fold(u16::MAX, u16::min);
            if least >= IMPOSSIBLE {
                break;
            }
            let total = best[start] + u32::from(least) + section_bits(end - start, length_bits);
            if total < best[end] {
                let codebook = sums.iter().position(|&s| s == least).unwrap_or(0);
                best[end] = total;
                from[end] = (start as u8, codebook as u8);
            }
        }
    }
    let mut end = bands;
    while end > 0 {
        let (start, codebook) = from[end];
        out[usize::from(start)..end].fill(codebook);
        end = usize::from(start);
    }
    best[bands]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bits of a choice of codebooks, or `None` when one cannot hold a band.
    fn total(costs: &[[u16; BOOKS]], books: &[u8], length_bits: u32) -> Option<u32> {
        let mut bits = 0;
        for (cost, &book) in costs.iter().zip(books) {
            if cost[usize::from(book)] == IMPOSSIBLE {
                return None;
            }
            bits += u32::from(cost[usize::from(book)]);
        }
        Some(bits + books.chunk_by(|a, b| a == b).map(|s| section_bits(s.len(), length_bits)).sum::<u32>())
    }

    #[test]
    fn finds_the_best_of_all_choices() {
        let mut state = 5u32;
        for length_bits in [3, 5] {
            for _ in 0..200 {
                // Seven bands with four codebooks in play.
                const PLAYED: [usize; 4] = [0, 3, 10, 13];
                let mut costs = [[IMPOSSIBLE; BOOKS]; 7];
                for cost in &mut costs {
                    for (i, book) in PLAYED.into_iter().enumerate() {
                        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                        if i == 2 || state >> 30 != 0 {
                            cost[book] = (state >> 16) as u16 % 24;
                        }
                    }
                }
                let least = (0..4usize.pow(7))
                    .filter_map(|n| {
                        let books: [u8; 7] = std::array::from_fn(|b| PLAYED[n / 4usize.pow(b as u32) % 4] as u8);
                        total(&costs, &books, length_bits)
                    })
                    .min();
                let mut books = [0; 7];
                let found = choose_codebooks(&costs, length_bits, &mut books);
                assert_eq!(Some(found), least);
                assert_eq!(total(&costs, &books, length_bits), least);
            }
        }
    }

    #[test]
    fn full_length_fields_take_another() {
        assert_eq!([6, 7, 13, 14].map(|n| section_bits(n, 3)), [7, 10, 10, 13]);
        assert_eq!([30, 31].map(|n| section_bits(n, 5)), [9, 14]);
    }
}
