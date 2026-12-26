//! CAVLC coefficient blocks and coded block patterns, spec 9.2: the writing
//! side of the decoder's `h264::cavlc`, over the same tables.

use std::sync::LazyLock;

use super::bits::Sink;
use crate::codec::h264::cavlc_tables::{
    CBP_INTER, CBP_INTRA, COEFF_TOKEN, RUN_BEFORE, TOTAL_ZEROS, TOTAL_ZEROS_CHROMA_DC,
};

/// The largest level that Constrained Baseline can write: its `level_prefix`
/// stops at 15, spec 7.4.5.3.2.
pub(super) const MAX_LEVEL: i16 = 2063;

/// Which `coeff_token` table a block uses, spec table 9-5.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct TokenTable(u8);

impl TokenTable {
    pub(super) const CHROMA_DC: TokenTable = TokenTable(4);

    /// The table for `nC` coefficients in the blocks around.
    #[inline]
    pub(super) fn for_count(nc: u8) -> TokenTable {
        const TABLE: [u8; 17] = [0, 0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3];
        TokenTable(TABLE[usize::from(nc.min(16))])
    }
}

/// Writes one block, spec 7.3.5.3.2, and returns how many coefficients it
/// has.
///
/// `levels` are in scan order. The slice covers exactly the positions the
/// block can code: 16, 15 without a DC coefficient, or 4 for chroma DC.
#[inline]
pub(super) fn write_block<S: Sink>(sink: &mut S, levels: &[i16], table: TokenTable) -> u8 {
    // The non-zero levels, highest position first, and the zeros below each.
    let mut found = [(0i16, 0u8); 16];
    let mut total = 0usize;
    let mut end = levels.len();
    for (position, &level) in levels.iter().enumerate().rev() {
        if level != 0 {
            if total > 0 {
                found[(total - 1) & 15].1 = (end - 1 - position) as u8;
            }
            found[total & 15].0 = level;
            total += 1;
            end = position;
        }
    }
    let tokens = &COEFF_TOKEN[usize::from(table.0)];
    if total == 0 {
        let (code, length) = tokens[0][0];
        sink.put(u32::from(code), u32::from(length));
        return 0;
    }
    let mut zeros_left = end;
    found[total - 1].1 = end as u8;
    for &(_, run) in &found[..total - 1] {
        zeros_left += usize::from(run);
    }

    let found = &found[..total];
    let ones = found.iter().take(3).take_while(|(level, _)| level.unsigned_abs() == 1).count();
    let (code, length) = tokens[total][ones];
    sink.put(u32::from(code), u32::from(length));
    for &(level, _) in &found[..ones] {
        sink.put(u32::from(level < 0), 1);
    }

    // The remaining levels, spec 9.2.2.1. The suffix grows with the levels
    // seen, because one large level announces more.
    let mut suffix_length = u32::from(total > 10 && ones < 3);
    for (i, &(level, _)) in found.iter().enumerate().skip(ones) {
        let size = u32::from(level.unsigned_abs());
        let mut code = 2 * size - 2 + u32::from(level < 0);
        if i == ones && ones < 3 {
            // A 1 here would have been a trailing one, so counting starts at 2.
            code -= 2;
        }
        write_level(sink, code, suffix_length);
        suffix_length = suffix_length.max(1);
        if size > 3 << (suffix_length - 1) && suffix_length < 6 {
            suffix_length += 1;
        }
    }

    if total < levels.len() {
        let (code, length) = if table == TokenTable::CHROMA_DC {
            TOTAL_ZEROS_CHROMA_DC[total - 1][zeros_left]
        } else {
            TOTAL_ZEROS[total - 1][zeros_left]
        };
        sink.put(u32::from(code), u32::from(length));
    }
    for &(_, run) in &found[..total - 1] {
        if zeros_left == 0 {
            break;
        }
        let (code, length) = RUN_BEFORE[zeros_left.min(7) - 1][usize::from(run)];
        sink.put(u32::from(code), u32::from(length));
        zeros_left -= usize::from(run);
    }
    total as u8
}

/// `level_prefix` and `level_suffix` for a `levelCode`, spec 9.2.2.1.
#[inline]
fn write_level<S: Sink>(sink: &mut S, code: u32, suffix_length: u32) {
    if suffix_length == 0 {
        if code < 14 {
            sink.put(1, code + 1);
            return;
        }
        if code < 30 {
            sink.put(1, 15);
            sink.put(code - 14, 4);
            return;
        }
    }
    let escape = 15 << suffix_length.max(1);
    if code < escape {
        sink.put(1, (code >> suffix_length) + 1);
        sink.put(code & ((1 << suffix_length) - 1), suffix_length);
    } else {
        debug_assert!(code - escape < 4096, "the level is above MAX_LEVEL");
        sink.put(1, 16);
        sink.put(code - escape, 12);
    }
}

/// Counts the bits of a block without writing it. The choice between levels
/// asks for this many times per block, so it is made of table look-ups.
#[derive(Debug, Clone, Copy)]
pub(super) struct BitCounter {
    /// Bits for `total_zeros` and every `run_before`, by which of the sixteen
    /// positions hold a coefficient.
    zeros: &'static [u8; 1 << 16],
    /// The same for the four chroma DC values.
    chroma_dc_zeros: &'static [u8; 16],
}

/// The coefficients of a block to count: bit `p` of `mask` is set where
/// `levels[first + p]` is not zero.
#[derive(Debug, Clone, Copy)]
pub(super) struct Pattern {
    pub(super) mask: u32,
    pub(super) first: usize,
    pub(super) table: TokenTable,
}

/// Adds up the codes that say where the coefficients in `mask` are.
fn zeros_length(mask: u32, total_zeros: impl Fn(usize, usize) -> u8) -> u8 {
    let total = mask.count_ones() as usize;
    if total == 0 {
        return 0;
    }
    let mut zeros_left = 32 - mask.leading_zeros() as usize - total;
    let mut length = total_zeros(total, zeros_left);
    let mut rest = mask;
    while rest.count_ones() > 1 && zeros_left > 0 {
        let highest = 31 - rest.leading_zeros();
        rest ^= 1 << highest;
        let run = (highest - (31 - rest.leading_zeros()) - 1) as usize;
        length += RUN_BEFORE[zeros_left.min(7) - 1][run].1;
        zeros_left -= run;
    }
    length
}

impl BitCounter {
    pub(super) fn new() -> Self {
        static ZEROS: LazyLock<Box<[u8; 1 << 16]>> = LazyLock::new(|| {
            let of = |mask: usize| {
                zeros_length(mask as u32, |total, zeros| {
                    if total == 16 { 0 } else { TOTAL_ZEROS[total - 1][zeros].1 }
                })
            };
            let lengths: Box<[u8]> = (0..1 << 16).map(of).collect();
            lengths.try_into().expect("one length for each pattern")
        });
        static CHROMA_DC_ZEROS: LazyLock<[u8; 16]> = LazyLock::new(|| {
            std::array::from_fn(|mask| {
                zeros_length(mask as u32, |total, zeros| {
                    if total == 4 { 0 } else { TOTAL_ZEROS_CHROMA_DC[total - 1][zeros].1 }
                })
            })
        });
        BitCounter { zeros: &ZEROS, chroma_dc_zeros: &CHROMA_DC_ZEROS }
    }

    /// The bits of a block without coefficients.
    #[inline(always)]
    pub(super) fn empty(table: TokenTable) -> u32 {
        u32::from(COEFF_TOKEN[usize::from(table.0)][0][0].1)
    }

    /// The bits [`write_block`] would write.
    #[inline]
    pub(super) fn count(&self, levels: &[i16; 16], Pattern { mask, first, table }: Pattern) -> u32 {
        /// Bits for a level code without a suffix.
        #[inline(always)]
        fn plain_length(code: u32) -> u32 {
            match code {
                0..14 => code + 1,
                14..30 => 19,
                _ => 28,
            }
        }
        if mask == 0 {
            return Self::empty(table);
        }
        let tokens = &COEFF_TOKEN[usize::from(table.0)];
        let level = |position: u32| levels[(position as usize + first) & 15];
        let total = mask.count_ones();
        let mut rest = mask;
        let mut ones = 0;
        while rest != 0 && ones < 3 {
            let highest = 31 - rest.leading_zeros();
            if level(highest).unsigned_abs() != 1 {
                break;
            }
            ones += 1;
            rest ^= 1 << highest;
        }
        // Each trailing one takes a sign bit.
        let mut length = ones + u32::from(tokens[total as usize & 31][ones as usize & 3].1);
        if rest != 0 {
            let mut suffix_length = u32::from(total > 10 && ones < 3);
            let mut less = if ones < 3 { 2 } else { 0 };
            while rest != 0 {
                let highest = 31 - rest.leading_zeros();
                rest ^= 1 << highest;
                let level = level(highest);
                let size = u32::from(level.unsigned_abs());
                let code = 2 * size - 2 + u32::from(level < 0) - less;
                less = 0;
                if suffix_length == 0 {
                    length += plain_length(code);
                    suffix_length = 1;
                } else {
                    let prefix = code >> suffix_length;
                    length += if prefix < 15 { prefix + 1 + suffix_length } else { 28 };
                }
                if size > 3 << (suffix_length - 1) && suffix_length < 6 {
                    suffix_length += 1;
                }
            }
        }
        length
            + u32::from(if table == TokenTable::CHROMA_DC {
                self.chroma_dc_zeros[mask as usize & 15]
            } else if mask == 0x7fff && first == 1 {
                // All fifteen positions are taken, so nothing says where.
                0
            } else {
                self.zeros[mask as usize & 0xffff]
            })
    }
}

/// Turns a table from code number to pattern around.
const fn code_numbers(patterns: &[u8; 48]) -> [u8; 48] {
    let mut numbers = [0; 48];
    let mut number = 0;
    while number < 48 {
        numbers[patterns[number] as usize] = number as u8;
        number += 1;
    }
    numbers
}

/// The code number of a coded block pattern, spec table 9-4. The low four
/// bits of the pattern are luma, the two above them chroma.
#[inline]
pub(super) fn pattern_code(pattern: u8, intra: bool) -> u32 {
    const INTRA: [u8; 48] = code_numbers(&CBP_INTRA);
    const INTER: [u8; 48] = code_numbers(&CBP_INTER);
    u32::from(if intra { INTRA } else { INTER }[usize::from(pattern)])
}

#[cfg(test)]
mod tests {
    use super::super::bits::{BitWriter, Counter};
    use super::*;

    /// A second reading of spec 9.2, written out from the text and separate
    /// from the writer above: it finds codes by searching the tables bit by
    /// bit. The decoder's own reader is private to its module; it reads the
    /// same blocks inside whole streams in `tests/h264_encode.rs`.
    fn read_block(bits: &[u8], at: &mut usize, table: usize, max: usize) -> Vec<i16> {
        fn take(bits: &[u8], at: &mut usize, n: u32) -> u32 {
            let mut value = 0;
            for _ in 0..n {
                value = value << 1 | u32::from(bits[*at / 8] >> (7 - *at % 8) & 1);
                *at += 1;
            }
            value
        }
        fn find(bits: &[u8], at: &mut usize, codes: impl Iterator<Item = (u16, u8)> + Clone) -> usize {
            for length in 1..=16u32 {
                let mut p = *at;
                let value = take(bits, &mut p, length);
                if let Some(i) =
                    codes.clone().position(|(c, l)| u32::from(l) == length && u32::from(c) == value)
                {
                    *at = p;
                    return i;
                }
            }
            panic!("no code matches");
        }
        let token = find(bits, at, COEFF_TOKEN[table].iter().flatten().copied());
        let (total, ones) = (token / 4, token % 4);
        let mut out = vec![0i16; max];
        if total == 0 {
            return out;
        }
        let mut levels = Vec::new();
        let mut suffix_length = if total > 10 && ones < 3 { 1 } else { 0 };
        for i in 0..total {
            if i < ones {
                levels.push(1 - 2 * take(bits, at, 1) as i32);
                continue;
            }
            let mut prefix = 0;
            while take(bits, at, 1) == 0 {
                prefix += 1;
            }
            assert!(prefix <= 15, "level_prefix {prefix} is not allowed in Baseline");
            let mut code = prefix.min(15) << suffix_length;
            let size = match (prefix, suffix_length) {
                (14, 0) => 4,
                (15, _) => 12,
                _ => suffix_length,
            };
            code += take(bits, at, size);
            if prefix == 15 && suffix_length == 0 {
                code += 15;
            }
            if i == ones && ones < 3 {
                code += 2;
            }
            let level = if code % 2 == 0 { (code as i32 + 2) / 2 } else { -(code as i32 + 1) / 2 };
            levels.push(level);
            if suffix_length == 0 {
                suffix_length = 1;
            }
            if level.abs() > 3 << (suffix_length - 1) && suffix_length < 6 {
                suffix_length += 1;
            }
        }
        let mut zeros = 0;
        if total < max {
            zeros = if table == 4 {
                find(bits, at, TOTAL_ZEROS_CHROMA_DC[total - 1].iter().copied())
            } else {
                find(bits, at, TOTAL_ZEROS[total - 1].iter().copied())
            };
        }
        let mut position = total + zeros;
        for (i, &level) in levels.iter().enumerate() {
            position -= 1;
            out[position] = level as i16;
            if i + 1 < total && zeros > 0 {
                let run = find(bits, at, RUN_BEFORE[zeros.min(7) - 1].iter().copied());
                zeros -= run;
                position -= run;
            }
        }
        out
    }

    fn check(levels: &[i16], nc: Option<u8>) {
        let table = nc.map_or(TokenTable::CHROMA_DC, TokenTable::for_count);
        for offset in [0, 3] {
            let mut w = BitWriter::default();
            w.put(0, offset);
            let total = write_block(&mut w, levels, table);
            assert_eq!(usize::from(total), levels.iter().filter(|&&l| l != 0).count());
            let length = w.length();
            let mut counter = Counter::default();
            write_block(&mut counter, levels, table);
            assert_eq!(counter.0 as usize, length - offset as usize, "{levels:?}");
            let first = usize::from(levels.len() == 15);
            let mut whole = [0i16; 16];
            whole[first..first + levels.len()].copy_from_slice(levels);
            let mask = levels.iter().rev().fold(0, |mask, &level| mask << 1 | u32::from(level != 0));
            let counted = BitCounter::new().count(&whole, Pattern { mask, first, table });
            assert_eq!(counted, counter.0, "{levels:?}");
            // A guard bit, so that a reader that goes too far notices.
            let bytes = w.finish();
            let mut at = offset as usize;
            let read = read_block(&bytes, &mut at, usize::from(table.0), levels.len());
            assert_eq!(read, levels, "nC {nc:?}");
            assert_eq!(at, length, "nC {nc:?} {levels:?}");
        }
    }

    /// Pseudo-random numbers, the same in every run.
    struct Random(u32);
    impl Random {
        fn below(&mut self, n: u32) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            self.0 % n
        }
    }

    #[test]
    fn every_token_table_round_trips() {
        let mut random = Random(1);
        for nc in 0..=16 {
            for max in [15, 16] {
                check(&vec![0; max], Some(nc));
                for _ in 0..400 {
                    let dense = 1 + random.below(16);
                    let largest = [1, 1, 2, 3, 8, 40, 300, 2063][random.below(8) as usize];
                    let levels: Vec<i16> = (0..max)
                        .map(|_| match random.below(16) < dense {
                            true => (1 + random.below(largest)) as i16 * (1 - 2 * random.below(2) as i16),
                            false => 0,
                        })
                        .collect();
                    check(&levels, Some(nc));
                }
            }
        }
    }

    #[test]
    fn every_small_chroma_dc_block_round_trips() {
        for number in 0..5i32.pow(4) {
            let levels: Vec<i16> = (0..4).map(|i| (number / 5i32.pow(i) % 5 - 2) as i16).collect();
            check(&levels, None);
        }
    }

    /// Every count of coefficients at every legal number of zeros below them.
    #[test]
    fn every_total_zeros_round_trips() {
        for max in [4usize, 15, 16] {
            for total in 1..=max {
                for zeros in 0..=max - total {
                    let mut levels = vec![0i16; max];
                    levels[zeros..zeros + total].fill(1);
                    let nc = (max > 4).then_some(0);
                    check(&levels, nc);
                    // The same zeros between the last two coefficients.
                    levels.fill(0);
                    levels[..total - 1].fill(-2);
                    levels[zeros + total - 1] = 1;
                    check(&levels, nc);
                }
            }
        }
    }

    /// Levels around every step of the prefix and suffix, up to the limit,
    /// first in a block and after others that make the suffix grow.
    #[test]
    fn escape_levels_round_trip_up_to_the_limit() {
        let larger = [95, 96, 97, 127, 128, 479, 480, 481, 512, 1023, 2047, 2061, 2062, 2063];
        for size in (1..=70).chain(larger) {
            for sign in [1, -1] {
                let level = size * sign;
                check(&[level, 0, 0, 0], None);
                for before in [0, 1, 2, 4, 7, 13, 25, 49, 100, 2063] {
                    let mut levels = [0i16; 16];
                    levels[0] = level;
                    levels[1] = level;
                    levels[2] = before;
                    check(&levels, Some(0));
                    levels[5] = 1;
                    levels[6] = -1;
                    check(&levels, Some(3));
                    check(&[level; 16], Some(8));
                }
            }
        }
        assert_eq!(MAX_LEVEL, 2063);
    }

    #[test]
    fn pattern_codes_invert_the_decoder_tables() {
        for number in 0..48u32 {
            assert_eq!(pattern_code(CBP_INTRA[number as usize], true), number);
            assert_eq!(pattern_code(CBP_INTER[number as usize], false), number);
        }
    }
}
