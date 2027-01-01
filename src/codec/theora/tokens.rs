//! The coefficients of a picture (7.7).
//!
//! They come sorted by their number in the block: first the tokens of all blocks
//! that start with coefficient 0, then those that start with 1, and so on. So
//! nothing can be reconstructed before all are read. While they are read nobody
//! needs to know which block a token belongs to, only how many blocks go on from
//! each number: a block whose token ends before number `n` takes its next one
//! from those that start with `n`, after the blocks in front of it. [`Tokens`]
//! has one list for each number and plane. Later each block picks its own out of
//! them with a [`Cursor`], and its coefficients never have to be stored for all
//! blocks at once. The note in section 3.2.2 describes the idea.

use super::bits::Bits;
use super::header::{damaged, CodeTable, Entry};
use super::tables::{GROUPS, TURNED_ZIGZAG};
use crate::Error;

/// How many bits a packet may lack. Some old encoders seem to have left out
/// zeros at the end. If there is less, the blocks end where the packet does.
const MISSING: usize = 64;

/// The most blocks that end with one entry.
const MOST_ENDS: u32 = u16::MAX as u32;

#[derive(Debug)]
pub struct Tokens {
    entries: Vec<Entry>,
    /// For each plane where the tokens for each coefficient start, and how many
    /// blocks end there before the first of them.
    starts: [[u32; 64]; 3],
    ends: [[u32; 64]; 3],
}

impl Default for Tokens {
    fn default() -> Self {
        Tokens { entries: Vec::new(), starts: [[0; 64]; 3], ends: [[0; 64]; 3] }
    }
}

impl Tokens {
    /// Reads the tokens for so many blocks in each plane.
    pub fn read(&mut self, bits: &mut Bits, codes: &[CodeTable], blocks: [usize; 3]) -> Result<(), Error> {
        self.entries.clear();
        // The blocks that go on from each coefficient.
        let mut waiting = [[0u32; 64]; 3];
        for (waiting, blocks) in waiting.iter_mut().zip(blocks) {
            waiting[0] = blocks as u32;
        }
        // Blocks that have not ended yet, and how many of them end now.
        let mut open: u32 = blocks.iter().sum::<usize>() as u32;
        let mut ending = 0;
        let mut tables = [0; 2];
        for number in 0..64 {
            if number < 2 {
                tables = [0; 2].map(|_| bits.read(4) as usize);
            }
            let group = 16 * GROUPS.iter().rposition(|&first| number >= first).unwrap_or(0);
            for plane in 0..3 {
                let table = &codes[group + tables[plane.min(1)]];
                self.starts[plane][number] = self.entries.len() as u32;
                let waiting = &mut waiting[plane];
                let mut left = waiting[number];
                let first = left.min(ending);
                self.ends[plane][number] = first;
                (left, ending, open) = (left - first, ending - first, open - first);
                while left > 0 {
                    let entry = table.next(bits);
                    if !entry.has(Entry::END) {
                        let next = number + entry.zeros() + 1;
                        if next > 64 {
                            return Err(damaged("a block with more than 64 coefficients"));
                        }
                        if let Some(waiting) = waiting.get_mut(next) {
                            *waiting += 1;
                        } else {
                            open -= 1;
                        }
                        self.entries.push(entry);
                        left -= 1;
                        continue;
                    }
                    let mut count = entry.0 >> 16;
                    if count == 0 || bits.missing() > MISSING {
                        count = open;
                    }
                    let here = count.min(left);
                    (left, ending, open) = (left - here, count - here, open - here);
                    self.push_ends(here);
                }
                if bits.missing() > MISSING {
                    ending = open;
                }
            }
        }
        Ok(())
    }

    fn push_ends(&mut self, mut count: u32) {
        while count > 0 {
            let part = count.min(MOST_ENDS);
            self.entries.push(Entry(part << 16 | Entry::END));
            count -= part;
        }
    }

    pub fn cursor(&self, plane: usize) -> Cursor<'_> {
        Cursor { entries: &self.entries, next: self.starts[plane], ends: self.ends[plane] }
    }
}

/// Goes through the blocks of a plane in coded order.
pub struct Cursor<'a> {
    entries: &'a [Entry],
    /// The next token that starts with each coefficient.
    next: [u32; 64],
    /// How many blocks end before that.
    ends: [u32; 64],
}

impl Cursor<'_> {
    /// The next token that starts with coefficient `number`, or
    /// [`Entry::END`] if the block ends there.
    #[inline(always)]
    fn take(&mut self, number: usize) -> Entry {
        let ends = &mut self.ends[number & 63];
        if *ends > 0 {
            *ends -= 1;
            return Entry(Entry::END);
        }
        let next = &mut self.next[number & 63];
        let entry = self.entries[*next as usize];
        *next += 1;
        if entry.has(Entry::END) {
            *ends = (entry.0 >> 16) - 1;
        }
        entry
    }

    /// The first token of the next block. DC is predicted from other blocks, so
    /// those have to be there first.
    #[inline(always)]
    pub fn first(&mut self) -> Entry {
        self.take(0)
    }

    /// The other coefficients of the block that starts with `first`, times their
    /// weights. They go to `values`, which has rows and columns exchanged and is
    /// 0 before. Returns how many coefficients the block has, by the rules of the
    /// specification: zeros at the end don't count if they are the end of the
    /// block.
    #[inline(always)]
    pub fn rest(&mut self, first: Entry, weights: &[u16; 64], values: &mut [i16; 64]) -> usize {
        let mut entry = first;
        let mut number = 0;
        loop {
            if entry.has(Entry::END) {
                return number;
            }
            let start = number;
            number += entry.zeros();
            let value = entry.value().wrapping_mul(weights[number & 63] as i16);
            values[usize::from(TURNED_ZIGZAG[number & 63]) & 63] = value;
            number += 1;
            if number >= 64 {
                return if entry.has(Entry::ZEROS) { start } else { 64 };
            }
            entry = self.take(number);
        }
    }
}

/// The value of DC in the first token of a block.
#[inline(always)]
pub fn dc_of(first: Entry) -> i16 {
    if first.zeros() == 0 && !first.has(Entry::END) { first.value() } else { 0 }
}
