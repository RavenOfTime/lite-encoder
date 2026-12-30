//! Codebooks as the encoder needs them (section 3 of the specification).

use super::bits::BitWriter;
use crate::codec::vorbis::bits::bit_length;

/// What the entries of a book stand for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Values {
    /// Nothing but their numbers.
    None,
    /// All combinations of the whole numbers up to `side` on both sides of 0,
    /// the first one counting up fastest, times `step`.
    Grid { side: i32, step: i32 },
}

#[derive(Clone, Debug)]
pub(super) struct Book {
    /// How many numbers an entry stands for.
    pub dimensions: usize,
    /// Bits of each codeword, 0 for an entry that is never used.
    pub lengths: Vec<u8>,
    /// The codewords, with their first bit in the lowest place.
    codes: Vec<u32>,
    pub values: Values,
}

impl Book {
    pub(super) fn new(dimensions: usize, lengths: Vec<u8>, values: Values) -> Book {
        Book { dimensions, codes: codewords(&lengths), lengths, values }
    }

    #[inline(always)]
    pub(super) fn put(&self, entry: usize, out: &mut BitWriter) {
        let length = self.lengths[entry];
        debug_assert!(length > 0, "entry {entry} has no codeword");
        out.put(self.codes[entry], length.into());
    }

    /// The book as it stands in the setup header (section 3.2.1).
    pub(super) fn write(&self, out: &mut BitWriter) {
        out.put(0x564342, 24);
        out.put(self.dimensions as u32, 16);
        out.put(self.lengths.len() as u32, 24);
        self.write_lengths(out);
        let Values::Grid { side, step } = self.values else {
            out.put(0, 4);
            return;
        };
        // Lookup type 1: the same numbers in every place.
        let bits = bit_length(2 * side as u32);
        out.put(1, 4);
        out.put(pack_float(-side * step), 32);
        out.put(pack_float(step), 32);
        out.put(bits - 1, 4);
        // Every number counts by itself.
        out.flag(false);
        for n in 0..=2 * side as u32 {
            out.put(n, bits);
        }
    }

    fn write_lengths(&self, out: &mut BitWriter) {
        let used = self.lengths.iter().filter(|&&length| length > 0).count();
        let total = self.lengths.len();
        if used == total && self.lengths.is_sorted() {
            // Ordered: how many there are of each length.
            out.flag(true);
            let mut length = self.lengths[0];
            out.put(u32::from(length) - 1, 5);
            let mut done = 0;
            while done < total {
                let number = self.lengths[done..].iter().take_while(|&&l| l == length).count();
                out.put(number as u32, bit_length((total - done) as u32));
                done += number;
                length += 1;
            }
            return;
        }
        out.flag(false);
        let sparse = used < total;
        out.flag(sparse);
        for &length in &self.lengths {
            if sparse {
                out.flag(length > 0);
            }
            if length > 0 {
                out.put(u32::from(length) - 1, 5);
            }
        }
    }
}

/// Each entry gets the lowest codeword of its length that is still free, seen
/// with the first bit in the highest place.
fn codewords(lengths: &[u8]) -> Vec<u32> {
    // The free part of the tree has at most one branch that starts at each
    // length, and a longer one is always further to the left.
    let mut free = [None; 33];
    free[0] = Some(0u32);
    lengths
        .iter()
        .map(|&length| {
            let length = usize::from(length);
            if length == 0 {
                return 0;
            }
            let start = (0..=length).rev().find(|&start| free[start].is_some());
            debug_assert!(start.is_some(), "more codewords than fit");
            let start = start.unwrap_or(0);
            let code = free[start].take().unwrap_or(0);
            for (longer, branch) in free.iter_mut().enumerate().take(length + 1).skip(start + 1) {
                *branch = Some(code | 1 << (32 - longer));
            }
            code.reverse_bits()
        })
        .collect()
}

/// The specification's 32-bit floating point numbers, for whole ones.
fn pack_float(value: i32) -> u32 {
    let sign = if value < 0 { 1 << 31 } else { 0 };
    sign | 788 << 21 | value.unsigned_abs()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::vorbis::bits::BitReader;
    use crate::codec::vorbis::codebook::{Codebook, Room};

    /// The decoder reads the book and every entry, with its numbers.
    fn comes_back(book: &Book) {
        let used: Vec<usize> = (0..book.lengths.len()).filter(|&entry| book.lengths[entry] > 0).collect();
        let mut out = BitWriter::default();
        book.write(&mut out);
        for &entry in &used {
            book.put(entry, &mut out);
        }
        for &entry in &used {
            book.put(entry, &mut out);
        }
        let bytes = out.finish();
        let mut reader = BitReader::new(&bytes);
        let read = Codebook::read(&mut reader, &mut Room::new()).unwrap();
        assert_eq!((read.dimensions, read.entries), (book.dimensions, book.lengths.len()));
        for &entry in &used {
            assert_eq!(read.entry(&mut reader), Some(entry));
        }
        let Values::Grid { side, step } = book.values else { return };
        for &entry in &used {
            let numbers = 2 * side as usize + 1;
            let expected: Vec<f32> = (0..book.dimensions as u32)
                .map(|n| ((entry / numbers.pow(n) % numbers) as i32 - side) as f32 * step as f32)
                .collect();
            assert_eq!(read.vector(&mut reader), Some(&expected[..]));
        }
    }

    #[test]
    fn the_decoder_reads_every_kind_of_book() {
        let grid = Values::Grid { side: 1, step: 81 };
        // In order, with all lengths there are, some not used, and in any order.
        comes_back(&Book::new(2, vec![1, 3, 4, 4, 4, 4, 4, 5, 5], grid));
        comes_back(&Book::new(2, vec![2, 0, 3, 3, 0, 3, 3, 2, 0], grid));
        comes_back(&Book::new(2, vec![5, 3, 4, 3, 1, 5, 4, 5, 5], grid));
        comes_back(&Book::new(1, vec![2, 2, 2, 2], Values::None));
        comes_back(&Book::new(1, vec![0, 1, 2, 3, 3, 0], Values::None));
    }

    #[test]
    fn whole_numbers_have_the_form_of_the_specification() {
        // Section 9.2.2: the lowest 21 bits, times 2 to the power of the next
        // ten minus 788.
        for value in [0, 1, -1, 8, -1458, 1 << 20] {
            let packed = pack_float(value);
            let size = f64::from(packed & 0x1f_ffff) * (f64::from(packed >> 21 & 0x3ff) - 788.0).exp2();
            assert_eq!(if packed >> 31 == 1 { -size } else { size }, f64::from(value));
        }
    }
}
