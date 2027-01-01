//! Decoding the Huffman codes of clause D.5.

use std::sync::LazyLock;

use super::bits::BitReader;
use super::books::*;

/// Bits that the first look at a code word takes. Most words are no longer.
const FIRST: u32 = 9;

/// One code, as a table to look words up in.
pub(super) struct Book {
    /// By the next [`FIRST`] bits, then by the bits after those for the words
    /// that are longer: a number and the length of its word, or for a longer
    /// word where its part of the table starts, and [`LONGER`].
    entries: Vec<(i16, u8)>,
    /// Bits of the longest word beyond the first ones.
    rest: u32,
}

const LONGER: u8 = 0xff;

impl Book {
    /// `number` gives the number for the word at a place in the list.
    fn new(words: &[(u8, u16)], number: impl Fn(usize) -> i16) -> Book {
        let longest = words.iter().map(|word| u32::from(word.0)).max().unwrap_or(0);
        let rest = longest.saturating_sub(FIRST);
        let mut entries = vec![(0, LONGER); 1 << FIRST];
        for (index, &(length, code)) in words.iter().enumerate() {
            let (bits, code) = (u32::from(length), usize::from(code));
            let entry = (number(index), length);
            if bits <= FIRST {
                let start = code << (FIRST - bits);
                entries[start..start + (1 << (FIRST - bits))].fill(entry);
                continue;
            }
            let first = code >> (bits - FIRST);
            if entries[first].0 == 0 {
                entries[first].0 = entries.len() as i16;
                entries.resize(entries.len() + (1 << rest), (0, LONGER));
            }
            let spare = rest + FIRST - bits;
            let low = code & ((1 << (bits - FIRST)) - 1);
            let start = entries[first].0 as usize + (low << spare);
            entries[start..start + (1 << spare)].fill(entry);
        }
        Book { entries, rest }
    }

    /// The number that the next word stands for. All codes are complete, so
    /// there is no wrong word.
    #[inline]
    pub(super) fn read(&self, r: &mut BitReader) -> i32 {
        let window = r.window();
        let mut entry = self.entries[(window >> (64 - FIRST)) as usize];
        if entry.1 == LONGER {
            let low = (window << FIRST >> (64 - self.rest)) as usize;
            entry = self.entries[entry.0 as usize + low];
        }
        r.skip(usize::from(entry.1));
        i32::from(entry.0)
    }
}

/// The numbers 0, 1, -1, 2, -2 and so on.
fn signed(index: usize) -> i16 {
    let size = index.div_ceil(2) as i16;
    if index % 2 == 1 { size } else { -size }
}

/// All codes, by what they are used for.
pub(super) struct Books {
    /// For places of transients, by `THUFF`.
    pub(super) transients: [Book; 4],
    /// For bit allocations, by `BHUFF`.
    pub(super) allocations: [Book; 5],
    /// For scale factors, by `SHUFF`.
    pub(super) scales: [Book; 5],
    /// For samples: by the bit allocation less one, then by `SEL`.
    pub(super) samples: [Vec<Book>; 10],
}

pub(super) static BOOKS: LazyLock<Books> = LazyLock::new(|| {
    let plain = |words: &[(u8, u16)]| Book::new(words, |index| index as i16);
    let from_one = |words: &[(u8, u16)]| Book::new(words, |index| index as i16 + 1);
    let levels = |words: &[&[(u8, u16)]]| -> Vec<Book> {
        words.iter().map(|words| Book::new(words, signed)).collect()
    };
    let scale = |words: &[(u8, u16)]| Book::new(words, signed);
    Books {
        transients: [plain(&A4), plain(&B4), plain(&C4), plain(&D4)],
        allocations: [
            from_one(&A12),
            from_one(&B12),
            from_one(&C12),
            from_one(&D12),
            from_one(&E12),
        ],
        scales: [scale(&SA129), scale(&SB129), scale(&SC129), scale(&SD129), scale(&SE129)],
        samples: [
            levels(&[&A3]),
            levels(&[&A5, &B5, &C5]),
            levels(&[&A7, &B7, &C7]),
            levels(&[&A9, &B9, &C9]),
            levels(&[&A13, &B13, &C13]),
            levels(&[&A17, &B17, &C17, &D17, &E17, &F17, &G17]),
            levels(&[&A25, &B25, &C25, &D25, &E25, &F25, &G25]),
            levels(&[&A33, &B33, &C33, &D33, &E33, &F33, &G33]),
            levels(&[&A65, &B65, &C65, &D65, &E65, &F65, &G65]),
            levels(&[&A129, &B129, &C129, &D129, &E129, &F129, &G129]),
        ],
    }
});

#[cfg(test)]
mod tests {
    use super::*;

    /// Every word of `words`, read back with others behind it.
    fn check(words: &[(u8, u16)], book: &Book, number: impl Fn(usize) -> i32) {
        // A complete code leaves no bits without a meaning.
        let sum: u32 = words.iter().map(|word| 1 << (16 - word.0)).sum();
        assert_eq!(sum, 1 << 16);
        assert!(book.entries[1 << FIRST..].iter().all(|entry| entry.1 != LONGER));
        for (index, &(length, code)) in words.iter().enumerate() {
            let bits = u32::from(code) << (32 - length) | 0xffff_ffff >> length;
            let data = bits.to_be_bytes();
            let mut r = BitReader::new(&data);
            assert_eq!(book.read(&mut r), number(index));
            assert_eq!(r.position(), usize::from(length));
        }
    }

    #[test]
    fn all_words_are_read() {
        for (words, book) in [&A4, &B4, &C4, &D4].into_iter().zip(&BOOKS.transients) {
            check(words, book, |index| index as i32);
        }
        for (words, book) in [&A12, &B12, &C12, &D12, &E12].into_iter().zip(&BOOKS.allocations) {
            check(words, book, |index| index as i32 + 1);
        }
        let signed = |index| i32::from(signed(index));
        let scales = [&SA129, &SB129, &SC129, &SD129, &SE129];
        for (words, book) in scales.into_iter().zip(&BOOKS.scales) {
            check(words, book, signed);
        }
        let samples: [&[&[(u8, u16)]]; 10] = [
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
        for (lists, books) in samples.iter().zip(&BOOKS.samples) {
            assert_eq!(lists.len(), books.len());
            for (words, book) in lists.iter().zip(books) {
                check(words, book, signed);
            }
        }
    }
}
