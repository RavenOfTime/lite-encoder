//! The codebooks of a stream, made from the lengths in [`tables`](super::tables).

use super::book::{Book, Values};
use super::floor;
use super::residue::{Class, Coder, Way, AT_ONCE, BASE, DIGIT, FOUR, TWO};
use super::tables::{Residue, FLOOR, PAIRS, SINGLES};

pub(super) struct Set {
    pub floor: Vec<floor::Class>,
    /// For pairs and for single channels, as far as there are any.
    pub coders: Vec<Coder>,
}

impl Set {
    pub(super) fn new(pairs: bool, singles: bool) -> Set {
        let floor = FLOOR.iter().map(|&(points, sizes, values)| floor::Class {
            points,
            sizes: Book::new(1, lengths(sizes), Values::None),
            values: values.map(|text| Book::new(1, lengths(text), Values::None)),
        });
        let mut coders = Vec::new();
        if pairs {
            coders.push(coder(&PAIRS, true));
        }
        if singles {
            coders.push(coder(&SINGLES, false));
        }
        Set { floor: floor.collect(), coders }
    }
}

fn coder(residue: &Residue, paired: bool) -> Coder {
    let classes = residue.classes.iter().map(|&(way, range, books)| {
        let books = books.iter().enumerate().map(|(pass, text)| Book::new(way.dimensions(), lengths(text), values(way, pass)));
        Class::new(way, books.collect(), range, paired)
    });
    Coder {
        paired,
        classes: classes.collect(),
        words: residue.words.map(|text| Book::new(AT_ONCE, lengths(text), Values::None)),
    }
}

/// The numbers in the book for one pass of a class.
fn values(way: Way, pass: usize) -> Values {
    match way {
        Way::Zero => Values::None,
        Way::Four => Values::Grid { side: FOUR, step: 1 },
        Way::Two => Values::Grid { side: TWO, step: 1 },
        Way::Digits(count) => Values::Grid { side: DIGIT, step: BASE.pow((count - 1 - pass) as u32) },
    }
}

fn lengths(text: &str) -> Vec<u8> {
    text.bytes().map(|letter| if letter == b'.' { 0 } else { letter - b'0' }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every codeword of a book has its place, and none is left over: decoders
    /// may refuse a book otherwise.
    #[test]
    fn every_book_is_complete() {
        let set = Set::new(true, true);
        let of_floor = set.floor.iter().flat_map(|class| std::iter::once(&class.sizes).chain(&class.values));
        let of_residue = set.coders.iter().flat_map(|coder| coder.classes.iter().flat_map(|class| &class.books).chain(&coder.words));
        for book in of_floor.chain(of_residue) {
            let used: u64 = book.lengths.iter().filter(|&&length| length > 0).map(|&length| 1 << (32 - length)).sum();
            assert_eq!(used, 1 << 32, "{:?}", book.lengths);
        }
    }

    #[test]
    fn books_have_as_many_entries_as_their_numbers_want() {
        for coder in Set::new(true, true).coders {
            let classes = coder.classes.len();
            assert!(coder.words.iter().all(|book| book.lengths.len() == classes.pow(AT_ONCE as u32)));
            for book in coder.classes.iter().flat_map(|class| &class.books) {
                let Values::Grid { side, .. } = book.values else { panic!("a book of a class has no numbers") };
                assert_eq!(book.lengths.len(), (2 * side as usize + 1).pow(book.dimensions as u32));
            }
        }
    }
}
