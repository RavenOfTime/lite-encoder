//! The three header packets (section 4.2 of the specification).

use super::bits::BitWriter;
use super::floor::{self, Points};
use super::plan::Sizes;
use super::residue::{Coder, AT_ONCE, PART};
use super::track::Track;
use crate::codec::vorbis::bits::bit_length;

/// Whose encoder it is.
const VENDOR: &[u8] = b"lite-encoder";

fn start(number: u8) -> BitWriter {
    let mut out = BitWriter::default();
    out.bytes(&[number]);
    out.bytes(b"vorbis");
    out
}

/// The identification header. `bit_rate` is the usual one, 0 if unknown.
pub(super) fn identification(channels: usize, sample_rate: u32, bit_rate: u32, sizes: Sizes) -> Vec<u8> {
    let mut out = start(1);
    out.put(0, 32);
    out.put(channels as u32, 8);
    out.put(sample_rate, 32);
    // The highest, the usual and the lowest one.
    for rate in [0, bit_rate, 0] {
        out.put(rate, 32);
    }
    for size in sizes.0 {
        out.put(size.ilog2(), 4);
    }
    out.flag(true);
    out.finish()
}

/// The comment header, without any comments.
pub(super) fn comments() -> Vec<u8> {
    let mut out = start(3);
    out.put(VENDOR.len() as u32, 32);
    out.bytes(VENDOR);
    out.put(0, 32);
    out.flag(true);
    out.finish()
}

/// What the setup header describes.
pub(super) struct Setup<'a> {
    pub classes: &'a [floor::Class],
    pub points: &'a [Points; 2],
    pub coders: &'a [Coder],
    pub tracks: &'a [Track],
    pub channels: usize,
    pub sizes: Sizes,
}

impl Setup<'_> {
    pub(super) fn write(&self) -> Vec<u8> {
        let mut out = start(5);
        let out = &mut out;
        // The books in the order in which they are referred to below.
        let floor_books = self.classes.iter().flat_map(|class| std::iter::once(&class.sizes).chain(&class.values));
        let residue_books = self.coders.iter().flat_map(|coder| coder.classes.iter().flat_map(|class| &class.books).chain(&coder.words));
        let books: Vec<_> = floor_books.chain(residue_books).collect();
        out.put(books.len() as u32 - 1, 8);
        for book in &books {
            book.write(out);
        }
        // A placeholder for something the format never got.
        out.put(0, 6);
        out.put(0, 16);

        out.put(1, 6);
        for points in self.points {
            self.write_floor(points, out);
        }
        out.put(2 * self.coders.len() as u32 - 1, 6);
        let mut book = self.classes.len() * floor::SIZES;
        for coder in self.coders {
            for long in 0..2 {
                self.write_residue(coder, long, book, out);
            }
            book += coder.classes.iter().map(|class| class.books.len()).sum::<usize>() + coder.words.len();
        }
        out.put(1, 6);
        for long in 0..2 {
            self.write_mapping(long, out);
        }
        // The modes: short and long blocks.
        out.put(1, 6);
        for long in 0..2 {
            out.put(long, 1);
            out.put(0, 32);
            out.put(long, 8);
        }
        out.flag(true);
        std::mem::take(out).finish()
    }

    fn write_floor(&self, points: &Points, out: &mut BitWriter) {
        out.put(1, 16);
        out.put(points.parts.len() as u32, 5);
        for &(class, _) in &points.parts {
            out.put(class as u32, 4);
        }
        let used = points.parts.iter().map(|part| part.0).max().unwrap_or(0) + 1;
        for (number, class) in self.classes[..used].iter().enumerate() {
            let book = (number * floor::SIZES) as u32;
            out.put(class.points as u32 - 1, 3);
            out.put(floor::SIZES.ilog2(), 2);
            out.put(book, 8);
            // The first size needs no book. The others are given plus 1.
            out.put(0, 8);
            for size in 1..floor::SIZES as u32 {
                out.put(book + size + 1, 8);
            }
        }
        out.put(floor::STEP as u32 - 1, 2);
        let bits = points.positions[1].ilog2();
        out.put(bits, 4);
        for &position in &points.positions[2..] {
            out.put(position as u32, bits);
        }
    }

    fn write_residue(&self, coder: &Coder, long: usize, first_book: usize, out: &mut BitWriter) {
        let channels = if coder.paired { 2 } else { 1 };
        out.put(2, 16);
        out.put(0, 24);
        out.put((channels * self.sizes.0[long] / 2) as u32, 24);
        out.put(PART as u32 - 1, 24);
        out.put(coder.classes.len() as u32 - 1, 6);
        let words = first_book + coder.classes.iter().map(|class| class.books.len()).sum::<usize>() + long;
        debug_assert_eq!(coder.words[long].dimensions, AT_ONCE);
        out.put(words as u32, 8);
        for class in &coder.classes {
            // Which passes have a book, the lowest three first.
            let passes = (1u32 << class.books.len()) - 1;
            out.put(passes & 7, 3);
            out.flag(passes > 7);
            if passes > 7 {
                out.put(passes >> 3, 5);
            }
        }
        for book in 0..coder.classes.iter().map(|class| class.books.len()).sum() {
            out.put((first_book + book) as u32, 8);
        }
    }

    fn write_mapping(&self, long: u32, out: &mut BitWriter) {
        out.put(0, 16);
        let several = self.tracks.len() > 1;
        out.flag(several);
        if several {
            out.put(self.tracks.len() as u32 - 1, 4);
        }
        let pairs: Vec<_> = self.tracks.iter().filter_map(|track| <[usize; 2]>::try_from(&track.channels[..]).ok()).collect();
        out.flag(!pairs.is_empty());
        if !pairs.is_empty() {
            out.put(pairs.len() as u32 - 1, 8);
            let bits = bit_length(self.channels as u32 - 1);
            for channel in pairs.into_iter().flatten() {
                out.put(channel as u32, bits);
            }
        }
        out.put(0, 2);
        if several {
            for channel in 0..self.channels {
                let track = self.tracks.iter().position(|track| track.channels.contains(&channel)).unwrap_or(0);
                out.put(track as u32, 4);
            }
        }
        for track in self.tracks {
            out.put(0, 8);
            out.put(long, 8);
            out.put(2 * track.coder as u32 + long, 8);
        }
    }
}
