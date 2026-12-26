//! Residues (section 8 of the specification): the fine detail of the spectra,
//! as sums of codebook values.

use super::bits::BitReader;
use super::codebook::Codebook;
use super::damaged;
use crate::Error;

/// How many codebooks one after the other can make up the values of a part.
const PASSES: usize = 8;

/// How the values of a vector follow each other in a part.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Order {
    /// Type 0: those of one codeword are spread out evenly over the part.
    Spread,
    /// Type 1: one codeword after the other.
    Plain,
    /// Type 2: as type 1, but all channels are in one vector, in turns.
    Interleaved,
}

pub(crate) struct Residue {
    order: Order,
    /// The coded part of a vector, and how large its parts are.
    begin: usize,
    end: usize,
    part: usize,
    /// How many kinds of parts there are, and the codebook that says which
    /// kinds the next ones are.
    classes: usize,
    class_book: usize,
    /// How many codewords stand for classes. Any others end the residue; the
    /// specification doesn't say what they mean, and libvorbis takes it so.
    words: usize,
    /// For each class, its codebook in each pass.
    books: Vec<[Option<usize>; PASSES]>,
    /// The passes that any class uses.
    passes: usize,
}

/// Working memory.
#[derive(Default)]
pub(crate) struct Work {
    /// The class of each part, for one vector after the other.
    classes: Vec<u8>,
    flat: Vec<f32>,
}

impl Residue {
    pub(crate) fn read(reader: &mut BitReader, codebooks: &[Codebook]) -> Result<Self, Error> {
        let order = match reader.read(16)? {
            0 => Order::Spread,
            1 => Order::Plain,
            2 => Order::Interleaved,
            other => return Err(damaged(&format!("residue type {other} is unknown"))),
        };
        let begin = reader.read(24)? as usize;
        let end = reader.read(24)? as usize;
        let part = reader.read(24)? as usize + 1;
        let classes = reader.read(6)? as usize + 1;
        let class_book = reader.read(8)? as usize;
        let missing = || damaged("residue needs a codebook that is not there");
        let book = codebooks.get(class_book).ok_or_else(missing)?;
        let mut words = 1usize;
        for _ in 0..if classes > 1 { book.dimensions } else { 0 } {
            words = words.saturating_mul(classes);
            if words > book.entries {
                return Err(damaged("residue has more classes than codewords for them"));
            }
        }
        let mut used = Vec::with_capacity(classes);
        for _ in 0..classes {
            let low = reader.read(3)?;
            let high = if reader.read_flag()? { reader.read(5)? } else { 0 };
            used.push(high << 3 | low);
        }
        let mut books = Vec::with_capacity(classes);
        let mut passes = 0;
        for used in used {
            let mut of_class = [None; PASSES];
            for (pass, slot) in of_class.iter_mut().enumerate() {
                if used >> pass & 1 == 1 {
                    let book = reader.read(8)? as usize;
                    if !codebooks.get(book).is_some_and(Codebook::has_values) {
                        return Err(missing());
                    }
                    *slot = Some(book);
                    passes = passes.max(pass + 1);
                }
            }
            books.push(of_class);
        }
        Ok(Residue { order, begin, end, part, classes, class_book, words, books, passes })
    }

    /// Reads the residues of the channels `spectra`, which are 0 before. Those
    /// that are not `wanted` stay as they are, except that type 2 only knows
    /// all or none of them. Reads as far as the packet goes.
    pub(crate) fn decode(
        &self,
        reader: &mut BitReader,
        books: &[Codebook],
        spectra: &mut [(&mut [f32], bool)],
        work: &mut Work,
    ) {
        if !spectra.iter().any(|(_, is_wanted)| *is_wanted) {
            return;
        }
        let Work { classes, flat } = work;
        if self.order != Order::Interleaved {
            let mut wanted: Vec<&mut [f32]> = spectra
                .iter_mut()
                .filter(|(_, is_wanted)| *is_wanted)
                .map(|(spectrum, _)| &mut **spectrum)
                .collect();
            self.read_vectors(reader, books, &mut wanted, classes);
        } else if let [(spectrum, _)] = spectra {
            self.read_vectors(reader, books, &mut [spectrum], classes);
        } else {
            let count = spectra.len();
            let size = spectra[0].0.len();
            flat.clear();
            flat.resize(size * count, 0.0);
            self.read_vectors(reader, books, &mut [flat], classes);
            if let [(left, _), (right, _)] = spectra {
                for ((left, right), pair) in
                    left.iter_mut().zip(right.iter_mut()).zip(flat.as_chunks::<2>().0)
                {
                    [*left, *right] = *pair;
                }
                return;
            }
            for (channel, (spectrum, _)) in spectra.iter_mut().enumerate() {
                for (line, values) in spectrum.iter_mut().zip(flat.chunks_exact(count)) {
                    *line = values[channel];
                }
            }
        }
    }

    /// Section 8.6.2. `None` when the packet ends early, which is no fault.
    fn read_vectors(
        &self,
        reader: &mut BitReader,
        books: &[Codebook],
        vectors: &mut [&mut [f32]],
        classes: &mut Vec<u8>,
    ) -> Option<()> {
        let size = vectors[0].len();
        let (begin, end) = (self.begin.min(size), self.end.min(size));
        let parts = end.saturating_sub(begin) / self.part;
        let class_book = &books[self.class_book];
        // The last codeword may have classes for more parts than there are.
        let at_once = class_book.dimensions;
        classes.clear();
        classes.resize(parts * vectors.len(), 0);

        for pass in 0..self.passes {
            for first in (0..parts).step_by(at_once) {
                let group = first..(first + at_once).min(parts);
                if pass == 0 {
                    for classes in classes.chunks_exact_mut(parts) {
                        let mut word = class_book.entry(reader).filter(|&word| word < self.words)?;
                        // The class of the last part comes in the lowest place.
                        for n in (group.start..first + at_once).rev() {
                            if n < parts {
                                classes[n] = (word % self.classes) as u8;
                            }
                            word /= self.classes;
                            if word == 0 {
                                break;
                            }
                        }
                    }
                }
                for part in group {
                    let start = begin + part * self.part;
                    for (vector, classes) in vectors.iter_mut().zip(classes.chunks_exact(parts)) {
                        let Some(book) = self.books[usize::from(classes[part])][pass] else {
                            continue;
                        };
                        let part = &mut vector[start..start + self.part];
                        self.add_part(reader, &books[book], part)?;
                    }
                }
            }
        }
        Some(())
    }

    #[inline]
    fn add_part(&self, reader: &mut BitReader, book: &Codebook, part: &mut [f32]) -> Option<()> {
        if self.order == Order::Spread {
            let step = part.len() / book.dimensions;
            // All of them first: where the packet ends within a part, libvorbis
            // leaves that part out. The specification would keep its start.
            let vectors: Option<Vec<_>> = (0..step).map(|_| book.vector(reader)).collect();
            for (first, values) in vectors?.into_iter().enumerate() {
                for (place, value) in part[first..].iter_mut().step_by(step).zip(values) {
                    *place += value;
                }
            }
            return Some(());
        }
        // The usual sizes get loops of their own.
        match book.dimensions {
            1 => add_plain::<1>(reader, book, part),
            2 => add_plain::<2>(reader, book, part),
            4 => add_plain::<4>(reader, book, part),
            8 => add_plain::<8>(reader, book, part),
            dimensions => {
                for places in part.chunks_mut(dimensions) {
                    let values = book.vector(reader)?;
                    places.iter_mut().zip(values).for_each(|(place, value)| *place += value);
                }
                Some(())
            }
        }
    }
}

fn add_plain<const N: usize>(
    reader: &mut BitReader,
    book: &Codebook,
    part: &mut [f32],
) -> Option<()> {
    let (whole, rest) = part.as_chunks_mut::<N>();
    for places in whole {
        let values: &[f32; N] = book.vector(reader)?.first_chunk()?;
        for (place, value) in places.iter_mut().zip(values) {
            *place += value;
        }
    }
    if !rest.is_empty() {
        let values = book.vector(reader)?;
        rest.iter_mut().zip(values).for_each(|(place, value)| *place += value);
    }
    Some(())
}
