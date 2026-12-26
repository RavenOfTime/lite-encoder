//! Codebooks (section 3 of the specification). Every file brings its own: a
//! Huffman code whose symbols, the entries, are numbers, or stand for a list
//! of values each.

use super::bits::{bit_length, BitReader};
use super::damaged;
use crate::Error;

/// Most codewords are no longer than this, and are found with one look at a
/// table.
const TABLE_BITS: u32 = 10;

/// How large all codebooks of a file may be together. A header of some bytes
/// can ask for gigabytes; those of real files stay far below this.
const MOST_ENTRIES: usize = 1 << 20;
const MOST_VALUES: usize = 1 << 22;

/// In a table slot or a tree node: the length of a codeword that ends here,
/// with the entry's number above the lowest 8 bits.
const LENGTH: u32 = 0x3f;
/// The same, but the codeword goes on. Above the lowest 8 bits is the number of
/// the tree node with the next two.
const GOES_ON: u32 = 0x40;

/// What is left for the codebooks that are still to come.
pub(crate) struct Room {
    entries: usize,
    values: usize,
}

impl Room {
    pub(crate) fn new() -> Self {
        Room { entries: MOST_ENTRIES, values: MOST_VALUES }
    }
}

fn take(room: &mut usize, wanted: usize) -> Result<(), Error> {
    let left = room.checked_sub(wanted);
    *room = left.ok_or_else(|| damaged("codebooks of this size are not supported"))?;
    Ok(())
}

pub(crate) struct Codebook {
    /// How many values an entry stands for.
    pub(crate) dimensions: usize,
    pub(crate) entries: usize,
    /// By the next bits of the packet. 0 where no codeword starts with them.
    table: Vec<u32>,
    /// What follows a 0 and a 1 behind the bits of the table.
    nodes: Vec<[u32; 2]>,
    /// The values of all entries, one entry after the other. Empty if the
    /// numbers are all there is.
    values: Vec<f32>,
}

impl Codebook {
    pub(crate) fn read(reader: &mut BitReader, room: &mut Room) -> Result<Self, Error> {
        if reader.read(24)? != 0x564342 {
            return Err(damaged("codebook does not start with its mark"));
        }
        let dimensions = reader.read(16)? as usize;
        let entries = reader.read(24)? as usize;
        if dimensions == 0 {
            return Err(damaged("codebook has no dimensions"));
        }
        take(&mut room.entries, entries)?;
        let lengths = read_lengths(reader, entries)?;
        let (table, nodes) = build(&lengths)?;
        let values = read_values(reader, dimensions, entries, room)?;
        Ok(Codebook { dimensions, entries, table, nodes, values })
    }

    pub(crate) fn has_values(&self) -> bool {
        !self.values.is_empty()
    }

    /// The next entry's number, or `None` at the end of the packet.
    #[inline(always)]
    pub(crate) fn entry(&self, reader: &mut BitReader) -> Option<usize> {
        let (bits, available) = reader.peek();
        let slot = self.table[bits as usize & (self.table.len() - 1)];
        let length = slot & LENGTH;
        if length == 0 || length > available {
            return self.long_entry(reader, slot);
        }
        reader.skip(length);
        Some((slot >> 8) as usize)
    }

    #[cold]
    fn long_entry(&self, reader: &mut BitReader, mut slot: u32) -> Option<usize> {
        let (bits, available) = reader.peek();
        let mut at = self.table.len().ilog2();
        while slot & GOES_ON != 0 {
            slot = self.nodes[(slot >> 8) as usize][(bits >> at & 1) as usize];
            at += 1;
        }
        let length = slot & LENGTH;
        if length == 0 || length > available {
            reader.finish();
            return None;
        }
        reader.skip(length);
        Some((slot >> 8) as usize)
    }

    /// The values of the next entry, [`Self::dimensions`] of them. The codebook
    /// must have values.
    #[inline(always)]
    pub(crate) fn vector(&self, reader: &mut BitReader) -> Option<&[f32]> {
        let entry = self.entry(reader)?;
        self.values.get(entry * self.dimensions..(entry + 1) * self.dimensions)
    }
}

/// The length of each entry's codeword, 0 for entries that are not used.
fn read_lengths(reader: &mut BitReader, entries: usize) -> Result<Vec<u8>, Error> {
    let mut lengths = Vec::with_capacity(entries);
    if reader.read_flag()? {
        // In order: how many there are of each length.
        let mut length = reader.read(5)? + 1;
        while lengths.len() < entries {
            let left = entries - lengths.len();
            let number = reader.read(bit_length(left as u32))? as usize;
            if number > left || length > 32 {
                return Err(damaged("codebook has more codewords than entries"));
            }
            lengths.resize(lengths.len() + number, length as u8);
            length += 1;
        }
    } else {
        let is_sparse = reader.read_flag()?;
        for _ in 0..entries {
            let is_used = !is_sparse || reader.read_flag()?;
            lengths.push(if is_used { reader.read(5)? as u8 + 1 } else { 0 });
        }
    }
    Ok(lengths)
}

/// The table and the tree for codewords of these lengths. Each entry gets the
/// lowest codeword of its length that is still free.
fn build(lengths: &[u8]) -> Result<(Vec<u32>, Vec<[u32; 2]>), Error> {
    let used = lengths.iter().filter(|&&length| length > 0).count();
    let longest = u32::from(lengths.iter().copied().max().unwrap_or(0));
    if used == 1 {
        // No tree, but files have it: one bit, whatever its value.
        if longest != 1 {
            return Err(damaged("codebook with one entry has a long codeword"));
        }
        let entry = lengths.iter().position(|&length| length == 1).unwrap_or(0) as u32;
        return Ok((vec![entry << 8 | 1; 2], Vec::new()));
    }
    let table_bits = longest.min(TABLE_BITS);
    let mut table = vec![0u32; 1 << table_bits];
    let mut nodes: Vec<[u32; 2]> = Vec::new();
    // The free part of the tree: at most one branch starts at each length, and
    // a longer one is always further to the left. Codewords have their first
    // bit at the top of the 32.
    let mut free = [None; 33];
    free[0] = Some(0u32);
    for (entry, &length) in lengths.iter().enumerate().filter(|(_, &length)| length > 0) {
        let length = usize::from(length);
        let start = (0..=length).rev().find(|&start| free[start].is_some());
        let start = start.ok_or_else(|| damaged("codebook has more codewords than fit"))?;
        let code = free[start].take().unwrap_or(0);
        for (longer, branch) in free.iter_mut().enumerate().take(length + 1).skip(start + 1) {
            *branch = Some(code | 1 << (32 - longer));
        }

        // Packets have the first bit at the bottom.
        let code = code.reverse_bits();
        let leaf = (entry as u32) << 8 | length as u32;
        if length as u32 <= table_bits {
            for slot in table[code as usize..].iter_mut().step_by(1 << length) {
                *slot = leaf;
            }
            continue;
        }
        let slot = &mut table[code as usize & ((1 << table_bits) - 1)];
        if *slot == 0 {
            *slot = (nodes.len() as u32) << 8 | GOES_ON;
            nodes.push([0; 2]);
        }
        let mut node = (*slot >> 8) as usize;
        for at in table_bits..length as u32 - 1 {
            let side = (code >> at & 1) as usize;
            if nodes[node][side] == 0 {
                nodes[node][side] = (nodes.len() as u32) << 8 | GOES_ON;
                nodes.push([0; 2]);
            }
            node = (nodes[node][side] >> 8) as usize;
        }
        nodes[node][(code >> (length - 1) & 1) as usize] = leaf;
    }
    if used > 0 && free.iter().any(Option::is_some) {
        return Err(damaged("codebook has bits that are no codeword"));
    }
    Ok((table, nodes))
}

/// The values of all entries (section 3.2.1, "VQ lookup table").
fn read_values(
    reader: &mut BitReader,
    dimensions: usize,
    entries: usize,
    room: &mut Room,
) -> Result<Vec<f32>, Error> {
    let kind = reader.read(4)?;
    if kind == 0 {
        return Ok(Vec::new());
    }
    if kind > 2 {
        return Err(damaged(&format!("codebook has values of unknown type {kind}")));
    }
    let lowest = unpack_float(reader.read(32)?);
    let step = unpack_float(reader.read(32)?);
    let bits = reader.read(4)? + 1;
    let is_sum = reader.read_flag()?;
    let total = entries.saturating_mul(dimensions);
    take(&mut room.values, total)?;
    let count = if kind == 1 { lattice_side(entries, dimensions) } else { total };
    if count as u64 * u64::from(bits) > reader.left() {
        return Err(damaged("header is cut short"));
    }
    let mut factors = Vec::with_capacity(count);
    for _ in 0..count {
        factors.push(f64::from(reader.read(bits)?) * step + lowest);
    }

    let mut values = Vec::with_capacity(total);
    for entry in 0..entries {
        let mut last = 0.0;
        let mut rest = entry;
        for i in 0..dimensions {
            // Type 1 has every combination of its factors, type 2 a list of its
            // own for each entry.
            let factor = if kind == 1 {
                let place = rest % count;
                rest /= count;
                factors[place]
            } else {
                factors[entry * dimensions + i]
            };
            let value = factor + last;
            values.push(value as f32);
            if is_sum {
                last = value;
            }
        }
    }
    Ok(values)
}

/// The largest number whose power of `dimensions` is at most `entries`: the
/// specification's `lookup1_values`.
fn lattice_side(entries: usize, dimensions: usize) -> usize {
    let fits = |side: usize| {
        let mut power = 1usize;
        // 0 and 1 would go on for all dimensions, and always fit.
        side <= 1
            || (0..dimensions).all(|_| {
                power = power.saturating_mul(side);
                power <= entries
            })
    };
    let mut side = 1;
    let mut step = entries.max(1).next_power_of_two();
    while step > 0 {
        if fits(side + step) {
            side += step;
        }
        step /= 2;
    }
    if entries == 0 { 0 } else { side }
}

/// The specification's `float32_unpack`.
fn unpack_float(bits: u32) -> f64 {
    let mantissa = f64::from(bits & 0x1f_ffff);
    let exponent = (bits >> 21 & 0x3ff) as i32 - 788;
    let value = mantissa * 2f64.powi(exponent);
    if bits >> 31 == 1 { -value } else { value }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Writes headers for tests, the lowest bit first.
    #[derive(Default)]
    pub(crate) struct BitWriter {
        pub(crate) bytes: Vec<u8>,
        used: usize,
    }

    impl BitWriter {
        /// The lowest `count` bits of `value`, which can be more than it has.
        pub(crate) fn put(&mut self, value: u32, count: usize) -> &mut Self {
            for n in 0..count as u32 {
                if self.used.is_multiple_of(8) {
                    self.bytes.push(0);
                }
                *self.bytes.last_mut().unwrap() |= ((value.checked_shr(n).unwrap_or(0) & 1) as u8) << (self.used % 8);
                self.used += 1;
            }
            self
        }
    }

    fn read(writer: &BitWriter) -> Result<Codebook, Error> {
        Codebook::read(&mut BitReader::new(&writer.bytes), &mut Room::new())
    }

    fn start(dimensions: u32, entries: u32) -> BitWriter {
        let mut writer = BitWriter::default();
        writer.put(0x564342, 24).put(dimensions, 16).put(entries, 24);
        writer
    }

    /// With every codeword's length, 0 for none, and no values.
    fn with_lengths(lengths: &[u32]) -> Result<Codebook, Error> {
        let mut writer = start(1, lengths.len() as u32);
        writer.put(0, 1).put(1, 1);
        for &length in lengths {
            writer.put(u32::from(length > 0), 1);
            if length > 0 {
                writer.put(length - 1, 5);
            }
        }
        writer.put(0, 4);
        read(&writer)
    }

    /// Reads entries from a codeword given as text, the first bit first.
    fn entries(book: &Codebook, bits: &str) -> Vec<usize> {
        let mut writer = BitWriter::default();
        bits.bytes().for_each(|bit| {
            writer.put(u32::from(bit == b'1'), 1);
        });
        let mut reader = BitReader::new(&writer.bytes);
        std::iter::from_fn(|| book.entry(&mut reader)).collect()
    }

    #[test]
    fn codewords_are_those_of_the_specifications_example() {
        let book = with_lengths(&[2, 4, 4, 4, 4, 2, 3, 3]).unwrap();
        let words = ["00", "0100", "0101", "0110", "0111", "10", "110", "111"];
        for (entry, word) in words.iter().enumerate() {
            // Filled up with entry 7, whose bits never end early here.
            assert_eq!(entries(&book, word)[0], entry, "{word}");
        }
        assert_eq!(entries(&book, "0100110111100101"), [1, 6, 7, 5, 2]);
        // Entries that are not used take no codeword.
        let book = with_lengths(&[0, 2, 0, 4, 4, 4, 4, 2, 0, 3, 3, 0]).unwrap();
        assert_eq!(entries(&book, "0100110111100101"), [3, 9, 10, 7, 4]);
    }

    #[test]
    fn long_codewords_are_found_behind_the_table() {
        // 0, 10, 110 and so on up to 31 ones and two words of 32 bits.
        let mut lengths: Vec<u32> = (1..=32).collect();
        lengths.push(32);
        let book = with_lengths(&lengths).unwrap();
        for entry in [0, 9, 10, 11, 30, 31] {
            let word = format!("{}0", "1".repeat(entry));
            assert_eq!(entries(&book, &word)[0], entry);
        }
        assert_eq!(entries(&book, &"1".repeat(32)), [32]);
        // The packet ends within a codeword, and stays at its end.
        let mut reader = BitReader::new(&[0xff, 0xff]);
        assert_eq!((book.entry(&mut reader), reader.left()), (None, 0));
    }

    #[test]
    fn codes_with_too_few_or_too_many_words_are_refused() {
        assert!(with_lengths(&[2, 2, 2]).is_err());
        assert!(with_lengths(&[2, 2, 2, 2, 2]).is_err());
        assert!(with_lengths(&[1, 1, 1]).is_err());
        // One entry is allowed, with a word of one bit of either value.
        assert_eq!(entries(&with_lengths(&[0, 1, 0]).unwrap(), "01100000"), [1; 8]);
        assert!(with_lengths(&[0, 2, 0]).is_err());
        // One without any can only not be read.
        assert_eq!(entries(&with_lengths(&[0, 0]).unwrap(), "01100000"), []);
    }

    #[test]
    fn ordered_lengths_are_counted() {
        // One word of 2 bits, none of 3, twelve of 4.
        let mut writer = start(1, 13);
        writer.put(1, 1).put(1, 5).put(1, 4).put(0, 4).put(12, 4).put(0, 4);
        let book = read(&writer).unwrap();
        assert_eq!(entries(&book, "0001001111010100"), [0, 1, 12, 2, 0]);
        // More of them than entries.
        let mut writer = start(1, 13);
        writer.put(1, 1).put(1, 5).put(1, 4).put(0, 4).put(13, 4).put(0, 4);
        assert!(read(&writer).is_err());
        // Lengths that never use up the entries.
        let mut writer = start(1, 13);
        writer.put(1, 1).put(1, 5).put(0, 400);
        assert!(read(&writer).is_err());
    }

    /// 9 entries of two values with factors 0, 1 and 2, or 2 entries of 3 values
    /// with 6 factors.
    fn vectors(kind: u32, is_sum: bool) -> Codebook {
        let (dimensions, entries) = if kind == 1 { (2, 9) } else { (3, 2) };
        let mut writer = start(dimensions, entries);
        writer.put(0, 2);
        for entry in 0..entries {
            let length = if kind == 2 { 1 } else if entry < 7 { 3 } else { 4 };
            writer.put(length - 1, 5);
        }
        // From -1.5 in steps of 0.5.
        writer.put(kind, 4).put(1 << 31 | 787 << 21 | 3, 32).put(787 << 21 | 1, 32);
        writer.put(4, 4).put(u32::from(is_sum), 1);
        (0..if kind == 1 { 3 } else { 6 }).for_each(|factor| {
            writer.put(factor * factor, 5);
        });
        read(&writer).unwrap()
    }

    #[test]
    fn values_are_combined_or_listed() {
        let vector = |book: &Codebook, entry: usize| {
            book.values[entry * book.dimensions..][..book.dimensions].to_vec()
        };
        let book = vectors(1, false);
        assert_eq!(vector(&book, 0), [-1.5, -1.5]);
        assert_eq!(vector(&book, 1), [-1.0, -1.5]);
        assert_eq!(vector(&book, 5), [0.5, -1.0]);
        assert_eq!(vector(&vectors(1, true), 5), [0.5, -0.5]);
        assert_eq!(vector(&vectors(2, false), 1), [3.0, 6.5, 11.0]);
        assert_eq!(vector(&vectors(2, true), 1), [3.0, 9.5, 20.5]);
        let mut reader = BitReader::new(&[1]);
        assert_eq!(vectors(2, false).vector(&mut reader).unwrap(), [3.0, 6.5, 11.0]);
    }

    #[test]
    fn a_lattice_has_a_whole_number_of_steps() {
        for (entries, dimensions, side) in [
            (81, 4, 3),
            (80, 4, 2),
            (625, 4, 5),
            (6561, 8, 3),
            (1, 3, 1),
            (0, 2, 0),
            (100, 1, 100),
            (1 << 20, 2, 1 << 10),
            (3, 60_000, 1),
        ] {
            assert_eq!(lattice_side(entries, dimensions), side, "{entries} of {dimensions}");
        }
    }

    #[test]
    fn a_small_header_cannot_ask_for_much_memory() {
        // 2^24 - 1 entries in order.
        let mut writer = start(1, 0xff_ffff);
        writer.put(1, 1).put(23, 5).put(0xff_ffff, 24).put(0, 4);
        let error = read(&writer).err().unwrap().to_string();
        assert!(error.contains("not supported"), "{error}");
        // Few entries with many values.
        let mut writer = start(0xffff, 128);
        writer.put(1, 1).put(6, 5).put(128, 8).put(1, 4).put(0, 32 + 32 + 5 + 100);
        let error = read(&writer).err().unwrap().to_string();
        assert!(error.contains("not supported"), "{error}");
    }
}
