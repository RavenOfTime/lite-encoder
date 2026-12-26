//! Expanding DEFLATE data (RFC 1951).
//!
//! A code is looked up by the next [`LITERAL_BITS`] or [`DISTANCE_BITS`] bits
//! at once. The few codes that are longer lead to a second, smaller table.
//! An entry holds everything the loop needs: how many bits to drop, extra
//! bits included, and the literal, length or distance they stand for.

use std::sync::LazyLock;

use super::codes::{
    DISTANCES, DISTANCE_CODES, END_OF_BLOCK, FIRST_LENGTH, FIXED_DISTANCES, FIXED_LITERALS,
    LENGTH_CODES, LENGTH_ORDER, LITERALS, MAX_BITS, MAX_MATCH,
};
use crate::{Error, Result};

const LITERAL_BITS: u32 = 11;
const DISTANCE_BITS: u32 = 8;
/// Entries of a table with its second level. A complete code of 286 symbols
/// needs fewer, and incomplete ones are refused.
const TABLE: usize = 4096;

/// Output bytes that may be written past the end of a match.
const COPY: usize = 16;
/// The most one turn of the loop writes: three literals or a match.
const ROOM: usize = 3 + MAX_MATCH + COPY;
/// The output grows by at least this much.
const GROWTH: usize = 1 << 16;

/// In an entry, the bits to drop: the code and what follows it.
const DROP: u32 = 0x1F;
/// The entry is a literal.
const LITERAL: u32 = 1 << 5;
/// The entry is not a literal, length or distance.
const SPECIAL: u32 = 1 << 6;
/// The entry leads to a second table, which starts at its value.
const LINK: u32 = 1 << 7;
/// The entry ends the block.
const END: u32 = 1 << 13;
/// Where an entry has the length of the code alone, or for a link the bits
/// that pick an entry of the second table.
const CODE_SHIFT: u32 = 8;
/// Where an entry has its value.
const VALUE_SHIFT: u32 = 16;

type Table = [u32; TABLE];

fn truncated() -> Error {
    Error::Decode("the DEFLATE data ends too early".into())
}

fn broken(what: &str) -> Error {
    Error::Decode(format!("broken DEFLATE data: {what}"))
}

/// Data after expanding it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Inflated {
    pub data: Vec<u8>,
    /// How many input bytes the DEFLATE stream took. Others may follow.
    pub consumed: usize,
}

/// Expand one DEFLATE stream at the start of `data`. More than `limit` bytes
/// of output are an error; no more than a little over that is ever held.
pub fn inflate(data: &[u8], limit: usize) -> Result<Inflated> {
    let mut output = Output { data: Vec::new(), length: 0, limit };
    let mut bits = Bits { data, next: 0, buffer: 0, count: 0 };
    // At most 258 bytes come from two bits, so nothing is made ready that
    // the input could never fill.
    output.make_room(data.len().saturating_mul(4).min(limit))?;
    let mut literals = Box::new([0u32; TABLE]);
    let mut distances = Box::new([0u32; TABLE]);
    loop {
        let is_last = bits.read(1)? == 1;
        match bits.read(2)? {
            0 => stored_block(&mut bits, &mut output)?,
            1 => {
                let fixed = &*FIXED;
                coded_block(&mut bits, &mut output, &fixed.0, &fixed.1)?;
            }
            2 => {
                read_codes(&mut bits, &mut literals, &mut distances)?;
                coded_block(&mut bits, &mut output, &literals, &distances)?;
            }
            _ => return Err(broken("block type 3")),
        }
        if is_last {
            break;
        }
    }
    let Output { data: mut expanded, length, .. } = output;
    expanded.truncate(length);
    Ok(Inflated { data: expanded, consumed: bits.next - (bits.count / 8) as usize })
}

/// The input, read from the lowest bit of each byte on (clause 3.1.1).
struct Bits<'a> {
    data: &'a [u8],
    /// The byte to load next.
    next: usize,
    /// Loaded bits, the next one lowest. Above `count` there are either
    /// zeros or bits that will be loaded again.
    buffer: u64,
    count: u32,
}

impl Bits<'_> {
    /// Load at least 56 bits, or all that are left.
    #[inline(always)]
    fn refill(&mut self) {
        if let Some(bytes) = self.data.get(self.next..).and_then(|rest| rest.first_chunk::<8>()) {
            self.buffer |= u64::from_le_bytes(*bytes) << self.count;
            let taken = (63 - self.count) / 8;
            self.next += taken as usize;
            self.count += 8 * taken;
        } else {
            while self.count <= 56 {
                let Some(&byte) = self.data.get(self.next) else { break };
                self.buffer |= u64::from(byte) << self.count;
                self.next += 1;
                self.count += 8;
            }
        }
    }

    /// Whether the next two refills load 56 bits or more each.
    #[inline(always)]
    fn has_plenty(&self) -> bool {
        self.data.len() - self.next >= 16
    }

    /// Up to 16 bits.
    fn read(&mut self, bits: u32) -> Result<u32> {
        if self.count < bits {
            self.refill();
        }
        let value = self.buffer as u32 & ((1 << bits) - 1);
        self.drop(bits)?;
        Ok(value)
    }

    fn drop(&mut self, bits: u32) -> Result<()> {
        self.count = self.count.checked_sub(bits).ok_or_else(truncated)?;
        self.buffer >>= bits;
        Ok(())
    }
}

/// The expanded data. The vector is longer than what has been written.
struct Output {
    data: Vec<u8>,
    length: usize,
    limit: usize,
}

impl Output {
    /// Make sure that `size` bytes and a turn of the loop fit.
    fn make_room(&mut self, size: usize) -> Result<()> {
        let needed = self.length + size + ROOM;
        if self.length > self.limit {
            return Err(Error::Decode(format!(
                "the DEFLATE data expands to more than {} bytes",
                self.limit
            )));
        }
        if self.data.len() < needed {
            let doubled = self.data.len().saturating_mul(2).max(GROWTH);
            let most = self.limit.saturating_add(2 * ROOM);
            self.data.resize(doubled.min(most).max(needed), 0);
        }
        Ok(())
    }
}

/// Clause 3.2.4.
fn stored_block(bits: &mut Bits<'_>, output: &mut Output) -> Result<()> {
    bits.drop(bits.count % 8)?;
    let length = bits.read(16)?;
    if bits.read(16)? != !length & 0xFFFF {
        return Err(broken("the two lengths of a stored block disagree"));
    }
    // What is loaded beyond this point is read again as bytes.
    let start = bits.next - (bits.count / 8) as usize;
    (bits.buffer, bits.count) = (0, 0);
    let length = length as usize;
    let stored = bits.data.get(start..start + length).ok_or_else(truncated)?;
    bits.next = start + length;
    if length > output.limit - output.length.min(output.limit) {
        output.length += length;
        return output.make_room(0);
    }
    output.make_room(length)?;
    output.data[output.length..output.length + length].copy_from_slice(stored);
    output.length += length;
    Ok(())
}

/// The code lengths of a dynamic block (clause 3.2.7), as tables.
fn read_codes(bits: &mut Bits<'_>, literals: &mut Table, distances: &mut Table) -> Result<()> {
    let literal_count = bits.read(5)? as usize + 257;
    let distance_count = bits.read(5)? as usize + 1;
    let length_count = bits.read(4)? as usize + 4;
    if literal_count > LITERALS || distance_count > DISTANCES {
        return Err(broken("too many codes"));
    }
    let mut lengths = [0u8; 19];
    for &symbol in &LENGTH_ORDER[..length_count] {
        lengths[symbol] = bits.read(3)? as u8;
    }
    // The distance table has room, and is not needed yet.
    let table = &mut *distances;
    build(table, 7, &lengths, |symbol| (symbol as u32) << VALUE_SHIFT)?;

    let mut lengths = [0u8; LITERALS + DISTANCES];
    let total = literal_count + distance_count;
    let mut at = 0;
    while at < total {
        bits.refill();
        let entry = table[(bits.buffer & 0x7F) as usize];
        if entry & SPECIAL != 0 {
            return Err(broken("an unused code"));
        }
        bits.drop(entry & DROP)?;
        let (length, count) = match entry >> VALUE_SHIFT {
            16 if at == 0 => return Err(broken("nothing to repeat")),
            16 => (lengths[at - 1], 3 + bits.read(2)? as usize),
            17 => (0, 3 + bits.read(3)? as usize),
            18 => (0, 11 + bits.read(7)? as usize),
            length => (length as u8, 1),
        };
        lengths
            .get_mut(at..at + count)
            .filter(|_| at + count <= total)
            .ok_or_else(|| broken("too many code lengths"))?
            .fill(length);
        at += count;
    }
    let (literal_lengths, distance_lengths) = lengths[..total].split_at(literal_count);
    if literal_lengths[END_OF_BLOCK] == 0 {
        return Err(broken("no code ends the block"));
    }
    build(literals, LITERAL_BITS, literal_lengths, literal_entry)?;
    build(distances, DISTANCE_BITS, distance_lengths, distance_entry)
}

/// The entry of a literal or length, without the length of its code.
fn literal_entry(symbol: usize) -> u32 {
    match symbol {
        ..END_OF_BLOCK => LITERAL | (symbol as u32) << VALUE_SHIFT,
        END_OF_BLOCK => SPECIAL | END,
        _ => LENGTH_CODES
            .get(symbol - FIRST_LENGTH)
            .map_or(SPECIAL, |&(base, extra)| u32::from(base) << VALUE_SHIFT | u32::from(extra)),
    }
}

fn distance_entry(symbol: usize) -> u32 {
    DISTANCE_CODES
        .get(symbol)
        .map_or(SPECIAL, |&(base, extra)| u32::from(base) << VALUE_SHIFT | u32::from(extra))
}

static FIXED: LazyLock<(Box<Table>, Box<Table>)> = LazyLock::new(|| {
    let mut tables = (Box::new([0; TABLE]), Box::new([0; TABLE]));
    build(&mut tables.0, LITERAL_BITS, &FIXED_LITERALS, literal_entry).expect("a complete code");
    build(&mut tables.1, DISTANCE_BITS, &FIXED_DISTANCES, distance_entry).expect("a complete code");
    tables
});

/// Fill `table` for the code with these lengths (clause 3.2.2), whose first
/// `root` bits pick an entry. `entry` gives what a symbol stands for, with
/// the number of its extra bits in [`DROP`].
fn build(
    table: &mut Table,
    root: u32,
    lengths: &[u8],
    entry: impl Fn(usize) -> u32,
) -> Result<()> {
    let mut counts = [0u32; MAX_BITS + 1];
    for &length in lengths {
        counts[usize::from(length)] += 1;
    }
    counts[0] = 0;
    // Codes of length `n` start at `next[n]`. In a complete code they fill
    // up all bit patterns exactly.
    let mut next = [0u32; MAX_BITS + 1];
    let mut code = 0u32;
    for length in 1..=MAX_BITS {
        code = (code + counts[length - 1]) << 1;
        next[length] = code;
        if code + counts[length] > 1 << length {
            return Err(broken("too many short codes"));
        }
    }
    let is_complete = code + counts[MAX_BITS] == 1 << MAX_BITS;
    // Clause 3.2.7 allows a single distance code of one bit, and none at all.
    // Other encoders do the same with literals.
    let used: u32 = counts.iter().sum();
    if !is_complete && used != counts[1] {
        return Err(broken("codes that nothing uses"));
    }
    let root_size = 1usize << root;
    if !is_complete {
        table[..root_size].fill(SPECIAL);
    }

    // For each prefix of `root` bits, the longest code that begins with it.
    let mut longest = [0u8; 1 << LITERAL_BITS];
    let reversed = |code: u32, length: u32| (code.reverse_bits() >> (32 - length)) as usize;
    let mut codes = [0u16; 288];
    for (symbol, &length) in lengths.iter().enumerate() {
        if length == 0 {
            continue;
        }
        let code = reversed(next[usize::from(length)], u32::from(length));
        next[usize::from(length)] += 1;
        codes[symbol] = code as u16;
        if u32::from(length) > root {
            let longest = &mut longest[code & (root_size - 1)];
            *longest = length.max(*longest);
        }
    }
    let mut free = root_size;
    for (prefix, &longest) in longest[..root_size].iter().enumerate() {
        if longest > 0 {
            let bits = u32::from(longest) - root;
            table[prefix] = SPECIAL | LINK | root | bits << CODE_SHIFT | (free as u32) << VALUE_SHIFT;
            free += 1 << bits;
        }
    }
    for (symbol, &length) in lengths.iter().enumerate() {
        let (code, length) = (usize::from(codes[symbol]), u32::from(length));
        if length == 0 {
            continue;
        }
        let entry = entry(symbol);
        let (first, step, last, own) = if length <= root {
            (code, 1usize << length, root_size, length)
        } else {
            let link = table[code & (root_size - 1)];
            let start = (link >> VALUE_SHIFT) as usize;
            let size = 1usize << (link >> CODE_SHIFT & 0x1F);
            (start + (code >> root), 1 << (length - root), start + size, length - root)
        };
        for slot in table[..last][first..].iter_mut().step_by(step) {
            *slot = (entry + own) | own << CODE_SHIFT;
        }
    }
    Ok(())
}

/// Clause 3.2.3: literals and matches up to the end of the block.
fn coded_block(
    bits: &mut Bits<'_>,
    output: &mut Output,
    literals: &Table,
    distances: &Table,
) -> Result<()> {
    loop {
        output.make_room(0)?;
        // `make_room` leaves some output for the loop even at the limit, and
        // checks the limit when that is used up.
        let is_done = if bits.has_plenty() {
            symbols::<false>(bits, output, literals, distances)?
        } else {
            symbols::<true>(bits, output, literals, distances)?
        };
        if is_done {
            return if output.length > output.limit { output.make_room(0) } else { Ok(()) };
        }
    }
}

/// Decode symbols until the block ends, which gives `true`, or until the
/// room in the output runs out. Without `CAREFUL` this also stops close to the
/// end of the input, and does not check whether there were enough bits.
fn symbols<const CAREFUL: bool>(
    bits: &mut Bits<'_>,
    output: &mut Output,
    literals: &Table,
    distances: &Table,
) -> Result<bool> {
    const LITERAL_MASK: u64 = (1 << LITERAL_BITS) - 1;
    const DISTANCE_MASK: u64 = (1 << DISTANCE_BITS) - 1;
    /// Drops the bits of `entry`.
    macro_rules! consume {
        ($bits:ident, $entry:expr) => {
            let drop = $entry & DROP;
            if CAREFUL {
                $bits.count = $bits.count.checked_sub(drop).ok_or_else(truncated)?;
            } else {
                $bits.count -= drop;
            }
            $bits.buffer >>= drop;
        };
    }
    /// The entry for the bits to come, through the second table if needed.
    macro_rules! entry {
        ($bits:ident, $table:ident, $mask:ident) => {{
            let mut entry = $table[($bits.buffer & $mask) as usize];
            if entry & LINK != 0 {
                consume!($bits, entry);
                let index = $bits.buffer as u32 & ((1 << (entry >> CODE_SHIFT & 0x1F)) - 1);
                entry = $table[((entry >> VALUE_SHIFT) + index) as usize % TABLE];
            }
            entry
        }};
    }
    /// The value of an entry together with its extra bits.
    macro_rules! value {
        ($bits:ident, $entry:expr) => {{
            let taken = $bits.buffer as u32 & ((1 << ($entry & DROP)) - 1);
            (($entry >> VALUE_SHIFT) + (taken >> ($entry >> CODE_SHIFT & 0x1F))) as usize
        }};
    }

    let mut at = output.length;
    let end = output.data.len() - ROOM;
    let data = &mut output.data[..];
    let is_done = loop {
        if at > end || (!CAREFUL && !bits.has_plenty()) {
            break false;
        }
        bits.refill();
        let mut entry = entry!(bits, literals, LITERAL_MASK);
        if entry & LITERAL != 0 {
            consume!(bits, entry);
            data[at] = (entry >> VALUE_SHIFT) as u8;
            at += 1;
            entry = entry!(bits, literals, LITERAL_MASK);
            if entry & LITERAL != 0 {
                consume!(bits, entry);
                data[at] = (entry >> VALUE_SHIFT) as u8;
                at += 1;
                entry = entry!(bits, literals, LITERAL_MASK);
                if entry & LITERAL != 0 {
                    consume!(bits, entry);
                    data[at] = (entry >> VALUE_SHIFT) as u8;
                    at += 1;
                    continue;
                }
            }
            // A length and a distance take up to 48 bits.
            bits.refill();
        }
        if entry & SPECIAL != 0 {
            if entry & END == 0 {
                return Err(broken("an unused code"));
            }
            consume!(bits, entry);
            break true;
        }
        let length = value!(bits, entry);
        consume!(bits, entry);
        let entry = entry!(bits, distances, DISTANCE_MASK);
        if entry & SPECIAL != 0 {
            return Err(broken("an unused distance code"));
        }
        let distance = value!(bits, entry);
        consume!(bits, entry);
        if distance > at {
            return Err(broken("a match from before the start"));
        }
        copy_match(data, at, distance, length);
        at += length;
    };
    output.length = at;
    Ok(is_done)
}

/// Repeat `length` bytes from `distance` back at `at`. Up to [`COPY`] bytes
/// after them may change.
#[inline(always)]
fn copy_match(data: &mut [u8], at: usize, distance: usize, length: usize) {
    let mut done = 0;
    if distance >= COPY {
        let window = &mut data[at - distance..at + length + COPY];
        while done < length {
            window.copy_within(done..done + COPY, distance + done);
            done += COPY;
        }
        return;
    }
    // The match overlaps itself, so it repeats its first bytes.
    let mut pattern = [0u8; COPY];
    pattern[..distance].copy_from_slice(&data[at - distance..at]);
    for i in distance..COPY {
        pattern[i] = pattern[i - distance];
    }
    let whole_periods = COPY - COPY % distance;
    let window = &mut data[at..at + length + COPY];
    while done < length {
        window[done..done + COPY].copy_from_slice(&pattern);
        done += whole_periods;
    }
}
