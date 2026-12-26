//! Making DEFLATE data (RFC 1951).
//!
//! Matches come from chains of earlier positions that begin with the same
//! bytes, and a match is given up when the next position has a longer one
//! (both as clause 4 of the RFC describes). A block ends where the data starts
//! to look different enough to pay for new codes, and is written in the
//! smallest of the three ways there are.

use super::codes::{
    DISTANCES, DISTANCE_CODES, END_OF_BLOCK, FIRST_LENGTH, FIXED_DISTANCES, FIXED_LITERALS,
    LENGTH_CODES, LENGTH_ORDER, LITERALS, MAX_BITS, MAX_LENGTH_BITS, MAX_MATCH, MIN_MATCH, WINDOW,
};
use super::lengths::{canonical_codes, code_lengths};

/// How much time to spend looking for a smaller result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Effort {
    /// Looks at a few earlier places only. About as small as level 2 of zlib.
    Fast,
    /// About as small as level 6 of zlib, its default.
    #[default]
    Normal,
    /// Looks almost everywhere. About as small as level 9 of zlib.
    Slow,
}

/// How hard to look for matches.
struct Search {
    /// Earlier positions to try.
    chain: u32,
    /// Try only a quarter of them when the match before is this long.
    good: usize,
    /// Do not try for a better match at the next position after one this
    /// long.
    lazy: usize,
    /// Stop looking after a match this long.
    nice: usize,
}

impl Search {
    fn new(effort: Effort) -> Search {
        match effort {
            Effort::Fast => Search { chain: 6, good: 8, lazy: 6, nice: 32 },
            Effort::Normal => Search { chain: 96, good: 8, lazy: 24, nice: 128 },
            Effort::Slow => Search { chain: 2048, good: 32, lazy: MAX_MATCH, nice: MAX_MATCH },
        }
    }
}

/// A match of three bytes takes about as many bits as three literals, unless
/// it is near.
const FAR_FOR_THREE: usize = 4096;

/// Symbols between two looks at whether a new block pays.
const STEP: usize = 4096;
/// Most symbols in a block.
const BLOCK: usize = 1 << 17;

/// `data` as a DEFLATE stream.
pub fn deflate(data: &[u8], effort: Effort) -> Vec<u8> {
    let mut out = BitWriter { bytes: Vec::with_capacity(data.len() / 2 + 16), buffer: 0, count: 0 };
    deflate_into(data, effort, &mut out);
    out.finish()
}

pub(super) fn deflate_into(data: &[u8], effort: Effort, out: &mut BitWriter) {
    let mut symbols = Symbols::new(data);
    let mut matcher = Matcher::new(data);
    let search = Search::new(effort);
    let mut at = 0;
    while at < data.len() {
        let mut here = matcher.find(at, &search, 0);
        while here.length >= MIN_MATCH && here.length < search.lazy {
            let next = matcher.find(at + 1, &search, here.length);
            if !next.is_better_than(&here) {
                break;
            }
            symbols.literal(data[at], out);
            at += 1;
            here = next;
        }
        if here.length < MIN_MATCH {
            symbols.literal(data[at], out);
            at += 1;
        } else {
            symbols.repeat(here, out);
            matcher.skip_to(at + here.length);
            at += here.length;
        }
    }
    symbols.finish(out);
}

#[derive(Debug, Clone, Copy)]
struct Match {
    /// 0 when nothing was found.
    length: usize,
    distance: usize,
}

impl Match {
    const NONE: Match = Match { length: 0, distance: 0 };

    /// Whether this match, one position later, is worth a literal more.
    fn is_better_than(&self, before: &Match) -> bool {
        if self.length <= before.length {
            return false;
        }
        // A longer distance has more extra bits. A byte more of match saves
        // about a literal, which pays for a good deal of them.
        let bits = |distance: usize| usize::BITS - distance.leading_zeros();
        (self.length - before.length) * 4 + 1 > bits(self.distance).saturating_sub(bits(before.distance)) as usize
    }
}

/// Finds matches. Positions with the same hash of their next bytes form a
/// chain, latest first.
struct Matcher<'a> {
    data: &'a [u8],
    /// Latest position with each hash of four bytes, plus 1.
    latest: Box<[u32; HASHES]>,
    /// The same for three bytes; only the latest one is known.
    latest_three: Box<[u32; THREE_HASHES]>,
    /// The position before with the same hash of four bytes, plus 1, for each
    /// of the last positions.
    before: Box<[u32; WINDOW]>,
    /// The next position to enter.
    next: usize,
}

const HASH_BITS: u32 = 15;
const HASHES: usize = 1 << HASH_BITS;
const THREE_HASH_BITS: u32 = 13;
const THREE_HASHES: usize = 1 << THREE_HASH_BITS;

impl<'a> Matcher<'a> {
    fn new(data: &'a [u8]) -> Self {
        assert!(data.len() < u32::MAX as usize, "4 GB do not fit into one call");
        Matcher {
            data,
            latest: Box::new([0; HASHES]),
            latest_three: Box::new([0; THREE_HASHES]),
            before: Box::new([0; WINDOW]),
            next: 0,
        }
    }

    /// Enter a position, and return the latest earlier ones with the same
    /// next four and three bytes, plus 1.
    #[inline(always)]
    fn enter(&mut self, at: usize) -> (u32, u32) {
        // The odd number is near 2^32 divided by the golden ratio (Knuth's
        // multiplicative hashing).
        const MULTIPLIER: u32 = 0x9E37_79B1;
        let Some(bytes) = self.data[at..].first_chunk::<4>() else { return (0, 0) };
        let four = u32::from_le_bytes(*bytes);
        let hash = (four.wrapping_mul(MULTIPLIER) >> (32 - HASH_BITS)) as usize;
        let hash_three = ((four << 8).wrapping_mul(MULTIPLIER) >> (32 - THREE_HASH_BITS)) as usize;
        let own = at as u32 + 1;
        let latest = std::mem::replace(&mut self.latest[hash], own);
        self.before[at % WINDOW] = latest;
        (latest, std::mem::replace(&mut self.latest_three[hash_three], own))
    }

    /// Enter all positions before `at`.
    fn skip_to(&mut self, at: usize) {
        for position in self.next..at {
            self.enter(position);
        }
        self.next = self.next.max(at);
    }

    /// The longest match at `at` that is longer than `beat`.
    fn find(&mut self, at: usize, search: &Search, beat: usize) -> Match {
        self.skip_to(at);
        if self.data.len() - at.min(self.data.len()) < MIN_MATCH + 1 {
            return Match::NONE;
        }
        let (mut candidate, three) = self.enter(at);
        self.next = at + 1;

        let (past, here) = self.data.split_at(at);
        let here = &here[..here.len().min(MAX_MATCH)];
        let mut best = Match { length: beat, distance: 0 };
        let oldest = at.saturating_sub(WINDOW) as u32 + 1;
        if beat < MIN_MATCH && three >= oldest {
            let start = three as usize - 1;
            if at - start <= FAR_FOR_THREE && self.data[start..start + 3] == here[..3] {
                best = Match { length: MIN_MATCH, distance: at - start };
            }
        }
        let mut chain = if beat >= search.good { search.chain / 4 } else { search.chain };
        let nice = search.nice.min(here.len());
        // Only a candidate that agrees in the last byte of a longer match can
        // give one.
        while candidate >= oldest && best.length < here.len() {
            let start = candidate as usize - 1;
            let wanted = best.length;
            if self.data[start + wanted] == here[wanted] {
                let length = common_length(&self.data[start..], here);
                if length > best.length {
                    best = Match { length, distance: past.len() - start };
                    if length >= nice {
                        break;
                    }
                }
            }
            chain -= 1;
            if chain == 0 {
                break;
            }
            candidate = self.before[start % WINDOW];
            if candidate as usize > start {
                // The entry is of a later position that took its place.
                break;
            }
        }
        if best.distance == 0 {
            return Match::NONE;
        }
        best
    }
}

/// How many bytes at the start of `here` are the same in `there`, which is at
/// least as long.
#[inline(always)]
fn common_length(there: &[u8], here: &[u8]) -> usize {
    let mut length = 0;
    for (a, b) in there.as_chunks::<8>().0.iter().zip(here.as_chunks::<8>().0) {
        let difference = u64::from_le_bytes(*a) ^ u64::from_le_bytes(*b);
        if difference != 0 {
            return length + difference.trailing_zeros() as usize / 8;
        }
        length += 8;
    }
    let rest = here[length..].iter().zip(&there[length..]);
    length + rest.take_while(|(a, b)| a == b).count()
}

/// `LENGTH_CODE[length - 3]` is the code of a match length, less 257.
static LENGTH_CODE: [u8; MAX_MATCH - MIN_MATCH + 1] = {
    let mut table = [0u8; MAX_MATCH - MIN_MATCH + 1];
    let mut code = 0;
    while code < LENGTH_CODES.len() {
        let mut length = LENGTH_CODES[code].0 as usize;
        while length <= MAX_MATCH {
            table[length - MIN_MATCH] = code as u8;
            length += 1;
        }
        code += 1;
    }
    table
};

/// The code of a distance. Each pair of codes covers a power of two.
#[inline(always)]
fn distance_code(distance: usize) -> usize {
    let distance = distance as u32 - 1;
    if distance < 4 {
        return distance as usize;
    }
    let top = 31 - distance.leading_zeros();
    (2 * top + (distance >> (top - 1) & 1)) as usize
}

/// How often each symbol occurs.
#[derive(Clone)]
struct Counts {
    literals: [u32; LITERALS],
    distances: [u32; DISTANCES],
}

impl Counts {
    const NONE: Counts = Counts { literals: [0; LITERALS], distances: [0; DISTANCES] };

    fn add(&mut self, other: &Counts) {
        let pairs = self.literals.iter_mut().zip(&other.literals);
        for (own, other) in pairs.chain(self.distances.iter_mut().zip(&other.distances)) {
            *own += other;
        }
    }

    /// About how many bits these symbols and their codes take: the entropy,
    /// and a few bits for each code length.
    fn cost(&self) -> f32 {
        entropy(&self.literals) + entropy(&self.distances)
    }
}

/// Bits of a perfect code for these symbols, and of its table.
fn entropy(counts: &[u32]) -> f32 {
    /// What one code length costs in the block header, about.
    const TABLE_BITS: f32 = 4.0;
    let total: u32 = counts.iter().sum();
    if total == 0 {
        return 0.0;
    }
    let all = (total as f32).log2();
    counts
        .iter()
        .filter(|&&count| count > 0)
        .map(|&count| count as f32 * (all - (count as f32).log2()) + TABLE_BITS)
        .sum()
}

/// The symbols of the block being made, and the input they stand for.
struct Symbols<'a> {
    data: &'a [u8],
    /// A literal, or a distance in the upper and a length in the lower half.
    symbols: Vec<u32>,
    /// Where the block starts in the input, where the symbols end, and where
    /// both stood at the last look.
    start: usize,
    end: usize,
    /// Counts up to the last look, and since.
    counts: Counts,
    latest: Counts,
    /// The number of symbols, and the end of the input, at the last look.
    looked: (usize, usize),
}

impl<'a> Symbols<'a> {
    fn new(data: &'a [u8]) -> Self {
        Symbols {
            data,
            symbols: Vec::with_capacity(BLOCK.min(data.len()) + 1),
            start: 0,
            end: 0,
            counts: Counts::NONE,
            latest: Counts::NONE,
            looked: (0, 0),
        }
    }

    #[inline(always)]
    fn literal(&mut self, byte: u8, out: &mut BitWriter) {
        self.latest.literals[usize::from(byte)] += 1;
        self.end += 1;
        self.push(u32::from(byte), out);
    }

    #[inline(always)]
    fn repeat(&mut self, found: Match, out: &mut BitWriter) {
        let code = usize::from(LENGTH_CODE[found.length - MIN_MATCH]);
        self.latest.literals[FIRST_LENGTH + code] += 1;
        self.latest.distances[distance_code(found.distance)] += 1;
        self.end += found.length;
        self.push((found.distance as u32) << 16 | found.length as u32, out);
    }

    #[inline(always)]
    fn push(&mut self, symbol: u32, out: &mut BitWriter) {
        self.symbols.push(symbol);
        if self.symbols.len() - self.looked.0 == STEP {
            self.look(out);
        }
    }

    /// Write what was there at the last look as a block of its own, if the
    /// symbols since are too different, or too many.
    fn look(&mut self, out: &mut BitWriter) {
        let mut both = self.counts.clone();
        both.add(&self.latest);
        let (count, end) = self.looked;
        let splits = both.cost() > self.counts.cost() + self.latest.cost() + 100.0;
        if count > 0 && (splits || self.symbols.len() >= BLOCK) {
            let data = &self.data[self.start..end];
            write_block(&self.symbols[..count], &mut self.counts, data, false, out);
            self.symbols.drain(..count);
            self.start = end;
            self.counts = self.latest.clone();
        } else {
            self.counts = both;
        }
        self.latest = Counts::NONE;
        self.looked = (self.symbols.len(), self.end);
    }

    fn finish(mut self, out: &mut BitWriter) {
        self.look(out);
        write_block(&self.symbols, &mut self.counts, &self.data[self.start..], true, out);
    }
}

/// Write one block in the smallest way. `counts` belongs to `symbols`, which
/// stand for `data`.
fn write_block(
    symbols: &[u32],
    counts: &mut Counts,
    data: &[u8],
    is_last: bool,
    out: &mut BitWriter,
) {
    counts.literals[END_OF_BLOCK] += 1;
    let mut literal_lengths = code_lengths_of_two(&counts.literals, MAX_BITS);
    let mut distance_lengths = code_lengths_of_two(&counts.distances, MAX_BITS);
    let header = Header::new(&literal_lengths, &distance_lengths);

    let extra_bits = |counts: &[u32], extra: &mut dyn Iterator<Item = u8>| -> usize {
        counts.iter().zip(extra).map(|(&count, bits)| count as usize * usize::from(bits)).sum()
    };
    let extra = extra_bits(&counts.literals[FIRST_LENGTH..], &mut LENGTH_CODES.iter().map(|c| c.1))
        + extra_bits(&counts.distances, &mut DISTANCE_CODES.iter().map(|c| c.1));
    let coded = |literals: &[u8], distances: &[u8]| {
        extra
            + extra_bits(&counts.literals, &mut literals.iter().copied())
            + extra_bits(&counts.distances, &mut distances.iter().copied())
    };
    let dynamic = header.bits() + coded(&literal_lengths, &distance_lengths);
    let fixed = coded(&FIXED_LITERALS, &FIXED_DISTANCES);
    // Each stored block has a header of three bits, up to seven to the next
    // whole byte, and two lengths.
    let stored = data.len().div_ceil(MAX_STORED).max(1) * (3 + 7 + 32) + 8 * data.len();

    if stored <= dynamic.min(fixed) {
        write_stored(data, is_last, out);
        return;
    }
    out.put(u64::from(is_last), 1);
    if fixed <= dynamic {
        out.put(1, 2);
        // The codes that never occur still take their place among the others.
        literal_lengths = FIXED_LITERALS.to_vec();
        distance_lengths = FIXED_DISTANCES.to_vec();
    } else {
        out.put(2, 2);
        header.write(out);
    }
    write_symbols(symbols, &literal_lengths, &distance_lengths, out);
}

/// The most bytes of one stored block.
const MAX_STORED: usize = 0xFFFF;

fn write_stored(data: &[u8], is_last: bool, out: &mut BitWriter) {
    let mut blocks = data.chunks(MAX_STORED).peekable();
    if data.is_empty() {
        out.stored(&[], is_last);
    }
    while let Some(block) = blocks.next() {
        out.stored(block, is_last && blocks.peek().is_none());
    }
}

/// As [`code_lengths`], with at least two codes: not every program accepts a
/// code with only one.
fn code_lengths_of_two(counts: &[u32], limit: usize) -> Vec<u8> {
    let mut counts = counts.to_vec();
    for symbol in 0..2 {
        if counts.iter().filter(|&&count| count > 0).count() < 2 {
            counts[symbol] = counts[symbol].max(1);
        }
    }
    code_lengths(&counts, limit)
}

/// The code of each symbol, first bit lowest, and its length.
fn reversed_codes(lengths: &[u8]) -> Vec<(u16, u8)> {
    let codes = canonical_codes(lengths);
    codes
        .iter()
        .zip(lengths)
        .map(|(code, &length)| (code.reverse_bits().unbounded_shr(16 - u32::from(length)), length))
        .collect()
}

/// The code lengths of a dynamic block, as clause 3.2.7 stores them.
struct Header {
    literal_count: usize,
    distance_count: usize,
    /// How many lengths of the code length code are stored.
    length_count: usize,
    /// Symbols of the code length code, each with its extra bits.
    symbols: Vec<(u8, u8)>,
    lengths: Vec<u8>,
}

/// Extra bits of a symbol of the code length code.
fn repeat_bits(symbol: u8) -> u32 {
    match symbol {
        16 => 2,
        17 => 3,
        18 => 7,
        _ => 0,
    }
}

impl Header {
    fn new(literals: &[u8], distances: &[u8]) -> Header {
        let used = |lengths: &[u8], least: usize| {
            lengths.iter().rposition(|&length| length > 0).map_or(least, |last| least.max(last + 1))
        };
        let (literal_count, distance_count) = (used(literals, FIRST_LENGTH), used(distances, 1));
        let all = [&literals[..literal_count], &distances[..distance_count]].concat();
        let mut symbols = Vec::new();
        for run in all.chunk_by(|a, b| a == b) {
            let (length, mut left) = (run[0], run.len());
            if length == 0 {
                while left >= 11 {
                    let count = left.min(138);
                    symbols.push((18, (count - 11) as u8));
                    left -= count;
                }
                if left >= 3 {
                    symbols.push((17, (left - 3) as u8));
                    left = 0;
                }
            } else {
                symbols.push((length, 0));
                left -= 1;
                while left >= 3 {
                    let count = left.min(6);
                    symbols.push((16, (count - 3) as u8));
                    left -= count;
                }
            }
            symbols.extend(std::iter::repeat_n((length, 0), left));
        }
        let mut counts = [0u32; 19];
        for &(symbol, _) in &symbols {
            counts[usize::from(symbol)] += 1;
        }
        let lengths = code_lengths_of_two(&counts, MAX_LENGTH_BITS);
        let length_count = LENGTH_ORDER
            .iter()
            .rposition(|&symbol| lengths[symbol] > 0)
            .map_or(4, |last| (last + 1).max(4));
        Header { literal_count, distance_count, length_count, symbols, lengths }
    }

    fn bits(&self) -> usize {
        let symbol_bits = |&(symbol, _): &(u8, u8)| {
            usize::from(self.lengths[usize::from(symbol)]) + repeat_bits(symbol) as usize
        };
        5 + 5 + 4 + 3 * self.length_count + self.symbols.iter().map(symbol_bits).sum::<usize>()
    }

    fn write(&self, out: &mut BitWriter) {
        out.put((self.literal_count - 257) as u64, 5);
        out.put((self.distance_count - 1) as u64, 5);
        out.put((self.length_count - 4) as u64, 4);
        for &symbol in &LENGTH_ORDER[..self.length_count] {
            out.put(u64::from(self.lengths[symbol]), 3);
        }
        let codes = reversed_codes(&self.lengths);
        for &(symbol, extra) in &self.symbols {
            let (code, length) = codes[usize::from(symbol)];
            out.put(u64::from(code), u32::from(length));
            out.put(u64::from(extra), repeat_bits(symbol));
        }
    }
}

fn write_symbols(symbols: &[u32], literals: &[u8], distances: &[u8], out: &mut BitWriter) {
    let mut literal_codes = [(0u16, 0u8); 512];
    let codes = reversed_codes(literals);
    literal_codes[..codes.len()].copy_from_slice(&codes);
    let mut distance_codes = [(0u16, 0u8); 32];
    let codes = reversed_codes(distances);
    distance_codes[..codes.len()].copy_from_slice(&codes);
    for &symbol in symbols {
        let (distance, value) = ((symbol >> 16) as usize, (symbol & 0x1FF) as usize);
        if distance == 0 {
            let (code, bits) = literal_codes[value];
            out.put(u64::from(code), u32::from(bits));
            continue;
        }
        // A match takes 48 bits at most.
        let length_code = usize::from(LENGTH_CODE[value - MIN_MATCH]);
        let (base, extra) = LENGTH_CODES[length_code];
        let (code, bits) = literal_codes[FIRST_LENGTH + length_code];
        let mut all = u64::from(code) | ((value - usize::from(base)) as u64) << bits;
        let mut count = u32::from(bits + extra);
        let distance_code = distance_code(distance);
        let (base, extra) = DISTANCE_CODES[distance_code];
        let (code, bits) = distance_codes[distance_code];
        all |= u64::from(code) << count;
        count += u32::from(bits);
        all |= ((distance - usize::from(base)) as u64) << count;
        out.put(all, count + u32::from(extra));
    }
    let (code, bits) = literal_codes[END_OF_BLOCK];
    out.put(u64::from(code), u32::from(bits));
}

/// Writes bits from the lowest of each byte on.
pub(super) struct BitWriter {
    pub(super) bytes: Vec<u8>,
    buffer: u64,
    /// Bits in the buffer, never 8 or more between two calls.
    count: u32,
}

impl BitWriter {
    pub(super) fn after(bytes: Vec<u8>) -> BitWriter {
        BitWriter { bytes, buffer: 0, count: 0 }
    }

    /// Append the lowest `bits` bits of `value`, at most 56. The others must
    /// be 0.
    #[inline(always)]
    fn put(&mut self, value: u64, bits: u32) {
        self.buffer |= value << self.count;
        self.count += bits;
        let whole = (self.count / 8) as usize;
        self.bytes.extend_from_slice(&self.buffer.to_le_bytes());
        self.bytes.truncate(self.bytes.len() - 8 + whole);
        self.buffer = self.buffer.unbounded_shr(8 * whole as u32);
        self.count %= 8;
    }

    /// Append a stored block (clause 3.2.4).
    fn stored(&mut self, data: &[u8], is_last: bool) {
        self.put(u64::from(is_last), 3);
        if self.count > 0 {
            self.put(0, 8 - self.count);
        }
        let length = data.len() as u16;
        self.bytes.extend_from_slice(&length.to_le_bytes());
        self.bytes.extend_from_slice(&(!length).to_le_bytes());
        self.bytes.extend_from_slice(data);
    }

    /// The bytes, with zeros after the last bit.
    pub(super) fn finish(mut self) -> Vec<u8> {
        if self.count > 0 {
            self.put(0, 8 - self.count);
        }
        self.bytes
    }
}
