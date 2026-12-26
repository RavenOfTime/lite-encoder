//! What quantised lines cost in the format's Huffman tables, and the best
//! tables and regions for them (ISO/IEC 11172-3 sections 2.4.2.7 and 2.4.3.4.6
//! and table B.7).

use std::sync::OnceLock;

use crate::codec::sound_coding::bits::BitWriter;
use crate::avx2::{self, Kernel};
use crate::codec::mp3::bands::{Layouts, LINES};
use crate::codec::mp3::huffman::{pair_code, LINBITS};
use crate::codec::mp3::huffman_tables::{COUNT1_A, COUNT1_B};
use crate::codec::mp3::side_info::{BlockType, Granule};

/// Tables for pairs that differ in their codes. The last two stand for eight
/// tables each, which differ in how many bits an escaped value has.
pub(super) const BOOKS: usize = 16;
const TABLES: [u8; BOOKS] = [0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 24];
/// The first book with escapes.
const ESCAPING: usize = 14;
/// What a pair that a book can't hold costs in it. Sums saturate.
const IMPOSSIBLE: u16 = 20_000;
/// Values from here on are escaped.
const ESCAPE: i32 = 15;
/// Bands of a long granule that the first two regions can end after.
const REGION_0: usize = 16;
const REGION_1: usize = 8;

/// Bits of a pair in every book.
pub(super) type Books = [u16; BOOKS];

struct Costs {
    /// By the magnitudes, up to 15 each: the first times 16 plus the second.
    /// Signs are counted, bits of escaped values are not.
    pairs: [Books; 256],
    /// Four values of 0 or 1 in both of their tables, signs counted.
    quads: [[u8; 2]; 16],
}

fn costs() -> &'static Costs {
    static COSTS: OnceLock<Costs> = OnceLock::new();
    COSTS.get_or_init(|| {
        let signs = |i: usize| u16::from(i >> 4 != 0) + u16::from(i & 15 != 0);
        let mut pairs = [[IMPOSSIBLE; BOOKS]; 256];
        pairs[0][0] = 0;
        for (book, &table) in TABLES.iter().enumerate() {
            let Some((code, size)) = pair_code(table) else { continue };
            for (i, row) in pairs.iter_mut().enumerate() {
                let (x, y) = (i >> 4, i & 15);
                if x < size && y < size {
                    row[book] = u16::from(code[x * size + y].0) + signs(i);
                }
            }
        }
        let quads = std::array::from_fn(|i| [&COUNT1_A, &COUNT1_B].map(|code| code[i].0 + (i as u8).count_ones() as u8));
        Costs { pairs, quads }
    })
}

#[inline(always)]
fn index(x: i32, y: i32) -> usize {
    ((x.min(ESCAPE) << 4 | y.min(ESCAPE)) & 0xff) as usize
}

/// The bits of pairs of magnitudes in one table.
pub(super) struct PairBits {
    pairs: &'static [Books; 256],
    book: usize,
    /// Bits of an escaped value.
    extra: u32,
    /// The largest value the table holds.
    most: i32,
}

impl PairBits {
    #[inline(always)]
    pub(super) fn new(table: u8) -> PairBits {
        let pairs = &costs().pairs;
        if table < 16 {
            // Smaller tables know from their rows what they can't hold.
            return PairBits { pairs, book: BOOK_OF[usize::from(table)], extra: 0, most: ESCAPE };
        }
        let extra = LINBITS[usize::from(table) - 16];
        PairBits { pairs, book: if table >= 24 { ESCAPING + 1 } else { ESCAPING }, extra, most: ESCAPE + (1 << extra) - 1 }
    }

    /// More than any real number if the table doesn't hold the pair.
    #[inline(always)]
    pub(super) fn of(&self, x: i32, y: i32) -> u32 {
        let bits = u32::from(self.pairs[index(x, y)][self.book % BOOKS]);
        if x < ESCAPE && y < ESCAPE {
            return bits;
        }
        let over = if x.max(y) > self.most { u32::from(IMPOSSIBLE) } else { 0 };
        bits + (u32::from(x >= ESCAPE) + u32::from(y >= ESCAPE)) * self.extra + over
    }
}

/// Bits of every group of four values of 0 or 1 in one of the two tables.
pub(super) fn quad_bits(second: bool) -> [u8; 16] {
    costs().quads.map(|bits| bits[usize::from(second)])
}

/// Magnitudes of a stretch of lines, looked at in every way they can be coded.
#[derive(Clone, Copy, Debug)]
pub(super) struct Tally {
    /// Bits in each book, bits of escaped values left out.
    pub books: Books,
    /// Values that need them.
    pub escapes: u16,
    pub largest: u16,
    /// Bits in the two tables for groups of four, if no value is above 1.
    pub quads: [u16; 2],
}

impl Tally {
    pub(super) const EMPTY: Tally = Tally { books: [0; BOOKS], escapes: 0, largest: 0, quads: [0; 2] };

    /// The bits in one table, or `None` if it can't hold the values.
    #[inline(always)]
    pub(super) fn bits(&self, table: u8) -> Option<u32> {
        let largest = i32::from(self.largest);
        if table >= 16 {
            let extra = LINBITS[usize::from(table) - 16];
            let book = if table >= 24 { ESCAPING + 1 } else { ESCAPING };
            return (largest < ESCAPE + (1 << extra)).then(|| u32::from(self.books[book]) + u32::from(self.escapes) * extra);
        }
        let book = BOOK_OF[usize::from(table)];
        let bits = self.books[book];
        (bits < IMPOSSIBLE && largest <= ESCAPE).then_some(u32::from(bits))
    }

    /// The fewest bits any table takes.
    #[inline(always)]
    pub(super) fn fewest(&self) -> u32 {
        let mut least = u16::MAX;
        for &bits in &self.books[..if self.escapes == 0 { BOOKS } else { ESCAPING }] {
            least = if bits < least { bits } else { least };
        }
        if self.escapes == 0 {
            return u32::from(least);
        }
        let mut least = if i32::from(self.largest) > ESCAPE { u32::MAX } else { u32::from(least) };
        for first in [16u8, 24] {
            least = least.min(self.escaped(first).1);
        }
        least
    }

    /// The best of the eight tables from `first` on, and its bits.
    #[inline(always)]
    fn escaped(&self, first: u8) -> (u8, u32) {
        let mut table = first;
        while table < first + 7 && i32::from(self.largest) >= ESCAPE + (1 << LINBITS[usize::from(table) - 16]) {
            table += 1;
        }
        let bits = u32::from(self.books[ESCAPING + usize::from(first == 24)]);
        (table, bits + u32::from(self.escapes) * LINBITS[usize::from(table) - 16])
    }

    /// The table that takes the fewest bits.
    fn best(&self) -> u8 {
        if self.largest == 0 {
            return 0;
        }
        let mut best = (0, u32::MAX);
        if i32::from(self.largest) <= ESCAPE {
            for (&table, &bits) in TABLES[..ESCAPING].iter().zip(&self.books) {
                if u32::from(bits) < best.1 {
                    best = (table, u32::from(bits));
                }
            }
        }
        for first in [16u8, 24] {
            let (table, bits) = self.escaped(first);
            if bits < best.1 {
                best = (table, bits);
            }
        }
        best.0
    }
}

/// The book of tables 0 to 15. Tables 4 and 14 don't exist.
const BOOK_OF: [usize; 16] = [0, 1, 2, 3, 0, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 13];

/// Count the bits of an even number of magnitudes.
#[inline(always)]
pub(super) fn tally(q: &[i32]) -> Tally {
    let costs = costs();
    let mut out = Tally::EMPTY;
    let mut indices = [0u8; LINES / 2];
    for (at, pair) in indices.iter_mut().zip(q.as_chunks::<2>().0) {
        *at = index(pair[0], pair[1]) as u8;
    }
    for &at in &indices[..q.len() / 2] {
        for (sum, bits) in out.books.iter_mut().zip(&costs.pairs[usize::from(at)]) {
            *sum = sum.saturating_add(*bits);
        }
    }
    let largest = q.iter().fold(0, |largest, &q| if q > largest { q } else { largest });
    out.largest = largest as u16;
    if largest >= ESCAPE {
        out.escapes = q.iter().filter(|&&v| v >= ESCAPE).count() as u16;
    }
    if largest <= 1 {
        let (fours, rest) = q.as_chunks::<4>();
        let mut twice = [0u16; 2];
        let mut add = |i: i32, times: u16| {
            for (sum, &bits) in twice.iter_mut().zip(&costs.quads[(i & 15) as usize]) {
                *sum += times * u16::from(bits);
            }
        };
        for four in fours {
            add(four[0] << 3 | four[1] << 2 | four[2] << 1 | four[3], 2);
        }
        if let [x, y] = rest {
            // Half of a group; the other half is taken to be alike.
            add(5 * (x << 1 | y), 1);
        }
        out.quads = twice.map(|bits| bits.div_ceil(2));
    } else {
        out.quads = [IMPOSSIBLE; 2];
    }
    out
}

/// How a granule's lines are coded.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Coding {
    /// Pairs of lines before the groups of four.
    pub big_values: usize,
    /// Groups of four; all lines after them are 0.
    pub quads: usize,
    /// `region0_count` and `region1_count`, for long windows between others.
    pub regions: Option<(usize, usize)>,
    pub tables: [u8; 3],
    /// Whether the groups use the second of their two tables.
    pub second_quads: bool,
    pub bits: u32,
}

impl Coding {
    /// The table a line is coded in; `None` from the groups of four on.
    pub(super) fn table_at(&self, line: usize, starts: (usize, usize)) -> Option<u8> {
        (line < 2 * self.big_values).then(|| self.tables[usize::from(line >= starts.0) + usize::from(line >= starts.1)])
    }
}

/// The first lines of the second and the third region.
pub(super) fn region_starts(layouts: &Layouts, block: BlockType, coding: &Coding) -> (usize, usize) {
    layouts.region_starts(&Granule { block, regions: coding.regions, ..Granule::default() })
}

/// The best way to code the magnitudes of a granule.
pub(super) fn best_coding(q: &[i32; LINES], block: BlockType, layouts: &Layouts) -> Coding {
    avx2::run(BestCoding { q, block, layouts })
}

struct BestCoding<'a> {
    q: &'a [i32; LINES],
    block: BlockType,
    layouts: &'a Layouts,
}

impl Kernel for BestCoding<'_> {
    type Output = Coding;

    #[inline(always)]
    fn run(self) -> Coding {
        let BestCoding { q, block, layouts } = self;
        let costs = costs();
        let end = q.iter().rposition(|&v| v != 0).map_or(0, |last| (last + 2) & !1);
        // Groups of four go down from the end, or from two lines above it.
        let mut best = Coding { bits: u32::MAX, ..Coding::default() };
        for end in [end, end + 2] {
            if end > LINES {
                break;
            }
            let mut start = end;
            let mut bits = [0u32; 2];
            while start >= 4 {
                let four = &q[start - 4..start];
                if four[0] | four[1] | four[2] | four[3] > 1 {
                    break;
                }
                let i = (four[0] << 3 | four[1] << 2 | four[2] << 1 | four[3]) as usize;
                for (sum, &more) in bits.iter_mut().zip(&costs.quads[i & 15]) {
                    *sum += u32::from(more);
                }
                start -= 4;
            }
            // Fewer big values, or as many for fewer bits.
            let bits_of_quads = bits[0].min(bits[1]);
            if (start, bits_of_quads) < (2 * best.big_values, best.bits) || best.bits == u32::MAX {
                best = Coding { big_values: start / 2, quads: (end - start) / 4, second_quads: bits[1] < bits[0], bits: bits_of_quads, ..best };
            }
        }
        split_regions(q, block, layouts, &mut best);
        best
    }
}

/// Choose the regions and tables of the big values, and add their bits.
#[inline(always)]
fn split_regions(q: &[i32; LINES], block: BlockType, layouts: &Layouts, coding: &mut Coding) {
    let end = 2 * coding.big_values;
    if block != BlockType::Long {
        let (second, _) = region_starts(layouts, block, coding);
        for (table, lines) in coding.tables.iter_mut().zip([0..second, second..LINES]) {
            let tally = tally(&q[lines.start.min(end)..lines.end.min(end)]);
            *table = tally.best();
            coding.bits += tally.fewest();
        }
        return;
    }
    let bands = &layouts.of(&Granule::default()).bands;
    let mut tallies = [Tally::EMPTY; 22];
    let mut used = 0;
    for (tally_of, band) in tallies.iter_mut().zip(bands) {
        if band.start >= end {
            break;
        }
        *tally_of = tally(&q[band.start..(band.start + band.width).min(end)]);
        used += 1;
    }
    // What the third region costs, by the band it starts with.
    let mut third = [0u32; 23];
    let mut sum = Tally::EMPTY;
    for band in (0..used).rev() {
        add(&mut sum, &tallies[band]);
        third[band] = sum.fewest();
    }
    let mut best = u32::MAX;
    let mut regions = (0, 0);
    let mut first = Tally::EMPTY;
    for r0 in 0..REGION_0.min(used.max(1)) {
        add(&mut first, &tallies[r0]);
        let bits_0 = first.fewest();
        if bits_0 >= best {
            break;
        }
        let mut second = Tally::EMPTY;
        for r1 in 0..REGION_1 {
            if let Some(more) = tallies[..used].get(r0 + 1 + r1) {
                add(&mut second, more);
            }
            let bits_1 = second.fewest();
            if bits_0 + bits_1 >= best {
                break;
            }
            let bits = bits_0 + bits_1 + third[(r0 + r1 + 2).min(22)];
            if bits < best {
                best = bits;
                regions = (r0, r1);
            }
            if r0 + r1 + 2 > used {
                // All in already.
                break;
            }
        }
    }
    let ends = [0, regions.0 + 1, regions.0 + regions.1 + 2, used.max(regions.0 + regions.1 + 2)].map(|end| end.min(used));
    for (table, region) in coding.tables.iter_mut().zip(ends.windows(2)) {
        let mut sum = Tally::EMPTY;
        for more in &tallies[region[0]..region[1]] {
            add(&mut sum, more);
        }
        *table = sum.best();
    }
    coding.regions = Some(regions);
    coding.bits += best;
}

#[inline(always)]
fn add(sum: &mut Tally, more: &Tally) {
    for (sum, more) in sum.books.iter_mut().zip(&more.books) {
        *sum = sum.saturating_add(*more);
    }
    sum.escapes += more.escapes;
    sum.largest = sum.largest.max(more.largest);
}

/// Write the lines of a granule as `coding` says. `values` gives the signs.
pub(super) fn write_lines(w: &mut BitWriter, q: &[i32; LINES], values: &[f32; LINES], coding: &Coding, starts: (usize, usize)) {
    let end = 2 * coding.big_values;
    let regions = [0..starts.0.min(end), starts.0.min(end)..starts.1.min(end), starts.1.min(end)..end];
    let sign = |line: usize| u32::from(values[line] < 0.0);
    for (lines, &table) in regions.into_iter().zip(&coding.tables) {
        let Some((code, size)) = pair_code(table) else { continue };
        let extra = if table >= 16 { LINBITS[usize::from(table) - 16] } else { 0 };
        for first in lines.step_by(2) {
            let (x, y) = (q[first], q[first + 1]);
            let (length, word) = code[x.min(ESCAPE) as usize * size + y.min(ESCAPE) as usize];
            w.put(u32::from(word), u32::from(length));
            for (line, value) in [(first, x), (first + 1, y)] {
                if value >= ESCAPE && extra > 0 {
                    w.put((value - ESCAPE) as u32, extra);
                }
                if value > 0 {
                    w.put(sign(line), 1);
                }
            }
        }
    }
    let code = if coding.second_quads { &COUNT1_B } else { &COUNT1_A };
    for first in (end..end + 4 * coding.quads).step_by(4) {
        let four = &q[first..first + 4];
        let (length, word) = code[four.iter().fold(0, |i, &v| i << 1 | (v & 1) as usize)];
        w.put(u32::from(word), u32::from(length));
        for (i, &value) in four.iter().enumerate() {
            if value != 0 {
                w.put(sign(first + i), 1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::mp3::bits::BitReader;
    use crate::codec::mp3::huffman::read_lines;
    use crate::codec::mp3::bands::layouts;
    use crate::codec::mp3::FrameHeader;

    fn random(state: &mut u32) -> u32 {
        *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        *state >> 8
    }

    /// Magnitudes and signs that fall with the frequency from up to `largest`
    /// down to 0 at `end`.
    fn granule(state: &mut u32, largest: f64, end: usize) -> ([i32; LINES], [f32; LINES]) {
        let mut q = [0; LINES];
        for (line, q) in q[..end].iter_mut().enumerate() {
            let most = (largest + 1.0).powf(1.0 - line as f64 / LINES as f64) - 0.5;
            *q = (f64::from(random(state)) / f64::from(1 << 24) * (most + 1.0)) as i32;
        }
        (q, q.map(|v| if random(state).is_multiple_of(2) { v as f32 } else { -v as f32 }))
    }

    fn all_layouts() -> &'static Layouts {
        layouts(&FrameHeader::parse(&[0xff, 0xfb, 0x90, 0x40]).unwrap())
    }

    /// What is written has the length that was worked out for it, and the
    /// decoder reads the same values back.
    #[test]
    fn the_decoder_reads_what_is_written() {
        let layouts = all_layouts();
        let mut state = 1;
        let mut tables = [false; 32];
        for largest in [0.0, 0.6, 1.0, 1.5, 2.0, 3.0, 5.0, 7.0, 12.0, 15.0, 17.0, 40.0, 150.0, 700.0, 3000.0, 8206.0] {
            for end in [0, 1, 2, 3, 5, 100, 301, 574, 575, 576] {
                for block in [BlockType::Long, BlockType::Start, BlockType::Short, BlockType::Stop] {
                    let (q, values) = granule(&mut state, largest, end);
                    let coding = best_coding(&q, block, layouts);
                    let starts = region_starts(layouts, block, &coding);
                    let mut w = BitWriter::new();
                    write_lines(&mut w, &q, &values, &coding, starts);
                    let length = w.bit_length();
                    assert_eq!(length, coding.bits as usize, "{block:?} up to {largest}: {coding:?}");
                    let side = Granule {
                        part2_3_length: length,
                        big_values: coding.big_values,
                        block,
                        table_select: coding.tables,
                        regions: coding.regions,
                        count1table_select: coding.second_quads,
                        ..Granule::default()
                    };
                    let bytes = w.finish();
                    let mut lines = [0; LINES];
                    read_lines(&mut BitReader::new(&bytes), length, &side, starts, &mut lines).unwrap();
                    assert_eq!(lines.map(|v| v as f32), values.map(|v| v + 0.0), "{block:?} up to {largest}, {end} lines");
                    for (region, &table) in coding.tables.iter().enumerate() {
                        tables[usize::from(table)] |= region < 2 || block == BlockType::Long;
                    }
                }
            }
        }
        let used = tables.iter().filter(|&&used| used).count();
        assert!(used >= 24, "only {used} tables were ever best: {tables:?}");
    }

    /// No other regions and tables would have taken fewer bits.
    #[test]
    fn nothing_beats_the_best_coding() {
        let layouts = all_layouts();
        let mut state = 5;
        for (largest, end) in [(1.0, 300), (4.0, 420), (30.0, 576), (900.0, 500)] {
            let (q, _) = granule(&mut state, largest, end);
            let coding = best_coding(&q, BlockType::Long, layouts);
            let big = 2 * coding.big_values;
            let bits = |lines: std::ops::Range<usize>| -> u32 {
                let pairs = q[lines.start.min(big)..lines.end.min(big)].as_chunks::<2>().0;
                if pairs.iter().all(|pair| *pair == [0, 0]) {
                    return 0;
                }
                let real = (1..32).filter(|&table| pair_code(table).is_some());
                let sums = real.map(|table| {
                    let bits = PairBits::new(table);
                    pairs.iter().map(|pair| bits.of(pair[0], pair[1])).sum()
                });
                sums.min().unwrap()
            };
            let quads: u32 = {
                let costs = quad_bits(coding.second_quads);
                let fours = q[big..big + 4 * coding.quads].as_chunks::<4>().0;
                fours.iter().map(|q| u32::from(costs[(q[0] << 3 | q[1] << 2 | q[2] << 1 | q[3]) as usize])).sum()
            };
            let mut least = u32::MAX;
            for regions in (0..16).flat_map(|r0| (0..8).map(move |r1| (r0, r1))) {
                let (second, third) = region_starts(layouts, BlockType::Long, &Coding { regions: Some(regions), ..coding });
                least = least.min(bits(0..second) + bits(second..third) + bits(third..LINES));
            }
            assert_eq!(coding.bits, least + quads, "up to {largest}");
        }
    }
}
