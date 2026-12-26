//! Huffman decoding of the frequency lines of Layer III: ISO/IEC 11172-3
//! sections 2.4.2.7 and 2.4.3.4.6. Pairs of big values, with `linbits`
//! escapes and sign bits, then groups of four lines of 0 or 1.

use std::sync::OnceLock;

use super::bands::LINES;
use super::bits::BitReader;
use super::damaged;
use super::huffman_tables::*;
use super::side_info::Granule;
use crate::Error;

/// Bits the first lookup takes. Longer codes go on in a second table.
const FIRST_BITS: u32 = 8;

/// Marks a first-level entry that leads to a second table.
const LINK: u32 = 1 << 31;

/// A code as lookup tables. A plain entry is `length << 8 | symbol`; a
/// linked one is `LINK | bits << 24 | offset` of a table indexed by the next
/// `bits` bits.
struct Lookup {
    entries: Vec<u32>,
}

impl Lookup {
    fn build(codes: &[(u8, u16)], symbol: impl Fn(usize) -> u8) -> Lookup {
        let first_size = 1usize << FIRST_BITS;
        let mut entries = vec![0u32; first_size];
        // The longest code behind each first-level entry that needs a link.
        let mut longest = vec![0u32; first_size];
        for &(length, code) in codes {
            let length = u32::from(length);
            if length > FIRST_BITS {
                let prefix = usize::from(code >> (length - FIRST_BITS));
                longest[prefix] = longest[prefix].max(length);
            }
        }
        for (prefix, &length) in longest.iter().enumerate() {
            if length > 0 {
                let bits = length - FIRST_BITS;
                entries[prefix] = LINK | bits << 24 | entries.len() as u32;
                entries.resize(entries.len() + (1 << bits), 0);
            }
        }
        for (i, &(length, code)) in codes.iter().enumerate() {
            let entry = u32::from(length) << 8 | u32::from(symbol(i));
            let (length, code) = (u32::from(length), usize::from(code));
            // Every index that starts with the code gets its entry.
            let (offset, index, spare) = if length <= FIRST_BITS {
                (0, code, FIRST_BITS - length)
            } else {
                let rest = length - FIRST_BITS;
                let link = entries[code >> rest];
                let bits = link >> 24 & 0x7f;
                let offset = (link & 0xff_ffff) as usize;
                (offset, code & ((1 << rest) - 1), bits - rest)
            };
            for slot in &mut entries[offset + (index << spare)..][..1 << spare] {
                debug_assert_eq!(*slot, 0, "code is not prefix free");
                *slot = entry;
            }
        }
        Lookup { entries }
    }

    /// The symbol of the code at the top of `window`, and its length.
    #[inline]
    fn find(&self, window: u64) -> (u32, u32) {
        let mut entry = self.entries[(window >> (64 - FIRST_BITS)) as usize];
        if entry & LINK != 0 {
            let bits = entry >> 24 & 0x7f;
            let next = (window << FIRST_BITS >> (64 - bits)) as usize;
            entry = self.entries[(entry & 0xff_ffff) as usize + next];
        }
        (entry & 0xff, entry >> 8)
    }
}

/// `linbits` of tables 16 to 31.
pub(super) const LINBITS: [u32; 16] = [1, 2, 3, 4, 6, 8, 10, 13, 4, 5, 6, 7, 8, 9, 11, 13];

/// The code of each table 1 to 31 with its size (values per axis). Tables 0,
/// 4 and 14 have none.
pub(super) fn pair_code(table: u8) -> Option<(&'static [(u8, u16)], usize)> {
    Some(match table {
        1 => (&PAIR_1, 2),
        2 => (&PAIR_2, 3),
        3 => (&PAIR_3, 3),
        5 => (&PAIR_5, 4),
        6 => (&PAIR_6, 4),
        7 => (&PAIR_7, 6),
        8 => (&PAIR_8, 6),
        9 => (&PAIR_9, 6),
        10 => (&PAIR_10, 8),
        11 => (&PAIR_11, 8),
        12 => (&PAIR_12, 8),
        13 => (&PAIR_13, 16),
        15 => (&PAIR_15, 16),
        16..=23 => (&PAIR_16, 16),
        24..=31 => (&PAIR_24, 16),
        _ => return None,
    })
}

/// The lookup tables, built once.
struct Lookups {
    /// By table number, with 16 to 23 at 16 and 24 to 31 at 24. The symbol
    /// is the first value times 16 plus the second.
    pairs: Vec<Option<Lookup>>,
    count1: [Lookup; 2],
}

fn lookups() -> &'static Lookups {
    static LOOKUPS: OnceLock<Lookups> = OnceLock::new();
    LOOKUPS.get_or_init(|| Lookups {
        pairs: (0..=24)
            .map(|table| {
                let (code, size) = pair_code(table)?;
                let distinct = table <= 16 || table == 24;
                distinct.then(|| Lookup::build(code, |i| (i / size * 16 + i % size) as u8))
            })
            .collect(),
        count1: [Lookup::build(&COUNT1_A, |i| i as u8), Lookup::build(&COUNT1_B, |i| i as u8)],
    })
}

/// Read the lines of one granule of one channel, whose bits end at bit
/// `end`, and leave the reader there. Returns how many lines were coded;
/// the lines after them are 0.
pub(crate) fn read_lines(
    r: &mut BitReader<'_>,
    end: usize,
    granule: &Granule,
    region_starts: (usize, usize),
    lines: &mut [i32; LINES],
) -> Result<usize, Error> {
    let all = lookups();
    let big = 2 * granule.big_values;
    let regions = [0..region_starts.0, region_starts.0..region_starts.1, region_starts.1..LINES];
    let mut line = 0;
    for (region, &table) in regions.into_iter().zip(&granule.table_select) {
        let stop = region.end.min(big);
        if line >= stop {
            continue;
        }
        if table == 0 {
            lines[line..stop].fill(0);
            line = stop;
            continue;
        }
        let (index, linbits) = match table {
            16.. => (table & 0x18, LINBITS[usize::from(table) - 16]),
            _ => (table, 0),
        };
        let Some(lookup) = &all.pairs[usize::from(index)] else {
            return Err(damaged(format!("Huffman table {table} is reserved")));
        };
        for pair in lines[line..stop].as_chunks_mut::<2>().0 {
            read_pair(r, lookup, linbits, pair);
            if r.position() > end {
                return Err(damaged("big values run past their part of the main data".into()));
            }
        }
        line = stop;
    }

    // Groups of four until the bits or the lines run out. A group that
    // needs more bits than there are is stuffing, not lines.
    let lookup = &all.count1[usize::from(granule.count1table_select)];
    while r.position() < end && line < LINES {
        let window = r.window();
        let (symbol, mut used) = lookup.find(window);
        let mut four = [0i32; 4];
        for (i, value) in four.iter_mut().enumerate() {
            if symbol & (8 >> i) != 0 {
                *value = if window << used >> 63 == 1 { -1 } else { 1 };
                used += 1;
            }
        }
        r.seek(r.position() + used as usize);
        if r.position() > end {
            break;
        }
        // Big values can end two lines from the top; the rest is dropped.
        let room = (LINES - line).min(4);
        lines[line..line + room].copy_from_slice(&four[..room]);
        line += room;
    }
    lines[line..].fill(0);
    r.seek(end);
    Ok(line)
}

/// One codeword: two values, each with its escape bits and its sign.
#[inline]
fn read_pair(r: &mut BitReader<'_>, lookup: &Lookup, linbits: u32, pair: &mut [i32; 2]) {
    // At most 19 + 2 * (13 + 1) bits, which one window always holds.
    let window = r.window();
    let (symbol, mut used) = lookup.find(window);
    for (slot, coded) in pair.iter_mut().zip([symbol >> 4, symbol & 15]) {
        let mut value = coded as i32;
        if coded == 15 && linbits > 0 {
            value += (window << used >> (64 - linbits)) as i32;
            used += linbits;
        }
        if value != 0 {
            if window << used >> 63 == 1 {
                value = -value;
            }
            used += 1;
        }
        *slot = value;
    }
    r.seek(r.position() + used as usize);
}

#[cfg(test)]
mod tests {
    use super::super::bits::pack;
    use super::*;

    /// Read `lines` from bits made of `fields`, all in region 0 with
    /// `table`, and check that every bit was used.
    fn read(table: u8, big_values: usize, count1_b: bool, fields: &[(u32, u32)]) -> Vec<i32> {
        let end: u32 = fields.iter().map(|f| f.1).sum();
        let data = pack(fields);
        let granule = Granule {
            big_values,
            table_select: [table, 0, 0],
            count1table_select: count1_b,
            ..Granule::default()
        };
        let mut r = BitReader::new(&data);
        let mut lines = [99i32; LINES];
        let count = read_lines(&mut r, end as usize, &granule, (LINES, LINES), &mut lines).unwrap();
        assert_eq!(r.position(), end as usize);
        assert!(lines[count..].iter().all(|&l| l == 0));
        lines[..count].to_vec()
    }

    #[test]
    fn every_table_decodes_every_code() {
        // `linbits` as ISO/IEC 11172-3 table B.7 states them.
        let linbits = |table: u8| match table {
            16 => 1,
            17 => 2,
            18 => 3,
            19 | 24 => 4,
            20 | 26 => 6,
            21 | 28 => 8,
            22 => 10,
            25 => 5,
            27 => 7,
            29 => 9,
            30 => 11,
            23 | 31 => 13,
            _ => 0,
        };
        for table in 1..32u8 {
            let Some((code, size)) = pair_code(table) else {
                assert!(table == 4 || table == 14);
                continue;
            };
            assert_eq!(code.len(), size * size);
            let kraft: f64 = code.iter().map(|&(l, _)| 0.5f64.powi(i32::from(l))).sum();
            assert_eq!(kraft, 1.0, "table {table}");
            let bits = linbits(table);
            for (i, &(length, codeword)) in code.iter().enumerate() {
                let (x, y) = (i / size, i % size);
                let mut fields = vec![(u32::from(codeword), u32::from(length))];
                let mut want = Vec::new();
                // The first value negative, the second positive; an escape
                // adds its largest, and its smallest, amount.
                for (value, sign, extra) in [(x, 1, (1 << bits) - 1), (y, 0, 0)] {
                    let mut value = value as i32;
                    if value == 15 && bits > 0 {
                        fields.push((extra, bits));
                        value += extra as i32;
                    }
                    if value != 0 {
                        fields.push((sign, 1));
                    }
                    want.push(if sign == 1 { -value } else { value });
                }
                assert_eq!(read(table, 1, false, &fields), want, "table {table} code {i}");
            }
        }
    }

    #[test]
    fn both_count1_tables_decode_every_code() {
        for (table_b, code) in [(false, &COUNT1_A), (true, &COUNT1_B)] {
            for (i, &(length, codeword)) in code.iter().enumerate() {
                let mut fields = vec![(u32::from(codeword), u32::from(length))];
                let mut want = [0; 4];
                for (k, value) in want.iter_mut().enumerate() {
                    if i & (8 >> k) != 0 {
                        // Signs alternate with the position.
                        fields.push((k as u32 & 1, 1));
                        *value = if k & 1 == 1 { -1 } else { 1 };
                    }
                }
                assert_eq!(read(0, 0, table_b, &fields), want, "{table_b} code {i}");
            }
        }
        // Table B is the four values inverted, so 0000 is 1111; table A
        // codes the same four zeros as a single 1.
        assert_eq!(read(0, 0, true, &[(0b1111, 4)]), [0, 0, 0, 0]);
        assert_eq!(read(0, 0, false, &[(1, 1)]), [0, 0, 0, 0]);
    }

    #[test]
    fn regions_pick_their_tables() {
        // Region 0: table 1; region 1: table 0, no bits; region 2: table 5.
        let granule =
            Granule { big_values: 6, table_select: [1, 0, 5], ..Granule::default() };
        let mut lines = [0; LINES];
        // The pair of region 2 is (1, 0), code 011 in table 5; then (1, 1).
        let first = [(0b000, 3), (0, 1), (1, 1)];
        let more = pack(&[&first[..], &[(0b011, 3), (0, 1), (0b001, 3), (0, 1), (0, 1)]].concat());
        let mut r = BitReader::new(&more);
        let count = read_lines(&mut r, 14, &granule, (2, 8), &mut lines).unwrap();
        assert_eq!(count, 12);
        assert_eq!(lines[..12], [1, -1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1]);
        // The same granule cut short.
        let mut r = BitReader::new(&more);
        assert!(read_lines(&mut r, 9, &granule, (2, 8), &mut lines).is_err());
    }

    #[test]
    fn a_group_past_the_end_is_dropped() {
        // Table A: four zeros, then 0101 of the code for (0, 0, 0, 1), whose
        // sign bit would be past the end.
        assert_eq!(read(0, 0, false, &[(1, 1), (0b0101, 4)]), [0, 0, 0, 0]);
        // With the sign it counts.
        let want = [0, 0, 0, 0, 0, 0, 0, -1];
        assert_eq!(read(0, 0, false, &[(1, 1), (0b0101, 4), (1, 1)]), want);
    }

    #[test]
    fn a_group_at_the_top_keeps_two_lines() {
        // 287 pairs of zeros in table 1, then a group of four with only two
        // lines left.
        let mut fields = vec![(1, 1); 287];
        fields.extend([(0b0000, 4), (0, 1), (1, 1), (0, 1), (1, 1)]);
        let lines = read(1, 287, true, &fields);
        assert_eq!(lines.len(), LINES);
        assert_eq!(lines[572..], [0, 0, 1, -1]);
    }

    #[test]
    fn refuses_reserved_tables() {
        for table in [4, 14] {
            let granule =
                Granule { big_values: 1, table_select: [table, 0, 0], ..Granule::default() };
            let mut r = BitReader::new(&[0; 8]);
            let mut lines = [0; LINES];
            assert!(read_lines(&mut r, 64, &granule, (LINES, LINES), &mut lines).is_err());
        }
    }
}
