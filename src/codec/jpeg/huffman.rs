//! Reading Huffman codes from entropy-coded data (Annex C, clause F.2.2).

use super::tables::HuffmanSpec;

/// Bits that one table lookup covers. Most codes with the bits of their
/// coefficient fit.
const LOOKUP_BITS: u32 = 10;

/// A coefficient or a symbol, by the bits that start with its code.
///
/// The low byte is how many bits it takes, and 0 when the code is longer than
/// [`LOOKUP_BITS`]. The top 16 bits are the value, where it fits; the byte
/// between is then the run of zeros before it. A value of 0 means that the
/// middle byte is the symbol, of which only the code has been read.
type Entry = u32;

#[derive(Debug, Clone)]
pub(super) struct DecodeTable {
    entries: Box<[Entry; 1 << LOOKUP_BITS]>,
    /// For each code length, the first value of the next 16 bits that is past
    /// the codes of this length and all shorter ones.
    ends: [u32; 17],
    /// For each code length, what to add to a code to get the place of its
    /// symbol.
    offsets: [i32; 17],
    symbols: Vec<u8>,
}

impl DecodeTable {
    /// Clause C.2, or nothing when there are more codes of some length than
    /// can exist, or fewer symbols than codes.
    pub fn new(spec: HuffmanSpec) -> Option<DecodeTable> {
        let mut table = DecodeTable {
            entries: Box::new([0; 1 << LOOKUP_BITS]),
            ends: [0; 17],
            offsets: [0; 17],
            symbols: spec.symbols.to_vec(),
        };
        let (mut code, mut place) = (0u32, 0usize);
        for length in 1..=16u32 {
            let count = usize::from(spec.counts[length as usize - 1]);
            table.offsets[length as usize] = place as i32 - code as i32;
            for &symbol in spec.symbols.get(place..place + count)? {
                if length <= LOOKUP_BITS && code < 1 << length {
                    table.enter(code, length, symbol);
                }
                code += 1;
            }
            place += count;
            if code > 1 << length {
                return None;
            }
            table.ends[length as usize] = code << (16 - length);
            code <<= 1;
        }
        Some(table)
    }

    /// Fill the entries that start with this code.
    fn enter(&mut self, code: u32, length: u32, symbol: u8) {
        let rest = LOOKUP_BITS - length;
        let size = u32::from(symbol & 15);
        for tail in 0..1u32 << rest {
            let entry = if size > 0 && size <= rest {
                let value = extended(tail >> (rest - size), size);
                (value as u32) << 16 | u32::from(symbol >> 4) << 8 | (length + size)
            } else {
                u32::from(symbol) << 8 | length
            };
            self.entries[(code << rest | tail) as usize] = entry;
        }
    }

    pub fn has_symbol(&self, wanted: impl Fn(u8) -> bool) -> bool {
        self.symbols.iter().any(|&symbol| wanted(symbol))
    }
}

/// The value that `size` bits stand for (clause F.2.2.1, figure F.12): the
/// lower half are the negative ones.
fn extended(bits: u32, size: u32) -> i32 {
    let bits = bits as i32;
    if bits < 1 << (size - 1) {
        bits - (1 << size) + 1
    } else {
        bits
    }
}

/// What [`Bits::coefficient`] read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Step {
    /// This many zeros and then this value, which is not 0.
    Value(usize, i32),
    /// A symbol without a value: its upper half, and 0 in the lower one.
    Special(u32),
}

/// The bits of an entropy-coded segment, whose stuffed zero bytes are gone.
/// After the end come zeros without end.
#[derive(Debug, Clone)]
pub(super) struct Bits<'a> {
    data: &'a [u8],
    /// The next byte to load. It runs past the end of the data.
    at: usize,
    /// The next bits, from the top.
    buffer: u64,
    /// How many bits of the buffer are loaded.
    count: u32,
}

impl<'a> Bits<'a> {
    pub fn new(data: &'a [u8]) -> Bits<'a> {
        Bits { data, at: 0, buffer: 0, count: 0 }
    }

    /// Whether more bits were taken than there are.
    pub fn is_overrun(&self) -> bool {
        self.at * 8 - self.count as usize > self.data.len() * 8
    }

    /// Load at least 56 bits.
    #[inline(always)]
    fn refill(&mut self) {
        if let Some(&bytes) = self.data.get(self.at..).and_then(|rest| rest.first_chunk::<8>()) {
            self.buffer |= u64::from_be_bytes(bytes) >> self.count;
            let taken = (63 - self.count) >> 3;
            self.at += taken as usize;
            self.count += taken * 8;
        } else {
            self.refill_at_end();
        }
    }

    #[cold]
    #[inline(never)]
    fn refill_at_end(&mut self) {
        while self.count <= 56 {
            let byte = self.data.get(self.at).copied().unwrap_or(0);
            self.buffer |= u64::from(byte) << (56 - self.count);
            self.at += 1;
            self.count += 8;
        }
    }

    /// Between 1 and 16 loaded bits.
    #[inline(always)]
    fn take(&mut self, count: u32) -> u32 {
        let bits = (self.buffer >> (64 - count)) as u32;
        self.skip(count);
        bits
    }

    #[inline(always)]
    fn skip(&mut self, count: u32) {
        self.buffer <<= count;
        self.count -= count;
    }

    /// `count` bits, up to 16.
    pub fn read(&mut self, count: u32) -> u32 {
        if count == 0 {
            return 0;
        }
        if self.count < count {
            self.refill();
        }
        self.take(count)
    }

    /// The next code with the bits of its coefficient. `None` stands for bits
    /// that are no code.
    #[inline(always)]
    pub fn coefficient(&mut self, table: &DecodeTable) -> Option<Step> {
        // A code and its bits are 31 at most.
        if self.count < 32 {
            self.refill();
        }
        let entry = table.entries[(self.buffer >> (64 - LOOKUP_BITS)) as usize];
        let value = entry as i32 >> 16;
        if value != 0 {
            self.skip(entry & 0xFF);
            return Some(Step::Value((entry >> 8 & 0xFF) as usize, value));
        }
        self.long_coefficient(table, entry)
    }

    #[inline]
    fn long_coefficient(&mut self, table: &DecodeTable, entry: Entry) -> Option<Step> {
        let symbol = if entry & 0xFF != 0 {
            self.skip(entry & 0xFF);
            entry >> 8
        } else {
            // Clause F.2.2.3, with the codes at the top of 16 bits.
            let next = (self.buffer >> 48) as u32;
            let length = (LOOKUP_BITS as usize + 1..=16).find(|&l| next < table.ends[l])?;
            let place = (next >> (16 - length)) as i32 + table.offsets[length];
            self.skip(length as u32);
            u32::from(*table.symbols.get(place as usize)?)
        };
        let (upper, size) = (symbol >> 4, symbol & 15);
        if size == 0 {
            return Some(Step::Special(upper));
        }
        Some(Step::Value(upper as usize, extended(self.take(size), size)))
    }
}

#[cfg(test)]
mod tests {
    use super::super::tables::{AC_LUMA, DC_LUMA};
    use super::*;

    #[test]
    fn codes_and_values_are_read() {
        // From table K.5: 1010 is the end of the block, 00 a run of 0 with one
        // bit, 1100 one of 1 with one bit, 11111111001 one of 15 without any,
        // and 1111111110000010 one of 0 with 9 bits.
        let bits = "001 000 11001 11111111001 1111111110000010011111111 1010";
        let mut bytes = Vec::new();
        let digits: Vec<char> = bits.chars().filter(|c| *c != ' ').collect();
        for byte in digits.chunks(8) {
            let text: String = byte.iter().collect();
            bytes.push(u8::from_str_radix(&format!("{text:1<8}"), 2).unwrap());
        }
        let table = DecodeTable::new(AC_LUMA).unwrap();
        let mut reader = Bits::new(&bytes);
        for expected in [
            Step::Value(0, 1),
            Step::Value(0, -1),
            Step::Value(1, 1),
            Step::Special(15),
            Step::Value(0, -256),
            Step::Special(0),
        ] {
            assert_eq!(reader.coefficient(&table), Some(expected));
        }
        assert!(!reader.is_overrun());
        // Five padding bits are left. Reading on gives zeros.
        assert_eq!(reader.read(5), 31);
        assert!(!reader.is_overrun());
        assert_eq!(reader.read(1), 0);
        assert!(reader.is_overrun());
    }

    #[test]
    fn bits_without_a_code_are_noticed() {
        let table = DecodeTable::new(DC_LUMA).unwrap();
        assert_eq!(Bits::new(&[0xFF; 9]).coefficient(&table), None);
        // Three codes of one bit, and codes without symbols.
        let mut counts = [0; 16];
        counts[0] = 3;
        assert!(DecodeTable::new(HuffmanSpec { counts: &counts, symbols: &[1, 2, 3] }).is_none());
        assert!(DecodeTable::new(HuffmanSpec { counts: &counts, symbols: &[1] }).is_none());
    }
}
