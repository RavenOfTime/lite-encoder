//! LZW as TIFF has it (TIFF 6.0, section 13): the highest bit of a code first, and
//! codes that get longer one entry earlier than they would have to.

const CLEAR: usize = 256;
const END: usize = 257;
const FIRST: usize = 258;
/// Codes have at most 12 bits.
const MOST: usize = 4096;

/// How many bits a code has when so many are known to the reader. The change comes
/// one early.
fn code_bits(known: usize) -> u32 {
    match known {
        0..=510 => 9,
        511..=1022 => 10,
        1023..=2046 => 11,
        _ => 12,
    }
}

/// Expand to at most `length` bytes, or as far as the data makes sense.
pub fn expand(data: &[u8], length: usize) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::with_capacity(length.min(data.len().saturating_mul(8)));
    // Every string is one that was written before and one more byte, so that it is
    // enough to know where it is in what we wrote.
    let mut strings = [(0_usize, 0_usize); MOST];
    let mut known = FIRST;
    let mut last: Option<(usize, usize)> = None;
    let mut bytes = data.iter();
    let (mut window, mut held) = (0_u32, 0);
    while out.len() < length {
        let bits = code_bits(known);
        while held < bits {
            let Some(&byte) = bytes.next() else { return out };
            window = window << 8 | u32::from(byte);
            held += 8;
        }
        held -= bits;
        let code = (window >> held) as usize & ((1 << bits) - 1);
        match code {
            CLEAR => {
                known = FIRST;
                last = None;
                continue;
            }
            END => break,
            _ => {}
        }
        let at = out.len();
        if code < CLEAR {
            out.push(code as u8);
        } else {
            let (start, size) = match last {
                Some(_) if code < known => strings[code],
                // The string that this very code makes: the last one and its own
                // first byte, which is what lies behind it.
                Some((start, size)) if code == known => (start, size + 1),
                _ => return out,
            };
            for i in start..start + size {
                out.push(out[i]);
            }
        }
        if let Some((start, size)) = last {
            if known < MOST {
                // Together with the first byte of this one.
                strings[known] = (start, size + 1);
                known += 1;
            }
        }
        last = Some((at, out.len() - at));
    }
    out.truncate(length);
    out
}

/// The codes known, by the code of what is in front of the last byte and that byte.
struct Table {
    slots: Vec<(u32, u16)>,
}

impl Table {
    const BITS: u32 = 14;
    const FREE: u32 = u32::MAX;

    fn new() -> Self {
        Self { slots: vec![(Self::FREE, 0); 1 << Self::BITS] }
    }

    /// Where this one is, or where it has to go.
    fn slot(&self, key: u32) -> usize {
        let mut at = (key.wrapping_mul(0x9E37_79B1) >> (32 - Self::BITS)) as usize;
        while self.slots[at].0 != key && self.slots[at].0 != Self::FREE {
            at = (at + 1) % self.slots.len();
        }
        at
    }
}

pub fn pack(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() / 2 + 8);
    let (mut window, mut held) = (0_u32, 0);
    let mut put = |code: usize, bits: u32| {
        window = window << bits | code as u32;
        held += bits;
        while held >= 8 {
            held -= 8;
            out.push((window >> held) as u8);
        }
    };
    let mut table = Table::new();
    // The reader is one string behind: it knows one less when it reads a code.
    let mut known = FIRST;
    put(CLEAR, 9);
    let mut current: Option<usize> = None;
    for &byte in data {
        let Some(code) = current else {
            current = Some(byte.into());
            continue;
        };
        let key = (code as u32) << 8 | u32::from(byte);
        let slot = table.slot(key);
        if table.slots[slot].0 == key {
            current = Some(table.slots[slot].1.into());
            continue;
        }
        put(code, code_bits(known - usize::from(known > FIRST)));
        table.slots[slot] = (key, known as u16);
        known += 1;
        current = Some(byte.into());
        if known == MOST - 1 {
            put(CLEAR, 12);
            table.slots.fill((Table::FREE, 0));
            known = FIRST;
        }
    }
    let bits = |known: usize| code_bits(known - usize::from(known > FIRST));
    if let Some(code) = current {
        put(code, bits(known));
        // The reader adds a string for this code too.
        known += 1;
    }
    put(END, bits(known));
    // Fill up the last byte.
    put(0, 7);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_get_longer_one_early() {
        let expected = [(258, 9), (510, 9), (511, 10), (1022, 10), (1023, 11), (2047, 12), (4095, 12)];
        for (known, bits) in expected {
            assert_eq!(code_bits(known), bits, "{known}");
        }
    }

    #[test]
    fn everything_comes_back() {
        let mut seed = 3_u32;
        let noise = (0..40_000).map(|i| {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            if i % 9000 < 4000 { (seed >> 16) as u8 } else { (seed >> 29) as u8 }
        });
        let noise: Vec<u8> = noise.collect();
        for length in (0..1200).chain([5000, 20_000, 40_000]) {
            let packed = pack(&noise[..length]);
            assert!(expand(&packed, length) == noise[..length], "{length}");
            // Nothing is left out in front of the end.
            assert_eq!(expand(&packed, length + 10).len(), length);
        }
        let zeros = vec![0; 100_000];
        let packed = pack(&zeros);
        assert!(packed.len() < 700 && expand(&packed, zeros.len()) == zeros);
    }

    /// The example of TIFF 6.0, section 13.
    #[test]
    fn the_example_of_the_standard() {
        let data = [7, 7, 7, 8, 8, 7, 7, 6, 6];
        let codes = [256, 7, 258, 8, 8, 258, 6, 6, 257];
        let bits: String = codes.iter().map(|code| format!("{code:09b}")).collect();
        let mut expected: Vec<u8> = Vec::new();
        for byte in bits.as_bytes().chunks(8) {
            let byte = byte.iter().fold(0, |sum, bit| sum << 1 | (bit - b'0'));
            expected.push(byte);
        }
        *expected.last_mut().unwrap() <<= (8 - bits.len() % 8) % 8;
        assert_eq!(pack(&data), expected);
        assert_eq!(expand(&expected, 99), data);
    }
}
