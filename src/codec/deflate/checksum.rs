//! The two checksums that stand around DEFLATE data: Adler-32 (RFC 1950,
//! clause 8.2) in a zlib stream, and CRC-32 (RFC 1952, clause 8) in gzip
//! files and PNG chunks.

/// The largest prime below 65,536.
const ADLER_MODULUS: u32 = 65_521;
/// How many bytes the two sums can take before they have to be reduced, in
/// whole blocks of [`ADLER_BLOCK`].
const ADLER_RUN: usize = 5_536;
const ADLER_BLOCK: usize = 16;

/// Adler-32 of `data`.
pub fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for run in data.chunks(ADLER_RUN) {
        let (blocks, rest) = run.as_chunks::<ADLER_BLOCK>();
        for block in blocks {
            // Within a block, `b` gains the old `a` once per byte, and byte
            // `i` once for itself and once for every byte after it.
            let (mut sum, mut weighted) = (0u32, 0u32);
            for (i, &byte) in block.iter().enumerate() {
                sum += u32::from(byte);
                weighted += u32::from(byte) * (ADLER_BLOCK - i) as u32;
            }
            b += a * ADLER_BLOCK as u32 + weighted;
            a += sum;
        }
        for &byte in rest {
            a += u32::from(byte);
            b += a;
        }
        a %= ADLER_MODULUS;
        b %= ADLER_MODULUS;
    }
    b << 16 | a
}

/// `CRC[k][n]` is the CRC of byte `n` followed by `k` zero bytes.
static CRC: [[u32; 256]; 16] = crc_tables();

const fn crc_tables() -> [[u32; 256]; 16] {
    // The polynomial of RFC 1952 with its bits in reverse, lowest power first.
    const POLYNOMIAL: u32 = 0xEDB8_8320;
    let mut tables = [[0u32; 256]; 16];
    let mut n = 0;
    while n < 256 {
        let mut crc = n as u32;
        let mut bit = 0;
        while bit < 8 {
            crc = if crc & 1 != 0 { crc >> 1 ^ POLYNOMIAL } else { crc >> 1 };
            bit += 1;
        }
        tables[0][n] = crc;
        n += 1;
    }
    let mut k = 1;
    while k < 16 {
        let mut n = 0;
        while n < 256 {
            let crc = tables[k - 1][n];
            tables[k][n] = crc >> 8 ^ tables[0][(crc & 0xFF) as usize];
            n += 1;
        }
        k += 1;
    }
    tables
}

/// A CRC-32 that takes its data in pieces.
#[derive(Debug, Clone, Copy)]
pub struct Crc32(u32);

impl Default for Crc32 {
    fn default() -> Self {
        Crc32(u32::MAX)
    }
}

impl Crc32 {
    pub fn update(&mut self, data: &[u8]) {
        let mut crc = self.0;
        let (blocks, rest) = data.as_chunks::<16>();
        for block in blocks {
            let mut mixed = *block;
            for (byte, crc) in mixed.iter_mut().zip(crc.to_le_bytes()) {
                *byte ^= crc;
            }
            crc = 0;
            for (i, &byte) in mixed.iter().enumerate() {
                crc ^= CRC[15 - i][usize::from(byte)];
            }
        }
        for &byte in rest {
            crc = crc >> 8 ^ CRC[0][usize::from(crc as u8 ^ byte)];
        }
        self.0 = crc;
    }

    pub fn finish(self) -> u32 {
        !self.0
    }
}

/// CRC-32 of `data`.
pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = Crc32::default();
    crc.update(data);
    crc.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_values() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0);
        // The CRC of an IEND chunk, which every PNG file ends with.
        assert_eq!(crc32(b"IEND"), 0xAE42_6082);
        assert_eq!(adler32(b""), 1);
        assert_eq!(adler32(b"Wikipedia"), 0x11E6_0398);
    }

    #[test]
    fn blocks_change_nothing() {
        let data: Vec<u8> = (0..20_000u32).map(|i| ((i * i) >> 7) as u8 | 0x80).collect();
        for data in [&data[..], &data[..5_537], &data[3..40], &[0xFF; 12_345]] {
            let (mut a, mut b) = (1u32, 0u32);
            let mut crc = u32::MAX;
            for &byte in data {
                a = (a + u32::from(byte)) % ADLER_MODULUS;
                b = (b + a) % ADLER_MODULUS;
                crc = crc >> 8 ^ CRC[0][usize::from(crc as u8 ^ byte)];
            }
            assert_eq!(adler32(data), b << 16 | a);
            assert_eq!(crc32(data), !crc);
            let mut pieces = Crc32::default();
            for piece in data.chunks(23) {
                pieces.update(piece);
            }
            assert_eq!(pieces.finish(), !crc);
        }
    }
}
