//! The CRC at the end of every table: ISO/IEC 13818-1, Annex A.

/// The generator polynomial, without its highest term.
const POLYNOMIAL: u32 = 0x04C1_1DB7;

/// What each value of the top byte adds after eight shifts.
const TABLE: [u32; 256] = {
    let mut table = [0; 256];
    let mut byte = 0;
    while byte < 256 {
        let mut crc = (byte as u32) << 24;
        let mut bit = 0;
        while bit < 8 {
            crc = (crc << 1) ^ if crc >> 31 == 1 { POLYNOMIAL } else { 0 };
            bit += 1;
        }
        table[byte] = crc;
        byte += 1;
    }
    table
};

/// The CRC of `data`, highest bit first, starting from all ones. Over a table
/// with its CRC behind it, the result is 0.
pub(crate) fn crc32(data: &[u8]) -> u32 {
    data.iter().fold(!0, |crc, &byte| {
        crc << 8 ^ TABLE[usize::from((crc >> 24) as u8 ^ byte)]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_table_and_its_crc_come_to_zero() {
        // The published check value of this CRC.
        assert_eq!(crc32(b"123456789"), 0x0376_E6E7);
        let mut table = b"any bytes at all".to_vec();
        table.extend_from_slice(&crc32(&table).to_be_bytes());
        assert_eq!(crc32(&table), 0);
        table[3] ^= 1;
        assert_ne!(crc32(&table), 0);
    }
}
