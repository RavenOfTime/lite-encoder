//! The two checksums in a FLAC frame: CRC-8 over the frame header
//! (polynomial x^8 + x^2 + x + 1) and CRC-16 over the whole frame
//! (polynomial x^16 + x^15 + x^2 + 1). Both start at zero, work most
//! significant bit first and have no final XOR.

const fn crc8_table() -> [u8; 256] {
    let mut table = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        let mut crc = i as u8;
        let mut bit = 0;
        while bit < 8 {
            crc = if crc & 0x80 != 0 { (crc << 1) ^ 0x07 } else { crc << 1 };
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

const fn crc16_table() -> [u16; 256] {
    let mut table = [0u16; 256];
    let mut i = 0;
    while i < 256 {
        let mut crc = (i as u16) << 8;
        let mut bit = 0;
        while bit < 8 {
            crc = if crc & 0x8000 != 0 { (crc << 1) ^ 0x8005 } else { crc << 1 };
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

static CRC8: [u8; 256] = crc8_table();
static CRC16: [u16; 256] = crc16_table();

/// CRC-8 of a frame header.
pub fn crc8(data: &[u8]) -> u8 {
    data.iter().fold(0u8, |crc, &byte| CRC8[usize::from(crc ^ byte)])
}

/// CRC-16 of a frame.
pub fn crc16(data: &[u8]) -> u16 {
    data.iter().fold(0u16, |crc, &byte| {
        (crc << 8) ^ CRC16[usize::from((crc >> 8) as u8 ^ byte)]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_values() {
        // The standard check input; these are the published check values of
        // the same polynomials (CRC-8/SMBUS and CRC-16/UMTS).
        assert_eq!(crc8(b"123456789"), 0xF4);
        assert_eq!(crc16(b"123456789"), 0xFEE8);
        assert_eq!(crc8(&[]), 0);
        assert_eq!(crc16(&[]), 0);
    }

    #[test]
    fn data_followed_by_its_crc_checks_to_zero() {
        // A frame header followed by its CRC-8: fixed block size, 4096
        // samples at 44.1 kHz, left/side, 16-bit, frame 0.
        let mut header = vec![0xFF, 0xF8, 0xC9, 0x88, 0x00];
        header.push(crc8(&header));
        assert_eq!(crc8(&header), 0);
        let crc = crc16(&header);
        header.extend_from_slice(&crc.to_be_bytes());
        assert_eq!(crc16(&header), 0);
    }
}
