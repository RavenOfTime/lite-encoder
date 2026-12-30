//! The checksum of a configuration record and of each slice (RFC 9043, 4.9.3):
//! the polynomial of IEEE, the highest bit first, beginning with 0. What has
//! its own checksum behind it has the checksum 0.

const POLYNOMIAL: u32 = 0x04c1_1db7;

/// `TABLES[n][byte]` is what `byte` leaves behind once `n` more bytes went by.
static TABLES: [[u32; 256]; 8] = tables();

const fn tables() -> [[u32; 256]; 8] {
    let mut tables = [[0; 256]; 8];
    let mut byte = 0;
    while byte < 256 {
        let mut crc = (byte as u32) << 24;
        let mut bit = 0;
        while bit < 8 {
            crc = if crc >> 31 == 1 { crc << 1 ^ POLYNOMIAL } else { crc << 1 };
            bit += 1;
        }
        tables[0][byte] = crc;
        byte += 1;
    }
    let mut later = 1;
    while later < 8 {
        let mut byte = 0;
        while byte < 256 {
            let before = tables[later - 1][byte];
            tables[later][byte] = before << 8 ^ tables[0][(before >> 24) as usize];
            byte += 1;
        }
        later += 1;
    }
    tables
}

pub fn crc(data: &[u8]) -> u32 {
    let mut crc = 0u32;
    let (eights, rest) = data.as_chunks::<8>();
    // Eight bytes at a time, or it would take as long as copying the picture
    // several times.
    for eight in eights {
        let mut mixed = *eight;
        for (byte, old) in mixed.iter_mut().zip(crc.to_be_bytes()) {
            *byte ^= old;
        }
        crc = (0..8).fold(0, |sum, i| sum ^ TABLES[7 - i][usize::from(mixed[i])]);
    }
    rest.iter().fold(crc, |crc, &byte| {
        crc << 8 ^ TABLES[0][usize::from((crc >> 24) as u8 ^ byte)]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bit_at_a_time_gives_the_same() {
        let data: Vec<u8> = (0..100u32).map(|i| (i * i * 7 + 13) as u8).collect();
        for length in [0, 1, 7, 8, 9, 16, 63, 100] {
            let slow = data[..length].iter().fold(0u32, |crc, &byte| {
                (0..8).fold(crc ^ u32::from(byte) << 24, |crc, _| {
                    if crc >> 31 == 1 { crc << 1 ^ POLYNOMIAL } else { crc << 1 }
                })
            });
            assert_eq!(crc(&data[..length]), slow, "{length} bytes");
            let with_its_own = [&data[..length], &slow.to_be_bytes()].concat();
            assert_eq!(crc(&with_its_own), 0);
        }
    }
}
