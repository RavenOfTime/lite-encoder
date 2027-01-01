//! The forms in which a core frame is stored: in words of 16 bits, or with 14
//! bits in each word of 16 so that it can be played as sound without damage to
//! a loudspeaker, and either byte of a word can come first.

use std::borrow::Cow;

/// How the bits of a stream are laid out in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WordFormat {
    /// 16 bits in each word, high byte first: the bytes are in order.
    Big16,
    Little16,
    Big14,
    Little14,
}

impl WordFormat {
    /// The form of the frame that `data` starts with. For 14 bits the frame
    /// has to be a normal one, since the six bits after the sync word are
    /// needed to tell it from sound.
    pub fn detect(data: &[u8]) -> Option<WordFormat> {
        let bytes = data.first_chunk::<6>()?;
        match bytes {
            [0x7f, 0xfe, 0x80, 0x01, ..] => Some(WordFormat::Big16),
            [0xfe, 0x7f, 0x01, 0x80, ..] => Some(WordFormat::Little16),
            [0x1f, 0xff, 0xe8, 0x00, 0x07, x] if x & 0xf0 == 0xf0 => Some(WordFormat::Big14),
            [0xff, 0x1f, 0x00, 0xe8, x, 0x07] if x & 0xf0 == 0xf0 => Some(WordFormat::Little14),
            _ => None,
        }
    }

    pub fn is_14_bit(self) -> bool {
        matches!(self, WordFormat::Big14 | WordFormat::Little14)
    }

    /// How many stored bytes hold `length` bytes of a frame.
    pub fn stored(self, length: usize) -> usize {
        match self {
            WordFormat::Big16 => length,
            WordFormat::Little16 => length.next_multiple_of(2),
            WordFormat::Big14 | WordFormat::Little14 => 2 * (8 * length).div_ceil(14),
        }
    }

    /// The bytes of a frame in order.
    pub fn unpack(self, data: &[u8]) -> Cow<'_, [u8]> {
        let word: fn([u8; 2]) -> u16 = match self {
            WordFormat::Big16 => return Cow::Borrowed(data),
            WordFormat::Little16 | WordFormat::Little14 => u16::from_le_bytes,
            WordFormat::Big14 => u16::from_be_bytes,
        };
        let words = data.as_chunks::<2>().0.iter().map(|&bytes| word(bytes));
        if !self.is_14_bit() {
            return words.flat_map(u16::to_be_bytes).collect();
        }
        let mut out = Vec::with_capacity(data.len() / 8 * 7 + 8);
        let (mut bits, mut count) = (0u32, 0);
        for word in words {
            bits = bits << 14 | u32::from(word & 0x3fff);
            count += 14;
            while count >= 8 {
                count -= 8;
                out.push((bits >> count) as u8);
            }
        }
        Cow::Owned(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_forms_give_the_same_bytes() {
        let frame = [0x7f, 0xfe, 0x80, 0x01, 0xfc, 0x3c, 0x5a];
        for (format, stored) in [
            (WordFormat::Big16, vec![0x7f, 0xfe, 0x80, 0x01, 0xfc, 0x3c, 0x5a]),
            (WordFormat::Little16, vec![0xfe, 0x7f, 0x01, 0x80, 0x3c, 0xfc, 0x00, 0x5a]),
            (WordFormat::Big14, vec![0x1f, 0xff, 0xe8, 0x00, 0x07, 0xf0, 0xfc, 0x5a]),
            (WordFormat::Little14, vec![0xff, 0x1f, 0x00, 0xe8, 0xf0, 0x07, 0x5a, 0xfc]),
        ] {
            assert_eq!(WordFormat::detect(&stored), Some(format));
            assert_eq!(format.stored(7), stored.len());
            assert_eq!(format.unpack(&stored)[..7], frame, "{format:?}");
        }
        assert_eq!(WordFormat::detect(&[0x1f, 0xff, 0xe8, 0x00, 0x07, 0x0f]), None);
        assert_eq!(WordFormat::detect(&[0x7f, 0xfe, 0x80]), None);
    }
}
