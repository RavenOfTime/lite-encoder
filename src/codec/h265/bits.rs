//! RBSP extraction and bit reading for H.265 NAL units.
//!
//! An H.265 NAL unit escapes `00 00 03` sequences so start codes cannot
//! appear inside one; [`Bits::new`] removes those emulation prevention bytes
//! and the reader starts at bit 0 of the NAL header. Every read can record
//! `(bit position, name, value)` for the header dump, under the names the
//! standard gives the syntax elements.

use crate::Error;

/// One traced syntax element: its position from the start of the NAL header
/// in bits, its name (with subscripts), and its value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Field {
    pub position: usize,
    pub name: String,
    pub value: i64,
}

pub struct Bits {
    data: Vec<u8>,
    pos: usize,
    /// Position of the last bit equal to 1, which is `rbsp_stop_one_bit`
    /// when the RBSP ends in `rbsp_trailing_bits()`. 0 when there is none.
    stop_bit: usize,
    trace: bool,
    fields: Vec<Field>,
}

impl Bits {
    /// Build a reader over `nal`, removing the emulation prevention bytes
    /// (7.3.1.1): each `03` that follows two zero bytes.
    pub fn new(nal: &[u8], trace: bool) -> Self {
        let mut data = Vec::with_capacity(nal.len());
        let mut copied = 0;
        let mut i = 2;
        while let Some(&byte) = nal.get(i) {
            if byte == 0 {
                i += 1;
                continue;
            }
            if byte == 3 && nal[i - 1] == 0 && nal[i - 2] == 0 {
                data.extend_from_slice(&nal[copied..i]);
                copied = i + 1;
            }
            // No `00 00 03` that ends in the next two bytes can start
            // before this byte, because it is not zero.
            i += 3;
        }
        data.extend_from_slice(&nal[copied..]);
        let stop_bit = data
            .iter()
            .rposition(|&byte| byte != 0)
            .map_or(0, |last| last * 8 + 7 - data[last].trailing_zeros() as usize);
        Bits {
            data,
            pos: 0,
            stop_bit,
            trace,
            fields: Vec::new(),
        }
    }

    /// Bit position from the start of the NAL header.
    pub fn position(&self) -> usize {
        self.pos
    }

    /// Bits remaining in the RBSP.
    pub fn bits_left(&self) -> usize {
        (self.data.len() * 8).saturating_sub(self.pos)
    }

    /// The trace collected so far, and stops recording new fields.
    pub fn take_trace(&mut self) -> Vec<Field> {
        std::mem::take(&mut self.fields)
    }

    /// Consume the reader and return its emulation-prevention-free bytes.
    pub fn into_rbsp(self) -> Vec<u8> {
        self.data
    }

    fn format_name(name: &str, subs: &[usize]) -> String {
        let mut out = String::from(name);
        for &index in subs {
            out.push('[');
            out.push_str(&index.to_string());
            out.push(']');
        }
        out
    }

    fn record(&mut self, start: usize, name: &str, subs: &[usize], value: i64) {
        if self.trace {
            self.fields.push(Field {
                position: start,
                name: Self::format_name(name, subs),
                value,
            });
        }
    }

    fn next_bit(&mut self) -> Result<u32, Error> {
        let bit = self
            .data
            .get(self.pos / 8)
            .map(|byte| (byte >> (7 - self.pos % 8)) & 1)
            .ok_or_else(|| Error::Demux("H.265 bitstream ended".into()))?;
        self.pos += 1;
        Ok(u32::from(bit))
    }

    fn read_raw(&mut self, width: usize) -> Result<u32, Error> {
        if width == 0 || width > 32 {
            return Err(Error::Demux(format!(
                "cannot read {width} bits at once"
            )));
        }
        if self.bits_left() < width {
            return Err(Error::Demux("H.265 bitstream ended".into()));
        }
        let mut value = 0u32;
        for _ in 0..width {
            value = (value << 1) | self.next_bit()?;
        }
        Ok(value)
    }

    /// Read `width` bits (1 to 32) as an unsigned number.
    pub fn u(&mut self, width: usize, name: &str) -> Result<u32, Error> {
        self.u_subs(width, name, &[])
    }

    /// As [`Bits::u`], with subscripts for the trace name.
    pub fn u_subs(
        &mut self,
        width: usize,
        name: &str,
        subs: &[usize],
    ) -> Result<u32, Error> {
        let start = self.pos;
        let value = self.read_raw(width)?;
        self.record(start, name, subs, i64::from(value));
        Ok(value)
    }

    /// Read one bit as 0 or 1.
    pub fn flag(&mut self, name: &str) -> Result<u8, Error> {
        self.flag_subs(name, &[])
    }

    /// As [`Bits::flag`], with subscripts for the trace name.
    pub fn flag_subs(&mut self, name: &str, subs: &[usize]) -> Result<u8, Error> {
        let start = self.pos;
        let value = self.read_raw(1)?;
        self.record(start, name, subs, i64::from(value));
        Ok(value as u8)
    }

    /// Read `width` bits and require the exact `expected` value (a fixed or
    /// reserved field).
    pub fn fixed(
        &mut self,
        width: usize,
        name: &str,
        expected: u32,
    ) -> Result<(), Error> {
        self.fixed_subs(width, name, expected, &[])
    }

    /// As [`Bits::fixed`], with subscripts for the trace name.
    pub fn fixed_subs(
        &mut self,
        width: usize,
        name: &str,
        expected: u32,
        subs: &[usize],
    ) -> Result<(), Error> {
        let value = self.u_subs(width, name, subs)?;
        if value != expected {
            return Err(Error::Demux(format!(
                "{name} is {value}, expected {expected}"
            )));
        }
        Ok(())
    }

    /// Read an unsigned Exp-Golomb code of up to 32 bits.
    pub fn ue(&mut self, name: &str) -> Result<u32, Error> {
        self.ue_subs(name, &[])
    }

    /// As [`Bits::ue`], with subscripts for the trace name.
    pub fn ue_subs(&mut self, name: &str, subs: &[usize]) -> Result<u32, Error> {
        let start = self.pos;
        let value = self.ue_raw()?;
        self.record(start, name, subs, i64::from(value));
        Ok(value)
    }

    fn ue_raw(&mut self) -> Result<u32, Error> {
        let mut zeros = 0usize;
        loop {
            let bit = self.next_bit()?;
            if bit == 1 {
                break;
            }
            zeros += 1;
            if zeros > 31 {
                return Err(Error::Demux(
                    "ue code has more than 31 leading zeroes".into(),
                ));
            }
        }
        let mut code = 1u64;
        for _ in 0..zeros {
            code = (code << 1) | u64::from(self.next_bit()?);
        }
        u32::try_from(code - 1)
            .map_err(|_| Error::Demux("ue code overflows u32".into()))
    }

    /// Read a signed Exp-Golomb code.
    pub fn se(&mut self, name: &str) -> Result<i32, Error> {
        self.se_subs(name, &[])
    }

    /// As [`Bits::se`], with subscripts for the trace name.
    pub fn se_subs(&mut self, name: &str, subs: &[usize]) -> Result<i32, Error> {
        let start = self.pos;
        let code = self.ue_raw()?;
        let raw = u64::from(code) + 1;
        let value = if raw & 1 == 1 {
            -(raw as i64 / 2)
        } else {
            raw as i64 / 2
        };
        let value = i32::try_from(value)
            .map_err(|_| Error::Demux("se code overflows i32".into()))?;
        self.record(start, name, subs, i64::from(value));
        Ok(value)
    }

    /// `more_rbsp_data()` (7.2): whether there is data before the
    /// `rbsp_trailing_bits()`, which start at the last bit equal to 1.
    pub fn more_rbsp_data(&self) -> bool {
        self.pos < self.stop_bit
    }

    /// Read the trailing extension data bits, one bit at a time, each under
    /// the name `extension_data`.
    pub fn extension_data(&mut self) -> Result<(), Error> {
        while self.more_rbsp_data() {
            self.u_subs(1, "extension_data", &[])?;
        }
        Ok(())
    }

    /// `rbsp_trailing_bits()` (7.3.2.11).
    pub fn rbsp_trailing_bits(&mut self) -> Result<(), Error> {
        self.aligning_bits("rbsp_stop_one_bit", "rbsp_alignment_zero_bit")
    }

    /// `byte_alignment()` (7.3.2.12).
    pub fn byte_alignment(&mut self) -> Result<(), Error> {
        self.aligning_bits("alignment_bit_equal_to_one", "alignment_bit_equal_to_zero")
    }

    /// A bit equal to 1, then bits equal to 0 up to the next byte.
    fn aligning_bits(&mut self, one: &str, zero: &str) -> Result<(), Error> {
        self.fixed(1, one, 1)?;
        while !self.pos.is_multiple_of(8) {
            self.fixed(1, zero, 0)?;
        }
        Ok(())
    }

    /// Read past `width` reserved bits that a decoder shall ignore. They are
    /// recorded in pieces of up to 24 bits, all under the same name.
    pub fn reserved(&mut self, width: usize, name: &str) -> Result<(), Error> {
        let mut left = width;
        while left > 0 {
            let piece = left.min(24);
            self.u(piece, name)?;
            left -= piece;
        }
        Ok(())
    }

    /// The `width` bits (up to 64) that start at bit `start`, without
    /// moving the reader. Bits after the end count as 0.
    pub fn peek_at(&self, start: usize, width: usize) -> u64 {
        (start..start + width).fold(0, |value, pos| {
            let byte = self.data.get(pos / 8).copied().unwrap_or(0);
            (value << 1) | u64::from((byte >> (7 - pos % 8)) & 1)
        })
    }

    /// [`Bits::u_subs`], refusing a value outside `allowed`.
    pub fn u_in(
        &mut self,
        n: usize,
        name: &'static str,
        subs: &[usize],
        allowed: std::ops::RangeInclusive<u32>,
    ) -> Result<u32, Error> {
        let value = self.u_subs(n, name, subs)?;
        within(name, value, allowed)
    }

    /// [`Bits::ue_subs`], refusing a value outside `allowed`.
    pub fn ue_in(
        &mut self,
        name: &'static str,
        subs: &[usize],
        allowed: std::ops::RangeInclusive<u32>,
    ) -> Result<u32, Error> {
        let value = self.ue_subs(name, subs)?;
        within(name, value, allowed)
    }

    /// [`Bits::se_subs`], refusing a value outside `allowed`.
    pub fn se_in(
        &mut self,
        name: &'static str,
        subs: &[usize],
        allowed: std::ops::RangeInclusive<i32>,
    ) -> Result<i32, Error> {
        let value = self.se_subs(name, subs)?;
        within(name, value, allowed)
    }
}

/// `value`, or an error naming the syntax element it is out of range for.
fn within<T: PartialOrd + std::fmt::Display>(
    name: &str,
    value: T,
    allowed: std::ops::RangeInclusive<T>,
) -> Result<T, Error> {
    if allowed.contains(&value) {
        return Ok(value);
    }
    let (low, high) = (allowed.start(), allowed.end());
    Err(Error::Demux(format!("H.265 {name} is {value}, outside {low} to {high}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn removes_emulation_prevention_bytes() {
        let bits = Bits::new(&[0x00, 0x00, 0x03, 0x01, 0x00, 0x00, 0x03, 0x03], false);
        assert_eq!(bits.data, vec![0x00, 0x00, 0x01, 0x00, 0x00, 0x03]);
    }

    /// 7.4.2 word for word, a byte at a time.
    fn unescape(nal: &[u8]) -> Vec<u8> {
        let (mut out, mut zeros) = (Vec::new(), 0);
        for &byte in nal {
            if zeros >= 2 && byte == 3 {
                zeros = 0;
                continue;
            }
            out.push(byte);
            zeros = if byte == 0 { zeros + 1 } else { 0 };
        }
        out
    }

    #[test]
    fn removes_emulation_prevention_bytes_wherever_they_are() {
        // Every string of up to seven bytes out of 0, 1 and 3.
        for len in 0..=7u32 {
            for code in 0..3usize.pow(len) {
                let nal: Vec<u8> =
                    (0..len).map(|i| [0, 1, 3][code / 3usize.pow(i) % 3]).collect();
                assert_eq!(Bits::new(&nal, false).data, unescape(&nal), "{nal:?}");
            }
        }
    }

    #[test]
    fn aligning_bits_must_be_a_one_and_then_zeros() {
        for (byte, good) in [(0b1011_0000, true), (0b1010_0000, false), (0b1011_0100, false)] {
            let mut bits = Bits::new(&[byte, 0xff], true);
            bits.u(3, "x").unwrap();
            assert_eq!(bits.rbsp_trailing_bits().is_ok(), good, "{byte:b}");
            if good {
                assert_eq!(bits.position(), 8);
                assert_eq!(bits.take_trace().len(), 6);
            }
        }
        // Already aligned: a whole byte of its own.
        let mut bits = Bits::new(&[0x80], false);
        bits.byte_alignment().unwrap();
        assert_eq!(bits.position(), 8);
    }

    #[test]
    fn peeks_and_skips_bits() {
        let mut bits = Bits::new(&[0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc], true);
        assert_eq!(bits.peek_at(4, 40), 0x23_4567_89ab);
        assert_eq!(bits.peek_at(40, 16), 0xbc00);
        bits.reserved(43, "zero").unwrap();
        let pieces: Vec<_> = bits.take_trace().iter().map(|f| f.position).collect();
        assert_eq!((pieces, bits.position()), (vec![0, 24], 43));
    }

    #[test]
    fn reads_exp_golomb_edges() {
        // ue(0) = "1"; ue(1) = "010"; ue(2) = "011"; ue(3) = "00100".
        let mut bits = Bits::new(&[0b1010_0110, 0b0100_0000], false);
        assert_eq!(bits.ue("a").unwrap(), 0);
        assert_eq!(bits.ue("b").unwrap(), 1);
        assert_eq!(bits.ue("c").unwrap(), 2);
        assert_eq!(bits.ue("d").unwrap(), 3);

        // se(0) uses codeNum 0 ("1"); se(1) uses 1 ("010");
        // se(-1) uses 2 ("011").
        let mut bits = Bits::new(&[0b1010_0110], false);
        assert_eq!(bits.se("a").unwrap(), 0);
        assert_eq!(bits.se("b").unwrap(), 1);
        assert_eq!(bits.se("c").unwrap(), -1);
    }

    #[test]
    fn rejects_a_33_bit_ue_and_running_off_the_end() {
        // 32 leading zeroes and a 1 bit: a 33-bit code.
        let data = [0u8; 4];
        let mut bits = Bits::new(&data, false);
        assert!(bits.ue("too_long").is_err());

        let mut bits = Bits::new(&[0x00], false);
        assert!(bits.u(8, "a").is_ok());
        assert!(bits.u(1, "b").is_err());
        let mut bits = Bits::new(&[], false);
        assert!(bits.ue("c").is_err());
        assert!(bits.se("d").is_err());
    }

    #[test]
    fn traces_names_and_positions() {
        let mut bits = Bits::new(&[0b1000_0000, 0b0000_0001], true);
        bits.u(2, "first").unwrap();
        bits.flag_subs("flag", &[3]).unwrap();
        bits.u(3, "rest").unwrap();
        assert_eq!(
            bits.take_trace(),
            vec![
                Field {
                    position: 0,
                    name: "first".into(),
                    value: 2,
                },
                Field {
                    position: 2,
                    name: "flag[3]".into(),
                    value: 0,
                },
                Field {
                    position: 3,
                    name: "rest".into(),
                    value: 0,
                },
            ]
        );
    }

    #[test]
    fn detects_more_rbsp_data_at_the_tail() {
        // 0100 0000: one zero data bit followed by the stop bit.
        let bits = Bits::new(&[0b0100_0000], false);
        assert!(bits.more_rbsp_data());
        // 1000 0000: just a stop bit and alignment zeroes.
        let bits = Bits::new(&[0b1000_0000], false);
        assert!(!bits.more_rbsp_data());
        // Only the stop bit is left in the last byte.
        let mut bits = Bits::new(&[0b0000_0001], false);
        bits.u(7, "x").unwrap();
        assert!(!bits.more_rbsp_data());
    }
}
