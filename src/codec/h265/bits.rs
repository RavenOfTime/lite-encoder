//! RBSP extraction and bit reading for H.265 NAL units.
//!
//! An H.265 NAL unit escapes `00 00 03` sequences so start codes cannot
//! appear inside one; [`Bits::new`] removes those emulation prevention bytes
//! and the reader starts at bit 0 of the NAL header. Every read can record
//! `(bit position, name, value)` for the header dump, matching the names
//! and order of ffmpeg's `cbs_h265_syntax_template.c`.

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
    trace: bool,
    fields: Vec<Field>,
}

impl Bits {
    /// Build a reader over `nal`, removing emulation prevention bytes.
    pub fn new(nal: &[u8], trace: bool) -> Self {
        let mut data = Vec::with_capacity(nal.len());
        let mut zeros = 0usize;
        for &b in nal {
            if zeros >= 2 && b == 0x03 {
                // Emulation prevention byte: drop it and start counting
                // trailing zeroes over again.
                zeros = 0;
                continue;
            }
            data.push(b);
            zeros = if b == 0 { zeros + 1 } else { 0 };
        }
        Bits {
            data,
            pos: 0,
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

    /// Whether more RBSP data follows besides the `rbsp_trailing_bits`.
    pub fn more_rbsp_data(&self) -> bool {
        let left = self.bits_left();
        if left > 8 {
            return true;
        }
        if left == 0 {
            return false;
        }
        let mut value = 0u32;
        for pos in self.pos..self.pos + left {
            let byte = self.data[pos / 8];
            value = (value << 1) | u32::from((byte >> (7 - pos % 8)) & 1);
        }
        let mask = (1u32 << (left - 1)) - 1;
        value & mask != 0
    }

    /// Read the trailing extension data bits, one bit at a time, as ffmpeg's
    /// `extension_data` does.
    pub fn extension_data(&mut self) -> Result<(), Error> {
        while self.more_rbsp_data() {
            self.u_subs(1, "extension_data", &[])?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn removes_emulation_prevention_bytes() {
        let bits = Bits::new(&[0x00, 0x00, 0x03, 0x01, 0x00, 0x00, 0x03, 0x03], false);
        assert_eq!(bits.data, vec![0x00, 0x00, 0x01, 0x00, 0x00, 0x03]);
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
