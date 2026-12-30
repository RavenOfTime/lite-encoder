//! Writing bits: fixed-length and Exp-Golomb fields, and whole NAL units.

use crate::media::PixelAspect;

/// Somewhere to put syntax elements. Writing a block and counting its bits
/// go through the same code, so a count can never differ from the real size.
pub(crate) trait Sink {
    /// The low `length` bits of `value`, most significant first. At most 32.
    fn put(&mut self, value: u32, length: u32);

    /// Unsigned Exp-Golomb, spec 9.1. The largest value the standard allows
    /// is one below `u32::MAX`.
    #[inline]
    fn ue(&mut self, value: u32) {
        // The code is `value + 1` after one zero fewer than it has bits.
        let zeros = ue_length(value) / 2;
        if zeros < 16 {
            self.put(value + 1, 2 * zeros + 1);
        } else {
            self.put(0, zeros);
            self.put(value + 1, zeros + 1);
        }
    }

    /// Signed Exp-Golomb, spec 9.1.1.
    #[inline]
    fn se(&mut self, value: i32) {
        self.ue(se_code(value));
    }

    /// `mb_qp_delta`, spec 7.3.5.
    #[inline]
    fn quantizer(&mut self, delta: i32) {
        self.se(delta);
    }
}

/// The unsigned code number of a signed value: 0, 1, -1, 2, -2 and so on.
#[inline]
fn se_code(value: i32) -> u32 {
    if value > 0 {
        2 * value as u32 - 1
    } else {
        2 * value.unsigned_abs()
    }
}

/// How many bits [`Sink::ue`] takes.
#[inline]
pub(crate) fn ue_length(value: u32) -> u32 {
    2 * (value + 1).ilog2() + 1
}

/// How many bits [`Sink::se`] takes.
#[inline]
pub(crate) fn se_length(value: i32) -> u32 {
    ue_length(se_code(value))
}

/// A sink that only counts.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct Counter(pub(crate) u32);

impl Sink for Counter {
    #[inline(always)]
    fn put(&mut self, _value: u32, length: u32) {
        self.0 += length;
    }
}

/// Collects the payload of one NAL unit.
#[derive(Debug, Default)]
pub(crate) struct BitWriter {
    bytes: Vec<u8>,
    /// Bits not yet in `bytes`, right-aligned.
    pending: u64,
    held: u32,
}

impl Sink for BitWriter {
    #[inline]
    fn put(&mut self, value: u32, length: u32) {
        debug_assert!(length <= 32 && (length == 32 || value >> length == 0));
        self.pending = self.pending << length | u64::from(value);
        self.held += length;
        if self.held >= 32 {
            self.held -= 32;
            let word = (self.pending >> self.held) as u32;
            self.bytes.extend_from_slice(&word.to_be_bytes());
        }
    }
}

impl BitWriter {
    /// How many bits were written.
    pub(crate) fn length(&self) -> usize {
        self.bytes.len() * 8 + self.held as usize
    }

    /// Zero bits up to the next byte boundary, as before raw samples.
    pub(crate) fn align(&mut self) {
        self.put(0, (8 - self.held % 8) % 8);
    }

    /// Raw bytes. The position must be on a byte boundary.
    pub(crate) fn raw(&mut self, bytes: &[u8]) {
        debug_assert_eq!(self.held % 8, 0);
        while self.held > 0 {
            self.held -= 8;
            self.bytes.push((self.pending >> self.held) as u8);
        }
        self.bytes.extend_from_slice(bytes);
    }

    /// The stop bit and the zeros after it, spec 7.3.2.11, and then the
    /// finished payload.
    pub(crate) fn finish(mut self) -> Vec<u8> {
        self.put(1, 1);
        self.align();
        self.raw(&[]);
        self.bytes
    }

    /// Ones up to a byte boundary, as before the data of a CABAC slice, spec
    /// 7.3.4, and then the bytes so far.
    pub(crate) fn finish_with_ones(mut self) -> Vec<u8> {
        let missing = (8 - self.held % 8) % 8;
        self.put((1 << missing) - 1, missing);
        self.raw(&[]);
        self.bytes
    }
}

/// Adds a NAL unit to `out`: a 4-byte length, the bytes of the header, and the
/// payload with emulation prevention, spec 7.4.1.
///
/// Two zero bytes may not be followed by a byte below 4, because a start code
/// could then be read inside the payload. A 3 goes in between, and also after
/// a payload that ends in a zero byte.
pub(crate) fn append_nal(out: &mut Vec<u8>, header: &[u8], payload: &[u8]) {
    append_padded_nal(out, header, payload, |_| 0);
}

/// The same with a number of `cabac_zero_word`s at the end, spec 7.3.2.10,
/// which depends on the size of the NAL unit without them.
pub(crate) fn append_padded_nal(
    out: &mut Vec<u8>,
    header: &[u8],
    payload: &[u8],
    zero_words: impl Fn(usize) -> usize,
) {
    let start = out.len();
    out.extend_from_slice(&[0; 4]);
    out.extend_from_slice(header);
    append_escaped(out, payload);
    if payload.last() == Some(&0) {
        out.push(3);
    }
    for _ in 0..zero_words(out.len() - start - 4) {
        out.extend_from_slice(&[0, 0, 3]);
    }
    let length = (out.len() - start - 4) as u32;
    out[start..start + 4].copy_from_slice(&length.to_be_bytes());
}

/// Adds bytes to a NAL unit in which the last byte so far is not 0, with
/// emulation prevention.
pub(crate) fn append_escaped(out: &mut Vec<u8>, payload: &[u8]) {
    let mut zeros = 0;
    for &byte in payload {
        if zeros == 2 && byte <= 3 {
            out.push(3);
            zeros = 0;
        }
        out.push(byte);
        zeros = if byte == 0 { zeros + 1 } else { 0 };
    }
}

/// The terms of a pixel shape as 16-bit fields. A shape with larger terms is
/// given as the nearest one that fits.
pub(crate) fn aspect_terms(aspect: PixelAspect) -> (u32, u32) {
    let (width, height) = (aspect.width(), aspect.height());
    let largest = width.max(height);
    if largest <= 0xffff {
        return (width, height);
    }
    let scaled = |term: u32| ((u64::from(term) * 0xffff / u64::from(largest)) as u32).max(1);
    (scaled(width), scaled(height))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bits of `bytes` as a string of 0 and 1.
    fn text(bytes: &[u8]) -> String {
        bytes.iter().map(|byte| format!("{byte:08b}")).collect()
    }

    #[test]
    fn exp_golomb_codes_match_the_standard() {
        // Spec table 9-2.
        let unsigned =
            [(0, "1"), (1, "010"), (2, "011"), (3, "00100"), (7, "0001000"), (8, "0001001")];
        for (value, code) in unsigned {
            let mut w = BitWriter::default();
            w.ue(value);
            assert_eq!(w.length(), code.len());
            assert_eq!(ue_length(value) as usize, code.len());
            assert!(text(&w.finish()).starts_with(&format!("{code}1")), "ue({value})");
        }
        // Spec table 9-3.
        let signed =
            [(0, "1"), (1, "010"), (-1, "011"), (2, "00100"), (-2, "00101"), (-4, "0001001")];
        for (value, code) in signed {
            let mut w = BitWriter::default();
            w.se(value);
            assert_eq!(se_length(value) as usize, code.len());
            assert!(text(&w.finish()).starts_with(&format!("{code}1")), "se({value})");
        }
    }

    /// Reads back unsigned codes of every size, straddling every byte offset.
    #[test]
    fn exp_golomb_round_trips_for_every_length() {
        let values: Vec<u32> = (0..32)
            .flat_map(|bit| [(1u32 << bit) - 1, 1 << bit, (1 << bit) + ((1u32 << bit) - 1) / 2])
            .chain([u32::MAX - 1])
            .collect();
        for offset in 0..8 {
            let mut w = BitWriter::default();
            w.put(0, offset);
            for &value in &values {
                w.ue(value);
            }
            let length = w.length();
            let bits = text(&w.finish());
            let mut at = offset as usize;
            for &value in &values {
                let zeros = bits[at..].find('1').unwrap();
                let code = u64::from_str_radix(&bits[at + zeros..at + 2 * zeros + 1], 2).unwrap();
                assert_eq!(code - 1, u64::from(value), "offset {offset}");
                assert_eq!(ue_length(value) as usize, 2 * zeros + 1);
                at += 2 * zeros + 1;
            }
            assert_eq!(at, length);
        }
    }

    #[test]
    fn alignment_and_raw_bytes() {
        for lead in 0..=40 {
            let mut w = BitWriter::default();
            for _ in 0..lead {
                w.put(1, 1);
            }
            w.align();
            w.raw(&[0xab, 0xcd]);
            w.put(5, 3);
            let bits = text(&w.finish());
            let start = (lead as usize).div_ceil(8) * 8;
            assert_eq!(&bits[..lead as usize], "1".repeat(lead as usize));
            assert!(!bits[lead as usize..start].contains('1'));
            assert_eq!(&bits[start..], "10101011110011011011000".to_string() + "0");
        }
    }

    #[test]
    fn slice_data_starts_after_ones() {
        assert!(BitWriter::default().finish_with_ones().is_empty());
        for lead in 1..=40usize {
            let mut w = BitWriter::default();
            (0..lead).for_each(|_| w.put(0, 1));
            let bits = text(&w.finish_with_ones());
            assert_eq!(bits.len(), lead.div_ceil(8) * 8);
            assert!(!bits[..lead].contains('1') && !bits[lead..].contains('0'));
        }
    }

    /// Takes the emulation prevention out again, as spec 7.3.1 says.
    fn unescaped(nal: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut zeros = 0;
        for &byte in nal {
            if zeros >= 2 && byte == 3 {
                zeros = 0;
                continue;
            }
            zeros = if byte == 0 { zeros + 1 } else { 0 };
            out.push(byte);
        }
        out
    }

    #[test]
    fn emulation_prevention_hides_every_start_code() {
        // Every payload of up to six bytes from this small alphabet, which
        // covers the pattern at the start, in the middle and at the end.
        let alphabet = [0u8, 1, 2, 3, 4];
        for length in 1..=6u32 {
            for number in 0..5u32.pow(length) {
                let payload: Vec<u8> =
                    (0..length).map(|i| alphabet[(number / 5u32.pow(i) % 5) as usize]).collect();
                let mut out = Vec::new();
                append_nal(&mut out, &[0x65], &payload);
                assert_eq!(out[..4], ((out.len() - 4) as u32).to_be_bytes());
                let nal = &out[4..];
                assert_eq!(nal[0], 0x65);
                assert!(
                    !nal.windows(3).any(|w| w[0] == 0 && w[1] == 0 && w[2] < 3),
                    "{payload:?} became {nal:?}"
                );
                assert_ne!(nal.last(), Some(&0), "{payload:?} became {nal:?}");
                // The 3 after a final zero is not part of the payload.
                let end = nal.len() - usize::from(payload.last() == Some(&0));
                assert_eq!(unescaped(&nal[1..end]), payload, "{payload:?} became {nal:?}");
            }
        }
    }
}
