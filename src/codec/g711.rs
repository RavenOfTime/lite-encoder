//! G.711 (ITU-T G.711, 1988): speech with 8 bits a sample, as telephone lines
//! carry it. Quiet samples are stored more finely than loud ones.
//!
//! Every byte stands for one 16-bit sample, so sound in a file of any kind is
//! read and written a byte at a time.

use crate::media::Codec;

/// How the steps grow with the loudness.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Law {
    /// In Europe and most other places.
    A,
    /// In North America and Japan.
    Mu,
}

/// What mu-law adds to every magnitude, so that each segment is twice as long as
/// the one before. In steps of 16-bit samples.
const BIAS: i32 = 33 << 2;

impl Law {
    pub fn of(codec: Codec) -> Option<Law> {
        match codec {
            Codec::Pcma => Some(Law::A),
            Codec::Pcmu => Some(Law::Mu),
            _ => None,
        }
    }

    pub fn codec(self) -> Codec {
        match self {
            Law::A => Codec::Pcma,
            Law::Mu => Codec::Pcmu,
        }
    }

    /// The 16-bit sample that `byte` stands for.
    pub fn expand(self, byte: u8) -> i16 {
        // Tables 1a and 2a. Lines invert these bits, so that silence is no
        // long row of zeros.
        let (byte, is_positive) = match self {
            Law::A => (byte ^ 0x55, byte & 0x80 != 0),
            Law::Mu => (!byte, byte & 0x80 != 0),
        };
        let (segment, step) = (u32::from(byte >> 4 & 7), i32::from(byte & 15));
        let magnitude = match self {
            Law::A if segment == 0 => (step << 4) + 8,
            Law::A => ((step << 4) + 0x108) << (segment - 1),
            Law::Mu => (((step << 3) + BIAS) << segment) - BIAS,
        };
        // The loudest is 32256 or 32124.
        (if is_positive { magnitude } else { -magnitude }) as i16
    }

    /// The byte for a 16-bit sample.
    pub fn compress(self, sample: i16) -> u8 {
        let is_positive = sample >= 0;
        let sample = i32::from(sample);
        // Which power of two it reaches says the segment, and the four bits
        // behind that one the step in it.
        let parts = |magnitude: i32, first: u32| {
            let segment = (31 - (magnitude | 1 << first).leading_zeros()) - first;
            (segment, magnitude >> (segment + first - 4) & 15)
        };
        let sign = if is_positive { 0x80 } else { 0 };
        match self {
            Law::A => {
                // 13 bits with the sign. Those below 0 are cut off away from it,
                // as those above are.
                let magnitude = if is_positive { sample } else { !sample } >> 3;
                let (segment, step) = if magnitude < 32 { (0, magnitude >> 1) } else {
                    let (segment, step) = parts(magnitude, 5);
                    (segment + 1, step)
                };
                (sign | (segment as u8) << 4 | step as u8) ^ 0x55
            }
            Law::Mu => {
                // 14 bits with the sign, and no more than the table has.
                let magnitude = (sample.abs() + BIAS).min(0x7fff) >> 2;
                let (segment, step) = parts(magnitude, 5);
                !((sign ^ 0x80) | (segment as u8) << 4 | step as u8)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_byte_comes_back() {
        for law in [Law::A, Law::Mu] {
            for byte in 0..=255 {
                let sample = law.expand(byte);
                let again = law.compress(sample);
                // Mu-law has a 0 below 0 too.
                let is_other_zero = law == Law::Mu && byte == 0x7f && again == 0xff;
                assert!(again == byte || is_other_zero, "{law:?} {byte:#x} {sample} {again:#x}");
            }
        }
    }

    #[test]
    fn the_steps_are_those_of_the_tables() {
        // Table 1a: the ends of the segments, and the first step.
        let a = |byte: u8| Law::A.expand(byte ^ 0x55);
        assert_eq!([a(0x80), a(0x81), a(0x90), a(0xff)], [8, 24, 264, 32_256]);
        assert_eq!([a(0x00), a(0x7f)], [-8, -32_256]);
        // Table 2a.
        let mu = |byte| Law::Mu.expand(byte);
        assert_eq!([mu(0xff), mu(0xfe), mu(0xef), mu(0x80)], [0, 8, 132, 32_124]);
        assert_eq!([mu(0x7e), mu(0x00)], [-8, -32_124]);
    }

    #[test]
    fn each_sample_gets_one_of_the_nearest_steps() {
        for law in [Law::A, Law::Mu] {
            let mut last = i16::MIN;
            for sample in i16::MIN..=i16::MAX {
                let given = law.expand(law.compress(sample));
                assert!(given >= last, "{law:?} {sample}: {given} after {last}");
                last = given;
                // Half a step, which is 1/32 of where its segment begins.
                let off = (i32::from(given) - i32::from(sample)).abs();
                let bias = if law == Law::Mu { BIAS } else { 0 };
                let most = ((i32::from(sample).abs() + bias) / 32).max(8);
                assert!(off <= most || sample.unsigned_abs() > 32_124, "{law:?} {sample}: {given}");
            }
        }
    }
}
