//! The other way to code differences (RFC 9043, 3.8.2): numbers of whole bits,
//! as short as the differences before them were small, and runs of samples that
//! are as predicted.

/// Bits, the highest of each byte first. Behind the end there are zeros.
#[derive(Debug, Clone)]
pub struct BitReader<'a> {
    data: &'a [u8],
    /// The next byte that is not in `window`.
    next: usize,
    /// The bits that come next, from the highest one down.
    window: u64,
    count: u32,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        BitReader { data, next: 0, window: 0, count: 0 }
    }

    /// Makes sure that there are at least 32 bits in the window.
    #[inline(always)]
    fn fill(&mut self) {
        if self.count >= 32 {
            return;
        }
        let bytes = match self.data.get(self.next..self.next + 4) {
            Some(four) => u32::from_be_bytes(four.try_into().expect("four bytes")),
            None => (0..4).fold(0, |bytes, i| {
                bytes << 8 | u32::from(self.data.get(self.next + i).copied().unwrap_or(0))
            }),
        };
        self.window |= u64::from(bytes) << (32 - self.count);
        self.next += 4;
        self.count += 32;
    }

    /// `count` is up to 32.
    #[inline(always)]
    pub fn bits(&mut self, count: u32) -> u32 {
        self.fill();
        // In two steps, as nothing can be moved by 64 bits.
        let bits = (self.window >> 1 >> (63 - count)) as u32;
        self.skip(count);
        bits
    }

    /// Only over bits that are in the window.
    #[inline(always)]
    fn skip(&mut self, count: u32) {
        self.window <<= count;
        self.count -= count;
    }

    /// How many bytes were begun.
    pub fn position(&self) -> usize {
        self.next - (self.count / 8) as usize
    }
}

/// How large differences were in one context.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Course {
    drift: i32,
    error_sum: i32,
    bias: i32,
    count: i32,
}

/// Before anything was coded.
pub const START: Course = Course { drift: 0, error_sum: 4, bias: 0, count: 1 };

/// From so many zeros on there is no length in front of a number; it follows as
/// it is.
const ESCAPE: u32 = 12;

/// A difference; samples have so many `bits`.
#[inline(always)]
pub fn difference(reader: &mut BitReader, course: &mut Course, bits: u32) -> i32 {
    let mut fine = 0;
    let mut reach = course.count;
    while reach < course.error_sum {
        fine += 1;
        reach += reach;
    }

    reader.fill();
    let zeros = reader.window.leading_zeros();
    let folded = if zeros < ESCAPE {
        reader.skip(zeros + 1);
        (zeros << fine) + reader.bits(fine)
    } else {
        reader.skip(ESCAPE);
        reader.bits(bits) + ESCAPE - 1
    };
    let mut number = (folded >> 1) as i32 ^ -((folded & 1) as i32);
    if 2 * course.drift < -course.count {
        number = -1 - number;
    }
    // Only damaged data has larger ones, and they would add up to too much.
    let number = extended(number, bits);
    let difference = extended(number + course.bias, bits);

    course.error_sum += number.abs();
    course.drift += number;
    if course.count == 128 {
        course.count >>= 1;
        course.drift >>= 1;
        course.error_sum >>= 1;
    }
    course.count += 1;
    if course.drift <= -course.count {
        course.bias = (course.bias - 1).max(-128);
        course.drift = (course.drift + course.count).max(-course.count + 1);
    } else if course.drift > 0 {
        course.bias = (course.bias + 1).min(127);
        course.drift = (course.drift - course.count).min(0);
    }
    difference
}

/// The number that the lowest `bits` of `number` stand for, half of them
/// negative.
#[inline(always)]
pub fn extended(number: i32, bits: u32) -> i32 {
    number << (32 - bits) >> (32 - bits)
}

/// How many bits the length of a run has, by how well runs went before.
const RUN_BITS: [u8; 41] = [
    0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 9, 10, 11, 12, 13, 14,
    15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
];

/// How far a run of samples that are as predicted has come.
#[derive(Debug, Default)]
pub struct Run {
    /// Samples left of the piece that was read last.
    left: u32,
    state: RunState,
}

#[derive(Debug, Default, PartialEq, Eq)]
enum RunState {
    #[default]
    Off,
    /// Another piece follows the one that was read last.
    On,
    /// A sample that is not as predicted follows.
    Ending,
}

impl Run {
    /// Whether the next sample is part of a run or ends one, for a sample that
    /// has all neighbours alike if `is_even`.
    #[inline(always)]
    pub fn is_on(&mut self, is_even: bool) -> bool {
        if is_even && self.state == RunState::Off {
            self.state = RunState::On;
        }
        self.state != RunState::Off
    }

    /// Whether the next sample is as predicted; if not, the run is over. `level`
    /// says how well runs went, and `width` is that of the line, of which `x`
    /// samples are done.
    #[inline(always)]
    pub fn goes_on(&mut self, reader: &mut BitReader, level: &mut usize, x: usize, width: usize) -> bool {
        if self.left == 0 && self.state == RunState::On {
            let bits = u32::from(RUN_BITS[*level]);
            if reader.bits(1) == 1 {
                self.left = 1 << bits;
                if x + self.left as usize <= width {
                    *level = (*level + 1).min(RUN_BITS.len() - 1);
                }
            } else {
                self.left = reader.bits(bits);
                *level = level.saturating_sub(1);
                self.state = RunState::Ending;
            }
        }
        if self.left == 0 {
            self.state = RunState::Off;
            return false;
        }
        self.left -= 1;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Table 3 of the standard, whose numbers are those before the sign is
    /// taken out of them.
    #[test]
    fn numbers_are_read_as_in_the_standard() {
        for (error_sum, bits, folded) in [
            (1, "1", 0),
            (1, "001", 2),
            (4, "100", 0),
            (4, "110", 2),
            (4, "0101", 5),
            (4, "00000000000010000000", 139),
        ] {
            let padded = format!("{bits:0<32}");
            let data = u32::from_str_radix(&padded, 2).unwrap().to_be_bytes();
            let mut reader = BitReader::new(&data);
            let mut course = Course { error_sum, ..START };
            let number = if folded & 1 == 1 { -(folded >> 1) - 1 } else { folded >> 1 };
            assert_eq!(difference(&mut reader, &mut course, 8), number, "{bits}");
            assert_eq!(reader.position(), bits.len().div_ceil(8));
        }
    }

    #[test]
    fn reading_goes_on_with_zeros_behind_the_end() {
        let mut reader = BitReader::new(&[0xa5, 0xff, 1]);
        assert_eq!((reader.bits(4), reader.bits(0), reader.bits(12)), (10, 0, 0x5ff));
        assert_eq!((reader.bits(32), reader.bits(32)), (1 << 24, 0));
        assert!(reader.position() > 3);
    }

    #[test]
    fn runs_end_with_a_sample_that_is_not_as_predicted() {
        // Whole pieces of 1, 1, 1, 1 and 2 samples, then one of 1 out of 2.
        let data = [0b1111_1010u8, 0];
        let (mut reader, mut run, mut level) = (BitReader::new(&data), Run::default(), 0);
        assert!(!run.is_on(false));
        for x in 0..7 {
            assert!(run.is_on(x == 0));
            assert!(run.goes_on(&mut reader, &mut level, x, 20), "sample {x}");
        }
        assert!(run.is_on(false) && !run.goes_on(&mut reader, &mut level, 7, 20));
        assert!(!run.is_on(false));
        assert_eq!(level, 4);
    }
}
