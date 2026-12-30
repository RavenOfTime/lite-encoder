//! The range coder (RFC 9043, 3.8.1): bits with a probability each, and numbers
//! made of them.
//!
//! A state is a byte: how likely a 1 is, in 256ths. Every bit coded with a state
//! moves it towards what the bit was.

/// How likely the bits of a number are, each in its place: whether it is 0, how
/// many bits it has, its sign and the bits themselves.
pub type States = [u8; 32];

/// The states before anything was coded.
pub const FRESH: States = [128; 32];

/// The first state of each group in [`States`].
const EXPONENT: usize = 1;
const SIGN: usize = 11;
const MANTISSA: usize = 22;

/// The largest exponent of a number that fits.
const MOST_BITS: u32 = 30;

/// The state after a 1, by the state before it (figure 24).
const AFTER_ONE: [u8; 256] = [
    0, 0, 0, 0, 0, 0, 0, 0, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37,
    37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 56, 57, 58, 59,
    60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 75, 76, 77, 78, 79, 80, 81, 82,
    83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104,
    105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 114, 115, 116, 117, 118, 119, 120, 121, 122,
    123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 133, 134, 135, 136, 137, 138, 139, 140,
    141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 152, 153, 154, 155, 156, 157, 158,
    159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 171, 172, 173, 174, 175, 176,
    177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 190, 191, 192, 194, 194,
    195, 196, 197, 198, 199, 200, 201, 202, 202, 204, 205, 206, 207, 208, 209, 209, 210, 211, 212,
    213, 215, 215, 216, 217, 218, 219, 220, 220, 222, 223, 224, 225, 226, 227, 227, 229, 229, 230,
    231, 232, 234, 234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 248, 0,
    0, 0, 0, 0, 0, 0,
];

/// The other table of the standard (figure 25), found by making pictures small.
pub const BETTER_AFTER_ONE: [u8; 256] = [
    0, 10, 10, 10, 10, 16, 16, 16, 28, 16, 16, 29, 42, 49, 20, 49, 59, 25, 26, 26, 27, 31, 33, 33,
    33, 34, 34, 37, 67, 38, 39, 39, 40, 40, 41, 79, 43, 44, 45, 45, 48, 48, 64, 50, 51, 52, 88, 52,
    53, 74, 55, 57, 58, 58, 74, 60, 101, 61, 62, 84, 66, 66, 68, 69, 87, 82, 71, 97, 73, 73, 82, 75,
    111, 77, 94, 78, 87, 81, 83, 97, 85, 83, 94, 86, 99, 89, 90, 99, 111, 92, 93, 134, 95, 98, 105,
    98, 105, 110, 102, 108, 102, 118, 103, 106, 106, 113, 109, 112, 114, 112, 116, 125, 115, 116,
    117, 117, 126, 119, 125, 121, 121, 123, 145, 124, 126, 131, 127, 129, 165, 130, 132, 138, 133,
    135, 145, 136, 137, 139, 146, 141, 143, 142, 144, 148, 147, 155, 151, 149, 151, 150, 152, 157,
    153, 154, 156, 168, 158, 162, 161, 160, 172, 163, 169, 164, 166, 184, 167, 170, 177, 174, 171,
    173, 182, 176, 180, 178, 175, 189, 179, 181, 186, 183, 192, 185, 200, 187, 191, 188, 190, 197,
    193, 196, 197, 194, 195, 196, 198, 202, 199, 201, 210, 203, 207, 204, 205, 206, 208, 214, 209,
    211, 221, 212, 213, 215, 224, 216, 217, 218, 219, 220, 222, 228, 223, 225, 226, 224, 227, 229,
    240, 230, 231, 232, 233, 234, 235, 236, 238, 239, 237, 242, 241, 243, 242, 244, 245, 246, 247,
    248, 249, 250, 251, 252, 252, 253, 254, 255,
];

/// Where a state goes after a 0 and after a 1.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Moves {
    after: [[u8; 256]; 2],
}

impl Default for Moves {
    fn default() -> Self {
        Moves::new(&[0; 256])
    }
}

impl Moves {
    /// The usual moves, each after a 1 changed by `delta`.
    pub fn new(delta: &[i32; 256]) -> Moves {
        let mut after = [[0; 256]; 2];
        for state in 0..256 {
            after[1][state] = i32::from(AFTER_ONE[state]).wrapping_add(delta[state]) as u8;
        }
        for state in 1..256 {
            // What a 1 is to a likely 1, a 0 is to a likely 0.
            after[0][state] = after[1][256 - state].wrapping_neg();
        }
        Moves { after }
    }

    /// What [`Moves::new`] needs to give [`BETTER_AFTER_ONE`].
    pub fn better_delta() -> [i32; 256] {
        std::array::from_fn(|i| i32::from(BETTER_AFTER_ONE[i]) - i32::from(AFTER_ONE[i]))
    }
}

/// Reads bits. Behind the end of the data it goes on with zeros.
#[derive(Debug, Clone)]
pub struct RangeDecoder<'a> {
    data: &'a [u8],
    /// How many bytes were taken, those behind the end included.
    taken: usize,
    /// The place in the range.
    low: u32,
    range: u32,
}

impl<'a> RangeDecoder<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        let first = |i: usize| u32::from(data.get(i).copied().unwrap_or(0));
        let (range, low) = (0xff00, first(0) << 8 | first(1));
        match low >= range {
            // No encoder writes this. The standard has it as the end.
            true => RangeDecoder { data: &[], taken: 2, low: range, range },
            false => RangeDecoder { data, taken: 2, low, range },
        }
    }

    /// How many bytes were needed for the bits so far.
    pub fn position(&self) -> usize {
        self.taken
    }

    #[inline(always)]
    fn fill(&mut self) {
        if self.range < 0x100 {
            self.range <<= 8;
            self.low = self.low << 8 | u32::from(self.data.get(self.taken).copied().unwrap_or(0));
            self.taken += 1;
        }
    }

    /// For bits that are often what they were before: the processor guesses them
    /// and goes on.
    #[inline(always)]
    pub fn bit(&mut self, moves: &Moves, state: &mut u8) -> bool {
        let place = usize::from(*state);
        let ones = (self.range * u32::from(*state)) >> 8;
        let zeros = self.range - ones;
        let bit = self.low >= zeros;
        if bit {
            self.low -= zeros;
            self.range = ones;
            *state = moves.after[1][place];
        } else {
            self.range = zeros;
            *state = moves.after[0][place];
        }
        self.fill();
        bit
    }

    /// The same for bits that nobody can guess. A wrong guess costs more than
    /// computing both ways.
    #[inline(always)]
    fn even_bit(&mut self, moves: &Moves, state: &mut u8) -> u32 {
        let place = usize::from(*state);
        let ones = (self.range * u32::from(*state)) >> 8;
        let zeros = self.range - ones;
        let bit = u32::from(self.low >= zeros);
        let mask = bit.wrapping_neg();
        self.low -= zeros & mask;
        self.range = zeros ^ ((zeros ^ ones) & mask);
        *state = moves.after[bit as usize][place];
        self.fill();
        bit
    }

    /// The size of a number, 0 or more. `None` if no picture has such numbers.
    #[inline(always)]
    fn size(&mut self, moves: &Moves, states: &mut States) -> Option<(u32, u32)> {
        if self.bit(moves, &mut states[0]) {
            return Some((0, 0));
        }
        let mut exponent = 0;
        while self.bit(moves, &mut states[EXPONENT + exponent.min(9) as usize]) {
            exponent += 1;
            if exponent > MOST_BITS {
                return None;
            }
        }
        let mut size = 1;
        for place in (0..exponent).rev() {
            size = size << 1 | self.even_bit(moves, &mut states[MANTISSA + place.min(9) as usize]);
        }
        Some((size, exponent))
    }

    pub fn unsigned(&mut self, moves: &Moves, states: &mut States) -> Option<u32> {
        self.size(moves, states).map(|(size, _)| size)
    }

    #[inline(always)]
    pub fn signed(&mut self, moves: &Moves, states: &mut States) -> Option<i32> {
        let (size, exponent) = self.size(moves, states)?;
        if size == 0 {
            return Some(0);
        }
        let minus = self.even_bit(moves, &mut states[SIGN + exponent.min(10) as usize]) as i32;
        Some((size as i32 ^ -minus) + minus)
    }
}

/// Writes bits that [`RangeDecoder`] reads.
#[derive(Debug, Clone)]
pub struct RangeEncoder {
    out: Vec<u8>,
    /// The beginning of the range in the lowest 16 bits; above them what is not
    /// written yet, and above that a carry into what is.
    low: u64,
    range: u32,
    /// How many bytes of `low` are not written.
    waiting: u32,
}

impl RangeEncoder {
    /// Writes behind what `out` has already.
    pub fn new(out: Vec<u8>) -> Self {
        RangeEncoder { out, low: 0, range: 0xff00, waiting: 0 }
    }

    #[inline(always)]
    pub fn bit(&mut self, moves: &Moves, state: &mut u8, bit: bool) {
        let place = usize::from(*state);
        let ones = (self.range * u32::from(*state)) >> 8;
        let zeros = self.range - ones;
        debug_assert!(ones > 0 && zeros > 0, "a state that cannot code both");
        // Computed both ways: which one it is can't be guessed.
        let mask = u32::from(bit).wrapping_neg();
        self.low += u64::from(zeros & mask);
        self.range = zeros ^ ((zeros ^ ones) & mask);
        *state = moves.after[usize::from(bit)][place];
        if self.range < 0x100 {
            self.range <<= 8;
            self.low <<= 8;
            self.waiting += 1;
            if self.waiting == 4 {
                self.write();
            }
        }
    }

    #[inline(never)]
    fn write(&mut self) {
        let bytes = self.low >> 16;
        self.low &= 0xffff;
        if bytes >> (8 * self.waiting) != 0 {
            let full = self.out.iter().rev().take_while(|&&byte| byte == 0xff).count();
            let start = self.out.len() - full;
            self.out[start..].fill(0);
            // The first byte is below 255, as `low` begins below the range.
            self.out[start - 1] += 1;
        }
        self.out.extend((0..self.waiting).rev().map(|i| (bytes >> (8 * i)) as u8));
        self.waiting = 0;
    }

    #[inline(always)]
    fn size(&mut self, moves: &Moves, states: &mut States, size: u32) -> u32 {
        self.bit(moves, &mut states[0], size == 0);
        if size == 0 {
            return 0;
        }
        let exponent = size.ilog2();
        for i in 0..exponent {
            self.bit(moves, &mut states[EXPONENT + i.min(9) as usize], true);
        }
        self.bit(moves, &mut states[EXPONENT + exponent.min(9) as usize], false);
        for place in (0..exponent).rev() {
            self.bit(moves, &mut states[MANTISSA + place.min(9) as usize], size >> place & 1 == 1);
        }
        exponent
    }

    pub fn unsigned(&mut self, moves: &Moves, states: &mut States, number: u32) {
        self.size(moves, states, number);
    }

    #[inline(always)]
    pub fn signed(&mut self, moves: &Moves, states: &mut States, number: i32) {
        let exponent = self.size(moves, states, number.unsigned_abs());
        if number != 0 {
            self.bit(moves, &mut states[SIGN + exponent.min(10) as usize], number < 0);
        }
    }

    /// The bytes of a slice, ended so that a decoder finds where the range coder
    /// stops (3.8.1.1.1): it reads one more bit, and then it has read just one
    /// byte too many. What was coded is read right whatever that byte is.
    pub fn finish_slice(mut self, moves: &Moves) -> Vec<u8> {
        self.bit(moves, &mut 129, false);
        // The first number of the range whose last byte is 0. There is one, as
        // the range has 256 numbers or more. With the largest last byte it can be
        // above the range, but not above that before the bit, and then the bit
        // is read as a 1, which leaves no less.
        self.low = (self.low + 0xff) >> 8 << 8;
        self.write();
        self.low <<= 8;
        self.waiting = 1;
        self.write();
        self.out
    }

    /// The bytes. What was coded is read right whatever comes behind them.
    pub fn finish(mut self) -> Vec<u8> {
        self.write();
        self.low <<= 16;
        self.waiting = 2;
        self.write();
        self.out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Numbers of all sizes, in an order that has nothing regular.
    fn numbers() -> Vec<i32> {
        let mut state = 7u32;
        (0..4000)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let size = (state >> 8) & ((1 << (state >> 27).min(24)) - 1);
                if state & 1 == 1 { -(size as i32) } else { size as i32 }
            })
            .collect()
    }

    #[test]
    fn what_is_written_is_read_whatever_follows() {
        for moves in [Moves::default(), Moves::new(&Moves::better_delta())] {
            for count in [0, 1, 2, 3, 50, 4000] {
                let numbers = &numbers()[..count];
                let mut coder = RangeEncoder::new(vec![9]);
                let (mut signed, mut unsigned) = (FRESH, FRESH);
                for &number in numbers {
                    coder.signed(&moves, &mut signed, number);
                    coder.unsigned(&moves, &mut unsigned, number.unsigned_abs());
                }
                let data = coder.finish();
                assert_eq!(data[0], 9);
                for behind in [&[][..], &[0; 5], &[255; 5]] {
                    let data = [&data[1..], behind].concat();
                    let mut decoder = RangeDecoder::new(&data);
                    let (mut signed, mut unsigned) = (FRESH, FRESH);
                    for &number in numbers {
                        assert_eq!(decoder.signed(&moves, &mut signed), Some(number));
                        let size = decoder.unsigned(&moves, &mut unsigned);
                        assert_eq!(size, Some(number.unsigned_abs()));
                    }
                    assert!(decoder.position() <= data.len() + 2);
                }
            }
        }
    }

    #[test]
    fn the_end_of_a_slice_is_where_the_standard_wants_it() {
        for moves in [Moves::default(), Moves::new(&Moves::better_delta())] {
            for count in 0..600 {
                let numbers = &numbers()[count..2 * count];
                let (mut coder, mut states) = (RangeEncoder::new(Vec::new()), FRESH);
                numbers.iter().for_each(|&number| coder.signed(&moves, &mut states, number));
                let data = coder.finish_slice(&moves);
                for behind in [0, 1, 2, 255] {
                    let data = [&data[..], &[behind, 77]].concat();
                    let (mut decoder, mut states) = (RangeDecoder::new(&data), FRESH);
                    for &number in numbers {
                        assert_eq!(decoder.signed(&moves, &mut states), Some(number));
                    }
                    decoder.bit(&moves, &mut 129);
                    assert_eq!(decoder.position() - 1, data.len() - 2, "{count} numbers");
                }
            }
        }
    }

    /// Bits that are nearly always as expected push `low` to where a carry
    /// runs through many bytes.
    #[test]
    fn carries_run_through_bytes_that_were_held_back() {
        let moves = Moves::default();
        for unlikely in [97, 1009, 3001] {
            let bits: Vec<bool> = (1..60_000).map(|i| i % unlikely != 0).collect();
            let (mut coder, mut state) = (RangeEncoder::new(Vec::new()), 128);
            bits.iter().for_each(|&bit| coder.bit(&moves, &mut state, bit));
            let data = coder.finish();
            let (mut decoder, mut state) = (RangeDecoder::new(&data), 128);
            assert!(bits.iter().all(|&bit| decoder.bit(&moves, &mut state) == bit));
        }
    }

    #[test]
    fn numbers_that_never_end_are_refused() {
        let moves = Moves::default();
        for (ones, wanted) in [(3, true), (30, true), (31, false), (500, false)] {
            let (mut coder, mut states) = (RangeEncoder::new(Vec::new()), FRESH);
            coder.bit(&moves, &mut states[0], false);
            for i in 0..ones {
                coder.bit(&moves, &mut states[EXPONENT + i.min(9)], true);
            }
            coder.bit(&moves, &mut states[EXPONENT + 9.min(ones)], false);
            let data = coder.finish();
            let number = RangeDecoder::new(&data).unsigned(&moves, &mut FRESH.clone());
            assert_eq!(number.is_some(), wanted, "{ones} bits");
        }
        // Data above the range is taken as its end: every bit is a 1.
        let mut decoder = RangeDecoder::new(&[0xff; 40]);
        assert!((0..1000).all(|_| decoder.bit(&moves, &mut 1)));
    }
}
