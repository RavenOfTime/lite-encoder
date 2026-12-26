//! The boolean decoder (RFC 6386, section 7) that everything in a VP8 frame but
//! its first bytes is coded with.

/// Reads bools with known probabilities, and what is made of them.
///
/// `value` has the RFC's `value` in its top byte and the bits after it below, so
/// doubling the range is one shift and there is nothing to load most of the time.
///
/// Past the end of the data the decoder reads zero bits. An encoder may leave out
/// zero bytes at the end, and [`Self::lacks_more_than`] tells that from missing data.
///
/// Small enough to copy: a loop that reads much works on a copy of its own, which
/// the compiler then keeps in registers.
#[derive(Clone, Copy, Debug)]
pub struct BoolDecoder<'a> {
    data: &'a [u8],
    /// Bytes taken into `value` so far. It runs on past the end of `data`,
    /// counting the zero bytes read there.
    next: usize,
    value: u64,
    /// How many bits below the top byte of `value` are loaded. Negative once
    /// bits are missing in the top byte itself.
    loaded: i32,
    /// 128 to 255 between two calls.
    range: u32,
}

impl<'a> BoolDecoder<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        BoolDecoder { data, next: 0, value: 0, loaded: -8, range: 255 }
    }

    /// The six bytes at `next`, at the bottom of a word. Not a method, so that a
    /// call does not force a decoder out of its registers.
    #[inline(never)]
    fn six_bytes(data: &[u8], next: usize) -> u64 {
        let mut word = [0; 8];
        match data.get(next..next + 6) {
            Some(bytes) => word[2..].copy_from_slice(bytes),
            None => {
                let left = data.get(next..).unwrap_or(&[]);
                word[2..2 + left.len()].copy_from_slice(left);
            }
        }
        u64::from_be_bytes(word)
    }

    /// A bool that is false with a probability of `probability` in 256.
    #[inline(always)]
    pub fn read(&mut self, probability: u8) -> bool {
        if self.loaded < 0 {
            // One call shifts by seven at most, so `loaded` is -8 or more. The
            // new bits follow the last one there is.
            self.value |= Self::six_bytes(self.data, self.next) << (8 - self.loaded);
            self.loaded += 48;
            self.next += 6;
        }
        let split = 1 + (((self.range - 1) * u32::from(probability)) >> 8);
        let split_value = u64::from(split) << 56;
        let bit = self.value >= split_value;
        if bit {
            self.range -= split;
            self.value -= split_value;
        } else {
            self.range = split;
        }
        let doublings = self.range.leading_zeros() - 24;
        self.range <<= doublings;
        self.value <<= doublings;
        self.loaded -= doublings as i32;
        bit
    }

    /// Bool(128), a plain bit (section 8).
    #[inline(always)]
    pub fn flag(&mut self) -> bool {
        self.read(128)
    }

    /// L(n): an unsigned number of `n` bits, the highest first.
    pub fn literal(&mut self, n: u32) -> u8 {
        (0..n).fold(0, |value, _| value << 1 | u8::from(self.flag()))
    }

    /// `n` bits and then a sign.
    pub fn signed(&mut self, n: u32) -> i8 {
        let size = self.literal(n) as i8;
        if self.flag() { -size } else { size }
    }

    /// A flag, and [`Self::signed`] if it is set.
    pub fn optional_signed(&mut self, n: u32) -> Option<i8> {
        self.flag().then(|| self.signed(n))
    }

    /// Where the decoder is, without the data.
    pub fn pause(&self) -> Paused {
        Paused { next: self.next, value: self.value, loaded: self.loaded, range: self.range }
    }

    /// Whether more than `bytes` were read behind the end of the data. What it
    /// reads ahead, up to a byte, does not count.
    pub fn lacks_more_than(&self, bytes: usize) -> bool {
        let used = self.next as i64 * 8 - i64::from(self.loaded) - 8;
        used > (self.data.len() + bytes) as i64 * 8
    }
}

/// A [`BoolDecoder`] that lets go of its data, to go on somewhere else.
#[derive(Clone, Copy, Debug)]
pub struct Paused {
    next: usize,
    value: u64,
    loaded: i32,
    range: u32,
}

impl Paused {
    /// `data` is what the decoder was made with.
    pub fn resume(self, data: &[u8]) -> BoolDecoder<'_> {
        let Paused { next, value, loaded, range } = self;
        BoolDecoder { data, next, value, loaded, range }
    }
}

/// Codes `bools`, each with its probability, so that tests can make streams. The
/// encoder of section 7.3 in its simplest form: a number as long as the stream.
#[cfg(test)]
pub(crate) fn encode(bools: &[(bool, u8)]) -> Vec<u8> {
    // The bits settled so far, and then the eight that are not.
    let mut settled: Vec<bool> = Vec::new();
    let (mut bottom, mut range) = (0u32, 255u32);
    let carry = |settled: &mut Vec<bool>| {
        let at = settled.iter().rposition(|&bit| !bit).expect("the number is below 1");
        settled[at] = true;
        settled[at + 1..].fill(false);
    };
    for &(bit, probability) in bools {
        let split = 1 + (((range - 1) * u32::from(probability)) >> 8);
        if bit {
            bottom += split;
            range -= split;
        } else {
            range = split;
        }
        if bottom > 255 {
            bottom -= 256;
            carry(&mut settled);
        }
        while range < 128 {
            settled.push(bottom & 128 != 0);
            bottom = bottom << 1 & 255;
            range <<= 1;
        }
    }
    settled.extend((0..8).rev().map(|at| bottom >> at & 1 != 0));
    settled.chunks(8).map(|bits| (0..8).fold(0, |byte, i| byte << 1 | u8::from(bits.get(i) == Some(&true)))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Repeatable bools with probabilities of all sizes.
    fn bools(count: usize) -> Vec<(bool, u8)> {
        let mut state = 0x1234_5678u32;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        (0..count)
            .map(|_| {
                let probability = (next() % 255 + 1) as u8;
                (next() % 256 >= u32::from(probability), probability)
            })
            .collect()
    }

    #[test]
    fn it_reads_what_was_coded() {
        let bools = bools(5000);
        let data = encode(&bools);
        let mut decoder = BoolDecoder::new(&data);
        for (i, &(bit, probability)) in bools.iter().enumerate() {
            assert_eq!(decoder.read(probability), bit, "bool {i}");
        }
        assert!(!decoder.lacks_more_than(0));
    }

    #[test]
    fn numbers_have_their_highest_bit_first() {
        let bits = [1, 0, 1, 1, 0, 1, 1, 1, 0, 1].map(|bit| (bit == 1, 128));
        let data = encode(&bits);
        let mut decoder = BoolDecoder::new(&data);
        assert_eq!(decoder.literal(4), 0b1011);
        assert_eq!(decoder.optional_signed(3), None);
        assert_eq!(decoder.optional_signed(3), Some(-0b110));
    }

    #[test]
    fn missing_data_is_noticed_and_reads_as_zeros() {
        let bools = bools(2000);
        let mut data = encode(&bools);
        let all = data.len();
        for left_out in [0, 1, 2, 3, 40, all] {
            data.truncate(all - left_out);
            let mut decoder = BoolDecoder::new(&data);
            for &(_, probability) in &bools {
                decoder.read(probability);
            }
            // The coder writes a byte more than it needs.
            assert_eq!(decoder.lacks_more_than(2), left_out > 3, "{left_out} of {all} bytes");
            assert_eq!(decoder.lacks_more_than(100), left_out == all, "{left_out} of {all} bytes");
        }
        let mut nothing = BoolDecoder::new(&[]);
        assert!((0..17).all(|_| !nothing.flag()) && !nothing.lacks_more_than(2));
        assert!(!nothing.flag() && nothing.lacks_more_than(2));
    }
}
