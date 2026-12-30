//! The code for residuals: a Golomb code whose parameter follows a running mean
//! of the numbers before, with rows of zeros counted when that mean is small.

use super::bits::BitWriter;
use super::Setup;
use crate::Error;

/// The mean has this many bits behind the point.
const FRACTION: u32 = 9;

/// So many ones in front of a number mean that it follows as it is.
const ESCAPE: u32 = 9;

/// Numbers above this one end what the mean has learned.
const LARGE: u32 = 0xffff;

/// The running mean, and what it says about the next number.
#[derive(Debug, Clone, Copy)]
pub(super) struct Mean {
    value: u32,
    /// How fast it follows.
    rate: u32,
    limit: u32,
}

impl Mean {
    /// `factor` is stated for each channel, in quarters.
    pub(super) fn new(setup: &Setup, factor: u32) -> Self {
        Mean {
            value: setup.initial_history.into(),
            rate: u32::from(setup.history_mult) * factor / 4,
            limit: setup.rice_limit.into(),
        }
    }

    /// The parameter for the next number.
    #[inline(always)]
    fn parameter(self) -> u32 {
        (31 - ((self.value >> FRACTION) + 3).leading_zeros()).min(self.limit)
    }

    /// Take in a `number` as it was written, and `more` that was left out of it.
    #[inline(always)]
    fn learn(&mut self, number: u32, more: u32) {
        self.value = if number > LARGE {
            LARGE
        } else {
            (self.rate * (number + more) + self.value) - ((self.rate * self.value) >> FRACTION)
        };
    }

    /// Whether the next thing is how many zeros follow.
    #[inline(always)]
    fn expects_zeros(self) -> bool {
        self.value << 2 < 1 << FRACTION
    }

    /// The parameter for that count, and the number that stands for a one in front.
    #[inline(always)]
    fn zeros_parameter(self) -> (u32, u32) {
        let parameter = self.value.leading_zeros() - 24 + ((self.value + 16) >> 6);
        (parameter, ((1 << parameter) - 1) & ((1 << self.limit) - 1))
    }
}

/// Reads codes out of a packet.
pub(super) struct Codes<'a> {
    data: &'a [u8],
    /// The next bit.
    pub(super) at: usize,
}

impl<'a> Codes<'a> {
    pub(super) fn new(data: &'a [u8], at: usize) -> Self {
        Codes { data, at }
    }

    /// The next 57 bits or more, from the top. There are zeros behind the end.
    #[inline(always)]
    fn window(&self) -> u64 {
        let index = self.at >> 3;
        let bytes = match self.data.get(index..index + 8) {
            Some(bytes) => u64::from_be_bytes(bytes.try_into().unwrap_or_default()),
            None => {
                let mut bytes = [0; 8];
                let rest = self.data.get(index..).unwrap_or_default();
                bytes[..rest.len()].copy_from_slice(rest);
                u64::from_be_bytes(bytes)
            }
        };
        bytes << (self.at & 7)
    }

    /// A number with this `parameter`, where a one in front stands for `one`, or one of
    /// `bits` bits.
    #[inline(always)]
    fn number(&mut self, parameter: u32, one: u32, bits: u32) -> u32 {
        let window = self.window();
        let ones = (!window).leading_zeros();
        if ones >= ESCAPE {
            self.at += (ESCAPE + bits) as usize;
            return ((window << ESCAPE) >> (64 - bits)) as u32;
        }
        // A rest of 0 takes one bit less than any other.
        let rest = ((window << (ones + 1)) >> (64 - parameter)) as u32;
        let is_long = rest > 1;
        self.at += (ones + parameter + u32::from(is_long)) as usize;
        ones * one + if is_long { rest - 1 } else { 0 }
    }

    /// Fill `out` with numbers. `bits` is the size of a sample.
    pub(super) fn read(&mut self, mut mean: Mean, bits: u32, out: &mut [i32]) -> Result<(), Error> {
        let mut out = out.iter_mut();
        // Behind a row of zeros comes no zero.
        let mut is_more = 0;
        while let Some(to) = out.next() {
            let parameter = mean.parameter();
            let number = self.number(parameter, (1 << parameter) - 1, bits);
            mean.learn(number, is_more);
            // An odd number stands for a negative one.
            let folded = number.wrapping_add(is_more);
            *to = (folded >> 1) as i32 ^ -((folded & 1) as i32);
            is_more = 0;
            if mean.expects_zeros() && !out.as_slice().is_empty() {
                let (parameter, one) = mean.zeros_parameter();
                let count = self.number(parameter, one, 16);
                let left = out.as_slice().len();
                if count as usize > left {
                    return Err(Error::Decode("ALAC packet has too many zeros".into()));
                }
                out.by_ref().take(count as usize).for_each(|to| *to = 0);
                is_more = u32::from(count < LARGE);
                mean.value = 0;
            }
        }
        if self.at > self.data.len() * 8 {
            return Err(Error::Decode("ALAC packet ends too early".into()));
        }
        Ok(())
    }
}

/// 2^32 divided by what a one in front stands for, rounded up, for every parameter.
const PARTS: [u64; 32] = {
    let mut parts = [0; 32];
    let mut at = 1;
    while at < 32 {
        parts[at] = (1_u64 << 32).div_ceil((1 << at) - 1);
        at += 1;
    }
    parts
};

#[inline(always)]
fn write_number(out: &mut BitWriter, value: u32, parameter: u32, bits: u32) {
    let one = (1 << parameter) - 1;
    // Divided by multiplying, which is exact for parameters up to 14.
    let ones = ((u64::from(value) * PARTS[parameter as usize]) >> 32) as u32;
    if value >= ESCAPE * one {
        out.write((1 << ESCAPE) - 1, ESCAPE);
        out.write(value, bits);
        return;
    }
    let rest = value - ones * one;
    // The ones, a zero, and the rest with one more, which has a zero in front if it is
    // none.
    let front = ((1 << ones) - 1) << 1;
    if rest == 0 {
        out.write(front << (parameter - 1), ones + parameter);
    } else {
        out.write(front << parameter | (rest + 1), ones + 1 + parameter);
    }
}

/// Write `numbers`, which fit in `bits` bits each.
pub(super) fn write(out: &mut BitWriter, mut mean: Mean, bits: u32, numbers: &[i32]) {
    let mut rest = numbers;
    let mut is_more = 0;
    while let Some((&number, behind)) = rest.split_first() {
        rest = behind;
        // The sign goes to the lowest bit.
        let number = (((number << 1) ^ (number >> 31)) as u32).wrapping_sub(is_more);
        let parameter = mean.parameter();
        write_number(out, number, parameter, bits);
        mean.learn(number, is_more);
        is_more = 0;
        if mean.expects_zeros() && !rest.is_empty() {
            let count = rest.iter().take(LARGE as usize).take_while(|&&number| number == 0).count();
            rest = &rest[count..];
            write_number(out, count as u32, mean.zeros_parameter().0, 16);
            is_more = u32::from((count as u32) < LARGE);
            mean.value = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_come_back() {
        let setup = Setup::new(2, 44_100, 16);
        let mut state = 1_u32;
        let mut random = |below: u32| {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (state >> 8) % below
        };
        let noise = |size: u32, random: &mut dyn FnMut(u32) -> u32| -> Vec<i32> {
            (0..4096).map(|_| random(2 * size + 1) as i32 - size as i32).collect()
        };
        let mut cases = vec![vec![0; 4096], vec![0; 70_000], vec![5], vec![-65_536, 65_535, 0, 0, 1]];
        for size in [0, 1, 2, 10, 300, 65_535] {
            cases.push(noise(size, &mut random));
        }
        // Rows of zeros of every length, and now and then something large.
        let mut rows = Vec::new();
        for length in 0..300 {
            rows.extend(vec![0; length]);
            rows.push(if length % 7 == 0 { 60_000 } else { 1 - 2 * (length as i32 % 2) });
        }
        cases.push(rows);
        for factor in [1, 4, 7] {
            for numbers in &cases {
                let mean = Mean::new(&setup, factor);
                let mut out = BitWriter::with_capacity(0);
                write(&mut out, mean, 17, numbers);
                let bits = out.bit_len();
                let bytes = out.into_bytes();
                let mut codes = Codes::new(&bytes, 0);
                let mut back = vec![9; numbers.len()];
                codes.read(mean, 17, &mut back).unwrap();
                assert!(back == *numbers, "{} numbers", numbers.len());
                assert_eq!(codes.at, bits);
            }
        }
    }

    #[test]
    fn dividing_by_multiplying_is_exact() {
        for (parameter, part) in PARTS.iter().enumerate().take(15).skip(1) {
            let one = (1_u32 << parameter) - 1;
            for value in 0..ESCAPE * one {
                assert_eq!((u64::from(value) * part) >> 32, u64::from(value / one));
            }
        }
    }

    #[test]
    fn a_packet_that_ends_early_is_noticed() {
        let setup = Setup::new(1, 44_100, 16);
        let mean = Mean::new(&setup, 4);
        let mut out = vec![0; 4096];
        assert!(Codes::new(&[0x55; 100], 0).read(mean, 16, &mut out).is_err());
        assert!(Codes::new(&[0xff; 100], 0).read(mean, 16, &mut out).is_err());
        assert!(Codes::new(&[], 0).read(mean, 16, &mut out).is_err());
    }
}
