//! The symbol decoder (8.2): initialization, symbols with CDF adaptation,
//! plain bits, and the check of a tile's last bits.

use super::cdf::Cdf;
use crate::Error;

/// Bits of `SymbolDecoder::window` below `SymbolValue`.
const BELOW: u32 = 48;

/// Reads the symbols of one tile.
pub struct SymbolDecoder<'a> {
    data: &'a [u8],
    /// Bytes put into the window. It goes on counting past the end of the
    /// data, where the specification reads zeros.
    taken: usize,
    /// `SymbolValue` in the top 16 bits, and below it the bits it takes in
    /// next. The specification keeps the inverse of the coded bits, so what
    /// follows the end of the data is ones.
    window: u64,
    /// How many of the bits below `SymbolValue` are filled.
    filled: i32,
    /// `SymbolRange`.
    range: u32,
    /// `disable_cdf_update` is 0.
    adapt: bool,
}

impl<'a> SymbolDecoder<'a> {
    /// `init_symbol()` (8.2.2) for the bytes of a tile.
    pub fn new(data: &'a [u8], adapt: bool) -> Self {
        let mut decoder = SymbolDecoder {
            data,
            taken: 0,
            window: 0,
            // SymbolValue starts with 15 bits: its top bit stays 0.
            filled: -15,
            range: 1 << 15,
            adapt,
        };
        decoder.refill();
        decoder
    }

    /// Fills the window with whole bytes.
    #[inline]
    fn refill(&mut self) {
        let mut shift = BELOW as i32 - 8 - self.filled;
        while shift >= 0 {
            let byte = self.data.get(self.taken).copied().unwrap_or(0);
            self.window |= u64::from(!byte) << shift;
            self.taken += 1;
            self.filled += 8;
            shift -= 8;
        }
    }

    /// Takes the part of the range from `low` to `high`, and scales it back
    /// up to 16 bits.
    #[inline]
    fn renormalize(&mut self, low: u32, high: u32) {
        self.window -= u64::from(low) << BELOW;
        let range = high - low;
        let bits = range.leading_zeros() - 16;
        self.range = range << bits;
        self.window <<= bits;
        self.filled -= bits as i32;
        if self.filled < 0 {
            self.refill();
        }
    }

    /// `read_symbol()` (8.2.6).
    #[inline]
    pub fn symbol<const M: usize>(&mut self, cdf: &mut Cdf<M>) -> usize {
        self.read(&mut cdf.0)
    }

    #[inline(always)]
    fn read(&mut self, cdf: &mut [u16]) -> usize {
        let n = cdf.len() - 1;
        let value = (self.window >> BELOW) as u32;
        let scale = self.range >> 8;
        let mut low = self.range;
        let mut high = low;
        let mut symbol = 0;
        for (i, &c) in cdf[..n].iter().enumerate() {
            high = low;
            low = (scale * ((32768 - u32::from(c)) >> 6)) >> 1;
            low += 4 * (n - i - 1) as u32;
            symbol = i;
            if value >= low {
                break;
            }
        }
        self.renormalize(low, high);
        if self.adapt {
            adapt(cdf, symbol);
        }
        symbol
    }

    /// `read_symbol()` for two symbols.
    #[inline]
    pub fn flag(&mut self, cdf: &mut Cdf<3>) -> bool {
        self.symbol(cdf) != 0
    }

    /// `read_bool()` (8.2.3).
    #[inline]
    pub fn bit(&mut self) -> u32 {
        let value = (self.window >> BELOW) as u32;
        // The general formula with a CDF of 1 << 14.
        let middle = (((self.range >> 8) * 256) >> 1) + 4;
        if value >= middle {
            self.renormalize(middle, self.range);
            0
        } else {
            self.renormalize(0, middle);
            1
        }
    }

    /// `read_literal()` (8.2.5).
    pub fn literal(&mut self, n: u32) -> u32 {
        (0..n).fold(0, |value, _| value << 1 | self.bit())
    }

    /// `read_symbol()` for a two-symbol CDF that is made for one use.
    pub fn flag_with(&mut self, first: u16) -> bool {
        let adapt = std::mem::replace(&mut self.adapt, false);
        let symbol = self.read(&mut [first, 32768, 0]);
        self.adapt = adapt;
        symbol != 0
    }

    /// `SymbolMaxBits`: bits of data left, or the number of zeros read past
    /// the end as a negative number.
    fn max_bits(&self) -> i64 {
        self.data.len() as i64 * 8 - (self.taken as i64 * 8 - i64::from(self.filled))
    }

    /// Whether more was read than the data of a valid tile holds (8.2.4).
    pub fn is_exhausted(&self) -> bool {
        self.max_bits() < -14
    }

    /// `exit_symbol()` (8.2.4): the last bits read must be a one with zeros
    /// up to the end of the tile. A tile that was decoded wrongly almost
    /// never ends like that.
    pub fn finish(self) -> Result<(), Error> {
        let wrong = |what: &str| Err(Error::Decode(format!("AV1 tile {what}")));
        if self.is_exhausted() {
            return wrong("ends too early");
        }
        let trailing = (self.data.len() as i64 * 8 - self.max_bits() - 15) as usize;
        let last = self.data[trailing >> 3] << (trailing & 7);
        if last != 0x80 || self.data[(trailing >> 3) + 1..].iter().any(|&b| b != 0) {
            return wrong("does not end with its trailing bits");
        }
        Ok(())
    }
}

/// The adaptation at the end of `read_symbol()`: every value moves towards
/// what would have made the symbol certain, fast at first.
#[inline(always)]
fn adapt(cdf: &mut [u16], symbol: usize) {
    let n = cdf.len() - 1;
    let count = cdf[n];
    let rate = 3 + u32::from(count > 15) + u32::from(count > 31) + n.ilog2().min(2);
    for (i, value) in cdf[..n - 1].iter_mut().enumerate() {
        if i < symbol {
            *value -= *value >> rate;
        } else {
            *value += (32768 - *value) >> rate;
        }
    }
    cdf[n] = count + u16::from(count < 32);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The decoder as section 8.2 words it, one bit at a time.
    struct Direct<'a> {
        data: &'a [u8],
        pos: usize,
        value: u32,
        range: u32,
        max_bits: i64,
    }

    impl<'a> Direct<'a> {
        fn new(data: &'a [u8]) -> Self {
            let bits = (data.len() * 8).min(15);
            let max_bits = data.len() as i64 * 8 - 15;
            let mut d = Direct { data, pos: 0, value: 0, range: 1 << 15, max_bits };
            let buf = d.f(bits) << (15 - bits);
            d.value = ((1 << 15) - 1) ^ buf;
            d
        }

        fn f(&mut self, n: usize) -> u32 {
            (0..n).fold(0, |x, _| {
                let bit = self.data[self.pos >> 3] >> (7 - (self.pos & 7)) & 1;
                self.pos += 1;
                x << 1 | u32::from(bit)
            })
        }

        fn symbol(&mut self, cdf: &mut [u16]) -> usize {
            let n = cdf.len() - 1;
            let (mut cur, mut prev) = (self.range, 0);
            let mut symbol = 0;
            for (i, &c) in cdf[..n].iter().enumerate() {
                symbol = i;
                prev = cur;
                let f = (1 << 15) - u32::from(c);
                cur = (((self.range >> 8) * (f >> 6)) >> 1) + 4 * (n - i - 1) as u32;
                if self.value >= cur {
                    break;
                }
            }
            self.range = prev - cur;
            self.value -= cur;
            let bits = 15 - self.range.ilog2();
            self.range <<= bits;
            let num = i64::from(bits).min(self.max_bits.max(0)) as u32;
            let new = self.f(num as usize) << (bits - num);
            self.value = new ^ (((self.value + 1) << bits) - 1);
            self.max_bits -= i64::from(bits);
            let rate = 3
                + u32::from(cdf[n] > 15)
                + u32::from(cdf[n] > 31)
                + (n as u32).ilog2().min(2);
            for (i, c) in cdf[..n - 1].iter_mut().enumerate() {
                let tmp = if i >= symbol { 1 << 15 } else { 0 };
                if tmp < *c {
                    *c -= (*c - tmp) >> rate;
                } else {
                    *c += (tmp - *c) >> rate;
                }
            }
            cdf[n] += u16::from(cdf[n] < 32);
            symbol
        }
    }

    #[test]
    fn a_small_buffer_worked_out_by_hand() {
        // 0x60 0x00: buf is 0110000 00000000 = 12288, so SymbolValue is
        // 32767 - 12288 = 20479 with a range of 32768.
        let mut d = SymbolDecoder::new(&[0x60, 0x00], true);
        assert_eq!(d.window >> 48, 20479);
        // CDF 8192: cur = (128 * (24576 >> 6)) >> 1 = 24576, plus 4 = 24580.
        // 20479 is below it, so the symbol is not 0; the last cur is 0, so
        // the symbol is 1 and the range 24580. That has 15 bits, one too few,
        // so one bit comes in, a 0: value = 2 * 20479 + 1 = 40959, and the
        // range is 49160.
        let mut cdf = Cdf([8192, 32768, 0]);
        assert_eq!(d.symbol(&mut cdf), 1);
        assert_eq!((d.window >> 48, d.range), (40959, 49160));
        // Two symbols, first use: rate 3 + 1 = 4. 8192 - (8192 >> 4) = 7680.
        assert_eq!(cdf, Cdf([7680, 32768, 1]));
        // read_bool: middle = ((192 * 256) >> 1) + 4 = 24580. 40959 is not
        // below it: bit 0, value 16379, range 24580, scaled by one bit that
        // lies past the data, which reads as 0.
        assert_eq!(d.bit(), 0);
        assert_eq!((d.window >> 48, d.range), (32759, 49160));
    }

    #[test]
    fn adaptation_slows_down_with_use_and_with_more_symbols() {
        // rate = 3 + (count > 15) + (count > 31) + min(log2(n), 2).
        let first_after = |n: usize, count: u16| {
            let mut cdf: Vec<u16> = (1..=n).map(|i| (32768 * i / n) as u16).collect();
            cdf[0] = 8192;
            cdf.push(count);
            adapt(&mut cdf, 0);
            (cdf[0] - 8192, cdf[n])
        };
        let step = |rate: u32| 24576u16 >> rate;
        assert_eq!(first_after(2, 0), (step(4), 1));
        assert_eq!(first_after(3, 0), (step(4), 1));
        assert_eq!(first_after(4, 0), (step(5), 1));
        assert_eq!(first_after(16, 0), (step(5), 1));
        assert_eq!(first_after(2, 15), (step(4), 16));
        assert_eq!(first_after(2, 16), (step(5), 17));
        assert_eq!(first_after(2, 31), (step(5), 32));
        assert_eq!(first_after(2, 32), (step(6), 32));
        assert_eq!(first_after(8, 32), (step(7), 32));
    }

    #[test]
    fn it_matches_the_specification_bit_by_bit() {
        let mut seed = 1u32;
        let mut random = || {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
            (seed >> 16) as u8
        };
        for length in [1, 2, 3, 7, 40, 200] {
            let data: Vec<u8> = (0..length).map(|_| random()).collect();
            let mut direct = Direct::new(&data);
            let mut fast = SymbolDecoder::new(&data, true);
            let mut a = [Cdf([4000, 9000, 20000, 32768, 0]); 2];
            let mut b = [Cdf([30000, 32768, 0]); 2];
            while direct.max_bits > -14 {
                assert_eq!(direct.symbol(&mut a[0].0), fast.symbol(&mut a[1]));
                assert_eq!(direct.symbol(&mut b[0].0), usize::from(fast.flag(&mut b[1])));
                assert_eq!(direct.symbol(&mut [1 << 14, 1 << 15, 0]) as u32, fast.bit());
                assert_eq!(direct.symbol(&mut [700, 1 << 15, 0]) != 0, fast.flag_with(700));
                assert_eq!((direct.range, direct.max_bits), (fast.range, fast.max_bits()));
                assert_eq!(u64::from(direct.value), fast.window >> 48);
            }
            assert_eq!(a[0], a[1]);
            assert_eq!(b[0], b[1]);
        }
    }

    #[test]
    fn a_tile_must_end_with_a_one_and_zeros() {
        // Nothing read yet: 15 bits are in SymbolValue, so the trailing one
        // is the first bit.
        assert!(SymbolDecoder::new(&[0x80, 0, 0], true).finish().is_ok());
        assert!(SymbolDecoder::new(&[0x80], true).finish().is_ok());
        assert!(SymbolDecoder::new(&[0xc0, 0], true).finish().is_err());
        assert!(SymbolDecoder::new(&[0x40, 0], true).finish().is_err());
        assert!(SymbolDecoder::new(&[0x80, 0, 1], true).finish().is_err());
        // Reading past the end is found, however long it goes on.
        let mut d = SymbolDecoder::new(&[0xff], true);
        for _ in 0..100 {
            d.bit();
        }
        assert!(d.is_exhausted());
        assert!(d.finish().is_err());
    }
}
