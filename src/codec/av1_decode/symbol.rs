//! The symbol decoder (8.2): initialization, symbols with CDF adaptation,
//! plain bits, and the check of a tile's last bits.

use super::cdf::{Cdf, Fours, Targets, TARGETS};
use crate::Error;

/// Bits of `SymbolDecoder::window` below `SymbolValue`.
const BELOW: u32 = 48;

/// Reads the symbols of one tile.
#[derive(Clone)]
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
    /// [`TARGETS`]. If the compiler knew the table it would put together a part
    /// of each entry by itself, which takes longer than to load it.
    targets: &'static Targets,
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
            targets: &TARGETS,
        };
        decoder.refill();
        decoder
    }

    /// Fills the window with whole bytes.
    #[inline]
    fn refill(&mut self) {
        // As many as have room below `filled` bits.
        let bytes = ((BELOW as i32 - self.filled) >> 3) as usize;
        let shift = (BELOW as i32 - 8 - self.filled) as u32 & 63;
        if let Some(next) = self.data.get(self.taken..).and_then(|data| data.first_chunk::<8>()) {
            // The first byte goes to `shift`. Of the last one some bits may get
            // in that don't count yet. They will be the same the next time.
            self.window |= (!u64::from_be_bytes(*next) >> 1) >> (55 - shift.min(55));
        } else {
            for i in 0..bytes {
                let byte = self.data.get(self.taken + i).copied().unwrap_or(0);
                self.window |= u64::from(!byte) << ((shift as i32 - 8 * i as i32) & 63);
            }
        }
        self.taken += bytes;
        self.filled += 8 * bytes as i32;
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
    ///
    /// Most symbols are hard to foresee, and a branch that the processor
    /// guesses wrong costs more than all the rest. So nothing here branches
    /// on a symbol of up to four values, by far the most frequent ones.
    #[inline]
    pub fn symbol<const M: usize>(&mut self, cdf: &mut Cdf<M>) -> usize {
        let cdf = &mut cdf.0;
        let symbol = match M {
            3 => usize::from(self.read_flag(cdf[0])),
            4 | 5 => self.read_few(cdf),
            _ => self.read(cdf),
        };
        if self.adapt {
            adapt(cdf, symbol);
        }
        symbol
    }

    /// `read_symbol()` for one of four symbols with an array in the fast form,
    /// for the busiest loop.
    #[inline(always)]
    pub fn four(&mut self, cdf: &mut Fours) -> usize {
        let value = (self.window >> BELOW) as u32;
        let rough = self.range >> 8;
        let left = &cdf.0;
        let edge = |i: usize| ((rough * u32::from(left[i] >> 6)) >> 1) + 4 * (3 - i as u32);
        // Symbol i has the range from edges[i + 1] to edges[i].
        let edges = [self.range, edge(0), edge(1), edge(2), 0];
        let below = |i: usize| usize::from(value < edges[i]);
        let symbol = (below(1) + below(2) + below(3)) & 3;
        self.renormalize(edges[symbol + 1], edges[symbol]);
        if self.adapt {
            cdf.adapt(symbol, self.targets);
        }
        symbol
    }

    /// The part of the range that is left for the symbols after one with the
    /// CDF value `c`, when there are `after` of them.
    #[inline(always)]
    fn edge(&self, c: u16, after: usize) -> u32 {
        (((self.range >> 8) * u32::from((32768 - c) >> 6)) >> 1) + 4 * after as u32
    }

    /// One of many symbols.
    #[inline(always)]
    fn read<const M: usize>(&mut self, cdf: &[u16; M]) -> usize {
        let n = M - 1;
        let value = (self.window >> BELOW) as u32;
        let mut low = self.range;
        let mut high = low;
        let mut symbol = 0;
        for (i, &c) in cdf[..n].iter().enumerate() {
            high = low;
            low = self.edge(c, n - i - 1);
            symbol = i;
            if value >= low {
                break;
            }
        }
        self.renormalize(low, high);
        symbol
    }

    /// One of three or four symbols.
    #[inline(always)]
    fn read_few<const M: usize>(&mut self, cdf: &[u16; M]) -> usize {
        let n = M - 1;
        let value = (self.window >> BELOW) as u32;
        // Symbol i has the range from edges[i + 1] to edges[i].
        let mut edges = [0; 5];
        edges[0] = self.range;
        for i in 0..n - 1 {
            edges[i + 1] = self.edge(cdf[i], n - i - 1);
        }
        let symbol = edges[1..n].iter().map(|&edge| usize::from(value < edge)).sum::<usize>() & 3;
        self.renormalize(edges[symbol + 1], edges[symbol]);
        symbol
    }

    /// One of two symbols, of which `first` is the CDF.
    #[inline(always)]
    fn read_flag(&mut self, first: u16) -> bool {
        let edge = self.edge(first, 1);
        let symbol = ((self.window >> BELOW) as u32) < edge;
        let (low, high) = if symbol { (0, edge) } else { (edge, self.range) };
        self.renormalize(low, high);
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
        u32::from(self.read_flag(1 << 14))
    }

    /// `read_literal()` (8.2.5).
    pub fn literal(&mut self, n: u32) -> u32 {
        (0..n).fold(0, |value, _| value << 1 | self.bit())
    }

    /// `read_symbol()` for a two-symbol CDF that is made for one use.
    pub fn flag_with(&mut self, first: u16) -> bool {
        self.read_flag(first)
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
fn adapt<const M: usize>(cdf: &mut [u16; M], symbol: usize) {
    let n = M - 1;
    let count = cdf[n];
    // The count is 32 at most.
    let rate = (3 + n.ilog2().min(2) + u32::from(count >> 4)) & 7;
    if n == 2 {
        let (up, down) = ((32768 - cdf[0]) >> rate, cdf[0] >> rate);
        cdf[0] = if symbol == 0 { cdf[0] + up } else { cdf[0] - down };
    } else {
        // Four values at once in a large number. The ones before the symbol
        // go down. The rest, and those after the last value that counts, go
        // up. This does no harm: the last value is 32768 already, and the
        // counter is set below.
        let (fours, rest) = cdf.as_chunks_mut::<4>();
        for (i, four) in fours.iter_mut().enumerate() {
            let before = symbol.saturating_sub(4 * i).min(4) as u32;
            let up = u64::MAX.checked_shl(16 * before).unwrap_or(0);
            let all = four.iter().rev().fold(0, |all, &value| all << 16 | u64::from(value));
            // How far it is to 32768, or to 0.
            let far = (((ONES << 15) & up) - (all & up)) | (all & !up);
            // Without the bits that come from the next value.
            let step = (far >> rate) & (ONES * u64::from(u16::MAX >> rate));
            let all = all + (step & up) - (step & !up);
            *four = std::array::from_fn(|k| (all >> (16 * k)) as u16);
        }
        let first = 4 * fours.len();
        for (i, value) in rest.iter_mut().enumerate().take((n - 1).saturating_sub(first)) {
            if first + i < symbol {
                *value -= *value >> rate;
            } else {
                *value += (32768 - *value) >> rate;
            }
        }
    }
    cdf[n] = count + u16::from(count < 32);
}

/// A one in each quarter.
const ONES: u64 = 0x0001_0001_0001_0001;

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
        fn first_after<const M: usize>(count: u16) -> (u16, u16) {
            let n = M - 1;
            let mut cdf: [u16; M] = std::array::from_fn(|i| (32768 * (i + 1) / n) as u16);
            cdf[0] = 8192;
            cdf[n] = count;
            adapt(&mut cdf, 0);
            (cdf[0] - 8192, cdf[n])
        }
        let step = |rate: u32| 24576u16 >> rate;
        assert_eq!(first_after::<3>(0), (step(4), 1));
        assert_eq!(first_after::<4>(0), (step(4), 1));
        assert_eq!(first_after::<5>(0), (step(5), 1));
        assert_eq!(first_after::<17>(0), (step(5), 1));
        assert_eq!(first_after::<3>(15), (step(4), 16));
        assert_eq!(first_after::<3>(16), (step(5), 17));
        assert_eq!(first_after::<3>(31), (step(5), 32));
        assert_eq!(first_after::<3>(32), (step(6), 32));
        assert_eq!(first_after::<9>(32), (step(7), 32));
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
            let mut c = [Cdf([9000, 20000, 32768, 0]); 2];
            let mut d = [Cdf([700, 9000, 11000, 20000, 25000, 32768, 0]); 2];
            let mut e = [Cdf::<14>(std::array::from_fn(|i| ((i as u16 + 1) % 14) * 2520)); 2];
            e.iter_mut().for_each(|e| e.0[12] = 32768);
            let mut f = [Cdf::<17>(std::array::from_fn(|i| ((i as u16 + 1) % 17) << 11)); 2];
            while direct.max_bits > -14 {
                assert_eq!(direct.symbol(&mut a[0].0), fast.symbol(&mut a[1]));
                assert_eq!(direct.symbol(&mut b[0].0), usize::from(fast.flag(&mut b[1])));
                assert_eq!(direct.symbol(&mut c[0].0), fast.symbol(&mut c[1]));
                assert_eq!(direct.symbol(&mut d[0].0), fast.symbol(&mut d[1]));
                assert_eq!(direct.symbol(&mut e[0].0), fast.symbol(&mut e[1]));
                assert_eq!(direct.symbol(&mut f[0].0), fast.symbol(&mut f[1]));
                assert_eq!(direct.symbol(&mut [1 << 14, 1 << 15, 0]) as u32, fast.bit());
                assert_eq!(direct.symbol(&mut [700, 1 << 15, 0]) != 0, fast.flag_with(700));
                assert_eq!((direct.range, direct.max_bits), (fast.range, fast.max_bits()));
                assert_eq!(u64::from(direct.value), fast.window >> 48);
            }
            assert_eq!(a[0], a[1]);
            assert_eq!(b[0], b[1]);
            assert_eq!((c[0], d[0], e[0], f[0]), (c[1], d[1], e[1], f[1]));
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
