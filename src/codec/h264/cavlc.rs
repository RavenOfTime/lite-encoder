//! CAVLC bit reading, lookup tables and coefficient blocks, spec 9.2.
//!
//! CAVLC packs the same macroblock syntax as CABAC into variable-length
//! codes at arbitrary bit positions. The tables in [`super::cavlc_tables`] are
//! turned into direct-indexed decode tables here at compile time.

use super::around::Around;
use super::cavlc_tables::{
    Code, CBP_INTER, CBP_INTRA, COEFF_TOKEN, COEFF_TOKEN_TALL_CHROMA_DC, LUMA_CBP_INTER,
    LUMA_CBP_INTRA, RUN_BEFORE, TOTAL_ZEROS, TOTAL_ZEROS_CHROMA_DC, TOTAL_ZEROS_TALL_CHROMA_DC,
};
use super::entropy::Entropy;
use super::mb::{self, BSubMbType, MbType, SubMbType};
use super::neighbour::{BlockRef, MbAddr};
use super::recon::{ReconParams, Residual};
use super::slice::SliceKind;
use super::state::{Counts, MbInfo, PictureState};
use super::syntax::MbContext;
use super::wide::residual::Coefficients;
use crate::Error;

/// One entry of a direct-indexed code lookup. A length of zero is not a code.
#[derive(Clone, Copy)]
pub(super) struct Entry {
    pub(super) value: u16,
    pub(super) len: u8,
}

const INVALID: Entry = Entry { value: 0, len: 0 };

const fn token_lookup<const N: usize>(src: &[[Code; 4]; 17]) -> [Entry; N] {
    let mut out = [INVALID; N];
    let mut total = 0usize;
    while total < 17 {
        let mut ones = 0usize;
        while ones < 4 {
            let (code, len) = src[total][ones];
            if len != 0 {
                let mut bitlen = 0u8;
                let mut c = code;
                while c != 0 {
                    c >>= 1;
                    bitlen += 1;
                }
                let lz = len - bitlen;
                let rem = len - lz - 1;
                let value = ((total as u16) << 2) | ones as u16;
                if rem >= 3 {
                    let next3 = (code >> (rem - 3)) & 7;
                    let idx = lz as usize * 8 + next3 as usize;
                    out[idx] = Entry { value, len };
                } else {
                    let k = 3 - rem;
                    let free = 1u16 << k;
                    let base_next = (code & ((1u16 << rem) - 1)) << k;
                    let mut i = 0u16;
                    while i < free {
                        let idx = lz as usize * 8 + (base_next + i) as usize;
                        out[idx] = Entry { value, len };
                        i += 1;
                    }
                }
            }
            ones += 1;
        }
        total += 1;
    }
    out
}

const fn chroma_token_lookup() -> [Entry; 256] {
    let mut out = [INVALID; 256];
    let mut total = 0usize;
    while total < 17 {
        let mut ones = 0usize;
        while ones < 4 {
            let (code, len) = COEFF_TOKEN[4][total][ones];
            if len != 0 {
                let value = ((total as u16) << 2) | ones as u16;
                let shift = 8 - len as u32;
                let free = 1u32 << shift;
                let base = (code as u32) << shift;
                let mut i = 0u32;
                while i < free {
                    out[(base + i) as usize] = Entry { value, len };
                    i += 1;
                }
            }
            ones += 1;
        }
        total += 1;
    }
    out
}

const fn total_zeros_lookup() -> [[Entry; 512]; 15] {
    let mut out = [[INVALID; 512]; 15];
    let mut row = 0usize;
    while row < 15 {
        let mut zeros = 0usize;
        while zeros < 16 {
            let (code, len) = TOTAL_ZEROS[row][zeros];
            if len != 0 {
                let shift = 9 - len as u32;
                let free = 1u32 << shift;
                let base = (code as u32) << shift;
                let mut i = 0u32;
                while i < free {
                    out[row][(base + i) as usize] = Entry {
                        value: zeros as u16,
                        len,
                    };
                    i += 1;
                }
            }
            zeros += 1;
        }
        row += 1;
    }
    out
}

/// For blocks of `MAX` coefficients whose longest code has `BITS` bits.
const fn chroma_total_zeros_lookup<
    const MAX: usize,
    const ROWS: usize,
    const BITS: usize,
    const SIZE: usize,
>(
    src: &[[Code; MAX]; ROWS],
) -> [[Entry; SIZE]; ROWS] {
    let mut out = [[INVALID; SIZE]; ROWS];
    let mut row = 0usize;
    while row < ROWS {
        let mut zeros = 0usize;
        while zeros < MAX {
            let (code, len) = src[row][zeros];
            if len != 0 {
                let shift = BITS as u32 - len as u32;
                let free = 1u32 << shift;
                let base = (code as u32) << shift;
                let mut i = 0u32;
                while i < free {
                    out[row][(base + i) as usize] = Entry {
                        value: zeros as u16,
                        len,
                    };
                    i += 1;
                }
            }
            zeros += 1;
        }
        row += 1;
    }
    out
}

const fn run_short_lookup() -> [[Entry; 8]; 6] {
    let mut out = [[INVALID; 8]; 6];
    let mut row = 0usize;
    while row < 6 {
        let mut run = 0usize;
        while run < 15 {
            let (code, len) = RUN_BEFORE[row][run];
            if len != 0 {
                let shift = 3 - len as u32;
                let free = 1u32 << shift;
                let base = (code as u32) << shift;
                let mut i = 0u32;
                while i < free {
                    out[row][(base + i) as usize] = Entry {
                        value: run as u16,
                        len,
                    };
                    i += 1;
                }
            }
            run += 1;
        }
        row += 1;
    }
    out
}

const fn run_long_lookup() -> [Entry; 2048] {
    let mut out = [INVALID; 2048];
    let mut run = 0usize;
    while run < 15 {
        let (code, len) = RUN_BEFORE[6][run];
        if len != 0 {
            let shift = 11 - len as u32;
            let free = 1u32 << shift;
            let base = (code as u32) << shift;
            let mut i = 0u32;
            while i < free {
                out[(base + i) as usize] = Entry {
                    value: run as u16,
                    len,
                };
                i += 1;
            }
        }
        run += 1;
    }
    out
}

static TOKEN_0: [Entry; 120] = token_lookup::<120>(&COEFF_TOKEN[0]);
static TOKEN_1: [Entry; 104] = token_lookup::<104>(&COEFF_TOKEN[1]);
static TOKEN_2: [Entry; 80] = token_lookup::<80>(&COEFF_TOKEN[2]);
static TOKEN_CHROMA_DC: [Entry; 256] = chroma_token_lookup();
static TOTAL_ZEROS_T: [[Entry; 512]; 15] = total_zeros_lookup();
static TOTAL_ZEROS_CHROMA_DC_T: [[Entry; 8]; 3] =
    chroma_total_zeros_lookup::<4, 3, 3, 8>(&TOTAL_ZEROS_CHROMA_DC);
static TOKEN_TALL_CHROMA_DC: [Entry; 88] = token_lookup::<88>(&COEFF_TOKEN_TALL_CHROMA_DC);
static TOTAL_ZEROS_TALL_CHROMA_DC_T: [[Entry; 32]; 7] =
    chroma_total_zeros_lookup::<8, 7, 5, 32>(&TOTAL_ZEROS_TALL_CHROMA_DC);
static RUN_SHORT_T: [[Entry; 8]; 6] = run_short_lookup();
static RUN_LONG_T: [Entry; 2048] = run_long_lookup();

fn invalid<T>(what: &str) -> Result<T, Error> {
    Err(Error::Decode(format!("invalid CAVLC {what}")))
}

/// Bit reader over one CAVLC slice's data.
///
/// Reads past the end yield zeros. The position is the count of bits read
/// from the start of `data`, including the slice header's initial offset.
pub(super) struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    count: u32,
    next_bit: usize,
    last_one: usize,
}

impl<'a> Bits<'a> {
    pub(super) fn new(data: &'a [u8], bit_offset: u8) -> Result<Self, Error> {
        let start = bit_offset as usize;
        let mut last_one = None;
        for (index, &byte) in data.iter().enumerate().rev() {
            if byte != 0 {
                let within = 7 - byte.trailing_zeros() as usize;
                last_one = Some(index * 8 + within);
                break;
            }
        }
        let last_one = last_one
            .ok_or_else(|| Error::Decode("CAVLC slice has no stop bit".into()))?;
        if last_one < start {
            return Err(Error::Decode("CAVLC slice has no stop bit".into()));
        }
        Ok(Self {
            data,
            pos: start,
            buf: 0,
            count: 0,
            next_bit: start,
            last_one,
        })
    }

    fn refill(&mut self) {
        while self.count < 32 {
            let total = self.data.len() * 8;
            if self.next_bit >= total {
                self.count += 8;
                self.next_bit += 8;
                continue;
            }
            let index = self.next_bit >> 3;
            let shift = self.next_bit & 7;
            let bits = 8 - shift;
            let byte = self.data[index];
            let chunk = u64::from(byte & ((1u16 << bits) - 1) as u8);
            self.buf |= chunk << (64 - self.count as usize - bits);
            self.count += bits as u32;
            self.next_bit += bits;
        }
    }

    /// Next `n` bits as a right-aligned number, without consuming them.
    fn peek(&mut self, n: usize) -> u32 {
        debug_assert!(n <= 32);
        if n == 0 {
            return 0;
        }
        if self.count < n as u32 {
            self.refill();
        }
        (self.buf >> (64 - n)) as u32
    }

    pub(super) fn skip(&mut self, n: usize) {
        if n == 0 {
            return;
        }
        if self.count < n as u32 {
            self.refill();
        }
        self.pos += n;
        self.buf <<= n;
        self.count -= n as u32;
    }

    pub(super) fn u(&mut self, n: usize) -> Result<u32, Error> {
        if n > 32 {
            return invalid("fixed-length field wider than 32 bits");
        }
        let value = self.peek(n);
        self.skip(n);
        Ok(value)
    }

    fn leading_zeros(&mut self, max: usize) -> Result<usize, Error> {
        let window = self.peek(32);
        let zeros = window.leading_zeros() as usize;
        if zeros > max {
            return invalid("code with too many leading zeros");
        }
        Ok(zeros)
    }

    pub(super) fn ue(&mut self) -> Result<u32, Error> {
        let zeros = self.leading_zeros(31)?;
        self.skip(zeros + 1);
        let suffix = if zeros == 0 {
            0u64
        } else {
            u64::from(self.u(zeros)?)
        };
        let value = ((1u64 << zeros) - 1) + suffix;
        u32::try_from(value).map_err(|_| Error::Decode("CAVLC ue value overflows u32".into()))
    }

    pub(super) fn se(&mut self) -> Result<i32, Error> {
        let code = i64::from(self.ue()?);
        let value = if code % 2 == 1 {
            (code + 1) / 2
        } else {
            -(code / 2)
        };
        i32::try_from(value).map_err(|_| Error::Decode("CAVLC se value overflows i32".into()))
    }

    /// Truncated Exp-Golomb with values 0..=max. For max 1 the single bit
    /// is inverted, as the standard specifies.
    pub(super) fn te(&mut self, max: u32) -> Result<u32, Error> {
        if max == 1 {
            return Ok(1 - self.u(1)?);
        }
        let value = self.ue()?;
        if value > max {
            return invalid("truncated Exp-Golomb value above its maximum");
        }
        Ok(value)
    }

    /// True while there is more slice data before the trailing stop bit.
    pub(super) fn more_rbsp_data(&self) -> bool {
        self.pos < self.last_one
    }

    #[cfg(test)]
    pub(super) fn position(&self) -> usize {
        self.pos
    }

    pub(super) fn align_to_byte(&mut self) {
        let remainder = self.pos % 8;
        if remainder != 0 {
            self.skip(8 - remainder);
        }
    }

    pub(super) fn bytes_left(&self) -> usize {
        self.data.len().saturating_sub(self.pos / 8)
    }

    pub(super) fn past_stop_bit(&self) -> bool {
        self.pos > self.last_one
    }

    fn coeff_token(&mut self, nc: i32) -> Result<(u8, u8), Error> {
        if nc == CHROMA_DC {
            let idx = self.peek(8) as usize;
            let entry = TOKEN_CHROMA_DC[idx];
            if entry.len == 0 {
                return invalid("coeff_token");
            }
            self.skip(entry.len as usize);
            let total = (entry.value >> 2) as u8;
            let ones = (entry.value & 3) as u8;
            if ones > total {
                return invalid("coeff_token trailing ones above total coefficients");
            }
            return Ok((total, ones));
        }
        if nc >= 8 {
            let n = self.u(6)?;
            if n == 3 {
                return Ok((0, 0));
            }
            let total = (n >> 2) + 1;
            let ones = n & 3;
            if ones > total {
                return invalid("coeff_token trailing ones above total coefficients");
            }
            return Ok((total as u8, ones as u8));
        }
        let (table, max_lz): (&[Entry], usize) = match nc {
            0..=1 => (&TOKEN_0, 14),
            2..=3 => (&TOKEN_1, 12),
            TALL_CHROMA_DC => (&TOKEN_TALL_CHROMA_DC, 10),
            _ => (&TOKEN_2, 9),
        };
        let window = self.peek(32);
        let lz = window.leading_zeros() as usize;
        if lz > max_lz {
            return invalid("coeff_token");
        }
        let next3 = (window >> (28 - lz)) & 7;
        let entry = table[lz * 8 + next3 as usize];
        if entry.len == 0 {
            return invalid("coeff_token");
        }
        self.skip(entry.len as usize);
        let total = (entry.value >> 2) as u8;
        let ones = (entry.value & 3) as u8;
        if ones > total {
            return invalid("coeff_token trailing ones above total coefficients");
        }
        Ok((total, ones))
    }

    fn total_zeros(&mut self, total: u8, nc: i32) -> Result<u8, Error> {
        let row = (total as usize) - 1;
        let entry = match nc {
            CHROMA_DC => TOTAL_ZEROS_CHROMA_DC_T[row][self.peek(3) as usize],
            TALL_CHROMA_DC => TOTAL_ZEROS_TALL_CHROMA_DC_T[row][self.peek(5) as usize],
            _ => TOTAL_ZEROS_T[row][self.peek(9) as usize],
        };
        if entry.len == 0 {
            return invalid("total_zeros");
        }
        self.skip(entry.len as usize);
        Ok(entry.value as u8)
    }

    fn run_before(&mut self, zeros_left: u8) -> Result<u8, Error> {
        let entry = if zeros_left > 6 {
            RUN_LONG_T[self.peek(11) as usize]
        } else {
            RUN_SHORT_T[(zeros_left as usize) - 1][self.peek(3) as usize]
        };
        if entry.len == 0 {
            return invalid("run_before");
        }
        self.skip(entry.len as usize);
        Ok(entry.value as u8)
    }
}

/// The table selector `nC` of the chroma DC block with four coefficients.
pub(super) const CHROMA_DC: i32 = -1;
/// That of the one with eight, in 4:2:2.
pub(super) const TALL_CHROMA_DC: i32 = -2;

/// Decodes the levels of one CAVLC block into `out`, in scan order.
///
/// `nc` is the neighbour-derived table selector, or [`CHROMA_DC`] for that
/// block. `out` is as long as the block has positions: 4 or 16. Returns whether
/// it has any coefficients.
fn decode_dc(bits: &mut Bits<'_>, nc: i32, out: &mut [i16]) -> Result<bool, Error> {
    out.fill(0);
    let total = decode_block(bits, nc, out.len(), |position, level| out[position] = level as i16)?;
    Ok(total > 0)
}

/// Decodes the levels of one CAVLC block and hands them to `put`, each with its
/// position in the scan.
///
/// `max` is 4, 8, 15 or 16, the number of coefficient positions the block has, and
/// every position is below that. Returns the block's total coefficient count
/// for the neighbours of later blocks.
#[inline]
pub(super) fn decode_block(
    bits: &mut Bits<'_>,
    nc: i32,
    max: usize,
    mut put: impl FnMut(usize, i32),
) -> Result<u8, Error> {
    let (total_u8, ones_u8) = bits.coeff_token(nc)?;
    let total = total_u8 as usize;
    if total > max {
        return invalid("block with too many coefficients");
    }
    if total == 0 {
        return Ok(0);
    }
    let ones = ones_u8 as usize;
    if ones > total || ones > 3 {
        return invalid("coeff_token trailing ones out of range");
    }

    let mut suffix_length: u32 = if total > 10 && ones < 3 { 1 } else { 0 };
    let mut level = [0i32; 16];
    for (i, slot) in level.iter_mut().enumerate().take(total) {
        if i < ones {
            let sign = bits.u(1)?;
            *slot = if sign == 1 { -1 } else { 1 };
            continue;
        }
        let prefix = bits.leading_zeros(25)?;
        bits.skip(prefix + 1);
        let mut code = (prefix.min(15) as i64) << suffix_length;
        let size = if prefix == 14 && suffix_length == 0 {
            4
        } else if prefix >= 15 {
            (prefix - 3) as u32
        } else {
            suffix_length
        };
        code += i64::from(bits.u(size as usize)?);
        if prefix >= 15 && suffix_length == 0 {
            code += 15;
        }
        if prefix >= 16 {
            code += (1i64 << (prefix - 3)) - 4096;
        }
        if i == ones && ones < 3 {
            code += 2;
        }
        let value = if code % 2 == 0 {
            (code + 2) >> 1
        } else {
            (-code - 1) >> 1
        };
        *slot = value as i32;
        if suffix_length == 0 {
            suffix_length = 1;
        }
        if value.abs() > (3i64 << (suffix_length - 1)) && suffix_length < 6 {
            suffix_length += 1;
        }
    }

    let mut zeros_left: i32 = if total < max {
        i32::from(bits.total_zeros(total_u8, nc)?)
    } else {
        0
    };
    if zeros_left + total as i32 > max as i32 {
        return invalid("total_zeros above block size");
    }
    let mut position: i32 = zeros_left + total as i32 - 1;
    for (i, &value) in level.iter().enumerate().take(total) {
        if position < 0 || position as usize >= max {
            return invalid("coefficient position outside block");
        }
        put(position as usize, value);
        let run = if zeros_left > 0 && i < total - 1 {
            i32::from(bits.run_before(zeros_left as u8)?)
        } else {
            0
        };
        if run > zeros_left {
            return invalid("run_before above zeros_left");
        }
        zeros_left -= run;
        position -= 1 + run;
    }
    Ok(total_u8)
}

/// The CAVLC reader: the bit stream, the per-macroblock coefficient counts
/// used to derive nC, and the current skip run in P and B slices.
pub(super) struct Cavlc<'a> {
    pub(super) bits: Bits<'a>,
    counts: Vec<[u8; 24]>,
    /// See [`Counts::chroma`].
    pub(super) chroma_counts: Vec<[[u8; 16]; 2]>,
    run: Option<u32>,
}

impl<'a> Cavlc<'a> {
    pub(super) fn new(bits: Bits<'a>, counts: Counts) -> Self {
        Self {
            bits,
            counts: counts.common,
            chroma_counts: counts.chroma,
            run: None,
        }
    }

    pub(super) fn into_counts(self) -> Counts {
        Counts { common: self.counts, chroma: self.chroma_counts }
    }

    /// Sets the counts of all blocks of a macroblock, if there are any for
    /// chroma blocks of their own.
    fn fill_chroma_counts(&mut self, addr: MbAddr, count: u8) {
        if let Some(counts) = self.chroma_counts.get_mut(addr) {
            *counts = [[count; 16]; 2];
        }
    }

    /// The table selector of a 4x4 luma block, or of a chroma block that is
    /// coded like one.
    pub(super) fn nc_of<const INTERLACED: bool>(
        &self,
        state: &PictureState<INTERLACED>,
        addr: MbAddr,
        plane: usize,
        blk: u8,
    ) -> i32 {
        if plane == 0 {
            return Self::luma_nc(&self.counts, state, addr, blk);
        }
        let n = &state.neighbours;
        self.nc_beside(plane, n.luma_4x4_a(addr, blk), n.luma_4x4_b(addr, blk))
    }

    /// The table selector of a chroma block between these two.
    pub(super) fn nc_beside(
        &self,
        plane: usize,
        left: Option<BlockRef>,
        above: Option<BlockRef>,
    ) -> i32 {
        let count = |b: BlockRef| {
            i32::from(self.chroma_counts[b.mb][plane - 1][usize::from(b.blk)])
        };
        match (left.map(count), above.map(count)) {
            (Some(left), Some(above)) => (left + above + 1) >> 1,
            (Some(value), None) | (None, Some(value)) => value,
            (None, None) => 0,
        }
    }

    /// Keeps the count of a block for [`Self::nc_of`] and [`Self::nc_beside`].
    pub(super) fn set_count(&mut self, addr: MbAddr, plane: usize, blk: u8, count: u8) {
        match plane {
            0 => self.counts[addr][usize::from(blk)] = count,
            _ => self.chroma_counts[addr][plane - 1][usize::from(blk)] = count,
        }
    }

    /// Forgets the counts of whatever was at `addr` before.
    pub(super) fn clear_counts(&mut self, addr: MbAddr) {
        self.counts[addr] = [0; 24];
        self.fill_chroma_counts(addr, 0);
    }

    fn luma_nc<const INTERLACED: bool>(counts: &[[u8; 24]], state: &PictureState<INTERLACED>, addr: MbAddr, blk: u8) -> i32 {
        let n = &state.neighbours;
        let left = n
            .luma_4x4_a(addr, blk)
            .map(|b| i32::from(counts[b.mb][b.blk as usize]));
        let above = n
            .luma_4x4_b(addr, blk)
            .map(|b| i32::from(counts[b.mb][b.blk as usize]));
        match (left, above) {
            (Some(left), Some(above)) => (left + above + 1) >> 1,
            (Some(value), None) | (None, Some(value)) => value,
            (None, None) => 0,
        }
    }

    fn chroma_nc<const INTERLACED: bool>(
        counts: &[[u8; 24]],
        state: &PictureState<INTERLACED>,
        addr: MbAddr,
        comp: usize,
        blk: u8,
    ) -> i32 {
        let offset = 16 + comp * 4;
        let n = &state.neighbours;
        let left = n
            .chroma_4x4_neighbour(addr, blk, -1, 0)
            .map(|b| i32::from(counts[b.mb][offset + b.blk as usize]));
        let above = n
            .chroma_4x4_neighbour(addr, blk, 0, -1)
            .map(|b| i32::from(counts[b.mb][offset + b.blk as usize]));
        match (left, above) {
            (Some(left), Some(above)) => (left + above + 1) >> 1,
            (Some(value), None) | (None, Some(value)) => value,
            (None, None) => 0,
        }
    }
}

impl Entropy for Cavlc<'_> {
    fn skipped<const INTERLACED: bool>(&mut self, c: &MbContext<'_, INTERLACED>, _b_slice: bool) -> Result<bool, Error> {
        let run = match self.run.take() {
            Some(run) => run,
            None => self.bits.ue()?,
        };
        if run == 0 {
            return Ok(false);
        }
        // A run that has reached 0 is kept: the next macroblock is coded,
        // and no new run is read before it.
        self.run = Some(run - 1);
        self.clear_counts(c.around.addr);
        Ok(true)
    }

    fn field_pair(&mut self, _around: usize) -> Result<bool, Error> {
        Ok(self.bits.u(1)? == 1)
    }

    fn mb_type<const INTERLACED: bool>(&mut self, _c: &MbContext<'_, INTERLACED>, kind: SliceKind) -> Result<MbType, Error> {
        let value = self.bits.ue()?;
        let ty = match kind {
            SliceKind::I => mb::mb_type(mb::SliceKind::I, value),
            SliceKind::P => mb::mb_type(mb::SliceKind::P, value),
            SliceKind::B => mb::b_mb_type(value),
        };
        ty.ok_or_else(|| Error::Decode(format!("invalid CAVLC macroblock type {value}")))
    }

    fn sub_mb_type(&mut self) -> Result<SubMbType, Error> {
        let value = self.bits.ue()?;
        mb::sub_mb_type(value)
            .ok_or_else(|| Error::Decode(format!("invalid CAVLC sub macroblock type {value}")))
    }

    fn b_sub_mb_type(&mut self) -> Result<BSubMbType, Error> {
        let value = self.bits.ue()?;
        mb::b_sub_mb_type(value).ok_or_else(|| {
            Error::Decode(format!("invalid CAVLC B sub macroblock type {value}"))
        })
    }

    fn transform_size_8x8<const INTERLACED: bool>(&mut self, _c: &MbContext<'_, INTERLACED>) -> Result<bool, Error> {
        Ok(self.bits.u(1)? == 1)
    }

    fn intra_pred_mode(&mut self, predicted: u8) -> Result<u8, Error> {
        if self.bits.u(1)? == 1 {
            return Ok(predicted);
        }
        let mode = self.bits.u(3)? as u8;
        Ok(mode + u8::from(mode >= predicted))
    }

    fn intra_chroma_pred_mode<const INTERLACED: bool>(&mut self, _c: &MbContext<'_, INTERLACED>) -> Result<u8, Error> {
        let mode = self.bits.ue()?;
        if mode > 3 {
            return Err(Error::Decode(format!(
                "CAVLC intra_chroma_pred_mode {mode} is outside 0..=3"
            )));
        }
        Ok(mode as u8)
    }

    fn coded_block_pattern<const INTERLACED: bool>(
        &mut self,
        c: &MbContext<'_, INTERLACED>,
        has_chroma: bool,
    ) -> Result<(u8, u8), Error> {
        let value = self.bits.ue()?;
        let table: &[u8] = match (c.cur.mb_type == MbType::IntraNxN, has_chroma) {
            (true, true) => &CBP_INTRA,
            (false, true) => &CBP_INTER,
            (true, false) => &LUMA_CBP_INTRA,
            (false, false) => &LUMA_CBP_INTER,
        };
        let Some(&packed) = table.get(value as usize) else {
            return Err(Error::Decode(format!(
                "CAVLC coded_block_pattern {value} is outside 0..={}",
                table.len() - 1
            )));
        };
        Ok((packed & 15, packed >> 4))
    }

    fn mb_qp_delta(&mut self, _previous_was_nonzero: bool, below_zero: u8) -> Result<i32, Error> {
        let delta = self.bits.se()?;
        let most = 25 + i32::from(below_zero / 2);
        if !(-most - 1..=most).contains(&delta) {
            return Err(Error::Decode(format!(
                "CAVLC mb_qp_delta {delta} is outside {}..={most}",
                -most - 1
            )));
        }
        Ok(delta)
    }

    fn ref_idx<const INTERLACED: bool>(
        &mut self,
        _c: &MbContext<'_, INTERLACED>,
        _list: usize,
        _blk: u8,
        active: usize,
    ) -> Result<i8, Error> {
        let index = match active {
            0 | 1 => 0,
            2 => self.bits.te(1)? as usize,
            _ => {
                let value = self.bits.ue()? as usize;
                if value >= active {
                    return Err(Error::Decode(format!(
                        "CAVLC ref_idx {value} is outside {active} active references"
                    )));
                }
                value
            }
        };
        Ok(index as i8)
    }

    fn mvd<const INTERLACED: bool>(&mut self, _c: &MbContext<'_, INTERLACED>, _list: usize, _blk: u8) -> Result<[i16; 2], Error> {
        let x = self.bits.se()?;
        let y = self.bits.se()?;
        let x = i16::try_from(x)
            .map_err(|_| Error::Decode(format!("CAVLC mvd {x} does not fit i16")))?;
        let y = i16::try_from(y)
            .map_err(|_| Error::Decode(format!("CAVLC mvd {y} does not fit i16")))?;
        Ok([x, y])
    }

    fn residual<const INTERLACED: bool>(
        &mut self,
        around: &Around<'_, INTERLACED>,
        info: &mut MbInfo,
        params: &ReconParams,
        out: &mut Residual,
    ) -> Result<(), Error> {
        let &Around { state, addr, .. } = around;
        let scales = &params.scales;
        self.counts[addr] = [0; 24];
        out.flat = Residual::ALL_FLAT;
        // In 8-bit video no level goes past 16 bits, 8.5.12.1.
        let intra16 = matches!(info.mb_type, MbType::Intra16x16 { .. });
        if intra16 {
            let nc = Self::luma_nc(&self.counts, state, addr, 0);
            info.cbf_luma_dc = decode_dc(&mut self.bits, nc, &mut out.luma_dc)?;
        }
        let (small, apart) = scales.luma_4x4(info);
        let large = scales.large(info.is_intra(), info.qp);
        for (q, quarter) in out.luma.iter_mut().enumerate() {
            if !info.luma_8x8_coded(q as u8) {
                continue;
            }
            *quarter = [0; 64];
            // The bits of all positions that have a coefficient, together.
            let mut positions = 0;
            for within in 0..4 {
                let blk = 4 * q + within;
                let nc = Self::luma_nc(&self.counts, state, addr, blk as u8);
                let total = if info.transform_8x8 {
                    // Every fourth level of the 8x8 block.
                    decode_block(&mut self.bits, nc, 16, |position, level| {
                        positions |= 4 * position + within;
                        large.put(quarter, 0, 4 * position + within, level as i16);
                    })?
                } else {
                    // The DC coefficient of an `I_16x16` block is elsewhere.
                    let skipped = usize::from(intra16);
                    decode_block(&mut self.bits, nc, 16 - skipped, |position, level| {
                        positions |= skipped + position;
                        small.put(quarter, within * apart, skipped + position, level as i16);
                    })?
                };
                self.counts[addr][blk] = total;
                if total > 0 {
                    info.cbf_luma |= if info.transform_8x8 { 0x0f << (4 * q) } else { 1 << blk };
                }
            }
            if positions != 0 {
                out.flat &= !(1 << q);
            }
        }
        if info.cbp_chroma != 0 {
            for comp in 0..2 {
                info.cbf_chroma_dc[comp] = decode_dc(&mut self.bits, CHROMA_DC, &mut out.chroma_dc[comp])?;
            }
        }
        if info.cbp_chroma == 2 {
            for (comp, quarter) in out.chroma.iter_mut().enumerate() {
                let scale = scales.woven(info.is_intra(), comp + 1, params.chroma_qp(info.qp, comp));
                *quarter = [0; 64];
                for blk in 0..4u8 {
                    let nc = Self::chroma_nc(&self.counts, state, addr, comp, blk);
                    let total = decode_block(&mut self.bits, nc, 15, |position, level| {
                        scale.put(quarter, usize::from(blk), 1 + position, level as i16);
                    })?;
                    self.counts[addr][16 + comp * 4 + blk as usize] = total;
                    if total > 0 {
                        info.set_chroma_cbf(comp, blk, true);
                        out.flat &= !(Residual::CHROMA << comp);
                    }
                }
            }
        }
        Ok(())
    }

    fn wide_residual<const INTERLACED: bool>(
        &mut self,
        around: &Around<'_, INTERLACED>,
        info: &mut MbInfo,
        coefficients: Coefficients<'_>,
    ) -> Result<(), Error> {
        self.clear_counts(around.addr);
        coefficients.read_cavlc(self, around, info)
    }

    fn slice_ends(&mut self) -> Result<bool, Error> {
        if self.bits.past_stop_bit() {
            return Err(Error::Decode(
                "CAVLC slice data ran past its stop bit".into(),
            ));
        }
        if self.run.is_some_and(|run| run > 0) {
            return Ok(false);
        }
        Ok(!self.bits.more_rbsp_data())
    }

    fn finish(&self) -> Result<(), Error> {
        if self.run.is_some_and(|run| run > 0) {
            return Err(Error::Decode(
                "CAVLC skip run runs past the end of the picture".into(),
            ));
        }
        if self.bits.past_stop_bit() {
            return Err(Error::Decode(
                "CAVLC slice data ran past its stop bit".into(),
            ));
        }
        Ok(())
    }

    fn raw_block(&mut self, addr: MbAddr) -> Result<[u8; 384], Error> {
        self.bits.align_to_byte();
        if self.bits.bytes_left() < 384 {
            return Err(Error::Decode(
                "CAVLC I_PCM block has fewer than 384 bytes left".into(),
            ));
        }
        let mut raw = [0u8; 384];
        for byte in &mut raw {
            *byte = self.bits.u(8)? as u8;
        }
        self.counts[addr] = [16; 24];
        Ok(raw)
    }

    fn raw_samples(&mut self, addr: MbAddr, out: [(&mut [u16], u8); 2]) -> Result<(), Error> {
        self.bits.align_to_byte();
        let bits: usize = out.iter().map(|(part, bits)| part.len() * usize::from(*bits)).sum();
        if self.bits.bytes_left() < bits.div_ceil(8) {
            return Err(Error::Decode("a CAVLC I_PCM block is cut off".into()));
        }
        for (samples, bits) in out {
            for sample in samples {
                *sample = self.bits.u(bits.into())? as u16;
            }
        }
        self.counts[addr] = [16; 24];
        self.fill_chroma_counts(addr, 16);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counts(macroblocks: usize) -> Counts {
        Counts { common: vec![[0; 24]; macroblocks], chroma: Vec::new() }
    }

    fn sum_space(codes: &[Code]) -> u64 {
        codes
            .iter()
            .filter(|&&(_, len)| len != 0)
            .map(|&(_, len)| 65536u64 >> len)
            .sum()
    }

    fn assert_prefix_free(codes: &[Code], name: &str) {
        let valid: Vec<Code> = codes.iter().copied().filter(|&(_, l)| l != 0).collect();
        for (i, &(a, la)) in valid.iter().enumerate() {
            for (j, &(b, lb)) in valid.iter().enumerate() {
                if i == j || la > lb {
                    continue;
                }
                let prefix_b = if lb == la { b } else { b >> (lb - la) };
                assert!(
                    prefix_b != a,
                    "{name}: code {a}/{la} starts code {b}/{lb}"
                );
            }
        }
    }

    /// Every code in every table is checked for prefix-freeness and for the
    /// fraction of the code space it uses.
    #[test]
    fn tables_are_prefix_free_and_use_the_expected_code_space() {
        let mut all: Vec<Vec<Code>> = Vec::new();
        for (t, table) in COEFF_TOKEN.iter().enumerate() {
            let codes: Vec<Code> = table.iter().flatten().copied().collect();
            all.push(codes);
            let expected = [65534, 65528, 65472, 63488, 65536][t];
            assert_eq!(sum_space(&all[t]), expected, "coeff_token table {t}");
        }
        for (row, entries) in TOTAL_ZEROS.iter().enumerate() {
            let codes: Vec<Code> = entries.to_vec();
            let expected = if row == 0 { 65408 } else { 65536 };
            assert_eq!(sum_space(&codes), expected, "total_zeros row {row}");
            all.push(codes);
        }
        for (row, entries) in TOTAL_ZEROS_CHROMA_DC.iter().enumerate() {
            let codes: Vec<Code> = entries.to_vec();
            assert_eq!(
                sum_space(&codes),
                65536,
                "chroma DC total_zeros row {row}"
            );
            all.push(codes);
        }
        for (row, entries) in RUN_BEFORE.iter().enumerate() {
            let codes: Vec<Code> = entries.to_vec();
            let expected = if row == 6 { 65504 } else { 65536 };
            assert_eq!(sum_space(&codes), expected, "run_before row {row}");
            all.push(codes);
        }
        for (i, codes) in all.iter().enumerate() {
            assert_prefix_free(codes, &format!("table {i}"));
        }
    }

    #[test]
    fn coded_block_pattern_tables_hold_each_value_once() {
        let mut seen = [false; 48];
        for &value in &super::super::cavlc_tables::CBP_INTRA {
            let value = value as usize;
            assert!(value < 48 && !seen[value], "I_NxN pattern {value}");
            seen[value] = true;
        }
        assert!(seen.iter().all(|&s| s));
        let mut seen = [false; 48];
        for &value in &super::super::cavlc_tables::CBP_INTER {
            let value = value as usize;
            assert!(value < 48 && !seen[value], "inter pattern {value}");
            seen[value] = true;
        }
        assert!(seen.iter().all(|&s| s));
    }

    // Small test-only bit writer.
    #[derive(Default)]
    struct Writer {
        bits: Vec<u8>,
    }

    impl Writer {
        fn put(&mut self, value: u32, len: usize) {
            for i in (0..len).rev() {
                self.bits.push(((value >> i) & 1) as u8);
            }
        }

        fn code(&mut self, code: Code) {
            self.put(u32::from(code.0), code.1 as usize);
        }

        fn bytes(&self) -> Vec<u8> {
            let mut bits = self.bits.clone();
            bits.push(1);
            while !bits.len().is_multiple_of(8) {
                bits.push(0);
            }
            bits.chunks(8)
                .map(|chunk| {
                    chunk.iter().fold(0u8, |acc, &bit| (acc << 1) | bit)
                })
                .collect()
        }
    }

    fn bits_of(text: &str) -> Vec<u8> {
        let mut bits: Vec<u8> = text.bytes().map(|b| b - b'0').collect();
        while !bits.len().is_multiple_of(8) {
            bits.push(0);
        }
        bits.chunks(8)
            .map(|chunk| {
                chunk.iter().fold(0u8, |acc, &bit| (acc << 1) | bit)
            })
            .collect()
    }

    fn decode_block_bits(text: &str, nc: i32, max: usize) -> Result<(Vec<i32>, u8), Error> {
        let data = bits_of(text);
        let mut bits = Bits::new(&data, 0)?;
        let mut out = vec![0; max];
        let total = decode_block(&mut bits, nc, max, |position, level| out[position] = level)?;
        Ok((out, total))
    }

    /// Every code in every table is found by the lookup with its right length.
    #[test]
    fn every_code_is_found_by_its_lookup() {
        // coeff_token tables 0..4.
        for (t, table) in COEFF_TOKEN.iter().enumerate() {
            for (total, row) in table.iter().enumerate() {
                for (ones, &(code, len)) in row.iter().enumerate() {
                    if len == 0 {
                        continue;
                    }
                    let mut writer = Writer::default();
                    writer.put(u32::from(code), len as usize);
                    let data = writer.bytes();
                    let mut bits = Bits::new(&data, 0).unwrap();
                    let nc = match t {
                        0 => 0,
                        1 => 2,
                        2 => 4,
                        3 => 8,
                        _ => -1,
                    };
                    let (got_total, got_ones) = bits.coeff_token(nc).unwrap();
                    assert_eq!(
                        (got_total as usize, got_ones as usize),
                        (total, ones),
                        "coeff_token table {t} code {code}/{len}"
                    );
                    assert_eq!(bits.position(), len as usize, "table {t} length");
                }
            }
        }
        for (row, entries) in TOTAL_ZEROS.iter().enumerate() {
            for (zeros, &(code, len)) in entries.iter().enumerate() {
                if len == 0 {
                    continue;
                }
                let mut writer = Writer::default();
                writer.put(u32::from(code), len as usize);
                let data = writer.bytes();
                let mut bits = Bits::new(&data, 0).unwrap();
                let got = bits.total_zeros((row + 1) as u8, 0).unwrap();
                assert_eq!(got as usize, zeros, "total_zeros row {row}");
                assert_eq!(bits.position(), len as usize, "total_zeros length");
            }
        }
        for (row, entries) in TOTAL_ZEROS_CHROMA_DC.iter().enumerate() {
            for (zeros, &(code, len)) in entries.iter().enumerate() {
                if len == 0 {
                    continue;
                }
                let mut writer = Writer::default();
                writer.put(u32::from(code), len as usize);
                let data = writer.bytes();
                let mut bits = Bits::new(&data, 0).unwrap();
                let got = bits.total_zeros((row + 1) as u8, CHROMA_DC).unwrap();
                assert_eq!(got as usize, zeros, "chroma total_zeros row {row}");
                assert_eq!(
                    bits.position(),
                    len as usize,
                    "chroma total_zeros length"
                );
            }
        }
        for (row, entries) in RUN_BEFORE.iter().enumerate() {
            for (run, &(code, len)) in entries.iter().enumerate() {
                if len == 0 {
                    continue;
                }
                let mut writer = Writer::default();
                writer.put(u32::from(code), len as usize);
                let data = writer.bytes();
                let mut bits = Bits::new(&data, 0).unwrap();
                let zeros_left = if row == 6 { 7 } else { (row + 1) as u8 };
                let got = bits.run_before(zeros_left).unwrap();
                assert_eq!(got as usize, run, "run_before row {row}");
                assert_eq!(bits.position(), len as usize, "run_before length");
            }
        }
    }

    /// A bit pattern that no code matches is an error, never a wrong block.
    #[test]
    fn a_pattern_that_is_no_code_is_an_error() {
        // coeff_token tables 0, 1 and 2: one leading zero past the maximum.
        for (nc, zeros) in [(0, 15), (2, 13), (4, 10)] {
            let text = format!("{}1", "0".repeat(zeros));
            let data = bits_of(&text);
            let mut bits = Bits::new(&data, 0).unwrap();
            assert!(bits.coeff_token(nc).is_err(), "coeff_token nc {nc}");
        }
        // coeff_token table 3: 000010 has trailing ones above total.
        let data = bits_of("000010");
        let mut bits = Bits::new(&data, 0).unwrap();
        assert!(bits.coeff_token(8).is_err());
        // total_zeros row 0 leaves 000000000 unused.
        let data = [0u8, 0, 0, 0x01];
        let mut bits = Bits::new(&data, 0).unwrap();
        assert!(bits.total_zeros(1, 0).is_err());
        // run_before row 6 leaves 00000000000 unused.
        let data = [0u8, 0, 0, 0x01];
        let mut bits = Bits::new(&data, 0).unwrap();
        assert!(bits.run_before(7).is_err());
    }

    /// Examples worked out by hand, all with nC 0 and max 16.
    #[test]
    fn worked_examples_decode_to_their_coefficients() {
        let check = |bits: &str, expected: &[i32]| {
            let (out, total) = decode_block_bits(bits, 0, 16).unwrap();
            let mut padded = expected.to_vec();
            padded.resize(16, 0);
            assert_eq!(out, padded, "bits {bits}, total {total}");
            assert_eq!(total as usize, expected.iter().filter(|&&v| v != 0).count());
        };
        check("000010001110010111101101", &[0, 3, 0, 1, -1, -1, 0, 1]);
        check(
            "000000011010001001000010111001100",
            &[-2, 4, 3, -3, 0, 0, -1],
        );
        check(
            "0001110001110010",
            &[0, 0, 0, 1, 0, 1, 0, 0, 0, -1],
        );
    }

    /// Single coefficients exercise every level prefix shape.
    #[test]
    fn single_coefficients_decode_to_their_levels() {
        let cases: &[(usize, &str, i32)] = &[
            (0, "", 2),
            (13, "", -8),
            (14, "0000", 9),
            (14, "1111", -16),
            (15, "000000000000", 17),
            (15, "111111111111", -2064),
            (16, "0000000000000", 2065),
            (17, "00000000000000", 6161),
        ];
        for &(prefix, suffix, want) in cases {
            let text = format!(
                "000101{}{}{}1",
                "0".repeat(prefix),
                "1",
                suffix
            );
            let (out, total) = decode_block_bits(&text, 0, 16).unwrap();
            assert_eq!(total, 1, "prefix {prefix} suffix {suffix}");
            assert_eq!(out[0], want, "prefix {prefix} suffix {suffix}");
            assert!(out[1..].iter().all(|&v| v == 0));
        }
    }

    /// The `I_16x16` DC block uses the nC of block 0 but its own count is
    /// not stored; block 0's count is its AC count, which is zero when the
    /// coded block pattern leaves AC blocks out.
    #[test]
    fn intra_16x16_dc_count_is_not_stored_as_block_zero() {
        use super::super::entropy::Entropy;
        use super::super::intra::Intra16x16Mode;
        use super::super::state::{MbInfo, PictureState};

        let state = PictureState::new(2, 2);
        let mut info = MbInfo::new(
            MbType::Intra16x16 {
                mode: Intra16x16Mode::Dc,
                cbp_luma: 0,
                cbp_chroma: 0,
            },
            26,
        );
        // One DC coefficient of level 2, no zeros, nC 0.
        let data = bits_of("00010111");
        let bits = Bits::new(&data, 0).unwrap();
        let mut cavlc = Cavlc::new(bits, counts(4));
        let mut out = Residual::default();
        cavlc
            .residual(&Around::new(&state, 0), &mut info, &ReconParams::default(), &mut out)
            .unwrap();
        assert!(info.cbf_luma_dc);
        assert_eq!(out.luma_dc[0], 2);
        let counts = cavlc.into_counts();
        assert_eq!(counts.common[0], [0; 24]);
    }

    /// A coded block pattern bit only says that four coefficient blocks
    /// follow. When all four are empty the 8x8 block has no coefficients, and
    /// the deblocking filter must not treat it as if it had.
    #[test]
    fn an_empty_8x8_block_is_not_marked_as_coded() {
        let state = PictureState::new(2, 2);
        let mut info = MbInfo::new(MbType::Inter(mb::Partitioning::P16x16), 26);
        info.transform_8x8 = true;
        info.cbp_luma = 0b0011;
        // Four empty blocks, then one coefficient of level 2 and three empty
        // blocks, whose nC is 0 or 1 and so use the same table.
        let data = bits_of("1111000101111111");
        let mut cavlc = Cavlc::new(Bits::new(&data, 0).unwrap(), counts(4));
        let mut out = Residual::default();
        cavlc
            .residual(&Around::new(&state, 0), &mut info, &ReconParams::default(), &mut out)
            .unwrap();
        for blk in 0..16 {
            assert_eq!(info.luma_cbf(blk), (4..8).contains(&blk), "block {blk}");
        }
        assert_eq!(out.luma[0], [0; 64]);
        // Scaled: 2 * 16 * 26 * 2^(26 / 6) / 64, with the rounding of 8.5.13.1.
        assert_eq!((out.luma[1][0], &out.luma[1][1..]), (104 * 2, &[0; 63][..]));
        assert_eq!(out.flat, Residual::ALL_FLAT);
    }

    /// Reads past the end give zeros, so running out of data has to be
    /// noticed by position.
    #[test]
    fn running_past_the_stop_bit_is_an_error() {
        let new = |data| Cavlc::new(Bits::new(data, 0).unwrap(), counts(1));
        // Seven bits of data, then the stop bit.
        let mut cavlc = new(&[0x01]);
        cavlc.bits.skip(7);
        assert!(cavlc.slice_ends().unwrap());
        assert!(cavlc.finish().is_ok());
        cavlc.bits.skip(1);
        assert!(cavlc.slice_ends().is_err());
        assert!(cavlc.finish().is_err());

        // A raw block needs all of its 384 bytes.
        assert!(new(&[0xff; 383]).raw_block(0).is_err());
        assert_eq!(new(&[0xff; 385]).raw_block(0).unwrap(), [0xff; 384]);
    }

    // -- Random block round trips ----------------------------------------

    fn token_code(table: i32, total: u8, ones: u8) -> Code {
        if table < 0 {
            COEFF_TOKEN[4][total as usize][ones as usize]
        } else {
            COEFF_TOKEN[table as usize][total as usize][ones as usize]
        }
    }

    fn write_token(writer: &mut Writer, nc: i32, total: u8, ones: u8) {
        if nc >= 8 {
            let n = if total == 0 {
                3u32
            } else {
                (u32::from(total - 1) << 2) | u32::from(ones)
            };
            writer.put(n, 6);
            return;
        }
        let table = match nc {
            -1 => -1,
            0 | 1 => 0,
            2 | 3 => 1,
            _ => 2,
        };
        let code = token_code(table, total, ones);
        assert!(code.1 != 0, "no token code for table {table} {total}/{ones}");
        writer.code(code);
    }

    fn write_total_zeros(writer: &mut Writer, total: u8, zeros: u8, chroma_dc: bool) {
        let code = if chroma_dc {
            TOTAL_ZEROS_CHROMA_DC[total as usize - 1][zeros as usize]
        } else {
            TOTAL_ZEROS[total as usize - 1][zeros as usize]
        };
        assert!(code.1 != 0, "no total_zeros code {total}/{zeros}");
        writer.code(code);
    }

    fn write_run_before(writer: &mut Writer, zeros_left: u8, run: u8) {
        let row = if zeros_left > 6 {
            6
        } else {
            zeros_left as usize - 1
        };
        let code = RUN_BEFORE[row][run as usize];
        assert!(code.1 != 0, "no run_before code {zeros_left}/{run}");
        writer.code(code);
    }

    fn write_level(
        writer: &mut Writer,
        level: i32,
        suffix_length: &mut u32,
        i: usize,
        ones: usize,
    ) {
        let l = i64::from(level);
        let mut code = if l > 0 { 2 * l - 2 } else { -2 * l - 1 };
        if i == ones && ones < 3 {
            code -= 2;
        }
        let sl = *suffix_length;
        if code < (14i64 << sl) {
            let p = (code >> sl) as u32;
            let suffix = (code & ((1i64 << sl) - 1)) as u32;
            writer.put(0, p as usize);
            writer.put(1, 1);
            writer.put(suffix, sl as usize);
        } else if sl == 0 && code < 30 {
            writer.put(0, 14);
            writer.put(1, 1);
            writer.put((code - 14) as u32, 4);
        } else if sl > 0 && code < (15i64 << sl) {
            writer.put(0, 14);
            writer.put(1, 1);
            writer.put((code - (14i64 << sl)) as u32, sl as usize);
        } else {
            let mut p = 15u32;
            loop {
                let base = (15i64 << sl)
                    + if sl == 0 { 15 } else { 0 }
                    + if p >= 16 {
                        (1i64 << (p - 3)) - 4096
                    } else {
                        0
                    };
                let size = p - 3;
                if code < base + (1i64 << size) {
                    let suffix = (code - base) as u32;
                    writer.put(0, p as usize);
                    writer.put(1, 1);
                    writer.put(suffix, size as usize);
                    break;
                }
                p += 1;
            }
        }
        if *suffix_length == 0 {
            *suffix_length = 1;
        }
        if l.abs() > (3i64 << (*suffix_length - 1)) && *suffix_length < 6 {
            *suffix_length += 1;
        }
    }

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0 >> 33
        }
        fn range(&mut self, lo: u64, hi: u64) -> u64 {
            lo + self.next() % (hi - lo + 1)
        }
    }

    /// Random blocks of every total, ones, max and nC table written and read
    /// back, checking the coefficient positions and the returned total.
    #[test]
    fn random_blocks_round_trip() {
        let mut rng = Lcg(0x5eed_1234_abcd_ef01);
        let ncs: &[i32] = &[-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 31];
        for round in 0..2000 {
            let (nc, max) = match round % 3 {
                0 => (-1, 4),
                1 => (ncs[1 + (round % (ncs.len() - 1))], 15),
                _ => (ncs[1 + (round % (ncs.len() - 1))], 16),
            };
            let total = rng.range(0, max as u64) as u8;
            let ones_limit = u64::from(total).min(3);
            let ones = rng.range(0, ones_limit) as u8;
            let zeros_total = if total as usize == max {
                0
            } else {
                rng.range(0, (max - total as usize) as u64) as u8
            };

            let mut levels = vec![0i32; total as usize];
            for (i, level) in levels.iter_mut().enumerate() {
                let magnitude = if i < ones as usize {
                    1
                } else if i == ones as usize && ones < 3 {
                    rng.range(2, 2000) as i32
                } else {
                    rng.range(1, 2000) as i32
                };
                let sign = if rng.next() & 1 == 0 { 1 } else { -1 };
                *level = magnitude * sign;
            }

            // Split zeros_total into runs between coefficients, leaving the
            // rest as low-frequency zeros before the first coefficient.
            let run_count = total.saturating_sub(1) as usize;
            let mut runs = vec![0u8; run_count];
            let mut zeros_left = zeros_total;
            for (i, slot) in runs.iter_mut().enumerate() {
                if zeros_left > 0 && i < run_count - 1 {
                    let value = rng.range(0, u64::from(zeros_left)) as u8;
                    *slot = value;
                    zeros_left -= value;
                } else if zeros_left > 0 && i == run_count - 1 {
                    *slot = zeros_left;
                    zeros_left = 0;
                }
            }

            let mut writer = Writer::default();
            write_token(&mut writer, nc, total, ones);
            if total > 0 {
                let mut suffix_length: u32 = if total > 10 && ones < 3 { 1 } else { 0 };
                for (i, level) in levels.iter().copied().enumerate() {
                    if i < ones as usize {
                        writer.put(u32::from(level < 0), 1);
                    } else {
                        write_level(&mut writer, level, &mut suffix_length, i, ones as usize);
                    }
                }
                let chroma_dc = nc < 0;
                if (total as usize) < max {
                    write_total_zeros(&mut writer, total, zeros_total, chroma_dc);
                }
                let mut remaining = zeros_total;
                for &run in &runs {
                    if remaining > 0 {
                        write_run_before(&mut writer, remaining, run);
                        remaining -= run;
                    }
                }
            }

            let data = writer.bytes();
            let mut bits = Bits::new(&data, 0).unwrap();
            let mut out = vec![0; max];
            let got_total =
                decode_block(&mut bits, nc, max, |position, level| out[position] = level).unwrap();
            assert_eq!(got_total, total, "round {round} nc {nc} max {max}");

            let mut expected = vec![0i32; max];
            if total > 0 {
                let mut remaining = zeros_total as i32;
                let mut position =
                    remaining + total as i32 - 1;
                if position >= max as i32 {
                    // Writer should never produce this.
                    panic!("round {round}: position {position} >= {max}");
                }
                for i in 0..total as usize {
                    let pos = position as usize;
                    expected[pos] = levels[i];
                    if remaining > 0 && i < total as usize - 1 {
                        let run = runs[i] as i32;
                        remaining -= run;
                    }
                    position -= 1;
                    if i < total as usize - 1 {
                        position -= runs[i] as i32;
                    }
                }
            }
            assert_eq!(out, expected, "round {round} nc {nc} max {max} total {total} ones {ones}");
        }
    }
}
