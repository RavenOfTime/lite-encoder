//! From codes to the coefficients of a block: ISO/IEC 14496-2, 7.3.

use super::header::Matrices;
use super::tables::{self, CoefficientCodes, ReversibleCodes, Step};
use crate::codec::mpeg2::bits::Bits;
use crate::codec::mpeg2::dct::Coefficients;

/// The stream says something that no encoder would.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Damaged;

pub type Parsed<T> = Result<T, Damaged>;

/// A level with its place: whether it is the last one, the zeros before it, and
/// its value.
type Level = (bool, usize, i32);

/// One of the ways that levels are coded in.
pub trait LevelCodes {
    /// How long the escape code is.
    const ESCAPE: u32 = 7;

    /// The step for the code at the front of `bits`.
    fn find(&self, bits: u64) -> Step;

    /// What follows the escape code.
    fn escape(&self, bits: &mut Bits) -> Parsed<Level>;
}

/// The usual codes, 7.3.1.3.
impl LevelCodes for CoefficientCodes {
    #[inline(always)]
    fn find(&self, bits: u64) -> Step {
        self.find(bits)
    }

    #[cold]
    fn escape(&self, bits: &mut Bits) -> Parsed<Level> {
        let coded = |bits: &mut Bits| -> Parsed<(Step, i32)> {
            bits.need(14);
            let step = self.find(bits.window());
            if step.is_special() {
                return Err(Damaged);
            }
            bits.skip(step.length());
            Ok((step, if bits.flag() { -1 } else { 1 }))
        };
        if !bits.flag() {
            // A larger level than has a code.
            let (step, sign) = coded(bits)?;
            return Ok((step.is_last(), step.run(), sign * (step.level() + self.more_level(step))));
        }
        if !bits.flag() {
            // A longer run than has a code.
            let (step, sign) = coded(bits)?;
            return Ok((step.is_last(), step.run() + self.more_run(step), sign * step.level()));
        }
        let (is_last, run) = (bits.flag(), bits.read(6) as usize);
        bits.read(1);
        let level = (bits.read(12) as i32) << 20 >> 20;
        let has_marker = bits.flag();
        // Samsung's encoder codes blocks with nothing in them, as a level of 0.
        if has_marker { Ok((is_last, run, level)) } else { Err(Damaged) }
    }
}

/// The codes of video with a short header.
pub struct ShortCodes;

impl LevelCodes for ShortCodes {
    #[inline(always)]
    fn find(&self, bits: u64) -> Step {
        tables::OTHER.find(bits)
    }

    #[cold]
    fn escape(&self, bits: &mut Bits) -> Parsed<Level> {
        let (is_last, run) = (bits.flag(), bits.read(6) as usize);
        let level = i32::from(bits.read(8) as u8 as i8);
        if matches!(level, 0 | -128) { Err(Damaged) } else { Ok((is_last, run, level)) }
    }
}

impl LevelCodes for ReversibleCodes {
    const ESCAPE: u32 = 5;

    #[inline(always)]
    fn find(&self, bits: u64) -> Step {
        self.find(bits)
    }

    #[cold]
    fn escape(&self, bits: &mut Bits) -> Parsed<Level> {
        let (is_last, run) = (bits.flag(), bits.read(6) as usize);
        let is_marked = bits.flag();
        let level = bits.read(11) as i32;
        let is_marked = bits.flag() && is_marked;
        // The escape code comes again, with the sign as its last bit.
        let end = bits.read(5);
        if level == 0 || !is_marked || end >> 1 != 0 {
            return Err(Damaged);
        }
        Ok((is_last, run, if end == 1 { -level } else { level }))
    }
}

/// Reads the levels of a block from number `first` on, and gives `put` each with
/// its number: its size and its sign, which is -1 or 0. Returns the number of the
/// last one.
#[inline(always)]
pub fn read_levels<C: LevelCodes>(
    bits: &mut Bits,
    codes: &C,
    first: usize,
    mut put: impl FnMut(usize, i32, i32),
) -> Parsed<usize> {
    // A copy that nothing else points to can stay in registers.
    let mut local = *bits;
    let mut number = first;
    let result = loop {
        // The longest code has 30 bits, an escape.
        local.need(32);
        let step = codes.find(local.window());
        let (is_last, run, size, sign) = if step.is_special() {
            if !step.is_escape() {
                break Err(Damaged);
            }
            local.skip(C::ESCAPE);
            match codes.escape(&mut local) {
                Ok((is_last, run, level)) => (is_last, run, level.abs(), level >> 31),
                Err(Damaged) => break Err(Damaged),
            }
        } else {
            let sign = ((local.window() << step.length()) as i64 >> 63) as i32;
            local.skip(step.length() + 1);
            (step.is_last(), step.run(), step.level(), sign)
        };
        number += run;
        if number > 63 {
            break Err(Damaged);
        }
        put(number, size, sign);
        if is_last {
            break Ok(number);
        }
        number += 1;
    };
    *bits = local;
    result
}

/// What the levels of a picture are multiplied by.
pub struct Weights {
    /// By the order of the stream for blocks that aren't intra, and by place for
    /// intra ones, whose scan can be another each time.
    other: [[i32; 64]; 2],
    intra: [i32; 64],
}

impl Weights {
    /// `scans` are those that blocks which aren't intra have.
    pub fn new(matrices: &Matrices, scan: &[u8; 64]) -> Self {
        // The transform wants columns where the matrices have rows.
        let turned = |matrix: &[u8; 64]| -> [i32; 64] {
            std::array::from_fn(|i| i32::from(matrix[i % 8 * 8 + i / 8]))
        };
        let other = turned(&matrices.other);
        let ordered = scan.map(|place| other[usize::from(place)]);
        Self { other: [ordered, other], intra: turned(&matrices.intra) }
    }

    /// The first way of 7.3.4, for all levels of an intra block but the DC.
    #[inline(always)]
    pub fn scale_intra(&self, levels: &mut Coefficients, scale: i32) {
        for (out, weight) in levels.iter_mut().zip(&self.intra) {
            let level = i32::from(*out);
            let size = (level.abs() * weight * scale) >> 3;
            *out = (level.signum() * size).clamp(-2048, 2047) as i16;
        }
    }
}

/// Reads a block that is not intra into its coefficients, from number `first` on.
/// Returns whether all samples of the result are the same.
#[inline(always)]
pub fn read_other(
    first: usize,
    bits: &mut Bits,
    codes: &impl LevelCodes,
    scan: &[u8; 64],
    weights: Option<&Weights>,
    scale: i32,
    out: &mut Coefficients,
) -> Parsed<bool> {
    let result = match weights {
        None => {
            // The second way of 7.3.4: always odd, so that nothing lies in the
            // middle between two samples.
            let (double, more) = (2 * scale, scale - (scale + 1) % 2);
            read_levels(bits, codes, first, |number, size, sign| {
                // Only an escape can say that there is nothing.
                let size = if size == 0 { 0 } else { size * double + more };
                let value = (size.min(2047 - sign) ^ sign) - sign;
                out[usize::from(scan[number & 63]) & 63] = value as i16;
            })
            .map(|last| last == 0)
        }
        Some(weights) => {
            let mut is_odd = 0;
            let last = read_levels(bits, codes, first, |number, size, sign| {
                let more = i32::from(size != 0);
                let size = ((2 * size + more) * weights.other[0][number] * scale) >> 4;
                let value = (size.min(2047 - sign) ^ sign) - sign;
                is_odd ^= value;
                out[usize::from(scan[number])] = value as i16;
            });
            last.map(|last| {
                if is_odd & 1 == 0 {
                    out[63] ^= 1;
                }
                // The last coefficient changes no sample by more than a quarter.
                last == 0 && (is_odd & 1 != 0 || out[0] & 7 == 0)
            })
        }
    };
    if result.is_err() {
        *out = [0; 64];
    }
    result
}

/// Reads how far the DC of an intra block is from what is predicted for it,
/// 7.3.1.1.
#[inline(always)]
pub fn read_dc_difference(bits: &mut Bits, is_chroma: bool) -> Parsed<i32> {
    bits.need(26);
    let window = bits.window();
    let size = if is_chroma {
        tables::DC_SIZE_CHROMA.find((window >> 52) as u32)
    } else {
        tables::DC_SIZE_LUMA.find((window >> 53) as u32)
    };
    let (size, length) = size.ok_or(Damaged)?;
    bits.skip(length);
    let value = super::header::read_signed(bits, u32::from(size));
    if size > 8 && !bits.flag() {
        return Err(Damaged);
    }
    Ok(value)
}
