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

/// Reads the levels of a block from number `first` on, and gives each with its
/// number to `put`. Returns the number of the last one.
#[inline(always)]
fn read_levels<C: LevelCodes>(
    bits: &mut Bits,
    codes: &C,
    first: usize,
    mut put: impl FnMut(usize, i32),
) -> Parsed<usize> {
    // A copy that nothing else points to can stay in registers.
    let mut local = *bits;
    let mut number = first;
    let result = loop {
        // The longest code has 30 bits, an escape.
        local.need(32);
        let step = codes.find(local.window());
        let (is_last, run, level) = if step.is_special() {
            if !step.is_escape() {
                break Err(Damaged);
            }
            local.skip(C::ESCAPE);
            match codes.escape(&mut local) {
                Ok(level) => level,
                Err(Damaged) => break Err(Damaged),
            }
        } else {
            let sign = ((local.window() << step.length()) as i64 >> 63) as i32;
            local.skip(step.length() + 1);
            (step.is_last(), step.run(), (step.level() ^ sign) - sign)
        };
        number += run;
        if number > 63 {
            break Err(Damaged);
        }
        put(number, level);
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
}

/// Reads a block that is not intra into its coefficients. Returns whether all
/// samples of the result are the same.
#[inline(always)]
pub fn read_other(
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
            read_levels(bits, codes, 0, |number, level| {
                let value = level * double + level.signum() * more;
                out[usize::from(scan[number])] = value.clamp(-2048, 2047) as i16;
            })
            .map(|last| last == 0)
        }
        Some(weights) => {
            let mut is_odd = 0;
            let last = read_levels(bits, codes, 0, |number, level| {
                let size = ((2 * level.abs() + 1) * weights.other[0][number] * scale) >> 4;
                let value = (level.signum() * size).clamp(-2048, 2047);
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

/// What an intra block leaves behind for the blocks to the right and below.
#[derive(Debug, Clone, Copy)]
pub struct Edge {
    /// The DC as a coefficient.
    pub dc: i16,
    /// The other levels of the first column or row.
    pub levels: [i16; 7],
}

impl Edge {
    /// What counts where there is no intra block.
    pub const NONE: Self = Self { dc: 1024, levels: [0; 7] };
}

/// How an intra block is coded.
pub struct IntraBlock<'a> {
    pub weights: Option<&'a Weights>,
    pub scale: i32,
    pub dc_scale: i32,
    /// The difference of the DC if that has codes of its own, and `None` if it
    /// is one of the levels.
    pub dc: Option<i32>,
    /// Whether any levels are coded.
    pub is_coded: bool,
    pub has_prediction: bool,
    pub has_alternate_scan: bool,
}

/// The blocks around an intra block, 7.3.3.
pub struct Around {
    /// To the left, with the scale of its macroblock.
    pub left: (Edge, i32),
    /// Above.
    pub above: (Edge, i32),
    /// The DC of the one above and to the left.
    pub corner: i16,
}

impl IntraBlock<'_> {
    /// Reads the block into its coefficients. Returns whether all its samples
    /// are the same, and what it leaves for others: its first column and its
    /// first row.
    #[inline(always)]
    pub fn read(
        &self,
        bits: &mut Bits,
        codes: &impl LevelCodes,
        around: &Around,
        out: &mut Coefficients,
    ) -> Parsed<(bool, [Edge; 2])> {
        let (left, above, corner) =
            (i32::from(around.left.0.dc), i32::from(around.above.0.dc), i32::from(around.corner));
        // The one that differs less from the corner, across the other's edge.
        let is_from_above = (left - corner).abs() < (corner - above).abs();
        let scan = match (self.has_alternate_scan, self.has_prediction, is_from_above) {
            (true, _, _) | (_, true, false) => &tables::SCANS.vertical,
            (_, true, true) => &tables::SCANS.horizontal,
            _ => &tables::SCANS.zigzag,
        };
        let mut is_flat = true;
        if self.is_coded {
            let first = usize::from(self.dc.is_some());
            let last = read_levels(bits, codes, first, |number, level| {
                out[usize::from(scan[number])] = level as i16;
            });
            match last {
                Ok(last) => is_flat = last == 0,
                Err(Damaged) => {
                    *out = [0; 64];
                    return Err(Damaged);
                }
            }
        }
        let predicted = if is_from_above { above } else { left };
        let dc = self.dc.unwrap_or(i32::from(out[0])) + divided(predicted, self.dc_scale);
        let dc = (dc * self.dc_scale).clamp(-2048, 2047) as i16;
        if self.has_prediction {
            let (edge, scale) = if is_from_above { &around.above } else { &around.left };
            // A row is every eighth place here.
            let step = if is_from_above { 8 } else { 1 };
            for (i, &level) in edge.levels.iter().enumerate() {
                if level != 0 {
                    let level = if *scale == self.scale {
                        i32::from(level)
                    } else {
                        divided(i32::from(level) * scale, self.scale)
                    };
                    let out = &mut out[(i + 1) * step];
                    *out = (i32::from(*out) + level).clamp(-2048, 2047) as i16;
                    is_flat = false;
                }
            }
        }
        let column = Edge { dc, levels: std::array::from_fn(|i| out[i + 1]) };
        let row = Edge { dc, levels: std::array::from_fn(|i| out[8 * (i + 1)]) };
        if !is_flat {
            self.scale_levels(out);
        }
        out[0] = dc;
        if self.weights.is_some() {
            let is_odd = if is_flat { dc } else { out.iter().fold(0, |sum, value| sum ^ value) };
            if is_odd & 1 == 0 {
                out[63] ^= 1;
                is_flat = is_flat && dc & 7 == 0;
            }
        }
        Ok((is_flat, [column, row]))
    }

    /// All but the DC, 7.3.4.
    #[inline(always)]
    fn scale_levels(&self, out: &mut Coefficients) {
        match self.weights {
            None => {
                let (double, more) = (2 * self.scale, self.scale - (self.scale + 1) % 2);
                for out in out.iter_mut() {
                    let level = i32::from(*out);
                    *out = (level * double + level.signum() * more).clamp(-2048, 2047) as i16;
                }
            }
            Some(weights) => {
                for (out, weight) in out.iter_mut().zip(&weights.intra) {
                    let level = i32::from(*out);
                    let size = (level.abs() * weight * self.scale) >> 3;
                    *out = (level.signum() * size).clamp(-2048, 2047) as i16;
                }
            }
        }
    }
}

/// `a` divided by `b`, which is positive, to the nearest number. A half goes
/// away from zero.
#[inline(always)]
fn divided(a: i32, b: i32) -> i32 {
    (a + if a < 0 { -(b / 2) } else { b / 2 }) / b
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
