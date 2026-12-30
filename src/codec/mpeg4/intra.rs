//! Intra blocks, and what those around them predict: ISO/IEC 14496-2, 7.3.3 and
//! 7.3.4.

use super::tables::{self, dc_scale};
use super::texture::{read_levels, Damaged, LevelCodes, Parsed, Weights};
use crate::codec::mpeg2::bits::Bits;
use crate::codec::mpeg2::dct::Coefficients;

/// The first row or column of the levels of a block. The DC is kept elsewhere,
/// so the first of them means nothing.
type Edge = [i16; 8];

/// What counts as the DC of a block that is not there or not intra.
const NO_DC: i16 = 1024;

/// What an intra macroblock leaves behind for the one to its right or below:
/// two of its luma blocks, Cb and Cr.
#[derive(Clone, Copy)]
struct Kept {
    /// Its number, or `usize::MAX` for none.
    number: usize,
    scale: i32,
    dcs: [i16; 4],
    edges: [Edge; 4],
}

impl Kept {
    const NONE: Self = Self { number: usize::MAX, scale: 1, dcs: [NO_DC; 4], edges: [[0; 8]; 4] };
}

/// The intra macroblocks around the one that is being read, and the part of
/// that one that is known.
///
/// One that is not intra changes nothing here. What it leaves in place has an
/// older number than the one that is asked for.
pub struct Around {
    /// The last one of each column, with the first rows of its lower blocks.
    above: Vec<Kept>,
    /// The last one, with the first columns of its right blocks.
    left: Kept,
    /// The number and the DCs of what the last one has replaced in `above`.
    corner: (usize, [i16; 4]),
    /// The column of the macroblock, and whether there is one to its left and
    /// one above it.
    x: usize,
    has_left: bool,
    has_above: bool,
    /// The DCs of the blocks and of those around them, as they lie in the
    /// picture: three lines of three for luma, and two lines of three for Cb and
    /// for Cr, of which the third are not used.
    dcs: [i16; 21],
    /// The first column and the first row of each block.
    edges: [[Edge; 2]; 6],
}

/// Where in [`Around::dcs`] the blocks of the macroblock are.
const PLACES: [usize; 6] = [4, 5, 7, 8, 13, 19];

impl Around {
    /// For rows of `across` macroblocks.
    pub fn new(across: usize) -> Self {
        Self {
            above: vec![Kept::NONE; across],
            left: Kept::NONE,
            corner: (usize::MAX, [NO_DC; 4]),
            x: 0,
            has_left: false,
            has_above: false,
            dcs: [NO_DC; 21],
            edges: [[[0; 8]; 2]; 6],
        }
    }

    /// Goes to the macroblock with this number, which is in column `x`. Only
    /// those from number `first` on are in the same packet and count.
    #[inline(always)]
    pub fn start(&mut self, number: usize, x: usize, first: usize) {
        let across = self.above.len();
        let above = &self.above[x];
        self.x = x;
        self.has_left = x > 0 && number > first && self.left.number == number - 1;
        self.has_above = number >= first + across && above.number == number - across;
        let left = if self.has_left { self.left.dcs } else { [NO_DC; 4] };
        let above = if self.has_above { above.dcs } else { [NO_DC; 4] };
        let mut corner = [NO_DC; 4];
        if x > 0 && number > first + across {
            let beside = &self.above[x - 1];
            if beside.number == number - across - 1 {
                corner = beside.dcs;
            } else if self.corner.0 == number - across - 1 {
                corner = self.corner.1;
            }
        }
        let dcs = &mut self.dcs;
        [dcs[0], dcs[1], dcs[2]] = [corner[1], above[0], above[1]];
        [dcs[3], dcs[6]] = [left[0], left[1]];
        [dcs[9], dcs[10], dcs[12]] = [corner[2], above[2], left[2]];
        [dcs[15], dcs[16], dcs[18]] = [corner[3], above[3], left[3]];
    }

    /// Keeps what the ones after this macroblock need.
    #[inline(always)]
    pub fn finish(&mut self, number: usize, scale: i32) {
        let [_, right, below, last, cb, cr] = PLACES.map(|place| self.dcs[place]);
        let edges = &self.edges;
        let kept = &mut self.above[self.x];
        self.corner = (kept.number, kept.dcs);
        *kept = Kept {
            number,
            scale,
            dcs: [below, last, cb, cr],
            edges: [edges[2][1], edges[3][1], edges[4][1], edges[5][1]],
        };
        self.left = Kept {
            number,
            scale,
            dcs: [right, last, cb, cr],
            edges: [edges[1][0], edges[3][0], edges[4][0], edges[5][0]],
        };
    }

    /// The DC that a block is predicted from: the one above or to the left. Which
    /// of them differs less from the corner, across the other's edge? Returns
    /// whether it is the one above, and the DC.
    #[inline(always)]
    pub fn nearest(&self, block: usize) -> (bool, i16) {
        let place = PLACES[block];
        let [corner, above, left] = [4, 3, 1].map(|back| self.dcs[place - back]);
        let to_corner = |dc: i16| (i32::from(dc) - i32::from(corner)).abs();
        let is_from_above = to_corner(left) < to_corner(above);
        (is_from_above, if is_from_above { above } else { left })
    }

    /// Goes through the levels, other than 0, that the edge of a block is
    /// predicted to have. Each comes with its place in the block.
    #[inline(always)]
    pub fn for_each_predicted(
        &self,
        block: usize,
        is_from_above: bool,
        scale: i32,
        mut put: impl FnMut(usize, i32),
    ) {
        let (edge, own) = self.edge(block, is_from_above, scale);
        // A row is every eighth place here.
        let step = if is_from_above { 8 } else { 1 };
        for (i, &level) in edge.iter().enumerate().skip(1) {
            if level != 0 {
                let level = i32::from(level);
                put(i * step, if own == scale { level } else { divided(level * own, scale) });
            }
        }
    }

    #[inline(always)]
    fn keep_edges(&mut self, block: usize, levels: &Coefficients) {
        let [column, row] = &mut self.edges[block];
        for i in 0..8 {
            (column[i], row[i]) = (levels[i], levels[8 * i]);
        }
    }

    /// The levels at the edge of the block above a block or to its left, and the
    /// scale they have. All are 0 if there is none.
    fn edge(&self, block: usize, is_from_above: bool, scale: i32) -> (&Edge, i32) {
        let kept = if is_from_above { &self.above[self.x] } else { &self.left };
        let has_kept = if is_from_above { self.has_above } else { self.has_left };
        // Which of the blocks that were kept, or which of this macroblock.
        let (index, is_kept) = match (block, is_from_above) {
            (0, _) => (0, true),
            (1, true) | (2, false) => (1, true),
            (1, false) | (2, true) => (0, false),
            (3, true) => (1, false),
            (3, false) => (2, false),
            _ => (block - 2, true),
        };
        match (is_kept, has_kept) {
            (false, _) => (&self.edges[index][usize::from(is_from_above)], scale),
            (true, true) => (&kept.edges[index], kept.scale),
            (true, false) => (&[0; 8], 1),
        }
    }
}

/// How the blocks of a macroblock are coded.
pub struct Rules<'a> {
    pub weights: Option<&'a Weights>,
    pub scale: i32,
    /// Those of luma and chroma.
    dc_scales: [DcScale; 2],
    /// Whether the first row or column of levels is predicted.
    pub has_prediction: bool,
    pub has_alternate_scan: bool,
}

/// A number to multiply and divide DCs with.
#[derive(Clone, Copy)]
struct DcScale {
    scale: i32,
    /// 2^20 divided by it, rounded up.
    inverse: i32,
}

impl DcScale {
    const BITS: u32 = 20;

    const fn new(scale: i32) -> Self {
        Self { scale, inverse: (1 << Self::BITS) / scale + 1 }
    }

    /// `dc` divided by the scale, to the nearest number. A half goes away from
    /// zero.
    #[inline(always)]
    fn divide(self, dc: i16) -> i32 {
        // DCs have 12 bits, so the product has 32 less a few.
        let dc = i32::from(dc);
        let size = ((dc.abs() + self.scale / 2) * self.inverse) >> Self::BITS;
        if dc < 0 { -size } else { size }
    }
}

/// For each scale of a macroblock.
static DC_SCALES: [[DcScale; 2]; 32] = {
    let mut all = [[DcScale::new(8); 2]; 32];
    let mut scale = 1;
    while scale < 32 {
        let [luma, chroma] = dc_scale(scale);
        all[scale as usize] = [DcScale::new(luma), DcScale::new(chroma)];
        scale += 1;
    }
    all
};

impl<'a> Rules<'a> {
    #[inline(always)]
    pub fn new(
        weights: Option<&'a Weights>,
        scale: i32,
        has_prediction: bool,
        has_alternate_scan: bool,
    ) -> Self {
        let dc_scales = DC_SCALES[scale as usize & 31];
        Self { weights, scale, dc_scales, has_prediction, has_alternate_scan }
    }

    /// The DC of a block, if it differs that much from the one near it.
    #[inline(always)]
    fn dc_from(&self, difference: i32, near: i16, block: usize) -> i16 {
        let scale = self.dc_scales[usize::from(block > 3)];
        ((difference + scale.divide(near)) * scale.scale).clamp(-2048, 2047) as i16
    }

    /// The other way round: keeps a block whose levels are `levels`, with that of
    /// the DC in the first place, and returns how much the DC differs from the one
    /// near it.
    pub fn keep(&self, around: &mut Around, block: usize, levels: &Coefficients) -> i32 {
        let (_, near) = around.nearest(block);
        let predicted = self.dc_scales[usize::from(block > 3)].divide(near);
        let difference = i32::from(levels[0]) - predicted;
        around.dcs[PLACES[block]] = self.dc_from(difference, near, block);
        around.keep_edges(block, levels);
        difference
    }

    /// Reads a block into its coefficients. Without `codes` it has no levels.
    /// `dc` is the difference of the DC if that has codes of its own, and `None`
    /// if it is one of the levels. Returns whether all its samples are the same.
    #[inline(always)]
    pub fn read(
        &self,
        bits: &mut Bits,
        codes: Option<&impl LevelCodes>,
        around: &mut Around,
        block: usize,
        dc: Option<i32>,
        out: &mut Coefficients,
    ) -> Parsed<bool> {
        let (is_from_above, near) = around.nearest(block);
        let scan = match (self.has_alternate_scan, self.has_prediction, is_from_above) {
            (true, _, _) | (_, true, false) => &tables::SCANS.vertical,
            (_, true, true) => &tables::SCANS.horizontal,
            _ => &tables::SCANS.zigzag,
        };
        let mut is_flat = true;
        if let Some(codes) = codes {
            let first = usize::from(dc.is_some());
            let last = read_levels(bits, codes, first, |number, size, sign| {
                out[usize::from(scan[number & 63]) & 63] = ((size ^ sign) - sign) as i16;
            });
            match last {
                Ok(last) => is_flat = last == 0,
                Err(Damaged) => {
                    *out = [0; 64];
                    return Err(Damaged);
                }
            }
        }
        let dc = dc.unwrap_or(i32::from(out[0]));
        let dc = self.dc_from(dc, near, block);
        around.dcs[PLACES[block]] = dc;
        if self.has_prediction {
            around.for_each_predicted(block, is_from_above, self.scale, |place, level| {
                out[place] = (i32::from(out[place]) + level).clamp(-2048, 2047) as i16;
                is_flat = false;
            });
        }
        if is_flat {
            around.edges[block] = [[0; 8]; 2];
        } else {
            around.keep_edges(block, out);
            match self.weights {
                None => scale_levels(out, self.scale as i16),
                Some(weights) => weights.scale_intra(out, self.scale),
            }
        }
        out[0] = dc;
        if self.weights.is_some() {
            let is_odd = if is_flat { dc } else { out.iter().fold(0, |sum, value| sum ^ value) };
            if is_odd & 1 == 0 {
                out[63] ^= 1;
                is_flat = is_flat && dc & 7 == 0;
            }
        }
        Ok(is_flat)
    }
}

/// The second way of 7.3.4, for all levels but the DC.
#[inline(always)]
fn scale_levels(levels: &mut Coefficients, scale: i16) {
    let (double, more) = (2 * scale, scale - (scale + 1) % 2);
    // Larger ones give the largest coefficient in any case, and their product
    // could have more than 16 bits.
    let most = 2048 / double + 1;
    for level in levels {
        let sign = i16::from(*level > 0) - i16::from(*level < 0);
        *level = ((*level).clamp(-most, most) * double + sign * more).clamp(-2048, 2047);
    }
}

/// `a` divided by `b`, which is positive, to the nearest number. A half goes
/// away from zero.
#[inline(always)]
fn divided(a: i32, b: i32) -> i32 {
    (a + if a < 0 { -(b / 2) } else { b / 2 }) / b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dcs_are_divided_as_if_by_a_division() {
        for scale in 8..=46 {
            for dc in -2048..=2047 {
                let expected = divided(i32::from(dc), scale);
                assert_eq!(DcScale::new(scale).divide(dc), expected, "{dc} by {scale}");
            }
        }
    }

    #[test]
    fn levels_are_scaled_as_if_with_enough_bits() {
        for scale in 1..32 {
            for level in -2048..=2047 {
                let mut levels = [level; 64];
                scale_levels(&mut levels, scale);
                let (level, scale) = (i32::from(level), i32::from(scale));
                let expected = level * 2 * scale + level.signum() * (scale - (scale + 1) % 2);
                assert_eq!(i32::from(levels[9]), expected.clamp(-2048, 2047), "{level} by {scale}");
            }
        }
    }
}
