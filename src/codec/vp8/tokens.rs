//! The coefficients of a macroblock (RFC 6386, section 13), multiplied by their
//! factors (14.1).

use super::bits::BoolDecoder;
use super::header::FrameHeader;
use super::modes::Macroblock;
use super::tables::{AC_FACTORS, DC_FACTORS};
use super::transform;

/// The coefficients of a macroblock lie where its samples do: 16 lines of 16 for
/// luma, then eight with those of Cb to the left and those of Cr to the right.
pub const LINE: usize = 16;
const COUNT: usize = LINE * 24;

/// Which coefficient comes at which place, for blocks [`LINE`] apart (13).
const ZIGZAG: [u8; 16] = [0, 1, 16, 32, 17, 2, 3, 18, 33, 48, 49, 34, 19, 35, 50, 51];
/// The same for a block on its own.
pub const ZIGZAG_Y2: [u8; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

/// The band each coefficient belongs to (13.3).
pub const BANDS: [usize; 16] = [0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7];

/// The probabilities of the extra bits of the large values (13.2).
pub const EXTRA_3: [u8; 3] = [173, 148, 140];
pub const EXTRA_4: [u8; 4] = [176, 155, 140, 135];
pub const EXTRA_5: [u8; 5] = [180, 157, 141, 134, 130];
pub const EXTRA_6: [u8; 11] = [254, 254, 243, 230, 196, 177, 153, 140, 133, 130, 129];

/// The token probabilities of a kind of block by coefficient instead of band.
/// There is one more than there are coefficients, for what follows the last.
type ByPlace = [[[u8; 11]; 3]; 17];

/// The kinds of block (13.3).
pub const AFTER_Y2: usize = 0;
pub const Y2: usize = 1;
pub const CHROMA: usize = 2;
pub const LUMA: usize = 3;

/// The probabilities of a frame, ready for [`read`].
pub struct TokenTable([ByPlace; 4]);

impl TokenTable {
    pub fn new(tokens: &[[[[u8; 11]; 3]; 8]; 4]) -> Self {
        let place = |i: usize| BANDS.get(i).copied().unwrap_or(0);
        TokenTable(std::array::from_fn(|kind| std::array::from_fn(|i| tokens[kind][place(i)])))
    }
}

/// What the coefficients of a segment are multiplied by: the first of a block,
/// then the others (14.1).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Factors {
    pub luma: [i16; 2],
    pub y2: [i16; 2],
    pub chroma: [i16; 2],
}

impl Factors {
    pub fn new(header: &FrameHeader, segment: usize) -> Self {
        let index = header.quantizer_index(segment);
        let place = |delta: i8| (index + i32::from(delta)).clamp(0, 127) as usize;
        let quantizer = &header.quantizer;
        Factors {
            luma: [DC_FACTORS[place(quantizer.y_dc)], AC_FACTORS[place(0)]],
            y2: [
                DC_FACTORS[place(quantizer.y2_dc)] * 2,
                (i32::from(AC_FACTORS[place(quantizer.y2_ac)]) * 155 / 100).max(8) as i16,
            ],
            chroma: [DC_FACTORS[place(quantizer.uv_dc)].min(132), AC_FACTORS[place(quantizer.uv_ac)]],
        }
    }
}

/// Which of the blocks to one side of a macroblock had coefficients: four of
/// luma, two of Cb, two of Cr and the Y2 of the last macroblock that had one.
#[derive(Clone, Copy, Debug, Default)]
pub struct Context {
    blocks: [u8; 8],
    y2: u8,
}

impl Context {
    /// After a macroblock without coefficients.
    pub fn skip(&mut self, mb: &Macroblock) {
        self.blocks = [0; 8];
        if mb.has_y2() {
            self.y2 = 0;
        }
    }
}

/// The coefficients of a macroblock.
pub struct Coefficients {
    /// All 0 but those of the macroblock being decoded.
    pub values: Box<[i16; COUNT]>,
    /// The blocks that have any. Bit `4 * row + column`, as they lie in `values`.
    pub coded: u32,
    /// Those of them that have more than the first coefficient.
    pub full: u32,
}

impl Default for Coefficients {
    fn default() -> Self {
        Coefficients { values: Box::new([0; COUNT]), coded: 0, full: 0 }
    }
}

impl Coefficients {
    /// Reads those of the next macroblock. Returns whether there were any: a
    /// block that is all zeros but does not say so at once counts too.
    pub fn read(
        &mut self,
        bits: &mut BoolDecoder,
        table: &TokenTable,
        factors: &Factors,
        has_y2: bool,
        above: &mut Context,
        left: &mut Context,
    ) -> bool {
        // On a copy, see `BoolDecoder`.
        let mut decoder = *bits;
        let (mut coded, mut full) = (0u32, 0u32);
        let mut any = false;
        let mut means = None;
        let (first, probabilities) = if has_y2 { (1, &table.0[AFTER_Y2]) } else { (0, &table.0[LUMA]) };
        if has_y2 {
            let mut block = [0; 16];
            let context = above.y2 + left.y2;
            let end = read_block(&mut decoder, &table.0[Y2], context, 0, factors.y2, &mut block, &ZIGZAG_Y2);
            (above.y2, left.y2) = (u8::from(end > 0), u8::from(end > 0));
            if end > 0 {
                any = true;
                means = Some(transform::inverse_y2(&block));
            }
        }
        for row in 0..4 {
            let left = &mut left.blocks[row];
            for column in 0..4 {
                let above = &mut above.blocks[column];
                let block = &mut self.values[row * 4 * LINE + 4 * column..];
                let end =
                    read_block(&mut decoder, probabilities, *above + *left, first, factors.luma, block, &ZIGZAG);
                let has_any = u8::from(end > 0);
                (*above, *left) = (has_any, has_any);
                coded |= u32::from(has_any) << (4 * row + column);
                full |= u32::from(end > 1) << (4 * row + column);
            }
        }
        for plane in 0..2 {
            for row in 0..2 {
                let left = &mut left.blocks[4 + 2 * plane + row];
                for column in 0..2 {
                    let above = &mut above.blocks[4 + 2 * plane + column];
                    let (row, column) = (4 + row, 2 * plane + column);
                    let block = &mut self.values[row * 4 * LINE + 4 * column..];
                    let end = read_block(
                        &mut decoder,
                        &table.0[CHROMA],
                        *above + *left,
                        0,
                        factors.chroma,
                        block,
                        &ZIGZAG,
                    );
                    let has_any = u8::from(end > 0);
                    (*above, *left) = (has_any, has_any);
                    coded |= u32::from(has_any) << (4 * row + column);
                    full |= u32::from(end > 1) << (4 * row + column);
                }
            }
        }
        *bits = decoder;
        any |= coded != 0;
        if let Some(means) = means {
            for (block, &mean) in means.iter().enumerate() {
                self.values[block / 4 * 4 * LINE + 4 * (block % 4)] = mean;
                coded |= u32::from(mean != 0) << block;
            }
        }
        (self.coded, self.full) = (coded, full);
        any
    }
}

/// Reads one block from coefficient `first` on, and returns the place after the
/// last one that is coded: 0 if there is none.
///
/// `context` is how many of the blocks above and to the left had coefficients.
#[inline(always)]
fn read_block(
    bits: &mut BoolDecoder,
    probabilities: &ByPlace,
    context: u8,
    first: usize,
    factors: [i16; 2],
    block: &mut [i16],
    zigzag: &[u8; 16],
) -> usize {
    let mut at = first;
    let mut p = &probabilities[first][usize::from(context)];
    if !bits.read(p[0]) {
        return 0;
    }
    loop {
        // Zeros. What follows one cannot be the end of the block.
        while !bits.read(p[1]) {
            at += 1;
            if at == 16 {
                return 16;
            }
            p = &probabilities[at][0];
        }
        let size;
        let next = &probabilities[at + 1];
        if !bits.read(p[2]) {
            size = 1;
            p = &next[1];
        } else {
            size = read_large(bits, p);
            p = &next[2];
        }
        let value = if bits.flag() { -size } else { size };
        let factor = factors[usize::from(at > 0)];
        // The RFC has 16 bits for the product (14.1).
        block[usize::from(zigzag[at])] = value.wrapping_mul(factor);
        at += 1;
        if at == 16 || !bits.read(p[0]) {
            return at;
        }
    }
}

/// The size of a coefficient above 1: the rest of the tree of section 13.2.
#[inline(always)]
fn read_large(bits: &mut BoolDecoder, p: &[u8; 11]) -> i16 {
    let mut extra = |probabilities: &[u8]| {
        probabilities.iter().fold(0, |value, &probability| value << 1 | i16::from(bits.read(probability)))
    };
    let mut choose = |probability: u8| extra(&[probability]) == 1;
    if !choose(p[3]) {
        if !choose(p[4]) {
            return 2;
        }
        return 3 + i16::from(choose(p[5]));
    }
    if !choose(p[6]) {
        if !choose(p[7]) {
            return 5 + extra(&[159]);
        }
        return 7 + extra(&[165, 145]);
    }
    if !choose(p[8]) {
        if !choose(p[9]) {
            return 11 + extra(&EXTRA_3);
        }
        return 19 + extra(&EXTRA_4);
    }
    if !choose(p[10]) {
        return 35 + extra(&EXTRA_5);
    }
    67 + extra(&EXTRA_6)
}
