//! What a coding block consists of once it is decided.

use super::plane::Mv;

/// No picture in this list.
pub(super) const NO_PICTURE: i8 = -1;

/// Where a prediction block comes from: a picture in each list, or
/// [`NO_PICTURE`], and a vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Motion {
    pub(super) pictures: [i8; 2],
    pub(super) vectors: [Mv; 2],
}

impl Motion {
    /// That of an intra block.
    pub(super) const NONE: Motion = Motion { pictures: [NO_PICTURE; 2], vectors: [Mv::ZERO; 2] };

    pub(super) fn is_double(&self) -> bool {
        self.pictures[0] >= 0 && self.pictures[1] >= 0
    }
}

/// How a coding block is cut into prediction blocks (`PartMode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum Parts {
    #[default]
    Whole,
    /// Two above one another, and two side by side.
    Rows,
    Columns,
    /// The same with one part of a quarter of the block, on the side that the
    /// name says.
    Upper,
    Lower,
    Left,
    Right,
    /// Four, which only the smallest intra blocks have.
    Quarters,
}

/// A rectangle of luma samples: column and row, width and height.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) struct Area {
    pub(super) x: usize,
    pub(super) y: usize,
    pub(super) width: usize,
    pub(super) height: usize,
}

impl Parts {
    /// The prediction blocks of an inter block at a place, and how many they
    /// are.
    pub(super) fn areas(self, x: usize, y: usize, size: usize) -> ([Area; 2], usize) {
        let whole = Area { x, y, width: size, height: size };
        let rows = |upper: usize| {
            let first = Area { height: upper, ..whole };
            ([first, Area { y: y + upper, height: size - upper, ..whole }], 2)
        };
        let columns = |left: usize| {
            let first = Area { width: left, ..whole };
            ([first, Area { x: x + left, width: size - left, ..whole }], 2)
        };
        match self {
            Parts::Whole | Parts::Quarters => ([whole; 2], 1),
            Parts::Rows => rows(size / 2),
            Parts::Upper => rows(size / 4),
            Parts::Lower => rows(size - size / 4),
            Parts::Columns => columns(size / 2),
            Parts::Left => columns(size / 4),
            Parts::Right => columns(size - size / 4),
        }
    }
}

/// How the motion of a prediction block is coded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Coded {
    /// It is that of a neighbour, by its number in the list of candidates.
    Merged(u8),
    /// It is given in full. For each list: which of the two guesses the vector
    /// is counted from, and the difference.
    Given { guesses: [u8; 2], differences: [Mv; 2] },
}

/// A prediction block of an inter block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Part {
    pub(super) motion: Motion,
    pub(super) coded: Coded,
}

impl Part {
    pub(super) const NONE: Part = Part { motion: Motion::NONE, coded: Coded::Merged(0) };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum Type {
    /// Merged, and nothing else.
    Skip,
    Inter,
    #[default]
    Intra,
}

/// Which transform blocks have levels. A block of 64 samples, or one that is
/// `split`, has four of each component, the others one. Chroma has a single
/// one too when those of luma have 4 samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) struct Residue {
    pub(super) split: bool,
    /// Bits, the first block lowest, for luma, Cb and Cr.
    pub(super) used: [u8; 3],
}

impl Residue {
    pub(super) fn is_empty(&self) -> bool {
        self.used == [0; 3]
    }
}

/// A coding block.
#[derive(Debug, Clone, Copy)]
pub(super) struct Block {
    /// Its place in the coding tree block, in luma samples.
    pub(super) x: u8,
    pub(super) y: u8,
    pub(super) log2_size: u8,
    pub(super) kind: Type,
    pub(super) cut: Parts,
    pub(super) parts: [Part; 2],
    /// The modes of an intra block: of luma, one or for each quarter, and
    /// `intra_chroma_pred_mode` with what it stands for.
    pub(super) luma_modes: [u8; 4],
    pub(super) chroma_choice: u8,
    pub(super) chroma_mode: u8,
    pub(super) residue: Residue,
    /// Whether it has raw samples instead of modes and levels (`pcm_flag`). They
    /// take the place of the levels.
    pub(super) raw: bool,
    /// The luma quantizer it would like to have.
    pub(super) qp: u8,
}

impl Block {
    pub(super) fn new(x: usize, y: usize, log2_size: u32, qp: u8) -> Self {
        Block {
            x: x as u8,
            y: y as u8,
            log2_size: log2_size as u8,
            kind: Type::Intra,
            cut: Parts::Whole,
            parts: [Part::NONE; 2],
            luma_modes: [0; 4],
            chroma_choice: 4,
            chroma_mode: 0,
            residue: Residue::default(),
            raw: false,
            qp,
        }
    }

    pub(super) fn size(&self) -> usize {
        1 << self.log2_size
    }

    pub(super) fn place(&self) -> (usize, usize) {
        (self.x.into(), self.y.into())
    }
}

/// The levels of a coding tree block. Those of each transform block lie
/// together, row by row, and the blocks follow one another in the order they
/// are coded.
#[derive(Debug, Clone)]
pub(super) struct Levels {
    pub(super) luma: Box<[i16; 64 * 64]>,
    pub(super) chroma: [Box<[i16; 32 * 32]>; 2],
}

impl Default for Levels {
    fn default() -> Self {
        let chroma = Box::new([0; 32 * 32]);
        Levels { luma: Box::new([0; 64 * 64]), chroma: [chroma.clone(), chroma] }
    }
}

/// How many levels come before the luma block at this place in the coding tree
/// block, spec 6.5.2. For chroma it is a quarter of that.
#[inline(always)]
pub(super) fn level_offset(x: usize, y: usize) -> usize {
    order(x / 4, y / 4) * 16
}

/// The number of a block of 4x4 samples in the order of coding, by column and
/// row: their bits in turn.
#[inline(always)]
pub(super) fn order(x: usize, y: usize) -> usize {
    const SPREAD: [u8; 16] = [0, 1, 4, 5, 16, 17, 20, 21, 64, 65, 68, 69, 80, 81, 84, 85];
    usize::from(SPREAD[x & 15]) + 2 * usize::from(SPREAD[y & 15])
}

impl Levels {
    /// The levels of a transform block that starts at this place of luma, of
    /// component `component`, `1 << log2_size` wide in that component.
    #[inline(always)]
    pub(super) fn of(&self, component: usize, (x, y): (usize, usize), log2_size: u32) -> &[i16] {
        let (start, count) = (level_offset(x, y), 1 << (2 * log2_size));
        match component {
            0 => &self.luma[start..][..count],
            _ => &self.chroma[component - 1][start / 4..][..count],
        }
    }

    #[inline(always)]
    pub(super) fn of_mut(&mut self, component: usize, (x, y): (usize, usize), log2_size: u32) -> &mut [i16] {
        let (start, count) = (level_offset(x, y), 1 << (2 * log2_size));
        match component {
            0 => &mut self.luma[start..][..count],
            _ => &mut self.chroma[component - 1][start / 4..][..count],
        }
    }

    /// Takes over the levels of those transform blocks that have any.
    pub(super) fn copy_block(&mut self, from: &Levels, block: &Block) {
        let Residue { split, used } = block.residue;
        let log2_size = u32::from(block.log2_size) - u32::from(split);
        let size = 1 << log2_size;
        for (component, used) in used.into_iter().enumerate() {
            // Chroma of the smallest blocks is not split.
            let log2_size = if component == 0 { log2_size } else { (log2_size - 1).max(2) };
            for i in (0..4).filter(|i| used >> i & 1 != 0) {
                let place = (usize::from(block.x) + i % 2 * size, usize::from(block.y) + i / 2 * size);
                self.of_mut(component, place, log2_size).copy_from_slice(from.of(component, place, log2_size));
            }
        }
    }
}
