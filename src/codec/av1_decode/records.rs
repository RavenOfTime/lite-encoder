//! What the symbols of a tile say about its samples, in the order they were
//! read. Parsing writes it and reconstruction ([`super::reconstruct`]) reads
//! it.
//!
//! Both are apart because the next frame starts with the CDFs this one ends
//! with. Parsing is about a fifth of the work at low bit rates and more than a
//! quarter at high ones. If a frame had to be reconstructed as well before the
//! next one could start, hardly two frames could be decoded at a time.
//!
//! Only parsing can find an error, so once a frame is parsed, its samples are
//! sure to follow.

use super::scan::Step;
use super::tile::Block;
use super::warp::Warp;

/// One transform block.
#[derive(Debug, Clone, Copy)]
pub struct Transform {
    /// The place in the plane in 4x4 blocks.
    pub x4: u16,
    pub y4: u16,
    /// Coefficients that are not 0.
    pub count: u16,
    pub plane: u8,
    pub tx: u8,
    /// `PlaneTxType`.
    pub tx_type: u8,
    /// Rows and columns with coefficients, or a few more.
    pub rows: u8,
    pub cols: u8,
    /// Only the very first coefficient isn't 0.
    pub only_dc: bool,
    /// Which samples next to the block an intra prediction can use.
    pub have_above_right: bool,
    pub have_below_left: bool,
}

/// The colours of a block with a palette, and where its colour maps are.
#[derive(Debug, Clone, Copy, Default)]
pub struct Palette {
    /// `palette_colors_y`, `_u` and `_v`.
    pub colors: [[u16; 8]; 3],
    /// For luma and chroma: the start in [`Records::color_maps`] and the
    /// samples in a row.
    pub maps: [(usize, usize); 2],
}

/// A coefficient that isn't 0. While its transform block is parsed, that is the
/// level up to 15 with the place in the block and the one in the levels, and
/// then the value with its place.
#[derive(Debug, Clone, Copy, Default)]
pub struct Coefficient(i32);

/// Bits of the place in a block: none has more than 1024 coefficients.
const PLACE_BITS: u32 = 10;

impl Coefficient {
    #[inline(always)]
    pub fn found(level: u32, step: Step) -> Coefficient {
        let place = u32::from(step.pos) | u32::from(step.level_at) << 16;
        Coefficient((place | level << PLACE_BITS) as i32)
    }

    #[inline(always)]
    pub fn level(self) -> u32 {
        self.0 as u32 >> PLACE_BITS & 15
    }

    #[inline(always)]
    pub fn level_at(self) -> usize {
        self.0 as usize >> 16
    }

    /// A value has 20 bits at most (7.12.3).
    #[inline(always)]
    pub fn new(pos: usize, value: i32) -> Coefficient {
        Coefficient(value << PLACE_BITS | pos as i32)
    }

    #[inline(always)]
    pub fn pos(self) -> usize {
        self.0 as usize & ((1 << PLACE_BITS) - 1)
    }

    #[inline(always)]
    fn value(self) -> i32 {
        self.0 >> PLACE_BITS
    }
}

/// Places in all the lists of [`Records`].
#[derive(Debug, Clone, Copy, Default)]
pub struct Place {
    pub block: usize,
    pub transform: usize,
    pub coefficient: usize,
}

/// See [the module](self). The buffers are used for one tile after the other.
#[derive(Default)]
pub struct Records {
    pub blocks: Vec<Block>,
    /// All transform blocks of intra blocks, and those of other blocks that
    /// have coefficients.
    pub transforms: Vec<Transform>,
    coefficients: Vec<Coefficient>,
    pub warps: Vec<Warp>,
    pub palettes: Vec<Palette>,
    pub color_maps: Vec<u8>,
    /// Where each row of superblocks starts.
    pub rows: Vec<Place>,
}

impl Records {
    pub fn clear(&mut self) {
        self.blocks.clear();
        self.transforms.clear();
        self.coefficients.clear();
        self.warps.clear();
        self.palettes.clear();
        self.color_maps.clear();
        self.rows.clear();
    }

    /// Starts a row of superblocks.
    pub fn start_row(&mut self) {
        self.rows.push(Place {
            block: self.blocks.len(),
            transform: self.transforms.len(),
            coefficient: self.coefficients.len(),
        });
    }

    /// Adds the coefficients of a transform block.
    pub fn add_coefficients(&mut self, coefficients: &[Coefficient]) {
        self.coefficients.extend_from_slice(coefficients);
    }

    /// How many coefficients there are.
    pub fn coefficient_count(&self) -> usize {
        self.coefficients.len()
    }

    /// Puts `count` coefficients from `first` on into their places. Gives the
    /// sum of their magnitudes.
    #[inline]
    pub fn load_coefficients(&self, first: usize, count: usize, out: &mut [i32; 1024]) -> u32 {
        let mut sum = 0;
        for &coefficient in &self.coefficients[first..first + count] {
            let value = coefficient.value();
            out[coefficient.pos()] = value;
            sum += value.unsigned_abs();
        }
        sum
    }
}
