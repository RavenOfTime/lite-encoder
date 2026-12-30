//! What becomes of a row of coding tree blocks: its samples before the
//! filters, and what deblocking has to know.

use super::block::{Block, Type};
use super::grid::{Cell, Grid};
use super::plane::Picture;

/// A row of coding tree blocks.
#[derive(Debug, Clone)]
pub(super) struct Strip {
    pub(super) picture: Picture,
    /// How strongly to filter each edge of 4 samples, 0 for not at all: between
    /// columns `8 * x - 1` and `8 * x` for the rows from `4 * y` on, and
    /// between rows `8 * y - 1` and `8 * y` for the columns from `4 * x` on.
    pub(super) upright: Vec<u8>,
    pub(super) level: Vec<u8>,
    /// The quantizer of each 8x8 block.
    pub(super) quantizers: Vec<u8>,
}

impl Strip {
    /// `width` is that of the picture, a multiple of 8, and `side` that of a
    /// coding tree block.
    pub(super) fn new(width: usize, side: usize) -> Self {
        Strip {
            picture: Picture::new(width.next_multiple_of(side), side, 0),
            upright: vec![0; width / 8 * (side / 4)],
            level: vec![0; width / 4 * (side / 8)],
            quantizers: vec![0; width / 8 * (side / 8)],
        }
    }

    /// Notes the edges of a coding tree block that begins at luma column
    /// `left`. `identities` says for each list and place in it which picture
    /// that is: two places can have the same one.
    pub(super) fn note(&mut self, left: usize, blocks: &[Block], grid: &Grid, first_row: bool, identities: &[[u8; 16]; 2]) {
        let columns = self.quantizers.len() / (self.picture.luma.height / 8);
        for block in blocks {
            let (x, y) = (usize::from(block.x) / 4, usize::from(block.y) / 4);
            let count = block.size() / 4;
            // The edges of the block, and those of transform and prediction
            // blocks inside, where they lie between blocks of 8x8 samples.
            let mut upright = [0u8; 16];
            let mut level = [0u8; 16];
            for lines in [&mut upright, &mut level] {
                lines[..count].fill(NOTHING);
                lines[0] = TRANSFORM;
                if block.residue.split && (block.kind == Type::Intra || !block.residue.is_empty()) {
                    lines[count / 2] = TRANSFORM;
                }
            }
            if block.kind != Type::Intra {
                let (areas, parts) = block.cut.areas(0, 0, count);
                for area in &areas[..parts] {
                    upright[area.x] = upright[area.x].max(PREDICTION);
                    level[area.y] = level[area.y].max(PREDICTION);
                }
            }
            for row in (0..count).step_by(2) {
                let at = (y + row) / 2 * columns + (left / 4 + x) / 2;
                self.quantizers[at..][..count / 2].fill(grid.cell(x as i32, y as i32).qp);
            }
            for i in (0..count).step_by(2) {
                for along in 0..count {
                    let (to_x, to_y) = (x + i, y + along);
                    self.upright[to_y * columns + (left / 4 + to_x) / 2] = match left + to_x {
                        0 => 0,
                        _ => strength(upright[i], grid, (to_x, to_y), (1, 0), identities),
                    };
                    let (to_x, to_y) = (x + along, y + i);
                    self.level[to_y / 2 * columns * 2 + left / 4 + to_x] = match to_y {
                        0 if first_row => 0,
                        _ => strength(level[i], grid, (to_x, to_y), (0, 1), identities),
                    };
                }
            }
        }
    }
}

/// What kind of edge it is: one of transform blocks, which are never larger
/// than prediction blocks around levels, or only one of prediction blocks.
const NOTHING: u8 = 0;
const PREDICTION: u8 = 1;
const TRANSFORM: u8 = 2;

/// `bS` of an edge before a cell, spec 8.7.2.4.
#[inline]
fn strength(edge: u8, grid: &Grid, (x, y): (usize, usize), back: (i32, i32), identities: &[[u8; 16]; 2]) -> u8 {
    if edge == NOTHING {
        return 0;
    }
    let here = grid.cell(x as i32, y as i32);
    let before = grid.cell(x as i32 - back.0, y as i32 - back.1);
    if here.kind == Type::Intra || before.kind == Type::Intra {
        return 2;
    }
    if edge == TRANSFORM && (here.has_levels || before.has_levels) {
        return 1;
    }
    u8::from(moves_differently(here, before, identities))
}

/// Whether two blocks come from different pictures, or from places a sample or
/// more apart.
fn moves_differently(a: &Cell, b: &Cell, identities: &[[u8; 16]; 2]) -> bool {
    if a.motion == b.motion {
        return false;
    }
    let sources = |cell: &Cell| {
        [0, 1].map(|list| {
            let place = cell.motion.pictures[list];
            let picture = if place < 0 { u8::MAX } else { identities[list][place as usize & 15] };
            (picture, cell.motion.vectors[list])
        })
    };
    let far = |a: super::plane::Mv, b: super::plane::Mv| {
        (i32::from(a.x) - i32::from(b.x)).abs() >= 4 || (i32::from(a.y) - i32::from(b.y)).abs() >= 4
    };
    let ([a0, a1], [b0, b1]) = (sources(a), sources(b));
    let same = |a: (u8, _), b: (u8, _)| a.0 == b.0;
    let apart = |a: (u8, _), b: (u8, _)| a.0 != u8::MAX && far(a.1, b.1);
    let straight = same(a0, b0) && same(a1, b1);
    let crossed = same(a0, b1) && same(a1, b0);
    match (straight, crossed) {
        (false, false) => true,
        (true, false) => apart(a0, b0) || apart(a1, b1),
        (false, true) => apart(a0, b1) || apart(a1, b0),
        // Both come from the same picture twice, in any order.
        (true, true) => (apart(a0, b0) || apart(a1, b1)) && (apart(a0, b1) || apart(a1, b0)),
    }
}
