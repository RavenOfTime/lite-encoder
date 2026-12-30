//! What is known about the blocks around: of the coding tree block that is
//! being decided, and of those beside it.

use super::block::{order, Block, Motion, Parts, Type};
use crate::codec::h265::decoder::intra::Available;

/// Intra modes with a name, spec table 8-1.
pub(super) const PLANAR: u8 = 0;
pub(super) const DC: u8 = 1;
pub(super) const ACROSS: u8 = 10;
pub(super) const DOWN: u8 = 26;

/// What there is to know about 4x4 luma samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Cell {
    pub(super) motion: Motion,
    /// Whether it is inside the picture and coded already.
    pub(super) there: bool,
    pub(super) kind: Type,
    /// How often the coding tree block was split to get to its block.
    pub(super) depth: u8,
    /// Luma mode of an intra block.
    pub(super) mode: u8,
    pub(super) qp: u8,
    /// Whether its luma transform block has levels.
    pub(super) has_levels: bool,
}

impl Cell {
    pub(super) const OUTSIDE: Cell = Cell {
        motion: Motion::NONE,
        there: false,
        kind: Type::Intra,
        depth: 0,
        mode: DC,
        qp: 0,
        has_levels: false,
    };
}

/// Cells of a coding tree block from left to right.
pub(super) const ACROSS_TREE: usize = 16;
/// The same with one more on either side.
const STRIDE: usize = ACROSS_TREE + 2;

/// The lowest line of a coding tree block, which the row below looks at. The
/// samples are those from before the filters.
#[derive(Debug, Clone)]
pub(super) struct Edge {
    pub(super) luma: [u8; 64],
    pub(super) chroma: [[u8; 32]; 2],
    pub(super) cells: [Cell; ACROSS_TREE],
}

/// The cells of a coding tree block, with a column to the left, a row above,
/// and one more cell at the end of that.
#[derive(Debug, Clone)]
pub(super) struct Grid {
    cells: Box<[Cell; STRIDE * (ACROSS_TREE + 1)]>,
    /// How many columns and rows of cells there are in the picture from the
    /// coding tree block's first one on, which may be more than it has.
    pub(super) columns: usize,
    pub(super) rows: usize,
    /// How many cells it is wide.
    side: usize,
}

impl Default for Grid {
    fn default() -> Self {
        Grid { cells: Box::new([Cell::OUTSIDE; STRIDE * (ACROSS_TREE + 1)]), columns: 0, rows: 0, side: 16 }
    }
}

impl Grid {
    /// The cell at this column and row, which may be -1, and 16 for a column of
    /// row -1.
    #[inline(always)]
    pub(super) fn cell(&self, x: i32, y: i32) -> &Cell {
        &self.cells[(y + 1) as usize * STRIDE + (x + 1) as usize]
    }

    #[inline(always)]
    pub(super) fn cell_mut(&mut self, x: i32, y: i32) -> &mut Cell {
        &mut self.cells[(y + 1) as usize * STRIDE + (x + 1) as usize]
    }

    /// Goes on to a coding tree block `side` cells wide. `columns` and `rows`
    /// are counted from there to the ends of the picture. `above` are the
    /// lowest lines of the blocks above and to the right of that. The block
    /// before, if this is not the `first` in its row, becomes the one to the
    /// left.
    pub(super) fn go_on(&mut self, side: usize, first: bool, columns: usize, rows: usize, above: [Option<&Edge>; 2]) {
        (self.columns, self.rows, self.side) = (columns, rows, side);
        // The corner comes from the row above.
        for y in (if first { -1 } else { 0 })..side as i32 {
            *self.cell_mut(-1, y) = if first { Cell::OUTSIDE } else { *self.cell(side as i32 - 1, y) };
        }
        if !first {
            *self.cell_mut(-1, -1) = *self.cell(side as i32 - 1, -1);
        }
        let start = 1;
        for (cell, from) in self.cells[start..][..side].iter_mut().zip(above[0].map_or(&[Cell::OUTSIDE; 16], |e| &e.cells)) {
            *cell = *from;
        }
        *self.cell_mut(side as i32, -1) = above[1].map_or(Cell::OUTSIDE, |edge| edge.cells[0]);
    }

    /// The lowest cells, for the row below.
    pub(super) fn bottom(&self) -> [Cell; ACROSS_TREE] {
        let y = self.side.min(self.rows) as i32 - 1;
        std::array::from_fn(|x| if x < self.side.min(self.columns) { *self.cell(x as i32, y) } else { Cell::OUTSIDE })
    }

    /// The cell at a place next to a block that starts at cell `from`, if that
    /// is coded before it, spec 6.4.1.
    #[inline(always)]
    pub(super) fn before(&self, from: (usize, usize), x: i32, y: i32) -> Option<&Cell> {
        if y >= 0 {
            if y >= self.side.min(self.rows) as i32 || x >= self.side as i32 {
                return None;
            }
            if x >= 0 && (x >= self.columns as i32 || order(x as usize, y as usize) >= order(from.0, from.1)) {
                return None;
            }
        }
        let cell = self.cell(x, y);
        cell.there.then_some(cell)
    }

    /// Which samples around a square block of `count` cells each way may be
    /// predicted from.
    pub(super) fn available(&self, (x, y): (usize, usize), count: usize) -> Available {
        let beside = |there: bool, length: usize| if there { u32::MAX >> (32 - length) } else { 0 };
        let (right, below) = (x as i32 + count as i32, y as i32 + count as i32);
        // A square of the same size, next in the row or column, is coded
        // before this one either as a whole or not at all, but for what is
        // outside the picture.
        let mut left = beside(self.cell(x as i32 - 1, y as i32).there, count);
        if left != 0 && self.before((x, y), x as i32 - 1, below).is_some() {
            left |= beside(true, (self.rows - below as usize).min(count)) << count;
        }
        let mut above = beside(self.cell(x as i32, y as i32 - 1).there, count);
        if above != 0 && right < self.columns as i32 && self.before((x, y), right, y as i32 - 1).is_some() {
            above |= beside(true, (self.columns - right as usize).min(count)) << count;
        }
        let corner = self.cell(x as i32 - 1, y as i32 - 1).there;
        Available { left, above, corner }
    }

    /// How many of the blocks to the left and above are split more often than
    /// `depth` times, and how many are skipped.
    pub(super) fn around(&self, x: usize, y: usize, depth: u8) -> (usize, usize) {
        let (x, y) = (x as i32, y as i32);
        let both = [self.cell(x - 1, y), self.cell(x, y - 1)];
        let count = |of: &dyn Fn(&Cell) -> bool| both.iter().filter(|cell| cell.there && of(cell)).count();
        (count(&|cell| cell.depth > depth), count(&|cell| cell.kind == Type::Skip))
    }

    /// `candModeList`, spec 8.4.2: the three most likely luma modes of a block.
    pub(super) fn likely_modes(&self, x: usize, y: usize) -> [u8; 3] {
        let mode = |cell: &Cell| if cell.there && cell.kind == Type::Intra { cell.mode } else { DC };
        let left = mode(self.cell(x as i32 - 1, y as i32));
        // The row of coding tree blocks above does not count, so that nobody
        // has to keep its modes.
        let above = if y == 0 { DC } else { mode(self.cell(x as i32, y as i32 - 1)) };
        match (left, above) {
            _ if left == above && left < 2 => [PLANAR, DC, DOWN],
            // The directions on either side, going round at the ends.
            _ if left == above => [left, 2 + (left + 29) % 32, 2 + (left - 1) % 32],
            (PLANAR, DC) | (DC, PLANAR) => [left, above, DOWN],
            (PLANAR, _) | (_, PLANAR) => [left, above, DC],
            _ => [left, above, PLANAR],
        }
    }

    /// Enters a block that is decided. `qp` is the quantizer that a decoder
    /// takes it to have.
    pub(super) fn enter(&mut self, block: &Block, depth: u8, qp: u8) {
        let (x, y) = (usize::from(block.x) / 4, usize::from(block.y) / 4);
        let count = block.size() / 4;
        let mut cell = Cell {
            motion: Motion::NONE,
            there: true,
            kind: block.kind,
            depth,
            mode: block.luma_modes[0],
            qp,
            has_levels: false,
        };
        if block.kind == Type::Intra || block.cut == Parts::Whole {
            cell.motion = if block.kind == Type::Intra { Motion::NONE } else { block.parts[0].motion };
            self.fill(cell, x, y, count, count);
        } else {
            let (areas, parts) = block.cut.areas(x, y, count);
            for (area, part) in areas[..parts].iter().zip(&block.parts) {
                cell.motion = part.motion;
                self.fill(cell, area.x, area.y, area.width, area.height);
            }
        }
        if block.cut == Parts::Quarters {
            for (i, &mode) in block.luma_modes.iter().enumerate() {
                self.cell_mut((x + i % 2) as i32, (y + i / 2) as i32).mode = mode;
            }
        }
        let used = block.residue.used[0];
        if used != 0 {
            let (parts, size) = if block.residue.split { (4, count / 2) } else { (1, count) };
            for i in (0..parts).filter(|i| used >> i & 1 != 0) {
                for row in 0..size {
                    for column in 0..size {
                        let (x, y) = (x + i % 2 * size + column, y + i / 2 * size + row);
                        self.cell_mut(x as i32, y as i32).has_levels = true;
                    }
                }
            }
        }
    }

    pub(super) fn fill(&mut self, cell: Cell, x: usize, y: usize, width: usize, height: usize) {
        for row in self.cells.as_chunks_mut::<STRIDE>().0.iter_mut().skip(y + 1).take(height) {
            row[x + 1..][..width].fill(cell);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the closed forms say, against the order of coding cell by cell.
    #[test]
    fn neighbours_are_there_if_they_were_coded_before() {
        for (side, columns, rows) in [(16, 40, 40), (16, 16, 16), (8, 11, 9), (16, 10, 6), (8, 8, 2)] {
            let mut grid = Grid::default();
            let there = Cell { there: true, ..Cell::OUTSIDE };
            let edge = Edge { luma: [0; 64], chroma: [[0; 32]; 2], cells: [there; 16] };
            let above = [Some(&edge), (columns > side).then_some(&edge)];
            grid.fill(there, 0, 0, side, side);
            grid.go_on(side, false, columns, rows, above);
            *grid.cell_mut(-1, -1) = there;
            for count in [1, 2, 4, 8, 16] {
                for i in 0..(side / count) * (side / count) {
                    let (x, y) = (i % (side / count) * count, i / (side / count) * count);
                    if x + count > columns || y + count > rows {
                        continue;
                    }
                    let is_there = |to_x: i32, to_y: i32| {
                        let (side, columns, rows) = (side as i32, columns as i32, rows as i32);
                        let inside = to_x < columns && to_y < rows;
                        inside
                            && match (to_x, to_y) {
                                (_, ..0) => true,
                                (..0, _) => to_y < side,
                                _ if to_x >= side || to_y >= side => false,
                                _ => order(to_x as usize, to_y as usize) < order(x, y),
                            }
                    };
                    let bits = |of: &dyn Fn(i32) -> bool| (0..2 * count as i32).fold(0u32, |all, i| all | u32::from(of(i)) << i);
                    let (left, top) = (x as i32 - 1, y as i32 - 1);
                    let expected = Available {
                        left: bits(&|i| is_there(left, y as i32 + i)),
                        above: bits(&|i| is_there(x as i32 + i, top)),
                        corner: true,
                    };
                    assert_eq!(grid.available((x, y), count), expected, "{side} {columns} {rows}: {count} at {x}, {y}");
                }
            }
        }
    }

    #[test]
    fn likely_modes_are_those_of_the_neighbours() {
        let mut grid = Grid::default();
        let list = |grid: &mut Grid, left: u8, above: u8| {
            let cell = Cell { there: true, ..Cell::OUTSIDE };
            grid.fill(Cell { mode: left, ..cell }, 3, 4, 1, 1);
            grid.fill(Cell { mode: above, ..cell }, 4, 3, 1, 1);
            grid.likely_modes(4, 4)
        };
        // As the decoder has it.
        assert_eq!(list(&mut grid, 0, 0), [0, 1, 26]);
        assert_eq!(list(&mut grid, 1, 1), [0, 1, 26]);
        assert_eq!(list(&mut grid, 2, 2), [2, 33, 3]);
        assert_eq!(list(&mut grid, 34, 34), [34, 33, 3]);
        assert_eq!(list(&mut grid, 20, 20), [20, 19, 21]);
        assert_eq!(list(&mut grid, 20, 5), [20, 5, 0]);
        assert_eq!(list(&mut grid, 0, 20), [0, 20, 1]);
        assert_eq!(list(&mut grid, 1, 0), [1, 0, 26]);
        assert_eq!(list(&mut grid, 1, 9), [1, 9, 0]);
        // The row above is taken for DC where another row of trees is there.
        grid.fill(Cell { there: true, mode: 9, ..Cell::OUTSIDE }, 4, 0, 1, 1);
        assert_eq!(grid.likely_modes(5, 0), [9, 1, 0]);
    }
}
