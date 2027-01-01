//! How the planes of a picture are cut into blocks, and the orders these come in
//! (section 2).
//!
//! Lines count from below, as in the specification: line 0 is the lowest one.
//! Only [`FrameWriter`](super::picture::FrameWriter) turns pictures over.

use super::header::Info;
use super::tables::{BLOCK_ORDER, MACROBLOCK_ORDER};

/// The size of a plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlaneSize {
    /// In blocks.
    pub columns: usize,
    pub rows: usize,
}

impl PlaneSize {
    /// In samples.
    pub fn width(self) -> usize {
        8 * self.columns
    }

    pub fn height(self) -> usize {
        8 * self.rows
    }

    pub fn superblock_rows(self) -> usize {
        self.rows.div_ceil(4)
    }

    pub fn superblock_columns(self) -> usize {
        self.columns.div_ceil(4)
    }
}

/// Where a block is in its plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Place {
    pub x: u16,
    pub y: u16,
}

/// All about the arrangement of blocks that depends only on the size.
#[derive(Debug, PartialEq, Eq)]
pub struct Layout {
    pub planes: [PlaneSize; 3],
    /// The macroblocks in a row, and the rows.
    pub columns: usize,
    pub rows: usize,
    pub chroma_shifts: (u32, u32),
    /// The blocks of each plane in coded order.
    pub order: [Vec<Place>; 3],
    /// Where each superblock starts in it, and at last where the last one ends.
    pub superblocks: [Vec<u32>; 3],
    /// The macroblocks in coded order.
    pub macroblocks: Vec<Place>,
}

impl Layout {
    pub fn new(info: &Info) -> Layout {
        let (across, down) = info.chroma_shifts;
        let luma = PlaneSize { columns: 2 * info.columns, rows: 2 * info.rows };
        let chroma = PlaneSize { columns: luma.columns >> across, rows: luma.rows >> down };
        let planes = [luma, chroma, chroma];
        let mut order = planes.map(|size| Vec::with_capacity(size.columns * size.rows));
        let mut superblocks = [const { Vec::new() }; 3];
        for (plane, size) in planes.into_iter().enumerate() {
            for (row, column) in grid(size.superblock_rows(), size.superblock_columns()) {
                superblocks[plane].push(order[plane].len() as u32);
                order[plane].extend(places(&BLOCK_ORDER, (4 * column, 4 * row), (size.columns, size.rows)));
            }
            superblocks[plane].push(order[plane].len() as u32);
        }
        let size = (info.columns, info.rows);
        let macroblocks = grid(size.1.div_ceil(2), size.0.div_ceil(2))
            .flat_map(|(row, column)| places(&MACROBLOCK_ORDER, (2 * column, 2 * row), size))
            .collect();
        Layout { planes, columns: size.0, rows: size.1, chroma_shifts: (across, down), order, superblocks, macroblocks }
    }

    /// The superblocks of all planes.
    pub fn superblock_count(&self) -> usize {
        self.superblocks.iter().map(|starts| starts.len() - 1).sum()
    }
}

/// Row by row the places in a grid.
fn grid(rows: usize, columns: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..rows).flat_map(move |row| (0..columns).map(move |column| (row, column)))
}

/// The places of a square from `(left, below)` on in the given order, without
/// those that are outside.
fn places(
    order: &'static [(u8, u8)],
    (left, below): (usize, usize),
    (columns, rows): (usize, usize),
) -> impl Iterator<Item = Place> {
    let all = order.iter().map(move |&(x, y)| (left + usize::from(x), below + usize::from(y)));
    let inside = all.filter(move |&(x, y)| x < columns && y < rows);
    inside.map(|(x, y)| Place { x: x as u16, y: y as u16 })
}

/// Something for every block of a plane, with a frame of one block around it, so
/// that all blocks have neighbours.
#[derive(Clone, Debug, Default)]
pub struct Blocks<T> {
    pub values: Vec<T>,
    /// From a block to the one above it.
    pub stride: usize,
}

impl<T: Copy> Blocks<T> {
    /// Sets the size, all blocks to `inside` and the frame to `outside`.
    pub fn reset(&mut self, size: PlaneSize, inside: T, outside: T) {
        self.stride = size.columns + 2;
        self.values.clear();
        self.values.resize(self.stride * (size.rows + 2), outside);
        for row in 0..size.rows {
            let start = self.at(0, row);
            self.values[start..start + size.columns].fill(inside);
        }
    }

    /// Sets the size only. What the blocks have is what they had, or anything.
    pub fn resize(&mut self, size: PlaneSize)
    where
        T: Default,
    {
        self.stride = size.columns + 2;
        self.values.resize(self.stride * (size.rows + 2), T::default());
    }

    #[inline(always)]
    pub fn at(&self, x: usize, y: usize) -> usize {
        (y + 1) * self.stride + x + 1
    }

    #[inline(always)]
    pub fn at_place(&self, place: Place) -> usize {
        self.at(place.x.into(), place.y.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout(columns: usize, rows: usize, chroma_shifts: (u32, u32)) -> Layout {
        let mut info = super::super::header::tests::info();
        (info.columns, info.rows, info.chroma_shifts) = (columns, rows, chroma_shifts);
        Layout::new(&info)
    }

    /// The example of 240 by 48 samples in sections 2.3 and 2.4.
    #[test]
    fn blocks_have_the_numbers_of_the_example() {
        let layout = layout(15, 3, (1, 1));
        let number = |x: u16, y: u16| {
            layout.order[0].iter().position(|&place| place == Place { x, y }).expect("a block")
        };
        assert_eq!([0, 1, 2, 3, 28, 29].map(|x| number(x, 0)), [0, 1, 14, 15, 112, 113]);
        assert_eq!([0, 1, 2, 3, 28, 29].map(|x| number(x, 3)), [5, 6, 9, 10, 117, 118]);
        assert_eq!([0, 1, 2, 3, 28, 29].map(|x| number(x, 4)), [120, 121, 126, 127, 176, 177]);
        assert_eq!([0, 1, 2, 3, 28, 29].map(|x| number(x, 5)), [123, 122, 125, 124, 179, 178]);
        assert_eq!(layout.superblocks[0].len(), 17);
        assert_eq!(layout.superblock_count(), 16 + 2 * 4);
        let number = |x: u16, y: u16| {
            layout.macroblocks.iter().position(|&place| place == Place { x, y }).expect("a macroblock")
        };
        assert_eq!([0, 1, 2, 3, 12, 13, 14].map(|x| number(x, 0)), [0, 3, 4, 7, 24, 27, 28]);
        assert_eq!([0, 1, 2, 3, 12, 13, 14].map(|x| number(x, 1)), [1, 2, 5, 6, 25, 26, 29]);
        assert_eq!([0, 1, 2, 3, 12, 13, 14].map(|x| number(x, 2)), [30, 31, 32, 33, 42, 43, 44]);
    }

    #[test]
    fn planes_have_the_sizes_of_tables_6_5_and_6_6() {
        for (shifts, blocks, superblocks) in [((1, 1), 6, 6 + 2 * 2), ((1, 0), 8, 6 + 2 * 4), ((0, 0), 12, 6 + 2 * 6)] {
            let layout = layout(5, 3, shifts);
            let count: usize = layout.order.iter().map(Vec::len).sum();
            assert_eq!((count, layout.superblock_count()), (blocks * 15, superblocks), "{shifts:?}");
        }
    }
}
