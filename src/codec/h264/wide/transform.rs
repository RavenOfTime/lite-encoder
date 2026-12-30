//! Inverse transforms with 32 bits a coefficient, and adding what comes out of
//! them to the picture: 8.5.10 to 8.5.15.
//!
//! [`super::super::transform`] explains the transforms. These are the same ones
//! for lanes of four and eight numbers at a time.

use super::super::recon::Place;
use crate::avx2::{self, Kernel};

/// 8.5.10: the DC coefficients of a plane coded like luma, before scaling.
pub fn hadamard_4x4(block: &mut [i32; 16]) {
    let product = |[a, b, c, d]: [i32; 4]| {
        [a + b + c + d, a + b - c - d, a - b - c + d, a - b + c - d]
    };
    for row in block.as_chunks_mut::<4>().0 {
        *row = product(*row);
    }
    for x in 0..4 {
        let column = product([0, 4, 8, 12].map(|y| block[y + x]));
        for (y, sum) in column.into_iter().enumerate() {
            block[4 * y + x] = sum;
        }
    }
}

/// 8.5.11.1: those of a 4:2:0 chroma plane.
pub fn chroma_dc_2x2([a, b, c, d]: [i32; 4]) -> [i32; 4] {
    [a + b + c + d, a - b + c - d, a + b - c - d, a - b - c + d]
}

/// The same for 4:2:2: four rows of two.
pub fn chroma_dc_4x2(c: &[i32; 8]) -> [i32; 8] {
    let column = |x: usize| {
        let [a, b, c, d] = [0, 2, 4, 6].map(|y| c[y + x]);
        [a + b + c + d, a + b - c - d, a - b - c + d, a - b + c - d]
    };
    let (left, right) = (column(0), column(1));
    std::array::from_fn(|k| match k % 2 {
        0 => left[k / 2] + right[k / 2],
        _ => left[k / 2] - right[k / 2],
    })
}

/// 8.5.12.2 along one side of `L` blocks or lines next to each other.
#[inline(always)]
fn transform_4<const L: usize>(d: &[[i32; L]; 4]) -> [[i32; L]; 4] {
    let mut out = [[0; L]; 4];
    for i in 0..L {
        let (e0, e1) = (d[0][i] + d[2][i], d[0][i] - d[2][i]);
        let (e2, e3) = ((d[1][i] >> 1) - d[3][i], d[1][i] + (d[3][i] >> 1));
        out[0][i] = e0 + e3;
        out[1][i] = e1 + e2;
        out[2][i] = e1 - e2;
        out[3][i] = e0 - e3;
    }
    out
}

/// 8.5.13.2 along one side of eight lines.
#[inline(always)]
fn transform_8(d: &[[i32; 8]; 8]) -> [[i32; 8]; 8] {
    let mut out = [[0; 8]; 8];
    for i in 0..8 {
        let e0 = d[0][i] + d[4][i];
        let e1 = d[5][i] - d[3][i] - d[7][i] - (d[7][i] >> 1);
        let e2 = d[0][i] - d[4][i];
        let e3 = d[1][i] + d[7][i] - d[3][i] - (d[3][i] >> 1);
        let e4 = (d[2][i] >> 1) - d[6][i];
        let e5 = d[7][i] - d[1][i] + d[5][i] + (d[5][i] >> 1);
        let e6 = d[2][i] + (d[6][i] >> 1);
        let e7 = d[3][i] + d[5][i] + d[1][i] + (d[1][i] >> 1);

        let f0 = e0 + e6;
        let f1 = e1 + (e7 >> 2);
        let f2 = e2 + e4;
        let f3 = e3 + (e5 >> 2);
        let f4 = e2 - e4;
        let f5 = (e3 >> 2) - e5;
        let f6 = e0 - e6;
        let f7 = e7 - (e1 >> 2);

        out[0][i] = f0 + f7;
        out[1][i] = f2 + f5;
        out[2][i] = f4 + f3;
        out[3][i] = f6 + f1;
        out[4][i] = f6 - f1;
        out[5][i] = f4 - f3;
        out[6][i] = f2 - f5;
        out[7][i] = f0 - f7;
    }
    out
}

#[inline(always)]
fn transpose<const N: usize>(from: &[[i32; N]; N]) -> [[i32; N]; N] {
    let mut to = [[0; N]; N];
    for (y, row) in from.iter().enumerate() {
        for (x, &value) in row.iter().enumerate() {
            to[x][y] = value;
        }
    }
    to
}

/// Adds one row of a block to the samples at `at`.
#[inline(always)]
fn add_row<const N: usize>(plane: &mut [u16], at: usize, row: &[i32; N], most: i32) {
    let samples: &mut [u16; N] = plane[at..].first_chunk_mut().expect("a row of the picture");
    let mut sums = [0; N];
    for i in 0..N {
        sums[i] = (i32::from(samples[i]) + row[i]).clamp(0, most) as u16;
    }
    *samples = sums;
}

/// The blocks of one plane of a macroblock, and where they go.
pub struct AddBlocks<'a> {
    pub plane: &'a mut [u16],
    pub to: Place,
    /// See [`super::residual::Residual::planes`].
    pub blocks: &'a [i32; 256],
    /// Which 4x4 blocks to add.
    pub coded: u16,
    pub flat: u16,
    /// The highest sample.
    pub most: i32,
    /// Where each 4x4 block, or the first one of each 8x8 block, starts.
    pub origins: &'static [(usize, usize); 16],
}

impl AddBlocks<'_> {
    /// Adds 8x8 blocks if they are `large`, or else 4x4 blocks.
    pub fn add(self, large: bool) {
        if self.coded == 0 {
            return;
        }
        match large {
            true => avx2::run(Large(self)),
            false => avx2::run(Small(self)),
        }
    }
}

struct Small<'a>(AddBlocks<'a>);

impl Kernel for Small<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let AddBlocks { plane, to, blocks, coded, flat, most, origins } = self.0;
        let mut left = coded;
        while left != 0 {
            let blk = left.trailing_zeros() as usize;
            left &= left - 1;
            let block = &blocks.as_chunks::<16>().0[blk];
            let (x, y) = origins[blk];
            if flat >> blk & 1 == 1 {
                let row = [(block[0] + 32) >> 6; 4];
                for line in 0..4 {
                    add_row(plane, to.at(x, y + line), &row, most);
                }
                continue;
            }
            // Its columns, which are what the rows are transformed from.
            let columns: &[[i32; 4]; 4] = block.as_chunks::<4>().0.try_into().expect("four of them");
            let rows = transform_4(&transpose(&transform_4(columns)));
            for (line, row) in rows.iter().enumerate() {
                let mut rounded = [0; 4];
                for i in 0..4 {
                    rounded[i] = (row[i] + 32) >> 6;
                }
                add_row(plane, to.at(x, y + line), &rounded, most);
            }
        }
    }
}

struct Large<'a>(AddBlocks<'a>);

impl Kernel for Large<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let AddBlocks { plane, to, blocks, coded, flat, most, origins } = self.0;
        for (q, block) in blocks.as_chunks::<64>().0.iter().enumerate() {
            if coded >> (4 * q) & 1 == 0 {
                continue;
            }
            let (x, y) = origins[4 * q];
            if flat >> (4 * q) & 1 == 1 {
                let row = [(block[0] + 32) >> 6; 8];
                for line in 0..8 {
                    add_row(plane, to.at(x, y + line), &row, most);
                }
                continue;
            }
            let columns: &[[i32; 8]; 8] = block.as_chunks::<8>().0.try_into().expect("eight of them");
            let rows = transform_8(&transpose(&transform_8(columns)));
            for (line, row) in rows.iter().enumerate() {
                let mut rounded = [0; 8];
                for i in 0..8 {
                    rounded[i] = (row[i] + 32) >> 6;
                }
                add_row(plane, to.at(x, y + line), &rounded, most);
            }
        }
    }
}

/// Which way the samples of a lossless block are predicted from each other.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Along {
    /// Each from the one above.
    Columns,
    /// Each from the one to the left.
    Rows,
}

/// A block of a lossless macroblock with samples instead of coefficients.
pub struct Lossless<'a> {
    pub plane: &'a mut [u16],
    pub to: Place,
    /// Row by row.
    pub samples: &'a [i32],
    /// How many samples a row of the block has.
    pub width: usize,
    pub most: i32,
}

impl Lossless<'_> {
    /// Adds the block to its prediction. With `along` what is coded are
    /// differences of differences, 8.5.15.
    pub fn add(self, along: Option<Along>) {
        let mut sums = [0; 256];
        let sums = &mut sums[..self.samples.len()];
        sums.copy_from_slice(self.samples);
        // Damaged streams can have any numbers here.
        match along {
            None => {}
            Some(Along::Columns) => {
                for i in self.width..sums.len() {
                    sums[i] = sums[i].wrapping_add(sums[i - self.width]);
                }
            }
            Some(Along::Rows) => {
                for row in sums.chunks_exact_mut(self.width) {
                    for i in 1..row.len() {
                        row[i] = row[i].wrapping_add(row[i - 1]);
                    }
                }
            }
        }
        for (y, row) in sums.chunks_exact(self.width).enumerate() {
            let samples = &mut self.plane[self.to.at(0, y)..][..self.width];
            for (sample, &sum) in samples.iter_mut().zip(row) {
                *sample = i32::from(*sample).wrapping_add(sum).clamp(0, self.most) as u16;
            }
        }
    }
}
