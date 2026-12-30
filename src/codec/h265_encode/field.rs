//! The samples of the coding tree block that is being decided, with what is
//! around it: blocks are predicted from there and rebuilt there.

use super::angles::Surroundings;
use super::cost::Block as Samples;
use super::grid::Edge;
use super::plane::Picture;
use crate::codec::h265::decoder::intra::{self, Available, IntraBlock};
use crate::codec::h265::decoder::sample::Depth;
use crate::codec::h265::decoder::transform::add_residual;

/// Samples from one row to the next, in luma and in chroma. A block may be
/// predicted from as many samples to its right as it is wide.
pub(super) const STRIDES: [usize; 3] = [160, 96, 96];
/// Samples to the left, of which the last is used, and rows above.
const LEFT: usize = 16;
const ABOVE: usize = 1;

/// How often luma sizes are halved for each component.
pub(super) const SHIFT: [usize; 3] = [0, 1, 1];

#[derive(Debug, Clone)]
pub(super) struct Field {
    planes: [Vec<u8>; 3],
}

impl Default for Field {
    fn default() -> Self {
        Field { planes: std::array::from_fn(|c| vec![0; STRIDES[c] * (ABOVE + (64 >> SHIFT[c]) + 1)]) }
    }
}

/// The last column of a coding tree block, from the row above it on.
#[derive(Debug, Clone)]
pub(super) struct Side {
    planes: [[u8; 65]; 3],
}

impl Default for Side {
    fn default() -> Self {
        Side { planes: [[0; 65]; 3] }
    }
}

/// The place of a sample of the coding tree block.
#[inline(always)]
pub(super) fn at(component: usize, x: usize, y: usize) -> usize {
    (y + ABOVE) * STRIDES[component] + x + LEFT
}

impl Field {
    /// Goes on to a coding tree block of `side` luma samples, with the lines
    /// above it and above the next one, and the column to its left.
    pub(super) fn go_on(&mut self, side: usize, above: [Option<&Edge>; 2], left: &Side) {
        for (component, plane) in self.planes.iter_mut().enumerate() {
            let (side, stride) = (side >> SHIFT[component], STRIDES[component]);
            for (i, edge) in above.into_iter().enumerate() {
                if let Some(edge) = edge {
                    let row = match component {
                        0 => &edge.luma[..],
                        _ => &edge.chroma[component - 1][..],
                    };
                    plane[LEFT + i * side..][..side].copy_from_slice(&row[..side]);
                }
            }
            for (row, &sample) in plane.chunks_exact_mut(stride).zip(&left.planes[component][..=side]) {
                row[LEFT - 1] = sample;
            }
        }
    }

    /// The last column of the coding tree block.
    pub(super) fn side(&self, side: usize) -> Side {
        let mut out = Side::default();
        for (component, plane) in self.planes.iter().enumerate() {
            let side = side >> SHIFT[component];
            let rows = plane.chunks_exact(STRIDES[component]);
            for (sample, row) in out.planes[component][..=side].iter_mut().zip(rows) {
                *sample = row[LEFT + side - 1];
            }
        }
        out
    }

    /// The last line of the coding tree block, which has this many luma lines.
    pub(super) fn bottom(&self, lines: usize) -> ([u8; 64], [[u8; 32]; 2]) {
        let line = |component: usize| &self.planes[component][at(component, 0, (lines >> SHIFT[component]) - 1)..];
        let chroma = [1, 2].map(|component| *line(component).first_chunk().expect("a stride is longer"));
        (*line(0).first_chunk().expect("a stride is longer"), chroma)
    }

    /// Copies `width` by `height` samples of luma, and the chroma that belongs
    /// to them, to column `left` of a row of coding tree blocks.
    pub(super) fn copy_to(&self, to: &mut Picture, left: usize, width: usize, height: usize) {
        let Picture { luma, chroma: [cb, cr] } = to;
        for (component, to) in [luma, cb, cr].into_iter().enumerate() {
            let shift = SHIFT[component];
            let (left, width, height) = (left >> shift, width >> shift, height >> shift);
            let from = self.planes[component][at(component, 0, 0)..].chunks(STRIDES[component]);
            let stride = to.stride;
            for (from, to) in from.zip(to.samples.chunks_mut(stride)).take(height) {
                to[left..][..width].copy_from_slice(&from[..width]);
            }
        }
    }

    /// The samples from a place in a component on.
    #[inline(always)]
    pub(super) fn block(&self, component: usize, x: usize, y: usize) -> Samples<'_> {
        Samples::new(&self.planes[component][at(component, x, y)..], STRIDES[component])
    }

    /// The samples from a place in a component on, to be changed, and how many
    /// there are from one row to the next.
    #[inline(always)]
    pub(super) fn block_mut(&mut self, component: usize, x: usize, y: usize) -> (&mut [u8], usize) {
        (&mut self.planes[component][at(component, x, y)..], STRIDES[component])
    }

    /// Everything around a block of `size` by `size` samples that it may be
    /// predicted from.
    pub(super) fn surroundings(&self, component: usize, place: (usize, usize), size: usize, available: Available) -> Surroundings {
        Surroundings::new(&self.planes[component], component, place, size, available)
    }

    #[cfg(test)]
    pub(super) fn fill_with(&mut self, mut sample: impl FnMut() -> u8) {
        self.planes.iter_mut().flatten().for_each(|to| *to = sample());
    }

    /// Predicts a block of `1 << log2_size` samples in one of the intra modes.
    pub(super) fn predict(&mut self, component: usize, (x, y): (usize, usize), log2_size: u32, mode: u8, available: Available) {
        let block = IntraBlock {
            component,
            x: x + LEFT,
            y: y + ABOVE,
            log2_size,
            mode,
            strong_smoothing: true,
            no_boundary_filter: false,
        };
        intra::predict(&mut self.planes[component], STRIDES[component], &block, available, Depth::new(8));
    }

    /// Adds what the levels became to the prediction.
    pub(super) fn add(&mut self, component: usize, (x, y): (usize, usize), log2_size: u32, residual: &[i16]) {
        let (at, stride) = (at(component, x, y), STRIDES[component]);
        add_residual(&mut self.planes[component], at, stride, 1 << log2_size, residual, Depth::new(8));
    }

    /// Copies a square block of luma and the chroma that belongs to it. Each
    /// plane of `to` has as many samples in a row as the largest block.
    pub(super) fn save(&self, to: &mut Kept, (x, y): (usize, usize), size: usize) {
        for component in 0..3 {
            let shift = SHIFT[component];
            let (x, y, size, stride) = (x >> shift, y >> shift, size >> shift, 64 >> shift);
            let from = self.planes[component][at(component, x, y)..].chunks(STRIDES[component]);
            let to = to.planes[component][y * stride + x..].chunks_mut(stride);
            copy(from, to, size);
        }
    }

    pub(super) fn restore(&mut self, from: &Kept, (x, y): (usize, usize), size: usize) {
        for component in 0..3 {
            let shift = SHIFT[component];
            let (x, y, size, stride) = (x >> shift, y >> shift, size >> shift, 64 >> shift);
            let from = from.planes[component][y * stride + x..].chunks(stride);
            let to = self.planes[component][at(component, x, y)..].chunks_mut(STRIDES[component]);
            copy(from, to, size);
        }
    }
}

/// Copies `size` rows of `size` samples. With a size that is known when this is
/// compiled, a row takes one or two instructions.
#[inline(always)]
fn copy<'a>(from: impl Iterator<Item = &'a [u8]>, to: impl Iterator<Item = &'a mut [u8]>, size: usize) {
    match size {
        4 => copy_rows::<4>(from, to),
        8 => copy_rows::<8>(from, to),
        16 => copy_rows::<16>(from, to),
        32 => copy_rows::<32>(from, to),
        _ => copy_rows::<64>(from, to),
    }
}

#[inline(always)]
fn copy_rows<'a, const N: usize>(from: impl Iterator<Item = &'a [u8]>, to: impl Iterator<Item = &'a mut [u8]>) {
    for (from, to) in from.zip(to).take(N) {
        let (from, to): (&[u8; N], &mut [u8; N]) =
            (from.first_chunk().expect("a whole row"), to.first_chunk_mut().expect("a whole row"));
        *to = *from;
    }
}

/// The samples of a coding tree block without anything around.
#[derive(Debug, Clone)]
pub(super) struct Kept {
    planes: [Vec<u8>; 3],
}

impl Default for Kept {
    fn default() -> Self {
        Kept { planes: [vec![0; 64 * 64], vec![0; 32 * 32], vec![0; 32 * 32]] }
    }
}
