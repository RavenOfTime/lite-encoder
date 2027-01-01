//! Pictures that others predict from, how they are read while they are still
//! being decoded, and the way out of them.
//!
//! The three planes of a picture have nothing to do with each other once its
//! tokens are read. Each is published in bands, one for each row of superblocks,
//! each once and for good (see [`frame_threads`](crate::codec::frame_threads)). A
//! band is the very buffer its row was decoded in: the last [`ABOVE`] lines of the
//! row before, which the loop filter was not done with, and those of its own. Of
//! these the last [`ABOVE`] belong to the next band, unless there is none.
//!
//! `ABOVE` is more than the filter needs, so that no block that did not move lies
//! in two bands.

use std::sync::Arc;

use super::layout::{Layout, PlaneSize};
use crate::codec::frame_threads::{BandWriter, Bands, Stash};

/// The lines of a row of superblocks.
pub const ROW: usize = 32;
/// The lines in front of them in a band.
pub const ABOVE: usize = 16;

/// Whole lines, without anything between them.
pub type Band = Vec<u8>;

/// Gives a used buffer, or a new one, the size of a band. Its samples stay what
/// they were: each one is written before it is read.
pub fn sized(spare: Option<Band>, size: PlaneSize) -> Band {
    let mut band = spare.unwrap_or_default();
    band.resize((ABOVE + ROW) * size.width(), 0);
    band
}

/// A plane that others can predict from. Its samples may still be on their way.
#[derive(Debug)]
pub struct Plane {
    pub size: PlaneSize,
    bands: Arc<Bands<Band>>,
}

/// The planes of a picture.
pub type Picture = [Plane; 3];

/// A picture without samples yet, and what publishes them.
pub fn new_picture(layout: &Layout, stash: &[Arc<Stash<Band>>; 3]) -> (Picture, [BandWriter<Band>; 3]) {
    let [y, cb, cr] = std::array::from_fn(|plane| {
        let size = layout.planes[plane];
        let spare = Arc::clone(&stash[plane]);
        let blank = move |_| sized(spare.take(), size);
        let (bands, writer) = Bands::new(size.superblock_rows(), Arc::clone(&stash[plane]), blank);
        (Plane { size, bands }, writer)
    });
    ([y.0, cb.0, cr.0], [y.1, cb.1, cr.1])
}

impl Plane {
    /// The samples from the first one of line `y` on, and how many lines there are
    /// in one piece from there. Waits until they are published.
    #[inline(always)]
    pub fn lines_from(&self, y: usize) -> (&[u8], usize) {
        let last = self.bands.len() - 1;
        let index = ((y + ABOVE) / ROW).min(last);
        let line = y + ABOVE - index * ROW;
        let end = if index == last { ABOVE + self.size.height() - index * ROW } else { ROW };
        (&self.bands.wait(index)[line * self.size.width()..], end - line)
    }

    /// The samples of line `y`.
    #[inline]
    pub fn line(&self, y: usize) -> &[u8] {
        &self.lines_from(y).0[..self.size.width()]
    }
}

/// The part of a picture that is shown, from the top line down.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shown {
    pub width: usize,
    pub height: usize,
    pub left: usize,
    /// The lines above it.
    pub top: usize,
    pub chroma_shifts: (u32, u32),
}

impl Shown {
    pub fn of(info: &super::header::Info) -> Shown {
        Shown {
            width: info.width,
            height: info.height,
            left: info.left,
            top: 16 * info.rows - info.below - info.height,
            chroma_shifts: info.chroma_shifts,
        }
    }

    /// Width and height of a plane.
    pub fn plane_size(&self, plane: usize) -> (usize, usize) {
        let (across, down) = self.shifts(plane);
        (self.width.div_ceil(1 << across), self.height.div_ceil(1 << down))
    }

    fn shifts(&self, plane: usize) -> (u32, u32) {
        if plane == 0 { (0, 0) } else { self.chroma_shifts }
    }

    /// Where line `line` of a plane starts, counted from the top of what is shown:
    /// its line from below, and what is left of it.
    pub fn place(&self, plane: usize, size: PlaneSize, line: usize) -> (usize, usize) {
        let (across, down) = self.shifts(plane);
        (size.height() - 1 - (self.top >> down) - line, self.left >> across)
    }
}

/// Collects a picture as it is shown, with the top line first.
pub struct FrameWriter {
    shown: Shown,
    planes: [Vec<u8>; 3],
}

impl FrameWriter {
    pub fn new(shown: Shown) -> FrameWriter {
        let planes = std::array::from_fn(|plane| {
            let (width, height) = shown.plane_size(plane);
            vec![0; width * height]
        });
        FrameWriter { shown, planes }
    }

    /// Copies what is new in band `index` of a plane.
    pub fn copy(&mut self, band: &[u8], plane: usize, size: PlaneSize, index: usize) {
        let (width, height) = self.shown.plane_size(plane);
        // The highest line that is shown.
        let (top, left) = self.shown.place(plane, size, 0);
        // The lines of the band, from below.
        let first = (index * ROW).saturating_sub(ABOVE);
        let is_last = index + 1 == size.superblock_rows();
        let end = if is_last { size.height() } else { (index + 1) * ROW - ABOVE };
        for y in first..end.min(top + 1) {
            let line = top - y;
            if line < height {
                let from = (y + ABOVE - index * ROW) * size.width() + left;
                self.planes[plane][line * width..][..width].copy_from_slice(&band[from..from + width]);
            }
        }
    }

    pub fn into_planes(self) -> [Vec<u8>; 3] {
        self.planes
    }
}
