//! The samples of a picture while it is being decoded, and where they go.
//!
//! A picture is decoded from top to bottom in a small private buffer, the
//! [`Window`]: one row of superblocks, and the lines above it that the row
//! still reads or changes. When a row is done the loop filter runs over it
//! right there, while it is still in the processor's cache. Then the buffer
//! itself becomes a [`Band`] of the picture that later ones predict from, the
//! shown part of it is copied into the frame, and the next row gets another
//! buffer. H.265 works the same way, in `h265/decoder/window.rs`; what differs
//! is below.
//!
//! # What is final, and when
//!
//! The spec filters the whole reconstructed picture (8.1), superblock after
//! superblock in raster order (8.8): in each first the vertical edges, then
//! the horizontal ones. Doing it row by row gives the same samples if each
//! filter finds what the ones before it left. With row `r` of superblocks
//! reconstructed, and filtered in that order:
//!
//! - **Vertical edges** change samples left and right only, so nothing outside
//!   the row.
//! - **Horizontal edges** belong to the block below them. So those of row `r`
//!   lie on its first line and on lines inside it, never on its end: that is
//!   the first edge of row `r + 1`.
//! - An edge is filtered with 4, 8 or 16 samples: the widest filter reads eight
//!   lines on either side and changes seven (8.8.5.3). In chroma that is the
//!   same number of *chroma* lines, since a chroma edge can have the widest
//!   filter too (8.8.3). Transform blocks of less than eight lines only have
//!   the narrower ones, so an edge inside row `r` never reads past its end.
//!
//! So after row `r` is filtered, all lines are final but its last seven, in
//! luma and in chroma, and the next row reads one more. That makes eight,
//! [`ABOVE`]. It always applies, also to pictures without a loop filter: the
//! samples would be there a few lines earlier, for a second set of rules.
//!
//! **Intra prediction reads samples from before the filter** (8.5.1): of the
//! row above only its last line. The window keeps both versions of that line,
//! and holds the unfiltered one in place while a row is decoded and the
//! filtered one while it is filtered.
//!
//! **Tiles** next to each other are decoded side by side, one row of
//! superblocks after the other, although the file has them one after the
//! other: each has a decoder of its own, and none reads samples of another.

use std::time::Duration;

use super::loop_filter::FrameFilter;
use super::modes::ModeRow;
use super::picture::{Band, Layout, ABOVE, ROW_SHIFT};
use crate::media::Frame;

/// The row of superblocks being decoded.
#[derive(Default)]
pub struct Window {
    /// The lines above the row, then those of the row.
    band: Band,
    pub strides: [usize; 3],
    /// Which row it is.
    row: usize,
    /// The filtered version of the line above the row, while the unfiltered
    /// one is in its place.
    filtered: [Vec<u8>; 3],
    /// The unfiltered last line, while the row is filtered.
    unfiltered: [Vec<u8>; 3],
}

impl Window {
    /// Starts a picture with its first row, in a used buffer if there is one.
    pub fn begin_picture(&mut self, layout: &Layout, spare: Option<Band>) {
        self.strides = layout.strides;
        self.row = 0;
        self.band = spare.unwrap_or_default();
        layout.size(&mut self.band);
        for (plane, stride) in self.strides.into_iter().enumerate() {
            self.filtered[plane].resize(stride, 0);
            self.unfiltered[plane].resize(stride, 0);
        }
    }

    /// The samples of a plane. The first line of the row is line [`ABOVE`].
    #[inline(always)]
    pub fn plane(&mut self, plane: usize) -> &mut [u8] {
        &mut self.band.planes[plane]
    }

    /// Finishes the row, once all of its blocks are reconstructed: runs the loop
    /// filter over it, if there is one. `parts` are its blocks from left to
    /// right.
    ///
    /// The last line stays as it was in a copy, since the next row predicts
    /// from that.
    pub fn filter<'m>(&mut self, filter: Option<&FrameFilter>, parts: impl Iterator<Item = &'m ModeRow>) {
        for (p, stride) in self.strides.into_iter().enumerate() {
            let plane = &mut self.band.planes[p];
            self.unfiltered[p].copy_from_slice(&plane[plane.len() - stride..]);
            plane[(ABOVE - 1) * stride..][..stride].copy_from_slice(&self.filtered[p]);
        }
        if let Some(filter) = filter {
            filter.row(&mut self.band.planes, self.strides, parts);
        }
    }

    /// Moves on to the next row, once this one is filtered. Returns the buffer
    /// it is in.
    ///
    /// Its last lines are copied above the next row, the unfiltered version of
    /// the very last in its place.
    pub fn slide(&mut self, layout: &Layout, spare: Option<Band>) -> Band {
        let mut next = spare.unwrap_or_default();
        layout.size(&mut next);
        for (p, stride) in self.strides.into_iter().enumerate() {
            let plane = &self.band.planes[p];
            let to = &mut next.planes[p][..ABOVE * stride];
            to.copy_from_slice(&plane[plane.len() - ABOVE * stride..]);
            let line = &mut to[(ABOVE - 1) * stride..];
            self.filtered[p].copy_from_slice(line);
            line.copy_from_slice(&self.unfiltered[p]);
        }
        self.row += 1;
        std::mem::replace(&mut self.band, next)
    }

    /// Takes the buffer out, once the last row is filtered.
    pub fn take(&mut self) -> Band {
        std::mem::take(&mut self.band)
    }
}

/// Collects the picture as it is shown (8.9), line by line: at its decoded
/// size, chroma `(w + 1) / 2` by `(h + 1) / 2`, with no padding between the
/// lines.
pub struct FrameWriter {
    layout: Layout,
    planes: [Vec<u8>; 3],
}

impl FrameWriter {
    pub fn new(layout: Layout) -> FrameWriter {
        let planes = std::array::from_fn(|plane| {
            let (width, height) = layout.plane_size(plane);
            Vec::with_capacity(width * height)
        });
        FrameWriter { layout, planes }
    }

    /// Copies the lines that became final when the row in `window` was
    /// filtered.
    pub fn copy(&mut self, window: &Window) {
        self.copy_band(&window.band, window.row);
    }

    /// Copies the final lines of the band at `row`.
    pub fn copy_band(&mut self, band: &Band, row: usize) {
        for (p, plane) in band.planes.iter().enumerate() {
            let (width, height) = self.layout.plane_size(p);
            let stride = self.layout.strides[p];
            let first = row << ROW_SHIFT[p];
            // The lines of the band by their numbers in the picture, `ABOVE`
            // added.
            let start = first.max(ABOVE);
            let end = if row + 1 == self.layout.rows { height + ABOVE } else { first + (1 << ROW_SHIFT[p]) };
            let end = end.min(height + ABOVE).max(start);
            for line in plane[(start - first) * stride..(end - first) * stride].chunks_exact(stride) {
                self.planes[p].extend_from_slice(&line[..width]);
            }
        }
    }

    pub fn into_frame(self) -> Frame {
        Frame {
            pts: Duration::ZERO,
            width: self.layout.width as u32,
            height: self.layout.height as u32,
            strides: std::array::from_fn(|plane| self.layout.plane_size(plane).0),
            planes: self.planes,
            concealed_macroblocks: 0,
        }
    }
}
